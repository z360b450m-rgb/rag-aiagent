"""Server-owned library metadata and the existing document import graph."""
import hashlib
import mimetypes
import os
from pathlib import Path
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4

from knowledge.utils.mongo_history_util import get_history_mongo_tool
from knowledge.utils.minio_util import get_minio_client

WORKER_ID = str(uuid4())
_cancel_check = ContextVar('library_cancel_check', default=None)


class DocumentImportCancelled(Exception):
    pass


def owned_library(owner, ident):
    rows = list(collection().find({'id': ident, 'user_id': owner}))
    if not rows:
        raise KeyError('知识库不存在')
    return rows[0]


def check_import_cancelled():
    callback = _cancel_check.get()
    if callback:
        callback()


@contextmanager
def import_cancellation_context(owner, ident):
    def check():
        try:
            row = owned_library(owner, ident)
        except KeyError:
            raise DocumentImportCancelled('知识库已删除') from None
        if row.get('cancel_requested'):
            raise DocumentImportCancelled('已取消导入')
    token = _cancel_check.set(check)
    try:
        check()
        yield
    finally:
        _cancel_check.reset(token)


def collection():
    store = get_history_mongo_tool().db['knowledge_libraries']
    store.create_index([('user_id', 1), ('updatedAt', -1)])
    return store


def public_library(row):
    return {key: row.get(key) for key in (
        'id', 'name', 'description', 'archived', 'updatedAt', 'status', 'stage', 'error',
        'charCount', 'chunkCount', 'entityCount', 'relationCount', 'source')}


def list_libraries(owner, ids=None, ready_only=False):
    query = {'user_id': owner}
    if ids is not None:
        query['id'] = {'$in': list(ids)}
    rows = list(collection().find(query).sort('updatedAt', -1))
    for row in rows:
        if (row['status'] in ('uploading', 'processing', 'cancelling', 'deleting') and row.get('worker_id') != WORKER_ID
                and int(time.time() * 1000) - row['updatedAt'] > 30 * 60 * 1000):
            old_status = row['status']
            changes = {'status': {'cancelling': 'cancel_failed', 'deleting': 'delete_failed'}.get(old_status, 'failed'),
                       'error': '处理服务已重启，请重试清理或删除。', 'import_active': False, 'cleanup_active': False}
            result = collection().update_one({'_id': row['_id'], 'user_id': owner, 'status': old_status,
                'updatedAt': row['updatedAt']}, {'$set': changes})
            if result.matched_count:
                row.update(changes)
    if ready_only:
        return [row for row in rows if row['status'] == 'ready' and not row['archived']]
    return rows


def create_library(owner, name, description='', source=None):
    ident, version = str(uuid4()), str(uuid4())
    owner_key = hashlib.sha256(owner.encode()).hexdigest()
    row = {'_id': ident, 'id': ident, 'user_id': owner, 'name': name.strip(),
           'description': description.strip(), 'archived': False, 'updatedAt': int(time.time() * 1000),
           'status': 'processing' if source else 'empty', 'stage': '等待处理' if source else '', 'error': '',
           'charCount': 0, 'chunkCount': 0, 'entityCount': 0, 'relationCount': 0, 'source': source,
           'item_name': f'knowledge:{owner_key}:{ident}:{version}',
           'storage_prefix': f'knowledge/{owner_key}/{ident}/{version}/', 'worker_id': WORKER_ID,
           'cancel_requested': False, 'import_active': bool(source)}
    collection().insert_one(row.copy())
    return row


def update_library(owner, ident, fields):
    changes = {key: value for key, value in fields.items() if key in ('name', 'description', 'archived')}
    if 'description' in changes and changes['description'] != owned_library(owner, ident).get('description', ''):
        changes['description_auto'] = False
    changes['updatedAt'] = int(time.time() * 1000)
    result = collection().update_one({'id': ident, 'user_id': owner}, {'$set': changes})
    if not result.matched_count:
        raise KeyError('知识库不存在')
    return list_libraries(owner, [ident])[0]


def store_document_assets(state):
    """The Markdown image node stores the original, Markdown and local images in MinIO."""
    check_import_cancelled()
    client = get_minio_client()
    if client is None:
        raise ValueError('MinIO 不可用，资料尚未保存')
    bucket = os.environ['MINIO_BUCKET_NAME']
    prefix = state['storage_prefix']
    source = Path(state['import_file_path'])
    markdown = Path(state['md_path'])
    content = markdown.read_text(encoding='utf-8-sig')
    if not content.strip():
        raise ValueError('资料正文为空')
    source_object = prefix + 'source' + source.suffix.lower()
    client.fput_object(bucket, source_object, str(source), content_type=mimetypes.guess_type(source.name)[0] or 'application/octet-stream')
    uploaded = {}

    def image_url(reference):
        check_import_cancelled()
        reference = reference.strip('<>')
        if re.match(r'^(?:https?://|data:)', reference, re.I):
            return reference
        path = (markdown.parent / reference).resolve()
        if not path.is_relative_to(markdown.parent.resolve()) or not path.is_file():
            raise ValueError('资料引用的图片缺失或路径无效')
        if path not in uploaded:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            key = prefix + 'assets/' + digest + path.suffix.lower()
            client.fput_object(bucket, key, str(path), content_type=mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            uploaded[path] = f'minio://{bucket}/{key}'
        return uploaded[path]

    content = re.sub(r'(!\[[^\]]*\]\()([^\s)]+)(\))', lambda m: m[1] + image_url(m[2]) + m[3], content)
    content = re.sub(r'(<img\b[^>]*?\bsrc=["\'])([^"\']+)(["\'])',
                     lambda m: m[1] + image_url(m[2]) + m[3], content, flags=re.I)
    stored_markdown = markdown.with_name(markdown.stem + '-stored.md')
    stored_markdown.write_text(content, encoding='utf-8')
    check_import_cancelled()
    client.fput_object(bucket, prefix + 'document.md', str(stored_markdown), content_type='text/markdown; charset=utf-8')
    state.update(md_content=content, source_object=source_object)
    return state


def import_document(owner, row, temporary, source):
    from knowledge.core.tracing import graph_trace_config
    from knowledge.processor.import_process.main_graph import kb_import__graph_app
    from knowledge.processor.import_process.state import create_default_state
    from knowledge.utils.import_log_util import import_log_context
    stage_names = {'entry_node': '检查文件', 'pdf_to_md_node': 'MinerU 解析完成',
                   'md_img_node': 'MinIO 保存完成', 'document_spilt_node': '资料切片完成',
                   'item_name_recognition_node': '确认知识库范围', 'bge_embedding_chunks_node': '向量计算完成',
                   'import_milvus_node': 'Milvus 写入完成', 'kg_node': 'Neo4j 图谱构建完成'}
    query = {'id': row['id'], 'user_id': owner}
    final = {}
    try:
        initial = create_default_state(task_id=row['id'], user_id=owner, kb_id=row['id'],
            persistent_document=True, item_name=row['item_name'], storage_prefix=row['storage_prefix'],
            import_file_path=str(source), file_dir=str(Path(temporary.name) / 'parsed'))
        with import_log_context(row['id']), import_cancellation_context(owner, row['id']):
            for event in kb_import__graph_app.stream(
                initial, config=graph_trace_config('document-library-import', row['id']),
            ):
                for node, result in event.items():
                    if result:
                        final.update(result)
                    progress = {'stage': stage_names.get(node, node), 'updatedAt': int(time.time() * 1000)}
                    if result and result.get('md_content'):
                        progress['charCount'] = len(result['md_content'])
                    if result and result.get('chunks'):
                        progress['chunkCount'] = len(result['chunks'])
                    if result and result.get('source_object'):
                        progress['source_object'] = result['source_object']
                    check_import_cancelled()
                    collection().update_one({**query, 'status': 'processing'}, {'$set': progress})
        from knowledge.services.library_content_service import description_excerpt, summarize_library
        with import_cancellation_context(owner, row['id']):
            collection().update_one({**query, 'status': 'processing'}, {'$set': {
                'stage': '正在生成简介', 'description_document_excerpt': description_excerpt(final.get('md_content', ''))}})
            summarize_library(owner, row['id'], final.get('md_content', ''))
            check_import_cancelled()
        stats = final.get('graph_stats') or {}
        collection().update_one({**query, 'status': 'processing', 'cancel_requested': False}, {'$set': {
            'status': 'ready', 'stage': '入库完成', 'updatedAt': int(time.time() * 1000),
            'charCount': len(final['md_content']), 'chunkCount': len(final['chunks']),
            'entityCount': stats['entities'], 'relationCount': stats['relations'],
            'source_object': final['source_object']}})
    except DocumentImportCancelled:
        pass
    except Exception:
        import logging
        logging.getLogger(__name__).exception('知识库资料入库失败：%s', row['id'])
        collection().update_one({**query, 'status': 'processing'}, {'$set': {'status': 'failed',
            'error': '资料入库未完成，请检查处理阶段及服务日志后重新导入。'}})
    finally:
        try:
            collection().update_one(query, {'$set': {'import_active': False}})
            finish_requested_action(owner, row['id'])
        finally:
            temporary.cleanup()


def record_graph_progress(owner, ident, stats):
    check_import_cancelled()
    collection().update_one({'id': ident, 'user_id': owner, 'status': 'processing'}, {'$set': {
        'stage': f'图谱处理中：{stats.processed_chunks}/{stats.total_chunks} 个切片完成，{stats.failed_chunks} 个失败',
        'graphProcessed': stats.processed_chunks, 'graphTotal': stats.total_chunks,
        'graphFailed': stats.failed_chunks, 'updatedAt': int(time.time() * 1000)}})


def resume_document_graph(owner, ident):
    """Resume only missing graph chunks using persisted Milvus/MinIO data; never re-upload or clear good chunks."""
    import json
    from knowledge.utils.milvus_util import get_milvus_client
    from knowledge.processor.import_process.config import get_config
    from knowledge.processor.import_process.nodes.kg_graph_node import KnowLedgeGraphNode
    from knowledge.processor.import_process.state import create_default_state
    rows = list_libraries(owner, [ident])
    if not rows or rows[0]['status'] != 'failed':
        raise ValueError('只能重试当前账号失败的知识库入库任务')
    row = rows[0]
    query = {'id': ident, 'user_id': owner, 'status': 'failed'}
    claimed = collection().update_one(query, {'$set': {'status': 'processing', 'error': '',
        'worker_id': WORKER_ID, 'import_active': True, 'cancel_requested': False,
        'stage': '正在恢复未完成的图谱切片', 'updatedAt': int(time.time() * 1000)}})
    if not claimed.matched_count:
        raise ValueError('该任务正在处理中')
    target = {'id': ident, 'user_id': owner}
    try:
        client = get_milvus_client()
        expression = ' and '.join(f'{key} == {json.dumps(value)}' for key, value in {
            'user_id': owner, 'kb_id': ident, 'item_name': row['item_name']}.items())
        chunks = client.query(collection_name=get_config().chunks_collection, filter=expression, limit=16384,
            output_fields=['chunk_id', 'content', 'title', 'item_name', 'source_object', 'storage_prefix'])
        if not chunks:
            raise ValueError('未找到已保存的向量切片，请重新导入文件')
        with import_cancellation_context(owner, ident):
            state = KnowLedgeGraphNode().process(create_default_state(user_id=owner, kb_id=ident,
                task_id=ident, persistent_document=True, resume_graph=True, item_name=row['item_name'], chunks=chunks))
        bucket = os.environ['MINIO_BUCKET_NAME']
        content = get_minio_client().get_object(bucket, row['storage_prefix'] + 'document.md')
        try:
            char_count = len(content.read().decode('utf-8'))
        finally:
            content.close()
            content.release_conn()
        collection().update_one({**target, 'status': 'processing', 'cancel_requested': False}, {'$set': {'status': 'ready', 'stage': '入库完成', 'error': '',
            'charCount': char_count, 'chunkCount': len(chunks), 'entityCount': state['graph_stats']['entities'],
            'relationCount': state['graph_stats']['relations'], 'updatedAt': int(time.time() * 1000)}})
    except Exception:
        collection().update_one({**target, 'status': 'processing'}, {'$set': {'status': 'failed', 'error': '图谱补处理未完成，请查看处理进度后重试。'}})
        raise
    finally:
        collection().update_one(target, {'$set': {'import_active': False}})
        finish_requested_action(owner, ident)


def request_library_action(owner, ident, delete=False):
    """A durable stop flag; only the drained importer may clean an active job."""
    from pymongo import ReturnDocument
    row = owned_library(owner, ident)
    if not delete and row['status'] not in ('uploading', 'processing', 'cancelling', 'cancel_failed'):
        return row
    if row['status'] == 'deleting':
        return row
    query = {'id': ident, 'user_id': owner, 'status': row['status']}
    changes = {'cancel_requested': True, 'status': 'deleting' if delete else 'cancelling',
               'stage': '正在停止任务并删除资料' if delete else '正在取消导入并清理半成品',
               'error': '', 'updatedAt': int(time.time() * 1000),
               'import_active': row.get('import_active', row['status'] == 'processing')}
    updated = collection().find_one_and_update(query, {'$set': changes}, return_document=ReturnDocument.AFTER)
    if delete and updated:
        # Visibility is revoked before any remote cleanup, including when MinIO/Neo4j fails later.
        from knowledge.services.wrong_entry.publication import manifest_repository
        manifest_repository().revoke_library(owner, ident)
    return updated if updated else request_library_action(owner, ident, delete)


def cleanup_library_resources(owner, row, delete=False):
    """Idempotent, exact namespace cleanup. Metadata survives any storage failure."""
    import json
    from knowledge.processor.import_process.config import get_config
    from knowledge.utils.milvus_util import get_milvus_client
    from knowledge.utils.neo4j_util import get_neo4j_driver
    from knowledge.api.notebook_index_router import _write_lock
    ident = row['id']
    expected = f'knowledge/{hashlib.sha256(owner.encode()).hexdigest()}/{ident}/'
    prefix, namespace = row['storage_prefix'], row['item_name']
    version = prefix[len(expected):].strip('/') if prefix.startswith(expected) else ''
    from uuid import UUID
    if (not version or str(UUID(version)) != version or prefix != expected + version + '/'
            or namespace != f'knowledge:{hashlib.sha256(owner.encode()).hexdigest()}:{ident}:{version}'):
        raise ValueError('知识库存储范围无效，已停止清理')
    config = get_config()
    if row.get('source'):
        client = get_milvus_client()
        if client is None:
            raise ValueError('Milvus 不可用')
        for name in dict.fromkeys([config.chunks_collection, config.entity_name_collection]):
            if not name:
                raise ValueError('向量集合未配置')
            if client.has_collection(collection_name=name):
                client.delete(collection_name=name, filter=f'item_name == {json.dumps(namespace)}')
                client.flush(collection_name=name)
        driver = get_neo4j_driver()
        if driver is None:
            raise ValueError('Neo4j 不可用')
        with driver.session(database=config.neo4j_database) as session:
            session.execute_write(lambda tx: tx.run('MATCH (n {item_name:$scope}) DETACH DELETE n', scope=namespace).consume())
        storage = get_minio_client()
        if storage is None:
            raise ValueError('MinIO 不可用')
        bucket = os.environ['MINIO_BUCKET_NAME']
        for obj in storage.list_objects(bucket, prefix=prefix, recursive=True):
            if not obj.object_name.startswith(prefix):
                raise ValueError('对象不属于当前知识库')
            storage.remove_object(bucket, obj.object_name)
    if delete:
        # Serialize against explicit wrong-question indexing; source questions live elsewhere.
        with _write_lock:
            from knowledge.services.wrong_entry.runtime import delete_index
            delete_index(owner, ident)
            client = get_milvus_client()
            if client is None:
                raise ValueError('Milvus 不可用')
            if client.has_collection(collection_name=config.wrong_entries_collection):
                expression = f'user_id == {json.dumps(owner)} and kb_id == {json.dumps(ident)}'
                client.delete(collection_name=config.wrong_entries_collection, filter=expression)
                client.flush(collection_name=config.wrong_entries_collection)


def finish_requested_action(owner, ident):
    from pymongo import ReturnDocument
    query = {'id': ident, 'user_id': owner}
    # Atomic claim avoids two cleanup workers racing a retry or cancellation -> deletion.
    row = collection().find_one_and_update({**query, 'import_active': False, 'cancel_requested': True,
        'cleanup_active': {'$ne': True}}, {'$set': {'cleanup_active': True}}, return_document=ReturnDocument.AFTER)
    if not row:
        return
    try:
        delete = row['status'] in ('deleting', 'delete_failed')
        cleanup_library_resources(owner, row, delete=delete)
        if delete:
            collection().delete_one({**query, 'status': 'deleting'})
        else:
            collection().update_one({**query, 'status': 'cancelling'}, {'$set': {
                'status': 'cancelled', 'stage': '已取消导入', 'error': '', 'charCount': 0,
                'chunkCount': 0, 'entityCount': 0, 'relationCount': 0, 'cancel_requested': False}})
    except Exception:
        import logging
        logging.getLogger(__name__).exception('知识库清理失败：%s', ident)
        collection().update_one({**query, 'status': row['status']}, {'$set': {
            'status': 'delete_failed' if delete else 'cancel_failed',
            'stage': '清理未完成', 'error': '清理未完成，请检查存储服务后重试。'}})
    finally:
        collection().update_one(query, {'$set': {'cleanup_active': False, 'updatedAt': int(time.time() * 1000)}})
    # Deletion may have arrived while cancellation cleanup was running.
    rows = list(collection().find(query))
    if rows and rows[0]['status'] == 'deleting':
        finish_requested_action(owner, ident)


def resolve_asset_urls(content, prefix):
    if not prefix or 'minio://' not in content:
        return content
    bucket = os.environ['MINIO_BUCKET_NAME']
    client = get_minio_client()
    if client is None:
        raise ValueError('MinIO 不可用')
    pattern = r'minio://' + re.escape(bucket + '/' + prefix) + r'[^\s)\]<>"\']+'
    return re.sub(pattern, lambda m: client.presigned_get_object(bucket, m[0][len('minio://' + bucket + '/'):]), content)
