"""查询图检查点：复用 MongoDB 连接，按用户和会话隔离。"""

import hashlib
import json
from functools import lru_cache
from threading import Lock

from bson import ObjectId
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer


CHECKPOINT_COLLECTION = 'query_checkpoints'
WRITES_COLLECTION = 'query_checkpoint_writes'
_session_locks = [Lock() for _ in range(64)]


def query_thread_id(session_id: str, user_id: str = '') -> str:
    identity = json.dumps([user_id or '', session_id], ensure_ascii=False)
    return 'query-' + hashlib.sha256(identity.encode('utf-8')).hexdigest()


def query_session_lock(session_id: str, user_id: str = ''):
    # 固定数量的锁，避免会话增加时锁表无限增长。
    return _session_locks[int(query_thread_id(session_id, user_id)[6:14], 16) % len(_session_locks)]


class QueryCheckpointSerializer(JsonPlusSerializer):
    """Mongo 历史中的 ObjectId 以字符串写入，其他类型沿用官方序列化。"""

    def dumps_typed(self, obj):
        def normalize(value):
            if isinstance(value, ObjectId):
                return str(value)
            if isinstance(value, dict):
                return {key: normalize(item) for key, item in value.items()}
            if isinstance(value, list):
                return [normalize(item) for item in value]
            if isinstance(value, tuple):
                return tuple(normalize(item) for item in value)
            return value

        return super().dumps_typed(normalize(obj))


@lru_cache(maxsize=1)
def get_query_checkpointer():
    from langgraph.checkpoint.mongodb import MongoDBSaver
    from knowledge.utils.mongo_history_util import get_history_mongo_tool

    mongo = get_history_mongo_tool()
    return MongoDBSaver(
        mongo.client,
        db_name=mongo.db_name,
        checkpoint_collection_name=CHECKPOINT_COLLECTION,
        writes_collection_name=WRITES_COLLECTION,
        serde=QueryCheckpointSerializer(),
    )
