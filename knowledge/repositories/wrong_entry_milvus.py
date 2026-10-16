"""Dedicated semantic-view collection; every query includes tenant and publication generations."""
import json


class MilvusViewRepository:
    def __init__(self, client, collection):
        if client is None:
            raise ValueError('Milvus is unavailable')
        self.client, self.collection = client, collection

    def ensure_collection(self, dimension):
        from pymilvus import DataType
        if self.client.has_collection(collection_name=self.collection):
            desc = self.client.describe_collection(collection_name=self.collection)
            fields = {f['name']: f for f in desc['fields']}
            if ('index_item_id' not in fields or fields['index_item_id'].get('auto_id')
                    or int(fields.get('dense_vector', {}).get('params', {}).get('dim', 0)) != dimension):
                raise ValueError('Incompatible semantic collection schema/dimension; use a new collection')
            return
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name='index_item_id', datatype=DataType.VARCHAR, is_primary=True, max_length=64)
        for field in ('question_key', 'tenant_id', 'kb_id', 'notebook_id', 'entry_id', 'owner_key',
                      'generation', 'embedding_version', 'strategy_version', 'facet_id'):
            schema.add_field(field_name=field, datatype=DataType.VARCHAR, max_length=256)
        for field in ('view_type', 'owner_kind', 'coverage_status'):
            schema.add_field(field_name=field, datatype=DataType.VARCHAR, max_length=64)
        for field in ('source_revision', 'segment_no', 'segment_count', 'token_count', 'encoding_limit'):
            schema.add_field(field_name=field, datatype=DataType.INT64)
        schema.add_field(field_name='truncation_detected', datatype=DataType.BOOL)
        schema.add_field(field_name='content', datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name='evidence', datatype=DataType.JSON)
        schema.add_field(field_name='dense_vector', datatype=DataType.FLOAT_VECTOR, dim=dimension)
        schema.add_field(field_name='sparse_vector', datatype=DataType.SPARSE_FLOAT_VECTOR)
        indexes = self.client.prepare_index_params()
        indexes.add_index(field_name='dense_vector', index_type='AUTOINDEX', metric_type='COSINE')
        indexes.add_index(field_name='sparse_vector', index_type='SPARSE_INVERTED_INDEX', metric_type='IP')
        for field in ('tenant_id', 'kb_id', 'notebook_id', 'generation', 'view_type'):
            indexes.add_index(field_name=field, index_type='INVERTED')
        self.client.create_collection(collection_name=self.collection, schema=schema, index_params=indexes)

    def upsert(self, embedded):
        if not embedded:
            raise ValueError('No semantic embeddings')
        dimensions = {len(x.dense_vector) for x in embedded}
        if len(dimensions) != 1:
            raise ValueError('Inconsistent vector dimensions')
        self.ensure_collection(dimensions.pop())
        records = []
        for item in embedded:
            record = item.view.model_dump()
            # Full quotes live in the immutable parent/graph; repeated vector rows only need references.
            record['evidence'] = {'items': [{k: value for k, value in e.items() if k != 'quote'}
                                             for e in record['evidence']]}
            record.update(dense_vector=item.dense_vector, sparse_vector=item.sparse_vector)
            records.append(record)
        # Failed unactivated retries can have a different number of LLM-derived segments.
        # PublicationService exclusively claims the generation before calling this method.
        groups = {}
        for record in records:
            groups.setdefault((record['tenant_id'], record['generation']), []).append(record['index_item_id'])
        for (tenant, generation), ids in groups.items():
            expr = (f'tenant_id == {json.dumps(tenant)} and generation == {json.dumps(generation)} '
                    f'and index_item_id not in {json.dumps(ids)}')
            self.client.delete(collection_name=self.collection, filter=expr)
        for start in range(0, len(records), 100):
            batch = records[start:start + 100]
            result = self.client.upsert(collection_name=self.collection, data=batch)
            if result.get('upsert_count') != len(batch):
                raise RuntimeError('Incomplete semantic-view upsert')
        self.client.flush(collection_name=self.collection)

    def verify(self, embedded):
        expected = {x.view.index_item_id: x.view for x in embedded}
        found = {}
        ids = list(expected)
        for start in range(0, len(ids), 100):
            for row in self.client.get(collection_name=self.collection, ids=ids[start:start + 100],
                output_fields=['index_item_id', 'tenant_id', 'generation', 'question_key', 'embedding_version'],
                consistency_level='Strong'):
                found[row['index_item_id']] = row
        if set(found) != set(expected):
            raise RuntimeError('Milvus verification did not find every expected view')
        for ident, row in found.items():
            view = expected[ident]
            if any(row[field] != getattr(view, field) for field in ('tenant_id', 'generation', 'question_key', 'embedding_version')):
                raise RuntimeError('Milvus projection ownership/version mismatch')

    @staticmethod
    def expression(scope, generations, view_type, embedding_version):
        clauses = [f'tenant_id == {json.dumps(scope.tenant_id)}',
                   f'generation in {json.dumps(list(generations))}',
                   f'view_type == {json.dumps(view_type)}',
                   f'embedding_version == {json.dumps(embedding_version)}',
                   'truncation_detected == false']
        for field, values in [('kb_id', scope.kb_ids), ('notebook_id', scope.notebook_ids)]:
            if values:
                clauses.append(f'{field} in {json.dumps(values)}')
        return ' and '.join(clauses)

    def search(self, scope, generations, view_type, dense, sparse, embedding_version, limit=200):
        if not generations or not self.client.has_collection(collection_name=self.collection):
            return []
        from pymilvus import AnnSearchRequest, RRFRanker
        expr = self.expression(scope, generations, view_type, embedding_version)
        requests = [AnnSearchRequest(data=[dense], anns_field='dense_vector', param={'metric_type': 'COSINE'}, expr=expr, limit=limit),
                    AnnSearchRequest(data=[sparse], anns_field='sparse_vector', param={'metric_type': 'IP'}, expr=expr, limit=limit)]
        result = self.client.hybrid_search(collection_name=self.collection, reqs=requests, ranker=RRFRanker(),
            limit=limit, output_fields=['index_item_id', 'question_key', 'generation', 'tenant_id', 'kb_id',
                                       'notebook_id', 'entry_id', 'content', 'coverage_status'], consistency_level='Strong')
        return result[0] if result else []

    def delete(self, tenant_id, kb_id, notebook_id=None, entry_id=None):
        if not self.client.has_collection(collection_name=self.collection):
            return
        fields = {'tenant_id': tenant_id, 'kb_id': kb_id}
        if notebook_id is not None:
            fields['notebook_id'] = notebook_id
        if entry_id is not None:
            fields['entry_id'] = entry_id
        expr = ' and '.join(f'{k} == {json.dumps(v)}' for k, v in fields.items())
        self.client.delete(collection_name=self.collection, filter=expr)
        self.client.flush(collection_name=self.collection)
