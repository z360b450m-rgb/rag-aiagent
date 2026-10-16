"""Immutable, tenant-scoped wrong-entry projections. Never reuse the legacy item_name cleaner."""
import json

from knowledge.schema.wrong_entry_semantic import stable_key
from knowledge.services.wrong_entry.evidence_binder import bind_evidence


class Neo4jQuestionRepository:
    def __init__(self, driver, database='neo4j'):
        if driver is None:
            raise ValueError('Neo4j is unavailable')
        self.driver, self.database = driver, database
        self._schema_ready = False

    def _write(self, callback, *args):
        with self.driver.session(database=self.database) as session:
            return session.execute_write(callback, *args)

    def ensure_schema(self):
        if self._schema_ready:
            return
        # Community-compatible single-property uniqueness; mandatory properties are checked by contracts.
        for label in ('WEQuestion', 'WEMaterial', 'WEEvidence', 'WEIndexView', 'WEAssertion', 'WEObservation', 'WEConcept', 'WEMethodVariant'):
            self._write(lambda tx, name=label: tx.run(
                f'CREATE CONSTRAINT {name.lower()}_key IF NOT EXISTS FOR (n:{name}) REQUIRE n.key IS UNIQUE').consume())
        self._schema_ready = True

    def upsert(self, job, views):
        self.ensure_schema()
        by_generation = {}
        for view in views:
            by_generation.setdefault(view.generation, []).append(view)
        for item in job.items:
            self._write(self._write_question, item, by_generation.get(item.generation, []))

    @staticmethod
    def _write_question(tx, item, views):
        q, gen = item.snapshot, item.generation
        qid = stable_key(q.projection_key, gen)
        scope = {'tenant_id': q.tenant_id, 'kb_id': q.kb_id, 'notebook_id': q.notebook_id, 'entry_id': q.entry_id}
        props = {**scope, 'question_key': q.question_key, 'generation': gen, 'source_hash': q.content_hash,
                 'title': q.title, 'structure_json': q.structure.model_dump_json(), 'source_revision': item.source_revision}
        tx.run('MERGE (q:WEQuestion:WEPrivate {key:$key}) SET q += $props', key=qid, props=props).consume()
        tx.run('''MATCH (q:WEQuestion {key:$qid,tenant_id:$tenant})-[:HAS_VIEW]->(v:WEIndexView)
            WHERE NOT v.key IN $keys DETACH DELETE v''', qid=qid, tenant=q.tenant_id,
            keys=[v.index_item_id for v in views]).consume()
        tx.run('''MATCH (q:WEQuestion {key:$qid,tenant_id:$tenant})-[r:ASSESSES_CANDIDATE]->()
            DELETE r''', qid=qid, tenant=q.tenant_id).consume()
        if q.material:
            mat = q.material
            mid = stable_key(mat.material_key, mat.content_hash)
            tx.run('''MATCH (q:WEQuestion {key:$qid})
                MERGE (m:WEMaterial:WEPrivate {key:$mid}) SET m += $props
                MERGE (q)-[:DEPENDS_ON]->(m)''', qid=qid, mid=mid,
                props={**scope, 'entry_id': '', 'material_key': mat.material_key, 'source_hash': mat.content_hash,
                       'group_id': mat.group_id, 'visual_status': mat.visual_status}).consume()
        refs = {e.evidence_id: e for e in bind_evidence(q)}
        for v in views:
            for e in v.evidence:
                refs[e.evidence_id] = e
        for e in refs.values():
            tx.run('''MATCH (q:WEQuestion {key:$qid})
                MERGE (e:WEEvidence:WEPrivate {key:$key}) SET e += $props
                MERGE (q)-[:HAS_EVIDENCE]->(e)''', qid=qid, key=stable_key(q.projection_key, gen, e.evidence_id),
                props={**scope, 'evidence_id': e.evidence_id, 'source_hash': e.source_hash,
                       'field': e.field, 'quote': e.quote, 'status': e.status, 'generation': gen}).consume()
        for v in views:
            tx.run('''MATCH (q:WEQuestion {key:$qid})
                MERGE (v:WEIndexView:WEPrivate {key:$key}) SET v += $props
                MERGE (q)-[:HAS_VIEW]->(v)''', qid=qid, key=v.index_item_id,
                props={**scope, 'question_key': q.question_key, 'generation': gen,
                       'owner_kind': v.owner_kind, 'owner_key': v.owner_key,
                       'view_type': v.view_type, 'coverage_status': v.coverage_status}).consume()
        # Task/concept labels remain candidates and retain evidence; they are not global shared facts.
        labels = list(dict.fromkeys(([q.structure.family] if q.structure.family != 'unknown' else []) + q.structure.knowledge))
        for name in labels:
            cid = stable_key(q.tenant_id, q.kb_id, q.notebook_id, q.subject, name)
            aid = stable_key(qid, 'ASSESSES_CANDIDATE', cid)
            tx.run('''MATCH (q:WEQuestion {key:$qid})
                MERGE (c:WEConcept:WEPrivate {key:$cid}) SET c += $concept
                MERGE (a:WEAssertion:WEPrivate {key:$aid}) SET a += $assertion
                MERGE (q)-[:ASSESSES_CANDIDATE]->(c)
                MERGE (a)-[:SUBJECT]->(q) MERGE (a)-[:OBJECT]->(c)''', qid=qid, cid=cid, aid=aid,
                concept={**scope, 'entry_id': '', 'name': name, 'curriculum_scope': q.subject},
                assertion={**scope, 'generation': gen, 'status': 'candidate', 'relation_kind': 'ASSESSES',
                           'source_hash': q.content_hash, 'evidence_json': json.dumps([e.model_dump() for e in q.structure.evidence], ensure_ascii=False)}).consume()
        if q.observed_answer:
            tx.run('''MATCH (q:WEQuestion {key:$qid})
                MERGE (o:WEObservation:WEPrivate {key:$key}) SET o += $props
                MERGE (o)-[:ANSWERED]->(q)''', qid=qid, key=stable_key(qid, 'imported_answer'),
                props={**scope, 'generation': gen, 'answer': q.observed_answer,
                       'source': q.observation_source, 'diagnosis_status': 'unknown'}).consume()
        if any(v.view_type == 'method' for v in views):
            tx.run('''MATCH (q:WEQuestion {key:$qid})
                MERGE (m:WEMethodVariant:WEPrivate {key:$key}) SET m += $props
                MERGE (q)-[:HAS_REFERENCE_METHOD]->(m)''', qid=qid, key=stable_key(qid, 'reference_method'),
                props={**scope, 'generation': gen, 'status': 'candidate', 'reference': q.reference_text,
                       'source_hash': q.content_hash}).consume()

    def verify(self, job, views):
        expected = {v.index_item_id for v in views}
        found = set()
        with self.driver.session(database=self.database, default_access_mode='READ') as session:
            for item in job.items:
                q = item.snapshot
                rows = session.run('''MATCH (q:WEQuestion {key:$key,tenant_id:$tenant,generation:$gen})
                    OPTIONAL MATCH (q)-[:HAS_VIEW]->(v:WEIndexView {tenant_id:$tenant,generation:$gen})
                    RETURN q.source_hash AS hash, collect(v.key) AS views''',
                    key=stable_key(q.projection_key, item.generation), tenant=q.tenant_id, gen=item.generation).single()
                if not rows or rows['hash'] != q.content_hash:
                    raise RuntimeError('Neo4j question/version verification failed')
                found.update(rows['views'])
        if found != expected:
            raise RuntimeError('Neo4j did not store every expected semantic view')

    def candidates(self, scope, source_generation, allowed_generations, limit=100):
        if not allowed_generations:
            return []
        with self.driver.session(database=self.database, default_access_mode='READ') as session:
            declarations = list(session.run('''MATCH (a:WEAssertion {tenant_id:$tenant})-[:SUBJECT]->
                    (s:WEQuestion {tenant_id:$tenant,generation:$source})
                MATCH (a)-[:OBJECT]->(q:WEQuestion {tenant_id:$tenant})
                WHERE a.source_generation=$source AND a.target_generation=q.generation
                  AND a.status IN ['candidate','uncertain','confirmed'] AND q.generation IN $allowed
                  AND (size($kbs)=0 OR q.kb_id IN $kbs)
                  AND (size($books)=0 OR q.notebook_id IN $books)
                RETURN DISTINCT q.question_key AS question_key,q.generation AS generation,a.relation_kind AS kind
                LIMIT $limit''', tenant=scope.tenant_id, source=source_generation, allowed=allowed_generations,
                kbs=scope.kb_ids, books=scope.notebook_ids, limit=limit))
            rows = session.run('''MATCH (s:WEQuestion {tenant_id:$tenant,generation:$source})
                MATCH (s)-[r]->(shared)<-[t]-(q:WEQuestion {tenant_id:$tenant})
                WHERE type(r)=type(t) AND type(r) IN ['DEPENDS_ON','ASSESSES_CANDIDATE']
                  AND q.generation IN $allowed AND q.generation <> $source
                  AND (size($kbs)=0 OR q.kb_id IN $kbs)
                  AND (size($books)=0 OR q.notebook_id IN $books)
                RETURN DISTINCT q.question_key AS question_key,q.generation AS generation,type(r) AS kind
                LIMIT $limit''', tenant=scope.tenant_id, source=source_generation, allowed=allowed_generations,
                kbs=scope.kb_ids, books=scope.notebook_ids, limit=limit)
            return [dict(row) for row in declarations + list(rows)][:limit]

    def save_findings(self, source, target, findings):
        def write(tx):
            sq, tq = source['snapshot'], target['snapshot']
            for finding in findings:
                key = stable_key(sq.projection_key, source['active_generation'], tq.projection_key,
                                 target['active_generation'], finding.relation_kind, finding.judge_version)
                tx.run('''MATCH (s:WEQuestion {key:$skey,tenant_id:$tenant})
                    MATCH (t:WEQuestion {key:$tkey,tenant_id:$tenant})
                    MERGE (a:WEAssertion:WEPrivate {key:$key}) SET a += $props
                    MERGE (a)-[:SUBJECT]->(s) MERGE (a)-[:OBJECT]->(t)''',
                    skey=stable_key(sq.projection_key, source['active_generation']),
                    tkey=stable_key(tq.projection_key, target['active_generation']), tenant=sq.tenant_id, key=key,
                    props={'tenant_id': sq.tenant_id, 'kb_id': sq.kb_id, 'notebook_id': sq.notebook_id,
                           'entry_id': sq.entry_id, 'endpoint_entry_ids': [sq.entry_id, tq.entry_id],
                           'relation_kind': finding.relation_kind, 'status': finding.status,
                           'source_generation': source['active_generation'], 'target_generation': target['active_generation'],
                           'finding_json': finding.model_dump_json()}).consume()
        if source['snapshot'].tenant_id != target['snapshot'].tenant_id:
            raise ValueError('Cross-tenant relationship is forbidden')
        self._write(write)

    def delete(self, tenant_id, kb_id, notebook_id=None, entry_id=None):
        query = 'MATCH (n:WEPrivate {tenant_id:$tenant,kb_id:$kb}) WHERE '
        clauses, args = [], {'tenant': tenant_id, 'kb': kb_id}
        if notebook_id is not None:
            clauses.append('n.notebook_id=$book')
            args['book'] = notebook_id
        if entry_id is not None:
            clauses.append('(n.entry_id=$entry OR $entry IN coalesce(n.endpoint_entry_ids,[]))')
            args['entry'] = entry_id
        query += (' AND '.join(clauses) if clauses else 'true') + ' DETACH DELETE n'
        self._write(lambda tx: tx.run(query, **args).consume())
