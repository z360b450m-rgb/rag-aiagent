"""Local durable publication coordinator. SQLite transactions arbitrate ALL local workers.

Use one shared local database path for the API and import workers. This is not a
multi-host coordinator; a multi-host deployment must replace this adapter with a
transactional shared store, rather than copying this file between machines.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from knowledge.schema.wrong_entry_semantic import (
    PublicationItem, PublicationJob, QuestionSnapshot, stable_key,
)


class SupersededPublication(RuntimeError):
    pass


class ManifestRepository:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS scopes (
                    scope_key TEXT PRIMARY KEY, tenant TEXT NOT NULL, kb TEXT NOT NULL, book TEXT NOT NULL,
                    epoch INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS revoked_libraries (
                    tenant TEXT NOT NULL, kb TEXT NOT NULL, PRIMARY KEY(tenant,kb));
                CREATE TABLE IF NOT EXISTS entries (
                    projection_key TEXT PRIMARY KEY, tenant TEXT NOT NULL, kb TEXT NOT NULL, book TEXT NOT NULL,
                    entry_id TEXT NOT NULL, question_key TEXT NOT NULL, revision INTEGER NOT NULL,
                    desired_generation TEXT NOT NULL, desired_hash TEXT NOT NULL,
                    updated_at INTEGER NOT NULL DEFAULT 0, active_generation TEXT,
                    active_json TEXT, view_ids TEXT, deleted INTEGER NOT NULL DEFAULT 0,
                    semantic_managed INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS entry_scope ON entries(tenant,kb,book,entry_id);
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY, scope_key TEXT NOT NULL, epoch INTEGER NOT NULL,
                    signature TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL, error TEXT NOT NULL DEFAULT '');
                CREATE INDEX IF NOT EXISTS job_scope ON jobs(scope_key,epoch);
                CREATE TABLE IF NOT EXISTS materials (
                    material_key TEXT PRIMARY KEY, content_hash TEXT NOT NULL, updated_at INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS material_history (
                    material_key TEXT NOT NULL, content_hash TEXT NOT NULL, PRIMARY KEY(material_key,content_hash));
            ''')
            db.execute('BEGIN IMMEDIATE')
            if 'semantic_managed' not in {r['name'] for r in db.execute('PRAGMA table_info(entries)')}:
                db.execute('ALTER TABLE entries ADD COLUMN semantic_managed INTEGER NOT NULL DEFAULT 0')
                db.execute("UPDATE entries SET semantic_managed=1 WHERE desired_generation!='deleted' OR active_generation IS NOT NULL")

    def _open(self):
        db = sqlite3.connect(str(self.path), timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA busy_timeout=30000')
        db.execute('PRAGMA synchronous=FULL')
        return db

    @contextmanager
    def _connect(self):
        db = self._open()
        try:
            with db:
                yield db
        finally:
            # sqlite3.Connection.__exit__ commits, but does NOT close file handles.
            db.close()

    @contextmanager
    def _transaction(self):
        db = self._open()
        try:
            db.execute('BEGIN IMMEDIATE')
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _where(scope):
        clauses, args = ['tenant=?'], [scope.tenant_id]
        for column, values in [('kb', scope.kb_ids), ('book', scope.notebook_ids)]:
            if values:
                clauses.append(column + ' IN (' + ','.join('?' for _ in values) + ')')
                args.extend(values)
        return ' AND '.join(clauses), args

    def _expand_materials(self, db, questions):
        first = questions[0]
        replacements = {}
        for q in questions:
            if q.material:
                prior = replacements.get(q.material.material_key)
                if prior and prior.content_hash != q.material.content_hash:
                    raise ValueError('Conflicting material versions in one batch')
                replacements[q.material.material_key] = q.material
        for material in replacements.values():
            active = db.execute('SELECT * FROM materials WHERE material_key=?', (material.material_key,)).fetchone()
            if active and active['content_hash'] != material.content_hash:
                if active['updated_at'] and material.source_updated_at <= active['updated_at']:
                    raise SupersededPublication('Stale or missing material source version')
                previously_seen = db.execute('SELECT 1 FROM material_history WHERE material_key=? AND content_hash=?',
                                             (material.material_key, material.content_hash)).fetchone()
                if previously_seen and material.source_updated_at <= active['updated_at']:
                    raise SupersededPublication('Reverting a published material requires a newer explicit source version')
        keys = {q.projection_key for q in questions}
        rows = db.execute('SELECT active_json FROM entries WHERE tenant=? AND kb=? AND book=? '
                          'AND deleted=0 AND active_generation IS NOT NULL',
                          (first.tenant_id, first.kb_id, first.notebook_id)).fetchall()
        for row in rows:
            q = QuestionSnapshot.model_validate_json(row['active_json'])
            new = replacements.get(q.material.material_key) if q.material else None
            if new and new.content_hash != q.material.content_hash and q.projection_key not in keys:
                q.material = new
                q.content_hash = stable_key(q.stem, q.options, q.asset_refs, q.reference_text, q.observed_answer,
                    new.content_hash, q.tags, q.subject, q.title, q.question_kind, q.user_links)
                # This is the same question snapshot, reprojected because a dependency changed.
                q.structure = type(q.structure)()
                questions.append(q)
                keys.add(q.projection_key)
        return questions

    def begin(self, questions, pipeline_version):
        if not questions:
            raise ValueError('No questions to publish')
        questions = [q.model_copy(deep=True) for q in questions]
        first = questions[0]
        scope_tuple = (first.tenant_id, first.kb_id, first.notebook_id)
        if any((q.tenant_id, q.kb_id, q.notebook_id) != scope_tuple for q in questions):
            raise ValueError('A publication batch must belong to one tenant/library/notebook')
        if len({q.projection_key for q in questions}) != len(questions):
            raise ValueError('Duplicate questions in a publication')
        skey = stable_key(*scope_tuple)
        with self._transaction() as db:
            if db.execute('SELECT 1 FROM revoked_libraries WHERE tenant=? AND kb=?', scope_tuple[:2]).fetchone():
                raise SupersededPublication('Library visibility was revoked')
            questions = self._expand_materials(db, questions)
            signature = stable_key(pipeline_version, sorted((q.projection_key, q.content_hash, q.source_updated_at,
                q.material.source_updated_at if q.material else 0) for q in questions))
            db.execute('INSERT OR IGNORE INTO scopes(scope_key,tenant,kb,book) VALUES(?,?,?,?)', (skey, *scope_tuple))
            epoch = db.execute('SELECT epoch FROM scopes WHERE scope_key=?', (skey,)).fetchone()['epoch']
            previous = db.execute('SELECT * FROM jobs WHERE scope_key=? AND epoch=? AND signature=?',
                                  (skey, epoch, signature)).fetchone()
            if previous and previous['status'] != 'writing':
                return PublicationJob.model_validate_json(previous['payload'])
            # Reject older source snapshots when a source timestamp is available. The local
            # revision below, not this timestamp/hash, is the publication concurrency token.
            for q in questions:
                old = db.execute('SELECT updated_at FROM entries WHERE projection_key=?', (q.projection_key,)).fetchone()
                if old and q.source_updated_at and old['updated_at'] > q.source_updated_at:
                    raise SupersededPublication('An older source snapshot cannot replace the index')
            epoch += 1
            db.execute('UPDATE scopes SET epoch=? WHERE scope_key=?', (epoch, skey))
            items = []
            for q in questions:
                old = db.execute('SELECT revision FROM entries WHERE projection_key=?', (q.projection_key,)).fetchone()
                revision = (old['revision'] if old else 0) + 1
                generation = stable_key(q.projection_key, revision, epoch, q.content_hash, pipeline_version)
                db.execute('''INSERT INTO entries(projection_key,tenant,kb,book,entry_id,question_key,revision,
                    desired_generation,desired_hash,updated_at,semantic_managed) VALUES(?,?,?,?,?,?,?,?,?,?,1)
                    ON CONFLICT(projection_key) DO UPDATE SET revision=excluded.revision,
                    desired_generation=excluded.desired_generation, desired_hash=excluded.desired_hash,
                    updated_at=MAX(entries.updated_at,excluded.updated_at), semantic_managed=1''',
                    (q.projection_key, *scope_tuple, q.entry_id, q.question_key, revision, generation,
                     q.content_hash, q.source_updated_at))
                items.append(PublicationItem(snapshot=q, generation=generation, source_revision=revision))
            job = PublicationJob(job_id=str(uuid4()), tenant_id=first.tenant_id, kb_id=first.kb_id,
                                 notebook_id=first.notebook_id, epoch=epoch, items=items)
            db.execute('INSERT INTO jobs(job_id,scope_key,epoch,signature,payload,status) VALUES(?,?,?,?,?,?)',
                       (job.job_id, skey, epoch, signature, job.model_dump_json(), 'pending'))
            return job

    def is_ready(self, job):
        with self._connect() as db:
            row = db.execute('SELECT status FROM jobs WHERE job_id=?', (job.job_id,)).fetchone()
        return bool(row and row['status'] == 'ready')

    def claim(self, job):
        with self._transaction() as db:
            self._assert_current(db, job)
            result = db.execute("UPDATE jobs SET status='writing',error='' WHERE job_id=? AND status IN ('pending','failed')",
                                (job.job_id,))
            if result.rowcount != 1:
                raise SupersededPublication('Another worker is writing or has completed this publication')

    def assert_current(self, job):
        with self._connect() as db:
            self._assert_current(db, job)

    @staticmethod
    def _assert_current(db, job):
        row = db.execute('SELECT epoch FROM scopes WHERE scope_key=?',
                         (stable_key(job.tenant_id, job.kb_id, job.notebook_id),)).fetchone()
        if not row or row['epoch'] != job.epoch:
            raise SupersededPublication('Publication was superseded or deleted')
        if db.execute('SELECT 1 FROM revoked_libraries WHERE tenant=? AND kb=?', (job.tenant_id, job.kb_id)).fetchone():
            raise SupersededPublication('Library visibility was revoked')

    def activate(self, job, views_by_generation):
        with self._transaction() as db:
            self._assert_current(db, job)
            for item in job.items:
                ids = views_by_generation.get(item.generation, [])
                if not ids:
                    raise ValueError('Cannot publish a question without verified views')
                result = db.execute('''UPDATE entries SET active_generation=?,active_json=?,view_ids=?,deleted=0
                    WHERE projection_key=? AND desired_generation=? AND revision=?''',
                    (item.generation, item.snapshot.model_dump_json(), json.dumps(ids), item.snapshot.projection_key,
                     item.generation, item.source_revision))
                if result.rowcount != 1:
                    raise SupersededPublication('Question changed before activation')
                material = item.snapshot.material
                if material:
                    db.execute('INSERT INTO materials(material_key,content_hash,updated_at) VALUES(?,?,?) '
                        'ON CONFLICT(material_key) DO UPDATE SET content_hash=excluded.content_hash, '
                        'updated_at=MAX(materials.updated_at,excluded.updated_at)',
                        (material.material_key, material.content_hash, material.source_updated_at))
                    db.execute('INSERT OR IGNORE INTO material_history(material_key,content_hash) VALUES(?,?)',
                               (material.material_key, material.content_hash))
            db.execute('UPDATE jobs SET status=?,payload=?,error=? WHERE job_id=?',
                       ('ready', job.model_dump_json(), '', job.job_id))

    def fail(self, job, error, *, writing=False):
        with self._transaction() as db:
            allowed = ('pending', 'failed', 'writing') if writing else ('pending', 'failed')
            db.execute("UPDATE jobs SET status='failed',error=? WHERE job_id=? AND status IN (" +
                       ','.join('?' for _ in allowed) + ')', (type(error).__name__, job.job_id, *allowed))

    def active(self, scope):
        where, args = self._where(scope)
        with self._connect() as db:
            rows = db.execute('SELECT * FROM entries WHERE ' + where + ' AND deleted=0 AND active_generation IS NOT NULL '
                              'AND NOT EXISTS(SELECT 1 FROM revoked_libraries r WHERE r.tenant=entries.tenant AND r.kb=entries.kb)', args).fetchall()
        return [dict(row, snapshot=QuestionSnapshot.model_validate_json(row['active_json'])) for row in rows]

    def managed(self, scope):
        """Include tombstones/pending records so legacy fallback cannot resurrect them."""
        where, args = self._where(scope)
        with self._connect() as db:
            return [dict(x) for x in db.execute('SELECT tenant,kb,book,entry_id,deleted,semantic_managed FROM entries WHERE ' + where, args)]

    def visible(self, scope, question_key, generation):
        return any(r['snapshot'].question_key == question_key and r['active_generation'] == generation
                   for r in self.active(scope))

    def revoked(self, tenant_id, kb_id):
        with self._connect() as db:
            return db.execute('SELECT 1 FROM revoked_libraries WHERE tenant=? AND kb=?', (tenant_id, kb_id)).fetchone() is not None

    def revoked_ids(self, tenant_id):
        with self._connect() as db:
            return [r['kb'] for r in db.execute('SELECT kb FROM revoked_libraries WHERE tenant=?', (tenant_id,))]

    def has_history(self):
        with self._connect() as db:
            return any(db.execute('SELECT 1 FROM ' + table + ' LIMIT 1').fetchone()
                       for table in ('jobs', 'entries', 'revoked_libraries'))

    def delete(self, tenant_id, kb_id, notebook_id, entry_id):
        # A tombstone is persisted even when the question had only a legacy index.
        skey = stable_key(tenant_id, kb_id, notebook_id)
        pkey = stable_key(tenant_id, kb_id, notebook_id, entry_id)
        with self._transaction() as db:
            db.execute('INSERT OR IGNORE INTO scopes(scope_key,tenant,kb,book) VALUES(?,?,?,?)', (skey, tenant_id, kb_id, notebook_id))
            db.execute('UPDATE scopes SET epoch=epoch+1 WHERE scope_key=?', (skey,))
            db.execute('''INSERT INTO entries(projection_key,tenant,kb,book,entry_id,question_key,revision,
                desired_generation,desired_hash,deleted) VALUES(?,?,?,?,?,?,1,'deleted','',1)
                ON CONFLICT(projection_key) DO UPDATE SET revision=revision+1,desired_generation='deleted',
                deleted=1,active_generation=NULL,active_json=NULL,view_ids=NULL''',
                (pkey, tenant_id, kb_id, notebook_id, entry_id, stable_key(tenant_id, entry_id)))

    def revoke_library(self, tenant_id, kb_id):
        with self._transaction() as db:
            db.execute('INSERT OR IGNORE INTO revoked_libraries VALUES(?,?)', (tenant_id, kb_id))
            db.execute('UPDATE scopes SET epoch=epoch+1 WHERE tenant=? AND kb=?', (tenant_id, kb_id))
            db.execute('UPDATE entries SET deleted=1,active_generation=NULL,active_json=NULL,view_ids=NULL '
                       'WHERE tenant=? AND kb=?', (tenant_id, kb_id))
