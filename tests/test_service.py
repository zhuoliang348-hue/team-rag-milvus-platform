import asyncio
import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from rag_service.api import create_app
from rag_service.chat import ChatService
from quality import QualityConfig
from rag_service.config import Settings
from rag_service.models import (ChatThread, DocumentVersion, Job, KBMember, KnowledgeBase,
                                LoginSession, Membership, User, new_id)
from rag_service.security import PASSWORDS, Actor, ServiceError, password_hash
from rag_service.worker import Worker

PASSWORD = 'safe-test-password-123'
HASH = password_hash(PASSWORD)


class FakeIndex:
    def __init__(self):
        self.rows = []
        self.calls = []
        self.fail = False
        self.hook = None
        self.corrupt = None

    def index(self, doc, version, path, run_id, *, checkpoint=lambda: None):
        checkpoint()
        if self.fail:
            raise RuntimeError('simulated backend failure')
        self.rows.append({'org_id': doc['org_id'], 'kb_id': doc['kb_id'], 'doc_id': doc['id'],
            'version_id': version['id'], 'run_id': run_id, 'text': path.read_text(encoding='utf-8'),
            'source': doc['name'], 'page': 0, 'score': 1.0, 'score_kind': 'BM25'})
        if self.hook:
            self.hook()
        checkpoint()
        return 1

    def search(self, question, **kwargs):
        self.calls.append(kwargs)
        if self.corrupt:
            return [dict(self.corrupt)]
        allowed = set(kwargs['versions'])
        return [dict(row) for row in self.rows if row['org_id'] == kwargs['org_id'] and row['kb_id'] == kwargs['kb_id']
                and (row['doc_id'], row['version_id'], row['run_id']) in allowed][:kwargs['k']]

    def delete_run(self, doc_id, run_id):
        self.rows[:] = [r for r in self.rows if (r['doc_id'], r['run_id']) != (doc_id, run_id)]

    def delete_document(self, doc):
        self.rows[:] = [r for r in self.rows if r['doc_id'] != doc['id']]

    def copy_legacy(self, doc, version, rows, run_id):
        if self.fail:
            raise RuntimeError('simulated migration interruption')
        self.delete_run(doc['id'], run_id)
        for row in rows:
            self.rows.append({'org_id': doc['org_id'], 'kb_id': doc['kb_id'], 'doc_id': doc['id'],
                'version_id': version['id'], 'run_id': run_id, 'text': row['text'],
                'source': doc['name'], 'page': row['page'], 'score': 1.0, 'score_kind': 'BM25'})
        return len(rows)


class ServiceTests(unittest.TestCase):
    def settings_for(self, root):
        if os.getenv('RUN_SERVICE_POSTGRES') != '1':
            return Settings('sqlite:///' + str(root / 'metadata.db'), root / 'files', collection='rag_service_test')
        import psycopg
        from psycopg import sql
        from sqlalchemy.engine import make_url
        from service_manage import setup_checkpoints
        from rag_service.database import Database
        info = json.loads((Path(__file__).resolve().parents[1] / '.service/postgres-test.json').read_text(encoding='utf-8'))
        base = make_url(info['database_url'])
        connection = base.set(drivername='postgresql').render_as_string(hide_password=False)
        schema = 'verify_' + new_id()
        with psycopg.connect(connection, autocommit=True) as client:
            client.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        def cleanup():
            with psycopg.connect(connection, autocommit=True) as client:
                client.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
        self.addCleanup(cleanup)
        url = base.set(query={'options': '-csearch_path=' + schema}).render_as_string(hide_password=False)
        settings = Settings(url, root / 'files', collection='rag_service_test', environment='production')
        db = Database(settings)
        try:
            db.initialize()
            asyncio.run(setup_checkpoints(db))
        finally:
            db.close()
        return settings

    def setUp(self):
        from unittest.mock import patch
        # Production uses a separate worker. TestClient fixtures intentionally
        # execute inline unless a queue-specific test explicitly overrides it.
        execution = patch.dict(os.environ, {'SERVICE_CHAT_EXECUTION': 'inline'})
        execution.start()
        self.addCleanup(execution.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        settings = self.settings_for(self.root)
        self.index = FakeIndex()
        self.answer_calls = []

        def answer(question, hits, **kwargs):
            self.answer_calls.append(hits)
            return ' '.join(h['text'] for h in hits) + ('[1]' if hits else '资料不足')
        self.app = create_app(settings, index=self.index,
            chat_factory=lambda service: ChatService(service, answerer=answer, rewrite_factory=lambda: None,
                                                     quality_config=QualityConfig(mode='off')))
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.addCleanup(lambda: self.client.__exit__(None, None, None))
        self.service = self.app.state.service
        self.db = self.app.state.database
        self.worker = Worker(self.service)
        self.users, self.tokens = {}, {}
        with self.db.session() as session:
            for name in ['admin', 'alice', 'bob', 'outsider']:
                user = User(id=new_id(), username=name, password_hash=HASH, superuser=name == 'admin')
                self.users[name] = user.id
                session.add(user)
        for name in self.users:
            response = self.client.post('/auth/login', json={'username': name, 'password': PASSWORD})
            self.assertEqual(response.status_code, 200, response.text)
            self.tokens[name] = response.json()['access_token']
        self.org = self.request('admin', 'POST', '/organizations', {'name': 'Team'}).json()['id']
        for name, role in [('alice', 'editor'), ('bob', 'reader')]:
            self.assert_ok(self.request('admin', 'PUT', f'/organizations/{self.org}/members/{self.users[name]}', {'role': role}))
        self.kb = self.request('alice', 'POST', '/knowledge-bases', {'org_id': self.org, 'name': 'Team KB'}).json()['id']
        self.assert_ok(self.request('alice', 'PUT', f'/knowledge-bases/{self.kb}/members/{self.users["bob"]}', {'role': 'reader'}))

    def assert_ok(self, response):
        self.assertLess(response.status_code, 300, response.text)
        return response

    def request(self, name, method, path, body=None, **kwargs):
        headers = {'Authorization': 'Bearer ' + self.tokens[name]}
        if method == 'PUT' and path.endswith('/permissions') and body is not None and 'expected_revision' not in body:
            current = self.client.get(path, headers=headers)
            body = {**body, 'expected_revision': current.json().get('revision', 1)}
        if body is not None:
            kwargs['json'] = body
        return self.client.request(method, path, headers=headers, **kwargs)

    def upload(self, *, text='private secret', visibility='private', name='note.md'):
        response = self.request('alice', 'POST', f'/knowledge-bases/{self.kb}/documents',
            files={'file': (name, text.encode(), 'text/markdown')}, data={'visibility': visibility})
        return self.assert_ok(response).json()

    def search(self, name='bob', mode='bm25'):
        return self.request(name, 'POST', '/search', {'kb_id': self.kb, 'question': 'secret', 'mode': mode})

    def test_login_logout_expiry_and_forged_identity(self):
        self.assertEqual(self.client.get('/knowledge-bases').status_code, 401)
        self.assertEqual(self.client.post('/auth/login', json={'username': 'alice', 'password': 'wrong'}).status_code, 401)
        self.assertEqual(self.request('bob', 'POST', '/search', {'kb_id': self.kb, 'question': 'x', 'user_id': self.users['alice']}).status_code, 422)
        self.assert_ok(self.request('bob', 'POST', '/auth/logout'))
        self.assertEqual(self.request('bob', 'GET', '/auth/me').status_code, 401)
        with self.db.session() as session:
            row = session.get(LoginSession, hashlib.sha256(self.tokens['alice'].encode()).hexdigest())
            row.expires_at = time.time() - 1
        self.assertEqual(self.request('alice', 'GET', '/auth/me').status_code, 401)

    def test_private_document_is_filtered_before_all_search_modes(self):
        self.upload()
        self.worker.run_once()
        for mode in ['dense', 'bm25', 'hybrid']:
            self.assertEqual(self.search('bob', mode).json()['hits'], [])
            self.assertEqual(len(self.search('alice', mode).json()['hits']), 1)
        self.assertEqual(len(self.index.calls), 3)
        self.assertEqual(self.request('outsider', 'GET', f'/knowledge-bases/{self.kb}/documents').status_code, 404)

    def test_sharing_download_revocation_and_reader_write_denial(self):
        created = self.upload()
        self.worker.run_once()
        doc = created['document']['id']
        self.assertEqual(self.request('bob', 'GET', f'/documents/{doc}/download').status_code, 404)
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'private', 'readers': [self.users['bob']]}))
        self.assertIn('private secret', self.request('bob', 'GET', f'/documents/{doc}/download').text)
        self.assertEqual(len(self.search().json()['hits']), 1)
        self.assertEqual(self.request('bob', 'DELETE', f'/documents/{doc}').status_code, 403)
        self.assertEqual(self.request('bob', 'POST', f'/documents/{doc}/versions', files={'file': ('note.md', b'bad')}).status_code, 403)
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'private', 'readers': []}))
        self.assertEqual(self.search().json()['hits'], [])
        self.assertEqual(self.request('bob', 'GET', f'/documents/{doc}/download').status_code, 404)

    def test_update_switches_only_after_complete_and_failure_keeps_old_version(self):
        created = self.upload(text='old version', visibility='kb')
        self.worker.run_once()
        doc = created['document']['id']
        job = self.request('alice', 'POST', f'/documents/{doc}/versions', files={'file': ('new.md', b'new version')}).json()['job']['id']
        self.assertEqual(self.search().json()['hits'][0]['text'], 'old version')
        self.index.fail = True
        self.worker.run_once()
        self.assertEqual(self.search().json()['hits'][0]['text'], 'old version')
        self.assertEqual(self.request('alice', 'GET', f'/jobs/{job}').json()['state'], 'failed')
        self.index.fail = False
        self.assert_ok(self.request('alice', 'POST', f'/jobs/{job}/retry'))
        self.worker.run_once()
        self.assertEqual(self.search().json()['hits'][0]['text'], 'new version')
        self.assertEqual(len(self.index.rows), 1)

    def test_delete_revokes_read_before_background_cleanup(self):
        created = self.upload(visibility='kb')
        self.worker.run_once()
        doc = created['document']['id']
        self.assert_ok(self.request('alice', 'DELETE', f'/documents/{doc}'))
        self.assertTrue(self.index.rows)
        self.assertEqual(self.search().json()['hits'], [])
        self.assertEqual(self.request('alice', 'GET', f'/documents/{doc}/download').status_code, 404)
        self.worker.run_once()
        self.assertFalse(self.index.rows)

    def test_expired_job_lease_is_recovered(self):
        created = self.upload()
        with self.db.session() as session:
            job = session.get(Job, created['job']['id'])
            job.state, job.lease_until, job.lease_owner = 'running', time.time() - 1, new_id()
        self.assertTrue(self.worker.run_once())
        self.assertEqual(self.request('alice', 'GET', '/jobs/' + created['job']['id']).json()['state'], 'succeeded')

    def test_revocation_while_indexing_prevents_publication(self):
        created = self.upload()
        def revoke():
            self.request('admin', 'DELETE', f'/organizations/{self.org}/members/{self.users["alice"]}')
        self.index.hook = revoke
        self.worker.run_once()
        with self.db.session() as session:
            job = session.get(Job, created['job']['id'])
            self.assertEqual(job.state, 'failed')
        self.assertFalse(self.index.rows)

    def test_backend_corruption_fails_closed(self):
        self.upload(visibility='kb')
        self.worker.run_once()
        self.index.corrupt = {**self.index.rows[0], 'doc_id': new_id()}
        self.assertEqual(self.search().status_code, 503)

    def test_chat_history_and_context_are_reset_after_revocation(self):
        created = self.upload(visibility='kb')
        self.worker.run_once()
        doc = created['document']['id']
        thread = self.request('bob', 'POST', '/threads', {'kb_id': self.kb}).json()['id']
        first = self.request('bob', 'POST', f'/threads/{thread}/messages', {'question': 'secret', 'mode': 'bm25'})
        self.assert_ok(first)
        self.assertIn('private secret', first.json()['answer'])
        self.assertEqual(self.request('alice', 'GET', f'/threads/{thread}/turns').status_code, 404)
        self.assertTrue(self.request('bob', 'GET', f'/threads/{thread}/turns').json())
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'private', 'readers': []}))
        self.assertEqual(self.request('bob', 'GET', f'/threads/{thread}/turns').json(), [])
        second = self.request('bob', 'POST', f'/threads/{thread}/messages', {'question': '那它呢', 'mode': 'bm25'})
        self.assert_ok(second)
        self.assertNotIn('private secret', second.json()['answer'])
        self.assertEqual(second.json()['sources'], [])

    def test_guarded_chat_refuses_irrelevant_evidence_and_records_trace(self):
        from quality import Assessment
        self.upload(visibility='kb')
        self.worker.run_once()
        class Insufficient:
            def assess(self, *args):
                return Assessment(sufficient=False, evidence_ids=[], retry_query='different scoped search')
        self.app.state.chat.quality_config = QualityConfig()
        self.app.state.chat.judge = Insufficient()
        thread = self.request('bob', 'POST', '/threads', {'kb_id': self.kb}).json()['id']
        result = self.assert_ok(self.request('bob', 'POST', f'/threads/{thread}/messages', {'question': '价格是多少？'})).json()
        self.assertEqual(result['quality']['status'], 'refused')
        self.assertEqual(result['quality']['retrieval_attempts'], 2)
        self.assertEqual(self.answer_calls, [])
        self.assertTrue(result['trace']['trace_id'])
        self.assertTrue(all(call['kb_id'] == self.kb and call['versions'] for call in self.index.calls))
        saved = self.request('bob', 'GET', f'/threads/{thread}/turns').json()
        self.assertEqual(saved[0]['quality']['status'], 'refused')

    def test_permission_revoked_between_retries_discards_result(self):
        from quality import Assessment
        created = self.upload(visibility='kb')
        self.worker.run_once()
        doc = created['document']['id']
        owner = self
        class Revoke:
            calls = 0
            def assess(self, *args):
                self.calls += 1
                if self.calls == 1:
                    owner.assert_ok(owner.request('alice', 'PUT', f'/documents/{doc}/permissions',
                                                  {'visibility': 'private', 'readers': []}))
                return Assessment(sufficient=False, evidence_ids=[], retry_query='retry after revocation')
        self.app.state.chat.quality_config = QualityConfig()
        self.app.state.chat.judge = Revoke()
        thread = self.request('bob', 'POST', '/threads', {'kb_id': self.kb}).json()['id']
        response = self.request('bob', 'POST', f'/threads/{thread}/messages', {'question': 'private secret'})
        self.assertEqual(response.status_code, 409)
        self.assertNotIn('private secret', response.text)
        self.assertEqual(self.answer_calls, [])

    def test_staged_search_rejects_invalid_limits(self):
        result = self.request('bob', 'POST', '/search', {'kb_id': self.kb, 'question': 'x',
                                                       'top_k': 4, 'recall_k': 3})
        self.assertEqual(result.status_code, 422)
        from unittest.mock import patch
        with patch.dict(os.environ, {'RAG_RECALL_K': '20'}):
            result = self.request('bob', 'POST', '/search', {'kb_id': self.kb, 'question': 'x',
                                                           'rerank_k': 21})
            self.assertEqual(result.status_code, 422)

    def test_scoped_api_tokens_cannot_write_or_change_identity(self):
        token = self.request('bob', 'POST', '/tokens', {'scopes': ['knowledge:read'], 'kb_id': self.kb}).json()['access_token']
        self.tokens['api'] = token
        self.assert_ok(self.request('api', 'GET', '/knowledge-bases'))
        self.assertEqual(self.request('api', 'POST', '/tokens', {'scopes': ['documents:write']}).status_code, 403)
        self.assertEqual(self.request('api', 'POST', f'/knowledge-bases/{self.kb}/documents', files={'file': ('a.md', b'bad')}).status_code, 403)
        self.assertEqual(self.request('api', 'POST', '/threads', {'kb_id': self.kb}).status_code, 403)
        self.assert_ok(self.request('admin', 'PUT', f'/admin/users/{self.users["bob"]}/status', {'active': False}))
        self.assertEqual(self.request('api', 'GET', '/knowledge-bases').status_code, 401)

    def test_login_rate_limit_and_audit(self):
        results = [self.client.post('/auth/login', json={'username': 'alice', 'password': 'wrong'}).status_code for _ in range(6)]
        self.assertIn(429, results)
        self.assertEqual(self.request('bob', 'GET', '/admin/audit').status_code, 403)
        records = self.request('admin', 'GET', '/admin/audit').json()
        self.assertTrue(any(row['action'] == 'login.failed' for row in records))
        self.assertNotIn(PASSWORD, str(records))

    def test_admin_machine_token_can_upload_but_cannot_administer_permissions(self):
        token = self.request('admin', 'POST', '/tokens',
            {'scopes': ['knowledge:read', 'documents:write'], 'kb_id': self.kb}).json()['access_token']
        self.tokens['machine'] = token
        uploaded = self.assert_ok(self.request('machine', 'POST', f'/knowledge-bases/{self.kb}/documents',
            files={'file': ('machine.md', b'synthetic machine content')})).json()
        doc = uploaded['document']['id']
        target = self.users['bob']
        denied = [
            ('POST', '/knowledge-bases', {'org_id': self.org, 'name': 'Out of scope'}),
            ('GET', f'/organizations/{self.org}/members', None),
            ('POST', f'/organizations/{self.org}/members', {'username': 'bob', 'role': 'admin'}),
            ('PUT', f'/organizations/{self.org}/members/{target}', {'role': 'admin'}),
            ('DELETE', f'/organizations/{self.org}/members/{target}', None),
            ('GET', f'/knowledge-bases/{self.kb}/members', None),
            ('PUT', f'/knowledge-bases/{self.kb}/members/{target}', {'role': 'admin'}),
            ('DELETE', f'/knowledge-bases/{self.kb}/members/{target}', None),
            ('GET', f'/documents/{doc}/permissions', None),
            ('PUT', f'/documents/{doc}/permissions',
             {'visibility': 'kb', 'readers': [], 'expected_revision': 1}),
        ]
        for method, path, body in denied:
            with self.subTest(method=method, path=path):
                self.assertEqual(self.request('machine', method, path, body).status_code, 403)
        members = self.request('admin', 'GET', f'/organizations/{self.org}/members').json()
        self.assertEqual(next(row['role'] for row in members if row['user_id'] == target), 'reader')

    def test_no_password_hash_or_raw_token_is_exposed_in_user_list(self):
        content = self.request('admin', 'GET', '/admin/users').text
        self.assertNotIn('argon2', content)
        self.assertNotIn(self.tokens['bob'], content)
        self.assertEqual(self.request('bob', 'GET', '/admin/users').status_code, 403)

    def test_removing_and_readding_member_does_not_restore_old_private_grant(self):
        created = self.upload()
        self.worker.run_once()
        doc = created['document']['id']
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'private', 'readers': [self.users['bob']]}))
        self.assert_ok(self.request('alice', 'DELETE', f'/knowledge-bases/{self.kb}/members/{self.users["bob"]}'))
        self.assert_ok(self.request('alice', 'PUT', f'/knowledge-bases/{self.kb}/members/{self.users["bob"]}', {'role': 'reader'}))
        self.assertEqual(self.search().json()['hits'], [])

    def test_token_scope_is_enforced_even_for_another_accessible_kb(self):
        other = self.request('admin', 'POST', '/knowledge-bases', {'org_id': self.org, 'name': 'Other'}).json()['id']
        self.assert_ok(self.request('admin', 'PUT', f'/knowledge-bases/{other}/members/{self.users["bob"]}', {'role': 'reader'}))
        raw = self.request('bob', 'POST', '/tokens', {'scopes': ['knowledge:read'], 'kb_id': self.kb}).json()['access_token']
        self.tokens['api'] = raw
        self.assertEqual([kb['id'] for kb in self.request('api', 'GET', '/knowledge-bases').json()], [self.kb])
        self.assertEqual(self.request('api', 'POST', '/search', {'kb_id': other, 'question': 'x'}).status_code, 404)

    def test_parallel_workers_claim_each_job_at_most_once(self):
        from concurrent.futures import ThreadPoolExecutor
        for i in range(5):
            self.upload(text=f'doc {i}')
        def claim_many():
            return [Worker(self.service).claim() for _ in range(5)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(lambda _: claim_many(), range(3)))
        ids = [job['id'] for group in results for job in group if job and 'id' in job]
        self.assertEqual(len(ids), 5)
        self.assertEqual(len(set(ids)), 5)

    def test_stale_worker_cannot_publish_after_lease_changes(self):
        created = self.upload()
        def steal():
            with self.db.session() as session:
                job = session.get(Job, created['job']['id'])
                job.lease_owner, job.lease_until = new_id(), time.time() + 180
        self.index.hook = steal
        self.worker.run_once()
        self.assertFalse(self.index.rows)
        self.assertEqual(self.search('alice').json()['hits'], [])

    def test_agent_checkpoint_and_preference_store_use_verified_user(self):
        from langchain_core.messages import AIMessage
        from rag_service.models import Preference
        observed = []
        class Model:
            def bind_tools(self, tools):
                return self
            async def ainvoke(self, messages):
                observed.append(messages)
                return AIMessage('根据本轮材料作答。')
        self.app.state.chat.model_factory = Model
        created = self.upload(text='ALICE-CONFIDENTIAL-2026', visibility='kb')
        self.worker.run_once()
        thread = self.request('bob', 'POST', '/threads', {'kb_id': self.kb}).json()['id']
        self.assert_ok(self.request('bob', 'POST', f'/threads/{thread}/messages', {'question': '知识库内容是什么？', 'kind': 'agent'}))
        self.assertIn('ALICE-CONFIDENTIAL-2026', str([m.content for m in observed[-1]]))
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{created["document"]["id"]}/permissions', {'visibility': 'private', 'readers': []}))
        self.assert_ok(self.request('bob', 'POST', f'/threads/{thread}/messages', {'question': '那它呢？', 'kind': 'agent'}))
        self.assertNotIn('ALICE-CONFIDENTIAL-2026', str([m.content for m in observed[-1]]))

    def test_authenticated_mcp_uses_the_same_acl(self):
        from fastmcp import Client
        from secure_mcp_server import create_server
        self.upload()
        self.worker.run_once()
        parent = self
        class BoundClient:
            def request(self, method, path, **kwargs):
                response = parent.request('bob', method, path, **kwargs)
                response.raise_for_status()
                return response
        server = create_server(BoundClient(), kb_id=self.kb)
        async def run():
            async with Client(server) as client:
                output = await client.call_tool('mcp_search_docs', {'question': 'secret', 'mode': 'bm25'})
                return output.structured_content
        self.assertEqual(asyncio.run(run())['hits'], [])

    def test_stale_permission_revision_cannot_overwrite_new_sharing(self):
        created = self.upload()
        doc = created['document']['id']
        revision = self.request('alice', 'GET', f'/documents/{doc}/permissions').json()['revision']
        body = {'visibility': 'kb', 'readers': [], 'expected_revision': revision}
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{doc}/permissions', body))
        self.assertEqual(self.request('alice', 'PUT', f'/documents/{doc}/permissions', body).status_code, 409)

    def test_legacy_migration_is_private_idempotent_and_restartable(self):
        from rag_service.migration import import_legacy
        rows = [{'id': 1, 'source': 'missing.md', 'doc_hash': 'a' * 64, 'text': 'legacy secret',
                 'page': 0, 'chunk_index': 0, 'dense': [0.1] * 512}]
        preview = import_legacy(self.db, owner='admin', kb_id=self.kb, source_rows=rows, index=self.index)
        self.assertEqual(preview['documents'], 1)
        self.assertEqual(self.index.rows, [])
        self.index.fail = True
        with self.assertRaises(RuntimeError):
            import_legacy(self.db, owner='admin', kb_id=self.kb, source_rows=rows, index=self.index, apply=True)
        self.assertEqual(self.search('bob').json()['hits'], [])
        self.index.fail = False
        done = import_legacy(self.db, owner='admin', kb_id=self.kb, source_rows=rows, index=self.index, apply=True)
        self.assertEqual(done['imported'], 1)
        again = import_legacy(self.db, owner='admin', kb_id=self.kb, source_rows=rows, index=self.index, apply=True)
        self.assertEqual(again['skipped'], 1)
        self.assertEqual(self.search('bob').json()['hits'], [])
        self.assertEqual(len(self.search('admin').json()['hits']), 1)

    def test_offline_rebuild_into_new_collection_preserves_document_acl(self):
        from dataclasses import replace
        from rag_service.recovery import rebuild
        self.upload(visibility='private')
        self.worker.run_once()
        settings = replace(self.db.settings, collection='rag_secure_restore_test')
        self.assertTrue(rebuild(self.db, settings, index=self.index)['preview'])
        rebuilt = FakeIndex()
        result = rebuild(self.db, settings, index=rebuilt, apply=True, invalidate_sessions=True)
        self.assertFalse(result['failed_jobs'])
        self.assertTrue(rebuilt.rows)
        self.assertEqual(self.request('alice', 'GET', '/auth/me').status_code, 401)
        with self.db.session() as session:
            self.assertEqual(list(session.scalars(select(LoginSession))), [])

    def test_streamed_oversized_body_is_rejected(self):
        response = self.client.post('/auth/login', content=iter([b' ' * (1024 * 1024 + 1)]),
                                    headers={'Content-Type': 'application/json'})
        self.assertIn(response.status_code, (400, 413))

    def test_evaluation_uses_only_authorized_documents(self):
        self.upload()
        self.worker.run_once()
        body = {'cases': [{'id': 'private', 'question': 'secret', 'relevant_sources': []}], 'mode': 'bm25'}
        response = self.request('bob', 'POST', f'/knowledge-bases/{self.kb}/evaluate', body)
        self.assert_ok(response)
        self.assertEqual(response.json()['cases'][0]['sources'], [])

    def test_public_evaluation_does_not_expose_provider_exception_details(self):
        from unittest.mock import patch
        marker = 'PRIVATE-PROVIDER-CREDENTIAL-MARKER'
        body = {'cases': [{'id': 'failure', 'question': 'secret', 'relevant_sources': []}]}
        with patch.object(self.service, 'search', side_effect=RuntimeError(marker)):
            response = self.request('bob', 'POST', f'/knowledge-bases/{self.kb}/evaluate', body)
        self.assert_ok(response)
        self.assertEqual(response.json()['error_count'], 1)
        self.assertNotIn(marker, response.text)

    def test_mcp_child_token_is_revoked_when_parent_session_logs_out(self):
        from rag_service.security import issue_token
        parent = hashlib.sha256(self.tokens['bob'].encode()).hexdigest()
        with self.db.session() as session:
            token = issue_token(session, session.get(User, self.users['bob']), seconds=900,
                                kind='mcp', scopes=['knowledge:read'], kb_id=self.kb, parent_hash=parent)
        self.tokens['child'] = token
        self.assert_ok(self.request('child', 'GET', '/knowledge-bases'))
        self.assert_ok(self.request('bob', 'POST', '/auth/logout'))
        self.assertEqual(self.request('child', 'GET', '/knowledge-bases').status_code, 401)

    def test_tool_saved_preferences_cannot_restore_revoked_document_content(self):
        from rag_service.chat import PreferenceStore
        created = self.upload(visibility='kb')
        self.worker.run_once()
        actor = Actor(self.users['bob'])
        snapshot = self.service.snapshot(actor, self.kb)
        store = PreferenceStore(self.service, actor, snapshot)
        ns = ('user_preferences', actor.user_id)
        store.put(ns, 'language', {'value': 'PRIVATE-SOURCE-DATA'})
        self.assertIsNotNone(store.get(ns, 'language'))
        doc = created['document']['id']
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'private', 'readers': []}))
        with self.assertRaises(ServiceError):
            store.search(ns)
        fresh = PreferenceStore(self.service, actor, self.service.snapshot(actor, self.kb))
        self.assertIsNone(fresh.get(ns, 'language'))

    def test_agent_checkpoint_context_is_bounded_but_turn_history_is_preserved(self):
        from langchain_core.messages import AIMessage
        class Model:
            def bind_tools(self, tools):
                return self
            async def ainvoke(self, messages):
                return AIMessage('ok')
        self.app.state.chat.model_factory = Model
        thread = self.request('bob', 'POST', '/threads', {'kb_id': self.kb}).json()['id']
        for i in range(9):
            self.assert_ok(self.request('bob', 'POST', f'/threads/{thread}/messages', {'question': f'问题 {i}', 'kind': 'agent'}))
        self.assertEqual(len(self.request('bob', 'GET', f'/threads/{thread}/turns').json()), 9)
        with self.db.session() as session:
            row = session.get(ChatThread, thread)
            key = f'service:{self.users["bob"]}:{thread}:{row.generation}:{row.checkpoint_epoch}'
        async def check():
            async with self.app.state.chat.checkpointer() as saver:
                item = await saver.aget_tuple({'configurable': {'thread_id': key}})
                return item.checkpoint['channel_values']['messages']
        self.assertLessEqual(len(asyncio.run(check())), 14)

    def test_download_ticket_is_single_use_and_concurrent_redemption_is_atomic(self):
        from concurrent.futures import ThreadPoolExecutor
        created = self.upload(visibility='kb')
        self.worker.run_once()
        doc = created['document']['id']
        path = self.request('bob', 'POST', f'/documents/{doc}/download-ticket').json()['url_path']
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _: self.client.get(path), range(2)))
        self.assertEqual(sorted(r.status_code for r in responses), [200, 404])
        self.assertIn('private secret', next(r for r in responses if r.status_code == 200).text)
        self.assertEqual(self.client.get(path).status_code, 404)

    def test_download_ticket_rechecks_permission_and_parent_session(self):
        created = self.upload(visibility='kb')
        self.worker.run_once()
        doc = created['document']['id']
        path = self.request('bob', 'POST', f'/documents/{doc}/download-ticket').json()['url_path']
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'private', 'readers': []}))
        self.assertEqual(self.client.get(path).status_code, 404)
        path = self.request('alice', 'POST', f'/documents/{doc}/download-ticket').json()['url_path']
        self.assert_ok(self.request('alice', 'POST', '/auth/logout'))
        self.assertEqual(self.client.get(path).status_code, 401)

    def test_download_ticket_rejects_old_versions_and_expiry(self):
        from rag_service.models import DownloadTicket
        created = self.upload()
        self.worker.run_once()
        doc = created['document']['id']
        path = self.request('alice', 'POST', f'/documents/{doc}/download-ticket').json()['url_path']
        self.assert_ok(self.request('alice', 'POST', f'/documents/{doc}/versions', files={'file': ('note.md', b'new version')}))
        self.worker.run_once()
        self.assertEqual(self.client.get(path).status_code, 409)
        path = self.request('alice', 'POST', f'/documents/{doc}/download-ticket').json()['url_path']
        with self.db.session() as session:
            ticket = session.get(DownloadTicket, hashlib.sha256(path.rsplit('/', 1)[-1].encode()).hexdigest())
            ticket.expires_at = time.time() - 1
        self.assertEqual(self.client.get(path).status_code, 404)

    def test_export_download_is_owner_scoped_and_revoked_with_document_access(self):
        created = self.upload(visibility='kb')
        self.worker.run_once()
        body = {'cases': [{'id': 'x', 'question': 'secret', 'relevant_sources': ['note.md']}], 'mode': 'bm25'}
        report = self.request('bob', 'POST', f'/knowledge-bases/{self.kb}/evaluate', body).json()
        export_id = report['export_id']
        self.assertEqual(self.request('alice', 'POST', f'/exports/{export_id}/download-ticket').status_code, 404)
        path = self.request('bob', 'POST', f'/exports/{export_id}/download-ticket').json()['url_path']
        doc = created['document']['id']
        self.assert_ok(self.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'private', 'readers': []}))
        self.assertEqual(self.client.get(path).status_code, 409)

    def test_download_capability_is_not_written_to_audit(self):
        marker = 'not-a-real-ticket-UNIQUE-MARKER'
        self.assertEqual(self.client.get('/downloads/' + marker).status_code, 404)
        records = self.request('admin', 'GET', '/admin/audit').text
        self.assertNotIn(marker, records)
        self.assertIn('redacted', records)

    def test_password_reset_during_login_does_not_issue_old_password_session(self):
        from unittest.mock import patch
        from sqlalchemy import delete
        def reset_during_verification(password, hashed):
            with self.db.session() as session:
                session.get(User, self.users['bob']).password_hash = password_hash('new-password-after-reset-123')
                session.execute(delete(LoginSession).where(LoginSession.user_id == self.users['bob']))
            return True
        with patch('rag_service.api.verify_password', side_effect=reset_during_verification):
            response = self.client.post('/auth/login', json={'username': 'bob', 'password': PASSWORD})
        self.assertEqual(response.status_code, 401)

    def test_password_change_revokes_all_sessions_and_accepts_only_new_password(self):
        response = self.request('bob', 'POST', '/auth/password', {'old_password': PASSWORD,
            'new_password': 'replacement-password-safe-123'})
        self.assert_ok(response)
        self.assertEqual(self.request('bob', 'GET', '/auth/me').status_code, 401)
        self.assertEqual(self.client.post('/auth/login', json={'username': 'bob', 'password': PASSWORD}).status_code, 401)
        self.assertEqual(self.client.post('/auth/login', json={'username': 'bob', 'password': 'replacement-password-safe-123'}).status_code, 200)
