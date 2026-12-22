"""Explicit opt-in: real PostgreSQL + Milvus + HTTP + authenticated stdio MCP."""
import asyncio
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path

import httpx
import uvicorn
from sqlalchemy.engine import make_url

import rag_core
from rag_service.api import create_app
from rag_service.config import Settings
from rag_service.database import Database
from rag_service.models import LoginSession, User, new_id
from rag_service.security import password_hash
from rag_service.vectors import MilvusIndex
from rag_service.worker import Worker
from service_manage import setup_checkpoints
from tests.fakes import Embedding


@unittest.skipUnless(os.getenv('RUN_SERVICE_LIVE') == '1', '需要显式启用真实服务联调')
class LiveServiceTests(unittest.TestCase):
    def test_real_http_acl_versions_and_authenticated_mcp(self):
        import psycopg
        from psycopg import sql
        from langchain_core.messages import AIMessage
        from sqlalchemy import select
        root = Path(__file__).resolve().parents[1]
        info = json.loads((root / '.service/postgres-test.json').read_text(encoding='utf-8'))
        base = make_url(info['database_url'])
        admin_dsn = base.set(drivername='postgresql').render_as_string(hide_password=False)
        schema, collection = 'verify_' + new_id(), 'rag_service_verify_' + new_id()
        with psycopg.connect(admin_dsn, autocommit=True) as connection:
            connection.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
        url = base.set(query={'options': '-csearch_path=' + schema}).render_as_string(hide_password=False)
        db_client = rag_core.milvus()
        before = list(rag_core.collection_rows(db_client, fields=['id', 'source', 'doc_hash']))
        server, server_thread = None, None
        try:
            with tempfile.TemporaryDirectory() as temp:
                listener = socket.socket()
                listener.bind(('127.0.0.1', 0))
                port = listener.getsockname()[1]
                settings = Settings(url, Path(temp) / 'files', collection=collection, environment='production',
                                    api_url=f'http://127.0.0.1:{port}')
                database = Database(settings)
                try:
                    database.initialize()
                    asyncio.run(setup_checkpoints(database))
                    with database.session() as session:
                        session.add(User(id=new_id(), username='admin', password_hash=password_hash('live-test-password-123'), superuser=True))
                finally:
                    database.close()
                app = create_app(settings, index=MilvusIndex(settings, model=Embedding()))
                from quality import QualityConfig
                app.state.chat.quality_config = QualityConfig(mode='off')  # This test uses a mock Agent model.

                class Model:
                    count = 0
                    def bind_tools(self, tools):
                        return self
                    async def ainvoke(self, messages):
                        self.count += 1
                        if self.count == 1:
                            return AIMessage('', tool_calls=[{'name': 'mcp_search_docs',
                                'args': {'question': 'Milvus', 'mode': 'bm25'}, 'id': 'live-secure-mcp'}])
                        return AIMessage('已按当前授权查询资料。')
                app.state.chat.model_factory = Model
                server = uvicorn.Server(uvicorn.Config(app, log_level='error'))
                server_thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
                server_thread.start()
                for _ in range(300):
                    if server.started:
                        break
                    time.sleep(.05)
                self.assertTrue(server.started, 'API server did not start')
                with httpx.Client(base_url=settings.api_url, timeout=180, trust_env=False) as client:
                    def login(name):
                        response = client.post('/auth/login', json={'username': name, 'password': 'live-test-password-123'})
                        response.raise_for_status()
                        return {'Authorization': 'Bearer ' + response.json()['access_token']}
                    admin = login('admin')
                    org = client.post('/organizations', headers=admin, json={'name': 'Live verification'}).json()['id']
                    ids = {}
                    for name, role in [('alice', 'editor'), ('bob', 'reader')]:
                        ids[name] = client.post('/admin/users', headers=admin, json={'username': name, 'password': 'live-test-password-123'}).json()['id']
                        client.put(f'/organizations/{org}/members/{ids[name]}', headers=admin, json={'role': role}).raise_for_status()
                    alice, bob = login('alice'), login('bob')
                    kb = client.post('/knowledge-bases', headers=alice, json={'org_id': org, 'name': 'Private knowledge'}).json()['id']
                    client.put(f'/knowledge-bases/{kb}/members/{ids["bob"]}', headers=alice, json={'role': 'reader'}).raise_for_status()
                    created = client.post(f'/knowledge-bases/{kb}/documents', headers=alice,
                        files={'file': ('private.md', 'Milvus ALICE-PRIVATE 内容。'.encode('utf-8'))}).json()
                    worker = Worker(app.state.service)
                    self.assertTrue(worker.run_once())
                    for mode in ['dense', 'bm25', 'hybrid']:
                        body = {'kb_id': kb, 'question': 'Milvus', 'mode': mode}
                        self.assertEqual(client.post('/search', headers=bob, json=body).json()['hits'], [])
                        self.assertEqual(len(client.post('/search', headers=alice, json=body).json()['hits']), 1)
                    doc = created['document']['id']
                    revision = client.get(f'/documents/{doc}/permissions', headers=alice).json()['revision']
                    client.put(f'/documents/{doc}/permissions', headers=alice,
                        json={'visibility': 'private', 'readers': [ids['bob']], 'expected_revision': revision}).raise_for_status()
                    thread = client.post('/threads', headers=bob, json={'kb_id': kb}).json()['id']
                    reply = client.post(f'/threads/{thread}/messages', headers=bob,
                        json={'question': '通过 MCP 检索 Milvus', 'kind': 'agent', 'enable_mcp': True})
                    self.assertEqual(reply.status_code, 200, reply.text)
                    self.assertEqual(reply.json()['sources'][0]['doc_id'], doc)
                    self.assertIn('ALICE-PRIVATE', reply.json()['sources'][0]['text'])
                    with app.state.database.session() as session:
                        self.assertFalse(list(session.scalars(select(LoginSession).where(LoginSession.kind == 'mcp'))))
                    revision = client.get(f'/documents/{doc}/permissions', headers=alice).json()['revision']
                    client.put(f'/documents/{doc}/permissions', headers=alice,
                        json={'visibility': 'private', 'readers': [], 'expected_revision': revision}).raise_for_status()
                    self.assertEqual(client.get(f'/threads/{thread}/turns', headers=bob).json(), [])
                    denied = client.post(f'/threads/{thread}/messages', headers=bob,
                        json={'question': '通过 MCP 再次检索 Milvus', 'kind': 'agent', 'enable_mcp': True})
                    self.assertEqual(denied.status_code, 200, denied.text)
                    self.assertEqual(denied.json()['sources'], [])
                    replacement = client.post(f'/documents/{doc}/versions', headers=alice,
                        files={'file': ('private.md', 'Milvus NEW-VERSION。'.encode('utf-8'))})
                    replacement.raise_for_status()
                    self.assertTrue(worker.run_once())
                    hits = client.post('/search', headers=alice, json={'kb_id': kb, 'question': 'Milvus', 'mode': 'bm25'}).json()['hits']
                    self.assertTrue(all('ALICE-PRIVATE' not in hit['text'] for hit in hits))
                    client.delete(f'/documents/{doc}', headers=alice).raise_for_status()
                    self.assertEqual(client.post('/search', headers=alice, json={'kb_id': kb, 'question': 'Milvus'}).json()['hits'], [])
                    worker.run_once()
                server.should_exit = True
                server_thread.join(timeout=30)
                self.assertFalse(server_thread.is_alive())
        finally:
            if server:
                server.should_exit = True
            if server_thread:
                server_thread.join(timeout=30)
            if collection.startswith('rag_service_verify_') and len(collection) == len('rag_service_verify_') + 32:
                if db_client.has_collection(collection):
                    db_client.drop_collection(collection)
            after = list(rag_core.collection_rows(db_client, fields=['id', 'source', 'doc_hash']))
            db_client.close()
            with psycopg.connect(admin_dsn, autocommit=True) as connection:
                connection.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))
            self.assertEqual(sorted(before, key=lambda r: r['id']), sorted(after, key=lambda r: r['id']))
