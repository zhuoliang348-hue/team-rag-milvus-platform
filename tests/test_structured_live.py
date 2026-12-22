"""Opt-in: real Milvus, private temp metadata/files, fixed fixture vectors."""
from dataclasses import replace
import hashlib
import os
import unittest
from unittest.mock import patch

import rag_core
from rag_service.vectors import MilvusIndex
from structured_ingestion import PipelineConfig
from tests import test_service as fixtures
from tests.fakes import Embedding


@unittest.skipUnless(os.getenv('RUN_PHASE2_LIVE') == '1', '需要显式启用独立结构化Milvus集合验证')
class StructuredLiveTests(unittest.TestCase):
    def setUp(self):
        self.patch = patch.dict(os.environ, {'RAG_PARSER_BACKEND': 'basic'})
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.helper = fixtures.ServiceTests(methodName='runTest')
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)
        from rag_service.models import new_id
        self.collection = 'rag_phase2_verify_' + new_id()
        self.settings = replace(self.helper.app.state.service.settings, collection=self.collection, index_profile='structured_v2')
        self.index = MilvusIndex(self.settings, model=Embedding())
        def cleanup():
            client = rag_core.milvus(timeout=10)
            try:
                if client.has_collection(self.collection):
                    client.drop_collection(self.collection)
            finally:
                client.close()
        self.addCleanup(cleanup)

    def test_retry_reuses_embeddings_and_delete_removes_private_cache(self):
        from rag_service.models import Document, DocumentVersion
        class Counting(Embedding):
            calls = 0
            def encode(self, texts, **kwargs):
                self.calls += 1
                return super().encode(texts, **kwargs)
        model = Counting()
        self.index.model = model
        h = self.helper
        h.service.index = self.index
        created = h.upload(text='# 缓存验证\n\nMilvus存储向量，PostgreSQL存储文档权限。', name='cache.md')
        self.assertTrue(h.worker.run_once())
        doc_id = created['document']['id']
        with h.db.session() as session:
            doc = session.get(Document, doc_id)
            version = session.get(DocumentVersion, doc.active_version)
            path = h.service.files.path(version.file_key)
            metadata = {k: getattr(doc, k) for k in ('id', 'org_id', 'kb_id', 'name')}
            data = {'id': version.id, 'digest': version.digest}
        count = model.calls
        with patch('structured_ingestion.parse_document', side_effect=AssertionError('should reuse cached chunks')):
            self.assertGreater(self.index.index(metadata, data, path, 'f'*32), 0)
        self.assertEqual(model.calls, count)
        self.assertTrue((path.parent / '.cache').is_dir())
        h.assert_ok(h.request('alice', 'DELETE', f'/documents/{doc_id}'))
        h.worker.run_once()
        self.assertFalse((path.parent / '.cache').exists())

    def test_parent_context_acl_version_update_and_deletion(self):
        h = self.helper
        h.app.state.service.index = self.index
        created = h.upload(text='# B70备用电池\n\n仅在备用模式启用。\n\n额定功率70kW，停机温度45摄氏度。', name='manual.md')
        h.worker.run_once()
        doc = created['document']['id']
        def search(user, mode='bm25'):
            return h.request(user, 'POST', '/search', {'kb_id': h.kb, 'question': 'B70 70kW', 'mode': mode})
        self.assertEqual(search('bob').json()['hits'], [])
        for mode in ('bm25', 'dense', 'hybrid'):
            response = h.assert_ok(search('alice', mode)).json()
            self.assertTrue(response['hits'])
            hit = response['hits'][0]
            self.assertIn('备用模式', hit['text'])
            self.assertIn('70kW', hit['matched_text'])
            self.assertEqual(hit['pipeline_id'], self.index.pipeline.pipeline_id)
            self.assertEqual(hit['doc_id'], doc)
        h.assert_ok(h.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'kb', 'readers': []}))
        self.assertTrue(search('bob').json()['hits'])
        h.assert_ok(h.request('alice', 'PUT', f'/documents/{doc}/permissions', {'visibility': 'private', 'readers': []}))
        self.assertEqual(search('bob').json()['hits'], [])
        h.assert_ok(h.request('alice', 'POST', f'/documents/{doc}/versions',
                            files={'file': ('manual.md', '# B70新版本\n\n额定功率90kW，新条件NORMAL。'.encode())}))
        h.worker.run_once()
        hits = h.assert_ok(search('alice')).json()['hits']
        self.assertTrue(hits)
        self.assertTrue(all('70kW' not in hit['text'] and '备用模式' not in hit['text'] for hit in hits))
        h.assert_ok(h.request('alice', 'DELETE', f'/documents/{doc}'))
        self.assertEqual(search('alice').json()['hits'], [])
        h.worker.run_once()
        client = rag_core.milvus(timeout=10)
        try:
            self.assertEqual(list(self.index._rows(client, f'doc_id == "{doc}"', ['parent_text'])), [])
        finally:
            client.close()

    def test_prepare_index_preserves_versions_and_switches_history_scope(self):
        from rag_service.index_upgrade import inventory, prepare_index
        h = self.helper
        created = h.upload(text='# Battery B70\n\nRated power 70kW.', visibility='kb')
        h.worker.run_once()
        before = inventory(h.app.state.database)
        snapshot = h.app.state.service.snapshot
        from rag_service.security import Actor
        actor = Actor(h.users['bob'])
        old_scope = snapshot(actor, h.kb)['fingerprint']
        report = prepare_index(h.app.state.database, self.settings, apply=True,
            manifest_path=h.root / 'upgrade.json', index=self.index)
        self.assertEqual(report['status'], 'verified')
        self.assertEqual(inventory(h.app.state.database), before)
        h.app.state.service.index = self.index
        self.assertNotEqual(snapshot(actor, h.kb)['fingerprint'], old_scope)
        result = h.assert_ok(h.request('bob', 'POST', '/search', {'kb_id': h.kb, 'question': 'B70', 'mode': 'bm25'})).json()
        self.assertEqual(result['hits'][0]['version_id'], before[0]['version']['id'])
        self.index.pipeline = PipelineConfig(child_tokens=100)
        with self.assertRaises(ValueError):
            self.index.search('B70', org_id=before[0]['doc']['org_id'], kb_id=h.kb,
                              versions=[(before[0]['doc']['id'], before[0]['version']['id'], before[0]['version']['run_id'])], mode='bm25')
