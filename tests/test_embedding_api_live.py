"""Explicit live test: synthetic public docs, isolated metadata and Milvus collection."""
from dataclasses import replace
import json
import os
import unittest
import uuid

from embedding_api import APIEmbedding
from rag_service.vectors import MilvusIndex
from tests import test_service as fixtures


@unittest.skipUnless(os.getenv('RUN_QWEN_MILVUS_LIVE') == '1', '需要显式启用 Qwen API 与 Milvus 联合验证')
class QwenMilvusTests(unittest.TestCase):
    def test_api_upload_acl_update_delete_and_model_identity(self):
        h = fixtures.ServiceTests(methodName='runTest')
        h.setUp()
        self.addCleanup(h.doCleanups)
        model = APIEmbedding()
        name = 'rag_qwen_verify_' + uuid.uuid4().hex[:12]
        settings = replace(h.service.settings, collection=name)
        index = MilvusIndex(settings, model=model)
        h.service.index = index
        def remove_owned_collection():
            client = index.client_factory()
            try:
                if client.has_collection(name):
                    client.drop_collection(name)
            finally:
                client.close()
        self.addCleanup(remove_owned_collection)
        created = h.upload(text='同济大学位于上海市。该合成测试资料用于验证向量检索。', visibility='private')
        self.assertTrue(h.worker.run_once())
        doc = created['document']['id']
        current = h.request('alice', 'GET', f'/knowledge-bases/{h.kb}/documents').json()[0]
        self.assertTrue(current['active_version'])
        query = {'kb_id': h.kb, 'question': '同济大学在哪个城市？', 'mode': 'dense'}
        results = h.request('alice', 'POST', '/search', query)
        h.assert_ok(results)
        self.assertIn('上海市', results.json()['hits'][0]['text'])
        self.assertEqual(h.request('bob', 'POST', '/search', query).json()['hits'], [])
        client = index.client_factory()
        try:
            description = client.describe_collection(name)
            metadata = json.loads(description['description'])
            self.assertEqual(metadata['embedding']['fingerprint'], model.fingerprint)
            self.assertEqual(metadata['embedding']['output_dimension'], model.get_sentence_embedding_dimension())
            # A configuration revision change must reject even an identically sized index.
            changed = APIEmbedding(replace(model.config, revision='different-test-revision'))
            bad = MilvusIndex(settings, model=changed)
            with self.assertRaisesRegex(ValueError, '禁止混用'):
                bad.search('同济大学', org_id=h.org, kb_id=h.kb,
                    versions=[(doc, current['active_version'], 'unused-test-run')], mode='bm25')
        finally:
            client.close()
        replacement = h.request('alice', 'POST', f'/documents/{doc}/versions',
            files={'file': ('replacement.md', '同济大学是上海高校。本次更新增加了版本标记 QWEN_UPDATED。'.encode())})
        h.assert_ok(replacement)
        self.assertTrue(h.worker.run_once())
        results = h.request('alice', 'POST', '/search', query).json()['hits']
        self.assertTrue(results)
        self.assertTrue(all('QWEN_UPDATED' in row['text'] for row in results))
        h.assert_ok(h.request('alice', 'DELETE', '/documents/' + doc))
        self.assertTrue(h.worker.run_once())
        self.assertEqual(h.request('alice', 'POST', '/search', query).json()['hits'], [])
        self.assertTrue(index.health())


if __name__ == '__main__':
    unittest.main()
