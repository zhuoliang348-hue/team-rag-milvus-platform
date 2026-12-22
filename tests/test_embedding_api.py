from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
import numpy as np
from openai import OpenAI
from embedding_api import APIEmbedding, EmbeddingConfig, EmbeddingError, check_collection


class EmbeddingAPITests(unittest.TestCase):
    def adapter(self, handler=None, *, config=None):
        self.requests = []
        def handle(request):
            body = json.loads(request.content)
            self.requests.append((request, body))
            if handler:
                return handler(request, body)
            return httpx.Response(200, json={'object': 'list', 'model': 'Qwen3-Embedding',
                'data': [{'index': i, 'embedding': [3., 4.], 'object': 'embedding'} for i in range(len(body['input']))],
                'usage': {'prompt_tokens': 5, 'total_tokens': 5}})
        cfg = config or EmbeddingConfig(api_key='synthetic-private-key')
        return APIEmbedding(cfg, client_factory=lambda: OpenAI(api_key=cfg.api_key, base_url=cfg.base_url,
            max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handle))))

    def test_template_normalization_query_instruction_and_document_encoding(self):
        model = self.adapter()
        values = model.encode_documents(['第一段', '第二段'])
        self.assertTrue(np.allclose(values, [[.6, .8], [.6, .8]]))
        self.assertEqual(self.requests[0][1], {'model': 'Qwen3-Embedding', 'input': ['第一段', '第二段'], 'encoding_format': 'float'})
        self.assertEqual(self.requests[0][0].url, 'https://agi.tongji.edu.cn/v1/embeddings')
        model.encode_query('如何使用？')
        text = self.requests[-1][1]['input'][0]
        self.assertTrue(text.startswith('Instruct: '))
        self.assertTrue(text.endswith('\nQuery: 如何使用？'))
        self.assertNotIn('为这个句子', text)

    def test_auto_dimension_and_batches(self):
        model = self.adapter(config=EmbeddingConfig(api_key='test', batch_size=2))
        self.assertEqual(model.get_sentence_embedding_dimension(), 2)
        model.encode_documents(['a', 'b', 'c', 'd', 'e'], batch_size=16)
        self.assertEqual([len(body['input']) for _, body in self.requests], [1, 2, 2, 1])
        self.assertEqual(model.get_sentence_embedding_dimension(), 2)
        self.assertEqual(len(self.requests), 4)

    def test_reorders_response_and_checks_expected_dimension_without_sending_extra_parameter(self):
        model = self.adapter(lambda *a: httpx.Response(200, json={'model': 'q', 'data': [
            {'index': 1, 'embedding': [0, 1]}, {'index': 0, 'embedding': [1, 0]}]}),
            config=EmbeddingConfig(api_key='test', dimensions=2))
        self.assertEqual(model.encode(['a', 'b']).tolist(), [[1, 0], [0, 1]])
        self.assertNotIn('dimensions', self.requests[0][1])

    def test_invalid_count_order_vectors_and_dimension_fail_closed(self):
        invalid = [[], [{'index': 1, 'embedding': [1, 2]}], [{'index': 0, 'embedding': []}],
                   [{'index': 0, 'embedding': [0, 0]}], [{'index': 0, 'embedding': [float('nan'), 1]}],
                   [{'index': 0, 'embedding': [float('inf'), 1]}]]
        for rows in invalid:
            with self.subTest(rows=rows):
                model = self.adapter()
                fake = SimpleNamespace(data=[SimpleNamespace(**row) for row in rows])
                # Malformed server numeric payloads cannot always be serialized as JSON.
                class Client:
                    def __enter__(self):
                        return self
                    def __exit__(self, *a):
                        pass
                    embeddings = SimpleNamespace(create=lambda **kw: fake)
                model.client_factory = Client
                with self.assertRaises(EmbeddingError):
                    model.encode(['a'])
        model = self.adapter(config=EmbeddingConfig(api_key='test', dimensions=3))
        with self.assertRaises(EmbeddingError):
            model.encode(['a'])

    def test_duplicate_indices_and_dimension_drift_across_batches_rejected(self):
        model = self.adapter(lambda *a: httpx.Response(200, json={'data': [
            {'index': 0, 'embedding': [1, 0]}, {'index': 0, 'embedding': [0, 1]}]}))
        with self.assertRaises(EmbeddingError):
            model.encode(['a', 'b'])
        def drifting(request, body):
            return httpx.Response(200, json={'data': [{'index': 0,
                'embedding': [1, 0] if body['input'] == ['a'] else [1, 0, 0]}]})
        model = self.adapter(drifting, config=EmbeddingConfig(api_key='test', batch_size=1))
        with self.assertRaises(EmbeddingError):
            model.encode(['a', 'b'])

    def test_errors_never_include_credentials_or_remote_error_body(self):
        for code in (401, 403, 429, 500):
            model = self.adapter(lambda *a: httpx.Response(code, json={'error': {'message': 'synthetic-private-key confidential-input'}}))
            with self.assertRaises(EmbeddingError) as error:
                model.encode(['a'])
            self.assertNotIn('synthetic-private-key', str(error.exception))
            self.assertNotIn('confidential', str(error.exception))
        def timeout(request, body):
            raise httpx.ReadTimeout('confidential error', request=request)
        with self.assertRaises(EmbeddingError) as error:
            self.adapter(timeout).encode(['a'])
        self.assertNotIn('confidential', str(error.exception))

    def test_missing_key_no_fallback_no_request(self):
        model = self.adapter(config=EmbeddingConfig())
        with self.assertRaisesRegex(EmbeddingError, 'EMBEDDING_API_KEY'):
            model.encode(['a'])
        self.assertEqual(self.requests, [])

    def test_fingerprint_changes_for_vector_space_but_not_key_or_timeout(self):
        cfg = EmbeddingConfig(api_key='secret-a')
        self.assertEqual(cfg.fingerprint, replace(cfg, api_key='secret-b', timeout=5).fingerprint)
        for changed in (replace(cfg, base_url='https://other.example/v1'), replace(cfg, instruction=''),
                        replace(cfg, model='other'), replace(cfg, revision='2'), replace(cfg, dimensions=512)):
            self.assertNotEqual(cfg.fingerprint, changed.fingerprint)
        self.assertNotIn('secret-a', repr(cfg))
        self.assertNotIn('secret-a', json.dumps(cfg.manifest()))

    def test_rejects_same_dimension_old_index_and_accepts_exact_manifest(self):
        model = self.adapter(config=EmbeddingConfig(api_key='test', dimensions=512))
        description = {'fields': [{'name': 'dense', 'params': {'dim': 512}}]}
        with self.assertRaisesRegex(EmbeddingError, '禁止混用'):
            check_collection(description, model)
        description['description'] = json.dumps({'embedding': model.manifest()})
        check_collection(description, model)
        description['fields'][0]['params']['dim'] = 1024
        with self.assertRaises(EmbeddingError):
            check_collection(description, model)

    def test_legacy_import_reencodes_text_instead_of_copying_old_vectors(self):
        from rag_service.vectors import MilvusIndex
        model = self.adapter(config=EmbeddingConfig(api_key='test', dimensions=2))
        db = Mock()
        index = MilvusIndex(SimpleNamespace(collection='new_qwen', index_profile='legacy'),
                            model=model, client_factory=lambda: db)
        rows = [{'text': '旧资料原文', 'page': 1, 'dense': [0., 1.]}]
        with patch.object(index, 'ensure') as ensure, patch.object(index, '_rows', return_value=[{'chunk_index': 0}]):
            count = index.copy_legacy({'id': 'doc', 'org_id': 'org', 'kb_id': 'kb', 'name': 'old.md'},
                                      {'id': 'version', 'digest': 'digest'}, rows, 'run')
        self.assertEqual(count, 1)
        ensure.assert_called_once_with(db, 2)
        self.assertEqual(self.requests[0][1]['input'], ['旧资料原文'])
        self.assertTrue(np.allclose(db.insert.call_args.kwargs['data'][0]['dense'], [.6, .8]))
        self.assertEqual(rows[0]['dense'], [0., 1.])
        db.close.assert_called_once()

    def test_no_instruction_is_supported_and_insecure_remote_url_is_rejected(self):
        model = self.adapter(config=EmbeddingConfig(api_key='test', instruction=''))
        model.encode_query('q')
        self.assertEqual(self.requests[0][1]['input'], ['q'])
        for url in ('http://remote.example/v1', 'https://user:secret@example.com/v1', 'https://example.com/v1?key=secret'):
            with self.assertRaises(EmbeddingError):
                EmbeddingConfig(base_url=url)
