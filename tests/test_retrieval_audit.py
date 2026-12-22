import copy
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from evaluation import run_evaluation
from evaluation_batch import STRATEGIES, four_way
from rag_service.business_eval import CompareInput


class RetrievalMetricTests(unittest.TestCase):
    def case(self):
        return {'id': 'one', 'question': 'q', 'relevant_sources': ['same.md'], 'evidence': [
            {'document_id': 'doc', 'version_id': 'new', 'page': 1, 'quote': 'exact evidence'}]}

    def report(self, hits, case=None):
        return run_evaluation([case or self.case()], retriever=lambda *a, **k: hits, k=10)['cases'][0]

    def test_same_filename_old_version_and_duplicate_text_do_not_match_identity(self):
        for doc, version, page in [('other', 'new', 1), ('doc', 'old', 1), ('doc', 'new', 2)]:
            row = self.report([dict(source='same.md', doc_id=doc, version_id=version, page=page, text='exact evidence')])
            self.assertEqual(row['metrics']['evidence_recall'], 0)
            self.assertEqual(row['metrics']['recall'], int(doc == 'doc' and version == 'new'))

    def test_document_hit_is_separate_from_quote_hit_and_cutoffs_are_real(self):
        wrong = dict(source='same.md', doc_id='doc', version_id='new', page=1, text='wrong paragraph')
        right = {**wrong, 'text': 'exact evidence'}
        row = self.report([wrong] * 5 + [right])
        self.assertEqual(row['metrics']['document_recall_at_5'], 1)
        self.assertEqual(row['metrics']['evidence_recall_at_5'], 0)
        self.assertEqual(row['metrics']['evidence_complete_at_10'], 1)
        self.assertEqual(row['metrics']['mrr_at_10'], 1)
        self.assertEqual(row['evidence'][0]['doc_id'], 'doc')
        small = run_evaluation([self.case()], retriever=lambda *a, **k: [right], k=4)['cases'][0]
        self.assertIsNone(small['metrics']['mrr_at_10'])

    def test_multi_document_evidence_cannot_borrow_another_sources_quote(self):
        case = self.case()
        case['evidence'].append(dict(document_id='two', version_id='v2', page=0, quote='another quote'))
        hits = [dict(source='same.md', doc_id='doc', version_id='new', page=1, text='another quote'),
                dict(source='same.md', doc_id='two', version_id='v2', page=0, text='exact evidence')]
        row = self.report(hits, case)
        self.assertEqual(row['metrics']['recall'], 1)
        self.assertEqual(row['metrics']['evidence_recall'], 0)
        self.assertEqual(row['metrics']['evidence_complete'], 0)


class BatchEvaluationTests(unittest.TestCase):
    def fake_compare(self, mutation=None):
        ids = [str(i) for i in range(41)]
        calls = []
        def compare(body):
            calls.append(body)
            rows = [dict(id=i, retrieval_query='q', evidence=[], metrics={'evidence_recall': 1},
                         tags=['technical'], latency_ms=int(i), error=None) for i in ids[body['offset']:body['offset'] + 20]]
            result = dict(dataset_id='d', dataset_revision=1, dataset_sha256='hash', collection='c',
                          fingerprint='f', eligible_count=41,
                          reports=[dict(strategy=s, cases=copy.deepcopy(rows)) for s in body['strategies']])
            if mutation:
                mutation(result, body, len(calls))
            return result
        return ids, calls, compare

    def test_pages_four_arms_no_duplicate_control_and_global_percentile(self):
        ids, calls, compare = self.fake_compare()
        result = four_way(compare, ids)
        self.assertEqual(len(calls), 6)
        for arm in result['arms'].values():
            self.assertEqual(arm['case_count'], 41)
            self.assertEqual(arm['latency_p95_ms'], 38)
            self.assertTrue(arm['passed'])
        self.assertTrue(all(c['recall_k'] == c['rerank_k'] == 20 for c in calls))
        self.assertEqual(calls[-1]['offset'], 40)

    def test_rejects_configuration_permission_drift_missing_and_duplicate_rows(self):
        def fingerprint(r, b, n):
            if n == 2: r['fingerprint'] = 'changed'
        def missing(r, b, n):
            if n == 2: r['reports'][0]['cases'].pop()
        def control(r, b, n):
            if n == 2: r['reports'][0]['cases'][0]['retrieval_query'] = 'different'
        def duplicate(r, b, n):
            if n == 2: r['reports'][0]['cases'][1]['id'] = '0'
        for mutation in (fingerprint, missing, control, duplicate):
            ids, _, compare = self.fake_compare(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                four_way(compare, ids)

    def test_budget_validation_does_not_allow_unequal_hidden_candidate_limits(self):
        self.assertEqual(CompareInput(strategies=STRATEGIES[:3], recall_k=20, rerank_k=20).recall_k, 20)
        for options in (dict(recall_k=5), dict(recall_k=20, rerank_k=21), dict(rerank_k=4)):
            with self.assertRaises(ValueError):
                CompareInput(strategies=STRATEGIES[:3], **options)


class AuthorizationAuditTests(unittest.TestCase):
    def setUp(self):
        from tests.test_service import ServiceTests
        self.h = ServiceTests(methodName='runTest')
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)

    def test_paginated_four_arm_runner_uses_real_service_dataset_contract(self):
        from rag_service.business_eval import save, datasets, compare, DatasetInput, split_for
        from rag_service.security import Actor
        h = self.h
        doc = h.upload(text='synthetic exact evidence', visibility='kb')['document']
        h.worker.run_once()
        actor = Actor(h.users['alice'])
        version = h.service.snapshot(actor, h.kb)['versions'][0][1]
        group = next('family' + str(i) for i in range(100) if split_for('family' + str(i)) == 'calibration')
        case = dict(question='synthetic?', group=group, review_status='approved', reference_answer='synthetic',
                    evidence=[dict(document_id=doc['id'], version_id=version, page=0, quote='exact evidence')])
        saved = save(h.service, actor, h.kb, DatasetInput(name='Unit synthetic dataset',
                     cases=[dict(id=str(i), **case) for i in range(21)]))
        dataset = datasets(h.service, actor, h.kb, saved['id'])
        result = four_way(lambda body: compare(h.service, h.app.state.chat, actor, h.kb,
                         saved['id'], CompareInput(**body)), [c['id'] for c in dataset['cases']])
        self.assertTrue(result['repeated_hybrid_control_equal'])
        self.assertTrue(all(r['passed'] and r['case_count'] == 21 for r in result['arms'].values()))
        generated = compare(h.service, h.app.state.chat, actor, h.kb, saved['id'],
                            CompareInput(strategies=STRATEGIES[:1], answers=True,
                                         recall_k=20, rerank_k=20, rewrite_mode='rules'))
        self.assertEqual(generated['reports'][0]['error_count'], 0)

    def test_cache_warm_then_revoke_and_mid_search_revoke_discard_results(self):
        from rag_service.security import Actor, ServiceError
        h = self.h
        doc = h.upload(text='synthetic evidence', name='same.md', visibility='private')['document']
        h.worker.run_once()
        def permission(ids):
            h.assert_ok(h.request('alice', 'PUT', '/documents/' + doc['id'] + '/permissions',
                                 {'visibility': 'private', 'readers': ids}))
        actor = Actor(h.users['bob'])
        permission([h.users['bob']])
        for _ in range(2):
            self.assertTrue(h.service.search(actor, h.kb, 'warm', mode='bm25'))
        self.assertGreater(h.service.search_cache.hits, 0)
        permission([])
        self.assertEqual(h.service.search(actor, h.kb, 'warm', mode='bm25'), [])
        permission([h.users['bob']])
        reached, release = threading.Event(), threading.Event()
        original = h.index.search
        def blocked(*args, **kwargs):
            rows = original(*args, **kwargs)
            reached.set()
            if not release.wait(5): raise AssertionError('synchronization timeout')
            return rows
        with patch.object(h.index, 'search', blocked), ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(h.service.search, actor, h.kb, 'cold', mode='bm25')
            self.assertTrue(reached.wait(5))
            try:
                permission([])
            finally:
                release.set()
            with self.assertRaises(ServiceError) as error:
                future.result(timeout=5)
            self.assertEqual(error.exception.status, 409)

    def test_trace_contains_counts_and_timings_without_text_or_identity(self):
        from observability import trace_request
        from rag_service.security import Actor
        h = self.h
        h.upload(text='private marker', visibility='kb'); h.worker.run_once()
        with trace_request() as trace:
            h.service.search(Actor(h.users['bob']), h.kb, 'secret query', mode='bm25')
        data = trace.export()
        import json
        serialized = json.dumps(data)
        for secret in ('private marker', 'secret query', h.users['bob'], h.kb):
            self.assertNotIn(secret, serialized)
        self.assertIn('search.snapshot_after', {s['name'] for s in data['stages']})


if __name__ == '__main__':
    unittest.main()
