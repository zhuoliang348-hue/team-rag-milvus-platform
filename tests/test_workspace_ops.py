import asyncio
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from sqlalchemy import select, func
from quality import Assessment, ConflictQuote, QualityConfig, REFUSAL, run_pipeline
from rag_service.chat_runs import ChatRuns
from rag_service.models import (AnswerFeedback, ChatRequest, ChatRun, ChatTurn, Document,
                                DocumentVersion, EvaluationDataset, WorkspaceSetting)
from rag_service.retrieval_tools import multi_search, plan_queries
from tests import test_service as fixtures


class WorkspaceOpsTests(unittest.TestCase):
    def setUp(self):
        self.h = fixtures.ServiceTests(methodName='runTest')
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        self.doc = self.h.upload(text='项目使用Milvus保存向量。', visibility='kb')['document']['id']
        self.h.worker.run_once()
        self.thread = self.h.request('alice', 'POST', '/threads', {'kb_id': self.h.kb}).json()['id']

    def request(self, method, path, body=None, user='alice'):
        return self.h.request(user, method, path, body)

    def answer(self, **options):
        return self.h.assert_ok(self.request('POST', f'/threads/{self.thread}/messages',
            {'question': '项目使用什么保存向量？', **options})).json()

    def test_personal_settings_are_persisted_and_isolated(self):
        base = f'/knowledge-bases/{self.h.kb}/chat-settings'
        self.h.assert_ok(self.request('PUT', base, {'preset': 'strict', 'quality_mode': 'guarded'}))
        self.assertEqual(self.request('GET', base).json()['preset'], 'strict')
        self.assertEqual(self.request('GET', base, user='bob').json()['preset'], 'custom')
        with self.h.db.session() as session:
            self.assertEqual(session.scalar(select(func.count()).select_from(WorkspaceSetting)), 1)

    def test_admin_policy_cannot_be_downgraded_by_reader_options(self):
        path = f'/knowledge-bases/{self.h.kb}/policy'
        self.assertEqual(self.request('PUT', path, {'require_evidence': True}, user='bob').status_code, 403)
        self.h.assert_ok(self.request('PUT', path, {'require_evidence': True, 'allow_general': False}))
        class Missing:
            def assess(self, *args):
                return Assessment(sufficient=False, evidence_ids=[])
        self.h.app.state.chat.judge = Missing()
        result = self.answer(quality_mode='off', allow_general_fallback=True, preset='fast')
        self.assertEqual(result['quality']['mode'], 'guarded')
        self.assertEqual(result['answer'], REFUSAL)
        self.assertFalse(result['applied_policy']['allow_general'])

    def test_metadata_changes_invalidate_history_and_cached_retrieval(self):
        self.answer()
        args = dict(kb_id=self.h.kb, question='项目')
        self.h.assert_ok(self.request('POST', '/search', args))
        self.h.assert_ok(self.request('POST', '/search', args))
        self.assertGreater(self.h.service.search_cache.hits, 0)
        path = f'/documents/{self.doc}/metadata'
        self.h.assert_ok(self.request('PUT', path, {'status': 'retired'}))
        self.assertEqual(self.request('POST', '/search', args).json()['hits'], [])
        self.assertEqual(self.request('GET', f'/threads/{self.thread}/turns').json(), [])
        self.assertEqual(self.request('PUT', path, {'effective_from': '2026-12-01', 'effective_until': '2026-01-01'}).status_code, 422)
        self.h.assert_ok(self.request('PUT', path, {'category': 'manual', 'product_version': 'v2'}))
        args['filters'] = {'product_version': 'v1'}
        self.assertEqual(self.request('POST', '/search', args).json()['hits'], [])
        args['filters'] = {'product_version': 'v2'}
        self.assertEqual(len(self.request('POST', '/search', args).json()['hits']), 1)

    def test_document_filters_and_preview_preserve_read_permissions(self):
        private = self.h.upload(name='private.txt', visibility='private')['document']['id']
        self.h.worker.run_once()
        response = self.request('POST', '/search', {'kb_id': self.h.kb, 'question': '项目',
            'filters': {'document_ids': [private]}}, user='bob')
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.request('GET', f'/documents/{private}/preview', user='bob').status_code, 404)
        preview = self.request('GET', f'/documents/{self.doc}/preview', user='bob')
        self.h.assert_ok(preview)
        self.assertEqual(len(preview.json()['chunks']), 1)

    def test_feedback_becomes_draft_without_approving_or_copying_bad_answer(self):
        self.answer()
        turn = self.request('GET', f'/threads/{self.thread}/turns').json()[0]
        path = f'/turns/{turn["id"]}/feedback'
        self.assertEqual(self.request('POST', path, {'rating': 'problem'}, user='bob').status_code, 404)
        result = self.h.assert_ok(self.request('POST', path,
            {'rating': 'problem', 'reason': 'incomplete', 'comment': '需要解释条件'})).json()
        converted = self.h.assert_ok(self.request('POST', f'/knowledge-bases/{self.h.kb}/feedback/{result["id"]}/evaluation-draft')).json()
        with self.h.db.session() as session:
            row = session.get(EvaluationDataset, converted['id'])
            case = row.payload['cases'][0]
            self.assertEqual(case['review_status'], 'draft')
            self.assertEqual(case['reference_answer'], '')
            self.assertTrue(case['evidence'])
        self.h.assert_ok(self.request('PUT', f'/documents/{self.doc}/metadata', {'category': 'new'}))
        self.assertEqual(self.request('GET', f'/knowledge-bases/{self.h.kb}/feedback').json(), [])

    def test_shared_feedback_still_requires_access_to_all_cited_documents(self):
        self.answer()
        turn = self.request('GET', f'/threads/{self.thread}/turns').json()[0]
        self.h.assert_ok(self.request('POST', f'/turns/{turn["id"]}/feedback',
            {'rating': 'problem', 'share_with_editors': True}))
        endpoint = f'/knowledge-bases/{self.h.kb}/feedback?team=true'
        self.assertEqual(self.request('GET', endpoint, user='bob').status_code, 403)
        self.assertEqual(len(self.request('GET', endpoint, user='admin').json()), 1)

    def test_queued_requests_recheck_login_before_using_any_evidence(self):
        dispatcher = self.h.app.state.chat_runs
        dispatcher.execution = 'worker'
        response = self.h.client.post(f'/threads/{self.thread}/runs',
            headers={'Authorization': 'Bearer ' + self.h.tokens['alice'], 'Idempotency-Key': 'revoke-before-claim'},
            json={'question': '项目是什么？'})
        run_id = response.json()['id']
        self.h.assert_ok(self.h.request('admin', 'PUT', f'/admin/users/{self.h.users["alice"]}/status', {'active': False}))
        worker = ChatRuns(self.h.service, self.h.app.state.chat, asyncio.Semaphore(4))
        self.addCleanup(lambda: self.h.client.portal.call(worker.close))
        self.h.client.portal.call(worker.dispatch)
        for _ in range(100):
            with self.h.db.session() as session:
                state = session.get(ChatRun, run_id).state
            if state in ('failed', 'cancelled'):
                break
            time.sleep(.02)
        self.assertIn(state, ('failed', 'cancelled'))
        self.assertEqual(self.h.answer_calls, [])

    def test_debug_exposes_stages_without_generating_an_answer(self):
        response = self.request('POST', f'/knowledge-bases/{self.h.kb}/retrieval-debug',
                                {'question': '项目使用什么？', 'include_rerank': True})
        self.h.assert_ok(response)
        self.assertEqual(set(response.json()['stages']), {'bm25', 'dense', 'hybrid', 'reranked'})
        self.assertIn('项目使用Milvus', response.json()['context'])
        self.assertEqual(self.h.answer_calls, [])

    def test_directory_sync_is_incremental_and_removals_are_explicit(self):
        root = self.h.root / 'imports'
        root.mkdir()
        file = root / 'guide.md'
        file.write_text('第一次的资料', encoding='utf-8')
        with patch.dict('os.environ', {'SERVICE_SYNC_ROOTS': str(root)}):
            path = f'/knowledge-bases/{self.h.kb}/connectors'
            self.assertEqual(self.request('POST', path, {'name': 'bad', 'directory': str(root.parent)}).status_code, 422)
            self.assertEqual(self.request('POST', path, {'name': 'bad', 'directory': str(root)}, user='bob').status_code, 403)
            connector = self.h.assert_ok(self.request('POST', path,
                {'name': 'docs', 'directory': str(root), 'sync_deletions': True})).json()['id']
            sync = '/connectors/' + connector + '/sync'
            self.assertEqual(self.request('POST', sync).json()['created'], 1)
            self.h.worker.run_once()
            self.assertEqual(self.request('POST', sync).json()['unchanged'], 1)
            file.write_text('第二次的资料', encoding='utf-8')
            self.assertEqual(self.request('POST', sync).json()['updated'], 1)
            self.h.worker.run_once()
            file.unlink()
            self.assertEqual(self.request('POST', sync).json()['deleted'], 1)
            self.h.worker.run_once()
            self.h.assert_ok(self.request('DELETE', '/connectors/' + connector))
            self.assertEqual(self.request('POST', sync).status_code, 409)

    def test_saved_queue_survives_api_dispatcher_replacement_and_honors_cancel(self):
        dispatcher = self.h.app.state.chat_runs
        dispatcher.execution = 'worker'
        headers = {'Authorization': 'Bearer ' + self.h.tokens['alice'], 'Idempotency-Key': 'persisted'}
        response = self.h.client.post(f'/threads/{self.thread}/runs', headers=headers,
                                      json={'question': '项目使用什么保存向量？'})
        self.assertEqual(response.status_code, 202)
        run_id = response.json()['id']
        self.assertEqual(self.request('GET', '/chat-runs/' + run_id).json()['state'], 'queued')
        with self.h.db.session() as session:
            request = session.get(ChatRequest, run_id)
            self.assertNotIn(self.h.tokens['alice'], json.dumps(request.actor))
        worker = ChatRuns(self.h.service, self.h.app.state.chat, asyncio.Semaphore(4))
        self.addCleanup(lambda: self.h.client.portal.call(worker.close))
        self.assertTrue(self.h.client.portal.call(worker.dispatch))
        for _ in range(100):
            state = self.request('GET', '/chat-runs/' + run_id).json()
            if state['state'] in ('succeeded', 'failed'):
                break
            time.sleep(.02)
        self.assertEqual(state['state'], 'succeeded', state)
        self.assertIn('Milvus', state['result']['answer'])
        headers['Idempotency-Key'] = 'cancel-queued'
        next_id = self.h.client.post(f'/threads/{self.thread}/runs', headers=headers,
                                     json={'question': '不要运行这一轮'}).json()['id']
        self.h.assert_ok(self.request('POST', '/chat-runs/' + next_id + '/cancel'))
        self.assertEqual(self.request('GET', '/chat-runs/' + next_id).json()['state'], 'cancelled')
        self.assertFalse(self.h.client.portal.call(worker.dispatch))


class EvidencePlanningTests(unittest.TestCase):
    def test_bounded_comparison_planner_preserves_two_sides(self):
        question = '比较方案A和方案B的部署要求'
        self.assertEqual(len(plan_queries(question)), 3)
        def search(query, **kwargs):
            return [{'source': query, 'text': query, 'page': 0}]
        hits, plan = multi_search(question, search, k=2)
        self.assertTrue(any('方案A' in hit['text'] for hit in hits))
        self.assertTrue(any('方案B' in hit['text'] for hit in hits))
        self.assertEqual(plan['missing_queries'], [])

    def test_verified_conflicts_are_reported_but_invented_quotes_fail_closed(self):
        hits = [{'source': 'a', 'page': 1, 'text': '发版日为周三'}, {'source': 'b', 'page': 2, 'text': '发版日为周五'}]
        class Judge:
            bad = False
            def assess(self, *args):
                return Assessment(sufficient=False, evidence_ids=[], conflicts=[
                    ConflictQuote(reference=1, quote='不存在的原文' if self.bad else '发版日为周三'),
                    ConflictQuote(reference=2, quote='发版日为周五')])
        judge = Judge()
        def run():
            return run_pipeline('发版日是什么时候？', retriever=lambda *a, **kw: hits,
                answerer=lambda *a, **kw: self.fail('conflicting materials must not generate a KB answer'),
                config=QualityConfig(mode='guarded', max_retries=0), judge=judge, rewrite_mode='off')
        result = run()
        self.assertEqual(result['quality']['status'], 'refused')
        self.assertEqual(len(result['quality']['conflicts']), 2)
        judge.bad = True
        self.assertEqual(run()['quality']['status'], 'unavailable')

    def test_excerpt_uses_token_budget_and_keeps_unicode_intact(self):
        from context_budget import evidence_excerpt
        from structured_ingestion import encoding
        with patch.dict('os.environ', {'RAG_EVIDENCE_TOKENS': '256'}):
            value = evidence_excerpt('中文条件与表格数据。' * 1000)
        self.assertLessEqual(len(encoding('cl100k_base').encode(value)), 256)
        self.assertNotIn('\ufffd', value)

    def test_http_reranker_restores_candidate_order_and_rejects_duplicate_indices(self):
        import httpx
        from reranking_api import HTTPReranker
        from unittest.mock import MagicMock
        client = MagicMock()
        client.__enter__.return_value = client
        client.post.return_value = httpx.Response(200, json={'results': [
            {'index': 1, 'relevance_score': .9}, {'index': 0, 'relevance_score': .1}]})
        with patch.dict('os.environ', {'RERANK_API_URL': 'https://rerank.example/v1/rerank'}), patch('httpx.Client', return_value=client):
            self.assertEqual(HTTPReranker().predict([['q', 'a'], ['q', 'b']]), [.1, .9])
            client.post.return_value = httpx.Response(200, json={'results': [
                {'index': 0, 'relevance_score': .9}, {'index': 0, 'relevance_score': .1}]})
            with self.assertRaises(ValueError):
                HTTPReranker().predict([['q', 'a'], ['q', 'b']])
