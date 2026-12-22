import asyncio
import json
import time
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk
from async_pipeline import pipeline
from general_fallback import DISCLAIMER, CitationFilter, messages
from quality import Assessment, Grounding, QualityConfig, guard_agent_result, run_pipeline
from tests import test_service as fixtures

HITS = [{'source': 'private.md', 'page': 1, 'text': 'PRIVATE_RETRIEVED_EVIDENCE'}]


class Judge:
    def __init__(self, sufficient=False, broken=False):
        self.sufficient, self.broken, self.calls = sufficient, broken, 0

    def assess(self, *args):
        self.calls += 1
        if self.broken:
            raise RuntimeError('secret error')
        return Assessment(sufficient=self.sufficient, evidence_ids=[1] if self.sufficient else [])

    def ground(self, *args):
        return Grounding(supported=False, evidence=[])


class Model:
    def __init__(self, delay=0):
        self.seen, self.closed, self.delay = [], False, delay

    async def astream(self, values):
        self.seen.append(values)
        try:
            for text in ['通用解释[', '1', ']与建议【', '2】。']:
                yield AIMessageChunk(content=text)
                await asyncio.sleep(self.delay)
        finally:
            self.closed = True


class FallbackPipelineTests(unittest.TestCase):
    def sync(self, hits=HITS, **kwargs):
        return run_pipeline('什么是RAG？', retriever=lambda *a, **kw: hits,
            answerer=lambda *a, **kw: '文档答案[1]', history=[],
            config=kwargs.pop('config', QualityConfig(mode='off', max_retries=0)),
            rewrite_mode='off', general_answerer=lambda *a, **kw: '通用解释[1]', **kwargs)

    def async_run(self, hits=HITS, **kwargs):
        model, events = Model(), []
        async def emit(kind, value):
            events.append((kind, value))
        async def run():
            with patch('async_pipeline.rewrite') as rewrite:
                from conversation import QueryRewrite
                rewrite.return_value = QueryRewrite('什么是RAG？', '')
                return await pipeline('什么是RAG？', retriever=lambda *a, **kw: hits,
                    history=[], mode='bm25', k=4, rerank=False, emit=emit, model_factory=lambda: model,
                    config=kwargs.pop('config', QualityConfig(mode='off', max_retries=0)), **kwargs)
        return asyncio.run(run()), model, events

    def test_default_off_preserves_no_hits_behavior(self):
        for result in (self.sync(hits=[]), self.async_run(hits=[])[0]):
            self.assertNotEqual(result['answer_origin'], 'model_general')
            self.assertNotIn(DISCLAIMER, result['answer'])

    def test_no_hits_does_not_need_judge_and_labels_stream_before_body(self):
        judge = Judge(broken=True)
        result, model, events = self.async_run(hits=[], judge=judge, allow_general_fallback=True)
        self.assertEqual(judge.calls, 0)
        self.assertEqual(result['fallback_reason'], 'no_hits')
        self.assertEqual(result['sources'], [])
        self.assertEqual(result['quality']['status'], 'general_unverified')
        self.assertEqual(result['answer_origin'], 'model_general')
        stream = ''.join(v for k, v in events if k == 'delta')
        self.assertEqual(stream, result['answer'])
        self.assertTrue(stream.startswith(DISCLAIMER))
        self.assertNotIn('[1]', stream)
        self.assertNotIn('【2】', stream)
        self.assertTrue(model.closed)

    def test_irrelevant_hits_fall_back_without_transmitting_retrieved_evidence(self):
        result, model, _ = self.async_run(judge=Judge(), allow_general_fallback=True)
        self.assertEqual(result['fallback_reason'], 'insufficient_evidence')
        self.assertNotIn('PRIVATE_RETRIEVED', str(model.seen))
        self.assertNotIn('private.md', str(model.seen))
        self.assertEqual(self.sync(judge=Judge(), allow_general_fallback=True)['answer_origin'], 'model_general')

    def test_sufficient_evidence_uses_kb_and_errors_or_rejection_never_fall_back(self):
        for async_ in (False, True):
            runner = (lambda **kw: self.async_run(**kw)[0]) if async_ else self.sync
            good = runner(judge=Judge(sufficient=True), allow_general_fallback=True)
            self.assertEqual(good['answer_origin'], 'knowledge_base')
            broken = runner(judge=Judge(broken=True), allow_general_fallback=True)
            self.assertEqual(broken['quality']['status'], 'unavailable')
            self.assertNotIn(DISCLAIMER, broken['answer'])
            rejected = runner(judge=Judge(sufficient=True), allow_general_fallback=True,
                              config=QualityConfig(mode='guarded', max_retries=0))
            self.assertEqual(rejected['quality']['status'], 'rejected')
            self.assertEqual(rejected['answer_origin'], 'none')

    def test_retrieval_errors_propagate_and_no_fallback_hides_them(self):
        with self.assertRaises(PermissionError):
            run_pipeline('q', retriever=lambda *a, **kw: (_ for _ in ()).throw(PermissionError()),
                         answerer=None, allow_general_fallback=True)

    def test_recovered_evidence_after_retry_does_not_keep_refused_status(self):
        class RetryJudge(Judge):
            def assess(self, *args):
                self.calls += 1
                return Assessment(sufficient=self.calls > 1, evidence_ids=[1] if self.calls > 1 else [],
                                  retry_query='独立检索问题')
        for async_ in (False, True):
            runner = (lambda **kw: self.async_run(**kw)[0]) if async_ else self.sync
            result = runner(judge=RetryJudge(), allow_general_fallback=True,
                            config=QualityConfig(mode='off', max_retries=1))
            self.assertEqual(result['quality']['retrieval_attempts'], 2)
            self.assertEqual(result['quality']['status'], 'unverified')
            self.assertTrue(result['quality']['evidence_sufficient'])
            self.assertEqual(result['answer_origin'], 'knowledge_base')

    def test_missing_provider_does_not_create_a_successful_general_answer(self):
        async def emit(*_):
            pass
        with patch.dict('os.environ', {'LLM_API_KEY': ''}), self.assertRaises(ValueError):
            asyncio.run(pipeline('q', retriever=lambda *a, **kw: [], history=[], mode='bm25', k=4,
                rerank=False, config=QualityConfig(mode='off'), emit=emit, allow_general_fallback=True))

    def test_agent_knowledge_drafts_censored_but_calculation_is_preserved(self):
        result = guard_agent_result({'answer': 'UNSUPPORTED_DRAFT[1]', 'sources': HITS,
            'route': 'knowledge', 'tool_calls': [{'tool': 'search_knowledge', 'output': 'UNSUPPORTED_DRAFT'}]},
            '什么是RAG？', retriever=lambda *a, **kw: HITS, answerer=None,
            config=QualityConfig(mode='off', max_retries=0), judge=Judge(), allow_general_fallback=True,
            general_answerer=lambda *a, **kw: '通用解释')
        self.assertEqual(result['answer_origin'], 'model_general')
        self.assertNotIn('UNSUPPORTED_DRAFT', json.dumps(result))
        calculation = {'answer': '2', 'sources': [], 'route': 'agent', 'tool_calls': [{'tool': 'calculator'}]}
        self.assertIs(guard_agent_result(calculation, '1+1', retriever=None, answerer=None,
                                        allow_general_fallback=True), calculation)

    def test_history_budget_and_numeric_reference_filter(self):
        prompt = messages('它呢？', [{'role': 'assistant', 'content': DISCLAIMER + '解释[3]'}])
        self.assertNotIn('[3]', str(prompt))
        for parts in (['解释[', '1]。'], ['解释【2', '】。'], ['解释[1, ', '2]。'], ['解释[', '1']):
            f = CitationFilter()
            value = ''.join(f.feed(p) for p in parts) + f.feed('', final=True)
            self.assertEqual(value, '解释。' if parts[-1].endswith('。') else '解释')

    def test_evaluation_separates_general_answer_from_kb_accuracy(self):
        from evaluation import run_evaluation
        report = run_evaluation([{'id': 'q', 'question': 'q', 'relevant_sources': [], 'answer_keywords': ['通用']}],
            retriever=lambda *a, **kw: [], answerer=lambda *a, **kw: '',
            quality_config=QualityConfig(mode='off'), allow_general_fallback=True,
            general_answerer=lambda *a, **kw: '通用解释', review_judge=object())
        self.assertEqual(report['error_count'], 0)
        self.assertEqual(report['metrics']['general_fallback'], 1)
        self.assertEqual(report['metrics']['correct_refusal'], 0)
        self.assertEqual(report['metrics']['evidence_check_pass'], 0)
        self.assertIsNone(report['metrics']['keyword_coverage'])
        self.assertNotIn('answer_review', report['cases'][0])


class FallbackServiceTests(unittest.TestCase):
    def setUp(self):
        self.h = fixtures.ServiceTests(methodName='runTest')
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        self.thread = self.h.request('alice', 'POST', '/threads', {'kb_id': self.h.kb}).json()['id']
        self.h.app.state.chat.general_answerer = lambda *a, **kw: '通用解释[1]'

    def start(self, model, key='general'):
        self.h.app.state.chat.stream_model_factory = lambda: model
        return self.h.client.post(f'/threads/{self.thread}/runs',
            headers={'Authorization': 'Bearer ' + self.h.tokens['alice'], 'Idempotency-Key': key},
            json={'question': '什么是RAG？', 'allow_general_fallback': True})

    def wait(self, run_id, partial=False):
        for _ in range(100):
            response = self.h.request('alice', 'GET', '/chat-runs/' + run_id)
            row = response.json()
            if row['state'] in ('succeeded', 'failed', 'cancelled') or (partial and '通用解释' in row.get('text', '')):
                return row
            time.sleep(.025)
        self.fail('run did not settle')

    def test_sync_api_opt_in_and_history_provenance(self):
        original = self.h.request('alice', 'POST', f'/threads/{self.thread}/messages', {'question': 'q'}).json()
        self.assertNotEqual(original['answer_origin'], 'model_general')
        result = self.h.request('alice', 'POST', f'/threads/{self.thread}/messages',
                                {'question': '什么是RAG？', 'allow_general_fallback': True})
        self.h.assert_ok(result)
        self.assertTrue(result.json()['answer'].startswith(DISCLAIMER))
        history = self.h.request('alice', 'GET', f'/threads/{self.thread}/turns').json()
        self.assertEqual(history[-1]['answer_origin'], 'model_general')
        self.assertEqual(history[-1]['sources'], [])

    def test_managed_stream_idempotency_and_owner_scope(self):
        model = Model(.04)
        created = self.start(model)
        self.assertEqual(created.status_code, 202, created.text)
        run_id = created.json()['id']
        result = self.wait(run_id)
        self.assertEqual(result['state'], 'succeeded', result)
        self.assertEqual(result['result']['answer_origin'], 'model_general')
        self.assertEqual(len(model.seen), 1)
        self.assertEqual(self.start(model).json()['id'], run_id)
        self.assertEqual(self.h.request('bob', 'GET', '/chat-runs/' + run_id).status_code, 404)
        self.assertEqual(self.h.request('outsider', 'POST', f'/threads/{self.thread}/messages',
            {'question': 'q', 'allow_general_fallback': True}).status_code, 404)
        conflict = self.h.client.post(f'/threads/{self.thread}/runs',
            headers={'Authorization': 'Bearer ' + self.h.tokens['alice'], 'Idempotency-Key': 'general'},
            json={'question': '什么是RAG？', 'allow_general_fallback': False})
        self.assertEqual(conflict.status_code, 409)

    def test_cancel_general_stream_does_not_commit_memory(self):
        model = Model(.3)
        run_id = self.start(model).json()['id']
        self.wait(run_id, partial=True)
        self.h.request('alice', 'POST', '/chat-runs/' + run_id + '/cancel')
        result = self.wait(run_id)
        self.assertEqual(result['state'], 'cancelled', result)
        self.assertTrue(model.closed)
        self.assertEqual(self.h.request('alice', 'GET', f'/threads/{self.thread}/turns').json(), [])

    def test_agent_api_marks_general_result_and_checkpoint(self):
        class AgentModel:
            def bind_tools(self, *a):
                return self
            async def ainvoke(self, *a):
                return AIMessage(content='未经支持的草稿[1]')
        self.h.app.state.chat.model_factory = AgentModel
        with patch.dict('os.environ', {'ROUTER_MODE': 'rules', 'QUERY_REWRITE_MODE': 'off'}):
            response = self.h.request('alice', 'POST', f'/threads/{self.thread}/messages',
                {'question': '知识库内容是什么？', 'kind': 'agent', 'allow_general_fallback': True})
        self.h.assert_ok(response)
        self.assertEqual(response.json()['answer_origin'], 'model_general')
        self.assertNotIn('未经支持的草稿', response.text)

    def test_business_comparison_uses_same_fallback_and_does_not_claim_kb_accuracy(self):
        from rag_service.business_eval import split_for
        model = Model()
        self.h.app.state.chat.stream_model_factory = lambda: model
        dataset = self.h.request('alice', 'POST', f'/knowledge-bases/{self.h.kb}/evaluation-datasets',
            {'name': 'Synthetic general fallback', 'cases': [{'id': 'empty', 'question': '什么是RAG？',
              'group': 'empty', 'answerable': False, 'reference_answer': '资料不足', 'review_status': 'approved'}]}).json()
        response = self.h.request('alice', 'POST',
            f'/knowledge-bases/{self.h.kb}/evaluation-datasets/{dataset["id"]}/compare',
            {'answers': True, 'split': split_for('empty'), 'min_cases': 1,
             'strategies': [{'mode': 'bm25', 'allow_general_fallback': True}]})
        self.h.assert_ok(response)
        report = response.json()['reports'][0]
        self.assertEqual(report['error_count'], 0)
        self.assertEqual(report['metrics']['general_fallback'], 1)
        self.assertEqual(report['cases'][0]['answer_origin'], 'model_general')
        self.assertEqual(report['metrics']['correct_refusal'], 0)
        self.assertFalse(report['passed'])
