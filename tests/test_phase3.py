import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessageChunk
from quality import QualityConfig, Assessment, Grounding, CitationEvidence
from rag_service.business_eval import split_for
from rag_service.models import ChatRun, ChatThread, ChatTurn, SchemaVersion
from tests import test_service as fixtures


class StreamingModel:
    def __init__(self, *, count=8, delay=.04):
        self.count, self.delay, self.closed, self.calls = count, delay, threading.Event(), 0

    async def astream(self, messages):
        self.calls += 1
        try:
            for i in range(self.count):
                yield AIMessageChunk(content='证据答案[1]' if i == 0 else '。')
                await asyncio.sleep(self.delay)
        finally:
            self.closed.set()


class Phase3ServiceTests(unittest.TestCase):
    def setUp(self):
        self.h = fixtures.ServiceTests(methodName='runTest')
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        self.doc = self.h.upload(text='项目使用 Milvus 保存向量，并在数据库中校验权限。', visibility='kb')
        self.h.worker.run_once()
        self.thread = self.h.request('alice', 'POST', '/threads', {'kb_id': self.h.kb}).json()['id']
        self.model = StreamingModel()
        self.h.app.state.chat.stream_model_factory = lambda: self.model

    def start(self, key='one', question='如何保存向量？'):
        return self.h.client.post(f'/threads/{self.thread}/runs',
            headers={'Authorization': 'Bearer ' + self.h.tokens['alice'], 'Idempotency-Key': key},
            json={'question': question})

    def status(self, run_id, user='alice'):
        return self.h.request(user, 'GET', '/chat-runs/' + run_id)

    def wait(self, run_id, predicate=lambda row: row['state'] in ('succeeded', 'failed', 'cancelled')):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            response = self.status(run_id)
            if response.status_code != 200 or predicate(response.json()):
                return response
            if response.json()['state'] in ('succeeded', 'failed', 'cancelled'):
                self.fail('run finished before expected event: ' + response.text)
            time.sleep(.04)
        self.fail('run did not settle: ' + response.text)

    def test_real_deltas_precede_completion_and_retries_are_idempotent(self):
        response = self.start()
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()['id']
        partial = self.wait(run_id, lambda row: bool(row.get('text')))
        self.assertEqual(partial.json()['state'], 'running')
        repeated = self.start().json()
        self.assertEqual(repeated['id'], run_id)
        self.assertTrue(repeated['replayed'])
        self.assertEqual(self.start(question='different').status_code, 409)
        result = self.wait(run_id).json()
        self.assertEqual(result['state'], 'succeeded', result)
        self.assertIn('first_token_ms', result['result']['trace'])
        self.assertIn('model_route', result['result'])
        self.assertEqual(self.model.calls, 1)
        turns = self.h.request('alice', 'GET', f'/threads/{self.thread}/turns').json()
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]['trace']['trace_id'], result['result']['trace']['trace_id'])

    def test_cancel_closes_upstream_without_writing_history(self):
        self.model.count = 100
        run_id = self.start().json()['id']
        self.wait(run_id, lambda row: bool(row.get('text')))
        self.h.assert_ok(self.h.request('alice', 'POST', f'/chat-runs/{run_id}/cancel'))
        result = self.wait(run_id).json()
        self.assertEqual(result['state'], 'cancelled', result)
        self.assertTrue(self.model.closed.wait(1))
        self.assertEqual(self.h.request('alice', 'GET', f'/threads/{self.thread}/turns').json(), [])
        with self.h.db.session() as session:
            thread = session.get(ChatThread, self.thread)
            self.assertIsNone(thread.lease_owner)
            self.assertEqual(thread.checkpoint_epoch, 1)

    def test_other_user_cannot_read_cancel_or_list_runs(self):
        run_id = self.start().json()['id']
        self.assertEqual(self.status(run_id, 'bob').status_code, 404)
        self.assertEqual(self.h.request('bob', 'POST', f'/chat-runs/{run_id}/cancel').status_code, 404)
        self.assertEqual(self.h.request('bob', 'GET', f'/threads/{self.thread}/runs').status_code, 404)

    def test_revoked_document_invalidates_stream_and_history(self):
        # Alice remains KB admin but disabling her account revokes all evidence.
        self.model.count = 100
        run_id = self.start().json()['id']
        self.wait(run_id, lambda row: bool(row.get('text')))
        from rag_service.models import User
        with self.h.db.session() as session:
            session.get(User, self.h.users['alice']).active = False
        self.assertEqual(self.status(run_id).status_code, 401)
        self.assertTrue(self.model.closed.wait(2))
        for _ in range(50):
            with self.h.db.session() as session:
                state = session.get(ChatRun, run_id).state
            if state == 'cancelled':
                break
            time.sleep(.02)
        self.assertEqual(state, 'cancelled')

    def test_strict_mode_never_exposes_rejected_draft(self):
        class Judge:
            def assess(self, question, hits):
                return Assessment(sufficient=True, evidence_ids=[1])
            def ground(self, question, answer, hits):
                return Grounding(supported=False, evidence=[])
        self.h.app.state.chat.quality_config = QualityConfig(mode='guarded')
        self.h.app.state.chat.judge = Judge()
        run_id = self.start().json()['id']
        while True:
            state = self.status(run_id).json()
            if state['state'] == 'succeeded':
                break
            self.assertEqual(state.get('text'), '')
            time.sleep(.05)
        self.assertEqual(state['result']['quality']['status'], 'rejected')
        self.assertNotIn('证据答案', state['text'])

    def test_native_openai_compatible_http_stream_is_closed_on_cancel(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        disconnected = threading.Event()
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_POST(self):
                self.rfile.read(int(self.headers.get('Content-Length', 0)))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                try:
                    for i in range(150):
                        payload = {'id': 'stream-test', 'object': 'chat.completion.chunk', 'created': 1,
                            'model': 'local-test', 'choices': [{'index': 0, 'delta': {'content': 'Milvus[1]'}, 'finish_reason': None}]}
                        self.wfile.write(('data: ' + json.dumps(payload) + '\n\n').encode())
                        self.wfile.flush()
                        time.sleep(.03)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    disconnected.set()
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.h.app.state.chat.stream_model_factory = None
        self.h.app.state.chat.native_answerer = True
        with patch.dict(os.environ, {'LLM_API_KEY': 'synthetic-test-key',
                'LLM_BASE_URL': f'http://127.0.0.1:{server.server_port}/v1',
                'NO_PROXY': '127.0.0.1,localhost', 'no_proxy': '127.0.0.1,localhost',
                'LLM_MODEL': 'local-test', 'LLM_FAST_MODEL': '', 'LLM_STRONG_MODEL': ''}):
            run_id = self.start().json()['id']
            response = self.wait(run_id, lambda row: bool(row.get('text')))
            self.assertEqual(response.json()['state'], 'running', response.json())
            self.h.request('alice', 'POST', f'/chat-runs/{run_id}/cancel')
            self.assertEqual(self.wait(run_id).json()['state'], 'cancelled')
            self.assertTrue(disconnected.wait(2), 'Upstream HTTP connection remained open')

    def test_model_endpoint_supports_sse_and_restart_reclaims_orphan_lease(self):
        run_id = self.start().json()['id']
        self.wait(run_id)
        response = self.h.request('alice', 'GET', f'/chat-runs/{run_id}/events')
        self.assertEqual(response.status_code, 200)
        self.assertIn('event: snapshot', response.text)
        self.assertIn('text/event-stream', response.headers['content-type'])
        with self.h.db.session() as session:
            row = session.get(ChatRun, run_id)
            row.state, row.updated_at = 'running', time.time() - 200
            thread = session.get(ChatThread, self.thread)
            thread.lease_owner, thread.lease_until = run_id, time.time() + 900
        self.assertEqual(self.status(run_id).json()['state'], 'interrupted')
        with self.h.db.session() as session:
            self.assertIsNone(session.get(ChatThread, self.thread).lease_owner)

    def dataset(self, approved=False, quote='Milvus 保存向量'):
        document = self.h.request('alice', 'GET', f'/knowledge-bases/{self.h.kb}/documents').json()[0]
        return {'name': '技术评测', 'cases': [{'id': 'tech-1', 'group': document['id'],
            'question': '如何保存向量？', 'review_status': 'approved' if approved else 'draft',
            'reference_answer': '使用 Milvus 保存向量。', 'evidence': [{'document_id': document['id'],
                'version_id': document['active_version'], 'quote': quote, 'page': 0}]}]}

    def test_only_verified_approved_cases_count_and_reports_compare(self):
        base = f'/knowledge-bases/{self.h.kb}/evaluation-datasets'
        body = self.dataset()
        created = self.h.assert_ok(self.h.request('alice', 'POST', base, body)).json()
        target = base + '/' + created['id']
        split = split_for(body['cases'][0]['group'])
        self.assertEqual(self.h.request('alice', 'POST', target + '/compare', {'split': split}).status_code, 422)
        body['cases'][0]['review_status'] = 'approved'
        body['expected_revision'] = created['revision']
        self.h.assert_ok(self.h.request('alice', 'PUT', target, body))
        self.assertEqual(self.h.request('alice', 'PUT', target, body).status_code, 409)
        report = self.h.assert_ok(self.h.request('alice', 'POST', target + '/compare',
            {'split': split, 'strategies': [{'mode': 'bm25'}, {'mode': 'hybrid'}]})).json()
        self.assertEqual(report['approved_count'], 1)
        self.assertEqual(len(report['reports']), 2)
        self.assertTrue(all(row['metrics']['recall'] == 1 for row in report['reports']))
        self.assertEqual(self.h.request('bob', 'GET', target).status_code, 403)

    def test_false_quote_and_split_leakage_are_rejected(self):
        base = f'/knowledge-bases/{self.h.kb}/evaluation-datasets'
        self.assertEqual(self.h.request('alice', 'POST', base, self.dataset(True, '不存在的伪造证据')).status_code, 422)
        body = self.dataset(True)
        body['cases'].append({**body['cases'][0], 'id': 'paraphrase', 'group': 'other-family'})
        self.assertEqual(self.h.request('alice', 'POST', base, body).status_code, 422)

    def test_business_answer_evaluation_uses_the_online_async_stream(self):
        base = f'/knowledge-bases/{self.h.kb}/evaluation-datasets'
        body = self.dataset(True)
        created = self.h.assert_ok(self.h.request('alice', 'POST', base, body)).json()
        with patch('evaluation.rewrite_query', side_effect=AssertionError('duplicate sync rewrite')):
            report = self.h.assert_ok(self.h.request('alice', 'POST', base + '/' + created['id'] + '/compare',
                {'split': split_for(body['cases'][0]['group']), 'answers': True, 'strategies': [{'mode': 'bm25'}]})).json()
        self.assertEqual(self.model.calls, 1)
        result = report['reports'][0]
        self.assertEqual(result['error_count'], 0, result['cases'])
        self.assertIsNotNone(result['performance']['first_token_p50_ms'])
        self.assertIn('证据答案', result['cases'][0]['answer'])

    def test_generated_technical_questions_are_all_drafts_and_progress_is_durable(self):
        result = self.h.assert_ok(self.h.request('alice', 'POST', f'/knowledge-bases/{self.h.kb}/technical-evaluation-draft')).json()
        dataset = self.h.request('alice', 'GET', f'/knowledge-bases/{self.h.kb}/evaluation-datasets/{result["id"]}').json()
        self.assertGreaterEqual(len(dataset['cases']), 2)
        self.assertTrue(all(c['review_status'] == 'draft' for c in dataset['cases']))
        with self.h.db.session() as session:
            self.assertEqual(session.get(SchemaVersion, 1).version, 3)
        jobs = self.h.request('alice', 'GET', f'/knowledge-bases/{self.h.kb}/documents').json()
        self.assertEqual(jobs[0]['latest_job']['progress']['stage'], 'starting')


class InfrastructureTests(unittest.TestCase):
    def test_context_budget_discards_complete_old_turns_and_preserves_evidence(self):
        from context_budget import bounded_messages, ContextBudgetError
        messages = [('system', '规则'), ('user', '旧问题' * 500), ('assistant', '旧回答' * 500), ('user', '本轮证据Milvus')]
        with patch.dict(os.environ, {'LLM_INPUT_TOKEN_BUDGET': '1024'}):
            result = bounded_messages(messages)
            self.assertEqual(result, [messages[0], messages[-1]])
            with self.assertRaises(ContextBudgetError):
                bounded_messages([messages[0], ('user', '本轮证据' * 1000)])

    def test_parser_process_reused_recycled_and_timeout_is_hard(self):
        from parser_pool import ParserPool
        from structured_ingestion import ParseError
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / 'child.py'
            script.write_text("import json,sys,time\nfor line in sys.stdin:\n r=json.loads(line)\n if r['ocr']=='slow': time.sleep(10)\n print(json.dumps({'progress':{'completed_pages':1,'total_pages':1}}),flush=True)\n print(json.dumps({'result':{'blocks':[],'report':{}}}),flush=True)\n", encoding='utf-8')
            pool = ParserPool([sys.executable, str(script)], max_jobs=2)
            self.addCleanup(pool.close)
            events = []
            a = pool.convert(script, 'auto', timeout=3, progress=lambda **kw: events.append(kw))
            b = pool.convert(script, 'auto', timeout=3)
            c = pool.convert(script, 'auto', timeout=3)
            self.assertEqual(a['report']['parser_pid'], b['report']['parser_pid'])
            self.assertNotEqual(b['report']['parser_pid'], c['report']['parser_pid'])
            self.assertEqual(events, [{'completed_pages': 1, 'total_pages': 1}])
            started = time.monotonic()
            with self.assertRaises(ParseError) as exc:
                pool.convert(script, 'slow', timeout=.1)
            self.assertEqual(exc.exception.code, 'timeout')
            self.assertLess(time.monotonic() - started, 2)
            self.assertIsNone(pool.process)
            self.assertIn('report', pool.convert(script, 'auto', timeout=3))

    def test_cache_scopes_versions_and_titles_and_reuses_chunks(self):
        from rag_service.ingestion import cached_chunks
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'original.md'
            path.write_text('技术文档 Milvus', encoding='utf-8')
            doc = {'id': 'a', 'org_id': 'o', 'kb_id': 'k', 'name': 'one.md'}
            a = cached_chunks(doc, {'id': 'v1'}, path, None)
            with patch('rag_core.file_chunks', side_effect=AssertionError('should reuse cache')):
                b = cached_chunks(doc, {'id': 'v1'}, path, None)
            self.assertEqual(a[:3], b[:3])
            self.assertNotEqual(a[3].signature, cached_chunks(doc, {'id': 'v2'}, path, None)[3].signature)
            self.assertNotEqual(a[3].signature, cached_chunks({**doc, 'org_id': 'other'}, {'id': 'v1'}, path, None)[3].signature)

    def test_cache_storage_failure_does_not_fail_ingestion(self):
        from rag_service.ingestion import VersionCache
        with tempfile.TemporaryDirectory() as folder:
            cache = VersionCache(Path(folder) / 'original.md', {'scope': 'private'})
            with patch.object(Path, 'mkdir', side_effect=OSError('full disk')):
                cache.write('parsed', {'blocks': []})
            self.assertIsNone(cache.read('parsed'))

    def test_cancelled_thread_retains_slot_until_work_finishes(self):
        from async_pipeline import blocking
        started, release = threading.Event(), threading.Event()
        def work():
            started.set()
            release.wait(2)
        async def run():
            task = asyncio.create_task(blocking(work))
            await asyncio.to_thread(started.wait, 1)
            task.cancel()
            await asyncio.sleep(.03)
            self.assertFalse(task.done())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        asyncio.run(run())

    def test_routing_and_unknown_cost_are_explicit(self):
        from model_routing import select_model
        from observability import estimate_cost
        with patch.dict(os.environ, {'LLM_MODEL': 'default', 'LLM_FAST_MODEL': 'fast', 'LLM_STRONG_MODEL': 'strong'}):
            self.assertEqual(select_model('rewrite')['model'], 'fast')
            self.assertEqual(select_model(question='比较两个实现')['model'], 'strong')
        self.assertIsNone(estimate_cost([])['amount'])
        with patch.dict(os.environ, {'LLM_PRICES_JSON': json.dumps({'m': {'input_per_million': 1, 'output_per_million': 2,
                    'currency': 'CNY', 'as_of': '2026-11-19'}})}):
            self.assertEqual(estimate_cost([{'model': 'm', 'input_tokens': 100, 'output_tokens': 100,
                'cache_hit_tokens': 0, 'reported': True}])['amount'], .0003)
