import io
import os
import re
import subprocess
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import httpx
from PIL import Image
from pypdf import PdfWriter
from sqlalchemy import select
from streamlit.testing.v1 import AppTest

import rag_core
from observability import METRICS, MetricsRegistry, _escape_label, record_usage, trace_request
from rag_service import workspace_ops
from rag_service.models import Audit, ChatRun, ChatTurn, Document, DocumentVersion, User, new_id
from rag_service.pdf_preview import PreviewUnavailableError, extract_page_bboxes, render_highlighted_page
from rag_service.retrieval_tools import SearchCache
from rag_service.security import Actor, issue_token
from structured_ingestion import PipelineConfig
from tests import test_service as fixtures
from tests import test_wave3a_retrieval_frontier as retrieval_fixtures


BBOX = [10, 10, 25, 25]
PROVENANCE = {'page': 1, 'bbox': BBOX, 'bbox_coordinates': 'pdf_points_top_left'}


def pdf_file():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_blank_page(width=80, height=72)
    stream = io.BytesIO()
    writer.write(stream)
    return stream.getvalue()


def white_png():
    stream = io.BytesIO()
    Image.new('RGB', (4, 4), 'white').save(stream, format='PNG')
    return stream.getvalue()


class PdfRenderingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'original.pdf'
        self.path.write_bytes(pdf_file())

    def assert_highlighted(self, png):
        with Image.open(io.BytesIO(png)) as image:
            self.assertEqual((image.format, image.mode, image.size), ('PNG', 'RGB', (160, 144)))
            self.assertEqual(image.getpixel((100, 100)), (255, 255, 255))
            self.assertNotEqual(image.getpixel((30, 30)), (255, 255, 255))
            self.assertNotEqual(image.getpixel((20, 20)), image.getpixel((30, 30)))
            self.assertNotEqual(image.getpixel((2, 2)), (255, 255, 255))

    def test_extracts_dicts_and_lists_deduplicates_and_filters_coordinates(self):
        self.assertEqual(extract_page_bboxes({'provenance': PROVENANCE}, 1), [BBOX])
        second = [30, 30, 40, 40]
        row = {'matched_provenances': [PROVENANCE, {**PROVENANCE, 'bbox': second}, None,
                                       {'page': 1}, {**PROVENANCE, 'bbox_coordinates': 'bottom_left'}],
               'provenance': [PROVENANCE, {**PROVENANCE, 'page': 2},
                              {**PROVENANCE, 'bbox': [0, 0, 2, float('nan')]},
                              {**PROVENANCE, 'bbox': [True, 0, 2, 3]},
                              {**PROVENANCE, 'bbox': [2, 0, 2, 3]}]}
        self.assertEqual(extract_page_bboxes(row, 1), [BBOX, second])
        self.assertEqual(extract_page_bboxes(row, 2), [BBOX])
        self.assertEqual(extract_page_bboxes({'matched_provenances': PROVENANCE}, 1), [BBOX])
        self.assertEqual(extract_page_bboxes(row, 3), [])

    def test_renders_in_process_with_pdfium_mock(self):
        pdfium = Mock()
        pdfium.PdfiumError = RuntimeError
        document = pdfium.PdfDocument.return_value = MagicMock()
        document.__enter__.return_value = document
        document.__len__.return_value = 2
        page = document.__getitem__.return_value
        page.get_size.return_value = (80, 72)
        page.render.return_value.to_pil.return_value = Image.new('RGB', (160, 144), 'white')
        with patch.dict(sys.modules, {'pypdfium2': pdfium}), patch('subprocess.run') as child:
            self.assert_highlighted(render_highlighted_page(self.path, page=2,
                bboxes=(BBOX, [-6, -10, 4, 4], [200, 200, 250, 250])))
            with self.assertRaisesRegex(ValueError, '页码'):
                render_highlighted_page(self.path, page=3)
            child.assert_not_called()
        document.__getitem__.assert_called_once_with(1)
        page.render.assert_called_once_with(scale=2.0)
        page.render.return_value.close.assert_called_once()
        page.close.assert_called_once()

    def test_renders_with_real_isolated_parser_when_available(self):
        parser = PipelineConfig.from_env().parser_python
        if not Path(parser).is_file():
            self.skipTest('Isolated PDF parser is absent')
        with patch.dict(sys.modules, {'pypdfium2': None}):
            self.assert_highlighted(render_highlighted_page(self.path, page=2,
                bboxes=(BBOX, [-6, -10, 4, 4]), parser_python=parser))
            with self.assertRaises(ValueError):
                render_highlighted_page(self.path, page=3, parser_python=parser)

    def test_validates_limits_before_rendering(self):
        invalid = [{'page': 0}, {'page': 201}, {'page': True}, {'dpi': 71}, {'dpi': 201},
                   {'bboxes': [BBOX] * 21}, {'bboxes': [[1, 2, 3]]},
                   {'bboxes': [[0, 0, float('inf'), 4]]}, {'bboxes': [[2, 0, 1, 4]]},
                   {'bboxes': [[0, 4, 1, 4]]}, {'bboxes': [[0, '0', 1, 4]]}]
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                render_highlighted_page(self.path, **{'page': 1, **kwargs})
        for path in (self.path.with_suffix('.txt'), self.path.with_name('missing.pdf')):
            with self.subTest(path=path), self.assertRaises(ValueError):
                render_highlighted_page(path, page=1)
        with self.path.open('rb+') as stream:
            stream.truncate(20 * 1024 * 1024 + 1)
        with self.assertRaises(ValueError):
            render_highlighted_page(self.path, page=1)

    def test_renderer_unavailable_and_timeout_are_explicit(self):
        with patch.dict(sys.modules, {'pypdfium2': None}):
            with self.assertRaisesRegex(PreviewUnavailableError, '不可用'):
                render_highlighted_page(self.path, page=1, parser_python=self.path.with_name('missing.exe'))
            with patch('rag_service.pdf_preview.subprocess.run',
                       return_value=subprocess.CompletedProcess([], 3, b'', b'private directory')):
                with self.assertRaisesRegex(PreviewUnavailableError, '不可用'):
                    render_highlighted_page(self.path, page=1, parser_python=sys.executable)
            with patch('rag_service.pdf_preview.subprocess.run',
                       side_effect=subprocess.TimeoutExpired('private directory', .01)) as child:
                with self.assertRaisesRegex(PreviewUnavailableError, '超时'):
                    render_highlighted_page(self.path, page=1, parser_python=sys.executable, timeout=.01)
            self.assertEqual(child.call_args.kwargs['timeout'], .01)
            self.assertFalse(child.call_args.kwargs.get('shell', False))


class ServiceCase(unittest.TestCase):
    def setUp(self):
        METRICS.reset()
        self.addCleanup(METRICS.reset)
        self.h = fixtures.ServiceTests(methodName='runTest')
        self.addCleanup(self.h.doCleanups)
        self.h.setUp()


class PagePreviewApiTests(ServiceCase):
    def setUp(self):
        super().setUp()
        upload = self.h.assert_ok(self.h.request('alice', 'POST', f'/knowledge-bases/{self.h.kb}/documents',
            files={'file': ('source.PDF', pdf_file(), 'application/pdf')}, data={'visibility': 'kb'})).json()
        self.document = upload['document']['id']
        with self.h.db.session() as session:
            doc = session.get(Document, self.document)
            version = session.scalar(select(DocumentVersion).where(DocumentVersion.document_id == doc.id))
            version.state, version.run_id = 'ready', new_id()
            doc.active_version = self.version = version.id
        self.path = f'/documents/{self.document}/page-preview'
        self.body = {'page': 1, 'version_id': self.version, 'bboxes': [BBOX]}

    def preview(self, user='bob', **body):
        return self.h.request(user, 'POST', self.path, {**self.body, **body})

    def test_preview_success_has_private_headers_and_audit(self):
        png = white_png()
        with patch('rag_service.workspace_api.render_highlighted_page', return_value=png) as render:
            response = self.preview()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['Content-Type'], 'image/png')
        self.assertEqual(response.headers['Cache-Control'], 'no-store, private')
        self.assertEqual(response.headers['X-Content-Type-Options'], 'nosniff')
        self.assertEqual(response.content, png)
        args, kwargs = render.call_args
        self.assertTrue(args[0].is_relative_to(self.h.service.files.root))
        self.assertEqual(kwargs, {'page': 1, 'bboxes': [BBOX], 'dpi': 144})
        with self.h.db.session() as session:
            entry = session.scalar(select(Audit).where(Audit.action == 'document.page_preview'))
            self.assertEqual(entry.user_id, self.h.users['bob'])
            self.assertEqual(entry.target, self.document)
            self.assertEqual(entry.details, {'page': 1, 'boxes': 1})

    def test_preview_rejects_unauthorized_non_pdf_stale_and_invalid_input(self):
        with patch('rag_service.workspace_api.render_highlighted_page') as render:
            response = self.h.client.post(self.path, params={'token': self.h.tokens['bob']}, json=self.body)
            self.assertEqual(response.status_code, 401)
            self.assertEqual(self.preview('outsider').status_code, 404)
            self.assertEqual(self.preview(version_id='f' * 32).status_code, 409)
            nonfinite = self.h.client.post(self.path,
                headers={'Authorization': 'Bearer ' + self.h.tokens['bob'], 'Content-Type': 'application/json'},
                content=b'{"page":1,"bboxes":[[0,0,NaN,4]]}')
            self.assertEqual(nonfinite.status_code, 422)
            for body in ({'page': 201}, {'dpi': 71}, {'version_id': 'too-short'}, {'extra': True},
                         {'bboxes': [[1, 1, 1, 2]]}, {'bboxes': [[1, 5, 2, 4]]},
                         {'bboxes': [[1, 2, 3]]}, {'bboxes': [[True, 0, 3, 5]]}, {'bboxes': [BBOX] * 21}):
                with self.subTest(body=body):
                    self.assertEqual(self.preview(**body).status_code, 422)
            text = self.h.upload(visibility='kb')['document']['id']
            response = self.h.request('bob', 'POST', f'/documents/{text}/page-preview', {'page': 1})
            self.assertEqual(response.status_code, 422)
            with self.h.db.session() as session:
                session.get(DocumentVersion, self.version).state = 'pending'
            self.assertEqual(self.preview().status_code, 409)
            render.assert_not_called()

    def test_discards_png_when_sharing_is_revoked_during_render(self):
        def revoke(*args, **kwargs):
            with self.h.db.session() as session:
                revision = session.get(Document, self.document).revision
            self.h.service.set_visibility(Actor(self.h.users['alice']), self.document, 'private', [], expected_revision=revision)
            return white_png()

        with patch('rag_service.workspace_api.render_highlighted_page', side_effect=revoke):
            response = self.preview()
        self.assertEqual(response.status_code, 409)
        self.assertNotEqual(response.headers['Content-Type'], 'image/png')
        self.assertEqual(self.preview().status_code, 404)
        with self.h.db.session() as session:
            self.assertIsNone(session.scalar(select(Audit).where(Audit.action == 'document.page_preview')))

    def test_discards_png_if_active_version_changes_before_first_snapshot(self):
        snapshot = self.h.service.snapshot_fingerprint

        def change_version(actor, kb_id):
            with self.h.db.session() as session:
                doc = session.get(Document, self.document)
                if doc.active_version == self.version:
                    old = session.get(DocumentVersion, self.version)
                    replacement = DocumentVersion(id=new_id(), document_id=doc.id, file_key=old.file_key,
                        digest=old.digest, state='ready', run_id=new_id())
                    session.add(replacement)
                    session.flush()
                    doc.active_version = replacement.id
            return snapshot(actor, kb_id)

        with patch.object(self.h.service, 'snapshot_fingerprint', side_effect=change_version), \
             patch('rag_service.workspace_api.render_highlighted_page', return_value=white_png()):
            self.assertEqual(self.preview().status_code, 409)

    def test_handles_renderer_errors_without_internal_paths(self):
        for error, status in ((PreviewUnavailableError('D:/internal/private'), 503),
                              (TimeoutError('D:/internal/private'), 503),
                              (ValueError('页码超过 PDF 总页数'), 422)):
            with self.subTest(status=status), patch('rag_service.workspace_api.render_highlighted_page', side_effect=error):
                response = self.preview(version_id=None)
                self.assertEqual(response.status_code, status)
                self.assertNotIn('D:/internal', response.text)

    def test_preview_rate_limit(self):
        with patch('rag_service.workspace_api.render_highlighted_page', return_value=white_png()) as render:
            for _ in range(30):
                self.assertEqual(self.preview().status_code, 200)
            self.assertEqual(self.preview().status_code, 429)
        self.assertEqual(render.call_count, 30)


def source_preview_ui(api):
    from service_workspace import sources
    sources([{'source': 'source.pdf', 'doc_id': 'doc', 'version_id': 'a' * 32, 'page': 1,
              'text': 'source text', 'matched_provenances': [PROVENANCE]}], api=api, turn_id='turn')


def chunk_preview_ui(api):
    from workspace_ops_ui import document_tools
    document_tools(api, {'id': 'doc', 'name': 'source.PDF'}, can_manage=False)


def preview_ui(use_chunks, fail):
    import streamlit as st
    from tests.test_wave3b_visual_and_observability import chunk_preview_ui, source_preview_ui, white_png, PROVENANCE

    def api(method, path, **kwargs):
        import httpx
        st.session_state['requests'] = [*st.session_state.get('requests', []), (method, path, kwargs)]
        if method == 'GET':
            return httpx.Response(200, json={'version_id': 'a' * 32, 'profile': 'structured', 'limit': 20,
                'chunks': [{'page': 1, 'text': 'source text', 'provenance': [PROVENANCE]}]})
        if fail:
            response = httpx.Response(503, request=httpx.Request('POST', 'https://testserver' + path),
                                      json={'detail': 'PDF 原页预览暂不可用'})
            response.raise_for_status()
        return httpx.Response(200, content=white_png())

    (chunk_preview_ui if use_chunks else source_preview_ui)(api)


class PagePreviewUiTests(unittest.TestCase):
    def test_source_and_chunk_previews_are_opt_in_and_send_version_and_bboxes(self):
        for use_chunks in (False, True):
            with self.subTest(use_chunks=use_chunks):
                app = AppTest.from_function(preview_ui, args=(use_chunks, False)).run()
                if use_chunks:
                    app.checkbox(key='preview:doc').check().run()
                requests = app.session_state['requests'] if 'requests' in app.session_state else []
                self.assertFalse(any(method == 'POST' for method, _, _ in requests))
                next(item for item in app.checkbox if item.label == '查看原页高亮').check().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get('image') or app.get('imgs')), 1)
                self.assertEqual(app.session_state['requests'][-1],
                    ('POST', '/documents/doc/page-preview', {'json': {
                        'page': 1, 'version_id': 'a' * 32, 'bboxes': [BBOX]}}))

    def test_preview_ui_displays_api_error(self):
        app = AppTest.from_function(preview_ui, args=(False, True)).run()
        app.checkbox[0].check().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.error[0].value, 'PDF 原页预览暂不可用')

class RegistryTests(unittest.TestCase):
    def setUp(self):
        METRICS.reset()
        self.addCleanup(METRICS.reset)

    def test_prometheus_text_is_thread_safe_and_rejects_sensitive_labels(self):
        registry = MetricsRegistry()
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: registry.inc('rag_budget_rejections_total'), range(200)))
        registry.observe('rag_retrieval_duration_ms', 12.5)
        registry.observe('rag_retrieval_duration_ms', 2)
        registry.set_gauge('rag_chat_queue_depth', 2, {'state': 'queued'})
        text = registry.render_prometheus([('rag_chat_queue_depth', 3, {'state': 'running'})])
        self.assertEqual(_escape_label('a"b\\c\nd'), 'a\\"b\\\\c\\nd')
        self.assertTrue(text.endswith('\n'))
        self.assertIn('rag_budget_rejections_total 200\n', text)
        self.assertIn('rag_retrieval_duration_ms_count 2\n', text)
        self.assertIn('rag_retrieval_duration_ms_sum 14.5\n', text)
        self.assertIn('rag_chat_queue_depth{state="queued"} 2\n', text)
        self.assertIn('rag_chat_queue_depth{state="running"} 3\n', text)
        self.assertIn('rag_chat_queue_depth{state="running"} 0\n', registry.render_prometheus())
        self.assertEqual(len(text.splitlines()), len(set(text.splitlines())))
        names = re.findall(r'^# TYPE (\w+) (?:counter|gauge|summary)$', text, re.MULTILINE)
        self.assertEqual(len(names), 9)
        for name in names:
            self.assertRegex(text, rf'(?m)^# HELP {name} .+$')
        for private in ('unpublished question', 'secret-token', 'private-username'):
            with self.subTest(private=private):
                with self.assertRaises(ValueError):
                    registry.inc('rag_cache_events_total', labels={'result': private})
                with self.assertRaises(ValueError):
                    registry.set_gauge('rag_chat_queue_depth', private, {'state': 'queued'})
                self.assertNotIn(private, registry.render_prometheus())
        registry.reset()
        self.assertIn('rag_budget_rejections_total 0\n', registry.render_prometheus())

    def test_retrieval_cutoff_cache_and_usage_metrics(self):
        rows = [retrieval_fixtures.hit('sensitive content', 3), retrieval_fixtures.hit('other', 1)]
        db = retrieval_fixtures.core_fixtures.DB()
        db.search = Mock(return_value=retrieval_fixtures.raw_hits(rows))
        ranker = Mock()
        ranker.predict.return_value = [3, 2]
        with patch.dict(os.environ, {}, clear=True):
            hits = rag_core.retrieve('sensitive query', mode='bm25', db=db, min_score=2)
            self.assertEqual(len(hits), 1)
            rag_core.retrieve('sensitive query', mode='bm25', db=db, rerank=True, reranker=ranker, min_score=2)
            db.search.side_effect = RuntimeError('private service failure')
            with self.assertRaises(RuntimeError):
                rag_core.retrieve('sensitive query', mode='bm25', db=db)
        cache = SearchCache()
        self.assertIsNone(cache.get('private-cache-key'))
        cache.put('private-cache-key', hits)
        self.assertEqual(cache.get('private-cache-key'), hits)
        record_usage('generation', {'prompt_tokens': 7, 'completion_tokens': 2,
                                     'prompt_tokens_details': {'cached_tokens': 1}}, 'private-model')
        with trace_request() as trace:
            record_usage('generation', {'input_tokens': 4, 'output_tokens': 3}, 'private-model')
            self.assertEqual(trace.export()['token_totals']['input_tokens'], 4)
        text = METRICS.render_prometheus()
        for line in ('rag_retrieval_total{mode="bm25",rerank_triggered="false"} 2',
                     'rag_retrieval_total{mode="bm25",rerank_triggered="true"} 1',
                     'rag_retrieval_duration_ms_count 3', 'rag_score_cutoff_filtered_total 1',
                     'rag_cache_events_total{result="hit"} 1', 'rag_cache_events_total{result="miss"} 1',
                     'rag_llm_tokens_total{kind="input"} 11', 'rag_llm_tokens_total{kind="output"} 5',
                     'rag_llm_tokens_total{kind="cache_hit"} 1'):
            self.assertIn(line + '\n', text)
        for private in ('sensitive content', 'sensitive query', 'private-model', 'private-cache-key'):
            self.assertNotIn(private, text)


class ChatObservabilityApiTests(ServiceCase):
    def setUp(self):
        super().setUp()
        self.h.upload(visibility='kb')
        self.h.worker.run_once()
        self.policy = f'/knowledge-bases/{self.h.kb}/policy'
        self.operations = f'/knowledge-bases/{self.h.kb}/operations'
        self.thread = self.new_thread('alice')
        self.runs = self.h.app.state.chat_runs

    def new_thread(self, user, kb=None):
        return self.h.assert_ok(self.h.request(user, 'POST', '/threads', {'kb_id': kb or self.h.kb})).json()['id']

    def add_turn(self, tokens, *, thread=None, created_at=None):
        with self.h.db.session() as session:
            session.add(ChatTurn(thread_id=thread or self.thread, generation=0, question='private question',
                result={'answer': 'private answer', 'trace': tokens},
                created_at=time.time() if created_at is None else created_at))

    def add_run(self, state, *, user='alice', thread=None, created_at=None, wait=None, updated_at=None):
        identifier = new_id()
        created_at = float(int(time.time()) - 5) if created_at is None else created_at
        payload = {'question': 'private question'}
        if wait is not None:
            payload['started_at'] = created_at + wait
        with self.h.db.session() as session:
            session.add(ChatRun(id=identifier, user_id=self.h.users[user], thread_id=thread or self.thread,
                request_key=identifier, request_hash=identifier, owner=self.runs.owner, state=state,
                created_at=created_at, updated_at=time.time() if updated_at is None else updated_at,
                fingerprint=self.h.service.snapshot_fingerprint(Actor(self.h.users[user]), self.h.kb),
                payload=payload))
        return identifier

    def run_request(self, key):
        return self.h.client.post(f'/threads/{self.thread}/runs', json={'question': 'private question'},
            headers={'Authorization': 'Bearer ' + self.h.tokens['alice'], 'Idempotency-Key': key})

    def message(self):
        return self.h.request('alice', 'POST', f'/threads/{self.thread}/messages', {'question': 'private question'})

    def wait_for_run(self, identifier):
        for _ in range(100):
            response = self.h.assert_ok(self.h.request('alice', 'GET', f'/chat-runs/{identifier}'))
            row = response.json()
            if row['state'] in ('succeeded', 'failed', 'cancelled', 'interrupted'):
                return row
            time.sleep(.03)
        self.fail('Chat run did not reach a terminal state')

    def test_metrics_authentication_queue_cache_and_content_free_response(self):
        self.add_run('queued')
        self.add_run('running')
        self.add_run('succeeded')
        cache = self.h.service.search_cache
        cache.get('private question')
        cache.put('private question', [])
        cache.get('private question')
        with patch.dict(os.environ, {'SERVICE_METRICS_TOKEN': ''}):
            self.assertEqual(self.h.client.get('/metrics').status_code, 401)
            self.assertEqual(self.h.request('alice', 'GET', '/metrics').status_code, 403)
            self.assertEqual(self.h.request('bob', 'GET', '/metrics').status_code, 403)
            admin = self.h.assert_ok(self.h.request('admin', 'GET', '/metrics'))
        with patch.dict(os.environ, {'SERVICE_METRICS_TOKEN': 'metrics-secret'}):
            self.assertEqual(self.h.client.get('/metrics', params={'token': 'metrics-secret'}).status_code, 401)
            self.assertEqual(self.h.client.get('/metrics', headers={'Authorization': 'Bearer incorrect'}).status_code, 401)
            self.assertEqual(self.h.client.get('/metrics', headers={'Authorization': 'Basic metrics-secret'}).status_code, 401)
            self.assertEqual(self.h.request('admin', 'GET', '/metrics').status_code, 200)
            service = self.h.client.get('/metrics', headers={'Authorization': 'Bearer metrics-secret'})
        self.assertEqual(service.status_code, 200)
        self.assertEqual(service.text, admin.text)
        self.assertEqual(service.headers['Content-Type'], 'text/plain; version=0.0.4; charset=utf-8')
        self.assertEqual(service.headers['Cache-Control'], 'no-store')
        for name, label in (('rag_chat_queue_depth', 'state="queued"'),
                            ('rag_chat_queue_depth', 'state="running"'),
                            ('rag_search_cache_events', 'result="hit"'),
                            ('rag_search_cache_events', 'result="miss"')):
            self.assertIn(f'{name}{{{label}}} 1\n', service.text)
        for private in ('private question', 'private secret', 'alice', 'metrics-secret', *self.h.tokens.values()):
            self.assertNotIn(private, service.text)

    def test_metrics_admin_api_token_and_live_user_check(self):
        with self.h.db.session() as session:
            user = session.get(User, self.h.users['admin'])
            api_token = issue_token(session, user, seconds=60, kind='api', scopes=('knowledge:read',))
            mcp_token = issue_token(session, user, seconds=60, kind='mcp', scopes=('knowledge:read',))
        headers = {'Authorization': 'Bearer ' + api_token}
        self.assertEqual(self.h.client.get('/metrics', headers=headers).status_code, 200)
        self.assertEqual(self.h.client.get('/metrics', headers={'Authorization': 'Bearer ' + mcp_token}).status_code, 403)
        with self.h.db.session() as session:
            session.get(User, self.h.users['admin']).active = False
        self.assertEqual(self.h.client.get('/metrics', headers=headers).status_code, 401)

    def test_operations_retains_contract_with_scoped_states_and_wait_percentiles(self):
        bob_thread = self.new_thread('bob')
        self.add_run('queued', user='bob', thread=bob_thread)
        self.add_run('running', user='bob', thread=bob_thread, wait=.5)
        self.add_run('succeeded', wait=1)
        self.add_run('failed', wait=3)
        self.add_run('cancelled', wait=-1)
        self.add_run('interrupted', wait=2)
        self.add_run('interrupted', wait=180, created_at=time.time() - 31 * 86400)
        self.add_turn({'total_ms': 23, 'model_calls': [{'input_tokens': 900, 'output_tokens': 100,
                                                      'cache_hit_tokens': 50}]})
        initial = self.h.assert_ok(self.h.request('admin', 'GET', self.operations)).json()
        self.assertIsNone(initial['daily_token_budget'])
        self.assertFalse(initial['budget_exceeded'])
        self.h.assert_ok(self.h.request('alice', 'PUT', self.policy, {'daily_token_budget': 1000}))
        admin = self.h.assert_ok(self.h.request('admin', 'GET', self.operations)).json()
        bob = self.h.assert_ok(self.h.request('bob', 'GET', self.operations)).json()
        existing = {'scope', 'days', 'sample_limit', 'completed_turns', 'quality_statuses', 'reported_tokens',
                    'p50_ms', 'p95_ms', 'queued', 'running', 'cache', 'execution'}
        self.assertLessEqual(existing, admin.keys())
        self.assertEqual(admin['run_states'], dict.fromkeys(
            ('queued', 'running', 'succeeded', 'failed', 'cancelled', 'interrupted'), 1))
        self.assertEqual(admin['queue_wait_p50_ms'], 1500)
        self.assertAlmostEqual(admin['queue_wait_p95_ms'], 2850)
        self.assertEqual(bob['scope'], 'my_usage')
        self.assertEqual(bob['run_states'], {'queued': 1, 'running': 1, 'succeeded': 0, 'failed': 0,
                                             'cancelled': 0, 'interrupted': 0})
        self.assertEqual((bob['queue_wait_p50_ms'], bob['queue_wait_p95_ms']), (500, 500))
        self.assertEqual((admin['daily_tokens_used'], admin['daily_token_budget']), (1000, 1000))
        self.assertEqual(bob['daily_tokens_used'], 1000)
        self.assertTrue(admin['budget_exceeded'])
        self.assertEqual(admin['reported_tokens'], 1000)
        self.assertEqual(bob['reported_tokens'], 0)
        self.assertEqual(self.h.request('outsider', 'GET', self.operations).status_code, 404)

    def test_budget_day_uses_utc_plus_eight_and_counts_only_reported_tokens_for_the_kb(self):
        now = datetime(2026, 12, 21, 17, tzinfo=timezone.utc)
        start = datetime(2026, 12, 21, 16, tzinfo=timezone.utc).timestamp()
        totals = {'token_totals': {'input_tokens': 900, 'output_tokens': 100, 'cache_hit_tokens': 700}}
        self.add_turn(totals, created_at=start - .001)
        self.add_turn(totals, created_at=start + 86400)
        self.add_turn(totals, created_at=start)
        self.add_turn({'model_calls': [{'reported': False, 'input_tokens': 10000},
                                       {'reported': True, 'input_tokens': 1, 'output_tokens': 2}]},
                      created_at=start + 1)
        another = self.h.assert_ok(self.h.request('alice', 'POST', '/knowledge-bases',
            {'name': 'Other KB', 'org_id': self.h.org})).json()['id']
        self.add_turn(totals, thread=self.new_thread('alice', another), created_at=start)
        with patch.object(workspace_ops, 'datetime', wraps=datetime) as clock:
            clock.now.side_effect = lambda zone: now.astimezone(zone)
            self.assertEqual(workspace_ops.daily_tokens_used(self.h.service, self.h.kb), 1003)
            self.assertEqual(workspace_ops.daily_tokens_used(self.h.service, another), 1000)

    def test_budget_enforces_both_entry_points_with_audit_and_metric(self):
        for invalid in (999, 100_000_001, '1000', 1000.0, True):
            self.assertEqual(self.h.request('alice', 'PUT', self.policy, {'daily_token_budget': invalid}).status_code, 422)
        self.h.assert_ok(self.h.request('alice', 'PUT', self.policy, {'daily_token_budget': 1000}))
        self.assertEqual(self.h.request('bob', 'PUT', self.policy, {'daily_token_budget': None}).status_code, 403)
        self.add_turn({'token_totals': {'input_tokens': 700, 'output_tokens': 299}})
        self.assertEqual(self.message().status_code, 200)
        self.add_turn({'token_totals': {'input_tokens': 1}})
        for response in (self.message(), self.run_request('over-budget')):
            self.assertEqual(response.status_code, 429)
            self.assertIn('今日模型 Token 预算已用尽', response.json()['detail'])
        self.assertIn('rag_budget_rejections_total 2\n', METRICS.render_prometheus())
        with self.h.db.session() as session:
            entries = list(session.scalars(select(Audit).where(Audit.action == 'budget.exceeded')))
            self.assertEqual([(entry.target, entry.details) for entry in entries],
                             [(self.h.kb, {'used': 1000, 'limit': 1000})] * 2)
            self.assertIsNone(session.scalar(select(ChatRun)))

    def test_unconfigured_budget_skips_admission_accounting_and_run_can_succeed(self):
        self.add_turn({'token_totals': {'input_tokens': 100_000_001}})
        with patch.object(workspace_ops, '_daily_tokens_used', side_effect=AssertionError('unneeded accounting')):
            self.assertEqual(self.message().status_code, 200)
            accepted = self.h.assert_ok(self.run_request('unlimited')).json()
            self.assertEqual(self.wait_for_run(accepted['id'])['state'], 'succeeded')
        self.assertIn('rag_budget_rejections_total 0\n', METRICS.render_prometheus())
        self.assertIn('rag_chat_runs_total{state="succeeded"} 1\n', METRICS.render_prometheus())

    def test_worker_rechecks_budget_after_queue_and_existing_idempotency_key_replays(self):
        self.runs.execution = 'worker'
        self.h.assert_ok(self.h.request('alice', 'PUT', self.policy, {'daily_token_budget': 1000}))
        accepted = self.h.assert_ok(self.run_request('already-queued')).json()
        self.add_turn({'token_totals': {'input_tokens': 1000}})
        replay = self.h.assert_ok(self.run_request('already-queued')).json()
        self.assertEqual((replay['id'], replay['replayed']), (accepted['id'], True))
        self.assertTrue(self.h.client.portal.call(self.runs.dispatch))
        row = self.wait_for_run(accepted['id'])
        self.assertEqual(row['state'], 'failed')
        self.assertGreaterEqual(row['started_at'], row['created_at'])
        self.assertTrue(row['budget_exceeded'])
        self.assertEqual(self.h.answer_calls, [])
        self.assertEqual(self.message().status_code, 429)
        self.assertIn('rag_chat_runs_total{state="failed"} 1\n', METRICS.render_prometheus())

    def test_cancelled_and_interrupted_counters_track_transitions_not_polls(self):
        self.runs.execution = 'worker'
        queued = self.h.assert_ok(self.run_request('cancel-queued')).json()['id']
        for _ in range(2):
            self.assertEqual(self.h.request('alice', 'POST', f'/chat-runs/{queued}/cancel').json()['state'], 'cancelled')
        interrupted = self.add_run('running', wait=.5, updated_at=time.time() - 181)
        for _ in range(2):
            row = self.wait_for_run(interrupted)
            self.assertEqual(row['state'], 'interrupted')
            self.assertEqual(row['started_at'] - row['created_at'], .5)
        text = METRICS.render_prometheus()
        self.assertIn('rag_chat_runs_total{state="cancelled"} 1\n', text)
        self.assertIn('rag_chat_runs_total{state="interrupted"} 1\n', text)
