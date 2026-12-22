import hashlib
import json
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import rag_core as core
from embedding_api import APIEmbedding, EmbeddingConfig
from observability import trace_request
from rag_service.api import Question, Search
from rag_service.business_eval import Strategy, split_for
from rag_service.retrieval_tools import DecomposedQueries, multi_search, plan_queries, plan_queries_smart
from rag_service.security import Actor, ServiceError
from rag_service.workspace_ops import ChatSettings
from structured_ingestion import Block, ParsedDocument, PipelineConfig, structured_chunks
from tests import test_rag_core as core_fixtures
from tests import test_service as service_fixtures
from tests import test_wave2_performance_and_scale as milvus_fixtures


def hit(text, score=1., *, source='one.md', **fields):
    return {'text': text, 'score': score, 'source': source, 'page': 1, 'score_kind': 'BM25', **fields}


def raw_hits(rows):
    return [[{'id': index, 'distance': row['score'],
              'entity': {key: value for key, value in row.items() if key not in ('score', 'score_kind')}}
             for index, row in enumerate(rows)]]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {}, clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def retrieve(self, rows, **options):
        db = core_fixtures.DB()
        db.search = Mock(return_value=raw_hits(rows))
        return core.retrieve('private query', mode='bm25', db=db, **options)

    def test_parent_dedup_preserves_ranked_representative_and_merges_provenance(self):
        first, shared, other = {'page': 1}, {'page': 2}, {'page': 3}
        parent = dict(doc_id='doc', version_id='v1', parent_id='p')
        representative = hit('best child', 6, provenance=[first, shared], **parent)
        rows = [representative, hit('second child', 5, provenance=[shared, other], **parent),
                hit('third child', 4, provenance=other, **parent),
                hit('new version', 3, **{**parent, 'version_id': 'v2'}),
                hit('other document', 2, **{**parent, 'doc_id': 'other'}),
                hit('other parent', 1, **{**parent, 'parent_id': 'other'})]
        merged, *rest = core.deduplicate_hits(rows)
        self.assertEqual(merged['text'], 'best child')
        self.assertEqual(merged['score'], 6)
        self.assertEqual(merged['provenance'], [first, shared])
        self.assertEqual(merged['matched_provenances'], [first, shared, other])
        self.assertEqual(merged['merged_siblings'], 2)
        self.assertNotIn('matched_provenances', representative)
        self.assertEqual(rest, rows[3:])
        self.assertEqual(len(core.deduplicate_hits([hit('first', parent_id='p'),
            hit('second', source='two.md', parent_id='p')])), 2)

    def test_parent_dedup_precedes_rerank_budget_and_top_k(self):
        rows = [hit('best', 5, parent_id='a'), hit('sibling', 4, parent_id='a'),
                hit('independent', 3, parent_id='b')]
        ranker = Mock()
        ranker.predict.return_value = [2, 1]
        selected = self.retrieve(rows, k=2, rerank=True, rerank_k=2, reranker=ranker, extra_fields=('parent_id',))
        ranker.predict.assert_called_once_with([['private query', 'best'], ['private query', 'independent']])
        self.assertEqual([row['text'] for row in selected], ['best', 'independent'])
        self.assertEqual(selected[0]['merged_siblings'], 1)
        self.assertNotIn('merged_siblings', selected[1])

    def test_legacy_exact_dedup_keeps_distinct_pages_and_ignores_blanks(self):
        rows = [hit('evidence', 3), hit(' evidence ', 2), hit('evidence', page=2), hit('   ')]
        selected = self.retrieve(rows)
        self.assertEqual([(row['text'], row['page']) for row in selected], [('evidence', 1), ('evidence', 2)])
        self.assertTrue(all('merged_siblings' not in row and 'matched_provenances' not in row for row in selected))

    def test_diversity_is_optional_and_backfills_in_rank_order(self):
        rows = [hit('a', 5, doc_id='', version_id='one'), hit('b', 4, doc_id='', version_id='one'),
                hit('c', 3, doc_id='', version_id='one'), hit('d', 2, version_id='two'),
                hit('e', 1, source='two.md')]
        fields = ('doc_id', 'version_id')
        self.assertEqual([h['text'] for h in self.retrieve(rows, k=3, extra_fields=fields)], ['a', 'b', 'c'])
        with patch.dict(os.environ, {'RAG_MAX_CHUNKS_PER_DOC': '1'}):
            self.assertEqual([h['text'] for h in self.retrieve(rows, k=3, extra_fields=fields)], ['a', 'd', 'e'])
            self.assertEqual([h['text'] for h in self.retrieve(rows, k=3, max_per_doc=2,
                                                               extra_fields=fields)], ['a', 'b', 'd'])
        self.assertEqual([h['text'] for h in self.retrieve(rows, k=4, max_per_doc=1, extra_fields=fields)],
                         ['a', 'd', 'e', 'b'])
        self.assertEqual([h['text'] for h in self.retrieve(rows[:3], k=3, max_per_doc=1, extra_fields=fields)],
                         ['a', 'b', 'c'])
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.retrieve(rows, max_per_doc=invalid)

    def test_diversity_retains_alternative_documents_with_a_tight_rerank_budget(self):
        rows = [hit('first', 5), hit('second', 4), hit('alternate', 3, source='two.md')]
        ranker = Mock()
        ranker.predict.return_value = [2., 1.]
        selected = self.retrieve(rows, k=2, rerank=True, rerank_k=2, reranker=ranker, max_per_doc=1)
        self.assertEqual([row['text'] for row in selected], ['first', 'alternate'])

    def test_rerank_policies_cover_every_decision(self):
        obvious = [hit('a', 5), hit('b', 1, source='two.md')]
        close = [hit('a', 5), hit('b', 3.5)]
        competing = [hit('a', 5), hit('b', 2), hit('c', 1, source='two.md')]
        cases = [
            ('query', obvious, {}, (False, 'disabled')),
            ('query', obvious, {'rerank': True}, (True, 'always')),
            ('query', obvious, {'rerank': True, 'rerank_policy': 'never'}, (False, 'disabled')),
            ('query', obvious[:1], {'rerank_policy': 'always'}, (True, 'always')),
            ('query', [], {'rerank_policy': 'always'}, (False, 'no_hits')),
            ('query', obvious[:1], {'rerank_policy': 'auto'}, (False, 'single_hit')),
            ('query', [], {'rerank_policy': 'auto'}, (False, 'single_hit')),
            ('query', obvious, {'rerank_policy': 'auto'}, (False, 'clear_winner')),
            ('query', close, {'rerank_policy': 'auto'}, (True, 'close_margin')),
            ('分析原因', obvious, {'rerank_policy': 'auto'}, (True, 'complex_query')),
            ('query', competing, {'rerank_policy': 'auto'}, (True, 'multi_doc_competition')),
            ('query', competing, {'rerank_policy': 'auto', 'margin': 1.4}, (False, 'clear_winner')),
        ]
        for question, rows, options, expected in cases:
            with self.subTest(expected=expected, options=options, count=len(rows)):
                self.assertEqual(core.should_rerank(question, rows, **options), expected)
        with self.assertRaises(ValueError):
            core.should_rerank('query', [], rerank_policy='invalid')

    def test_rerank_margins_follow_score_kind_and_allow_overrides(self):
        for kind, bottom, top in [('RRF', .020, .024), ('COSINE', .75, .80), ('BM25', 2, 3.5)]:
            rows = [hit('a', top, score_kind=kind), hit('b', bottom, score_kind=kind)]
            with self.subTest(kind=kind):
                self.assertEqual(core.should_rerank('query', rows, rerank_policy='auto'), (True, 'close_margin'))
                self.assertEqual(core.should_rerank('query', rows, rerank_policy='auto', margin=0),
                                 (False, 'clear_winner'))
        with patch.dict(os.environ, {'RAG_RERANK_AUTO_MARGIN': '5'}):
            self.assertEqual(core.should_rerank('query', [hit('a', 6), hit('b', 1)], rerank_policy='auto'),
                             (True, 'close_margin'))
        for invalid in (-1, float('inf'), float('nan')):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                core.should_rerank('query', rows, rerank_policy='auto', margin=invalid)

    def test_retrieve_gates_reranker_and_uses_the_actual_score_scale(self):
        ranker = Mock()
        ranker.predict.return_value = [.5, .2]
        environment = {'RAG_MIN_SCORE_BM25': '2', 'RAG_MIN_SCORE_RERANK': '.4'}
        with patch.dict(os.environ, environment), trace_request() as trace:
            best = self.retrieve([hit('a', 6), hit('b', 1)], rerank_policy='auto', reranker=ranker)
            ranker.predict.assert_not_called()
            reranked = self.retrieve([hit('a', 6), hit('b', 5)], rerank_policy='auto', reranker=ranker)
        ranker.predict.assert_called_once()
        self.assertEqual([(row['text'], row['score_kind']) for row in best], [('a', 'BM25')])
        self.assertEqual([(row['text'], row['score_kind']) for row in reranked], [('a', 'CrossEncoder')])
        stages = trace.export()['stages']
        self.assertEqual([stage['triggered'] for stage in stages if stage['name'] == 'rerank_gate'], [0, 1])
        self.assertEqual([(stage['hits'], stage['filtered_out']) for stage in stages
                          if stage['name'] == 'score_cutoff'], [(1, 1), (1, 1)])
        self.assertNotIn('private query', json.dumps(stages))

    def test_cutoff_defaults_to_off_and_empty_results_are_allowed(self):
        rows = [hit('a', .4), hit('b', .2)]
        self.assertEqual(core.apply_score_cutoff(rows, mode='bm25'), rows)
        with patch.dict(os.environ, {'RAG_MIN_SCORE_BM25': '.4', 'RAG_MIN_SCORE_DENSE': '.3',
                                     'RAG_MIN_SCORE_HYBRID': '.5', 'RAG_MIN_SCORE_RERANK': '.6'}):
            for mode, expected in [('bm25', .4), ('dense', .3), ('hybrid', .5)]:
                self.assertEqual(core.resolve_min_score(mode), expected)
            self.assertEqual(core.resolve_min_score('dense', reranked=True), .6)
            self.assertEqual(core.apply_score_cutoff(rows, mode='bm25'), rows[:1])
            self.assertEqual(core.apply_score_cutoff(rows, mode='bm25', min_score=.2), rows)
            self.assertEqual(self.retrieve(rows, min_score=.5), [])
        for invalid in ('nan', '-inf', 'incorrect'):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                core.apply_score_cutoff(rows, mode='bm25', min_score=invalid)

    def test_rank_filters_cannot_hide_a_milvus_acl_violation(self):
        fixtures = milvus_fixtures.ConnectionsTests()
        model = APIEmbedding(EmbeddingConfig(dimensions=2))
        self.addCleanup(model.close)
        db = fixtures.client(model)
        authorized = db.search.return_value[0][0]
        db.search.return_value[0].append({'id': 2, 'distance': .01,
            'entity': {**authorized['entity'], 'run_id': 'unauthorized'}})
        index = fixtures.index(model, lambda: db)
        self.addCleanup(fixtures.doCleanups)
        with self.assertRaises(ServiceError) as raised:
            index.search('query', mode='bm25', k=1, min_score=.5, **fixtures.search_args)
        self.assertEqual(raised.exception.status, 503)


class CrossPageTests(unittest.TestCase):
    def chunks(self, blocks, config):
        with TemporaryDirectory() as name:
            path = Path(name) / 'example.md'
            path.write_text('document', encoding='utf-8')
            return structured_chunks(path, path.parent, config, parsed=ParsedDocument(blocks, {}))[1]

    def test_default_pipeline_manifest_matches_original_and_bridge_keeps_two_provenances(self):
        with patch.dict(os.environ, {'RAG_CROSS_PAGE_BRIDGE': '1'}):
            bridged = PipelineConfig.from_env()
            self.assertTrue(bridged.cross_page_bridge)
            self.assertFalse(PipelineConfig.from_env(cross_page_bridge=False).cross_page_bridge)
        default = PipelineConfig(cross_page_bridge=False)
        original_fields = ('backend', 'ocr', 'child_tokens', 'parent_tokens', 'tokenizer',
                           'timeout', 'context_chars', 'revision', 'embedding_model', 'embedding', 'packages')
        original_manifest = {key: default.manifest()[key] for key in original_fields}
        self.assertEqual(default.manifest(), original_manifest)
        self.assertEqual(default.pipeline_id,
                         hashlib.sha256(json.dumps(original_manifest, sort_keys=True).encode()).hexdigest())
        self.assertEqual(bridged.manifest()['cross_page_bridge'], True)
        self.assertNotEqual(default.pipeline_id, bridged.pipeline_id)
        blocks = [Block('同一段落从本页开始', page=1, section=['介绍'], bbox=[1, 2, 3, 4]),
                  Block('在第二页结束。', page=2, section=['介绍'], bbox=[2, 3, 4, 5])]
        old = self.chunks(blocks, default)
        new = self.chunks(blocks, bridged)
        self.assertEqual(len({row['parent_id'] for row in old}), 2)
        self.assertEqual(len({row['parent_id'] for row in new}), 1)
        self.assertEqual(new[0]['page'], 1)
        self.assertEqual(new[0]['parent_text'], blocks[0].text + '\n\n' + blocks[1].text)
        self.assertEqual([(p['page'], p['bbox']) for p in new[0]['provenance']],
                         [(block.page, block.bbox) for block in blocks])

    def test_bridge_requires_adjacency_paragraphs_section_punctuation_and_budgets(self):
        config = PipelineConfig(cross_page_bridge=True, child_tokens=64, parent_tokens=64)
        first = Block('这段尚未结束', page=1, section=['章'])
        second = Block('接下来是正文。', page=2, section=['章'])
        invalid = [
            [first, Block(second.text, page=3, section=['章'])],
            [first, Block(second.text, page=2, section=['另一章'])],
            [first, Block(second.text, page=2, section=['章'], kind='heading')],
            [first, Block('', page=1, section=['章']), second],
            [Block('word ' * 40, page=1), Block('word ' * 40, page=2)],
        ]
        invalid.extend([Block(first.text + mark + ' ', page=1, section=['章']), second] for mark in '。！？!?.；;')
        for blocks in invalid:
            with self.subTest(blocks=blocks):
                rows = self.chunks(blocks, config)
                self.assertTrue(rows)
                self.assertTrue(all(len({p['page'] for p in row['provenance']}) == 1 for row in rows))
        tokenizer = Mock()
        tokenizer.encode.return_value = [1]
        with patch('structured_ingestion.encoding', return_value=tokenizer):
            rows = self.chunks([Block('汉' * 2000, page=1), Block('字' * 2000, page=2)], config)
        self.assertEqual(len({row['parent_id'] for row in rows}), 2)


class PlannerTests(unittest.TestCase):
    question = '比较数据库甲与数据库乙的事务隔离'

    def model(self, output=None, error=None):
        model = Mock()
        invoke = model.with_structured_output.return_value.invoke
        invoke.return_value = output
        invoke.side_effect = error
        return model

    def test_rules_do_not_invoke_models_and_are_the_default(self):
        model = self.model(error=AssertionError)
        expected = (plan_queries(self.question), 'bounded_rules')
        with patch.dict(os.environ, {'RAG_DECOMPOSE_MODE': 'rules'}):
            self.assertEqual(plan_queries_smart(self.question, model=model), expected)
        self.assertEqual(plan_queries_smart(self.question, mode='rules', model=model), expected)
        model.with_structured_output.assert_not_called()

    def test_auto_uses_bounded_structured_untrusted_question(self):
        model = self.model({'queries': ['  甲的事务隔离  ', '甲的事务隔离', '乙的事务隔离']})
        with patch.dict(os.environ, {'RAG_DECOMPOSE_MODE': 'auto', 'LLM_API_KEY': 'offline'}), \
                patch('rag_service.retrieval_tools.create_chat_model', return_value=model) as create:
            planned = plan_queries_smart(self.question)
        self.assertEqual(planned, (['甲的事务隔离', '乙的事务隔离'], 'bounded_llm'))
        create.assert_called_once_with(role='rewrite', timeout=10, max_retries=0)
        model.with_structured_output.assert_called_once_with(DecomposedQueries, method='function_calling')
        messages = model.with_structured_output.return_value.invoke.call_args.args[0]
        self.assertIn('低信任', messages[0][1])
        self.assertEqual(json.loads(messages[1][1]), {'question': self.question})
        oversized = self.model(DecomposedQueries(queries=[' ' * 10, '字' * 2200]))
        self.assertEqual(plan_queries_smart(self.question, mode='auto', model=oversized), (['字' * 2000], 'bounded_llm'))

    def test_auto_falls_back_for_missing_credentials_timeout_errors_and_invalid_output(self):
        expected = (plan_queries(self.question), 'bounded_rules_fallback')
        with patch.dict(os.environ, {'LLM_API_KEY': ''}), patch('rag_service.retrieval_tools.create_chat_model') as create:
            self.assertEqual(plan_queries_smart(self.question, mode='auto'), expected)
        create.assert_not_called()
        for model in (self.model(error=TimeoutError), self.model(error=RuntimeError), self.model(),
                      self.model({'queries': []}), self.model({'queries': [' ']}),
                      self.model({'queries': ['a', 'b', 'c', 'd']})):
            with self.subTest(model=model):
                self.assertEqual(plan_queries_smart(self.question, mode='auto', model=model), expected)
        with self.assertRaises(ValueError):
            plan_queries_smart(self.question, mode='invalid')

    def test_recovery_is_opt_in_and_limited_to_first_two_missing_queries(self):
        queries = plan_queries(self.question)
        search = Mock(side_effect=lambda query, **options: [hit(query)] if options['mode'] == 'hybrid' else [])
        _, stopped = multi_search(self.question, search, mode='dense', decompose_mode='rules')
        self.assertEqual(search.call_count, 3)
        self.assertNotIn('recovered_queries', stopped)
        search.reset_mock()
        rows, plan = multi_search(self.question, search, mode='dense', decompose_mode='rules',
                                  recover_missing=True, min_score=.1, max_per_doc=1)
        self.assertEqual(search.call_count, 5)
        self.assertEqual(plan['recovered_queries'], queries[:2])
        self.assertEqual(plan['missing_queries'], queries[2:])
        self.assertEqual(plan['hit_counts'], dict(zip(queries, [1, 1, 0])))
        self.assertEqual({row['text'] for row in rows}, set(queries[:2]))
        self.assertEqual([call.args[0] for call in search.call_args_list[-2:]], queries[:2])
        self.assertTrue(all(call.kwargs == {'mode': 'hybrid', 'k': 4, 'min_score': .1, 'max_per_doc': 1}
                            for call in search.call_args_list[-2:]))

    def test_hybrid_fallback_uses_authorized_keyword_search_and_propagates_denials(self):
        search = Mock(side_effect=[[], [hit('evidence')]])
        rows, plan = multi_search('single', search, mode='hybrid', min_score=.1,
                                  decompose_mode='rules', recover_missing=True)
        self.assertEqual(search.call_args.kwargs, {'mode': 'bm25', 'k': 4, 'min_score': .1})
        self.assertEqual(plan['recovered_queries'], ['single'])
        self.assertEqual(rows[0]['matched_queries'], ['single'])
        with self.assertRaises(ServiceError):
            multi_search('single', Mock(side_effect=[[], ServiceError(409, 'revoked')]), mode='bm25',
                         decompose_mode='rules', recover_missing=True)


class ServiceIntegrationTests(unittest.TestCase):
    search_options = {'rerank_policy': 'auto', 'min_score': .2, 'max_per_doc': 1}

    def setUp(self):
        self.h = service_fixtures.ServiceTests(methodName='runTest')
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        self.doc = self.h.upload(text='Milvus 保存向量。')['document']['id']
        self.h.worker.run_once()
        self.grant([self.h.users['bob']])

    def grant(self, readers):
        self.h.assert_ok(self.h.request('alice', 'PUT', f'/documents/{self.doc}/permissions',
                                       {'visibility': 'private', 'readers': readers}))

    def test_cache_isolated_by_each_option_and_rechecks_revocation(self):
        h = self.h
        actor = Actor(h.users['bob'])
        cases = [self.search_options, {**self.search_options, 'rerank_policy': 'never'},
                 {**self.search_options, 'min_score': .4}, {**self.search_options, 'max_per_doc': 2}]
        for options in cases:
            for _ in range(2):
                rows = h.service.search(actor, h.kb, 'search', mode='bm25', **options)
                self.assertEqual([row['doc_id'] for row in rows], [self.doc])
        self.assertEqual(len(h.index.calls), len(cases))
        self.assertEqual([{key: call[key] for key in self.search_options} for call in h.index.calls], cases)
        with patch.dict(os.environ, {'RAG_MIN_SCORE_BM25': '0.1'}):
            h.service.search(actor, h.kb, 'search', mode='bm25')
        with patch.dict(os.environ, {'RAG_MIN_SCORE_BM25': '0.9'}):
            h.service.search(actor, h.kb, 'search', mode='bm25')
        self.assertEqual(len(h.index.calls), len(cases) + 2)
        self.grant([])
        for options in cases:
            self.assertEqual(h.service.search(actor, h.kb, 'search', mode='bm25', **options), [])
        self.assertEqual(len(h.index.calls), len(cases) + 2)

    def test_search_endpoint_and_personal_settings_validate_and_forward_options(self):
        h = self.h
        body = {'kb_id': h.kb, 'question': 'Milvus', 'mode': 'bm25', **self.search_options}
        result = h.assert_ok(h.request('bob', 'POST', '/search', body)).json()
        self.assertEqual([row['doc_id'] for row in result['hits']], [self.doc])
        call = h.index.calls[-1]
        self.assertEqual({key: call[key] for key in self.search_options}, self.search_options)
        for invalid in ({'min_score': 'NaN'}, {'max_per_doc': 0}, {'rerank_policy': 'sometimes'}):
            response = h.request('bob', 'POST', '/search', {**body, **invalid})
            self.assertEqual(response.status_code, 422)
        path = f'/knowledge-bases/{h.kb}/chat-settings'
        options = {**self.search_options, 'decompose': True, 'decompose_mode': 'auto', 'recover_missing': True}
        h.assert_ok(h.request('bob', 'PUT', path, options))
        saved = ChatSettings.model_validate({key: value for key, value in
            h.assert_ok(h.request('bob', 'GET', path)).json().items() if key != 'revision'})
        self.assertEqual(saved.search_options(), self.search_options)
        self.assertEqual((saved.decompose_mode, saved.recover_missing), ('auto', True))
        self.assertEqual(Search(kb_id=h.kb, question='test').search_options(), {})
        self.assertEqual(Strategy().model_dump(exclude_none=True), {
            'mode': 'bm25', 'top_k': 4, 'rerank': False, 'quality': 'off', 'allow_general_fallback': False})
        self.assertNotIn('recover_missing', Question(question='test').run_payload())

    def test_inline_and_queued_chat_use_authorized_search_for_llm_plan_and_recovery(self):
        h = self.h
        h.upload(text='其他可见文档', visibility='kb', name='excluded.md')
        h.worker.run_once()
        queries = ['向量存储', '使用的数据库']
        model = Mock()
        model.with_structured_output.return_value.invoke.return_value = {'queries': queries}
        original = h.index.search

        def index_search(query, **kwargs):
            self.assertEqual([version[0] for version in kwargs['versions']], [self.doc])
            self.assertEqual({key: kwargs[key] for key in self.search_options}, self.search_options)
            if query == queries[1] and kwargs['mode'] == 'bm25':
                return []
            return original(query, **kwargs)

        body = {'question': '项目怎样保存向量？', 'mode': 'bm25', 'decompose': True, 'decompose_mode': 'auto',
                'recover_missing': True, 'filters': {'document_ids': [self.doc]}, **self.search_options}
        with patch.object(h.index, 'search', side_effect=index_search) as called, \
                patch.dict(os.environ, {'LLM_API_KEY': 'offline', 'RAG_DECOMPOSE_MODE': 'rules'}), \
                patch('rag_service.retrieval_tools.create_chat_model', return_value=model):
            for queued in (False, True):
                with self.subTest(queued=queued):
                    h.service.search_cache = type(h.service.search_cache)()
                    called.reset_mock()
                    thread = h.assert_ok(h.request('bob', 'POST', '/threads', {'kb_id': h.kb})).json()['id']
                    if queued:
                        run = h.assert_ok(h.client.post(f'/threads/{thread}/runs', json=body, headers={
                            'Authorization': 'Bearer ' + h.tokens['bob'], 'Idempotency-Key': 'wave3a-recovery'})).json()
                        deadline = time.monotonic() + 10
                        while time.monotonic() < deadline:
                            state = h.assert_ok(h.request('bob', 'GET', f'/chat-runs/{run["id"]}')).json()
                            if state['state'] in ('succeeded', 'failed', 'cancelled'):
                                break
                            time.sleep(.02)
                        self.assertEqual(state['state'], 'succeeded', state)
                        result = state['result']
                    else:
                        result = h.assert_ok(h.request('bob', 'POST', f'/threads/{thread}/messages', body)).json()
                    self.assertEqual([row['doc_id'] for row in result['sources']], [self.doc])
                    plan = result['retrieval_plan'][0]
                    self.assertEqual(plan['planning'], 'bounded_llm')
                    self.assertEqual(plan['queries'], queries)
                    self.assertEqual(plan['recovered_queries'], [queries[1]])
                    self.assertEqual(plan['missing_queries'], [])
                    self.assertEqual(called.call_count, 3)
                    self.assertEqual(called.call_args.args[0], queries[1])
                    self.assertEqual(called.call_args.kwargs['mode'], 'hybrid')

    def test_recovery_fails_closed_if_access_is_revoked_in_flight(self):
        h = self.h
        thread = h.assert_ok(h.request('bob', 'POST', '/threads', {'kb_id': h.kb})).json()['id']
        original = h.index.search

        def index_search(query, **kwargs):
            if kwargs['mode'] == 'bm25':
                return []
            rows = original(query, **kwargs)
            self.assertEqual([row['doc_id'] for row in rows], [self.doc])
            self.grant([])
            return rows

        with patch.object(h.index, 'search', side_effect=index_search) as called:
            result = h.request('bob', 'POST', f'/threads/{thread}/messages',
                {'question': '向量库', 'mode': 'bm25', 'decompose': True, 'decompose_mode': 'rules',
                 'recover_missing': True})
        self.assertEqual(result.status_code, 409, result.text)
        self.assertEqual([call.kwargs['mode'] for call in called.call_args_list], ['bm25', 'hybrid'])
        self.assertEqual(h.answer_calls, [])

    def test_business_evaluation_strategy_reaches_search(self):
        h = self.h
        version = h.service.snapshot(Actor(h.users['alice']), h.kb)['versions'][0][1]
        path = f'/knowledge-bases/{h.kb}/evaluation-datasets'
        case = {'id': 'positive', 'question': '如何保存向量？', 'group': self.doc, 'review_status': 'approved',
                'reference_answer': 'Milvus 保存向量。',
                'evidence': [{'document_id': self.doc, 'version_id': version, 'quote': 'Milvus'}]}
        dataset = h.assert_ok(h.request('alice', 'POST', path, {'name': 'Wave 3A', 'cases': [case]})).json()
        report = h.assert_ok(h.request('alice', 'POST', f'{path}/{dataset["id"]}/compare',
            {'strategies': [self.search_options], 'split': split_for(self.doc), 'min_cases': 1})).json()['reports'][0]
        self.assertEqual(report['error_count'], 0, report['cases'])
        self.assertEqual({key: report['strategy'][key] for key in self.search_options}, self.search_options)
        self.assertEqual({key: h.index.calls[-1][key] for key in self.search_options}, self.search_options)
