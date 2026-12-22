import json
import os
import unittest
from unittest.mock import patch

from observability import record_usage, span, trace_request
from quality import (Assessment, CitationEvidence, Grounding, QualityConfig, guard_agent_result,
                     run_pipeline, verify_answer)

HITS = [{'source': 'a.md', 'page': 1, 'text': 'Milvus 存储向量。', 'score': .03, 'score_kind': 'RRF'}]


class Judge:
    def __init__(self, enough=True):
        self.enough = enough
        self.calls = 0

    def assess(self, question, hits):
        self.calls += 1
        return Assessment(sufficient=self.enough and bool(hits), evidence_ids=[1] if hits else [],
                          retry_query='Milvus 向量存储')

    def ground(self, question, answer, hits):
        return Grounding(supported=True, evidence=[CitationEvidence(reference=1, quote='Milvus 存储向量。')])


class QualityTests(unittest.TestCase):
    def run_case(self, **kwargs):
        options = dict(retriever=lambda *a, **kw: HITS, answerer=lambda *a, **kw: 'Milvus 存储向量。[1]',
                       judge=Judge(), config=QualityConfig(), rewrite_mode='rules')
        options.update(kwargs)
        return run_pipeline('Milvus 是什么？', **options)

    def test_pass_with_valid_evidence_and_trace(self):
        result = self.run_case()
        self.assertEqual(result['quality']['status'], 'answered')
        self.assertEqual(len(result['sources']), 1)
        self.assertEqual([s['name'] for s in result['trace']['stages']],
                         ['rewrite', 'retrieval', 'evidence_check', 'generation', 'answer_check'])

    def test_no_answer_is_refused_without_generation(self):
        result = self.run_case(judge=Judge(False), answerer=lambda *a, **kw: self.fail('generation called'))
        self.assertEqual(result['quality']['status'], 'refused')
        self.assertLessEqual(result['quality']['retrieval_attempts'], 2)
        self.assertEqual(result['sources'], [])

    def test_retry_recovers_with_authorized_retriever(self):
        calls = []
        def search(query, **kwargs):
            calls.append(query)
            return [] if len(calls) == 1 else HITS
        result = self.run_case(retriever=search)
        self.assertEqual(result['quality']['status'], 'answered')
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1], 'Milvus 向量存储')

    def test_retry_budget_and_repetition_are_bounded(self):
        result = self.run_case(config=QualityConfig(max_retries=0), judge=Judge(False))
        self.assertEqual(result['quality']['retrieval_attempts'], 1)
        with patch('quality.time.monotonic', side_effect=[0, 99]):
            result = self.run_case(config=QualityConfig(retry_budget_seconds=1), judge=Judge(False))
        self.assertEqual(result['quality']['retrieval_attempts'], 1)

    def test_judge_failure_is_unavailable_not_correct_refusal(self):
        class Broken(Judge):
            def assess(self, *args):
                raise RuntimeError('secret credential and document')
        result = self.run_case(judge=Broken())
        self.assertEqual(result['quality']['status'], 'unavailable')
        self.assertNotIn('secret', json.dumps(result))

    def test_invalid_ids_never_select_evidence(self):
        class Bad(Judge):
            def assess(self, *args):
                return Assessment(sufficient=True, evidence_ids=[99])
        self.assertEqual(self.run_case(judge=Bad())['quality']['status'], 'unavailable')

    def test_wrong_missing_or_out_of_range_citation_is_rejected(self):
        for answer in ('存储向量', '存储向量[0]', '存储向量[9]'):
            with self.subTest(answer=answer):
                self.assertEqual(self.run_case(answerer=lambda *a, **kw: answer)['quality']['status'], 'rejected')

    def test_fabricated_quote_cannot_pass(self):
        class Forged(Judge):
            def ground(self, *args):
                return Grounding(supported=True, evidence=[CitationEvidence(reference=1, quote='完全不存在的证据')])
        self.assertFalse(verify_answer('q', '事实[1]', HITS, Forged()))

    def test_section_evidence_matches_generation_and_rejects_unseen_tail(self):
        from quality import evidence_payload
        from rag_core import format_context
        hits = [{**HITS[0], 'section_path': 'B70备用模式' + '长' * 300 + 'UNSEEN'}]
        class SectionJudge(Judge):
            quote = 'B70备用模式'
            def ground(self, *args):
                return Grounding(supported=True, evidence=[CitationEvidence(reference=1, quote=self.quote)])
        judge = SectionJudge()
        self.assertIn('B70备用模式', format_context(hits))
        self.assertNotIn('UNSEEN', evidence_payload(hits)[0]['section_path'])
        self.assertTrue(verify_answer('q', 'B70备用模式[1]', hits, judge))
        judge.quote = 'UNSEEN'
        self.assertFalse(verify_answer('q', 'UNSEEN[1]', hits, judge))

    def test_semantic_rejection_keeps_draft_out_of_result(self):
        class Unsupported(Judge):
            def ground(self, *args):
                return Grounding(supported=False, evidence=[])
        result = self.run_case(judge=Unsupported(), answerer=lambda *a, **kw: '错误的数字999[1]')
        self.assertNotIn('999', json.dumps(result))

    def test_agent_tool_knowledge_also_checked_and_tool_draft_removed(self):
        result = guard_agent_result({'answer': '错误999[1]', 'sources': HITS,
            'tool_calls': [{'tool': 'mcp_search_docs', 'output': '错误999'}]}, 'q',
            retriever=lambda *a, **kw: HITS, answerer=lambda *a, **kw: '',
            judge=Judge(False), config=QualityConfig(max_retries=0))
        self.assertEqual(result['quality']['status'], 'refused')
        self.assertNotIn('999', json.dumps(result))

    def test_calculator_without_documents_is_not_subject_to_knowledge_gate(self):
        result = {'answer': '2', 'sources': [], 'tool_calls': [{'tool': 'calculator'}], 'route': 'agent'}
        self.assertIs(guard_agent_result(result, '1+1', retriever=None, answerer=None), result)

    def test_legacy_mode_explicitly_reports_unverified(self):
        self.assertEqual(self.run_case(config=QualityConfig(mode='off'))['quality']['status'], 'unverified')

    def test_trace_has_no_content_and_accumulates_usage(self):
        with trace_request() as trace:
            with span('test') as fields:
                fields.update(hits=1, question='secret', token='secret')
                record_usage('model', {'prompt_tokens': 12, 'completion_tokens': 3, 'prompt_cache_hit_tokens': 4})
            exported = trace.export()
        self.assertEqual(exported['token_totals']['input_tokens'], 12)
        self.assertEqual(exported['token_totals']['cache_hit_tokens'], 4)
        self.assertNotIn('secret', json.dumps(exported))

    def test_dataset_100_cases_and_disjoint_topic_groups(self):
        from evaluation import load_cases
        from rag_core import ROOT
        cases = load_cases(ROOT / 'evals/phase1/cases.jsonl')
        self.assertEqual(len(cases), 100)
        dev = {r['id'].split('-')[1] for r in cases if r['split'] == 'dev'}
        test = {r['id'].split('-')[1] for r in cases if r['split'] == 'test'}
        self.assertFalse(dev & test)

    def test_unavailable_is_counted_as_evaluation_error(self):
        from evaluation import run_evaluation
        class Broken(Judge):
            def assess(self, *args):
                raise ValueError('failed')
        report = run_evaluation([{'id': 'x', 'question': 'q', 'relevant_sources': []}],
            retriever=lambda *a, **kw: HITS, answerer=lambda *a, **kw: '',
            quality_config=QualityConfig(), judge=Broken())
        self.assertEqual(report['error_count'], 1)
        self.assertEqual(report['metrics']['correct_refusal'], 0)

    def test_reference_review_is_separate_from_keyword_refusal(self):
        from evaluation import run_evaluation
        from quality import AnswerReview
        class Reviewer:
            def review(self, *args):
                return AnswerReview(refused=False, reference_covered=True, supported_claims=1, total_claims=1)
        report = run_evaluation([{'id': 'x', 'question': 'q', 'relevant_sources': ['a.md'],
                                  'reference_answer': 'Milvus存储向量'}],
            retriever=lambda *a, **kw: HITS,
            answerer=lambda *a, **kw: 'Milvus存储向量[1]，资料没有提供其它细节。', review_judge=Reviewer())
        self.assertEqual(report['metrics']['judged_false_refusal'], 0)
        self.assertEqual(report['metrics']['faithfulness'], 1)
        self.assertIn('review_trace', report['cases'][0])

    def test_correct_no_answer_uses_reference_and_support_not_judge_refusal_wording(self):
        from evaluation import run_evaluation
        from quality import AnswerReview
        class Reviewer:
            def review(self, *args):
                return AnswerReview(refused=False, reference_covered=True, supported_claims=1, total_claims=1)
        report = run_evaluation([{'id': 'x', 'question': 'q', 'relevant_sources': [],
                                  'reference_answer': '资料不足'}], retriever=lambda *a, **kw: HITS,
            answerer=lambda *a, **kw: '资料不足', review_judge=Reviewer())
        self.assertEqual(report['metrics']['judged_correct_refusal'], 1)


if __name__ == '__main__':
    unittest.main()
