import json
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import answer_metrics, evaluate_file, load_cases, retrieval_metrics, run_evaluation


class EvaluationTests(unittest.TestCase):
    def test_cli_gate_fails_on_missing_recall_or_case_errors(self):
        from rag import main
        for report in [{'metrics': {'recall': 0}, 'error_count': 0},
                       {'metrics': {'recall': 1}, 'error_count': 1},
                       {'metrics': {'recall': None}, 'error_count': 0}]:
            with self.subTest(report=report), patch('sys.argv', ['rag.py', 'evaluate', '--mode', 'bm25', '--min-recall', '0.8']), \
                    patch('evaluation.evaluate_file', return_value=report), patch('sys.stdout', new_callable=io.StringIO), \
                    patch('sys.stderr', new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 1)

    def test_duplicate_chunks_do_not_inflate_document_rank(self):
        hits = [{'source': 'wrong', 'text': ''}] * 3 + [{'source': 'right', 'text': 'evidence'}]
        metrics = retrieval_metrics(hits, ['right'], ['evidence'])
        self.assertEqual(metrics['recall'], 1)
        self.assertEqual(metrics['mrr'], 0.5)
        self.assertEqual(metrics['precision'], 0.5)

    def test_source_match_without_expected_evidence_is_not_relevant(self):
        metrics = retrieval_metrics([{'source': 'right', 'text': 'wrong text'}], ['right'], ['evidence'])
        self.assertEqual(metrics['recall'], 0)

    def test_short_result_does_not_reduce_ideal_ndcg_denominator(self):
        metrics = retrieval_metrics([{'source': 'right'}], ['right', 'missing'], k=4)
        self.assertEqual(metrics['recall'], 0.5)
        self.assertLess(metrics['ndcg'], 1)

    def test_no_answer_and_citation_metrics(self):
        self.assertEqual(retrieval_metrics([{'source': 'x'}], [])['no_answer_false_positive'], 1)
        self.assertIsNone(retrieval_metrics([], [])['recall'])
        self.assertEqual(answer_metrics('向量[1]和[9]', [{}], ['向量'])['citation_validity'], 0.5)
        self.assertIsNone(answer_metrics('没有引用', [{}])['citation_validity'])

    def test_report_rewrite_errors_and_output(self):
        cases = [{'id': 'followup', 'question': '那它呢？', 'history': [{'role': 'user', 'content': 'Milvus'}],
                  'relevant_sources': ['a'], 'query_keywords': ['Milvus']}]
        seen = []

        def retrieve(q, **kwargs):
            seen.append(q)
            return [{'source': 'a', 'text': '向量'}]
        report = run_evaluation(cases, retriever=retrieve, answerer=lambda *a, **kw: '向量[1]')
        self.assertIn('Milvus', seen[0])
        self.assertEqual(report['metrics']['recall'], 1)
        self.assertEqual(report['metrics']['citation_validity'], 1)
        failed = run_evaluation(cases, retriever=lambda *a, **kw: 1 / 0)
        self.assertEqual(failed['error_count'], 1)
        self.assertIsNotNone(failed['cases'][0]['error'])
        with tempfile.TemporaryDirectory() as folder:
            dataset, output = Path(folder) / 'cases.jsonl', Path(folder) / 'out/report.json'
            dataset.write_text('\n'.join(json.dumps(c) for c in cases), encoding='utf-8')
            result = evaluate_file(dataset, output, retriever=retrieve)
            self.assertEqual(len(result['dataset_sha256']), 64)
            self.assertTrue(output.exists())
            dataset.write_text(json.dumps(cases[0]) + '\n' + json.dumps(cases[0]), encoding='utf-8')
            with self.assertRaises(ValueError):
                load_cases(dataset)
