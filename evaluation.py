"""Reproducible retrieval and answer checks; keyword checks are not factual judges."""
from __future__ import annotations

import hashlib
import json
import math
import os
import importlib.metadata
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from conversation import rewrite_query


def load_cases(path: Path) -> list[dict]:
    cases, ids = [], set()
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            if not isinstance(case, dict) or not isinstance(case.get('question'), str) or not case['question'].strip():
                raise ValueError('缺少 question')
            if not isinstance(case.get('id'), str) or not case['id'] or case['id'] in ids:
                raise ValueError('id 缺失或重复')
            for field in ('relevant_sources', 'relevant_texts', 'answer_keywords', 'query_keywords'):
                if field in case and (not isinstance(case[field], list) or
                                      any(not isinstance(x, str) or not x for x in case[field])):
                    raise ValueError(field + ' 必须是非空字符串列表')
            if 'relevant_sources' not in case:
                raise ValueError('必须标注 relevant_sources；空列表表示无答案问题')
            if not isinstance(case.get('history', []), list):
                raise ValueError('history 必须是列表')
            ids.add(case['id'])
            cases.append(case)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'评测集第 {number} 行无效：{exc}') from exc
    if not cases:
        raise ValueError('评测集不能为空')
    return cases


def retrieval_metrics(hits: list[dict], relevant_sources: list[str], relevant_texts=(), *, k=None, evidence=()) -> dict:
    """Rank distinct documents to avoid inflating scores with duplicate chunks."""
    # Versioned labels are authoritative. Filenames are display labels, not identity.
    expected = ({(e['document_id'], e['version_id']) for e in evidence} if evidence else set(relevant_sources))
    ranked, matched, seen = [], set(), set()
    for hit in hits:
        source = (hit.get('doc_id'), hit.get('version_id')) if evidence else hit['source']
        if source not in seen:
            ranked.append(source)
            seen.add(source)
        if source in expected and (evidence or not relevant_texts or any(t in hit.get('text', '') for t in relevant_texts)):
            matched.add(source)
    relevance = [int(s in matched) for s in ranked]
    dcg = sum(value / math.log2(rank + 2) for rank, value in enumerate(relevance))
    cutoff = len(hits) if k is None else k
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(expected), cutoff)))
    return {
        'recall': len(matched) / len(expected) if expected else None,
        'precision': len(matched) / len(ranked) if ranked else (0.0 if expected else 1.0),
        'mrr': next((1 / (i + 1) for i, x in enumerate(relevance) if x), 0.0) if expected else None,
        'ndcg': dcg / ideal if ideal else (0.0 if expected else None),
        'no_answer_false_positive': float(bool(hits)) if not expected else None,
    }


def evidence_metrics(hits, labels):
    """Require each quote in its own document/version/page, within the returned text."""
    found = [any(h.get('doc_id') == label['document_id'] and h.get('version_id') == label['version_id']
                 and h.get('page', 0) == label['page'] and label['quote'] in h.get('text', '') for h in hits)
             for label in labels]
    return {'evidence_recall': sum(found) / len(found) if found else None,
            'evidence_complete': float(all(found)) if found else None}


def answer_metrics(answer: str, hits: list[dict], keywords=()) -> dict:
    references = [int(x) for x in re.findall(r'\[(\d+)\]', answer)]
    valid = [1 <= x <= len(hits) for x in references]
    return {
        'keyword_coverage': sum(k.lower() in answer.lower() for k in keywords) / len(keywords) if keywords else None,
        'citation_validity': sum(valid) / len(valid) if references else None,
        'has_citation': float(bool(references)),
    }


def is_refusal(answer):
    return bool(re.search(r'没有足够信息|没有(?:检索到|提供|提及|说明)|资料不足|证据不足|无法(?:依据|确定|回答)|未(?:提供|提及|说明|给出)|不知道', answer))


def aggregate_rows(rows):
    names = {name for row in rows for name in row['metrics']}
    return {name: (sum(values) / len(values) if values else None)
            for name in sorted(names)
            for values in [[r['metrics'][name] for r in rows if r['metrics'].get(name) is not None]]}


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    return round(ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower), 2)


def run_evaluation(cases, *, retriever, answerer=None, mode='hybrid', k=4,
                   rerank=False, rewrite_mode='rules', rewrite_model=None,
                   quality_config=None, judge=None, review_judge=None, pipeline_runner=None,
                   allow_general_fallback=False, general_answerer=None) -> dict:
    if allow_general_fallback and (quality_config is None or answerer is None):
        raise ValueError('评测通用知识补充需要开启回答生成和质量流水线')
    results = []
    for case in cases:
        started = time.perf_counter()
        row = {'id': case['id'], 'question': case['question'], 'metrics': {}, 'error': None,
               'expected_sources': case['relevant_sources'], 'expected_texts': case.get('relevant_texts', []),
               'tags': case.get('tags', []), 'group': case.get('group'),
               'split': case.get('split', 'unspecified')}
        try:
            resolved = (None if pipeline_runner and quality_config is not None and answerer is not None else rewrite_query(case['question'], case.get('history', []),
                                     mode=rewrite_mode, model=rewrite_model))
            final = None
            if quality_config is not None and answerer is not None:
                from quality import run_pipeline
                captured = []
                def search(query, **kwargs):
                    found = retriever(query, **kwargs)[:k]
                    captured[:] = found
                    return found
                final = (pipeline_runner or run_pipeline)(case['question'], retriever=search, answerer=answerer,
                    history=case.get('history', []), mode=mode, k=k, rerank=rerank,
                    config=quality_config, judge=judge, rewrite_model=rewrite_model, rewrite_mode=rewrite_mode,
                    **({'allow_general_fallback': True, 'general_answerer': general_answerer} if allow_general_fallback else {}))
                hits = captured
                from conversation import QueryRewrite
                resolved = QueryRewrite(final['retrieval_query'], final['rewrite_reason'])
                row['quality'], row['trace'] = final['quality'], final['trace']
            else:
                from observability import trace_request, span
                with trace_request() as trace:
                    with span('retrieval'):
                        hits = retriever(resolved.query, mode=mode, k=k, rerank=rerank)[:k]
                    if answerer:
                        with span('generation'):
                            answer = answerer(case['question'], hits, history=case.get('history', []))
                    row['trace'] = trace.export()
            row['retrieval_query'], row['rewrite_reason'] = resolved.query, resolved.reason
            row['sources'] = [h['source'] for h in hits]
            row['evidence'] = [{key: h[key] for key in ('doc_id', 'version_id', 'chunk_index', 'source', 'page', 'text', 'score', 'score_kind') if key in h}
                               for h in hits]
            labels = case.get('evidence', [])
            row['metrics'] = retrieval_metrics(hits, case['relevant_sources'], case.get('relevant_texts', []), k=k, evidence=labels)
            at5 = retrieval_metrics(hits[:5], case['relevant_sources'], case.get('relevant_texts', []), k=5, evidence=labels)
            at10 = retrieval_metrics(hits[:10], case['relevant_sources'], case.get('relevant_texts', []), k=10, evidence=labels)
            # Cutoffs are on returned chunks, then distinct versioned documents are ranked.
            # Do not label a top-4 experiment as an @10 experiment.
            row['metrics'].update(document_recall_at_5=at5['recall'] if k >= 5 else None,
                                  mrr_at_10=at10['mrr'] if k >= 10 else None,
                                  ndcg_at_10=at10['ndcg'] if k >= 10 else None)
            if labels:
                row['metrics'].update(evidence_metrics(hits, labels))
                row['metrics']['evidence_recall_at_5'] = evidence_metrics(hits[:5], labels)['evidence_recall'] if k >= 5 else None
                row['metrics']['evidence_complete_at_10'] = evidence_metrics(hits[:10], labels)['evidence_complete'] if k >= 10 else None
                row['evidence_labels'] = labels
            terms = case.get('query_keywords', [])
            row['metrics']['query_keyword_coverage'] = sum(t.lower() in resolved.query.lower() for t in terms) / len(terms) if terms else None
            if answerer:
                answer = final['answer'] if final else answer
                row['answer'] = answer
                general = bool(final and final.get('answer_origin') == 'model_general')
                row['answer_origin'] = final.get('answer_origin', 'unknown') if final else 'unknown'
                if general:
                    row['fallback_reason'] = final['fallback_reason']
                row['metrics'].update(answer_metrics(answer, final['sources'] if final else hits, case.get('answer_keywords', [])))
                row['metrics']['general_fallback'] = float(general)
                if general:
                    # Lexical overlap in an unverified model answer is not KB answer accuracy.
                    row['metrics'].update(keyword_coverage=None, citation_validity=None, has_citation=0.0)
                status = final['quality']['status'] if final else 'legacy'
                refused = status == 'refused' if final and status != 'unverified' else is_refusal(answer)
                answerable = bool(case['relevant_sources'])
                row['metrics'].update(correct_refusal=float(refused) if not answerable else None,
                    false_refusal=float(refused) if answerable else None,
                    answer_failure=float(status in ('unavailable', 'rejected')),
                    evidence_check_pass=float(status == 'answered') if final and status != 'unverified' else None)
                if review_judge is not None and not general:
                    from observability import span, trace_request
                    row['online_latency_ms'] = round((time.perf_counter() - started) * 1000, 2)
                    with trace_request() as review_trace:
                        with span('offline_review'):
                            review = review_judge.review(resolved.query, answer, hits, case.get('reference_answer', ''))
                        row['review_trace'] = review_trace.export()
                    row['answer_review'] = review.model_dump()
                    row['metrics'].update(
                        judged_correct_refusal=float(review.reference_covered and review.supported_claims == review.total_claims) if not answerable else None,
                        judged_false_refusal=float(review.refused) if answerable else None,
                        reference_coverage=float(review.reference_covered),
                        faithfulness=review.supported_claims / review.total_claims if review.total_claims else None)
                if status == 'unavailable':
                    row['error'] = 'quality_unavailable'
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {exc}'
        row['latency_ms'] = row.get('online_latency_ms', round((time.perf_counter() - started) * 1000, 2))
        results.append(row)
    aggregate = aggregate_rows(results)
    return {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'settings': {'mode': mode, 'top_k': k, 'rerank': rerank, 'rewrite_mode': rewrite_mode,
                     'answers': answerer is not None,
                     'allow_general_fallback': allow_general_fallback,
                     'quality_mode': quality_config.mode if quality_config else 'legacy',
                     'answer_review': review_judge is not None},
        'case_count': len(results), 'error_count': sum(r['error'] is not None for r in results),
        'metrics': aggregate, 'cases': results,
        'by_split': {split: {'count': len(group), 'metrics': aggregate_rows(group)}
                     for split in sorted({r['split'] for r in results})
                     for group in [[r for r in results if r['split'] == split]]},
        'by_tag': {tag: {'count': len(group), 'metrics': aggregate_rows(group)}
                   for tag in sorted({t for r in results for t in r['tags']})
                   for group in [[r for r in results if tag in r['tags']]]},
        'performance': {'latency_p50_ms': percentile([r['latency_ms'] for r in results], .5),
                        'latency_p95_ms': percentile([r['latency_ms'] for r in results], .95),
                        'first_token_p50_ms': percentile([r['trace']['first_token_ms'] for r in results if r.get('trace', {}).get('first_token_ms') is not None], .5),
                        'usage_reported_cases': sum(r.get('trace', {}).get('usage_status') == 'reported' for r in results),
                        'cost': {'status': 'estimated' if all(r.get('trace', {}).get('cost', {}).get('status') == 'estimated' for r in results) else 'unknown',
                                 'per_case': [r.get('trace', {}).get('cost', {'status': 'unknown', 'amount': None}) for r in results]},
                        'token_totals': {key: sum(r.get('trace', {}).get('token_totals', {}).get(key, 0) for r in results)
                                         for key in ('input_tokens', 'output_tokens', 'cache_hit_tokens')}},
        'notes': ['有版本化证据时按文档ID和版本ID去重，否则兼容旧文件名标注。',
                  '@5/@10先截取返回片段，再对文档去重；文档命中与逐字证据命中分开统计。',
                  '空标注为无答案问题，单独统计误召回率。',
                  '关键词覆盖与引用编号有效性不能证明事实正确或证据支撑；仍需人工核对。',
                  '检索异常单列为错误，运行门槛检查时任何错误均判定失败。'],
    }


def evaluate_file(dataset: Path, output: Path, **kwargs) -> dict:
    from rag_core import COLLECTION, EMBED_MODEL, RERANK_MODEL
    report = run_evaluation(load_cases(dataset), **kwargs)
    report['dataset_sha256'] = hashlib.sha256(Path(dataset).read_bytes()).hexdigest()
    report['collection'] = COLLECTION
    report['embedding_model'] = EMBED_MODEL
    report['reranker_model'] = RERANK_MODEL
    report['llm_model'] = os.getenv('LLM_MODEL', 'deepseek-flash')
    report['runtime_versions'] = {}
    for package in ('pymilvus', 'langchain', 'langgraph', 'fastmcp', 'sentence-transformers'):
        try:
            report['runtime_versions'][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report
