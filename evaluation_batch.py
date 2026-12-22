"""Four-arm, paginated evaluation. No model calls or data writes at import time."""
from __future__ import annotations

from evaluation import aggregate_rows, percentile

STRATEGIES = [dict(mode=m, top_k=10, rerank=r, quality='off', allow_general_fallback=False)
              for m, r in [('bm25', False), ('dense', False), ('hybrid', False), ('hybrid', True)]]
ARM_NAMES = ('A_bm25', 'B_dense', 'C_hybrid', 'D_hybrid_rerank')


def summarize(rows):
    return {'case_count': len(rows), 'error_count': sum(bool(r.get('error')) for r in rows),
            'metrics': aggregate_rows(rows),
            'reported_token_totals': {key: sum(r.get('trace', {}).get('token_totals', {}).get(key, 0) for r in rows)
                                      for key in ('input_tokens', 'output_tokens', 'cache_hit_tokens')},
            'usage_reported_cases': sum(r.get('trace', {}).get('usage_status') == 'reported' for r in rows),
            'latency_p50_ms': percentile([r['latency_ms'] for r in rows], .5),
            'latency_p95_ms': percentile([r['latency_ms'] for r in rows], .95),
            'by_tag': {t: {'count': len(group), 'metrics': aggregate_rows(group)}
                       for t in sorted({t for r in rows for t in r.get('tags', [])})
                       for group in [[r for r in rows if t in r.get('tags', [])]]}}


def ranking(row):
    return (row.get('retrieval_query'), [(h.get('doc_id'), h.get('version_id'), h.get('page'),
             h.get('chunk_index'), h.get('text')) for h in row.get('evidence', [])], bool(row.get('error')))


def four_way(compare, expected_ids, *, split='calibration', min_cases=20, answers=False):
    """compare(body) may be HTTP or the existing service function. Fail on drift/gaps.

    C is repeated as a consistency control, then discarded. Latency percentiles
    are computed from individual rows, never averaged across pages.
    """
    if not 1 <= min_cases <= 100:
        raise ValueError('min_cases must be 1..100 per dataset/split')
    if not 1 <= min_cases <= 100:
        raise ValueError('min_cases must be 1..100 per dataset/split')
    if not expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError('Expected case IDs must be nonempty and unique')
    rows = {name: [] for name in ARM_NAMES}
    frozen = None
    for offset in range(0, len(expected_ids), 20):
        control = None
        for indices in ((0, 1, 2), (2, 3)):
            payload = compare(dict(split=split, offset=offset, answers=answers, min_cases=1,
                recall_k=20, rerank_k=20, rewrite_mode='rules',
                strategies=[STRATEGIES[i] for i in indices]))
            signature = tuple(payload[key] for key in ('dataset_id', 'dataset_revision', 'dataset_sha256',
                                                       'collection', 'fingerprint', 'eligible_count'))
            if frozen is not None and signature != frozen:
                raise ValueError('Dataset, permissions, index or configuration changed during batch')
            frozen = signature
            if payload['eligible_count'] != len(expected_ids) or len(payload['reports']) != len(indices):
                raise ValueError('Eligible count or strategy count mismatch')
            for index, report in zip(indices, payload['reports']):
                if report['strategy'] != STRATEGIES[index]:
                    raise ValueError('Strategy configuration mismatch')
                page = report['cases']
                if [r['id'] for r in page] != expected_ids[offset:offset + 20]:
                    raise ValueError('Duplicate, missing or reordered cases in page')
                if index == 2:
                    signature_c = [ranking(r) for r in page]
                    if control is not None:
                        if signature_c != control:
                            raise ValueError('Repeated hybrid control produced different evidence')
                        continue
                    control = signature_c
                rows[ARM_NAMES[index]].extend(page)
    arms = {}
    for name, cases in rows.items():
        summary = summarize(cases)
        metrics = summary['metrics']
        gates = {'sample_count': len(cases) >= min_cases, 'no_errors': summary['error_count'] == 0,
                 'evidence_recall': metrics.get('evidence_recall') is not None and metrics['evidence_recall'] >= .9}
        if answers:
            gates.update(false_refusal=metrics.get('false_refusal') is not None and metrics['false_refusal'] <= .05,
                         correct_refusal=metrics.get('correct_refusal') is not None and metrics['correct_refusal'] >= .9)
        arms[name] = {**summary, 'gates': gates, 'passed': all(gates.values()), 'cases': cases}
    return {'arms': arms, 'frozen': dict(zip(('dataset_id', 'dataset_revision', 'dataset_sha256', 'collection',
                                            'fingerprint', 'eligible_count'), frozen)),
            'repeated_hybrid_control_equal': True,
            'cutoff': 'first 5/10 returned chunks, then distinct document_id/version_id',
            'thresholds': {'min_cases': min_cases, 'min_evidence_recall': .9,
                           'max_false_refusal': .05, 'min_correct_refusal': .9}}
