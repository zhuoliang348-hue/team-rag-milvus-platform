"""Isolated Milvus BM25 A/B run on public synthetic documents only.

--answers explicitly enables the configured LLM. Never indexes/deletes the
user collection. Fixed fixture vectors are unused by BM25; no model downloads.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag_core as core
from evaluation import aggregate_rows, load_cases, percentile, run_evaluation
from quality import QualityConfig, LLMJudge


class FixtureEmbedding:
    def get_sentence_embedding_dimension(self):
        return 8

    def encode(self, texts, **kwargs):
        import numpy as np
        vectors = np.asarray([[b / 255 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def summarize(rows, answers, name):
    def subset(group):
        return {'count': len(group), 'metrics': aggregate_rows(group)}
    return {'arm': name, 'case_count': len(rows), 'error_count': sum(bool(r['error']) for r in rows),
        'metrics': aggregate_rows(rows),
        'by_split': {s: subset([r for r in rows if r['split'] == s]) for s in ('dev', 'test')},
        'by_tag': {t: subset([r for r in rows if t in r['tags']]) for t in sorted({t for r in rows for t in r['tags']})},
        'performance': {'latency_p50_ms': percentile([r['latency_ms'] for r in rows], .5),
            'latency_p95_ms': percentile([r['latency_ms'] for r in rows], .95),
            'token_totals': {key: sum(r.get('trace', {}).get('token_totals', {}).get(key, 0) for r in rows)
                             for key in ('input_tokens', 'output_tokens', 'cache_hit_tokens')},
            'offline_review_tokens': {key: sum(r.get('review_trace', {}).get('token_totals', {}).get(key, 0) for r in rows)
                             for key in ('input_tokens', 'output_tokens', 'cache_hit_tokens')}},
        'settings': {'mode': 'bm25', 'answers': answers, 'final_k': 4, 'rerank': False}, 'cases': rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--answers', action='store_true')
    parser.add_argument('--review', action='store_true', help='Separate reference-based model review (extra calls)')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--workers', type=int, default=3, choices=range(1, 5))
    parser.add_argument('--output', type=Path, default=core.ROOT / 'artifacts/phase1/retrieval-comparison.json')
    args = parser.parse_args()
    fixture = core.ROOT / 'evals/phase1'
    cases = load_cases(fixture / 'cases.jsonl')[:args.limit]
    if args.answers and not os.getenv('LLM_API_KEY'):
        raise ValueError('LLM_API_KEY required')
    original = core.COLLECTION
    collection = 'rag_phase1_verify_' + uuid.uuid4().hex
    db = core.milvus(timeout=10)
    before = list(core.collection_rows(db, fields=['id', 'source', 'doc_hash'])) if db.has_collection(original) else []
    report = {'kind': 'public-synthetic-milvus-bm25', 'started_at': time.time(), 'status': 'running',
        'dataset_sha256': hashlib.sha256((fixture / 'cases.jsonl').read_bytes()).hexdigest(),
        'source_sha256': {name: hashlib.sha256((core.ROOT / name).read_bytes()).hexdigest()
                          for name in ('quality.py', 'rag_core.py', 'evaluation.py', 'conversation.py')},
        'llm_model': os.getenv('LLM_MODEL'), 'workers': args.workers, 'collection': collection,
        'notes': ['固定测试向量仅用于建表，BM25不使用向量；本轮不代表稠密/混合检索模型收益。',
                  '测试资料与问题为公开合成内容，未发送用户文档。',
                  '关键词和引用编号指标不证明语义正确；拒答识别为规则近似，仍需人工复核。',
                  '模型证据检查通过率是内部检查结果，不是独立人工事实正确率。',
                  '计时包含网络、模型等待与检查；非生产负载压测，未测流式首字时间。']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    save()
    try:
        core.COLLECTION = collection
        core.ingest(data_dir=fixture / 'corpus', db=db, model=FixtureEmbedding())
        for name in ('baseline', 'guarded'):
            rows = []
            def evaluate(case):
                def retrieve(query, **kwargs):
                    client = core.milvus(timeout=10)
                    try:
                        return core.retrieve(query, db=client, recall_k=4 if name == 'baseline' else 20,
                                             rerank_k=4 if name == 'baseline' else 12, **kwargs)
                    finally:
                        client.close()
                single = run_evaluation([case], retriever=retrieve,
                    answerer=core.generate_answer if args.answers else None, mode='bm25',
                    quality_config=QualityConfig(mode='off' if name == 'baseline' else 'guarded'),
                    review_judge=LLMJudge() if args.review and args.answers else None,
                    rewrite_mode='rules')
                return single['cases'][0]
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(evaluate, case) for case in cases]
                for future in concurrent.futures.as_completed(futures):
                    rows.append(future.result())
                    report[name] = summarize(sorted(rows, key=lambda r: r['id']), args.answers, name)
                    save()
                    if len(rows) % 10 == 0:
                        print(name, len(rows), '/', len(cases), flush=True)
        report['status'] = 'completed'
    except Exception as exc:
        report['status'], report['error_type'] = 'failed', type(exc).__name__
        raise
    finally:
        # Delete only the unique fixture collection created by this invocation.
        core.COLLECTION = original
        try:
            if db.has_collection(collection):
                db.drop_collection(collection)
            after = list(core.collection_rows(db, fields=['id', 'source', 'doc_hash'])) if db.has_collection(original) else []
            normalize = lambda rows: sorted(json.dumps(r, sort_keys=True) for r in rows)
            report['original_collection_unchanged'] = normalize(before) == normalize(after)
            report['fixture_collection_removed'] = not db.has_collection(collection)
        finally:
            db.close()
            report['finished_at'] = time.time()
            save()


if __name__ == '__main__':
    main()
