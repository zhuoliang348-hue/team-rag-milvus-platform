"""Bounded ACL scaling benchmark against the real service + Milvus search path.

Synthetic precomputed vectors, BM25 only: these results measure permissions and
storage, not embedding/answer quality, external latency or production capacity.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import percentile
from observability import trace_request
from rag_service.retrieval_tools import SearchCache
from rag_service.vectors import scope_filter
from scripts.retrieval_fixture import workspace, document, grant


class LoadEmbedding:
    def __init__(self, dimension):
        self.dimension = dimension

    def get_sentence_embedding_dimension(self):
        return self.dimension


def measure(w, count, concurrency, requests, warm, round_id):
    from sqlalchemy import event
    local = threading.local()

    def before(*_):
        local.started = time.perf_counter()

    def after(*_):
        local.sql_ms = getattr(local, 'sql_ms', 0) + (time.perf_counter() - local.started) * 1000

    event.listen(w['db'].engine, 'before_cursor_execute', before)
    event.listen(w['db'].engine, 'after_cursor_execute', after)
    service = w['service']
    service.search_cache = SearchCache(maximum=128 if warm else 0)
    query = '公开测试 anchor0000'
    # Prewarm engines and the shared process-local cache. Excluded from timing.
    service.search(w['reader'], w['kb'], query, mode='bm25')

    def once(index):
        local.sql_ms = 0
        started = time.perf_counter()
        with trace_request() as trace:
            try:
                hits = service.search(w['reader'], w['kb'], query, mode='bm25')
                allowed = {d['doc_id'] for d in w['documents'][:count]}
                if (count == 0 and hits) or any(h['doc_id'] not in allowed for h in hits):
                    raise AssertionError('ACL leakage')
                if count and not hits:
                    raise AssertionError('Expected searchable authorized evidence')
                error = None
            except Exception as exc:
                error = type(exc).__name__
            data = trace.export()
        return {'request': index, 'round': round_id, 'trace_id': data['trace_id'], 'error': error,
                'latency_ms': round((time.perf_counter() - started) * 1000, 2),
                'sql_execution_ms': round(local.sql_ms, 2), 'stages': data['stages']}
    started = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            rows = list(pool.map(once, range(requests)))
    finally:
        event.remove(w['db'].engine, 'before_cursor_execute', before)
        event.remove(w['db'].engine, 'after_cursor_execute', after)
    duration = time.perf_counter() - started
    return rows, duration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--documents', type=int, default=1000)
    p.add_argument('--chunks', type=int, nargs='+', default=[10000])
    p.add_argument('--visible', type=int, nargs='+', default=[0, 10, 100, 500, 1000])
    p.add_argument('--concurrency', type=int, nargs='+', default=[1, 5])
    p.add_argument('--requests', type=int, default=12)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--dimension', type=int, default=2560)
    p.add_argument('--postgres', action='store_true')
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/retrieval-acl-audit/acl.json')
    args = p.parse_args()
    if not (1 <= args.documents <= 2000 and 8 <= args.dimension <= 4096 and 1 <= args.rounds <= 5 and
            1 <= args.requests <= 200 and all(args.documents <= n <= 100000 for n in args.chunks) and
            all(0 <= n <= args.documents for n in args.visible) and all(1 <= c <= 20 for c in args.concurrency)):
        p.error('Workload outside bounded benchmark limits')
    import shutil
    # Conservative lower-bound guard: vectors + indexes need more than raw payload.
    estimate = max(args.chunks) * args.dimension * 4 * 4
    if shutil.disk_usage(ROOT).free < estimate + 2 * 1024 ** 3:
        p.error('Insufficient D: free space for the requested scale; lower --chunks')
    report = {'kind': 'synthetic-acl-performance', 'status': 'running', 'experiments': [],
              'source_sha256': {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                               for name in ('scripts/benchmark_acl.py', 'rag_service/service.py', 'rag_service/vectors.py', 'rag_core.py')},
              'external_model_calls': 0, 'vector_kind': 'precomputed constant, not quality evaluation',
              'mode': 'bm25', 'dimension': args.dimension, 'documents': args.documents,
              'rounds': args.rounds, 'requests_per_round': args.requests, 'estimated_storage_bytes': estimate,
              'notes': ['闭环固定请求数微基准，非持续压测、非公网HTTP或LLM全链路容量。',
                        '直接调用Service.search，使用合成Actor；不包含HTTP鉴权与登录令牌链检查。',
                        '并发是同一reader的并发请求，热缓存共享该用户键；不等同多个独立登录用户。',
                        'SQL执行耗时不含连接池等待；快照阶段含数据库与Python构建。',
                        'cold表示禁用结果缓存，Milvus/操作系统已预热；不表示重启数据库。',
                        'CPU、容器RSS、连接池等待与流式撤权需专项观测，未测量项不填零。']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    save()
    try:
        for total in args.chunks:
            with workspace('acl', LoadEmbedding(args.dimension), postgres=args.postgres) as w:
                report['database'] = w['database']
                docs = [document(w, 'same-name.md', hashlib.sha256(str(i).encode()).hexdigest(),
                                 (total + args.documents - 1 - i) // args.documents) for i in range(args.documents)]
                w['documents'] = docs
                vector = [1.] + [0.] * (args.dimension - 1)
                for start in range(0, total, 128):
                    w['client'].insert(collection_name=w['collection'], data=[{
                        **docs[i % len(docs)], 'text': f'公开测试 anchor{i % len(docs):04d} 资料，仅用于权限规模测量。',
                        'page': 0, 'chunk_index': i // len(docs), 'dense': vector}
                        for i in range(start, min(start + 128, total))])
                w['client'].flush(collection_name=w['collection'])
                w['client'].load_collection(w['collection'])
                # Single-variable design: ACL sweep at concurrency 1, then concurrency at max ACL.
                workloads = [(v, 1, 'authorization') for v in args.visible]
                workloads += [(max(args.visible), c, 'concurrency') for c in args.concurrency if c != 1]
                for visible, concurrency, axis in workloads:
                    grant(w, docs[:visible])
                    versions = w['service'].snapshot(w['reader'], w['kb'])['versions']
                    expression = scope_filter(w['org'], w['kb'], versions) if versions else ''
                    for warm in (False, True):
                        rows, elapsed = [], 0.
                        for run in range(args.rounds):
                            batch, seconds = measure(w, visible, concurrency, args.requests, warm, run)
                            rows.extend(batch); elapsed += seconds
                        stages = {name: percentile([sum(s['duration_ms'] for s in r['stages'] if s['name'] == name)
                                  for r in rows], .95) for name in sorted({s['name'] for r in rows for s in r['stages']})}
                        item = {'axis': axis, 'collection': w['collection'], 'chunks': total, 'visible': visible,
                                'concurrency': concurrency, 'cache': 'hot' if warm else 'disabled',
                                'filter_bytes': len(expression.encode()), 'requests': len(rows),
                                'errors': sum(r['error'] is not None for r in rows), 'throughput_rps': round(len(rows) / elapsed, 2),
                                'p50_ms': percentile([r['latency_ms'] for r in rows], .5),
                                'p95_ms': percentile([r['latency_ms'] for r in rows], .95),
                                'sql_execution_p95_ms': percentile([r['sql_execution_ms'] for r in rows], .95),
                                'stage_p95_ms': stages, 'rows': rows}
                        report['experiments'].append(item); save()
                        print(total, visible, concurrency, item['cache'], item['p95_ms'], 'ms; errors', item['errors'], flush=True)
            report['temporary_resources_cleaned'] = True
        report['status'] = 'completed'
    except Exception as error:
        report.update(status='failed', failure_type=type(error).__name__)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
