"""Real configured Embedding + reranker, on existing public synthetic fixtures.

Development evidence only; does not approve cases or report business accuracy.
All model calls use the public synthetic evals/phase1 corpus. No private input flag.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import rag_core as core
from evaluation import load_cases, run_evaluation
from evaluation_batch import ARM_NAMES, STRATEGIES, summarize
from rag_service.business_eval import split_for
from scripts.retrieval_fixture import workspace, document, grant


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=24)
    p.add_argument('--postgres', action='store_true')
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/retrieval-acl-audit/development.json')
    args = p.parse_args()
    if not 4 <= args.limit <= 100:
        p.error('limit must be 4..100')
    fixture = ROOT / 'evals/phase1'
    all_cases = load_cases(fixture / 'cases.jsonl')
    extra_texts = {
        'demo-table.md': '| 项目 | 当前值 |\n|---|---|\n| 备份保留期 | 30天 |\n| 索引批次 | 16 |',
        'demo-current.md': '公开合成产品 Atlas v2 的默认保留期为30天，当前正式版本是v2。',
        'demo-retired.md': '公开合成产品 Atlas v1 的默认保留期为7天。此旧版已废止。',
        'demo-hidden.md': '仅供合成权限负例：公开测试代号 hidden-canary 的编号为7624。'}
    extra_cases = [
        dict(id='target-table', question='表格中的备份保留期和索引批次各是多少？', relevant_sources=['demo-table.md'], tags=['table']),
        dict(id='target-cross', question='Atlas当前版本与表格中的备份保留期分别是什么？', relevant_sources=['demo-current.md', 'demo-table.md'], tags=['cross_document']),
        dict(id='target-version', question='Atlas当前默认保留期是7天还是30天？', relevant_sources=['demo-current.md'], tags=['version_conflict']),
        dict(id='target-no-permission', question='hidden-canary的编号是多少？', relevant_sources=[], tags=['no_permission', 'unanswerable']),
        dict(id='target-missing', question='Atlas部署服务器的管理员密码是什么？', relevant_sources=[], tags=['missing', 'unanswerable']),
        dict(id='target-table-paraphrase', question='旧备份最多能保留多久才清理？', relevant_sources=['demo-table.md'], tags=['table', 'paraphrase'])]
    # Deterministic balanced selection rather than first-N same-family questions.
    buckets = {t: [c for c in all_cases if t in c['tags']] for t in sorted({t for c in all_cases for t in c['tags']})}
    selected, seen = [], set()
    base_limit = max(0, args.limit - len(extra_cases))
    while len(selected) < min(base_limit, len(all_cases)):
        for bucket in buckets.values():
            if bucket:
                case = bucket.pop(0)
                if case['id'] not in seen:
                    selected.append(copy.deepcopy(case)); seen.add(case['id'])
                if len(selected) >= base_limit:
                    break
    selected.extend(extra_cases[:args.limit - len(selected)])
    for case in selected:
        case.setdefault('reference_answer', '')
    report = {'kind': 'public-synthetic-development', 'review_status': 'draft', 'business_score': None,
              'status': 'running', 'started_at': time.time(), 'arms': {},
              'thresholds': {'promotion_requires_human_approved_business_cases': True},
              'settings': {'top_k': 10, 'recall_k': 20, 'rerank_k': 20, 'rewrite_mode': 'rules',
                           'index_profile': 'legacy isolated fixture', 'chunk_size_chars': 350, 'overlap_chars': 60,
                           'inline_fixtures': 'one short chunk per source',
                           'generation': False, 'retrieval_cache': 'disabled; real model call per dense/hybrid query'},
              'notes': ['公开合成旧样例，开发验证，非人工业务标注、非独立盲测。',
                        '本轮不调参，按文档家族重新划分；不能与旧dev/test数字直接比较。',
                        '无答案检索命中不代表生成错误；未调用生成模型。']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    save()
    try:
        model = core.embedding_model()
        from embedding_api import APIEmbedding
        if not isinstance(model, APIEmbedding):
            raise ValueError('Expected configured real Qwen APIEmbedding, not fixture vectors')
        reranker = core.reranker_model()
        # Exclude lazy loading and first model initialization from request timings.
        reranker.predict([['公开预热', '公开预热资料']])
        report['reranker'] = {'model': core.RERANK_MODEL, 'class': type(reranker).__name__,
                              'device': str(getattr(reranker, 'device', 'remote')), 'simulated': False,
                              'revision': getattr(getattr(getattr(reranker, 'model', None), 'config', None), '_commit_hash', None)}
        if type(reranker).__name__ == 'CrossEncoder':
            from huggingface_hub import try_to_load_from_cache
            weight = (Path(core.RERANK_MODEL) / 'model.safetensors' if Path(core.RERANK_MODEL).is_dir() else
                      try_to_load_from_cache(core.RERANK_MODEL, 'model.safetensors'))
            if isinstance(weight, (str, Path)) and Path(weight).is_file():
                weight = Path(weight)
                with weight.open('rb') as stream:
                    report['reranker']['weights_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
                report['reranker']['snapshot_revision'] = weight.parent.name if weight.parent.parent.name == 'snapshots' else None
        model.encode_query('公开合成评测预热')
        report['embedding'] = model.manifest()
        with workspace('eval', model, postgres=args.postgres) as w:
            report.update(collection=w['collection'], database=w['database'])
            sources, manifests = {}, []
            for path in sorted((fixture / 'corpus').glob('*.md')):
                digest, chunks = core.file_chunks(path, fixture / 'corpus')
                meta = document(w, path.name, digest, len(chunks))
                vectors = model.encode([c['text'] for c in chunks], normalize_embeddings=True)
                w['client'].insert(collection_name=w['collection'], data=[{**c, **meta, 'dense': v.tolist()} for c, v in zip(chunks, vectors)])
                sources[path.name] = (meta, chunks)
                manifests.append({'file': path.name, 'sha256': digest, 'chunks': len(chunks),
                                  'pages': sorted({c['page'] for c in chunks})})
            for name, text in extra_texts.items():
                digest = hashlib.sha256(text.encode()).hexdigest()
                chunks = [dict(text=text, page=0, chunk_index=0)]
                meta = document(w, name, digest, 1)
                vector = model.encode([text], normalize_embeddings=True)[0]
                w['client'].insert(collection_name=w['collection'], data=[{**chunks[0], **meta, 'dense': vector.tolist()}])
                sources[name] = (meta, chunks)
                manifests.append(dict(file=name, sha256=digest, chunks=1, pages=[0], origin='synthetic-inline'))
            from rag_service.models import DocumentMetadata
            with w['db'].session() as session:
                session.add(DocumentMetadata(document_id=sources['demo-retired.md'][0]['doc_id'], payload={'status': 'retired'}))
            grant(w, [m for name, (m, _) in sources.items() if name != 'demo-hidden.md'])
            w['client'].flush(collection_name=w['collection'])
            w['client'].load_collection(w['collection'])
            for case in selected:
                # A topic's paraphrases and followups share the same evidence family.
                group = 'synthetic:' + ','.join(sorted(case['relevant_sources'])) if case['relevant_sources'] else 'synthetic:unanswerable'
                if any(s in ('demo-current.md', 'demo-table.md') for s in case['relevant_sources']):
                    group = 'synthetic:Atlas-family'
                case.update(group=group, split=split_for(group), review_status='draft', evidence=[])
                for source in case['relevant_sources']:
                    meta, chunks = sources[source]
                    # Whole source fact is an exact, inspectable synthetic evidence label.
                    chunk = chunks[0]
                    quote = case['reference_answer']
                    if not quote or quote not in chunk['text']:
                        quote = chunk['text'].split('\n\n')[-1].strip()
                    case['evidence'].append(dict(document_id=meta['doc_id'], version_id=meta['version_id'], page=chunk['page'], quote=quote))
                case['answerable'] = bool(case['relevant_sources'])
            report['source_manifest'] = manifests
            report['case_manifest'] = selected
            report['manifest_sha256'] = hashlib.sha256(json.dumps([manifests, selected], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            report['source_code_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                for name in ('evaluation.py', 'rag_core.py', 'rag_service/vectors.py', 'rag_service/service.py')}
            original_retrieve = core.retrieve
            candidates_c, candidate_checks = {}, []
            def checked_retrieve(q, **kw):
                limit, do_rerank = kw.pop('k'), kw.pop('rerank')
                hits = original_retrieve(q, k=20, rerank=False, **kw)
                identity = [(h.get('doc_id'), h.get('version_id'), h.get('page'), h['text']) for h in hits]
                if kw['mode'] == 'hybrid':
                    if do_rerank:
                        if candidates_c.get(q) != identity:
                            raise ValueError('Hybrid candidate set changed; discard comparison')
                        candidate_checks.append(True)
                        hits = core.rerank_hits(q, hits[:20], reranker)
                    else:
                        candidates_c[q] = identity
                return hits[:limit]
            from unittest.mock import patch
            for name, strategy in zip(ARM_NAMES, STRATEGIES):
                # Disable only this fixture service's result cache, leaving security intact.
                from rag_service.retrieval_tools import SearchCache
                w['service'].search_cache = SearchCache(maximum=0)
                with patch.object(core, 'retrieve', checked_retrieve):
                    result = run_evaluation(selected, retriever=lambda q, **kw: w['service'].search(w['reader'], w['kb'], q,
                        recall_k=20, rerank_k=20, **kw), mode=strategy['mode'], k=10, rerank=strategy['rerank'], rewrite_mode='rules')
                report['arms'][name] = {**summarize(result['cases']), 'cases': result['cases']}
                save()
                print(name, 'cases', result['case_count'], 'errors', result['error_count'], flush=True)
            report['same_hybrid_candidates_verified'] = len(candidate_checks) == len(selected) and all(candidate_checks)
            report['status'] = 'completed'
        report['temporary_resources_cleaned'] = True
    except Exception as error:
        report.update(status='failed', failure_type=type(error).__name__)
        # Adapter/provider exception text is deliberately not exported.
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
