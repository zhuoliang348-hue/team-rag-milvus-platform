"""Parse/chunk/evidence acceptance; real scoped Milvus BM25, no cloud LLM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rag_core as core
from rag_service.config import Settings
from rag_service.vectors import MilvusIndex
from structured_ingestion import ParseError, PipelineConfig, structured_chunks
from tests.fakes import Embedding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profiles', nargs='+', default=['legacy', 'basic', 'docling'], choices=['legacy', 'basic', 'docling'])
    parser.add_argument('--output', type=Path, default=core.ROOT / 'artifacts/phase2/comparison.json')
    args = parser.parse_args()
    corpus = core.ROOT / 'evals/phase2/corpus'
    cases = json.loads((corpus.parent / 'cases.json').read_text(encoding='utf-8'))
    db = core.milvus(timeout=10)
    existing = db.list_collections()
    def metadata(name):
        iterator = db.query_iterator(collection_name=name, filter='', output_fields=['id', 'doc_hash'],
                                     batch_size=500, consistency_level='Strong')
        try:
            rows = []
            while batch := iterator.next():
                rows.extend(batch)
            return sorted(json.dumps(r, sort_keys=True) for r in rows)
        finally:
            iterator.close()
    snapshots = {name: metadata(name) for name in existing
                 if name in (core.COLLECTION, Settings.from_env().collection)}
    report = {'kind': 'public-synthetic-parsing-bm25', 'status': 'running', 'profiles': {},
              'notes': ['固定测试向量不用于BM25，未调用云端模型。',
                        '证据覆盖要求同一命中文本包含题目指定的字段、数值和条件，不代表真实业务答案正确率。']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    try:
        for profile in args.profiles:
            collection = 'rag_phase2_bench_' + uuid.uuid4().hex
            settings = Settings('sqlite://', corpus, collection=collection,
                                index_profile='legacy' if profile == 'legacy' else 'structured_v2')
            index = MilvusIndex(settings, model=Embedding())
            if profile != 'legacy':
                index.pipeline = PipelineConfig.from_env(backend=profile)
            result = {'parse': [], 'cases': [], 'collection': collection}
            report['profiles'][profile] = result
            versions, chunk_counts = [], {}
            try:
                index.ensure(db, 512)
                for path in sorted(corpus.iterdir()):
                    if path.suffix not in ('.pdf', '.md', '.docx'):
                        continue
                    started = time.perf_counter()
                    row = {'source': path.name, 'status': 'ok'}
                    try:
                        if profile == 'legacy':
                            digest, chunks = core.file_chunks(path, corpus)
                            details = {'backend': 'legacy'}
                            if not chunks:
                                raise ParseError('empty', 'No text')
                        else:
                            digest, chunks, details = structured_chunks(path, corpus, index.pipeline, title=path.name)
                        row['report'] = details
                        row['chunks'] = len(chunks)
                        row['stored_text_utf8_bytes'] = sum(len(c.get(key, '').encode()) for c in chunks
                                                           for key in ('text', 'body_text', 'parent_text'))
                        text = '\n'.join(c['text'] for c in chunks)
                        if path.name == 'two-column.pdf':
                            markers = ['LEFT-FIRST', 'LEFT-LAST', 'RIGHT-FIRST', 'RIGHT-LAST']
                            positions = [text.find(marker) for marker in markers]
                            row['column_reading_order'] = all(p >= 0 for p in positions) and positions == sorted(positions)
                        if path.name == 'pump.docx':
                            row['docx_order'] = text.index('ORDER_BEFORE') < text.index('P001') < text.index('ORDER_AFTER')
                        doc_id = hashlib.sha256(path.name.encode()).hexdigest()[:32]
                        version, run = digest[:32], uuid.uuid4().hex
                        records = [{**c, 'dense': [.1]*512, 'org_id': 'a'*32, 'kb_id': 'b'*32,
                                    'doc_id': doc_id, 'version_id': version, 'run_id': run, 'indexed_at': int(time.time())}
                                   for c in chunks]
                        for start in range(0, len(records), 16):
                            db.insert(collection_name=collection, data=records[start:start+16])
                        actual = list(index._rows(db, f'doc_id == "{doc_id}"', ['chunk_index']))
                        if len(actual) != len(chunks) or {r['chunk_index'] for r in actual} != set(range(len(chunks))):
                            raise ValueError('Chunk verification failed')
                        versions.append((doc_id, version, run))
                    except Exception as exc:
                        row.update(status=getattr(exc, 'code', type(exc).__name__))
                    row['parse_and_index_ms'] = round((time.perf_counter() - started)*1000, 2)
                    result['parse'].append(row)
                    print(profile, path.name, row['status'], flush=True)
                    save()
                normalize = lambda text: ''.join(text.casefold().split())
                for case in cases:
                    hits = index.search(case['question'], org_id='a'*32, kb_id='b'*32,
                                        versions=versions, mode='bm25', k=4)
                    eligible = [h for h in hits if h['source'] == case['source'] and
                                (not case['page'] or h['page'] == case['page'])]
                    result['cases'].append({**case, 'complete_evidence': any(
                        all(normalize(term) in normalize(hit['text']) for term in case['terms']) for hit in eligible),
                        'hits': [{key: h.get(key) for key in ('source', 'page', 'text', 'matched_text', 'section_path', 'context_expanded')}
                                 for h in hits]})
                result['evidence_coverage'] = sum(r['complete_evidence'] for r in result['cases']) / len(cases)
                result['parsed_documents'] = sum(r['status'] == 'ok' for r in result['parse'])
                result['pipeline'] = index.pipeline.manifest() if index.pipeline else 'legacy'
            finally:
                if db.has_collection(collection):
                    db.drop_collection(collection)
                result['temporary_collection_removed'] = not db.has_collection(collection)
                save()
        report['status'] = 'completed'
    finally:
        report['original_collections'] = {name: len(rows) for name, rows in snapshots.items()}
        report['original_metadata_unchanged'] = all(rows == metadata(name) for name, rows in snapshots.items())
        db.close()
        files = [p.stat() for p in (core.ROOT / '.service/models').rglob('*') if p.is_file()]
        unique = {(s.st_dev, s.st_ino): s.st_size for s in files}
        report['model_cache_logical_bytes'] = sum(s.st_size for s in files)
        report['model_cache_unique_file_bytes'] = sum(unique.values())
        gates = {'old_indexes_unchanged': report['original_metadata_unchanged'],
                 'temporary_indexes_removed': all(p.get('temporary_collection_removed') for p in report['profiles'].values())}
        if 'basic' in report['profiles']:
            p = report['profiles']['basic']
            gates['basic_expected_documents'] = p.get('parsed_documents') == 5
            gates['docx_order'] = next(r for r in p['parse'] if r['source'] == 'pump.docx').get('docx_order') is True
        if 'docling' in report['profiles']:
            p = report['profiles']['docling']
            gates['all_documents_parsed'] = p.get('parsed_documents') == 7
            gates['all_evidence_cases'] = p.get('evidence_coverage') == 1
            gates['two_column_order'] = next(r for r in p['parse'] if r['source'] == 'two-column.pdf').get('column_reading_order') is True
        report['gates'] = gates
        if report['status'] == 'completed':
            report['status'] = 'passed' if all(gates.values()) else 'failed'
        save()
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
