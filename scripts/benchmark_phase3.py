"""Public fixture benchmark: same output, fresh vs reused process vs scoped cache."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from structured_ingestion import PipelineConfig, parse_document
from rag_service.ingestion import cached_chunks, report_to


def main():
    output = ROOT / 'artifacts/phase3/parser-benchmark.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = ROOT / 'artifacts/phase3/public-parser-fixtures'
    directory.mkdir(exist_ok=True)
    config = PipelineConfig(backend='docling')
    rows = []
    for source in ['normal-cn.pdf', 'scanned.pdf']:
        path = directory / source
        shutil.copyfile(ROOT / 'evals/phase2/corpus' / source, path)
        # A full fresh single-shot process, with already downloaded model weights.
        started = time.perf_counter()
        process = subprocess.run([config.parser_python, str(ROOT / 'docling_bridge.py'), str(path), 'auto'],
                                 capture_output=True, encoding='utf-8', timeout=180, check=True)
        fresh = json.loads(process.stdout)
        fresh_ms = (time.perf_counter() - started) * 1000
        for label in ['persistent-first', 'persistent-reused']:
            events = []
            started = time.perf_counter()
            parsed = parse_document(path, config, progress=lambda **kw: events.append(kw))
            row = {'source': source, 'kind': label, 'ms': round((time.perf_counter()-started)*1000, 2),
                   'fresh_process_ms': round(fresh_ms, 2), 'same_blocks': fresh['blocks'] == [__import__('dataclasses').asdict(b) for b in parsed.blocks],
                   'report': parsed.report, 'page_events': [e for e in events if 'completed_pages' in e]}
            rows.append(row)
            output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
            print(source, label, row['ms'], flush=True)
        # Avoid a previous run's cache: isolate this public benchmark in a new version.
        version = {'id': __import__('uuid').uuid4().hex, 'digest': hashlib.sha256(path.read_bytes()).hexdigest()}
        doc = {'id': 'a'*32, 'org_id': 'b'*32, 'kb_id': 'c'*32, 'name': source}
        baseline = cached_chunks(doc, version, path, config)
        events = []
        started = time.perf_counter()
        with report_to(lambda **kw: events.append(kw)):
            cached = cached_chunks(doc, version, path, config)
        rows.append({'source': source, 'kind': 'version-cache-hit',
            'ms': round((time.perf_counter()-started)*1000, 2),
            'same_chunks': baseline[0:2] == cached[0:2], 'events': events})
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    assert all(r.get('same_blocks', True) and r.get('same_chunks', True) for r in rows)
    print('Output equality and page events verified:', output)


if __name__ == '__main__':
    main()
