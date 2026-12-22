"""Batch existing human-reviewed datasets; uses the normal authenticated API.

Token is read from RAG_BENCH_TOKEN, never printed or written to reports.
Does not approve drafts. Run after the server is updated to this version.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_batch import four_way


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--api-url', default='http://127.0.0.1:8000')
    p.add_argument('--kb-id', required=True)
    p.add_argument('--dataset-id', action='append', required=True)
    p.add_argument('--split', choices=['calibration', 'holdout'], default='calibration')
    p.add_argument('--min-cases', type=int, default=20)
    p.add_argument('--answers', action='store_true', help='Enables configured LLM calls and extra cost')
    p.add_argument('--output', type=Path, default=ROOT / 'artifacts/retrieval-acl-audit/business.json')
    args = p.parse_args()
    url = urlparse(args.api_url)
    if url.scheme != 'https' and not (url.scheme == 'http' and url.hostname in ('localhost', '127.0.0.1')):
        p.error('Use HTTPS or local HTTP')
    token = os.getenv('RAG_BENCH_TOKEN')
    if not token:
        p.error('Set RAG_BENCH_TOKEN to an authorized editor token')
    import httpx
    with httpx.Client(base_url=args.api_url.rstrip('/'), headers={'Authorization': 'Bearer ' + token},
                      timeout=300, follow_redirects=False) as client:
        def request(method, path, **kwargs):
            for attempt in range(4):
                response = client.request(method, path, **kwargs)
                if response.status_code == 429 and attempt < 3:
                    # The existing compare endpoint allows two requests/minute.
                    time.sleep(31)
                    continue
                if response.is_error:
                    raise RuntimeError(f'API HTTP {response.status_code}; no credentials/provider details logged')
                return response.json()
        root = f'/knowledge-bases/{args.kb_id}/evaluation-datasets/'
        datasets = {key: request('GET', root + key) for key in args.dataset_id}
        families = {}
        for dataset in datasets.values():
            for case in dataset['cases']:
                for e in case['evidence']:
                    old = families.setdefault(e['document_id'], case['group'])
                    if old != case['group']:
                        raise ValueError('Evidence family crosses groups across datasets')
        results = {}
        for key, dataset in datasets.items():
            ids = [c['id'] for c in dataset['cases'] if c['review_status'] == 'approved' and c['split'] == args.split]
            if not ids:
                results[key] = {'status': 'not_scored', 'reason': 'No human-approved cases in selected split',
                                'draft_count': sum(c['review_status'] != 'approved' for c in dataset['cases'])}
                continue
            results[key] = four_way(lambda body: request('POST', root + key + '/compare', json=body), ids,
                split=args.split, min_cases=args.min_cases, answers=args.answers)
        if any(request('GET', root + key) != dataset for key, dataset in datasets.items()):
            raise ValueError('Dataset changed; discard batch')
    output = {'kind': 'human-reviewed-business', 'datasets': results,
              'manifest_sha256': hashlib.sha256(json.dumps(datasets, sort_keys=True).encode()).hexdigest()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved', args.output, '(contains authorized question/evidence text; protect as source data)')


if __name__ == '__main__':
    main()
