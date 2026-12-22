"""Isolated test matrix; manage only this project's labeled test container."""
import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.service_backup import docker_path

INFO = ROOT / '.service/postgres-test.json'
ENV = ROOT / '.service/postgres-test.env'


def owned(info, *, allow_missing=False):
    if not re.fullmatch(r'rag-service-pg-[a-f0-9]{12}', info['container']):
        raise ValueError('Unrecognized test container name')
    if allow_missing:
        existing = subprocess.check_output([docker_path(), 'container', 'ls', '-aq', '--filter',
            'name=^/' + info['container'] + '$'], text=True).strip()
        if not existing:
            return False
    marker = subprocess.check_output([docker_path(), 'inspect', '--format',
        '{{index .Config.Labels "rag-service-verification"}}', info['container']], text=True).strip()
    if marker != 'true':
        raise ValueError('Verification label missing; refusing to manage this container')
    return True


def start():
    if INFO.exists():
        raise ValueError('Verification manifest exists; use --reuse or stop first')
    password, name = secrets.token_hex(32), 'rag-service-pg-' + uuid.uuid4().hex[:12]
    INFO.parent.mkdir(exist_ok=True)
    ENV.write_text(f'POSTGRES_USER=rag_service\nPOSTGRES_DB=rag_service_test\nPOSTGRES_PASSWORD={password}\n', encoding='utf-8')
    subprocess.run([docker_path(), 'run', '--detach', '--rm', '--name', name, '--label',
        'rag-service-verification=true', '--env-file', str(ENV), '-p', '127.0.0.1::5432',
        'postgres:17-alpine'], check=True, stdout=subprocess.DEVNULL)
    port = int(subprocess.check_output([docker_path(), 'port', name, '5432/tcp'], text=True).strip().rsplit(':', 1)[-1])
    info = {'container': name, 'database_url': f'postgresql+psycopg://rag_service:{password}@127.0.0.1:{port}/rag_service_test'}
    INFO.write_text(json.dumps(info), encoding='utf-8')
    return info


def stop(info):
    if owned(info, allow_missing=True):
        subprocess.run([docker_path(), 'stop', info['container']], check=True, stdout=subprocess.DEVNULL)
    INFO.unlink(missing_ok=True)
    ENV.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['start', 'run', 'stop'], nargs='?', default='run')
    parser.add_argument('--reuse', action='store_true')
    parser.add_argument('--keep', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/service-verification')
    args = parser.parse_args()
    if args.action == 'stop':
        stop(json.loads(INFO.read_text(encoding='utf-8')))
        return 0
    info = json.loads(INFO.read_text(encoding='utf-8')) if args.reuse and INFO.exists() else start()
    owned(info)
    import psycopg
    from sqlalchemy.engine import make_url
    dsn = make_url(info['database_url']).set(drivername='postgresql').render_as_string(hide_password=False)
    for attempt in range(60):
        try:
            with psycopg.connect(dsn, connect_timeout=2):
                break
        except psycopg.OperationalError:
            if attempt == 59:
                raise RuntimeError('Test database not ready') from None
            time.sleep(.5)
    if args.action == 'start':
        print('独立测试数据库已启动。连接信息仅保存在 .service/。')
        return 0
    logs = args.output
    logs.mkdir(parents=True, exist_ok=True)
    outcomes = []
    try:
        base = dict(os.environ, PYTHONIOENCODING='utf-8', RUN_SERVICE_POSTGRES='0', RUN_SERVICE_LIVE='0', RUN_MILVUS_INTEGRATION='0')
        phases = [('offline', ['discover', '-s', 'tests', '-v'], {}),
                  ('postgres', ['tests.test_service', '-v'], {'RUN_SERVICE_POSTGRES': '1'}),
                  ('live', ['tests.test_service_live', '-v'], {'RUN_SERVICE_LIVE': '1'})]
        outcomes = [{'phase': name, 'passed': None} for name, _, _ in phases]
        summary = logs / 'summary.json'
        summary.write_text(json.dumps(outcomes, indent=2), encoding='utf-8')
        for phase, (name, arguments, overrides) in enumerate(phases):
            with (logs / (name + '.txt')).open('w', encoding='utf-8') as stream:
                result = subprocess.run([sys.executable, '-m', 'unittest', *arguments], cwd=ROOT,
                    env={**base, **overrides}, stdout=stream, stderr=subprocess.STDOUT)
            outcomes[phase]['passed'] = result.returncode == 0
            summary.write_text(json.dumps(outcomes, indent=2), encoding='utf-8')
            print(name, 'PASS' if result.returncode == 0 else 'FAIL', flush=True)
    finally:
        if not args.keep:
            stop(info)
    return 0 if all(row['passed'] for row in outcomes) else 1


if __name__ == '__main__':
    raise SystemExit(main())
