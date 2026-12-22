"""Smoke-test a fresh local-only Compose project, then remove only its resources."""
import json
import os
import secrets
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.service_backup import docker_path


def main():
    project = 'rag-deploy-verify-' + uuid.uuid4().hex[:12]
    directory = ROOT / '.service'
    directory.mkdir(exist_ok=True)
    environment, override = directory / (project + '.env'), directory / (project + '.yaml')
    password = secrets.token_hex(24)
    environment.write_text('\n'.join([
        'SERVICE_POSTGRES_PASSWORD=' + secrets.token_hex(32),
        'SERVICE_POSTGRES_ADMIN_PASSWORD=' + secrets.token_hex(32),
        'SERVICE_TEST_ADMIN_PASSWORD=' + password,
        'SERVICE_ALLOWED_HOSTS=localhost,127.0.0.1,api',
        'SERVICE_API_PORT=0', 'SERVICE_WEB_PORT=0', 'SERVICE_DOMAIN=localhost',
        'SERVICE_COLLECTION=rag_deploy_verify_' + uuid.uuid4().hex[:12], '']), encoding='utf-8')
    override.write_text('''services:
  db-init:
    image: rag-team-service:verification
  api:
    image: rag-team-service:verification
    environment:
      LLM_API_KEY: ""
      SERVICE_TEST_ADMIN_PASSWORD: ${SERVICE_TEST_ADMIN_PASSWORD}
  worker:
    image: rag-team-service:verification
  web:
    image: rag-team-service:verification
''', encoding='utf-8')
    command = [docker_path(), 'compose', '-p', project, '--env-file', str(environment),
               '-f', str(ROOT / 'compose.service.yaml'), '-f', str(override)]
    report = {'project': project, 'passed': False}
    output = ROOT / 'artifacts/deployment-verification' / project
    output.mkdir(parents=True)
    def run(*args, capture=False):
        return subprocess.run([*command, *args], cwd=ROOT, check=True,
                              capture_output=capture, text=True)
    def port(service, internal):
        return int(run('port', service, str(internal), capture=True).stdout.strip().rsplit(':', 1)[-1])
    def wait(url):
        with httpx.Client(trust_env=False, timeout=5) as client:
            for _ in range(90):
                try:
                    response = client.get(url)
                    if response.status_code == 200:
                        return response
                except httpx.HTTPError:
                    pass
                time.sleep(.5)
        raise RuntimeError('Container health did not become ready')
    try:
        run('config', '--quiet')
        run('up', '-d', '--no-build', 'postgres', 'db-init', 'api', 'worker', 'web')
        api_port, web_port = port('api', 8000), port('web', 8502)
        address = f'http://127.0.0.1:{api_port}'
        report['health'] = wait(address + '/health/ready').json()
        wait(f'http://127.0.0.1:{web_port}/_stcore/health')
        role = run('exec', '-T', 'postgres', 'psql', '-U', 'postgres', '-d', 'postgres', '-Atc',
            "SELECT rolsuper,rolcreatedb,rolcreaterole FROM pg_roles WHERE rolname='rag_service'", capture=True).stdout.strip()
        if role != 'f|f|f':
            raise RuntimeError('Application DB role is overprivileged')
        report['database_role'] = 'ordinary'
        cpu = run('exec', '-T', 'api', 'python', '-c',
            'import os,torch;assert os.geteuid()!=0;assert not torch.cuda.is_available();print(torch.__version__)', capture=True)
        report['cpu_torch'] = cpu.stdout.strip()
        seed = ("import os,getpass,sys;import service_manage;"
                "getpass.getpass=lambda *a:os.environ['SERVICE_TEST_ADMIN_PASSWORD'];"
                "sys.argv=['service_manage','create-admin','--username','verification-admin'];service_manage.main()")
        run('exec', '-T', 'api', 'python', '-c', seed, capture=True)
        probe = "from pathlib import Path;p=Path('/app/.service/files/probe.txt');p.write_text('backup probe',encoding='utf-8')"
        run('exec', '-T', 'api', 'python', '-c', probe)
        with httpx.Client(base_url=address, trust_env=False, timeout=30) as client:
            login = client.post('/auth/login', json={'username': 'verification-admin', 'password': password})
            login.raise_for_status()
            token = login.json()['access_token']
            headers = {'Authorization': 'Bearer ' + token}
            # Phase 3 Linux smoke uses an empty, synthetic KB: no private data/model downloads.
            org = client.post('/organizations', headers=headers, json={'name': 'Phase3 verification'}).json()['id']
            kb = client.post('/knowledge-bases', headers=headers, json={'org_id': org, 'name': 'Synthetic empty KB'}).json()['id']
            thread = client.post('/threads', headers=headers, json={'kb_id': kb}).json()['id']
            question = {'question': '合成资料是否有答案？'}
            admission = client.post(f'/threads/{thread}/runs', headers={**headers, 'Idempotency-Key': 'linux-smoke'}, json=question)
            admission.raise_for_status()
            run_id = admission.json()['id']
            for _ in range(80):
                state = client.get('/chat-runs/' + run_id, headers=headers)
                state.raise_for_status()
                if state.json()['state'] in ('succeeded', 'failed', 'cancelled'):
                    break
                time.sleep(.1)
            if state.json()['state'] != 'succeeded':
                raise RuntimeError('Linux managed chat did not succeed')
            replay = client.post(f'/threads/{thread}/runs', headers={**headers, 'Idempotency-Key': 'linux-smoke'}, json=question)
            if replay.json().get('id') != run_id or not replay.json().get('replayed'):
                raise RuntimeError('Linux idempotency failed')
            event = client.get('/chat-runs/' + run_id + '/events', headers=headers)
            if 'event: snapshot' not in event.text:
                raise RuntimeError('Linux authenticated SSE failed')
            dataset = client.post(f'/knowledge-bases/{kb}/evaluation-datasets', headers=headers,
                json={'name': 'Synthetic draft', 'cases': [{'id': 'empty', 'question': '资料中有答案吗？',
                    'group': 'empty-kb', 'answerable': False, 'reference_answer': '资料不足'}]})
            dataset.raise_for_status()
            compare = client.post(f'/knowledge-bases/{kb}/evaluation-datasets/{dataset.json()["id"]}/compare', headers=headers, json={})
            if compare.status_code != 422:
                raise RuntimeError('Unreviewed cases entered business scores')
            report.update(managed_chat=True, chat_idempotency=True, authenticated_sse=True, draft_excluded=True)
            self_backup = [sys.executable, str(ROOT / 'scripts/service_backup.py'), '--project', project,
                           '--env-file', str(environment), '--override', str(override)]
            backup_dir = output / 'backup'
            subprocess.run([*self_backup, 'backup', '--directory', str(backup_dir)], cwd=ROOT, check=True)
            client.post('/admin/users', headers=headers,
                json={'username': 'after-backup', 'password': 'synthetic-password-only-123'}).raise_for_status()
            run('exec', '-T', 'api', 'python', '-c', probe.replace('backup probe', 'changed later'))
            subprocess.run([*self_backup, 'restore', '--directory', str(backup_dir),
                            '--admin', 'verification-admin', '--yes'], cwd=ROOT, check=True)
            # Recreated containers retain explicit random host ports only through inspection.
            address = f'http://127.0.0.1:{port("api", 8000)}'
            wait(address + '/health/ready')
            with httpx.Client(base_url=address, trust_env=False, timeout=30) as restored:
                if restored.get('/auth/me', headers=headers).status_code != 401:
                    raise RuntimeError('Restored login token was not revoked')
                fresh = restored.post('/auth/login', json={'username': 'verification-admin', 'password': password})
                fresh.raise_for_status()
                users = restored.get('/admin/users', headers={'Authorization': 'Bearer ' + fresh.json()['access_token']}).json()
                if any(user['username'] == 'after-backup' for user in users):
                    raise RuntimeError('Metadata restore did not revert post-backup changes')
        contents = run('exec', '-T', 'api', 'python', '-c',
            "from pathlib import Path;print(Path('/app/.service/files/probe.txt').read_text())", capture=True).stdout.strip()
        if contents != 'backup probe':
            raise RuntimeError('File backup restore failed')
        run('run', '--rm', '--no-deps', '-T', 'gateway', 'caddy', 'validate', '--config', '/etc/caddy/Caddyfile')
        running = json.loads(run('--profile', 'public', 'ps', '--format', 'json', 'gateway', capture=True).stdout or '[]')
        if running:
            raise RuntimeError('Public gateway must remain stopped after recovery')
        report.update(backup_restore=True, sessions_revoked=True, public_gateway_stopped=True, passed=True)
    finally:
        # This value was generated above, never read from user input or an existing manifest.
        if project.startswith('rag-deploy-verify-') and len(project) == len('rag-deploy-verify-') + 12:
            run('--profile', 'public', 'down', '--volumes', '--remove-orphans')
        environment.unlink(missing_ok=True)
        override.unlink(missing_ok=True)
        (output / 'result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
