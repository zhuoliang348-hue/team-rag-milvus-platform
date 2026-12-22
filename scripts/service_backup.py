"""Docker deployment backup/restore. Never operates on legacy Milvus containers."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def docker_path():
    binary = shutil.which('docker')
    if not binary:
        candidate = Path(os.getenv('LOCALAPPDATA', '')) / 'Programs/DockerDesktop/resources/bin/docker.exe'
        if candidate.is_file():
            binary = str(candidate)
    if not binary:
        raise RuntimeError('Docker CLI not found; add it to PATH')
    return binary


def validate_archive(path):
    with tarfile.open(path) as archive:
        for member in archive:
            parts = Path(member.name.replace('\\', '/')).parts
            if (not parts or parts[0] != 'files' or '..' in parts or ':' in member.name
                    or not (member.isfile() or member.isdir())):
                raise ValueError('Unsafe file archive')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['backup', 'restore'])
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--admin', default='admin')
    parser.add_argument('--project', default=None, help='Optional isolated Compose project name')
    parser.add_argument('--env-file', type=Path, default=ROOT / '.service.env')
    parser.add_argument('--override', type=Path, help='Optional deployment override file')
    parser.add_argument('--yes', action='store_true', help='Confirm replacing ONLY this service metadata and files')
    args = parser.parse_args()
    command = [docker_path(), 'compose']
    if args.project:
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]+', args.project):
            parser.error('Invalid Compose project name')
        command += ['-p', args.project]
    command += ['--env-file', str(args.env_file.resolve()), '-f', str(ROOT / 'compose.service.yaml')]
    if args.override:
        command += ['-f', str(args.override.resolve())]
    def run(*arguments, **kwargs):
        subprocess.run([*command, *arguments], cwd=ROOT, check=True, **kwargs)
    if args.action == 'backup':
        directory = (args.directory or ROOT / 'backups' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')).resolve()
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / 'metadata.dump').open('wb') as stream:
            run('exec', '-T', 'postgres', 'pg_dump', '-U', 'rag_service', '-d', 'rag_service', '-Fc', stdout=stream)
        with (directory / 'files.tar').open('wb') as stream:
            run('exec', '-T', 'api', 'tar', '-C', '/app/.service', '--exclude=*/.cache', '-cf', '-', 'files', stdout=stream)
        validate_archive(directory / 'files.tar')
        from rag_core import EMBED_MODEL
        manifest = {'format': 1, 'embedding_model': EMBED_MODEL,
                    'files': {name: sha(directory / name) for name in ('metadata.dump', 'files.tar')}}
        (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print('备份完成：', directory)
    else:
        if not args.directory or not args.yes:
            parser.error('恢复需要 --directory 和 --yes；请先核对备份，恢复会替换本服务数据库')
        directory = args.directory.resolve()
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('format') != 1 or set(manifest.get('files', {})) != {'metadata.dump', 'files.tar'}:
            raise ValueError('Invalid backup manifest')
        for name, digest in manifest['files'].items():
            if sha(directory / name) != digest:
                raise ValueError('Backup checksum mismatch')
        validate_archive(directory / 'files.tar')
        from rag_core import EMBED_MODEL
        if manifest['embedding_model'] != EMBED_MODEL:
            raise ValueError('Configure the backup embedding model before rebuilding')
        run('--profile', 'public', 'stop', 'gateway', 'api', 'worker', 'chat-worker', 'web')
        with (directory / 'metadata.dump').open('rb') as stream:
            run('exec', '-T', 'postgres', 'pg_restore', '--clean', '--if-exists', '--no-owner', '--single-transaction',
                '-U', 'rag_service', '-d', 'rag_service', stdin=stream)
        with (directory / 'files.tar').open('rb') as stream:
            run('run', '--rm', '--no-deps', '-T', 'api', 'tar', '-C', '/app/.service', '-xf', '-', stdin=stream)
        run('run', '--rm', '--no-deps', '-T', 'api', 'python', 'service_manage.py', 'init')
        collection = 'rag_secure_restore_' + uuid.uuid4().hex[:12]
        run('run', '--rm', '--no-deps', '-T', 'api', 'python', 'service_manage.py', 'rebuild-index',
            '--collection', collection, '--admin', args.admin, '--apply', '--invalidate-sessions')
        environment = args.env_file.resolve()
        content = environment.read_text(encoding='utf-8')
        if re.search(r'^SERVICE_COLLECTION=', content, flags=re.M):
            content = re.sub(r'^SERVICE_COLLECTION=.*$', 'SERVICE_COLLECTION=' + collection, content, flags=re.M)
        else:
            content += '\nSERVICE_COLLECTION=' + collection + '\n'
        environment.write_text(content, encoding='utf-8')
        run('up', '-d', 'api', 'worker', 'chat-worker', 'web')
        print('本机恢复完成，旧会话凭证已撤销，新集合：', collection)
        print('公网入口保持停止。请核对恢复后的账号、权限和密钥，再手动启动 gateway；外部代理也须另行关闭和恢复。')


if __name__ == '__main__':
    main()
