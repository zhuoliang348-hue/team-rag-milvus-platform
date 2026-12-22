"""Allowlisted directory connectors: bounded scans, revision uploads and tombstones."""
import hashlib
import json
import os
from pathlib import Path
import time

from pydantic import Field
from sqlalchemy import select

from .models import Document, Job, SourceConnector, new_id
from .security import Actor, ServiceError, active_user, audit, kb_role, require_role
from .workspace_ops import Input


class ConnectorInput(Input):
    name: str = Field(min_length=1, max_length=120)
    directory: str = Field(min_length=1, max_length=300)
    interval_seconds: int = Field(default=300, ge=60, le=86400)
    sync_deletions: bool = False


def directory(value):
    configured = os.getenv('SERVICE_SYNC_ROOTS', '')
    roots = json.loads(configured) if configured.startswith('[') else configured.split(os.pathsep)
    target = Path(value).resolve()
    if not any(root and target.is_relative_to(Path(root).resolve()) for root in roots):
        raise ServiceError(422, '目录未在管理员配置的 SERVICE_SYNC_ROOTS 范围内')
    if not target.is_dir():
        raise ServiceError(422, '同步目录不存在')
    return target


def _admin(service, actor, kb_id):
    actor.require('documents:write')
    with service.db.session() as session:
        _, role = kb_role(session, actor, kb_id)
        require_role(role, 'admin')


def list_connectors(service, actor, kb_id):
    _admin(service, actor, kb_id)
    with service.db.session() as session:
        return [{'id': row.id, 'name': row.name, 'enabled': row.enabled, 'config': row.config,
                 'next_sync': row.next_sync, 'status': row.status, 'files': len(row.entries)}
                for row in session.scalars(select(SourceConnector).where(SourceConnector.kb_id == kb_id))]


def create(service, actor, kb_id, body):
    _admin(service, actor, kb_id)
    root = directory(body.directory)
    with service.db.session() as session:
        row = SourceConnector(id=new_id(), user_id=actor.user_id, kb_id=kb_id, name=body.name,
                              config={**body.model_dump(), 'directory': str(root)})
        session.add(row)
        audit(session, actor, 'connector.create', row.id)
        return {'id': row.id, 'name': row.name}


def disable(service, actor, connector_id):
    with service.db.session() as session:
        row = session.get(SourceConnector, connector_id)
        if not row:
            raise ServiceError(404, '连接器不存在')
        _admin(service, actor, row.kb_id)
        row.enabled = False
        audit(session, actor, 'connector.disable', connector_id)
    return {'disabled': True}


def sync(service, connector_id, *, actor=None):
    owner = new_id()
    with service.db.session() as session:
        row = session.scalar(select(SourceConnector).where(SourceConnector.id == connector_id).with_for_update())
        if not row:
            raise ServiceError(404, '连接器不存在')
        executor = actor or Actor(row.user_id)
        _admin(service, executor, row.kb_id)
        if not row.enabled or row.lease_until > time.time():
            raise ServiceError(409, '连接器已停用或正在同步')
        row.lease_owner, row.lease_until = owner, time.time() + 300
        config, kb_id, entries = dict(row.config), row.kb_id, dict(row.entries)
    report = {'created': 0, 'updated': 0, 'deleted': 0, 'unchanged': 0, 'pending': 0, 'errors': 0}
    try:
        root = directory(config['directory'])
        files = {}
        for path in root.rglob('*'):
            relative = path.relative_to(root)
            if any(part.startswith('.') for part in relative.parts) or path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() not in ('.pdf', '.docx', '.txt', '.md'):
                continue
            if not path.resolve().is_relative_to(root):
                raise ServiceError(422, '同步路径越界')
            files[relative.as_posix()] = path
            if len(files) > 100:
                raise ServiceError(422, '单个连接器最多100份文件，请缩小同步目录')
        # Validate the whole manifest before applying removals.
        if any(path.stat().st_size > service.settings.max_upload_bytes for path in files.values()):
            raise ServiceError(413, '同步目录含超过单文件大小限制的资料')
        for relative, path in files.items():
            with service.db.session() as session:
                row = session.get(SourceConnector, connector_id)
                if not row.enabled or row.lease_owner != owner:
                    raise ServiceError(409, '同步已停止')
                row.lease_until = time.time() + 300
            content = path.read_bytes()
            if len(content) > service.settings.max_upload_bytes:
                raise ServiceError(413, '同步文件过大')
            digest = hashlib.sha256(content).hexdigest()
            old = entries.get(relative)
            with service.db.session() as session:
                doc = session.get(Document, old['document_id']) if old else None
                if doc and doc.deleted:
                    report['errors'] += 1
                    continue  # Never resurrect a document manually deleted from the workspace.
                job = session.scalar(select(Job).where(Job.document_id == doc.id).order_by(Job.created_at.desc()).limit(1)) if doc else None
                if job and job.state in ('pending', 'running'):
                    report['pending'] += 1
                    continue
                if old and old['digest'] == digest:
                    report['errors' if job and job.state == 'failed' else 'unchanged'] += 1
                    continue
            filename = hashlib.sha256(relative.encode()).hexdigest()[:10] + '-' + path.name
            item = service.upload(executor, kb_id, filename, content, visibility='private',
                                  document_id=doc.id if doc else None)
            entries[relative] = {'document_id': item['document']['id'], 'digest': digest}
            report['updated' if doc else 'created'] += 1
        if config['sync_deletions']:
            for relative in set(entries) - set(files):
                with service.db.session() as session:
                    doc = session.get(Document, entries[relative]['document_id'])
                    exists = doc is not None and not doc.deleted
                if exists:
                    service.delete_document(executor, entries[relative]['document_id'])
                del entries[relative]
                report['deleted'] += 1
        report.update(ok=not report['errors'], completed_at=time.time())
        return report
    except Exception:
        report.update(ok=False, message='同步失败；请检查目录、文件权限及入库任务。', completed_at=time.time())
        raise
    finally:
        with service.db.session() as session:
            row = session.get(SourceConnector, connector_id)
            if row and row.lease_owner == owner:
                row.entries, row.status = entries, report
                row.lease_owner, row.lease_until = None, 0
                row.next_sync = time.time() + config['interval_seconds']
                audit(session, executor, 'connector.sync', connector_id, **report)


def poll(service):
    with service.db.session() as session:
        key = session.scalar(select(SourceConnector.id).where(SourceConnector.enabled.is_(True),
            SourceConnector.next_sync <= time.time(), SourceConnector.lease_until < time.time())
            .order_by(SourceConnector.next_sync).limit(1))
    if key:
        try:
            sync(service, key)
        except Exception:
            pass  # Status is persisted; a connector must not crash the ingestion worker.
