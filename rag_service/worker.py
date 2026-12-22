"""Durable jobs with database leases and a separate index run per attempt."""
from __future__ import annotations

import threading
import time

from sqlalchemy import and_, or_, select, update

from .models import Document, DocumentVersion, Job, JobProgress, new_id
from .security import Actor, ServiceError, audit, document_access


class LostLease(RuntimeError):
    pass


class Worker:
    def __init__(self, service):
        self.service, self.db = service, service.db

    def claim(self):
        now, owner = time.time(), new_id()
        eligible = or_(Job.state == 'pending', and_(Job.state == 'running', Job.lease_until < now))
        with self.db.session() as session:
            job = session.scalar(select(Job).where(eligible).order_by(Job.created_at).with_for_update(skip_locked=True).limit(1))
            if not job:
                return None
            previous = job.lease_owner
            if job.attempts >= 5:
                job.state, job.error = 'failed', '任务连续中断，请检查服务后手动重试'
                return {'exhausted': True}
            changed = session.execute(update(Job).where(Job.id == job.id, eligible).values(
                state='running', lease_owner=owner, lease_until=now + self.service.settings.job_lease_seconds,
                attempts=Job.attempts + 1, error=None, updated_at=now))
            if not changed.rowcount:
                return None
            session.refresh(job)
            return {'id': job.id, 'kind': job.kind, 'document_id': job.document_id,
                    'version_id': job.version_id, 'requested_by': job.requested_by,
                    'owner': owner, 'previous_owner': previous}

    def heartbeat(self, job):
        now = time.time()
        with self.db.session() as session:
            changed = session.execute(update(Job).where(Job.id == job['id'], Job.state == 'running',
                                                        Job.lease_owner == job['owner'], Job.lease_until >= now)
                                      .values(lease_until=now + self.service.settings.job_lease_seconds))
            if not changed.rowcount:
                raise LostLease('job lease was lost')

    def run_once(self):
        job = self.claim()
        if not job:
            return False
        if job.get('exhausted'):
            return True
        stopped, lost = threading.Event(), threading.Event()

        def pulse():
            if lost.is_set():
                raise LostLease('job lease was lost')
            self.heartbeat(job)

        def heartbeat_loop():
            while not stopped.wait(self.service.settings.job_lease_seconds / 3):
                try:
                    self.heartbeat(job)
                except Exception:
                    lost.set()
                    return

        thread = threading.Thread(target=heartbeat_loop, daemon=True)
        thread.start()
        actor = Actor(job['requested_by'])
        previous_run = None
        def report(**values):
            pulse()
            with self.db.session() as session:
                current = session.get(Job, job['id'])
                if current.lease_owner != job['owner'] or current.state != 'running':
                    raise LostLease('job lease was lost')
                row = session.get(JobProgress, job['id'])
                if row is None:
                    row = JobProgress(job_id=job['id'], owner=job['owner'], payload={})
                    session.add(row)
                previous = row.payload if row.owner == job['owner'] else {}
                row.owner, row.payload, row.updated_at = job['owner'], {**previous, **values}, time.time()
        try:
            with self.db.session() as session:
                doc = session.get(Document, job['document_id'])
                metadata = {key: getattr(doc, key) for key in ('id', 'org_id', 'kb_id', 'name')}
                if job['kind'] == 'ingest':
                    document_access(session, actor, doc.id, write=True)
                    version = session.get(DocumentVersion, job['version_id'])
                    version_data = {'id': version.id, 'digest': version.digest}
                    path = self.service.files.path(version.file_key)
            if job['kind'] == 'ingest':
                if job['previous_owner']:
                    self.service.index.delete_run(metadata['id'], job['previous_owner'])
                from .ingestion import report_to
                report(stage='starting')
                with report_to(report):
                    count = self.service.index.index(metadata, version_data, path, job['owner'], checkpoint=pulse)
                pulse()
                with self.db.session() as session:
                    current = session.scalar(select(Job).where(Job.id == job['id']).with_for_update())
                    if current.lease_owner != job['owner'] or current.state != 'running' or current.lease_until < time.time():
                        raise LostLease('job lease was lost')
                    doc = document_access(session, actor, job['document_id'], write=True)
                    if doc.active_version:
                        old = session.get(DocumentVersion, doc.active_version)
                        previous_run = old.run_id if old else None
                    version = session.get(DocumentVersion, job['version_id'])
                    version.run_id, version.state, version.chunk_count = job['owner'], 'ready', count
                    doc.active_version = version.id
                    current.state, current.lease_until, current.updated_at = 'succeeded', 0, time.time()
                    audit(session, actor, 'job.succeeded', current.id, chunks=count)
                # Old data is already invisible because the authoritative pointer changed.
                if previous_run and previous_run != job['owner']:
                    try:
                        self.service.index.delete_run(metadata['id'], previous_run)
                    except Exception:
                        with self.db.session() as session:
                            session.get(Job, job['id']).error = '当前版本已生效，旧索引等待维护清理'
            else:
                self.service.index.delete_document(metadata)
                # Cached plaintext/vectors are private but no longer useful after deletion.
                import shutil
                from pathlib import Path
                with self.db.session() as session:
                    versions = list(session.scalars(select(DocumentVersion).where(DocumentVersion.document_id == job['document_id'])))
                    directories = [self.service.files.path(v.file_key).parent / '.cache' for v in versions]
                root = self.service.files.root.resolve()
                for directory in directories:
                    resolved = directory.resolve()
                    if resolved.is_relative_to(root) and resolved.name == '.cache' and resolved.is_dir():
                        # Only a verified version-local cache, never original documents.
                        if __import__('os').name == 'nt':
                            resolved = Path('\\\\?\\' + str(resolved)) if not str(resolved).startswith('\\\\?\\') else resolved
                        shutil.rmtree(resolved)
                pulse()
                with self.db.session() as session:
                    current = session.get(Job, job['id'])
                    if current.lease_owner != job['owner'] or current.state != 'running':
                        raise LostLease('job lease was lost')
                    current.state, current.lease_until, current.updated_at = 'succeeded', 0, time.time()
                    audit(session, actor, 'job.succeeded', current.id)
        except Exception as exc:
            from structured_ingestion import ParseError
            if job['kind'] == 'ingest':
                try:
                    self.service.index.delete_run(job['document_id'], job['owner'])
                except Exception:
                    pass  # Never delete another attempt's run during compensation.
            with self.db.session() as session:
                current = session.get(Job, job['id'])
                if current and current.lease_owner == job['owner'] and current.state == 'running':
                    current.state, current.lease_until, current.updated_at = 'failed', 0, time.time()
                    current.error = '处理失败，请检查文件、权限及服务后重试；管理员可在审计中查看错误类型'
                    if isinstance(exc, ParseError):
                        current.error = str(exc)
                    from embedding_api import EmbeddingError
                    if isinstance(exc, EmbeddingError):
                        current.error = str(exc)
                    audit(session, actor, 'job.failed', current.id, error_type=type(exc).__name__,
                          parse_code=exc.code if isinstance(exc, ParseError) else None)
        finally:
            stopped.set()
            thread.join(timeout=5)
        return True

    def run(self):
        from .source_sync import poll
        next_sync = 0
        while True:
            if time.monotonic() >= next_sync:
                poll(self.service)
                next_sync = time.monotonic() + 30
            if not self.run_once():
                time.sleep(1)
