"""Offline recovery of a metadata/file backup into a new index collection."""
import time
from sqlalchemy import delete, select, update

from .models import ChatThread, Document, DocumentVersion, Job, LoginSession, User, new_id
from .security import ServiceError
from .service import Service
from .storage import FileStore
from .vectors import MilvusIndex
from .worker import Worker


def rebuild(database, settings, *, admin='admin', apply=False, invalidate_sessions=False, index=None):
    if settings.collection == database.settings.collection:
        raise ServiceError(409, '恢复必须指定不同的新集合，避免修改原索引')
    with database.session() as session:
        user = session.scalar(select(User).where(User.username == admin, User.active.is_(True), User.superuser.is_(True)))
        if not user:
            raise ServiceError(403, '需要有效的系统管理员账号')
        documents = list(session.scalars(select(Document).where(Document.deleted.is_(False), Document.active_version.is_not(None))))
        files = FileStore(settings)
        versions = []
        for document in documents:
            version = session.get(DocumentVersion, document.active_version)
            path = files.path(version.file_key)
            if not path.is_file():
                raise ServiceError(409, '当前文档的备份文件缺失，停止恢复')
            versions.append((document.id, version.id))
        report = {'preview': not apply, 'collection': settings.collection, 'documents': len(versions)}
        if not apply:
            return report
        if invalidate_sessions:
            session.execute(delete(LoginSession))
        session.execute(update(ChatThread).values(lease_owner=None, lease_until=0, fingerprint=''))
        # Restored running jobs must not publish into a different collection later.
        session.execute(update(Job).where(Job.state.in_(['pending', 'running'])).values(
            state='failed', lease_owner=None, lease_until=0, error='备份恢复后已中止旧任务，请核对后重试'))
        job_ids = []
        for document_id, version_id in versions:
            job = Job(id=new_id(), kind='ingest', document_id=document_id, version_id=version_id, requested_by=user.id)
            session.add(job)
            job_ids.append(job.id)
    # Keep the authoritative metadata DB but point this offline worker at the new index.
    service = Service(database, index or MilvusIndex(settings))
    worker = Worker(service)
    while worker.run_once():
        pass
    with database.session() as session:
        failed = list(session.scalars(select(Job.id).where(Job.id.in_(job_ids), Job.state != 'succeeded')))
    report.update(failed_jobs=failed, sessions_invalidated=invalidate_sessions)
    if failed:
        raise ServiceError(409, '部分文档重建失败，请保持停服并检查任务；尚未切换集合配置')
    return report
