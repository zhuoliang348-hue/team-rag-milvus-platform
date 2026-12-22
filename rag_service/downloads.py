"""One-use capabilities avoid Streamlit's shared static media download cache."""
import hashlib
import secrets
import time

from sqlalchemy import delete

from .models import DownloadTicket, Export, LegacyArchive, LoginSession
from .security import Actor, ServiceError, active_user, audit, document_access


def authorize_target(service, actor, kind, target_id, *, version_id=None):
    actor.require('knowledge:read')
    with service.db.session() as session:
        active_user(session, actor)
        if kind == 'document':
            doc = document_access(session, actor, target_id)
            if not doc.active_version or (version_id and version_id != doc.active_version):
                raise ServiceError(409, '文档版本发生变化，请重新生成下载链接')
            return doc.active_version
        if kind == 'archive':
            item = session.get(LegacyArchive, target_id)
            if not item or item.owner_id != actor.user_id or actor.kind != 'session':
                raise ServiceError(404, '历史档案不存在')
            return None
        if kind == 'export':
            item = session.get(Export, target_id)
            if not item or item.user_id != actor.user_id or item.expires_at <= time.time():
                raise ServiceError(404, '评测报告已失效')
            kb_id, fingerprint = item.kb_id, item.fingerprint
        else:
            raise ServiceError(404, '下载目标不存在')
    if service.snapshot(actor, kb_id)['fingerprint'] != fingerprint:
        raise ServiceError(409, '报告对应的权限或文档已变化，请重新评测')
    return None


def issue_download(service, actor, kind, target_id):
    version = authorize_target(service, actor, kind, target_id)
    raw = secrets.token_urlsafe(40)
    with service.db.session() as session:
        active_user(session, actor)
        session.add(DownloadTicket(token_hash=hashlib.sha256(raw.encode()).hexdigest(),
            parent_hash=actor.token_hash, kind=kind, target_id=target_id, version_id=version,
            expires_at=time.time() + 60))
        audit(session, actor, 'download.ticket', target_id, kind=kind)
    return {'url_path': '/downloads/' + raw, 'expires_in': 60, 'single_use': True}


def redeem_download(service, raw):
    if not raw or len(raw) > 200:
        raise ServiceError(404, '下载链接已失效')
    with service.db.session() as session:
        record = session.execute(delete(DownloadTicket).where(
            DownloadTicket.token_hash == hashlib.sha256(raw.encode()).hexdigest(),
            DownloadTicket.expires_at > time.time()).returning(
                DownloadTicket.parent_hash, DownloadTicket.kind, DownloadTicket.target_id,
                DownloadTicket.version_id)).mappings().one_or_none()
        if record is None:
            raise ServiceError(404, '下载链接已失效')
        record = dict(record)
    with service.db.session() as session:
        parent = session.get(LoginSession, record['parent_hash'])
        if not parent:
            raise ServiceError(401, '请重新登录并生成下载链接')
        actor = Actor(parent.user_id, parent.token_hash, parent.kind, tuple(parent.scopes), parent.kb_id)
        active_user(session, actor)
    authorize_target(service, actor, record['kind'], record['target_id'], version_id=record['version_id'])
    return actor, record
