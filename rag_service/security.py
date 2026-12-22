from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
from dataclasses import dataclass

from pwdlib import PasswordHash
from sqlalchemy import case, select

from .models import Audit, Document, DocumentGrant, KBMember, KnowledgeBase, LoginSession, Membership, RateBucket, User

PASSWORDS = PasswordHash.recommended()
PASSWORD_SLOTS = threading.BoundedSemaphore(2)
DUMMY_HASH = PASSWORDS.hash(secrets.token_urlsafe(24))
ROLES = {'reader': 1, 'editor': 2, 'admin': 3}


class ServiceError(Exception):
    def __init__(self, status, detail):
        self.status, self.detail = status, detail
        super().__init__(detail)


@dataclass(frozen=True)
class Actor:
    user_id: str
    token_hash: str = ''
    kind: str = 'worker'
    scopes: tuple[str, ...] = ('*',)
    kb_id: str | None = None

    def require(self, scope):
        if '*' not in self.scopes and scope not in self.scopes:
            raise ServiceError(403, '此访问令牌不允许执行该操作')


def audit(session, actor, action, target='', **details):
    session.add(Audit(user_id=actor.user_id if actor else None, action=action, target=str(target)[:160], details=details))


def username(value):
    value = value.strip().lower()
    if not re.fullmatch(r'[a-z0-9_\-]{3,64}', value):
        raise ServiceError(422, '用户名须为 3–64 位英文字母、数字、下划线或连字符')
    return value


def password_hash(password):
    if not 12 <= len(password) <= 128:
        raise ServiceError(422, '密码长度须为 12–128 个字符')
    if not PASSWORD_SLOTS.acquire(timeout=.5):
        raise ServiceError(429, '登录服务繁忙，请稍后重试')
    try:
        return PASSWORDS.hash(password)
    finally:
        PASSWORD_SLOTS.release()


def verify_password(password, hashed):
    if not PASSWORD_SLOTS.acquire(timeout=.5):
        raise ServiceError(429, '登录服务繁忙，请稍后重试')
    try:
        return PASSWORDS.verify(password, hashed)
    finally:
        PASSWORD_SLOTS.release()


def issue_token(session, user, *, seconds, kind='session', scopes=('*',), kb_id=None, parent_hash=None):
    raw = secrets.token_urlsafe(40)
    session.add(LoginSession(token_hash=hashlib.sha256(raw.encode()).hexdigest(), user_id=user.id,
                             expires_at=time.time() + seconds, kind=kind, scopes=list(scopes), kb_id=kb_id,
                             parent_hash=parent_hash))
    return raw


def authenticate(session, raw):
    if not raw or len(raw) > 200:
        raise ServiceError(401, '请登录或重新登录')
    token_hash = hashlib.sha256(raw.encode()).hexdigest()
    entry = session.get(LoginSession, token_hash)
    if not valid_session(session, entry):
        raise ServiceError(401, '登录已失效')
    user = session.get(User, entry.user_id)
    if user is None or not user.active:
        raise ServiceError(401, '账号已停用')
    return Actor(user.id, token_hash, entry.kind, tuple(entry.scopes), entry.kb_id)


def valid_session(session, entry):
    for _ in range(3):
        if entry is None or entry.expires_at <= time.time():
            return False
        if not entry.parent_hash:
            return True
        parent = session.get(LoginSession, entry.parent_hash)
        if parent is None or parent.user_id != entry.user_id:
            return False
        entry = parent
    return False


def active_user(session, actor):
    user = session.get(User, actor.user_id)
    if user is None or not user.active:
        raise ServiceError(401, '账号已停用')
    if actor.token_hash:
        entry = session.get(LoginSession, actor.token_hash)
        if not valid_session(session, entry):
            raise ServiceError(401, '登录已失效')
    return user


def org_role(session, actor, org_id):
    if actor.kb_id:
        scope = session.get(KnowledgeBase, actor.kb_id)
        if not scope or scope.org_id != org_id:
            raise ServiceError(404, '组织不存在或无访问权限')
    user = active_user(session, actor)
    if user.superuser:
        return 'admin'
    member = session.get(Membership, (org_id, user.id))
    if not member:
        raise ServiceError(404, '组织不存在或无访问权限')
    return member.role


def kb_role(session, actor, kb_id):
    if actor.kb_id and actor.kb_id != kb_id:
        raise ServiceError(404, '知识库不存在或无访问权限')
    kb = session.get(KnowledgeBase, kb_id)
    if kb is None:
        raise ServiceError(404, '知识库不存在或无访问权限')
    role = org_role(session, actor, kb.org_id)
    if role == 'admin':
        return kb, 'admin'
    member = session.get(KBMember, (kb_id, actor.user_id))
    if not member:
        raise ServiceError(404, '知识库不存在或无访问权限')
    # An organization reader cannot gain write rights through a stale KB grant.
    return kb, 'reader' if role == 'reader' else member.role


def require_role(role, minimum):
    if ROLES.get(role, 0) < ROLES[minimum]:
        raise ServiceError(403, '当前角色没有此操作权限')


def document_access(session, actor, document_id, *, write=False, include_deleted=False):
    doc = session.get(Document, document_id)
    if doc is None or (doc.deleted and not include_deleted):
        raise ServiceError(404, '文档不存在或无访问权限')
    _, role = kb_role(session, actor, doc.kb_id)
    visible = (role == 'admin' or doc.owner_id == actor.user_id or doc.visibility == 'kb'
               or session.get(DocumentGrant, (doc.id, actor.user_id)) is not None)
    if not visible:
        raise ServiceError(404, '文档不存在或无访问权限')
    if write:
        require_role(role, 'editor')
        if role != 'admin' and doc.owner_id != actor.user_id and doc.visibility != 'kb':
            raise ServiceError(403, '共享给你的私有文档仅可阅读')
    return doc


def visible_document_query(stmt, actor, kb_id, role):
    stmt = stmt.where(Document.kb_id == kb_id, Document.deleted.is_(False))
    if role != 'admin':
        grants = select(DocumentGrant.document_id).where(DocumentGrant.user_id == actor.user_id)
        stmt = stmt.where((Document.owner_id == actor.user_id) | (Document.visibility == 'kb') | Document.id.in_(grants))
    return stmt


def visible_documents(session, actor, kb_id):
    _, role = kb_role(session, actor, kb_id)
    stmt = visible_document_query(select(Document), actor, kb_id, role)
    return list(session.scalars(stmt.order_by(Document.created_at)))


def rate_limit(database, key, *, limit, seconds=60):
    """Atomic database UPSERT; counters are shared by API processes."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert
    now = int(time.time() // seconds)
    bucket = hashlib.sha256(key.encode()).hexdigest()
    insert = pg_insert if database.engine.dialect.name == 'postgresql' else sqlite_insert
    statement = insert(RateBucket).values(id=bucket, window=now, count=1, updated_at=time.time())
    statement = statement.on_conflict_do_update(
        index_elements=[RateBucket.id],
        set_={'window': now, 'count': case((RateBucket.window != now, 1), else_=RateBucket.count + 1), 'updated_at': time.time()},
        where=(RateBucket.window != now) | (RateBucket.count < limit),
    ).returning(RateBucket.count)
    with database.session() as session:
        if session.execute(statement).scalar_one_or_none() is None:
            raise ServiceError(429, '请求过于频繁，请稍后重试')
