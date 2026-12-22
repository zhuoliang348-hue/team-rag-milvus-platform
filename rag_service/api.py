"""Authenticated API. Browser, Agent and MCP never choose their own identity."""
import asyncio
import hashlib
import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, model_validator
from observability import METRICS
from quality import QualityConfig, LLMJudge
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.exc import StaleDataError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.exceptions import HTTPException

from .chat import ChatService
from .config import Settings
from .database import Database, SCHEMA_VERSION
from .models import (Audit, ChatRun, ChatThread, Document, DocumentGrant, Job, KBMember, KnowledgeBase, LoginSession,
                     Export, LegacyArchive, Membership, Organization, SchemaVersion, User, new_id)
from .security import (Actor, DUMMY_HASH, PASSWORDS, ROLES, ServiceError, active_user, audit,
                       authenticate, document_access, issue_token, kb_role, org_role,
                       password_hash, rate_limit, require_role, username, verify_password, visible_documents)
from .service import Service, document_json, job_json
from .vectors import MilvusIndex
from .chat_runs import ChatRuns, TERMINAL
from . import business_eval
from .workspace_ops import DailyTokenBudgetExceeded, DecompositionOptions, Filters, RetrievalOptions


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Login(Input):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class NewUser(Input):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=12, max_length=128)


class Named(Input):
    name: str = Field(min_length=1, max_length=120)


class NewKB(Named):
    org_id: str = Field(pattern=r'^[a-f0-9]{32}$')


class MemberRole(Input):
    role: Literal['reader', 'editor', 'admin']


class MemberByName(MemberRole):
    username: str = Field(min_length=3, max_length=64)


class UserStatus(Input):
    active: bool


class PasswordChange(Input):
    old_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=12, max_length=128)


class AccessToken(Input):
    scopes: list[Literal['knowledge:read', 'knowledge:ask', 'documents:write', 'preferences:write']] = Field(default=['knowledge:read'], min_length=1, max_length=4)
    kb_id: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')
    hours: int = Field(default=24, ge=1, le=168)


class Sharing(Input):
    visibility: Literal['private', 'kb']
    readers: list[str] = Field(default=[], max_length=200)
    expected_revision: int = Field(ge=1)


class Search(RetrievalOptions):
    kb_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal['dense', 'bm25', 'hybrid'] = 'hybrid'
    top_k: int = Field(default=4, ge=1, le=10)
    rerank: bool = False
    recall_k: int | None = Field(default=None, ge=1, le=200)
    rerank_k: int | None = Field(default=None, ge=1, le=200)
    filters: Filters | None = None

    @model_validator(mode='after')
    def validate_limits(self):
        recall = self.recall_k if self.recall_k is not None else max(self.top_k, int(os.getenv('RAG_RECALL_K', '20')))
        rerank = self.rerank_k if self.rerank_k is not None else max(self.top_k, min(recall, int(os.getenv('RAG_RERANK_K', '12'))))
        if not self.top_k <= rerank <= recall <= 200:
            raise ValueError('检索数量需要 top_k <= rerank_k <= recall_k')
        return self


class NewThread(Input):
    kb_id: str = Field(pattern=r'^[a-f0-9]{32}$')


class Question(DecompositionOptions):
    question: str = Field(min_length=1, max_length=2000)
    kind: Literal['standard', 'agent'] = 'standard'
    mode: Literal['dense', 'bm25', 'hybrid'] = 'hybrid'
    top_k: int = Field(default=4, ge=1, le=10)
    rerank: bool = False
    enable_mcp: bool = False
    quality_mode: Literal['off', 'guarded'] | None = Field(default=None,
        description='本轮证据与引用审核；省略时沿用服务默认值，不修改其他请求。')
    allow_general_fallback: bool = False
    preset: Literal['custom', 'fast', 'strict', 'learning', 'comparison'] | None = None
    filters: Filters | None = None

    def run_payload(self):
        # Keep the stored request hash stable when the new options are omitted.
        defaults = {'decompose_mode': None, 'recover_missing': False,
                    **dict.fromkeys(RetrievalOptions.model_fields)}
        exclude = {key for key, value in defaults.items() if getattr(self, key) == value}
        return self.model_dump(mode='json', exclude=exclude)


class HistoryItem(Input):
    role: Literal['user', 'assistant']
    content: str = Field(max_length=1000)


class EvaluationCase(Input):
    id: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=2000)
    relevant_sources: list[str] = Field(max_length=100)
    relevant_texts: list[str] = Field(default=[], max_length=20)
    answer_keywords: list[str] = Field(default=[], max_length=20)
    query_keywords: list[str] = Field(default=[], max_length=20)
    history: list[HistoryItem] = Field(default=[], max_length=6)
    tags: list[str] = Field(default=[], max_length=20)
    split: Literal['dev', 'test', 'unspecified'] = 'unspecified'
    reference_answer: str = Field(default='', max_length=2000)


class EvaluationRequest(Input):
    cases: list[EvaluationCase] = Field(min_length=1, max_length=20)
    mode: Literal['dense', 'bm25', 'hybrid'] = 'bm25'
    top_k: int = Field(default=4, ge=1, le=10)
    rerank: bool = False
    answers: bool = False
    review_answers: bool = False

    @model_validator(mode='after')
    def review_requires_answers(self):
        if self.review_answers and not self.answers:
            raise ValueError('参考答案评审需要同时启用问答')
        if self.review_answers and any(not case.reference_answer.strip() for case in self.cases):
            raise ValueError('参考答案评审需要每题提供 reference_answer')
        return self


class BodyLimit:
    def __init__(self, app, maximum):
        self.app, self.maximum = app, maximum

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        maximum = self.maximum if '/documents' in scope.get('path', '') else 1024 * 1024
        total = 0
        async def limited_receive():
            nonlocal total
            message = await receive()
            total += len(message.get('body', b''))
            if total > maximum:
                raise HTTPException(413, '请求内容超过大小限制')
            return message
        await self.app(scope, limited_receive, send)


def create_app(settings=None, *, index=None, chat_factory=None):
    settings = settings or Settings.from_env()
    database = Database(settings)
    service = Service(database, index or MilvusIndex(settings))
    chat = chat_factory(service) if chat_factory else ChatService(service)

    @asynccontextmanager
    async def lifespan(app):
        if settings.environment == 'development':
            database.initialize()
        else:
            with database.session() as session:
                schema = session.get(SchemaVersion, 1)
                if schema is None or schema.version != SCHEMA_VERSION:
                    raise RuntimeError('Run the service init command before production startup')
        await chat.initialize()
        try:
            yield
        finally:
            try:
                await app.state.chat_runs.close()
                await chat.close()
            finally:
                try:
                    if hasattr(service.index, 'close'):
                        await asyncio.to_thread(service.index.close)
                finally:
                    database.close()

    app = FastAPI(title='RAG Knowledge Service', version='1.0.0', lifespan=lifespan,
                  docs_url='/docs' if settings.environment == 'development' else None,
                  redoc_url=None)
    app.state.database, app.state.service, app.state.chat = database, service, chat
    app.state.chat_slots = asyncio.Semaphore(4)
    app.state.chat_runs = ChatRuns(service, chat, app.state.chat_slots)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
    app.add_middleware(BodyLimit, maximum=settings.max_upload_bytes + 128 * 1024)
    bearer = HTTPBearer(auto_error=False)

    def current_actor(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if credentials is None:
            raise ServiceError(401, '请先登录')
        with database.session() as session:
            actor = authenticate(session, credentials.credentials)
        rate_limit(database, 'requests:' + actor.user_id, limit=180)
        request.state.actor = actor
        return actor

    @app.get('/metrics')
    def metrics(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        metrics_token = os.getenv('SERVICE_METRICS_TOKEN', '')
        token_matches = credentials and metrics_token and secrets.compare_digest(
            credentials.credentials.encode('utf-8'), metrics_token.encode('utf-8'))
        actor = None if token_matches else current_actor(request, credentials)
        with database.session() as session:
            if actor is not None and (actor.kind not in ('session', 'api') or not active_user(session, actor).superuser):
                raise ServiceError(403, '需要系统管理员权限')
            depths = dict(session.execute(select(ChatRun.state, func.count()).where(
                ChatRun.state.in_(('queued', 'running'))).group_by(ChatRun.state)).all())
        hits, misses = service.search_cache.stats()
        gauges = [('rag_chat_queue_depth', depths.get(state, 0), {'state': state})
                  for state in ('queued', 'running')]
        gauges.extend([('rag_search_cache_events', hits, {'result': 'hit'}),
                       ('rag_search_cache_events', misses, {'result': 'miss'})])
        return Response(METRICS.render_prometheus(gauges), headers={
            'Content-Type': 'text/plain; version=0.0.4; charset=utf-8',
            'Cache-Control': 'no-store',
        })

    def session_only(actor):
        if actor.kind != 'session':
            raise ServiceError(403, '此操作需要交互式登录')

    def admin(session, actor):
        actor.require('admin')
        if not active_user(session, actor).superuser:
            raise ServiceError(403, '需要系统管理员权限')

    @app.middleware('http')
    async def request_context(request, call_next):
        request_id = uuid.uuid4().hex
        length = request.headers.get('content-length')
        maximum = settings.max_upload_bytes + 128 * 1024 if '/documents' in request.url.path else 1024 * 1024
        if length:
            try:
                if int(length) < 0 or int(length) > maximum:
                    return JSONResponse({'detail': '请求内容超过大小限制'}, status_code=413)
            except ValueError:
                return JSONResponse({'detail': '请求长度不合法'}, status_code=400)
        response = await call_next(request)
        response.headers['X-Request-ID'] = request_id
        response.headers.setdefault('Cache-Control', 'no-store')
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response

    @app.exception_handler(ServiceError)
    async def service_error(request, error):
        actor = getattr(request.state, 'actor', None)
        if error.status in (401, 403, 404):
            with database.session() as session:
                target = '/downloads/[redacted]' if request.url.path.startswith('/downloads/') else request.url.path
                audit(session, actor, 'access.denied', target, status=error.status)
        return JSONResponse({'detail': error.detail}, status_code=error.status,
                            headers={'WWW-Authenticate': 'Bearer'} if error.status == 401 else None)

    @app.exception_handler(StaleDataError)
    async def stale_error(request, error):
        return JSONResponse({'detail': '资源被其他请求修改，请刷新后重试'}, status_code=409)

    @app.exception_handler(IntegrityError)
    async def conflict_error(request, error):
        return JSONResponse({'detail': '资源已存在或关联状态发生变化，请刷新后重试'}, status_code=409)

    @app.exception_handler(Exception)
    async def unexpected_error(request, error):
        return JSONResponse({'detail': '服务暂时不可用，请联系管理员'}, status_code=503)

    @app.get('/health/live')
    def live():
        return {'ok': True}

    @app.get('/health/ready')
    def ready():
        with database.session() as session:
            schema = session.get(SchemaVersion, 1)
            published = session.scalar(select(select(Document.id).where(
                Document.deleted.is_(False), Document.active_version.is_not(None),
                Document.active_version != '').exists()))
        try:
            index_ready = bool(service.index.health()) if hasattr(service.index, 'health') else True
        except Exception:
            index_ready = False
            return JSONResponse(status_code=503, content={'ok': False, 'index_ready': index_ready})
        if schema is None or schema.version != SCHEMA_VERSION or (published and not index_ready):
            return JSONResponse(status_code=503, content={'ok': False, 'index_ready': False})
        return {'ok': True, 'index_ready': index_ready}

    @app.post('/auth/login')
    def login(body: Login, request: Request):
        address = request.client.host if request.client else 'unknown'
        normalized = body.username.strip().lower()
        rate_limit(database, 'login-ip:' + address, limit=30)
        rate_limit(database, 'login:' + address + ':' + normalized, limit=5)
        rate_limit(database, 'login-account:' + normalized, limit=20, seconds=600)
        with database.session() as session:
            user = session.scalar(select(User).where(User.username == normalized))
            saved_hash = user.password_hash if user else DUMMY_HASH
            saved_id = user.id if user else None
        valid = verify_password(body.password, saved_hash)
        with database.session() as session:
            user = session.scalar(select(User).where(User.id == saved_id).with_for_update()) if saved_id else None
            if not user or not valid or not user.active or user.password_hash != saved_hash:
                audit(session, None, 'login.failed')
                token = None
            else:
                token = issue_token(session, user, seconds=settings.session_seconds)
                audit(session, Actor(user.id), 'login.succeeded')
        if token is None:
            raise ServiceError(401, '用户名或密码错误，或账号已停用')
        return {'access_token': token, 'token_type': 'bearer', 'expires_in': settings.session_seconds}

    @app.post('/auth/logout')
    def logout(actor: Actor = Depends(current_actor)):
        with database.session() as session:
            session.execute(delete(LoginSession).where(LoginSession.token_hash == actor.token_hash))
            audit(session, actor, 'logout')
        return {'ok': True}

    @app.get('/auth/me')
    def me(actor: Actor = Depends(current_actor)):
        with database.session() as session:
            user = active_user(session, actor)
            return {'id': user.id, 'username': user.username, 'superuser': user.superuser,
                    'session_kind': actor.kind, 'scopes': actor.scopes}

    @app.post('/auth/password')
    def change_password(body: PasswordChange, actor: Actor = Depends(current_actor)):
        session_only(actor)
        with database.session() as session:
            session.scalar(select(User).where(User.id == actor.user_id).with_for_update())
            user = active_user(session, actor)
            if not verify_password(body.old_password, user.password_hash):
                raise ServiceError(403, '原密码错误')
            user.password_hash = password_hash(body.new_password)
            session.execute(delete(LoginSession).where(LoginSession.user_id == user.id))
            audit(session, actor, 'password.changed')
        return {'ok': True, 'login_required': True}

    @app.post('/tokens', status_code=201)
    def token_create(body: AccessToken, actor: Actor = Depends(current_actor)):
        session_only(actor)
        with database.session() as session:
            user = active_user(session, actor)
            if body.kb_id:
                kb_role(session, actor, body.kb_id)
            raw = issue_token(session, user, seconds=body.hours * 3600, kind='api', scopes=body.scopes, kb_id=body.kb_id)
            audit(session, actor, 'token.created', body.kb_id or '', scopes=body.scopes)
        return {'access_token': raw, 'expires_in': body.hours * 3600}

    @app.get('/tokens')
    def token_list(actor: Actor = Depends(current_actor)):
        session_only(actor)
        with database.session() as session:
            rows = session.scalars(select(LoginSession).where(LoginSession.user_id == actor.user_id, LoginSession.kind == 'api'))
            return [{'id': r.token_hash, 'scopes': r.scopes, 'kb_id': r.kb_id, 'expires_at': r.expires_at} for r in rows]

    @app.delete('/tokens/{token_id}')
    def token_delete(token_id: str, actor: Actor = Depends(current_actor)):
        session_only(actor)
        with database.session() as session:
            session.execute(delete(LoginSession).where(LoginSession.token_hash == token_id, LoginSession.user_id == actor.user_id))
            audit(session, actor, 'token.revoked', token_id[:12])
        return {'ok': True}

    @app.get('/admin/users')
    def users(actor: Actor = Depends(current_actor)):
        with database.session() as session:
            admin(session, actor)
            return [{'id': u.id, 'username': u.username, 'active': u.active, 'superuser': u.superuser}
                    for u in session.scalars(select(User).order_by(User.created_at).limit(1000))]

    @app.post('/admin/users', status_code=201)
    def user_create(body: NewUser, actor: Actor = Depends(current_actor)):
        with database.session() as session:
            admin(session, actor)
            name, hashed = username(body.username), password_hash(body.password)
            if session.scalar(select(User.id).where(User.username == name)):
                raise ServiceError(409, '用户名已存在')
            user = User(id=new_id(), username=name, password_hash=hashed)
            session.add(user)
            audit(session, actor, 'user.created', user.id)
            return {'id': user.id, 'username': name}

    @app.put('/admin/users/{user_id}/status')
    def user_status(user_id: str, body: UserStatus, actor: Actor = Depends(current_actor)):
        with database.session() as session:
            admin(session, actor)
            user = session.get(User, user_id)
            if not user:
                raise ServiceError(404, '账号不存在')
            if user_id == actor.user_id and not body.active:
                raise ServiceError(409, '不能停用当前管理员账号')
            user.active = body.active
            if not user.active:
                session.execute(delete(LoginSession).where(LoginSession.user_id == user_id))
            audit(session, actor, 'user.status', user_id, active=body.active)
        return {'ok': True}

    @app.get('/organizations')
    def organizations(actor: Actor = Depends(current_actor)):
        actor.require('knowledge:read')
        with database.session() as session:
            user = active_user(session, actor)
            stmt = select(Organization)
            if actor.kb_id:
                stmt = stmt.where(Organization.id.in_(select(KnowledgeBase.org_id).where(KnowledgeBase.id == actor.kb_id)))
            if not user.superuser:
                stmt = stmt.where(Organization.id.in_(select(Membership.org_id).where(Membership.user_id == user.id)))
            return [{'id': row.id, 'name': row.name, 'role': org_role(session, actor, row.id)} for row in session.scalars(stmt)]

    @app.post('/organizations', status_code=201)
    def org_create(body: Named, actor: Actor = Depends(current_actor)):
        return service.create_organization(actor, body.name)

    @app.get('/organizations/{org_id}/members')
    def org_members(org_id: str, actor: Actor = Depends(current_actor)):
        session_only(actor)
        actor.require('knowledge:read')
        with database.session() as session:
            org_role(session, actor, org_id)
            rows = session.execute(select(Membership, User).join(User, User.id == Membership.user_id).where(Membership.org_id == org_id))
            return [{'user_id': user.id, 'username': user.username, 'role': member.role} for member, user in rows]

    @app.put('/organizations/{org_id}/members/{user_id}')
    def org_member_set(org_id: str, user_id: str, body: MemberRole, actor: Actor = Depends(current_actor)):
        session_only(actor)
        actor.require('documents:write')
        with database.session() as session:
            require_role(org_role(session, actor, org_id), 'admin')
            if not session.get(User, user_id):
                raise ServiceError(404, '账号不存在')
            if user_id == actor.user_id and body.role != 'admin':
                raise ServiceError(409, '请由其他管理员调整你的角色')
            member = session.get(Membership, (org_id, user_id))
            if member:
                member.role = body.role
            else:
                session.add(Membership(org_id=org_id, user_id=user_id, role=body.role))
            audit(session, actor, 'organization.member', user_id, org_id=org_id, role=body.role)
        return {'ok': True}

    @app.delete('/organizations/{org_id}/members/{user_id}')
    def org_member_delete(org_id: str, user_id: str, actor: Actor = Depends(current_actor)):
        session_only(actor)
        actor.require('documents:write')
        with database.session() as session:
            require_role(org_role(session, actor, org_id), 'admin')
            if user_id == actor.user_id:
                raise ServiceError(409, '请由其他管理员移除当前账号')
            session.execute(delete(Membership).where(Membership.org_id == org_id, Membership.user_id == user_id))
            kbs = select(KnowledgeBase.id).where(KnowledgeBase.org_id == org_id)
            session.execute(delete(KBMember).where(KBMember.kb_id.in_(kbs), KBMember.user_id == user_id))
            from .models import Document
            from sqlalchemy import update
            documents = select(Document.id).where(Document.org_id == org_id)
            session.execute(delete(DocumentGrant).where(DocumentGrant.document_id.in_(documents), DocumentGrant.user_id == user_id))
            session.execute(update(Document).where(Document.org_id == org_id).values(revision=Document.revision + 1))
            audit(session, actor, 'organization.member_removed', user_id, org_id=org_id)
        return {'ok': True}

    @app.post('/organizations/{org_id}/members')
    def org_member_by_name(org_id: str, body: MemberByName, actor: Actor = Depends(current_actor)):
        session_only(actor)
        actor.require('documents:write')
        with database.session() as session:
            require_role(org_role(session, actor, org_id), 'admin')
            user = session.scalar(select(User).where(User.username == username(body.username)))
            if not user:
                raise ServiceError(404, '账号不存在，请先联系系统管理员创建')
            user_id = user.id
        return org_member_set(org_id, user_id, MemberRole(role=body.role), actor)

    @app.get('/knowledge-bases')
    def kbs(actor: Actor = Depends(current_actor)):
        return service.list_kbs(actor)

    @app.post('/knowledge-bases', status_code=201)
    def kb_create(body: NewKB, actor: Actor = Depends(current_actor)):
        session_only(actor)
        return service.create_kb(actor, body.org_id, body.name)

    @app.get('/knowledge-bases/{kb_id}/members')
    def kb_members(kb_id: str, actor: Actor = Depends(current_actor)):
        session_only(actor)
        actor.require('knowledge:read')
        with database.session() as session:
            kb_role(session, actor, kb_id)
            rows = session.execute(select(KBMember, User).join(User, User.id == KBMember.user_id).where(KBMember.kb_id == kb_id))
            return [{'user_id': user.id, 'username': user.username, 'role': member.role} for member, user in rows]

    @app.put('/knowledge-bases/{kb_id}/members/{user_id}')
    def kb_member_set(kb_id: str, user_id: str, body: MemberRole, actor: Actor = Depends(current_actor)):
        session_only(actor)
        actor.require('documents:write')
        with database.session() as session:
            kb, role = kb_role(session, actor, kb_id)
            require_role(role, 'admin')
            member = session.get(Membership, (kb.org_id, user_id))
            if not member or (member.role == 'reader' and body.role != 'reader'):
                raise ServiceError(422, '用户须先加入组织，且知识库角色不能超过组织角色')
            existing = session.get(KBMember, (kb_id, user_id))
            if existing:
                existing.role = body.role
            else:
                session.add(KBMember(kb_id=kb_id, user_id=user_id, role=body.role))
            audit(session, actor, 'knowledge_base.member', user_id, kb_id=kb_id, role=body.role)
        return {'ok': True}

    @app.delete('/knowledge-bases/{kb_id}/members/{user_id}')
    def kb_member_delete(kb_id: str, user_id: str, actor: Actor = Depends(current_actor)):
        session_only(actor)
        actor.require('documents:write')
        with database.session() as session:
            _, role = kb_role(session, actor, kb_id)
            require_role(role, 'admin')
            session.execute(delete(KBMember).where(KBMember.kb_id == kb_id, KBMember.user_id == user_id))
            from .models import Document
            from sqlalchemy import update
            documents = select(Document.id).where(Document.kb_id == kb_id)
            session.execute(delete(DocumentGrant).where(DocumentGrant.document_id.in_(documents), DocumentGrant.user_id == user_id))
            session.execute(update(Document).where(Document.kb_id == kb_id).values(revision=Document.revision + 1))
            audit(session, actor, 'knowledge_base.member_removed', user_id, kb_id=kb_id)
        return {'ok': True}

    @app.get('/knowledge-bases/{kb_id}/documents')
    def documents(kb_id: str, actor: Actor = Depends(current_actor)):
        actor.require('knowledge:read')
        with database.session() as session:
            rows = visible_documents(session, actor, kb_id)
            result = []
            ranked = select(Job.id, func.row_number().over(partition_by=Job.document_id,
                order_by=Job.created_at.desc()).label('position')).where(Job.document_id.in_([doc.id for doc in rows])).subquery()
            latest_jobs = {job.document_id: job for job in session.scalars(select(Job).join(ranked, Job.id == ranked.c.id).where(ranked.c.position == 1))}
            for doc in rows:
                job = latest_jobs.get(doc.id)
                result.append({**document_json(doc), 'latest_job': job_json(job) if job else None})
            return result

    async def read_upload(file):
        try:
            data = await file.read(settings.max_upload_bytes + 1)
            if not data or len(data) > settings.max_upload_bytes:
                raise ServiceError(413, '文件不能为空，且不能超过 20 MB')
            return data
        finally:
            await file.close()

    @app.post('/knowledge-bases/{kb_id}/documents', status_code=202)
    async def upload(kb_id: str, file: UploadFile = File(...), visibility: Literal['private', 'kb'] = Form('private'),
                     actor: Actor = Depends(current_actor)):
        actor.require('documents:write')
        rate_limit(database, 'upload:' + actor.user_id, limit=10)
        content = await read_upload(file)
        return await asyncio.to_thread(service.upload, actor, kb_id, file.filename, content, visibility=visibility)

    @app.post('/documents/{document_id}/versions', status_code=202)
    async def upload_version(document_id: str, file: UploadFile = File(...), actor: Actor = Depends(current_actor)):
        actor.require('documents:write')
        rate_limit(database, 'upload:' + actor.user_id, limit=10)
        with database.session() as session:
            kb_id = document_access(session, actor, document_id, write=True).kb_id
        content = await read_upload(file)
        return await asyncio.to_thread(service.upload, actor, kb_id, file.filename, content, document_id=document_id)

    @app.delete('/documents/{document_id}', status_code=202)
    def document_delete(document_id: str, actor: Actor = Depends(current_actor)):
        return service.delete_document(actor, document_id)

    @app.put('/documents/{document_id}/permissions')
    def document_permissions(document_id: str, body: Sharing, actor: Actor = Depends(current_actor)):
        session_only(actor)
        return service.set_visibility(actor, document_id, body.visibility, body.readers, expected_revision=body.expected_revision)

    @app.get('/documents/{document_id}/permissions')
    def document_permissions_get(document_id: str, actor: Actor = Depends(current_actor)):
        session_only(actor)
        actor.require('documents:write')
        with database.session() as session:
            doc = document_access(session, actor, document_id, write=True)
            _, role = kb_role(session, actor, doc.kb_id)
            if doc.owner_id != actor.user_id and role != 'admin':
                raise ServiceError(403, '只有文档所有者或管理员可查看共享配置')
            readers = list(session.scalars(select(DocumentGrant.user_id).where(DocumentGrant.document_id == doc.id)))
            return {'visibility': doc.visibility, 'readers': readers, 'revision': doc.revision}

    @app.get('/documents/{document_id}/download')
    def download(document_id: str, actor: Actor = Depends(current_actor)):
        path, name = service.download(actor, document_id)
        return FileResponse(path, filename=name, media_type='application/octet-stream')

    @app.get('/jobs/{job_id}')
    def job_status(job_id: str, actor: Actor = Depends(current_actor)):
        actor.require('knowledge:read')
        with database.session() as session:
            job = session.get(Job, job_id)
            if not job:
                raise ServiceError(404, '任务不存在')
            document_access(session, actor, job.document_id, include_deleted=True)
            return job_json(job)

    @app.post('/jobs/{job_id}/retry', status_code=202)
    def retry(job_id: str, actor: Actor = Depends(current_actor)):
        return service.retry_job(actor, job_id)

    @app.post('/search')
    def search(body: Search, actor: Actor = Depends(current_actor)):
        rate_limit(database, 'search:' + actor.user_id, limit=60)
        from observability import trace_request, span
        with trace_request() as trace:
            with span('authorized_search'):
                hits = service.search(actor, body.kb_id, body.question, mode=body.mode, k=body.top_k,
                    rerank=body.rerank, recall_k=body.recall_k, rerank_k=body.rerank_k,
                    filters=body.filters.model_dump(mode='json') if body.filters else None,
                    **body.search_options())
            search_trace = trace.export()
        with database.session() as session:
            audit(session, actor, 'knowledge.search', body.kb_id, hits=len(hits))
        return {'hits': hits, 'trace': search_trace}

    @app.post('/threads', status_code=201)
    def thread_create(body: NewThread, actor: Actor = Depends(current_actor)):
        actor.require('knowledge:ask')
        with database.session() as session:
            kb_role(session, actor, body.kb_id)
            thread = ChatThread(id=new_id(), user_id=actor.user_id, kb_id=body.kb_id)
            session.add(thread)
            return {'id': thread.id, 'kb_id': thread.kb_id}

    @app.get('/threads')
    def threads(actor: Actor = Depends(current_actor)):
        actor.require('knowledge:read')
        with database.session() as session:
            result = []
            for row in session.scalars(select(ChatThread).where(ChatThread.user_id == actor.user_id).order_by(ChatThread.created_at.desc()).limit(100)):
                try:
                    kb_role(session, actor, row.kb_id)
                except ServiceError:
                    continue
                result.append({'id': row.id, 'kb_id': row.kb_id, 'created_at': row.created_at})
            return result

    @app.get('/threads/{thread_id}/turns')
    def history(thread_id: str, actor: Actor = Depends(current_actor)):
        actor.require('knowledge:read')
        return service.history(actor, thread_id)

    @app.post('/threads/{thread_id}/messages')
    async def message(thread_id: str, body: Question, request: Request, actor: Actor = Depends(current_actor)):
        rate_limit(database, 'chat:' + actor.user_id, limit=20)
        if app.state.chat_runs.execution == 'worker':
            admission = await app.state.chat_runs.start(actor, thread_id, body.run_payload(),
                request.headers.get('Idempotency-Key') or 'sync-' + uuid.uuid4().hex)
            try:
                async with asyncio.timeout(120):
                    while True:
                        state = app.state.chat_runs.get(actor, admission['id'])
                        if state['state'] == 'succeeded':
                            return state['result']
                        if state['state'] in TERMINAL:
                            if state.get('budget_exceeded'):
                                raise DailyTokenBudgetExceeded()
                            raise ServiceError(503, state.get('message', '本轮回答未完成，请重试'))
                        await asyncio.sleep(.2)
            except (TimeoutError, asyncio.CancelledError):
                try:
                    app.state.chat_runs.cancel(actor, admission['id'])
                except ServiceError:
                    pass
                raise ServiceError(504, '本轮回答超时或连接中断，已请求停止')
        try:
            await asyncio.wait_for(app.state.chat_slots.acquire(), timeout=1)
        except TimeoutError:
            raise ServiceError(429, '当前回答任务较多，请稍后重试')
        try:
            try:
                return await asyncio.wait_for(chat.reply(actor, thread_id, body.question, kind=body.kind, mode=body.mode,
                    k=body.top_k, rerank=body.rerank, enable_mcp=body.enable_mcp,
                    quality_mode=body.quality_mode, allow_general_fallback=body.allow_general_fallback,
                    preset=body.preset, decompose=body.decompose, decompose_mode=body.decompose_mode,
                    recover_missing=body.recover_missing,
                    filters=body.filters.model_dump(mode='json') if body.filters else None,
                    **body.search_options()), timeout=120)
            except TimeoutError:
                raise ServiceError(504, '本轮回答超时，已释放会话，可重新提问')
        finally:
            app.state.chat_slots.release()

    @app.post('/knowledge-bases/{kb_id}/evaluate')
    def evaluate(kb_id: str, body: EvaluationRequest, actor: Actor = Depends(current_actor)):
        from evaluation import run_evaluation
        actor.require('knowledge:read')
        if body.answers:
            actor.require('knowledge:ask')
        rate_limit(database, 'evaluate:' + actor.user_id, limit=2)
        snapshot = service.snapshot(actor, kb_id)
        cases = [case.model_dump() for case in body.cases]
        if len({case['id'] for case in cases}) != len(cases):
            raise ServiceError(422, '评测用例 ID 不能重复')
        result = run_evaluation(cases, retriever=lambda question, **kwargs: service.search(actor, kb_id, question, **kwargs),
            answerer=chat.answerer if body.answers else None, mode=body.mode, k=body.top_k, rerank=body.rerank,
            quality_config=chat.quality_config or QualityConfig.from_env(), judge=chat.judge,
            review_judge=LLMJudge() if body.review_answers else None)
        for row in result['cases']:
            if row.get('error'):
                # SDK exceptions may contain provider credentials or internal addresses.
                row['error'] = '本题评测失败，请检查服务配置后重试'
        if service.snapshot(actor, kb_id)['fingerprint'] != snapshot['fingerprint']:
            raise ServiceError(409, '权限或文档发生变化，请重新评测')
        with database.session() as session:
            audit(session, actor, 'knowledge.evaluate', kb_id, cases=len(cases))
            export = Export(id=new_id(), user_id=actor.user_id, kb_id=kb_id, fingerprint=snapshot['fingerprint'],
                            payload=result, expires_at=time.time() + 900)
            session.add(export)
            export_id = export.id
        result = {**result, 'export_id': export_id}
        return result

    @app.post('/threads/{thread_id}/runs', status_code=202)
    async def start_run(thread_id: str, body: Question, request: Request, actor: Actor = Depends(current_actor)):
        rate_limit(database, 'chat-start:' + actor.user_id, limit=40)
        return await app.state.chat_runs.start(actor, thread_id, body.run_payload(), request.headers.get('Idempotency-Key'))

    @app.get('/threads/{thread_id}/runs')
    def thread_runs(thread_id: str, actor: Actor = Depends(current_actor)):
        from .models import ChatRun
        actor.require('knowledge:read')
        with database.session() as session:
            app.state.chat_runs._thread(session, actor, thread_id)
            return [{'id': row.id, 'state': row.state} for row in session.scalars(select(ChatRun).where(
                ChatRun.thread_id == thread_id).order_by(ChatRun.created_at.desc()).limit(10))]

    @app.get('/chat-runs/{run_id}')
    def run_status(run_id: str, actor: Actor = Depends(current_actor)):
        return app.state.chat_runs.get(actor, run_id)

    @app.post('/chat-runs/{run_id}/cancel')
    def cancel_run(run_id: str, actor: Actor = Depends(current_actor)):
        return app.state.chat_runs.cancel(actor, run_id)

    @app.get('/chat-runs/{run_id}/events')
    async def run_events(run_id: str, request: Request, actor: Actor = Depends(current_actor)):
        # Validate before sending headers; tokens remain in Authorization, never URLs.
        await asyncio.to_thread(app.state.chat_runs.get, actor, run_id)

        async def events():
            import json
            previous, interval = None, .2
            while not await request.is_disconnected():
                try:
                    current = await asyncio.to_thread(app.state.chat_runs.get, actor, run_id)
                except ServiceError as exc:
                    yield 'event: invalidated\ndata: ' + json.dumps({'message': exc.detail}, ensure_ascii=False) + '\n\n'
                    return
                state = {key: value for key, value in current.items() if key != 'updated_at'}
                if state != previous:
                    previous, interval = state, .2
                    yield 'event: snapshot\ndata: ' + json.dumps(current, ensure_ascii=False) + '\n\n'
                else:
                    interval = min(1., interval * 2)
                if current['state'] in TERMINAL:
                    return
                await asyncio.sleep(interval)
        return StreamingResponse(events(), media_type='text/event-stream',
            headers={'Cache-Control': 'no-store', 'X-Accel-Buffering': 'no'})

    @app.get('/knowledge-bases/{kb_id}/evaluation-datasets')
    def evaluation_datasets(kb_id: str, actor: Actor = Depends(current_actor)):
        return business_eval.datasets(service, actor, kb_id)

    @app.post('/knowledge-bases/{kb_id}/evaluation-datasets')
    def create_dataset(kb_id: str, body: business_eval.DatasetInput, actor: Actor = Depends(current_actor)):
        return business_eval.save(service, actor, kb_id, body)

    @app.get('/knowledge-bases/{kb_id}/evaluation-datasets/{dataset_id}')
    def get_dataset(kb_id: str, dataset_id: str, actor: Actor = Depends(current_actor)):
        return business_eval.datasets(service, actor, kb_id, dataset_id)

    @app.put('/knowledge-bases/{kb_id}/evaluation-datasets/{dataset_id}')
    def update_dataset(kb_id: str, dataset_id: str, body: business_eval.DatasetInput, actor: Actor = Depends(current_actor)):
        return business_eval.save(service, actor, kb_id, body, dataset_id)

    @app.post('/knowledge-bases/{kb_id}/evaluation-datasets/{dataset_id}/compare')
    def compare_dataset(kb_id: str, dataset_id: str, body: business_eval.CompareInput, actor: Actor = Depends(current_actor)):
        rate_limit(database, 'business-evaluate:' + actor.user_id, limit=2)
        return business_eval.compare(service, chat, actor, kb_id, dataset_id, body)

    @app.get('/knowledge-bases/{kb_id}/evaluation-datasets/{dataset_id}/reports')
    def dataset_reports(kb_id: str, dataset_id: str, actor: Actor = Depends(current_actor)):
        return business_eval.reports(service, actor, kb_id, dataset_id)

    @app.post('/knowledge-bases/{kb_id}/technical-evaluation-draft')
    def technical_draft(kb_id: str, actor: Actor = Depends(current_actor)):
        rate_limit(database, 'evaluation-draft:' + actor.user_id, limit=2)
        return business_eval.technical_draft(service, actor, kb_id)

    @app.post('/documents/{document_id}/download-ticket')
    def document_ticket(document_id: str, actor: Actor = Depends(current_actor)):
        from .downloads import issue_download
        return issue_download(service, actor, 'document', document_id)

    @app.post('/archives/{archive_id}/download-ticket')
    def archive_ticket(archive_id: str, actor: Actor = Depends(current_actor)):
        from .downloads import issue_download
        return issue_download(service, actor, 'archive', archive_id)

    @app.post('/exports/{export_id}/download-ticket')
    def export_ticket(export_id: str, actor: Actor = Depends(current_actor)):
        from .downloads import issue_download
        return issue_download(service, actor, 'export', export_id)

    @app.get('/downloads/{ticket}')
    def ticket_download(ticket: str, request: Request):
        from .downloads import redeem_download
        address = request.client.host if request.client else 'unknown'
        rate_limit(database, 'download:' + address, limit=60)
        actor, record = redeem_download(service, ticket)
        if record['kind'] == 'document':
            path, name = service.download(actor, record['target_id'], expected_version=record['version_id'])
            return FileResponse(path, filename=name, media_type='application/octet-stream')
        if record['kind'] == 'archive':
            return archive_download(record['target_id'], actor)
        with database.session() as session:
            export = session.get(Export, record['target_id'])
            audit(session, actor, 'export.download', export.id)
            return JSONResponse(export.payload, headers={'Content-Disposition': 'attachment; filename="evaluation.json"'})

    @app.get('/admin/audit')
    def audit_log(actor: Actor = Depends(current_actor)):
        with database.session() as session:
            admin(session, actor)
            rows = session.scalars(select(Audit).order_by(Audit.created_at.desc()).limit(300))
            return [{key: getattr(row, key) for key in ('id', 'user_id', 'action', 'target', 'details', 'created_at')} for row in rows]

    @app.get('/archives')
    def archive_list(actor: Actor = Depends(current_actor)):
        actor.require('knowledge:read')
        session_only(actor)
        with database.session() as session:
            active_user(session, actor)
            rows = session.scalars(select(LegacyArchive).where(LegacyArchive.owner_id == actor.user_id))
            return [{'id': row.id, 'name': row.name, 'created_at': row.created_at} for row in rows]

    @app.get('/archives/{archive_id}/download')
    def archive_download(archive_id: str, actor: Actor = Depends(current_actor)):
        actor.require('knowledge:read')
        session_only(actor)
        with database.session() as session:
            active_user(session, actor)
            archive = session.get(LegacyArchive, archive_id)
            if not archive or archive.owner_id != actor.user_id:
                raise ServiceError(404, '历史档案不存在')
            path, name = service.files.path(archive.file_key), archive.name
            audit(session, actor, 'archive.download', archive.id)
        return FileResponse(path, filename=name, media_type='application/octet-stream')

    from .workspace_api import register
    register(app, service, current_actor)
    return app
