"""Application metadata is authoritative for authentication and visibility."""
from __future__ import annotations

import time
import uuid
from sqlalchemy import Boolean, Float, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def new_id():
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


class SchemaVersion(Base):
    __tablename__ = 'service_schema_version'
    id: Mapped[int] = mapped_column(primary_key=True, default=1)
    version: Mapped[int] = mapped_column(default=1)


class User(Base):
    __tablename__ = 'service_users'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    superuser: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class LoginSession(Base):
    __tablename__ = 'service_sessions'
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), index=True)
    expires_at: Mapped[float] = mapped_column(Float, index=True)
    kind: Mapped[str] = mapped_column(String(16), default='session')
    scopes: Mapped[list] = mapped_column(JSON, default=lambda: ['*'])
    kb_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    parent_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class Organization(Base):
    __tablename__ = 'service_organizations'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(120))


class Membership(Base):
    __tablename__ = 'service_memberships'
    org_id: Mapped[str] = mapped_column(ForeignKey('service_organizations.id'), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), primary_key=True, index=True)
    role: Mapped[str] = mapped_column(String(12))


class KnowledgeBase(Base):
    __tablename__ = 'service_knowledge_bases'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    org_id: Mapped[str] = mapped_column(ForeignKey('service_organizations.id'), index=True)
    owner_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'))
    name: Mapped[str] = mapped_column(String(120))
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class KBMember(Base):
    __tablename__ = 'service_kb_members'
    kb_id: Mapped[str] = mapped_column(ForeignKey('service_knowledge_bases.id'), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), primary_key=True, index=True)
    role: Mapped[str] = mapped_column(String(12))


class Document(Base):
    __tablename__ = 'service_documents'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    kb_id: Mapped[str] = mapped_column(ForeignKey('service_knowledge_bases.id'), index=True)
    org_id: Mapped[str] = mapped_column(ForeignKey('service_organizations.id'), index=True)
    owner_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'))
    name: Mapped[str] = mapped_column(String(180))
    visibility: Mapped[str] = mapped_column(String(12), default='private')
    active_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    deleted: Mapped[bool] = mapped_column(Boolean, default=False)
    revision: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    __mapper_args__ = {'version_id_col': revision}


class DocumentGrant(Base):
    __tablename__ = 'service_document_grants'
    document_id: Mapped[str] = mapped_column(ForeignKey('service_documents.id'), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), primary_key=True, index=True)


class DocumentVersion(Base):
    __tablename__ = 'service_document_versions'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    document_id: Mapped[str] = mapped_column(ForeignKey('service_documents.id'), index=True)
    file_key: Mapped[str] = mapped_column(String(300))
    digest: Mapped[str] = mapped_column(String(64))
    state: Mapped[str] = mapped_column(String(16), default='staged')
    run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class Job(Base):
    __tablename__ = 'service_jobs'
    __table_args__ = (Index('ix_jobs_claim', 'state', 'lease_until', 'created_at'),
                      Index('ix_jobs_document_time', 'document_id', 'created_at'))
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    kind: Mapped[str] = mapped_column(String(16))
    document_id: Mapped[str] = mapped_column(ForeignKey('service_documents.id'), index=True)
    version_id: Mapped[str | None] = mapped_column(ForeignKey('service_document_versions.id'), nullable=True)
    requested_by: Mapped[str] = mapped_column(ForeignKey('service_users.id'), index=True)
    state: Mapped[str] = mapped_column(String(16), default='pending', index=True)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    lease_until: Mapped[float] = mapped_column(Float, default=0)
    lease_owner: Mapped[str | None] = mapped_column(String(32), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)


class ChatThread(Base):
    __tablename__ = 'service_threads'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), index=True)
    kb_id: Mapped[str] = mapped_column(ForeignKey('service_knowledge_bases.id'), index=True)
    generation: Mapped[int] = mapped_column(Integer, default=0)
    checkpoint_epoch: Mapped[int] = mapped_column(Integer, default=0)
    fingerprint: Mapped[str] = mapped_column(String(64), default='')
    lease_owner: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lease_until: Mapped[float] = mapped_column(Float, default=0)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class ChatTurn(Base):
    __tablename__ = 'service_turns'
    __table_args__ = (Index('ix_turns_context', 'thread_id', 'generation', 'created_at'),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    thread_id: Mapped[str] = mapped_column(ForeignKey('service_threads.id'), index=True)
    generation: Mapped[int] = mapped_column(Integer)
    question: Mapped[str] = mapped_column(Text)
    result: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class Preference(Base):
    __tablename__ = 'service_preferences'
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), primary_key=True)
    key: Mapped[str] = mapped_column(String(40), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)
    context_tag: Mapped[str] = mapped_column(String(64), primary_key=True, default='')


class Audit(Base):
    __tablename__ = 'service_audit'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    action: Mapped[str] = mapped_column(String(64))
    target: Mapped[str] = mapped_column(String(160), default='')
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=time.time, index=True)


class RateBucket(Base):
    __tablename__ = 'service_rate_buckets'
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    window: Mapped[int] = mapped_column(Integer)
    count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)


class LegacyImport(Base):
    __tablename__ = 'service_legacy_imports'
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(ForeignKey('service_documents.id'))
    version_id: Mapped[str] = mapped_column(ForeignKey('service_document_versions.id'))
    source: Mapped[str] = mapped_column(Text)
    run_id: Mapped[str] = mapped_column(String(32))
    complete: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class LegacyArchive(Base):
    __tablename__ = 'service_legacy_archives'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), index=True)
    name: Mapped[str] = mapped_column(String(100))
    file_key: Mapped[str] = mapped_column(String(300))
    digest: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class Export(Base):
    __tablename__ = 'service_exports'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), index=True)
    kb_id: Mapped[str] = mapped_column(ForeignKey('service_knowledge_bases.id'))
    fingerprint: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict] = mapped_column(JSON)
    expires_at: Mapped[float] = mapped_column(Float, index=True)


class DownloadTicket(Base):
    __tablename__ = 'service_download_tickets'
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    parent_hash: Mapped[str] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(12))
    target_id: Mapped[str] = mapped_column(String(32))
    version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    expires_at: Mapped[float] = mapped_column(Float, index=True)


class JobProgress(Base):
    __tablename__ = 'service_job_progress'
    job_id: Mapped[str] = mapped_column(ForeignKey('service_jobs.id'), primary_key=True)
    owner: Mapped[str] = mapped_column(String(32))
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)


class DocumentMetadata(Base):
    __tablename__ = 'service_document_metadata'
    document_id: Mapped[str] = mapped_column(ForeignKey('service_documents.id', ondelete='CASCADE'), primary_key=True)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)


class WorkspaceSetting(Base):
    __tablename__ = 'service_workspace_settings'
    id: Mapped[str] = mapped_column(String(160), primary_key=True)
    kb_id: Mapped[str] = mapped_column(ForeignKey('service_knowledge_bases.id', ondelete='CASCADE'), index=True)
    user_id: Mapped[str | None] = mapped_column(ForeignKey('service_users.id'), nullable=True)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    revision: Mapped[int] = mapped_column(Integer, default=1)
    __mapper_args__ = {'version_id_col': revision}


class AnswerFeedback(Base):
    __tablename__ = 'service_answer_feedback'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), index=True)
    kb_id: Mapped[str] = mapped_column(ForeignKey('service_knowledge_bases.id', ondelete='CASCADE'), index=True)
    turn_id: Mapped[str] = mapped_column(ForeignKey('service_turns.id', ondelete='CASCADE'), unique=True)
    payload: Mapped[dict] = mapped_column(JSON)
    fingerprint: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class SourceConnector(Base):
    __tablename__ = 'service_source_connectors'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    kb_id: Mapped[str] = mapped_column(ForeignKey('service_knowledge_bases.id', ondelete='CASCADE'), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'))
    name: Mapped[str] = mapped_column(String(120))
    config: Mapped[dict] = mapped_column(JSON)
    entries: Mapped[dict] = mapped_column(JSON, default=dict)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    lease_owner: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lease_until: Mapped[float] = mapped_column(Float, default=0)
    next_sync: Mapped[float] = mapped_column(Float, default=0)
    status: Mapped[dict] = mapped_column(JSON, default=dict)


class ChatRequest(Base):
    __tablename__ = 'service_chat_requests'
    run_id: Mapped[str] = mapped_column(ForeignKey('service_chat_runs.id', ondelete='CASCADE'), primary_key=True)
    body: Mapped[dict] = mapped_column(JSON)
    actor: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)


class EvaluationDataset(Base):
    __tablename__ = 'service_evaluation_datasets'
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), index=True)
    kb_id: Mapped[str] = mapped_column(ForeignKey('service_knowledge_bases.id'))
    name: Mapped[str] = mapped_column(String(120))
    revision: Mapped[int] = mapped_column(Integer, default=1)
    payload: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)
    __mapper_args__ = {'version_id_col': revision}


class ChatRun(Base):
    __tablename__ = 'service_chat_runs'
    __table_args__ = (Index('ix_chat_runs_state_created', 'state', 'created_at'),
                      Index('ix_chat_runs_state_updated', 'state', 'updated_at'),
                      Index('ix_chat_runs_user_state_updated', 'user_id', 'state', 'updated_at'))
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey('service_users.id'), index=True)
    thread_id: Mapped[str] = mapped_column(ForeignKey('service_threads.id'), index=True)
    request_key: Mapped[str] = mapped_column(String(64), unique=True)
    request_hash: Mapped[str] = mapped_column(String(64))
    fingerprint: Mapped[str] = mapped_column(String(64))
    state: Mapped[str] = mapped_column(String(16), default='queued')
    owner: Mapped[str] = mapped_column(String(32))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)
