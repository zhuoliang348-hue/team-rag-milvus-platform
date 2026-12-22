"""Version-aware knowledge governance and human feedback, using existing ACLs."""
from __future__ import annotations

import hashlib
import json
import time
from contextlib import nullcontext
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from sqlalchemy import select

from observability import METRICS

from .models import (AnswerFeedback, ChatThread, ChatTurn, Document, DocumentMetadata,
                     DocumentVersion, WorkspaceSetting, new_id)
from .security import ServiceError, active_user, audit, document_access, kb_role, require_role

PRESETS = {
    'custom': {},
    'fast': {'mode': 'hybrid', 'top_k': 3, 'rerank': False, 'quality_mode': 'off', 'allow_general_fallback': False, 'decompose': False},
    'strict': {'mode': 'hybrid', 'top_k': 5, 'rerank': False, 'quality_mode': 'guarded', 'allow_general_fallback': False, 'decompose': False},
    'learning': {'mode': 'hybrid', 'top_k': 4, 'rerank': False, 'quality_mode': 'off', 'allow_general_fallback': True, 'decompose': False},
    'comparison': {'mode': 'hybrid', 'top_k': 8, 'rerank': False, 'quality_mode': 'guarded', 'allow_general_fallback': False, 'decompose': True},
}


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Metadata(Input):
    publisher: str = Field(default='', max_length=120)
    category: str = Field(default='', max_length=80)
    product_version: str = Field(default='', max_length=80)
    status: Literal['published', 'draft', 'retired'] = 'published'
    effective_from: date | None = None
    effective_until: date | None = None
    priority: int = Field(default=0, ge=0, le=10)
    superseded_by: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')
    @model_validator(mode='after')
    def dates(self):
        if self.effective_from and self.effective_until and self.effective_from > self.effective_until:
            raise ValueError('生效日期不能晚于失效日期')
        return self


class Filters(Input):
    document_ids: list[str] = Field(default_factory=list, max_length=50)
    publisher: str = Field(default='', max_length=120)
    category: str = Field(default='', max_length=80)
    product_version: str = Field(default='', max_length=80)
    as_of: date | None = None


class Policy(Input):
    default_preset: Literal['custom', 'fast', 'strict', 'learning', 'comparison'] = 'custom'
    require_evidence: bool = False
    allow_general: bool = True
    daily_token_budget: int | None = Field(default=None, ge=1000, le=100_000_000, strict=True)


class RetrievalOptions(Input):
    rerank_policy: Literal['always', 'auto', 'never'] | None = None
    min_score: FiniteFloat | None = None
    max_per_doc: int | None = Field(default=None, ge=1, strict=True)

    def search_options(self):
        return self.model_dump(include=set(RetrievalOptions.model_fields), exclude_none=True)


class DecompositionOptions(RetrievalOptions):
    decompose: bool = False
    decompose_mode: Literal['rules', 'auto'] | None = None
    recover_missing: bool = False


class ChatSettings(DecompositionOptions):
    preset: Literal['custom', 'fast', 'strict', 'learning', 'comparison'] = 'custom'
    mode: Literal['dense', 'bm25', 'hybrid'] = 'hybrid'
    top_k: int = Field(default=4, ge=1, le=10)
    rerank: bool = False
    quality_mode: Literal['off', 'guarded'] = 'off'
    allow_general_fallback: bool = False


class FeedbackInput(Input):
    rating: Literal['helpful', 'problem']
    reason: Literal['none', 'missing', 'citation', 'incomplete', 'conflict', 'incorrect', 'other'] = 'none'
    comment: str = Field(default='', max_length=1500)
    share_with_editors: bool = False


def setting(service, actor, kb_id, *, personal=False):
    actor.require('knowledge:read')
    with service.db.session() as session:
        kb_role(session, actor, kb_id)
        key = f'chat:{actor.user_id}:{kb_id}' if personal else f'policy:{kb_id}'
        row = session.get(WorkspaceSetting, key)
        defaults = ChatSettings() if personal else Policy()
        return {**defaults.model_dump(), **(row.payload if row else {}), 'revision': row.revision if row else 0}


def save_setting(service, actor, kb_id, body, *, personal=False, expected_revision=None):
    actor.require('knowledge:read' if personal else 'documents:write')
    with service.db.session() as session:
        _, role = kb_role(session, actor, kb_id)
        if not personal:
            require_role(role, 'admin')
        key = f'chat:{actor.user_id}:{kb_id}' if personal else f'policy:{kb_id}'
        row = session.get(WorkspaceSetting, key)
        if expected_revision is not None and expected_revision != (row.revision if row else 0):
            raise ServiceError(409, '设置已被更新，请刷新后重试')
        if row:
            row.payload = body.model_dump(mode='json')
        else:
            session.add(WorkspaceSetting(id=key, kb_id=kb_id, user_id=actor.user_id if personal else None,
                                        payload=body.model_dump(mode='json')))
        audit(session, actor, 'workspace.settings' if personal else 'knowledge.policy', kb_id)
    return setting(service, actor, kb_id, personal=personal)


def _daily_tokens_used(session, kb_id):
    local_zone = timezone(timedelta(hours=8))
    start = datetime.now(local_zone).replace(hour=0, minute=0, second=0, microsecond=0)
    stmt = select(ChatTurn.result['trace']).join(ChatThread, ChatThread.id == ChatTurn.thread_id).where(
        ChatThread.kb_id == kb_id, ChatTurn.created_at >= start.timestamp(),
        ChatTurn.created_at < (start + timedelta(days=1)).timestamp()).execution_options(yield_per=256)
    used = 0
    for trace in session.scalars(stmt):
        if not isinstance(trace, dict):
            continue
        calls = trace.get('model_calls')
        usage = calls if isinstance(calls, list) and calls else [trace.get('token_totals')]
        for row in usage:
            if not isinstance(row, dict) or row.get('reported') is False:
                continue
            for key in ('input_tokens', 'output_tokens'):
                value = row.get(key)
                if type(value) is int and value >= 0:
                    used += value
    return used


def daily_tokens_used(service, kb_id):
    with service.db.session() as session:
        return _daily_tokens_used(session, kb_id)


class DailyTokenBudgetExceeded(ServiceError):
    def __init__(self):
        super().__init__(429, '本知识库今日模型 Token 预算已用尽，请联系管理员调整或明日重试')


def enforce_daily_token_budget(service, actor, kb_id, *, session=None):
    actor.require('knowledge:read')
    context = service.db.session() if session is None else nullcontext(session)
    with context as budget_session:
        row = budget_session.get(WorkspaceSetting, f'policy:{kb_id}')
        payload = row.payload if row is not None else None
        budget = payload.get('daily_token_budget') if isinstance(payload, dict) else None
        if budget is None:
            return
        kb_role(budget_session, actor, kb_id)
        used = _daily_tokens_used(budget_session, kb_id)
        if used < budget:
            return
        audit(budget_session, actor, 'budget.exceeded', kb_id, used=used, limit=budget)
    METRICS.inc('rag_budget_rejections_total')
    raise DailyTokenBudgetExceeded()


def effective_settings(service, actor, kb_id, options):
    policy = setting(service, actor, kb_id)
    chosen = options.get('preset') or policy['default_preset']
    result = {**options, **PRESETS.get(chosen, {})}
    if policy['require_evidence']:
        result['quality_mode'] = 'guarded'
    if not policy['allow_general']:
        result['allow_general_fallback'] = False
    result['applied_policy'] = {'preset': chosen, 'revision': policy['revision'],
        'require_evidence': policy['require_evidence'], 'allow_general': policy['allow_general']}
    return result


def metadata(service, actor, document_id, body=None):
    actor.require('knowledge:read' if body is None else 'documents:write')
    with service.db.session() as session:
        doc = document_access(session, actor, document_id, write=body is not None)
        row = session.get(DocumentMetadata, doc.id)
        if body is not None:
            if body.superseded_by:
                replacement = document_access(session, actor, body.superseded_by)
                if replacement.id == doc.id or replacement.kb_id != doc.kb_id:
                    raise ServiceError(422, '替代文档须为同一知识库的另一份可读文档')
            payload = body.model_dump(mode='json')
            if row:
                row.payload = payload
            else:
                row = DocumentMetadata(document_id=doc.id, payload=payload)
                session.add(row)
            doc.revision += 1
            audit(session, actor, 'document.metadata', doc.id)
        return row.payload if row else Metadata().model_dump(mode='json')


def matches(meta, filters=None):
    filters = filters or {}
    today = datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    when = str(filters.get('as_of') or today)
    if meta.get('status', 'published') != 'published':
        return False
    if meta.get('effective_from') and meta['effective_from'] > when:
        return False
    if meta.get('effective_until') and meta['effective_until'] < when:
        return False
    return all(not filters.get(key) or meta.get(key) == filters[key]
               for key in ('publisher', 'category', 'product_version'))


def preview(service, actor, document_id, limit=20):
    actor.require('knowledge:read')
    with service.db.session() as session:
        doc = document_access(session, actor, document_id)
        kb_id, version_id = doc.kb_id, doc.active_version
    before = service.snapshot(actor, kb_id)
    version = next((v for v in before['versions'] if v[:2] == (document_id, version_id)), None)
    if not version:
        raise ServiceError(409, '文档尚未就绪')
    if hasattr(service.index, 'rows'):
        rows = [dict(row) for row in service.index.rows if (row['doc_id'], row['version_id'], row['run_id']) == version][:limit]
    else:
        db = service.index.client_factory()
        try:
            fields = ['text', 'page', 'chunk_index']
            if service.index.pipeline:
                fields += ['body_text', 'parent_text', 'section_path', 'block_kind', 'provenance']
            expr = f'doc_id == {json.dumps(document_id)} and version_id == {json.dumps(version_id)} and run_id == {json.dumps(version[2])}'
            rows = db.query(collection_name=service.index.collection, filter=expr, output_fields=fields, limit=limit,
                            consistency_level='Strong')
            rows.sort(key=lambda row: row.get('chunk_index', 0))
        finally:
            db.close()
    if service.snapshot(actor, kb_id)['fingerprint'] != before['fingerprint']:
        raise ServiceError(409, '资料或权限已变化，请重新查看')
    return {'document_id': document_id, 'version_id': version_id,
            'profile': service.settings.index_profile, 'chunks': rows, 'limit': limit}


def feedback(service, actor, turn_id, body):
    actor.require('knowledge:ask')
    with service.db.session() as session:
        active_user(session, actor)
        turn = session.get(ChatTurn, turn_id)
        thread = session.get(ChatThread, turn.thread_id) if turn else None
        if not thread or thread.user_id != actor.user_id:
            raise ServiceError(404, '回答不存在')
        kb_id, generation, question, result = thread.kb_id, turn.generation, turn.question, turn.result
        if generation != thread.generation:
            raise ServiceError(409, '该轮已不属于当前资料版本')
    snapshot = service.snapshot(actor, kb_id)
    with service.db.session() as session:
        thread = session.get(ChatThread, thread.id)
        if thread.fingerprint != snapshot['fingerprint']:
            raise ServiceError(409, '资料或权限已变化，请重新提问后反馈')
        row = session.scalar(select(AnswerFeedback).where(AnswerFeedback.turn_id == turn_id))
        payload = {**body.model_dump(), 'question': question, 'answer': result['answer'],
                   'sources': result.get('sources', []), 'quality': result.get('quality', {}),
                   'source_revisions': {hit['doc_id']: snapshot['metadata'].get(hit['doc_id'], {}).get('revision')
                                        for hit in result.get('sources', []) if hit.get('doc_id')},
                   'applied_policy': result.get('applied_policy', {})}
        if row:
            row.payload = payload
            row.fingerprint = snapshot['fingerprint']
        else:
            row = AnswerFeedback(id=new_id(), user_id=actor.user_id, kb_id=kb_id,
                                 turn_id=turn_id, payload=payload, fingerprint=snapshot['fingerprint'])
            session.add(row)
        audit(session, actor, 'answer.feedback', turn_id, rating=body.rating, reason=body.reason)
        return {'id': row.id, 'saved': True}


def feedback_rows(service, actor, kb_id, *, team=False):
    actor.require('knowledge:read')
    snapshot = service.snapshot(actor, kb_id)
    with service.db.session() as session:
        _, role = kb_role(session, actor, kb_id)
        if team:
            require_role(role, 'editor')
        stmt = select(AnswerFeedback).where(AnswerFeedback.kb_id == kb_id)
        if not team:
            stmt = stmt.where(AnswerFeedback.user_id == actor.user_id)
        result = []
        allowed = {(doc, version) for doc, version, _ in snapshot['versions']}
        for row in session.scalars(stmt.order_by(AnswerFeedback.created_at.desc()).limit(100)):
            if row.user_id == actor.user_id:
                visible = row.fingerprint == snapshot['fingerprint']
            else:
                visible = row.payload.get('share_with_editors', False) and all(
                    (hit.get('doc_id'), hit.get('version_id')) in allowed and
                    snapshot['metadata'][hit['doc_id']]['revision'] == row.payload.get('source_revisions', {}).get(hit['doc_id'])
                    and matches(snapshot['metadata'][hit['doc_id']]['metadata'])
                    for hit in row.payload.get('sources', []))
            if visible:
                result.append({'id': row.id, 'created_at': row.created_at, **row.payload})
        return result


def feedback_draft(service, actor, kb_id, feedback_id):
    from .business_eval import DatasetInput, save, technical_group
    row = next((row for row in feedback_rows(service, actor, kb_id, team=True) if row['id'] == feedback_id), None)
    if not row:
        raise ServiceError(404, '反馈不存在或对应资料版本已失效')
    _, role = None, None
    with service.db.session() as session:
        _, role = kb_role(session, actor, kb_id)
        require_role(role, 'editor')
    evidence = [{'document_id': hit['doc_id'], 'version_id': hit['version_id'],
                 'page': hit.get('page', 0), 'quote': hit['text'][:500]}
                for hit in row['sources'][:4] if hit.get('doc_id') and hit.get('version_id')]
    case = {'id': 'feedback-' + feedback_id[:12], 'question': row['question'],
        'group': technical_group(row['sources'][0]['source']) if evidence else 'feedback-no-evidence',
        'review_status': 'draft', 'answerable': bool(evidence), 'reference_answer': '',
        'evidence': evidence, 'tags': ['user-feedback', row['reason']]}
    # A bad answer is never promoted into a reference answer or an approved case.
    return save(service, actor, kb_id, DatasetInput.model_validate({'name': '用户反馈待审核题', 'cases': [case]}))
