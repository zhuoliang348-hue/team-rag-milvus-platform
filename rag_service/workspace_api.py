"""Additional workspace endpoints reuse the authenticated actor and service."""
import math
import statistics
import time
from typing import Annotated

from fastapi import Depends, Query, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import Field, FiniteFloat, field_validator
from sqlalchemy import select

from . import workspace_ops as ops
from .models import ChatRun, ChatThread, ChatTurn, DocumentVersion
from .pdf_preview import MAX_BBOXES, PreviewUnavailableError, render_highlighted_page, validate_bbox
from .security import ServiceError, audit, document_access, kb_role, rate_limit


class DebugInput(ops.Input):
    question: str = ops.Field(min_length=1, max_length=2000)
    top_k: int = ops.Field(default=4, ge=1, le=10)
    include_rerank: bool = False
    filters: ops.Filters = ops.Field(default_factory=ops.Filters)


class PagePreviewInput(ops.Input):
    version_id: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')
    page: int = Field(ge=1, le=200, strict=True)
    bboxes: list[list[Annotated[FiniteFloat, Field(strict=True)]]] = Field(default_factory=list, max_length=MAX_BBOXES)
    dpi: int = Field(default=144, ge=72, le=200, strict=True)

    @field_validator('bboxes')
    @classmethod
    def valid_boxes(cls, boxes):
        for box in boxes:
            validate_bbox(box)
        return boxes


def register(app, service, actor_dependency):
    actor_dep = Depends(actor_dependency)

    @app.get('/knowledge-bases/{kb_id}/policy')
    def get_policy(kb_id: str, actor=actor_dep):
        return ops.setting(service, actor, kb_id)

    @app.put('/knowledge-bases/{kb_id}/policy')
    def put_policy(kb_id: str, body: ops.Policy, revision: int | None = None, actor=actor_dep):
        return ops.save_setting(service, actor, kb_id, body, expected_revision=revision)

    @app.get('/knowledge-bases/{kb_id}/chat-settings')
    def get_chat_settings(kb_id: str, actor=actor_dep):
        return ops.setting(service, actor, kb_id, personal=True)

    @app.put('/knowledge-bases/{kb_id}/chat-settings')
    def put_chat_settings(kb_id: str, body: ops.ChatSettings, revision: int | None = None, actor=actor_dep):
        return ops.save_setting(service, actor, kb_id, body, personal=True, expected_revision=revision)

    @app.get('/documents/{doc_id}/metadata')
    def get_metadata(doc_id: str, actor=actor_dep):
        return ops.metadata(service, actor, doc_id)

    @app.put('/documents/{doc_id}/metadata')
    def put_metadata(doc_id: str, body: ops.Metadata, actor=actor_dep):
        return ops.metadata(service, actor, doc_id, body)

    @app.get('/documents/{doc_id}/preview')
    def preview(doc_id: str, limit: int = Query(default=20, ge=1, le=50), actor=actor_dep):
        return ops.preview(service, actor, doc_id, limit)

    @app.post('/documents/{doc_id}/page-preview', response_class=Response,
              responses={200: {'content': {'image/png': {}}}})
    def page_preview(doc_id: str, body: PagePreviewInput, actor=actor_dep):
        actor.require('knowledge:read')
        rate_limit(service.db, 'page-preview:' + actor.user_id, limit=30)
        with service.db.session() as session:
            doc = document_access(session, actor, doc_id)
            if not doc.name.lower().endswith('.pdf'):
                raise ServiceError(422, '仅 PDF 文档支持原页预览')
            kb_id, revision, version_id = doc.kb_id, doc.revision, doc.active_version
            version = session.get(DocumentVersion, version_id) if version_id else None
            if not version or version.state != 'ready' or version.document_id != doc_id:
                raise ServiceError(409, '文档尚未准备好')
            if body.version_id is not None and body.version_id != version_id:
                raise ServiceError(409, '文档版本发生变化，请刷新后重试')
            path = service.files.path(version.file_key)
        before = service.snapshot_fingerprint(actor, kb_id)
        try:
            png = render_highlighted_page(path, page=body.page, bboxes=body.bboxes, dpi=body.dpi)
        except ValueError:
            raise ServiceError(422, '无法预览 PDF 页面，请检查页码、坐标、页面尺寸或文件状态') from None
        except (PreviewUnavailableError, TimeoutError, OSError):
            raise ServiceError(503, 'PDF 原页预览暂不可用，请稍后重试') from None

        changed = '权限或文档发生变化，请刷新后重试'
        try:
            if service.snapshot_fingerprint(actor, kb_id) != before:
                raise ServiceError(409, changed)
            with service.db.session() as session:
                doc = document_access(session, actor, doc_id)
                version = session.get(DocumentVersion, version_id)
                # Also detect changes between the initial document lookup and the first snapshot.
                if (doc.revision, doc.active_version) != (revision, version_id) or not version or version.state != 'ready':
                    raise ServiceError(409, changed)
                audit(session, actor, 'document.page_preview', doc_id, page=body.page, boxes=len(body.bboxes))
        except ServiceError as error:
            if error.status in (401, 403, 404):
                raise ServiceError(409, changed) from None
            raise
        return Response(content=png, media_type='image/png', headers={
            'Cache-Control': 'no-store, private', 'X-Content-Type-Options': 'nosniff',
        })

    @app.exception_handler(RequestValidationError)
    async def page_preview_validation_error(request, error):
        if request.scope.get('endpoint') is page_preview:
            # Validation inputs can include non-finite numbers that JSON cannot serialize.
            details = [{key: item[key] for key in ('loc', 'type', 'msg')} for item in error.errors()]
            return JSONResponse({'detail': details}, status_code=422)
        return await request_validation_exception_handler(request, error)

    @app.post('/turns/{turn_id}/feedback')
    def feedback(turn_id: str, body: ops.FeedbackInput, actor=actor_dep):
        return ops.feedback(service, actor, turn_id, body)

    @app.get('/knowledge-bases/{kb_id}/feedback')
    def feedback_list(kb_id: str, team: bool = False, actor=actor_dep):
        return ops.feedback_rows(service, actor, kb_id, team=team)

    @app.post('/knowledge-bases/{kb_id}/feedback/{feedback_id}/evaluation-draft')
    def feedback_draft(kb_id: str, feedback_id: str, actor=actor_dep):
        return ops.feedback_draft(service, actor, kb_id, feedback_id)

    @app.post('/knowledge-bases/{kb_id}/retrieval-debug')
    def debug(kb_id: str, body: DebugInput, actor=actor_dep):
        actor.require('knowledge:read')
        rate_limit(service.db, 'retrieval-debug:' + actor.user_id, limit=10)
        from rag_core import format_context, retrieval_budgets

        before = service.snapshot_fingerprint(actor, kb_id)
        recall_k, rerank_k = retrieval_budgets(body.top_k)
        stages = {}
        for mode, rerank in [('bm25', False), ('dense', False), ('hybrid', False)] + ([('hybrid', True)] if body.include_rerank else []):
            started = time.monotonic()
            hits = service.search(actor, kb_id, body.question, mode=mode, k=body.top_k,
                                  rerank=rerank, recall_k=recall_k, rerank_k=rerank_k,
                                  filters=body.filters.model_dump(mode='json'))
            stages['reranked' if rerank else mode] = {'hits': hits, 'elapsed_ms': round((time.monotonic()-started)*1000, 1)}
        if service.snapshot_fingerprint(actor, kb_id) != before:
            raise ServiceError(409, '资料或权限变化，请重新调试')
        final = stages['reranked' if body.include_rerank else 'hybrid']['hits']
        return {'query': body.question, 'stages': stages, 'final_hits': final,
                'budgets': {'top_k': body.top_k, 'recall_k': recall_k, 'rerank_k': rerank_k},
                'context': format_context(final), 'score_note': '各检索方式的分数口径不同，不可直接横向比较'}

    @app.get('/knowledge-bases/{kb_id}/operations')
    def operations(kb_id: str, actor=actor_dep):
        actor.require('knowledge:read')
        with service.db.session() as session:
            _, role = kb_role(session, actor, kb_id)
            stmt = select(ChatTurn).join(ChatThread, ChatThread.id == ChatTurn.thread_id).where(
                ChatThread.kb_id == kb_id, ChatTurn.created_at >= time.time()-30*86400)
            if role != 'admin':
                stmt = stmt.where(ChatThread.user_id == actor.user_id)
            turns = list(session.scalars(stmt.order_by(ChatTurn.created_at.desc()).limit(1000)))
            runs = select(ChatRun.state, ChatRun.created_at, ChatRun.payload['started_at']).join(
                ChatThread, ChatThread.id == ChatRun.thread_id).where(ChatThread.kb_id == kb_id)
            if role != 'admin':
                runs = runs.where(ChatThread.user_id == actor.user_id)
            active = session.execute(runs.with_only_columns(ChatRun.state).where(
                ChatRun.state.in_(('queued', 'running')))).scalars().all()
            recent = session.execute(runs.where(ChatRun.created_at >= time.time() - 30 * 86400)
                                     .order_by(ChatRun.created_at.desc(), ChatRun.id).limit(1000)).all()
        states = dict.fromkeys(('queued', 'running', 'succeeded', 'failed', 'cancelled', 'interrupted'), 0)
        waits = []
        for state, created_at, started_at in recent:
            if state in states:
                states[state] += 1
            if type(started_at) in (int, float):
                wait = (started_at - created_at) * 1000
                if math.isfinite(wait) and wait >= 0:
                    waits.append(wait)
        p95_wait = statistics.quantiles(waits, n=100, method='inclusive')[94] if len(waits) > 1 else next(iter(waits), None)
        budget = ops.setting(service, actor, kb_id)['daily_token_budget']
        used = ops.daily_tokens_used(service, kb_id)
        hits, misses = service.search_cache.stats()
        times, quality, tokens = [], {}, 0
        for turn in turns:
            trace = turn.result.get('trace', {})
            if isinstance(trace.get('total_ms'), (int, float)):
                times.append(trace['total_ms'])
            status = turn.result.get('quality', {}).get('status', 'tool')
            quality[status] = quality.get(status, 0) + 1
            for usage in trace.get('model_calls', []):
                tokens += (usage.get('input_tokens') or 0) + (usage.get('output_tokens') or 0)
        times.sort()
        return {'scope': 'knowledge_base' if role == 'admin' else 'my_usage', 'days': 30, 'sample_limit': 1000,
            'completed_turns': len(turns), 'quality_statuses': quality, 'reported_tokens': tokens,
            'p50_ms': statistics.median(times) if times else None,
            'p95_ms': times[min(len(times)-1, int((len(times)-1)*.95))] if times else None,
            'queued': active.count('queued'), 'running': active.count('running'),
            'run_states': states, 'queue_wait_p50_ms': statistics.median(waits) if waits else None,
            'queue_wait_p95_ms': p95_wait, 'daily_tokens_used': used, 'daily_token_budget': budget,
            'budget_exceeded': budget is not None and used >= budget,
            'cache': {'scope': 'current_process', 'hits': hits, 'misses': misses},
            'execution': __import__('os').getenv('SERVICE_CHAT_EXECUTION', 'inline')}

    from . import source_sync

    @app.get('/knowledge-bases/{kb_id}/connectors')
    def connectors(kb_id: str, actor=actor_dep):
        return source_sync.list_connectors(service, actor, kb_id)

    @app.post('/knowledge-bases/{kb_id}/connectors', status_code=201)
    def add_connector(kb_id: str, body: source_sync.ConnectorInput, actor=actor_dep):
        return source_sync.create(service, actor, kb_id, body)

    @app.post('/connectors/{connector_id}/sync')
    def sync(connector_id: str, actor=actor_dep):
        return source_sync.sync(service, connector_id, actor=actor)

    @app.delete('/connectors/{connector_id}')
    def disable_connector(connector_id: str, actor=actor_dep):
        return source_sync.disable(service, actor, connector_id)
