from __future__ import annotations

import asyncio
import hashlib
import json
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

from sqlalchemy import delete, select

from agent_graph import build_workflow, memory_write_requested
from conversation import create_chat_model, query_model
from rag_core import generate_answer
from tool_results import collect_turn_result
from quality import run_pipeline, guard_agent_result

from .models import ChatThread, ChatTurn, LoginSession, Preference, User, new_id
from .security import ServiceError, active_user, audit, issue_token
from .service import eligible_document_ids


def postgres_url(settings):
    from sqlalchemy.engine import make_url
    return make_url(settings.database_url).set(drivername='postgresql').render_as_string(hide_password=False)


class PreferenceStore:
    def __init__(self, service, actor, snapshot, *, filter_tag='all'):
        self.service, self.db, self.actor = service, service.db, actor
        self.snapshot, self.filter_tag = snapshot, filter_tag

    def _check(self, namespace, write=False):
        if tuple(namespace) != ('user_preferences', self.actor.user_id):
            raise ServiceError(403, '偏好访问权限不足')
        self.actor.require('preferences:write' if write else 'knowledge:read')
        current = self.service.snapshot(self.actor, self.snapshot['kb_id'])
        if current['fingerprint'] != self.snapshot['fingerprint']:
            raise ServiceError(409, '权限或文档发生变化，请重试')
        # Arbitrary tool-saved values may quote documents. Reuse only under the
        # same KB/readable document set, so revoked evidence cannot re-enter via memory.
        context = [current['kb_id'], sorted((d, v) for d, v, _ in current['versions'])]
        if self.filter_tag != 'all':
            context.append(self.filter_tag)
        return hashlib.sha256(json.dumps(context).encode()).hexdigest()

    def search(self, namespace, limit=20):
        tag = self._check(namespace)
        with self.db.session() as session:
            active_user(session, self.actor)
            rows = session.scalars(select(Preference).where(Preference.user_id == self.actor.user_id,
                                                           Preference.context_tag == tag).limit(min(limit, 20)))
            return [SimpleNamespace(key=row.key, value=row.value) for row in rows]

    def get(self, namespace, key):
        tag = self._check(namespace)
        with self.db.session() as session:
            active_user(session, self.actor)
            item = session.get(Preference, (self.actor.user_id, key, tag))
            return SimpleNamespace(value=item.value) if item and item.context_tag == tag else None

    def put(self, namespace, key, value, **kwargs):
        tag = self._check(namespace, True)
        with self.db.session() as session:
            active_user(session, self.actor)
            item = session.get(Preference, (self.actor.user_id, key, tag))
            if item:
                item.value = value
                item.context_tag = tag
            else:
                session.add(Preference(user_id=self.actor.user_id, key=key, value=value, context_tag=tag))
            audit(session, self.actor, 'preference.save', key)

    def delete(self, namespace, key):
        self._check(namespace, True)
        with self.db.session() as session:
            active_user(session, self.actor)
            session.execute(delete(Preference).where(Preference.user_id == self.actor.user_id, Preference.key == key))
            audit(session, self.actor, 'preference.delete', key)


class ChatService:
    def __init__(self, service, *, model_factory=None, answerer=None, rewrite_factory=None,
                 quality_config=None, judge=None, stream_model_factory=None, general_answerer=None):
        self.service, self.db = service, service.db
        self.model_factory = model_factory or (lambda: create_chat_model(role='agent'))
        self.answerer = answerer or generate_answer
        self.rewrite_factory = rewrite_factory or query_model
        self.quality_config, self.judge = quality_config, judge
        self.pool = None
        self.stream_model_factory = stream_model_factory
        self.native_answerer = answerer is None
        self.general_answerer = general_answerer

    async def initialize(self):
        if self.db.engine.dialect.name == 'postgresql':
            from psycopg.rows import dict_row
            from psycopg_pool import ConnectionPool
            self.pool = ConnectionPool(postgres_url(self.service.settings), min_size=1, max_size=8,
                                             open=False, kwargs={'autocommit': True, 'row_factory': dict_row,
                                                                 'prepare_threshold': 0})
            await asyncio.to_thread(self.pool.open)
            await asyncio.to_thread(self.pool.wait, timeout=30)
            # Schema setup belongs to the explicit initialization command.
        else:
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
            path = self.service.settings.storage.parent / 'service_checkpoints.sqlite3'
            path.parent.mkdir(parents=True, exist_ok=True)
            async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
                await saver.setup()

    async def close(self):
        if self.pool:
            await asyncio.to_thread(self.pool.close)

    @asynccontextmanager
    async def checkpointer(self):
        if self.pool:
            from .checkpoints import PortablePostgresSaver
            yield PortablePostgresSaver(self.pool)
        else:
            from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
            path = self.service.settings.storage.parent / 'service_checkpoints.sqlite3'
            async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
                yield saver

    async def reply(self, actor, thread_id, question, *, kind='standard', mode='hybrid', k=4,
                    rerank=False, enable_mcp=False, emit=None, allow_general_fallback=False, quality_mode=None,
                    preset=None, decompose=False, filters=None, rerank_policy=None, min_score=None,
                    max_per_doc=None, decompose_mode=None, recover_missing=False):
        from observability import trace_request
        with trace_request() as trace:
            try:
                result = await self._reply(actor, thread_id, question, kind=kind, mode=mode, k=k,
                                           rerank=rerank, enable_mcp=enable_mcp, emit=emit,
                                           allow_general_fallback=allow_general_fallback, quality_mode=quality_mode,
                                           preset=preset, decompose=decompose, filters=filters,
                                           rerank_policy=rerank_policy, min_score=min_score, max_per_doc=max_per_doc,
                                           decompose_mode=decompose_mode, recover_missing=recover_missing)
                result['trace'] = trace.export()
                return result
            finally:
                if emit:
                    await emit('trace', trace.export())

    async def _reply(self, actor, thread_id, question, *, kind='standard', mode='hybrid', k=4,
                    rerank=False, enable_mcp=False, emit=None, allow_general_fallback=False, quality_mode=None,
                    preset=None, decompose=False, filters=None, rerank_policy=None, min_score=None,
                    max_per_doc=None, decompose_mode=None, recover_missing=False):
        from dataclasses import replace
        from quality import QualityConfig

        # Request overrides must never mutate the configuration shared by users.
        actor.require('knowledge:ask')
        kb_id, lease = self.service.acquire_thread(actor, thread_id, lease=getattr(emit, 'run_id', None))
        ephemeral_hash = None
        try:
            from .workspace_ops import Filters, effective_settings, enforce_daily_token_budget
            await asyncio.to_thread(enforce_daily_token_budget, self.service, actor, kb_id)
            filters = Filters.model_validate(filters or {}).model_dump(mode='json', exclude_defaults=True)
            if filters.get('document_ids'):
                filters['document_ids'] = sorted(set(filters['document_ids']))
            filter_tag = (hashlib.sha256(json.dumps(filters, sort_keys=True, ensure_ascii=False,
                                                   separators=(',', ':')).encode()).hexdigest()[:16]
                          if filters else 'all')
            options = effective_settings(self.service, actor, kb_id, dict(preset=preset, mode=mode,
                top_k=k, rerank=rerank, quality_mode=quality_mode,
                allow_general_fallback=allow_general_fallback, decompose=decompose))
            mode, k, rerank = options['mode'], options['top_k'], options['rerank']
            allow_general_fallback, decompose = options['allow_general_fallback'], options['decompose']
            quality_config = self.quality_config or QualityConfig.from_env()
            if options['quality_mode'] is not None:
                quality_config = replace(quality_config, mode=options['quality_mode'])
            snapshot = self.service.snapshot(actor, kb_id)
            eligible = eligible_document_ids(snapshot, filters)
            allowed = {(doc, version) for doc, version, _ in snapshot['versions'] if doc in eligible}

            def validate_sources(result):
                if any((s.get('doc_id'), s.get('version_id')) not in allowed for s in result.get('sources', [])):
                    raise ServiceError(503, '回答来源权限校验失败')

            with self.db.session() as session:
                thread = session.get(ChatThread, thread_id)
                if thread.fingerprint != snapshot['fingerprint']:
                    thread.generation += 1
                    thread.fingerprint = snapshot['fingerprint']
                generation = thread.generation
                checkpoint_epoch = thread.checkpoint_epoch
                turns_query = select(ChatTurn).where(ChatTurn.thread_id == thread.id,
                                                     ChatTurn.generation == generation)
                if filters:
                    turns_query = turns_query.where(ChatTurn.result['applied_filters_tag'].as_string() == filter_tag)
                turns = list(session.scalars(turns_query.order_by(ChatTurn.created_at.desc()).limit(3)))[::-1]
                history = []
                for turn in turns:
                    history.extend([{'role': 'user', 'content': turn.question,
                                     'retrieval_query': turn.result.get('retrieval_query', '')},
                                    {'role': 'assistant', 'content': turn.result['answer']}])

            retrieval_plans = []
            retrieval_options = {key: value for key, value in dict(
                rerank_policy=rerank_policy, min_score=min_score, max_per_doc=max_per_doc).items() if value is not None}

            def retrieve(question, **kwargs):
                def search(query, **search_options):
                    return self.service.search(actor, kb_id, query, filters=filters, **search_options)
                search_options = {**kwargs, **retrieval_options}
                if decompose:
                    from .retrieval_tools import multi_search
                    hits, plan = multi_search(question, search, decompose_mode=decompose_mode,
                                              recover_missing=recover_missing, **search_options)
                    if len(retrieval_plans) < 8:
                        retrieval_plans.append(plan)
                    return hits
                return search(question, **search_options)

            def list_docs():
                current = self.service.snapshot(actor, kb_id)
                return [doc['name'] for doc_id, doc in current['metadata'].items()
                        if doc_id in eligible]

            if kind == 'standard':
                if emit and (self.native_answerer or self.stream_model_factory):
                    from async_pipeline import pipeline
                    result = await pipeline(question, history=history, retriever=retrieve, mode=mode,
                        k=k, rerank=rerank, config=quality_config, judge=self.judge, emit=emit,
                        model_factory=self.stream_model_factory, allow_general_fallback=allow_general_fallback)
                else:
                    from async_pipeline import blocking
                    result = await blocking(run_pipeline, question, history=history,
                        retriever=retrieve, answerer=self.answerer, mode=mode, k=k, rerank=rerank,
                        config=quality_config, judge=self.judge, allow_general_fallback=allow_general_fallback,
                        general_answerer=self.general_answerer,
                        rewrite_model=self.rewrite_factory() if history else None)
            else:
                from contextlib import AsyncExitStack
                from langchain_core.messages import AIMessage, HumanMessage
                async with AsyncExitStack() as stack:
                    tools = []
                    if enable_mcp:
                        from .mcp import authenticated_adapter
                        with self.db.session() as session:
                            raw = issue_token(session, active_user(session, actor), seconds=900,
                                              kind='mcp', scopes=('knowledge:read',), kb_id=kb_id,
                                              parent_hash=actor.token_hash)
                            ephemeral_hash = hashlib.sha256(raw.encode()).hexdigest()
                        adapter = await stack.enter_async_context(authenticated_adapter(
                            self.service.settings, raw, kb_id, filters=filters or None))
                        tools = await adapter.list_tools()
                    saver = await stack.enter_async_context(self.checkpointer())
                    store = PreferenceStore(self.service, actor, snapshot, filter_tag=filter_tag)
                    graph = build_workflow(model=self.model_factory(), store=store,
                        user_id=actor.user_id, retriever=retrieve, doc_lister=list_docs,
                        additional_tools=tools, allow_memory_write=memory_write_requested(question),
                        top_k=k, rerank=rerank).compile(checkpointer=saver)
                    checkpoint_key = f'service:{actor.user_id}:{thread_id}:{generation}:{checkpoint_epoch}'
                    # Preserve existing checkpoints for the unfiltered scope.
                    if filters:
                        checkpoint_key = f'{checkpoint_key}:{filter_tag}'
                    config = {'configurable': {'thread_id': checkpoint_key}, 'recursion_limit': 18}
                    saved = await graph.aget_state(config)
                    messages = saved.values.get('messages', []) if saved.values else []
                    users = [i for i, msg in enumerate(messages) if isinstance(msg, HumanMessage)]
                    if len(users) > 6:
                        from langchain_core.messages import RemoveMessage
                        from langgraph.graph.message import REMOVE_ALL_MESSAGES
                        await graph.aupdate_state(config, {'messages': [RemoveMessage(id=REMOVE_ALL_MESSAGES),
                                                                         *messages[users[-6]:]]})
                    incoming = [HumanMessage(content=question)]
                    if not messages and history:
                        incoming = [(HumanMessage(content=item.get('retrieval_query') or item['content'])
                                     if item['role'] == 'user' else AIMessage(content=item['content']))
                                    for item in history] + incoming
                    if emit:
                        async for update in graph.astream({'messages': incoming}, config=config, stream_mode='updates'):
                            await emit('stage', 'agent:' + next(iter(update), 'processing'))
                        state = (await graph.aget_state(config)).values
                    else:
                        state = await graph.ainvoke({'messages': incoming}, config=config)
                    result = {**collect_turn_result(state),
                              **{key: state.get(key) for key in ('route', 'retrieval_mode', 'route_reason',
                                                                  'retrieval_query', 'rewrite_reason')},
                              'mcp_tools': [t.name for t in tools]}
                    validate_sources(result)
                    from async_pipeline import blocking, pipeline
                    if emit and (result.get('sources') or result.get('route') == 'knowledge' or
                        any(c['tool'] in ('search_knowledge', 'mcp_search_docs') for c in result.get('tool_calls', []))):
                        guarded = await pipeline(question, history=history, retriever=retrieve,
                            mode=result.get('retrieval_mode') or 'hybrid', k=k, rerank=rerank,
                            config=quality_config, judge=self.judge, emit=emit,
                            initial_hits=result.get('sources', []), initial_answer=result['answer'],
                            model_factory=self.stream_model_factory, allow_general_fallback=allow_general_fallback)
                        result.update({key: value for key, value in guarded.items()
                                       if key not in ('tool_calls', 'retrieval_query', 'rewrite_reason')})
                        if guarded['quality']['status'] in ('refused', 'rejected', 'unavailable', 'general_unverified'):
                            result['tool_calls'] = [{'tool': c['tool'], 'output': '本轮未通过证据校验'} for c in result.get('tool_calls', [])]
                    else:
                        result = await blocking(guard_agent_result, result, result.get('retrieval_query') or question,
                            history=history, retriever=retrieve, answerer=self.answerer,
                            k=k, rerank=rerank, config=quality_config, judge=self.judge,
                            allow_general_fallback=allow_general_fallback, general_answerer=self.general_answerer)
                    if result['answer'] != collect_turn_result(state)['answer']:
                        await graph.aupdate_state(config, {'messages': [AIMessage(
                            content=result['answer'], id=state['messages'][-1].id)]})
            result.setdefault('answer_origin', 'tool' if kind == 'agent' else 'none')
            result['applied_policy'] = options['applied_policy']
            result['applied_filters_tag'] = filter_tag
            if retrieval_plans:
                result['retrieval_plan'] = retrieval_plans
            if self.service.snapshot_fingerprint(actor, kb_id) != snapshot['fingerprint']:
                raise ServiceError(409, '权限或文档版本发生变化，本轮结果已丢弃，请重试')
            validate_sources(result)
            with self.db.session() as session:
                active_user(session, actor)
                thread = session.get(ChatThread, thread_id)
                if thread.lease_owner != lease or thread.lease_until < time.time():
                    raise ServiceError(409, '会话执行已超时，请重试')
                from observability import METRICS, active_trace
                result['trace'] = active_trace().export() if active_trace() else {}
                # For managed runs, committing history and success is one transaction.
                from .models import ChatRun
                if emit and getattr(emit, 'run_id', None):
                    run = session.scalar(select(ChatRun).where(ChatRun.id == emit.run_id).with_for_update())
                    if not run or run.cancel_requested or run.state != 'running':
                        raise asyncio.CancelledError()
                    run.state, run.updated_at = 'succeeded', time.time()
                    run.payload = {**run.payload, 'result': result, 'text': result['answer'], 'stage': 'completed'}
                session.add(ChatTurn(thread_id=thread_id, generation=generation, question=question, result=result))
                audit(session, actor, 'chat.answer', thread_id, sources=len(result.get('sources', [])),
                      trace_id=result.get('trace', {}).get('trace_id'),
                      quality_status=result.get('quality', {}).get('status'),
                      answer_origin=result['answer_origin'], fallback_reason=result.get('fallback_reason'))
            if emit and getattr(emit, 'run_id', None):
                METRICS.inc('rag_chat_runs_total', labels={'state': 'succeeded'})
            return result
        except BaseException:
            # An interrupted tool sequence must never be reused by the next request.
            with self.db.session() as session:
                thread = session.get(ChatThread, thread_id)
                if thread and thread.lease_owner == lease:
                    thread.checkpoint_epoch += 1
            raise
        finally:
            if ephemeral_hash:
                with self.db.session() as session:
                    session.execute(delete(LoginSession).where(LoginSession.token_hash == ephemeral_hash))
            self.service.release_thread(thread_id, lease)
