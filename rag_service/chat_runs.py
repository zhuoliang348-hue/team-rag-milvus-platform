"""Authenticated, idempotent chat runs with cross-process cancellation."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
from dataclasses import asdict

from sqlalchemy import event, func, select, text, update
from sqlalchemy.exc import IntegrityError

from observability import METRICS

from .models import ChatRequest, ChatRun, ChatThread, User, new_id
from .security import Actor
from .security import ServiceError, active_user, audit, kb_role
from .workspace_ops import DailyTokenBudgetExceeded, enforce_daily_token_budget

TERMINAL = {'succeeded', 'cancelled', 'failed', 'interrupted'}
_DISPATCH_LOCK = 0x52414701
_QUEUE_LIMIT_LOCK = 0x52414702


def _track_terminal(session, state):
    event.listen(session, 'after_commit',
                 lambda _: METRICS.inc('rag_chat_runs_total', labels={'state': state}), once=True)


class ChatRuns:
    def __init__(self, service, chat, slots):
        self.service, self.db, self.chat, self.slots = service, service.db, chat, slots
        self.owner, self.tasks = new_id(), {}
        self._cancel_events = {}
        self._cancel_lock = threading.Lock()
        self.execution = os.getenv('SERVICE_CHAT_EXECUTION', 'inline')

    def _thread(self, session, actor, thread_id):
        active_user(session, actor)
        row = session.get(ChatThread, thread_id)
        if not row or row.user_id != actor.user_id:
            raise ServiceError(404, '会话不存在')
        kb_role(session, actor, row.kb_id)
        return row

    def _run(self, session, actor, run_id):
        row = session.get(ChatRun, run_id, with_for_update=True)
        if not row or row.user_id != actor.user_id:
            raise ServiceError(404, '回答任务不存在')
        self._thread(session, actor, row.thread_id)
        return row

    async def start(self, actor, thread_id, body, key):
        actor.require('knowledge:ask')
        if not key or len(key) > 120:
            raise ServiceError(422, '请为每次提问提供唯一的 Idempotency-Key')
        request_key = hashlib.sha256((actor.user_id + ':' + key).encode()).hexdigest()
        request_hash = hashlib.sha256(json.dumps([thread_id, body], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        with self.db.session() as session:
            thread = self._thread(session, actor, thread_id)
            kb_id = thread.kb_id
        fingerprint = self.service.snapshot_fingerprint(actor, kb_id)

        with self.db.session() as session:
            dialect = session.get_bind().dialect.name
            if dialect == 'sqlite':
                session.execute(text('BEGIN IMMEDIATE'))
            # Serializes per-user admission in PostgreSQL; DB uniqueness handles retries.
            session.scalar(select(User.id).where(User.id == actor.user_id).with_for_update())
            by_key = select(ChatRun).where(ChatRun.request_key == request_key)
            existing = session.scalar(by_key)
            if existing:
                if existing.request_hash != request_hash or existing.fingerprint != fingerprint:
                    raise ServiceError(409, '提问标识已用于其他内容或资料版本，请使用新的标识')
                return {'id': existing.id, 'state': existing.state, 'replayed': True}
            try:
                enforce_daily_token_budget(self.service, actor, kb_id, session=session)
            except DailyTokenBudgetExceeded:
                # The only pending change is the rejection audit. Keep it when admission fails.
                session.commit()
                raise
            count = session.scalar(select(func.count()).select_from(ChatRun).where(
                ChatRun.user_id == actor.user_id, ChatRun.state.in_(['queued', 'running']),
                ChatRun.updated_at >= time.time() - 180))
            if count >= 2:
                raise ServiceError(429, '已有两个回答任务，请完成或停止后再提问')
            if self.execution == 'worker':
                if dialect == 'postgresql':
                    # Enqueue capacity has its own lock. Dispatch never takes it.
                    session.execute(select(func.pg_advisory_xact_lock(_QUEUE_LIMIT_LOCK)))
                if session.scalar(select(func.count()).select_from(ChatRun).where(
                        ChatRun.state == 'queued')) >= int(os.getenv('SERVICE_CHAT_QUEUE_LIMIT', '100')):
                    raise ServiceError(429, '回答队列已满，请稍后重试')
            row = ChatRun(id=new_id(), user_id=actor.user_id, thread_id=thread_id,
                request_key=request_key, request_hash=request_hash, fingerprint=fingerprint,
                owner=self.owner, state='queued', payload={'stage': 'queued', 'text': '', 'question': body['question']})
            session.add(row)
            try:
                session.flush()
            except IntegrityError:
                session.rollback()
                existing = session.scalar(by_key)
                if not existing or existing.request_hash != request_hash or existing.fingerprint != fingerprint:
                    raise ServiceError(409, '提问标识冲突，请刷新后重试')
                return {'id': existing.id, 'state': existing.state, 'replayed': True}
            run_id = row.id
            if self.execution == 'worker':
                session.add(ChatRequest(run_id=run_id, body=body, actor=asdict(actor)))
            audit(session, actor, 'chat.start', run_id)
        if self.execution != 'worker':
            self._schedule(actor, run_id, thread_id, kb_id, body)
        return {'id': run_id, 'state': 'queued', 'replayed': False}

    def _schedule(self, actor, run_id, thread_id, kb_id, body):
        task = asyncio.create_task(self._execute(actor, run_id, thread_id, kb_id, body))
        self.tasks[run_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(run_id, None))

    async def dispatch(self):
        """Claim persisted work under a DB-wide admission lock, across worker replicas."""
        with self.db.session() as session:
            dialect = session.get_bind().dialect.name
            if dialect == 'postgresql':
                session.execute(select(func.pg_advisory_xact_lock(_DISPATCH_LOCK)))
            elif dialect == 'sqlite':
                session.execute(text('BEGIN IMMEDIATE'))
            stale = list(session.scalars(select(ChatRun).where(ChatRun.state == 'running',
                ChatRun.updated_at < time.time()-180).with_for_update(skip_locked=True)))
            for row in stale:
                row.state = 'interrupted'
                _track_terminal(session, row.state)
                row.payload = {**row.payload, 'text': '', 'stage': 'interrupted', 'message': '后台回答进程中断，请重新提问。'}
                thread = session.get(ChatThread, row.thread_id)
                if thread and thread.lease_owner == row.id:
                    thread.lease_owner, thread.lease_until = None, 0
                    thread.checkpoint_epoch += 1
            session.flush()
            count = session.scalar(select(func.count()).select_from(ChatRun).where(ChatRun.state == 'running'))
            if count >= int(os.getenv('SERVICE_CHAT_CONCURRENCY', '4')):
                return False
            row = session.scalar(select(ChatRun).where(ChatRun.state == 'queued').order_by(ChatRun.created_at)
                                 .with_for_update(skip_locked=True).limit(1))
            if not row:
                return False
            request = session.get(ChatRequest, row.id)
            if row.cancel_requested or not request:
                row.state = 'cancelled' if row.cancel_requested else 'interrupted'
                _track_terminal(session, row.state)
                row.payload = {**row.payload, 'text': '', 'message': '该轮已停止或旧任务需要重新提交。'}
                return True
            row.owner, row.state, row.updated_at = self.owner, 'running', time.time()
            actor = Actor(**{**request.actor, 'scopes': tuple(request.actor['scopes'])})
            thread = session.get(ChatThread, row.thread_id)
            args = actor, row.id, row.thread_id, thread.kb_id, dict(request.body)
        self._schedule(*args)
        return True

    def get(self, actor, run_id):
        actor.require('knowledge:read')
        with self.db.session() as session:
            row = self._run(session, actor, run_id)
            thread = session.get(ChatThread, row.thread_id)
            if row.state not in TERMINAL and row.updated_at < time.time() - 180 and (row.state == 'running' or self.execution != 'worker'):
                row.state = 'interrupted'
                _track_terminal(session, row.state)
                started_at = {'started_at': row.payload['started_at']} if 'started_at' in row.payload else {}
                row.payload = {**started_at, 'stage': 'interrupted', 'text': ''}
                if thread.lease_owner == row.id:
                    thread.lease_owner, thread.lease_until = None, 0
                    thread.checkpoint_epoch += 1
            kb_id, expected = thread.kb_id, row.fingerprint
            output = {'id': row.id, 'thread_id': row.thread_id, 'state': row.state,
                      'cancel_requested': row.cancel_requested, 'created_at': row.created_at,
                      'updated_at': row.updated_at, **row.payload}
        # Release the run lookup connection before opening the authoritative ACL snapshot.
        if self.service.snapshot_fingerprint(actor, kb_id) != expected:
            with self.db.session() as session:
                row = session.get(ChatRun, run_id, with_for_update=True)
                if row:
                    started_at = {'started_at': row.payload['started_at']} if 'started_at' in row.payload else {}
                    row.cancel_requested = True
                    row.payload = {**started_at, 'stage': 'invalidated', 'text': ''}
            self._wake(run_id)
            raise ServiceError(409, '权限或文档发生变化，该轮结果已失效，请重新提问')
        return output

    def _wake(self, run_id):
        with self._cancel_lock:
            pending = self._cancel_events.get(run_id)
        if pending is not None:
            loop, event = pending
            loop.call_soon_threadsafe(event.set)

    def cancel(self, actor, run_id):
        actor.require('knowledge:ask')
        with self.db.session() as session:
            row = self._run(session, actor, run_id)
            if row.state not in TERMINAL:
                row.cancel_requested = True
                row.payload = {**row.payload, 'stage': 'cancelling'}
                if self.execution == 'worker' and row.state == 'queued':
                    row.state = 'cancelled'
                    _track_terminal(session, row.state)
                    row.payload = {**row.payload, 'text': '', 'stage': 'cancelled', 'message': '已取消排队，未写入对话记忆。'}
                audit(session, actor, 'chat.cancel', run_id)
            result = {'id': row.id, 'state': row.state, 'cancel_requested': row.cancel_requested}
        if result['cancel_requested']:
            self._wake(run_id)
        return result

    async def _execute(self, actor, run_id, thread_id, kb_id, body):
        task, acquired = asyncio.current_task(), False
        wake = asyncio.Event()
        with self._cancel_lock:
            self._cancel_events[run_id] = (asyncio.get_running_loop(), wake)
        text, last_write = '', 0.
        async def emit(kind, value):
            nonlocal text, last_write
            if kind == 'delta':
                text += value
                if time.monotonic() - last_write < .1:
                    return
            with self.db.session() as session:
                row = session.get(ChatRun, run_id)
                if not row or row.owner != self.owner:
                    raise asyncio.CancelledError()
                if kind == 'trace':
                    row.payload = {**row.payload, 'trace': value}
                    return
                if row.cancel_requested:
                    raise asyncio.CancelledError()
                if row.state in TERMINAL:
                    return
                row.payload = {**row.payload, **({'text': text} if kind == 'delta' else {'stage': value})}
                row.updated_at = time.time()
            last_write = time.monotonic()
        emit.run_id = run_id

        def still_authorized():
            with self.db.session() as session:
                row = session.get(ChatRun, run_id)
                if not row or row.owner != self.owner or row.cancel_requested:
                    return False
                if row.state in TERMINAL:
                    return True
                expected, updated_at = row.fingerprint, row.updated_at
            if self.service.snapshot_fingerprint(actor, kb_id) != expected:
                return False
            now = time.time()
            if updated_at < now - 15:
                with self.db.session() as session:
                    session.execute(update(ChatRun).where(ChatRun.id == run_id, ChatRun.owner == self.owner,
                        ChatRun.updated_at == updated_at, ChatRun.state.in_(['queued', 'running']),
                        ChatRun.cancel_requested.is_(False)).values(updated_at=now))
            return True

        async def poll_authorization():
            interval = .25
            while True:
                await asyncio.sleep(interval)
                if not await asyncio.to_thread(still_authorized):
                    return
                interval = min(1., interval * 2)

        async def watch():
            poller = asyncio.create_task(poll_authorization())
            notifier = asyncio.create_task(wake.wait())
            try:
                # A local cancellation also wins when an ACL read is still in flight.
                # A failed ACL check ends the poller and stops the run as well.
                await asyncio.wait((poller, notifier), return_when=asyncio.FIRST_COMPLETED)
                task.cancel()
            finally:
                poller.cancel()
                notifier.cancel()
                await asyncio.gather(poller, notifier, return_exceptions=True)
        watcher = asyncio.create_task(watch())
        try:
            await self.slots.acquire()
            acquired = True
            with self.db.session() as session:
                row = session.get(ChatRun, run_id, with_for_update=True)
                if not row or row.owner != self.owner or row.cancel_requested or row.state in TERMINAL:
                    raise asyncio.CancelledError()
                row.state, row.updated_at = 'running', time.time()
                row.payload = {**row.payload, 'started_at': row.updated_at}
                expected_fingerprint = row.fingerprint
            if await asyncio.to_thread(self.service.snapshot_fingerprint, actor, kb_id) != expected_fingerprint:
                raise ServiceError(409, '权限或资料已变化，请重新提问')
            await asyncio.wait_for(self.chat.reply(actor, thread_id, body['question'], kind=body['kind'],
                mode=body['mode'], k=body['top_k'], rerank=body['rerank'], enable_mcp=body['enable_mcp'], emit=emit,
                quality_mode=body.get('quality_mode'),
                preset=body.get('preset'), decompose=body.get('decompose', False), filters=body.get('filters'),
                allow_general_fallback=body.get('allow_general_fallback', False),
                **{key: body[key] for key in ('rerank_policy', 'min_score', 'max_per_doc',
                                             'decompose_mode', 'recover_missing') if key in body}),
                timeout=120)
        except asyncio.CancelledError:
            self._finish(run_id, 'cancelled', '回答已停止，未写入对话记忆')
        except DailyTokenBudgetExceeded as exc:
            self._finish(run_id, 'failed', exc.detail, budget_exceeded=True)
        except Exception as exc:
            from context_budget import ContextBudgetError
            self._finish(run_id, 'failed', str(exc) if isinstance(exc, ContextBudgetError) else exc.detail if isinstance(exc, ServiceError) else
                ('回答超时，请稍后重试' if isinstance(exc, TimeoutError) else '回答失败，请检查模型和检索服务'))
        finally:
            with self._cancel_lock:
                self._cancel_events.pop(run_id, None)
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            if acquired:
                self.slots.release()

    def _finish(self, run_id, state, message, *, budget_exceeded=False):
        with self.db.session() as session:
            row = session.get(ChatRun, run_id, with_for_update=True)
            if row and row.owner == self.owner and row.state not in TERMINAL:
                row.state, row.updated_at = state, time.time()
                _track_terminal(session, state)
                started_at = {'started_at': row.payload['started_at']} if 'started_at' in row.payload else {}
                row.payload = {**started_at, 'stage': state, 'text': '', 'message': message,
                               'trace': row.payload.get('trace', {}), 'question': row.payload.get('question', '')}
                if budget_exceeded:
                    row.payload['budget_exceeded'] = True

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
