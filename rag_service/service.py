from __future__ import annotations

import hashlib
import json
import os
import time

from sqlalchemy import delete, func, select, update

from .models import (Audit, ChatThread, ChatTurn, Document, DocumentGrant, DocumentVersion,
                     Job, KBMember, KnowledgeBase, Membership, Organization, User, new_id)
from .security import (Actor, ServiceError, active_user, audit, document_access, kb_role,
                       org_role, require_role, visible_document_query)
from .storage import FileStore, safe_name


def document_json(doc):
    return {'id': doc.id, 'kb_id': doc.kb_id, 'name': doc.name, 'owner_id': doc.owner_id,
            'visibility': doc.visibility, 'active_version': doc.active_version, 'revision': doc.revision}


def job_json(job):
    from sqlalchemy.orm import object_session
    from .models import JobProgress
    session = object_session(job)
    progress = session.get(JobProgress, job.id) if session else None
    return {**{key: getattr(job, key) for key in ('id', 'kind', 'document_id', 'version_id', 'state',
                                             'attempts', 'error', 'created_at', 'updated_at')},
            'progress': progress.payload if progress and progress.owner == job.lease_owner else {}}


def eligible_document_ids(snapshot, filters=None):
    from .workspace_ops import matches

    metadata = snapshot['metadata']
    filters = filters or {}
    requested = set(filters.get('document_ids') or [])
    if requested.difference(metadata):
        raise ServiceError(404, '选择的文档不存在或无访问权限')
    suitable = {doc_id for doc_id, item in metadata.items()
                if (not requested or doc_id in requested) and matches(item['metadata'], filters)}
    return suitable - {doc_id for doc_id in suitable
                       if metadata[doc_id]['metadata'].get('superseded_by') in suitable}


class Service:
    def __init__(self, database, index):
        self.db, self.index = database, index
        self.settings = database.settings
        self.files = FileStore(self.settings)
        from .retrieval_tools import SearchCache
        self.search_cache = SearchCache()

    def create_organization(self, actor, name):
        actor.require('admin')
        with self.db.session() as session:
            if not active_user(session, actor).superuser:
                raise ServiceError(403, '需要系统管理员权限')
            org = Organization(id=new_id(), name=name)
            session.add(org)
            session.flush()
            session.add(Membership(org_id=org.id, user_id=actor.user_id, role='admin'))
            audit(session, actor, 'organization.create', org.id)
            return {'id': org.id, 'name': org.name}

    def create_kb(self, actor, org_id, name):
        actor.require('documents:write')
        if actor.kind not in ('session', 'worker'):
            raise ServiceError(403, '知识库创建需要交互式登录')
        with self.db.session() as session:
            require_role(org_role(session, actor, org_id), 'editor')
            kb = KnowledgeBase(id=new_id(), org_id=org_id, owner_id=actor.user_id, name=name)
            session.add(kb)
            session.flush()
            session.add(KBMember(kb_id=kb.id, user_id=actor.user_id, role='admin'))
            audit(session, actor, 'knowledge_base.create', kb.id)
            return {'id': kb.id, 'name': kb.name, 'org_id': kb.org_id}

    def list_kbs(self, actor):
        actor.require('knowledge:read')
        with self.db.session() as session:
            user = active_user(session, actor)
            stmt = select(KnowledgeBase)
            if actor.kb_id:
                stmt = stmt.where(KnowledgeBase.id == actor.kb_id)
            if not user.superuser:
                admin_orgs = select(Membership.org_id).where(Membership.user_id == user.id, Membership.role == 'admin')
                member_orgs = select(Membership.org_id).where(Membership.user_id == user.id)
                grants = select(KBMember.kb_id).where(KBMember.user_id == user.id)
                stmt = stmt.where(KnowledgeBase.org_id.in_(admin_orgs) |
                                  (KnowledgeBase.org_id.in_(member_orgs) & KnowledgeBase.id.in_(grants)))
            return [{'id': kb.id, 'name': kb.name, 'org_id': kb.org_id,
                     'role': kb_role(session, actor, kb.id)[1]} for kb in session.scalars(stmt)]

    def snapshot(self, actor, kb_id):
        return self._snapshot(actor, kb_id, include_metadata=True)

    def snapshot_fingerprint(self, actor, kb_id):
        return self._snapshot(actor, kb_id, include_metadata=False)

    def _snapshot(self, actor, kb_id, *, include_metadata):
        from .models import DocumentMetadata, WorkspaceSetting
        actor.require('knowledge:read')
        with self.db.session() as session:
            kb, role = kb_role(session, actor, kb_id)
            columns = [Document.id, Document.revision, DocumentVersion.id.label('version_id'),
                       DocumentVersion.run_id, DocumentMetadata.document_id, DocumentMetadata.payload]
            if include_metadata:
                columns.extend([Document.kb_id, Document.name, Document.owner_id, Document.visibility,
                                Document.active_version])
            stmt = select(*columns).select_from(Document).outerjoin(DocumentVersion,
                (DocumentVersion.id == Document.active_version) & (DocumentVersion.state == 'ready')
            ).outerjoin(DocumentMetadata, DocumentMetadata.document_id == Document.id)
            stmt = visible_document_query(stmt, actor, kb_id, role)
            if include_metadata:
                stmt = stmt.order_by(Document.created_at)
            policy_revision = session.scalar(select(WorkspaceSetting.revision).where(
                WorkspaceSetting.id == 'policy:' + kb_id))
            versions, revisions, info = [], [], []
            metadata = {} if include_metadata else None
            for row in session.execute(stmt):
                revisions.append((row.id, row.revision))
                if row.document_id is not None:
                    info.append((row.id, row.payload))
                if row.version_id and row.run_id:
                    versions.append((row.id, row.version_id, row.run_id))
                    if include_metadata:
                        metadata[row.id] = {**document_json(row),
                                            'metadata': row.payload if row.document_id is not None else {}}
            fingerprint = hashlib.sha256(json.dumps(
                [actor.user_id, kb.org_id, kb.id, role, sorted(versions),
                 sorted(revisions), sorted(info), policy_revision if policy_revision is not None else 0,
                 getattr(self.index, 'collection', self.settings.collection),
                 self.index.pipeline.pipeline_id if getattr(self.index, 'pipeline', None) else 'legacy'], sort_keys=True).encode()).hexdigest()
            if not include_metadata:
                return fingerprint
            return {'org_id': kb.org_id, 'kb_id': kb.id, 'versions': versions,
                    'metadata': metadata, 'fingerprint': fingerprint}

    def search(self, actor, kb_id, question, *, mode='hybrid', k=4, rerank=False,
               recall_k=None, rerank_k=None, filters=None, rerank_policy=None, min_score=None, max_per_doc=None):
        from observability import span
        from rag_core import MIN_SCORE_ENV
        with span('search.snapshot_before') as counters:
            before = self.snapshot(actor, kb_id)
            counters['documents'] = len(before['versions'])
        filters = filters or {}
        suitable = eligible_document_ids(before, filters)
        versions = [version for version in before['versions'] if version[0] in suitable]
        if not versions:
            return []
        options = {key: value for key, value in dict(recall_k=recall_k, rerank_k=rerank_k,
                   rerank_policy=rerank_policy, min_score=min_score, max_per_doc=max_per_doc).items()
                   if value is not None}
        env_options = [os.getenv('RAG_MAX_CHUNKS_PER_DOC') if max_per_doc is None else None,
                       os.getenv('RAG_RERANK_AUTO_MARGIN') if rerank_policy == 'auto' else None]
        if min_score is None:
            env_options.extend(os.getenv(name) for key, name in MIN_SCORE_ENV.items() if key in (mode, 'rerank'))
        cache_key = json.dumps([before['fingerprint'], versions, question, mode, k, rerank, filters,
                                options, env_options], sort_keys=True)
        with span('search.cache') as counters:
            counters['cache_hit'] = 1

            def load():
                counters['cache_hit'] = 0
                with span('search.index'):
                    return self.index.search(question, org_id=before['org_id'], kb_id=kb_id,
                                             versions=versions, mode=mode, k=k, rerank=rerank, **options)

            hits = self.search_cache.get_or_load(cache_key, load)
        with span('search.snapshot_after'):
            after = self.snapshot_fingerprint(actor, kb_id)
        if before['fingerprint'] != after:
            raise ServiceError(409, '权限或文档版本发生变化，请重试')
        allowed = set(versions)
        result = []
        for hit in hits:
            key = (hit.get('doc_id'), hit.get('version_id'), hit.get('run_id'))
            if (key not in allowed or hit.get('org_id') != before['org_id'] or hit.get('kb_id') != kb_id):
                # Backend corruption or a missing vector filter must fail closed.
                raise ServiceError(503, '检索结果权限校验失败')
            item = dict(hit)
            item['source'] = before['metadata'][hit['doc_id']]['name']
            item['document_metadata'] = before['metadata'][hit['doc_id']]['metadata']
            item.pop('org_id', None)
            item.pop('run_id', None)
            result.append(item)
        return result

    def upload(self, actor, kb_id, name, content, *, visibility='private', document_id=None):
        actor.require('documents:write')
        if visibility not in ('private', 'kb'):
            raise ServiceError(422, '文档可见性不合法')
        name = safe_name(name)
        created_path = None
        try:
            with self.db.session() as session:
                kb, role = kb_role(session, actor, kb_id)
                require_role(role, 'editor')
                # Serialize quota checks and submissions in one KB across API instances.
                session.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id).with_for_update()).scalar_one()
                if document_id:
                    doc = document_access(session, actor, document_id, write=True)
                    if doc.kb_id != kb_id:
                        raise ServiceError(404, '文档不存在')
                    if name.rsplit('.', 1)[-1].lower() != doc.name.rsplit('.', 1)[-1].lower():
                        raise ServiceError(422, '更新文件必须保持原格式')
                    session.execute(select(Document).where(Document.id == doc.id).with_for_update()).scalar_one()
                    pending = session.scalar(select(Job.id).where(Job.document_id == doc.id, Job.state.in_(['pending', 'running'])))
                    if pending:
                        raise ServiceError(409, '该文档有未完成任务，请等待或处理失败任务')
                else:
                    count = session.scalar(select(func.count()).select_from(Document).where(Document.kb_id == kb_id, Document.deleted.is_(False)))
                    if count >= self.settings.max_documents_per_kb:
                        raise ServiceError(409, '知识库文档数量已达到上限')
                    doc = Document(id=new_id(), kb_id=kb.id, org_id=kb.org_id, owner_id=actor.user_id,
                                   name=name, visibility=visibility)
                    session.add(doc)
                    session.flush()
                version_id = new_id()
                key, digest = self.files.write(doc.org_id, kb.id, doc.id, version_id, name, content)
                created_path = self.files.path(key)
                version = DocumentVersion(id=version_id, document_id=doc.id, file_key=key, digest=digest)
                session.add(version)
                session.flush()
                job = Job(id=new_id(), kind='ingest', document_id=doc.id, version_id=version.id, requested_by=actor.user_id)
                session.add(job)
                session.flush()
                audit(session, actor, 'document.update' if document_id else 'document.create', doc.id, job_id=job.id)
                return {'document': document_json(doc), 'job': job_json(job)}
        except BaseException:
            if created_path:
                created_path.unlink(missing_ok=True)
            raise

    def delete_document(self, actor, document_id):
        actor.require('documents:write')
        with self.db.session() as session:
            doc = document_access(session, actor, document_id, write=True)
            session.execute(select(Document).where(Document.id == doc.id).with_for_update()).scalar_one()
            doc.deleted, doc.active_version = True, None
            # Revocation is committed immediately; cleanup can safely happen later.
            job = Job(id=new_id(), kind='delete', document_id=doc.id, requested_by=actor.user_id)
            session.add(job)
            session.flush()
            audit(session, actor, 'document.delete', doc.id, job_id=job.id)
            return job_json(job)

    def set_visibility(self, actor, document_id, visibility, readers, *, expected_revision):
        actor.require('documents:write')
        if visibility not in ('private', 'kb'):
            raise ServiceError(422, '文档可见性不合法')
        with self.db.session() as session:
            doc = document_access(session, actor, document_id, write=True)
            if doc.revision != expected_revision:
                raise ServiceError(409, '文档权限已被其他请求修改，请刷新后重试')
            kb, role = kb_role(session, actor, doc.kb_id)
            if doc.owner_id != actor.user_id and role != 'admin':
                raise ServiceError(403, '只有文档所有者或管理员可调整共享')
            for user_id in readers:
                member = session.get(Membership, (kb.org_id, user_id))
                kb_member = session.get(KBMember, (kb.id, user_id))
                if not member or (member.role != 'admin' and not kb_member):
                    raise ServiceError(422, '被授权用户须先加入本知识库')
            doc.visibility = visibility
            # Bump even when the visibility string stays private but grants change.
            doc.revision += 1
            session.execute(delete(DocumentGrant).where(DocumentGrant.document_id == doc.id))
            for user_id in set(readers):
                session.add(DocumentGrant(document_id=doc.id, user_id=user_id))
            audit(session, actor, 'document.permissions', doc.id, visibility=visibility, readers=len(set(readers)))
            return document_json(doc)

    def retry_job(self, actor, job_id):
        actor.require('documents:write')
        with self.db.session() as session:
            job = session.get(Job, job_id)
            if not job:
                raise ServiceError(404, '任务不存在')
            doc = document_access(session, actor, job.document_id, write=True, include_deleted=job.kind == 'delete')
            if job.state != 'failed':
                raise ServiceError(409, '只能重试失败任务')
            if job.kind == 'ingest':
                if doc.deleted:
                    raise ServiceError(409, '文档已删除')
                active = session.get(DocumentVersion, doc.active_version) if doc.active_version else None
                version = session.get(DocumentVersion, job.version_id)
                if active and active.created_at > version.created_at:
                    raise ServiceError(409, '已有更新版本，请重新上传而非重试旧任务')
                pending = session.scalar(select(Job.id).where(Job.document_id == doc.id, Job.state.in_(['pending', 'running'])))
                if pending:
                    raise ServiceError(409, '该文档有未完成任务')
            job.state, job.error, job.requested_by = 'pending', None, actor.user_id
            job.updated_at = time.time()
            audit(session, actor, 'job.retry', job.id)
            return job_json(job)

    def download(self, actor, document_id, *, expected_version=None):
        actor.require('knowledge:read')
        with self.db.session() as session:
            doc = document_access(session, actor, document_id)
            version = session.get(DocumentVersion, doc.active_version) if doc.active_version else None
            if expected_version and (not version or version.id != expected_version):
                raise ServiceError(409, '文档版本发生变化，请重新生成下载链接')
            if not version or version.state != 'ready':
                raise ServiceError(409, '文档尚未准备好')
            audit(session, actor, 'document.download', doc.id)
            path = self.files.path(version.file_key)
            if not path.is_file():
                raise ServiceError(404, '原文件尚未迁移或不存在')
            return path, doc.name

    def acquire_thread(self, actor, thread_id, *, lease=None):
        actor.require('knowledge:read')
        now, lease = time.time(), lease or new_id()
        with self.db.session() as session:
            thread = session.get(ChatThread, thread_id)
            if not thread or thread.user_id != actor.user_id:
                raise ServiceError(404, '会话不存在')
            kb_role(session, actor, thread.kb_id)
            updated = session.execute(update(ChatThread).where(ChatThread.id == thread.id, ChatThread.lease_until < now)
                                      .values(lease_owner=lease, lease_until=now + self.settings.chat_lease_seconds))
            if not updated.rowcount:
                raise ServiceError(409, '本会话正在回答，请等待完成')
            return thread.kb_id, lease

    def release_thread(self, thread_id, lease):
        with self.db.session() as session:
            session.execute(update(ChatThread).where(ChatThread.id == thread_id, ChatThread.lease_owner == lease)
                            .values(lease_owner=None, lease_until=0))

    def history(self, actor, thread_id):
        with self.db.session() as session:
            thread = session.get(ChatThread, thread_id)
            if not thread or thread.user_id != actor.user_id:
                raise ServiceError(404, '会话不存在')
            kb_id = thread.kb_id
        snapshot = self.snapshot(actor, kb_id)
        with self.db.session() as session:
            thread = session.get(ChatThread, thread_id)
            if thread.fingerprint != snapshot['fingerprint']:
                return []
            turns = session.scalars(select(ChatTurn).where(ChatTurn.thread_id == thread.id,
                                                           ChatTurn.generation == thread.generation).order_by(ChatTurn.created_at))
            return [{'id': turn.id, 'question': turn.question, **turn.result} for turn in turns]
