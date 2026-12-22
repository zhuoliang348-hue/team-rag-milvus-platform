"""Build a new profile without changing authoritative versions or old vectors."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

from sqlalchemy import select

from .models import Document, DocumentVersion, Job, User
from .security import ServiceError
from .storage import FileStore
from .vectors import MilvusIndex


def inventory(database):
    with database.session() as session:
        if session.scalar(select(Job.id).where(Job.state.in_(['pending', 'running'])).limit(1)):
            raise ServiceError(409, '请先停止上传并完成或中止待处理任务，再重建索引')
        result = []
        for doc in session.scalars(select(Document).where(Document.deleted.is_(False), Document.active_version.is_not(None))):
            version = session.get(DocumentVersion, doc.active_version)
            if not version or version.state != 'ready' or not version.run_id:
                raise ServiceError(409, '存在未就绪版本，停止重建')
            result.append({'doc': {key: getattr(doc, key) for key in ('id', 'org_id', 'kb_id', 'name', 'revision')},
                           'version': {key: getattr(version, key) for key in ('id', 'digest', 'run_id', 'file_key')}})
        return sorted(result, key=lambda item: item['doc']['id'])


def prepare_index(database, target_settings, *, admin='admin', apply=False, manifest_path=None, index=None):
    if target_settings.collection == database.settings.collection:
        raise ServiceError(409, '必须使用不同的新集合，禁止覆盖原索引')
    target_settings.validate()
    with database.session() as session:
        if not session.scalar(select(User.id).where(User.username == admin, User.active.is_(True), User.superuser.is_(True))):
            raise ServiceError(403, '需要有效的系统管理员')
    entries = inventory(database)
    fingerprint = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    report = {'preview': not apply, 'source_collection': database.settings.collection,
              'target_collection': target_settings.collection, 'index_profile': target_settings.index_profile,
              'inventory_sha256': fingerprint, 'documents': len(entries), 'status': 'preview',
              'started_at': time.time(), 'chunks': {}, 'metadata_changed': False}
    if not apply:
        return report
    if not entries:
        raise ServiceError(409, '没有已就绪文档，无需迁移；新部署可直接选择新集合后上传文档')
    index = index or MilvusIndex(target_settings)
    report['pipeline_manifest'] = index.pipeline.manifest() if getattr(index, 'pipeline', None) else None
    manifest_path = Path(manifest_path or database.settings.storage.parent / f'{target_settings.collection}-upgrade.json')
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        raise ServiceError(409, '清单已存在，请使用新的目标集合与清单，避免误读旧验收结果')
    client = index.client_factory()
    try:
        if client.has_collection(index.collection):
            raise ServiceError(409, '目标集合已经存在，升级只允许写入全新集合')
    finally:
        client.close()
    report['status'] = 'building'
    def save():
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    save()
    try:
        files = FileStore(database.settings)
        for item in entries:
            path = files.path(item['version']['file_key'])
            # Reuse the same authorized version/run tuple in a separate collection.
            count = index.index(item['doc'], item['version'], path, item['version']['run_id'])
            report['chunks'][item['doc']['id']] = count
            save()
        if inventory(database) != entries:
            raise ServiceError(409, '文档或权限发生变化，禁止切换目标集合，请在维护窗口重新构建')
        report.update(status='verified', finished_at=time.time(),
            pipeline_id=index.pipeline.pipeline_id if index.pipeline else 'legacy',
            pipeline=index.pipeline.manifest() if index.pipeline else 'legacy',
            activation={'SERVICE_COLLECTION': target_settings.collection, 'SERVICE_INDEX_PROFILE': target_settings.index_profile})
        model = getattr(index, 'model', None)
        if model is None and isinstance(index, MilvusIndex):
            from rag_core import embedding_model
            model = embedding_model()
        if hasattr(model, 'manifest'):
            report['embedding'] = model.manifest()
        if index.pipeline:
            report['activation'].update(RAG_PARSER_BACKEND=index.pipeline.backend, RAG_OCR=index.pipeline.ocr,
                RAG_CHILD_TOKENS=str(index.pipeline.child_tokens), RAG_PARENT_TOKENS=str(index.pipeline.parent_tokens))
    except BaseException:
        report.update(status='failed', finished_at=time.time())
        save()
        raise
    save()
    return report
