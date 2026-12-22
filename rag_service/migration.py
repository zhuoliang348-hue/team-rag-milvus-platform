"""Explicit, restartable legacy copy; never mutate the old collection or chat files."""
import hashlib
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

from sqlalchemy import select

import rag_core as core
from .models import Document, DocumentVersion, LegacyArchive, LegacyImport, User, new_id
from .security import Actor, ServiceError, active_user, audit, kb_role, require_role
from .storage import FileStore, safe_name
from .vectors import MilvusIndex


def legacy_rows(client):
    iterator = client.query_iterator(collection_name=core.COLLECTION, filter='', batch_size=500,
        output_fields=['id', 'text', 'source', 'page', 'chunk_index', 'doc_hash', 'dense'], consistency_level='Strong')
    try:
        while batch := iterator.next():
            yield from batch
    finally:
        iterator.close()


def import_legacy(database, *, owner, kb_id, apply=False, import_chat=False, source_rows=None, index=None):
    legacy_root = Path(os.getenv('LEGACY_ROOT', str(core.ROOT))).resolve()
    with database.session() as session:
        user = session.scalar(select(User).where(User.username == owner))
        if not user or not user.active or not user.superuser:
            raise ServiceError(403, '迁移归属账号须为有效的系统管理员')
        actor = Actor(user.id)
        kb, role = kb_role(session, actor, kb_id)
        require_role(role, 'admin')
        org_id = kb.org_id
    if source_rows is None:
        client = core.milvus()
        try:
            rows = list(legacy_rows(client)) if client.has_collection(core.COLLECTION) else []
        finally:
            client.close()
    else:
        rows = source_rows
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['source'], row['doc_hash'])].append(row)
    report = {'preview': not apply, 'source_collection': core.COLLECTION,
              'target_collection': database.settings.collection, 'documents': len(grouped),
              'chunks': len(rows), 'imported': 0, 'skipped': 0, 'archives': 0,
              'visibility': 'private', 'owner': owner}
    if not apply:
        return report
    files = FileStore(database.settings)
    index = index or MilvusIndex(database.settings)
    counts = defaultdict(int)
    for source, digest in grouped:
        counts[source] += 1
    for (source, old_hash), chunks in sorted(grouped.items()):
        key = hashlib.sha256(json.dumps([core.COLLECTION, kb_id, actor.user_id, source, old_hash]).encode()).hexdigest()
        with database.session() as session:
            existing = session.get(LegacyImport, key)
            if existing and existing.complete:
                report['skipped'] += 1
                continue
            if not existing:
                name = safe_name(Path(source).name)
                try:
                    _, original = core.validate_source(source, legacy_root / 'data')
                    content = original.read_bytes()
                    if hashlib.sha256(content).hexdigest() != old_hash:
                        raise ValueError('Original no longer matches')
                except (ValueError, OSError):
                    name = Path(name).stem + '_extracted.md'
                    content = '\n\n'.join(r['text'] for r in sorted(chunks, key=lambda r: (r.get('page', 0), r.get('chunk_index', 0)))).encode('utf-8')
                if counts[source] > 1:
                    name = Path(name).stem + '_legacy_' + old_hash[:8] + Path(name).suffix
                document_id, version_id, run_id = new_id(), new_id(), new_id()
                file_key, digest = files.write(org_id, kb_id, document_id, version_id, name, content)
                doc = Document(id=document_id, kb_id=kb_id, org_id=org_id, owner_id=actor.user_id, name=name, visibility='private')
                session.add(doc)
                session.flush()
                version = DocumentVersion(id=version_id, document_id=doc.id, file_key=file_key, digest=digest)
                session.add(version)
                session.flush()
                existing = LegacyImport(key=key, document_id=doc.id, version_id=version.id, source=source, run_id=run_id)
                session.add(existing)
                session.flush()
            doc = session.get(Document, existing.document_id)
            version = session.get(DocumentVersion, existing.version_id)
            data = {field: getattr(doc, field) for field in ('id', 'org_id', 'kb_id', 'name')}
            version_data, run_id = {'id': version.id, 'digest': version.digest}, existing.run_id
        count = index.copy_legacy(data, version_data, chunks, run_id)
        with database.session() as session:
            active_user(session, actor)
            kb_role(session, actor, kb_id)
            record = session.get(LegacyImport, key)
            doc, version = session.get(Document, record.document_id), session.get(DocumentVersion, record.version_id)
            version.run_id, version.chunk_count, version.state = run_id, count, 'ready'
            doc.active_version, record.complete = version.id, True
            audit(session, actor, 'migration.document', doc.id, source_collection=core.COLLECTION)
        report['imported'] += 1
    if import_chat:
        for name in ('agent_checkpoints.sqlite3', 'agent_long_memory.sqlite3'):
            source = legacy_root / name
            if not source.is_file():
                continue
            archive_id = new_id()
            key = f'archives/{actor.user_id}/{archive_id}/{name}'
            target = files.path(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(f'file:{source.as_posix()}?mode=ro', uri=True) as src, sqlite3.connect(target) as dest:
                src.backup(dest)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            with database.session() as session:
                duplicate = session.scalar(select(LegacyArchive.id).where(LegacyArchive.owner_id == actor.user_id,
                    LegacyArchive.name == name, LegacyArchive.digest == digest))
                if duplicate:
                    target.unlink()
                    continue
                session.add(LegacyArchive(id=archive_id, owner_id=actor.user_id, name=name, file_key=key, digest=digest))
                audit(session, actor, 'migration.chat_archive', archive_id)
                report['archives'] += 1
    return report
