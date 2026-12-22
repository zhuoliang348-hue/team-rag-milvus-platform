"""Owned benchmark resources. Never selects the production database or collection."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import tempfile

import rag_core as core
from rag_service.config import Settings
from rag_service.database import Database
from rag_service.models import (User, Organization, KnowledgeBase, Membership, KBMember,
                                Document, DocumentVersion, DocumentGrant, new_id)
from rag_service.security import Actor
from rag_service.service import Service
from rag_service.vectors import MilvusIndex


@contextmanager
def workspace(kind, model, *, postgres=False):
    if kind not in ('eval', 'acl'):
        raise ValueError('Unknown fixture kind')
    root = core.ROOT / '.service/benchmarks'
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=kind + '-', dir=root) as folder:
        settings = Settings('sqlite:///' + (Path(folder) / 'metadata.db').as_posix(), Path(folder) / 'files',
                            collection='rag_audit_' + kind + '_' + new_id())
        schema = connection = None
        if postgres:
            from scripts.verify_service import INFO, owned
            from sqlalchemy.engine import make_url
            import psycopg
            from psycopg import sql
            info = json.loads(INFO.read_text(encoding='utf-8'))
            owned(info)  # Requires the existing verifier's label and unique container name.
            base = make_url(info['database_url'])
            if base.host not in ('localhost', '127.0.0.1') or base.database != 'rag_service_test':
                raise ValueError('Expected isolated local verification database')
            connection = base.set(drivername='postgresql').render_as_string(hide_password=False)
            schema = 'audit_' + new_id()
            with psycopg.connect(connection, autocommit=True) as client:
                client.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(schema)))
            settings = replace(settings, database_url=base.set(query={'options': '-csearch_path=' + schema}).render_as_string(hide_password=False))
        database = Database(settings)
        client = None
        created = False
        try:
            database.initialize()
            index = MilvusIndex(settings, model=model)
            client = index.client_factory()
            if client.has_collection(settings.collection):
                raise RuntimeError('Unique benchmark collection already exists; refusing to overwrite')
            created = True  # Absence verified; also clean a partially completed create RPC.
            core.create_hybrid_collection(client, model.get_sentence_embedding_dimension(),
                                          collection_name=settings.collection, secure=True, embedding=model)
            service = Service(database, index)
            owner, reader, outsider = new_id(), new_id(), new_id()
            org, kb, other_org, other_kb = new_id(), new_id(), new_id(), new_id()
            with database.session() as s:
                s.add_all([User(id=i, username=n, password_hash='benchmark-no-login', superuser=i == owner)
                           for i, n in [(owner, 'fixture_owner'), (reader, 'fixture_reader'), (outsider, 'fixture_outsider')]])
                s.add_all([Organization(id=org, name='Synthetic benchmark'), Organization(id=other_org, name='Other synthetic org')])
                s.flush()
                s.add_all([KnowledgeBase(id=kb, org_id=org, owner_id=owner, name='Synthetic KB'),
                           KnowledgeBase(id=other_kb, org_id=other_org, owner_id=outsider, name='Other synthetic KB')])
                s.add(Membership(user_id=reader, org_id=org, role='reader'))
                s.add(Membership(user_id=outsider, org_id=other_org, role='reader'))
                s.flush()
                s.add_all([KBMember(user_id=reader, kb_id=kb, role='reader'),
                           KBMember(user_id=outsider, kb_id=other_kb, role='reader')])
            yield {'service': service, 'db': database, 'index': index, 'client': client,
                   'owner': Actor(owner), 'reader': Actor(reader), 'outsider': Actor(outsider),
                   'org': org, 'kb': kb, 'collection': settings.collection, 'database': database.engine.dialect.name}
        finally:
            try:
                if client is not None:
                    # The only removable collection is the exact UUID created above.
                    if created and client.has_collection(settings.collection):
                        client.drop_collection(settings.collection)
                    client.close()
            finally:
                database.close()
                if schema:
                    with psycopg.connect(connection, autocommit=True) as client:
                        client.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))


def document(w, name, digest, chunks):
    doc, version, run = new_id(), new_id(), new_id()
    with w['db'].session() as s:
        s.add(Document(id=doc, org_id=w['org'], kb_id=w['kb'], owner_id=w['owner'].user_id, name=name, visibility='private'))
        s.flush()
        s.add(DocumentVersion(id=version, document_id=doc, file_key='synthetic-unused', digest=digest,
                              state='ready', run_id=run, chunk_count=chunks))
        s.flush()
        s.get(Document, doc).active_version = version
    return {'org_id': w['org'], 'kb_id': w['kb'], 'doc_id': doc, 'version_id': version, 'run_id': run,
            'source': name, 'doc_hash': digest, 'indexed_at': 0}


def grant(w, documents):
    from sqlalchemy import delete
    with w['db'].session() as s:
        s.execute(delete(DocumentGrant).where(DocumentGrant.user_id == w['reader'].user_id))
        s.add_all([DocumentGrant(document_id=d['doc_id'], user_id=w['reader'].user_id) for d in documents])
