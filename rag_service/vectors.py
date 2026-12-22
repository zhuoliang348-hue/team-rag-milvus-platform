"""Reuse the existing hybrid engine with mandatory, server-built ACL filters."""
import json
import logging
import threading
import time
from collections import Counter
from contextlib import contextmanager

import rag_core as core

from .security import ServiceError

logger = logging.getLogger(__name__)


def scope_filter(org_id, kb_id, versions):
    # UUIDs and version/run pairs come from the authenticated metadata database.
    if not versions:
        raise ValueError('An empty ACL must never become an unfiltered search')
    terms = [f'(doc_id == {json.dumps(doc)} and version_id == {json.dumps(version)} and run_id == {json.dumps(run)})'
             for doc, version, run in versions]
    return f'org_id == {json.dumps(org_id)} and kb_id == {json.dumps(kb_id)} and (' + ' or '.join(terms) + ')'


class MilvusIndex:
    def __init__(self, settings, *, model=None, client_factory=None):
        self.collection = settings.collection
        self.model = model
        self.client_factory = client_factory or (lambda: core.milvus(timeout=10))
        self._search_factory = client_factory or (lambda: core.milvus(timeout=10, dedicated=True))
        from structured_ingestion import PipelineConfig
        self.pipeline = PipelineConfig.from_env() if settings.index_profile == 'structured_v2' else None
        self._client = None
        self._search_lock = threading.RLock()
        self._borrowers = Counter()
        self._verified_key = None

    @staticmethod
    def _close_client(db):
        try:
            db.close()
        except Exception:
            logger.warning('Failed to close Milvus search client')

    def _invalidate(self, db):
        if self._client is db:
            self._client = None
            self._verified_key = None
            if db is not None and not self._borrowers[id(db)]:
                self._close_client(db)

    def close(self):
        with self._search_lock:
            self._invalidate(self._client)

    @contextmanager
    def _search_client(self):
        with self._search_lock:
            if self._client is None:
                self._client = self._search_factory()
            db = self._client
            self._borrowers[id(db)] += 1
        try:
            yield db
        except Exception:
            with self._search_lock:
                self._invalidate(db)
            raise
        finally:
            with self._search_lock:
                self._borrowers[id(db)] -= 1
                if not self._borrowers[id(db)]:
                    del self._borrowers[id(db)]
                    if db is not self._client:
                        self._close_client(db)

    def _verify_search(self, db, collection, pipeline, model, *, live=False):
        from embedding_api import check_collection

        key = (collection, pipeline.pipeline_id if pipeline else 'legacy', getattr(model, 'fingerprint', None))
        dimension = getattr(model, 'embedding_dimension', None)
        with self._search_lock:
            if db is not self._client:
                raise RuntimeError('Milvus search connection was invalidated')
            cached = self._verified_key
            if (not live and cached is not None and cached[:3] == key
                    and (dimension is None or dimension == cached[3])):
                return cached[3]
            self._verified_key = None
            if not db.has_collection(collection):
                return None
            description = db.describe_collection(collection_name=collection)
            self.check_profile(description, pipeline=pipeline)
            check_collection(description, model)
            core.require_hybrid_schema(db, collection, description=description)
            fields = {f.get('name', f.get('field_name')): f for f in description['fields']}
            if not {'org_id', 'kb_id', 'doc_id', 'version_id', 'run_id'}.issubset(fields):
                raise ValueError('Service collection is not an authorized service schema')
            schema_dim = int(fields['dense']['params']['dim'])
            if dimension is not None and dimension != schema_dim:
                raise ValueError('Service embedding dimension mismatch')
            db.load_collection(collection)
            self._verified_key = (*key, schema_dim)
            return schema_dim

    def health(self):
        with self._search_client() as db:
            return self._verify_search(db, self.collection, self.pipeline,
                                       self.model or core.embedding_model(), live=True) is not None

    def _rows(self, db, expression, fields):
        iterator = db.query_iterator(collection_name=self.collection, filter=expression,
                                     output_fields=fields, batch_size=500, consistency_level='Strong')
        try:
            while batch := iterator.next():
                yield from batch
        finally:
            iterator.close()

    def ensure(self, db, dimension):
        if not db.has_collection(self.collection):
            try:
                core.create_hybrid_collection(db, dimension, collection_name=self.collection, secure=True, pipeline=self.pipeline,
                                              embedding=self.model or core.embedding_model())
            except Exception:
                if not db.has_collection(self.collection):
                    raise
        description = db.describe_collection(collection_name=self.collection)
        fields = {f.get('name', f.get('field_name')): f for f in description['fields']}
        self.check_profile(description, pipeline=self.pipeline)
        from embedding_api import check_collection
        check_collection(description, self.model or core.embedding_model())
        if not {'org_id', 'kb_id', 'doc_id', 'version_id', 'run_id', 'dense', 'sparse'}.issubset(fields):
            raise ValueError('Service collection is not an authorized service schema')
        if int(fields['dense']['params']['dim']) != dimension:
            raise ValueError('Service embedding dimension mismatch')
        db.load_collection(self.collection)

    def check_profile(self, description, *, pipeline):
        fields = {f.get('name', f.get('field_name')) for f in description['fields']}
        if pipeline:
            if not {'body_text', 'parent_text', 'parent_id', 'pipeline_id', 'provenance', 'section_path', 'block_kind'}.issubset(fields):
                raise ValueError('结构化索引必须使用独立新集合，禁止覆盖旧集合')
            metadata = json.loads(description.get('description') or '{}')
            if metadata.get('pipeline_id') != pipeline.pipeline_id:
                raise ValueError('解析/分块/模型配置与集合不同，请使用匹配配置或新集合')
        elif 'pipeline_id' in fields:
            raise ValueError('结构化集合需要 SERVICE_INDEX_PROFILE=structured_v2')

    def index(self, doc, version, path, run_id, *, checkpoint=lambda: None):
        from .ingestion import cached_chunks, progress
        digest, chunks, report, cache = cached_chunks(doc, version, path, self.pipeline)
        if digest != version['digest'] or not chunks:
            raise ValueError('文件校验失败或没有可提取文本')
        model = self.model or core.embedding_model()
        # A separate signature covers model type and dimension as well as text/order.
        import hashlib
        import importlib.metadata
        try:
            transformer = model[0].auto_model.config
            revision = [getattr(transformer, '_commit_hash', None), getattr(transformer, '_name_or_path', None)]
        except (TypeError, AttributeError, KeyError, IndexError):
            revision = []
        embedding_key = 'vectors-' + hashlib.sha256(json.dumps([type(model).__module__,
            type(model).__name__, model.get_sentence_embedding_dimension(), revision,
            getattr(model, 'fingerprint', None),
            importlib.metadata.version('sentence-transformers'), [c['text'] for c in chunks]],
            ensure_ascii=False).encode()).hexdigest()
        cache_embeddings = len(chunks) * model.get_sentence_embedding_dimension() <= 1_000_000
        embeddings = cache.read(embedding_key) if cache_embeddings else None
        if embeddings is not None and (len(embeddings) != len(chunks) or
                any(len(v) != model.get_sentence_embedding_dimension() for v in embeddings)):
            embeddings = None
        encoded = []
        db = self.client_factory()
        expression = f'run_id == {json.dumps(run_id)} and doc_id == {json.dumps(doc["id"])}'
        try:
            self.ensure(db, model.get_sentence_embedding_dimension())
            db.delete(collection_name=self.collection, filter=expression)
            for start in range(0, len(chunks), 16):
                checkpoint()
                batch = chunks[start:start + 16]
                progress(stage='embedding', chunks_done=start, chunks_total=len(chunks), cache_hit=embeddings is not None)
                vectors = (embeddings[start:start + 16] if embeddings is not None else
                    model.encode([c['text'] for c in batch], normalize_embeddings=True,
                                 batch_size=16, show_progress_bar=False))
                if len(vectors) != len(batch):
                    raise ValueError('向量数量不匹配')
                vectors = [v.tolist() if hasattr(v, 'tolist') else v for v in vectors]
                if cache_embeddings:
                    encoded.extend(vectors)
                progress(stage='writing', chunks_done=start, chunks_total=len(chunks))
                db.insert(collection_name=self.collection, data=[
                    {**chunk, 'source': doc['name'], 'dense': vector,
                     'org_id': doc['org_id'], 'kb_id': doc['kb_id'], 'doc_id': doc['id'],
                     'version_id': version['id'], 'run_id': run_id, 'indexed_at': int(time.time())}
                    for chunk, vector in zip(batch, vectors)
                ])
                progress(stage='writing', chunks_done=start + len(batch), chunks_total=len(chunks))
            if cache_embeddings:
                cache.write(embedding_key, encoded)
            checkpoint()
            progress(stage='verifying', chunks_total=len(chunks), parse_report=report)
            rows = list(self._rows(db, expression, ['chunk_index']))
            if len(rows) != len(chunks) or {r['chunk_index'] for r in rows} != set(range(len(chunks))):
                raise ValueError('入库片段校验失败')
            return len(chunks)
        except Exception:
            if db.has_collection(self.collection):
                db.delete(collection_name=self.collection, filter=expression)
            raise
        finally:
            db.close()

    def search(self, query, *, org_id, kb_id, versions, mode='hybrid', k=4, rerank=False,
               recall_k=None, rerank_k=None, rerank_policy=None, min_score=None, max_per_doc=None):
        if not versions:
            return []
        from observability import span
        with span('filter_build') as counters:
            expression = scope_filter(org_id, kb_id, versions)
            counters.update(documents=len(versions), filter_bytes=len(expression.encode()))
        collection, pipeline = self.collection, self.pipeline
        with self._search_client() as db:
            model = self.model or core.embedding_model()
            dimension = self._verify_search(db, collection, pipeline, model)
            if dimension is None:
                return []
            structure_fields = ('body_text', 'parent_text', 'section_path', 'block_kind', 'parent_id', 'pipeline_id', 'provenance') if pipeline else ()
            allowed = set(versions)
            pipeline_id = pipeline.pipeline_id if pipeline else None

            def validate_candidates(candidates):
                # Validate every candidate before it can enter a reranker or contribute provenance.
                for hit in candidates:
                    key = (hit.get('doc_id'), hit.get('version_id'), hit.get('run_id'))
                    if key not in allowed or hit.get('org_id') != org_id or hit.get('kb_id') != kb_id:
                        raise ServiceError(503, '检索结果权限校验失败')
                    if pipeline_id is not None and hit.get('pipeline_id') != pipeline_id:
                        raise ValueError('片段配置校验失败')

            hits = core.retrieve(query, db=db, model=model, mode=mode, k=k, rerank=rerank,
                                 recall_k=recall_k, rerank_k=rerank_k, verified=True, embedding_dim=dimension,
                                 rerank_policy=rerank_policy, min_score=min_score, max_per_doc=max_per_doc,
                                 collection_name=collection, expression=expression, validate_candidates=validate_candidates,
                                 extra_fields=('org_id', 'kb_id', 'doc_id', 'version_id', 'run_id', *structure_fields))
            if pipeline:
                from structured_ingestion import expand_parent
                hits = [expand_parent(h, max_chars=pipeline.context_chars) for h in hits]
            return hits

    def delete_run(self, doc_id, run_id):
        self._delete(f'doc_id == {json.dumps(doc_id)} and run_id == {json.dumps(run_id)}')

    def copy_legacy(self, doc, version, rows, run_id):
        if self.pipeline:
            raise ValueError('结构化集合需要从原文件重建，不能混入旧分块')
        if not rows:
            raise ValueError('没有旧片段可迁移')
        model = self.model or core.embedding_model()
        db = self.client_factory()
        expression = f'doc_id == {json.dumps(doc["id"])} and run_id == {json.dumps(run_id)}'
        try:
            self.ensure(db, model.get_sentence_embedding_dimension())
            db.delete(collection_name=self.collection, filter=expression)
            records = []
            for number, row in enumerate(rows):
                records.append({key: row[key] for key in ('text', 'page', 'dense')})
                records[-1].update(source=doc['name'], doc_hash=version['digest'], chunk_index=number,
                    org_id=doc['org_id'], kb_id=doc['kb_id'], doc_id=doc['id'], version_id=version['id'],
                    run_id=run_id, indexed_at=int(time.time()))
            for start in range(0, len(records), 16):
                batch = records[start:start + 16]
                # Legacy vectors may come from another model, even with the same dimension.
                vectors = model.encode([row['text'] for row in batch], normalize_embeddings=True,
                                       batch_size=16, show_progress_bar=False)
                if len(vectors) != len(batch):
                    raise ValueError('迁移向量数量不匹配')
                for row, vector in zip(batch, vectors):
                    row['dense'] = vector.tolist() if hasattr(vector, 'tolist') else vector
                db.insert(collection_name=self.collection, data=batch)
            actual = list(self._rows(db, expression, ['chunk_index']))
            if len(actual) != len(records) or {r['chunk_index'] for r in actual} != set(range(len(records))):
                raise ValueError('迁移片段校验失败')
            return len(records)
        except Exception:
            if db.has_collection(self.collection):
                db.delete(collection_name=self.collection, filter=expression)
            raise
        finally:
            db.close()

    def collect_garbage(self, keep_runs, *, older_than):
        db = self.client_factory()
        try:
            if not db.has_collection(self.collection):
                return 0
            stale = {(r['doc_id'], r['run_id']) for r in self._rows(db,
                f'indexed_at < {int(older_than)}', ['doc_id', 'run_id']) if r['run_id'] not in keep_runs}
            for doc_id, run_id in stale:
                db.delete(collection_name=self.collection,
                          filter=f'doc_id == {json.dumps(doc_id)} and run_id == {json.dumps(run_id)}')
            return len(stale)
        finally:
            db.close()

    def delete_document(self, doc):
        self._delete(f'org_id == {json.dumps(doc["org_id"])} and kb_id == {json.dumps(doc["kb_id"])} and doc_id == {json.dumps(doc["id"])}')

    def _delete(self, expression):
        db = self.client_factory()
        try:
            if db.has_collection(self.collection):
                db.delete(collection_name=self.collection, filter=expression)
        finally:
            db.close()
