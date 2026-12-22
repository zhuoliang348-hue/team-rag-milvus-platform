"""Private version-scoped caches and request-local ingestion progress."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

_progress = ContextVar('ingestion_progress', default=None)


@contextmanager
def report_to(callback):
    token = _progress.set(callback)
    try:
        yield
    finally:
        _progress.reset(token)


def progress(**values):
    callback = _progress.get()
    if callback:
        callback(**values)


class VersionCache:
    def __init__(self, original, signature):
        # The original already lives under org/kb/doc/version, with no public route.
        self.root = Path(original).parent / '.cache'
        if os.name == 'nt' and not str(self.root).startswith('\\\\?\\'):
            self.root = Path('\\\\?\\' + str(self.root.resolve()))
        self.signature = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        self.enabled = os.getenv('RAG_INGEST_CACHE', '1') == '1'

    def path(self, kind):
        return self.root / (self.signature[:24] + '.' + hashlib.sha256(kind.encode()).hexdigest()[:16] + '.json')

    def read(self, kind):
        if not self.enabled:
            return None
        try:
            path = self.path(kind)
            if path.stat().st_size > 64 * 1024**2:
                return None
            return json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None

    def write(self, kind, value):
        if not self.enabled:
            return
        temporary = self.root / (uuid.uuid4().hex + '.tmp')
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            size = 0
            with temporary.open('w', encoding='utf-8') as stream:
                for fragment in json.JSONEncoder(ensure_ascii=False, allow_nan=False).iterencode(value):
                    size += len(fragment.encode('utf-8'))
                    if size > 64 * 1024**2:
                        raise ValueError('cache size limit')
                    stream.write(fragment)
            temporary.replace(self.path(kind))
        except (OSError, ValueError):
            # Optional acceleration must not make otherwise valid ingestion fail.
            progress(cache_unavailable=True)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def cached_chunks(doc, version, path, pipeline):
    import rag_core as core
    signature = {'doc': doc, 'version': version, 'digest': hashlib.sha256(path.read_bytes()).hexdigest(),
                 'pipeline': pipeline.pipeline_id if pipeline else 'legacy-1', 'embedding': core.EMBED_MODEL,
                 'embedding_revision': os.getenv('RAG_EMBED_REVISION', '')}
    cache = VersionCache(path, signature)
    started = time.perf_counter()
    progress(stage='parsing', cache_hit=False)
    value = cache.read('chunks')
    if value:
        progress(stage='chunking', cache_hit=True, chunks_total=len(value[1]))
        return (*value, cache)
    if pipeline:
        from dataclasses import asdict
        from structured_ingestion import Block, ParsedDocument, parse_document, structured_chunks
        parsed = cache.read('parsed')
        if parsed:
            parsed = ParsedDocument([Block(**block) for block in parsed['blocks']], parsed['report'])
            progress(stage='parsing', cache_hit=True)
        else:
            parsed = parse_document(path, pipeline, progress=progress)
            cache.write('parsed', {'blocks': [asdict(block) for block in parsed.blocks], 'report': parsed.report})
        digest, chunks, report = structured_chunks(path, path.parent, pipeline, title=doc['name'],
                                                   parsed=parsed, progress=progress)
    else:
        digest, chunks = core.file_chunks(path, path.parent)
        report = {'backend': 'legacy'}
    report = {**report, 'parse_chunk_ms': round((time.perf_counter() - started) * 1000, 2)}
    cache.write('chunks', [digest, chunks, report])
    return digest, chunks, report, cache
