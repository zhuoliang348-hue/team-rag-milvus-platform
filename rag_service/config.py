from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from rag_core import ROOT, COLLECTION
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    database_url: str
    storage: Path
    collection: str = 'rag_secure_v1'
    environment: str = 'development'
    session_seconds: int = 12 * 3600
    job_lease_seconds: int = 180
    chat_lease_seconds: int = 900
    allowed_hosts: tuple[str, ...] = ('localhost', '127.0.0.1', 'testserver')
    max_upload_bytes: int = 20 * 1024 * 1024
    max_documents_per_kb: int = 2000
    api_url: str = 'http://127.0.0.1:8000'
    index_profile: str = 'legacy'

    @classmethod
    def from_env(cls):
        load_dotenv(ROOT / '.service.env', override=False)
        database_url = os.getenv('SERVICE_DATABASE_URL', '').strip()
        if not database_url and os.getenv('SERVICE_DB_HOST'):
            from sqlalchemy.engine import URL
            database_url = URL.create('postgresql+psycopg', username=os.getenv('SERVICE_DB_USER', 'rag_service'),
                password=os.getenv('SERVICE_DB_PASSWORD', ''), host=os.environ['SERVICE_DB_HOST'],
                port=int(os.getenv('SERVICE_DB_PORT', '5432')), database=os.getenv('SERVICE_DB_NAME', 'rag_service')).render_as_string(hide_password=False)
        return cls(
            database_url=database_url or f'sqlite:///{(ROOT / ".service/service.sqlite3").as_posix()}',
            storage=Path(os.getenv('SERVICE_STORAGE', str(ROOT / '.service/files'))).resolve(),
            collection=os.getenv('SERVICE_COLLECTION', 'rag_secure_v1'),
            environment=os.getenv('SERVICE_ENV', 'development'),
            allowed_hosts=tuple(x.strip() for x in os.getenv('SERVICE_ALLOWED_HOSTS', 'localhost,127.0.0.1,testserver').split(',') if x.strip()),
            api_url=os.getenv('SERVICE_API_URL', 'http://127.0.0.1:8000'),
            index_profile=os.getenv('SERVICE_INDEX_PROFILE', 'legacy'),
        )

    def validate(self):
        if self.index_profile not in ('legacy', 'structured_v2'):
            raise ValueError('SERVICE_INDEX_PROFILE must be legacy/structured_v2')
        if self.environment not in ('development', 'production'):
            raise ValueError('SERVICE_ENV must be development or production')
        if not self.collection or self.collection == COLLECTION or not self.collection.replace('_', '').isalnum():
            raise ValueError('SERVICE_COLLECTION must be a separate named collection')
        if not self.allowed_hosts or '*' in self.allowed_hosts:
            raise ValueError('Explicit SERVICE_ALLOWED_HOSTS are required')
        if self.environment == 'production' and not self.database_url.startswith('postgresql+psycopg://'):
            raise ValueError('Production requires PostgreSQL (postgresql+psycopg://)')
        if self.job_lease_seconds < 30 or self.max_documents_per_kb < 1:
            raise ValueError('Invalid resource limits')
