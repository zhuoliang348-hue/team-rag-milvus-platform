from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from .models import Base, ChatRun, SchemaVersion

SCHEMA_VERSION = 3


class Database:
    def __init__(self, settings):
        settings.validate()
        self.settings = settings
        options = {'pool_pre_ping': True}
        if settings.database_url.startswith('sqlite:'):
            from sqlalchemy.engine import make_url
            path = make_url(settings.database_url).database
            if path and path != ':memory:':
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            options['connect_args'] = {'check_same_thread': False, 'timeout': 30}
        else:
            options.update(pool_size=5, max_overflow=5)
        self.engine = create_engine(settings.database_url, **options)
        if self.engine.dialect.name == 'sqlite':
            @event.listens_for(self.engine, 'connect')
            def configure(connection, _):
                connection.execute('PRAGMA foreign_keys=ON')
                connection.execute('PRAGMA journal_mode=WAL')
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    def initialize(self):
        Base.metadata.create_all(self.engine)
        with self.session() as session:
            version = session.get(SchemaVersion, 1)
            if version is None:
                session.add(SchemaVersion(id=1, version=SCHEMA_VERSION))
            elif version.version in (1, 2):
                # All migrations are additive; existing document/version rows stay intact.
                version.version = SCHEMA_VERSION
            elif version.version != SCHEMA_VERSION:
                raise RuntimeError('Unsupported metadata schema version; run the matching migration')
        with self.engine.begin() as connection:
            for index in ChatRun.__table__.indexes:
                index.create(connection, checkfirst=True)

    @contextmanager
    def session(self):
        with self.sessions() as session:
            try:
                yield session
                session.commit()
            except BaseException:
                session.rollback()
                raise

    def close(self):
        self.engine.dispose()
