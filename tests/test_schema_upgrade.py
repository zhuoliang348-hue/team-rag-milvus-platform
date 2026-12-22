import unittest
from sqlalchemy import inspect, text

from rag_service.models import SchemaVersion
from tests import test_service as fixtures


class SchemaUpgradeTests(unittest.TestCase):
    def test_legacy_progress_table_remains_writable_after_additive_upgrade(self):
        h = fixtures.ServiceTests(methodName='runTest')
        h.setUp()
        self.addCleanup(h.doCleanups)
        # Reproduce the original schema-2 NOT NULL column even if a future ORM
        # refactor accidentally omits its mapping again.
        with h.db.engine.begin() as connection:
            names = {column['name'] for column in inspect(connection).get_columns('service_job_progress')}
            if 'updated_at' not in names:
                connection.execute(text('ALTER TABLE service_job_progress ADD COLUMN updated_at FLOAT NOT NULL'))
        with h.db.session() as session:
            session.get(SchemaVersion, 1).version = 2
        h.db.initialize()
        job_id = h.upload(visibility='kb')['job']['id']
        h.worker.run_once()
        row = h.assert_ok(h.request('alice', 'GET', '/jobs/' + job_id)).json()
        self.assertEqual(row['state'], 'succeeded', row)
        with h.db.engine.connect() as connection:
            updated = connection.execute(text('SELECT updated_at FROM service_job_progress WHERE job_id=:id'), {'id': job_id}).scalar_one()
        self.assertGreater(updated, 0)
