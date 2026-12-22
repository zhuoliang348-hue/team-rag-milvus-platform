from dataclasses import replace
import unittest
from unittest.mock import patch

from rag_service.index_upgrade import inventory, prepare_index
from rag_service.security import ServiceError
from structured_ingestion import ParseError
from tests import test_service as fixtures


class IndexUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.helper = fixtures.ServiceTests(methodName='runTest')
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)

    def test_preview_does_not_mutate_versions_and_pending_jobs_block_build(self):
        h = self.helper
        target = replace(h.app.state.service.settings, collection='new_structure_preview', index_profile='structured_v2')
        with self.assertRaises(ServiceError):
            prepare_index(h.db, target, apply=True)
        h.upload(text='ready document')
        with self.assertRaises(ServiceError) as exc:
            inventory(h.db)
        self.assertEqual(exc.exception.status, 409)
        h.worker.run_once()
        before = inventory(h.db)
        report = prepare_index(h.db, target)
        self.assertTrue(report['preview'])
        self.assertEqual(report['documents'], 1)
        self.assertFalse(report['metadata_changed'])
        self.assertEqual(inventory(h.db), before)
        with self.assertRaises(ServiceError):
            prepare_index(h.db, h.app.state.service.settings)

    def test_parser_failure_keeps_current_version_and_displays_safe_reason(self):
        h = self.helper
        doc = h.upload(text='old readable version', visibility='kb')['document']['id']
        h.worker.run_once()
        job = h.request('alice', 'POST', f'/documents/{doc}/versions',
                        files={'file': ('replacement.md', b'new unreadable version')}).json()['job']['id']
        reason = '检测到扫描页，请启用Docling及OCR后重新入库'
        with patch.object(h.index, 'index', side_effect=ParseError('ocr_required', reason)):
            h.worker.run_once()
        response = h.request('alice', 'GET', '/jobs/' + job).json()
        self.assertEqual(response['state'], 'failed')
        self.assertEqual(response['error'], reason)
        self.assertEqual(h.search().json()['hits'][0]['text'], 'old readable version')
