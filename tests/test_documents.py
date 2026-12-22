import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rag_core as core
from tests.fakes import Embedding, MemoryDB


def chunks(digest, count=1, source='note.md'):
    return [{'text': f'new text {i}', 'source': source, 'page': 0,
             'doc_hash': digest, 'chunk_index': i} for i in range(count)]


class DocumentTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        root = patch.object(core, 'ROOT', self.root)
        root.start()
        self.addCleanup(root.stop)
        self.data = self.root / 'data'
        self.data.mkdir()
        self.model = Embedding()

    def test_update_retires_old_only_after_new_is_complete(self):
        db = MemoryDB(chunks('old') + chunks('other', source='keep.md'))
        core._write_document(db, self.model, 'new', chunks('new', 17))
        self.assertEqual(len([r for r in db.rows if r['source'] == 'note.md']), 17)
        self.assertTrue(any(r['source'] == 'keep.md' for r in db.rows))
        self.assertEqual([op[0] for op in db.operations], ['insert', 'insert', 'delete'])

    def test_partial_insert_rolls_back_and_preserves_old(self):
        db = MemoryDB(chunks('old'))
        db.fail_insert_at = 2
        with self.assertRaisesRegex(RuntimeError, '旧版本保留'):
            core._write_document(db, self.model, 'new', chunks('new', 17))
        self.assertEqual([r['doc_hash'] for r in db.rows], ['old'])
        core._write_document(db, self.model, 'new', chunks('new', 17))
        self.assertEqual(len(db.rows), 17)

    def test_retry_repairs_crash_partial_and_duplicate_rows(self):
        db = MemoryDB(chunks('old') + chunks('new') + chunks('new'))
        core._write_document(db, self.model, 'new', chunks('new', 3))
        self.assertEqual(sorted(r['chunk_index'] for r in db.rows), [0, 1, 2])

    def test_retry_finishes_failed_old_version_retirement(self):
        db = MemoryDB(chunks('old'))
        db.fail_retire = True
        with self.assertRaisesRegex(RuntimeError, '旧版本清理失败'):
            core._write_document(db, self.model, 'new', chunks('new'))
        self.assertEqual(len(db.rows), 2)
        count, skipped, updated = core._write_document(db, self.model, 'new', chunks('new'))
        self.assertEqual((count, skipped, updated), (0, True, True))
        self.assertEqual([r['doc_hash'] for r in db.rows], ['new'])

    def test_embedding_failure_changes_nothing(self):
        db = MemoryDB(chunks('old'))
        with patch.object(self.model, 'encode', side_effect=RuntimeError('offline')):
            with self.assertRaises(RuntimeError):
                core._write_document(db, self.model, 'new', chunks('new'))
        self.assertEqual(db.rows, chunks('old'))
        self.assertEqual(db.operations, [])

    def test_update_keeps_source_and_backs_up_original(self):
        old = self.data / 'note.md'
        old.write_text('original', encoding='utf-8')
        new = self.root / 'new.md'
        new.write_text('updated', encoding='utf-8')
        db = MemoryDB(chunks('old'))
        result = core.update_document('note.md', new, db=db, model=self.model)
        self.assertEqual(old.read_text(encoding='utf-8'), 'updated')
        self.assertEqual((Path(result['backup_dir']) / 'previous.md').read_text(encoding='utf-8'), 'original')
        self.assertEqual({r['source'] for r in db.rows}, {'note.md'})
        self.assertFalse(list(self.data.glob('.*.pending')))

    def test_delete_archives_file_and_does_not_touch_other_source(self):
        old = self.data / 'note.md'
        old.write_text('original', encoding='utf-8')
        db = MemoryDB(chunks('old') + chunks('other', source='keep.md'))
        result = core.delete_document('note.md', db=db)
        self.assertEqual(result['chunks_deleted'], 1)
        self.assertFalse(old.exists())
        self.assertTrue((Path(result['backup_dir']) / 'note.md').exists())
        self.assertEqual([r['source'] for r in db.rows], ['keep.md'])

    def test_delete_keep_file_and_idempotence(self):
        old = self.data / 'note.md'
        old.write_text('original', encoding='utf-8')
        db = MemoryDB(chunks('old'))
        core.delete_document('note.md', db=db, archive_file=False)
        self.assertTrue(old.exists())
        self.assertEqual(core.delete_document('note.md', db=db)['chunks_deleted'], 0)

    def test_delete_retry_finishes_local_archive_after_index_already_deleted(self):
        original = self.data / 'note.md'
        original.write_text('original', encoding='utf-8')
        db = MemoryDB(chunks('old'))
        with patch.object(Path, 'unlink', side_effect=PermissionError('file locked')):
            with self.assertRaises(PermissionError):
                core.delete_document('note.md', db=db)
        self.assertFalse(db.rows)
        self.assertTrue(original.exists())
        result = core.delete_document('note.md', db=db)
        self.assertFalse(original.exists())
        self.assertTrue(Path(result['backup_dir']).is_dir())

    def test_path_escape_and_mismatched_format_are_rejected(self):
        for source in ['../outside.md', 'C:/x.md', '/x.md', 'a/../../x.md', '.hidden.md', 'a\\b.md']:
            with self.subTest(source=source), self.assertRaises(ValueError):
                core.validate_source(source)
        with self.assertRaises(ValueError):
            core.update_document('note.md', self.root / 'new.pdf', db=MemoryDB(), model=self.model)

    def test_list_documents_paginates_all_rows(self):
        db = MemoryDB(chunks('x', 17000) + chunks('y', source='last.md'))
        self.assertEqual(core.list_documents(db), ['last.md', 'note.md'])

    def test_dimension_mismatch_rejected_before_writes(self):
        db = MemoryDB(chunks('old'))
        with self.assertRaises(ValueError):
            core._check_model_dimension(db, 1024)
        self.assertFalse(db.operations)
