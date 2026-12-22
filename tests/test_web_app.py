import shutil
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

import rag_core
from tests.fakes import MemoryDB


class WebTests(unittest.TestCase):
    def setUp(self):
        self.project = rag_core.ROOT
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / 'data').mkdir()
        (self.root / 'data/note.md').write_text('original', encoding='utf-8')
        (self.root / 'evals').mkdir()
        shutil.copy2(self.project / 'evals/sample_cases.jsonl', self.root / 'evals/sample_cases.jsonl')
        self.db = MemoryDB([{'id': 1, 'source': 'note.md', 'doc_hash': 'old', 'chunk_index': 0}])
        self.hits = [{'source': 'note.md', 'text': 'Milvus 使用 COSINE', 'page': 0,
                      'score': 1.0, 'score_kind': 'BM25'}]
        for item in [patch.dict(os.environ, {'RAG_QUALITY_MODE': 'off'}), patch.object(rag_core, 'ROOT', self.root),
                     patch.object(rag_core, 'milvus', return_value=self.db),
                     patch('conversation.query_model', return_value=None),
                     patch.object(rag_core, 'generate_answer', return_value='根据资料回答[1]')]:
            item.start()
            self.addCleanup(item.stop)
        retrieval = patch.object(rag_core, 'retrieve', return_value=self.hits)
        self.retrieval = retrieval.start()
        self.addCleanup(retrieval.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        self.app = AppTest.from_file(str(self.project / 'web_app.py')).run(timeout=15)
        self.assertEqual(len(self.app.exception), 0)

    def button(self, label):
        return next(x for x in self.app.button if x.label == label)

    def checkbox(self, label):
        return next(x for x in self.app.checkbox if x.label == label)

    def test_chat_followup_sources_and_clear_new_thread(self):
        self.app.chat_input[0].set_value('Milvus 如何检索向量？').run()
        self.app.chat_input[0].set_value('那它使用什么指标？').run()
        self.assertIn('Milvus', self.retrieval.call_args.args[0])
        self.assertEqual(len(self.app.error), 0)
        self.assertTrue(any('note.md' in x.value for x in self.app.markdown))
        previous = self.app.session_state['thread_id']
        self.button('清空屏幕聊天记录').click().run()
        self.assertNotEqual(previous, self.app.session_state['thread_id'])
        self.assertEqual(self.app.session_state['messages'], [])

    def test_document_delete_and_evaluation_controls(self):
        self.checkbox('确认删除选中文档的全部索引片段').check().run()
        self.button('删除选中文档').click().run()
        self.assertEqual(self.db.rows, [])
        self.assertFalse((self.root / 'data/note.md').exists())
        self.assertEqual(len(self.app.exception), 0)
        self.button('运行质量评测').click().run(timeout=15)
        self.assertEqual(self.app.session_state['evaluation_report']['case_count'], 10)
        self.assertEqual(len(self.app.error), 0)
