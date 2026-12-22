"""Opt-in live test: creates and drops ONLY a uniquely named verification collection."""
import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

import rag_core as core
from tests.fakes import Embedding
from tool_results import collect_turn_result


@unittest.skipUnless(os.getenv('RUN_MILVUS_INTEGRATION') == '1', '需要显式启用独立 Milvus 集合验证')
class MilvusIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_update_delete_and_mcp_source_display(self):
        from agent_graph import build_workflow
        from mcp_client import local_mcp_adapter
        from langgraph.store.memory import InMemoryStore

        project = core.ROOT
        db = core.milvus()
        original = core.COLLECTION
        before = list(core.collection_rows(db, fields=['id', 'source', 'doc_hash'])) if db.has_collection(original) else []
        name = 'rag_verify_' + uuid.uuid4().hex
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            data = root / 'data'
            data.mkdir()
            (data / 'note.md').write_text('Milvus 旧版本：保留原文，稍后更新。', encoding='utf-8')
            (data / 'keep.md').write_text('无关文档保持不变。', encoding='utf-8')
            replacement = root / 'replacement.md'
            replacement.write_text('Milvus 新版本：中文混合检索使用 BM25 和向量。', encoding='utf-8')
            try:
                with patch.object(core, 'COLLECTION', name), patch.object(core, 'ROOT', root):
                    core.ingest(db=db, model=Embedding())
                    core.update_document('note.md', replacement, db=db, model=Embedding())
                    rows = list(core.collection_rows(db, expression=core.source_filter('note.md'), fields=['text']))
                    self.assertTrue(rows)
                    self.assertTrue(all('旧版本' not in r['text'] for r in rows))
                    self.assertIn('新版本', rows[0]['text'])
                    self.assertEqual(core.ingest(db=db, model=Embedding())['chunks_added'], 0)
                    self.assertEqual(core.retrieve('Milvus', mode='bm25', db=db)[0]['source'], 'note.md')

                    with patch.dict(os.environ, {'MILVUS_COLLECTION': name, 'QUERY_REWRITE_MODE': 'rules', 'ROUTER_MODE': 'rules'}):
                        async with local_mcp_adapter(project / 'mcp_server.py') as adapter:
                            tools = await adapter.list_tools()

                            class Model:
                                calls = 0

                                def bind_tools(self, tools):
                                    return self

                                async def ainvoke(self, messages):
                                    self.calls += 1
                                    if self.calls == 1:
                                        return AIMessage('', tool_calls=[{'name': 'mcp_search_docs',
                                            'args': {'question': 'Milvus', 'mode': 'bm25'}, 'id': 'live-mcp'}])
                                    return AIMessage('来源 note.md。')

                            graph = build_workflow(model=Model(), store=InMemoryStore(), additional_tools=tools).compile()
                            state = await graph.ainvoke({'messages': [HumanMessage('通过 MCP 检索 Milvus 文档')]})
                            result = collect_turn_result(state)
                            self.assertTrue(any(h['source'] == 'note.md' for h in result['sources']))

                    deleted = core.delete_document('note.md', db=db)
                    self.assertGreater(deleted['chunks_deleted'], 0)
                    self.assertFalse((data / 'note.md').exists())
                    self.assertEqual(core.list_documents(db), ['keep.md'])
                    core.ingest(db=db, model=Embedding())
                    self.assertEqual(core.list_documents(db), ['keep.md'])
            finally:
                # The generated name is never taken from config or user data.
                if name.startswith('rag_verify_') and len(name) == len('rag_verify_') + 32:
                    if db.has_collection(name):
                        db.drop_collection(name)
                after = list(core.collection_rows(db, fields=['id', 'source', 'doc_hash'])) if db.has_collection(original) else []
                self.assertEqual(sorted(before, key=lambda r: r['id']), sorted(after, key=lambda r: r['id']))
                db.close()
