import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

import agent_graph
from quality import Assessment, CitationEvidence, Grounding, QualityConfig, REFUSAL


class Model:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return AIMessage('Milvus存储向量[1]')


class AgentGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_draft_is_replaced_in_checkpoint(self):
        class Judge:
            def assess(self, *args):
                return Assessment(sufficient=False, evidence_ids=[])
        with tempfile.TemporaryDirectory() as folder, patch.object(agent_graph, 'ROOT', Path(folder)), \
                patch.dict(os.environ, {'ROUTER_MODE': 'rules', 'QUERY_REWRITE_MODE': 'rules'}):
            result = await agent_graph.agent_reply_async('Milvus存什么？', 't', model=Model(),
                retriever=lambda *a, **kw: [{'source': 'a', 'page': 0, 'text': 'Milvus存储向量'}],
                quality_config=QualityConfig(max_retries=0), judge=Judge())
            self.assertEqual(result['answer'], REFUSAL)
            async with AsyncSqliteSaver.from_conn_string(str(Path(folder) / 'agent_checkpoints.sqlite3')) as saver:
                saved = await saver.aget_tuple({'configurable': {'thread_id': 'local:t'}})
                self.assertEqual(saved.checkpoint['channel_values']['messages'][-1].content, REFUSAL)

    async def test_followup_guard_receives_resolved_question(self):
        queries = []
        class Judge:
            def assess(self, q, hits):
                queries.append(q)
                return Assessment(sufficient=True, evidence_ids=[1])
            def ground(self, *args):
                return Grounding(supported=True, evidence=[CitationEvidence(reference=1, quote='Milvus存储向量')])
        with tempfile.TemporaryDirectory() as folder, patch.object(agent_graph, 'ROOT', Path(folder)), \
                patch.dict(os.environ, {'ROUTER_MODE': 'rules', 'QUERY_REWRITE_MODE': 'rules'}):
            for question in ('Milvus存什么？', '那它有什么作用？'):
                result = await agent_graph.agent_reply_async(question, 't', model=Model(),
                    retriever=lambda *a, **kw: [{'source': 'a', 'page': 0, 'text': 'Milvus存储向量'}],
                    quality_config=QualityConfig(), judge=Judge())
                self.assertEqual(result['quality']['status'], 'answered')
            self.assertIn('Milvus', queries[-1])
