import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from conversation import create_chat_model, recent_history, rewrite_query
from tool_results import collect_turn_result, tool_sources


class SourceTests(unittest.TestCase):
    def test_mcp_blocks_and_artifact_are_parsed_before_truncation(self):
        hits = [{'source': f'{i}.md', 'page': i, 'text': '证据' * 1000} for i in range(4)]
        msg = ToolMessage(content=[{'type': 'text', 'text': json.dumps({'hits': hits})}],
                          name='mcp_search_docs', tool_call_id='a',
                          artifact={'structured_content': {'hits': hits}})
        result = collect_turn_result({'messages': [HumanMessage('查询'), msg, AIMessage('答案')], 'sources': []})
        self.assertEqual(len(result['sources']), 4)
        self.assertEqual(len(result['tool_calls'][0]['output']), 2500)
        self.assertEqual(result['sources'][-1]['text'], hits[-1]['text'])

    def test_old_turn_and_failed_or_malformed_results_are_excluded(self):
        old = ToolMessage(content=json.dumps({'hits': [{'source': 'old.md', 'text': 'old'}]}),
                          name='search_knowledge', tool_call_id='old')
        result = collect_turn_result({'messages': [HumanMessage('old'), old, AIMessage('old'),
                                                  HumanMessage('new'), AIMessage('new')]})
        self.assertEqual(result['sources'], [])
        for content in ['not json', '[1,2]', json.dumps({'hits': [None, {'source': 1}]})]:
            self.assertEqual(tool_sources(ToolMessage(content, name='mcp_search_docs', tool_call_id='x')), [])
        failed = ToolMessage(json.dumps({'hits': [{'source': 'x.md', 'text': 'x'}]}),
                             status='error', name='mcp_search_docs', tool_call_id='err')
        self.assertEqual(tool_sources(failed), [])


class RewriteTests(unittest.TestCase):
    history = [{'role': 'user', 'content': 'Milvus 如何存储向量？'},
               {'role': 'assistant', 'content': '存储到向量字段。'}]

    def test_thinking_compatibility_is_specific_to_deepseek_endpoint(self):
        for url, expected in [('https://api.deepseek.com/v1', True), ('https://example.com/v1', False)]:
            with patch.dict(os.environ, {'LLM_API_KEY': 'test-key', 'LLM_BASE_URL': url}), \
                    patch('langchain_openai.ChatOpenAI') as model:
                create_chat_model()
                self.assertEqual('extra_body' in model.call_args.kwargs, expected)

    def test_followup_falls_back_without_api(self):
        result = rewrite_query('那它的限制呢？', self.history, model=object(), mode='auto')
        self.assertIn('Milvus', result.query)
        self.assertIn('限制', result.query)

    def test_independent_question_and_off_mode_are_preserved(self):
        for q in ['Redis 与 PostgreSQL 的区别', '如何安装 Redis？', '如何制作蛋糕？', '你好']:
            self.assertEqual(rewrite_query(q, self.history, mode='rules').query, q)
        self.assertEqual(rewrite_query('那它呢', self.history, mode='off').query, '那它呢')

    def test_model_rewrite_and_structured_failure(self):
        class Model:
            def with_structured_output(self, schema, **kwargs):
                self.schema = schema
                return self

            def invoke(self, messages):
                return self.schema(query='Milvus 有什么限制？')
        result = rewrite_query('那它的限制呢？', self.history, mode='auto', model=Model())
        self.assertEqual(result.query, 'Milvus 有什么限制？')

    def test_history_bound_and_previous_resolved_topic(self):
        history = self.history * 10 + [{'role': 'user', 'content': '那它呢？', 'retrieval_query': 'Milvus 的限制'}]
        self.assertEqual(len(recent_history(history)), 6)
        self.assertIn('Milvus', rewrite_query('如何使用？', history, mode='rules').query)
        messages = [HumanMessage('Milvus'), AIMessage('', tool_calls=[{'name': 'x', 'args': {}, 'id': '1'}]),
                    ToolMessage('secret', tool_call_id='1'), AIMessage('ok')]
        self.assertEqual(len(recent_history(messages)), 2)


class GraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_sqlite_checkpoint_survives_rebuilding_agent(self):
        import agent_graph

        class Model:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                return AIMessage('参见 note.md。')

        def retrieve(question, **kwargs):
            return [{'source': 'note.md', 'page': 0, 'text': 'Milvus'}]

        with tempfile.TemporaryDirectory() as folder, patch.object(agent_graph, 'ROOT', Path(folder)), \
                patch.dict(os.environ, {'QUERY_REWRITE_MODE': 'rules', 'ROUTER_MODE': 'rules', 'RAG_QUALITY_MODE': 'off'}):
            await agent_graph.agent_reply_async('Milvus 如何检索向量？', 'thread', user_id='user1',
                                                model=Model(), retriever=retrieve)
            second = await agent_graph.agent_reply_async('那它的限制呢？', 'thread', user_id='user1',
                                                         model=Model(), retriever=retrieve)
            isolated = await agent_graph.agent_reply_async('那它的限制呢？', 'thread', user_id='user2',
                                                           model=Model(), retriever=retrieve)
            self.assertIn('Milvus', second['retrieval_query'])
            self.assertEqual(isolated['retrieval_query'], '那它的限制呢？')

    async def test_checkpointed_followup_retrieves_rewritten_query(self):
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.store.memory import InMemoryStore
        from agent_graph import build_workflow

        class Model:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                return AIMessage('参见 note.md。')
        queries = []

        def retrieve(q, **kwargs):
            queries.append((q, kwargs))
            return [{'source': 'note.md', 'text': 'Milvus', 'page': 0}]
        graph = build_workflow(model=Model(), store=InMemoryStore(), retriever=retrieve,
                               top_k=7, rerank=True).compile(checkpointer=InMemorySaver())
        config = {'configurable': {'thread_id': 'first'}}
        with patch.dict(os.environ, {'QUERY_REWRITE_MODE': 'rules', 'ROUTER_MODE': 'rules'}):
            await graph.ainvoke({'messages': [HumanMessage('Milvus 如何存储向量？')]}, config)
            result = await graph.ainvoke({'messages': [HumanMessage('那它有什么限制？')]}, config)
            third = await graph.ainvoke({'messages': [HumanMessage('如何使用？')]}, config)
            isolated = await graph.ainvoke({'messages': [HumanMessage('那它有什么限制？')]},
                                           {'configurable': {'thread_id': 'second'}})
        self.assertIn('Milvus', result['retrieval_query'])
        self.assertIn('Milvus', third['retrieval_query'])
        self.assertEqual(isolated['retrieval_query'], '那它有什么限制？')
        self.assertEqual(queries[-2][1]['k'], 7)
        self.assertTrue(queries[-2][1]['rerank'])

    async def test_actual_tool_loop_collects_mcp_block_sources(self):
        from langchain_core.tools import tool
        from langgraph.store.memory import InMemoryStore
        from agent_graph import build_workflow

        @tool(response_format='content_and_artifact')
        def mcp_search_docs(question: str):
            """A protocol-shaped test result."""
            hits = [{'source': 'mcp.md', 'page': 2, 'text': 'evidence'}]
            return [{'type': 'text', 'text': json.dumps({'hits': hits})}], None

        class Model:
            calls = 0

            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return AIMessage('', tool_calls=[{'name': 'mcp_search_docs',
                                                     'args': {'question': 'x'}, 'id': 'mcp-call'}])
                return AIMessage('mcp.md 第2页')
        graph = build_workflow(model=Model(), store=InMemoryStore(),
                               additional_tools=[mcp_search_docs]).compile()
        with patch.dict(os.environ, {'ROUTER_MODE': 'rules'}):
            state = await graph.ainvoke({'messages': [HumanMessage('通过 MCP 查询资料')]})
        result = collect_turn_result(state)
        self.assertEqual(result['sources'][0]['source'], 'mcp.md')
