"""Offline routing and input validation tests; no API / Docker needed."""
import unittest
from unittest.mock import patch

from agent_graph import _namespace_user, safe_calculate
from query_router import heuristic_route, route_question


class TestRouting(unittest.TestCase):
    def test_keyword(self):
        d = heuristic_route('查找包含“次模”关键词的原文')
        self.assertEqual((d.route, d.mode), ('knowledge', 'bm25'))

    def test_semantic(self):
        self.assertEqual(heuristic_route('什么是向量数据库的原理？').mode, 'dense')

    def test_hybrid(self):
        self.assertEqual(heuristic_route('对比 Milvus 和 Redis 的区别').mode, 'hybrid')

    def test_tools(self):
        for q in ['计算 25*16', '当前知识库有哪些文件？', '记住我喜欢中文', '通过MCP查询数据库状态']:
            with self.subTest(q=q):
                self.assertEqual(heuristic_route(q).route, 'agent')

    def test_fallback(self):
        with patch('query_router.os.getenv', return_value='llm'):
            self.assertEqual(route_question('原理是什么', model=object()).mode, 'dense')

    def test_user_isolation_id(self):
        self.assertEqual(_namespace_user('local_123'), 'local_123')
        for s in ['', '../user', 'a:b']:
            with self.subTest(s=s), self.assertRaises(ValueError):
                _namespace_user(s)

    def test_calculator(self):
        self.assertEqual(safe_calculate('25*16/4'), '100.0')
        with self.assertRaises(ValueError):
            safe_calculate('2**1000')


if __name__ == '__main__':
    unittest.main()
