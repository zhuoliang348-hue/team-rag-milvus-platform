"""Read-only MCP facade over the authenticated API, never a direct Milvus client."""
import os

from fastmcp import FastMCP

from rag_service.client import APIClient
from rag_service.workspace_ops import Filters


def create_server(client=None, *, kb_id=None, filters=None):
    token = os.getenv('SERVICE_ACCESS_TOKEN', '')
    kb_id = kb_id or os.getenv('SERVICE_KB_ID', '')
    if client is None:
        if not token or not kb_id:
            raise ValueError('SERVICE_ACCESS_TOKEN and SERVICE_KB_ID are required')
        client = APIClient(os.getenv('SERVICE_API_URL', 'http://127.0.0.1:8000'), token)
    configured = os.getenv('SERVICE_SEARCH_FILTERS')
    if filters is not None:
        filters = Filters.model_validate(filters)
    elif configured is not None:
        filters = Filters.model_validate_json(configured)
    bound_filters = filters.model_dump(mode='json', exclude_defaults=True) if filters is not None else None
    server = FastMCP('Authenticated-Knowledge-ReadOnly')

    @server.tool()
    def milvus_status() -> dict:
        """查看当前凭证有权访问的指定知识库状态，不返回全局数据库信息。"""
        kbs = client.request('GET', '/knowledge-bases').json()
        selected = next((kb for kb in kbs if kb['id'] == kb_id), None)
        if selected is None:
            return {'available': False}
        docs = client.request('GET', f'/knowledge-bases/{kb_id}/documents').json()
        return {'available': True, 'knowledge_base': selected['name'],
                'documents': sum(bool(d['active_version']) for d in docs)}

    @server.tool()
    def mcp_search_docs(question: str, mode: str = 'hybrid') -> dict:
        """以当前用户权限检索指定知识库，mode 为 dense/bm25/hybrid。"""
        if mode not in ('dense', 'bm25', 'hybrid') or not 0 < len(question) <= 2000:
            raise ValueError('Invalid search input')
        request = {'kb_id': kb_id, 'question': question, 'mode': mode, 'top_k': 4}
        if bound_filters is not None:
            request['filters'] = bound_filters
        return client.request('POST', '/search', json=request).json()
    return server


if __name__ == '__main__':
    create_server().run(transport='stdio')
