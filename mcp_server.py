"""Read-only local MCP tools. Never print anything to stdout in stdio mode."""
from __future__ import annotations

import json
from typing import Literal
from fastmcp import FastMCP

from rag_core import COLLECTION, list_documents, milvus, retrieve

mcp = FastMCP('Milvus-Knowledge-ReadOnly')


@mcp.tool()
def milvus_status() -> str:
    """检查本地 Milvus 是否可连接以及混合知识库集合是否存在（只读）。"""
    db = milvus()
    exists = db.has_collection(COLLECTION)
    return json.dumps({'collection': COLLECTION, 'exists': exists,
                       'documents': len(list_documents(db=db)) if exists else 0}, ensure_ascii=False)


@mcp.tool()
def mcp_search_docs(question: str, mode: Literal['dense','bm25','hybrid'] = 'hybrid') -> str:
    """通过 MCP 协议检索 Milvus 知识库中的中文文档；可选语义/关键词/混合。"""
    hits = retrieve(question, mode=mode, k=4)
    return json.dumps({'hits': [
        {'source': h['source'], 'page': h['page'], 'text': h['text'][:900]}
        for h in hits
    ]}, ensure_ascii=False)


if __name__ == '__main__':
    mcp.run(transport='stdio')
