"""Use the same runtime database/model settings in the MCP subprocess."""
import os
import sys
from pathlib import Path


def local_mcp_adapter(script_path: Path | None = None):
    from fastmcp import Client
    from fastmcp.client.transports import PythonStdioTransport
    from langchain.mcp import MCPAdapter
    import rag_core as core

    environment = {
        'MILVUS_URI': core.MILVUS_URI, 'MILVUS_TOKEN': core.MILVUS_TOKEN,
        'MILVUS_COLLECTION': core.COLLECTION, 'EMBEDDING_MODEL': core.EMBED_MODEL,
        'EMBEDDING_DEVICE': core.DEVICE, 'RERANK_MODEL': core.RERANK_MODEL,
    }
    # Stdio MCP runs must use the same API provider and vector space as the parent.
    environment.update({key: value for key, value in os.environ.items() if key.startswith('EMBEDDING_')})
    for key in ('HF_HOME', 'HUGGINGFACE_HUB_CACHE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE',
                'HF_ENDPOINT', 'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY'):
        if key in os.environ:
            environment[key] = os.environ[key]
    script = (script_path or core.ROOT / 'mcp_server.py').resolve()
    transport = PythonStdioTransport(script, python_cmd=sys.executable, cwd=str(script.parent),
                                     env=environment, keep_alive=False)
    return MCPAdapter(Client(transport))
