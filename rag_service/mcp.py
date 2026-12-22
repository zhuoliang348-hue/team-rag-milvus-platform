import json
import sys

from rag_core import ROOT


def authenticated_adapter(settings, token, kb_id, *, filters=None):
    from fastmcp import Client
    from fastmcp.client.transports import PythonStdioTransport
    from langchain.mcp import MCPAdapter
    env = {'SERVICE_API_URL': settings.api_url, 'SERVICE_ACCESS_TOKEN': token, 'SERVICE_KB_ID': kb_id}
    if filters is not None:
        env['SERVICE_SEARCH_FILTERS'] = json.dumps(filters, ensure_ascii=False)
    transport = PythonStdioTransport(ROOT / 'secure_mcp_server.py', python_cmd=sys.executable,
                                    cwd=str(ROOT), keep_alive=False, env=env)
    return MCPAdapter(Client(transport))
