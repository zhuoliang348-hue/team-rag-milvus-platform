"""Shared HTTP client for the thin UI and read-only MCP adapter."""
from urllib.parse import urlparse

import httpx


class APIClient:
    def __init__(self, url, token='', transport=None):
        parsed = urlparse(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('Invalid service URL')
        if parsed.scheme == 'http' and parsed.hostname not in ('localhost', '127.0.0.1', 'api', 'testserver'):
            raise ValueError('Remote API connections require HTTPS')
        self.url, self.token, self.transport = url.rstrip('/'), token, transport

    def request(self, method, path, **kwargs):
        if not path.startswith('/') or path.startswith('//'):
            raise ValueError('Only service-relative API paths are allowed')
        with httpx.Client(base_url=self.url, transport=self.transport, timeout=180,
                          follow_redirects=False, trust_env=False,
                          headers={'Authorization': 'Bearer ' + self.token} if self.token else {}) as client:
            response = client.request(method, path, **kwargs)
            response.raise_for_status()
            return response


def error_message(error):
    if isinstance(error, httpx.HTTPStatusError):
        try:
            detail = error.response.json().get('detail', '请求失败')
            return detail if isinstance(detail, str) else f'请求参数不合法（{error.response.status_code}）'
        except ValueError:
            return f'请求失败（{error.response.status_code}）'
    if isinstance(error, ValueError):
        return '输入或配置格式不正确，请检查填写内容'
    return '无法连接服务，请检查后端服务是否已启动'
