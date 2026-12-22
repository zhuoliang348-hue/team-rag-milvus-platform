"""Optional hosted reranker, compatible with query/documents/results APIs."""
import math
import os
import threading
from contextlib import ExitStack
from urllib.parse import urlparse


class HTTPReranker:
    def __init__(self):
        self._lock = threading.Lock()
        self._clients = {}
        self._resources = ExitStack()

    def _client_for(self, url, key, trust_env):
        import httpx

        config = (url, key, trust_env)
        with self._lock:
            if config not in self._clients:
                self._clients[config] = self._resources.enter_context(
                    httpx.Client(timeout=20, trust_env=trust_env))
            return self._clients[config]

    def close(self):
        with self._lock:
            self._clients.clear()
            resources = self._resources.pop_all()
        resources.close()

    def predict(self, pairs):
        if not pairs:
            return []
        query = pairs[0][0]
        if any(pair[0] != query for pair in pairs):
            raise ValueError('一次重排只能包含一个检索问题')
        url = os.getenv('RERANK_API_URL', '').strip()
        parsed = urlparse(url)
        if parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1', 'host.docker.internal')):
            raise ValueError('请配置HTTPS重排接口，或受信任的本机接口')
        key = os.getenv('RERANK_API_KEY', '').strip()
        headers = {'Authorization': 'Bearer ' + key} if key else {}
        client = self._client_for(url, key, os.getenv('RERANK_TRUST_ENV', 'false').lower() == 'true')
        response = client.post(url, headers=headers, json={'model': os.getenv('RERANK_MODEL', 'Qwen3-Reranker'),
            'query': query, 'documents': [pair[1] for pair in pairs], 'top_n': len(pairs), 'return_documents': False})
        if not response.is_success:
            raise ValueError(f'重排序接口请求失败（HTTP {response.status_code}）')
        rows = response.json().get('results', [])
        scores, seen = [None] * len(pairs), set()
        for row in rows:
            index, score = row.get('index'), row.get('relevance_score')
            if type(index) is not int or not 0 <= index < len(pairs) or index in seen or type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError('重排序接口返回无效结果')
            seen.add(index)
            scores[index] = float(score)
        if len(seen) != len(pairs):
            raise ValueError('重排序接口未返回全部候选分数')
        return scores
