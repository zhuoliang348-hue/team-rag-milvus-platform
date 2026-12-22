"""Qwen embeddings over an OpenAI-compatible API, with a pinned vector space."""
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
import os
import threading
from urllib.parse import urlsplit

import numpy as np

DEFAULT_INSTRUCTION = 'Given a question, retrieve relevant passages from technical documents that answer the question'


class EmbeddingError(ValueError):
    pass


@dataclass(frozen=True)
class EmbeddingConfig:
    base_url: str = 'https://agi.tongji.edu.cn/v1'
    model: str = 'Qwen3-Embedding'
    api_key: str = field(default='', repr=False, compare=False)
    dimensions: int | None = None
    batch_size: int = 8
    timeout: float = 20
    revision: str = '1'
    instruction: str = DEFAULT_INSTRUCTION
    trust_env: bool = False

    def __post_init__(self):
        parsed = urlsplit(self.base_url)
        if (parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1', '::1'))
                or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise EmbeddingError('EMBEDDING_BASE_URL 需要 HTTPS 地址（本机测试可使用 HTTP），不能包含凭证或查询参数')
        if not self.model.strip() or not self.revision.strip():
            raise EmbeddingError('Embedding 模型名称与版本标识不能为空')
        if self.dimensions is not None and (type(self.dimensions) is not int or not 1 <= self.dimensions <= 65536):
            raise EmbeddingError('EMBEDDING_DIMENSIONS 必须为空或有效的正整数')
        if not 1 <= self.batch_size <= 64 or not 1 <= self.timeout <= 60:
            raise EmbeddingError('Embedding 批量大小需要为1到64，超时需要为1到60秒')

    @classmethod
    def from_env(cls):
        if os.getenv('EMBEDDING_PROVIDER', 'openai_compatible') != 'openai_compatible':
            raise EmbeddingError('本项目已改用 openai_compatible Embedding API，请更新配置后重建索引')
        raw = os.getenv('EMBEDDING_DIMENSIONS', '').strip()
        return cls(base_url=os.getenv('EMBEDDING_BASE_URL', cls.base_url).rstrip('/').removesuffix('/embeddings'),
                   model=os.getenv('EMBEDDING_MODEL', cls.model), api_key=os.getenv('EMBEDDING_API_KEY', '').strip(),
                   dimensions=int(raw) if raw else None, batch_size=int(os.getenv('EMBEDDING_BATCH_SIZE', '8')),
                   timeout=float(os.getenv('EMBEDDING_TIMEOUT_SECONDS', '20')),
                   revision=os.getenv('EMBEDDING_MODEL_REVISION', '1'),
                   instruction=os.getenv('EMBEDDING_QUERY_INSTRUCTION', DEFAULT_INSTRUCTION),
                   trust_env=os.getenv('EMBEDDING_TRUST_ENV', 'false').lower() in ('1', 'true', 'yes'))

    def manifest(self):
        # Credentials, timeouts and batching do not define the embedding space.
        return {'provider': 'openai_compatible', 'base_url': self.base_url.rstrip('/'), 'model': self.model,
                'revision': self.revision, 'requested_dimensions': self.dimensions,
                'query_instruction': self.instruction, 'normalization': 'l2', 'adapter': 'qwen-api-v1'}

    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.manifest(), sort_keys=True).encode()).hexdigest()


class APIEmbedding:
    def __init__(self, config=None, *, client_factory=None):
        self.config = config or EmbeddingConfig.from_env()
        self._dimension = self.config.dimensions
        self._lock = threading.Lock()
        self.client_factory = client_factory
        self._client_lock = threading.Lock()
        self._clients = {}
        self._client_resources = ExitStack()

    @property
    def embedding_dimension(self):
        with self._lock:
            return self._dimension

    def _client_for(self, config):
        import httpx
        from openai import OpenAI

        factory = self.client_factory
        key = (config.base_url, config.api_key, config.timeout, config.trust_env, factory)
        with self._client_lock:
            if key not in self._clients:
                if factory is not None:
                    client = factory()
                    if hasattr(client, '__enter__'):
                        client = self._client_resources.enter_context(client)
                    elif hasattr(client, 'close'):
                        self._client_resources.callback(client.close)
                else:
                    client = OpenAI(api_key=config.api_key, base_url=config.base_url,
                        timeout=config.timeout, max_retries=1,
                        http_client=httpx.Client(trust_env=config.trust_env, timeout=config.timeout))
                    self._client_resources.callback(client.close)
                self._clients[key] = client
            return self._clients[key]

    def close(self):
        with self._client_lock:
            self._clients.clear()
            resources = self._client_resources.pop_all()
        resources.close()

    @property
    def fingerprint(self):
        return self.config.fingerprint

    def manifest(self):
        return {**self.config.manifest(), 'fingerprint': self.fingerprint, 'output_dimension': self._dimension}

    def _request(self, texts):
        config = self.config
        if not config.api_key:
            raise EmbeddingError('请在 .env 中填写 EMBEDDING_API_KEY，然后重建索引并重启服务')
        from openai import APIConnectionError, APIStatusError, APITimeoutError, APIResponseValidationError
        try:
            client = self._client_for(config)
            # Match the supplied endpoint template; do not assume it supports dimensions.
            response = client.embeddings.create(model=config.model, input=texts, encoding_format='float')
        except (APIConnectionError, APITimeoutError):
            raise EmbeddingError('Embedding API 连接失败或超时，请检查网络和服务地址') from None
        except APIStatusError as error:
            message = ('认证失败，请检查 EMBEDDING_API_KEY' if error.status_code == 401 else
                       '访问被拒绝，请检查账号权限、网络环境或代理设置' if error.status_code == 403 else
                       '额度不足或调用过于频繁，请稍后重试' if error.status_code == 429 else
                       '请求被服务拒绝，请检查模型名称、输入长度或服务状态')
            raise EmbeddingError('Embedding API ' + message) from None
        except (APIResponseValidationError, json.JSONDecodeError):
            raise EmbeddingError('Embedding API 返回的内容不符合向量接口格式') from None
        from observability import record_usage
        record_usage('embedding', getattr(response, 'usage', None), getattr(response, 'model', config.model))
        data = getattr(response, 'data', None)
        if not isinstance(data, list) or any(not hasattr(row, 'index') or not hasattr(row, 'embedding') for row in data):
            raise EmbeddingError('Embedding API 返回的内容不符合向量接口格式')
        if (len(data) != len(texts) or any(type(row.index) is not int for row in data)
                or {row.index for row in data} != set(range(len(texts)))):
            raise EmbeddingError('Embedding API 返回的数量或编号不匹配')
        try:
            vectors = np.asarray([row.embedding for row in sorted(data, key=lambda r: r.index)], dtype=np.float32)
        except (ValueError, TypeError, OverflowError):
            raise EmbeddingError('Embedding API 返回了无效向量') from None
        if (vectors.ndim != 2 or not 1 <= vectors.shape[1] <= 65536 or not np.isfinite(vectors).all()
                or np.any(np.linalg.norm(vectors.astype(np.float64), axis=1) == 0)):
            raise EmbeddingError('Embedding API 返回空向量、零向量或非有限数值')
        with self._lock:
            if self._dimension is not None and self._dimension != vectors.shape[1]:
                raise EmbeddingError('Embedding API 向量维度发生变化，请核对模型并重建独立索引')
            self._dimension = vectors.shape[1]
        return vectors

    def get_sentence_embedding_dimension(self):
        if self._dimension is None:
            self.encode_documents(['Embedding dimension check.'])
        return self._dimension

    def encode_documents(self, texts, **kwargs):
        return self.encode(texts, **kwargs)

    def encode_query(self, query):
        instruction = self.config.instruction.strip()
        text = f'Instruct: {instruction}\nQuery: {query}' if instruction else query
        return self.encode([text])[0]

    def encode(self, texts, *, normalize_embeddings=True, batch_size=None, show_progress_bar=False):
        texts = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmbeddingError('Embedding 输入必须为非空字符串')
        if not texts:
            return np.empty((0, self._dimension or 0), dtype=np.float32)
        size = min(batch_size or self.config.batch_size, self.config.batch_size)
        if not 1 <= size <= 64:
            raise EmbeddingError('Embedding 批量大小不合法')
        chunks = [self._request(texts[start:start + size]) for start in range(0, len(texts), size)]
        values = np.concatenate(chunks)
        if normalize_embeddings:
            values = (values.astype(np.float64) / np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)).astype(np.float32)
        return values


def check_collection(description, model):
    """Even equal dimensions cannot make old BGE vectors compatible with Qwen."""
    if not isinstance(model, APIEmbedding):
        return  # Explicitly injected test/verification embeddings have their own schema checks.
    try:
        metadata = json.loads(description.get('description') or '{}')
    except (ValueError, TypeError):
        metadata = {}
    manifest = metadata.get('embedding', {})
    if not isinstance(manifest, dict) or manifest.get('fingerprint') != model.fingerprint:
        raise EmbeddingError('当前索引与 Qwen Embedding 配置不匹配，请先在独立新集合重建索引；禁止混用旧模型向量')
    dimension = model.embedding_dimension
    if dimension is not None:
        for field in description.get('fields', []):
            if field.get('name', field.get('field_name')) == 'dense':
                existing = field.get('params', {}).get('dim')
                if existing is not None and int(existing) != dimension:
                    raise EmbeddingError('Embedding API 向量维度与当前索引不同，请核对模型并重建独立索引')
