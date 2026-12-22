"""One synthetic public-document answer through the configured async provider."""
import asyncio
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / '.env')

from async_pipeline import pipeline
from quality import QualityConfig
from observability import trace_request


async def main():
    if not os.getenv('LLM_API_KEY', '').strip():
        print('SKIPPED: no configured provider key')
        return
    events = []
    hits = [{'source': 'public-synthetic.md', 'page': 0, 'text': '本合成样例使用Milvus保存向量，PostgreSQL保存账号和文档权限。'}]
    async def emit(kind, value):
        # Only timing and event length; no credentials or private corpus.
        events.append({'kind': kind, 'ms': round((time.perf_counter()-started)*1000, 2),
                       'length': len(value) if isinstance(value, str) else None})
    started = time.perf_counter()
    with trace_request() as trace:
        result = await pipeline('本样例使用什么数据库分别保存向量和权限？', retriever=lambda *_, **__: hits,
            history=[], mode='bm25', k=4, rerank=False, config=QualityConfig(mode='off'), emit=emit)
        report = {'scope': 'public synthetic text only', 'answer': result['answer'],
                  'trace': trace.export(), 'route': result['model_route'], 'events': events}
    assert 'Milvus' in result['answer'] and 'PostgreSQL' in result['answer']
    assert len([e for e in events if e['kind'] == 'delta']) > 1
    (ROOT / 'artifacts/phase3/llm-stream.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Configured async provider: answer and multiple real deltas verified.')


if __name__ == '__main__':
    asyncio.run(main())
