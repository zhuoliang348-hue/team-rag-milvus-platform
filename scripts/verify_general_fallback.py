"""Small real-provider smoke using public synthetic questions, never private files."""
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / '.env')
from async_pipeline import pipeline
from general_fallback import DISCLAIMER
from observability import trace_request
from quality import QualityConfig


async def main():
    rows = []
    for name, hits in [('no_hits', []), ('irrelevant', [
        {'source': 'public-synthetic.md', 'page': 0, 'text': '本合成资料只说明会议室的墙面是白色。'}])]:
        events = []
        async def emit(kind, value):
            if kind == 'delta':
                events.append(value)
        with trace_request() as trace:
            result = await pipeline('请用两句话解释二分查找的基本原理。', retriever=lambda *a, **kw: hits,
                history=[], mode='bm25', k=4, rerank=False, emit=emit,
                config=QualityConfig(mode='off', max_retries=0), allow_general_fallback=True)
            assert result['answer_origin'] == 'model_general' and result['sources'] == []
            assert result['answer'].startswith(DISCLAIMER)
            assert ''.join(events).strip() == result['answer'].strip()
            assert '二分' in result['answer'] and len(events) > 1
            rows.append({'case': name, 'answer': result['answer'], 'origin': result['answer_origin'],
                'quality': result['quality'], 'fallback_reason': result['fallback_reason'],
                'trace': trace.export(), 'delta_count': len(events)})
        print(name + ': real model fallback and labelled streaming verified.', flush=True)
    output = ROOT / 'artifacts/general-fallback'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'llm-smoke.json').write_text(json.dumps({'passed': True, 'scope': 'public synthetic only',
        'cases': rows}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    asyncio.run(main())
