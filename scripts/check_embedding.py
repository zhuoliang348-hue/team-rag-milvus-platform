"""Safe API check: public synthetic inputs; prints no key, vectors or private text."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT / '.env')
from embedding_api import APIEmbedding, EmbeddingError
from observability import trace_request


def main():
    started = time.perf_counter()
    try:
        model = APIEmbedding()
        with trace_request() as trace:
            documents = model.encode_documents(['同济大学位于上海市。', '二分查找适用于有序序列。'])
            query = model.encode_query('同济大学在哪个城市？')
            scores = (documents @ query).tolist()
            assert scores[0] > scores[1], '公开示例检索排序未通过，请检查模型服务'
            report = {'passed': True, 'scope': 'public synthetic text only', 'embedding': model.manifest(),
                      'dimension': model.get_sentence_embedding_dimension(), 'ranking_verified': True,
                      'duration_ms': round((time.perf_counter() - started) * 1000, 2), 'trace': trace.export()}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (EmbeddingError, AssertionError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
