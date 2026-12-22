"""Opt-in configured API smoke test using only synthetic, non-user documents."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rag_core as core
from conversation import query_model, rewrite_query
from evaluation import answer_metrics


def main():
    report = {'kind': 'synthetic-public-text-model-smoke', 'model': os.getenv('LLM_MODEL')}
    try:
        model = query_model(mode='auto')

        class ModelProbe:
            def with_structured_output(self, schema, **kwargs):
                try:
                    runnable = model.with_structured_output(schema, **kwargs)
                except Exception as exc:
                    record_error(exc)
                    raise

                class Runner:
                    def invoke(self, messages):
                        try:
                            return runnable.invoke(messages)
                        except Exception as exc:
                            record_error(exc)
                            raise
                return Runner()

        def record_error(exc):
            message = str(exc)
            key = os.getenv('LLM_API_KEY', '').strip()
            if key:
                message = message.replace(key, '[redacted]')
            report['rewrite_error'] = {'type': type(exc).__name__, 'message': message[:800],
                                       'status_code': getattr(exc, 'status_code', None)}

        resolved = rewrite_query('那它使用什么相似度指标？',
                                 [{'role': 'user', 'content': 'Milvus 如何检索向量？'}],
                                 model=ModelProbe(), mode='auto')
        report['retrieval_query'] = resolved.query
        report['rewrite_reason'] = resolved.reason
        report['model_rewrite_ok'] = resolved.reason == '根据最近对话改写' and 'milvus' in resolved.query.lower()
        hits = [{'source': 'verification.md', 'page': 0,
                 'text': 'Milvus 是向量数据库。本验证材料中的向量检索使用 COSINE 相似度指标。'}]
        answer = core.generate_answer('本验证材料中 Milvus 使用什么相似度指标？', hits)
        report['answer'] = answer
        report['metrics'] = answer_metrics(answer, hits, ['COSINE'])
        report['ok'] = (report['model_rewrite_ok'] and report['metrics']['keyword_coverage'] == 1
                        and report['metrics']['citation_validity'] == 1)
    except Exception as exc:
        # Do not include HTTP headers, credentials, or full request objects in reports.
        report.update(ok=False, error_type=type(exc).__name__, status_code=getattr(exc, 'status_code', None))
    output = core.ROOT / 'artifacts/model_smoke.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
