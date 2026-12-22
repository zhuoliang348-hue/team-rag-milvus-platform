"""Recompute documented scoring from stored model outputs; no new API calls."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag_core import ROOT
from scripts.benchmark_phase1 import summarize


def main():
    folder = ROOT / 'artifacts/phase1'
    path = folder / 'final-comparison.json'
    raw = folder / 'final-comparison-raw.json'
    current = json.loads(path.read_text(encoding='utf-8'))
    if not current.get('scoring_revision'):
        captured = path.read_bytes()
        if raw.exists() and raw.read_bytes() != captured:
            previous = raw.read_bytes()
            (folder / ('final-comparison-raw-' + hashlib.sha256(previous).hexdigest()[:12] + '.json')).write_bytes(previous)
        raw.write_bytes(captured)
    elif not raw.exists() or hashlib.sha256(raw.read_bytes()).hexdigest() != current.get('raw_capture_sha256'):
        raise ValueError('Raw capture missing or changed; refusing to reuse stale output')
    report = json.loads(raw.read_text(encoding='utf-8'))
    for arm in ('baseline', 'guarded'):
        rows = report[arm]['cases']
        for row in rows:
            review = row.get('answer_review')
            if review and not row['expected_sources']:
                # A model may call "I don't know" a valid answer rather than a
                # refusal. Correct negative handling requires reference match
                # AND no unsupported claims, independent of that word choice.
                row['metrics']['judged_correct_refusal'] = float(review['reference_covered'] and
                    review['supported_claims'] == review['total_claims'])
            if row.get('quality', {}).get('status') == 'unverified':
                row['metrics']['evidence_check_pass'] = None
        report[arm] = summarize(rows, True, arm)
    report['scoring_revision'] = 'reference-aware-refusal-v2'
    report['raw_capture_file'] = raw.name
    report['raw_capture_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
    report['capture_source_sha256'] = report.pop('source_sha256')
    report['source_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in report['capture_source_sha256']}
    report['notes'].append('拒答评分v2：无答案题需参考结论匹配且无不支持声明；保留原始模型判断与原报告，未重跑或改写模型输出。')
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    base, after = report['baseline'], report['guarded']
    def pct(value):
        return '—' if value is None else f'{value:.2%}'
    lines = ['# 第一阶段对照报告', '', '日期：2026-11-18。100题公开合成样例；真实Milvus BM25和已配置DeepSeek接口。', '',
             '| 指标 | 原流程对照 | 新增证据检查 |', '|---|---:|---:|']
    for key, label in [('recall', '文档召回率'), ('judged_correct_refusal', '无答案正确处理（模型评审）'),
                       ('judged_false_refusal', '可回答问题误拒答（模型评审）'), ('reference_coverage', '参考结论覆盖（模型评审）'),
                       ('faithfulness', '声明支撑估计（模型评审）')]:
        lines.append(f'| {label} | {pct(base["metrics"].get(key))} | {pct(after["metrics"].get(key))} |')
    for key, label in [('latency_p50_ms', '在线耗时P50'), ('latency_p95_ms', '在线耗时P95')]:
        lines.append(f'| {label} | {base["performance"][key]/1000:.2f}秒 | {after["performance"][key]/1000:.2f}秒 |')
    lines.extend(['', f'两组错误数：{base["error_count"]}/{after["error_count"]}。原集合元数据未改变：{report["original_collection_unchanged"]}；临时集合已清理：{report["fixture_collection_removed"]}。', '',
        '此次小样本未证明总体回答质量提升。新增检查提供了可执行的证据/引用门控与拒答行为，但仍有误拒答，且耗时和token用量增加。',
        '部署选择：分阶段检索和追踪默认生效；强校验以RAG_QUALITY_MODE=guarded显式开启，默认保持原回答行为，待真实业务语料校准后再决定全面启用。',
        '模型评分不是人工正确率，使用同一供应商模型评审存在相关性；规则拒答统计仅供参考。两组关键词、引用检查与模型评分的含义不能混用。',
        '样例共享模板，两条标签在初轮检查后修正；开发/测试按主题划分，不能视为未被审阅的独立盲测。没有进行业务真实语料验收、稠密/Hybrid质量比较或生产并发压测。', '',
        '原始模型输出保存在final-comparison-raw.json；final-comparison.json依据相同输出重算明确的拒答口径，附原始报告及代码哈希，未挑选或改写回答。',
        '完整分组结果、每题输出、步骤耗时、在线token及离线评审token分别见JSON。'])
    (folder / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({arm: {'metrics': report[arm]['metrics'], 'performance': report[arm]['performance']}
                      for arm in ('baseline', 'guarded')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
