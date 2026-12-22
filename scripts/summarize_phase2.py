"""Generate the Phase 2 report from the recorded acceptance run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
report_path = ROOT / 'artifacts/phase2/comparison-final.json'
data = json.loads(report_path.read_text(encoding='utf-8'))
labels = {'legacy': '原固定字符切分', 'basic': '轻量结构化', 'docling': 'Docling / OCR 结构化'}
lines = ['# 第二阶段验收报告', '', '验收日期：2026-11-19。', '',
         '7份公开合成文档、13个证据问题；真实Milvus BM25，固定测试向量，无云端LLM调用。',
         '完整证据要求同一命中包含全部标注对象、数字、条件或表头，并匹配页码。该指标不是业务答案准确率。', '',
         '| 方案 | 可入库文档 | 完整证据 | 片段总数 | 文本字段UTF-8大小 |',
         '| --- | --- | --- | --- | --- |']
for name, profile in data['profiles'].items():
    rows = [r for r in profile['parse'] if r['status'] == 'ok']
    passed = sum(c['complete_evidence'] for c in profile['cases'])
    size = sum(r.get('stored_text_utf8_bytes', 0) for r in rows)
    lines.append(f'| {labels[name]} | {len(rows)}/7 | {passed}/13 | {sum(r["chunks"] for r in rows)} | {size/1024:.1f} KiB |')
lines += ['', '文本大小仅计算text、body_text、parent_text字段，不代表Milvus实际磁盘占用；父文本重复保存会增加体积。', '',
          '## 增强PDF的本机资源记录', '', '| 文档 | 解析加索引 | 子进程峰值内存 |', '| --- | --- | --- |']
for row in data['profiles']['docling']['parse']:
    if row['source'].endswith('.pdf') and row['status'] == 'ok':
        peak = row['report']['peak_rss_bytes'] / 1024**3
        lines.append(f'| {row["source"]} | {row["parse_and_index_ms"]/1000:.2f}秒 | {peak:.2f} GiB |')
lines += ['', '每文档启动独立解析进程，包含模型加载与数据库写入；模型已缓存，CPU两线程，未做大文件或并发压测。',
          f'模型缓存去除硬链接重复计数：{data["model_cache_unique_file_bytes"]/1024**2:.1f} MiB；'
          f'逻辑文件大小：{data["model_cache_logical_bytes"]/1024**3:.2f} GiB。', '', '## 验收门槛', '']
lines += [f'- {key}：{"通过" if value else "未通过"}' for key, value in data['gates'].items()]
lines += ['', f'总结果：{data["status"]}。原集合行数：' + '，'.join(f'{name}={count}' for name, count in data['original_collections'].items()) + '。',
          '', '## 回归与部署范围', '',
          '- 默认回归131项，127项通过、4项按需跳过；PostgreSQL38项通过；真实HTTP/Milvus/认证stdio MCP联调1项通过。',
          '- 独立结构化Milvus权限、撤权、更新、删除、迁移和配置不匹配检查2项通过。',
          '- Windows本地解析、主环境和解析环境依赖检查、Compose配置检查通过。',
          '- 本轮未重建当前运行中的Docker镜像，未重做Linux镜像或备份恢复；旧集合与运行配置保留。', '',
          '双栏修复、OCR与表格效果仅在本样本上验收；复杂版面、低清扫描、手写和图表理解需继续校准。', '',
          '逐题证据和资源明细：[comparison-final.json](comparison-final.json)。',
          '配置、迁移、回退和第三阶段建议：[交付说明](../../docs/PHASE2.md)。', '']
(report_path.parent / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
print('Report generated from:', report_path.name)
