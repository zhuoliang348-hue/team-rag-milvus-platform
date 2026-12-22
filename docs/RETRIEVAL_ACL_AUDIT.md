# 检索评测与权限性能：审计及使用

审计对象为项目外层的《02-团队知识库-检索评测与权限性能.md》。本轮采纳“先测量、再决定优化”，不改现有问答策略默认值。运行结果见 `artifacts/retrieval-acl-audit/REPORT.md`。

## 审计结论

| 意见 | 结论与落实 |
|---|---|
| 真实 Embedding 比较 BM25 / Dense / RRF / RRF+重排 | 采纳。新增独立开发基准；Qwen 使用实际接口，重排使用已配置的真实模型；禁止模拟模型混入成绩。 |
| 调用现有业务评测服务，分页及分两批比较 | 采纳。保留每批最多3策略、每页20题、每集100题。A/B/C和C/D执行，重复C只作一致性检查。 |
| 用文档、版本、页码、引文核对 | 采纳并修复现有缺陷：版本化题的排名改用文档/版本ID；保留旧无ID题集的文件名兼容口径。文档命中与逐字证据命中分开。 |
| 约120题及固定题型配比 | 调整为目标规模。当前60题均待人工批准；不自动通过，不为凑数生成业务成绩。人工不足时可完成工具、公开合成开发对照和权限测试。 |
| 各页结果聚合后算P95与门槛 | 采纳。逐题核对遗漏、重复、数据集哈希、集合与权限指纹；按完整数据集/划分重算门槛。 |
| 重排与基线使用同一候选预算 | 采纳。四策略固定top_k=10、recall_k=20、rerank_k=20。默认重排12与融合20的差异不能直接用于本轮公平对照。开发脚本另检查C/D完整候选身份一致。 |
| 1万/5万/10万片段、并发1/5/10/20 | 作为可选阶梯。先按当前磁盘和内存完成低档，不能承诺笔记本能跑完全部规模。短时闭环微基准不等同持续压测或容量认证。 |
| 测出瓶颈再改SQL、快照或过滤表达式 | 采纳。增加无原文/身份的数值追踪；没有稳定对照收益，不改变权限过滤、快照或缓存隔离。 |
| 撤权/版本/旧Worker/流式回归 | 采纳并复用现有测试；补上缓存预热撤权、同步点控制的检索中撤权和批量评测回归。已发送的流式文本无法撤回。 |
| 生成和拒答验证 | 在真实问答/审核功能回归基础上保留业务阶段入口。人工标签不足前不输出正式误拒答、正确拒答或业务正确率；不得把检索空结果率当成拒答率。 |

## 三种运行方式

在项目根目录运行，使用现有 `.venv`。不需要安装新业务依赖。

### 1. 人工批准后的正式数据集

在“质量评测”中核对参考答案、文档版本、页码、引文、group与题目类型，再逐题批准。一个证据家族、同义题和多轮题必须同group；跨文档关联的家族也要归并。多个数据集不能把同一证据文档分到不同group。

```powershell
Set-Location 'D:\RAG-Milvus-Pro-Advanced\RAG-Milvus-Pro-Advanced'
# 使用当前有权限的编辑者令牌；请勿把真实令牌写进脚本或报告
$secret = Read-Host '编辑者访问令牌' -AsSecureString
$env:RAG_BENCH_TOKEN = [System.Net.NetworkCredential]::new('', $secret).Password
& .\.venv\Scripts\python.exe -B scripts\compare_retrieval.py `
  --kb-id 知识库ID --dataset-id 标注集ID --split calibration
Remove-Item Env:RAG_BENCH_TOKEN
```

可重复指定 `--dataset-id`，每个数据集/划分独立汇总和判定，不合并成一个不明口径的总分。留出集使用 `--split holdout`，调参结束后才运行。遇到服务限流会按原限流规则等待重试，不放宽生产限流。

默认不生成回答。经审核并冻结标签后可加 `--answers`，调用现有在线问答流水线，需要 `knowledge:ask` 权限且增加模型费用。四组使用相同生成与审核配置；正式选型还需人工抽查答案和引用。脚本输出包含授权题目和引文，应按原资料权限保存。

### 2. 公开合成资料的真实模型开发对照

```powershell
$env:HF_HOME = Join-Path $PWD '.service\models\huggingface'
& .\.venv\Scripts\python.exe -B scripts\benchmark_retrieval.py --limit 24
```

只接受仓库公开合成样例与脚本内合成资料，不读取私有文档。使用实际Qwen API，首次重排需要下载已配置的 `BAAI/bge-reranker-base`（约1.11GB权重），缓存留在D盘。加载/预热不计入逐题延迟，检索结果缓存关闭，Dense/C/D每题真实调用Embedding。

独立临时SQLite数据库、组织、用户、知识库和 `rag_audit_eval_<UUID>` 集合；结束自动清理。本轮固定轻量350字符/60重叠分块及短表格单片段，避免把解析差异混入策略比较。这不是正式库Docling效果复测，也不是人工批准的业务成绩。样例含表格、跨文档、多轮、同义问法、失效旧版、资料缺失与无权访问；权限负例不标正例证据。输出原始逐题结果和源文件哈希，不自动批准任何题目。

### 3. 权限性能微基准

先启动原Milvus依赖，再启动项目自带的独立验证PostgreSQL：

```powershell
& .\.venv\Scripts\python.exe scripts\verify_service.py start
& .\.venv\Scripts\python.exe -B scripts\benchmark_acl.py --postgres `
  --documents 1000 --chunks 10000 --visible 0 10 100 500 1000 `
  --concurrency 1 5 --requests 8 --rounds 3
& .\.venv\Scripts\python.exe scripts\verify_service.py stop
```

只使用带验证标签的PostgreSQL容器和随机schema，不读取生产数据库。每个向量规模创建独立 `rag_audit_acl_<UUID>`，测试结束自动清理该集合及schema；停止命令只清理验证容器。不要用Milvus控制台按前缀批量删除集合。异常结束时先确认脚本已经退出，再根据报告中的完整UUID核对其归属。

该基准使用2560维预计算合成常量向量，BM25路径，不调用外部Embedding或LLM，不计入质量成绩。分别改变授权范围、向量规模和并发，采用每轮预热、固定请求数的闭环模型；cold只表示结果缓存禁用。相同授权档位热缓存仍重新计算两次权限快照。

请求直接调用 `Service.search`，使用预先确认的合成Actor；不包含HTTP鉴权与登录令牌链的检查耗时。完整权限链另由服务/MCP/会话回归覆盖，不能用此微基准代替HTTP端到端压测。

并发参数表示同一个合成reader的同时请求，热缓存共享该用户的键；不代表5个或20个独立登录用户。跨用户缓存隔离由权限回归检查，多身份持续负载需要另行测试。

可在资源允许时改 `--chunks 10000 50000 100000 --concurrency 1 5 10 20`，脚本先检查磁盘下限；这是资源预检，不是内存容量保证。按逐题记录重算吞吐与P50/P95，阶段P95不可直接相加。SQL执行耗时不含连接池等待；CPU/RSS、持续负载、HTTP和全链路生成尚需专项负载测试，不用零值代替未测数据。

## 指标及选型

- 截取前5/10个返回片段后，对`document_id/version_id`去重计算文档排名；重复片段不会提高文档召回。
- `document_recall_at_5`、`mrr_at_10`、`ndcg_at_10`计算文档命中；`evidence_recall`和`evidence_complete`另检查每条证据的文档、版本、页码及逐字引文。top_k不足时不冒充@5/@10。
- 无答案题不计正例召回；检索误召回单列，不推导成生成错误。失败数量单列，任何执行错误都会阻止正式门槛通过。
- 正式参考门槛：完整划分至少20题、证据召回至少0.9；生成时误拒答至多0.05、正确拒答至少0.9，两类缺样本时门槛不通过。达到门槛不表示优于基线。
- 当前不自动选择最优策略、修改提示词或让Agent读取反馈自学习。对照无稳定收益时保持现有默认设置。

## 回归与演示

```powershell
& .\.venv\Scripts\python.exe -B -m unittest tests.test_retrieval_audit tests.test_rag_core -v
# 完整默认测试不会访问业务数据库
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -q
```

现场演示：在“检索调试”展示同一问题的BM25、Dense、融合和重排证据；仅向读者共享一份合成文档，读者连续问两次预热缓存；管理员撤回文档权限，读者在原会话追问，检查答案/引用/历史不会继续返回已撤回资料。自动回归含可控同步点：检索拿到旧候选后撤权，再释放返回，必须拒绝本次结果。流式场景只承诺后续输出与历史检查，不能撤回此前已发出的文字。

本轮保留原镜像 `rag-team-service:pre-retrieval-audit-20261216`，代码备份在 `backups/retrieval-acl-before-20261216`。本轮无数据库结构、正式索引或模型配置迁移，回退时将该镜像重新标记为 `rag-team-service:local`，按原Compose命令重新创建api/worker/chat-worker/web即可；请勿恢复旧业务数据库来回退评测代码。
