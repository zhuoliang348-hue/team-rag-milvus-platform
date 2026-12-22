# 第一阶段：检索、证据检查与评测

日期：2026-11-18。该阶段沿用现有 Milvus、PostgreSQL、HTTP 服务、MCP 和网页入口，不迁移原知识库。

## 问答流程

标准问答：近期对话改写 → 召回 → 去重 → 可选 CrossEncoder 重排 → 最终片段 → 证据充分性审核 → 生成 → 引用及证据核对。

- 独立控制 `recall_k`（默认20）、`rerank_k`（默认12）和最终 `top_k`（原界面/接口参数，默认4）。每路混合检索召回及融合使用 recall_k，重排只处理前 rerank_k 个去重候选，最后返回 top_k。
- 证据不足时，审核器可以提出一个保持原意的检索问题，最多再检索一次。再次查询仍经过服务端身份、组织、知识库、文档版本过滤与结果复核。
- 重试预算决定是否允许开始下一次查询，并非整个请求的硬超时。审核单次模型请求设置12秒、无SDK重试，团队问答仍受接口120秒总超时控制。
- 证据仍不足时返回固定拒答，不调用答案生成；审核服务故障返回“校验暂不可用”，不会算作正确拒答。
- 生成后检查引用存在、编号范围、审核给出的摘录是否逐字存在于相同片段，以及模型判断的事实支撑。失败时隐藏原草稿，返回检查未通过提示。
- 标准问答送去审核和生成的原文摘录均最多1400字符，防止用未向生成模型展示的尾部文本证明回答。

Agent 继续按需使用计算、偏好和认证 MCP 工具。知识类结果在最终返回前进入同一证据检查，可进行一次受权限约束的补检索；纯计算或偏好操作不触发知识拒答。被替换的回答会更新 checkpoint，避免未通过审核的草稿成为后续对话的助手回答。Agent 的初次模型/工具调用发生在最终检查前，因此通常有额外开销。

所有团队回答保留原有最终授权快照复核；两次查询之间撤回授权时，本轮结果丢弃。此阶段没有添加跨用户答案缓存。

## 配置和使用

默认启用分阶段检索和追踪，保留原回答方式。合成对照没有证明总体质量提升，强校验增加等待并出现1条误拒答，因此暂不默认开启。若希望启用强校验，在现有 `.env` 添加以下内容，无须修改已有账号或重新导入文档：

```dotenv
RAG_QUALITY_MODE=guarded
RAG_RECALL_K=20
RAG_RERANK_K=12
RAG_MAX_RETRIES=1
RAG_RETRY_BUDGET_SECONDS=20
```

`guarded` 需要已配置聊天模型，通常额外增加证据审核与答案审核两次调用；无答案问题可能额外重检索和再审核。缺少模型配置时仍可上传、入库和检索，强校验问答会报告校验不可用。默认 `RAG_QUALITY_MODE=off` 使用未经完整证据检查的回答，并在状态中明确标记 unverified。若要同时恢复原来的小候选池，可再将 `RAG_RECALL_K` 和 `RAG_RERANK_K` 设置为最终 top_k。重排序仍由原来的开关控制。

2026-11-22：团队版问答页新增“启用证据审核”，开启即发送本轮 `quality_mode=guarded`，关闭发送 `off`，无需修改环境变量或重启。同步 `/threads/{id}/messages` 与后台任务 `/threads/{id}/runs` 均支持该可选字段；省略或为 `null` 时沿用上述服务默认值。覆盖使用独立配置副本，不修改共享的服务配置。“允许通用知识补充”只控制资料不足后的处理，不代替完整审核。

更新后重启后端和网页进程，命令与原启动方式一致：

```powershell
& .\.venv\Scripts\python.exe -m uvicorn rag_service.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
& .\.venv\Scripts\python.exe -m streamlit run service_web.py --server.address 127.0.0.1 --server.port 8502
```

在两个终端分别运行。原后台入库 worker 按既有启动方式保留。

网页回答下增加“本轮质量与耗时”。状态分为：answered、refused、rejected、unavailable、unverified。链路记录包含 trace_id、步骤状态/耗时、片段数量、模型输入输出 token 与缓存命中 token；不记录提示原文、原始异常、密钥或访问令牌。问答历史、来源和评测报告仍包含原文，并继续受现有权限保护。嵌套步骤的耗时有重叠，不能直接相加。

`POST /search` 可选接收 recall_k 和 rerank_k，并返回 trace。客户端不能通过请求关闭质量检查。`POST /threads/{id}/messages` 保持原参数。

## 评测

`evals/phase1/cases.jsonl` 包含100题，配套 `corpus/` 中21份公开合成文本。20个主题各包含事实、改述、追问、跨文档、无答案五种问题形式，按主题分成50题开发集与50题测试集。标签复核将两条材料不足的追问/解释问题修订为无答案，因此共78条可回答、22条无答案。

该集合由助手编写，共享问题模板，只适合作为工程验收基线。不能代表实际用户资料，也不能当作独立公开排名或人工评测。权限、版本切换、撤销和越权在服务回归中另外验证。

```powershell
# 当前已有知识库上的检索评测；样例文档名需要与你导入的资料一致。
& .\.venv\Scripts\python.exe rag.py evaluate --mode bm25
# 问答、在线检查以及额外的参考答案评审。
& .\.venv\Scripts\python.exe rag.py evaluate --dataset 你的标注集.jsonl --answers --judge-answers
# 使用已有 Milvus 创建唯一临时集合，自动导入合成资料并在结束后清理。
& .\.venv\Scripts\python.exe scripts\benchmark_phase1.py --answers --review --workers 4 --output artifacts\phase1\comparison.json
```

第三条命令进行真实模型调用。只发送配套公开合成资料；不读取或修改用户原文档。使用固定测试向量建表，实际只检索 BM25，因此不能用此结果宣称 Embedding 或 Hybrid 的质量提高。

报告包含召回、排序、无答案误召回、引用编号、关键词、正确/错误拒答、检查失败、按主题类型和开发/测试分组结果，以及总延迟P50/P95与token用量。当前没有流式输出，未测首字时间；token不自动折算费用。

拒答有两套统计：`correct_refusal/false_refusal` 为关键词近似；`judged_correct_refusal/judged_false_refusal` 为额外模型评审。无答案题的正确处理要求参考结论匹配且不存在模型判定的不支持声明，避免将模型对“拒答”一词的不同理解直接作为结果。额外评审还给出 reference_coverage 和声明级 faithfulness。它使用参考答案核对核心问题，以检索材料核对事实，而不把参考答案当作生成证据。评审调用单独记录 review_trace，在线耗时与评审开销分开统计。模型评分有偏差，同一供应商模型可能存在相关性，业务验收仍需人工抽样核对。

CLI 可设置 `--min-recall`、`--min-correct-refusal`、`--max-false-refusal`、`--max-p95-ms`。启用 `--judge-answers` 后拒答门槛使用模型评审指标；指标缺失或任何题出错都不算通过。不要在测试集上反复调整门槛。

团队网页评测仍限制每次20题，可选择额外参考答案评审，上传集需包含 reference_answer。100题完整对照通过脚本运行，避免一次长期占用网页请求。

## 结果位置与边界

最终对照和验证记录见 `artifacts/phase1/` 与 `docs/VERIFICATION.md`。初始 model-smoke.json 为网络受限失败尝试；model-smoke-network.json 为连通后的五题检查。answer-comparison.json 是初版审核与旧标签的调试记录。最终结论应使用 final-comparison.json，不混用旧结果。

审核能检查引用范围与摘录真实存在；语义是否充分仍依赖模型。它不能保证材料本身正确、不能保证所有幻觉被拦截，也不代表更高并发或生产负载已验收。显式开启强校验会增加模型调用与等待；可通过配置回退。CLI evaluate 默认使用 guarded 评测，与服务端默认模式分开，可用 --quality off 对照。

下一阶段方案见 [文档解析与分块](PHASE2_PLAN.md)。
