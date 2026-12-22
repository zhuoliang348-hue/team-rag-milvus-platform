# 第三阶段：业务评测、入库提速与可停止的问答

本阶段先以项目技术文档为业务范围。功能实现和工程验收不等于真实业务准确率达标：候选题全部待人工审核，正式成绩只包含人工确认的题目。

## 使用入口

1. 登录 Web，选择存放技术文档的知识库。编辑者/管理员进入“质量评测”，点击“从已入库技术文档生成待审核候选题”。普通读者保留原有自测入口。
2. 按题核对问题、参考答案、文档 ID、版本 ID、页码和逐字引用。TXT/MD 页码为 0；PDF 是原文件页码。将自动摘录改成自己的参考答案，再勾选审核通过并保存。
3. 先在“校准调参”组比较 BM25、混合检索、混合检索加重排；需要时比较证据检查 off/guarded。使用同一组人工题做对照。
4. 固定策略与门槛后再检查“留出验证”组。同一文档及其改写问题使用同一个 group，跨文档同一资料家族也应人工统一 group。不要通过改 group 挑选成绩。
5. 每批最多 20 道审核题，可分批运行。报告记录批次范围、标注修订、数据摘要、当前集合、权限/版本快照、各策略配置、逐题证据、错误、耗时、模型用量与质量门槛。不能将某一批的成绩当作整个标注集成绩。

标注集按创建者隔离，操作需要知识库编辑权限。证据保存前检查当前可读版本、页码和原文；更新或撤权后旧标注不再计分，需重新生成/核对。审核人、通过题号、修订号记录在审计中。报告保留 30 天，下载仍核对当前权限和文档快照。

默认门槛：每批至少 20 题、无执行错误、版本化证据召回率至少 90%；生成回答时另要求误拒答不超过 5%、正确拒答至少 90%。缺少正例或无答案样本会使相应门槛不通过。门槛只是初始配置，可通过 API 在校准集调整，不能自动证明业务可用。模型参考答案评审有额外调用成本，也不能代替人工复核。

## 入库如何加速

- Docling 使用隔离的常驻子进程，同一 OCR 配置复用 DocumentConverter 与模型；默认一个 worker 同时处理一个文件。
- 最多处理 20 个任务后回收进程；解析超时、失败或 RSS 超过 2200 MB 时终止并重建。仍保留文档页数、大小、OCR 完整性和发布前校验。内存按周期检查，不是操作系统级瞬时硬配额；容器总内存限制仍负责最后保护。
- Docling 原生进度回调提供阶段与已处理页数。页面只在获得真实页数时显示页进度，并注明它不是整个入库任务完成比例；向量阶段按已写入片段显示。
- 原文件旁的私有版本目录缓存解析块、分块结果和向量。组织/知识库/文档/版本、文件摘要、标题、pipeline_id、模型标识、维度等参与缓存签名，不做跨用户内容缓存。修改配置或版本使旧缓存不命中，删除文档的任务清理派生缓存。
- 缓存不参与权限判断；查询仍使用元数据数据库的当前版本、run 和授权过滤。备份保留原文件，排除可重建缓存。

参数可放入 `.service.env`（Compose）或运行环境：

```dotenv
RAG_PARSER_MAX_JOBS=20
RAG_PARSER_MAX_RSS_MB=2200
RAG_INGEST_CACHE=1
```

Docling 环境仍按[第二阶段说明](PHASE2.md)安装/启用。本次加速不改变分块算法或 pipeline_id，不要求为了缓存重建集合；开启结构化索引仍需独立新集合，禁止直接覆盖旧集合。当前部署使用哪个解析方案，以实际 SERVICE_INDEX_PROFILE/RAG_PARSER_BACKEND 为准。

## 流式回答、取消与模型

标准问答使用模型真实异步流输出，页面每秒拉取一次最新文本；API 也提供认证 SSE。严格证据检查模式先缓冲草稿，只有核对完成后展示答案，避免把被拒绝的草稿提前暴露。

工具助手显示执行阶段，最终答案在工具执行/证据检查结束后展示；工具中间内容不直接作为逐字答案发送。取消会中断模型异步连接，撤销临时 MCP 凭证，丢弃未完成工具检查点，并释放会话占用；取消的回答不进入正常对话记忆。已经完成的偏好写入等工具副作用不自动回滚。

CPU 检索或兼容的同步扩展无法被 Python 强行杀死。取消时保留任务/会话占用，等待该有界工作实际停止后再释放，避免后台仍运行却继续接单。进程异常退出的旧任务经过心跳失效检查标记为中断；同一会话只运行一轮问答。

新接口：

| 操作 | 地址 |
| --- | --- |
| 创建回答任务 | POST /threads/{id}/runs，提供 Idempotency-Key |
| 当前任务列表 | GET /threads/{id}/runs |
| 最新状态/文本 | GET /chat-runs/{id} |
| 认证事件流 | GET /chat-runs/{id}/events |
| 请求停止 | POST /chat-runs/{id}/cancel |

所有接口使用 Authorization Bearer，不把登录凭据放在 URL。相同用户、相同幂等标识和内容重试返回原任务；内容、资料版本改变后需新标识。取消后若再次提问，也要使用新标识。事件流断开不会自动取消任务，支持页面刷新后重新连接；明确停止请调用 cancel。原同步 `/messages` 接口保留兼容。

可选模型分流，均使用现有提供商和密钥：

```dotenv
LLM_MODEL=你的默认模型
LLM_FAST_MODEL=可选的快速模型
LLM_STRONG_MODEL=可选的推理模型
LLM_INPUT_TOKEN_BUDGET=16000
LLM_MAX_OUTPUT_TOKENS=2048
```

改写/路由优先 fast，简短资料问答优先 fast；复杂比较、工具助手、证据审核优先 strong；未配置时使用默认模型。不会仅因资料不足就反复升级模型。输入预算是本地近似 Token 估计，先减少较早历史，当前问题与本轮证据保留；材料本身过大则提示缩小范围。工具上下文超预算时停止本轮，避免无界累积。

追踪包含实际选用模型、首 Token 耗时、总耗时、阶段耗时、供应商返回的输入/输出/缓存 Token。首 Token 是模型开始输出的时间；严格校验下并不等于用户可见时间。缺少用量时标记 unknown。费用必须自行配置有日期的价格：

```dotenv
LLM_PRICES_JSON={"模型名称":{"input_per_million":1,"output_per_million":2,"currency":"CNY","as_of":"YYYY-MM-DD"}}
```

示例数值不代表实际报价。未配置价格、模型名无法匹配、调用缺少用量时，费用显示 unknown，不伪装为免费或精确账单。

## 启动、更新与回退

现有 Docker 部署更新前先备份，使用新代码构建后运行 db-init，完成元数据 schema 1 → 2 的增量迁移，再启动 API/worker/Web。只增加三张表，不改原文档、用户或向量集合。

```powershell
cd D:\RAG-Milvus-Pro-Advanced\RAG-Milvus-Pro-Advanced
& .\.venv\Scripts\python.exe scripts\service_backup.py backup
docker compose --env-file .service.env -f compose.service.yaml build
docker compose --env-file .service.env -f compose.service.yaml up -d db-init api worker web
```

首次迁移请在没有入库/问答任务时进行；生产启动不会静默迁移。干净环境安装 `requirements-service.txt` 后执行 `python service_manage.py init`。Web 默认 http://localhost:8502，API 默认 http://localhost:8000，账号沿用原账号。

代码回退可使用更新前镜像和数据库备份；回退旧代码前必须恢复匹配的 schema 1 备份，新服务不接受不匹配的 schema。恢复会替换备份之后的业务变更，先核对备份范围，操作见[备份恢复说明](MULTIUSER.md)。不能为了回退直接删除新表或手工改版本号。

## 复现验证

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe scripts\verify_service.py --output artifacts\phase3\matrix
& .\.venv\Scripts\python.exe scripts\benchmark_phase3.py
# 下条命令仅发送公开合成文本到已配置模型，产生少量调用用量
& .\.venv\Scripts\python.exe scripts\verify_phase3_llm.py
```

公开解析样例、固定向量联调、真实模型合成问答与人工业务评测分别报告。工程回归通过不推导为业务准确率提高，也不能从单份小文件的加速推导大文件/多人并发性能。实测明细见 [第三阶段验收](../artifacts/phase3/REPORT.md)。

## 下一阶段候选

优先审核 50–100 道技术文档真实问题，补齐留出题、多轮、无答案、版本变更与权限负例，再固定检索/拒答策略和模型组合。随后做多用户并发压测、队列背压、监控告警与数据保留管理。只有业务确实需要时，再对图表/图片证据、GraphRAG 或外部数据连接做独立质量与成本对照。

实现依据：[Docling 原生回调](https://docling-project.github.io/docling/reference/document_converter/)、[Streamlit 定时片段](https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment)、[LangChain 模型接口](https://docs.langchain.com/oss/python/langchain/models)。
