# Milvus RAG Pro — 高级检索 + Web + LangGraph Agent

已增加**团队服务版**：多人登录、组织/知识库角色、文档授权、统一 FastAPI 接口、后台作业、认证 MCP 和部署/恢复工具。新入口为 `service_web.py`（默认 8502）与 `rag_service.api`（默认 8000）；请先阅读[团队版使用与部署说明](docs/MULTIUSER.md)。

日常操作、网页策略选择与场景搭配见[用户手册：策略选择与实际操作](docs/USER_GUIDE.md)。手册按当前Qwen团队版部署核对，区分网页选项和管理员配置。

检索选型与权限规模验证见[评测建议审计及复现方法](docs/RETRIEVAL_ACL_AUDIT.md)：四策略分页对照、版本化证据计分、独立合成基准及权限分段计时；待审核题不计为正式业务成绩。

2026-11-23 新增[知识库质量与运营](docs/KNOWLEDGE_OPS.md)：可保存问答方案、资料元数据筛选、证据冲突原文、回答反馈转待审核题、解析分块预览、检索调试、目录持续同步及独立后台问答队列。部署启用Docling/OCR与独立结构化索引，迁移前备份并保留原集合。

下文介绍原本机模式，入口 `web_app.py` / `rag.py` 保留供受信任的本机使用。团队版使用独立数据集合；旧知识库通过明确的私有迁移流程接入。

本项目直接升级上一版 `milvus_rag_starter`，**继续连接你已经运行的 Docker Milvus**，Python 在 Windows 本机运行。提供：

1. **高级检索**：Milvus 内置 BM25 中文分词（Jieba）+ Qwen3-Embedding API 稠密向量 + RRF 融合 + 可选 BGE CrossEncoder 二阶段重排序。
2. **Web 可视化**：Streamlit 文档上传、索引、聊天、检索依据展示、策略切换、Agent 工具轨迹。
3. **Agent 化**：LangGraph 根据问题选择“知识库搜索 / 文件清单 / 安全计算”，以 SQLite checkpoint 存储会话历史。

网页已更新为浅色知识工作台，包含侧边导航、底部聊天输入、文档搜索和手机布局。使用与更新方法见 [网页工作台](docs/WEB_UI.md)。

第一阶段质量改进已加入：独立召回/重排预算、候选去重、一次受权限约束的重检索、证据与引用审核、请求链路与模型用量、100题合成评测集及参考答案评审。强校验以 `RAG_QUALITY_MODE=guarded` 显式开启，默认保持原回答行为，原因是合成对照尚未证明总体质量提升且存在额外开销；配置、回退与结果边界见 [第一阶段说明](docs/PHASE1_QUALITY.md)。

第二阶段已加入团队版的可选 Docling/OCR、结构化 token 分块、长表重复表头、父段落回填和独立新索引迁移。7份合成文档、13个证据问题已完成三组真实 Milvus BM25 对照，详见 [第二阶段交付与启用](docs/PHASE2.md)。现有运行实例保留旧集合，启用增强解析需按说明重建镜像并迁移；第三阶段方向也列在该文档中。

## 0. 升级前须知

原始项目的 `rag_zh_demo` 只有 `vector` 稠密向量字段；Milvus 的 BM25 函数必须在创建 Collection 时定义。

当前版本已切换为 Qwen3-Embedding API，普通本机模式**默认写入全新集合 `rag_zh_qwen3_v1`**。旧 BGE 向量不能继续使用，必须重新编码；程序第一次入库时会自动创建新集合。原有集合保留作恢复材料，团队版按[Qwen 索引迁移说明](docs/QWEN_EMBEDDING.md)迁移。

> `python rag.py ingest --reset` 会清空**新版集合**中的记录，请只在确定要重建时执行。普通 `ingest` 按相对来源路径新增或更新：完整且相同的版本跳过，内容变化时先写入新版本、核验全部片段，再移除同来源旧版本。不同来源名即使内容相同也独立管理。上传文件名带内容哈希；替换已有上传文档请使用“更新选中文档”或 `update` 命令，不需要清空整个集合。失败后重试同一文件可修复未完成的版本写入或清理。

## 1. 系统准备

- Windows + Docker Desktop，Milvus Standalone 正常运行。
- PowerShell 中 `Test-NetConnection localhost -Port 19530` 显示 `TcpTestSucceeded : True`。
- Python 3.12（你已有 `D:\python312\python.exe`，也可以使用 Conda 的 Python 3.12）。
- 建议 **8GB 以上可用内存**；打开可选的本地重排序会另加载较大的模型。
- Embedding 使用同济平台 API，无需下载向量模型；首次使用可选 Reranker 需要下载模型。
- 文档索引和稠密/混合检索需要 `EMBEDDING_API_KEY`；生成回答另需聊天模型的 `LLM_API_KEY`（DeepSeek 示例）。

## 2. 一次性安装（PowerShell）

将升级包解压到 `D:\RAG-Milvus-Pro`。在终端输入（请按实际解压路径调整）：

```powershell
cd D:\RAG-Milvus-Pro-Advanced\RAG-Milvus-Pro-Advanced

# 用你现有的 Python 3.12 创建独立虚拟环境
& "D:\python312\python.exe" -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

# 配置环境
Copy-Item .env.example .env
notepad .env
```

`.env` 关键字段：

```dotenv
MILVUS_URI=http://127.0.0.1:19530
MILVUS_COLLECTION=rag_zh_qwen3_v1
MILVUS_TOKEN=
EMBEDDING_PROVIDER=openai_compatible
EMBEDDING_MODEL=Qwen3-Embedding
EMBEDDING_BASE_URL=https://agi.tongji.edu.cn/v1
EMBEDDING_API_KEY=填写同济平台的API密钥
EMBEDDING_TRUST_ENV=false
EMBEDDING_DEVICE=cpu
RERANK_MODEL=BAAI/bge-reranker-base
LLM_API_KEY=填写你自己的API密钥
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
```

**不要将 `.env`、API Key 或 SQLite 聊天记录提交 GitHub。** 默认 Milvus 未启用鉴权时 `MILVUS_TOKEN` 留空。

文档与问题向量已统一改用同济平台的 Qwen API，接口实测为2560维，维度由返回值检测。`EMBEDDING_DEVICE` 仅供现有可选本地重排使用；Embedding 密钥与对话模型密钥独立。旧文档需要重新向量化后才能切换，详细配置和迁移见 [Qwen Embedding 指南](docs/QWEN_EMBEDDING.md)。

## 3. 高级检索：先在命令行验证

将你的 PDF、DOCX、TXT 或 MD 放在 `data/` 下。项目已内置测试文档 `sample_knowledge.md`：

```powershell
# 第一次向新的 Milvus Collection 导入文件
& ".\.venv\Scripts\python.exe" rag.py ingest

# 查看新集合内的文件
& ".\.venv\Scripts\python.exe" rag.py status

# 同一个问题比较 dense、BM25、hybrid 的命中来源和分数
& ".\.venv\Scripts\python.exe" rag.py compare "Milvus在RAG里有什么用途？"

# 推荐：BM25 + Dense + RRF 融合
& ".\.venv\Scripts\python.exe" rag.py ask "RAG如何使用Milvus？" --mode hybrid

# 可选：先取较多候选，再用 BGE CrossEncoder 重排。首次需要下载额外模型
& ".\.venv\Scripts\python.exe" rag.py ask "Milvus是什么？" --mode hybrid --rerank
```

**检索分数不能直接跨模式比较**：Dense 显示 COSINE，BM25 显示相关度，Hybrid 是 RRF 融合得分，启用重排序后是 CrossEncoder 的模型打分。

技术流程：

```mermaid
flowchart LR
    Q[用户问题] --> D[稠密向量检索]
    Q --> B[中文 BM25 检索]
    D --> R[RRF 融合]
    B --> R
    R --> C[可选 CrossEncoder 重排序]
    C --> L[LLM 回答和引用]
```

## 4. Web 界面：上传、检索、问答

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run web_app.py
```

浏览器打开 **http://localhost:8501**。Web 左侧栏可以：

- 上传并入库 PDF、Word、TXT、Markdown（单文件 20MB；文件保存在项目 `data/`）。
- 在“标准 RAG”和“LangGraph Agent”之间切换。
- 标准 RAG 下切换 `hybrid/dense/bm25`；Top-K、可选 CrossEncoder 重排序也适用于 Agent 的内置检索，MCP 工具使用自身参数。
- 在“已入库文档”中更新同格式文件、删除指定来源；更新保留来源名，删除默认归档原文件。
- 标准 RAG 和 Agent 都支持结合近期对话改写追问，界面显示实际检索问题。
- 展开查看每条检索片段的文件、页码、得分。Agent 模式还能查看本轮工具调用。

本地服务默认绑定 `127.0.0.1`，不对局域网公开。PDF 仅支持可提取文本的文件，扫描 PDF 需要先 OCR。Word 中复杂结构的解析比较基础。

## 5. LangGraph Agent：工具调用与多轮记忆

Web 左侧切换到“LangGraph Agent”，提出这些问题测试：

1. `已经导入了哪些知识库文件？` → 期望使用 `list_knowledge_files` 工具。
2. `根据知识库，Milvus有什么作用？` → 期望使用 `search_knowledge` 工具。
3. `25*16/4等于多少？` → 期望使用 `calculator` 工具。
4. `我刚才问过什么？` → 通过同一 thread_id 的 SQLite checkpoint 恢复前面的对话上下文。

Agent 根据 LLM 的工具调用结果决定下一步。**工具并非每轮都一定调用**，建议在 Web 的“Agent 工具调用”展开区检查是否执行了预期的检索。无法可靠回答时应告知资料不足。

也能在命令行使用：

```powershell
& ".\.venv\Scripts\python.exe" rag.py agent --thread my_first_chat
```

停止后用**相同** `--thread` 值重新运行，可继续历史对话；换一个值则开启新会话。历史保存在 `agent_checkpoints.sqlite3`，这是 **Agent 的对话记忆**，不同于 Milvus 中的知识文档；不包含全局自动更新的长期用户画像。Web 中“清空屏幕聊天记录”会切换到新会话 ID，不会删除旧的 SQLite 历史。

## 6. 目录说明

| 文件 | 功能 |
| --- | --- |
| `rag_core.py` | 文档解析、去重、建索引、BM25 + Dense + RRF + CrossEncoder、LLM 回答 |
| `rag.py` | 命令行入口：`ingest/ask/chat/compare/status/agent` |
| `web_app.py` | Streamlit 上传、检索模式选择、聊天展示 |
| `agent_graph.py` | LangGraph 图 + 六个内置工具 + SQLite 对话/偏好记忆 |
| `conversation.py` | 有限历史窗口、独立检索问题改写、规则回退 |
| `tool_results.py` | MCP 内容块/结构化返回解析、来源校验与去重 |
| `mcp_client.py` | MCP 子进程连接，显式传递主程序的 Milvus 和模型配置 |
| `evaluation.py` / `evals/` | 标注集、检索与答案检查指标、JSON 报告 |
| `data/` | 示例文档和上传文档 |
| `.env.example` | 环境变量模板，复制后填写真实的 `.env` |
| `tests/` | 不依赖真正 Docker/LLM 的核心逻辑单元测试 |

## 7. 运行测试

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```

实际端到端验证仍然要在你的电脑执行：

1. `rag.py ingest` 后，在 Milvus WebUI 中看到 `rag_zh_qwen3_v1`。
2. `rag.py compare` 输出三组非空候选。
3. WebUI 显示文件引用并能生成答案。
4. Agent 模式观察工具调用，使用同一个 `thread_id` 验证连续追问。

## 8. 常见问题

- **Milvus 正常但原 Collection 查不到 BM25**：旧集合可能没有 BM25 字段；请在全新的 `rag_zh_qwen3_v1` 重新导入文件，同时完成 Qwen 编码。
- **Embedding API 401/403**：检查独立的 `EMBEDDING_API_KEY` 及模型权限；实测同济接口可能拒绝代理网络，`EMBEDDING_TRUST_ENV=false` 使用直连。
- **重排模型下载失败**：可将 `RERANK_MODEL` 设为已下载的本地文件夹路径。Embedding 本身不再下载本地模型。
- **GPU 仅有 4GB 显存**：Qwen Embedding 通过API运行，不占用本机显存；可选本地重排仍默认使用CPU。
- **DeepSeek 401/404**：检查 Key、Base URL 与 `deepseek-flash` 的 API 权限。
- **Milvus `field not found` / `dimension mismatch`**：检查 `.env` 的集合名，确认启用了全新 Schema；切换向量模型维度后需重建新集合。
- **Agent 无工具调用**：检查模型是否支持函数调用，以及“Agent 工具调用”面板；`deepseek-flash` 支持 Tool Calls。
- **文本中没有相关信息却强行回答**：调小 Top-K、增加重排/改写查询，且核对返回证据；提示词不能保证模型百分之百遵守。
- **Word 文件表格顺序或扫描 PDF 有误**：原版文档解析是轻量实现，需引入更完整的解析/OCR 管线。

## 官方参考

- [Milvus BM25 全文检索](https://milvus.io/docs/full-text-search.md)
- [Milvus Dense + BM25 融合检索](https://milvus.io/docs/search_patterns.md)
- [Milvus 中文 Jieba 分词](https://milvus.io/docs/jieba-tokenizer.md)
- [LangGraph SQLite Checkpointer](https://github.com/langchain-ai/langgraph/tree/main/libs/checkpoint-sqlite)
- [DeepSeek 函数调用](https://api-docs.deepseek.com/zh-cn/guides/tool_calls/)
- [Streamlit 聊天界面](https://docs.streamlit.io/develop/api-reference/chat)

---

# 高阶升级：显式检索路由 + MCP + 跨会话长期偏好（2026-11）

> 本节说明新增的 `query_router.py`、`mcp_server.py` 和新版 `agent_graph.py`。旧版 `rag_core.py`、Milvus Collection 和原有 `data/` 文档保留。请优先在新虚拟环境测试，不要覆盖现有 `.env`、`agent_checkpoints.sqlite3`、Milvus 数据卷。

## 1. 新版依赖与环境（Windows PowerShell）

```powershell
cd D:\RAG-Milvus-Pro-Advanced\RAG-Milvus-Pro-Advanced
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

确保 Docker Desktop 和 Milvus 已运行；保留已有 `.env` 中的聊天模型和 Milvus 配置，补齐 `EMBEDDING_API_KEY`、Qwen 接口配置及 `ROUTER_MODE=rules`。普通本机模式设置 `MILVUS_COLLECTION=rag_zh_qwen3_v1` 并重新执行 `rag.py ingest`；旧 BGE 集合不能直接用于 Qwen 检索。团队版使用独立的服务集合，按[迁移说明](docs/QWEN_EMBEDDING.md)处理。

本项目采用 Python 3.12，`langchain[mcp]>=1.4`（官方新 `langchain.mcp` 命名空间）、`fastmcp>=4`、`AsyncSqliteSaver`、`SqliteStore`。如本机已有其他项目依赖旧版 LangChain，不要直接升级全局 Python 环境。

## 2. 命令行：查询路由 + 三类检索

```powershell
& ".\.venv\Scripts\python.exe" rag.py agent --thread session01 --user demo
```

依次询问：

- `查找包含“Milvus”关键词的原文`：应该显示 BM25 路由；
- `向量检索的原理是什么？`：应该显示 Dense 路由；
- `比较 Milvus 和 Redis 在 RAG 中的区别`：应该显示 Hybrid 路由；
- `计算 25*16/4`：应进入 Agent 工具调用，结果为 100。

每条回答前会显示 `route` / `retrieval_mode` / `route_reason`。默认规则路由是可测试的基线；设置 `.env` 的 `ROUTER_MODE=llm` 可改用模型结构化分类，模型不支持结构化输出时回退规则路由。**路由只是决定检索策略，不保证实际答案质量。**

## 3. 真实 MCP Server、Client（不是普通 Python 函数冒充 MCP）

`mcp_server.py` 使用 FastMCP stdio 服务提供两个只读工具：`milvus_status`、`mcp_search_docs`。

不需要手动先启动 MCP 服务；`MCPAdapter` 会按脚本路径启动子进程、握手、发现工具并把它们注册到 Agent 的 `ToolNode`。

**不需要 LLM Key 的 MCP 协议测试**：

```powershell
& ".\.venv\Scripts\python.exe" rag.py mcp-check
```

正常应发现工具名称，并执行 `milvus_status` 读取数据库状态。Milvus 容器必须处于运行状态。

**让 LLM 真正调用 MCP 工具**：

```powershell
& ".\.venv\Scripts\python.exe" rag.py agent --thread mcp01 --user demo --mcp
```

输入 `使用MCP工具检查数据库状态`，查看打印的工具名称是否包含 `milvus_status`。如模型未主动调用，请换成更明确的提示并检查该模型是否支持 Tool Calls；工具发现成功不等于模型已经调用了工具。

> 新版 MCPAdapter 依赖异步工具，因此当前 Agent 改用 `AsyncSqliteSaver` + `graph.ainvoke()`。请勿用旧版同步 `build_agent()` 和 `graph.invoke()` 来执行这批异步 MCP 工具。旧版 `agent_checkpoints.sqlite3` 也可以继续保存新的线程，但建议先备份后测试。

## 4. 长期偏好记忆（须用户主动授权）

Agent 保留原有对话 `thread_id` 的短期记忆，同时增加 `agent_long_memory.sqlite3`：按用户 `user_id` 划分命名空间。

**测试跨线程记忆**：

1. 执行 `rag.py agent --thread day1 --user demo`，输入 `请记住，我偏好中文回答，偏好键名为 language`；
2. 退出后执行 `rag.py agent --thread day2 --user demo`；
3. 问 `我保存的 language 偏好是什么？`；
4. 执行 `rag.py agent --thread day3 --user another`，同一个偏好应当不存在。

用户可使用 `忘记 language 偏好` 删除该项。这里只实现**显式保存的偏好 KV**，并不是自动总结全部对话、语义记忆检索或分布式用户身份认证；该功能适合本地学习演示，不应该直接向公网开放。文件中的敏感个人信息不应写入长期偏好存储。

## 5. Web 界面

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run web_app.py
```

Web 左侧“Agent 高阶功能”可以设置 `用户 ID` 和开启 `MCP`；每轮 Agent 回答前显示路由类型和本轮发现的 MCP 工具列表。**MCP 复选框默认关闭**，以便在网络、Python 依赖、子进程环境存在问题时仍可使用基础 Agent。

`user_id` 是隔离演示用的本地标识，不是登录认证；不要把 Streamlit 开放给不可信用户。对外部署需补用户身份认证、工具权限分级、审计、速率限制以及真实持久化后端。对危险的第三方 MCP 工具必须使用允许列表或人工审批，不要直接把所有工具授予模型。

## 6. 自动测试

```powershell
& ".\.venv\Scripts\python.exe" -m pytest -q
```

默认运行离线核心、路由、文档生命周期、MCP 结果解析、Agent 多轮图与网页交互测试，不调用真实大模型。真实 Milvus/MCP 联调需要显式启用，见下节。

当前可进行的纯离线测试不能替代使用你自己的 Milvus / DeepSeek 的真实端到端验证。

## 文档管理、多轮检索与质量评测

本节介绍本机模式的文档管理、多轮改写与评测，兼容原有混合集合。`.env` 保持现有配置；可选增加 `QUERY_REWRITE_MODE=auto`（默认）。多人登录、文档权限和 HTTP 接口现已在独立团队版实现，见[团队版说明](docs/MULTIUSER.md)。

### 1. 更新和删除单个文档

在 Web 左侧展开“已入库文档”，选择来源后上传**相同格式**的新文件，点击“更新选中文档”。来源名不变，原文件备份放在项目 `.document_history/`，当前文件写回 `data/` 的原来源位置。上传同名文件的普通导入仍按哈希文件名创建新来源，不自动猜测应该替换谁。

命令行同样支持，来源名称以 `status` 输出为准：

```powershell
& ".\.venv\Scripts\python.exe" rag.py status
& ".\.venv\Scripts\python.exe" rag.py update "sample_knowledge.md" "D:\资料\新版知识.md"
& ".\.venv\Scripts\python.exe" rag.py delete "sample_knowledge.md" --yes
# 仅删除索引、保留原文件：下一次批量导入会恢复该文件
& ".\.venv\Scripts\python.exe" rag.py delete "sample_knowledge.md" --yes --keep-file
```

删除默认只删除**选定来源**的索引，将存在的本地原文件备份到 `.document_history/` 后移出 `data/`，不会删除同集合的其他来源。要恢复归档文件，按归档中的 `metadata.json` 将原文件复制回 `data/` 对应位置，再运行 `ingest`。

写操作使用本地 SQLite 锁串行化，避免同一项目的 Web/CLI 同时修改文档。新版本先完成向量化、分批写入、强一致性校验，再清理旧片段；写入异常会尝试清理新片段。重试相同文件可清理中断留下的半成品或旧版本。**Milvus 与本地文件没有跨系统事务**：更新期间可能短暂查到两个版本；进程崩溃或网络中断后应重试同一操作。若索引成功而本地替换失败，错误会指出保留的新文件位置。批量导入以单文档为单位完成，后续文件失败不会回滚已完成文件。

归档、聊天、长期偏好、评测报告可能包含原文，均已加入 `.gitignore`；归档需按自己的存储策略清理。

### 2. 多轮查询改写

例如先问 `这个项目如何使用 Milvus 检索向量？`，再问 `那它使用什么相似度指标？`，系统会在检索前补全追问对象，并显示“检索问题”。原始问题继续用于回答，不被改写文本覆盖。

- `QUERY_REWRITE_MODE=auto`：检测到指代或省略时，使用配置的大模型生成结构化独立问题；不支持结构化输出或调用失败时回退规则。改写可能增加一次模型调用。
- `QUERY_REWRITE_MODE=rules`：只将上一轮已解析问题作为上下文，不调用改写模型；复杂指代仍需人工核对。
- `QUERY_REWRITE_MODE=off`：关闭查询改写。

结构化改写和可选模型路由使用工具调用模式。对于 `api.deepseek.com`，改写和 Agent 的客户端按[官方接口说明](https://api-docs.deepseek.com/guides/thinking_mode/)关闭 thinking 模式，兼容结构化输出使用的指定工具选择；其他兼容端点不发送此提供商专用参数。

标准 RAG 使用当前浏览器会话/CLI 进程的近期历史，重启后不恢复。Agent 继续按 `user_id:thread_id` 使用 SQLite checkpoint；改写参考最近 6 条有效用户/助手消息，模型回答上下文保留最近 6 个完整用户轮次及其工具消息。完整 checkpoint 仍保存在数据库。清空网页聊天会切换会话 ID，不删除旧 checkpoint。

MCP 来源从原始完整内容块或结构化返回中提取，不再从截断的工具展示文本中解析；只合并本轮成功搜索工具的有效来源，并去重。MCP 子进程显式使用主程序的 Milvus 连接、集合和 Embedding 配置，连接持续到本轮执行结束。

### 3. 可重复运行的质量评测

网页展开“质量评测”，可以使用示例集或上传 JSONL 标注集，选择检索模式并下载 JSON 报告。默认只执行检索；勾选答案检查才调用模型生成答案。网页评测的查询改写使用规则基线，命令行可显式选择 `auto/off`。

```powershell
# 仅检索评测：不调用大模型，BM25 不加载 Embedding
& ".\.venv\Scripts\python.exe" rag.py evaluate --mode bm25 --output artifacts\evaluation_bm25.json
# 同一标注集分别运行 dense / hybrid，比较各项指标
& ".\.venv\Scripts\python.exe" rag.py evaluate --mode hybrid --rerank --output artifacts\evaluation_hybrid.json
# 增加答案关键词覆盖、引用编号有效性检查（调用配置的大模型）
& ".\.venv\Scripts\python.exe" rag.py evaluate --mode hybrid --answers
# 回归门槛：召回率不足或任何用例报错时，命令返回非零状态
& ".\.venv\Scripts\python.exe" rag.py evaluate --dataset evals\sample_cases.jsonl --mode bm25 --min-recall 0.8
```

每行一个用例，`id` 唯一，`question` 必填，`relevant_sources` 为精确来源列表；空列表代表资料中没有答案。可选 `relevant_texts` 进一步要求命中文档中出现指定证据文本；任意一个证据子串匹配即可。`answer_keywords`、`query_keywords` 分别检查答案和改写问题的关键词，`history` 提供追问上下文。

```json
{"id":"followup","question":"那它使用什么指标？","history":[{"role":"user","content":"Milvus 如何检索向量？"}],"relevant_sources":["sample_knowledge.md"],"relevant_texts":["COSINE"],"answer_keywords":["COSINE"],"query_keywords":["Milvus"]}
```

报告包含独立文档级 Recall@K、Precision、MRR、nDCG、无答案问题误召回率、可选答案关键词覆盖/引用有效性、逐题证据、耗时与错误。重复片段不重复计分；无答案题不进入正例 Recall/MRR/nDCG 的平均值，单独统计误召回。没有引用时引用有效性为 `null`，另报引用出现率。报告同时记录标注集 SHA256、模型名称和依赖版本，方便比较。

示例集仅有 10 题，针对 `sample_knowledge.md` 的事实、关键词、追问和无答案场景，不能代表你的实际业务质量。知识库仍缺乏经过校准的拒答门槛，可能对无关问题返回片段；该风险在误召回率中暴露。**答案关键词命中、引用编号合法，不等于事实正确或引用真正支撑结论**；重要结果需要人工核对。

### 4. 验证

```powershell
# 默认离线测试，包含 Streamlit 页面交互测试
& ".\.venv\Scripts\python.exe" -m pip install -r requirements-service.txt
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
# 真实 Milvus 与 MCP：只创建/删除唯一 rag_verify_* 测试集合，核对原集合元数据未变
$env:RUN_MILVUS_INTEGRATION="1"
& ".\.venv\Scripts\python.exe" -m unittest tests.test_milvus_integration -v
Remove-Item Env:\RUN_MILVUS_INTEGRATION
```

真实联调使用固定的测试向量验证写入流程，不验证 BGE 检索质量，也不调用云端大模型。模型生成、改写的实际效果应使用自己的标注集与 `--answers --rewrite auto` 另行评估。

也可单独用公开的合成文本检查当前模型 API 的结构化查询改写及引用生成，不读取知识库正文：

```powershell
& ".\.venv\Scripts\python.exe" scripts\verify_model.py
```

该命令会调用当前配置的模型 API，报告写入 `artifacts/model_smoke.json`；改写模型失败后即使规则回退可用，也会如实标记模型链路未通过。
# 第三阶段更新

已增加人工标注与分组对照评测、版本隔离的解析/分块/向量缓存、Docling 进程复用和真实页进度，以及流式问答、停止请求、模型分流和用量记录。候选题需人工审核后才计入业务成绩。

使用方法、更新与回退见 [第三阶段说明](docs/PHASE3.md)，实测结果见 [验收报告](artifacts/phase3/REPORT.md)。

