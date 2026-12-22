# 第二阶段：结构化解析、分块与父段落回填

实施与验收：2026-11-18 至 2026-11-19。新能力接入团队服务版，包括上传后台任务、检索、RAG、Agent 与认证 MCP。原本机 `rag.py`、`web_app.py` 的旧集合流程保留。

## 实现内容

- 统一 `ParsedDocument / Block`，记录正文、章节、页码、表格表头和行，以及可获得的页内坐标。DOCX 按段落与表格实际顺序读取；Markdown 保留标题层级和管道表格。
- PDF 可选择轻量 pypdf 或增强 Docling 2.150.1。增强后端使用本地 Heron 版面模型、TableFormer 表格结构和 RapidOCR/ONNX Runtime，不把文档提交给云端解析服务。开启标题层级推断；对连续明显栏间空白造成的跨栏合并，结合原生文本坐标和 Docling 排序器恢复列顺序，要求原文完整保留。
- OCR 支持 `auto/off/force`。自动模式识别需要 OCR 的区域，强制模式识别整页。轻量路径遇到扫描页明确提示需要 OCR；增强路径关闭 OCR 或扫描页没有识别出文字时，也不会发布不完整版本。
- 按章节、页、段落和 token 预算构建父段落与小片段。长表分组和小片段均保留表头。检索文本补充标题/章节，原文另存，同时约束 token 和 UTF-8 字节长度，避免破坏中文字符或超过数据库字段限制。
- 小片段命中后，从同一授权行回填所属段落或邻近表格行，默认最多 1400 字符。长段落以命中位置为中心裁剪，无法完整包含命中时回退到片段。返回 `matched_text`、`context_expanded`、`section_path` 与出处，网页显示章节和回填提示。
- 父文本、坐标与片段共同绑定组织、知识库、文档、版本和运行批次。权限撤销即时影响查询；更新成功后才切换版本，失败继续使用旧版本；删除覆盖这些派生字段。
- 新集合记录解析/分块/模型配置指纹，配置不匹配时拒绝混用。切换索引会更换对话的证据范围，避免沿用旧索引的模型上下文。
- 新增 `service_manage.py prepare-index`，从原文件构建独立集合，核验完整性与文档清单，输出配置清单。默认预览，禁止覆盖旧集合，不改权威文档版本与 run_id。

主要代码：`structured_ingestion.py`、`docling_bridge.py`、`rag_service/vectors.py`、`rag_service/index_upgrade.py`。Docling 在独立 Python 环境中运行，每文档一个进程，默认 CPU 两线程、180 秒硬超时、20 MB/200 页限制；后台任务沿用已有租约续期机制。

## 验收结果与边界

同一批 7 份公开合成文档、13 个证据问题，包含中文 PDF、双栏 PDF、表格 PDF、纯扫描/混合扫描 PDF、DOCX、Markdown。使用真实 Milvus BM25 和固定测试向量，没有调用云端 LLM，也不验证实际 BGE 语义检索质量或最终答案正确率。

| 方案 | 可入库文档 | 单条命中含完整标注证据 | DOCX 顺序 | 双栏顺序 |
| --- | --- | --- | --- | --- |
| 原固定字符切分 | 6/7，混合 PDF 会漏扫描页 | 4/13 | 未通过 | 未通过 |
| 轻量结构化 | 5/7，两份含扫描页的文档明确要求 OCR | 11/13 | 通过 | 未通过 |
| Docling + OCR + 结构化 | 7/7 | 13/13 | 通过 | 通过 |

证据指标要求同一命中同时包含标注的对象、数值、表头或条件，并匹配页码。样本专门覆盖本次功能，规模小，不能解读为真实业务准确率从 30.8% 提升至 100%。逐题结果见 `artifacts/phase2/comparison-final.json`，摘要见 `artifacts/phase2/REPORT.md`。

- 默认回归131项，127项通过，4项按需跳过；PostgreSQL 38项通过；真实 HTTP/Milvus/认证 stdio MCP 联调1项通过。日志：`artifacts/phase2/service-verification-final/`。
- 真实结构化 Milvus 权限、撤权、版本更新、删除、重建及配置不匹配检查2项通过：`artifacts/phase2-live-final.txt`。
- 原服务集合96行、本机集合98行的元数据核对未变，临时对照集合已删除。
- 增强解析加索引每份小 PDF 约21.6–33.6秒，峰值内存约1.05–1.47 GiB；轻量路径本批通常约0.2–0.4秒。结果包含进程启动与 Milvus 写入，不是纯推理耗时，也不是大文件压测。
- 模型缓存去除硬链接重复计数约567 MiB，逻辑文件大小约1.05 GiB；不含独立环境、安装缓存及主环境。父文本随小片段重复保存，会增加索引体积。
- Windows 增强解析经过离线本地模型实测；主环境和解析环境依赖检查、Compose 配置验证通过。本轮没有重新构建运行中的 Docker 镜像，也没有重做 Linux 镜像与备份恢复验收。

复杂版面、跨页合并表、手写体、低清扫描、图表趋势理解仍需单独验证；页码和坐标不等于已经实现网页原页高亮。

## 配置与当前部署状态

现有 `.service.env` 和运行实例保留旧索引配置，本轮没有自动切换现有部署。启用新能力需重建镜像或重启本机代码，并使用独立新集合。

| 配置 | 默认 | 作用 |
| --- | --- | --- |
| `SERVICE_INDEX_PROFILE` | `legacy` | `structured_v2` 启用结构化索引，必须使用新集合 |
| `RAG_PARSER_BACKEND` | `basic` | `basic` 适合文本/DOCX/Markdown；`docling` 增强 PDF |
| `RAG_OCR` | `auto` | `auto` 按需、`off` 禁用、`force` 整页 |
| `RAG_CHILD_TOKENS` | `220` | 小片段 token 上限 |
| `RAG_PARENT_TOKENS` | `700` | 父段落 token 预算 |
| `RAG_PARSER_PYTHON` | 本机独立环境 | Windows 默认 `.service/docling-venv/Scripts/python.exe`；Linux 为 `bin/python`；镜像固定 `/opt/docling/bin/python` |
| `INSTALL_DOCLING` | `0` | Compose 构建参数，`1` 安装镜像中的可选解析环境 |

token 口径使用 `cl100k_base`，不是 embedding 模型的 tokenizer。API、worker 与迁移进程必须使用相同索引配置；认证 MCP 通过服务 API 自动复用新能力。配置或依赖版本变化需要新集合。模型首次下载需要网络，准备缓存后可离线解析。

## Windows 本机安装

本次已安装独立 Docling 环境，并在 D 盘准备模型与 tokenizer 缓存，无需重复安装。新机器可在项目目录执行：

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-service.txt
& .\.venv\Scripts\python.exe scripts\setup_parser.py --warmup
```

安装器复用主环境中兼容的大型组件，将冲突版本装入子环境，不替换主环境依赖；优先使用已有 uv，否则使用 pip。首次下载较慢，应先 warmup，再接收文档。Windows 虚拟环境不能直接复制进 Linux 容器。

本机服务连接本机数据库时，停止写入后可执行：

```powershell
$env:RAG_PARSER_BACKEND='docling'
& .\.venv\Scripts\python.exe service_manage.py prepare-index --collection rag_secure_structure_v2_20261119
& .\.venv\Scripts\python.exe service_manage.py prepare-index --collection rag_secure_structure_v2_20261119 --apply
```

`--admin` 填现有系统管理员用户名。没有已就绪文档的新部署无需迁移，可直接选择新的结构化集合再上传。Docker 部署必须使用容器内的数据库配置与文件卷，不能用宿主机默认 SQLite 访问容器里的业务数据库。

## 当前 Docker 部署的启用步骤

1. 按 `MULTIUSER.md` 备份。保留 `.service.env` 的原 `SERVICE_COLLECTION` 和 `SERVICE_INDEX_PROFILE=legacy`，加入 `RAG_PARSER_BACKEND=docling`、`RAG_OCR=auto`、`INSTALL_DOCLING=1`，分块预算使用上表默认值。构建新镜像，此时现有运行服务不受影响：

```powershell
docker compose --env-file .service.env -f compose.service.yaml build
```

2. 在维护窗口停止网页、API 和 worker，保留 PostgreSQL、Milvus。预览后构建新集合。示例假设系统管理员叫 `admin`，请替换为实际用户名：

```powershell
docker compose --env-file .service.env -f compose.service.yaml stop web api worker
docker compose --env-file .service.env -f compose.service.yaml run --rm --no-deps api python service_manage.py prepare-index --admin admin --collection rag_secure_structure_v2_20261119
docker compose --env-file .service.env -f compose.service.yaml run --rm --no-deps api python service_manage.py prepare-index --admin admin --collection rag_secure_structure_v2_20261119 --apply
```

首次模型下载可能超过解析超时，可先在容器中用公开合成样本预热缓存，再用另一个新集合名重新构建，避免误用失败清单：

```powershell
docker compose --env-file .service.env -f compose.service.yaml run --rm --no-deps api /opt/docling/bin/python -c "from docling_bridge import convert; convert('evals/phase2/corpus/scanned.pdf','auto'); print('ready')"
```

3. 仅在清单输出 `status=verified`，且检查团队典型文档、权限与查询后，在 `.service.env` 改成：

```dotenv
SERVICE_COLLECTION=rag_secure_structure_v2_20261119
SERVICE_INDEX_PROFILE=structured_v2
RAG_PARSER_BACKEND=docling
RAG_OCR=auto
RAG_CHILD_TOKENS=220
RAG_PARENT_TOKENS=700
INSTALL_DOCLING=1
```

启动新代码：

```powershell
docker compose --env-file .service.env -f compose.service.yaml up -d api worker web
```

网页仍为 `http://localhost:8502`。普通用户流程不变：编辑者上传文档 → 等后台任务完成 → 在有权访问的知识库问答。只读成员不能上传。

维护期间不要上传、更新、删除或修改共享范围。构建检查待执行任务、逐文档写入完整性及最终文档清单；失败的新集合不会自动启用。升级清单位于服务卷 `.service/<新集合名>-upgrade.json`，包含目标配置与片段数量。

## 回退

尚未恢复写入时，把集合名改回原值、profile 改回 `legacy` 后重启即可。旧集合保留，权限仍由当前业务数据库核对。

新索引接收上传或更新后，旧集合不再完整，不能直接切回。应停止写入，使用 `prepare-index --profile legacy --collection 另一个新集合 --apply` 从当前原文件重建轻量索引，核验后切换，数据库与原文件版本保持当前状态。切换指纹会重置模型的历史证据范围，历史聊天记录仍可查看。

## 重跑验收

```powershell
& .\.service\docling-venv\Scripts\python.exe evals\build_phase2_fixtures.py
& .\.venv\Scripts\python.exe scripts\benchmark_phase2.py --output artifacts\phase2\comparison-final.json
$env:RUN_PHASE2_LIVE='1'
& .\.venv\Scripts\python.exe -m unittest tests.test_structured_live -v
Remove-Item Env:\RUN_PHASE2_LIVE
& .\.venv\Scripts\python.exe scripts\verify_service.py --output artifacts\phase2\service-verification-final
```

对照只创建/删除唯一临时集合。它验证结构与 BM25 证据，实际语义检索、答案质量与大规模并发仍需业务评测。

## 第三阶段建议

1. **业务质量基线**：收集50–100道真实问题，包含多轮追问、无答案、旧版本、表格与扫描件，人工标注证据和答案；校准召回、重排、父段落预算与拒答标准，再决定是否开启第一阶段强校验。
2. **入库性能与进度**：使用有超时/重启能力的常驻解析工作进程，按文件哈希与 pipeline_id 缓存解析结果，增加页级进度和耗时显示。缓存继续服从组织与文档权限，更新/删除覆盖派生内容。
3. **问答等待体验与成本**：增加流式回答、取消请求、首字延迟统计，按问题复杂度选择模型，并限制长会话 token 预算。以业务质量稳定、P95 等待缩短与成本下降验收。

图表曲线理解、图片证据与知识图谱可在业务有对应问题时再做独立对照。

## 组件依据

- [Docling 解析选项](https://docling-project.github.io/docling/reference/pipeline_options/)
- [整页 OCR 示例](https://docling-project.github.io/docling/_generated/examples/full_page_ocr/)
- [表格导出示例](https://docling-project.github.io/docling/_generated/examples/export_tables/)
- [本地模型与高级设置](https://docling-project.github.io/docling/usage/advanced_options/)
