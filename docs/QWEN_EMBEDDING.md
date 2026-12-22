# Qwen3 Embedding API 配置与迁移

项目统一使用同济平台的 `Qwen3-Embedding` API，不再加载本地 BGE Embedding 或进行双模型基线对照。原有 `BAAI/bge-reranker-base` 属于独立的可选重排模型，此次未替换。

## 配置位置

在项目根目录 `.env` 填写下列字段，密钥不要发送到聊天、放入命令参数或提交到版本库。

```dotenv
EMBEDDING_PROVIDER=openai_compatible
EMBEDDING_MODEL=Qwen3-Embedding
EMBEDDING_BASE_URL=https://agi.tongji.edu.cn/v1
EMBEDDING_API_KEY=你的同济平台密钥
EMBEDDING_DIMENSIONS=
EMBEDDING_BATCH_SIZE=8
EMBEDDING_TIMEOUT_SECONDS=20
EMBEDDING_TRUST_ENV=false
EMBEDDING_MODEL_REVISION=1
EMBEDDING_QUERY_INSTRUCTION="Given a question, retrieve relevant passages from technical documents that answer the question"
```

运行 `.venv\Scripts\python.exe scripts\check_embedding.py` 可用公开合成文本检查接口、实际维度和基本排序，不打印密钥、私人原文或向量。2026-11-19本项目实测返回 **2560维**；服务模型别名没有明确大小，不据此推断其参数规模。

2026-11-19 团队版已完成切换：`SERVICE_COLLECTION=rag_secure_qwen3_20261119`，8份文档、259个片段；仍使用原有 `legacy` 解析配置。容器实际响应的模型名称为 `Qwen3-Embedding-4B`。验收与数据保全记录见 [Qwen 接入记录](../artifacts/qwen-api/REPORT.md)。

- `EMBEDDING_BASE_URL` 填到 `/v1`，客户端请求 `/embeddings`；完整 `/v1/embeddings` 也可自动规范化。
- `EMBEDDING_API_KEY` 独立于 `LLM_API_KEY`，不会用对话模型密钥代替。
- `EMBEDDING_DIMENSIONS` 留空时检测实际返回维度；填写时作为预期维度校验。接口模板未声明支持 `dimensions`，因此客户端不额外发送该参数，也不擅自截断向量。
- `EMBEDDING_TRUST_ENV=false` 表示直连，忽略环境代理。此次验证中，环境代理连接被接口返回403“当前网络环境不支持”，直连成功。若部署环境必须经过代理，可设为true后重新检查连通性。
- 平台若更换同一别名背后的模型，应修改 `EMBEDDING_MODEL_REVISION` 并重建索引；仅凭模型别名和相同维度无法识别服务端静默更换权重。
- 超时最多60秒，批量最多64条，默认每批8条；SDK最多重试一次，不会在失败后切回其他Embedding模型。

`trust_env=false` 只控制 Python 客户端的环境代理，不会关闭系统 VPN、透明代理或 Docker 自身代理。若 Windows 成功而容器返回403，应检查代理工具的分流规则及 Docker Desktop 的容器代理设置，让 `agi.tongji.edu.cn` 走与主机成功请求一致的出口。Docker 的设置支持 No proxy 及域名绕过，具体以[官方代理说明](https://docs.docker.com/desktop/settings-and-maintenance/settings/#proxies)和实际版本界面为准。

此次已通过在 Docker Desktop 的 “Bypass proxy settings for these hosts & domains” 原列表追加 `agi.tongji.edu.cn` 解决容器403，保留 manual configuration 供其他域名使用。只添加局域网地址段，或只在 Fastlink 中添加规则，不会自动将该域名加入 Docker 的绕过列表。

## 编码与检索

复用已有 OpenAI SDK，发送模板要求的 `model`、字符串列表 `input`、`encoding_format=float`。文档保持原文，问题按Qwen格式添加 `Instruct: ...\nQuery: ...`。如果平台已经统一添加检索指令，可将 `EMBEDDING_QUERY_INSTRUCTION` 留空，修改后重新验证并重建索引。

响应按 `index` 排序，检查数量、重复编号、维度、空向量、零向量与非有限数值，再做L2归一化。Milvus继续使用余弦距离；BM25、混合检索、重排、MCP认证检索与父段回填继续复用现有流程。仅BM25查询不调用向量API。

集合元数据记录模型、地址、版本、查询指令、归一化方式和配置指纹，不记录密钥。索引写入、服务检索和健康检查会检查模型身份；同维度的旧模型向量也不能混用。向量缓存额外绑定模型指纹，避免复用旧模型的缓存。

`import-legacy` 保留旧片段的原文并重新调用当前模型编码，不复制旧稠密向量；已有团队版文档使用下述 `prepare-index` 从原文件重建。

## 现有服务迁移

已有文档必须完整重新编码。只改 `.env` 后重启会触发索引不匹配保护。使用现有独立集合重建流程，保留账号、权限和文档版本，不重新上传原文件。

1. 核实没有正在执行的问答或入库任务，保存当前配置、镜像和数据库/原文件备份。
2. 构建新代码镜像，在容器中执行 `scripts/check_embedding.py`，确认API可用。
3. 短暂停止 api、worker、web，使用新镜像运行重建。以下示例沿用当前服务的 `legacy` 解析配置，只更换向量模型：

```powershell
docker compose --env-file .service.env -f compose.service.yaml stop api worker web
docker compose --env-file .service.env -f compose.service.yaml run --rm --no-deps -T api python service_manage.py prepare-index --collection rag_secure_qwen3_20261119 --profile legacy --manifest /app/.service/qwen3-embedding-upgrade.json --apply
```

4. 确认清单 `status=verified`、文档数量完整、`metadata_changed=false`，再将 `.service.env` 的 `SERVICE_COLLECTION` 改为新集合名；索引profile保持与清单一致。创建后不可复用已存在的目标集合或验收清单，重试应使用新的唯一名称。
5. 启动 api、worker、web，检查健康、文档权限、检索结果和会话。新集合会使旧会话的检索上下文失效，历史记录仍保留。

当前普通命令行数据集合配置为 `MILVUS_COLLECTION=rag_zh_qwen3_v1`，与团队服务集合分开；命令行 `data/` 文件需执行自己的 `rag.py ingest`。

重建失败时保持原集合配置，使用更新前镜像及相匹配的环境配置恢复服务。迁移期间原集合只作为恢复材料保留，不参与Qwen运行和效果对照。确认新索引稳定前不自动删除原文件或原集合。

## 数据与费用

调用API会把需要编码的文档片段、问题发送到所配置平台。已有文档重建及后续入库都会产生Embedding调用；使用供应商返回的真实Token用量记入请求追踪，未配置对应模型报价时费用显示unknown。实际业务效果仍需使用人工核对的项目题目评测。

接口报错、模型维度变化不会用旧模型补救，也不会让新的不完整版本替换已就绪文档。此前上传到知识库的说明文档按其上传版本保存；更新仓库说明文件不会自动改写这些文档。
