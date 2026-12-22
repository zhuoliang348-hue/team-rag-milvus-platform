# 团队知识库：使用、部署与恢复

普通成员的操作步骤和策略选择见[用户手册](USER_GUIDE.md)；当前Qwen模型和索引迁移状态见[Qwen接入说明](QWEN_EMBEDDING.md)。

本轮增加独立的多人服务入口。已有 `web_app.py`、`rag.py`、`mcp_server.py` 继续用于受信任的本机维护；公网代理只连接新的 `service_web.py` 与 `rag_service.api`。

## 架构与权限

```mermaid
flowchart LR
    U[团队网页] --> A[FastAPI 认证与授权]
    M[认证 MCP / 外部应用] --> A
    A --> P[(PostgreSQL 用户、权限、文档、会话)]
    A --> R[RAG / LangGraph]
    R --> V[(独立 Milvus 服务集合)]
    A --> F[私有文件存储]
    W[后台任务进程] --> P
    W --> V
    W --> F
```

登录使用 Argon2 密码哈希和可撤销的随机访问令牌，数据库只保存令牌哈希。没有公开注册或默认登录密码。系统管理员通过本机终端创建，普通账号由管理员创建。身份只能来自服务器校验过的令牌，不接受客户端传入 `user_id`。

| 身份 | 权限 |
| --- | --- |
| 系统管理员 | 创建账号与组织、停用账号、管理全局知识库、查看操作审计 |
| 组织管理员 | 管理本组织成员和知识库，包括组织内私有文档 |
| 知识库管理员 | 管理本知识库成员和全部文档 |
| 编辑者 | 上传文档，管理自己的私有文档及本知识库共享文档 |
| 只读成员 | 读取有权访问的文档、检索和问答；不能上传、修改、删除 |

组织的只读角色会限制知识库写权限。组织编辑者可以创建知识库并成为该知识库管理员。组织成员仍需获得知识库授权才能访问；组织管理员和系统管理员继承管理范围内的访问权。

文档默认私有，仅所有者和所属范围管理员可见。可共享给全部知识库成员，或指定已有知识库成员只读。编辑者不能修改别人共享给自己的私有文档。修改共享配置须提交 `expected_revision`，过期修改返回 409，避免覆盖其他人的授权。

Dense、BM25 和 Hybrid 两路均在检索前加入组织、知识库、文档、当前版本及索引批次过滤；返回后再次核对元数据权限。没有授权文档时直接返回空结果。原文件位于 UUID 私有路径，下载必须经过接口鉴权。

网页文件、旧档案和评测报告不进入 Streamlit 的通用静态下载缓存。下载链接使用 60 秒、单次凭证，实际下载时重新核对父登录会话、当前文档版本和权限；注销、撤销授权、版本变更会使旧链接失效。模型回答以纯文本显示，不自动请求模型生成的外部图片资源。

## 本机开始使用

在项目目录执行；新服务配置与原 `.env` 分开保存。

```powershell
cd D:\RAG-Milvus-Pro-Advanced\RAG-Milvus-Pro-Advanced
& ".\.venv\Scripts\python.exe" -m pip install -r requirements-service.txt
& ".\.venv\Scripts\python.exe" scripts\init_service_config.py --mode local
& ".\.venv\Scripts\python.exe" service_manage.py init
& ".\.venv\Scripts\python.exe" service_manage.py create-admin --username admin
```

密码通过终端隐藏输入，两次确认，不写入命令行或日志。已有 `.service.env` 时配置生成器会拒绝覆盖；需要切换部署方式时手工合并模板。

本地默认使用独立 SQLite，方便快速验证。分别在三个终端运行：

```powershell
# 终端1：服务接口，默认仅本机可访问
& ".\.venv\Scripts\python.exe" -m uvicorn rag_service.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
# 终端2：后台入库任务
& ".\.venv\Scripts\python.exe" service_worker.py
# 终端3：团队网页
& ".\.venv\Scripts\python.exe" -m streamlit run service_web.py --server.address 127.0.0.1 --server.port 8502
```

打开 `http://localhost:8502`。管理员登录后创建普通账号，在“成员与共享”中加入组织、分配知识库角色；然后上传文档。上传返回后台任务，点击刷新查看入库状态。入库完成后创建会话开始问答。

开发模式接口文档位于 `http://localhost:8000/docs`。生产模式关闭交互式文档页面，必须使用 PostgreSQL。

网页现使用侧边导航和底部聊天输入框，发送第一个问题时可自动创建会话。新版界面、更新方法与页面说明见 [网页工作台](WEB_UI.md)。

## 主要接口

请求使用 `Authorization: Bearer <token>`，登录接口返回令牌。密码修改会撤销该账号的全部会话；账号停用会同时撤销访问令牌。

| 接口 | 功能 |
| --- | --- |
| `POST /auth/login`、`POST /auth/logout`、`GET /auth/me` | 登录、退出和身份 |
| `POST /auth/password` | 修改密码并退出全部登录 |
| `POST /tokens`、`GET /tokens`、`DELETE /tokens/{id}` | 外部应用令牌与撤销 |
| `/admin/users`、`/organizations` | 账号和组织管理 |
| `/organizations/{id}/members/{user}` | 组织成员角色与移除 |
| `/knowledge-bases`、`/knowledge-bases/{id}/members/{user}` | 知识库和成员授权 |
| `GET/POST /knowledge-bases/{id}/documents` | 有权访问的文档与上传 |
| `POST /documents/{id}/versions` | 提交文档新版本 |
| `GET/PUT /documents/{id}/permissions` | 查询和更新完整共享配置 |
| `GET /documents/{id}/download`、`DELETE /documents/{id}` | 鉴权下载和删除 |
| `GET /jobs/{id}`、`POST /jobs/{id}/retry` | 作业状态与重试 |
| `POST /search` | 受权限限制的三种检索 |
| `/threads`、`/threads/{id}/messages`、`/threads/{id}/turns` | 本人会话、问答和历史 |
| `POST /knowledge-bases/{id}/evaluate` | 使用当前权限运行标注集评测 |
| `GET /admin/audit` | 系统管理员操作审计 |
| `/archives`、`/archives/{id}/download` | 本人迁入的旧会话档案 |

API 令牌可限定知识库与操作范围；默认只有 `knowledge:read`，不能上传、创建新令牌或发起模型问答。需要问答时显式赋予 `knowledge:ask`。令牌最长 7 天。网页创建的 MCP 令牌默认绑定当前知识库、只读、24 小时。

知识库创建、成员目录、成员角色和文档共享配置需要交互式登录。即使令牌由管理员创建并拥有 `documents:write`，也只能在授权范围内读写文档，不能借此扩大成员或文档授权。

## 文档版本、作业与会话

文档上传、更新采用数据库持久作业。后台进程用数据库租约领取任务；PostgreSQL 使用行锁与 `SKIP LOCKED`，中断任务在租约过期后可以被其他进程接管。每次执行有独立索引批次，旧执行者失去租约后不能发布结果。

新片段先写入暂存批次、核验完整性，再在数据库事务中切换当前版本指针；检索只允许命中该指针。旧版本在切换后立即不可检索，后续清理失败不会使其重新可见。更新失败时原可用版本保留。逻辑删除立即撤销检索和下载权限，后台再清理索引。原始文件保留在私有存储用于归档和恢复，不自动永久擦除。

会话 ID 由服务生成并与登录用户绑定。同一会话同时只允许一个回答；每个服务进程最多并行 4 个回答，总执行时间限制为 120 秒。中断的工具流程切换 checkpoint epoch，后续请求不会重用不完整的工具序列。

权限或文档版本变化会重置后续问答上下文；历史内容仍保存在数据库，但旧上下文不会继续显示或注入模型。工具保存的长期偏好按用户与知识库可读文档版本范围隔离，防止已撤销文档通过偏好值再次进入回答。相同授权范围内可跨会话使用，用户请求忘记某键时会删除该用户所有上下文中的该键。

Agent checkpoint 只保留近期完整轮次作为执行上下文，独立问答记录继续持久保存。PostgreSQL 使用官方 LangGraph saver 和连接池；通过线程桥接兼容 Windows 的 MCP 子进程事件循环，避免全局更换事件循环造成协议工具不可用。

## MCP

多人服务使用 `secure_mcp_server.py`，该服务只调用认证 API，不直接查询 Milvus。

配置兼容客户端的启动命令为当前虚拟环境 Python，脚本参数为 `secure_mcp_server.py`，并向该进程注入：

```dotenv
SERVICE_API_URL=https://你的域名/api
SERVICE_ACCESS_TOKEN=从团队网页创建的当前知识库只读令牌
SERVICE_KB_ID=目标知识库ID
```

本机验证可使用 `http://127.0.0.1:8000`；远程连接要求 HTTPS。访问令牌不应出现在聊天、URL 或 Git 配置中。API 客户端不自动使用系统代理，避免本机请求和令牌被意外转发。

网页 Agent 勾选认证 MCP 时，后端派发短期、只读、绑定当前知识库的子令牌，并在本轮结束时撤销；父登录会话退出或失效，子令牌随之失效。

## Docker 与公网入口

已有 Milvus 继续使用，新部署不会接管或重新创建旧 Milvus 容器。先准备现有 `.env` 中的模型与 Milvus 配置，再生成独立部署配置：

```powershell
# 仅在尚无 .service.env 时使用；数据库的两个密码会分别随机生成
& ".\.venv\Scripts\python.exe" scripts\init_service_config.py --mode docker
docker compose --env-file .service.env -f compose.service.yaml config --quiet
docker compose --env-file .service.env -f compose.service.yaml build
docker compose --env-file .service.env -f compose.service.yaml up -d postgres db-init
docker compose --env-file .service.env -f compose.service.yaml run --rm api python service_manage.py create-admin --username admin
docker compose --env-file .service.env -f compose.service.yaml up -d api worker web
```

应用数据库账号为普通 PostgreSQL 角色，不具备创建角色、创建数据库和超级用户权限。数据库初始化由独立任务完成。镜像以非 root 用户运行，CPU PyTorch 镜像避免下载不使用的 CUDA 运行库；原文件、模型缓存和 PostgreSQL 数据分别持久化。默认只映射本机 8000、8502，不映射新 PostgreSQL 端口。

本地 Milvus 在容器中默认通过 `host.docker.internal:19530` 访问；Linux Docker 使用 host-gateway 映射。若 Milvus 在别处，设置 `SERVICE_MILVUS_URI`。使用本地模型路径时，需要额外只读挂载模型并改成容器内路径。

公网阶段在 `.service.env` 设置真实 `SERVICE_DOMAIN`，将域名加入 `SERVICE_ALLOWED_HOSTS`，解析到目标服务器，再启动显式 public profile：

同时设置 `SERVICE_PUBLIC_API_URL=https://你的域名/api`，供浏览器的一次性下载链接使用；本机 Docker 验证默认使用 `http://localhost:8000`。

```powershell
docker compose --env-file .service.env -f compose.service.yaml --profile public up -d gateway
```

Caddy 提供 HTTPS，网页位于根路径，服务接口位于 `/api`。域名、服务器及证书签发条件由部署方提供。**现有 Milvus、etcd、MinIO 端口也必须限制在可信网络/本机，或启用相应鉴权；只加应用登录不能保护绕过应用直接访问数据库的请求。** 本次未修改这些现有容器的端口和账号配置。旧本机 Web 界面不能加入公网代理。

这是一套小团队部署基础，尚未接入单位 SSO/MFA、跨地域容灾或完成大型负载下的容量认证。上线容量应按实际服务器和模型评测。

## 旧数据迁移

迁移不删除原集合。先建立管理员和目标知识库，默认预览：

```powershell
& ".\.venv\Scripts\python.exe" service_manage.py import-legacy --owner admin --kb 目标知识库ID
# 核对预览后导入；当前Qwen版本会将旧片段原文重新编码，不能直接复用旧模型向量
& ".\.venv\Scripts\python.exe" service_manage.py import-legacy --owner admin --kb 目标知识库ID --apply --import-chat
```

归属必须是有效系统管理员，导入文档默认私有。迁移按“原集合、来源、内容哈希、目标知识库、所有者”去重，中断后重跑可继续。旧来源有多个内容版本时分开标记，不自动猜测最新版；管理员应核对后再共享。

原文件存在且哈希匹配时复制原文件；否则用原片段恢复为标记为 `_extracted.md` 的文本，保留可检索内容，不伪称原始 PDF/Word 已恢复。当前版本将片段文本按所配置的 Qwen 模型重新编码，目标集合须与该模型配置匹配；旧集合保持只读。

旧 SQLite 会话与偏好通过只读连接备份为管理员的独立档案，可在“账号与审计”下载；不将未核实身份的旧记录自动绑定普通账号，也不直接送入模型。原 SQLite 不被修改。

Docker 中运行迁移时，可用一次性管理进程把旧项目只读挂载至 `/legacy`，设置 `LEGACY_ROOT=/legacy`；不要把旧 `.env` 或 SQLite 挂载给公网网页。

## 备份、恢复与维护

Docker 部署的备份包括 PostgreSQL 自定义格式转储、私有原始文件及校验清单，不包含 API 密钥。备份中含原文、密码哈希和历史信息，应置于受控存储，传出服务器时加密。

```powershell
& ".\.venv\Scripts\python.exe" scripts\service_backup.py backup
# 恢复会停止本服务，替换服务数据库；请先核对备份目录
& ".\.venv\Scripts\python.exe" scripts\service_backup.py restore --directory backups\备份目录 --admin admin --yes
```

恢复前检查文件哈希和 tar 路径，数据库以单事务恢复。随后在新 Milvus 集合中从原文件重建当前文档，成功后才切换集合配置并启动应用，同时撤销旧登录凭证。原 Milvus 集合不删除。重建失败会保持停服并要求检查失败任务，不能带着半成品恢复公开服务。

恢复会先停止内置公网网关，成功后只启动本机应用，网关保持停止。账号状态、密码哈希和授权也会回到备份时点；管理员应先核对和修正这些信息、确认当前密钥，再手动启动 `gateway`。使用其他公网代理时，须先由运维关闭该入口并在核对后恢复。备份不包含 `.env` 和 `.service.env`，部署密码和模型密钥需另外妥善保存。

```powershell
# 维护不删除原始文件；清理过期令牌/限流记录及超过24小时的孤立索引批次
& ".\.venv\Scripts\python.exe" service_manage.py maintenance
# 管理员忘记密码时，通过可信本机终端重置并撤销其全部会话
& ".\.venv\Scripts\python.exe" service_manage.py reset-password admin
```

## 验证与技术参考

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```

默认测试使用临时 SQLite 和模拟模型，不访问原知识库、不调用模型 API。真实 PostgreSQL 与完整服务测试需要先启动独立测试数据库，再设置 `RUN_SERVICE_POSTGRES=1` 或 `RUN_SERVICE_LIVE=1`；见测试运行脚本和 `artifacts/` 中的验证记录。真实 Milvus 测试仅创建/清理唯一命名的验证集合，并核对旧集合元数据未变。

```powershell
# 自动启动带验证标签的临时 PostgreSQL，运行三组测试并清理容器
& ".\.venv\Scripts\python.exe" scripts\verify_service.py
```

测试脚本只管理唯一 `rag-service-pg-*` 名称且带验证标签的容器，日志写入 `artifacts/service-verification/`。需要本机 Milvus 可连接；不会覆盖真实账号数据库。

技术依据：[FastAPI 安全与 Argon2](https://fastapi.tiangolo.com/tutorial/security/oauth2-jwt/)、[SQLAlchemy 并发版本控制](https://docs.sqlalchemy.org/en/20/orm/versioning.html)、[Milvus 多租户](https://milvus.io/docs/multi_tenancy.md)、[LangGraph PostgreSQL saver](https://reference.langchain.com/python/langgraph.checkpoint.postgres)、[Psycopg 连接池](https://www.psycopg.org/psycopg3/docs/api/pool.html)。
