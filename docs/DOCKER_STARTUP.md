# Docker 启动排查与手动配置

2026-11-17 复核结果：Docker Desktop 4.99.0、引擎 29.9.3、WSL 2.4.11.0 正常响应。日志显示引擎在当天 09:33 完成初始化，当前数据位于 `D:\DockerData\live\DockerDesktopWSL`。

前一晚 C 盘耗尽后出现 WSL 无响应。用户重启 Windows 并迁移数据后，该异常已消失；没有证据表明需要重装或重置 Docker。

引擎正常后，原有 `milvus-etcd`、`milvus-minio`、`milvus-standalone` 仍停止。检查发现三者重启策略均为 `no`，因此不会随 Docker 引擎恢复而自动启动。已启动现有容器并确认全部健康，原知识库仍有 98 条记录。

## 希望容器以后自动恢复时

按用户偏好，本次没有修改 Docker 界面设置或原容器重启策略。若希望以后启动 Docker 时自动恢复这些容器，可自行在 PowerShell 执行：

```powershell
docker update --restart unless-stopped milvus-etcd milvus-minio milvus-standalone
```

这会修改现有容器的重启策略，不重建容器。`unless-stopped` 会尊重主动停止的操作；如果自行停止了容器，下次仍需手动启动。

重启策略语义和现有容器修改方法见 [Docker 官方说明](https://docs.docker.com/engine/containers/start-containers-automatically/)。

如果提示找不到 `docker`，本机安装位置为：

```powershell
& "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin\docker.exe" update --restart unless-stopped milvus-etcd milvus-minio milvus-standalone
```

手动启动现有数据库容器的命令：

```powershell
docker start milvus-etcd milvus-minio
docker start milvus-standalone
docker ps
```

已有数据盘备份保留在 `D:\DockerData\backup-20261116`，该备份对应迁移前状态，后续新增数据仍需另行备份。多人服务采用独立集合和数据库，其部署配置已设置后台服务重启策略，见 [MULTIUSER.md](MULTIUSER.md)。
