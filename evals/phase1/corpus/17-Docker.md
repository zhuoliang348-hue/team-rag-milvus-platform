# 公开合成验收样例：Docker

Docker 启动 Milvus 依赖服务时，先启动 etcd 和 MinIO，再启动 Milvus。依赖服务健康后才能正常查询。
