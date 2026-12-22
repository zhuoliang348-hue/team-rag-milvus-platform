# 本地 RAG 项目简介

Milvus 是向量数据库，负责存储由 Embedding 模型生成的向量，以及对应的文本片段和文件来源。

Embedding 模型把文本映射为稠密向量。该项目使用 BAAI/bge-small-zh-v1.5 生成 512 维向量，并在 Milvus 中使用 COSINE 指标进行相似度检索。

RAG 指检索增强生成。用户发出问题后，系统先将问题编码为向量，在 Milvus 中检索出相关的文档片段，将这些内容拼接到提示词中，再交给语言模型生成回答。

这个项目中，Milvus 的默认客户端端口是 19530，WebUI 端口是 9091。Docker 里运行数据库，Windows 主机的 Python 程序通过 localhost:19530 连接它。

本地 Embedding 不需要云端 Embedding API Key。LLM 回答环节使用兼容 OpenAI SDK 的 DeepSeek API，需自行填写 LLM_API_KEY。如果暂时没有 API Key，脚本仍然可以展示向量检索结果。
