"""Streamlit Web UI: document uploads, advanced retrieval, RAG and Agent."""
from __future__ import annotations

import os
import asyncio
import json
import tempfile
import uuid
from pathlib import Path

import streamlit as st
from ui_theme import apply_theme, page_heading

from rag_core import (ROOT, COLLECTION, answer_question, delete_document, generate_answer, ingest,
                      list_documents, milvus, retrieve, save_uploaded_file, update_document)

st.set_page_config(page_title="Milvus RAG Pro", page_icon="📚", layout="wide")
apply_theme()


@st.cache_resource(show_spinner="连接 Milvus...")
def get_db():
    return milvus()


if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "web_" + uuid.uuid4().hex
if 'thread_input' not in st.session_state:
    st.session_state.thread_input = st.session_state.thread_id


page_heading("知识问答", "让本地资料，成为每一次回答的依据。",
             eyebrow="MILVUS RAG PRO", badge="本机工作台")

with st.sidebar:
    st.header("数据库")
    st.code(COLLECTION)
    try:
        connected = get_db().has_collection(COLLECTION)
        if connected:
            st.success("Milvus 已连接，混合集合已就绪")
        else:
            st.warning("Milvus 已连接，但混合集合尚未创建。请导入文档。")
    except Exception as exc:
        connected = False
        st.error(f"连接失败：{exc}")

    st.header("上传知识库")
    uploads = st.file_uploader("上传 PDF / DOCX / TXT / MD", type=["pdf", "docx", "txt", "md"],
                               accept_multiple_files=True,
                               help="单文件最大 20MB；扫描型 PDF 需预先 OCR。")
    if st.button("导入到 Milvus", type="primary", disabled=not uploads):
        try:
            with st.spinner("解析文档、生成 Embedding 并建立 BM25 索引..."):
                paths = [save_uploaded_file(f) for f in uploads]
                result = ingest(paths=paths, db=get_db())
            st.success(f"新增 {result['chunks_added']} 个文本片段")
            if result["skipped_files"]:
                st.info("重复文件已跳过：" + ", ".join(result["skipped_files"]))
            if result['updated_files']:
                st.info('已更新来源：' + ', '.join(result['updated_files']))
        except Exception as exc:
            st.error(f"导入失败：{exc}")

    st.header("检索参数")
    interaction = st.radio("运行模式", ["标准 RAG", "LangGraph Agent"], index=0)
    search_mode = st.selectbox("检索策略（标准 RAG）", ["hybrid", "dense", "bm25"],
                               format_func={"hybrid": "混合检索（推荐）", "dense": "仅语义向量", "bm25": "仅 BM25 关键词"}.get,
                               disabled=interaction == "LangGraph Agent")
    top_k = st.slider("返回片段数", 1, 10, 4)
    rerank = st.checkbox("启用本地 CrossEncoder 重排序（首次需下载模型）",
                         value=False)
    st.caption("Agent 自动选择检索策略；片段数与重排序同时用于标准 RAG 和 Agent 内置检索。MCP 使用工具自身参数。")
    st.header("Agent 高阶功能")
    user_id = st.text_input("用户 ID（长期偏好记忆）", value="local",
                            help="不同 ID 的长期偏好彼此隔离；不要将此演示 ID 当作用户认证")
    enable_mcp = st.checkbox("启用本地 MCP 工具", value=False,
                             help="通过 LangChain MCPAdapter 连接只读 mcp_server.py")

    if st.button("清空屏幕聊天记录"):
        st.session_state.messages = []
        # Make a new ID so the agent doesn't keep the previous thread history.
        st.session_state.thread_id = "web_" + uuid.uuid4().hex
        st.session_state.thread_input = st.session_state.thread_id
        st.rerun()

    st.divider()
    st.caption("Agent 会话 ID（可手动保存，重启后继续）：")
    new_thread = st.text_input("thread_id", key='thread_input',
                               help="相同 ID 恢复 SQLite 会话记忆；勿与其他用户共享")
    if new_thread and new_thread != st.session_state.thread_id:
        st.session_state.thread_id = new_thread[:100]
        st.session_state.messages = []
        st.rerun()

    if connected:
        with st.expander("已入库文档"):
            try:
                docs = list_documents(db=get_db())
                st.write("\n".join(f"• {d}" for d in docs) or "暂无文档")
                if docs:
                    selected_source = st.selectbox('选择要管理的文档', docs)
                    replacement = st.file_uploader('替换为同格式的新版本',
                                                   type=[Path(selected_source).suffix.lstrip('.')], key='replacement:' + selected_source)
                    if st.button('更新选中文档', disabled=replacement is None):
                        try:
                            with st.spinner('更新文档并保留原文件备份...'):
                                with tempfile.TemporaryDirectory() as folder:
                                    path = save_uploaded_file(replacement, Path(folder))
                                    update_document(selected_source, path, db=get_db())
                            st.success('文档已更新，来源名保持不变，旧版本已从索引移除。')
                        except Exception as exc:
                            st.error(f'更新失败：{exc}')
                    archive_original = st.checkbox('同时归档原文件，避免重新导入', value=True)
                    confirm_delete = st.checkbox('确认删除选中文档的全部索引片段', key='delete-confirm:' + selected_source)
                    if st.button('删除选中文档', disabled=not confirm_delete):
                        try:
                            result = delete_document(selected_source, archive_file=archive_original, db=get_db())
                            st.session_state.document_notice = f"已删除 {result['chunks_deleted']} 个片段。原文件按所选方式处理。"
                            st.rerun()
                        except Exception as exc:
                            st.error(f'删除失败：{exc}')
            except Exception as exc:
                st.caption(f"无法列出文档：{exc}")


def show_sources(sources: list[dict]):
    if not sources:
        return
    with st.expander(f"🔎 检索依据（{len(sources)} 条）", expanded=False):
        for i, item in enumerate(sources, 1):
            src = item.get("source", "未知文件")
            page = f" · 第 {item['page']} 页" if item.get("page") else ""
            score = (f" · {item['score_kind']}={item['score']:.4f}"
                     if "score" in item else "")
            st.markdown(f"**[{i}] {src}{page}{score}**")
            st.text(str(item.get("text", ""))[:1000])


if st.session_state.get('document_notice'):
    st.success(st.session_state.pop('document_notice'))


def show_tools(calls: list[dict]):
    if not calls:
        return
    with st.expander(f"🛠 Agent 工具调用（{len(calls)} 次）"):
        for call in calls:
            st.markdown("**" + call["tool"] + "**")
            st.code(call["output"], language="json" if call["tool"] != "calculator" else "text")


with st.expander("🔬 检索实验：并排比较 Dense / BM25 / Hybrid"):
    compare_query = st.text_input("比较同一个问题的三种检索结果", key="compare_query",
                                  placeholder="例如：Milvus 的主要用途是什么？")
    if st.button("运行三路检索对比", disabled=not compare_query.strip()):
        try:
            with st.spinner("正在对比三种检索..."):
                compared = {mode: retrieve(compare_query, mode=mode, k=3, db=get_db())
                            for mode in ["dense", "bm25", "hybrid"]}
            for column, mode in zip(st.columns(3), ["dense", "bm25", "hybrid"]):
                with column:
                    st.subheader(mode.upper())
                    if not compared[mode]:
                        st.info("没有命中")
                    for i, hit in enumerate(compared[mode], 1):
                        st.caption(f"{i}. {hit['source']} · {hit['score_kind']}: {hit['score']:.4f}")
                        st.text(hit["text"][:160])
            st.caption("三种分数定义不同，只比较各列内部排序，不能横向比较数值大小。")
        except Exception as exc:
            st.error(f"检索对比失败：{exc}")


with st.expander('质量评测：标注集与回归报告'):
    st.caption('默认评测集针对 sample_knowledge.md；可上传自己的 JSONL 标注集。检索指标不代表答案事实正确。')
    evaluation_dataset = st.file_uploader('评测集（JSONL）', type=['jsonl'], key='evaluation_dataset')
    evaluation_mode = st.selectbox('评测检索策略', ['bm25', 'dense', 'hybrid'])
    evaluate_answers = st.checkbox('同时生成答案并检查关键词与引用（会调用模型 API）', value=False)
    if st.button('运行质量评测'):
        try:
            from evaluation import evaluate_file
            if evaluate_answers and not os.getenv('LLM_API_KEY', '').strip():
                raise ValueError('生成答案需要配置 LLM_API_KEY')
            with st.spinner('运行评测中...'), tempfile.TemporaryDirectory() as folder:
                dataset = ROOT / 'evals/sample_cases.jsonl'
                if evaluation_dataset:
                    dataset = Path(folder) / 'cases.jsonl'
                    dataset.write_bytes(evaluation_dataset.getvalue())
                report = evaluate_file(dataset, Path(folder) / 'report.json', retriever=retrieve,
                                       answerer=generate_answer if evaluate_answers else None,
                                       mode=evaluation_mode, k=top_k, rerank=rerank)
                st.session_state.evaluation_report = report
        except Exception as exc:
            st.error(f'评测失败：{exc}')
    if st.session_state.get('evaluation_report'):
        report = st.session_state.evaluation_report
        st.write({'用例数': report['case_count'], '错误数': report['error_count'],
                  '检索设置': report['settings'], **report['metrics']})
        st.download_button('下载完整评测报告', json.dumps(report, ensure_ascii=False, indent=2),
                           file_name='evaluation.json', mime='application/json')


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources", []))
        show_tools(msg.get("tool_calls", []))
        if msg.get('retrieval_query'):
            st.caption('检索问题：' + msg['retrieval_query'])

question = st.chat_input("向知识库提问，例如：Milvus 和 DeepSeek 各负责什么？")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("检索并生成回答中..."):
                if interaction == "标准 RAG":
                    result = answer_question(question, history=st.session_state.messages[:-1],
                                             mode=search_mode, k=top_k, rerank=rerank, db=get_db())
                else:
                    from agent_graph import agent_reply_async

                    result = asyncio.run(agent_reply_async(
                        question, st.session_state.thread_id,
                        user_id=user_id.strip(), enable_mcp=enable_mcp, top_k=top_k, rerank=rerank))
            if result.get('retrieval_query'):
                st.caption('检索问题：' + result['retrieval_query'])
            if result.get("route"):
                st.caption(f"🧭 路由：{result['route']} → {result.get('retrieval_mode', 'hybrid')}"
                           f"（{result.get('route_reason', '')}）")
            if result.get("mcp_tools"):
                st.caption("🔌 MCP 已发现工具：" + ", ".join(result['mcp_tools']))
            st.markdown(result["answer"])
            show_sources(result.get("sources", []))
            show_tools(result.get("tool_calls", []))
            st.session_state.messages.append({
                "role": "assistant", "content": result["answer"],
                "sources": result.get("sources", []),
                "tool_calls": result.get("tool_calls", []),
                "retrieval_query": result.get('retrieval_query', ''),
            })
            st.session_state.messages[-2]['retrieval_query'] = result.get('retrieval_query', '')
        except Exception as exc:
            st.error(f"回答失败：{exc}")
