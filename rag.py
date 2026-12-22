"""CLI: compatible ingest/ask/chat, plus compare/status/agent modes.

python rag.py ingest
python rag.py ask "Milvus 有什么用途？" --mode hybrid --rerank
python rag.py compare "BM25 与稠密向量有何区别？"
python rag.py agent --thread my_chat
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from rag_core import (ROOT, COLLECTION, answer_question, delete_document, generate_answer,
                      ingest, list_documents, retrieve, update_document)


def print_hits(hits):
    if not hits:
        print("未检索到相关片段")
    for i, hit in enumerate(hits, 1):
        page = f" 第{hit['page']}页" if hit["page"] else ""
        print(f"[{i}] {hit['source']}{page} | {hit['score_kind']}={hit['score']:.4f}")
        print(hit["text"][:240].replace("\n", " "))


def main():
    parser = argparse.ArgumentParser(description="Milvus RAG Pro：混合检索、Web 与 Agent")
    subs = parser.add_subparsers(dest="command", required=True)
    p_ingest = subs.add_parser("ingest", help="导入 data/ 文档到新版混合集合")
    p_ingest.add_argument("--reset", action="store_true", help="仅清空新版集合并重新导入；不可撤销")
    p_update = subs.add_parser('update', help='更新选定来源，并备份原文件')
    p_update.add_argument('source', help='status 中显示的相对来源名')
    p_update.add_argument('replacement', type=Path, help='同格式的新文件路径')
    p_delete = subs.add_parser('delete', help='删除一个来源的索引，默认归档原文件')
    p_delete.add_argument('source')
    p_delete.add_argument('--yes', action='store_true', help='确认删除选定来源')
    p_delete.add_argument('--keep-file', action='store_true', help='保留 data/ 原文件，重新导入时会恢复索引')
    p_ask = subs.add_parser("ask", help="检索并生成一次回答")
    p_ask.add_argument("question")
    p_ask.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    p_ask.add_argument("--rerank", action="store_true", help="额外下载本地 CrossEncoder 并重排序")
    p_ask.add_argument("--top-k", type=int, default=4)
    p_chat = subs.add_parser("chat", help="多轮输入（标准 RAG 模式）")
    p_chat.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    p_chat.add_argument("--rerank", action="store_true")
    p_compare = subs.add_parser("compare", help="比较三种检索的命中结果")
    p_compare.add_argument("question")
    p_agent = subs.add_parser("agent", help="LangGraph 带 SQLite 会话记忆的 Agent")
    p_agent.add_argument("--thread", default="cli_demo", help="同一个 thread 值可恢复对话")
    p_agent.add_argument("--user", default="local", help="记忆隔离的用户ID，跨线程使用相同ID可访问长期偏好")
    p_agent.add_argument("--mcp", action="store_true", help="启用本地只读 MCP 工具")
    p_agent.add_argument('--top-k', type=int, default=4)
    p_agent.add_argument('--rerank', action='store_true')
    p_eval = subs.add_parser('evaluate', help='运行标注集并导出可复现的质量报告')
    p_eval.add_argument('--dataset', type=Path, default=ROOT / 'evals/sample_cases.jsonl')
    p_eval.add_argument('--output', type=Path, default=ROOT / 'artifacts/evaluation.json')
    p_eval.add_argument('--mode', choices=['dense', 'bm25', 'hybrid'], default='hybrid')
    p_eval.add_argument('--top-k', type=int, default=4)
    p_eval.add_argument('--rerank', action='store_true')
    p_eval.add_argument('--rewrite', choices=['rules', 'auto', 'off'], default='rules')
    p_eval.add_argument('--answers', action='store_true', help='调用配置的大模型，增加答案关键词与引用检查')
    p_eval.add_argument('--min-recall', type=float, default=None, help='回归检查门槛，0 到 1')
    p_eval.add_argument('--quality', choices=['guarded', 'off'], default='guarded')
    p_eval.add_argument('--judge-answers', action='store_true', help='额外使用参考答案进行模型评审，需 --answers')
    p_eval.add_argument('--min-correct-refusal', type=float)
    p_eval.add_argument('--max-false-refusal', type=float)
    p_eval.add_argument('--max-p95-ms', type=float)
    subs.add_parser("status", help="打印新版集合中的文档名称")
    subs.add_parser("mcp-check", help="通过真实 MCP 握手发现工具，并执行只读状态检查")
    args = parser.parse_args()
    if getattr(args, 'judge_answers', False) and not args.answers:
        parser.error('--judge-answers 需要 --answers')
    if hasattr(args, 'top_k') and not 1 <= args.top_k <= 50:
        parser.error('--top-k 必须在 1 到 50 之间')
    if getattr(args, 'min_recall', None) is not None and not 0 <= args.min_recall <= 1:
        parser.error('--min-recall 必须在 0 到 1 之间')
    for name in ('min_correct_refusal', 'max_false_refusal'):
        if getattr(args, name, None) is not None and not 0 <= getattr(args, name) <= 1:
            parser.error('拒答指标门槛必须在 0 到 1 之间')

    try:
        if args.command == "ingest":
            r = ingest(reset=args.reset)
            print(f"导入成功：{r['collection']}，新增 {r['chunks_added']} 个片段")
            if r["skipped_files"]:
                print("跳过重复文件：", ", ".join(r["skipped_files"]))
            if r['updated_files']:
                print('已替换旧版本：', ', '.join(r['updated_files']))
        elif args.command == 'update':
            print(json.dumps(update_document(args.source, args.replacement), ensure_ascii=False, indent=2))
        elif args.command == 'delete':
            if not args.yes:
                parser.error('请核对来源名后添加 --yes 确认删除')
            print(json.dumps(delete_document(args.source, archive_file=not args.keep_file), ensure_ascii=False, indent=2))
        elif args.command == 'evaluate':
            import os
            from evaluation import evaluate_file
            from conversation import query_model
            from quality import QualityConfig, LLMJudge
            if args.judge_answers:
                from evaluation import load_cases
                if any(not str(case.get('reference_answer', '')).strip() for case in load_cases(args.dataset)):
                    raise ValueError('--judge-answers 需要每题提供 reference_answer')
            if args.answers and not os.getenv('LLM_API_KEY', '').strip():
                raise ValueError('--answers 需要 LLM_API_KEY')
            report = evaluate_file(args.dataset, args.output, retriever=retrieve,
                                   answerer=generate_answer if args.answers else None,
                                   mode=args.mode, k=args.top_k, rerank=args.rerank,
                                   rewrite_mode=args.rewrite,
                                   quality_config=QualityConfig(mode=args.quality),
                                   review_judge=LLMJudge() if args.judge_answers else None,
                                   rewrite_model=query_model(mode='auto') if args.rewrite == 'auto' else None)
            print(json.dumps({'metrics': report['metrics'], 'errors': report['error_count'],
                              'report': str(args.output.resolve())}, ensure_ascii=False, indent=2))
            recall = report['metrics'].get('recall')
            failed = bool(report['error_count'])
            for metric, limit, minimum in (
                ('recall', args.min_recall, True),
                ('judged_correct_refusal' if args.judge_answers else 'correct_refusal', args.min_correct_refusal, True),
                ('judged_false_refusal' if args.judge_answers else 'false_refusal', args.max_false_refusal, False)):
                value = report['metrics'].get(metric)
                if limit is not None and (value is None or (value < limit if minimum else value > limit)):
                    failed = True
            p95 = report.get('performance', {}).get('latency_p95_ms')
            if args.max_p95_ms is not None and (p95 is None or p95 > args.max_p95_ms):
                failed = True
            if failed:
                parser.exit(status=1, message='质量检查未通过，详情见报告。\n')
        elif args.command == "mcp-check":
            async def check_mcp():
                from mcp_client import local_mcp_adapter
                async with local_mcp_adapter() as adapter:
                    tools = await adapter.list_tools()
                    print("MCP 工具发现成功：", [t.name for t in tools])
                    status = next((t for t in tools if t.name == "milvus_status"), None)
                    if status is None:
                        raise RuntimeError("MCP 未发现 milvus_status 工具")
                    print("Milvus MCP 状态检查：", await status.ainvoke({}))
            asyncio.run(check_mcp())
        elif args.command == "status":
            print("当前集合：", COLLECTION)
            for path in list_documents():
                print(" -", path)
        elif args.command == "compare":
            for mode in ["dense", "bm25", "hybrid"]:
                print("\n========", mode.upper(), "========")
                print_hits(retrieve(args.question, mode=mode, k=4))
        elif args.command == "ask":
            hits = retrieve(args.question, mode=args.mode, k=max(1, args.top_k),
                            rerank=args.rerank)
            print_hits(hits)
            print("\n==== RAG 回答 ====\n", generate_answer(args.question, hits))
        elif args.command == "chat":
            print("标准 RAG 聊天；输入 exit 退出（支持本次进程内的多轮查询改写；持久记忆请使用 agent）")
            history = []
            while (question := input("\n问题> ").strip()).lower() not in {"exit", "quit", "q"}:
                if question:
                    result = answer_question(question, history=history, mode=args.mode, rerank=args.rerank)
                    print('检索问题：', result['retrieval_query'])
                    print_hits(result['sources'])
                    print("\n==== 回答 ====\n", result['answer'])
                    history.extend([{'role': 'user', 'content': question, 'retrieval_query': result['retrieval_query']},
                                    {'role': 'assistant', 'content': result['answer']}])
        elif args.command == "agent":
            from agent_graph import agent_reply_async

            print(f"Agent 已启动；用户：{args.user}；会话：{args.thread}；MCP：{args.mcp}；输入 exit 退出")
            while (question := input("\n问题> ").strip()).lower() not in {"exit", "quit", "q"}:
                if question:
                    result = asyncio.run(agent_reply_async(question, args.thread, user_id=args.user,
                                                           enable_mcp=args.mcp, top_k=args.top_k, rerank=args.rerank))
                    print(f"路由：{result.get('route')} / {result.get('retrieval_mode')} | {result.get('route_reason')}")
                    print('检索问题：', result.get('retrieval_query'))
                    print("\n", result["answer"])
                    if result["tool_calls"]:
                        print("调用工具：", ", ".join(x["tool"] for x in result["tool_calls"]))
    except (EOFError, KeyboardInterrupt):
        print("\n已退出")
    except Exception as exc:
        parser.exit(status=1, message=f"操作失败：{exc}\n")


if __name__ == "__main__":
    main()
