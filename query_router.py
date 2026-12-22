"""Explicit retrieval routing: heuristic is reliable, optional LLM is best-effort."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal

Route = Literal['knowledge', 'agent']
Mode = Literal['dense', 'bm25', 'hybrid']

@dataclass(frozen=True)
class RouteDecision:
    route: Route
    mode: Mode
    reason: str


def heuristic_route(question: str) -> RouteDecision:
    q = question.strip().lower()
    if not q:
        return RouteDecision('agent', 'hybrid', '空问题')
    # Tool or long-term memory intent: let the agent select registered tools.
    if re.search(r'(计算|算一下|等于多少|多少乘|[\d\)]+\s*[+*×÷/]\s*[\d\(]+|有哪些文件|文件清单|记住|保存偏好|记得我的|我的偏好|忘记|删除偏好|上次|刚才|之前问|历史对话|mcp|数据库状态)', q):
        return RouteDecision('agent', 'hybrid', '工具、MCP 或记忆类问题')
    if re.search(r'^(你好|嗨|谢谢|再见|你是谁|hello|hi)[!！。.？?\s]*$', q):
        return RouteDecision('agent', 'hybrid', '非知识库闲聊')
    if re.search(r'(关键词|原文|精确匹配|特定术语|包含.*字符|出现.*词)', q):
        return RouteDecision('knowledge', 'bm25', '精确词汇匹配')
    if re.search(r'(含义|为什么|原理|如何理解|通俗解释|语义|概念)', q) and not re.search(r'(比较|对比|综合|区别|异同)', q):
        return RouteDecision('knowledge', 'dense', '概念语义问题')
    return RouteDecision('knowledge', 'hybrid', '默认混合检索以兼顾召回')


def route_question(question: str, model=None) -> RouteDecision:
    """Optional LLM route; falls back to deterministic rules for API incompatibilities."""
    if os.getenv('ROUTER_MODE', 'rules').lower() != 'llm' or model is None:
        return heuristic_route(question)
    try:
        from pydantic import BaseModel, Field
        class Decision(BaseModel):
            route: Route = Field(description='knowledge: consult indexed documents; agent: compute, memory, list files, MCP, or casual chat')
            mode: Mode = Field(description='bm25 for exact terms, dense for concepts, hybrid otherwise')
            reason: str = Field(description='Short reason in Chinese')
        router = model.with_structured_output(Decision, method='function_calling')
        data = router.invoke([
            ('system', '你是查询路由器。优先选择knowledge进行事实查证；仅工具、会话记忆、MCP或普通闲聊选择agent。严格输出schema。'),
            ('human', question),
        ])
        return RouteDecision(data.route, data.mode, data.reason[:120])
    except Exception:
        return heuristic_route(question)


async def route_question_async(question):
    if os.getenv('ROUTER_MODE', 'rules').lower() != 'llm' or not os.getenv('LLM_API_KEY'):
        return heuristic_route(question)
    try:
        from pydantic import BaseModel, Field
        from conversation import create_chat_model
        class Decision(BaseModel):
            route: Route
            mode: Mode
            reason: str = Field(max_length=120)
        data = await create_chat_model(role='route', timeout=12, max_retries=0).with_structured_output(
            Decision, method='function_calling').ainvoke([
                ('system', '选择路由：事实查证knowledge；计算、记忆、MCP、闲聊agent。bm25精确词汇，dense概念，hybrid其他。'),
                ('human', question)])
        return RouteDecision(data.route, data.mode, data.reason)
    except Exception:
        return heuristic_route(question)
