"""Normalize model/MCP content without parsing a truncated display string."""
from __future__ import annotations

import json
import math


def content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(content_text(block) for block in content
                         if isinstance(block, (str, dict)))
    if isinstance(content, dict):
        return str(content.get('text', ''))
    return ''


def _payloads(value):
    if isinstance(value, str):
        try:
            yield from _payloads(json.loads(value))
        except (ValueError, TypeError):
            return
    elif isinstance(value, list):
        for item in value:
            yield from _payloads(item)
    elif isinstance(value, dict):
        if isinstance(value.get('hits'), list):
            yield value
        if value.get('type') == 'text':
            yield from _payloads(value.get('text'))
        if 'structured_content' in value:
            yield from _payloads(value['structured_content'])


def merge_sources(*groups) -> list[dict]:
    result, seen = [], set()
    for group in groups:
        for hit in group:
            if not isinstance(hit, dict):
                continue
            if not isinstance(hit.get('source'), str) or not isinstance(hit.get('text'), str):
                continue
            if not hit['source'] or not hit['text']:
                continue
            item = dict(hit)
            page = item.get('page', 0)
            item['page'] = page if type(page) is int and page >= 0 else 0
            score = item.get('score')
            if (type(score) not in (int, float) or not math.isfinite(score)
                    or not isinstance(item.get('score_kind'), str)):
                item.pop('score', None)
                item.pop('score_kind', None)
            key = (item.get('doc_id') or item['source'], item.get('version_id'), item['page'], item['text'])
            if key not in seen:
                seen.add(key)
                result.append(item)
    return result


def tool_sources(message) -> list[dict]:
    if getattr(message, 'name', '') not in ('search_knowledge', 'mcp_search_docs'):
        return []
    if getattr(message, 'status', 'success') == 'error':
        return []
    groups = [p['hits'] for value in (message.content, getattr(message, 'artifact', None))
              for p in _payloads(value)]
    return merge_sources(*groups)


def collect_turn_result(result: dict) -> dict:
    from langchain_core.messages import HumanMessage, ToolMessage

    messages = result['messages']
    start = max(i for i, msg in enumerate(messages) if isinstance(msg, HumanMessage))
    tool_messages = [m for m in messages[start + 1:] if isinstance(m, ToolMessage)]
    return {
        'answer': content_text(messages[-1].content),
        'tool_calls': [{'tool': msg.name, 'output': content_text(msg.content)[:2500]}
                       for msg in tool_messages],
        'sources': merge_sources(result.get('sources', []),
                                 *(tool_sources(msg) for msg in tool_messages)),
    }
