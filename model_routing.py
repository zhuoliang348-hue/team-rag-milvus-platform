"""Explicit, bounded routing. Empty profiles reuse the existing default model."""
import os
import re


def select_model(role='answer', *, question='', hits=()):
    default = os.getenv('LLM_MODEL', 'deepseek-flash')
    if role in ('rewrite', 'route'):
        profile, reason = 'fast', '查询改写或路由'
    elif role in ('judge', 'agent') or re.search(r'比较|对比|分析|为什么|原因|跨文档|多步|推导|综合', question):
        profile, reason = 'strong', '证据审核、工具推理或复杂问题'
    elif len(question) <= 100 and len(hits) <= 4:
        profile, reason = 'fast', '简短资料问答'
    else:
        profile, reason = 'default', '常规资料问答'
    if role == 'general':
        reason = '资料不足时的通用知识补充'
    chosen = os.getenv('LLM_' + profile.upper() + '_MODEL', '').strip() if profile != 'default' else default
    return {'model': chosen or default, 'profile': profile if chosen else 'default', 'reason': reason,
            'role': role}
