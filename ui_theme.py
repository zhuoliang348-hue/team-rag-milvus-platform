"""Shared, local-only presentation helpers for the two Streamlit entry points."""
from html import escape
from pathlib import Path

import streamlit as st


def apply_theme():
    # Styles and illustrations are local; no third-party font or image requests.
    css = (Path(__file__).resolve().parent / 'assets/workspace.css').read_text(encoding='utf-8')
    st.html(f'<style>{css}</style>')


def brand(*, compact=False):
    small = ' brand--compact' if compact else ''
    st.html(f'''<div class="workspace-brand{small}">
      <span class="brand-symbol" aria-hidden="true"></span>
      <span><strong>团队知识库</strong><small>KNOWLEDGE WORKSPACE</small></span></div>''')


def page_heading(title, description, *, eyebrow='你的知识工作台', badge=''):
    pill = f'<span class="workspace-pill">{escape(str(badge))}</span>' if badge else ''
    st.html(f'''<div class="page-heading"><div><span class="eyebrow">{escape(eyebrow)}</span>
      <h1>{escape(title)}</h1><p>{escape(description)}</p></div>{pill}</div>''')


def section_heading(title, description=''):
    detail = f'<p>{escape(description)}</p>' if description else ''
    st.html(f'<div class="section-heading"><h3>{escape(title)}</h3>{detail}</div>')


def empty_state(title, description, *, symbol='✦'):
    st.html(f'''<div class="empty-state"><span class="empty-symbol" aria-hidden="true">{escape(symbol)}</span>
      <h2>{escape(title)}</h2><p>{escape(description)}</p></div>''')


def stat_cards(items):
    cards = ''.join(f'<div class="stat-card"><span>{escape(str(label))}</span>'
                    f'<strong>{escape(str(value))}</strong><small>{escape(str(detail))}</small></div>'
                    for label, value, detail in items)
    st.html(f'<div class="stat-grid">{cards}</div>')


def user_card(username, role):
    initial = str(username)[:1].upper() or 'U'
    st.html(f'''<div class="user-card"><span class="user-avatar">{escape(initial)}</span>
      <div><strong>{escape(str(username))}</strong><small>{escape(str(role))}</small></div>
      <span class="user-dot" aria-hidden="true"></span></div>''')


def login_story():
    st.html('''<div class="login-story"><span class="story-label">知识在这里，连接起来。</span>
      <h1>让知识有序，<br>让答案有据。</h1>
      <p>把散落的资料汇入一个空间。带着问题来，<br>从团队的知识中找到清晰、可靠的线索。</p>
      <div class="knowledge-illustration" aria-hidden="true">
        <div class="illustration-orbit"></div>
        <div class="illustration-file file-one"><span>文档资料</span><i></i><i></i><i></i></div>
        <div class="illustration-file file-two"><span>团队知识</span><i></i><i></i><i></i></div>
        <div class="illustration-answer"><span>✦</span><div><strong>从资料，到答案</strong><small>每一次提问，都有迹可循</small></div></div>
        <span class="illustration-spark">＋</span>
      </div>
      <div class="story-tags"><span>有依据的问答</span><span>连续对话</span><span>按权限共享</span></div>
    </div>''')


def chat_welcome(kb_name):
    st.html(f'''<div class="chat-welcome"><span class="welcome-symbol" aria-hidden="true">✦</span>
      <span class="eyebrow">从你的知识出发</span><h2>今天，想了解什么？</h2>
      <p>向「{escape(str(kb_name))}」提问，让资料帮你找到答案。</p></div>''')
