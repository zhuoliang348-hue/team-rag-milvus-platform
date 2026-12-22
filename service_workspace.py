"""Presentation layer for the authenticated team workspace."""
import json
import os
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag_service.client import APIClient, error_message
from ui_theme import (apply_theme, brand, chat_welcome, empty_state, login_story,
                      page_heading, section_heading, stat_cards, user_card)

ROLE_LABELS = {'reader': '只读成员', 'editor': '编辑者', 'admin': '管理员'}
STATE_LABELS = {'pending': '待处理', 'running': '处理中', 'succeeded': '已完成',
                'failed': '失败', 'cancelled': '已取消'}
MODE_LABELS = {'hybrid': '混合检索', 'dense': '语义检索', 'bm25': '关键词检索'}
PAGES = {'问答': '✦　知识问答', '文档': '▤　文档空间', '成员与共享': '♧　成员与共享',
         '账号与审计': '⚙　账号与审计', '质量评测': '◫　质量评测',
         '检索调试': '⌕　检索调试', '质量与运营': '◉　质量与运营'}


def api(method, path, **kwargs):
    return APIClient(os.getenv('SERVICE_API_URL', 'http://127.0.0.1:8000'),
                     st.session_state.get('access_token', '')).request(method, path, **kwargs)


def fail(error):
    st.error(error_message(error))


def notice(message):
    st.session_state['workspace-notice'] = message
    st.rerun()


def go_page(page):
    st.session_state['workspace-page'] = page


def sources(items, api=None, turn_id=''):
    from workspace_ops_ui import page_preview

    if items:
        with st.expander(f'检索依据（{len(items)} 条）'):
            for number, item in enumerate(items, 1):
                page = f" · 第 {item['page']} 页" if item.get('page') else ''
                st.html(f'<div class="source-title"><span class="source-index">[{number:02}]</span>'
                        f'<span>{escape(str(item["source"]))}<small>{escape(page)}</small></span></div>')
                if item.get('section_path'):
                    st.caption(str(item['section_path'])[:300])
                if item.get('context_expanded'):
                    st.caption('已补充命中片段所在段落或相邻表格内容')
                st.text(item.get('text', ''))
                if api is not None:
                    page_preview(api, item['source'], item.get('doc_id'), item.get('version_id'),
                                 item, key=f'turn:{turn_id}:{number}')
                if number < len(items):
                    st.divider()


def download_link(kind, target, label):
    from urllib.parse import urlparse
    prefix = os.getenv('SERVICE_PUBLIC_API_URL', 'http://127.0.0.1:8000').rstrip('/')
    parsed = urlparse(prefix)
    if parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in ('localhost', '127.0.0.1')):
        raise ValueError('SERVICE_PUBLIC_API_URL must use HTTPS for remote access')
    ticket = api('POST', f'/{kind}/{target}/download-ticket').json()
    st.link_button(label, prefix + ticket['url_path'], width='stretch')
    st.caption('下载链接仅可使用一次，60 秒内有效。')


def render_login():
    brand(compact=True)
    with st.container(key='login-layout'):
        story, form = st.columns([1.15, 1], gap='large')
        with story:
            login_story()
        with form, st.container(key='login-form'):
            st.subheader('欢迎回来')
            st.caption('登录账号，继续探索你的团队知识。')
            with st.form('login', clear_on_submit=True):
                name = st.text_input('用户名', placeholder='请输入用户名', max_chars=64)
                password = st.text_input('密码', type='password', placeholder='请输入密码')
                submitted = st.form_submit_button('登录', type='primary', width='stretch')
            if submitted:
                if not name.strip() or not password:
                    st.error('请填写用户名和密码。')
                else:
                    try:
                        result = api('POST', '/auth/login', json={'username': name, 'password': password})
                        st.session_state.access_token = result.json()['access_token']
                        st.rerun()
                    except Exception as error:
                        fail(error)
            st.caption('账号由管理员创建。如需开通账号或访问知识库，请联系团队管理员。')
    st.html('<div class="workspace-footer">团队知识库 · 让每一次提问，都有据可循</div>')


def render_sidebar(me, knowledge_bases):
    with st.sidebar:
        brand()
        if knowledge_bases:
            by_id = {item['id']: item for item in knowledge_bases}
            kb_id = st.selectbox('当前知识库', list(by_id), key='workspace-kb',
                                format_func=lambda key: by_id[key]['name'])
            kb = by_id[kb_id]
            st.caption('你的角色 · ' + ROLE_LABELS.get(kb['role'], kb['role']))
        else:
            kb_id, kb = None, None
            st.info('暂无获授权的知识库。')
        st.divider()
        with st.container(key='workspace-nav'):
            page = st.radio('工作区', list(PAGES), format_func=PAGES.get,
                            key='workspace-page', label_visibility='collapsed')
    return page, kb_id, kb


def render_sidebar_footer(me, kb_id):
    with st.sidebar:
        st.divider()
        user_card(me['username'], '系统管理员' if me['superuser'] else '团队成员')
        if st.button('退出登录', width='stretch', icon=':material/logout:'):
            try:
                api('POST', '/auth/logout')
            finally:
                st.session_state.clear()
                st.rerun()
        if kb_id:
            with st.expander('外部工具连接信息'):
                st.caption('知识库 ID（用于 MCP 配置）')
                st.code(kb_id, language=None)


def need_knowledge_base(me):
    empty_state('先连接一个知识空间', '获得知识库授权后，就可以上传资料、提问并查看回答依据。', symbol='▤')
    if me['superuser']:
        st.button('创建或管理知识库', on_click=go_page, args=('成员与共享',), type='primary')
    else:
        st.info('请联系管理员，为当前账号分配知识库。')


def render_chat(me, kb_id, kb):
    page_heading('知识问答', '带着问题来，从团队的资料中找到答案。',
                 eyebrow=kb['name'] if kb else '团队知识库',
                 badge=ROLE_LABELS.get(kb['role'], '') if kb else '')
    if not kb_id:
        need_knowledge_base(me)
        return
    from workspace_ops_ui import (init_settings, preset_picker, more_chat_settings,
                                  custom_changed, turn_feedback)
    policy = init_settings(api, kb_id)
    threads = [item for item in api('GET', '/threads').json() if item['kb_id'] == kb_id]
    thread_key = 'thread-select:' + kb_id
    active_key = 'active-thread:' + kb_id
    with st.sidebar:
        st.divider()
        section_heading('我的会话', '继续上一次讨论，或开始一个新问题。')
        if st.button('新建会话', type='primary', width='stretch', icon=':material/add:'):
            created = api('POST', '/threads', json={'kb_id': kb_id}).json()
            st.session_state[thread_key] = created['id']
            st.session_state[active_key] = created['id']
            st.rerun()
        if threads:
            ids = [item['id'] for item in threads]
            labels = {item['id']: f"{datetime.fromtimestamp(item['created_at']):%m月%d日 %H:%M} · {item['id'][:4]}"
                      for item in threads}
            if st.session_state.get(thread_key) not in ids:
                remembered = st.session_state.get(active_key)
                st.session_state[thread_key] = remembered if remembered in ids else ids[0]
            thread_id = st.selectbox('我的会话', ids, key=thread_key,
                                     format_func=labels.get, label_visibility='collapsed')
            st.session_state[active_key] = thread_id
        else:
            thread_id = None
            st.caption('发送第一个问题时，会自动创建会话。')
    with st.container(border=True, key='chat-controls'):
        preset_picker(api, kb_id, policy)
        left, right = st.columns(2)
        with left:
            kind = st.radio('问答方式', ['standard', 'agent'], horizontal=True, key='chat-kind',
                            format_func=lambda value: '标准问答' if value == 'standard' else '工具助手')
        with right:
            with st.container(key='chat-mode-help'):
                st.caption('标准问答 · 直接检索资料回答\n\n工具助手 · 按需调用查询、计算等工具')
        with st.expander('检索与工具设置'):
            mode_column, count_column = st.columns(2)
            with mode_column:
                mode = st.selectbox('检索方式', list(MODE_LABELS), format_func=MODE_LABELS.get,
                                    key='chat-mode', on_change=custom_changed)
            with count_column:
                top_k = st.slider('参考片段数', 1, 10, key='chat-top-k', on_change=custom_changed)
            rerank_column, mcp_column = st.columns(2)
            with rerank_column:
                rerank = st.checkbox('启用重排序', key='chat-rerank', on_change=custom_changed,
                                     help='对候选片段再次排序，可能增加等待时间。')
            with mcp_column:
                use_mcp = st.checkbox('工具助手使用认证 MCP', disabled=kind != 'agent')
        evidence_column, general_column = st.columns(2)
        with evidence_column:
            evidence_review = st.checkbox('启用证据审核', value=False, key='evidence-review',
                disabled=policy['require_evidence'], on_change=custom_changed,
                help='本轮先检查资料是否充分、是否存在矛盾，再核对回答事实和引用。审核失败时不展示草稿；会增加模型调用和等待时间。仅影响本次提问，不修改其他用户或全站设置。')
        with general_column:
            allow_general = st.checkbox('允许通用知识补充', value=False, key='allow-general-fallback',
                disabled=not policy['allow_general'], on_change=custom_changed,
                help='先检索当前可访问的资料。资料不足时，可调用模型自身知识回答，并明确标记未经知识库验证。会增加模型调用和等待时间。')
        if evidence_review:
            st.caption('证据审核已开启：资料不足时' + ('可转为标明来源的通用知识补充；' if allow_general else '明确说明无法依据资料回答；')
                       + '文档回答经事实与引用审核后展示。设置随下一次提问生效。')
        decompose, filters = more_chat_settings(api, kb_id)
    turns = api('GET', f'/threads/{thread_id}/turns').json() if thread_id else []
    if not turns:
        chat_welcome(kb['name'])
        with st.container(key='suggestion-grid'):
            for column, (label, prompt) in zip(st.columns(3), [
                ('概括资料中的关键要点', '请根据检索到的资料，概括其中的关键要点，并标明依据。'),
                ('查找可执行的操作步骤', '请查找资料中提到的操作步骤，并说明适用条件。'),
                ('解释文档里的核心概念', '请解释资料中的一个核心概念，并给出对应的原文依据。'),
            ]):
                if column.button(label + '  ↗', width='stretch'):
                    st.session_state['chat-prompt:' + kb_id] = prompt
            st.caption('可以直接输入问题，也可以点击上方提示，把问题带入输入框。')
    for turn in turns:
        with st.chat_message('user'):
            st.text(turn['question'])
        with st.chat_message('assistant'):
            if turn.get('answer_origin') == 'model_general':
                st.caption('模型通用知识 · 未经知识库验证')
            # Generated text cannot load untrusted media or inject HTML.
            st.text(turn['answer'])
            if turn.get('quality', {}).get('conflicts'):
                with st.expander('资料冲突的双方原文', expanded=True):
                    for item in turn['quality']['conflicts']:
                        st.caption(f'{item["source"]} · 第{item.get("page", 0)}页')
                        st.text(item['quote'])
            sources(turn.get('sources', []), api=api, turn_id=turn.get('id', ''))
            if turn.get('quality') or turn.get('trace'):
                with st.expander('本轮质量与耗时'):
                    statuses = {'answered': '已通过证据与引用检查', 'refused': '资料不足，已拒答',
                                'rejected': '回答未通过证据检查', 'unavailable': '证据校验暂不可用',
                                'unverified': '未启用证据检查',
                                'general_unverified': '资料不足，已按本轮设置提供通用知识补充；未经知识库验证'}
                    quality = turn.get('quality', {})
                    if quality.get('mode') in ('guarded', 'off'):
                        st.caption('本轮证据审核：' + ('开启' if quality['mode'] == 'guarded' else '关闭'))
                    if quality.get('status') == 'unverified' and quality.get('evidence_checked'):
                        statuses['unverified'] = '已检查资料充分性，未启用回答后的事实与引用审核'
                    st.caption(statuses.get(quality.get('status'), ''))
                    st.json({'quality': quality, 'trace': turn.get('trace', {})})
            if turn.get('retrieval_query') and turn['retrieval_query'] != turn['question']:
                with st.expander('本轮检索问题'):
                    st.text(turn['retrieval_query'])
            if turn.get('tool_calls'):
                with st.expander('工具执行记录'):
                    st.json(turn['tool_calls'])
            if turn.get('retrieval_plan'):
                with st.expander('子问题与证据覆盖情况'):
                    st.json(turn['retrieval_plan'])
            turn_feedback(api, turn)
    st.html('<p class="chat-footnote">优先依据你有权访问的资料回答。通用知识补充会单独标明；重要结论请核对原文。</p>')
    from phase3_workspace import live_answer, submit
    running = live_answer(api, thread_id) if thread_id else False
    question = st.chat_input('向当前知识库提问…', max_chars=2000, key='chat-prompt:' + kb_id, disabled=running)
    if question and question.strip():
        if not thread_id:
            thread_id = api('POST', '/threads', json={'kb_id': kb_id}).json()['id']
            st.session_state[thread_key] = thread_id
            st.session_state[active_key] = thread_id
        with st.chat_message('user'):
            st.text(question)
        submit(api, thread_id, {'question': question, 'kind': kind,
            'mode': mode, 'top_k': top_k, 'rerank': rerank, 'enable_mcp': use_mcp and kind == 'agent',
            'quality_mode': 'guarded' if evidence_review else 'off',
            'preset': st.session_state['chat-preset'], 'decompose': decompose, 'filters': filters,
            'allow_general_fallback': allow_general})
        st.rerun()


def render_document_detail(me, kb_id, kb, doc):
    selected = doc['id']
    section_heading(doc['name'], '下载、更新和共享设置都集中在这里。')
    st.caption('当前版本 · ' + ('可用于问答' if doc['active_version'] else '尚未完成入库'))
    if doc.get('latest_job'):
        job = doc['latest_job']
        st.write('任务状态：' + STATE_LABELS.get(job['state'], job['state']))
        from phase3_workspace import job_progress
        job_progress(api, job)
        if job.get('error'):
            st.caption(job['error'])
        if job['state'] == 'failed' and kb['role'] != 'reader' and st.button('重试任务'):
            api('POST', f"/jobs/{job['id']}/retry")
            notice('任务已重新排队。')
    if doc['active_version'] and st.checkbox('准备下载选中文档', key='download:' + selected):
        download_link('documents', selected, '下载原文件')
    can_manage = kb['role'] == 'admin' or (kb['role'] == 'editor' and
                  (doc['owner_id'] == me['id'] or doc['visibility'] == 'kb'))
    from workspace_ops_ui import document_tools
    document_tools(api, doc, can_manage)
    if can_manage:
        with st.expander('更新文档版本'):
            replacement = st.file_uploader('上传同格式的新版本',
                type=[doc['name'].rsplit('.', 1)[-1].lower()], key='version:' + selected)
            st.caption('新版本完成处理前，问答继续使用原版本。')
            if st.button('提交更新', disabled=replacement is None, type='primary'):
                api('POST', f'/documents/{selected}/versions',
                    files={'file': (replacement.name, replacement.getvalue())})
                notice('更新已排队，完成前继续使用原版本。')
    if kb['role'] == 'admin' or (doc['owner_id'] == me['id'] and kb['role'] != 'reader'):
        with st.expander('共享设置'):
            members = api('GET', f'/knowledge-bases/{kb_id}/members').json()
            users = {member['user_id']: member['username'] for member in members}
            sharing = api('GET', f'/documents/{selected}/permissions').json()
            shared = st.selectbox('共享范围', ['private', 'kb'],
                index=0 if doc['visibility'] == 'private' else 1,
                format_func=lambda value: '私有 / 指定成员' if value == 'private' else '全部知识库成员',
                key='sharing:' + selected)
            readers = st.multiselect('指定可读成员', list(users),
                default=[user for user in sharing['readers'] if user in users], format_func=users.get,
                key='readers:' + selected + ':' + str(sharing['revision']))
            if st.button('保存共享设置', width='stretch'):
                api('PUT', f'/documents/{selected}/permissions',
                    json={'visibility': shared, 'readers': readers, 'expected_revision': sharing['revision']})
                notice('共享设置已更新。')
    if can_manage:
        with st.expander('删除文档'):
            st.caption('删除后将停止检索和下载。请先核对选中的文件。')
            confirmed = st.checkbox('确认删除选中文档', key='delete:' + selected)
            if st.button('删除文档', disabled=not confirmed):
                api('DELETE', f'/documents/{selected}')
                notice('文档已删除。')


def render_documents(me, kb_id, kb):
    page_heading('文档空间', '让资料保持有序，让团队始终使用有效的版本。',
                 eyebrow=kb['name'] if kb else '团队知识库', badge='PDF · DOCX · TXT · MD')
    if not kb_id:
        need_knowledge_base(me)
        return
    docs = api('GET', f'/knowledge-bases/{kb_id}/documents').json()
    ready = sum(bool(doc['active_version']) for doc in docs)
    processing = sum(doc['latest_job']['state'] in ('pending', 'running')
                     for doc in docs if doc.get('latest_job'))
    stat_cards([('可访问文档', len(docs), '仅显示当前账号有权查看的资料'),
                ('已就绪', ready, '可用于检索和问答'),
                ('处理中', processing, '上传与版本更新任务')])
    files_column, detail_column = st.columns([1.55, 1], gap='large')
    with files_column, st.container(border=True, key='document-list'):
        section_heading('我的资料', '查找文件，选择后在右侧查看管理选项。')
        search = st.text_input('搜索文档', placeholder='输入文件名称…', key='document-search:' + kb_id)
        if st.button('刷新文档和任务状态', icon=':material/refresh:'):
            st.rerun()
        shown = [doc for doc in docs if search.casefold() in doc['name'].casefold()]
        if shown:
            st.dataframe([{'文件': doc['name'],
                '可见性': '知识库共享' if doc['visibility'] == 'kb' else '私有 / 指定成员',
                '状态': '已就绪' if doc['active_version'] else '待入库',
                '最近任务': STATE_LABELS.get(doc['latest_job']['state'], doc['latest_job']['state'])
                            if doc.get('latest_job') else '—'} for doc in shown],
                hide_index=True, width='stretch')
            mapping = {doc['id']: doc for doc in shown}
            selected = st.selectbox('选择文档', list(mapping),
                format_func=lambda key: mapping[key]['name'], key='document-select:' + kb_id)
        else:
            selected, mapping = None, {}
            empty_state('没有匹配的资料' if search else '资料，从这里开始积累',
                '换个关键词试试。' if search else '上传第一份文档，完成处理后就可以开始问答。', symbol='▤')
    with detail_column:
        if selected:
            with st.container(border=True, key='document-detail'):
                render_document_detail(me, kb_id, kb, mapping[selected])
        if kb['role'] != 'reader':
            with st.container(border=True, key='upload-panel'):
                section_heading('添加新资料', '支持 PDF、Word、文本与 Markdown，单个文件最大 20 MB。')
                upload = st.file_uploader('上传新文档', type=['pdf', 'docx', 'txt', 'md'],
                                          help='扫描 PDF 请先做文字识别。')
                visibility = st.selectbox('新文档可见范围', ['private', 'kb'],
                    format_func=lambda value: '仅自己和管理员' if value == 'private' else '知识库成员')
                if st.button('提交入库', disabled=upload is None, type='primary', width='stretch'):
                    api('POST', f'/knowledge-bases/{kb_id}/documents',
                        files={'file': (upload.name, upload.getvalue())}, data={'visibility': visibility})
                    notice('文档已提交，刷新即可查看处理进度。')
        else:
            st.caption('你拥有只读权限，可以查看、下载资料并进行问答。')


def render_members(me, kb_id, kb, organizations):
    page_heading('成员与共享', '让合适的人，访问合适的知识。')
    if me['superuser']:
        with st.expander('创建组织'):
            with st.form('new-org', clear_on_submit=True):
                name = st.text_input('新组织名称')
                if st.form_submit_button('创建组织', type='primary'):
                    api('POST', '/organizations', json={'name': name})
                    notice('组织已创建。')
    if not organizations:
        empty_state('还没有可管理的组织', '请由管理员创建组织并分配成员。', symbol='♧')
        return
    org_map = {org['id']: org for org in organizations}
    org_id = st.selectbox('管理组织', list(org_map), format_func=lambda key: org_map[key]['name'])
    org = org_map[org_id]
    members = api('GET', f'/organizations/{org_id}/members').json()
    organization_column, kb_column = st.columns(2, gap='large')
    with organization_column, st.container(border=True, key='member-panel'):
        section_heading('组织成员', org['name'])
        st.dataframe([{'用户名': member['username'], '角色': ROLE_LABELS[member['role']]}
                      for member in members], hide_index=True, width='stretch')
        if org['role'] in ('editor', 'admin'):
            with st.expander('创建知识库'):
                with st.form('new-kb', clear_on_submit=True):
                    name = st.text_input('新知识库名称')
                    if st.form_submit_button('创建知识库', type='primary'):
                        api('POST', '/knowledge-bases', json={'org_id': org_id, 'name': name})
                        notice('知识库已创建，可从左侧切换。')
        if org['role'] == 'admin':
            with st.expander('添加或调整组织成员'):
                with st.form('org-member'):
                    name = st.text_input('要加入组织的用户名')
                    role = st.selectbox('组织角色', list(ROLE_LABELS), format_func=ROLE_LABELS.get)
                    if st.form_submit_button('保存组织成员', type='primary'):
                        api('POST', f'/organizations/{org_id}/members', json={'username': name, 'role': role})
                        notice('组织成员已更新。')
            removable = {member['user_id']: member['username'] for member in members
                         if member['user_id'] != me['id']}
            if removable:
                with st.expander('移除组织成员'):
                    selected = st.selectbox('移除组织成员', list(removable), format_func=removable.get)
                    confirmed = st.checkbox('确认移除组织成员', key='remove-org-member:' + org_id)
                    if st.button('移除选定组织成员', disabled=not confirmed):
                        api('DELETE', f'/organizations/{org_id}/members/{selected}')
                        notice('组织成员已移除。')
    with kb_column, st.container(border=True):
        section_heading('当前知识库成员', kb['name'] if kb else '请先选择知识库')
        if not kb_id:
            st.info('从左侧选择知识库后，可以查看成员。')
            return
        current = api('GET', f'/knowledge-bases/{kb_id}/members').json()
        st.dataframe([{'用户名': member['username'], '角色': ROLE_LABELS[member['role']]}
                      for member in current], hide_index=True, width='stretch')
        if kb['role'] != 'admin':
            st.caption('成员授权由知识库管理员调整。')
            return
        org_members = api('GET', f"/organizations/{kb['org_id']}/members").json()
        options = {member['user_id']: member['username'] for member in org_members}
        if options:
            with st.expander('添加或调整知识库成员'):
                with st.form('kb-member'):
                    member = st.selectbox('组织内成员', list(options), format_func=options.get)
                    role = st.selectbox('知识库角色', list(ROLE_LABELS), format_func=ROLE_LABELS.get)
                    if st.form_submit_button('保存知识库成员', type='primary'):
                        api('PUT', f'/knowledge-bases/{kb_id}/members/{member}', json={'role': role})
                        notice('知识库成员已更新。')
        removable = {member['user_id']: member['username'] for member in current
                     if member['user_id'] != me['id']}
        if removable:
            with st.expander('移除知识库成员'):
                selected = st.selectbox('移除知识库成员', list(removable), format_func=removable.get)
                confirmed = st.checkbox('确认移除知识库成员', key='remove-kb-member:' + kb_id)
                if st.button('移除选定知识库成员', disabled=not confirmed):
                    api('DELETE', f'/knowledge-bases/{kb_id}/members/{selected}')
                    notice('知识库成员已移除。')


def render_account(me, kb_id, kb, organizations):
    page_heading('账号与审计', '管理登录安全、外部工具连接与团队账号。', badge=me['username'])
    security_column, tokens_column = st.columns(2, gap='large')
    with security_column, st.container(border=True, key='account-panel'):
        section_heading('登录安全', '修改密码后，当前账号的所有登录会话都会退出。')
        with st.form('password', clear_on_submit=True):
            old = st.text_input('原密码', type='password')
            new = st.text_input('新密码（至少 12 个字符）', type='password')
            if st.form_submit_button('修改密码并退出全部登录', type='primary'):
                api('POST', '/auth/password', json={'old_password': old, 'new_password': new})
                st.session_state.clear()
                st.rerun()
    with tokens_column, st.container(border=True):
        section_heading('外部应用连接', '为 MCP 等外部工具创建范围受限的访问令牌。')
        with st.expander('外部应用和 MCP 访问令牌'):
            if kb_id and st.button('创建当前知识库的只读令牌（24 小时）'):
                token = api('POST', '/tokens',
                    json={'kb_id': kb_id, 'scopes': ['knowledge:read'], 'hours': 24}).json()['access_token']
                st.caption('令牌仅显示本次，请妥善保存。')
                st.code(token, language=None)
            tokens = api('GET', '/tokens').json()
            if not tokens:
                st.caption('尚未创建外部应用令牌。')
            for token in tokens:
                st.text('令牌 ' + token['id'][:12] + ' · ' + ', '.join(token['scopes']))
                if st.button('撤销此令牌', key='token:' + token['id']):
                    api('DELETE', '/tokens/' + token['id'])
                    notice('访问令牌已撤销。')
    if me['superuser']:
        st.divider()
        section_heading('系统账号管理', '创建账号后，请在“成员与共享”分配组织和知识库权限。')
        users = api('GET', '/admin/users').json()
        list_column, create_column = st.columns([1.3, 1], gap='large')
        with list_column:
            st.dataframe([{'用户名': user['username'], '状态': '启用' if user['active'] else '停用',
                           '身份': '系统管理员' if user['superuser'] else '成员'} for user in users],
                          hide_index=True, width='stretch')
            other_users = {user['id']: user for user in users if user['id'] != me['id']}
            if other_users:
                with st.expander('调整账号状态'):
                    selected = st.selectbox('选择账号', list(other_users),
                                            format_func=lambda key: other_users[key]['username'])
                    if st.button('停用账号' if other_users[selected]['active'] else '启用账号'):
                        api('PUT', f'/admin/users/{selected}/status',
                            json={'active': not other_users[selected]['active']})
                        notice('账号状态已更新。')
        with create_column:
            with st.form('create-user', clear_on_submit=True):
                st.write('创建团队账号')
                name = st.text_input('新账号用户名')
                password = st.text_input('初始密码（至少 12 个字符）', type='password')
                if st.form_submit_button('创建账号', type='primary', width='stretch'):
                    result = api('POST', '/admin/users', json={'username': name, 'password': password}).json()
                    notice('已创建账号：' + result['username'])
        if st.checkbox('查看最近操作审计'):
            st.dataframe(api('GET', '/admin/audit').json(), hide_index=True, width='stretch')
    archives = api('GET', '/archives').json()
    if archives:
        with st.expander('迁入的旧会话档案（独立保存）'):
            for archive in archives:
                if st.checkbox('准备下载 ' + archive['name'], key='archive:' + archive['id']):
                    download_link('archives', archive['id'], '下载历史档案')


def render_evaluation(me, kb_id, kb, organizations):
    page_heading('质量评测', '用标注问题检查检索表现，让调整有迹可循。',
                 eyebrow=kb['name'] if kb else '团队知识库')
    if not kb_id:
        need_knowledge_base(me)
        return
    if kb['role'] != 'reader':
        from phase3_workspace import business_evaluation
        business_evaluation(api, kb_id, download_link)
        st.divider()
    setup_column, help_column = st.columns([1.35, 1], gap='large')
    with setup_column, st.container(border=True, key='evaluation-panel'):
        section_heading('运行一次评测', '评测仅使用当前账号有权访问的文档，每次最多 20 题。')
        dataset = st.file_uploader('上传 JSONL 标注集', type=['jsonl'], key='evaluation')
        mode = st.selectbox('评测策略', ['bm25', 'dense', 'hybrid'], format_func=MODE_LABELS.get)
        answers = st.checkbox('同时生成回答（会调用模型）', help='强校验是否开启取决于服务端配置。')
        review = st.checkbox('根据 reference_answer 额外评审回答（增加调用）', disabled=not answers)
        run = st.button('运行评测', disabled=dataset is None, type='primary', width='stretch')
    with help_column:
        section_heading('准备你的标注集', '每行一条 JSON，包含问题和预期相关文档。')
        st.code('{"id":"case-1","question":"你的问题",\n "relevant_sources":["文档名称.md"]}', language='json')
        st.caption('资料中没有答案时，将 relevant_sources 设为 []。')
        st.info('检索命中、关键词覆盖和引用编号检查，不能单独证明回答事实正确。')
    if run:
        cases = [json.loads(line) for line in dataset.getvalue().decode('utf-8-sig').splitlines() if line.strip()]
        with st.spinner('正在运行评测…'):
            report = api('POST', f'/knowledge-bases/{kb_id}/evaluate',
                         json={'cases': cases, 'mode': mode, 'answers': answers,
                               'review_answers': review and answers}, timeout=600).json()
        st.divider()
        section_heading('评测结果')
        metrics = report['metrics']

        def score(name):
            value = metrics.get(name)
            return f'{value:.1%}' if isinstance(value, (int, float)) else '—'

        stat_cards([('文档召回率', score('recall'), '预期相关文档的命中比例'),
                    ('MRR', score('mrr'), '首个相关结果的排名表现'),
                    ('无答案误召回率', score('no_answer_false_positive'), '越低越好，需结合样本数量')])
        with st.expander('查看全部指标'):
            st.json(metrics)
            st.json(report.get('performance', {}))
        download_link('exports', report['export_id'], '下载评测报告')



def main():
    load_dotenv(Path(__file__).resolve().parent / '.env')
    load_dotenv(Path(__file__).resolve().parent / '.service.env')
    st.set_page_config(page_title='团队知识库 · 知识工作台', page_icon='📖', layout='wide')
    apply_theme()
    if not st.session_state.get('access_token'):
        render_login()
        return
    try:
        me = api('GET', '/auth/me').json()
        knowledge_bases = api('GET', '/knowledge-bases').json()
    except Exception as error:
        fail(error)
        if st.button('返回登录'):
            st.session_state.clear()
            st.rerun()
        return
    page, kb_id, kb = render_sidebar(me, knowledge_bases)
    if message := st.session_state.pop('workspace-notice', None):
        st.success(message)
    try:
        if page == '问答':
            render_chat(me, kb_id, kb)
        elif page == '文档':
            render_documents(me, kb_id, kb)
        elif page == '成员与共享':
            render_members(me, kb_id, kb, api('GET', '/organizations').json())
        elif page == '账号与审计':
            render_account(me, kb_id, kb, [])
        elif page == '质量评测':
            render_evaluation(me, kb_id, kb, [])
        elif page == '检索调试':
            from workspace_ops_ui import retrieval_debug
            retrieval_debug(api, kb_id, kb)
        elif page == '质量与运营':
            from workspace_ops_ui import operations
            operations(api, kb_id, kb)
    except Exception as error:
        fail(error)
    render_sidebar_footer(me, kb_id)
