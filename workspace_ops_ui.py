"""Workspace controls for saved policies, evidence inspection and feedback."""
import json

import httpx
import streamlit as st

from rag_service.client import error_message
from rag_service.pdf_preview import MAX_BBOXES, extract_page_bboxes

PRESET_LABELS = {'custom': '自定义', 'fast': '快速查询', 'strict': '严格资料问答',
                 'learning': '学习解释', 'comparison': '跨文档比较'}
REASONS = {'none': '未选择', 'missing': '没有找到资料', 'citation': '引用不对',
           'incomplete': '回答遗漏', 'conflict': '资料冲突', 'incorrect': '事实错误', 'other': '其他'}
SETTING_KEYS = {'mode': 'chat-mode', 'top_k': 'chat-top-k', 'rerank': 'chat-rerank',
                'allow_general_fallback': 'allow-general-fallback', 'decompose': 'chat-decompose'}


def apply_values(values):
    for field, key in SETTING_KEYS.items():
        if field in values:
            st.session_state[key] = values[field]
    if 'quality_mode' in values:
        st.session_state['evidence-review'] = values['quality_mode'] == 'guarded'


def preset_changed():
    from rag_service.workspace_ops import PRESETS
    apply_values(PRESETS[st.session_state['chat-preset']])


def custom_changed():
    st.session_state['chat-preset'] = 'custom'


def init_settings(api, kb_id):
    policy = api('GET', f'/knowledge-bases/{kb_id}/policy').json()
    if st.session_state.get('settings-kb') != kb_id:
        saved = api('GET', f'/knowledge-bases/{kb_id}/chat-settings').json()
        if not saved['revision']:
            from rag_service.workspace_ops import PRESETS
            saved = {**saved, **PRESETS[policy['default_preset']], 'preset': policy['default_preset']}
        apply_values(saved)
        st.session_state['chat-preset'] = saved['preset']
        st.session_state['settings-kb'] = kb_id
    if policy['require_evidence']:
        st.session_state['evidence-review'] = True
    if not policy['allow_general']:
        st.session_state['allow-general-fallback'] = False
    return policy


def preset_picker(api, kb_id, policy):
    st.selectbox('问答方案', list(PRESET_LABELS), format_func=PRESET_LABELS.get,
                 key='chat-preset', on_change=preset_changed)
    if policy['require_evidence'] or not policy['allow_general']:
        st.caption('知识库规则：' + ('必须审核证据。' if policy['require_evidence'] else '')
                   + ('仅依据资料回答，不提供通用补充。' if not policy['allow_general'] else ''))


def more_chat_settings(api, kb_id):
    decompose = st.checkbox('拆解复杂问题（最多3个检索问题）', key='chat-decompose', on_change=custom_changed,
        help='对比较问题或多个并列问题分别查找证据，并记录每个检索问题的命中情况。会增加检索次数。')
    filters = None
    with st.expander('限定资料范围与保存设置'):
        if st.checkbox('限定本轮检索范围', key='chat-filter-enabled'):
            docs = api('GET', f'/knowledge-bases/{kb_id}/documents').json()
            by_id = {doc['id']: doc['name'] for doc in docs if doc.get('active_version')}
            ids = st.multiselect('只查询选中的文档（留空表示全部适用资料）', list(by_id), format_func=by_id.get)
            publisher = st.text_input('发布机构筛选', max_chars=120)
            category = st.text_input('文档分类筛选', max_chars=80)
            version = st.text_input('适用产品版本筛选', max_chars=80)
            when = st.text_input('资料适用日期（YYYY-MM-DD，留空为今天）', max_chars=10)
            filters = dict(document_ids=ids, publisher=publisher, category=category, product_version=version, as_of=when or None)
        if st.button('保存我的问答设置', key='save-chat-settings'):
            values = {field: st.session_state[key] for field, key in SETTING_KEYS.items()}
            values.update(preset=st.session_state['chat-preset'],
                          quality_mode='guarded' if st.session_state['evidence-review'] else 'off')
            api('PUT', f'/knowledge-bases/{kb_id}/chat-settings', json=values)
            st.success('已保存，下次登录此知识库会恢复。资料范围不随设置保存。')
    return decompose, filters


def turn_feedback(api, turn):
    if not turn.get('id'):
        return
    with st.expander('评价这次回答'):
        with st.form('feedback:' + turn['id']):
            rating = st.radio('这次回答是否有帮助？', ['helpful', 'problem'],
                format_func=lambda value: '有帮助' if value == 'helpful' else '有问题', horizontal=True)
            reason = st.selectbox('问题类型', list(REASONS), format_func=REASONS.get)
            comment = st.text_area('补充说明', max_chars=1500)
            share = st.checkbox('允许知识库编辑者查看反馈（引用仍受文档权限限制）')
            send = st.form_submit_button('提交反馈')
        if send:
            api('POST', f'/turns/{turn["id"]}/feedback', json=dict(rating=rating, reason=reason, comment=comment, share_with_editors=share))
            st.success('已保存本轮问题、证据、版本及设置，可在“质量与运营”查看。')


def page_preview(api, name, doc_id, version_id, hit, *, key):
    page = hit.get('page')
    if not (doc_id and str(name).lower().endswith('.pdf') and type(page) is int and page >= 1):
        return
    if st.checkbox('查看原页高亮', key=f'page-preview:{key}:{doc_id}:{version_id}:{page}'):
        payload = {'page': page, 'bboxes': extract_page_bboxes(hit, page)[:MAX_BBOXES]}
        if version_id:
            payload['version_id'] = version_id
        try:
            response = api('POST', f'/documents/{doc_id}/page-preview', json=payload)
            st.image(response.content)
        except (httpx.HTTPError, ValueError) as error:
            st.error(error_message(error))


def document_tools(api, doc, can_manage):
    with st.expander('解析与分块预览'):
        if st.checkbox('查看当前版本的解析片段', key='preview:' + doc['id']):
            report = api('GET', f'/documents/{doc["id"]}/preview').json()
            st.caption(f'当前版本 {report["version_id"]} · {report["profile"]} · 最多展示前{report["limit"]}个片段；原文件可使用上方下载入口核对。')
            for number, row in enumerate(report['chunks'], 1):
                with st.expander(f'片段{number} · 第{row.get("page", 0)}页 · {row.get("section_path", "")}'):
                    st.text(row.get('text', ''))
                    if row.get('parent_text'):
                        st.caption('所属原文段落或表格')
                        st.text(row['parent_text'])
                    if row.get('provenance'):
                        st.json(row['provenance'])
                    page_preview(api, doc['name'], doc['id'], report['version_id'], row, key=f'chunk:{number}')
    if not can_manage:
        return
    with st.expander('资料适用范围与版本治理'):
        meta = api('GET', f'/documents/{doc["id"]}/metadata').json()
        with st.form('metadata:' + doc['id']):
            publisher = st.text_input('发布机构', value=meta['publisher'], max_chars=120)
            category = st.text_input('资料分类', value=meta['category'], max_chars=80)
            product_version = st.text_input('适用产品版本', value=meta['product_version'], max_chars=80)
            status = st.selectbox('发布状态', ['published', 'draft', 'retired'],
                index=['published', 'draft', 'retired'].index(meta['status']),
                format_func=lambda value: {'published': '正式', 'draft': '草稿', 'retired': '废止'}[value])
            start = st.text_input('生效日期（YYYY-MM-DD）', value=meta['effective_from'] or '', max_chars=10)
            end = st.text_input('失效日期（YYYY-MM-DD）', value=meta['effective_until'] or '', max_chars=10)
            priority = st.number_input('来源优先级（需有业务依据）', min_value=0, max_value=10, value=meta['priority'])
            replacement = st.text_input('替代本文档的新文档ID（可选）', value=meta['superseded_by'] or '', max_chars=32)
            save = st.form_submit_button('保存资料治理信息')
        st.caption('草稿、废止或当前日期不适用的资料不会进入普通检索；上传时间不作为权威依据。')
        if save:
            api('PUT', f'/documents/{doc["id"]}/metadata', json=dict(publisher=publisher, category=category,
                product_version=product_version, status=status, effective_from=start or None, effective_until=end or None,
                priority=int(priority), superseded_by=replacement or None))
            st.success('已保存；旧检索缓存及旧会话证据将按版本规则失效。')


def retrieval_debug(api, kb_id, kb):
    st.title('检索调试')
    if not kb_id:
        st.info('请先选择知识库。')
        return
    st.caption('先比较召回和排序，再判断生成问题。此入口不生成答案；语义检索及重排序可能增加调用或加载时间。')
    with st.form('retrieval-debug'):
        question = st.text_area('测试问题', max_chars=2000)
        count = st.slider('最终参考片段数', 1, 10, 4)
        rerank = st.checkbox('同时比较重排序结果')
        run = st.form_submit_button('比较检索结果', type='primary')
    if run and question.strip():
        st.session_state['debug-result:' + kb_id] = api('POST', f'/knowledge-bases/{kb_id}/retrieval-debug',
            json=dict(question=question, top_k=count, include_rerank=rerank), timeout=180).json()
    # Results are not cached across reruns: permissions may have changed meanwhile.
    report = st.session_state.pop('debug-result:' + kb_id, None)
    if report:
        st.info(report['score_note'])
        for tab, (name, stage) in zip(st.tabs(list(report['stages'])), report['stages'].items()):
            with tab:
                st.caption(f'{len(stage["hits"])}个候选 · {stage["elapsed_ms"]}毫秒')
                for rank, hit in enumerate(stage['hits'], 1):
                    with st.expander(f'{rank}. {hit["source"]} · 第{hit.get("page", 0)}页 · 分数{hit.get("score", 0):.4f}'):
                        st.text(hit['text'])
                        if 'previous_score' in hit:
                            st.caption('重排前分数：' + str(hit['previous_score']))
        with st.expander('最终送入模型的实际上下文', expanded=True):
            st.text(report['context'])


def operations(api, kb_id, kb):
    st.title('质量与运营')
    if not kb_id:
        st.info('请先选择知识库。')
        return
    report = api('GET', f'/knowledge-bases/{kb_id}/operations').json()
    st.caption('近30天，最多1000条完成记录。管理员查看当前知识库汇总，其他成员仅查看自己的用量。')
    columns = st.columns(4)
    for column, label, value in zip(columns, ['完成问答', '排队中', '处理中', 'P95耗时（秒）'],
            [report['completed_turns'], report['queued'], report['running'],
             round(report['p95_ms']/1000, 2) if report['p95_ms'] is not None else '—']):
        column.metric(label, value)
    with st.expander('审核状态、模型用量和缓存统计'):
        st.json(report)
    st.subheader('我的回答反馈')
    team = st.checkbox('同时查看成员同意分享的反馈') if kb['role'] != 'reader' else False
    rows = api('GET', f'/knowledge-bases/{kb_id}/feedback', params={'team': team}).json()
    if not rows:
        st.caption('暂无当前资料版本下的反馈。可在回答下方提交。')
    for row in rows:
        with st.expander(row['question'][:100] + ' · ' + REASONS[row['reason']]):
            st.text(row['comment'])
            st.text(row['answer'])
            if kb['role'] != 'reader' and st.button('转为待审核评测题', key='feedback-draft:' + row['id']):
                api('POST', f'/knowledge-bases/{kb_id}/feedback/{row["id"]}/evaluation-draft')
                st.success('已送入质量评测，仍须人工核对参考答案和证据，不自动计分。')
    if kb['role'] != 'admin':
        return
    with st.expander('知识库默认问答方案与强制规则'):
        policy = api('GET', f'/knowledge-bases/{kb_id}/policy').json()
        with st.form('knowledge-policy'):
            default = st.selectbox('新用户默认方案', list(PRESET_LABELS), index=list(PRESET_LABELS).index(policy['default_preset']), format_func=PRESET_LABELS.get)
            required = st.checkbox('要求所有文档回答经过证据审核', value=policy['require_evidence'])
            general = st.checkbox('允许用户选择通用知识补充', value=policy['allow_general'])
            save = st.form_submit_button('保存知识库问答规则')
        if save:
            api('PUT', f'/knowledge-bases/{kb_id}/policy', params={'revision': policy['revision']},
                json=dict(default_preset=default, require_evidence=required, allow_general=general,
                          daily_token_budget=policy['daily_token_budget']))
            st.success('已保存，服务端会对下一轮请求执行规则。')
    with st.expander('资料目录持续同步'):
        st.caption('仅同步服务器允许的目录。Docker默认 /app/imports 对应项目 docs 目录；新资料默认私有。目录也可为由管理员维护的Git工作副本，不自动执行Git命令。')
        for connector in api('GET', f'/knowledge-bases/{kb_id}/connectors').json():
            st.write(connector['name'] + (' · 已启用' if connector['enabled'] else ' · 已停用'))
            st.json(connector['status'])
            if connector['enabled']:
                left, right = st.columns(2)
                if left.button('立即同步', key='sync:' + connector['id']):
                    st.json(api('POST', f'/connectors/{connector["id"]}/sync', timeout=180).json())
                if right.button('停用同步', key='disable-sync:' + connector['id']):
                    api('DELETE', f'/connectors/{connector["id"]}')
                    st.rerun()
        with st.form('new-connector'):
            name = st.text_input('同步源名称', max_chars=120)
            path = st.text_input('服务器目录', value='/app/imports', max_chars=300)
            interval = st.number_input('同步间隔（秒）', min_value=60, max_value=86400, value=300)
            deletions = st.checkbox('源文件删除后同步撤下对应资料')
            create = st.form_submit_button('创建目录连接器')
        if create:
            api('POST', f'/knowledge-bases/{kb_id}/connectors', json=dict(name=name, directory=path,
                interval_seconds=int(interval), sync_deletions=deletions))
            st.success('已创建，由后台任务定期同步。')
