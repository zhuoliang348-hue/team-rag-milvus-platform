"""Streamlit components for cancellable answers and human-reviewed evaluation."""
import json
import uuid

import httpx
import streamlit as st

from rag_service.client import error_message

STAGES = {'queued': '等待处理', 'rewrite': '理解本轮问题', 'retrieval': '查找资料',
    'evidence_check': '检查资料是否充分', 'generation': '正在生成回答', 'answer_check': '核对答案与引用',
    'agent': '正在调用工具并整理回答', 'cancelling': '正在停止并释放资源',
    'general_fallback': '资料不足，正在生成未经知识库验证的通用知识补充'}


def live_answer(api, thread_id):
    key = 'chat-run:' + thread_id
    recovery_key = 'chat-run-recovery:' + thread_id

    def show_recovery(recovery):
        run_id, message, is_error = recovery
        if message:
            (st.error if is_error else st.info)(message)
            if st.button('继续提问', key='dismiss:' + run_id):
                st.session_state[recovery_key] = (run_id, '', is_error)
                st.rerun()

    recovery = st.session_state.get(recovery_key)
    if key not in st.session_state:
        if recovery and recovery[1]:
            show_recovery(recovery)
            return False
        runs = api('GET', f'/threads/{thread_id}/runs').json()
        active = next((row for row in runs if row['state'] in ('queued', 'running')
                       and (not recovery or row['id'] != recovery[0])), None)
        if active:
            st.session_state[key] = active['id']
    run_id = st.session_state.get(key)
    if not run_id:
        return False

    def stop_polling(message, *, is_error=False):
        st.session_state.pop(key, None)
        recovery = (run_id, message, is_error)
        st.session_state[recovery_key] = recovery
        show_recovery(recovery)

    @st.fragment(run_every=1)
    def poll():
        if st.session_state.get(key) != run_id:
            recovery = st.session_state.get(recovery_key)
            if recovery and recovery[0] == run_id:
                show_recovery(recovery)
            return
        try:
            state = api('GET', f'/chat-runs/{run_id}').json()
            if state['state'] == 'succeeded':
                st.session_state.pop(key, None)
                st.rerun()
            if state.get('question'):
                with st.chat_message('user'):
                    st.text(state['question'])
            if state['state'] in ('failed', 'cancelled', 'interrupted'):
                stop_polling(state.get('message', '本轮回答已中断，请重新提问。'))
                return
            with st.chat_message('assistant'):
                stage = state.get('stage', '')
                st.caption(STAGES.get(stage, '工具助手正在执行：' + stage.removeprefix('agent:') if stage.startswith('agent:') else '正在处理'))
                if state.get('text'):
                    st.text(state['text'])
                if st.button('停止回答', key='cancel:' + run_id, disabled=state.get('cancel_requested', False)):
                    api('POST', f'/chat-runs/{run_id}/cancel')
                    st.rerun(scope='fragment')
        except httpx.HTTPStatusError as error:
            if error.response.status_code not in (404, 409):
                raise
            stop_polling(error_message(error), is_error=True)
            return
    poll()
    return bool(st.session_state.get(key))


def job_progress(api, job):
    @st.fragment(run_every=2 if job['state'] in ('pending', 'running') else None)
    def poll():
        current = api('GET', f'/jobs/{job["id"]}').json() if job['state'] in ('pending', 'running') else job
        if current['state'] != job['state']:
            st.rerun()
        progress = current.get('progress', {})
        labels = {'starting': '准备文件', 'parsing': '解析文档', 'chunking': '整理文档片段',
                  'embedding': '生成检索向量', 'writing': '写入索引', 'verifying': '校验索引'}
        st.caption(labels.get(progress.get('stage'), '等待处理') if current['state'] in ('pending', 'running') else '')
        done, total = progress.get('completed_pages'), progress.get('total_pages')
        if total:
            st.progress(min(done / total, 1.), text=f'解析页数 {done}/{total}（不是整个入库任务的完成比例）')
        total = progress.get('chunks_total')
        if total:
            st.caption(f'索引片段 {progress.get("chunks_done", 0)}/{total}')
        if progress.get('cache_hit'):
            st.caption('已复用本版本的处理缓存')
    poll()


def submit(api, thread_id, body):
    # Keep the same key if a network error leaves admission uncertain.
    signature = json.dumps([thread_id, body], sort_keys=True, ensure_ascii=False)
    pending = st.session_state.get('chat-pending')
    if not pending or pending['signature'] != signature:
        pending = {'signature': signature, 'key': uuid.uuid4().hex}
        st.session_state['chat-pending'] = pending
    result = api('POST', f'/threads/{thread_id}/runs', json=body,
                 headers={'Idempotency-Key': pending['key']}).json()
    st.session_state['chat-run:' + thread_id] = result['id']
    st.session_state.pop('chat-pending', None)


def business_evaluation(api, kb_id, download_link):
    st.subheader('技术文档标注与对照评测')
    st.caption('候选题始终待审核。请核对问题、参考答案、文档版本、页码与原文，再勾选审核通过。')
    base = f'/knowledge-bases/{kb_id}'
    if st.button('从已入库技术文档生成待审核候选题', key='technical-draft'):
        api('POST', base + '/technical-evaluation-draft', timeout=600)
        st.rerun()
    imported = st.file_uploader('导入标注集 JSON', type=['json'], key='business-import')
    if st.button('保存导入的标注集', disabled=imported is None):
        api('POST', base + '/evaluation-datasets', json=json.loads(imported.getvalue().decode('utf-8-sig')), timeout=600)
        st.rerun()
    datasets = api('GET', base + '/evaluation-datasets').json()
    if not datasets:
        st.info('先在文档空间上传项目技术文档，完成入库后生成候选题。也可导入人工编写的标注集。')
        return
    mapping = {row['id']: row for row in datasets}
    selected = st.selectbox('我的标注集', list(mapping), format_func=lambda x: mapping[x]['name'], key='business-dataset')
    if mapping[selected].get('stale'):
        st.warning('这个标注集的资料版本或访问权限已变化。请生成新的候选题并重新核对证据，旧题不会继续计分。')
        return
    dataset = api('GET', base + '/evaluation-datasets/' + selected).json()
    cases = dataset['cases']
    chosen = st.selectbox('待核对题目', [c['id'] for c in cases],
        format_func=lambda value: next(('✓ ' if c['review_status'] == 'approved' else '待审核 · ') + c['question'][:55]
                                       for c in cases if c['id'] == value), key='business-case:' + selected)
    case = next(c for c in cases if c['id'] == chosen)
    with st.form('business-review:' + selected + ':' + str(dataset['revision']) + ':' + chosen):
        question = st.text_area('问题', value=case['question'], max_chars=2000)
        reference = st.text_area('参考答案（请用自己的话核对）', value=case['reference_answer'], max_chars=3000)
        answerable = st.checkbox('当前账号可访问的资料中有答案', value=case['answerable'])
        evidence = st.text_area('证据：文档 ID、版本 ID、页码和逐字原文',
            value=json.dumps(case['evidence'], ensure_ascii=False, indent=2), height=200)
        group = st.text_input('文档家族分组（同一文档及改写问题保持一致）', value=case['group'])
        tags = st.text_input('题目类别（逗号分隔）', value=','.join(case['tags']))
        st.caption('固定分组：' + ('留出验证' if case['split'] == 'holdout' else '校准调参') + '；修改group会改变分组，请勿用来挑选成绩。')
        approved = st.checkbox('已人工核对问题、答案与全部证据，审核通过', value=case['review_status'] == 'approved')
        save = st.form_submit_button('保存本题标注')
    if save:
        edited = {k: v for k, v in case.items() if k != 'split'}
        edited.update(question=question, reference_answer=reference, answerable=answerable,
            evidence=json.loads(evidence), group=group, tags=[t.strip() for t in tags.split(',') if t.strip()],
            review_status='approved' if approved else 'draft')
        payload = [{k: v for k, v in (edited if c['id'] == chosen else c).items() if k != 'split'} for c in cases]
        api('PUT', base + '/evaluation-datasets/' + selected,
            json={'name': dataset['name'], 'cases': payload, 'expected_revision': dataset['revision']}, timeout=600)
        st.rerun()
    approved_count = sum(c['review_status'] == 'approved' for c in cases)
    st.caption(f'共 {len(cases)} 题，已审核 {approved_count} 题；草稿不计分。')
    with st.expander('导出标注备份'):
        # Annotation sets are private and may quote documents; render only in this session.
        st.code(json.dumps({'name': dataset['name'], 'cases': [{k: v for k, v in c.items() if k != 'split'} for c in cases]}, ensure_ascii=False, indent=2), language='json')
    split = st.radio('本次评测分组', ['calibration', 'holdout'], horizontal=True,
        format_func=lambda x: '校准调参' if x == 'calibration' else '留出验证', key='business-split')
    answers = st.checkbox('对照评测同时生成回答（会调用模型）', key='business-answers')
    review = st.checkbox('用参考答案进行模型评审（增加调用，仍需人工复核）', disabled=not answers, key='business-review')
    guarded = st.checkbox('比较开启证据检查后的表现', disabled=not answers, key='business-guard')
    strategies = ([{'mode': 'hybrid', 'quality': value} for value in ('off', 'guarded')] if guarded else
                  [{'mode': 'bm25'}, {'mode': 'hybrid'}, {'mode': 'hybrid', 'rerank': True}])
    if split == 'holdout':
        st.caption('请先在校准题上确定策略，再查看留出题；留出题不用于反复调参。')
    eligible_count = sum(c['review_status'] == 'approved' and c['split'] == split for c in cases)
    offsets = list(range(0, max(eligible_count, 1), 20))
    offset = st.selectbox('评测批次（每批最多20题）', offsets,
        format_func=lambda x: f'第{x+1}–{min(x+20, eligible_count)}题', key='business-batch:' + selected + ':' + split)
    if st.button('运行对照评测', disabled=approved_count == 0, type='primary'):
        with st.spinner('正在对同一组审核题运行各个策略…'):
            report = api('POST', base + '/evaluation-datasets/' + selected + '/compare', timeout=1800,
                json={'split': split, 'offset': offset, 'strategies': strategies, 'answers': answers, 'review_answers': review and answers}).json()
        st.dataframe([{'策略': str(row['strategy']), '题数': row['case_count'], '错误': row['error_count'],
            '达到门槛': row['passed'], **row['metrics'],
            'P50毫秒': row['performance']['latency_p50_ms'], 'P95毫秒': row['performance']['latency_p95_ms']}
            for row in report['reports']], hide_index=True)
        with st.expander('查看逐题证据和完整报告'):
            st.json(report)
        download_link('exports', report['export_id'], '下载对照评测报告')
    reports = api('GET', base + '/evaluation-datasets/' + selected + '/reports').json()
    if reports:
        with st.expander('最近30天的评测报告'):
            for row in reports:
                st.caption(f'标注版本 {row["dataset_revision"]} · {row["split"]} · {row["id"][:8]}')
                if row['downloadable']:
                    download_link('exports', row['id'], '准备下载报告 ' + row['id'][:8])
                else:
                    st.caption('资料或权限已变化，此报告停止下载，请重新评测。')
