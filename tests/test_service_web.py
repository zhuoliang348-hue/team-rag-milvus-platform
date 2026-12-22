from pathlib import Path
import time
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import tests.test_service as service_tests


class ServiceWebTests(service_tests.ServiceTests):
    # Run only these UI cases in this subclass; the API suite has its own class.
    def app_for(self, name=None):
        from rag_service.client import APIClient
        parent = self
        self.ui_requests = []
        def request(client, method, path, **kwargs):
            parent.ui_requests.append((method, path))
            headers = kwargs.pop('headers', {})
            headers.update({'Authorization': 'Bearer ' + client.token} if client.token else {})
            response = parent.client.request(method, path,
                headers=headers, **kwargs)
            response.raise_for_status()
            return response
        replacement = patch.object(APIClient, 'request', request)
        replacement.start()
        self.addCleanup(replacement.stop)
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'service_web.py'))
        if name:
            app.session_state['access_token'] = self.tokens[name]
        return app.run(timeout=15)

    def navigate(self, app, page):
        app.radio(key='workspace-page').set_value(page).run(timeout=15)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        return app

    def finish_chat(self, app):
        for _ in range(30):
            app.run(timeout=15)
            if any('private secret' in item.value for item in app.text):
                return
            time.sleep(.04)
        self.fail('Background answer was not displayed')

    def test_ui_login_and_logout(self):
        app = self.app_for()
        app.text_input[0].set_value('bob')
        app.text_input[1].set_value('safe-test-password-123')
        next(button for button in app.button if button.label == '登录').click().run(timeout=15)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(app.session_state['access_token'])
        next(button for button in app.button if button.label == '退出登录').click().run(timeout=15)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(button.label == '登录' for button in app.button))

    def test_ui_chat_and_reader_document_controls(self):
        self.upload(visibility='kb')
        self.worker.run_once()
        app = self.app_for('bob')
        self.assertEqual(len(app.exception), 0)
        next(button for button in app.button if button.label == '新建会话').click().run(timeout=15)
        app.chat_input[0].set_value('文档说了什么？').run(timeout=15)
        self.finish_chat(app)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any('private secret' in item.value for item in app.text))
        self.navigate(app, '文档')
        self.assertFalse(any(button.label in ('删除文档', '提交入库', '提交更新') for button in app.button))

    def test_general_fallback_checkbox_is_opt_in_and_answer_label_persists(self):
        self.app.state.chat.general_answerer = lambda *a, **kw: 'RAG结合检索与生成。'
        app = self.app_for('bob')
        self.assertFalse(app.checkbox(key='allow-general-fallback').value)
        app.checkbox(key='allow-general-fallback').check().run(timeout=15)
        app.chat_input[0].set_value('什么是RAG？').run(timeout=15)
        for _ in range(30):
            app.run(timeout=15)
            if any('RAG结合检索与生成' in item.value for item in app.text):
                break
            time.sleep(.04)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any('未经本知识库验证' in item.value for item in app.text))
        self.assertTrue(any('模型通用知识' in item.value for item in app.caption))
        threads = self.request('bob', 'GET', '/threads').json()
        turns = self.request('bob', 'GET', f'/threads/{threads[0]["id"]}/turns').json()
        self.assertEqual(turns[0]['answer_origin'], 'model_general')
        self.assertEqual(turns[0]['sources'], [])

    def test_evidence_review_checkbox_controls_next_question_and_displays_result(self):
        from quality import Assessment, REFUSAL

        class Insufficient:
            def assess(self, *args):
                return Assessment(sufficient=False, evidence_ids=[])

        self.upload(visibility='kb')
        self.worker.run_once()
        self.app.state.chat.judge = Insufficient()
        app = self.app_for('bob')
        self.assertFalse(app.checkbox(key='evidence-review').value)
        app.checkbox(key='evidence-review').check().run(timeout=15)
        app.chat_input[0].set_value('文档说了什么？').run(timeout=15)
        for _ in range(30):
            app.run(timeout=15)
            if any(REFUSAL in item.value for item in app.text):
                break
            time.sleep(.04)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(REFUSAL in item.value for item in app.text))
        self.assertTrue(any('本轮证据审核：开启' in item.value for item in app.caption))
        app.checkbox(key='evidence-review').uncheck().run(timeout=15)
        app.chat_input[0].set_value('再说一次文档内容。').run(timeout=15)
        self.finish_chat(app)
        threads = self.request('bob', 'GET', '/threads').json()
        turns = self.request('bob', 'GET', f'/threads/{threads[0]["id"]}/turns').json()
        self.assertEqual([turn['quality']['mode'] for turn in turns], ['guarded', 'off'])
        self.assertEqual(self.app.state.chat.quality_config.mode, 'off')

    def test_saved_preset_restores_in_a_new_web_session_and_manual_edits_become_custom(self):
        app = self.app_for('bob')
        app.selectbox(key='chat-preset').set_value('strict').run(timeout=15)
        self.assertTrue(app.checkbox(key='evidence-review').value)
        next(button for button in app.button if button.label == '保存我的问答设置').click().run(timeout=15)
        restored = self.app_for('bob')
        self.assertEqual(restored.selectbox(key='chat-preset').value, 'strict')
        self.assertTrue(restored.checkbox(key='evidence-review').value)
        restored.checkbox(key='evidence-review').uncheck().run(timeout=15)
        self.assertEqual(restored.selectbox(key='chat-preset').value, 'custom')
        self.assertFalse(restored.checkbox(key='evidence-review').value)

    def test_retrieval_debug_and_operations_work_for_a_reader(self):
        self.upload(visibility='kb')
        self.worker.run_once()
        app = self.app_for('bob')
        self.navigate(app, '检索调试')
        next(item for item in app.text_area if item.label == '测试问题').set_value('文档内容是什么？')
        next(button for button in app.button if button.label == '比较检索结果').click().run(timeout=15)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(any('private secret' in item.value for item in app.text))
        self.navigate(app, '质量与运营')
        self.assertFalse(any(button.label == '创建目录连接器' for button in app.button))

    def test_ui_admin_controls_render_without_exposing_passwords(self):
        app = self.app_for('admin')
        self.navigate(app, '账号与审计')
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any(button.label == '创建账号' for button in app.button))
        self.assertFalse(any('argon2' in item.value for item in app.markdown))

    def test_ui_download_uses_api_capability_not_static_media_cache(self):
        self.upload(visibility='kb')
        self.worker.run_once()
        app = self.app_for('bob')
        self.navigate(app, '文档')
        next(box for box in app.checkbox if box.label == '准备下载选中文档').check().run(timeout=15)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.get('download_button')), 0)
        self.assertEqual(len(app.get('link_button')), 1)

    def test_first_message_creates_thread_without_extra_setup(self):
        self.upload(visibility='kb')
        self.worker.run_once()
        app = self.app_for('bob')
        app.chat_input[0].set_value('文档中的要点是什么？').run(timeout=15)
        self.finish_chat(app)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(any('private secret' in item.value for item in app.text))
        threads = self.request('bob', 'GET', '/threads').json()
        self.assertEqual(len(threads), 1)

    def test_navigation_loads_only_selected_view_and_keeps_active_thread(self):
        app = self.app_for('admin')
        self.assertNotIn(('GET', '/admin/users'), self.ui_requests)
        self.assertNotIn(('GET', '/tokens'), self.ui_requests)
        for _ in range(2):
            next(button for button in app.button if button.label == '新建会话').click().run(timeout=15)
        thread_key = 'thread-select:' + self.kb
        older = self.request('admin', 'GET', '/threads').json()[-1]['id']
        app.selectbox(key=thread_key).set_value(older).run(timeout=15)
        self.navigate(app, '文档')
        self.navigate(app, '问答')
        self.assertEqual(app.selectbox(key=thread_key).value, older)

    def test_reader_can_visit_all_views_without_admin_requests(self):
        app = self.app_for('bob')
        for page in ('文档', '成员与共享', '账号与审计', '质量评测', '问答'):
            self.navigate(app, page)
            if page == '成员与共享':
                self.assertFalse(any(button.label in ('创建知识库', '保存组织成员', '保存知识库成员')
                                     for button in app.button))
        self.assertNotIn(('GET', '/admin/users'), self.ui_requests)
        self.assertNotIn(('GET', '/admin/audit'), self.ui_requests)

    def test_suggestion_fills_composer_without_sending_question(self):
        app = self.app_for('bob')
        next(button for button in app.button if button.label.startswith('概括资料')).click().run(timeout=15)
        self.assertEqual(len(app.exception), 0)
        self.assertIn('关键要点', app.chat_input[0].value)
        self.assertFalse(any(method == 'POST' and '/messages' in path for method, path in self.ui_requests))

    def test_editor_can_generate_and_review_technical_candidates(self):
        self.upload(text='项目使用Milvus保存向量。', visibility='kb')
        self.worker.run_once()
        app = self.app_for('alice')
        self.navigate(app, '质量评测')
        next(button for button in app.button if button.label == '从已入库技术文档生成待审核候选题').click().run(timeout=15)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(any(item.label == '参考答案（请用自己的话核对）' for item in app.text_area))
        next(item for item in app.text_area if item.label == '参考答案（请用自己的话核对）').set_value('项目使用Milvus保存向量。')
        next(box for box in app.checkbox if box.label.startswith('已人工核对')).check()
        next(button for button in app.button if button.label == '保存本题标注').click().run(timeout=15)
        self.assertEqual(len(app.error), 0)
        self.assertTrue(any('已审核 1 题' in item.value for item in app.caption))


# Avoid inheriting and rerunning the API test methods under the UI class.
for _name in list(service_tests.ServiceTests.__dict__):
    if _name.startswith('test_'):
        setattr(ServiceWebTests, _name, None)
