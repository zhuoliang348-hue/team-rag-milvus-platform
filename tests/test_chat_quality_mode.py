"""Request-scoped review settings across synchronous, streaming and Agent chats."""
import asyncio
import time
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk

from quality import Assessment, CitationEvidence, Grounding, QualityConfig, REFUSAL, REJECTED
from tests import test_service as fixtures


class Judge:
    def __init__(self, sufficient=True):
        self.sufficient, self.assessments, self.groundings = sufficient, 0, 0

    def assess(self, question, hits):
        self.assessments += 1
        return Assessment(sufficient=self.sufficient, evidence_ids=[1] if self.sufficient else [])

    def ground(self, question, answer, hits):
        self.groundings += 1
        return Grounding(supported=False, evidence=[])


class StreamModel:
    async def astream(self, messages):
        for text in ('UNSUPPORTED_DRAFT[1]', '。'):
            yield AIMessageChunk(content=text)
            await asyncio.sleep(.03)


class AgentModel:
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return AIMessage(content='UNSUPPORTED_AGENT_DRAFT[1]')


class ChatQualityModeTests(unittest.TestCase):
    def setUp(self):
        self.h = fixtures.ServiceTests(methodName='runTest')
        self.h.setUp()
        self.addCleanup(self.h.doCleanups)
        self.h.upload(text='项目使用 Milvus 保存向量。', visibility='kb')
        self.h.worker.run_once()
        self.threads = {name: self.h.request(name, 'POST', '/threads', {'kb_id': self.h.kb}).json()['id']
                        for name in ('alice', 'bob')}
        self.chat = self.h.app.state.chat
        self.base = QualityConfig(mode='off', max_retries=0, retry_budget_seconds=2)
        self.chat.quality_config = self.base
        self.chat.judge = Judge()
        self.chat.model_factory = AgentModel
        self.rewrite = patch.dict('os.environ', {'QUERY_REWRITE_MODE': 'rules', 'ROUTER_MODE': 'rules'})
        self.rewrite.start()
        self.addCleanup(self.rewrite.stop)

    def message(self, user='alice', **options):
        return self.h.request(user, 'POST', f'/threads/{self.threads[user]}/messages',
                              {'question': '项目使用什么保存向量？', **options})

    def start(self, key, user='alice', **options):
        return self.h.client.post(f'/threads/{self.threads[user]}/runs',
            headers={'Authorization': 'Bearer ' + self.h.tokens[user], 'Idempotency-Key': key},
            json={'question': '项目使用什么保存向量？', **options})

    def wait(self, run_id, user='alice', checked=True):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            response = self.h.request(user, 'GET', '/chat-runs/' + run_id)
            self.h.assert_ok(response)
            row = response.json()
            if row['state'] in ('succeeded', 'failed', 'cancelled'):
                self.assertEqual(row['state'], 'succeeded', row)
                return row
            # Guarded streams must not release an unreviewed draft.
            if checked:
                self.assertNotIn('UNSUPPORTED_DRAFT', row.get('text', ''))
            time.sleep(.02)
        self.fail('chat did not finish')

    def test_sync_override_does_not_change_other_users_or_server_default(self):
        checked = self.h.assert_ok(self.message(quality_mode='guarded')).json()
        self.assertEqual(checked['quality']['mode'], 'guarded')
        self.assertEqual(checked['answer'], REJECTED)
        self.assertEqual(self.chat.judge.groundings, 1)
        for user, options in (('bob', {}), ('alice', {'quality_mode': 'off'}), ('alice', {})):
            result = self.h.assert_ok(self.message(user, **options)).json()
            self.assertEqual(result['quality']['mode'], 'off')
            self.assertIn('Milvus', result['answer'])
        self.assertIs(self.chat.quality_config, self.base)
        self.assertEqual(self.chat.judge.groundings, 1)

    def test_explicit_off_overrides_guarded_default_but_omission_inherits_it(self):
        self.chat.quality_config = QualityConfig(mode='guarded', max_retries=0)
        unchecked = self.h.assert_ok(self.message(quality_mode='off')).json()
        self.assertEqual(unchecked['quality']['mode'], 'off')
        self.assertEqual(self.chat.judge.assessments, 0)
        inherited = self.h.assert_ok(self.message()).json()
        self.assertEqual(inherited['answer'], REJECTED)
        self.assertEqual(inherited['quality']['mode'], 'guarded')

    def test_insufficient_evidence_refuses_or_uses_explicit_general_fallback(self):
        self.chat.judge = Judge(sufficient=False)
        self.chat.general_answerer = lambda *a, **kw: '通用说明'
        refused = self.h.assert_ok(self.message(quality_mode='guarded')).json()
        self.assertEqual(refused['answer'], REFUSAL)
        general = self.h.assert_ok(self.message(quality_mode='guarded', allow_general_fallback=True)).json()
        self.assertEqual(general['answer_origin'], 'model_general')
        self.assertEqual(general['quality']['mode'], 'guarded')
        self.assertEqual(general['sources'], [])

    def test_supported_answer_is_released_with_both_checks_recorded(self):
        class SupportingJudge(Judge):
            def ground(self, question, answer, hits):
                return Grounding(supported=True,
                    evidence=[CitationEvidence(reference=1, quote='项目使用 Milvus 保存向量。')])

        self.chat.judge = SupportingJudge()
        result = self.h.assert_ok(self.message(quality_mode='guarded')).json()
        self.assertEqual(result['quality']['status'], 'answered')
        self.assertTrue(result['quality']['evidence_checked'])
        self.assertTrue(result['quality']['citation_checked'])
        self.assertIn('Milvus', result['answer'])
        self.assertTrue(result['sources'])

    def test_streaming_override_hides_rejected_draft_and_keeps_default(self):
        self.chat.stream_model_factory = StreamModel
        response = self.start('checked', quality_mode='guarded')
        self.assertEqual(response.status_code, 202, response.text)
        row = self.wait(response.json()['id'])
        self.assertEqual(row['result']['quality']['mode'], 'guarded')
        self.assertEqual(row['text'], REJECTED)
        # Another user's omitted setting still inherits the original off default.
        row = self.wait(self.start('other', user='bob').json()['id'], user='bob', checked=False)
        self.assertEqual(row['result']['quality']['mode'], 'off')
        self.assertIn('UNSUPPORTED_DRAFT', row['text'])
        self.assertIs(self.chat.quality_config, self.base)

    def test_agent_override_is_honored_in_both_message_and_run_endpoints(self):
        direct = self.h.assert_ok(self.message(kind='agent', quality_mode='guarded')).json()
        self.assertEqual(direct['answer'], REJECTED)
        response = self.start('agent', user='bob', kind='agent', quality_mode='guarded')
        self.assertEqual(response.status_code, 202, response.text)
        row = self.wait(response.json()['id'], user='bob')
        self.assertEqual(row['result']['quality']['mode'], 'guarded')
        self.assertEqual(row['text'], REJECTED)
        self.assertNotIn('UNSUPPORTED_AGENT_DRAFT', row['text'])

    def test_invalid_modes_are_rejected_and_idempotency_includes_review_setting(self):
        for value in ('strict', '', True):
            with self.subTest(value=value):
                self.assertEqual(self.message(quality_mode=value).status_code, 422)
                self.assertEqual(self.start('invalid', quality_mode=value).status_code, 422)
        response = self.start('same-key', quality_mode='off')
        self.assertEqual(response.status_code, 202, response.text)
        self.wait(response.json()['id'])
        self.assertEqual(self.start('same-key', quality_mode='guarded').status_code, 409)

