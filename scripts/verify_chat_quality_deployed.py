"""Verify per-request review using an isolated KB and a public synthetic document."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
from sqlalchemy import delete, select
from quality import REFUSAL, QualityConfig
from rag_service.config import Settings
from rag_service.database import Database
from rag_service.models import (ChatRun, ChatThread, ChatTurn, Document, DocumentGrant,
    DocumentVersion, Job, JobProgress, KBMember, KnowledgeBase, LoginSession, User)
from rag_service.security import issue_token
from rag_service.vectors import MilvusIndex


def main():
    settings, name = Settings.from_env(), 'temporary-review-verification-' + uuid.uuid4().hex
    db = Database(settings)
    seed = json.loads((settings.storage.parent / 'phase3-technical-seed.json').read_text(encoding='utf-8'))
    raw = kb_id = None
    try:
        with db.session() as session:
            raw = issue_token(session, session.get(User, seed['owner_id']), seconds=600)
        with httpx.Client(base_url='http://127.0.0.1:8000', trust_env=False, timeout=125,
                          headers={'Authorization': 'Bearer ' + raw}) as client:
            def request(method, path, **kwargs):
                response = client.request(method, path, **kwargs)
                response.raise_for_status()
                return response.json()

            def wait(get, success, failed):
                deadline = time.monotonic() + 115
                while time.monotonic() < deadline:
                    value = get()
                    if value['state'] in success:
                        return value
                    if value['state'] in failed:
                        raise AssertionError('temporary verification task failed: ' + value['state'])
                    time.sleep(.25)
                raise TimeoutError('temporary verification task timed out')

            schema = request('GET', '/openapi.json')['components']['schemas']['Question']['properties']
            assert 'quality_mode' in schema
            kb_id = request('POST', '/knowledge-bases', json={'org_id': seed['org_id'], 'name': name})['id']
            doc = request('POST', f'/knowledge-bases/{kb_id}/documents',
                files={'file': ('review-fixture.txt',
                    '这是虚构的验收示例。晨星系统每周三正式发版。工单复核需要两名审核员。'.encode(), 'text/plain')})
            wait(lambda: request('GET', '/jobs/' + doc['job']['id']), {'succeeded'}, {'failed', 'cancelled'})
            thread = request('POST', '/threads', json={'kb_id': kb_id})['id']
            admission = request('POST', f'/threads/{thread}/runs', headers={'Idempotency-Key': name},
                json={'question': '根据资料，晨星系统每周几正式发版？', 'mode': 'bm25', 'quality_mode': 'guarded'})
            checked = wait(lambda: request('GET', '/chat-runs/' + admission['id']),
                           {'succeeded'}, {'failed', 'cancelled', 'interrupted'})['result']
            assert checked['quality']['mode'] == 'guarded' and checked['quality']['status'] == 'answered'
            assert checked['quality']['evidence_checked'] and checked['quality']['citation_checked']
            assert '三' in checked['answer'] and checked['sources']
            unchecked = request('POST', f'/threads/{thread}/messages',
                json={'question': '根据资料，工单复核需要几名审核员？', 'mode': 'bm25', 'quality_mode': 'off'})
            assert unchecked['quality']['mode'] == 'off' and not unchecked['quality']['evidence_checked']
            refused = request('POST', f'/threads/{thread}/messages',
                json={'question': '根据资料，晨星系统负责人的电话号码是什么？', 'mode': 'bm25', 'quality_mode': 'guarded'})
            assert refused['quality']['status'] == 'refused' and refused['answer'] == REFUSAL
            assert QualityConfig.from_env().mode == 'off'
            turns = request('GET', f'/threads/{thread}/turns')
            assert [row['quality']['mode'] for row in turns] == ['guarded', 'off', 'guarded']
            print(json.dumps({'passed': True, 'scope': 'isolated KB, public synthetic fixture only',
                'managed_review_passed': True, 'sync_review_off': True, 'insufficient_evidence_refused': True,
                'history_preserves_request_settings': True, 'server_default_unchanged': True,
                'guarded_quality': checked['quality'], 'off_quality': unchecked['quality'],
                'refusal_quality': refused['quality']}, ensure_ascii=False, indent=2))
    finally:
        # Only resources belonging to this uniquely named temporary KB may be removed.
        with db.session() as session:
            if raw:
                session.execute(delete(LoginSession).where(LoginSession.token_hash == hashlib.sha256(raw.encode()).hexdigest()))
            kb = session.get(KnowledgeBase, kb_id) if kb_id else None
            if kb:
                assert kb.name == name and kb.owner_id == seed['owner_id']
                docs = list(session.scalars(select(Document).where(Document.kb_id == kb_id)))
                ids = [doc.id for doc in docs]
                threads = list(session.scalars(select(ChatThread.id).where(ChatThread.kb_id == kb_id)))
                assert not session.scalar(select(ChatRun.id).where(ChatRun.thread_id.in_(threads),
                    ChatRun.state.in_(['queued', 'running'])))
                jobs = list(session.scalars(select(Job).where(Job.document_id.in_(ids))))
                assert all(job.state not in ('pending', 'running') for job in jobs)
                index = MilvusIndex(settings)
                for doc in docs:
                    index.delete_document({'id': doc.id, 'kb_id': kb_id, 'org_id': kb.org_id})
                session.execute(delete(ChatRun).where(ChatRun.thread_id.in_(threads)))
                session.execute(delete(ChatTurn).where(ChatTurn.thread_id.in_(threads)))
                session.execute(delete(ChatThread).where(ChatThread.kb_id == kb_id))
                session.execute(delete(JobProgress).where(JobProgress.job_id.in_([job.id for job in jobs])))
                session.execute(delete(Job).where(Job.document_id.in_(ids)))
                session.execute(delete(DocumentGrant).where(DocumentGrant.document_id.in_(ids)))
                session.execute(delete(DocumentVersion).where(DocumentVersion.document_id.in_(ids)))
                session.execute(delete(Document).where(Document.kb_id == kb_id))
                session.execute(delete(KBMember).where(KBMember.kb_id == kb_id))
                root = settings.storage.resolve()
                directory = (root / kb.org_id / kb_id).resolve()
                assert directory.is_relative_to(root) and directory.name == kb_id
                if directory.exists():
                    shutil.rmtree(directory)
                session.delete(kb)
        db.close()


if __name__ == '__main__':
    main()
