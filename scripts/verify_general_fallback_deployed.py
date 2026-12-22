"""Exercise deployed API with an empty temporary KB; remove only owned test data."""
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
from sqlalchemy import delete, select
from general_fallback import DISCLAIMER
from rag_service.config import Settings
from rag_service.database import Database
from rag_service.models import (ChatRun, ChatThread, ChatTurn, Document, KBMember,
                                KnowledgeBase, LoginSession, User)
from rag_service.security import issue_token


def main():
    settings = Settings.from_env()
    db = Database(settings)
    seed = json.loads((settings.storage.parent / 'phase3-technical-seed.json').read_text(encoding='utf-8'))
    raw = kb_id = thread_id = run_id = None
    name = 'temporary-fallback-verification-' + uuid.uuid4().hex
    try:
        with db.session() as session:
            owner = session.get(User, seed['owner_id'])
            raw = issue_token(session, owner, seconds=180)
        with httpx.Client(base_url='http://127.0.0.1:8000', trust_env=False, timeout=20,
                          headers={'Authorization': 'Bearer ' + raw}) as client:
            schema = client.get('/openapi.json').json()['components']['schemas']['Question']['properties']
            assert schema['allow_general_fallback']['default'] is False
            created = client.post('/knowledge-bases', json={'org_id': seed['org_id'], 'name': name})
            created.raise_for_status()
            kb_id = created.json()['id']
            created = client.post('/threads', json={'kb_id': kb_id})
            created.raise_for_status()
            thread_id = created.json()['id']
            body = {'question': '请用两句话解释二分查找的基本原理。', 'mode': 'bm25', 'allow_general_fallback': True}
            headers = {'Idempotency-Key': name}
            admission = client.post(f'/threads/{thread_id}/runs', json=body, headers=headers)
            admission.raise_for_status()
            run_id = admission.json()['id']
            deadline = time.monotonic() + 110
            while time.monotonic() < deadline:
                state = client.get('/chat-runs/' + run_id)
                state.raise_for_status()
                state = state.json()
                if state['state'] in ('succeeded', 'failed', 'cancelled'):
                    break
                time.sleep(.25)
            assert state['state'] == 'succeeded', state.get('message', state['state'])
            result = state['result']
            assert result['answer_origin'] == 'model_general' and result['sources'] == []
            assert result['answer'].startswith(DISCLAIMER) and '二分' in result['answer']
            assert result['fallback_reason'] == 'no_hits'
            turns = client.get(f'/threads/{thread_id}/turns').json()
            assert len(turns) == 1 and turns[0]['answer_origin'] == 'model_general'
            replay = client.post(f'/threads/{thread_id}/runs', json=body, headers=headers).json()
            assert replay['id'] == run_id and replay['replayed']
            print(json.dumps({'passed': True, 'scope': 'empty temporary KB, public synthetic question only',
                'default_off': True, 'managed_api_general_answer': True, 'history_provenance': True,
                'idempotency': True, 'sources_empty': True, 'trace': result['trace']}, ensure_ascii=False, indent=2))
    finally:
        with db.session() as session:
            if raw:
                session.execute(delete(LoginSession).where(LoginSession.token_hash == hashlib.sha256(raw.encode()).hexdigest()))
            kb = session.get(KnowledgeBase, kb_id) if kb_id else None
            if kb:
                assert kb.name == name and kb.owner_id == seed['owner_id']
                assert not session.scalar(select(Document.id).where(Document.kb_id == kb_id))
                threads = list(session.scalars(select(ChatThread.id).where(ChatThread.kb_id == kb_id)))
                assert all(session.get(ChatThread, t).user_id == seed['owner_id'] for t in threads)
                assert not session.scalar(select(ChatRun.id).where(ChatRun.thread_id.in_(threads),
                    ChatRun.state.in_(['queued', 'running'])))
                session.execute(delete(ChatRun).where(ChatRun.thread_id.in_(threads)))
                session.execute(delete(ChatTurn).where(ChatTurn.thread_id.in_(threads)))
                session.execute(delete(ChatThread).where(ChatThread.kb_id == kb_id))
                session.execute(delete(KBMember).where(KBMember.kb_id == kb_id))
                session.delete(kb)
        db.close()


if __name__ == '__main__':
    main()
