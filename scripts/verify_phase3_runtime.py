"""Read-only deployed-service checks, with a short-lived token revoked on exit."""
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import httpx
from sqlalchemy import delete, select
from rag_service.business_eval import split_for
from rag_service.config import Settings
from rag_service.database import Database
from rag_service.models import Document, EvaluationDataset, LoginSession, SchemaVersion, User
from rag_service.security import issue_token
from rag_service.vectors import MilvusIndex


def main():
    settings = Settings.from_env()
    db, raw = Database(settings), None
    try:
        state = json.loads((settings.storage.parent / 'phase3-technical-seed.json').read_text(encoding='utf-8'))
        with db.session() as session:
            user = session.get(User, state['owner_id'])
            raw = issue_token(session, user, seconds=120, kind='access', scopes=['knowledge:read'], kb_id=state['kb_id'])
            docs = list(session.scalars(select(Document).where(Document.kb_id == state['kb_id'], Document.deleted.is_(False))))
            old = list(session.scalars(select(Document).where(Document.kb_id != state['kb_id'], Document.deleted.is_(False))))
            dataset = session.get(EvaluationDataset, state['dataset_id'])
            result = {'schema': session.get(SchemaVersion, 1).version, 'profile': settings.index_profile,
                'technical_documents': len(docs), 'private_documents': sum(d.visibility == 'private' for d in docs),
                'ready_documents': sum(bool(d.active_version) for d in docs), 'cases': len(dataset.payload['cases']),
                'approved': sum(c['review_status'] == 'approved' for c in dataset.payload['cases']),
                'split_counts': dict(Counter(split_for(c['group']) for c in dataset.payload['cases'])),
                'preexisting_document_count': len(old)}
        with httpx.Client(base_url='http://127.0.0.1:8000', timeout=20, trust_env=False,
                           headers={'Authorization': 'Bearer ' + raw}) as client:
            result['health'] = client.get('/health/ready').json()
            base = f'/knowledge-bases/{state["kb_id"]}/evaluation-datasets'
            item = client.get(base + '/' + state['dataset_id'])
            item.raise_for_status()
            result['draft_compare_rejected'] = client.post(base + '/' + state['dataset_id'] + '/compare', json={}).status_code == 422
            result['read_token_write_denied'] = client.post(base, json={'name': 'must-not-create',
                'cases': [{k: v for k, v in c.items() if k != 'split'} for c in item.json()['cases']]}).status_code == 403
        index, client = MilvusIndex(settings), None
        try:
            client = index.client_factory()
            result['preexisting_document_chunks'] = [len(list(index._rows(client,
                'doc_id == ' + json.dumps(doc.id), ['chunk_index']))) for doc in old]
        finally:
            if client:
                client.close()
        from rag_service.database import SCHEMA_VERSION
        assert result['schema'] == SCHEMA_VERSION and result['health']['ok'] and result['health']['index_ready']
        assert result['technical_documents'] == result['ready_documents'] == result['private_documents'] == 7
        assert result['cases'] == 60 and result['approved'] == 0
        assert all(result['split_counts'].get(s, 0) > 0 for s in ('calibration', 'holdout'))
        assert result['draft_compare_rejected'] and result['read_token_write_denied']
        result['passed'] = True
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        if raw:
            with db.session() as session:
                session.execute(delete(LoginSession).where(LoginSession.token_hash == hashlib.sha256(raw.encode()).hexdigest()))
        db.close()


if __name__ == '__main__':
    main()
