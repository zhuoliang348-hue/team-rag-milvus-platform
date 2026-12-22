"""Trusted local setup: private project docs and unreviewed candidate questions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sqlalchemy import select
from rag_service.business_eval import technical_draft, datasets, save, DatasetInput, technical_group
from rag_service.config import Settings
from rag_service.database import Database
from rag_service.models import User, Document, DocumentVersion, Job
from rag_service.security import Actor
from rag_service.service import Service
from rag_service.vectors import MilvusIndex

FILES = ['README.md', 'docs/MULTIUSER.md', 'docs/PHASE1_QUALITY.md', 'docs/PHASE2.md',
         'docs/WEB_UI.md', 'docs/IMPLEMENTATION.md', 'docs/PHASE3.md']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--admin', help='Existing active system administrator; defaults to first one')
    args = parser.parse_args()
    if not args.apply:
        print(json.dumps({'preview': True, 'files': FILES, 'visibility': 'private', 'all_cases': 'draft'}, ensure_ascii=False))
        return
    db = Database(Settings.from_env())
    service = Service(db, MilvusIndex(db.settings))
    manifest = db.settings.storage.parent / 'phase3-technical-seed.json'
    try:
        with db.session() as session:
            stmt = select(User).where(User.active.is_(True), User.superuser.is_(True))
            if args.admin:
                stmt = stmt.where(User.username == args.admin)
            user = session.scalar(stmt.order_by(User.created_at).limit(1))
            if not user:
                raise RuntimeError('An existing active system administrator is required')
            actor = Actor(user.id)
        if manifest.exists():
            state = json.loads(manifest.read_text(encoding='utf-8'))
            if state['owner_id'] != actor.user_id:
                raise RuntimeError('Seed owner mismatch; specify the original administrator')
        else:
            org = service.create_organization(actor, '项目技术文档评测')
            kb = service.create_kb(actor, org['id'], '项目技术文档评测')
            state = {'owner_id': actor.user_id, 'kb_id': kb['id'], 'org_id': org['id'], 'files': {}}
            manifest.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        jobs = []
        for relative in FILES:
            path = ROOT / relative
            content, name = path.read_bytes(), path.name
            digest = hashlib.sha256(content).hexdigest()
            with db.session() as session:
                doc = session.scalar(select(Document).where(Document.kb_id == state['kb_id'],
                    Document.name == name, Document.deleted.is_(False)))
                if doc:
                    version = session.get(DocumentVersion, doc.active_version) if doc.active_version else None
                    pending = session.scalar(select(Job).where(Job.document_id == doc.id,
                        Job.state.in_(['pending', 'running'])).order_by(Job.created_at.desc()).limit(1))
                    if pending:
                        jobs.append(pending.id)
                        continue
                    if version and version.digest == digest:
                        continue
                    # Preserve changes made after the seed; no automatic overwrites.
                    raise RuntimeError('Seed document changed or failed; inspect its document task before retrying: ' + name)
            result = service.upload(actor, state['kb_id'], name, content, visibility='private')
            state['files'][name] = {'id': result['document']['id'], 'sha256': digest}
            jobs.append(result['job']['id'])
            manifest.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        for _ in range(600):
            with db.session() as session:
                rows = list(session.scalars(select(Job).where(Job.id.in_(jobs))))
                if any(row.state == 'failed' for row in rows):
                    raise RuntimeError('A technical document failed ingestion; inspect its task')
                if all(row.state == 'succeeded' for row in rows):
                    break
            time.sleep(.5)
        else:
            raise RuntimeError('Technical documents are still pending; rerun after the worker completes')
        if not state.get('dataset_id'):
            result = technical_draft(service, actor, state['kb_id'])
            state['dataset_id'] = result['id']
        dataset = datasets(service, actor, state['kb_id'], state['dataset_id'])
        # Upgrade the initial, still-unreviewed seed to stable source-family groups.
        # Never regroup questions after a human has started approving the dataset.
        if not any(c['review_status'] == 'approved' for c in dataset['cases']):
            metadata = service.snapshot(actor, state['kb_id'])['metadata']
            changed, edited = False, []
            for case in dataset['cases']:
                case = {k: v for k, v in case.items() if k != 'split'}
                if case['evidence']:
                    doc_id = case['evidence'][0]['document_id']
                    if case['group'] == doc_id:
                        case['group'], changed = technical_group(metadata[doc_id]['name']), True
                edited.append(case)
            if changed:
                save(service, actor, state['kb_id'], DatasetInput(name=dataset['name'], cases=edited,
                    expected_revision=dataset['revision']), state['dataset_id'])
                dataset = datasets(service, actor, state['kb_id'], state['dataset_id'])
        state.update(case_count=len(dataset['cases']), approved_count=sum(c['review_status'] == 'approved' for c in dataset['cases']))
        manifest.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'knowledge_base': '项目技术文档评测', 'documents': len(FILES),
                          'cases': state['case_count'], 'approved': state['approved_count'],
                          'requires_human_review': True}, ensure_ascii=False))
    finally:
        db.close()


if __name__ == '__main__':
    main()
