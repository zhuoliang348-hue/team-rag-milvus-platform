"""Real deployed checks with a uniquely owned KB and public synthetic material."""
import hashlib
import argparse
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
from rag_service.config import Settings
from rag_service.database import Database, SCHEMA_VERSION
from rag_service.models import (ChatRun, ChatThread, ChatTurn, Document, DocumentGrant, DocumentVersion,
    EvaluationDataset, Export, Job, JobProgress, KBMember, KnowledgeBase, LoginSession, SchemaVersion,
    SourceConnector, User)
from rag_service.security import issue_token
from rag_service.vectors import MilvusIndex


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-model', action='store_true', help='Verify storage/UI APIs without requiring the chat provider')
    skip_model = parser.parse_args().skip_model
    settings, name = Settings.from_env(), 'temporary-knowledge-ops-' + uuid.uuid4().hex
    db, kb_id, tokens = Database(settings), None, []
    seed = json.loads((settings.storage.parent / 'phase3-technical-seed.json').read_text(encoding='utf-8'))
    checks = {}
    try:
        with db.session() as session:
            assert session.get(SchemaVersion, 1).version == SCHEMA_VERSION == 3
            raw = issue_token(session, session.get(User, seed['owner_id']), seconds=1200)
            tokens.append(raw)
        with httpx.Client(base_url='http://127.0.0.1:8000', timeout=125, trust_env=False,
                          headers={'Authorization': 'Bearer ' + raw}) as client:
            def request(method, path, **kwargs):
                response = client.request(method, path, **kwargs)
                response.raise_for_status()
                return response.json()

            def wait(get, success=('succeeded',), timeout=115):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    row = get()
                    if row['state'] in success:
                        return row
                    if row['state'] in ('failed', 'cancelled', 'interrupted'):
                        raise AssertionError('temporary verification task failed: ' + row.get('error', row.get('message', row['state'])))
                    time.sleep(.75)
                raise TimeoutError('temporary task did not finish')

            def upload(filename, content):
                row = request('POST', f'/knowledge-bases/{kb_id}/documents', files={'file': (filename, content)})
                wait(lambda: request('GET', '/jobs/' + row['job']['id']))
                return row['document']['id']

            def ask(question, **options):
                thread = request('POST', '/threads', json={'kb_id': kb_id})['id']
                admission = request('POST', f'/threads/{thread}/runs', headers={'Idempotency-Key': uuid.uuid4().hex},
                    json={'question': question, 'mode': 'bm25', **options})
                return thread, wait(lambda: request('GET', '/chat-runs/' + admission['id']))['result']

            assert request('GET', '/health/ready')['index_ready']
            assert settings.index_profile == 'structured_v2'
            kb_id = request('POST', '/knowledge-bases', json={'org_id': seed['org_id'], 'name': name})['id']
            base = f'/knowledge-bases/{kb_id}'
            doc = upload('star-manual.md', '# 晨星系统验收示例\n\n晨星系统每周三正式发版。\n工单复核需要两名审核员。'.encode())
            preview = request('GET', f'/documents/{doc}/preview')
            assert preview['profile'] == 'structured_v2' and preview['chunks']
            assert any('晨星' in row['text'] for row in preview['chunks'])
            checks['structured_preview'] = True
            debug = request('POST', base + '/retrieval-debug', json={'question': '晨星系统发版日', 'top_k': 4})
            assert set(debug['stages']) == {'bm25', 'dense', 'hybrid'}
            assert all(stage['hits'] for stage in debug['stages'].values())
            checks['real_bm25_dense_hybrid_debug'] = True
            if skip_model:
                thread, result = ask('NO_MATCH_PUBLIC_QA_CHECK_7B28C6', quality_mode='off')
                assert result['sources'] == []
                checks['worker_no_hit_answer'] = True
            else:
                thread, result = ask('根据资料，晨星系统每周几正式发版？', quality_mode='guarded')
                assert result['quality']['status'] == 'answered', result['quality']
                assert '三' in result['answer'] and result['quality']['citation_checked']
                checks['worker_real_llm_review'] = True
            turns = request('GET', f'/threads/{thread}/turns')
            feedback = request('POST', f'/turns/{turns[0]["id"]}/feedback',
                json={'rating': 'problem', 'reason': 'incomplete', 'comment': '公开验收反馈，不代表真实业务错误'})
            draft = request('POST', base + f'/feedback/{feedback["id"]}/evaluation-draft')
            dataset = request('GET', base + '/evaluation-datasets/' + draft['id'])
            assert all(case['review_status'] == 'draft' and not case['reference_answer'] for case in dataset['cases'])
            checks['feedback_to_unapproved_draft'] = True
            request('PUT', base + '/chat-settings', json={'preset': 'strict', 'quality_mode': 'guarded'})
            assert request('GET', base + '/chat-settings')['preset'] == 'strict'
            checks['persistent_settings'] = True
            request('PUT', f'/documents/{doc}/metadata', json={'category': 'manual', 'product_version': 'v2'})
            excluded = request('POST', '/search', json={'kb_id': kb_id, 'question': '晨星', 'mode': 'bm25',
                'filters': {'product_version': 'v1'}})
            assert excluded['hits'] == []
            included = request('POST', '/search', json={'kb_id': kb_id, 'question': '晨星', 'mode': 'bm25',
                'filters': {'product_version': 'v2'}})
            assert included['hits']
            checks['metadata_filtering'] = True
            assert request('GET', f'/threads/{thread}/turns') == []
            checks['metadata_invalidates_old_history'] = True
            scan = ROOT / 'evals/phase2/corpus/scanned.pdf'
            if not scan.is_file():
                import subprocess
                subprocess.run([sys.executable, 'evals/build_phase2_fixtures.py'], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
            scan_doc = upload('public-scanned-manual.pdf', scan.read_bytes())
            scan_preview = request('GET', f'/documents/{scan_doc}/preview')
            assert any('BATTERY' in row['text'].upper() for row in scan_preview['chunks'])
            checks['actual_scanned_pdf_ocr_ingestion'] = True
            conflict = upload('conflicting-note.md', '# 晨星系统验收示例\n\n晨星系统每周五正式发版。'.encode())
            if not skip_model:
                _, result = ask('根据全部资料，晨星系统固定在每周几正式发版？', quality_mode='guarded')
                assert result['quality']['status'] == 'refused', result['quality']
                assert len(result['quality'].get('conflicts', [])) >= 2, result['quality']
                checks['real_conflict_quotes'] = True
            request('PUT', base + '/policy', json={'require_evidence': True, 'allow_general': False})
            if not skip_model:
                _, result = ask('根据全部资料，晨星系统固定在每周几正式发版？', quality_mode='off', allow_general_fallback=True)
                assert result['quality']['mode'] == 'guarded' and result['quality']['status'] == 'refused'
                assert result['answer_origin'] != 'model_general'
                checks['admin_policy_enforced'] = True
            with db.session() as session:
                readonly = issue_token(session, session.get(User, seed['owner_id']), seconds=120,
                    kind='api', scopes=['knowledge:read'], kb_id=kb_id)
                tokens.append(readonly)
            denied = client.post(base + '/connectors', headers={'Authorization': 'Bearer ' + readonly},
                                 json={'name': 'denied', 'directory': '/app/imports'})
            assert denied.status_code == 403
            checks['readonly_token_cannot_manage_sources'] = True
            connector = request('POST', base + '/connectors', json={'name': 'public-source-check',
                'directory': '/app/imports/.sync-verification-20261126', 'interval_seconds': 86400})
            sync_response = client.post('/connectors/' + connector['id'] + '/sync')
            assert sync_response.status_code in (200, 409)
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                status = request('GET', base + '/connectors')[0]['status']
                if status.get('completed_at'):
                    assert status.get('ok'), status
                    break
                time.sleep(1)
            assert status.get('created') == 1, status
            with db.session() as session:
                entries = session.get(SourceConnector, connector['id']).entries
                synced_id = next(iter(entries.values()))['document_id']
                job_id = session.scalar(select(Job.id).where(Job.document_id == synced_id).order_by(Job.created_at.desc()).limit(1))
            wait(lambda: request('GET', '/jobs/' + job_id))
            request('DELETE', '/connectors/' + connector['id'])
            checks['actual_directory_sync'] = True
            request('PUT', f'/documents/{conflict}/metadata', json={'status': 'retired'})
            if not skip_model:
                _, result = ask('根据资料，晨星系统每周几正式发版？', preset='comparison')
                assert result['quality']['status'] == 'answered', result['quality']
                assert result.get('retrieval_plan')
                checks['retired_document_excluded_and_comparison_plan'] = True
            else:
                hits = request('POST', '/search', json={'kb_id': kb_id, 'question': '晨星系统发版', 'mode': 'bm25'})['hits']
                assert hits and all(hit['doc_id'] != conflict for hit in hits)
                checks['retired_document_excluded'] = True
            operations = request('GET', base + '/operations')
            assert operations['execution'] == 'worker' and operations['completed_turns'] >= (1 if skip_model else 3)
            if not skip_model:
                assert operations['reported_tokens'] > 0
            checks['operations_real_usage'] = True
            print(json.dumps({'passed': True, 'scope': 'temporary KB and public synthetic documents only',
                'checks': checks, 'schema': SCHEMA_VERSION, 'profile': settings.index_profile,
                'collection': settings.collection, 'chat_model_checks_skipped': skip_model}, ensure_ascii=False, indent=2))
    finally:
        with db.session() as session:
            for raw in tokens:
                session.execute(delete(LoginSession).where(LoginSession.token_hash == hashlib.sha256(raw.encode()).hexdigest()))
            kb = session.get(KnowledgeBase, kb_id) if kb_id else None
            if kb:
                assert kb.name == name and kb.owner_id == seed['owner_id']
                sources = list(session.scalars(select(SourceConnector).where(SourceConnector.kb_id == kb_id)))
                assert all(not source.lease_until for source in sources)
                for source in sources:
                    source.enabled = False
                docs = list(session.scalars(select(Document).where(Document.kb_id == kb_id)))
                ids = [doc.id for doc in docs]
                threads = list(session.scalars(select(ChatThread.id).where(ChatThread.kb_id == kb_id)))
                assert not session.scalar(select(ChatRun.id).where(ChatRun.thread_id.in_(threads), ChatRun.state.in_(['queued', 'running'])))
                jobs = list(session.scalars(select(Job).where(Job.document_id.in_(ids))))
                assert all(job.state not in ('pending', 'running') for job in jobs)
                index = MilvusIndex(settings)
                for doc in docs:
                    index.delete_document({'id': doc.id, 'kb_id': kb_id, 'org_id': kb.org_id})
                session.execute(delete(Export).where(Export.kb_id == kb_id))
                session.execute(delete(EvaluationDataset).where(EvaluationDataset.kb_id == kb_id))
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
