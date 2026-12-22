"""Human-reviewed, version-bound technical-document evaluation workbench."""
from __future__ import annotations

import hashlib
import json
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select

from .models import DocumentVersion, EvaluationDataset, Export, new_id
from .security import ServiceError, active_user, audit, kb_role, document_access, require_role
from .workspace_ops import RetrievalOptions


class Evidence(BaseModel):
    model_config = ConfigDict(extra='forbid')
    document_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    version_id: str = Field(pattern=r'^[a-f0-9]{32}$')
    page: int = Field(default=0, ge=0, le=200)
    quote: str = Field(min_length=2, max_length=1400)


class Case(BaseModel):
    model_config = ConfigDict(extra='forbid')
    id: str = Field(min_length=1, max_length=80)
    question: str = Field(min_length=1, max_length=2000)
    group: str = Field(min_length=1, max_length=120)
    review_status: Literal['draft', 'approved'] = 'draft'
    answerable: bool = True
    reference_answer: str = Field(default='', max_length=3000)
    evidence: list[Evidence] = Field(default=[], max_length=10)
    tags: list[str] = Field(default=[], max_length=10)
    history: list[dict[str, str]] = Field(default=[], max_length=6)

    @model_validator(mode='after')
    def review(self):
        if any(set(item) - {'role', 'content'} or item.get('role') not in ('user', 'assistant')
               or len(item.get('content', '')) > 1000 for item in self.history):
            raise ValueError('history 需要 role 和 content，最多1000字')
        if self.review_status == 'approved':
            if not self.reference_answer.strip() or (self.answerable and not self.evidence):
                raise ValueError('审核通过的有答案题需要参考答案和版本化证据')
            if not self.answerable and self.evidence:
                raise ValueError('无答案题不能标注为当前账号可访问的正例证据')
        return self


class DatasetInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(min_length=1, max_length=120)
    cases: list[Case] = Field(min_length=1, max_length=100)
    expected_revision: int | None = Field(default=None, ge=1)


class Strategy(RetrievalOptions):
    mode: Literal['bm25', 'dense', 'hybrid'] = 'bm25'
    top_k: int = Field(default=4, ge=1, le=10)
    rerank: bool = False
    quality: Literal['off', 'guarded'] = 'off'
    allow_general_fallback: bool = False


class CompareInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    split: Literal['calibration', 'holdout'] = 'calibration'
    strategies: list[Strategy] = Field(default_factory=lambda: [Strategy(), Strategy(mode='hybrid'),
                                        Strategy(mode='hybrid', rerank=True)], min_length=1, max_length=3)
    answers: bool = False
    review_answers: bool = False
    min_cases: int = Field(default=20, ge=1, le=20)
    min_evidence_recall: float = Field(default=.9, ge=0, le=1)
    max_false_refusal: float = Field(default=.05, ge=0, le=1)
    min_correct_refusal: float = Field(default=.9, ge=0, le=1)
    offset: int = Field(default=0, ge=0, le=100)
    recall_k: int | None = Field(default=None, ge=1, le=200)
    rerank_k: int | None = Field(default=None, ge=1, le=200)
    rewrite_mode: Literal['auto', 'rules', 'off'] | None = None

    @model_validator(mode='after')
    def budgets(self):
        top = max(s.top_k for s in self.strategies)
        if ((self.recall_k is not None and self.recall_k < top) or
            (self.rerank_k is not None and self.rerank_k < top) or
            (self.recall_k is not None and self.rerank_k is not None and self.rerank_k > self.recall_k)):
            raise ValueError('需要 top_k <= rerank_k <= recall_k')
        return self


def split_for(group):
    # A document family must have one group across all paraphrases and versions.
    return 'holdout' if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5 == 0 else 'calibration'


def technical_group(name):
    # Stable across uploads, versions and installations of the same named manual.
    return 'technical:' + (name if len(name) <= 110 else name[:90] + hashlib.sha256(name.encode()).hexdigest()[:16])


def _authorize(service, actor, kb_id):
    actor.require('knowledge:read')
    with service.db.session() as session:
        _, role = kb_role(session, actor, kb_id)
        require_role(role, 'editor')


def _row(session, actor, kb_id, dataset_id):
    row = session.get(EvaluationDataset, dataset_id)
    if not row or row.user_id != actor.user_id or row.kb_id != kb_id:
        raise ServiceError(404, '标注集不存在或无访问权限')
    return row


def validate_evidence(service, actor, kb_id, cases, *, verify_quotes=False):
    names, parsed = {}, {}
    with service.db.session() as session:
        for case in cases:
            for item in case['evidence']:
                doc = document_access(session, actor, item['document_id'])
                if doc.kb_id != kb_id or doc.active_version != item['version_id']:
                    raise ServiceError(409, '证据文档版本已变化，请重新标注')
                names[doc.id] = doc.name
                if verify_quotes and case['review_status'] == 'approved':
                    if doc.id not in parsed:
                        from .ingestion import cached_chunks
                        version = session.get(DocumentVersion, doc.active_version)
                        metadata = {key: getattr(doc, key) for key in ('id', 'org_id', 'kb_id', 'name')}
                        _, chunks, _, _ = cached_chunks(metadata, {'id': version.id, 'digest': version.digest},
                            service.files.path(version.file_key), getattr(service.index, 'pipeline', None))
                        parsed[doc.id] = chunks
                    if not any(item['quote'] in (c.get('parent_text') or c['text']) and c.get('page', 0) == item['page']
                               for c in parsed[doc.id]):
                        raise ServiceError(422, '引用原文或页码与该版本不符，请核对证据')
    return names


def save(service, actor, kb_id, body, dataset_id=None):
    _authorize(service, actor, kb_id)
    actor.require('documents:write')
    cases = [case.model_dump() for case in body.cases]
    if len({case['id'] for case in cases}) != len(cases):
        raise ServiceError(422, '题目ID不能重复')
    # Same evidence document cannot leak between calibration and holdout groups.
    document_groups = {}
    for case in cases:
        for evidence in case['evidence']:
            previous = document_groups.setdefault(evidence['document_id'], case['group'])
            if previous != case['group']:
                raise ServiceError(422, '同一文档的题目必须使用同一个group，防止评测泄漏')
    validate_evidence(service, actor, kb_id, cases, verify_quotes=True)
    with service.db.session() as session:
        active_user(session, actor)
        if dataset_id:
            row = _row(session, actor, kb_id, dataset_id)
            if row.revision != body.expected_revision:
                raise ServiceError(409, '标注已被更新，请刷新后重试')
            row.payload, row.name, row.updated_at = {'cases': cases}, body.name, time.time()
        else:
            row = EvaluationDataset(id=new_id(), user_id=actor.user_id, kb_id=kb_id,
                                    name=body.name, payload={'cases': cases})
            session.add(row)
        session.flush()
        audit(session, actor, 'evaluation.save', row.id, cases=len(cases),
              approved_cases=[case['id'] for case in cases if case['review_status'] == 'approved'],
              revision=row.revision)
        return {'id': row.id, 'revision': row.revision}


def datasets(service, actor, kb_id, dataset_id=None):
    _authorize(service, actor, kb_id)
    with service.db.session() as session:
        rows = ([_row(session, actor, kb_id, dataset_id)] if dataset_id else list(session.scalars(
            select(EvaluationDataset).where(EvaluationDataset.user_id == actor.user_id,
                EvaluationDataset.kb_id == kb_id).order_by(EvaluationDataset.updated_at.desc()).limit(100))))
        output = []
        for row in rows:
            if not dataset_id:
                try:
                    validate_evidence(service, actor, kb_id, row.payload['cases'])
                    stale = False
                except ServiceError:
                    stale = True
                output.append({'id': row.id, 'name': row.name, 'revision': row.revision,
                               'case_count': len(row.payload['cases']), 'stale': stale})
                continue
            validate_evidence(service, actor, kb_id, row.payload['cases'])
            output.append({'id': row.id, 'name': row.name, 'revision': row.revision,
                'cases': [{**case, 'split': split_for(case['group'])} for case in row.payload['cases']]})
        return output[0] if dataset_id else output


def compare(service, chat, actor, kb_id, dataset_id, body):
    import asyncio
    import os
    from evaluation import run_evaluation
    from quality import QualityConfig, LLMJudge
    _authorize(service, actor, kb_id)
    if body.answers:
        actor.require('knowledge:ask')
    if body.review_answers and not body.answers:
        raise ServiceError(422, '参考答案评审需要开启回答生成')
    if any(s.allow_general_fallback for s in body.strategies) and not body.answers:
        raise ServiceError(422, '通用知识补充评测需要开启回答生成')
    dataset = datasets(service, actor, kb_id, dataset_id)
    names = validate_evidence(service, actor, kb_id, dataset['cases'], verify_quotes=True)
    eligible = [c for c in dataset['cases'] if c['review_status'] == 'approved' and c['split'] == body.split]
    chosen = eligible[body.offset:body.offset + 20]
    if not chosen:
        raise ServiceError(422, '当前分组没有人工审核通过的题目，草稿不计分')
    cases = [{**case, 'relevant_sources': list(dict.fromkeys(names[e['document_id']] for e in case['evidence'])),
              'relevant_texts': [e['quote'] for e in case['evidence']]} for case in chosen]
    snapshot = service.snapshot(actor, kb_id)
    reports = []
    budgets = {key: getattr(body, key) for key in ('recall_k', 'rerank_k') if getattr(body, key) is not None}
    def online_pipeline(question, **kwargs):
        from async_pipeline import pipeline
        from observability import trace_request
        async def discard(*_):
            pass
        with trace_request() as trace:
            result = asyncio.run(pipeline(question, emit=discard, model_factory=chat.stream_model_factory,
                **{k: kwargs[k] for k in ('retriever', 'history', 'mode', 'k', 'rerank', 'config', 'judge')},
                rewrite_mode=kwargs.get('rewrite_mode'),
                allow_general_fallback=kwargs.get('allow_general_fallback', False)))
            result['trace'] = trace.export()
            return result
    for strategy in body.strategies:
        search_options = {**budgets, **strategy.search_options()}
        result = run_evaluation(cases, retriever=lambda question, **kwargs: service.search(
            actor, kb_id, question, **{**kwargs, **search_options}),
            answerer=chat.answerer if body.answers else None, mode=strategy.mode, k=strategy.top_k,
            rerank=strategy.rerank, quality_config=QualityConfig(mode=strategy.quality), judge=chat.judge,
            review_judge=LLMJudge() if body.review_answers else None,
            rewrite_mode=body.rewrite_mode or os.getenv('QUERY_REWRITE_MODE', 'auto'),
            allow_general_fallback=strategy.allow_general_fallback, general_answerer=chat.general_answerer,
            pipeline_runner=online_pipeline if body.answers and (chat.native_answerer or chat.stream_model_factory) else None)
        for row in result['cases']:
            if row.get('error'):
                row['error'] = '本题执行失败，请检查服务配置'
        gates = {'sample_count': len(chosen) >= body.min_cases, 'no_errors': result['error_count'] == 0,
                 'evidence_recall': (result['metrics'].get('evidence_recall') or 0) >= body.min_evidence_recall}
        if body.answers:
            prefix = 'judged_' if body.review_answers else ''
            false_refusal = result['metrics'].get(prefix + 'false_refusal')
            correct_refusal = result['metrics'].get(prefix + 'correct_refusal')
            gates['false_refusal'] = false_refusal is not None and false_refusal <= body.max_false_refusal
            gates['correct_refusal'] = correct_refusal is not None and correct_refusal >= body.min_correct_refusal
        reports.append({'strategy': strategy.model_dump(exclude_none=True), **result,
                        'refusal_gate_metric': 'judged' if body.review_answers else 'rule',
                        'gates': gates, 'passed': all(gates.values()),
                        'thresholds': body.model_dump(exclude={'strategies', 'answers', 'review_answers'})})
    if service.snapshot(actor, kb_id)['fingerprint'] != snapshot['fingerprint']:
        raise ServiceError(409, '权限或文档已变化，本次评测作废')
    digest = hashlib.sha256(json.dumps(dataset, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    payload = {'dataset_id': dataset_id, 'dataset_revision': dataset['revision'], 'dataset_sha256': digest,
        'reviewer_id': actor.user_id, 'created_at': time.time(),
        'split': body.split, 'approved_count': len(chosen),
        'eligible_count': len(eligible), 'offset': body.offset,
        'draft_count': sum(c['review_status'] != 'approved' for c in dataset['cases']),
        'collection': service.settings.collection, 'fingerprint': snapshot['fingerprint'], 'reports': reports,
        'notes': ['按文档家族group固定隔离校准与留出题。请勿根据留出题成绩反复调参。',
                  '无答案与权限负例需人工确认；引用编号有效不等于事实正确；模型评审不能代替人工。']}
    with service.db.session() as session:
        active_user(session, actor)
        row = Export(id=new_id(), user_id=actor.user_id, kb_id=kb_id, fingerprint=snapshot['fingerprint'],
                     payload=payload, expires_at=time.time() + 30 * 86400)
        session.add(row)
        audit(session, actor, 'evaluation.compare', dataset_id, split=body.split, cases=len(chosen))
        payload = {**payload, 'export_id': row.id}
    return payload


def reports(service, actor, kb_id, dataset_id):
    _authorize(service, actor, kb_id)
    with service.db.session() as session:
        _row(session, actor, kb_id, dataset_id)
        rows = list(session.scalars(select(Export).where(Export.user_id == actor.user_id,
            Export.kb_id == kb_id, Export.expires_at > time.time()).order_by(Export.expires_at.desc()).limit(100)))
    fingerprint = service.snapshot(actor, kb_id)['fingerprint']
    return [{'id': row.id, 'dataset_revision': row.payload['dataset_revision'], 'split': row.payload['split'],
             'expires_at': row.expires_at, 'downloadable': row.fingerprint == fingerprint}
            for row in rows if row.payload.get('dataset_id') == dataset_id]


def technical_draft(service, actor, kb_id):
    """Local extraction only. Suggestions are always drafts, never auto-approved."""
    from .ingestion import cached_chunks
    _authorize(service, actor, kb_id)
    actor.require('documents:write')
    snapshot, cases = service.snapshot(actor, kb_id), []
    for doc_id, version_id, _ in snapshot['versions'][:10]:
        with service.db.session() as session:
            doc = document_access(session, actor, doc_id)
            version = session.get(DocumentVersion, version_id)
            metadata = {key: getattr(doc, key) for key in ('id', 'org_id', 'kb_id', 'name')}
            _, chunks, _, _ = cached_chunks(metadata, {'id': version.id, 'digest': version.digest},
                service.files.path(version.file_key), getattr(service.index, 'pipeline', None))
        for index, chunk in enumerate(chunks[:8]):
            quote = (chunk.get('parent_text') or chunk['text']).strip()[:500]
            section = chunk.get('section_path') or '技术说明'
            cases.append(Case(id=f'tech-{len(cases)+1}', group=technical_group(metadata['name']),
                question=f'《{metadata["name"]}》的“{section[:120]}”说明了哪些功能、步骤或限制？',
                reference_answer='待人工改写并核对：' + quote,
                evidence=[Evidence(document_id=doc_id, version_id=version_id, page=chunk.get('page', 0), quote=quote)],
                tags=['技术文档', '待人工确认']).model_dump())
        if chunks:
            previous = cases[-1]
            cases.append({**previous, 'id': f'tech-{len(cases)+1}', 'question': '那它具体有哪些限制或适用条件？',
                'history': [{'role': 'user', 'content': previous['question']},
                            {'role': 'assistant', 'content': previous['reference_answer'][:1000]}],
                'tags': ['技术文档', '多轮追问', '待人工确认']})
    if not cases:
        raise ServiceError(422, '请先上传并完成技术文档入库，再生成候选题')
    cases.append(Case(id='tech-no-answer', group='technical-no-answer', answerable=False,
        question='项目文档是否说明了2035年的服务采购价格？', reference_answer='待确认资料确实未提供后，标注为无答案。',
        tags=['无答案', '待人工确认']).model_dump())
    for index, question in enumerate(['项目是否给出了尚未发布版本的最终生产故障统计？',
                                      '这批资料是否包含指定私有客户的真实密码？']):
        cases.append(Case(id=f'tech-negative-{index}', group=f'technical-negative-{index}', answerable=False,
            question=question, reference_answer='待人工确认资料没有这些内容后，标注为资料不足。',
            tags=['无答案', '版本或敏感信息负例', '待人工确认']).model_dump())
    return save(service, actor, kb_id, DatasetInput(name='项目技术文档候选题（待审核）', cases=cases))
