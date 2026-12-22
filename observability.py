"""Request-local, content-free traces. Context propagates through asyncio.to_thread."""
from __future__ import annotations

import math
import time
from itertools import product
from threading import Lock
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

_current = ContextVar('rag_trace', default=None)


# Fixed names and label values keep request data out of the exposition.
_METRIC_SPECS = {
    'rag_retrieval_total': ('counter', 'Retrieval attempts.', {
        'mode': ('dense', 'bm25', 'hybrid'), 'rerank_triggered': ('false', 'true')}),
    'rag_retrieval_duration_ms': ('summary', 'Retrieval duration in milliseconds.', {}),
    'rag_score_cutoff_filtered_total': ('counter', 'Candidates removed by the score cutoff.', {}),
    'rag_llm_tokens_total': ('counter', 'Provider-reported tokens.', {'kind': ('input', 'output', 'cache_hit')}),
    'rag_cache_events_total': ('counter', 'Search cache lookups.', {'result': ('hit', 'miss')}),
    'rag_chat_runs_total': ('counter', 'Chat runs reaching a terminal state.', {
        'state': ('succeeded', 'failed', 'cancelled', 'interrupted')}),
    'rag_budget_rejections_total': ('counter', 'Requests rejected by the daily token budget.', {}),
    'rag_chat_queue_depth': ('gauge', 'Current chat queue depth by state.', {'state': ('queued', 'running')}),
    'rag_search_cache_events': ('gauge', 'Current service search cache lookup totals.', {'result': ('hit', 'miss')}),
}


def _escape_label(value):
    return value.replace('\\', '\\\\').replace('\n', '\\n').replace('"', '\\"')


class MetricsRegistry:
    """Thread-safe registry for the service's bounded metric families."""

    def __init__(self):
        self._lock = Lock()
        self._samples = {}

    @staticmethod
    def _key(name, kind, labels):
        spec = _METRIC_SPECS.get(name)
        labels = labels or {}
        if (spec is None or spec[0] != kind or labels.keys() != spec[2].keys()
                or any(value not in spec[2][label] for label, value in labels.items())):
            raise ValueError('Invalid metric name, type or labels')
        return name, tuple(sorted(labels.items()))

    @staticmethod
    def _validate_value(value):
        if type(value) is not int and (type(value) is not float or not math.isfinite(value)):
            raise ValueError('Metric values must be finite numbers')

    def inc(self, name, amount=1, labels=None):
        self._validate_value(amount)
        if amount < 0:
            raise ValueError('Counter increments must be nonnegative')
        key = self._key(name, 'counter', labels)
        with self._lock:
            self._samples[key] = self._samples.get(key, 0) + amount

    def observe(self, name, value, labels=None):
        self._validate_value(value)
        key = self._key(name, 'summary', labels)
        with self._lock:
            count, total = self._samples.get(key, (0, 0))
            self._samples[key] = count + 1, total + value

    def set_gauge(self, name, value, labels=None):
        self._validate_value(value)
        key = self._key(name, 'gauge', labels)
        with self._lock:
            self._samples[key] = value

    def reset(self):
        with self._lock:
            self._samples.clear()

    def render_prometheus(self, extra_gauges=None):
        """Render 0.0.4 with optional (name, value, labels) gauges for this scrape."""
        with self._lock:
            samples = self._samples.copy()
        for name, value, labels in extra_gauges or ():
            self._validate_value(value)
            samples[self._key(name, 'gauge', labels)] = value
        lines = []
        for name, (kind, help_text, allowed_labels) in _METRIC_SPECS.items():
            lines.extend((f'# HELP {name} {help_text}', f'# TYPE {name} {kind}'))
            keys = sorted(allowed_labels)
            for values in product(*(allowed_labels[key] for key in keys)):
                labels = tuple(zip(keys, values))
                suffix = ('{' + ','.join(f'{key}="{_escape_label(value)}"' for key, value in labels) + '}'
                          if labels else '')
                if kind == 'summary':
                    count, total = samples.get((name, labels), (0, 0))
                    lines.extend((f'{name}_count{suffix} {count}', f'{name}_sum{suffix} {total}'))
                else:
                    value = samples.get((name, labels), 0)
                    lines.append(f'{name}{suffix} {value}')
        return '\n'.join(lines) + '\n'


METRICS = MetricsRegistry()


def active_trace():
    return _current.get()


@dataclass
class Trace:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started: float = field(default_factory=time.perf_counter)
    stages: list = field(default_factory=list)
    usage: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock, init=False, repr=False, compare=False)

    def export(self):
        with self._lock:
            stages, usage = list(self.stages), list(self.usage)
        return {'trace_id': self.trace_id,
                'total_ms': round((time.perf_counter() - self.started) * 1000, 2),
                **self.metadata, 'cost': estimate_cost(usage),
                'usage_status': ('reported' if usage and all(row.get('reported', True) for row in usage) else 'unknown'),
                'stages': stages, 'model_calls': usage,
                'token_totals': {key: sum(row.get(key, 0) for row in usage)
                                 for key in ('input_tokens', 'output_tokens', 'cache_hit_tokens')}}


@contextmanager
def trace_request():
    trace = Trace()
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)


@contextmanager
def span(name):
    started = time.perf_counter()
    counters = {}
    status = 'ok'
    try:
        yield counters
    except BaseException:
        status = 'error'
        raise
    finally:
        trace = _current.get()
        if trace:
            # Explicit numeric fields only: never serialize arbitrary kwargs/errors.
            row = {'name': name, 'status': status,
                   'duration_ms': round((time.perf_counter() - started) * 1000, 2),
                   **{key: counters[key] for key in ('hits', 'attempt', 'selected', 'documents',
                                                      'filter_bytes', 'cache_hit', 'triggered', 'filtered_out')
                      if type(counters.get(key)) is int}}
            with trace._lock:
                trace.stages.append(row)


def record_usage(stage, usage, model=None):
    trace = _current.get()
    reported = bool(usage)
    try:
        if hasattr(usage, 'model_dump'):
            usage = usage.model_dump()
        usage = dict(usage or {})
        details = usage.get('input_token_details') or usage.get('prompt_tokens_details') or {}
        row = {'stage': stage, 'reported': reported, 'model': model,
               'input_tokens': int(usage.get('input_tokens', usage.get('prompt_tokens', 0)) or 0),
               'output_tokens': int(usage.get('output_tokens', usage.get('completion_tokens', 0)) or 0),
               'cache_hit_tokens': int(usage.get('prompt_cache_hit_tokens', details.get('cache_read', details.get('cached_tokens', 0))) or 0)}
    except (AttributeError, OverflowError, TypeError, ValueError):
        if trace is not None:
            raise
        return
    if reported:
        for kind in ('input', 'output', 'cache_hit'):
            METRICS.inc('rag_llm_tokens_total', max(0, row[f'{kind}_tokens']), {'kind': kind})
    if trace is not None:
        with trace._lock:
            trace.usage.append(row)


def langchain_callbacks():
    from langchain_core.callbacks import BaseCallbackHandler

    class UsageCallback(BaseCallbackHandler):
        def on_llm_end(self, response, **kwargs):
            usage = (response.llm_output or {}).get('token_usage')
            if not usage:
                for generation in response.generations:
                    for item in generation:
                        usage = getattr(getattr(item, 'message', None), 'usage_metadata', None)
                        if usage:
                            break
            model = (response.llm_output or {}).get('model_name') or (response.llm_output or {}).get('model')
            if not model:
                for generation in response.generations:
                    for item in generation:
                        metadata = getattr(getattr(item, 'message', None), 'response_metadata', {}) or {}
                        model = metadata.get('model_name') or metadata.get('model') or model
            record_usage('langchain', usage, model)

    return [UsageCallback()]


def estimate_cost(calls):
    """User-configured rates only; unknown usage/prices are never priced as zero."""
    import json
    import math
    import os
    try:
        rates = json.loads(os.getenv('LLM_PRICES_JSON', '{}'))
        total, currencies, dates, priced = 0., set(), set(), 0
        for call in calls:
            rate = rates.get(call.get('model'))
            if not rate or not call.get('reported', True):
                continue
            input_rate, output_rate = float(rate['input_per_million']), float(rate['output_per_million'])
            cache_rate = float(rate.get('cached_input_per_million', input_rate))
            if not all(math.isfinite(x) and x >= 0 for x in (input_rate, output_rate, cache_rate)):
                continue
            cached = min(call['cache_hit_tokens'], call['input_tokens'])
            total += ((call['input_tokens'] - cached) * input_rate + cached * cache_rate + call['output_tokens'] * output_rate) / 1e6
            currencies.add(rate['currency'])
            dates.add(rate['as_of'])
            priced += 1
        complete = bool(calls) and priced == len(calls) and len(currencies) == 1
        return {'status': 'estimated' if complete else 'unknown',
                'amount': round(total, 8) if complete else None,
                'currency': next(iter(currencies)) if len(currencies) == 1 else None,
                'price_dates': sorted(dates), 'priced_calls': priced, 'total_calls': len(calls)}
    except (ValueError, TypeError, KeyError, AttributeError):
        return {'status': 'unknown', 'amount': None}
