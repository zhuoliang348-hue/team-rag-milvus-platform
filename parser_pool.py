"""One isolated, reusable Docling process per worker, with hard resource limits."""
from __future__ import annotations

import atexit
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path


class ParserPool:
    def __init__(self, command, *, max_jobs=20, max_rss_mb=2200):
        self.command, self.max_jobs, self.max_rss_mb = command, max_jobs, max_rss_mb
        self.process = None
        self.lock = threading.Lock()
        self.jobs = 0
        atexit.register(self.close)

    def close(self):
        process, self.process = self.process, None
        if process:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=10)
            for stream in (process.stdin, process.stdout):
                if stream:
                    stream.close()

    def _start(self):
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding='utf-8', bufsize=1,
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8',
                 **({'HF_HUB_OFFLINE': '1'} if os.getenv('RAG_PARSER_OFFLINE') == '1' else {}),
                 **({'MALLOC_ARENA_MAX': os.getenv('MALLOC_ARENA_MAX', '2')} if os.name != 'nt' else {})})
        process, self.events = self.process, queue.Queue(maxsize=512)
        events = self.events
        def read():
            try:
                for line in process.stdout:
                    events.put(json.loads(line))
            except (OSError, ValueError):
                pass
            finally:
                # Bounded protocol: at most a few hundred progress events/document.
                try:
                    events.put_nowait({'error': 'process_exit'})
                except queue.Full:
                    pass
        threading.Thread(target=read, daemon=True).start()
        self.jobs = 0

    def convert(self, path, ocr, *, timeout, progress=lambda **_: None, total_pages=0):
        import psutil
        from structured_ingestion import ParseError

        stall_timeout = total_timeout = timeout
        if total_pages > 40 and timeout >= 180:
            max_total = max(timeout, min(600, int(os.getenv('RAG_PARSER_MAX_TOTAL_TIMEOUT', '600'))))
            total_timeout = min(max_total, max(timeout, total_pages * 5))
        with self.lock:
            if not self.process or self.process.poll() is not None or self.jobs >= self.max_jobs:
                self.close()
                self._start()
            started = last_progress = time.monotonic()
            next_rss_check = started + .5
            pid = self.process.pid
            try:
                self.process.stdin.write(json.dumps({'path': str(Path(path).resolve()), 'ocr': ocr}) + '\n')
                self.process.stdin.flush()
                while True:
                    now = time.monotonic()
                    remaining = min(total_timeout - (now - started), stall_timeout - (now - last_progress))
                    if remaining <= 0:
                        break
                    if now >= next_rss_check:
                        # Sample RSS even if the child continuously sends progress.
                        try:
                            if psutil.Process(pid).memory_info().rss > self.max_rss_mb * 1024**2:
                                raise ParseError('memory_limit', '解析内存超过限制，请拆分文档后重试')
                        except psutil.NoSuchProcess:
                            pass  # The reader thread reports exit on the protocol queue.
                        next_rss_check = now + .5
                    try:
                        event = self.events.get(timeout=min(remaining, next_rss_check - now))
                    except queue.Empty:
                        continue
                    received = time.monotonic()
                    if received - now >= remaining:
                        break
                    if 'progress' in event:
                        last_progress = received
                        progress(**event['progress'])
                    elif 'result' in event:
                        self.jobs += 1
                        result = event['result']
                        result['report'].update(parser_pid=pid, process_job=self.jobs,
                            parse_ms=round((received - started) * 1000, 2))
                        return result
                    else:
                        raise ParseError('docling_failed', 'Docling解析失败，解析进程已重启')
                raise ParseError('timeout', '结构化解析超时，解析进程已重启，请拆分文件后重试')
            except BaseException:
                self.close()
                raise


_pools = {}
_lock = threading.Lock()


def convert(path, config, *, progress=lambda **_: None, total_pages=0):
    command = [config.parser_python, str(Path(__file__).with_name('docling_bridge.py')), '--server']
    key = tuple(command)
    with _lock:
        if key not in _pools:
            _pools[key] = ParserPool(command,
                max_jobs=max(1, int(os.getenv('RAG_PARSER_MAX_JOBS', '20'))),
                max_rss_mb=max(256, int(os.getenv('RAG_PARSER_MAX_RSS_MB', '2200'))))
        pool = _pools[key]
    return pool.convert(path, config.ocr, timeout=config.timeout, progress=progress, total_pages=total_pages)
