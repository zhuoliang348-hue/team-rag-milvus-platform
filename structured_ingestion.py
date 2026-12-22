"""Versioned local parsing, structure-aware token chunks and bounded parents."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCLING_MODELS = {'layout_heron': '8f39ad3c0b4c58e9c2d2c84a38465abf757272d8',
                  'tableformer_v2.3.0': 'fc0f2d45e2218ea24bce5045f58a389aed16dc23'}


class ParseError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


@dataclass
class Block:
    text: str
    page: int = 0
    section: list[str] = field(default_factory=list)
    kind: str = 'paragraph'
    bbox: list[float] | None = None
    header: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)


@dataclass
class ParsedDocument:
    blocks: list[Block]
    report: dict


@lru_cache(maxsize=4)
def parser_packages(python):
    try:
        result = subprocess.run([python, '-c', 'import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in '
                                '["docling","docling-core","docling-ibm-models","rapidocr","onnxruntime","torch","torchvision","transformers"]}))'],
                                capture_output=True, text=True, timeout=15, check=True)
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ParseError('parser_missing', 'Docling解析环境不可用，请先安装可选解析依赖') from exc


def docling_version(python):
    return parser_packages(python)['docling']


@dataclass(frozen=True)
class PipelineConfig:
    backend: str = 'basic'
    ocr: str = 'auto'
    child_tokens: int = 220
    parent_tokens: int = 700
    tokenizer: str = 'cl100k_base'
    parser_python: str = str(ROOT / '.service/docling-venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
    timeout: int = 180
    context_chars: int = 4000
    cross_page_bridge: bool = False

    def __post_init__(self):
        if self.backend not in ('basic', 'docling') or self.ocr not in ('auto', 'off', 'force'):
            raise ValueError('解析器为 basic/docling，OCR为 auto/off/force')
        if not 64 <= self.child_tokens <= 512 or not self.child_tokens <= self.parent_tokens <= 2000:
            raise ValueError('分块需要 64 <= child_tokens <= 512 且 child_tokens <= parent_tokens <= 2000')
        if not 10 <= self.timeout <= 600 or not 256 <= self.context_chars <= 6000:
            raise ValueError('解析超时或上下文长度不合法')

    @classmethod
    def from_env(cls, **overrides):
        values = dict(backend=os.getenv('RAG_PARSER_BACKEND', 'basic'), ocr=os.getenv('RAG_OCR', 'auto'),
                      child_tokens=int(os.getenv('RAG_CHILD_TOKENS', '220')),
                      parent_tokens=int(os.getenv('RAG_PARENT_TOKENS', '700')),
                      context_chars=int(os.getenv('RAG_PARENT_CONTEXT_CHARS', '4000')),
                      cross_page_bridge=os.getenv('RAG_CROSS_PAGE_BRIDGE') == '1',
                      parser_python=os.getenv('RAG_PARSER_PYTHON', cls.parser_python))
        return cls(**{**values, **overrides})

    def manifest(self):
        values = asdict(self)
        values.pop('parser_python')
        if not self.cross_page_bridge:
            values.pop('cross_page_bridge')
        values['revision'] = 'structure-v2.3'
        from embedding_api import EmbeddingConfig
        values['embedding_model'] = os.getenv('EMBEDDING_MODEL', 'Qwen3-Embedding')
        values['embedding'] = EmbeddingConfig.from_env().manifest()
        values['packages'] = {p: importlib.metadata.version(p) for p in ('tiktoken', 'pypdf', 'python-docx')}
        if self.backend == 'docling':
            values['parser_packages'] = parser_packages(self.parser_python)
            values['model_revisions'] = DOCLING_MODELS
        return values

    @property
    def pipeline_id(self):
        return hashlib.sha256(json.dumps(self.manifest(), sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=4)
def encoding(name):
    import tiktoken
    os.environ.setdefault('TIKTOKEN_CACHE_DIR', str(ROOT / '.service/models/tiktoken'))
    return tiktoken.get_encoding(name)


def clip_bytes(text, limit):
    return text.encode('utf-8')[:limit].decode('utf-8', errors='ignore')


def split_bounded(text, count, tokens, bytes_limit):
    """Character-safe splits; never decode a partial UTF-8 token into U+FFFD."""
    remaining = text.strip()
    while remaining:
        if count(remaining) <= tokens and len(remaining.encode('utf-8')) <= bytes_limit:
            yield remaining
            return
        low, high = 1, min(len(remaining), bytes_limit)
        while low < high:
            mid = (low + high + 1) // 2
            if count(remaining[:mid]) <= tokens and len(remaining[:mid].encode('utf-8')) <= bytes_limit:
                low = mid
            else:
                high = mid - 1
        if count(remaining[:low]) > tokens:
            raise ParseError('header_too_large', '标题或表头过长，请提高分块预算或简化表头')
        prefix = remaining[:low]
        boundary = max(prefix.rfind('\n'), prefix.rfind('。'), prefix.rfind('；'), prefix.rfind(' '))
        if boundary >= low // 2:
            low = boundary + 1
        yield remaining[:low].strip()
        remaining = remaining[low:].strip()


def _text_blocks(text, page=0):
    blocks, section, paragraph = [], [], []
    lines = text.splitlines()
    def flush():
        if paragraph:
            blocks.append(Block('\n'.join(paragraph).strip(), page, list(section)))
            paragraph.clear()
    i, fenced = 0, False
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith('```'):
            fenced = not fenced
        heading = re.match(r'^(#{1,6})\s+(.+)', line) if not fenced else None
        if heading:
            flush()
            level = len(heading[1])
            section[:] = section[:level - 1] + [heading[2].strip()]
        elif not fenced and '|' in line and i + 1 < len(lines) and re.fullmatch(r'[\s|:\-]+', lines[i + 1]) and '-' in lines[i + 1]:
            flush()
            cells = lambda row: [c.strip() for c in row.strip().strip('|').split('|')]
            header, rows = cells(line), []
            i += 2
            while i < len(lines) and '|' in lines[i] and lines[i].strip():
                rows.append(cells(lines[i]))
                i += 1
            table = '\n'.join([' | '.join(header), *(' | '.join(r) for r in rows)])
            blocks.append(Block(table, page, list(section), 'table', header=header, rows=rows))
            continue
        elif not line.strip() and not fenced:
            flush()
        else:
            paragraph.append(line)
        i += 1
    flush()
    return blocks


def read_text_file(path: Path) -> str:
    raw = Path(path).read_bytes()
    if raw.startswith((b'\xff\xfe\x00\x00', b'\x00\x00\xfe\xff')):
        return raw.decode('utf-32')
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return raw.decode('utf-16')
    if raw.startswith(b'\xef\xbb\xbf'):
        return raw.decode('utf-8-sig')
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        return raw.decode('gb18030')


def parse_basic(path):
    suffix = path.suffix.lower()
    blocks, pages, warnings = [], 0, []
    if suffix in ('.md', '.txt'):
        blocks = _text_blocks(read_text_file(path))
    elif suffix == '.docx':
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        doc, section = Document(path), []
        # Walk body children to preserve paragraph/table order.
        for element in doc.element.body.iterchildren():
            if element.tag.endswith('}p'):
                item = Paragraph(element, doc)
                match = re.match(r'Heading (\d)', item.style.name or '') if item.style else None
                if match:
                    section[:] = section[:int(match[1]) - 1] + [item.text.strip()]
                elif item.text.strip():
                    blocks.append(Block(item.text.strip(), section=list(section)))
            elif element.tag.endswith('}tbl'):
                rows = [[c.text.strip() for c in row.cells] for row in Table(element, doc).rows]
                if rows:
                    blocks.append(Block('\n'.join(' | '.join(r) for r in rows), section=list(section),
                                        kind='table', header=rows[0], rows=rows[1:]))
    elif suffix == '.pdf':
        from pypdf import PdfReader
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ParseError('encrypted', 'PDF已加密，请先提供未加密的副本')
        pages = len(reader.pages)
        if pages > 200:
            raise ParseError('page_limit', '单份PDF最多处理200页，请拆分文档')
        for i, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or '').strip()
            if not text and len(page.images):
                raise ParseError('ocr_required', '检测到扫描页，请启用Docling及OCR后重新入库')
            if text:
                blocks.extend(_text_blocks(text, i))
            else:
                warnings.append(f'empty_page:{i}')
    else:
        raise ParseError('unsupported', '不支持此文件格式')
    return ParsedDocument(blocks, {'backend': 'basic', 'pages': pages, 'warnings': warnings})


def parse_document(path, config, *, progress=lambda **_: None):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
        raise ParseError('file_limit', '文件不存在或超过20MB')
    try:
        if config.backend == 'docling' and path.suffix.lower() == '.pdf':
            from pypdf import PdfReader
            reader = PdfReader(path)
            if reader.is_encrypted:
                raise ParseError('encrypted', 'PDF已加密，请先提供未加密的副本')
            if len(reader.pages) > 200:
                raise ParseError('page_limit', '单份PDF最多处理200页，请拆分文档')
            scanned = {i for i, page in enumerate(reader.pages, 1)
                       if not (page.extract_text() or '').strip() and len(page.images)}
            if scanned and config.ocr == 'off':
                raise ParseError('ocr_required', '检测到扫描页，请启用OCR后重新入库')
            native_text_pages = {i for i, page in enumerate(reader.pages, 1)
                                 if (page.extract_text() or '').strip()}
            # The child process isolates heavy dependencies and enforces resource limits.
            expected = docling_version(config.parser_python)
            from parser_pool import convert
            data = convert(path, config, progress=progress, total_pages=len(reader.pages))
            if data.get('version') != expected:
                raise ParseError('parser_changed', '解析器版本发生变化，请重启worker')
            result = ParsedDocument([Block(**b) for b in data['blocks']], data['report'])
            extracted_pages = {b.page for b in result.blocks if b.text.strip()}
            raw_picture_only = result.report.get('picture_only_pages')
            picture_only = {p for p in raw_picture_only if type(p) is int} if isinstance(raw_picture_only, list) else set()
            confirmed_illustrations = sorted((scanned & picture_only) - extracted_pages) if native_text_pages else []
            if confirmed_illustrations:
                result.report.setdefault('warnings', []).extend(
                    f'illustration_page:{p}' for p in confirmed_illustrations)
            missing_ocr = scanned - extracted_pages - set(confirmed_illustrations)
            if missing_ocr:
                raise ParseError('ocr_incomplete', '部分扫描页未识别出文字，请检查扫描质量或启用整页OCR')
        else:
            result = parse_basic(path)
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError('invalid_document', '文档损坏或无法解析，请检查文件后重试') from exc
    if not any(b.text.strip() for b in result.blocks):
        raise ParseError('empty', '文件中没有可提取的文字')
    result.report.update(blocks=len(result.blocks), pipeline_id=config.pipeline_id)
    return result


def structured_chunks(path, data_dir, config, *, title=None, progress=lambda **_: None, parsed=None):
    path = Path(path)
    parsed = parsed or parse_document(path, config, progress=progress)
    progress(stage='chunking')
    enc = encoding(config.tokenizer)
    count = lambda text: len(enc.encode(text, disallowed_special=()))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source, chunks = path.relative_to(data_dir).as_posix(), []
    pipeline = config.pipeline_id
    groups = []
    pending, pending_prov, pending_page, pending_section = [], [], None, None
    def flush():
        if pending:
            groups.append((pending_page, pending_section, 'paragraph', '\n\n'.join(pending), None, list(pending_prov)))
            pending.clear()
            pending_prov.clear()
    previous, previous_whole = None, False
    for block in parsed.blocks:
        section = ' / '.join(block.section)
        provenance = {'page': block.page, 'bbox': block.bbox, 'kind': block.kind,
                      'bbox_coordinates': 'pdf_points_top_left' if block.bbox else None}
        if block.kind == 'table' and block.header:
            flush()
            header = ' | '.join(block.header)
            rows = block.rows or [[]]
            packed = []
            for row in rows:
                text = ' | '.join(row)
                if packed and (count(header + '\n' + '\n'.join([*packed, text])) > config.parent_tokens
                               or len((header + '\n' + '\n'.join([*packed, text])).encode()) > 10000):
                    groups.append((block.page, section, 'table', header + '\n' + '\n'.join(packed), header, [provenance]))
                    packed = []
                packed.append(text)
            if packed:
                groups.append((block.page, section, 'table', header + '\n' + '\n'.join(packed), header, [provenance]))
            previous, previous_whole = block, False
            continue
        parts = list(split_bounded(block.text, count, config.parent_tokens, 10000))
        bridge = (config.cross_page_bridge and previous_whole and len(parts) == 1
                  and previous.kind == block.kind == 'paragraph' and previous.section == block.section
                  and block.page == previous.page + 1
                  and not previous.text.rstrip().endswith(tuple('。！？!?.；;')))
        for part in parts:
            if pending:
                parent = '\n\n'.join([*pending, part])
                if ((block.page != pending_prov[-1]['page'] and not bridge) or section != pending_section or
                        count(parent) > config.parent_tokens or len(parent.encode()) > 10000):
                    flush()
            if not pending:
                pending_page, pending_section = block.page, section
            pending.append(part)
            pending_prov.append(provenance)
        previous, previous_whole = block, len(parts) == 1
    flush()
    for parent_index, (page, section, kind, parent, header, provenance) in enumerate(groups):
        prefix = clip_bytes(' / '.join(filter(None, [title, section])), 480)
        if count(prefix) > min(64, config.child_tokens // 3):
            prefix = next(split_bounded(prefix, count, min(64, config.child_tokens // 3), 480))
        prefix = prefix + '\n' if prefix else ''
        prefix_tokens = count(prefix)
        parent_id = hashlib.sha256(f'{pipeline}:{digest}:{parent_index}'.encode()).hexdigest()
        if header:
            body = parent[len(header):].strip()
            repeated = header + '\n'
        else:
            body, repeated = parent, ''
        available = config.child_tokens - prefix_tokens - count(repeated) - 4
        if available < 8:
            raise ParseError('header_too_large', '标题或表头超过分块预算，请提高child_tokens')
        for child in split_bounded(body or header or parent, count, available, 3500 - len(prefix.encode()) - len(repeated.encode())):
            text = repeated + child
            index_text = prefix + text
            if count(index_text) > config.child_tokens or len(index_text.encode()) > 4096:
                raise ParseError('chunk_limit', '片段超过token或数据库字段限制')
            chunks.append({'text': index_text, 'body_text': text, 'parent_text': clip_bytes(parent, 12000),
                'section_path': clip_bytes(section, 1024), 'block_kind': kind, 'parent_id': parent_id,
                'pipeline_id': pipeline, 'source': source, 'page': page, 'chunk_index': len(chunks), 'doc_hash': digest,
                'provenance': provenance})
    return digest, chunks, parsed.report


def expand_parent(hit, *, max_chars=1400):
    """Expand only evidence already on this authorized row; keep matched text."""
    child = hit.get('body_text') or hit['text']
    parent = hit.get('parent_text') or child
    if len(parent) <= max_chars:
        expanded = parent
    elif child in parent and len(child) <= max_chars:
        position = parent.index(child)
        start = max(0, min(position - (max_chars - len(child)) // 2, len(parent) - max_chars))
        expanded = parent[start:start + max_chars]
    else:
        expanded = child[:max_chars]
    return {**{k: v for k, v in hit.items() if k not in ('parent_text', 'body_text')},
            'matched_text': child, 'text': expanded, 'context_expanded': expanded != child}
