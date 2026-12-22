"""Render an authorized PDF page with highlights in PDF top-left points."""
from __future__ import annotations

import io
import json
import math
import subprocess
import sys
from pathlib import Path
from threading import Lock

MAX_BBOXES = 20
_PDFIUM_LOCK = Lock()


class PreviewUnavailableError(RuntimeError):
    """The PDF renderer could not complete the preview."""


def validate_bbox(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError('每个高亮框必须包含 4 个有限坐标')
    if not all(type(value) in (int, float) for value in box):
        raise ValueError('每个高亮框必须包含 4 个有限坐标')
    try:
        finite = all(math.isfinite(value) for value in box)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError('每个高亮框必须包含 4 个有限坐标')
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        raise ValueError('高亮框的左上坐标必须小于右下坐标')
    return left, top, right, bottom


def extract_page_bboxes(hit, page):
    boxes = {}
    for key in ('matched_provenances', 'provenance'):
        records = hit.get(key)
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list):
            continue
        for entry in records:
            if (not isinstance(entry, dict) or entry.get('page') != page
                    or entry.get('bbox_coordinates') not in (None, 'pdf_points_top_left')):
                continue
            try:
                boxes[validate_bbox(entry.get('bbox'))] = None
            except ValueError:
                continue
    return [list(box) for box in boxes]


def _render(pdfium, path, page, boxes, dpi):
    from PIL import ImageDraw

    scale = dpi / 72.0
    try:
        with pdfium.PdfDocument(path) as document:
            if page > len(document):
                raise ValueError('页码超过 PDF 总页数')
            pdf_page = document[page - 1]
            try:
                width, height = pdf_page.get_size()
                # Bound the bitmap allocation even for a small file with a huge media box.
                if (not all(math.isfinite(size) and size > 0 for size in (width, height))
                        or math.ceil(width * scale) * math.ceil(height * scale) > 32_000_000):
                    raise ValueError('PDF 页面尺寸过大或无效，请尝试降低 DPI')
                bitmap = pdf_page.render(scale=scale)
                try:
                    image = bitmap.to_pil().convert('RGB')
                finally:
                    bitmap.close()
            finally:
                pdf_page.close()
    except pdfium.PdfiumError:
        raise ValueError('无法读取 PDF 页面，请检查文件是否损坏或加密') from None

    draw = ImageDraw.Draw(image, 'RGBA')
    for left, top, right, bottom in boxes:
        x0 = math.floor(max(0, min(image.width, left * scale)))
        y0 = math.floor(max(0, min(image.height, top * scale)))
        x1 = math.ceil(max(0, min(image.width, right * scale)))
        y1 = math.ceil(max(0, min(image.height, bottom * scale)))
        if x0 < x1 and y0 < y1:
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=(255, 209, 0, 85),
                           outline=(187, 116, 0, 230), width=max(1, round(scale)))
    with io.BytesIO() as output:
        image.save(output, format='PNG')
        return output.getvalue()


def render_highlighted_page(pdf_path, *, page, bboxes=(), dpi=144, parser_python=None, timeout=15) -> bytes:
    if type(page) is not int or not 1 <= page <= 200:
        raise ValueError('页码必须介于 1 和 200 之间')
    if type(dpi) is not int or not 72 <= dpi <= 200:
        raise ValueError('DPI 必须介于 72 和 200 之间')
    if not isinstance(bboxes, (list, tuple)) or len(bboxes) > MAX_BBOXES:
        raise ValueError('最多可预览 20 个高亮框')
    boxes = [validate_bbox(box) for box in bboxes]
    path = Path(pdf_path).resolve()
    if path.suffix.lower() != '.pdf' or not path.is_file() or path.stat().st_size > 20 * 1024 * 1024:
        raise ValueError('请选择存在且不超过 20 MB 的 PDF 文件')

    try:
        import pypdfium2
    except (ImportError, OSError):
        pass
    else:
        # PDFium calls must not overlap across API request threads.
        try:
            with _PDFIUM_LOCK:
                return _render(pypdfium2, path, page, boxes, dpi)
        except (ImportError, OSError):
            raise PreviewUnavailableError('PDF 预览渲染器不可用') from None

    if parser_python is None:
        from structured_ingestion import PipelineConfig
        parser_python = PipelineConfig.from_env().parser_python
    if not parser_python or not Path(parser_python).is_file():
        raise PreviewUnavailableError('PDF 预览渲染器不可用')
    try:
        rendered = subprocess.run(
            [str(Path(parser_python).resolve()), '-I', '-B', str(Path(__file__).resolve())],
            input=json.dumps([str(path), page, boxes, dpi]).encode('utf-8'),
            capture_output=True, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        raise PreviewUnavailableError('PDF 预览渲染超时') from None
    except OSError:
        raise PreviewUnavailableError('PDF 预览渲染器不可用') from None
    if rendered.returncode == 2:
        raise ValueError('无法预览 PDF 页面，请检查页码、页面尺寸或文件状态')
    if rendered.returncode or not rendered.stdout.startswith(b'\x89PNG\r\n\x1a\n'):
        raise PreviewUnavailableError('PDF 预览渲染器不可用')
    return rendered.stdout


if __name__ == '__main__':
    # Private subprocess protocol. Successful stdout contains only the PNG.
    try:
        import pypdfium2
        path, page, boxes, dpi = json.load(sys.stdin.buffer)
        png = _render(pypdfium2, Path(path), page, boxes, dpi)
    except ValueError:
        sys.exit(2)
    except (ImportError, OSError):
        sys.exit(3)
    sys.stdout.buffer.write(png)
