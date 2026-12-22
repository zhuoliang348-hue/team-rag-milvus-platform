"""Private subprocess adapter: local file in, JSON blocks out. No remote services."""
import contextlib
import ctypes
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent


def refine_reading_order(blocks, doc, path):
    """Recover native cells when layout joined text across a clear gutter.

    Keep tables/OCR/layout output otherwise. Docling's own order predictor
    sorts the recovered cells; normalized text must be exactly conserved.
    """
    from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel
    from docling.models.postprocessing.reading_order_rb import PageElement, SeparatorElement, ReadingOrderPredictor
    from docling_parse.pdf_parser import DoclingPdfParser
    compact = lambda text: ''.join(text.split())
    parsed, output, warnings = None, [], []
    for page in sorted({b['page'] for b in blocks}):
        original = [b for b in blocks if b['page'] == page]
        size = doc.pages[page].size if page in doc.pages else None
        if (not size or not all(b['bbox'] for b in original)
                or any(b['kind'] not in ('text', 'paragraph', 'list_item') for b in original)
                or not any(b['bbox'] and b['bbox'][2]-b['bbox'][0] > size.width*.65 for b in original)):
            output.extend(original)
            continue
        parsed = parsed or DoclingPdfParser().load(Path(path))
        cells = parsed.get_page(page).textline_cells
        refined, gutters, split_rows = [], [], 0
        for block in original:
            if not block['bbox']:
                refined.append(block)
                continue
            box = BoundingBox(l=block['bbox'][0], t=block['bbox'][1], r=block['bbox'][2], b=block['bbox'][3],
                              coord_origin=CoordOrigin.BOTTOMLEFT)
            matching = [(cell, cell.rect.to_bounding_box().to_bottom_left_origin(size.height)) for cell in cells
                        if cell.text.strip() and cell.rect.to_bounding_box().intersection_over_self(box) > .9]
            matching.sort(key=lambda pair: (-pair[1].t, pair[1].l))
            gaps = [(a.r, b.l) for (_, a), (_, b) in zip(matching, matching[1:])
                    if abs(a.t-b.t) < max(a.height, b.height)*.3 and b.l-a.r > max(30, size.width*.08)]
            if (gaps and compact(' '.join(c.text for c, _ in matching)) == compact(block['text'])):
                split_rows += 1
                gutters.extend(gaps)
                refined.extend({**block, 'text': cell.text, 'bbox': [box.l, box.t, box.r, box.b]}
                               for cell, box in matching)
            else:
                refined.append(block)
        if split_rows < 2 or min(b for a, b in gutters)-max(a for a, b in gutters) < size.width*.08:
            output.extend(original)
            continue
        elements = [PageElement(cid=i, text=b['text'], page_no=page, page_size=size,
                    label=DocItemLabel.TEXT, l=b['bbox'][0], t=b['bbox'][1], r=b['bbox'][2], b=b['bbox'][3],
                    coord_origin=CoordOrigin.BOTTOMLEFT)
                    for i, b in enumerate(refined)]
        cut = (max(a for a, b in gutters)+min(b for a, b in gutters))/2
        separator = SeparatorElement(cid=len(refined), page_no=page, page_size=size, orientation='vertical',
            l=cut, r=cut, t=max(b['bbox'][1] for b in refined)+1, b=min(b['bbox'][3] for b in refined)-1,
            coord_origin=CoordOrigin.BOTTOMLEFT)
        ordered = ReadingOrderPredictor().predict_reading_order(elements, page_separators=[separator])
        if sorted(e.cid for e in ordered) != list(range(len(refined))):
            raise ValueError('Reading order did not preserve all cells')
        output.extend(refined[e.cid] for e in ordered)
        warnings.append(f'reading_order_refined:{page}')
    # All output bboxes are PDF points, top-left origin, regardless of backend.
    for block in output:
        if block['bbox'] and block['page'] in doc.pages:
            box = block['bbox']
            height = doc.pages[block['page']].size.height
            block['bbox'] = [box[0], height-box[1], box[2], height-box[3]]
    return output, warnings


_converters = {}


def make_converter(ocr):
    cache = ROOT / '.service/models'
    for key, sub in [('HF_HOME', 'huggingface'), ('TORCH_HOME', 'torch'), ('XDG_CACHE_HOME', 'cache')]:
        os.environ.setdefault(key, str(cache / sub))
    os.environ.setdefault('DOCLING_CACHE_DIR', str(cache / 'docling'))
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    from structured_ingestion import DOCLING_MODELS
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
    options = PdfPipelineOptions(do_ocr=ocr != 'off', do_table_structure=True,
                                 enable_remote_services=False, allow_external_plugins=False,
                                 document_timeout=150)
    for attr in ('ocr_batch_size', 'layout_batch_size', 'table_batch_size'):
        if hasattr(options, attr):
            setattr(options, attr, 2)
    options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU, num_threads=2)
    options.layout_options.model_spec.revision = DOCLING_MODELS['layout_heron']
    options.heading_hierarchy_options.enabled = True
    if ocr != 'off':
        # RapidOCR's verified wheel bundles the default models. Reuse those
        # in our writable cache instead of redownloading into site-packages.
        bundled = importlib.metadata.distribution('rapidocr').locate_file('rapidocr/models')
        destination = cache / 'rapidocr'
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ('PP-OCRv6_det_small.onnx', 'PP-OCRv6_rec_small.onnx', 'ch_ppocr_mobile_v2.0_cls_mobile.onnx'):
            source = Path(bundled) / filename
            if source.is_file() and not (destination / filename).exists():
                shutil.copyfile(source, destination / filename)
        # Docling auto detects image regions; force explicitly enables whole-page OCR.
        fields = RapidOcrOptions.model_fields
        kwargs = {'backend': 'onnxruntime'} if 'backend' in fields else {}
        kwargs['rapidocr_params'] = {'Global.model_root_dir': str(cache / 'rapidocr'),
                                    'EngineConfig.onnxruntime.intra_op_num_threads': 2,
                                    'EngineConfig.onnxruntime.inter_op_num_threads': 2}
        if 'mode' in fields:
            kwargs['mode'] = 'full_page' if ocr == 'force' else 'default'
        elif 'force_full_page_ocr' in fields:
            kwargs['force_full_page_ocr'] = ocr == 'force'
        options.ocr_options = RapidOcrOptions(**kwargs)
    converter = DocumentConverter(allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    return converter


def _pdf_page_count(path: Path) -> int:
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except Exception:
        from pypdfium2 import PdfDocument

        with PdfDocument(str(path)) as document:
            return len(document)


def _page_batch_size() -> int:
    return max(1, min(200, int(os.getenv('RAG_PARSER_PAGE_BATCH', '4'))))


def _trim_memory():
    gc.collect()
    if sys.platform == 'linux':
        try:
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except (OSError, AttributeError):
            pass  # glibc or malloc_trim may be unavailable.


def _progress_data(event):
    # Never expose document names, local paths, or provider diagnostics.
    data = event if isinstance(event, dict) else event.model_dump(mode='json')
    return {k: data[k] for k in ('kind', 'phase', 'completed_pages', 'total_pages') if k in data}


def _extract_batch(doc, path, sections, pages_with_text, picture_pages):
    blocks = []
    for item, level in doc.iterate_items():
        label = str(getattr(getattr(item, 'label', ''), 'value', getattr(item, 'label', '')))
        text = getattr(item, 'text', '')
        provenance = getattr(item, 'prov', None) or ()
        if label == 'picture':
            picture_pages.update(p.page_no for p in provenance)
        if label in ('section_header', 'title') and text:
            depth = getattr(item, 'level', 1) or 1
            sections[:] = sections[:depth - 1] + [text]
            if text.strip():
                pages_with_text.update(p.page_no for p in provenance)
            continue
        prov = provenance[0] if provenance else None
        page = prov.page_no if prov else 0
        box = prov.bbox.to_bottom_left_origin(doc.pages[page].size.height) if prov else None
        bbox = [box.l, box.t, box.r, box.b] if box else None
        block = dict(text=text, page=page, section=list(sections), kind=label or 'paragraph',
                     bbox=bbox, header=[], rows=[])
        if label == 'table':
            frame = item.export_to_dataframe(doc=doc)
            block.update(header=[str(c) for c in frame.columns],
                         rows=[[str(c) for c in row] for row in frame.values.tolist()], kind='table')
            block['text'] = '\n'.join([' | '.join(block['header']), *(' | '.join(r) for r in block['rows'])])
        if block['text'].strip():
            pages_with_text.update(p.page_no for p in provenance)
            blocks.append(block)
    return refine_reading_order(blocks, doc, path)


def convert(path, ocr, progress_callback=None):
    path = Path(path)
    total_pages = _pdf_page_count(path)
    if total_pages > 200:
        raise ValueError('PDF exceeds the 200-page limit')
    batch_size = _page_batch_size()
    ranges = [None]
    if total_pages > batch_size:
        ranges = [(start, min(start + batch_size - 1, total_pages))
                  for start in range(1, total_pages + 1, batch_size)]

    # Keep only one OCR configuration resident; changing it releases the old model.
    if ocr not in _converters:
        _converters.clear()
        _converters[ocr] = make_converter(ocr)

    blocks, warnings, sections = [], [], []
    pages_with_text, picture_pages = set(), set()
    doc_pages = completed_pages = 0
    for page_range in ranges:
        kwargs = {'progress_callback': progress_callback}
        if page_range is not None:
            start, end = page_range
            kwargs['page_range'] = page_range
            if progress_callback is not None:
                def on_batch_progress(event):
                    nonlocal completed_pages
                    data = _progress_data(event)
                    # Docling counts completed pages within the selected range.
                    count = data.get('completed_pages', 0)
                    completed_pages = max(completed_pages, min(end, start - 1 + count))
                    progress_callback(dict(data, completed_pages=completed_pages, total_pages=total_pages))

                kwargs['progress_callback'] = on_batch_progress

        result = _converters[ocr].convert(path, max_num_pages=200, max_file_size=20 * 1024 * 1024, **kwargs)
        if str(getattr(result.status, 'value', result.status)).lower() != 'success':
            raise ValueError('Incomplete conversion is not publishable')
        doc = result.document
        doc_pages += len(doc.pages)
        batch_blocks, batch_warnings = _extract_batch(doc, path, sections, pages_with_text, picture_pages)
        blocks.extend(batch_blocks)
        warnings.extend(batch_warnings)
        del result, doc
        _trim_memory()
        if page_range is not None and progress_callback is not None:
            completed_pages = end
            progress_callback(dict(kind='batch_completed', phase='build',
                                   completed_pages=end, total_pages=total_pages))

    import psutil
    memory = psutil.Process().memory_info()
    return {'version': importlib.metadata.version('docling'), 'blocks': blocks,
            'report': {'backend': 'docling', 'pages': total_pages or doc_pages, 'ocr': ocr,
                       'warnings': warnings, 'bbox_coordinates': 'PDF points, top-left origin',
                       'picture_only_pages': sorted(picture_pages - pages_with_text),
                       'page_batches': len(ranges),
                       'status': 'success', 'rss_at_end_bytes': memory.rss,
                       'peak_rss_bytes': getattr(memory, 'peak_wset', None)}}


if __name__ == '__main__':
    if sys.argv[1:] == ['--server']:
        protocol = sys.stdout
        def send(payload):
            print(json.dumps(payload, ensure_ascii=False), file=protocol, flush=True)
        def on_progress(event):
            send({'progress': _progress_data(event)})
        for line in sys.stdin:
            try:
                request = json.loads(line)
                if request['ocr'] not in ('off', 'auto', 'force'):
                    raise ValueError('invalid OCR')
                with contextlib.redirect_stdout(sys.stderr):
                    output = convert(request['path'], request['ocr'], on_progress)
                send({'result': output})
            except Exception:
                send({'error': 'conversion_failed'})
                raise SystemExit(1)
        raise SystemExit(0)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            output = convert(sys.argv[1], sys.argv[2])
        print(json.dumps(output, ensure_ascii=False))
    except Exception as exc:
        # Do not echo provider diagnostics, input text or local document paths.
        print(type(exc).__name__, file=sys.stderr)
        raise SystemExit(1)
