import codecs
import os
import queue
import sys
import unittest
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from pypdf import PdfWriter

import docling_bridge
import parser_pool
from rag_core import extract_file
from rag_service.database import SCHEMA_VERSION
from structured_ingestion import ParseError, PipelineConfig, parse_document


class TextDecodingTests(unittest.TestCase):
    def test_plain_text_and_markdown_encodings(self):
        text = '这是一本小说。𠮷'
        encodings = (
            ('utf-16-le', codecs.BOM_UTF16_LE),
            ('utf-16-be', codecs.BOM_UTF16_BE),
            ('utf-32-le', codecs.BOM_UTF32_LE),
            ('utf-32-be', codecs.BOM_UTF32_BE),
            ('utf-8', codecs.BOM_UTF8),
            ('utf-8', b''),
            ('gb18030', b''),
        )
        with TemporaryDirectory() as folder:
            for suffix in ('.txt', '.md'):
                path = Path(folder) / ('novel' + suffix)
                for codec, bom in encodings:
                    with self.subTest(suffix=suffix, codec=codec, bom=bom):
                        path.write_bytes(bom + text.encode(codec))
                        parsed = parse_document(path, PipelineConfig())
                        self.assertEqual([block.text for block in parsed.blocks], [text])
                        self.assertEqual(extract_file(path), [(text, 0)])

    def test_legacy_extractor_keeps_universal_newlines(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'windows.md'
            path.write_bytes(codecs.BOM_UTF16_LE + '第一行\r\n第二行\r第三行'.encode('utf-16-le'))
            self.assertEqual(extract_file(path), [('第一行\n第二行\n第三行', 0)])

    def test_malformed_bom_text_fails_closed(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'invalid.txt'
            path.write_bytes(codecs.BOM_UTF16_LE + b'\x41')
            with self.assertRaises(ParseError) as exc:
                parse_document(path, PipelineConfig())
            self.assertEqual(exc.exception.code, 'invalid_document')
            with self.assertRaises(UnicodeDecodeError):
                extract_file(path)


class BatchDocument:
    def __init__(self, pages, items=()):
        self.pages = dict.fromkeys(pages, SimpleNamespace(size=SimpleNamespace(height=100)))
        self.items = items

    def iterate_items(self):
        return ((item, 0) for item in self.items)


def doc_item(label, page, text='', level=1):
    box = Mock()
    box.to_bottom_left_origin.return_value = SimpleNamespace(l=10, t=80, r=30, b=70)
    return SimpleNamespace(label=label, prov=[SimpleNamespace(page_no=page, bbox=box)], text=text, level=level)


class MemoryTrimTests(unittest.TestCase):
    def test_linux_collects_before_trimming_glibc(self):
        memory = Mock()
        with patch.object(docling_bridge, 'sys', SimpleNamespace(platform='linux')), \
                patch('docling_bridge.gc.collect', memory.collect), \
                patch('docling_bridge.ctypes.CDLL', memory.load):
            docling_bridge._trim_memory()
        self.assertEqual(memory.mock_calls, [
            call.collect(), call.load('libc.so.6'), call.load().malloc_trim(0),
        ])

    def test_linux_tolerates_missing_glibc_or_malloc_trim(self):
        for load_options in ({'side_effect': OSError}, {'return_value': SimpleNamespace()}):
            with self.subTest(load_options=load_options), \
                    patch.object(docling_bridge, 'sys', SimpleNamespace(platform='linux')), \
                    patch('docling_bridge.gc.collect') as collect, \
                    patch('docling_bridge.ctypes.CDLL', **load_options) as load:
                docling_bridge._trim_memory()
            collect.assert_called_once_with()
            load.assert_called_once_with('libc.so.6')

    def test_non_linux_only_collects(self):
        with patch.object(docling_bridge, 'sys', SimpleNamespace(platform='win32')), \
                patch('docling_bridge.gc.collect') as collect, \
                patch('docling_bridge.ctypes.CDLL') as load:
            docling_bridge._trim_memory()
        collect.assert_called_once_with()
        load.assert_not_called()


class DoclingBatchTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(docling_bridge, '_converters', {}))
        self.path = Path('private.pdf')

    def test_batched_pages_sections_progress_and_collection(self):
        items = {
            (1, 2): [doc_item('title', 1, 'Book'), doc_item('section_header', 2, 'Chapter', level=2),
                     doc_item('picture', 1), doc_item('picture', 2)],
            (3, 4): [doc_item('text', 3, 'Body'), doc_item('picture', 3),
                     doc_item('picture', 4), doc_item('text', 4, '  ')],
            (5, 5): [doc_item('text', 5, 'Continued')],
        }
        ranges, refinements, documents, progress = [], [], [], []

        def convert_batch(path, **kwargs):
            self.assertEqual(path, self.path)
            self.assertEqual(kwargs['max_num_pages'], 200)
            self.assertEqual(kwargs['max_file_size'], 20 * 1024 * 1024)
            self.assertTrue(all(doc() is None for doc in documents))
            start, end = kwargs['page_range']
            ranges.append((start, end))
            callback = kwargs['progress_callback']
            pydantic_event = Mock()
            pydantic_event.model_dump.return_value = {
                'kind': 'page_completed', 'completed_pages': 1, 'total_pages': end - start + 1,
                'path': 'private.pdf', 'text': 'private text',
            }
            callback(pydantic_event)
            pydantic_event.model_dump.assert_called_once_with(mode='json')
            callback({'kind': 'phase_started', 'phase': 'assemble', 'document_name': 'private.pdf'})
            doc = BatchDocument(range(start, end + 1), items[(start, end)])
            documents.append(weakref.ref(doc))
            return SimpleNamespace(status=SimpleNamespace(value='SUCCESS'), document=doc)

        def refine(blocks, doc, path):
            self.assertEqual(path, self.path)
            self.assertTrue(all(block['page'] in doc.pages for block in blocks))
            refinements.append((list(doc.pages), [block['page'] for block in blocks]))
            return blocks, [f'checked:{min(doc.pages)}']

        def trim_memory():
            self.assertTrue(all(doc() is None for doc in documents))

        converter = SimpleNamespace(convert=convert_batch)
        with patch.dict(os.environ, {'RAG_PARSER_PAGE_BATCH': '2'}), \
                patch.object(docling_bridge, '_pdf_page_count', return_value=5), \
                patch.object(docling_bridge, 'make_converter', return_value=converter) as make, \
                patch.object(docling_bridge, 'refine_reading_order', new=refine), \
                patch('docling_bridge.importlib.metadata.version', return_value='test'), \
                patch.object(docling_bridge, '_trim_memory', side_effect=trim_memory) as trim:
            result = docling_bridge.convert(self.path, 'auto', progress.append)

        self.assertEqual(ranges, [(1, 2), (3, 4), (5, 5)])
        self.assertEqual(refinements, [([1, 2], []), ([3, 4], [3]), ([5], [5])])
        make.assert_called_once_with('auto')
        self.assertEqual(trim.call_count, 3)
        self.assertTrue(all(doc() is None for doc in documents))
        self.assertEqual([(b['page'], b['section']) for b in result['blocks']],
                         [(3, ['Book', 'Chapter']), (5, ['Book', 'Chapter'])])
        self.assertEqual(result['report']['picture_only_pages'], [4])
        self.assertEqual(result['report']['warnings'], ['checked:1', 'checked:3', 'checked:5'])
        self.assertEqual(result['report']['page_batches'], 3)
        self.assertEqual(result['report']['pages'], 5)
        self.assertEqual([event['completed_pages'] for event in progress], [1, 1, 2, 3, 3, 4, 5, 5, 5])
        self.assertTrue(all(event['total_pages'] == 5 for event in progress))
        self.assertTrue(all(set(event) <= {'kind', 'phase', 'completed_pages', 'total_pages'} for event in progress))
        self.assertEqual([event for event in progress if event['kind'] == 'batch_completed'],
                         [dict(kind='batch_completed', phase='build', completed_pages=n, total_pages=5)
                          for n in (2, 4, 5)])

    def test_short_or_unknown_page_count_keeps_original_convert_call(self):
        callback = Mock()
        for page_count in (0, 2):
            with self.subTest(page_count=page_count):
                convert = Mock(return_value=SimpleNamespace(status='success', document=BatchDocument([1, 2])))
                docling_bridge._converters['auto'] = SimpleNamespace(convert=convert)
                with patch.dict(os.environ, {'RAG_PARSER_PAGE_BATCH': '2'}), \
                        patch.object(docling_bridge, '_pdf_page_count', return_value=page_count), \
                        patch.object(docling_bridge, 'refine_reading_order', return_value=([], [])), \
                        patch('docling_bridge.importlib.metadata.version', return_value='test'), \
                        patch.object(docling_bridge, '_trim_memory') as trim:
                    result = docling_bridge.convert(self.path, 'auto', callback)
                trim.assert_called_once_with()
                convert.assert_called_once_with(self.path, max_num_pages=200, max_file_size=20 * 1024 * 1024,
                                                progress_callback=callback)
                self.assertEqual(result['report']['pages'], 2)
                self.assertEqual(result['report']['page_batches'], 1)
        callback.assert_not_called()

    def test_partial_batch_is_never_publishable(self):
        converter = Mock()
        converter.convert.side_effect = [SimpleNamespace(status='success', document=BatchDocument([1, 2])),
                                         SimpleNamespace(status='partial_success', document=BatchDocument([3, 4]))]
        docling_bridge._converters['auto'] = converter
        progress = []
        with patch.dict(os.environ, {'RAG_PARSER_PAGE_BATCH': '2'}), \
                patch.object(docling_bridge, '_pdf_page_count', return_value=5), \
                patch.object(docling_bridge, 'refine_reading_order', return_value=([], [])):
            with self.assertRaisesRegex(ValueError, 'Incomplete conversion is not publishable'):
                docling_bridge.convert(self.path, 'auto', progress.append)
        self.assertEqual(converter.convert.call_count, 2)
        self.assertEqual([event['completed_pages'] for event in progress], [2])

    def test_page_count_and_limits(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'pages.pdf'
            writer = PdfWriter()
            for _ in range(3):
                writer.add_blank_page(width=72, height=72)
            writer.write(path)
            self.assertEqual(docling_bridge._pdf_page_count(path), 3)

        pdfium = Mock()
        pdfium.PdfDocument.return_value.__enter__ = Mock(return_value=range(7))
        pdfium.PdfDocument.return_value.__exit__ = Mock(return_value=False)
        with patch('pypdf.PdfReader', side_effect=ValueError), patch.dict(sys.modules, {'pypdfium2': pdfium}):
            self.assertEqual(docling_bridge._pdf_page_count(self.path), 7)
        pdfium.PdfDocument.assert_called_once_with(str(self.path))
        pdfium.PdfDocument.return_value.__exit__.assert_called_once_with(None, None, None)

        for value, expected in ((None, 4), ('0', 1), ('300', 200)):
            with self.subTest(value=value), patch.dict(os.environ):
                if value is None:
                    os.environ.pop('RAG_PARSER_PAGE_BATCH', None)
                else:
                    os.environ['RAG_PARSER_PAGE_BATCH'] = value
                self.assertEqual(docling_bridge._page_batch_size(), expected)

        with patch.object(docling_bridge, '_pdf_page_count', return_value=201), \
                patch.object(docling_bridge, 'make_converter') as make:
            with self.assertRaisesRegex(ValueError, '200-page'):
                docling_bridge.convert(self.path, 'auto')
        make.assert_not_called()


class IllustrationTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / 'book.pdf'
        self.path.touch()
        self.reader = self.enterContext(patch('pypdf.PdfReader')).return_value
        self.reader.is_encrypted = False
        self.convert = self.enterContext(patch('parser_pool.convert'))
        self.enterContext(patch('structured_ingestion.parser_packages', return_value={'docling': 'test'}))
        self.config = PipelineConfig(backend='docling')

    def set_pages(self, *pages):
        self.reader.pages = [SimpleNamespace(extract_text=lambda text=text: text, images=[None] * images)
                             for text, images in pages]

    def set_response(self, blocks, picture_only_pages=()):
        report = {'warnings': ['existing']}
        if picture_only_pages != ():
            report['picture_only_pages'] = picture_only_pages
        self.convert.return_value = {'version': 'test', 'blocks': blocks, 'report': report}

    def test_mixed_pdf_allows_confirmed_illustrations(self):
        self.set_pages(('native', 0), ('', 1), ('', 1), ('', 1), ('', 0))
        blocks = [dict(text='native', page=1), dict(text='OCR text', page=3)]
        self.set_response(blocks, [5, 4, 3, 2, 4, 1, 100])
        progress = Mock()
        result = parse_document(self.path, self.config, progress=progress)
        self.assertEqual(result.report['warnings'], ['existing', 'illustration_page:2', 'illustration_page:4'])
        self.assertEqual([block.page for block in result.blocks], [1, 3])
        self.convert.assert_called_once_with(self.path.resolve(), self.config, progress=progress, total_pages=5)

    def test_unconfirmed_scanned_page_requires_ocr(self):
        self.set_pages(('', 1), ('native', 0))
        for raw in ((), [True, '1', 1.0], {'1': 1}, [2]):
            with self.subTest(report=raw):
                self.set_response([dict(text='native', page=2), dict(text='  ', page=1)], raw)
                with self.assertRaises(ParseError) as exc:
                    parse_document(self.path, self.config)
                self.assertEqual(exc.exception.code, 'ocr_incomplete')

    def test_pure_scanned_pdf_still_requires_text_on_each_scanned_page(self):
        self.set_pages(('', 1), ('  ', 1))
        self.set_response([dict(text='OCR text', page=1)], [2])
        with self.assertRaises(ParseError) as exc:
            parse_document(self.path, self.config)
        self.assertEqual(exc.exception.code, 'ocr_incomplete')

    def test_ocr_off_still_rejects_mixed_pdf_with_images(self):
        self.set_pages(('native', 0), ('', 1))
        with self.assertRaises(ParseError) as exc:
            parse_document(self.path, PipelineConfig(backend='docling', ocr='off'))
        self.assertEqual(exc.exception.code, 'ocr_required')
        self.convert.assert_not_called()

    def test_confirmed_illustrations_cannot_publish_an_empty_document(self):
        self.set_pages(('native', 0), ('', 1))
        self.set_response([], [2])
        with self.assertRaises(ParseError) as exc:
            parse_document(self.path, self.config)
        self.assertEqual(exc.exception.code, 'empty')


class TimedProtocol:
    def __init__(self, events):
        self.events = list(events)
        self.now = 0

    def monotonic(self):
        return self.now

    def get(self, *, timeout):
        deadline = self.now + timeout
        if self.events and self.events[0][0] <= deadline:
            self.now, event = self.events.pop(0)
            return event
        self.now = deadline
        raise queue.Empty


class ParserStartTests(unittest.TestCase):
    def test_child_malloc_arena_max(self):
        pool = parser_pool.ParserPool(['unused'])
        self.addCleanup(pool.close)
        for platform, configured, expected in (('posix', None, '2'), ('posix', '5', '5'), ('nt', None, None)):
            with self.subTest(platform=platform, configured=configured), \
                    patch.dict(os.environ), patch.object(parser_pool.os, 'name', platform), \
                    patch('parser_pool.subprocess.Popen') as popen, patch('parser_pool.threading.Thread'):
                if configured is None:
                    os.environ.pop('MALLOC_ARENA_MAX', None)
                else:
                    os.environ['MALLOC_ARENA_MAX'] = configured
                pool._start()
                self.assertEqual(popen.call_args.kwargs['env'].get('MALLOC_ARENA_MAX'), expected)


class ParserDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.pool = parser_pool.ParserPool(['unused'])
        self.process = Mock(pid=123)
        self.process.poll.return_value = None
        self.pool.process = self.process
        self.addCleanup(self.pool.close)
        self.memory = self.enterContext(patch('psutil.Process')).return_value.memory_info
        self.memory.return_value.rss = 0
        self.result = {'result': {'blocks': [], 'report': {}}}

    def set_timeline(self, progress_times, finished=None):
        events = [(t, {'progress': {'completed_pages': i}}) for i, t in enumerate(progress_times, 1)]
        if finished is not None:
            events.append((finished, self.result))
        clock = TimedProtocol(events)
        self.pool.events = clock
        self.enterContext(patch.object(parser_pool, 'time', clock))
        return clock

    def assert_child_stopped(self):
        self.process.kill.assert_called_once_with()
        self.process.wait.assert_called_once_with(timeout=10)
        self.assertIsNone(self.pool.process)

    def test_short_timeout_remains_wall_clock_even_with_progress(self):
        clock = self.set_timeline([0.025, 0.075], finished=0.15)
        progress = Mock()
        with self.assertRaises(ParseError) as exc:
            self.pool.convert('book.pdf', 'auto', timeout=0.1, progress=progress, total_pages=110)
        self.assertEqual(exc.exception.code, 'timeout')
        self.assertAlmostEqual(clock.now, 0.1)
        self.assertEqual(progress.call_count, 2)
        self.assert_child_stopped()

    def test_active_110_page_parse_gets_more_time(self):
        clock = self.set_timeline([120, 250, 400], finished=540)
        with patch.dict(os.environ, {'RAG_PARSER_MAX_TOTAL_TIMEOUT': '600'}):
            output = self.pool.convert('book.pdf', 'auto', timeout=180, total_pages=110)
        self.assertEqual(clock.now, 540)
        self.assertEqual(output['report']['parse_ms'], 540000)
        self.process.kill.assert_not_called()

    def test_large_parse_is_killed_after_a_stall(self):
        clock = self.set_timeline([100])
        with patch.dict(os.environ, {'RAG_PARSER_MAX_TOTAL_TIMEOUT': '600'}), self.assertRaises(ParseError) as exc:
            self.pool.convert('book.pdf', 'auto', timeout=180, total_pages=110)
        self.assertEqual(exc.exception.code, 'timeout')
        self.assertEqual(clock.now, 280)
        self.assert_child_stopped()

    def test_active_parse_cannot_exceed_configured_total_cap(self):
        clock = self.set_timeline([100, 210, 290], finished=310)
        with patch.dict(os.environ, {'RAG_PARSER_MAX_TOTAL_TIMEOUT': '300'}), self.assertRaises(ParseError) as exc:
            self.pool.convert('book.pdf', 'auto', timeout=180, total_pages=110)
        self.assertEqual(exc.exception.code, 'timeout')
        self.assertEqual(clock.now, 300)
        self.assert_child_stopped()

    def test_rss_checked_while_progress_keeps_arriving(self):
        clock = self.set_timeline([0.125, 0.25, 0.375, 0.5, 0.625], finished=0.75)
        self.memory.return_value.rss = self.pool.max_rss_mb * 1024**2 + 1
        with self.assertRaises(ParseError) as exc:
            self.pool.convert('book.pdf', 'auto', timeout=180, total_pages=110)
        self.assertEqual(exc.exception.code, 'memory_limit')
        self.assertEqual(clock.now, 0.5)
        self.memory.assert_called_once_with()
        self.assert_child_stopped()

    def test_module_entrypoint_forwards_total_pages(self):
        with patch.object(parser_pool, '_pools', {}), patch.object(parser_pool, 'ParserPool') as constructor:
            config = PipelineConfig()
            progress = Mock()
            parser_pool.convert('book.pdf', config, progress=progress, total_pages=110)
        constructor.return_value.convert.assert_called_once_with(
            'book.pdf', config.ocr, timeout=config.timeout, progress=progress, total_pages=110)


class CompatibilityTests(unittest.TestCase):
    def test_default_pipeline_id_and_schema_version(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(PipelineConfig().pipeline_id,
                             'e516734e514a34b88496ecd7241f297ed75a1c05d21c6d9bf280d5c5d3c4bacd')
        self.assertEqual(SCHEMA_VERSION, 3)
