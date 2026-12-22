import hashlib
import tempfile
import unittest
from unittest.mock import patch
import subprocess
from pathlib import Path

from structured_ingestion import (Block, ParseError, PipelineConfig, expand_parent, parse_basic,
                                   parse_document, structured_chunks, encoding)


class StructuredTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def test_docx_preserves_paragraph_and_table_order(self):
        from docx import Document
        doc = Document()
        doc.add_heading('设备', level=1)
        doc.add_paragraph('表格前')
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = '型号'
        table.cell(0, 1).text = '额定功率kW'
        table.cell(1, 0).text = 'B70'
        table.cell(1, 1).text = '70'
        doc.add_paragraph('表格后')
        path = self.root / 'ordered.docx'
        doc.save(path)
        parsed = parse_basic(path)
        self.assertEqual([b.kind for b in parsed.blocks], ['paragraph', 'table', 'paragraph'])
        self.assertEqual(parsed.blocks[0].text, '表格前')
        self.assertEqual(parsed.blocks[2].text, '表格后')
        self.assertEqual(parsed.blocks[1].header, ['型号', '额定功率kW'])
        self.assertEqual(parsed.blocks[1].section, ['设备'])

    def test_token_byte_limits_unicode_and_repeated_table_header(self):
        path = self.root / 'table.md'
        rows = [f'| 电池{i} | {i}千瓦 | 45摄氏度 |' for i in range(70)]
        path.write_text('# 电池运行规程\n\n| 型号 | 功率 | 温度 |\n|---|---|---|\n' + '\n'.join(rows), encoding='utf-8')
        config = PipelineConfig(child_tokens=100, parent_tokens=250)
        digest, chunks, report = structured_chunks(path, self.root, config)
        self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertGreater(len(chunks), 5)
        for chunk in chunks:
            self.assertLessEqual(len(encoding(config.tokenizer).encode(chunk['text'])), 100)
            self.assertLessEqual(len(chunk['text'].encode()), 4096)
            self.assertIn('型号 | 功率 | 温度', chunk['body_text'])
            self.assertNotIn('\ufffd', chunk['text'])
            self.assertEqual(chunk['pipeline_id'], config.pipeline_id)
        self.assertIn('电池69', ''.join(c['body_text'] for c in chunks))

    def test_parent_backfill_contains_match_and_same_page(self):
        path = self.root / 'manual.md'
        path.write_text('# A\n\n' + ('前提是备用模式。' * 50) + '\n\n阈值为70kW。', encoding='utf-8')
        _, chunks, _ = structured_chunks(path, self.root, PipelineConfig(child_tokens=90))
        chunk = next(c for c in chunks if '70kW' in c['body_text'])
        expanded = expand_parent(chunk)
        self.assertIn('70kW', expanded['text'])
        self.assertEqual(expanded['page'], chunk['page'])
        self.assertNotIn('parent_text', expanded)

    def test_parent_window_keeps_match_near_tail(self):
        hit = {'text': 'index', 'body_text': 'TARGET70', 'parent_text': '前' * 3000 + 'TARGET70' + '后' * 500}
        result = expand_parent(hit)
        self.assertLessEqual(len(result['text']), 1400)
        self.assertIn('TARGET70', result['text'])

    def test_pipeline_signature_changes_with_configuration(self):
        self.assertNotEqual(PipelineConfig().pipeline_id, PipelineConfig(child_tokens=100).pipeline_id)

    def test_headings_are_indexed_but_not_fabricated_in_original_body(self):
        path = self.root / 'manual.md'
        path.write_text('# 电池B70\n\n额定功率为70kW。', encoding='utf-8')
        _, chunks, _ = structured_chunks(path, self.root, PipelineConfig())
        self.assertIn('电池B70', chunks[0]['text'])
        self.assertNotIn('电池B70', chunks[0]['body_text'])
        self.assertEqual(chunks[0]['section_path'], '电池B70')

    def test_long_heading_does_not_consume_child_budget(self):
        path = self.root / 'manual.md'
        path.write_text('# ' + '这是一个很长的章节标题' * 40 + '\n\n额定功率为70kW。', encoding='utf-8')
        _, chunks, _ = structured_chunks(path, self.root, PipelineConfig(child_tokens=64))
        self.assertIn('70kW', chunks[0]['body_text'])
        self.assertLessEqual(len(encoding('cl100k_base').encode(chunks[0]['text'])), 64)

    def test_docling_timeout_and_missing_environment_are_explicit(self):
        from pypdf import PdfWriter
        path = self.root / 'blank.pdf'
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.write(path)
        config = PipelineConfig(backend='docling', parser_python=str(self.root / 'missing-python'))
        with self.assertRaises(ParseError) as exc:
            parse_document(path, config)
        self.assertEqual(exc.exception.code, 'parser_missing')
        with patch('structured_ingestion.docling_version', return_value='test'), patch(
                'parser_pool.convert', side_effect=ParseError('timeout', 'timeout')):
            with self.assertRaises(ParseError) as exc:
                parse_document(path, config)
        self.assertEqual(exc.exception.code, 'timeout')

    def test_scanned_pages_cannot_publish_when_ocr_off_or_incomplete(self):
        from pypdf import PdfWriter
        from PIL import Image
        import json
        image = self.root / 'scan.pdf'
        Image.new('RGB', (100, 100), 'white').save(image, 'PDF')
        for backend in ('basic', 'docling'):
            with self.assertRaises(ParseError) as exc:
                parse_document(image, PipelineConfig(backend=backend, ocr='off'))
            self.assertEqual(exc.exception.code, 'ocr_required')
        response = {'version': 'test', 'blocks': [], 'report': {}}
        with patch('structured_ingestion.docling_version', return_value='test'), patch(
                'parser_pool.convert', return_value=response):
            with self.assertRaises(ParseError) as exc:
                parse_document(image, PipelineConfig(backend='docling'))
        self.assertEqual(exc.exception.code, 'ocr_incomplete')

    def test_empty_corrupt_and_encrypted_are_explicit(self):
        from pypdf import PdfWriter
        empty = self.root / 'empty.md'
        empty.write_text('', encoding='utf-8')
        with self.assertRaises(ParseError) as exc:
            parse_document(empty, PipelineConfig())
        self.assertEqual(exc.exception.code, 'empty')
        pdf = self.root / 'encrypted.pdf'
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.encrypt('test-password')
        with pdf.open('wb') as file:
            writer.write(file)
        with self.assertRaises(ParseError) as exc:
            parse_document(pdf, PipelineConfig())
        self.assertEqual(exc.exception.code, 'encrypted')
