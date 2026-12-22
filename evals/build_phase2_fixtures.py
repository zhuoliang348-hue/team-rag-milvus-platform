"""Public synthetic parsing fixtures. Run with the optional parser Python."""
from pathlib import Path
import io
import json

from docx import Document
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parent / 'phase2'


def main():
    folder = ROOT / 'corpus'
    folder.mkdir(parents=True, exist_ok=True)
    cases = []
    def case(identity, source, question, terms, page=0):
        cases.append({'id': identity, 'source': source, 'question': question, 'terms': terms, 'page': page})
    md = '# B70备用电池\n\n仅在备用模式使用，常规模式不得启动。\n\n' + '必须检查连接器是否牢固。' * 32 + '\n\n额定功率70kW。\n\n'
    md += '## 设备参数表\n\n| 型号 | 额定功率(kW) | 停机温度(C) |\n|---|---|---|\n'
    md += '\n'.join(f'| B{i:03d} | {70+i} | 45 |' for i in range(1, 81))
    (folder / 'battery.md').write_text(md, encoding='utf-8')
    case('parent-condition', 'battery.md', 'B70备用电池额定功率及使用条件', ['备用模式', '70kW'])
    for i in (7, 27, 57, 80):
        case(f'md-table-{i}', 'battery.md', f'B{i:03d} 额定功率', [f'B{i:03d}', '额定功率', str(70+i)])
    doc = Document()
    doc.add_heading('水泵操作', 1)
    doc.add_paragraph('ORDER_BEFORE：必须先隔离电源。')
    table = doc.add_table(rows=1, cols=3)
    for cell, text in zip(table.rows[0].cells, ['型号', '流量(L/min)', '启用条件']):
        cell.text = text
    for i in range(1, 61):
        for cell, text in zip(table.add_row().cells, [f'P{i:03d}', str(i+100), '仅在水位正常时启用']):
            cell.text = text
    doc.add_paragraph('ORDER_AFTER：运行后检查密封。')
    doc.save(folder / 'pump.docx')
    for i in (3, 25, 57):
        case(f'docx-table-{i}', 'pump.docx', f'P{i:03d} 流量', [f'P{i:03d}', '流量', str(i+100)])
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    p = canvas.Canvas(str(folder / 'normal-cn.pdf'))
    p.setFont('STSong-Light', 16)
    p.drawString(50, 760, '温度传感器运行规程')
    p.setFont('STSong-Light', 12)
    p.drawString(50, 710, '传感器T45的报警温度为45摄氏度。')
    p.save()
    case('pdf-cn', 'normal-cn.pdf', 'T45 报警温度', ['T45', '45'], 1)
    p = canvas.Canvas(str(folder / 'two-column.pdf'))
    p.setFont('Helvetica', 12)
    # Draw in interleaved content-stream order. A layout parser should reorder.
    for x, y, text in [(40, 760, 'LEFT-FIRST: battery operation'), (320, 760, 'RIGHT-FIRST: pump operation'),
                        (40, 700, 'LEFT-LAST: rated power 70 kW'), (320, 700, 'RIGHT-LAST: rated flow 160 L/min')]:
        p.drawString(x, y, text)
    p.save()
    case('two-column', 'two-column.pdf', 'battery rated power', ['battery', '70'], 1)
    p = canvas.Canvas(str(folder / 'table.pdf'))
    p.setFont('Helvetica', 12)
    p.drawString(50, 780, 'Technical specification table')
    for i, row in enumerate([['Model', 'Rated power (kW)', 'Shutdown (C)'],
                              *[[f'S{i:03d}', str(100+i), '45'] for i in range(1, 31)]]):
        y = 750 - 21*i
        for x in (45, 190, 365, 525):
            p.line(x, y, x, y-21)
        p.line(45, y, 525, y)
        for x, text in zip((50, 195, 370), row):
            p.drawString(x, y-16, text)
    p.line(45, 99, 525, 99)
    p.save()
    case('pdf-table', 'table.pdf', 'S027 rated power', ['S027', 'Rated power', '127'], 1)
    image = Image.new('RGB', (1600, 1900), 'white')
    draw = ImageDraw.Draw(image)
    import reportlab
    candidates = [Path('C:/Windows/Fonts/arial.ttf'), Path(reportlab.__file__).parent / 'fonts/Vera.ttf']
    font_path = next((p for p in candidates if p.is_file()), None)
    font = ImageFont.truetype(str(font_path), 46) if font_path else ImageFont.load_default(size=46)
    for y, text in [(200, 'BATTERY B70 OPERATING MANUAL'), (350, 'Rated power: 70 kW'),
                    (500, 'Emergency shutdown temperature: 45 C'), (650, 'Use only in backup mode.')]:
        draw.text((100, y), text, fill='black', font=font)
    image_path = ROOT / 'scan-source.png'
    image.save(image_path)
    p = canvas.Canvas(str(folder / 'scanned.pdf'))
    p.drawImage(ImageReader(image), 0, 0, width=595, height=842)
    p.save()
    case('scanned-power', 'scanned.pdf', 'B70 rated power', ['70', 'kW'], 1)
    p = canvas.Canvas(str(folder / 'mixed.pdf'))
    p.drawString(50, 760, 'Page one has searchable text. Device B70.')
    p.showPage()
    p.drawImage(ImageReader(image), 0, 0, width=595, height=842)
    p.save()
    case('mixed-ocr', 'mixed.pdf', 'emergency shutdown temperature', ['45', 'shutdown'], 2)
    p = canvas.Canvas(str(ROOT / 'empty.pdf'))
    p.showPage()
    p.save()
    writer = PdfWriter()
    writer.append(folder / 'normal-cn.pdf')
    writer.encrypt('synthetic-password')
    with (ROOT / 'encrypted.pdf').open('wb') as file:
        writer.write(file)
    (ROOT / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Built 7 documents and', len(cases), 'evidence cases; plus empty/encrypted probes.')


if __name__ == '__main__':
    main()
