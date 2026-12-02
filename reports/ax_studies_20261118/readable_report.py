"""Build a concise illustrated reading edition; full measurements remain in the bundle.

Requires reportlab. PyMuPDF is used separately for artifact verification.
All displayed measurements are derived from frozen CSV/Markdown artifacts.
"""
from pathlib import Path
import base64
import csv
import html
import json

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image, KeepTogether,
)

NAVY = '#172D46'
TEAL = '#087F83'
MUTED = '#526579'
PALE = '#EDF5F7'
AMBER = '#FFF0D7'
WIDTH = 504



def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


class ReadingEdition:
    def __init__(self):
        self.pages = []
        self.current = None

    def page(self, title, subtitle):
        self.current = {'title': title, 'subtitle': subtitle, 'blocks': []}
        self.pages.append(self.current)

    def add(self, kind, value, **kw):
        self.current['blocks'].append((kind, value, kw))

    def p(self, text):
        self.add('p', text)

    def h(self, text):
        self.add('h', text)

    def callout(self, text):
        self.add('callout', text)

    def table(self, header, data, widths=None):
        self.add('table', [header] + data, widths=widths)

    def figure(self, path, caption):
        self.add('figure', path, caption=caption)

    def write(self, output):
        fonts = Path('/usr/share/fonts/truetype/dejavu')
        for name, file in [('Reading', 'DejaVuSans.ttf'), ('ReadingBold', 'DejaVuSans-Bold.ttf')]:
            pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
        styles = {
            'title': ParagraphStyle('Title', fontName='ReadingBold', fontSize=21, leading=26, textColor=colors.HexColor(NAVY), spaceAfter=7),
            'subtitle': ParagraphStyle('Subtitle', fontName='Reading', fontSize=10, leading=14, textColor=colors.HexColor(MUTED), spaceAfter=15),
            'p': ParagraphStyle('Body', fontName='Reading', fontSize=10, leading=14.5, spaceAfter=8, textColor=colors.HexColor(NAVY)),
            'h': ParagraphStyle('Heading', fontName='ReadingBold', fontSize=12, leading=16, spaceBefore=9, spaceAfter=7, textColor=colors.HexColor(TEAL), keepWithNext=True),
            'cell': ParagraphStyle('Cell', fontName='Reading', fontSize=9, leading=12, textColor=colors.HexColor(NAVY)),
            'head': ParagraphStyle('Head', fontName='ReadingBold', fontSize=9, leading=12, textColor=colors.white),
            'caption': ParagraphStyle('Caption', fontName='Reading', fontSize=9, leading=12.5, spaceAfter=9, textColor=colors.HexColor(MUTED)),
        }
        def p(text, style='p'):
            escaped = html.escape(str(text)).replace('\n', '<br/>')
            return Paragraph(escaped, styles[style])

        class Document(BaseDocTemplate):
            def afterFlowable(self, item):
                if getattr(item, 'report_title', None):
                    key = f'page-{self.page}'
                    self.canv.bookmarkPage(key)
                    self.canv.addOutlineEntry(item.report_title, key, 0)

        def chrome(canvas, doc):
            canvas.setStrokeColor(colors.HexColor(TEAL))
            canvas.setLineWidth(1.4)
            canvas.line(54, 748, 558, 748)
            canvas.setFont('Reading', 8)
            canvas.setFillColor(colors.HexColor(MUTED))
            canvas.drawString(54, 760, 'FP32 / FP16  |  CONTROLLED TRANSFORMER OPTIMIZATION STUDIES')
            canvas.line(54, 44, 558, 44)
            canvas.drawString(54, 29, 'November 23, 2026  |  Hyperparameter comparisons')
            canvas.drawRightString(558, 29, f'{doc.page} / {len(self.pages)}')

        doc = Document(str(output / 'ALL_COMPLETED_REPORTS.pdf'), pagesize=(612, 792),
                       leftMargin=54, rightMargin=54, topMargin=58, bottomMargin=58,
                       title='Transformer hyperparameters — best, worst, off and joint tuning', author='Transformer Acceleration MQP')
        doc.addPageTemplates(PageTemplate(id='reading', frames=[Frame(54, 58, WIDTH, 676, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=chrome))
        story = []
        html_parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>Completed Ax studies</title>',
                      '<style>body{font:16px/1.55 system-ui,sans-serif;color:#172d46;max-width:960px;margin:40px auto;padding:0 24px}h1{font-size:32px;line-height:1.2}h2{color:#087f83;font-size:21px}section{margin:50px 0;border-top:3px solid #087f83;padding-top:25px}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th{background:#172d46;color:white;text-align:left}th,td{padding:9px;border-bottom:1px solid #d8e2ea}tr:nth-child(odd){background:#f1f5f8}.callout{background:#edf5f7;padding:15px;border-left:4px solid #087f83}small{color:#526579}img{width:100%}nav a{display:block;margin:6px 0}@media print{section{break-before:page}}</style>',
                      '<h1>Completed Ax studies</h1><p>Concise reading edition. Full measurements and original reports are in ALL_COMPLETED_REPORTS.zip.</p><nav>']
        for i, page in enumerate(self.pages, 1):
            html_parts.append(f'<a href="#p{i}">{i}. {html.escape(page["title"])}</a>')
        html_parts.append('</nav>')
        for i, page in enumerate(self.pages, 1):
            if i > 1:
                story.append(PageBreak())
            heading = p(page['title'], 'title')
            heading.report_title = page['title']
            story.extend([heading, p(page['subtitle'], 'subtitle')])
            html_parts.append(f'<section id="p{i}"><h1>{html.escape(page["title"])}</h1><small>{html.escape(page["subtitle"])}</small>')
            for kind, value, kw in page['blocks']:
                if kind in ('p', 'h'):
                    story.append(p(value, kind))
                    tag = 'h2' if kind == 'h' else 'p'
                    html_parts.append(f'<{tag}>{html.escape(value)}</{tag}>')
                elif kind == 'callout':
                    box = Table([[p(value)]], colWidths=[WIDTH])
                    box.setStyle(TableStyle([('BACKGROUND', (0,0),(-1,-1),colors.HexColor(PALE)), ('BOX',(0,0),(-1,-1),0.6, colors.HexColor(TEAL)), ('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
                    story.extend([box, Spacer(1, 8)])
                    html_parts.append(f'<p class="callout">{html.escape(value)}</p>')
                elif kind == 'table':
                    cell_rows = [[p(cell, 'head' if r == 0 else 'cell') for cell in row] for r, row in enumerate(value)]
                    widths = kw['widths'] or [WIDTH / len(value[0])] * len(value[0])
                    table = Table(cell_rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
                    ts = [('BACKGROUND',(0,0),(-1,0),colors.HexColor(NAVY)), ('VALIGN',(0,0),(-1,-1),'TOP'), ('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,0),(-1,-1),0.3,colors.HexColor('#D8E2EA'))]
                    for r in range(1, len(value)):
                        if r % 2:
                            ts.append(('BACKGROUND',(0,r),(-1,r),colors.HexColor('#F1F5F8')))
                        if any('Not eligible' in str(c) or 'Not supported' in str(c) for c in value[r]):
                            ts.append(('BACKGROUND',(0,r),(-1,r),colors.HexColor(AMBER)))
                    table.setStyle(TableStyle(ts))
                    story.extend([table, Spacer(1, 8)])
                    html_parts.append('<table>')
                    for r, row in enumerate(value):
                        tag = 'th' if r == 0 else 'td'
                        html_parts.append('<tr>' + ''.join(f'<{tag}>{html.escape(str(c))}</{tag}>' for c in row) + '</tr>')
                    html_parts.append('</table>')
                elif kind == 'figure':
                    img = Image(str(value))
                    height = WIDTH * img.imageHeight / img.imageWidth
                    img.drawWidth, img.drawHeight = WIDTH, height
                    story.append(KeepTogether([img, p(kw['caption'], 'caption')]))
                    encoded = base64.b64encode(value.read_bytes()).decode()
                    html_parts.append(f'<img alt="{html.escape(kw["caption"])}" src="data:image/png;base64,{encoded}"><p>{html.escape(kw["caption"])}</p>')
            html_parts.append('</section>')
        doc.build(story)
        assert doc.page == len(self.pages), f'Unexpected page overflow: {doc.page} pages'
        (output / 'ALL_COMPLETED_REPORTS.html').write_text('\n'.join(html_parts) + '</html>')


def build_reading_edition(output, sources, overview):
    from tuning_report import build_tuning_edition
    build_tuning_edition(output, sources, overview)
