# /// script
# requires-python = ">=3.10"
# dependencies = ["reportlab==4.4.9"]
# ///
"""Build each lecture PDF from slides/source with uv run --script slides/build.py."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph


HERE = Path(__file__).resolve().parent
REPO = "https://github.com/allenlinsh/pytorch-handbook/blob/main"
WIDTH, HEIGHT = 960, 540
MARGIN = 55
COLUMN = WIDTH - 2 * MARGIN
INK = HexColor("#142536")
BLUE = HexColor("#185e99")
MUTED = HexColor("#43596d")
PALE = HexColor("#eaf3fa")
RULE = HexColor("#c4d3de")
FONTS = Path(reportlab.__file__).parent / "fonts"
for font, filename in [("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")]:
    pdfmetrics.registerFont(TTFont(font, FONTS / filename))


class DoesNotFit(ValueError):
    pass


def paragraph(value, width, size, font="Vera", color=INK, spacing=1.33):
    glyphs = pdfmetrics.getFont(font).face.charToGlyph
    missing = {c for c in value if not c.isspace() and ord(c) not in glyphs}
    if missing:
        raise ValueError(f"Unsupported characters in {value!r}: {missing}")
    style = ParagraphStyle("slide", fontName=font, fontSize=size, textColor=color,
                           leading=size * spacing, splitLongWords=False)
    text = escape(value).replace("\n", "<br/>")
    item = Paragraph(text, style)
    item.wrap(width, HEIGHT)
    spaces = (line[0] for line in item.blPara.lines) if item.blPara.kind == 0 else (
        line.extraSpace for line in item.blPara.lines
    )
    if any(space < -0.1 for space in spaces):
        raise DoesNotFit(f"Text too wide: {value}")
    return item


def draw_text(canvas, item, x, top):
    bottom = top - item.height
    if canvas:
        item.drawOn(canvas, x, bottom)
    return bottom


def rule(canvas, x, y, width):
    if canvas:
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.7)
        canvas.line(x, y, x + width, y)


def draw_table(canvas, rows, top, scale):
    size, pad = 18 * scale, 11 * scale
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Expected a header and equally sized rows")
    widths = []
    for column in zip(*rows):
        lengths = [pdfmetrics.stringWidth(cell, "Vera", size) for cell in column]
        widths.append(max(3 * size, *lengths) ** 0.65)
    widths = [COLUMN * width / sum(widths) for width in widths]
    for i, row in enumerate(rows):
        cells = [paragraph(value, width - 2 * pad, size, "VeraBold" if i == 0 else "Vera",
                           BLUE if i == 0 else INK, spacing=1.25)
                 for value, width in zip(row, widths)]
        height = max(cell.height for cell in cells) + 1.5 * pad
        if i == 0 and canvas:
            canvas.setFillColor(PALE)
            canvas.rect(MARGIN, top - height, COLUMN, height, fill=1, stroke=0)
        left = MARGIN
        for cell, width in zip(cells, widths):
            draw_text(canvas, cell, left + pad, top - 0.75 * pad)
            left += width
        top -= height
        rule(canvas, MARGIN, top, COLUMN)
    return top


def draw_code(canvas, lines, top, scale):
    size, pad = 20 * scale, 13 * scale
    line_height = size * 1.34
    bottom = top - 2 * pad - len(lines) * line_height
    for line in lines:
        if not line.isascii() or "\t" in line:
            raise ValueError(f"Use printable ASCII and spaces in code: {line!r}")
        if pdfmetrics.stringWidth(line, "Courier", size) > COLUMN - 2 * pad:
            raise DoesNotFit(f"Code too wide: {line!r}")
    if canvas:
        canvas.setFillColor(PALE)
        canvas.rect(MARGIN, bottom, COLUMN, top - bottom, fill=1, stroke=0)
        canvas.setFont("Courier", size)
        canvas.setFillColor(INK)
        for i, line in enumerate(lines):
            canvas.drawString(MARGIN + pad, top - pad - size - i * line_height, line)
    return bottom


def draw_slide(canvas, slide, scale):
    heading = paragraph(slide["title"], COLUMN, 36 * scale, "VeraBold", spacing=1.12)
    y = draw_text(canvas, heading, MARGIN, 453) - 22 * scale
    body = paragraph(slide["body"], COLUMN, 22 * scale)
    y = draw_text(canvas, body, MARGIN, y) - 19 * scale
    if "code" in slide and "table" in slide:
        raise ValueError("Choose one exhibit per page")
    if "code" in slide:
        y = draw_code(canvas, slide["code"], y, scale)
    if "table" in slide:
        y = draw_table(canvas, slide["table"], y, scale)
    note = paragraph(slide["takeaway"], COLUMN - 20, 19 * scale, color=BLUE)
    if y < 32 + note.height + 14:
        raise DoesNotFit(f"Exhibit collides with the footer: {slide['title']}")
    if canvas:
        canvas.setFillColor(BLUE)
        canvas.rect(MARGIN, 32, 3, note.height, fill=1, stroke=0)
        note.drawOn(canvas, MARGIN + 17, 32)


def build(source):
    deck = json.loads(source.read_text(encoding="utf-8"))
    pages = deck["slides"]
    number = source.stem.split("_", 1)[0].removeprefix("ex")
    starter = f"exercises/{source.stem}.py"
    label = f"Practice {number} / {deck['title']}"
    canvas = Canvas(str(HERE / source.with_suffix(".pdf").name), pagesize=(WIDTH, HEIGHT),
                    invariant=True, pageCompression=True)
    canvas.setTitle(label)
    canvas.setAuthor("PyTorch handbook")
    for i, slide in enumerate(pages, 1):
        canvas.setFillColor(BLUE)
        canvas.setFont("VeraBold", 11)
        canvas.drawString(MARGIN, 495.5, label)
        right = MARGIN + pdfmetrics.stringWidth(label, "VeraBold", 11)
        canvas.linkURL(f"{REPO}/{starter}",
                       (MARGIN, 492, right, 508), thickness=0)
        if i == len(pages):
            # The relative link works in readers that allow neighboring files.
            for x, caption, url in [
                (665, "Local answers", "../warmups.md"),
                (766, "GitHub answers", f"{REPO}/warmups.md#exercise-{number}"),
            ]:
                canvas.setFont("Vera", 11)
                canvas.drawString(x, 495.5, caption)
                end = x + pdfmetrics.stringWidth(caption, "Vera", 11)
                canvas.linkURL(url, (x, 492, end, 508), thickness=0)
        canvas.setFillColor(MUTED)
        canvas.setFont("Vera", 11)
        canvas.drawRightString(WIDTH - MARGIN, 495.5, f"{i} / {len(pages)}")
        rule(canvas, MARGIN, 482, COLUMN)
        for scale in (1, 0.96, 0.92, 0.88, 0.84):
            try:
                draw_slide(None, slide, scale)
            except DoesNotFit:
                if scale == 0.84:
                    raise
                continue
            draw_slide(canvas, slide, scale)
            break
        canvas.showPage()
    canvas.save()


if __name__ == "__main__":
    for source in sorted((HERE / "source").glob("ex*.json")):
        build(source)
