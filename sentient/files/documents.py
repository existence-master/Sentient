"""Finished files from Markdown (#183): a Word document, a spreadsheet, a slide deck, a PDF or a web page.

The model writes Markdown, which every model writes well, and code makes the file, so nothing the model says runs. Images
come only from Sentient's own files folder (a chart a script made, for example); an address on the web is never fetched.
Word files are written by python-docx, slides by python-pptx, spreadsheets by XlsxWriter (it can save a formula together
with its result) and PDFs by the browser on this computer (``sentient.files.pdf``).
"""

from __future__ import annotations

import base64
import csv
import html
import io
import re
import warnings
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from sentient.files import formulas
from sentient.files.markdown import Block, Run, blocks, clean, parser, tables, text_of

KINDS = {".docx": "Word document", ".xlsx": "spreadsheet", ".pptx": "slide deck", ".pdf": "PDF", ".html": "web page"}
MAX_CHARS = 2_000_000
MAX_IMAGE_BYTES = 20 * 1024 * 1024
PICTURES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif", ".bmp": "image/bmp", ".webp": "image/webp"}

# A picture of the text by its name, or None when it isn't there
Pictures = Callable[[str], Path | None]


def no_pictures(_src: str) -> Path | None:
    return None


def _link(href: str) -> str:
    """Only links a reader can safely press."""
    return href if re.match(r"(?:https?://|mailto:|tel:)", href, re.I) else ""


def _picture(path: Path) -> io.BytesIO | Path | None:
    """The picture in a form Word and PowerPoint take (they can't hold WebP), or None when it can't be read."""
    from PIL import Image

    try:
        if path.stat().st_size > MAX_IMAGE_BYTES:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as im:
                im.load()
                if im.format in {"PNG", "JPEG", "GIF", "BMP"}:
                    return path
                out = io.BytesIO()
                im.convert("RGBA").save(out, "PNG")
                out.seek(0)
                return out
    except Exception:  # Pillow raises many kinds for a damaged picture
        return None


def _shape(data: io.BytesIO | Path) -> float:
    from PIL import Image

    with Image.open(data) as im:
        width, height = im.size
    if isinstance(data, io.BytesIO):
        data.seek(0)
    return height / max(1, width)


# ----------------------------------------------------------------------------- web page and PDF
STYLE = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0 auto;padding:48px 40px;max-width:820px;background:#fff;color:#1c1f24;
 font:16px/1.6 "Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,"Noto Sans",sans-serif;overflow-wrap:break-word}
h1,h2,h3,h4,h5,h6{line-height:1.25;margin:1.6em 0 .5em;break-after:avoid}
h1{font-size:2em;margin-top:0}h2{font-size:1.45em}h3{font-size:1.18em}h4,h5,h6{font-size:1em}
p,ul,ol,pre,blockquote,table,figure{margin:0 0 1em}
li>ul,li>ol,li>p{margin-bottom:.25em}
table{border-collapse:collapse;width:100%;font-size:.93em}
th,td{border:1px solid #d6dae0;padding:6px 10px;text-align:left;vertical-align:top}
th{background:#f1f4f8;font-weight:600}
tr{break-inside:avoid}thead{display:table-header-group}
pre{background:#f5f6f8;border-radius:6px;padding:12px 14px;white-space:pre-wrap;font-size:.86em}
code{font-family:Consolas,"SF Mono",Menlo,monospace;font-size:.92em}
pre code{font-size:1em}
blockquote{border-left:3px solid #c5ccd6;padding-left:14px;color:#4c5562}
img{max-width:100%;height:auto;break-inside:avoid}
hr{border:0;border-top:1px solid #d6dae0;margin:2em 0}
a{color:#1a5fb4}
@media print{body{padding:0;max-width:none;font-size:11pt}}
"""


def is_page(text: str) -> bool:
    """The text already is a web page, so it is kept as it is."""
    return bool(re.match(r"\s*(?:<!--.*?-->\s*)*<(?:!doctype\s+html|html)\b", text, re.I | re.S))


def _data_uri(path: Path) -> str:
    return f"data:{PICTURES.get(path.suffix.lower(), 'image/png')};base64,{base64.b64encode(path.read_bytes()).decode()}"


def body_html(text: str, pictures: Pictures = no_pictures) -> str:
    """Markdown as HTML without the page around it: links open safely and pictures are inside it."""
    md = parser()
    tokens = md.parse(clean(text))
    for token in tokens:
        for t in token.children or []:
            if t.type == "link_open":
                t.attrSet("href", _link(str(t.attrGet("href") or "")))
                t.attrSet("rel", "noopener noreferrer")
            elif t.type == "image":
                path = pictures(str(t.attrGet("src") or ""))
                t.attrSet("src", _data_uri(path) if path else "")
    return str(md.renderer.render(tokens, md.options, {}))


def title_of(text: str, name: str) -> str:
    first = next((b.text.strip() for b in blocks(text) if b.kind == "heading"), "")
    return first or Path(name).stem


def page_html(text: str, title: str, pictures: Pictures = no_pictures) -> str:
    if is_page(text):
        return text
    return (
        f'<!doctype html>\n<html>\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n{body_html(text, pictures)}</body>\n</html>\n"
    )


# ----------------------------------------------------------------------------- Word
def word(text: str, path: Path, pictures: Pictures = no_pictures) -> None:
    import docx
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Emu, Inches, Pt

    d = docx.Document()
    d.core_properties.title = title_of(text, path.name)[:250]
    d.core_properties.author = ""
    d.core_properties.comments = ""
    _word_look(d)
    aligned = {"center": WD_ALIGN_PARAGRAPH.CENTER, "right": WD_ALIGN_PARAGRAPH.RIGHT}
    section = d.sections[0]
    width = Emu(section.page_width - section.left_margin - section.right_margin)
    numbering: dict[int, int] = {}
    for i, block in enumerate(blocks(text)):
        if block.kind == "heading":
            _word_runs(d.add_heading(level=0 if i == 0 and block.level == 1 else block.level), block.runs)
        elif block.kind == "item":
            style = "List Number" if block.ordered else "List Bullet"
            deep = min(block.level, 2)
            p = d.add_paragraph(style=style if not deep else f"{style} {deep + 1}")
            if block.ordered:
                if block.list_id not in numbering:
                    numbering[block.list_id] = _new_numbering(d, p.style, block.number)
                p._p.get_or_add_pPr().get_or_add_numPr().get_or_add_numId().val = numbering[block.list_id]
            _word_runs(p, block.runs)
        elif block.kind == "quote":
            p = d.add_paragraph(style="Quote")
            p.paragraph_format.left_indent = Inches(0.3 * (block.level + 1))
            _word_runs(p, block.runs)
        elif block.kind == "code":
            p = d.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.2)
            _word_runs(p, block.runs)
            for r in p.runs:
                r.font.size = Pt(9.5)
        elif block.kind == "table" and block.rows:
            _word_table(d, block, aligned)
        elif block.kind == "image":
            found = pictures(block.src)
            data = _picture(found) if found else None
            if data is None:
                d.add_paragraph(f"[picture: {block.text or block.src}]")
                continue
            tall = _shape(data)
            wide = min(width, int(Inches(7.5) / max(tall, 0.01)))
            d.add_picture(data if isinstance(data, io.BytesIO) else str(data), width=Emu(wide))
            if block.text.strip():
                d.add_paragraph(block.text, style="Caption")
        elif block.kind == "rule":
            _word_rule(d.add_paragraph())
        elif block.kind == "paragraph":
            p = d.add_paragraph(style="List Continue" if block.list_id else None)
            _word_runs(p, block.runs)
    d.save(str(path))


def _word_look(d: Any) -> None:
    """One plain font and dark headings instead of the built-in template's blue ones."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    sizes = {"Normal": 11, "Title": 26, "Heading 1": 18, "Heading 2": 15, "Heading 3": 12.5, "Heading 4": 11, "Heading 5": 11,
             "Heading 6": 11, "Caption": 9.5}
    for name, size in sizes.items():
        style = d.styles[name]
        props = style.element.get_or_add_rPr()
        fonts = props.get_or_add_rFonts()
        for key in ("asciiTheme", "hAnsiTheme", "cstheme"):  # a theme font would win over the name
            fonts.attrib.pop(qn(f"w:{key}"), None)
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        for old in props.findall(qn("w:szCs")):
            props.remove(old)
        other = OxmlElement("w:szCs")  # the size of scripts such as Devanagari and Arabic
        other.set(qn("w:val"), str(int(size * 2)))
        props.find(qn("w:sz")).addnext(other)
        if name not in {"Normal", "Caption"}:
            style.font.color.rgb = RGBColor(0x1C, 0x1F, 0x24)
            style.font.bold = True
    for edge in d.styles["Title"].element.xpath("./w:pPr/w:pBdr"):
        edge.getparent().remove(edge)
    d.styles["Caption"].font.color.rgb = RGBColor(0x4C, 0x55, 0x62)


def _word_runs(p: Any, runs: list[Run]) -> None:
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import RGBColor

    for run in runs:
        r = p.add_run(run.text)
        r.bold, r.italic, r.font.strike = run.bold or None, run.italic or None, run.strike or None
        if run.code:
            r.font.name = "Consolas"
        if href := _link(run.link):
            r.font.color.rgb, r.font.underline = RGBColor(0x1A, 0x5F, 0xB4), True
            link = OxmlElement("w:hyperlink")
            link.set(qn("r:id"), p.part.relate_to(href, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
            r._r.addprevious(link)
            link.append(r._r)


def _new_numbering(d: Any, style: Any, start: int) -> int:
    """A numbering of its own for one list: without it Word counts on from the list before."""
    numbering = d.part.numbering_part.numbering_definitions._numbering
    num_id = style.element.pPr.numPr.numId.val
    abstract = next(n.abstractNumId.val for n in numbering.num_lst if n.numId == num_id)
    num = numbering.add_num(abstract)
    num.add_lvlOverride(ilvl=0).add_startOverride(start)
    return int(num.numId)


def _word_table(d: Any, block: Block, aligned: dict[str, Any]) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    cols = max(len(r) for r in block.rows)
    t = d.add_table(rows=0, cols=cols)
    t.style = "Table Grid"
    for y, row in enumerate(block.rows):
        line = t.add_row()
        if y == 0:  # the header again on every page
            line._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for x, runs in enumerate(row):
            c = line.cells[x]
            p = c.paragraphs[0]
            _word_runs(p, runs)
            if x < len(block.aligns) and block.aligns[x] in aligned:
                p.alignment = aligned[block.aligns[x]]
            if y == 0:
                for r in p.runs:
                    r.bold = True
                shade = OxmlElement("w:shd")
                shade.set(qn("w:val"), "clear")
                shade.set(qn("w:fill"), "EEF2F7")
                c._tc.get_or_add_tcPr().append(shade)
    d.add_paragraph()


def _word_rule(p: Any) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    edge = OxmlElement("w:pBdr")
    line = OxmlElement("w:bottom")
    for key, value in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", "C5CCD6")):
        line.set(qn(f"w:{key}"), value)
    edge.append(line)
    p._p.get_or_add_pPr().append(edge)


# ----------------------------------------------------------------------------- spreadsheet
MAX_ROWS, MAX_COLS, MAX_CELL = 1_048_576, 16_384, 32_767
DAY = "yyyy-mm-dd"
_CURRENCY = {"$": "$", "€": "€", "£": "£", "₹": "₹", "¥": "¥"}
_NUMBER = re.compile(r"([-+(]?)\s*([$€£₹¥]?)\s*([-+]?)((?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?|\.\d+)\s*(%?)(\)?)")


def value_of(text: str) -> tuple[Any, str]:
    """What a cell holds, and how Excel should show it ("" = its own way). Numbers with leading zeros and long ones
    (phone and card numbers, ids) stay text, so no digit is lost."""
    raw = text.strip()
    if raw.startswith("=") and len(raw) > 1:
        return (formulas.tidy(raw), "") if formulas.allowed(raw) else (raw[:MAX_CELL], "")
    if m := _NUMBER.fullmatch(raw):
        before, money, sign, digits, percent, after = m.groups()
        whole = digits.replace(",", "").split(".")[0]
        plain_text = (len(whole) > 1 and whole.startswith("0")) or len(whole) > 15 or before == "+" or sign == "+"
        if not plain_text and (before == "(") == bool(after) and not (before == "-" and sign):
            number = float(digits.replace(",", ""))
            places = len(digits.split(".")[1]) if "." in digits else 0
            if before in {"-", "("} or sign == "-":
                number = -number
            if percent:
                return round(number / 100, places + 6), "0" + ("." + "0" * places if places else "") + "%"
            shown = ("#,##0" if "," in digits or money else "0") + ("." + "0" * places if places else "")
            return (number if places else int(number)), (f'"{_CURRENCY[money]}"{shown}' if money else shown if "," in digits or places else "")
    if re.fullmatch(r"\d{4}-\d\d-\d\d", raw):
        try:
            day = date.fromisoformat(raw)
        except ValueError:
            return raw, ""
        return (day, DAY) if day.year >= 1900 else (raw, "")
    return raw[:MAX_CELL], ""


def _csv_rows(text: str) -> list[list[str]]:
    lines = [ln for ln in text.strip("\n").split("\n") if not re.match(r"\s*(?:```|#)", ln)]
    sample = "\n".join(lines[:20])
    delimiter = max(",;\t", key=sample.count)
    return [r for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter) if any(c.strip() for c in r)]


def sheets(text: str) -> list[tuple[str, list[list[str]], list[str]]]:
    """(name, rows, how each column is aligned) of every sheet: one for each table, named by the heading above it.
    Without a table the text is read as CSV."""
    text = clean(text)
    found = [(name, [[text_of(c).strip() for c in row] for row in t.rows], t.aligns) for name, t in tables(text)]
    if not found:
        rows = _csv_rows(text)
        if rows and max(len(r) for r in rows) > 1:
            name = next((b.text for b in blocks(text) if b.kind == "heading"), "")
            found = [(name, rows, [])]
    out: list[tuple[str, list[list[str]], list[str]]] = []
    used: set[str] = set()
    for i, (name, rows, aligns) in enumerate(found, 1):
        base = " ".join(re.sub(r"[\[\]:*?/\\]", " ", name).split()).strip("'")[:31].strip() or f"Sheet{i}"
        if base.lower() == "history":  # Excel keeps this one for itself
            base = "History 1"
        label, n = base, 1
        while label.lower() in used:
            n += 1
            label = f"{base[: 30 - len(str(n))]} {n}"
        used.add(label.lower())
        out.append((label, rows, aligns))
    return out


def spreadsheet(text: str, path: Path) -> list[str]:
    """Write the file. Returns formulas that were left as text because they reach outside it."""
    import xlsxwriter

    found = sheets(text)
    if not found:
        raise ValueError("a spreadsheet needs a Markdown table (or CSV rows) in `content`")
    if any(len(rows) > MAX_ROWS or max(len(r) for r in rows) > MAX_COLS for _name, rows, _aligns in found):
        raise ValueError("this is more than one sheet can hold")
    left: list[str] = []
    book = xlsxwriter.Workbook(str(path), {
        "strings_to_formulas": False, "strings_to_urls": False, "strings_to_numbers": False,
        "use_future_functions": True})  # STDEV.S and the like need a prefix in the file
    try:
        book.set_calc_mode("auto")
        looks: dict[tuple, Any] = {}

        def look(shown: str, align: str, bold: bool, head: bool) -> Any:
            key = (shown, align, bold, head)
            if key not in looks:
                props: dict[str, Any] = {"valign": "top"}
                if shown:
                    props["num_format"] = shown
                if align in {"center", "right"}:
                    props["align"] = align
                if bold or head:
                    props["bold"] = True
                if head:
                    props |= {"bg_color": "#EEF2F7", "bottom": 1, "text_wrap": True}
                looks[key] = book.add_format(props)
            return looks[key]

        for name, rows, aligns in found:
            ws = book.add_worksheet(name)
            head = rows[0]
            values = [[(c, "") for c in head], *([value_of(c) for c in row] for row in rows[1:])]
            calc = formulas.Sheet(lambda r, c, v=values: v[r][c][0] if r < len(v) and c < len(v[r]) else None)
            known: dict[tuple[int, int], str] = {}
            widest: dict[int, int] = {}  # results of formulas: a number that doesn't fit is shown as ####
            for y, row in enumerate(values):
                total = y > 0 and bool(row) and re.search(r"\btotals?\b|^sum$", str(row[0][0]).strip(), re.I) is not None
                for x, (value, shown) in enumerate(row):
                    align = aligns[x] if x < len(aligns) else ""
                    if y and isinstance(value, str) and value.startswith("=") and formulas.allowed(value):
                        result = calc.result(y, x)
                        shown = _result_look(values, y, x, result, known)
                        widest[x] = max(widest.get(x, 0), 10 if shown == DAY else 0 if result is None else len(f"{result:,.2f}") + 1)
                        ws.write_formula(y, x, value, look(shown, align, total, False), "" if result is None else round(result, 10))
                        continue
                    if y and isinstance(value, str) and value.startswith("=") and len(value) > 1:
                        left.append(value[:120])
                    style = look(shown, align, total, y == 0)
                    if isinstance(value, date):
                        ws.write_datetime(y, x, value, style)
                    elif isinstance(value, str):
                        ws.write_string(y, x, value, style)
                    else:
                        ws.write_number(y, x, value, style)
            for x in range(max(len(r) for r in rows)):
                longest = max((len(row[x]) for row in rows[:500] if x < len(row) and not row[x].startswith("=")), default=8)
                ws.set_column(x, x, min(60, max(9, longest + 3, widest.get(x, 0) + 3)))
            if len(rows) > 1:
                ws.freeze_panes(1, 0)
                ws.autofilter(0, 0, len(rows) - 1, len(head) - 1)
        book.set_properties({"title": title_of(text, path.name)[:250], "author": "", "comments": ""})
    except BaseException:
        book.fileclosed = 1  # nothing half written on the way out
        raise
    book.close()
    return left


_REF = re.compile(r"\$?[A-Za-z]{1,3}\$?\d{1,7}(?![\w(])")


def _formula_look(values: list[list[tuple[Any, str]]], y: int, x: int, known: dict[tuple[int, int], str], depth: int = 0) -> str:
    """How to show a formula's result: like the numbers typed in its column, else like the cells it is made from (money
    divided by a count stays money, money divided by money doesn't)."""
    if (y, x) in known:
        return known[(y, x)]
    known[(y, x)] = ""  # a formula that needs itself ends here
    column = [row[x] for row in values[1:] if x < len(row)]
    look = next((shown for value, shown in column if shown and not isinstance(value, str)), "")
    if not look and depth < 20:

        def looks(text: str) -> list[str]:
            out = []
            for ref in _REF.findall(text):
                r, c = formulas.cell(ref)
                if 0 < r < len(values) and c < len(values[r]):
                    value, shown = values[r][c]
                    out.append(_formula_look(values, r, c, known, depth + 1) if isinstance(value, str) and value.startswith("=") else shown)
            return [s for s in out if s]

        over, _, under = values[y][x][0].partition("/")
        top = looks(over)
        money = next((s for s in top if s.startswith('"')), "")
        look = ("" if any(s.startswith('"') for s in looks(under)) else money) if under else money or (top[0] if top else "")
    known[(y, x)] = look
    return look


def _result_look(values: list[list[tuple[Any, str]]], y: int, x: int, result: float | None, known: dict[tuple[int, int], str]) -> str:
    look = _formula_look(values, y, x, known)
    if look == DAY:  # a count of days, or the days between two of them, isn't a day itself
        formula = str(values[y][x][0])
        is_day = result >= 10_000 if result is not None else re.match(r"=(?:EDATE|EOMONTH|WORKDAY|DATE|MIN|MAX)\(", formula)
        look = DAY if is_day else ""
    if look != DAY and result is not None and result != int(result) and "." not in look and "%" not in look:
        look = (look or "0") + ".00"  # an average of whole numbers isn't one
    return look


# ----------------------------------------------------------------------------- slides
WIDE, HIGH = 12_192_000, 6_858_000  # 16:9
LINES = 13  # lines of text that fit one slide at the smallest size used
TABLE_ROWS = 11


def slides_of(text: str) -> list[dict[str, Any]]:
    """``{title, first, items: [Block], notes: [str]}`` for each slide. A heading of level 1 or 2 or a line of --- starts
    one; "Notes:" starts what only the speaker sees. What is too long for one slide goes on in the next."""
    out: list[dict[str, Any]] = []
    slide: dict[str, Any] | None = None
    noting = False
    for block in blocks(text):
        if block.kind == "rule":
            slide, noting = None, False
            continue
        if (block.kind == "heading" and block.level <= 2) or slide is None:
            is_title = block.kind == "heading" and block.level <= 2
            slide = {"title": block.runs if is_title else [], "first": is_title and block.level == 1 and not out, "items": [], "notes": []}
            out.append(slide)
            noting = False
            if is_title:
                continue
        said = block.text.strip()
        if block.kind in {"paragraph", "quote"} and re.match(r"(?:speaker )?notes?:", said, re.I):
            noting = True
            said = said.split(":", 1)[1].strip()
        if noting:
            slide["notes"].append(said)
        else:
            slide["items"].append(block)
    return [part for s in out for part in _split(s)]


def _lines(block: Block, wide: int) -> int:
    return sum(max(1, -(-len(ln) // max(20, wide - 4 * block.level))) for ln in block.text.split("\n"))


def _split(slide: dict[str, Any]) -> list[dict[str, Any]]:
    parts: list[list[Block]] = [[]]
    used, media = 0, 0
    for block in slide["items"]:
        if block.kind == "table":
            head, rows = block.rows[:1], block.rows[1:]
            for at in range(0, max(1, len(rows)), TABLE_ROWS):
                if media or at or used > 4:
                    parts.append([])
                    used = 0
                parts[-1].append(Block("table", rows=head + rows[at : at + TABLE_ROWS], aligns=block.aligns))
                media = 1
            continue
        need = 0 if block.kind == "image" else _lines(block, 48 if media else 95)
        if (block.kind == "image" and media) or (used and used + need > LINES):
            parts.append([])
            used, media = 0, 0
        media += block.kind == "image"
        used += need
        parts[-1].append(block)
    return [{**slide, "items": items, "notes": slide["notes"] if i == 0 else [], "more": i > 0} for i, items in enumerate(parts)]


def slides(text: str, path: Path, pictures: Pictures = no_pictures) -> int:
    """Write the file. Returns how many slides it has."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
    from pptx.util import Emu, Pt

    found = slides_of(text)
    if not found:
        raise ValueError("slides need some text: start each one with a `## heading`")
    deck = Presentation()
    ratio = WIDE / deck.slide_width
    deck.slide_width, deck.slide_height = Emu(WIDE), Emu(HIGH)
    for place in [deck.slide_master, *deck.slide_layouts]:  # the built-in template is made for 4:3
        for shape in place.placeholders:
            if shape._element.xpath("./p:spPr/a:xfrm"):
                shape.left, shape.width = Emu(int(shape.left * ratio)), Emu(int(shape.width * ratio))
    deck.core_properties.title = title_of(text, path.name)[:250]
    deck.core_properties.author = ""
    ink, accent = RGBColor(0x1C, 0x1F, 0x24), RGBColor(0x1A, 0x5F, 0xB4)
    side = Emu(int(WIDE * 0.055))
    full = WIDE - 2 * side

    def write(frame: Any, items: list[Block], size: float) -> None:
        frame.word_wrap = True
        for i, block in enumerate(items):
            p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            deep = min(block.level, 4) if block.kind == "item" else 0
            p.level = deep
            p.alignment = PP_ALIGN.LEFT
            p.space_after = Pt(size * 0.4)
            if block.kind == "item":
                _bullet(p, deep, block.number if block.ordered else "•", size)
            else:
                _bullet(p, 0, None, size)
            scale = 1.1 if block.kind == "heading" else 0.8 if block.kind == "code" else 1 - 0.07 * deep
            _slide_runs(p, block.runs, Pt(round(size * scale, 1)), ink, accent, bold=block.kind == "heading")

    for s in found:
        texts = [b for b in s["items"] if b.kind not in {"table", "image"}]
        table = next((b for b in s["items"] if b.kind == "table"), None)
        image = next((b for b in s["items"] if b.kind == "image"), None)
        data = None
        if image is not None:
            file = pictures(image.src)
            data = _picture(file) if file else None
            if data is None:
                texts.append(Block("paragraph", [Run(f"[picture: {image.text or image.src}]")]))
        title_page = s["first"] and not s.get("more") and table is None and data is None and len(texts) <= 3
        page = deck.slides.add_slide(deck.slide_layouts[0 if title_page else 1 if texts and s["title"] else 5 if s["title"] else 6])
        if s["title"]:
            title = page.shapes.title
            title.text_frame.clear()
            runs = [*s["title"], Run(" (continued)")] if s.get("more") else s["title"]
            title.left, title.width = side, Emu(full)
            title.top, title.height = (Emu(int(HIGH * 0.28)), Emu(int(HIGH * 0.26))) if title_page else (Emu(int(HIGH * 0.05)), Emu(int(HIGH * 0.13)))
            title.text_frame.vertical_anchor = MSO_ANCHOR.BOTTOM if title_page else MSO_ANCHOR.MIDDLE
            p = title.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            size = 44 if title_page else 30
            size = size if len(text_of(runs)) <= (45 if title_page else 65) else size * 0.72
            _slide_runs(p, runs, Pt(size), ink, accent, bold=True)
        if title_page:
            sub = page.placeholders[1]
            if texts:
                sub.left, sub.width, sub.top, sub.height = side, Emu(full), Emu(int(HIGH * 0.57)), Emu(int(HIGH * 0.25))
                write(sub.text_frame, texts, 22)
            else:
                sub._element.getparent().remove(sub._element)
        else:
            top = int(HIGH * (0.2 if s["title"] else 0.07))
            room = int(HIGH * 0.94) - top
            wide = full if data is None else int(full * 0.47)
            count = sum(_lines(b, 95 if data is None else 48) for b in texts)
            size = 22 if count <= 7 else 19 if count <= 10 else 16
            tall = room if table is None else min(int(room * 0.45), int(count * size * 1.75 * 12_700))
            if texts:
                box = page.placeholders[1] if s["title"] else page.shapes.add_textbox(side, Emu(top), Emu(wide), Emu(tall))
                box.left, box.top, box.width, box.height = side, Emu(top), Emu(wide), Emu(tall)
                write(box.text_frame, texts, size)
            if table is not None:
                at = top + (tall + int(HIGH * 0.02) if texts else 0)
                _slide_table(page, table, (side, at, full, int(HIGH * 0.94) - at), ink, accent)
            if data is not None and image is not None:
                left = side + (int(full * 0.53) if texts else 0)
                space = full - (left - side)
                shape = _shape(data)
                w = min(space, int(room / max(shape, 0.01)))
                pic = page.shapes.add_picture(data if isinstance(data, io.BytesIO) else str(data), Emu(left + (space - w) // 2),
                                              Emu(top + max(0, room - int(w * shape)) // 2), Emu(w))
                pic._element.nvPicPr.cNvPr.set("descr", image.text)
        if s["notes"]:
            page.notes_slide.notes_text_frame.text = "\n".join(n for n in s["notes"] if n)
    deck.save(str(path))
    return len(found)


def _bullet(p: Any, level: int, sign: str | int | None, size: float) -> None:
    """``sign``: the bullet, an ordered item's number, or None for text without one."""
    from lxml import etree
    from pptx.oxml.ns import qn

    props = p._p.get_or_add_pPr()
    step = int(size * 12_700 * 1.3)
    props.set("marL", str(step * (level + 1) if sign is not None else 0))
    props.set("indent", str(-step if sign is not None else 0))
    if sign is None:
        etree.SubElement(props, qn("a:buNone"))
    elif isinstance(sign, int):
        mark = etree.SubElement(props, qn("a:buAutoNum"))
        mark.set("type", "arabicPeriod")
        mark.set("startAt", str(max(1, sign)))
    else:
        etree.SubElement(props, qn("a:buChar")).set("char", sign)


def _slide_runs(p: Any, runs: list[Run], size: Any, ink: Any, accent: Any, *, bold: bool = False) -> None:
    for run in runs:
        for i, line in enumerate(run.text.split("\n")):
            if i:
                p.add_line_break()
            if not line:
                continue
            r = p.add_run()
            r.text = line
            r.font.size, r.font.bold, r.font.italic = size, bold or run.bold or None, run.italic or None
            r.font.color.rgb = ink
            if run.code:
                r.font.name = "Consolas"
            if href := _link(run.link):
                r.hyperlink.address = href
                r.font.color.rgb = accent


def _slide_table(page: Any, block: Block, place: tuple[int, int, int, int], ink: Any, accent: Any) -> None:
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Emu, Pt

    left, top, width, height = place
    cols = max(len(r) for r in block.rows)
    row_height = min(int(height / len(block.rows)), int(HIGH * 0.075))
    t = page.shapes.add_table(len(block.rows), cols, Emu(left), Emu(top), Emu(width), Emu(row_height * len(block.rows))).table
    longest = [max(4, min(40, max((len(text_of(r[x])) for r in block.rows if x < len(r)), default=4))) for x in range(cols)]
    size = Pt(16 if len(block.rows) <= 7 and cols <= 5 else 12)
    aligned = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}
    for x in range(cols):
        t.columns[x].width = Emu(int(width * longest[x] / sum(longest)))
    for y, row in enumerate(block.rows):
        for x in range(cols):
            c = t.cell(y, x)
            c.fill.solid()
            c.fill.fore_color.rgb = accent if y == 0 else RGBColor(0xF5, 0xF7, 0xFA) if y % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF)
            p = c.text_frame.paragraphs[0]
            if x < len(block.aligns) and block.aligns[x] in aligned:
                p.alignment = aligned[block.aligns[x]]
            if x < len(row):
                _slide_runs(p, row[x], size, RGBColor(0xFF, 0xFF, 0xFF) if y == 0 else ink, accent, bold=y == 0)
