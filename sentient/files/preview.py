"""What a file looks like, for the window's preview (#183).

Word files, spreadsheets and slides become a plain web page here, so the window needs no viewer for each. The page is made
from text only (everything in the file is escaped) and holds no script; the window shows it in a frame that can't run any.
A file's own web page is shown the same way. PDFs and pictures are drawn by the window from the file itself.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import re
from pathlib import Path
from typing import Any

from sentient.files import documents, formulas
from sentient.files.extract import IMAGE_SUFFIXES, TEXT_SUFFIXES, checked_zip

MAX_ROWS, MAX_COLS, MAX_SHEETS, MAX_SLIDES, MAX_BLOCKS = 300, 40, 20, 100, 3000
MAX_TEXT = 400_000
MAX_PAGE = 8_000_000  # characters of a web page shown
MAX_PICTURES = 12 * 1024 * 1024  # pictures shown from one document, all together
PICTURE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/bmp", "image/webp"}

SHEET_STYLE = """
body{max-width:none;padding:16px;font-size:13px}h2{font-size:14px;margin:18px 0 8px}h2:first-child{margin-top:0}
.wrap{overflow-x:auto}table{width:auto;font-variant-numeric:tabular-nums}
th,td{padding:4px 9px;white-space:pre-wrap;max-width:380px}
thead th,tbody th{background:#f1f4f8;color:#7a828e;font-weight:400;text-align:center;font-size:11px}
.n{text-align:right}.b{font-weight:600}.f{font-family:Consolas,Menlo,monospace;color:#4c5562}.note{color:#7a828e}
"""
SLIDE_STYLE = """
body{max-width:none;padding:16px;background:#e9ecf0}
.slide{position:relative;margin:0 auto 16px;max-width:900px;background:#fff;overflow:hidden;container-type:inline-size;
 box-shadow:0 1px 4px rgba(0,0,0,.18)}
.box{position:absolute;display:flex;flex-direction:column;line-height:1.2}
.box p{margin:0 0 .35em;white-space:pre-wrap}.box table{height:100%;font-size:1em}.box td{padding:.3em .5em}
.box img{width:100%;height:100%;object-fit:contain}
.notes{max-width:900px;margin:-8px auto 20px;color:#4c5562;font-size:13px;white-space:pre-wrap}
"""


def _page(body: str, style: str = "") -> str:
    # the frame forbids scripts already; this also keeps the page from loading anything
    csp = "default-src 'none'; style-src 'unsafe-inline'; img-src data:"
    return (
        f'<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="{csp}">'
        f'<base target="_blank"><style>{documents.STYLE}{style}</style></head><body>{body}</body></html>'
    )


def _e(text: Any) -> str:
    return html.escape(str(text if text is not None else ""))


def preview(path: Path, suffix: str = "") -> dict[str, Any]:
    """``{kind, html?, text?, note?}``. ``kind``: "page" (``html``), "text" (``text``), "pdf", "image" or "none".
    ``suffix``: the kind of a kept copy, whose own name has none."""
    suffix = (suffix or path.suffix).lower()
    if suffix == ".pdf":
        return {"kind": "pdf"}
    if suffix in IMAGE_SUFFIXES:
        return {"kind": "image"}
    makers = {".docx": _word, ".xlsx": _workbook, ".xlsm": _workbook, ".pptx": _deck}
    if suffix in makers:
        try:
            body, style, note = makers[suffix](path)
        except Exception:  # each library raises its own kinds for a damaged file
            return {"kind": "none", "note": "This file couldn't be read. It may be damaged or locked with a password."}
        return {"kind": "page", "html": _page(body, style), "note": note}
    if suffix in {".html", ".htm"}:
        text = _start(path, MAX_PAGE)
        page = re.sub(r"(<head\b[^>]*>)", r'\1<base target="_blank">', text, count=1, flags=re.I)  # a link opens in the browser
        return {"kind": "page", "html": page,
                "note": "Scripts don't run here. Open the page in your browser to use it." if re.search(r"<script\b", text, re.I) else None}
    if suffix in {".md", ".markdown"}:
        return {"kind": "page", "html": _page(documents.body_html(_start(path, MAX_TEXT))), "note": _cut(path, MAX_TEXT)}
    if suffix in {".csv", ".tsv"}:
        text = _start(path, MAX_TEXT)
        rows = list(csv.reader(io.StringIO(text), delimiter="\t" if suffix == ".tsv" else max(",;\t", key=text[:4000].count)))
        body, cut = _grid([[(c, "n" if _numeric(c) else "") for c in r] for r in rows[: MAX_ROWS + 1]])
        return {"kind": "page", "html": _page(body, SHEET_STYLE), "note": cut or _cut(path, MAX_TEXT)}
    if suffix in TEXT_SUFFIXES:
        return {"kind": "text", "text": _start(path, MAX_TEXT), "note": _cut(path, MAX_TEXT)}
    return {"kind": "none", "note": "There is no preview for this kind of file."}


def _start(path: Path, count: int) -> str:
    with path.open(encoding="utf-8", errors="replace") as f:
        return f.read(count)


def _cut(path: Path, count: int) -> str | None:
    return "Only the start of the file is shown." if path.stat().st_size > count * 4 or len(_start(path, count + 1)) > count else None


def _numeric(text: str) -> bool:
    return isinstance(documents.value_of(text)[0], int | float)


class _Pictures:
    """The pictures of one document as data addresses, up to a size for all of them."""

    def __init__(self) -> None:
        self.left = MAX_PICTURES

    def tag(self, blob: bytes, mime: str, alt: str = "") -> str:
        if mime not in PICTURE_TYPES or len(blob) > self.left:
            return f"<p>[picture{': ' + _e(alt) if alt else ''}]</p>"
        self.left -= len(blob)
        return f'<img alt="{_e(alt)}" src="data:{mime};base64,{base64.b64encode(blob).decode()}">'


# ----------------------------------------------------------------------------- Word
def _word(path: Path) -> tuple[str, str, str | None]:
    import docx

    checked_zip(path)
    d = docx.Document(str(path))
    pictures = _Pictures()
    out: list[str] = []
    in_list = ""
    counts: dict[str, int] = {}
    note = None
    for i, block in enumerate(d.iter_inner_content()):
        if i >= MAX_BLOCKS:
            note = "Only the start of the document is shown."
            break
        style = (block.style.name or "") if block.style is not None else ""
        kind = ""
        if not hasattr(block, "rows"):
            numbered = block._p.pPr is not None and block._p.pPr.numPr is not None
            if style.startswith("List Number"):
                kind = "ol"
            elif style.startswith("List Bullet") or (numbered and not style.startswith("Heading")):
                kind = "ul"
        number = _num_id(block) if kind == "ol" else ""
        if in_list and in_list != kind + number:
            out.append(f"</{in_list[:2]}>")
            in_list = ""
        if kind and not in_list:
            out.append(f"<{kind}>")
            in_list = kind + number
        if hasattr(block, "rows"):
            out.append(_word_table(block))
            continue
        body = _word_line(block, pictures)
        level = re.match(r"Heading ([1-6])$", style)
        deep = re.search(r" ([2-5])$", style)
        tag = "h1" if style == "Title" else f"h{level[1]}" if level else "blockquote" if "Quote" in style else "li" if kind else "p"
        if body or tag == "p":
            indent = f' style="margin-left:{(int(deep[1]) - 1) * 24}px"' if kind and deep else ""
            align = _aligned(block)
            count = ""
            if kind == "ol":  # a list goes on with its own number after the list inside it
                counts[number] = counts[number] + 1 if number in counts else _first_number(d, number)
                count = f' value="{counts[number]}"'
            out.append(f"<{tag}{count}{indent or align}>{body or '&nbsp;'}</{tag}>")
    if in_list:
        out.append(f"</{in_list[:2]}>")
    return "\n".join(out), "", note


def _num_id(p: Any) -> str:
    ppr = p._p.pPr
    return str(ppr.numPr.numId.val) if ppr is not None and ppr.numPr is not None and ppr.numPr.numId is not None else ""


def _first_number(d: Any, num_id: str) -> int:
    try:
        found = d.part.numbering_part.element.xpath(f'./w:num[@w:numId="{int(num_id)}"]//w:startOverride/@w:val')
        return int(found[0]) if found else 1
    except (ValueError, KeyError, NotImplementedError):
        return 1


def _aligned(p: Any) -> str:
    name = {1: "center", 2: "right"}.get(int(p.alignment)) if p.alignment is not None else None
    return f' style="text-align:{name}"' if name else ""


def _word_line(p: Any, pictures: _Pictures) -> str:
    out: list[str] = []
    for part in p.iter_inner_content():
        runs = part.runs if hasattr(part, "runs") else [part]
        for r in runs:
            text = _e(r.text).replace("\n", "<br>")
            if r.font.name in {"Consolas", "Courier New"}:
                text = f"<code>{text}</code>" if text else ""
            for on, tag in ((r.bold, "strong"), (r.italic, "em"), (r.font.strike, "s"), (r.underline, "u")):
                if on and text:
                    text = f"<{tag}>{text}</{tag}>"
            for rid in r._r.xpath(".//a:blip/@r:embed"):
                image = p.part.related_parts.get(rid)
                if image is not None:
                    text += pictures.tag(image.blob, image.content_type)
            out.append(text)
    return "".join(out)


def _word_table(t: Any) -> str:
    nothing = _Pictures()
    nothing.left = 0
    rows = []
    for row in list(t.rows)[:MAX_ROWS]:
        cells, last = [], None
        for c in row.cells:
            if c._tc is not last:  # a merged cell comes once for every column it covers
                cells.append(f"<td{_aligned(c.paragraphs[0]) if c.paragraphs else ''}>" + "<br>".join(_word_line(p, nothing) for p in c.paragraphs) + "</td>")
            last = c._tc
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table>{''.join(rows)}</table>"


# ----------------------------------------------------------------------------- spreadsheet
def _workbook(path: Path) -> tuple[str, str, str | None]:
    import openpyxl

    checked_zip(path)
    out: list[str] = []
    note = None
    with path.open("rb") as one, path.open("rb") as two:  # by its name it refuses a kept version, which has no ending
        values = openpyxl.load_workbook(one, read_only=True, data_only=True)
        said = openpyxl.load_workbook(two, read_only=True)
        for ws in [s for s in values.worksheets if s.sheet_state == "visible"][:MAX_SHEETS]:
            grid = []
            limit = {"max_row": MAX_ROWS + 1, "max_col": MAX_COLS + 1}
            for row, typed in zip(ws.iter_rows(**limit), said[ws.title].iter_rows(**limit), strict=False):
                grid.append([_cell(a, b) for a, b in zip(row, typed, strict=False)])
            while grid and not any(text for text, _kind in grid[-1]):
                grid.pop()
            body, cut = _grid(grid, letters=True)
            if cut is None and ((ws.max_row or 0) > MAX_ROWS or (ws.max_column or 0) > MAX_COLS):  # it says it goes on there
                cut = CUT
                body = body if grid else f'<p class="note">The first {MAX_ROWS} rows and {MAX_COLS} columns are empty.</p>'
            note = note or cut
            out.append(f"<h2>{_e(ws.title)}</h2>{body}")
    return "".join(out), SHEET_STYLE, note


def _cell(value: Any, typed: Any) -> tuple[str, str]:
    kind = "b " if getattr(getattr(value, "font", None), "b", False) else ""
    v = value.value
    if v is None or v == "":
        formula = formulas.plain(typed.value)
        return (formula, "f") if formula else ("", "")
    if isinstance(v, bool):
        return str(v).upper(), kind
    if isinstance(v, int | float):
        return shown(v, str(value.number_format or "")), kind + "n"
    if hasattr(v, "isoformat"):
        text = v.isoformat(sep=" ", timespec="minutes") if hasattr(v, "hour") and hasattr(v, "year") else v.isoformat()
        return text.removesuffix(" 00:00"), kind
    return str(v), kind


def shown(value: float, code: str) -> str:
    """A number the way its format says: the decimals, the thousands, a currency sign and percent."""
    code = code.split(";")[0]
    if code in {"", "General"} or not re.search(r"[0#]", code):
        return f"{value:,.10g}".replace(",", "") if isinstance(value, float) else str(value)
    percent = "%" in code
    decimals = re.search(r"\.([0#]+)", code)
    places = len(decimals[1]) if decimals else 0
    text = f"{abs(value) * (100 if percent else 1):{',' if ',' in code else ''}.{places}f}"
    before = re.match(r'(?:"([^"]*)"|\[\$([^\]-]*)[^\]]*\]|([$€£₹¥]))', code)
    sign = next((g for g in before.groups() if g), "") if before else ""
    return ("-" if value < 0 else "") + sign + text + ("%" if percent else "")


CUT = f"Only the first {MAX_ROWS} rows and {MAX_COLS} columns are shown."


def _grid(rows: list[list[tuple[str, str]]], *, letters: bool = False) -> tuple[str, str | None]:
    """The table of a sheet and a note when rows or columns are left out."""
    if not rows:
        return '<p class="note">This sheet is empty.</p>', None
    cols = max((x + 1 for row in rows for x, (text, _kind) in enumerate(row) if text), default=1)
    cut = len(rows) > MAX_ROWS or cols > MAX_COLS
    cols = min(cols, MAX_COLS)
    head = "".join(f"<th>{_letter(x)}</th>" for x in range(cols))
    body = "".join(
        f"<tr>{f'<th>{y}</th>' if letters else ''}"
        + "".join(f'<td class="{kind.strip()}">{_e(text[:2000])}</td>' if kind.strip() else f"<td>{_e(text[:2000])}</td>"
                  for text, kind in (row + [("", "")] * cols)[:cols])
        + "</tr>"
        for y, row in enumerate(rows[:MAX_ROWS], 1)
    )
    top = f"<thead><tr><th></th>{head}</tr></thead>" if letters else ""
    return (f'<div class="wrap"><table>{top}<tbody>{body}</tbody></table></div>',
            CUT if cut else None)


def _letter(x: int) -> str:
    text = ""
    x += 1
    while x:
        x, rest = divmod(x - 1, 26)
        text = chr(65 + rest) + text
    return text


# ----------------------------------------------------------------------------- slides
def _deck(path: Path) -> tuple[str, str, str | None]:
    from pptx import Presentation

    checked_zip(path)
    deck = Presentation(str(path))
    wide, high = int(deck.slide_width or documents.WIDE), int(deck.slide_height or documents.HIGH)
    pictures = _Pictures()
    out: list[str] = []
    slides = list(deck.slides)
    for slide in slides[:MAX_SLIDES]:
        boxes = "".join(_shape(s, wide, high, pictures) for s in slide.shapes)
        out.append(f'<div class="slide" style="aspect-ratio:{wide}/{high}">{boxes}</div>')
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            said = slide.notes_slide.notes_text_frame.text.strip()
            if said:
                out.append(f'<div class="notes">Notes: {_e(said)}</div>')
    note = f"Only the first {MAX_SLIDES} slides are shown." if len(slides) > MAX_SLIDES else None
    return "".join(out), SLIDE_STYLE, note


def _shape(s: Any, wide: int, high: int, pictures: _Pictures) -> str:
    if None in (s.left, s.top, s.width, s.height):
        return ""
    place = f"left:{s.left / wide:.2%};top:{s.top / high:.2%};width:{s.width / wide:.2%};height:{s.height / high:.2%}"
    unit = wide / 12_700 / 100  # points in one hundredth of the slide's width

    def lines(frame: Any, default: float) -> str:
        parts = []
        for p in frame.paragraphs:
            size = next((r.font.size.pt for r in p.runs if r.font.size), default)
            body = "".join(_slide_run(r) for r in p.runs) or "&nbsp;"
            props = p._p.pPr
            auto = props.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buAutoNum") if props is not None else None
            char = props.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") if props is not None else None
            sign = f"{auto.get('startAt', '1')}. " if auto is not None else f"{char.get('char')} " if char is not None else ""
            align = {2: "center", 3: "right"}.get(int(p.alignment or 0), "left")
            parts.append(f'<p style="font-size:{size / unit:.2f}cqw;text-align:{align};margin-left:{p.level * 1.6 / unit * 10:.2f}cqw">{_e(sign)}{body}</p>')
        return "".join(parts)

    if getattr(s, "has_table", False) and s.has_table:
        rows = []
        for y, row in enumerate(s.table.rows):
            look = ' style="background:#1a5fb4;color:#fff"' if y == 0 else ""
            rows.append(f"<tr{look}>{''.join(f'<td>{lines(c.text_frame, 14)}</td>' for c in row.cells)}</tr>")
        return f'<div class="box" style="{place}"><table>{"".join(rows)}</table></div>'
    if hasattr(s, "image"):
        try:
            return f'<div class="box" style="{place}">{pictures.tag(s.image.blob, s.image.content_type)}</div>'
        except (KeyError, ValueError, AttributeError):  # a linked picture isn't in the file
            return ""
    if getattr(s, "has_text_frame", False) and s.text_frame.text.strip():
        name = str(s.placeholder_format.type) if s.is_placeholder else ""
        title = "TITLE" in name and "SUBTITLE" not in name
        middle = {3: "center", 4: "flex-end"}.get(int(s.text_frame.vertical_anchor or 0), "flex-start")
        return f'<div class="box" style="{place};justify-content:{middle}">{lines(s.text_frame, 32 if title else 20)}</div>'
    return ""


def _slide_run(r: Any) -> str:
    text = _e(r.text)
    if r.font.name == "Consolas":
        text = f"<code>{text}</code>"
    for on, tag in ((r.font.bold, "strong"), (r.font.italic, "em")):
        if on:
            text = f"<{tag}>{text}</{tag}>"
    return text
