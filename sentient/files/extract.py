"""Turn a file on disk into text the model can read.

Shared by chat attachments, the file_read tool, and memory import. Heavy
parsers are imported lazily so a missing optional package only disables that
format.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Any

from sentient.files import formulas

log = logging.getLogger(__name__)

TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".xml", ".html", ".htm",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".cpp", ".h", ".cs", ".go", ".rs", ".rb",
    ".php", ".sh", ".ps1", ".sql", ".ini", ".toml", ".cfg", ".log", ".ics", ".eml", ".srt", ".vtt",
}
MAX_UNPACKED = 300 * 1024 * 1024  # a small Word file can be made to unpack to gigabytes
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}


def is_text_like(path: Path) -> bool:
    return path.suffix.lower() in TEXT_SUFFIXES


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def checked_zip(path: Path) -> None:
    """A Word, Excel or PowerPoint file is a zip: one that unpacks to far more than a document holds is refused."""
    with zipfile.ZipFile(path) as zf:
        if sum(i.file_size for i in zf.infolist()) > MAX_UNPACKED:
            raise ValueError("this file unpacks to far more than a document holds")


def _plain(value: Any) -> str:
    """A cell as the sheet shows it, near enough: 18.0 is 18, and a day has no midnight."""
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.15g}"  # all the digits Excel keeps
    return str(value).removesuffix(" 00:00:00") if hasattr(value, "year") else str(value)


MAX_CELLS = 2_000_000  # looked at in one workbook, also empty ones: a tiny file can say its cells are a million rows apart
MAX_WIDTH = 1000


def _sheets_text(path: Path, max_chars: int) -> str:
    """Every sheet's cells, a line for each row; a formula without a saved result as the formula."""
    import openpyxl

    values = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    typed = openpyxl.load_workbook(str(path), read_only=True)
    lines: list[str] = []
    total = looked = 0
    try:
        for ws in values.worksheets:
            lines.append(f"[sheet {ws.title}]")
            width = min(ws.max_column, MAX_WIDTH) if ws.max_column else None
            for row, said in zip(ws.iter_rows(max_col=width, values_only=True),
                                 typed[ws.title].iter_rows(max_col=width, values_only=True), strict=False):
                looked += len(row) + 1
                if looked > MAX_CELLS:
                    return "\n".join([*lines, "[... this workbook goes on; the rest was not read ...]"])
                cells = [_plain((formulas.plain(b) or a) if a in (None, "") else a) for a, b in zip(row, said, strict=False)]
                line = " | ".join(cells).rstrip(" |")
                if line:
                    lines.append(line)
                    total += len(line)
                if total > max_chars:
                    return "\n".join(lines)
            if (ws.max_column or 0) > MAX_WIDTH:
                lines.append(f"[... only the first {MAX_WIDTH} columns were read ...]")
    finally:
        values.close()
        typed.close()
    return "\n".join(lines)


def _slides_text(path: Path) -> str:
    from pptx import Presentation

    lines: list[str] = []
    for i, slide in enumerate(Presentation(str(path)).slides, 1):
        lines.append(f"[slide {i}]")
        for shape in slide.shapes:
            if getattr(shape, "has_table", False) and shape.has_table:
                lines += [" | ".join(" ".join(c.text.split()) for c in row.cells) for row in shape.table.rows]
            elif shape.has_text_frame and shape.text_frame.text.strip():
                lines.append(shape.text_frame.text.strip())
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            said = slide.notes_slide.notes_text_frame.text.strip()
            if said:
                lines.append(f"[notes] {said}")
    return "\n".join(lines)


def _cells(row: Any) -> list[Any]:
    """A table row's cells, each once: python-docx gives a merged one for every column it covers."""
    cells = list(row.cells)
    return [c for i, c in enumerate(cells) if not i or c._tc is not cells[i - 1]._tc]


def _cell_text(cell: Any) -> str:
    """A cell on one line, with the tables inside it in reading order."""
    parts: list[str] = []
    for block in cell.iter_inner_content():
        parts += [_cell_text(c) for row in block.rows for c in _cells(row)] if hasattr(block, "rows") else [block.text]
    return " ".join(" ".join(parts).split())


def extract_text(path: Path, max_chars: int = 200_000) -> str:
    """Best-effort text extraction. Raises ValueError for unsupported formats."""
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        text = path.read_text(encoding="utf-8", errors="replace")
    elif suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        parts = []
        total = 0
        for i, page in enumerate(reader.pages):
            t = page.extract_text() or ""
            parts.append(f"[page {i + 1}]\n{t}")
            total += len(t)
            if total > max_chars:
                break
        text = "\n\n".join(parts)
    elif suffix == ".docx":
        import docx

        checked_zip(path)
        d = docx.Document(str(path))
        lines: list[str] = []
        for block in d.iter_inner_content():  # in reading order: forms and invoices keep their words in tables
            if hasattr(block, "rows"):
                for row in block.rows:
                    lines.append(" | ".join(_cell_text(c) for c in _cells(row)))
            else:
                lines.append(block.text)
        text = "\n".join(lines)
    elif suffix in {".xlsx", ".xlsm"}:
        checked_zip(path)
        text = _sheets_text(path, max_chars)
    elif suffix == ".pptx":
        checked_zip(path)
        text = _slides_text(path)
    else:
        raise ValueError(f"cannot read {suffix or 'this'} files as text")
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[... truncated ...]"
    return text
