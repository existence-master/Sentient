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

        with zipfile.ZipFile(path) as zf:
            if sum(i.file_size for i in zf.infolist()) > MAX_UNPACKED:
                raise ValueError("this Word file unpacks to far more than a document holds")
        d = docx.Document(str(path))
        lines: list[str] = []
        for block in d.iter_inner_content():  # in reading order: forms and invoices keep their words in tables
            if hasattr(block, "rows"):
                for row in block.rows:
                    lines.append(" | ".join(_cell_text(c) for c in _cells(row)))
            else:
                lines.append(block.text)
        text = "\n".join(lines)
    else:
        raise ValueError(f"cannot read {suffix or 'this'} files as text")
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[... truncated ...]"
    return text
