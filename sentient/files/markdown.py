"""Markdown as blocks, for files made from it (#183): Word, slides and spreadsheets walk the blocks; web pages and PDFs
use the same parser's HTML. Raw HTML in the text is never passed on as HTML."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from markdown_it import MarkdownIt

# XML (Word, Excel, PowerPoint) can't hold these at all
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff\ud800-\udfff]")


def clean(text: str) -> str:
    return _CONTROL.sub("", (text or "").replace("\r\n", "\n").replace("\r", "\n"))


def parser() -> MarkdownIt:
    return MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])


@dataclass
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    strike: bool = False
    code: bool = False
    link: str = ""


@dataclass
class Block:
    """``kind``: heading, paragraph, item (of a list), quote, code, table, image or rule."""

    kind: str
    runs: list[Run] = field(default_factory=list)
    level: int = 0  # heading 1 to 6; list items and quotes: how deep, from 0
    ordered: bool = False
    number: int = 0  # an ordered item's number
    list_id: int = 0  # items of one list share it, so numbering can start over in the next
    rows: list[list[list[Run]]] = field(default_factory=list)  # table: rows of cells of runs, the header first
    aligns: list[str] = field(default_factory=list)  # table: "", "left", "center" or "right" for each column
    src: str = ""  # image

    @property
    def text(self) -> str:
        return text_of(self.runs)


def text_of(runs: list[Run]) -> str:
    return "".join(r.text for r in runs)


def _runs(token: Any) -> list[Run | Block]:
    """The runs of an inline token; an image comes as its own block."""
    out: list[Run | Block] = []
    bold = italic = strike = 0
    link = ""
    for t in token.children or []:
        match t.type:
            case "strong_open":
                bold += 1
            case "strong_close":
                bold -= 1
            case "em_open":
                italic += 1
            case "em_close":
                italic -= 1
            case "s_open":
                strike += 1
            case "s_close":
                strike -= 1
            case "link_open":
                link = str(t.attrGet("href") or "")
            case "link_close":
                link = ""
            case "image":
                out.append(Block("image", [Run(t.content)], src=str(t.attrGet("src") or "")))
            case "softbreak":
                out.append(Run(" ", bold > 0, italic > 0, strike > 0, link=link))
            case "hardbreak":
                out.append(Run("\n", bold > 0, italic > 0, strike > 0, link=link))
            case _:
                if t.content:
                    out.append(Run(t.content, bold > 0, italic > 0, strike > 0, t.type == "code_inline", link))
    return out


def blocks(text: str) -> list[Block]:
    return list(_blocks(clean(text)))


def _blocks(text: str) -> Iterator[Block]:
    lists: list[dict[str, int | bool]] = []  # the lists we are in, the innermost last
    quotes = 0
    heading = 0
    seen = 0
    fresh = False  # the next paragraph starts a list item (later ones in it go on without a bullet)
    table: Block | None = None
    for t in parser().parse(text):
        if t.type in {"bullet_list_open", "ordered_list_open"}:
            seen += 1
            start = int(t.attrGet("start") or 1) if t.type == "ordered_list_open" else 0
            lists.append({"ordered": t.type == "ordered_list_open", "number": start - 1, "id": seen})
        elif t.type in {"bullet_list_close", "ordered_list_close"}:
            lists.pop()
        elif t.type == "list_item_open":
            lists[-1]["number"] += 1
            fresh = True
        elif t.type == "blockquote_open":
            quotes += 1
        elif t.type == "blockquote_close":
            quotes -= 1
        elif t.type == "heading_open":
            heading = int(t.tag[1:])
        elif t.type == "heading_close":
            heading = 0
        elif t.type == "table_open":
            table = Block("table")
        elif t.type == "tr_open" and table is not None:
            table.rows.append([])
        elif t.type in {"th_open", "td_open"} and table is not None:
            if len(table.rows) == 1:
                table.aligns.append(str(t.attrGet("style") or "").removeprefix("text-align:"))
        elif t.type == "table_close" and table is not None:
            yield table
            table = None
        elif t.type == "hr":
            yield Block("rule")
        elif t.type in {"fence", "code_block"}:
            yield Block("code", [Run(t.content.rstrip("\n"), code=True)])
        elif t.type == "inline":
            parts = _runs(t)
            if table is not None:
                table.rows[-1].append([p if isinstance(p, Run) else Run(p.text) for p in parts])
                continue
            group: list[Run] = []
            for part in [*parts, None]:
                if isinstance(part, Run):
                    group.append(part)
                    continue
                if text_of(group).strip():
                    if heading:
                        yield Block("heading", group, level=heading)
                    elif lists:
                        top = lists[-1]
                        yield Block("item" if fresh else "paragraph", group, level=len(lists) - 1, ordered=bool(top["ordered"]),
                                    number=int(top["number"]), list_id=int(top["id"]))
                        fresh = False
                    elif quotes:
                        yield Block("quote", group, level=quotes - 1)
                    else:
                        yield Block("paragraph", group)
                group = []
                if part is not None:
                    yield part


def tables(text: str) -> list[tuple[str, Block]]:
    """Every table with the heading it is under ("" without one)."""
    out: list[tuple[str, Block]] = []
    name = ""
    for block in blocks(text):
        if block.kind == "heading":
            name = block.text.strip()
        elif block.kind == "table":
            out.append((name, block))
    return out
