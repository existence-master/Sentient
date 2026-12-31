"""Finished files from Markdown, their previews and their earlier versions (#183)."""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from datetime import date

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sentient import paths
from sentient.app import SentientApp
from sentient.files import documents, formulas, preview
from sentient.files.extract import extract_text
from sentient.files.markdown import blocks
from sentient.gateway.app import create_app
from sentient.snapshots.service import NotKept
from sentient.tools.base import ToolContext
from sentient.tools.builtin import files_tool
from tests.conftest import FakeProvider

PLAN = """# Garden plan

For **Maya**, see the [guide](https://example.com/g) and [this](file:///c:/x).

1. Clear the beds
2. Add compost
   - two bags
3. Plant

Later:

1. Water

| Plant | Cost |
|:--|--:|
| Tomato | $18.00 |

![Sun](outputs/sun.webp)

<script>alert(1)</script>
"""


@pytest.fixture
async def app(config):
    core = SentientApp(config, llm=FakeProvider(), enable_background=False)
    await core.start()
    yield core
    await core.stop()


def ctx(app) -> ToolContext:
    return app.agent.tool_context("chat-1", "desktop")


def picture(name: str) -> None:
    p = paths.files_dir() / name
    p.parent.mkdir(parents=True, exist_ok=True)
    out = io.BytesIO()
    Image.new("RGB", (60, 30), "green").save(out, "WEBP")
    p.write_bytes(out.getvalue())


async def make(app, name, content):
    return await files_tool.document_create.fn(ctx(app), name=name, content=content)


# ------------------------------------------------------------------ Word
async def test_a_word_document_has_the_text_tables_pictures_and_lists_that_start_over(app):
    import docx

    picture("outputs/sun.webp")
    res = await make(app, "plan.docx", PLAN)
    assert res["saved"] == "plan.docx" and res["kind"] == "Word document"
    d = docx.Document(res["path"])
    assert [p.text for p in d.paragraphs if p.style.name in {"Title", "List Number", "List Bullet 2"}] == [
        "Garden plan", "Clear the beds", "Add compost", "two bags", "Plant", "Water"]
    numbered = [p._p.pPr.numPr.numId.val for p in d.paragraphs if p.style.name == "List Number"]
    assert numbered[0] == numbered[1] == numbered[2] != numbered[3]
    assert [c.text for c in d.tables[0].rows[1].cells] == ["Tomato", "$18.00"]
    assert len(d.inline_shapes) == 1  # a WebP picture, which Word can't hold, was changed to PNG
    links = [r.target_ref for r in d.part.rels.values() if r.is_external]
    assert links == ["https://example.com/g"]  # an address of a file on the computer isn't a link


async def test_the_preview_of_a_word_document_counts_on_after_a_list_inside_the_list(app):
    await make(app, "plan.docx", PLAN)
    page = preview.preview(paths.files_dir() / "plan.docx")["html"]
    assert '<li value="3">Plant</li>' in page and '<li value="1">Water</li>' in page
    assert "<script>" not in page and "&lt;script&gt;" in page


# ------------------------------------------------------------------ spreadsheet
SHEET = """## Costs
| Item | Count | Price | Total |
|---|---|---|---|
| Tomato | 6 | $3.00 | =B2*C2 |
| Compost | 1,200 | $4.50 | =B3*C3 |
| Phone | 0041791234567 |  | =HYPERLINK("https://x.example") |
| Total | =SUM(B2:B3) |  | =SUM(D2:D3) |

## Days/when
| Day |
|---|
| 2027-04-01 |
"""


async def test_a_spreadsheet_saves_numbers_dates_and_formulas_with_their_results(app):
    import openpyxl

    res = await make(app, "costs.xlsx", SHEET)
    assert "HYPERLINK" in res["note"]
    said = openpyxl.load_workbook(res["path"])
    seen = openpyxl.load_workbook(res["path"], data_only=True)
    assert said.sheetnames == ["Costs", "Days when"]
    ws, values = said["Costs"], seen["Costs"]
    assert ws["D5"].value == "=SUM(D2:D3)" and values["D5"].value == 5418
    assert ws["D2"].number_format == '"$"#,##0.00' and values["B3"].value == 1200
    assert ws["B4"].value == "0041791234567"  # an id or phone number keeps its zeros
    assert ws["D4"].data_type == "s"  # what reaches outside the file stays text
    assert seen["Days when"]["A2"].value.isoformat()[:10] == "2027-04-01"
    page = preview.preview(paths.files_dir() / "costs.xlsx")["html"]
    assert "$5,418.00" in page and "1,206" in page
    assert "Total | 1206 |  | 5418" in extract_text(paths.files_dir() / "costs.xlsx")


MIXED = """
| Day | Score | Out |
|---|---|---|
| 2027-04-01 | 2 | =stdev.s(B2:B3) |
| 2027-04-11 | 4 | =ROUND(B2*1,5; 0) & "a;b" |
| =MAX(A2:A3) | =SUM(B2;B3) | =COUNT(A2:A3) |
| =A2+30 | =A3-A2 | =EDATE(A2;1) |
"""


async def test_formulas_are_saved_the_way_excel_reads_them(app):
    import openpyxl

    path = (await make(app, "m.xlsx", MIXED))["path"]
    ws, values = openpyxl.load_workbook(path)["Sheet1"], openpyxl.load_workbook(path, data_only=True)["Sheet1"]
    assert ws["C2"].value == "=_xlfn.STDEV.S(B2:B3)"  # without the prefix Excel shows #NAME?
    assert ws["C3"].value == '=ROUND(B2*1.5, 0) & "a;b"'  # semicolons make Excel call the file damaged
    assert ws["B4"].value == "=SUM(B2,B3)" and values["B4"].value == 6
    # dates count as the numbers they are, and only a day looks like one
    assert values["A4"].value.isoformat()[:10] == "2027-04-11" and values["A5"].value.isoformat()[:10] == "2027-05-01"
    assert values["C4"].value == 2 and values["B5"].value == 10
    assert ws["C5"].number_format == "yyyy-mm-dd" and ws["B5"].number_format == "General"
    assert ws.column_dimensions["C"].width >= 12  # a day fits, or Excel shows ####
    for shown in (preview.preview(paths.files_dir() / "m.xlsx")["html"], extract_text(paths.files_dir() / "m.xlsx")):
        assert "=STDEV.S(B2:B3)" in shown and "_xlfn" not in shown


async def test_old_days_and_results_too_large_for_a_cell(app):
    import openpyxl

    path = (await make(app, "o.xlsx", "| Day | Next | Huge |\n|--|--|--|\n| 1920-01-01 | =A2 | =10^64*10^64*10^64*10^64*10^64 |\n"
                                      "| 2027-04-01 | =A2+1 | =A3-A2 |"))["path"]
    ws, values = openpyxl.load_workbook(path)["Sheet1"], openpyxl.load_workbook(path, data_only=True)["Sheet1"]
    assert values["B2"].value.isoformat()[:10] == "1920-01-01" and values["B3"].value.isoformat()[:10] == "1920-01-02"
    assert ws["C2"].value.startswith("=10^64") and not values["C2"].value
    assert values["C3"].value == 39172 and ws["C3"].number_format == "General"


@pytest.mark.parametrize(("text", "day"), [
    ("=A1", True), ("=A1+30", True), ("=30+A1", True), ("=A2-A1", False), ("=A2-A1+A1", True), ("=(A1+7)", True), ("=A1*2", False),
    ("=TODAY()-7", True), ("=TODAY()-A1", False), ("=MAX(A1:A2)", True), ("=COUNT(A1:A2)", False), ("=IF(A1>A2, 1, 0)", False),
    ("=IF(A1>A2; A1; A2)", True), ("=B1", True), ("=B2+1", False), ("=YEAR(A1)", False), ("=C9", False), ('="A1"', False), ("=((", False),
    ("=A1+7*2", True), ("=7*2+A1", True), ("=A1*2+7", False), ("=MAX(0, A1)", True), ('=IF(A1>A2, "", A2)', True), ("=IFERROR(B2, A1)", True),
    ("=A1&A2", False), ("=" + "(" * 480 + "A1" + ")" * 480, False),
])
def test_which_formulas_give_a_day(text, day):
    cells = {(0, 0): date(2027, 4, 1), (1, 0): date(2027, 5, 1), (0, 1): "=A2+1", (1, 1): "=B1-A1", (0, 2): text, (8, 2): "=C9"}
    assert formulas.Sheet(lambda r, c: cells.get((r, c))).is_day(0, 2) is day


def test_cells_far_apart_dont_hold_up_reading(tmp_path):
    import openpyxl

    book = openpyxl.Workbook()
    book.active["A1"], book.active["XFD1048576"], book.active["B1"] = "here", "far", 123456789.12
    book.save(tmp_path / "far.xlsx")
    began = time.monotonic()
    text = extract_text(tmp_path / "far.xlsx")
    assert "here | 123456789.12" in text and "the rest was not read" in text and time.monotonic() - began < 20
    book = openpyxl.Workbook()
    book.active["A302"] = "low"
    book.save(tmp_path / "low.xlsx")
    shown = preview.preview(tmp_path / "low.xlsx")
    assert "Only the first" in shown["note"] and "This sheet is empty" not in shown["html"]


def test_a_date_is_the_number_excel_keeps():
    from datetime import date

    assert [formulas.serial(d) for d in (date(1900, 1, 1), date(1900, 2, 28), date(1900, 3, 1), date(2027, 4, 1))] == [1, 59, 61, 46478]


def test_only_what_is_outside_quotes_is_tidied():
    assert formulas.tidy("=sum(A2,3;4)") == "=SUM(A2,3,4)"
    assert formulas.tidy("=if(A1>1,5;\"a;b, c(\";'My; sheet'!A1)") == "=IF(A1>1.5,\"a;b, c(\",'My; sheet'!A1)"
    assert formulas.tidy("=SUM(1,5)") == "=SUM(1,5)"


async def test_csv_makes_a_spreadsheet_and_plain_text_does_not(app):
    res = await make(app, "a.xlsx", "name,age\nAda,36\nBob,41")
    assert "Ada | 36" in extract_text(paths.files_dir() / res["saved"])
    assert "table" in (await make(app, "b.xlsx", "Just a sentence."))["error"]
    assert not (paths.files_dir() / "b.xlsx").exists()


@pytest.mark.parametrize(("text", "result"), [
    ("=A1+A2*2", 7.0), ("=(A1+A2)/2", 2.0), ("=SUM(A1:A3)", 4.0), ("=AVERAGE(A1:A2)", 2.0), ("=A1^2-1", 0.0), ("=10%*A2", 0.3),
    ("=MAX(A1,A2)-MIN(A1;A2)", 2.0), ("=A2/0", None), ("=VLOOKUP(A1,A1:A2,1)", None), ("=B1", None), ("=A3+1", None), ("=Other!A1", None),
])
def test_the_result_of_a_simple_formula(text, result):
    cells = {(0, 0): 1, (1, 0): 3, (2, 0): "text", (0, 1): text}
    assert formulas.Sheet(lambda r, c: cells.get((r, c))).result(0, 1) == (None if result is None else pytest.approx(result))


@pytest.mark.parametrize("text", ["=cmd|'/C calc'!A0", '=WEBSERVICE("http://x")', "=[other.xlsx]Sheet1!A1", '=IMPORTXML("http://x","//a")'])
def test_a_formula_that_reaches_outside_the_file_is_not_written(text):
    assert not formulas.allowed(text)


def test_a_cell_keeps_what_was_written():
    assert documents.value_of("-$1,250.50") == (-1250.5, '"$"#,##0.00')
    assert documents.value_of("12.5%") == (0.125, "0.0%")
    for text in ("007", "1234567890123456", "+41 79", "3-4", "1.2.3", "2027-13-01", ""):
        assert documents.value_of(text) == (text, "")


# ------------------------------------------------------------------ slides
async def test_slides_start_at_headings_and_go_on_when_they_are_full(app):
    from pptx import Presentation

    rows = "\n".join(f"| P{i} | {i} |" for i in range(1, 15))
    text = f"# Plan\nFor us\n\n## First\n- one\n- **two**\n\nNotes: say hello\n\n## Costs\n| A | B |\n|---|---|\n{rows}\n"
    res = await make(app, "deck.pptx", text)
    deck = Presentation(res["path"])
    assert res["slides"] == len(deck.slides) == 4
    assert [s.shapes.title.text for s in deck.slides] == ["Plan", "First", "Costs", "Costs (continued)"]
    assert deck.slides[1].notes_slide.notes_text_frame.text == "say hello" and "hello" not in deck.slides[1].placeholders[1].text
    counts = [len(sh.table.rows) for s in deck.slides for sh in s.shapes if sh.has_table]
    assert counts == [12, 4]  # the header comes again on the second
    for s in deck.slides:
        for sh in s.shapes:
            assert sh.left >= 0 and sh.left + sh.width <= deck.slide_width and sh.top + sh.height <= deck.slide_height
    page = preview.preview(paths.files_dir() / "deck.pptx")["html"]
    assert page.count('class="slide"') == 4 and "say hello" in page


# ------------------------------------------------------------------ web page and PDF
async def test_a_web_page_holds_its_pictures_and_no_script_from_the_text(app):
    picture("outputs/sun.webp")
    res = await make(app, "plan.html", PLAN)
    page = (paths.files_dir() / res["saved"]).read_text(encoding="utf-8")
    assert "data:image/webp;base64," in page and "<script>" not in page and "file:///" not in page.replace("](file:///", "")


async def test_only_pictures_in_the_files_folder_are_used(app, tmp_path):
    outside = tmp_path / "secret.png"
    Image.new("RGB", (5, 5)).save(outside)
    for src in (outside.as_posix(), "../../secret.png", "https://example.com/a.png"):
        assert files_tool._picture_file(src) is None


async def test_a_pdf_is_printed_from_the_page(app, monkeypatch):
    from sentient.browser import service

    if not service.installed_engines("chrome"):
        pytest.skip("Chrome isn't installed")
    app.config.browser.engine = "chrome"
    res = await make(app, "plan.pdf", PLAN)
    if "couldn't start" in str(res.get("error")):
        pytest.skip("Chrome can't start here")
    assert "Garden plan" in extract_text(paths.files_dir() / res["saved"])
    assert preview.preview(paths.files_dir() / "plan.pdf") == {"kind": "pdf"}


async def test_without_a_browser_a_pdf_says_what_to_do_and_keeps_the_old_file(app, monkeypatch):
    from sentient.browser import service

    monkeypatch.setattr(service, "installed_engines", lambda preference="auto": [])
    old = paths.files_dir() / "a.pdf"
    old.write_bytes(b"old")
    assert "Edge or Google Chrome" in (await make(app, "a.pdf", "# Hi"))["error"]
    assert old.read_bytes() == b"old" and [p.name for p in paths.files_dir().iterdir() if p.name.startswith(".")] == []


# ------------------------------------------------------------------ the tool
async def test_the_name_must_be_a_kind_it_makes_and_stay_in_the_folder(app):
    assert ".docx" in (await make(app, "notes.odt", "x"))["error"]
    assert "empty" in (await make(app, "a.docx", "  "))["error"]
    with pytest.raises(ValueError, match="escapes"):
        await make(app, "../a.docx", "x")


async def test_the_check_after_it_opens_the_file_again(app):
    res = await make(app, "a.docx", "# Hi")
    assert files_tool._document_there({}, res, ctx(app)) == {"ok": True}
    (paths.files_dir() / "a.docx").write_bytes(b"broken")
    assert files_tool._document_there({}, res, ctx(app))["ok"] is False


def test_blocks_keep_one_bullet_for_an_item_of_several_paragraphs():
    kinds = [(b.kind, b.text) for b in blocks("- one\n\n  more\n- two\n\n> said")]
    assert kinds == [("item", "one"), ("paragraph", "more"), ("item", "two"), ("quote", "said")]


# ------------------------------------------------------------------ earlier versions
async def test_making_a_file_again_keeps_the_version_before(app):
    assert "earlier_version_kept" not in await make(app, "a.docx", "# First")
    assert (await make(app, "a.docx", "# Second"))["earlier_version_kept"] is True
    path = paths.files_dir() / "a.docx"
    [kept] = await app.snapshots.versions(path)
    copy = await app.snapshots.version_file(kept["id"], path)
    assert "First" in preview.preview(copy, ".docx")["html"]
    # going back keeps what it replaces, so it can be undone, and works again and again
    for want in ("First", "Second", "First"):
        found = [v for v in await app.snapshots.versions(path)
                 if want in extract_of(await app.snapshots.version_file(v["id"], path), ".docx")]
        assert await app.snapshots.use_version(found[0]["id"], path)
        assert want in extract_text(path)
    assert await app.snapshots.version_file(kept["id"], paths.files_dir() / "b.docx") is None


async def test_going_back_keeps_a_file_of_the_same_size_and_time(app):
    path = paths.files_dir() / "a.txt"
    for text in ("old", "new"):
        async with app.snapshots.guard([path], source="tool", any_type=True):
            path.write_text(text)
            os.utime(path, (1_600_000_000, 1_600_000_000))
    async with app.snapshots.guard([path], source="tool", any_type=True):
        path.write_text("longer")
    path.write_text("now")
    os.utime(path, (1_600_000_000, 1_600_000_000))
    [new] = [v for v in await app.snapshots.versions(path) if (await app.snapshots.version_file(v["id"], path)).read_text() == "new"]
    assert await app.snapshots.use_version(new["id"], path)
    assert path.read_text() == "new"
    assert "now" in [(await app.snapshots.version_file(v["id"], path)).read_text() for v in await app.snapshots.versions(path)]


async def test_every_kind_of_earlier_version_can_be_looked_at(app):
    for name in ("v.xlsx", "v.docx", "v.pptx"):
        await make(app, name, "# One\n\n| a |\n|---|\n| first |")
        await make(app, name, "# Two\n\n| a |\n|---|\n| second |")
        path = paths.files_dir() / name
        [kept] = await app.snapshots.versions(path)
        shown = preview.preview(await app.snapshots.version_file(kept["id"], path), path.suffix)
        assert shown["kind"] == "page" and "first" in shown["html"], (name, shown)


async def test_a_file_that_cannot_be_kept_is_not_replaced(app):
    await make(app, "a.html", "# First")
    await make(app, "a.html", "# Second")
    path = paths.files_dir() / "a.html"
    [kept] = await app.snapshots.versions(path)
    path.write_text("x" * int(app.config.tools.snapshots.max_file_mb * 1024 * 1024 + 1), encoding="utf-8")
    with pytest.raises(NotKept, match="too large"):
        await app.snapshots.use_version(kept["id"], path)
    assert path.read_text(encoding="utf-8").startswith("xx")
    path.write_text("Third", encoding="utf-8")
    app.config.tools.snapshots.enabled = False
    with pytest.raises(NotKept, match="No copy"):
        await app.snapshots.use_version(kept["id"], path)
    assert path.read_text(encoding="utf-8") == "Third"
    path.unlink()  # nothing to lose
    assert await app.snapshots.use_version(kept["id"], path) and "First" in path.read_text(encoding="utf-8")


def extract_of(copy, suffix) -> str:
    named = copy.with_name(copy.name + suffix)
    named.write_bytes(copy.read_bytes())
    try:
        return extract_text(named)
    finally:
        named.unlink()


async def test_a_picture_another_run_changes_is_still_not_copied(app):
    """Only a file named by the tool is copied whatever its type; a script's folders keep to text."""
    pic = paths.files_dir() / "p.png"
    pic.write_bytes(b"\x89PNG one")
    async with app.snapshots.guard([paths.files_dir()], ctx(app), source="code"):
        pic.write_bytes(b"\x89PNG number two")
    assert await app.snapshots.versions(pic) == []


# ------------------------------------------------------------------ routes
def test_the_routes_show_a_file_and_its_versions(config, monkeypatch):
    monkeypatch.setenv("SENTIENT_GATEWAY_TOKEN", "test-token")
    core = SentientApp(config, llm=FakeProvider(), enable_background=False)
    with TestClient(create_app(core)) as client:
        client.headers["Authorization"] = "Bearer test-token"
        client.portal.call(make, core, "sub/a b.docx", "# First")
        client.portal.call(make, core, "sub/a b.docx", "# Second")
        now = client.get("/api/files/preview/sub/a%20b.docx").json()
        assert now["kind"] == "page" and "Second" in now["html"]
        [v] = client.get("/api/files/versions/sub/a%20b.docx").json()["versions"]
        assert "First" in client.get("/api/files/preview/sub/a%20b.docx", params={"version": v["id"]}).json()["html"]
        kept = client.get("/api/files/content/sub/a%20b.docx", params={"version": v["id"]})
        assert zipfile.is_zipfile(io.BytesIO(kept.content))
        assert client.post("/api/files/use-version", json={"name": "sub/a b.docx", "version": v["id"]}).json() == {"ok": True}
        assert "First" in client.get("/api/files/preview/sub/a%20b.docx").json()["html"]
        assert client.get("/api/files/preview/sub/a%20b.docx", params={"version": "nope"}).status_code == 404
        assert client.get("/api/files/preview/gone.docx").status_code == 404
        assert client.post("/api/files/use-version", json={"name": "../x", "version": v["id"]}).status_code == 400


def test_a_damaged_or_unknown_file_says_so():
    d = paths.files_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "bad.xlsx").write_bytes(b"not a zip")
    (d / "x.bin").write_bytes(b"\x00")
    (d / "own.html").write_text("<html><head></head><body><a href='https://e.example'>x</a><script>1</script>", encoding="utf-8")
    assert "damaged" in preview.preview(d / "bad.xlsx")["note"]
    assert preview.preview(d / "x.bin")["kind"] == "none"
    own = preview.preview(d / "own.html")
    assert '<base target="_blank">' in own["html"] and "Scripts" in own["note"]
    json.dumps(own)
