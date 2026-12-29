"""Reading an email's attachment as text, in Gmail and IMAP (#623)."""

from __future__ import annotations

import base64
import io
import zipfile
from email.message import EmailMessage
from pathlib import Path

import docx
import httpx
import pytest
import respx

from sentient.files import extract
from sentient.integrations import attachments
from sentient.integrations.base import IntegrationError
from tests.integrations.test_email_imap import FakeMailbox, connect_imap, install_fake_imap
from tests.integrations.test_google import GMAIL, MSG_PATH, connect_google, gmail_message

WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def word_form() -> bytes:
    d = docx.Document()
    d.add_paragraph("Museum trip permission form")
    table = d.add_table(rows=2, cols=2)
    for cell, text in zip((c for r in table.rows for c in r.cells), ("Child's name", "", "Allergies", "none"), strict=True):
        cell.text = text
    d.add_paragraph("Return by 15 January.")
    out = io.BytesIO()
    d.save(out)
    return out.getvalue()


def pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, body)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % xref


BODY = "Forms attached."
FILES = [
    ("Permission form.docx", WORD, word_form()),
    ("invoice-2219.pdf", "application/pdf", pdf("Total due 480 EUR")),
    ("codes.txt", "text/plain", b"Your verification code is 482913."),
    ("museum.jpg", "image/jpeg", b"\xff\xd8\xff"),
    ("setup.exe", "application/octet-stream", b"MZ"),
]


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def mock_gmail(router) -> None:
    msg = gmail_message("m1", "Priya Shah <priya@school.example>", "Museum trip", body=BODY)
    head = msg["payload"]["headers"]
    parts = [{"mimeType": "text/plain", "body": {"data": b64(BODY.encode())}}]
    for i, (name, mime, data) in enumerate(FILES):
        inline = name == "codes.txt"  # Gmail puts small ones straight into the message
        body = {"size": len(data), **({"data": b64(data)} if inline else {"attachmentId": f"att{i}"})}
        parts.append({"filename": name, "mimeType": mime, "body": body})
        router.get(host=GMAIL, path=f"{MSG_PATH}/m1/attachments/att{i}").mock(
            return_value=httpx.Response(200, json={"size": len(data), "data": b64(data)}))
    msg["payload"] = {"mimeType": "multipart/mixed", "headers": head, "parts": parts}
    router.get(host=GMAIL, path=f"{MSG_PATH}/m1").mock(return_value=httpx.Response(200, json=msg))


def imap_box() -> FakeMailbox:
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = "Priya Shah <priya@school.example>", "me@gmail.com", "Museum trip"
    m["Message-ID"], m["Date"] = "<m1@x>", "Tue, 15 Sep 2026 09:00:00 +0000"
    m.set_content(BODY)
    for name, mime, data in FILES:
        kind, sub = mime.split("/")
        m.add_attachment(data, maintype=kind, subtype=sub, filename=name)
    return FakeMailbox({1: m.as_bytes()})


@pytest.fixture(params=["gmail", "email_imap"])
async def read(request, app, ctx, keychain, monkeypatch):
    """``read(attachment)`` on the same email in either app."""
    if request.param == "gmail":
        await connect_google(app, keychain, "gmail")
        tool, args = "gmail_read_attachment", {"message_id": "m1"}
    else:
        install_fake_imap(monkeypatch, imap_box())
        await connect_imap(app)
        tool, args = "email_imap_read_attachment", {"message_id": "1"}

    async def call(attachment: str = "", **more) -> dict:
        with respx.mock(assert_all_called=False) as router:
            mock_gmail(router)
            return await app.registry.get(tool).call(ctx, {**args, "attachment": attachment, **more})

    call.app, call.source = app, request.param
    return call


async def test_reads_word_and_pdf(read):
    form = await read("Permission form.docx")
    assert form["content"].splitlines() == [
        "Museum trip permission form", "Child's name | ", "Allergies | none", "Return by 15 January."]
    assert form["filename"] == "Permission form.docx" and form["size"] == len(FILES[0][2]) and form["truncated"] is False
    assert "Total due 480 EUR" in (await read("invoice"))["content"]      # a part of the name is enough
    assert "Total due 480 EUR" in (await read("2"))["content"]            # so is its number


async def test_codes_stay_hidden_like_in_the_email():
    signin = {"subject": "Your Acme sign-in code", "sender_email": "no-reply@acme.example"}
    file, data = {"filename": "codes.txt", "mime": "text/plain"}, FILES[2][2]
    hidden = await attachments.read(file, data, email=signin, filters={}, hide_codes=True, max_chars=20_000)
    shown = await attachments.read(file, data, email=signin, filters={}, hide_codes=False, max_chars=20_000)
    assert "482913" not in hidden["content"] and "482913" in shown["content"]


async def test_plain_answers_when_it_cannot(read):
    assert "verification code" in (await read("codes.txt"))["content"]  # one that Gmail puts straight into the message
    assert "is a picture" in (await read("museum.jpg"))["error"]
    assert "can't read (.exe)" in (await read("setup.exe"))["error"]
    missing = (await read("contract.pdf"))["error"]
    assert "no attachment called 'contract.pdf'" in missing and "1. Permission form.docx" in missing
    assert "no attachment called ''" in (await read())["error"]  # there are several


async def test_privacy_filters_cover_the_email_and_the_file(read):
    mgr = read.app.integrations
    await mgr.set_privacy_filters(read.source, {"keywords": ["allergies"]})
    assert (await read("Permission form.docx"))["error"] == "This attachment is hidden by your privacy filters."
    assert "content" in await read("invoice")
    await mgr.set_privacy_filters(read.source, {"emails": ["priya@school.example"]})
    assert (await read("invoice"))["error"] == "This email is hidden by your privacy filters."


async def test_the_filters_see_all_of_a_long_email_and_file(read, monkeypatch):
    mgr = read.app.integrations
    long = "word " * 50_000
    here = globals()
    monkeypatch.setitem(here, "FILES", [("long.txt", "text/plain", f"{long} divorce papers".encode()), FILES[1]])
    monkeypatch.setitem(here, "BODY", "\n".join(["word " * 10] * 3000 + ["surprise party"]))
    if read.source == "email_imap":
        install_fake_imap(monkeypatch, imap_box())
    assert (await read("long.txt"))["truncated"] is True
    await mgr.set_privacy_filters(read.source, {"keywords": ["divorce"]})
    assert (await read("long.txt"))["error"] == "This attachment is hidden by your privacy filters."
    await mgr.set_privacy_filters(read.source, {"keywords": ["surprise party"]})
    assert (await read("invoice"))["error"] == "This email is hidden by your privacy filters."


async def test_what_is_too_long_to_check_stays_hidden(monkeypatch):
    monkeypatch.setattr(attachments, "CHECKED_CHARS", 3000)
    monkeypatch.setattr(attachments, "MAX_CHARS", 2000)
    with pytest.raises(IntegrationError, match="too long to check"):
        await _read("a.txt", b"x" * 5000, filters={"keywords": ["divorce"]})
    assert (await _read("a.txt", b"x" * 5000))["truncated"] is True  # nothing to check for
    page = b"<html><head><style>" + b"p{}" * 3000 + b"</style></head><body>The words</body></html>"
    assert (await _read("a.html", page, filters={"keywords": ["divorce"]}))["content"].strip() == "The words"


async def _read(name: str, data: bytes, mime: str = "", **more) -> dict:
    return await attachments.read({"filename": name, "mime": mime}, data, email={}, hide_codes=True,
                                  **{"max_chars": 20_000, "filters": {}, **more})


async def test_odd_files():
    page = b"<html><style>p{}</style><body><p>Hello Maya</p><script>x()</script></body></html>"
    assert (await _read("page.html", page))["content"].strip() == "Hello Maya"
    assert (await _read("noname", b"a,b\n1,2", "text/csv"))["content"].startswith("a,b")  # the kind it says it is
    long = await _read("long.txt", b"x" * 5000, max_chars=1000)
    assert long["truncated"] is True and len(long["content"]) < 1100
    for name, data, says in (
        ("broken.pdf", b"not a pdf", "damaged or locked"), ("broken.docx", b"PK", "damaged or locked"), ("a.txt", b"", "is empty"),
        ("scan.pdf", pdf(""), "may be a scan"), ("../../evil.exe", b"MZ", "can't read"),
    ):
        with pytest.raises(IntegrationError, match=says):
            await _read(name, data)


async def test_too_large_is_refused_before_it_is_fetched(monkeypatch):
    with pytest.raises(IntegrationError, match="too large"):
        attachments.check_size({"filename": "video.pdf", "size": attachments.MAX_BYTES + 1})
    monkeypatch.setattr(attachments, "MAX_BYTES", 10)
    with pytest.raises(IntegrationError, match="too large"):  # whatever size the email claimed
        await _read("a.txt", b"x" * 11)


def test_a_word_file_that_unpacks_to_too_much(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(extract, "MAX_UNPACKED", 1000)
    path = tmp_path / "bomb.docx"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "a" * 2000)
    with pytest.raises(ValueError, match="unpacks to far more"):
        extract.extract_text(path)


def test_word_tables_keep_every_cell(tmp_path: Path):
    d = docx.Document()
    table = d.add_table(rows=2, cols=3)
    for cell, text in zip(table.rows[0].cells, ("Qty", "0", "0"), strict=True):  # two cells that say the same
        cell.text = text
    a, b, c = table.rows[1].cells
    a.merge(b).text = "Both"
    c.text = "Before"
    c.add_table(rows=1, cols=2).rows[0].cells[1].text = "inside"
    d.save(str(tmp_path / "t.docx"))
    assert extract.extract_text(tmp_path / "t.docx").splitlines() == ["Qty | 0 | 0", "Both | Before inside"]


def test_a_number_is_not_looked_for_in_the_names():
    files = [{"filename": "invoice-2026.pdf"}, {"filename": "notes.txt"}, {"filename": "1"}]
    assert attachments.pick(files, "2") is files[1] and attachments.pick(files, "#2") is files[1]
    assert attachments.pick(files, "1") is files[2]  # called exactly that
    assert attachments.pick(files, "26") is files[0]  # no such number


def test_picking_by_name():
    files = [{"filename": "plan.pdf"}, {"filename": "Plan.PDF"}, {"filename": None}]
    with pytest.raises(IntegrationError, match=r"Say which by number: 1\. plan\.pdf, 2\. Plan\.PDF, 3\. unnamed"):
        attachments.pick(files, "plan")
    assert attachments.pick(files, "#3") is files[2] and attachments.pick(files[:1], "") is files[0]
    with pytest.raises(IntegrationError, match="no attachments"):
        attachments.pick([], "1")
