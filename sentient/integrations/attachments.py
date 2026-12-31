"""Reading one attachment of an email as text (#623). Shared by Gmail and IMAP.

The file came from whoever wrote the email: it is only ever turned into text. It goes into a temporary folder under a
name of ours, nothing opens or runs it, and the folder is gone when the text is out.
"""

from __future__ import annotations

import asyncio
import mimetypes
import re
import tempfile
from pathlib import Path
from typing import Any

from sentient.files.extract import TEXT_SUFFIXES, extract_text, is_image
from sentient.integrations import redact
from sentient.integrations.base import IntegrationError
from sentient.integrations.common import email_blocked, truncate
from sentient.integrations.plugins.web import html_to_text

MAX_BYTES = 25 * 1024 * 1024  # the most Gmail lets anyone send
MAX_CHARS = 200_000
CHECKED_CHARS = 5_000_000  # the privacy filters look at all of a file, up to this much
HTML = {".html", ".htm"}
READABLE = {*TEXT_SUFFIXES, ".pdf", ".docx", ".xlsx", ".pptx"}


def listed(files: list[dict]) -> str:
    return ", ".join(f"{i}. {f.get('filename') or 'unnamed'}" for i, f in enumerate(files, 1))


def pick(files: list[dict], wanted: str) -> dict:
    """The attachment called ``wanted``, or the one with that number. ``IntegrationError`` names what there is."""
    if not files:
        raise IntegrationError("That email has no attachments.")
    want = str(wanted or "").strip().casefold()
    names = [str(f.get("filename") or "").strip().casefold() for f in files]
    if not want and len(files) == 1:
        return files[0]
    number = re.fullmatch(r"#?(\d{1,3})", want)
    for same in (lambda n: n == want, lambda n: want in n):
        found = [f for f, n in zip(files, names, strict=True) if want and same(n)]
        if len(found) == 1:
            return found[0]
        if found:
            raise IntegrationError(f"Several attachments match '{wanted}'. Say which by number: {listed(files)}.")
        if number and 1 <= int(number[1]) <= len(files):  # before "2" is found in "invoice-2026.pdf"
            return files[int(number[1]) - 1]
    raise IntegrationError(f"That email has no attachment called '{wanted}'. It has: {listed(files)}.")


def check_size(file: dict) -> None:
    if int(file.get("size") or 0) > MAX_BYTES:
        raise IntegrationError(f"'{file.get('filename')}' is too large to read ({int(file['size']) // 1_000_000} MB).")


def _suffix(file: dict) -> str:
    suffix = Path(str(file.get("filename") or "")).suffix.lower()
    if suffix not in READABLE and not is_image(Path(f"x{suffix}")):
        guess = mimetypes.guess_extension(str(file.get("mime") or "")) or ""
        suffix = guess if guess in READABLE else suffix or guess
    return suffix


async def read(file: dict, data: bytes, *, email: dict[str, Any], filters: dict, hide_codes: bool, max_chars: int) -> dict:
    """``{filename, mime, size, content, truncated}``. ``email`` is the normalized email it came with: its subject and
    sender decide how one-time codes are hidden, and the privacy filters look at the attachment's text too."""
    name, suffix = file.get("filename") or "the attachment", _suffix(file)
    check_size({**file, "size": len(data)})
    if not data:
        raise IntegrationError(f"'{name}' is empty.")
    if suffix not in READABLE:
        what = "is a picture" if is_image(Path(f"x{suffix}")) else f"is a kind of file Sentient can't read ({suffix or file.get('mime') or 'unknown'})"
        raise IntegrationError(f"'{name}' {what}. It reads PDF, Word, Excel, PowerPoint, CSV and text files.")
    keywords = bool(filters.get("keywords"))
    most = MAX_BYTES if suffix in HTML else CHECKED_CHARS if keywords else MAX_CHARS  # a web page is mostly not text
    limit = max(1000, min(int(max_chars or 20_000), MAX_CHARS))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"attachment{suffix}"
        await asyncio.to_thread(path.write_bytes, data)
        try:
            text = await asyncio.to_thread(extract_text, path, most)
        except Exception as exc:  # a broken or locked file fails in as many ways as there are parsers
            raise IntegrationError(f"'{name}' couldn't be read. It may be damaged or locked with a password.") from exc
    partly = len(text) > most
    if suffix in HTML:
        text = (await asyncio.to_thread(html_to_text, text))[1]
    if not re.sub(r"\[page \d+\]", "", text).strip():
        raise IntegrationError(f"'{name}' holds no text Sentient can read. It may be a scan.")
    if email_blocked({**email, "body": text}, filters):
        raise IntegrationError("This attachment is hidden by your privacy filters.")
    if partly and keywords:
        raise IntegrationError(f"'{name}' is too long to check against your privacy filters, so it stays hidden.")
    text, longer = text[: limit + 5000], partly or len(text) > limit  # a bit more, so a code on the edge is still seen whole
    if hide_codes:
        text = redact.hide_secrets(text, subject=str(email.get("subject") or ""), sender=str(email.get("sender_email") or ""))
    text, cut = truncate(text, limit)
    return {"filename": file.get("filename"), "mime": file.get("mime"), "size": len(data), "content": text, "truncated": cut or longer}
