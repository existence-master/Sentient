"""A small speech pack made of nothing, and a stand-in for the release it is downloaded from."""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import httpx
import pytest
import respx

from sentient.speech import files, models, pack

FAKE = Path(__file__).with_name("fake_program.py")


def make_zip(entries: dict[str, bytes], links: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            info = zipfile.ZipInfo(name)
            info.filename = name  # keep backslashes and dots exactly as given
            zf.writestr(info, data)
        for name, target in (links or {}).items():
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o120777 << 16
            zf.writestr(info, target)
    return buf.getvalue()


def good_entries() -> dict[str, bytes]:
    out = {pack.PROGRAM: b"program" * 5000, "_internal/lib.bin": bytes(range(256)) * 400}
    for f in models.whisper_files("base"):
        out[f"models/whisper/base/{f.name}"] = b"model"
    return out


def info_for(data: bytes, version: str = "3.1.0", unpacked: int = 10_000_000) -> pack.PackInfo:
    return pack.PackInfo(version=version, tag=f"v{version}", system="windows-x64",
                         file=f"Sentient-Speech-{version}-windows-x64.zip", size=len(data), unpacked=unpacked,
                         sha256=hashlib.sha256(data).hexdigest())


class Release:
    """GitHub: the release address redirects to a file server that can continue a download. ``cut`` drops the
    connection after that many bytes, once per entry."""

    def __init__(self, router: respx.MockRouter, info: pack.PackInfo, data: bytes):
        self.data = data
        self.cut: list[int] = []
        self.ranges: list[str | None] = []
        self.ignore_range = False
        self.where = "https://release-assets.githubusercontent.com/file?sig=1"
        router.get(info.url).mock(side_effect=lambda _r: httpx.Response(302, headers={"location": self.where}))
        router.get(url__startswith="https://release-assets.githubusercontent.com/").mock(side_effect=self._serve)

    def _serve(self, request: httpx.Request) -> httpx.Response:
        asked = request.headers.get("range")
        self.ranges.append(asked)
        start = int(re.fullmatch(r"bytes=(\d+)-", asked).group(1)) if asked and not self.ignore_range else 0
        body, cut = self.data[start:], self.cut.pop(0) if self.cut else None

        async def stream():
            for i in range(0, len(body if cut is None else body[:cut]), 1000):
                yield body[i : min(i + 1000, len(body) if cut is None else cut)]
            if cut is not None:
                raise httpx.ReadError("connection reset")

        headers = {"content-range": f"bytes {start}-{len(self.data) - 1}/{len(self.data)}"} if start else {}
        return httpx.Response(206 if start else 200, headers=headers, content=stream())


@pytest.fixture
def router():
    with respx.mock(assert_all_called=False) as r:
        yield r


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Small blocks, so there is something to interrupt, and no waiting between tries."""
    monkeypatch.setattr(files, "CHUNK", 1000)
    real = files.asyncio.sleep
    monkeypatch.setattr(files.asyncio, "sleep", lambda s: real(0 if s >= 1 else s))


@pytest.fixture
def fake_argv(tmp_path):
    log = tmp_path / "program.log"

    def argv() -> list[str]:
        return [sys.executable, str(FAKE), str(log)]

    argv.lines = lambda: [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return argv
