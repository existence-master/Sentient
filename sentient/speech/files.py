"""Downloading a file whose exact content is known beforehand, and unpacking an archive without trusting it."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import shutil
import stat
import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from sentient.speech.errors import SpeechCancelled, SpeechError

log = logging.getLogger(__name__)

CHUNK = 1 << 20
TRIES = 4  # a dropped connection continues where it stopped
SPARE_BYTES = 200 << 20  # never fill the disk to the last byte

Progress = Callable[[int, int], None]  # (bytes done, bytes in total)

DAMAGED = "The download was damaged or is not the file this version of Sentient expects, so it was thrown away. Please try again."


# ---------------------------------------------------------------------------- download
def _allowed(url: str, hosts: tuple[str, ...]) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    try:
        port = parts.port
    except ValueError:
        return False
    return (parts.scheme == "https" and port in (None, 443) and not parts.username
            and any(host == h or (h.startswith(".") and host.endswith(h)) for h in hosts))


async def _open(client: httpx.AsyncClient, url: str, hosts: tuple[str, ...], start: int) -> httpx.Response:
    """GET ``url`` from byte ``start``, following redirects only to https addresses in ``hosts``."""
    headers = {"Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    for _ in range(6):
        if not _allowed(url, hosts):
            raise SpeechError("The download led to an address Sentient doesn't trust, so it was stopped.")
        response = await client.send(client.build_request("GET", url, headers=headers), stream=True)
        if response.status_code not in (301, 302, 303, 307, 308):
            return response
        location = response.headers.get("location", "")
        await response.aclose()
        url = urljoin(url, location)
    raise SpeechError("The download was sent from one address to the next without end, so it was stopped.")


def _hash_file(path: Path) -> hashlib._Hash:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    return digest


def size_of(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def still_needed(part: Path, size: int) -> int:
    """How much of a file of ``size`` bytes is still to come. ``fetch`` begins again when ``part`` is too large."""
    done = size_of(part)
    return size - done if done <= size else size


def need_space(folder: Path, needed: int) -> None:
    free = shutil.disk_usage(folder).free
    if free < needed + SPARE_BYTES:
        raise SpeechError(
            f"There isn't enough free space: this needs about {(needed + SPARE_BYTES) / 1e6:.0f} MB, and "
            f"{free / 1e6:.0f} MB is free."
        )


async def fetch(url: str, part: Path, *, size: int, sha256: str, hosts: tuple[str, ...], progress: Progress) -> None:
    """Download ``url`` into ``part``, continuing a file that is already partly there. On return ``part`` holds exactly
    the expected bytes; a finished file with another checksum is deleted and refused."""
    await asyncio.to_thread(part.parent.mkdir, parents=True, exist_ok=True)
    done = size_of(part)
    if done > size:
        part.unlink()
        done = 0
    digest = await asyncio.to_thread(_hash_file, part) if done else hashlib.sha256()
    progress(done, size)
    tries = 0
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=60.0), follow_redirects=False) as client:
        while done < size:
            before = done
            try:
                response = await _open(client, url, hosts, done)
                try:
                    status = response.status_code
                    if status == 404:
                        raise SpeechError("The file isn't there. This version of Sentient may not be published yet.")
                    if status >= 500:
                        raise httpx.TransportError(f"HTTP {status}")
                    if status not in (200, 206, 416):
                        raise SpeechError(f"The download was refused (HTTP {status}). Please try again later.")
                    if done and status != 206:  # it can't be continued: start over
                        done, before, digest = 0, 0, hashlib.sha256()
                        await asyncio.to_thread(part.unlink, missing_ok=True)
                    if status == 416:
                        raise httpx.TransportError("the server could not continue the file")
                    if done and not response.headers.get("content-range", "").startswith(f"bytes {done}-"):
                        raise SpeechError(DAMAGED)
                    fh = await asyncio.to_thread(part.open, "ab")
                    try:
                        async for block in response.aiter_raw(CHUNK):
                            if done + len(block) > size:
                                await asyncio.to_thread(fh.close)
                                part.unlink(missing_ok=True)
                                raise SpeechError(DAMAGED)
                            await asyncio.to_thread(fh.write, block)
                            digest.update(block)
                            done += len(block)
                            progress(done, size)
                    finally:
                        await asyncio.to_thread(fh.close)
                finally:
                    await response.aclose()
                if done < size:
                    raise httpx.TransportError("the connection ended early")
            except httpx.HTTPError as exc:
                tries = 1 if done > before else tries + 1
                log.info("download interrupted at %d of %d bytes: %s", done, size, type(exc).__name__)
                if tries >= TRIES:
                    raise SpeechError(
                        "The connection was lost. Check your internet connection, then continue the download."
                    ) from exc
                await asyncio.sleep(min(8.0, 2.0**tries))
            except OSError as exc:
                raise SpeechError(f"The download couldn't be saved: {exc.strerror or exc}.") from exc
    if digest.hexdigest() != sha256:
        part.unlink(missing_ok=True)
        raise SpeechError(DAMAGED)


# ---------------------------------------------------------------------------- unpack
_RESERVED = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.IGNORECASE)


def _safe_parts(name: str) -> list[str]:
    """The path parts of an archive entry; ``SpeechError`` for one that could land outside the folder."""
    parts = name.rstrip("/").split("/")
    for part in parts:
        if (part in ("", ".", "..") or any(c in part for c in '\\:*?"<>|') or any(ord(c) < 32 for c in part)
                or part[-1] in ". " or _RESERVED.match(part)):
            raise SpeechError("The speech pack holds a file with a name that isn't allowed, so it wasn't unpacked.")
    return parts


def unpack(archive: Path, folder: Path, *, limit: int, programs: tuple[str, ...] = (), stop: threading.Event | None = None,
           progress: Progress | None = None) -> int:
    """Unpack a zip into the new, empty ``folder``. Every name is checked before the first byte is written: plain files
    and folders only, no links, nothing outside ``folder``, no two names a file system could take for the same, and at
    most ``limit`` bytes. ``programs`` are made executable. Returns the bytes written."""
    try:
        with zipfile.ZipFile(archive) as zf:
            entries: list[tuple[zipfile.ZipInfo, list[str]]] = []
            seen: set[str] = set()
            for info in zf.infolist():
                kind = stat.S_IFMT(info.external_attr >> 16)
                if kind not in (0, stat.S_IFREG, stat.S_IFDIR) or info.flag_bits & 0x1:
                    raise SpeechError("The speech pack holds a link or a locked file, so it wasn't unpacked.")
                parts = _safe_parts(info.orig_filename)  # as written: zipfile turns \ into / on Windows
                key = "/".join(parts).casefold()
                if key in seen:
                    raise SpeechError("The speech pack holds the same file twice, so it wasn't unpacked.")
                seen.add(key)
                entries.append((info, parts))
            if sum(i.file_size for i, _ in entries) > limit:
                raise SpeechError("The speech pack is larger than it should be, so it wasn't unpacked.")
            folder.mkdir(parents=True)
            written = 0
            for info, parts in entries:
                target = folder.joinpath(*parts)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as source, target.open("xb") as out:
                    while block := source.read(CHUNK):
                        if stop is not None and stop.is_set():
                            raise SpeechCancelled("Stopped.")
                        written += len(block)
                        if written > limit:  # the sizes in the list were not true
                            raise SpeechError("The speech pack is larger than it should be, so it wasn't unpacked.")
                        out.write(block)
                        if progress is not None:
                            progress(written, limit)
                if "/".join(parts) in programs:
                    target.chmod(0o755)
            return written
    except (zipfile.BadZipFile, EOFError, NotImplementedError) as exc:
        raise SpeechError(DAMAGED) from exc
    except OSError as exc:
        raise SpeechError(f"The speech pack couldn't be unpacked: {exc.strerror or exc}.") from exc


# ---------------------------------------------------------------------------- folders
def move_into_place(source: Path, target: Path) -> None:
    """Rename a finished folder. A virus scanner may still be reading it on Windows, so try for a few seconds."""
    for attempt in range(20):
        try:
            source.rename(target)
            return
        except OSError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def delete_tree(path: Path) -> bool:
    """Delete a folder; True when nothing of it is left. A program that just ended may hold its files for a moment."""
    for attempt in range(12):
        if not path.exists():
            return True
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return True
        time.sleep(0.1 * (attempt + 1))
    return not path.exists()


def tree_size(path: Path) -> int:
    total = 0
    for folder, _dirs, names in os.walk(path):
        for name in names:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(folder, name)).st_size
    return total
