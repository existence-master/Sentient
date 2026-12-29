"""The speech pack: which one belongs to this version, whether it is here, getting it and removing it.

The release workflow builds the pack before the engine and puts ``pack.json`` (file name, size, SHA-256) into the
engine it ships, so an installed Sentient knows the one file it may use. That file comes only from this version's
GitHub release over https, and only when the user asked for it. On disk::

    <SENTIENT_HOME>/speech/
        3.1.0-1a2b3c4d5e6f/   the pack: the program, its libraries, the base model; pack.json is written last
        models/               models downloaded later (other Whisper sizes, the Kokoro voice)
        download/             a download that isn't finished

A folder with another name is from an older version: it is never started, and removed when the engine starts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sentient import paths
from sentient.speech import files, models
from sentient.speech.errors import SpeechCancelled, SpeechError

log = logging.getLogger(__name__)

RELEASES = "https://github.com/existence-master/Sentient/releases/download"
GITHUB_HOSTS = ("github.com", ".githubusercontent.com")  # a release file is served from the second after a redirect
MODEL_HOSTS = (*GITHUB_HOSTS, "huggingface.co", ".huggingface.co", ".hf.co")
PROGRAM = "sentient-speech.exe" if sys.platform == "win32" else "sentient-speech"
MANIFEST = Path(__file__).with_name("pack.json")  # only in the installed app (packaging/sentient-engine.spec)
MARKER = "pack.json"
REPLACED = "replaced"  # an empty file: a pack of an older version was here
EVENT_EVERY_S = 0.4

NOT_IN_THIS_BUILD = "This build of Sentient came without a speech pack."


@dataclass(frozen=True)
class PackInfo:
    version: str
    tag: str
    system: str
    file: str
    size: int  # of the download
    unpacked: int  # on disk
    sha256: str

    @property
    def url(self) -> str:
        return f"{RELEASES}/{self.tag}/{self.file}"

    @property
    def folder(self) -> str:
        return f"{self.version}-{self.sha256[:12]}"


def parse_manifest(text: str) -> PackInfo:
    raw = json.loads(text)
    info = PackInfo(**{k: raw[k] for k in PackInfo.__dataclass_fields__})
    if not (re.fullmatch(r"[0-9a-f]{64}", info.sha256) and re.fullmatch(r"v[0-9A-Za-z.+-]+", info.tag)
            and re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z.+-]*\.zip", info.file)
            and re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z.+-]*", info.version) and info.size > 0 and info.unpacked > 0):
        raise ValueError("not a speech pack manifest")
    return info


def shipped_pack() -> PackInfo | None:
    """The pack this engine was built with; None in a build without one."""
    try:
        return parse_manifest(MANIFEST.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.error("the speech pack's description is unreadable: %s", exc)
        return None


class SpeechPack:
    """``on_change`` is called with the new status, ``before_remove`` ends the program so its files can go."""

    def __init__(
        self,
        info: PackInfo | None,
        *,
        root: Path | None = None,
        on_change: Callable[[dict[str, Any]], None] = lambda _status: None,
        before_remove: Callable[[], Awaitable[None]] | None = None,
    ):
        self.info = info
        self._root = root
        self.on_change = on_change
        self.before_remove = before_remove
        self._job: asyncio.Task | None = None
        self._stop = threading.Event()
        self._stage: str | None = None  # "downloading" | "installing" | "removing"
        self._done = 0
        self._error: str | None = None
        self._told_at = 0.0
        self._disk: int | None = None
        self._model_locks: dict[str, asyncio.Lock] = {}
        self._model_jobs: set[asyncio.Task] = set()

    # ---------------------------------------------------------------- where things are
    @property
    def root(self) -> Path:
        return self._root or paths.home() / "speech"

    @property
    def folder(self) -> Path | None:
        return self.root / self.info.folder if self.info else None

    @property
    def _part(self) -> Path:
        assert self.info is not None
        return self.root / "download" / f"{self.info.sha256[:12]}.part"

    @property
    def installed(self) -> bool:
        if self.info is None or self.folder is None or self._stage == "removing":
            return False
        try:
            marker = json.loads((self.folder / MARKER).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return marker.get("sha256") == self.info.sha256 and (self.folder / PROGRAM).is_file()

    def argv(self) -> list[str]:
        """The command that starts the program (``SpeechProgram`` asks when it needs it)."""
        if not self.installed or self.folder is None:
            raise SpeechError(self.why_not())
        return [str(self.folder / PROGRAM)]

    def why_not(self) -> str:
        """Why there is no listening on this computer right now, and what helps."""
        if self.info is None:
            return f"{NOT_IN_THIS_BUILD} Sentient can't turn speech into text on this computer."
        if self._stage in ("downloading", "installing"):
            return "The speech pack is still being downloaded. Sentient can listen on this computer when it is ready."
        return "Listening on this computer needs the speech pack. Download it in Settings > Voice."

    # ---------------------------------------------------------------- status
    def status(self) -> dict[str, Any]:
        """**SpeechPackStatus** (docs/API.md section 9)."""
        info = self.info
        if info is None:
            return {"state": "unavailable", "reason": NOT_IN_THIS_BUILD}
        state = self._stage or ("installed" if self.installed else "absent")
        done = self._done if self._stage else files.size_of(self._part) if state == "absent" else info.size
        out: dict[str, Any] = {
            "state": state, "version": info.version, "size": info.size, "unpacked": info.unpacked, "downloaded": done,
            "update": state != "installed" and (self.root / REPLACED).exists(),
        }
        if state == "installed":
            if self._disk is None:
                self._disk = files.tree_size(self.root)
            out["disk"] = self._disk
        elif state == "absent" and (left := files.tree_size(self.root) - files.size_of(self._part)) > 0:
            out["disk"] = left  # models, or what a removal couldn't delete
        if self._error:
            out["error"] = self._error
        return out

    def _changed(self, *, now: bool = True) -> None:
        if not now and time.monotonic() - self._told_at < EVENT_EVERY_S:
            return
        self._told_at = time.monotonic()
        self.on_change(self.status())

    # ---------------------------------------------------------------- start of the engine
    def clean_up(self) -> None:
        """Remove what an older version or an interrupted install left. The pack of an older version is not used, so
        it only takes space; that it was here is remembered, to offer the matching one."""
        if self.info is None or not self.root.is_dir():
            return
        keep = {self.info.folder, "models", "download", REPLACED}
        for entry in self.root.iterdir():
            if entry.name in keep:
                continue
            if (entry / MARKER).is_file():
                (self.root / REPLACED).touch()
            if not files.delete_tree(entry):
                log.warning("could not remove %s of an older speech pack", entry.name)
        for part in (self.root / "download").glob("*.part"):
            if part != self._part and not part.name.startswith("model-"):
                part.unlink(missing_ok=True)

    # ---------------------------------------------------------------- download, cancel, remove
    def start_download(self) -> dict[str, Any]:
        """Begin, or continue where it stopped. Runs on its own; the status and events say how far it is."""
        if self.info is None:
            raise SpeechError(NOT_IN_THIS_BUILD)
        if self._stage is None and not self.installed:
            self._error, self._stage, self._done = None, "downloading", files.size_of(self._part)
            self._stop.clear()
            self._job = asyncio.get_running_loop().create_task(self._install(self.info), name="voice:speech-pack")
            self._changed()
        return self.status()

    async def _install(self, info: PackInfo) -> None:
        try:
            await asyncio.to_thread(self.root.mkdir, parents=True, exist_ok=True)
            files.need_space(self.root, files.still_needed(self._part, info.size) + info.unpacked)
            await files.fetch(info.url, self._part, size=info.size, sha256=info.sha256, hosts=GITHUB_HOSTS,
                              progress=self._progress)
            self._stage = "installing"
            self._changed()
            # not cancelled halfway: the thread stops by itself when asked to, and cleans up
            await asyncio.shield(asyncio.to_thread(self._put_in_place, info))
            self._disk = None
        except asyncio.CancelledError:
            self._stop.set()
            raise
        except SpeechCancelled:
            pass
        except SpeechError as exc:
            self._error = str(exc)
            log.warning("speech pack: %s", exc)
        except Exception as exc:
            self._error = f"The speech pack couldn't be installed: {exc}"
            log.exception("speech pack")
        finally:
            self._stage = None
            self._changed()

    def _progress(self, done: int, _total: int) -> None:
        self._done = done
        self._changed(now=False)

    def _put_in_place(self, info: PackInfo) -> None:
        fresh = self.root / f".new-{secrets.token_hex(4)}"
        try:
            files.unpack(self._part, fresh, limit=info.unpacked, programs=(PROGRAM,), stop=self._stop)
            if not (fresh / PROGRAM).is_file():
                raise SpeechError(files.DAMAGED)
            (fresh / MARKER).write_text(json.dumps(asdict(info)), encoding="utf-8")
            target = self.root / info.folder
            files.delete_tree(target)  # a broken one, or it would count as installed
            files.move_into_place(fresh, target)
        except OSError as exc:
            raise SpeechError(f"The speech pack couldn't be put in its folder: {exc.strerror or exc}.") from exc
        finally:
            files.delete_tree(fresh)
        self._part.unlink(missing_ok=True)
        (self.root / REPLACED).unlink(missing_ok=True)

    async def cancel(self) -> dict[str, Any]:
        """Stop the download and keep what is there, so it can continue later."""
        job = self._job  # stays there until it ended: another cancel or remove has to wait for it too
        if job is not None and not job.done():
            self._stop.set()
            if self._stage == "downloading":
                job.cancel()
            await asyncio.wait({job})
        return self.status()

    async def remove(self) -> dict[str, Any]:
        """Delete the pack, the models downloaded for it and an unfinished download."""
        while self._job is not None and not self._job.done():
            await self.cancel()
        self._stage, self._error = "removing", None
        try:
            await self._stop_models()
            if self.before_remove is not None:
                await self.before_remove()
            if not await asyncio.to_thread(files.delete_tree, self.root):
                self._error = "Some files of the speech pack are still in use. Restart Sentient and remove it again."
        finally:
            self._stage, self._disk = None, None
        self._changed()
        return self.status()

    async def close(self) -> None:
        await self.cancel()
        await self._stop_models()

    # ---------------------------------------------------------------- models
    def whisper_folder(self, name: str) -> Path:
        if name == models.BUNDLED_WHISPER and self.folder is not None:
            return self.folder / "models" / "whisper" / name
        return self.root / "models" / "whisper" / name

    def has_whisper(self, name: str) -> bool:
        folder = self.whisper_folder(name)
        return all((folder / f.name).is_file() for f in models.whisper_files(name))

    @property
    def kokoro_folder(self) -> Path:
        return self.root / "models" / "kokoro"

    def has_kokoro(self, variant: str) -> bool:
        return all((self.kokoro_folder / f.name).is_file() for f in models.kokoro_files(variant))

    async def get_models(self, wanted: list[models.ModelFile] | tuple[models.ModelFile, ...], folder: Path,
                         progress: Callable[[str, int, int], None]) -> None:
        """Download the model files that aren't in ``folder`` yet, each checked before it gets its name."""
        job = asyncio.current_task()
        assert job is not None
        if self._stage == "removing":
            raise SpeechCancelled("The speech pack is being removed.")
        self._model_jobs.add(job)
        try:
            await self._get_models(wanted, folder, progress)
        except asyncio.CancelledError:
            if self._stage == "removing":  # not the caller's wish
                raise SpeechCancelled("The speech pack was removed.") from None
            raise
        finally:
            self._model_jobs.discard(job)

    async def _stop_models(self) -> None:
        jobs = set(self._model_jobs)
        for job in jobs:
            job.cancel()
        if jobs:
            await asyncio.wait(jobs)

    async def _get_models(self, wanted: list[models.ModelFile] | tuple[models.ModelFile, ...], folder: Path,
                          progress: Callable[[str, int, int], None]) -> None:
        async with self._model_locks.setdefault(str(folder), asyncio.Lock()):
            missing = [f for f in wanted if not (folder / f.name).is_file()]
            await asyncio.to_thread(folder.mkdir, parents=True, exist_ok=True)
            parts = [self.root / "download" / f"model-{folder.name}-{f.sha256[:12]}.part" for f in missing]
            files.need_space(folder, sum(files.still_needed(p, f.size) for p, f in zip(parts, missing, strict=True)))
            for part, file in zip(parts, missing, strict=True):
                await files.fetch(file.url, part, size=file.size, sha256=file.sha256, hosts=MODEL_HOSTS,
                                  progress=lambda done, total, name=file.name: progress(name, done, total))
                await asyncio.to_thread(part.replace, folder / file.name)
            self._disk = None
