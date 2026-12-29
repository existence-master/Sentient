"""Build the speech pack: the download that lets the installed app listen and speak on its own (issue #605).

    .venv/Scripts/python.exe packaging/build_speech.py          # Windows
    .venv/bin/python packaging/build_speech.py                  # macOS / Linux

Run it before ``build_engine.py``. It freezes the speech program, adds the pinned ``base`` speech model, packs both into
``packaging/dist/speech/Sentient-Speech-<version>-<system>.zip`` and writes ``pack.json`` next to it with the file's
name, size and SHA-256. ``sentient-engine.spec`` puts that description into the engine, which then accepts this one file
and no other.

Before it is done it installs the pack the way the app does (``sentient.speech.pack``) and has the finished program
write down a short recording, say a sentence and understand its own voice.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from sentient.speech import files, models  # noqa: E402
from sentient.speech.pack import MODEL_HOSTS, PROGRAM, PackInfo, SpeechPack  # noqa: E402
from sentient.speech.process import SpeechProgram  # noqa: E402

WORK = REPO / "packaging" / "build"
DIST = REPO / "packaging" / "dist"
BUNDLE = DIST / "sentient-speech"
OUT = DIST / "speech"
SOUND = REPO / "packaging" / "speech_check.flac"  # made with Kokoro
SOUND_SAYS = "please remind me to water the plants tomorrow morning"
SAY = "The meeting starts at nine and ends before lunch."


def log(message: str) -> None:
    print(f"[speech] {message}", flush=True)


def app_version() -> str:
    """The version as releases are named: v3.1.0-beta.2 has files called ...-3.1.0-beta.2-..."""
    return json.loads((REPO / "desktop" / "package.json").read_text(encoding="utf-8"))["version"]


def system_name() -> str:
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(platform.machine().lower(), platform.machine().lower())
    return f"{system}-{arch}"


def freeze() -> None:
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(DIST), "--workpath", str(WORK),
           "--log-level", "WARN", str(REPO / "packaging" / "sentient-speech.spec")]
    log(" ".join(cmd))
    if subprocess.run(cmd, cwd=REPO).returncode != 0:
        raise SystemExit("PyInstaller failed")


async def add_model() -> None:
    """The base model, exactly the files listed in ``sentient/speech/models.py``."""
    keep = WORK / "speech-models" / models.BUNDLED_WHISPER
    target = BUNDLE / "models" / "whisper" / models.BUNDLED_WHISPER
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    for file in models.whisper_files(models.BUNDLED_WHISPER):
        await files.fetch(file.url, keep / file.name, size=file.size, sha256=file.sha256, hosts=MODEL_HOSTS,
                          progress=lambda _done, _total: None)
        shutil.copyfile(keep / file.name, target / file.name)
    log(f"added the '{models.BUNDLED_WHISPER}' speech model")


def make_pack() -> tuple[Path, PackInfo]:
    """Zip the folder. PyInstaller also links libraries into the top folder. The pack holds no links: on Linux they
    aren't needed (each library names its own folder), on macOS they become the files they point to. Links to folders
    are only inside Python.framework, whose real folder is Versions/3.12."""
    version = app_version()
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    archive = OUT / f"Sentient-Speech-{version}-{system_name()}.zip"
    unpacked = links = 0
    sizes: dict[str, int] = {}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_LZMA) as zf:
        for path in sorted(BUNDLE.rglob("*")):
            if path.is_dir():
                if path.is_symlink() and "Python.framework" not in path.parts:
                    raise SystemExit(f"{path} links to a folder, which the pack can't hold")
                continue
            if path.is_symlink():
                links += 1
                if sys.platform == "linux" and path.resolve().is_relative_to(BUNDLE.resolve()):
                    continue
            info = zipfile.ZipInfo(path.relative_to(BUNDLE).as_posix())
            info.compress_type = zipfile.ZIP_LZMA
            info.external_attr = (stat.S_IFREG | (0o755 if path.name == PROGRAM else 0o644)) << 16
            data = path.read_bytes()
            unpacked += len(data)
            sizes[info.filename] = len(data)
            zf.writestr(info, data)
    info = PackInfo(version=version, tag=f"v{version}", system=system_name(), file=archive.name,
                    size=archive.stat().st_size, unpacked=unpacked,
                    sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    log(f"{archive.name}: {info.size / 1e6:.0f} MB to download, {unpacked / 1e6:.0f} MB on disk, {links} links")
    for name in sorted(sizes, key=sizes.__getitem__, reverse=True)[:25]:
        log(f"  {sizes[name] / 1e6:6.1f} MB  {name}")
    return archive, info


def words(text: str) -> str:
    return " ".join(re.findall(r"[a-z]+", text.lower()))


async def check(archive: Path, info: PackInfo) -> None:
    with tempfile.TemporaryDirectory(prefix="sentient-speech-", ignore_cleanup_errors=True) as temp:
        pack = SpeechPack(info, root=Path(temp) / "speech")
        pack._part.parent.mkdir(parents=True)
        shutil.copyfile(archive, pack._part)  # a finished download: the app checks and unpacks it from here
        started = time.perf_counter()
        pack.start_download()
        await asyncio.wait({pack._job})
        if not pack.installed:
            raise SystemExit(f"the pack does not install: {pack.status()}")
        log(f"installs in {time.perf_counter() - started:.0f} s")
        program = SpeechProgram(pack.argv)
        try:
            base = {"model": str(pack.whisper_folder("base")), "language": "en"}
            for attempt in ("first", "second"):
                started = time.perf_counter()
                heard, _ = await program.call("hear", {**base, "kind": "file", "beam": 5}, SOUND.read_bytes(), timeout=300)
                log(f"{attempt} text after {time.perf_counter() - started:.1f} s: {heard['text']}")
                if words(heard["text"]) != SOUND_SAYS:
                    raise SystemExit("the finished speech program did not understand the check recording")

            wanted = models.kokoro_files("int8")
            await pack.get_models(wanted, pack.kokoro_folder, lambda _name, _done, _total: None)
            voice = {"model": str(pack.kokoro_folder / wanted[0].name), "voices": str(pack.kokoro_folder / wanted[1].name)}
            started = time.perf_counter()
            said, pcm = await program.call("speak", {**voice, "text": SAY, "voice": "af_heart", "speed": 1.0}, timeout=300)
            log(f"spoke {len(pcm) / 2 / said['rate']:.1f} s of sound in {time.perf_counter() - started:.1f} s")
            import numpy as np

            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
            at = np.arange(0, len(samples), said["rate"] / 16000)
            pcm = np.interp(at, np.arange(len(samples)), samples).astype("<i2").tobytes()
            heard, _ = await program.call("hear", {**base, "kind": "pcm", "beam": 1}, pcm, timeout=300)
            log(f"and understood itself: {heard['text']}")
            if not all(w in words(heard["text"]) for w in ("meeting", "starts", "ends", "before", "lunch")):
                raise SystemExit("the finished speech program did not understand its own voice")
        finally:
            await program.stop()
        await pack.remove()
        if pack.root.exists():
            raise SystemExit("removing the pack left files behind")


def main() -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    logging.basicConfig(level=logging.INFO, format="[speech] %(name)s: %(message)s")  # what the program prints
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if os.environ.get("GITHUB_REF_TYPE") == "tag" and os.environ.get("GITHUB_REF_NAME") != f"v{app_version()}":
        raise SystemExit(f"the tag must be v{app_version()}: the app looks for its speech pack in that release")
    started = time.perf_counter()
    freeze()
    asyncio.run(add_model())
    archive, info = make_pack()
    asyncio.run(check(archive, info))
    # last, so an engine is never built with a pack that failed its check
    (OUT / "pack.json").write_text(json.dumps(asdict(info), indent=1), encoding="utf-8")
    log(f"done in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
