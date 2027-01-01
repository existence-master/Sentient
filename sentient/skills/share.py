"""Skill files (#184): save a skill to pass it on, and add one from a file.

A skill that is only its SKILL.md is saved as that file, which other assistants read too. One that brings more files is
saved as a zip with the skill's folder in it. A skill from a file is from outside: it waits in pending with its safety
check (``vet.py``) like one from a link.
"""

from __future__ import annotations

import base64
import io
import lzma
import shutil
import zipfile
from pathlib import Path

from sentient.skills import vet
from sentient.skills.hub import (
    MAX_BUNDLE_BYTES,
    MAX_FILE_BYTES,
    MAX_FILES,
    HubError,
    _keep,
    restamp,
)
from sentient.skills.vet import MAX_FETCH_BYTES, SkillImportError

MAX_ZIP_BYTES = MAX_BUNDLE_BYTES + 256 * 1024  # files that don't get smaller, and the zip's own list of them


def export_skill(folder: Path, name: str) -> dict:
    """``{filename, text}`` or ``{filename, zip}`` (base64). Dotfiles and key files stay out."""
    files = [(f.relative_to(folder).as_posix(), f) for f in vet._files(folder)]
    files = [(rel, f) for rel, f in files if _keep(rel)]
    if len({rel.lower() for rel, _ in files}) < len(files):  # Linux allows it, Windows couldn't unpack it
        raise SkillImportError("Two files in this skill have the same name in capital and small letters. Rename one to save it.")
    sizes = {rel: f.stat().st_size for rel, f in files}  # no file that couldn't be opened again
    if (sum(sizes.values()) > MAX_BUNDLE_BYTES or len(files) > MAX_FILES or max(sizes.values(), default=0) > MAX_FILE_BYTES
            or sizes.get("SKILL.md", 0) > MAX_FETCH_BYTES):
        raise SkillImportError("This skill is too large to save as a file.")
    if list(sizes) == ["SKILL.md"]:
        return {"filename": f"{name}.SKILL.md", "text": files[0][1].read_text(encoding="utf-8", errors="replace")}  # as the loader reads it
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, f in files:
            z.write(f, f"{name}/{rel}")
    if len(out.getvalue()) > MAX_ZIP_BYTES:
        raise SkillImportError("This skill is too large to save as a file.")
    return {"filename": f"{name}.skill.zip", "zip": base64.b64encode(out.getvalue()).decode("ascii")}


def _unpack(data: bytes) -> dict[str, bytes]:
    """The files of a zipped skill, by their path in the skill's folder. Sizes are counted while reading, because a
    zip can claim to be small."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = [i for i in z.infolist() if not i.is_dir()]
            roots = sorted((i.filename[: -len("SKILL.md")] for i in infos if i.filename.split("/")[-1] == "SKILL.md"), key=lambda r: r.count("/"))
            if not roots:
                raise SkillImportError("There is no SKILL.md in that file.")
            root = roots[0]
            if sum(r.count("/") == root.count("/") for r in roots) > 1:
                raise SkillImportError("That file holds several skills. Add them one at a time.")
            wanted = [(i.filename[len(root):], i) for i in infos if i.filename.startswith(root)]
            wanted = [(rel, i) for rel, i in wanted if _keep(rel)]
            if len(wanted) > MAX_FILES:
                raise SkillImportError("That skill brings too many files.")
            out: dict[str, bytes] = {}
            total = 0
            for rel, info in wanted:
                with z.open(info) as fh:
                    content = fh.read(MAX_FILE_BYTES + 1)
                total += len(content)
                if len(content) > MAX_FILE_BYTES or total > MAX_BUNDLE_BYTES:
                    raise SkillImportError("That file is too large to be a skill.")
                if rel.lower() in {r.lower() for r in out}:
                    raise SkillImportError("That file can't be read.")
                out[rel] = content
            return out
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError, OSError, ValueError, zipfile.zlib.error, lzma.LZMAError) as exc:
        if isinstance(exc, SkillImportError):
            raise
        raise SkillImportError("That file can't be read.") from exc


def read_file(text: str | None, zipped: str | None) -> dict[str, bytes]:
    """The files of an opened skill file. Raises ``SkillImportError`` with a plain sentence."""
    if zipped:
        if len(zipped) > MAX_ZIP_BYTES * 4 // 3 + 4:
            raise SkillImportError("That file is too large to be a skill.")
        try:
            data = base64.b64decode(zipped, validate=True)
        except ValueError as exc:
            raise SkillImportError("That file can't be read.") from exc
        files = _unpack(data)
    else:
        files = {"SKILL.md": (text or "").encode("utf-8", errors="replace")}
    if len(files["SKILL.md"]) > MAX_FETCH_BYTES:
        raise SkillImportError("That file is too large to be a skill.")
    if not skill_text(files).startswith("---"):
        raise SkillImportError("That file isn't a skill.")
    return files


def skill_text(files: dict[str, bytes]) -> str:
    return files["SKILL.md"].decode("utf-8", errors="replace").replace("\r\n", "\n").lstrip("\ufeff")


def stage(pending_dir: Path, files: dict[str, bytes], name: str) -> Path:
    """Write them into ``pending/<name>/``."""
    try:
        head = restamp(skill_text(files), name)
    except HubError as exc:
        raise SkillImportError("The skill's header can't be read.") from exc
    folder = pending_dir / name
    folder.mkdir(parents=True, exist_ok=False)
    try:
        for rel, content in files.items():
            path = folder / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(head.encode("utf-8") if rel == "SKILL.md" else content)
    except (OSError, RecursionError) as exc:  # a name this system can't have, or folders in folders without end
        shutil.rmtree(folder, ignore_errors=True)
        raise SkillImportError("One of the files in it can't be saved on this computer.") from exc
    return folder
