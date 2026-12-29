"""Freeze the Sentient engine and stage it for electron-builder.

    .venv/Scripts/python.exe packaging/build_engine.py          # Windows
    .venv/bin/python packaging/build_engine.py                  # macOS / Linux

Runs PyInstaller against ``packaging/sentient-engine.spec`` (onedir), smoke-tests
the produced executable, then copies it to ``desktop/build/engine`` where
``desktop/electron-builder.yml`` picks it up as ``extraResources`` (installed
next to the app as ``resources/engine/sentient-engine.exe``).

``--skip-if-fresh`` reuses an existing staged engine when nothing under
``sentient/`` or ``packaging/`` has changed since it was built.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SPEC = REPO / "packaging" / "sentient-engine.spec"
WORK = REPO / "packaging" / "build"
DIST = REPO / "packaging" / "dist"
BUNDLE = DIST / "sentient-engine"
STAGE = REPO / "desktop" / "build" / "engine"
EXE_NAME = "sentient-engine.exe" if os.name == "nt" else "sentient-engine"
SCRIPT_NAME = "sentient-script.exe" if os.name == "nt" else "sentient-script"

# A script as execute_code runs it: common modules, a tool call, UTF-8 files and output, a time zone, a result.
# Sentient's own code must stay out of its reach.
SCRIPT_CHECK = """
import csv, decimal, email, hashlib, html.parser, http.client, itertools, sqlite3, ssl, statistics
import urllib.request, uuid, xml.etree.ElementTree, zoneinfo
from sentient_tools import tools, result

now = tools.current_datetime(timezone="Asia/Kolkata")
with open("note.txt", "w") as fh:
    fh.write("\\u20b9 \\u092e\\u091f\\u0915\\u093e")
with open("note.txt") as fh:
    text = fh.read()
print("\\u20b9 printed")
reachable = []
for name in ("sentient", "sentient.secrets", "keyring", "litellm", "numpy", "cryptography"):
    try:
        __import__(name)
        reachable.append(name)
    except ImportError:
        pass
result({"tool": bool(now) and "error" not in now, "text": text, "zone": str(zoneinfo.ZoneInfo("Asia/Kolkata")),
        "mean": statistics.mean([1, 2, 3]), "reachable": reachable})
"""


def log(message: str) -> None:
    print(f"[engine] {message}", flush=True)


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def speech_pack() -> dict | None:
    """What ``build_speech.py`` made for this version; an older one is left out, as in ``sentient-engine.spec``."""
    try:
        pack = json.loads((DIST / "speech" / "pack.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    version = json.loads((REPO / "desktop" / "package.json").read_text(encoding="utf-8"))["version"]
    return pack if pack["version"] == version else None


def staged_speech_pack() -> dict | None:
    found = next(STAGE.rglob("sentient/speech/pack.json"), None)
    return json.loads(found.read_text(encoding="utf-8")) if found else None


def newest_source_mtime() -> float:
    newest = 0.0
    for root in (REPO / "sentient", REPO / "packaging"):
        for f in root.rglob("*"):
            if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            if WORK in f.parents or DIST in f.parents:
                continue
            newest = max(newest, f.stat().st_mtime)
    return newest


def is_fresh() -> bool:
    newest = newest_source_mtime()
    programs = [STAGE / EXE_NAME, STAGE / SCRIPT_NAME]
    return all(p.exists() and p.stat().st_mtime >= newest for p in programs) and staged_speech_pack() == speech_pack()


def freeze(clean: bool) -> None:
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", str(DIST),
           "--workpath", str(WORK), "--log-level", "WARN"]
    if clean:
        cmd.append("--clean")
    cmd.append(str(SPEC))
    log(" ".join(cmd))
    result = subprocess.run(cmd, cwd=REPO)
    if result.returncode != 0:
        raise SystemExit(f"PyInstaller failed with exit code {result.returncode}")


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _call(port: int, token: str, method: str, path: str, body: dict | None = None) -> dict:
    import urllib.request

    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as r:
        return json.loads(r.read())


def _expect_script(what: str, res: dict) -> None:
    value = res.get("result") or {}
    good = (res.get("ok") and res.get("backend") == "process" and value.get("tool") and value.get("text") == "\u20b9 \u092e\u091f\u0915\u093e"
            and value.get("mean") == 2 and value.get("zone") == "Asia/Kolkata" and not value.get("reachable")
            and "\u20b9 printed" in res.get("stdout", "") and res.get("tool_calls") == 1)
    if not good:
        raise SystemExit(f"{what} did not work in the frozen engine:\n{json.dumps(res, indent=1)}")
    log(f"{what} works")


def _script_check(port: int, token: str) -> None:
    """Scripts need Python, which an installed app doesn't have: v3.0.0-beta.1 shipped with every script, watch task
    and check script broken (#602). Run one the way `execute_code` does and one the way a watch task does."""
    # Not in Docker, which GitHub's Linux machines have: it would run its own Python and prove nothing. And the check
    # task below must not reach a model that happens to run on this computer.
    closed = {"api_base": "http://127.0.0.1:9"}
    _call(port, token, "PATCH", "/api/config", {
        "sandbox": {"backend": "process"}, "models": {"providers": {"ollama": closed, "ollama_chat": closed}},
    })
    _expect_script("a script with a tool call", _call(port, token, "POST", "/api/sandbox/run", {"code": SCRIPT_CHECK}))
    failing = _call(port, token, "POST", "/api/sandbox/run", {"code": "x = 1\nraise ValueError('on purpose')"})
    if failing.get("ok") or "on line 2" not in str(failing.get("error")):
        raise SystemExit(f"a failing script is not reported properly:\n{json.dumps(failing, indent=1)}")
    task = _call(port, token, "POST", "/api/tasks", {"prompt": "Check the time every hour."})["task_id"]
    deadline = time.monotonic() + 120
    while _call(port, token, "GET", f"/api/tasks/{task}")["status"] == "planning" and time.monotonic() < deadline:
        time.sleep(1)
    _call(port, token, "PATCH", f"/api/tasks/{task}", {"script": {"code": SCRIPT_CHECK, "condition": "changed"}})
    _expect_script("a check script of a task", _call(port, token, "POST", f"/api/tasks/{task}/script/test"))


def _speech_pack_check(port: int, token: str) -> None:
    """The engine must know exactly the speech pack that was built for it, or say plainly that it has none (#605)."""
    status = _call(port, token, "GET", "/api/voice/speech-pack")
    pack = speech_pack()
    if pack is None:
        if status.get("state") != "unavailable" or not status.get("reason"):
            raise SystemExit(f"an engine without a speech pack should say so, got {status}")
        log("built without a speech pack")
        return
    if (status.get("state"), status.get("version"), status.get("size")) != ("absent", pack["version"], pack["size"]):
        raise SystemExit(f"the engine does not offer the speech pack {pack}:\n{status}")
    log(f"offers the speech pack {pack['file']} ({pack['size'] / 1e6:.0f} MB)")


def _command_checks(exe: Path) -> None:
    """The other commands started from an installed app: the tool list for Claude Code, and MCP for other apps."""
    import tempfile

    script = exe.with_name(SCRIPT_NAME)
    for args in ([], ["--version"], ["-c", "print(1)"], [str(Path(__file__).resolve())]):
        out = subprocess.run([str(script), *args], capture_output=True, text=True, timeout=60)
        if out.returncode != 64 or out.stdout:
            raise SystemExit(f"{SCRIPT_NAME} {args} should be refused, got {out.returncode}:\n{out.stdout}{out.stderr}")
    log(f"{SCRIPT_NAME} refuses anything but a run's own script")

    with tempfile.TemporaryDirectory(prefix="sentient-verify-") as home:
        tools = Path(home) / "tools.json"
        tools.write_text(json.dumps([{"name": "probe", "description": "", "inputSchema": {"type": "object"}}]))
        asked = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                 {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
        env = {**os.environ, "SENTIENT_HOME": home}
        out = subprocess.run([str(exe), "claude-code-tools", str(tools)], env=env, capture_output=True, text=True,
                             timeout=120, input="".join(json.dumps(m) + "\n" for m in asked))
        if out.returncode != 0 or '"probe"' not in out.stdout:
            raise SystemExit(f"frozen engine failed `claude-code-tools`:\n{out.stdout}\n{out.stderr}")
        log("claude-code-tools lists its tools")
        # off in a new data folder: it loads the MCP server, then says so
        out = subprocess.run([str(exe), "mcp", "--engine-url", "http://127.0.0.1:9"], env=env, capture_output=True,
                             text=True, timeout=120, stdin=subprocess.DEVNULL)
        if out.returncode != 2 or "has not issued an MCP token" not in out.stderr:
            raise SystemExit(f"frozen engine failed `mcp`:\n{out.stdout}\n{out.stderr}")
        log("mcp starts and says it is turned off")


def _serve_check(exe: Path) -> None:
    """Start `serve` on a throwaway data folder, wait for GET /api/health and run scripts in it.

    `version` never imports the app, so a frozen engine missing a runtime module still passes it; v3.0.0-beta.1's
    first build crashed on start for want of numpy that way.
    """
    import tempfile
    import urllib.request

    port = _free_port()
    # the engine's output goes to a file: nothing reads a pipe while scripts run, and a full one stops the engine
    with (
        tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as output,
        tempfile.TemporaryDirectory(prefix="sentient-verify-", ignore_cleanup_errors=True) as home,
    ):
        def said() -> str:
            output.seek(0)
            return output.read()[-6000:]

        token = os.urandom(16).hex()
        env = {**os.environ, "SENTIENT_HOME": home, "SENTIENT_GATEWAY_TOKEN": token}
        proc = subprocess.Popen([str(exe), "serve", "--host", "127.0.0.1", "--port", str(port)], env=env,
                                stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise SystemExit(f"frozen engine exited during `serve` (code {proc.returncode}):\n{said()}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
                        if r.status == 200:
                            log(f"frozen engine serves: {r.read().decode(errors='replace').strip()}")
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise SystemExit("frozen engine did not answer /api/health within 180 s")
            try:
                _speech_pack_check(port, token)
                _script_check(port, token)
            except BaseException:
                log(f"the engine's log:\n{said()}")
                raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


def verify() -> None:
    """The frozen engine must answer `version`, import everything it needs at runtime, really serve and run scripts."""
    exe = BUNDLE / EXE_NAME
    if not exe.exists():
        raise SystemExit(f"expected {exe} to exist")
    out = subprocess.run([str(exe), "version"], capture_output=True, text=True, timeout=180)
    if out.returncode != 0 or "sentient" not in out.stdout.lower():
        raise SystemExit(f"frozen engine failed `version`:\n{out.stdout}\n{out.stderr}")
    log(f"frozen engine says: {out.stdout.strip()}")
    out = subprocess.run([str(exe), "selfcheck"], capture_output=True, text=True, timeout=300)
    if out.returncode != 0:
        raise SystemExit(f"frozen engine failed `selfcheck`:\n{out.stdout}\n{out.stderr}")
    log(out.stdout.strip())
    if importlib.util.find_spec("neonize") and "with WhatsApp" not in " ".join(out.stdout.split()):
        raise SystemExit("neonize is installed here, but the frozen engine can't find it: WhatsApp would be missing")
    _command_checks(exe)
    _serve_check(exe)


def stage() -> None:
    # copied next to it, then renamed, so an interrupted copy is never taken for a finished engine
    copy = STAGE.with_name(STAGE.name + ".new")
    for old in (copy, STAGE):
        if old.exists():
            shutil.rmtree(old)
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BUNDLE, copy)
    copy.rename(STAGE)
    log(f"staged -> {STAGE} ({dir_size(STAGE) / 1e6:.0f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", action="store_true", help="discard PyInstaller's cache first")
    parser.add_argument("--skip-if-fresh", action="store_true",
                        help="reuse the staged engine when nothing changed")
    args = parser.parse_args()

    if args.skip_if_fresh and is_fresh():
        log(f"up to date, reusing {STAGE}")
        return 0

    started = time.perf_counter()
    freeze(args.clean)
    verify()
    stage()
    log(f"done in {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
