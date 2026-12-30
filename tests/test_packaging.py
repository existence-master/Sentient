"""The frozen engine's entry point and self-check (packaging/engine_entry.py, `sentient selfcheck`).

v3.0.0-beta.1's first installer build crashed on start without numpy, broke every model call without tokenizers,
and could not load Sentient's tools for the Claude Code backend because `claude-code-tools` was missing from the
entry point's command list. These tests keep the cheap parts of that from coming back; the build itself runs
`selfcheck` and a real `serve` on the frozen engine (packaging/build_engine.py).
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import typer.main
from typer.testing import CliRunner

from sentient import cli
from sentient.sandbox import backends, runtime

ROOT = Path(__file__).resolve().parents[1]


def _entry_commands() -> set[str]:
    spec = importlib.util.spec_from_file_location("engine_entry", ROOT / "packaging" / "engine_entry.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._COMMANDS


def test_the_frozen_entry_point_knows_every_cli_command():
    commands = set(typer.main.get_command(cli.app).commands)
    assert commands == _entry_commands()


def test_selfcheck_imports_what_the_engine_needs():
    result = CliRunner().invoke(cli.app, ["selfcheck"])
    assert result.exit_code == 0, result.output
    assert "selfcheck ok" in result.output
    assert "database version" in result.output


def test_selfcheck_covers_whatsapp(monkeypatch):
    """The installed Mac app's build missed most of neonize, and nothing noticed (#610)."""
    from sentient.channels import whatsapp_web

    def broken() -> None:
        raise ModuleNotFoundError("No module named 'neonize.aioze'")

    monkeypatch.setattr(whatsapp_web, "available", lambda: True)
    monkeypatch.setattr(whatsapp_web, "check", broken)
    result = CliRunner().invoke(cli.app, ["selfcheck"])
    assert result.exit_code == 1 and "WhatsApp: ModuleNotFoundError" in result.output
    monkeypatch.setattr(whatsapp_web, "available", lambda: False)  # from source without the extra
    result = CliRunner().invoke(cli.app, ["selfcheck"])
    assert result.exit_code == 0 and "without WhatsApp" in " ".join(result.output.split())


def test_selfcheck_fails_loudly_on_a_missing_module(monkeypatch):
    monkeypatch.setattr(cli, "_SELFCHECK_MODULES", ("sentient.app", "no_such_module_for_sentient"))
    result = CliRunner().invoke(cli.app, ["selfcheck"])
    assert result.exit_code == 1
    assert "no_such_module_for_sentient" in result.output


def test_the_engine_spec_keeps_what_litellm_imports():
    spec = (ROOT / "packaging" / "sentient-engine.spec").read_text(encoding="utf-8")
    block = spec[spec.index("EXCLUDES = ["):]
    block = block[: block.index("\n]")]
    excluded = {line.strip().strip(",").strip('"') for line in block.splitlines()[1:]
                if line.strip() and not line.strip().startswith("#")}
    assert "torch" in excluded  # the parse found the list
    assert "tokenizers" not in excluded


# ---------------------------------------------------------------- the installed app's script program (#602)
SCRIPT_ENTRY = ROOT / "packaging" / "script_entry.py"


def _run_folder(tmp_path: Path, script: str) -> Path:
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / runtime.SCRIPT_FILE).write_text(script, encoding="utf-8")
    (folder / runtime.RUNNER_FILE).write_text(runtime.RUNNER_SOURCE, encoding="utf-8")
    return folder


def _start(args: list[str], cwd: Path, **env: str) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in os.environ.items() if k != "SENTIENT_SANDBOX"}
    return subprocess.run([sys.executable, "-I", "-u", "-X", "utf8", str(SCRIPT_ENTRY), *args], cwd=cwd,
                          env={**clean, **env}, capture_output=True, encoding="utf-8", timeout=60)


def test_an_installed_app_runs_scripts_with_its_script_program(monkeypatch, tmp_path):
    """sys.executable is the engine there, and `sentient-engine -I ...` is not Python."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "engine" / "sentient-engine.exe"))
    argv = backends.python_argv(tmp_path / "run")
    assert argv == [str(tmp_path / "engine" / backends.SCRIPT_PROGRAM), str(tmp_path / "run" / runtime.RUNNER_FILE)]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-very-secret")
    monkeypatch.setenv("PYTHONPATH", "C:/nowhere")
    env = backends.scrubbed_env(tmp_path / "run")
    assert env["SENTIENT_SANDBOX"] == "1"
    assert not {"OPENAI_API_KEY", "PYTHONPATH", "__PYVENV_LAUNCHER__"} & set(env)


def test_the_spec_builds_that_program_without_sentient_in_it():
    spec = (ROOT / "packaging" / "sentient-engine.spec").read_text(encoding="utf-8")
    assert f'name="{Path(backends.SCRIPT_PROGRAM).stem}"' in spec
    block = spec[spec.index("script_a = Analysis("):spec.index("script_exe = EXE(")]
    assert "pathex=[]" in block and '"sentient"' in block[block.index("excludes="):]
    assert '("X utf8", None, "OPTION")' in spec and '("u", None, "OPTION")' in spec


def test_script_entry_runs_a_run_folder_like_python_does(tmp_path):
    folder = _run_folder(tmp_path, "import __main__, sys\nx: int = 1\nassert __annotations__ == {'x': int}\n"
                                   "print('\u20b9', __name__, sys.argv)\nexit(3)\n")
    out = _start([str(folder / runtime.RUNNER_FILE)], folder, SENTIENT_SANDBOX="1")
    assert out.returncode == 3, out.stderr
    assert out.stdout.strip() == f"\u20b9 __main__ ['{runtime.SCRIPT_FILE}']"


def test_scripts_see_only_the_standard_library_of_the_bundle(tmp_path, monkeypatch):
    """The engine's packages leave data folders next to the script program; they must not import as empty packages."""
    spec = importlib.util.spec_from_file_location("script_entry", SCRIPT_ENTRY)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    bundle, run = tmp_path / "engine" / "_internal", tmp_path / "run"
    for folder in (bundle / "leftover_pkg", run):
        folder.mkdir(parents=True)
    (run / "my_helper.py").write_text("VALUE = 7", encoding="utf-8")
    monkeypatch.setattr(sys, "path", [str(run), str(bundle), *sys.path])
    assert importlib.util.find_spec("leftover_pkg") is not None  # what happens without the finder
    finder = entry.OnlyStandardLibrary(str(bundle))
    with pytest.raises(ModuleNotFoundError, match="No module named 'leftover_pkg'"):
        finder.find_spec("leftover_pkg")
    assert finder.find_spec("my_helper").origin == str(run / "my_helper.py")
    assert finder.find_spec("_sysconfigdata__darwin_darwin") is None  # zoneinfo imports it on macOS
    assert finder.find_spec("json") is None and finder.find_spec("email.mime", ["x"]) is None  # Python's own finders


def test_script_entry_reports_the_failing_line(tmp_path):
    folder = _run_folder(tmp_path, "x = 1\nraise ValueError('on purpose')\n")
    out = _start([str(folder / runtime.RUNNER_FILE)], folder, SENTIENT_SANDBOX="1")
    assert out.returncode == 1 and "ValueError: on purpose" in out.stderr
    assert "script_entry" not in out.stderr
    assert '"line": 2' in (folder / runtime.ERROR_FILE).read_text(encoding="utf-8")


@pytest.mark.parametrize("case", ["no file", "an option", "another name", "another folder", "no script", "not a run", "two"])
def test_script_entry_refuses_everything_else(tmp_path, case):
    folder = _run_folder(tmp_path, "print('ran')")
    runner, cwd, env = folder / runtime.RUNNER_FILE, folder, {"SENTIENT_SANDBOX": "1"}
    args = [str(runner)]
    if case == "no file":
        args = []
    elif case == "an option":
        args = ["-c", "print('ran')"]
    elif case == "another name":
        args = [str(folder / runtime.SCRIPT_FILE)]
    elif case == "another folder":
        cwd = tmp_path
    elif case == "no script":
        (folder / runtime.SCRIPT_FILE).unlink()
    elif case == "not a run":
        env = {}
    elif case == "two":
        args = [str(runner), "more"]
    out = _start(args, cwd, **env)
    assert out.returncode == 64 and "ran" not in out.stdout
