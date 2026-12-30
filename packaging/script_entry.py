"""Entry point of ``sentient-script``, the small program that runs scripts in an installed Sentient (issue #602).

From source, a script Sentient writes (``execute_code``, watch tasks, check scripts) runs with
``python -I -u -X utf8 <run folder>/_sentient_run.py``. An installed app has no Python, and its engine executable is
not one, so the installer ships this second executable. It is Python with the standard library and nothing else: no
``sentient`` package, no keychain access, no model libraries. PyInstaller never reads PYTHON* variables or the user's
site-packages, which is what ``-I`` gives, and the spec turns on unbuffered output and UTF-8 mode.

It runs exactly one thing: the runner file Sentient wrote into the run's own folder, started from that folder with
the environment the sandbox makes (``sentient/sandbox/backends.py``). Anything else is refused.
"""

from __future__ import annotations

import builtins
import importlib.machinery
import os
import sys
import types

RUNNER_FILE = "_sentient_run.py"  # the names in sentient/sandbox/runtime.py; tests/test_packaging.py compares them
SCRIPT_FILE = "script.py"
REFUSED = 64


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def runner_path(argv: list[str]) -> str | None:
    """The runner to start, or None when this isn't a run Sentient set up."""
    if len(argv) != 1 or os.environ.get("SENTIENT_SANDBOX") != "1":
        return None
    path = argv[0]
    folder, name = os.path.split(path)
    if name != RUNNER_FILE or not os.path.isabs(path) or os.path.islink(path) or not os.path.isfile(path):
        return None
    if not _same(folder, os.getcwd()) or not os.path.isfile(os.path.join(folder, SCRIPT_FILE)):
        return None
    return path


class OnlyStandardLibrary:
    """Hides everything in the installed bundle that isn't Python's own.

    The engine shares the folder, so the data and library files of its packages (numpy, sentient ...) would import as
    empty packages: ``numpy.array`` would then fail with an AttributeError instead of a clear "not installed here".
    Modules the script puts in its own folder, or adds to sys.path, still work.
    """

    ALLOWED = frozenset(sys.stdlib_module_names) | {"tzdata"}  # zoneinfo reads tzdata on Windows

    def __init__(self, bundle: str):
        self.bundle = os.path.normcase(os.path.realpath(bundle))

    def _theirs(self) -> list[str]:
        paths = [p or os.getcwd() for p in sys.path if isinstance(p, str)]
        return [p for p in paths if not (os.path.normcase(os.path.realpath(p)) + os.sep).startswith(self.bundle + os.sep)]

    def find_spec(self, fullname, path=None, target=None):
        # _sysconfigdata_...: Python's own build settings, named after the system, so not in sys.stdlib_module_names
        if path is not None or fullname in self.ALLOWED or fullname.startswith("_sysconfigdata_"):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, self._theirs())
        if spec is None:
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return spec


def _add_site_names() -> None:
    """``exit()``, ``quit()`` and ``help()``: Python's site module adds them, and a frozen program doesn't run it."""
    import _sitebuiltins

    builtins.exit = _sitebuiltins.Quitter("exit", "Ctrl-Z plus Return")  # type: ignore[assignment]
    builtins.quit = _sitebuiltins.Quitter("quit", "Ctrl-Z plus Return")  # type: ignore[assignment]
    builtins.help = _sitebuiltins._Helper()  # type: ignore[assignment]


def main() -> None:
    path = runner_path(sys.argv[1:])
    if path is None:
        sys.stderr.write("sentient-script only runs scripts that Sentient starts.\n")
        raise SystemExit(REFUSED)
    _add_site_names()
    if getattr(sys, "frozen", False):
        sys.meta_path.insert(0, OnlyStandardLibrary(sys._MEIPASS))  # type: ignore[attr-defined]
    with open(path, encoding="utf-8") as fh:
        code = compile(fh.read(), path, "exec", dont_inherit=True)  # not this file's __future__ import
    # like `python <path>`: the runner is __main__ and argv[0]
    module = types.ModuleType("__main__")
    module.__file__ = path
    sys.modules["__main__"] = module
    sys.argv = [path]
    exec(code, module.__dict__)


if __name__ == "__main__":
    main()
