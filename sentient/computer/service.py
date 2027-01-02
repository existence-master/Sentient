"""What Sentient can do with the computer it runs on (#699): pause and skip what is playing, change the volume, open an
app and lock the screen.

Each system gets one file with a ``System`` (``windows.py``, ``macos.py``). Where there is none yet, ``system`` is None and
the tools are not registered, so the model never offers something that can't work. Nothing here asks for an account or
a key, and nothing leaves the computer.
"""

from __future__ import annotations

import asyncio
import logging
import re
import sys
import time
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

from sentient.services import Service

if TYPE_CHECKING:
    from sentient.app import SentientApp

log = logging.getLogger(__name__)

MediaAction = Literal["pause", "play", "next", "previous"]
APPS_KEPT_S = 600  # how long the list of installed apps is trusted
APPS_RETRY_S = 20  # an app that isn't on a list older than this may have been installed since


class ComputerError(Exception):
    """Something the computer could not do, in words for the user."""


class PartlyDone(ComputerError):
    """Only some of it was done. The words say what, and why not the rest."""


class Player(TypedDict):
    playing: bool
    title: str
    artist: str


class App(TypedDict):
    name: str
    id: str


class System(Protocol):
    """One operating system. Every method may block and raises ``ComputerError`` with a plain reason."""

    def players(self) -> list[Player]:
        """The music and video players that are open, the one the system puts first at the front."""
        ...

    def media(self, action: MediaAction) -> tuple[int, int]:
        """Do it, and say how many players did and how many didn't. (0, 0): none was in a state for it."""
        ...

    def volume(self, level: int | None = None, mute: bool | None = None) -> tuple[int, bool]:
        """Change what is given, then say the volume (0 to 100) and whether the sound is off."""
        ...

    def apps(self) -> list[App]: ...

    def open_app(self, app: App) -> None: ...

    def lock(self) -> None: ...


def this_system() -> System | None:
    if sys.platform == "win32":
        from sentient.computer.windows import Windows

        return Windows()
    if sys.platform == "darwin":
        from sentient.computer.macos import MacOS

        return MacOS()
    return None


_MAKERS = {"google", "microsoft", "adobe", "mozilla", "apple", "the", "my"}
_SHORT = {"vscode": "visualstudiocode", "vs": "visualstudio", "calc": "calculator", "explorer": "fileexplorer",
          "filemanager": "fileexplorer", "cmd": "commandprompt"}
_REMOVES = re.compile(r"\buninstall|\bunins\d*\b|\bremove\b", re.I)


def _words(name: str) -> list[str]:
    words = re.findall(r"[^\W_]+", name.replace("'", "").replace(chr(0x2019), "").casefold())
    while len(words) > 1 and words[0] in _MAKERS:
        words = words[1:]
    return words


def find_apps(name: str, apps: list[App]) -> list[App]:
    """The apps ``name`` can mean: the one with exactly that name, else those called that ("chrome" is Google Chrome,
    "what's app" is WhatsApp), else every app with all of its words in the name."""
    exact = [a for a in apps if a["name"].strip().casefold() == name.strip().casefold()]
    if exact:  # Notepad++ isn't Notepad, though their words are the same
        return exact[:1]
    asked = _words(name)
    joined = "".join(asked)
    joined = _SHORT.get(joined, joined)
    if not joined:
        return []
    called = [a for a in apps if "".join(_words(a["name"])) == joined]
    if called:
        return called[:1] if len({a["name"].strip().casefold() for a in called}) == 1 else called
    return [a for a in apps if set(asked) <= set(_words(a["name"]))]


class ComputerService(Service):
    name = "computer"

    def __init__(self, app: SentientApp):
        super().__init__(app)
        self.system: System | None = None
        self._apps: list[App] = []
        self._apps_at = 0.0
        self._lock = asyncio.Lock()  # one at a time: two "louder" in a row both count

    async def start(self) -> None:
        self.system = this_system()
        self.register()

    def register(self) -> None:
        from sentient.computer.tools import ComputerPlugin

        if self.system is not None and not any(p.id == ComputerPlugin.id for p in self.app.registry.plugins()):
            self.app.registry.register(ComputerPlugin())

    def _system(self) -> System:
        if self.system is None:
            raise ComputerError("Sentient can't control this computer yet: that only works on Windows and macOS for now.")
        return self.system

    async def players(self) -> list[Player]:
        return await asyncio.to_thread(self._system().players)

    async def media(self, action: MediaAction) -> tuple[int, int]:
        async with self._lock:
            return await asyncio.to_thread(self._system().media, action)

    async def volume(self, level: int | None = None, change: int = 0, mute: bool | None = None) -> tuple[int, bool]:
        """Set the volume, move it by ``change``, or turn the sound off and on. Choosing a volume above 0 or making it
        louder also turns the sound back on, as the volume keys do."""
        system = self._system()
        async with self._lock:
            if level is None and change:
                now, _ = await asyncio.to_thread(system.volume)
                level = now + change
            if level is not None:
                level = max(0, min(100, level))
                if mute is None and level > 0 and change >= 0:
                    mute = False
            return await asyncio.to_thread(system.volume, level, mute)

    async def apps(self, newer_than: float = APPS_KEPT_S) -> list[App]:
        """The installed apps, without the ones that remove something."""
        if not self._apps or time.monotonic() - self._apps_at > newer_than:
            found = await asyncio.to_thread(self._system().apps)
            self._apps = [a for a in found if a["name"].strip() and not _REMOVES.search(f"{a['name']} {a['id']}")]
            self._apps_at = time.monotonic()
        return self._apps

    async def find(self, name: str, *, look_again: bool = False) -> list[App]:
        found = find_apps(name, await self.apps())
        if not found and look_again:
            found = find_apps(name, await self.apps(APPS_RETRY_S))
        return found

    async def open_app(self, name: str) -> tuple[App | None, list[App]]:
        """Open the app ``name`` means. ``(None, several)`` when it could be several, ``(None, [])`` when there is none."""
        found = await self.find(name, look_again=True)
        if len(found) != 1:
            return None, found
        await asyncio.to_thread(self._system().open_app, found[0])
        return found[0], found

    async def lock_screen(self) -> None:
        await asyncio.to_thread(self._system().lock)
