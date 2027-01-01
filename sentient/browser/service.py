"""Browser control for sites without an integration (docs/API.md section 12).

One Playwright persistent context at a time, on a named profile (``browser.profiles``). A
``launch`` profile has its own folder, ``~/.sentient/browser/profiles/<name>``, driven through an
installed Edge or Chrome. It starts lazily on the first tool call, runs hidden (headless) by
default, closes itself after ``browser.idle_minutes`` without use and can be reopened as a
visible window (``open_for_user``) so the user signs in themselves; the cookies stay in the
profile for the assistant to use afterwards. An ``attach`` profile connects over the DevTools
protocol to a browser the user started on this computer; closing only disconnects from it.
Switching profiles closes the current one first.

Every acting tool call captures a small JPEG for the live view: ``ctx.progress`` gets it
immediately and ``browser.frame`` is published on the bus at most once per second.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import glob
import inspect
import logging
import os
import re
import shutil
import sys
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from sentient import paths
from sentient.browser import safety, signins
from sentient.browser.record import MAX_MINUTES, Recorder, Recording, step_text
from sentient.browser.snapshot import (
    EDITABLES_JS,
    ELEMENT_INFO_JS,
    EXTRACT_JS,
    FOCUSED_INFO_JS,
    MARK_PRIVATE_JS,
    REF_ATTR,
    SNAPSHOT_JS,
    focus_on_question,
    format_element,
    format_snapshot,
    identity,
)
from sentient.config.schema import BrowserProfileConfig
from sentient.services import Service
from sentient.tools.base import SIGN_IN_KEY, SIGN_IN_PAGE_CHARS, Risk

log = logging.getLogger(__name__)

PLUGIN_ID = "browser"
USER_TURN_S = 30 * 60  # how long a step waits while the user has the browser (#111, #191)
USER_TURN_TICK_S = 20.0
TURN_TICK_S = 2.0
FRAME_INTERVAL_S = 1.0
FRAME_WIDTH = 1024
FRAME_QUALITY = 55
PICTURE_TIMEOUT_S = 4.0
HEADLESS_VIEWPORT = {"width": 1280, "height": 800}
LAUNCH_TIMEOUT_S = 60.0
CLOSE_TIMEOUT_S = 20.0
# Site storage (localStorage, where many sites keep a sign-in) reaches disk on a timer, not at once. Launched browsers
# use Chromium's short 1 s commit delay (STORAGE_FLAG); before closing one, its tabs are closed and this long is waited
# so a sign-in made just before a profile switch, idle close or quit isn't lost.
STORAGE_FLAG = "--enable-aggressive-domstorage-flushing"
STORAGE_FLUSH_S = 1.5
# On Windows, Edge signs a new profile in by itself with the account Windows uses: Sentient's browser had the user's
# Microsoft account and its cookies without anyone signing in there (#631). It also fills the profile with Windows' old
# Internet Explorer history (names of files opened on the computer among them) and the computer maker's favorites. Of two
# --disable-features flags the browser reads only the last, so ours repeats Playwright's own (a test compares the two).
PLAYWRIGHT_DISABLES = (
    "AvoidUnnecessaryBeforeUnloadCheckSync", "DestroyProfileOnBrowserClose", "HttpsUpgrades",
    "HttpsFirstBalancedModeAutoEnable", "LensOverlay", "MediaRouter", "PaintHolding",
    "SuppressFullscreenFromUnfocusedView", "ThirdPartyStoragePartitioning", "AvoidCorsURLLoaderRestartOnRedirect",
    "TcpPortRandomizationWin", "OptimizationHints", "NetworkTimeServiceQuerying", "AimEnabled",
    "PreconnectToSearch", "msForceBrowserSignIn", "msEdgeUpdateLaunchServicesPreferredVersion",
)
EDGE_DISABLES = ("msImplicitSignin", "msEdgeOnRampImport", "msEdgeImportOEMFavorites")
EDGE_FLAGS = ["--disable-features=" + ",".join((*PLAYWRIGHT_DISABLES, *EDGE_DISABLES))]
PAGE_CLOSE_TIMEOUT_S = 5.0
DOWNLOAD_APPEAR_GRACE_S = 0.3
# #307: how long a blank tab a click opened gets to turn into a page, a download or nothing
DOWNLOAD_TAB_WAIT_S = 3.0
DOWNLOAD_MAX_DURATION_S = 120.0
DOWNLOAD_CANCEL_TIMEOUT_S = 5.0
DOWNLOAD_TASK_RETENTION_S = 300.0
DOWNLOAD_TASK_CLEANUP_INTERVAL_S = 30.0
ATTACHED_MATCH_TIMEOUT_S = 2.0
ATTACHED_UNCONSUMED_TTL_S = 30.0
# models often pass the whole snapshot line ("[e4] button \"Place order\"") instead of just "e4"
_REF_RE = re.compile(r"\b(e\d+)\b", re.IGNORECASE)

DEFAULT_PROFILE = "default"
PROFILE_KEY = "browser_profile"  # ctx.extra: the profile this run uses (task default, skill, or a tool argument)
_PROFILE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")

# Set by BrowserService.start() so tools called without an app in ctx still find the service.
_CURRENT: BrowserService | None = None


class BrowserError(Exception):
    """A failure whose message is safe and useful to show the user and the model."""


class UsersTurn(BrowserError):
    """The user has the browser (#111), and Sentient waited long enough."""


class PageChanged(BrowserError):
    """The user had the browser since the element was found, so its ref can mean something else now."""


# ----------------------------------------------------------------------------- profiles
def profile_name(raw: Any) -> str:
    """A profile name from what the user typed: lowercase letters, numbers and dashes ("X growth" -> "x-growth")."""
    name = re.sub(r"[^a-z0-9]+", "-", str(raw or "").strip().lower()).strip("-")[:40].strip("-")
    if not _PROFILE_NAME_RE.match(name):
        raise BrowserError("Give the profile a name made of letters, numbers or dashes.")
    return name


def profile_dir(name: str) -> Path:
    """The browser folder of a launched profile. The first use of ``default`` moves the folder older versions used
    (``~/.sentient/browser/profile``); if it can't be moved (a window still open), the old folder keeps working."""
    if not _PROFILE_NAME_RE.match(name or ""):
        raise BrowserError(f"'{name}' isn't a valid profile name.")
    base = paths.home() / "browser"
    folder = base / "profiles" / name
    if name == DEFAULT_PROFILE:
        old = base / "profile"
        if old.is_dir() and not folder.exists():
            try:
                folder.parent.mkdir(parents=True, exist_ok=True)
                old.rename(folder)
            except OSError as exc:
                log.warning("browser: could not move the old profile folder: %s", exc)
                return old
    return folder


async def devtools_ws_url(endpoint: str) -> str:
    """The browser's DevTools websocket address behind ``endpoint`` (checked to be on this computer too)."""
    if endpoint.startswith(("ws://", "wss://")):
        return endpoint
    try:
        async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
            data = (await client.get(endpoint + "/json/version")).json()
    except Exception as exc:
        raise BrowserError(
            f"Nothing answered at {endpoint}. Start the browser with --remote-debugging-port set to that port, "
            "then try again."
        ) from exc
    ws = str((data or {}).get("webSocketDebuggerUrl") or "") if isinstance(data, dict) else ""
    if not ws.startswith(("ws://", "wss://")):
        raise BrowserError(f"The program at {endpoint} doesn't look like a browser's DevTools port.")
    if not safety.is_loopback_host(urlsplit(ws).hostname or ""):
        raise BrowserError(safety.NOT_LOCAL)
    return ws


# ----------------------------------------------------------------------------- engine discovery
def _engine_paths(channel: str) -> list[Path]:
    env = os.environ
    out: list[Path] = []
    if sys.platform == "win32":
        roots = [env.get("PROGRAMFILES(X86)"), env.get("PROGRAMFILES"), env.get("LOCALAPPDATA")]
        rel = {"msedge": "Microsoft/Edge/Application/msedge.exe", "chrome": "Google/Chrome/Application/chrome.exe"}
        out = [Path(r) / rel[channel] for r in roots if r and channel in rel]
    elif sys.platform == "darwin":
        app = {"msedge": "Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
               "chrome": "Google Chrome.app/Contents/MacOS/Google Chrome"}.get(channel)
        if app:
            out = [Path("/Applications") / app, Path.home() / "Applications" / app]
    else:
        names = {"msedge": ["microsoft-edge", "microsoft-edge-stable"],
                 "chrome": ["google-chrome", "google-chrome-stable"]}.get(channel, [])
        out = [Path(p) for p in (shutil.which(n) for n in names) if p]
        out += [Path("/opt/microsoft/msedge/msedge")] if channel == "msedge" else []
        out += [Path("/opt/google/chrome/chrome")] if channel == "chrome" else []
    return out


def _bundled_chromium_installed() -> bool:
    base = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if not base:
        if sys.platform == "win32":
            base = str(Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "ms-playwright")
        elif sys.platform == "darwin":
            base = str(Path.home() / "Library" / "Caches" / "ms-playwright")
        else:
            base = str(Path.home() / ".cache" / "ms-playwright")
    return bool(glob.glob(str(Path(base) / "chromium-*")))


def installed_engines(preference: str = "auto") -> list[str]:
    """Channels to try, in order. ``auto`` prefers Edge, then Chrome."""
    order = ["msedge", "chrome"] if preference == "auto" else [preference]
    found: list[str] = []
    for ch in order:
        if ch == "chromium":
            if _bundled_chromium_installed():
                found.append(ch)
        elif any(p.exists() for p in _engine_paths(ch)):
            found.append(ch)
    return found


ENGINE_NAMES = {"msedge": "Microsoft Edge", "chrome": "Google Chrome", "chromium": "Chromium"}


def _friendly_playwright_error(exc: BaseException) -> str:
    msg = str(exc)
    low = msg.lower()
    if "has been closed" in low or "target closed" in low or "browser has disconnected" in low:
        return "The browser window was closed. Call the tool again and it will reopen."
    if "timeout" in low:
        first = msg.splitlines()[0] if msg else ""
        return f"The page took too long to respond ({first[:160]}). Try again, scroll, or take a new snapshot."
    if "net::err_name_not_resolved" in low:
        return "That website couldn't be found. Check the address."
    if "net::err_internet_disconnected" in low:
        return "This computer seems to be offline."
    if "net::err_" in low:
        m = re.search(r"net::(ERR_[A-Z_]+)", msg)
        return f"The page couldn't be loaded ({m.group(1) if m else 'network error'})."
    return msg.splitlines()[0][:300] if msg else type(exc).__name__


async def _shield_wait(aw: Any, timeout: float | None = None) -> None:
    """Await a cleanup future or coroutine to completion even if the current task is cancelled."""
    fut = asyncio.ensure_future(aw)
    loop = asyncio.get_running_loop()
    end_time = (loop.time() + timeout) if timeout is not None else None
    while not fut.done():
        remaining = (end_time - loop.time()) if end_time is not None else None
        if remaining is not None and remaining <= 0:
            fut.cancel()
            break
        try:
            if remaining is not None:
                await asyncio.wait_for(asyncio.shield(fut), timeout=remaining)
            else:
                await asyncio.shield(fut)
        except asyncio.CancelledError:
            pass
        except BaseException:
            break


class BrowserService(Service):
    name = "browser"

    def __init__(self, app):
        super().__init__(app)
        self._pw: Any = None
        self._context: Any = None
        self._browser: Any = None  # attach profiles: the user's browser we are connected to
        self._attached = False
        self._download_pages: set[Any] = set()
        self._internal_pages: set[Any] = set()
        # a new tab -> the tab that was active when it opened (its opener when known), to go back to when the new
        # tab closes or turns out to be Edge's downloads hub (#307)
        self._came_from: dict[Any, Any] = {}
        self._profile = DEFAULT_PROFILE  # the running profile, or the next one to start
        self._used_by = ""  # the chat whose tools used the open browser last
        self._for_user = False  # the open window was shown for the user (Open to sign in): don't switch under them
        self._engine: str | None = None
        self._headless = True
        self._active: Any = None
        self._tab_sites: dict[Any, set[str]] = {}  # tab -> every site it or a frame in it showed (its session storage)
        self._snap: dict | None = None  # {"page", "url", "refs": {ref: element descriptor}}
        self._focused: dict | None = None
        self._risk_evals: dict[tuple[str, str], tuple[float, Risk]] = {}
        self._unasked: set[tuple[str, int]] = set()  # (ref, hash of the text) not asked about: it would be refused (#600)
        self._dialogs: list[str] = []
        self._accept_confirm = False
        self._lock = asyncio.Lock()       # one browser action at a time
        self._life_lock = asyncio.Lock()  # launch / close
        self._closing = False
        self._last_used = time.monotonic()
        self._last_error: str | None = None
        self._idle_task: asyncio.Task | None = None
        self._frame_task: asyncio.Task | None = None
        self._bg: set[asyncio.Task] = set()
        self._last_frame_at = 0.0
        self._site_seen = False  # a tab of the open browser showed a website (its storage may need writing out)
        self._last_tabs_sig: Any = None
        self.idle_check_s = 30.0
        self._download_tasks: set[asyncio.Task[str]] = set()
        self._download_names: dict[asyncio.Task[str], str] = {}
        self._download_completed_at: dict[asyncio.Task[str], float] = {}
        self._download_cleanup_task: asyncio.Task | None = None
        self._download_lock = asyncio.Lock()
        self._browser_cdp: Any = None
        self._attached_downloads: list[dict[str, Any]] = []
        self._attached_match_timeout_s = ATTACHED_MATCH_TIMEOUT_S
        self._target_openers: dict[str, tuple[str, ...]] = {}
        self._recording: Recording | None = None  # a workflow the user is showing, or showed and hasn't saved (#166)
        self._recorder: Recorder | None = None
        self._recording_starts = False  # the window for one is being opened
        self._recording_timer: asyncio.TimerHandle | None = None
        self._hold: dict | None = None  # the user has the browser: {why, site, asked, since} (#111, #191)
        self._handed_back = asyncio.Event()
        self.turns = 0  # how often the browser came back from the user
        self._user_did_it = True
        self._left_at: tuple[str, str] | None = None  # (profile, url) a run stopped at because only the user could go on
        self._hold_run: tuple[str, str] | None = None  # the paused task run that goes on when the browser is handed back
        self.signins = signins.SignIns(app)
        self._was_for_user = False  # the window was opened for the user: closed when idle, like a hidden one
        self._turn_task: asyncio.Task | None = None
        self._session_cookies: dict[str, list[dict]] = {}  # by profile, in memory only (see _keep_session)
        self.replay_left: dict | None = None  # a replay that stopped: {run, then, call, asks_for, done}
        self.replay_tabs: list[Any] = []  # the tabs a replay opened, in order

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        global _CURRENT
        _CURRENT = self
        from sentient.browser.tools import BrowserPlugin

        reg = self.app.registry
        if reg.plugin(PLUGIN_ID) is None:
            reg.register(BrowserPlugin())
        self.sync_visibility()
        self._loops.append(asyncio.create_task(self._watch_config(), name="browser:config"))

    async def stop(self) -> None:
        await super().stop()
        for t in (self._idle_task, self._frame_task):
            if t is not None and not t.done():
                t.cancel()
        await self._shutdown(publish=False)
        for t in list(self._bg):
            t.cancel()
        if self._pw is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._pw.stop(), timeout=15)
            self._pw = None
        global _CURRENT
        if _CURRENT is self:
            _CURRENT = None

    def availability(self, profile: str | None = None) -> tuple[bool, str | None]:
        cfg = self.app.config.browser
        if not cfg.enabled:
            return False, "The browser is turned off in Settings."
        prof = cfg.profiles.get(profile or DEFAULT_PROFILE)
        if prof is not None and prof.kind == "attach":
            return True, None
        engine = (prof.engine if prof is not None else "") or cfg.engine
        if not installed_engines(engine):
            if engine == "auto":
                return False, ("No supported browser was found. Install Microsoft Edge or Google Chrome so "
                               "Sentient can use websites for you.")
            return False, f"{ENGINE_NAMES.get(engine, engine)} isn't installed on this computer."
        return True, None

    def sync_visibility(self) -> None:
        cfg = self.app.config.browser
        ok = self.availability()[0] or (cfg.enabled and any(p.kind == "attach" for p in cfg.profiles.values()))
        reg = self.app.registry
        if reg.plugin(PLUGIN_ID) is not None:
            reg.set_hidden(PLUGIN_ID, not ok)

    async def _watch_config(self) -> None:
        async with self.app.bus.subscribe() as q:
            while True:
                ev = await q.get()
                if ev.get("type") != "config.updated":
                    continue
                self.sync_visibility()
                cfg = self.app.config.browser
                if self._context is not None and (not cfg.enabled or self._profile not in cfg.profiles):
                    await self.close()

    async def halt(self) -> int:
        """Stop everything: nobody waits for the user in the browser any more. Their window stays open."""
        if self._hold is not None:
            await self.hand_back(done=False)
        return await super().halt()

    @property
    def running(self) -> bool:
        return self._context is not None

    # ------------------------------------------------------------------ status and events
    async def _tabs(self) -> list[dict]:
        ctx = self._context
        if ctx is None:
            return []
        out = []
        for i, page in enumerate(self._usable_pages(ctx)):
            title = ""
            with contextlib.suppress(Exception):
                title = await asyncio.wait_for(page.title(), timeout=2)
            out.append({"index": i, "url": page.url, "title": title, "active": page is self._active})
        return out

    def _usable_pages(self, context: Any) -> list[Any]:
        return [
            page for page in list(context.pages)
            if not page.is_closed() and page not in self._internal_pages
        ]

    @property
    def with_user(self) -> bool:
        """The user has the browser right now; Sentient's own steps wait."""
        return self._hold is not None

    @property
    def active_profile(self) -> str:
        """The profile that is open, "" when the browser is closed."""
        return self._profile if self._context is not None else ""

    async def status(self) -> dict:
        running = self._context is not None
        name = self._profile if running else DEFAULT_PROFILE
        ok, why = self.availability(name)
        cfg = self.app.config.browser
        prof = cfg.profiles.get(name)
        attach = prof is not None and prof.kind == "attach"
        engines = installed_engines((prof.engine if prof else "") or cfg.engine) if ok and not attach else []
        return {
            "available": ok,
            "running": running,
            "engine": self._engine if running else (engines[0] if engines else None),
            "headless": self._headless if running else cfg.headless,
            "tabs": await self._tabs(),
            "error": why or self._last_error,
            "profile": name,
            "attached": self._attached,
            "recording": self._recording_status(),
            "hold": {k: self._hold[k] for k in ("why", "site", "asked", "since")} if self._hold else None,
        }

    async def _publish_status(self) -> None:
        st = await self.status()
        self._last_tabs_sig = [(t["url"], t["title"], t["active"]) for t in st["tabs"]]
        self.app.bus.publish("browser.updated", st)

    def _spawn(self, coro) -> None:
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            coro.close()
            return
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

    # ------------------------------------------------------------------ profiles
    def _profile_cfg(self, name: str) -> Any:
        prof = self.app.config.browser.profiles.get(name)
        if prof is None:
            names = ", ".join(self.app.config.browser.profiles)
            raise BrowserError(f"There is no browser profile named '{name}'. Profiles: {names}.")
        return prof

    def _wanted(self, ctx: Any = None) -> str:
        """The profile a tool call uses: the run's own (task default, skill or tool argument), else the open one when this
        chat was the last to use it ("yes, go ahead" is about the page it left open), else ``default``.

        Profiles are signed in as different people, so a run that picked none never keeps using another run's
        profile. Internal calls without a ctx (the user's Open window) stay on the open profile."""
        if ctx is None:
            return self._profile if self._context is not None else DEFAULT_PROFILE
        name = str(((getattr(ctx, "extra", None) or {}).get(PROFILE_KEY)) or "").strip()
        if not name and self._context is not None and self._used_by and self._used_by == self._chat_of(ctx):
            name = self._profile
            self.use_profile(ctx, name)
        name = name or DEFAULT_PROFILE
        self._profile_cfg(name)
        return name

    @staticmethod
    def _chat_of(ctx: Any) -> str:
        """The chat a call belongs to, "" for a task's run: each of those starts from the task's own profile."""
        return "" if (getattr(ctx, "extra", None) or {}).get("task_id") else str(getattr(ctx, "session_id", None) or "")

    def use_profile(self, ctx: Any, name: str) -> None:
        """Pin ``name`` for the rest of this run (a tool's ``profile`` argument)."""
        name = str(name or "").strip()
        if not name:
            return
        self._profile_cfg(name)
        extra = getattr(ctx, "extra", None)
        if isinstance(extra, dict):
            extra[PROFILE_KEY] = name

    def profiles(self) -> dict:
        running = self._profile if self._context is not None else None
        return {
            "active": running,
            "profiles": [
                {"name": name, "kind": p.kind, "engine": p.engine, "endpoint": p.endpoint, "notes": p.notes,
                 "running": name == running}
                for name, p in self.app.config.browser.profiles.items()
            ],
        }

    def _save_profiles(self, profiles: dict) -> None:
        self.app.config.browser.profiles = profiles
        save = getattr(self.app, "save_config", None)
        if callable(save):
            save()

    def _profile_fields(self, kind: str, engine: str, endpoint: str, notes: str) -> Any:
        if kind not in {"launch", "attach"}:
            raise BrowserError("A profile is either one Sentient starts (launch) or one it attaches to (attach).")
        fields = {"kind": kind, "engine": engine or "", "endpoint": "", "notes": str(notes or "").strip()[:500]}
        if kind == "attach":
            fields["engine"] = ""
            fields["endpoint"], problem = safety.devtools_endpoint(endpoint)
            if problem:
                raise BrowserError(problem)
        try:
            return BrowserProfileConfig(**fields)
        except ValueError as exc:
            raise BrowserError("That browser choice isn't one Sentient knows.") from exc

    async def create_profile(self, name: str, kind: str = "launch", engine: str = "", endpoint: str = "",
                             notes: str = "") -> dict:
        clean = profile_name(name)
        if clean in self.app.config.browser.profiles:
            raise BrowserError(f"There is already a profile named '{clean}'.")
        prof = self._profile_fields(kind, engine, endpoint, notes)
        self._save_profiles({**self.app.config.browser.profiles, clean: prof})
        self.sync_visibility()
        return self.profiles()

    async def update_profile(self, name: str, *, new_name: str | None = None, engine: str | None = None,
                             endpoint: str | None = None, notes: str | None = None) -> dict:
        """Rename a profile (its folder moves with it) or change its browser, address or notes."""
        prof = self._profile_cfg(name)
        target = profile_name(new_name) if new_name is not None else name
        if target != name:
            if name == DEFAULT_PROFILE:
                raise BrowserError("The default profile can't be renamed.")
            if target in self.app.config.browser.profiles:
                raise BrowserError(f"There is already a profile named '{target}'.")
        updated = self._profile_fields(
            prof.kind,
            prof.engine if engine is None else engine,
            prof.endpoint if endpoint is None else endpoint,
            prof.notes if notes is None else notes,
        )
        restart = target != name or updated.engine != prof.engine or updated.endpoint != prof.endpoint
        async with self._lock:
            if restart and self._context is not None and self._profile == name:
                await self._shutdown()
            moved = False
            # only a launch profile's rename touches folders (never the default one, which can't be renamed)
            old, new = (profile_dir(name), profile_dir(target)) if target != name and prof.kind == "launch" else (None, None)
            if old is not None and new is not None and old.exists():
                if new.exists():
                    raise BrowserError(f"A browser folder named '{target}' is already there. Pick another name.")
                try:
                    old.rename(new)
                    moved = True
                except OSError as exc:
                    raise BrowserError(
                        "Couldn't rename the profile's folder. Close any browser window using it and try again."
                    ) from exc
            previous = self.app.config.browser.profiles
            try:
                self._save_profiles({
                    (target if k == name else k): (updated if k == name else v) for k, v in previous.items()
                })
            except Exception as exc:  # keep the folder and the settings in step
                self.app.config.browser.profiles = previous
                if moved and old is not None and new is not None:
                    try:
                        new.rename(old)
                    except OSError as undo_exc:
                        log.error("browser: could not move profile folder %s back to %s: %s", new, old, undo_exc)
                        raise BrowserError(
                            f"Couldn't save the profile change, and its folder is now named '{target}'. Rename the "
                            f"folder {new} back to '{name}' to keep its sign-ins."
                        ) from exc
                raise BrowserError("Couldn't save the profile change, so nothing was changed.") from exc
            if target != name:
                self._session_cookies[target] = self._session_cookies.pop(name, [])
                await self.signins.rename(name, target)
                rename = getattr(getattr(self.app, "tasks", None), "rename_browser_profile", None)
                if callable(rename):
                    await rename(name, target)
        return self.profiles()

    async def delete_profile(self, name: str) -> dict:
        """Remove a profile. A launched profile's folder (its sign-ins) is deleted; an attached browser is untouched."""
        prof = self._profile_cfg(name)
        if name == DEFAULT_PROFILE:
            raise BrowserError("The default profile can't be deleted.")
        async with self._lock:
            if self._context is not None and self._profile == name:
                await self._shutdown()
            if prof.kind == "launch":
                folder = profile_dir(name)
                if folder.exists():
                    try:
                        shutil.rmtree(folder)
                    except OSError as exc:
                        raise BrowserError(
                            "Couldn't delete the profile's folder. Close any browser window using it and try again."
                        ) from exc
            self._save_profiles({k: v for k, v in self.app.config.browser.profiles.items() if k != name})
            self._session_cookies.pop(name, None)
            await self.signins.remove(name)
        self.sync_visibility()
        return self.profiles()

    # ------------------------------------------------------------------ launch / close
    async def _start_playwright(self) -> None:
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:  # pragma: no cover - dependency is part of the app
            raise BrowserError("The browser component (Playwright) is missing from this installation.") from exc
        if self._pw is None:
            try:
                self._pw = await asyncio.wait_for(async_playwright().start(), timeout=LAUNCH_TIMEOUT_S)
            except NotImplementedError as exc:
                raise BrowserError("The browser can't start in this mode of the app (unsupported event loop).") from exc

    async def _launch(self, headless: bool) -> None:
        """Start (or attach to) the browser of ``self._profile``. Hold ``_life_lock``."""
        self._used_by = ""
        prof = self._profile_cfg(self._profile)
        ok, why = self.availability(self._profile)
        if not ok:
            raise BrowserError(why)
        await self._start_playwright()
        if prof.kind == "attach":
            context = await self._attach(prof)
            headless = False
        else:
            context = await self._launch_persistent(prof, headless)
        self._last_error = None
        self._context = context
        self._site_seen = False
        self._headless = headless
        self._snap = None
        context.set_default_timeout(15_000)
        context.set_default_navigation_timeout(30_000)
        kept = [] if self._attached else self._session_cookies.pop(self._profile, [])
        if kept:
            try:
                await context.add_cookies(kept)
            except Exception as exc:
                log.warning("browser: %d sign-in cookies could not be put back: %s", len(kept), type(exc).__name__)
        context.on("close", lambda: self._on_context_closed(context))
        context.on("page", self._on_page)
        for page in context.pages:
            self._wire_page(page)
            if self._is_downloads_hub(page.url):
                self._internal_pages.add(page)
        if self._attached:  # work in a tab of our own, never in one the user is using
            self._active = await self._new_page(context)
        else:
            pages = self._usable_pages(context)
            self._active = pages[0] if pages else await context.new_page()
        self._last_used = time.monotonic()
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._idle_watch(), name="browser:idle")
        await self._publish_status()

    async def _launch_persistent(self, prof: Any, headless: bool) -> Any:
        cfg = self.app.config.browser
        folder = profile_dir(self._profile)
        folder.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []
        for channel in installed_engines(prof.engine or cfg.engine):
            kwargs: dict[str, Any] = {
                "user_data_dir": str(folder),
                "headless": headless,
                "accept_downloads": True,
                "timeout": 45_000,
                "args": ["--no-first-run", "--no-default-browser-check", "--hide-crash-restore-bubble", STORAGE_FLAG],
            }
            if channel != "chromium":
                kwargs["channel"] = channel
            if channel == "msedge":
                kwargs["args"] += EDGE_FLAGS
            if headless:
                kwargs["viewport"] = HEADLESS_VIEWPORT
            else:
                kwargs["no_viewport"] = True
            try:
                context = await asyncio.wait_for(
                    self._pw.chromium.launch_persistent_context(**kwargs), timeout=LAUNCH_TIMEOUT_S
                )
                self._engine = channel
                return context
            except Exception as exc:
                log.warning("browser: launching %s failed: %s", channel, exc)
                errors.append(f"{ENGINE_NAMES.get(channel, channel)}: {str(exc).splitlines()[0][:200]}")
        self._last_error = (
            "The browser couldn't start. If a Sentient browser window is still open, close it and try again. "
            + " ".join(errors)
        ).strip()
        raise BrowserError(self._last_error)

    async def _attach(self, prof: Any) -> Any:
        """Connect to a browser the user started with a DevTools port on this computer (loopback only)."""
        endpoint, problem = safety.devtools_endpoint(prof.endpoint)
        if problem:
            raise BrowserError(problem)
        ws = await devtools_ws_url(endpoint)
        try:
            browser = await asyncio.wait_for(
                self._pw.chromium.connect_over_cdp(ws, timeout=30_000), timeout=LAUNCH_TIMEOUT_S
            )
        except Exception as exc:
            self._last_error = f"Couldn't attach to the browser at {endpoint}: {str(exc).splitlines()[0][:200]}"
            raise BrowserError(self._last_error) from exc
        context = browser.contexts[0] if browser.contexts else await browser.new_context()
        cdp = None
        try:
            cdp = await browser.new_browser_cdp_session()
            cdp.on("Target.targetCreated", self._on_cdp_target_created)
            cdp.on("Target.targetInfoChanged", self._on_cdp_target_created)
            cdp.on("Browser.downloadWillBegin", self._on_cdp_download_will_begin)
            cdp.on("Browser.downloadProgress", self._on_cdp_download_progress)
            await cdp.send("Target.setDiscoverTargets", {"discover": True})
            await cdp.send("Browser.setDownloadBehavior", {"behavior": "default", "eventsEnabled": True})
        except BaseException as exc:
            if cdp is not None:
                detach_fn = getattr(cdp, "detach", None)
                if callable(detach_fn):
                    try:
                        res = detach_fn()
                        if asyncio.iscoroutine(res) or isinstance(res, asyncio.Future):
                            await _shield_wait(res)
                    except BaseException:
                        pass
            self._browser_cdp = None
            self._clear_attached_downloads()
            self._attached = False
            self._browser = None
            close_fn = getattr(browser, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if asyncio.iscoroutine(res) or isinstance(res, asyncio.Future):
                        await _shield_wait(res, timeout=CLOSE_TIMEOUT_S)
                except BaseException:
                    pass
            if isinstance(exc, asyncio.CancelledError) or not isinstance(exc, Exception):
                raise
            self._last_error = (
                f"Couldn't attach to the browser at {endpoint}: "
                f"failed to set up download tracking: {str(exc).splitlines()[0][:200]}"
            )
            raise BrowserError(self._last_error) from exc

        browser.on("disconnected", lambda *_: self._on_context_closed(context))
        self._browser = browser
        self._browser_cdp = cdp
        self._attached = True
        self._engine = None
        return context

    def _not_while_recording(self) -> None:
        if self.recording_active:
            raise BrowserError("The user is showing Sentient a task in the browser right now, so you can't use it. Wait until they "
                               "press Done in the Browser panel.")

    async def _ensure(self, ctx: Any = None) -> Any:
        """The context of the profile this call uses, switching profiles or launching (configured mode) when needed."""
        if ctx is not None:
            self._not_while_recording()
        want = self._wanted(ctx)
        async with self._life_lock:
            if self._context is not None and self._profile != want:
                if self._for_user:
                    raise BrowserError(
                        f"The browser is open in a window on the '{self._profile}' profile, maybe so the user can "
                        f"sign in. Ask the user to close that window, then try again to use '{want}'."
                    )
                await self._close_context()
            if self._context is None:
                self._profile = want
                await self._launch(headless=self.app.config.browser.headless)
            if ctx is not None:
                self._used_by = self._chat_of(ctx)
            return self._context

    async def _page(self, ctx: Any = None) -> Any:
        c = await self._ensure(ctx)
        if self._active is None or self._active.is_closed():
            pages = self._usable_pages(c)
            self._active = pages[-1] if pages and not self._attached else await self._new_page(c)
        return self._active

    async def _new_page(self, context: Any) -> Any:
        try:
            page = await context.new_page()
        except Exception as exc:
            log.warning("the browser opened no new tab: %s", exc)
            raise BrowserError("The browser didn't open a new tab. Guest windows can't; otherwise close it and try again.") from exc
        if self._attached:
            self._enable_attached_page_downloads(page)
        return page

    async def _close_context(self) -> None:
        """Close the running profile. An attached browser is only disconnected, never closed. Hold ``_life_lock``."""
        if self.recording_active:
            self._spawn(self._end_recording())
        ctx, browser, attached = self._context, self._browser, self._attached
        if ctx is None and browser is None:
            return
        self._closing = True
        try:
            with contextlib.suppress(Exception):
                if attached:
                    await asyncio.wait_for(browser.close(), timeout=CLOSE_TIMEOUT_S)
                else:
                    await self._keep_session(ctx)
                    await self._flush_storage(ctx)
                    await asyncio.wait_for(ctx.close(), timeout=CLOSE_TIMEOUT_S)
        finally:
            self._closing = False
            self._context = None
            self._browser = None
            self._attached = False
            self._for_user = False
            self._active = None
            self._snap = None
            self._focused = None
            self._download_pages.clear()
            self._internal_pages.clear()
            self._came_from.clear()
            if self._browser_cdp is not None:
                with contextlib.suppress(Exception):
                    await self._browser_cdp.detach()
                self._browser_cdp = None
            self._clear_attached_downloads()

    async def _keep_session(self, ctx: Any) -> None:
        """Many sites keep a sign-in in a cookie that a closing browser forgets. The hidden browser closes when idle and
        when its window is shown, so those cookies go back in at the next start. Kept in memory only, never on disk."""
        try:
            cookies = await asyncio.wait_for(ctx.cookies(), 5)
            self._session_cookies[self._profile] = [c for c in cookies if c.get("expires", -1) == -1]
        except Exception as exc:  # it crashed or is closed already
            log.info("browser: the cookies could not be read before closing: %s", type(exc).__name__)

    async def _flush_storage(self, ctx: Any) -> None:
        """Let a launched browser write site storage to disk before it closes: close its tabs with their unload
        handlers (so their last writes run and reach the browser), then wait out the storage commit delay. Skipped
        when no website was ever shown in this browser."""
        pages = [p for p in list(ctx.pages) if not p.is_closed()]
        if not (self._site_seen or any(str(p.url or "").startswith(("http://", "https://")) for p in pages)):
            return
        for page in pages:
            await self._close_page(page)
        await asyncio.sleep(STORAGE_FLUSH_S)

    async def _close_page(self, page: Any) -> None:
        """Close a tab running its beforeunload/unload handlers (a beforeunload prompt is accepted by _on_dialog);
        a tab that doesn't close in time is closed without them."""
        closed = asyncio.ensure_future(page.wait_for_event("close", timeout=PAGE_CLOSE_TIMEOUT_S * 1000))
        closed.add_done_callback(lambda f: f.cancelled() or f.exception())  # never "exception was never retrieved"
        try:
            await page.close(run_before_unload=True)
            await asyncio.wait_for(asyncio.shield(closed), timeout=PAGE_CLOSE_TIMEOUT_S)
            return
        except Exception:
            closed.cancel()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(page.close(), timeout=PAGE_CLOSE_TIMEOUT_S)

    async def _shutdown(self, publish: bool = True) -> None:
        async with self._life_lock:
            await self._close_context()
        if self._frame_task and not self._frame_task.done():
            self._frame_task.cancel()
        idle = self._idle_task
        if idle is not None and not idle.done() and idle is not asyncio.current_task():
            idle.cancel()
        self._idle_task = None
        self._was_for_user = False
        if publish:
            await self._publish_status()

    async def close(self) -> dict:
        if self._hold is not None:
            await self.hand_back()
        await self._shutdown()
        return await self.status()

    async def open_for_user(self, url: str | None = None, profile: str | None = None) -> dict:
        """Show a profile in a visible window so the user can sign in or finish a step (attached: a new tab)."""
        if self.recording_active:
            raise BrowserError("You're showing Sentient a task right now. Press Done or Discard first.")
        await self._restart(headless=False, url=url, profile=profile)
        self._watch_turn(self._active.url if url and self._active is not None else "")
        return await self.status()

    async def _restart(self, headless: bool, url: str | None = None, profile: str | None = None) -> None:
        name = (profile or "").strip() or (self._profile if self._context is not None else DEFAULT_PROFILE)
        self._profile_cfg(name)
        ok, why = self.availability(name)
        if not ok:
            raise BrowserError(why)
        target = safety.normalize_url(url or "")
        if target:
            problem = self._url_problem(target)
            if problem:
                raise BrowserError(problem)
        async with self._lock:
            same = self._context is not None and self._profile == name
            if not target and same and self._active is not None and not self._active.is_closed():
                current = self._active.url
                if current.startswith(("http://", "https://")):
                    target = current
            if same and (self._headless == headless or self._attached):
                page = await self._context.new_page() if target and not self._attached else await self._page()
            else:
                await self._shutdown(publish=False)
                async with self._life_lock:
                    self._profile = name
                    await self._launch(headless=headless)
                page = await self._page()
            self._active = page
            self._for_user = not headless and not self._attached
            if target and page.url != target:
                with contextlib.suppress(Exception):
                    await page.goto(target, wait_until="domcontentloaded")
            with contextlib.suppress(Exception):
                await page.bring_to_front()
            self._last_used = time.monotonic()
        await self._publish_status()

    # ------------------------------------------------------------------ the user's turn (#111, #191)
    async def take_over(self, *, why: str = "", asked: bool = False, run: tuple[str, str] | None = None,
                        page: dict | None = None) -> dict:
        """The user gets the browser, in a visible window, and Sentient's own browser steps wait until they hand it back.
        ``asked``: Sentient asked for it, for a step only the user can do (``why``: "sign in to example.com").
        ``run``: the paused task run (task id, run id) this is for; it goes on when the browser is handed back.
        ``page``: the ``{url, profile}`` that run stopped at."""
        await self._take(why=why, asked=asked, run=run, page=page)
        return await self.status()

    async def _take(self, *, why: str = "", asked: bool = False, run: tuple[str, str] | None = None,
                    page: dict | None = None) -> dict | None:
        """``take_over``; returns the turn it began, or None when the user has the browser already."""
        if self.recording_active:
            raise BrowserError("You're showing Sentient a task right now. Press Done or Discard first.")
        profile, url = (None, None) if self._context is not None else (self._left_at or (None, None))
        there = (page.get("profile") or DEFAULT_PROFILE, page["url"]) if page and page.get("url") else None
        here = (self._profile, self._active.url if self._active is not None else "") if self._context is not None else None
        other = there is not None and there != here
        if self._hold is not None:
            if run is not None and run != self._hold_run:
                if self._hold_run is not None or other:  # handing back would answer a run whose page never opened
                    raise BrowserError("You have the browser for something else right now. Hand it back first, then open this one.")
                self._hold_run = run
            return None
        if there is not None and other:
            profile, url = there
        if self._context is None and not url:
            raise BrowserError("Sentient has no page open right now. Use Sign in to a website to open one.")
        hold = self._hold = {"why": why, "site": "", "asked": asked, "since": datetime.now(UTC).isoformat(),
                             "ended": asyncio.Event(), "done": False}  # these two are this turn's own (``ask_user``)
        self._handed_back.clear()
        self._hold_run = run
        try:
            async with self._lock:  # Sentient's step that runs right now ends first; the next one waits
                if self._hold is not hold:  # over already ("Stop everything")
                    return hold
                tab = self._active
                if there is not None and not other and there != (self._profile, tab.url if tab is not None else ""):
                    other, (profile, url) = True, there  # that step went on to another page
                shown = (self._context is not None and not other and not self._headless
                         and tab is not None and not tab.is_closed())  # fmt: skip
                if shown:
                    await tab.bring_to_front()  # already in a window: no second tab
                    self._for_user = not self._attached
            if not shown:
                await self._restart(headless=False, url=url, profile=profile)
        except BaseException:
            if self._hold is hold:
                self._release(False)
            raise
        if self._hold is not hold:  # it ended while the window opened
            self._for_user = False
            self._was_for_user = self._context is not None
        elif self._active is not None:
            self._left_at = (self._profile, self._active.url)
            hold["site"] = urlsplit(self._active.url).hostname or ""
            self._watch_turn(self._active.url if asked or run else "")
            try:
                await self._publish_status()
            except asyncio.CancelledError:
                if asked and self._hold is hold:  # the one who asked was stopped: nobody waits for it
                    self._release(False)
                raise
        return hold

    async def hand_back(self, done: bool = True, *, answered: tuple[str, str] | None = None) -> dict:
        """The user is finished (or, with ``done`` false, could not do it): Sentient goes on. ``answered``: only when the
        user has the browser for this task run, which was already answered."""
        if self._hold is not None and (answered is None or answered == self._hold_run):
            if answered is not None:
                self._hold_run = None
            if self._active is not None and not self._active.is_closed():
                self._left_at = (self._profile, self._active.url)
            self._release(done)
            await self._publish_status()
            if self.app.config.browser.live_view and self._context is not None:
                self._spawn(self._trailing_frame(0))  # the live view still shows the page from before the user's turn
        return await self.status()

    def _release(self, done: bool) -> None:
        hold, self._hold = self._hold, None
        self.turns += 1
        if hold is not None:
            hold["done"] = done
            hold["ended"].set()
        self._for_user = False
        self._user_did_it = done
        self._snap = None  # the page is another one now: old refs must not click anything
        self._focused = None
        self._last_used = time.monotonic()
        self._was_for_user = self._context is not None
        self._handed_back.set()
        run, self._hold_run = self._hold_run, None
        if run is not None and done:
            self._spawn(self._go_on(run))

    async def _go_on(self, run: tuple[str, str]) -> None:
        """Answer the task run that waited for the user's step."""
        try:
            await self.app.tasks.user_step_done(*run)
        except Exception as exc:  # answered or cancelled meanwhile
            log.info("browser: the paused task didn't go on: %s", exc)

    def _watch_turn(self, site_url: str) -> None:
        """While a window is open for the user: note which sites they sign in to, for Settings > Browser."""
        if self._attached or self._context is None:
            return
        if self._turn_task is not None and not self._turn_task.done():
            self._turn_task.cancel()
        self._was_for_user = True
        self._turn_task = asyncio.create_task(self._turn(self._context, self._profile, site_url), name="browser:turn")

    async def _turn(self, context: Any, profile: str, site_url: str) -> None:
        asked = {signins.site_of(site_url)} - {""}  # opened to sign in there; others count once they show a password field
        while self._context is context:
            with contextlib.suppress(Exception):
                cookies = await context.cookies()
                self._session_cookies[profile] = [c for c in cookies if c.get("expires", -1) == -1]
                origins: dict[str, set[str]] = {}
                for page in self._usable_pages(context):
                    site = signins.site_of(page.url)
                    if not site:
                        continue
                    if await page.evaluate("!!document.querySelector('input[type=password], input[autocomplete=\"one-time-code\"]')"):
                        asked.add(site)
                    kept = any(signins.covers(site, c["domain"]) for c in cookies)
                    if site in asked and (kept or await page.evaluate("localStorage.length > 0")):
                        parts = urlsplit(page.url)
                        origins.setdefault(site, set()).add(f"{parts.scheme}://{parts.netloc}")
                if origins:
                    await self.signins.add(profile, origins)
            if not self._for_user and self._hold is None:
                return
            await asyncio.sleep(TURN_TICK_S)

    async def sign_ins(self) -> list[dict]:
        """The sites the user signed in to in Sentient's browser: ``[{profile, site, at}]``."""
        return await self.signins.list(self.app.config.browser.profiles)

    async def sign_out(self, profile: str, site: str) -> list[dict]:
        """Forget a sign-in: the site's cookies and everything it stored in this profile are deleted."""
        prof = self._profile_cfg(profile)
        if prof.kind == "attach":
            raise BrowserError("That is your own browser. Sign out in it yourself.")
        if self.recording_active or self._hold is not None or self._for_user:
            raise BrowserError("The browser is open for you right now. Close its window or hand it back first.")
        async with self._lock:
            if self._turn_task is not None and not self._turn_task.done():  # it would note the sign-in again
                self._turn_task.cancel()
                await asyncio.gather(self._turn_task, return_exceptions=True)
            opened = self._context is None or self._profile != profile
            if opened:
                await self._shutdown(publish=False)
                async with self._life_lock:
                    self._profile = profile
                    await self._launch(headless=True)
            context = self._context
            # An open page could write its sign-in back, and what a site keeps for one tab (session storage) goes only
            # with the tab: each tab that showed the site is replaced, and opens its page again after the clearing.
            again, active = [], self._active
            for page in self._usable_pages(context):
                if site in self._tab_sites.get(page, ()) or any(signins.site_of(f.url) == site for f in page.frames):
                    url = page.url if page.url.startswith("http") and signins.site_of(page.url) != site else ""
                    again.append((await context.new_page(), url))
                    if page is active:
                        active = again[-1][0]
                    await self._close_page(page)
            cookies = await context.cookies()
            for domain in {c["domain"] for c in cookies if signins.covers(site, c["domain"])}:
                await context.clear_cookies(domain=domain)
            kept = self._session_cookies.get(profile, [])  # put back at the next start
            self._session_cookies[profile] = [c for c in kept if not signins.covers(site, c["domain"])]
            page = await context.new_page()
            try:
                cdp = await context.new_cdp_session(page)
                hosts = {c["domain"].lstrip(".") for c in cookies if signins.covers(site, c["domain"])}
                for origin in await self.signins.origins(profile, site, hosts):
                    await cdp.send("Storage.clearDataForOrigin", {"origin": origin, "storageTypes": "all"})
            finally:
                await page.close()
            for tab, url in again:
                if url:
                    with contextlib.suppress(Exception):  # the tab stays empty when its page doesn't open
                        await tab.goto(url, wait_until="commit")
            if active is not None and not active.is_closed():
                self._active = active
            self._snap = None
            if opened:
                await self._shutdown(publish=False)
        await self.signins.remove(profile, site)
        await self._publish_status()
        return await self.sign_ins()

    async def wait_for_user(self, ctx: Any) -> bool:
        """Wait while the user has the browser. False when it took too long, or they could not do it."""
        if self._hold is None:
            return True
        name = "You have the browser. Sentient goes on when you hand it back."
        deadline = time.monotonic() + USER_TURN_S
        while self._hold is not None:
            if time.monotonic() > deadline:
                return False
            ctx.progress({"kind": "status", "text": name})  # also tells a task run that nothing is stuck
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._handed_back.wait(), USER_TURN_TICK_S)
        return self._user_did_it

    @contextlib.asynccontextmanager
    async def _own_step(self, ctx: Any, turns: int | None = None) -> AsyncIterator[None]:
        """One browser action of Sentient's own at a time, and none while the user has the browser: also not one that
        was already waiting for the action before it when they took it. ``turns``: what the browser had counted when the
        element was found; not done when the user had the browser since."""
        while True:
            if not await self.wait_for_user(ctx):
                raise UsersTurn("The user has the browser and hasn't handed it back. Go on without it, or say so.")
            async with self._lock:
                if self._hold is None:
                    if turns is not None and turns != self.turns:
                        raise PageChanged("The user had the browser meanwhile. Look at the page again.")
                    yield
                    return

    def stopped_for_user(self) -> dict | None:
        """The page a run stopped at because only the user can go on. Take over opens it, also after the browser closed."""
        if self._active is None or self._active.is_closed() or not self._active.url.startswith("http"):
            return None
        self._left_at = (self._profile, self._active.url)
        return {"url": self._active.url, "profile": self._profile}

    async def ask_user(self, ctx: Any, why: str) -> dict:
        """Give the user the browser for a step only they can do, wait, and return the page as they left it."""
        while (other := self._hold) is not None:  # taken meanwhile: that turn is for something else and stays its own
            own, before = self._hold_run is None, self.turns
            if not await self.wait_for_user(ctx):
                raise UsersTurn("The user has the browser and hasn't handed it back. Go on without it, or say so.")
            if own and self.turns == before + 1 and not other["asked"]:
                note = "The user had the browser and gave it back. Look whether the step is done; if it isn't, ask again."
                return {"ok": True, "note": note, **await self._page_after_turn(ctx)}
        hold = await self._take(why=why, asked=True)
        assert hold is not None  # nothing ran between the look above and this
        done, deadline = False, time.monotonic() + USER_TURN_S
        try:
            while not hold["ended"].is_set() and time.monotonic() < deadline:
                ctx.progress({"kind": "status", "text": "You have the browser. Sentient goes on when you hand it back."})
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(hold["ended"].wait(), USER_TURN_TICK_S)
            done = hold["done"]
        finally:
            if self._hold is hold:  # stopped, or it took too long: nobody waits for it
                self._release(False)
                self._spawn(self._publish_status())
        if not done:
            return {"error": f"The user didn't do this step ({why}). Don't ask again: go on without it, or say what is missing."}
        note = "The user did this step and gave the browser back. Go on from this page."
        return {"ok": True, "note": note, **await self._page_after_turn(ctx)}

    async def _page_after_turn(self, ctx: Any) -> dict:
        if self._context is None and self._left_at is not None:  # they closed the window when they were done
            return await self.open(ctx, self._left_at[1], self._left_at[0])
        page = await self.snapshot(ctx)
        await self._after_action(ctx, self._active)  # the chat's card showed the page before the step
        return page

    # ------------------------------------------------------------------ showing a workflow (#166)
    @property
    def recording_active(self) -> bool:
        return self._recording is not None and self._recording.active

    def _recording_status(self) -> dict | None:
        rec = self._recording
        if rec is None:
            return None
        return {"active": rec.active, "saving": rec.saving, "steps": [step_text(s, {}) for s in rec.steps], "warnings": rec.warnings,
                "profile": rec.profile, "max_minutes": MAX_MINUTES}

    async def start_recording(self, url: str | None = None, profile: str | None = None, *, visible: bool = True) -> dict:
        """Open a window where the user does a task once while Sentient writes down the steps."""
        if self.recording_active or self._recording_starts:
            raise BrowserError("Sentient is already watching. Press Done or Discard first.")
        self._recording_starts = True
        try:
            return await self._start_recording(url, profile, visible)
        finally:
            self._recording_starts = False

    async def _start_recording(self, url: str | None, profile: str | None, visible: bool) -> dict:
        await self._restart(headless=not visible, url=url, profile=profile)
        async with self._lock:
            page = self._active
            start = page.url if page is not None and page.url.startswith(("http://", "https://")) else ""
            rec = self._recording = Recording(self._profile, start)
            if start:
                rec.add({"do": "open", "url": start}, url=start)
            self._recorder = Recorder(rec, lambda: self._spawn(self._publish_status()), self._spawn)
            try:
                await self._recorder.watch(page)
            except Exception as exc:
                self._recording = self._recorder = None
                raise BrowserError("Sentient couldn't watch this window. Close it and try again.") from exc
            self._recording_timer = asyncio.get_running_loop().call_later(
                MAX_MINUTES * 60, lambda: self._spawn(self._end_recording("time")))
        await self._publish_status()
        return await self.status()

    async def _end_recording(self, why: str = "") -> None:
        """Stop watching. The steps stay in memory until the user saves or discards them."""
        if self._recording_timer is not None:
            self._recording_timer.cancel()
            self._recording_timer = None
        rec, recorder = self._recording, self._recorder
        self._recorder = None
        if recorder is not None and rec is not None and rec.active:
            with contextlib.suppress(TimeoutError):  # the last field the user typed in may not have been noted yet
                await asyncio.wait_for(recorder.flush(), 2.0)
        if rec is not None:
            if why and rec.active:
                rec.warn(why)
            rec.active = False
        if recorder is not None:
            await recorder.stop()
        await self._publish_status()

    async def finish_recording(self) -> Recording:
        """The finished recording, for the skill. It stays until ``discard_recording``, so a failed draft can be retried
        after ``recording_not_saved``."""
        rec = self._recording
        if rec is None:
            raise BrowserError("Nothing is being recorded.")
        if rec.saving:
            raise BrowserError("Sentient is already saving this task.")
        rec.saving = True
        await self._end_recording()
        return rec

    async def recording_not_saved(self, rec: Recording) -> None:
        rec.saving = False
        await self._publish_status()

    async def discard_recording(self, only: Recording | None = None) -> dict:
        """Forget the recording; with ``only``, unless the user has started another one meanwhile."""
        rec = self._recording
        if only is not None and rec is not only:
            return await self.status()
        await self._end_recording()
        if self._recording is rec:  # another one may have started while this one ended
            self._recording = None
        await self._publish_status()
        return await self.status()

    async def _record_tab(self, page: Any) -> None:
        if self._recorder is None or not self.recording_active or (self._attached and page not in self._download_pages):
            return  # in the user's own browser only the tab Sentient opened, and what it opens, is watched
        opener = None
        with contextlib.suppress(Exception):
            opener = await page.opener()
        with contextlib.suppress(Exception):  # it closed again at once
            await self._recorder.watch(page, opened_by_click=opener is not None)

    # ------------------------------------------------------------------ what a replay needs (replay.py)
    def snapshot_elements(self) -> list[dict]:
        # Replay counts matches in the main document, just as the recorder does.
        return [el for el in (self._snap or {}).get("refs", {}).values() if "frames" not in el]

    def add_snapshot_element(self, el: dict) -> None:
        if self._snap is not None:
            self._snap["refs"][el["ref"]] = el

    async def new_tab(self, ctx: Any) -> None:
        async with self._own_step(ctx):
            self._active = await self._new_page(await self._ensure(ctx))

    def note_replay_tab(self) -> None:
        if self._active is not None and self._active not in self.replay_tabs:
            self.replay_tabs.append(self._active)

    def use_replay_tab(self, index: int) -> bool:
        if not 0 <= index < len(self.replay_tabs) or self.replay_tabs[index].is_closed():
            return False
        self._active = self.replay_tabs[index]
        return True

    def _on_context_closed(self, context: Any) -> None:
        if self._context is not context:
            return
        if self.recording_active:  # the user closed the window when they were done
            self._spawn(self._end_recording())
        if self._hold is not None and not self._closing:  # closing the window hands the browser back too
            self._release(True)
        self.replay_tabs = []
        self._context = None
        self._browser = None
        self._attached = False
        self._for_user = False
        self._active = None
        self._snap = None
        self._focused = None
        self._download_pages.clear()
        self._came_from.clear()
        self._browser_cdp = None
        self._clear_attached_downloads()
        if not self._closing:  # the user closed the visible window (or their attached browser)
            self._spawn(self._publish_status())

    def _wire_page(self, page: Any) -> None:
        page.on("close", lambda: self._on_page_closed(page))
        page.on("dialog", self._on_dialog)
        page.on("popup", lambda popup: self._on_popup(page, popup))
        page.on("framenavigated", lambda frame: self._on_navigated(page, frame))
        if not self._attached:
            page.on("download", self._on_download)

    def _enable_attached_page_downloads(self, page: Any) -> None:
        if page not in self._download_pages:
            self._download_pages.add(page)
            page.on("download", self._on_download)

    def _on_navigated(self, page: Any, frame: Any) -> None:
        if frame is page.main_frame and self._is_downloads_hub(frame.url):
            self._mark_internal_page(page)
            return
        # any website shown, by the assistant or by the user in a visible window
        if frame is page.main_frame and str(frame.url or "").startswith(("http://", "https://")):
            self._site_seen = True
        self._tab_sites.setdefault(page, set()).add(signins.site_of(frame.url))
        if not self._attached and self.signins.visited(self._profile, str(frame.url or "")):
            self._spawn(self.signins.save_visited())

    @staticmethod
    def _is_downloads_hub(url: Any) -> bool:
        return str(url or "").lower().startswith("edge://downloads-hub")

    def _mark_internal_page(self, page: Any) -> None:
        self._internal_pages.add(page)
        back = self._came_from.pop(page, None)
        if self._active is page:
            context = self._context
            pages = [
                candidate for candidate in (self._usable_pages(context) if context is not None else [])
                if not self._attached or candidate in self._download_pages
            ]
            self._active = back if back in pages else (pages[-1] if pages else None)

    def _on_page(self, page: Any) -> None:
        self._wire_page(page)
        if self._is_downloads_hub(page.url):
            self._mark_internal_page(page)
        elif not self._attached:  # a link opened a new tab: keep working in it
            if self._active is not None and self._active is not page:
                self._came_from.setdefault(page, self._active)
            self._active = page
        self._spawn(self._record_tab(page))
        self._spawn(self._publish_status())

    def _on_popup(self, opener: Any, popup: Any) -> None:
        self._came_from[popup] = opener
        # it starts with a copy of what the sites kept in the first tab
        self._tab_sites.setdefault(popup, set()).update(self._tab_sites.get(opener, ()))
        if self._is_downloads_hub(popup.url):
            self._mark_internal_page(popup)
            return
        if self._attached and opener in self._download_pages:
            self._enable_attached_page_downloads(popup)
            if self._active is opener:
                self._active = popup

    def _on_page_closed(self, page: Any) -> None:
        self._download_pages.discard(page)
        self._internal_pages.discard(page)
        self._tab_sites.pop(page, None)
        back = self._came_from.pop(page, None)
        if self._snap and self._snap.get("page") is page:
            self._snap = None
        ctx = self._context
        if self._active is page:
            remaining = [
                p for p in (self._usable_pages(ctx) if ctx else [])
                if p is not page and (not self._attached or p in self._download_pages)
            ]
            # back to the tab it came from (a file link's blank tab closes once the download starts, #307)
            self._active = back if back in remaining else (remaining[-1] if remaining else None)
        if ctx is not None and not self._closing:
            self._spawn(self._publish_status())

    async def _on_dialog(self, dialog: Any) -> None:
        self._dialogs.append(f"{dialog.type}: {dialog.message[:200]}")
        with contextlib.suppress(Exception):
            if dialog.type in {"alert", "beforeunload"} or (dialog.type == "confirm" and self._accept_confirm):
                await dialog.accept()
            else:
                await dialog.dismiss()

    def _on_download(self, download: Any) -> None:
        task = asyncio.create_task(self._save_download(download), name="browser:download")
        self._download_tasks.add(task)
        self._download_names[task] = self._download_filename(download)
        task.add_done_callback(self._on_download_task_done)

    def _on_download_task_done(self, task: asyncio.Task[str]) -> None:
        if not task.cancelled():
            with contextlib.suppress(Exception):
                task.exception()
        if task in self._download_tasks:
            self._download_completed_at[task] = time.monotonic()
            if self._download_cleanup_task is None or self._download_cleanup_task.done():
                self._download_cleanup_task = asyncio.create_task(
                    self._cleanup_download_tasks(), name="browser:download-cleanup"
                )
                self._bg.add(self._download_cleanup_task)
                self._download_cleanup_task.add_done_callback(self._bg.discard)

    async def _cleanup_download_tasks(self) -> None:
        try:
            while self._download_completed_at:
                await asyncio.sleep(DOWNLOAD_TASK_CLEANUP_INTERVAL_S)
                expired_before = time.monotonic() - DOWNLOAD_TASK_RETENTION_S
                async with self._lock:
                    expired = [
                        task
                        for task, completed_at in self._download_completed_at.items()
                        if completed_at <= expired_before and task.done()
                    ]
                    for task in expired:
                        self._download_tasks.discard(task)
                        self._download_names.pop(task, None)
                        self._download_completed_at.pop(task, None)
        finally:
            self._download_cleanup_task = None

    def _clear_attached_downloads(self, exc: Exception | None = None) -> None:
        """Safely fail and clear all tracked attached-browser CDP downloads during context shutdown."""
        self._target_openers.clear()
        entries = list(self._attached_downloads)
        self._attached_downloads.clear()
        err = exc or BrowserError("The browser closed before the download completed.")
        for entry in entries:
            fut = entry.get("future")
            if fut is not None and not fut.done():
                fut.set_exception(err)
                with contextlib.suppress(Exception):
                    fut.exception()

    def _on_cdp_target_created(self, payload: dict[str, Any]) -> None:
        """Record targetId -> opener associations so popup downloads can be linked to Sentient tabs."""
        target_info = payload.get("targetInfo", {})
        target_id = target_info.get("targetId")
        opener_id = target_info.get("openerId")
        opener_frame_id = target_info.get("openerFrameId")
        openers = tuple(filter(None, (opener_id, opener_frame_id)))
        if target_id and openers:
            self._target_openers[target_id] = openers
            if len(self._target_openers) > 500:
                for k in list(self._target_openers.keys())[:100]:
                    self._target_openers.pop(k, None)

    def _expand_frames_with_popups(self, frames: set[str]) -> set[str]:
        """Expand frame IDs to include popup targets opened by any frame in the tree."""
        expanded = set(frames)
        added = True
        while added:
            added = False
            for target_id, openers in list(self._target_openers.items()):
                if target_id not in expanded and any(op in expanded for op in openers):
                    expanded.add(target_id)
                    added = True
        return expanded

    def _prune_attached_downloads(self) -> None:
        """Evict completed download records while keeping active in-flight downloads reachable."""
        now = time.monotonic()
        retained: list[dict[str, Any]] = []
        for entry in self._attached_downloads:
            fut = entry.get("future")
            is_pending = fut is not None and not fut.done()
            consumed = entry.get("consumed", False)
            created_at = entry.get("created_at")

            # Active in-flight download: consumed and awaiting completion
            if consumed and is_pending:
                retained.append(entry)
                continue

            # Unconsumed record: keep while within TTL
            if not consumed:
                if created_at is None or (now - created_at) <= ATTACHED_UNCONSUMED_TTL_S:
                    retained.append(entry)
                else:
                    if is_pending:
                        fut.set_exception(BrowserError("Download record expired without matching."))
                        with contextlib.suppress(Exception):
                            fut.exception()
                continue

            # Finished consumed record: retain recent for short retention
            if created_at is None or (now - created_at) <= 10.0:
                retained.append(entry)

        if len(retained) > 100:
            inflight = [e for e in retained if e.get("consumed") and e.get("future") is not None and not e["future"].done()]
            unconsumed_pending = [e for e in retained if not e.get("consumed") and e.get("future") is not None and not e["future"].done()]
            finished = [e for e in retained if e.get("future") is None or e["future"].done()]

            keep_inflight = inflight[-100:]
            evict_inflight = inflight[:-100]

            remaining_slots = max(0, 100 - len(keep_inflight))
            keep_unconsumed = unconsumed_pending[-remaining_slots:] if remaining_slots > 0 else []
            evict_unconsumed = [e for e in unconsumed_pending if e not in keep_unconsumed]
            remaining_slots -= len(keep_unconsumed)

            keep_finished = finished[-remaining_slots:] if remaining_slots > 0 else []

            for entry in evict_inflight + evict_unconsumed:
                fut = entry.get("future")
                if fut is not None and not fut.done():
                    fut.set_exception(BrowserError("Download record evicted."))
                    with contextlib.suppress(Exception):
                        fut.exception()

            kept_ids = {id(e) for e in keep_inflight} | {id(e) for e in keep_unconsumed} | {id(e) for e in keep_finished}
            retained = [e for e in retained if id(e) in kept_ids]
        self._attached_downloads = retained

    def _on_cdp_download_will_begin(self, payload: dict[str, Any]) -> None:
        """Record a CDP Browser.downloadWillBegin event to attribute downloads to frames."""
        guid = payload.get("guid")
        if not guid:
            return
        entry = {
            "guid": guid,
            "frameId": payload.get("frameId", ""),
            "url": payload.get("url", ""),
            "filename": self._download_filename(payload.get("suggestedFilename") or "download"),
            "future": asyncio.get_running_loop().create_future(),
            "consumed": False,
            "created_at": time.monotonic(),
        }
        self._attached_downloads.append(entry)
        self._prune_attached_downloads()

    def _on_cdp_download_progress(self, payload: dict[str, Any]) -> None:
        """Handle CDP Browser.downloadProgress events to complete or fail awaiting download tasks."""
        guid = payload.get("guid")
        state = payload.get("state")
        file_path = payload.get("filePath")
        if not guid:
            return
        for entry in self._attached_downloads:
            if entry["guid"] == guid:
                fut = entry.get("future")
                if fut is not None and not fut.done():
                    if state == "completed" and file_path:
                        fut.set_result(file_path)
                    elif state == "canceled":
                        fname = entry.get("filename") or "download"
                        fut.set_exception(BrowserError(f"Download '{fname}' was canceled by the browser."))
                        with contextlib.suppress(Exception):
                            fut.exception()
                break

    @staticmethod
    def _match_cdp_entry(
        entries: list[dict[str, Any]],
        page_frames: set[str],
        dl_url: str,
        dl_name: str,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Find the best matching unconsumed CDP download entry for a given frame tree and download metadata."""
        best_entry: dict[str, Any] | None = None
        best_score = 0
        current_time = now if now is not None else time.monotonic()
        for entry in entries:
            if entry.get("frameId") not in page_frames or entry.get("consumed"):
                continue
            created_at = entry.get("created_at")
            if created_at is not None and (current_time - created_at) > ATTACHED_UNCONSUMED_TTL_S:
                continue
            e_url = entry.get("url", "")
            e_name = entry.get("filename", "")

            # Strict URL agreement when both are available
            if dl_url and e_url and dl_url != e_url:
                continue

            url_matches = bool(dl_url and e_url and dl_url == e_url)
            name_matches = bool(dl_name and e_name and dl_name not in {"", "download"} and dl_name == e_name)
            name_conflicts = bool(
                dl_name
                and e_name
                and dl_name not in {"", "download"}
                and e_name not in {"", "download"}
                and dl_name != e_name
            )

            if name_conflicts and not url_matches:
                continue

            score = 0
            if url_matches and name_matches:
                score = 3
            elif url_matches or (name_matches and not (dl_url and e_url)):
                score = 2
            elif not name_conflicts:
                score = 1

            if score > best_score:
                best_score = score
                best_entry = entry
                if score == 3:
                    break
        return best_entry

    @staticmethod
    def _download_filename(download: Any) -> str:
        if isinstance(download, str):
            raw_name = download
        else:
            raw_name = str(getattr(download, "suggested_filename", None) or "download")
        name = raw_name.replace("\\", "/").rsplit("/", 1)[-1]
        return re.sub(r"[^\w.\- ()]+", "_", name).strip(" .")[:160] or "download"

    async def _save_download(self, download: Any) -> str:
        name = self._download_filename(download)

        def reject_symlinked_folder(folder: Path) -> None:
            if folder.is_symlink():
                raise BrowserError("The downloads folder must not be a symbolic link.")

        async def reserve_target() -> Path:
            async with self._download_lock:
                folder = paths.files_dir() / "downloads"
                reject_symlinked_folder(folder)
                folder.mkdir(parents=True, exist_ok=True)
                stem = Path(name).stem
                suffix = Path(name).suffix
                index = 0
                while True:
                    candidate_name = f"{stem}({index}){suffix}" if index else name
                    candidate = folder / candidate_name
                    try:
                        with candidate.open("xb"):
                            pass
                    except FileExistsError:
                        index += 1
                        continue
                    return candidate

        async def request_download_cancel() -> str | None:
            cancel_task = asyncio.create_task(download.cancel())
            done, _ = await asyncio.wait({cancel_task}, timeout=DOWNLOAD_CANCEL_TIMEOUT_S)
            if not done:
                cancel_task.cancel()
                cancel_task.add_done_callback(
                    lambda task: task.exception() if not task.cancelled() else None
                )
                return f"timed out after {DOWNLOAD_CANCEL_TIMEOUT_S:g} seconds"
            try:
                cancel_task.result()
            except asyncio.CancelledError:
                return "the cancellation request was cancelled"
            except Exception as cancel_exc:
                return str(cancel_exc).strip() or type(cancel_exc).__name__
            return None

        def save_failure(exc: BaseException) -> str:
            reason = str(exc).strip().splitlines()[0][:300] or type(exc).__name__
            return f"Couldn't save downloaded file '{name}': {reason}"

        def abort_closed_browser() -> None:
            raise BrowserError("The browser closed before the download completed.")

        def abort_missing_attached_download() -> None:
            raise BrowserError(f"Download '{name}' could not be associated with a browser download record.")

        timeout = asyncio.timeout(DOWNLOAD_MAX_DURATION_S)
        target: Path | None = None
        try:
            async with timeout:
                target = await reserve_target()
                if self._attached:
                    matched = None
                    page = getattr(download, "page", None)
                    page_frames: set[str] = set()
                    dl_url = str(getattr(download, "url", "") or "")
                    if self._context is not None:
                        candidate_pages: list[Any] = []
                        if page is not None and not getattr(page, "is_closed", lambda: False)():
                            candidate_pages.append(page)
                        else:
                            for p in self._download_pages:
                                if not getattr(p, "is_closed", lambda: False)():
                                    candidate_pages.append(p)

                        for cand in candidate_pages:
                            try:
                                page_cdp = await self._context.new_cdp_session(cand)
                                try:
                                    tree = await page_cdp.send("Page.getFrameTree")

                                    def _collect_frame_ids(node: dict[str, Any]) -> set[str]:
                                        fids = {node.get("frame", {}).get("id", "")}
                                        for child in node.get("childFrames", []):
                                            fids.update(_collect_frame_ids(child))
                                        return fids

                                    page_frames.update(_collect_frame_ids(tree.get("frameTree", {})))
                                finally:
                                    with contextlib.suppress(Exception):
                                        await page_cdp.detach()
                            except Exception:
                                pass

                        if page_frames:
                            match_timeout = getattr(self, "_attached_match_timeout_s", ATTACHED_MATCH_TIMEOUT_S)
                            match_deadline = time.monotonic() + match_timeout
                            while True:
                                active_frames = self._expand_frames_with_popups(page_frames)
                                matched = self._match_cdp_entry(
                                    self._attached_downloads, active_frames, dl_url, name
                                )
                                if matched is not None or time.monotonic() >= match_deadline or self._context is None:
                                    break
                                await asyncio.sleep(0.05)

                    if matched is not None:
                        matched["consumed"] = True
                        file_path = await matched["future"]

                        def _finalize_file() -> None:
                            assert target is not None
                            try:
                                os.replace(file_path, str(target))
                            except OSError:
                                target.unlink(missing_ok=True)
                                shutil.move(file_path, str(target))

                        await asyncio.to_thread(_finalize_file)
                    elif self._context is None:
                        abort_closed_browser()
                    else:
                        abort_missing_attached_download()
                else:
                    await download.save_as(str(target))
        except asyncio.CancelledError as exc:
            try:
                cancel_error = await request_download_cancel()
            finally:
                cleanup_error = self._remove_download_reservation(target)
            if cancel_error:
                exc.add_note(f"Browser cancellation failed: {cancel_error}")
            if cleanup_error:
                exc.add_note(f"Couldn't remove the reserved file: {cleanup_error}")
            raise
        except TimeoutError as exc:
            if timeout.expired():
                cancel_error = await request_download_cancel()
                cleanup_error = self._remove_download_reservation(target)
                message = f"Download '{name}' did not finish within {DOWNLOAD_MAX_DURATION_S:g} seconds."
                if cancel_error:
                    message += f" Browser cancellation failed: {cancel_error}"
                if cleanup_error:
                    message += f" Couldn't remove the reserved file: {cleanup_error}"
                raise BrowserError(message) from exc
            cleanup_error = self._remove_download_reservation(target)
            message = save_failure(exc)
            if cleanup_error:
                message += f"; couldn't remove the reserved file: {cleanup_error}"
            raise BrowserError(message) from exc
        except Exception as exc:
            cleanup_error = self._remove_download_reservation(target)
            if isinstance(exc, BrowserError):
                if cleanup_error:
                    raise BrowserError(f"{exc}; couldn't remove the reserved file: {cleanup_error}") from exc
                raise
            message = save_failure(exc)
            if cleanup_error:
                message += f"; couldn't remove the reserved file: {cleanup_error}"
            raise BrowserError(message) from exc
        assert target is not None
        return target.relative_to(paths.files_dir()).as_posix()

    @staticmethod
    def _remove_download_reservation(target: Path | None) -> str | None:
        if target is None:
            return None
        try:
            target.unlink(missing_ok=True)
        except OSError as exc:
            return str(exc).strip() or type(exc).__name__
        return None

    async def _include_downloads(
        self,
        result: dict,
        before: set[asyncio.Task[str]],
        wait_for_download_start: bool = False,
    ) -> dict:
        if wait_for_download_start:
            deadline = time.monotonic() + DOWNLOAD_APPEAR_GRACE_S
            while time.monotonic() < deadline:
                if self._download_tasks - before or any(task.done() for task in self._download_tasks):
                    break
                await asyncio.sleep(0.05)

        # Collect finished downloads, but never wait for a save to complete inside a browser action.
        tasks = (self._download_tasks - before) | {task for task in self._download_tasks if task.done()}
        done = {task for task in tasks if task.done()}
        if done:
            try:
                outcomes = await asyncio.gather(*done, return_exceptions=True)
            finally:
                self._download_tasks.difference_update(done)
                for task in done:
                    self._download_names.pop(task, None)
                    self._download_completed_at.pop(task, None)
            names = []
            errors = []
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    message = str(outcome).strip() or f"{type(outcome).__name__} while saving download"
                    errors.append(message)
                else:
                    names.append(outcome)
            if names:
                result["downloads"] = names
            if errors:
                result["download_errors"] = errors

        pending = [task for task in self._download_tasks if not task.done()]
        if pending:
            result["downloads_in_progress"] = [
                self._download_names.get(task, "download") for task in pending
            ]
        return result

    async def _idle_watch(self) -> None:
        while self._context is not None:
            await asyncio.sleep(self.idle_check_s)
            minutes = self.app.config.browser.idle_minutes
            if (
                minutes
                and self._context is not None
                and (self._headless or self._attached or (self._was_for_user and not self._for_user))
                and self._hold is None
                and not self.recording_active
                and not self._lock.locked()
                and time.monotonic() - self._last_used > minutes * 60
            ):
                log.info("browser: closing after %.1f idle minutes", minutes)
                await self._shutdown()
                return

    # ------------------------------------------------------------------ safety helpers
    def _url_problem(self, url: str) -> str | None:
        cfg = self.app.config.browser
        return safety.url_problem(url, cfg.allow_domains, cfg.block_domains)

    async def _enforce_domains(self, page: Any) -> None:
        url = page.url or ""
        if not url.startswith(("http://", "https://")):
            return
        problem = self._url_problem(url)
        if problem:
            with contextlib.suppress(Exception):
                await page.goto("about:blank")
            raise BrowserError(problem + " The browser went back to a blank page.")

    def risk_for(self, kind: str, arguments: dict | None) -> Risk:
        """Effective risk of a click/type/press call from the last snapshot (called before approvals)."""
        args = arguments or {}
        cfg = self.app.config.browser
        if kind == "click":
            ref = _clean_ref(args.get("ref"))
            el = (self._snap or {}).get("refs", {}).get(ref) if ref else None
            risk, key = safety.click_risk(el), ref or ""
        elif kind == "type":
            ref = _clean_ref(args.get("ref"))
            el = (self._snap or {}).get("refs", {}).get(ref) if ref else None
            risk, key = safety.type_risk(el, bool(args.get("submit"))), ref or ""
        else:
            risk, key = safety.press_risk(str(args.get("key", "")), self._focused), str(args.get("key", ""))
        if not cfg.confirm_purchases:
            risk = Risk.write
        now = time.monotonic()
        window = self._eval_window()
        self._risk_evals = {k: v for k, v in self._risk_evals.items() if now - v[0] <= window}
        self._risk_evals[(kind, key)] = (now, risk)
        return risk

    def refuses_typing(self, arguments: dict | None) -> bool:
        """True when ``type`` refuses this call whatever the user says, from the last snapshot (called before approvals):
        a card number, or a password, card or ID field. The page can change before the call runs, so a call that was not
        asked about because of its field is remembered, and ``type`` keeps to the refusal (#600)."""
        args = arguments or {}
        text, ref = str(args.get("text") or ""), _clean_ref(args.get("ref"))
        if safety.looks_like_card_number(text):
            return True
        decided = (ref or "", hash(text))
        self._unasked.discard(decided)
        if not ref or not safety.sensitive_field((self._snap or {}).get("refs", {}).get(ref)):
            return False
        self._unasked.add(decided)
        return True

    def link_for(self, arguments: dict | None) -> str:
        """Where clicking this element (from the last snapshot) goes: its link as a full address, else ""."""
        ref = _clean_ref((arguments or {}).get("ref"))
        el = (self._snap or {}).get("refs", {}).get(ref) if ref else None
        if el and "url" in el:
            return str(el["url"] or "")
        href = str((el or {}).get("href") or "").strip()
        if not href or href.lower().startswith(("javascript:", "#")):
            return ""
        return urljoin(str((self._snap or {}).get("url") or ""), href)

    def describe_for(self, kind: str, arguments: dict | None) -> dict:
        """Approval wording for a click/type/press from the last snapshot: ``{risk_label, target}``."""
        args = arguments or {}
        if kind == "press":
            key = str(args.get("key", ""))
            focused = safety.approval_target(self._focused)
            return {"risk_label": safety.risk_label_for(focused, "press"), "target": f"{key} in {focused}" if focused else key}
        ref = _clean_ref(args.get("ref"))
        el = (self._snap or {}).get("refs", {}).get(ref) if ref else None
        target = safety.approval_target(el)
        context = " ".join([target, str((el or {}).get("form_submit_text") or "")]) if kind == "type" else target
        near = str((el or {}).get("near") or "")
        cut = bool((el or {}).get("near_cut"))
        return {"risk_label": safety.risk_label_for(context, kind, near, cut), "target": target}

    def _eval_window(self) -> float:
        return float(self.app.config.tools.approvals.timeout_s) + 120.0

    def _guard(self, kind: str, key: str, live_risk: Risk) -> str | None:
        """Defensive check at call time: refuse a send-looking action that approvals did not see as send."""
        cfg = self.app.config
        ev = self._risk_evals.pop((kind, key), None)
        if live_risk < Risk.send or not cfg.browser.confirm_purchases or cfg.tools.approvals.mode == "off":
            return None
        if ev is None or time.monotonic() - ev[0] > self._eval_window():
            return (
                "This looks like it would buy, pay, send, post or delete something, and the user could not be "
                "asked to approve it from here. Tell the user exactly what you were about to do and ask them to "
                "do this step themselves (browser_ask_user)."
            )
        if ev[1] < Risk.send:
            return (
                "The page changed since your last snapshot and this now looks like it buys, pays, sends, posts or "
                "deletes something. Call browser_snapshot, then call the tool again so the user can approve it."
            )
        return None

    # ------------------------------------------------------------------ element lookup
    async def _locate(self, ctx: Any, ref: Any) -> tuple[Any, Any, dict]:
        clean = _clean_ref(ref)
        if not clean:
            raise BrowserError(f"'{ref}' isn't a valid ref. Refs look like e12; take them from browser_snapshot.")
        page = await self._page(ctx)
        snap_el = dict((self._snap or {}).get("refs", {}).get(clean) or {})
        root = page
        for frame in snap_el.get("frames", []):
            root = root.frame_locator(f'iframe[data-sentient-frame="{frame}"]')
        loc = root.locator(f'[{REF_ATTR}="{clean}"]')
        count = 0
        with contextlib.suppress(Exception):
            count = await loc.count()
        current = self._snap is not None and self._snap.get("page") is page
        if count == 0 or not current or clean not in self._snap["refs"]:  # an old mark can stay on a page the user changed
            if not current:
                raise BrowserError("There is no snapshot of this page yet. Call browser_snapshot to get refs, then use them.")
            raise BrowserError(
                f"Element {clean} is no longer on the page (the page changed or navigated). "
                "Call browser_snapshot again to get fresh refs."
            )
        loc = loc.first
        live: dict = {}
        with contextlib.suppress(Exception):
            live = await loc.evaluate(ELEMENT_INFO_JS)
        # the snapshot's role/name read better; security-relevant attributes come from the live element
        info = {**live, **{k: v for k, v in snap_el.items() if v not in ("", None)}}
        for key in ("disabled", "type", "autocomplete", "form_payment", "is_submit", "form_submit_text", "target"):
            if key in live:
                info[key] = live[key]
        info["ref"] = clean
        info["live"] = live
        return page, loc, info

    # ------------------------------------------------------------------ live view
    async def capture_jpeg(self, quality: int = FRAME_QUALITY, width: int = FRAME_WIDTH) -> bytes | None:
        page = self._active
        if self._context is None or page is None or page.is_closed():
            return None
        try:
            # Chrome may never answer for a tab it isn't painting: a missing picture must not hold up the work
            return await asyncio.wait_for(self._jpeg(page, quality, width), PICTURE_TIMEOUT_S)
        except Exception as exc:
            log.debug("browser: frame capture failed: %s", exc)
            return None

    async def _jpeg(self, page: Any, quality: int, width: int) -> bytes:
        try:
            vw, vh, sx, sy = await page.evaluate(
                "() => [window.innerWidth, window.innerHeight, window.visualViewport ? visualViewport.pageLeft : scrollX,"
                " window.visualViewport ? visualViewport.pageTop : scrollY]"
            )
            scale = min(1.0, width / max(1, vw))
            session = await self._context.new_cdp_session(page)
            try:
                res = await session.send(
                    "Page.captureScreenshot",
                    {"format": "jpeg", "quality": quality,
                     "clip": {"x": sx, "y": sy, "width": vw, "height": vh, "scale": scale}},
                )
            finally:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(session.detach(), 1)
            return base64.b64decode(res["data"])
        except Exception:
            return await page.screenshot(type="jpeg", quality=quality, timeout=10_000)

    @staticmethod
    def run_of(ctx: Any) -> tuple[str, str]:
        """The task run or chat a call belongs to."""
        extra = getattr(ctx, "extra", None) or {}
        if task := str(extra.get("task_id") or ""):
            return task, str(extra.get("run_id") or "")
        return "", str(getattr(ctx, "session_id", None) or "")

    def _did(self, ctx: Any, *what: Any) -> None:
        """Note that the step a replay stopped at was done: only exactly what the user had to allow counts."""
        left = self.replay_left
        if left is not None and left["run"] == self.run_of(ctx) and left["asks_for"] == what:
            left["done"] = True

    async def focused_now(self, ctx: Any) -> dict | None:
        """The element the keyboard goes to, or None."""
        with contextlib.suppress(Exception):
            return await (await self._page(ctx)).evaluate(FOCUSED_INFO_JS)
        return None

    async def _after_action(self, ctx: Any, page: Any) -> None:
        self._last_used = time.monotonic()
        if self.app.config.browser.live_view and page is not None and not page.is_closed():
            image = await self.capture_jpeg()
            if image is not None:
                data_url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
                progress = getattr(ctx, "progress", None)
                if callable(progress):
                    with contextlib.suppress(Exception):
                        r = progress({"kind": "frame", "image": data_url})
                        if inspect.isawaitable(r):
                            await r
                now = time.monotonic()
                if now - self._last_frame_at >= FRAME_INTERVAL_S:
                    await self._publish_frame(page, data_url)
                elif self._frame_task is None or self._frame_task.done():
                    delay = FRAME_INTERVAL_S - (now - self._last_frame_at)
                    self._frame_task = asyncio.create_task(self._trailing_frame(delay), name="browser:frame")
        sig = [(t["url"], t["title"], t["active"]) for t in await self._tabs()]
        if sig != self._last_tabs_sig:
            await self._publish_status()

    async def _publish_frame(self, page: Any, data_url: str) -> None:
        title = ""
        with contextlib.suppress(Exception):
            title = await asyncio.wait_for(page.title(), timeout=2)
        self._last_frame_at = time.monotonic()
        self.app.bus.publish("browser.frame", {"url": page.url, "title": title, "image": data_url})

    async def _trailing_frame(self, delay: float) -> None:
        await asyncio.sleep(max(0.0, delay))
        page = self._active
        image = await self.capture_jpeg()
        if image is not None and page is not None:
            await self._publish_frame(page, "data:image/jpeg;base64," + base64.b64encode(image).decode())

    async def _settle(self, page: Any, timeout_ms: int = 2_000) -> None:
        with contextlib.suppress(Exception):
            await page.wait_for_load_state("domcontentloaded", timeout=timeout_ms * 2)
        with contextlib.suppress(Exception):
            await page.wait_for_load_state("networkidle", timeout=timeout_ms)

    def _take_dialogs(self, out: dict) -> dict:
        if self._dialogs:
            out["dialogs"] = list(self._dialogs)
            self._dialogs.clear()
        return out

    # ------------------------------------------------------------------ tool actions
    async def open(self, ctx: Any, url: str, profile: str = "") -> dict:
        target = safety.normalize_url(url)
        if not target:
            raise BrowserError("Give a web address to open, for example https://example.com.")
        problem = self._url_problem(target)
        if problem:
            raise BrowserError(problem)
        # another site is not "the page this chat left open": without a profile of its own it starts on ``default``
        pinned = (getattr(ctx, "extra", None) or {}).get(PROFILE_KEY)
        self.use_profile(ctx, profile or pinned or DEFAULT_PROFILE)
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            page = await self._page(ctx)
            download_started = False
            try:
                await page.goto(target, wait_until="domcontentloaded")
            except Exception as exc:
                if "Download is starting" not in str(exc):
                    raise
                download_started = True
            if not download_started:
                await self._settle(page)
            await self._enforce_domains(page)
            result = await self._snapshot_locked(page)
            result["profile"] = self._profile
            await self._after_action(ctx, page)
            result = await self._include_downloads(
                result, downloads_before, wait_for_download_start=True
            )
            return self._take_dialogs(result)

    async def snapshot(self, ctx: Any) -> dict:
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            page = await self._page(ctx)
            self._last_used = time.monotonic()
            result = await self._snapshot_locked(page)
            result = await self._include_downloads(result, downloads_before)
            return self._take_dialogs(result)

    @staticmethod
    async def _hide_private_text(page: Any) -> None:
        """Mark the editable boxes (not inputs) that ask for a card, an ID or a code: what the user typed there is part
        of the page's text, and the page scripts leave marked boxes out."""
        found = await page.evaluate(EDITABLES_JS)
        if private := [el["ref"] for el in found if safety.sensitive_field(el)]:
            await page.evaluate(MARK_PRIVATE_JS, private)

    async def _snapshot_locked(self, page: Any) -> dict:
        cfg = self.app.config.browser
        await self._hide_private_text(page)
        data = await page.evaluate(SNAPSHOT_JS, {"maxElements": 400, "maxText": cfg.max_snapshot_chars * 2})
        elements = data.get("elements") or []
        for el in elements:  # what the user typed in a card or ID field themselves is not for the model
            if el.get("value") and safety.sensitive_field(el):
                el["value"] = "(filled in)"
        self._snap = {"page": page, "url": data.get("url"), "refs": {e["ref"]: e for e in elements}}
        focused = next((e for e in elements if e.get("focused")), None)
        if focused:
            self._focused = focused
        text, truncated = format_snapshot(
            data.get("title", ""), data.get("url", ""), elements, data.get("text", ""), cfg.max_snapshot_chars,
            data.get("scroll"),
        )
        out = {"url": data.get("url", page.url), "title": data.get("title", ""), "text": text}
        words = data.get("text") or ""
        if len(words) < SIGN_IN_PAGE_CHARS and any(e.get("type") == "password" and not e.get("disabled") for e in elements):
            site = signins.site_of(out["url"]) or "this site"
            out = {"url": out["url"], "title": out["title"], SIGN_IN_KEY: (
                f'This page wants the user to sign in. Call browser_ask_user now with step "sign in to {site}" and go on '
                "afterwards. Don't ask them in words, and don't type for them."), "text": text}
        if truncated:
            out["truncated"] = True
        return out

    async def click(self, ctx: Any, ref: str, turns: int | None = None) -> dict:
        async with self._own_step(ctx, turns):
            downloads_before = self._download_tasks.copy()
            page, loc, info = await self._locate(ctx, ref)
            if info.get("disabled"):
                raise BrowserError(f"{format_element(info)} is disabled. Something else on the page may need to be done first.")
            live_risk = safety.click_risk(info) if self.app.config.browser.confirm_purchases else Risk.write
            refusal = self._guard("click", info["ref"], live_risk)
            if refusal:
                return {"error": refusal}
            target = identity(page.url, info)
            tabs_before = list(self._usable_pages(self._context))
            pages_before = len(tabs_before)
            self._accept_confirm = live_risk >= Risk.send or self.app.config.tools.approvals.mode == "off"
            try:
                await loc.click(timeout=10_000)
            finally:
                self._accept_confirm = False
            await self._settle(page)
            # a new tab arrives as a separate event; links with target=_blank get longer to show up
            limit = 3.0 if str(info.get("target", "")).lower() == "_blank" else 0.3
            waited = 0.0
            while (
                self._context is not None
                and len(self._usable_pages(self._context)) <= pages_before
                and waited < limit
            ):
                await asyncio.sleep(0.05)
                waited += 0.05
            if self._context is None:
                raise BrowserError("The browser window was closed. Call the tool again and it will reopen.")
            active = self._active or page
            # an older tab took over because the tab the click opened is gone again
            fell_back = active in tabs_before and not any(
                p not in tabs_before for p in self._usable_pages(self._context)
            )
            if (
                active is not page
                and not page.is_closed()
                and (fell_back or await self._download_only_tab(active, downloads_before))
            ):
                # #307: the tab the click opened only carried a download (or is Edge's downloads hub): the page that
                # was clicked is still the one to work in, and the one to report. A real page that opened meanwhile
                # in yet another new tab is kept.
                now = self._active
                if now is None or now is active or now.is_closed() or now in tabs_before or now in self._internal_pages:
                    active = self._active = page
                else:
                    active = now
            await self._settle(active)
            await self._enforce_domains(active)
            self._did(ctx, "click", target)
            out = {
                "ok": True,
                "clicked": format_element(info),
                "url": active.url,
                "message": "Clicked. Call browser_snapshot to see the page now.",
            }
            if active is not page and len(self._usable_pages(self._context)) > pages_before:
                out["new_tab"] = True
                out["message"] = "Clicked; it opened a new tab, which is now active. Call browser_snapshot to see it."
            await self._after_action(ctx, active)
            out = await self._include_downloads(
                out, downloads_before, wait_for_download_start=True
            )
            return self._take_dialogs(out)

    async def _download_only_tab(self, tab: Any, downloads_before: set[asyncio.Task[str]]) -> bool:
        """True when ``tab``, made active by a click, holds no page: Edge's downloads hub, or a blank tab that a
        download started from (a link to a file with ``target=_blank``) or that closed again. A blank tab gets
        ``DOWNLOAD_TAB_WAIT_S`` to show a page instead."""
        deadline = time.monotonic() + DOWNLOAD_TAB_WAIT_S
        while True:
            if tab.is_closed() or tab in self._internal_pages or self._is_downloads_hub(tab.url):
                return True
            if str(tab.url or "") not in ("", "about:blank"):
                return False
            if self._download_tasks - downloads_before:
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.05)

    async def type(self, ctx: Any, ref: str, text: str, submit: bool = False, turns: int | None = None) -> dict:
        async with self._own_step(ctx, turns):
            downloads_before = self._download_tasks.copy()
            # kept until the call is decided again: two equal calls in one round are both refused
            unasked = (_clean_ref(ref) or "", hash(text)) in self._unasked
            page, loc, info = await self._locate(ctx, ref)
            kind = safety.sensitive_field(info) or safety.sensitive_field(info.get("live"))
            if kind:
                return safety.needs_user(kind)
            if safety.looks_like_card_number(text):
                return safety.needs_user("card number")
            if unasked:
                raise BrowserError("The page changed, so nothing was typed. Call browser_snapshot again to get fresh refs.")
            live_risk = safety.type_risk(info, submit) if self.app.config.browser.confirm_purchases else Risk.write
            refusal = self._guard("type", info["ref"], live_risk)
            if refusal:
                return {"error": refusal}
            try:
                await loc.fill(text, timeout=8_000)
            except Exception:
                try:
                    await loc.click(timeout=5_000)
                    await page.keyboard.type(text)
                except Exception as exc:
                    raise BrowserError(
                        f"Couldn't type into {format_element(info)}: it doesn't look like a text field. "
                        "Take a new snapshot and pick a textbox."
                    ) from exc
            self._focused = info
            if submit:
                self._accept_confirm = live_risk >= Risk.send or self.app.config.tools.approvals.mode == "off"
                try:
                    await loc.press("Enter")
                finally:
                    self._accept_confirm = False
                await self._settle(page)
            active = self._active or page
            await self._enforce_domains(active)
            described = format_element({k: v for k, v in info.items() if k != "value"})
            out = {"ok": True, "typed_into": described, "submitted": bool(submit), "url": active.url}
            await self._after_action(ctx, active)
            out = await self._include_downloads(
                out, downloads_before, wait_for_download_start=True
            )
            return self._take_dialogs(out)

    async def select(self, ctx: Any, ref: str, option: str, turns: int | None = None) -> dict:
        async with self._own_step(ctx, turns):
            downloads_before = self._download_tasks.copy()
            page, loc, info = await self._locate(ctx, ref)
            if str(info.get("tag", "")).lower() != "select":
                raise BrowserError(
                    f"{format_element(info)} isn't a dropdown list. Click it with browser_click, take a snapshot "
                    "and click the option instead."
                )
            chosen = None
            asked = " ".join(option.split()).casefold()
            field = set(str(info.get("name") or "").casefold().split())
            # "sleeper class" for "Sleeper" in the list called "Class"
            bare = " ".join(w for w in asked.split() if w not in field)
            options = [(o, " ".join(str(o).split()).casefold()) for o in info.get("options") or []]  # two may read the same
            alike = [o for o, name in options if name == asked] or [o for o, name in options if name == bare]
            if option not in alike and len(alike) == 1 and not await loc.evaluate(
                "(el, v) => Array.from(el.options).some(o => o.value === v || o.label === v)", option
            ):  # "sleeper" for "Sleeper"
                option = str(alike[0])
            attempts: list[dict] = [{"label": option}, {"value": option}]
            if option.strip().isdigit():
                attempts.append({"index": int(option.strip())})
            for attempt in attempts:
                try:
                    chosen = await loc.select_option(**attempt, timeout=3_000)
                    break
                except Exception:
                    continue
            if chosen is None:
                opts = ", ".join(info.get("options") or [])
                raise BrowserError(f"No option '{option}' in {format_element(info)}. Options: {opts}")
            await self._settle(page, 1_000)
            out = {"ok": True, "selected": option, "in": format_element(info), "url": page.url}
            await self._after_action(ctx, page)
            out = await self._include_downloads(
                out, downloads_before, wait_for_download_start=True
            )
            return self._take_dialogs(out)

    async def press(self, ctx: Any, key: str, turns: int | None = None) -> dict:
        name = normalize_key(key)
        async with self._own_step(ctx, turns):
            downloads_before = self._download_tasks.copy()
            page = await self._page(ctx)
            focused = None
            with contextlib.suppress(Exception):
                focused = await page.evaluate(FOCUSED_INFO_JS)
            if focused:
                self._focused = focused
                kind = safety.sensitive_field(focused)
                if kind and len(name) == 1:
                    return safety.needs_user(kind)
            live_risk = safety.press_risk(name, focused) if self.app.config.browser.confirm_purchases else Risk.write
            refusal = self._guard("press", str(key), live_risk)
            if refusal:
                return {"error": refusal}
            target = identity(page.url, focused)
            # as in click(): what the user allowed isn't undone by dismissing the page's own "Are you sure?"
            self._accept_confirm = live_risk >= Risk.send or self.app.config.tools.approvals.mode == "off"
            try:
                await page.keyboard.press(name)
            except Exception as exc:
                raise BrowserError(f"'{key}' isn't a key the browser knows. Try Enter, Tab, Escape, ArrowDown or PageDown.") from exc
            finally:
                self._accept_confirm = False
            await self._settle(page, 1_000)
            active = self._active or page
            await self._enforce_domains(active)
            if live_risk >= Risk.send:
                self._did(ctx, f"press {name}", target)
            out = {"ok": True, "pressed": name, "url": active.url}
            await self._after_action(ctx, active)
            out = await self._include_downloads(
                out, downloads_before, wait_for_download_start=True
            )
            return self._take_dialogs(out)

    async def scroll(self, ctx: Any, direction: str = "down") -> dict:
        d = (direction or "down").strip().lower()
        scripts = {
            "down": "window.scrollBy(0, window.innerHeight * 0.85)",
            "up": "window.scrollBy(0, -window.innerHeight * 0.85)",
            "top": "window.scrollTo(0, 0)",
            "bottom": "window.scrollTo(0, document.documentElement.scrollHeight)",
            "right": "window.scrollBy(window.innerWidth * 0.85, 0)",
            "left": "window.scrollBy(-window.innerWidth * 0.85, 0)",
        }
        if d not in scripts:
            raise BrowserError("direction must be one of: down, up, top, bottom, left, right.")
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            page = await self._page(ctx)
            pos = await page.evaluate(
                "() => { " + scripts[d] + "; return [Math.round(scrollY), Math.round(document.documentElement.scrollHeight"
                " - scrollY - innerHeight)]; }"
            )
            await asyncio.sleep(0.15)
            out = {"ok": True, "scrolled": d, "from_top": pos[0], "more_below": max(0, pos[1]),
                   "message": "Call browser_snapshot to see what is visible now."}
            await self._after_action(ctx, page)
            return await self._include_downloads(out, downloads_before)

    async def back(self, ctx: Any) -> dict:
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            page = await self._page(ctx)
            # "commit": a page that Chrome kept in memory comes back without ever saying it loaded
            resp = await page.go_back(wait_until="commit")
            if resp is None and page.url in {"about:blank", ""}:
                raise BrowserError("There is no earlier page in this tab.")
            await self._settle(page, 500 if resp is None else 2_000)
            await self._enforce_domains(page)
            title = ""
            with contextlib.suppress(Exception):
                title = await page.title()
            out = {"ok": True, "url": page.url, "title": title}
            await self._after_action(ctx, page)
            return await self._include_downloads(
                out, downloads_before, wait_for_download_start=True
            )

    async def tabs(self, ctx: Any, profile: str = "") -> dict:
        self.use_profile(ctx, profile)
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            await self._ensure(ctx)
            self._last_used = time.monotonic()
            result = {"profile": self._profile, "tabs": await self._tabs()}
            return await self._include_downloads(result, downloads_before)

    async def switch_tab(self, ctx: Any, index: int) -> dict:
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            c = await self._ensure(ctx)
            pages = self._usable_pages(c)
            if not 0 <= index < len(pages):
                raise BrowserError(f"There is no tab {index}. Open tabs are numbered 0 to {len(pages) - 1}.")
            url = pages[index].url or ""
            problem = self._url_problem(url) if url.startswith(("http://", "https://")) else None
            if problem:  # an attached browser holds the user's own tabs: leave them as they are
                raise BrowserError(problem)
            self._active = pages[index]
            with contextlib.suppress(Exception):
                await self._active.bring_to_front()
            title = ""
            with contextlib.suppress(Exception):
                title = await self._active.title()
            out = {"ok": True, "index": index, "url": self._active.url, "title": title,
                   "message": "Switched. Call browser_snapshot to see this tab."}
            await self._after_action(ctx, self._active)
            return await self._include_downloads(out, downloads_before)

    async def extract(self, ctx: Any, question: str = "") -> dict:
        cfg = self.app.config.browser
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            page = await self._page(ctx)
            self._last_used = time.monotonic()
            await self._hide_private_text(page)
            data = await page.evaluate(EXTRACT_JS, {"maxText": cfg.max_extract_chars * 5})
            content, truncated = focus_on_question(data.get("text", ""), question, cfg.max_extract_chars)
            out = {"url": data.get("url", page.url), "title": data.get("title", ""), "content": content or "(no text)"}
            if question:
                out["question"] = question
            if truncated:
                out["truncated"] = True
            return await self._include_downloads(out, downloads_before)

    async def screenshot(self, ctx: Any) -> dict:
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            page = await self._page(ctx)
            self._last_used = time.monotonic()
            folder = paths.files_dir() / "outputs" / "browser"
            folder.mkdir(parents=True, exist_ok=True)
            name = f"screenshot-{datetime.now().astimezone().strftime('%Y%m%d-%H%M%S-%f')[:-3]}.png"
            await page.screenshot(path=str(folder / name), type="png")
            title = ""
            with contextlib.suppress(Exception):
                title = await page.title()
            result = {"file": f"outputs/browser/{name}", "url": page.url, "title": title}
            return await self._include_downloads(result, downloads_before)

    async def close_tool(self, ctx: Any) -> dict:
        self._not_while_recording()
        async with self._own_step(ctx):
            downloads_before = self._download_tasks.copy()
            was_running = self._context is not None
            shutdown_errors = []
            download_deadline = time.monotonic() + DOWNLOAD_MAX_DURATION_S
            shutdown_deadline = download_deadline + DOWNLOAD_CANCEL_TIMEOUT_S
            while pending := {task for task in self._download_tasks if not task.done()}:
                _, pending = await asyncio.wait(
                    pending,
                    timeout=max(0.0, download_deadline - time.monotonic()),
                )
                if not pending:
                    continue

                interrupted_names = {
                    task: self._download_names.get(task, "download") for task in pending
                }
                for task in pending:
                    task.cancel()
                _, still_pending = await asyncio.wait(
                    pending, timeout=max(0.0, shutdown_deadline - time.monotonic())
                )
                for task, name in interrupted_names.items():
                    if task.cancelled():
                        self._download_tasks.discard(task)
                        self._download_names.pop(task, None)
                        self._download_completed_at.pop(task, None)
                        shutdown_errors.append(
                            f"Download '{name}' was cancelled because the browser was closing."
                        )
                    elif task in still_pending:
                        shutdown_errors.append(
                            f"Download '{name}' did not stop before browser shutdown."
                        )
                break
            await self._shutdown()
        result = {"ok": True, "message": "Browser closed." if was_running else "The browser wasn't open."}
        result = await self._include_downloads(result, downloads_before)
        if shutdown_errors:
            result.setdefault("download_errors", []).extend(shutdown_errors)
        return result


def _clean_ref(ref: Any) -> str | None:
    m = _REF_RE.search(str(ref or "").strip())
    return m.group(1).lower() if m else None


_KEY_ALIASES = {
    "enter": "Enter", "return": "Enter", "tab": "Tab", "esc": "Escape", "escape": "Escape", "space": "Space",
    "backspace": "Backspace", "delete": "Delete", "del": "Delete", "up": "ArrowUp", "down": "ArrowDown",
    "left": "ArrowLeft", "right": "ArrowRight", "arrowup": "ArrowUp", "arrowdown": "ArrowDown",
    "arrowleft": "ArrowLeft", "arrowright": "ArrowRight", "pagedown": "PageDown", "page down": "PageDown",
    "pageup": "PageUp", "page up": "PageUp", "home": "Home", "end": "End",
}


def normalize_key(key: str) -> str:
    """Friendly key names (enter, esc, page down, ctrl+a) to Playwright names (Enter, Escape, PageDown, Control+a)."""
    raw = str(key or "").strip()
    if not raw:
        return raw
    parts = [p.strip() for p in raw.split("+")] if len(raw) > 1 else [raw]
    mods = {"ctrl": "Control", "control": "Control", "cmd": "Meta", "meta": "Meta", "alt": "Alt", "shift": "Shift"}
    out = []
    for i, p in enumerate(parts):
        low = p.lower()
        if i < len(parts) - 1 and low in mods:
            out.append(mods[low])
        elif low in _KEY_ALIASES:
            out.append(_KEY_ALIASES[low])
        elif len(p) > 1 and re.fullmatch(r"f\d{1,2}", low):
            out.append(p.upper())
        else:
            out.append(p)
    return "+".join(out)


def service_from(ctx: Any) -> BrowserService:
    app = (getattr(ctx, "extra", None) or {}).get("app")
    svc = getattr(app, "browser", None)
    if isinstance(svc, BrowserService):
        return svc
    if _CURRENT is not None:
        return _CURRENT
    raise BrowserError("The browser isn't available right now.")
