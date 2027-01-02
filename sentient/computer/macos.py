"""Music, volume, apps and the lock screen on macOS (#703), with what macOS brings: nothing to install.

Music and Spotify are the players it can reach: macOS has no open way to control whatever plays. They and the volume go
through ``osascript`` with fixed scripts: nothing anyone says or writes becomes part of one, a number is passed as an
argument. The first time, macOS asks the user whether Sentient may control the player.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from sentient.computer.service import App, ComputerError, MediaAction, PartlyDone, Player

TIMEOUT_S = 30  # macOS may be asking the user for permission meanwhile
NO_PLAYER = "On a Mac I can only control Music and Spotify, and neither is open."
NOT_ALLOWED = ("macOS doesn't let Sentient control {app}. You can allow it in System Settings, Privacy & Security, "
               "Automation.")

# Asking an app that is closed for anything but running() would open it. The player that was last seen playing goes first,
# so "play" continues what "pause" stopped. Else Spotify: macOS opens Music by itself when a play key is pressed.
_MEDIA = r"""
function run(argv) {
  const action = argv[0], last = argv[1], open = [], out = {players: [], done: 0, refused: 0, denied: '', last}
  for (const [name, id] of [['Spotify', 'com.spotify.client'], ['Music', 'com.apple.Music']]) {
    try { const app = Application(id); if (app.running()) open[name === last ? 'unshift' : 'push']({name, app}) } catch (e) { }
  }
  const state = p => String(p.app.playerState())
  for (const p of open) {
    try { p.state = state(p) } catch (e) { if (e.errorNumber === -1743) out.denied = p.name; p.state = '' }
  }
  const known = open.filter(p => p.state)
  const playing = known.filter(p => p.state === 'playing')
  if (playing.length) out.last = playing[0].name
  // One that macOS keeps from us may be the one that plays. That doesn't matter when another one plays or can start,
  // but "pause" can't say that all is quiet
  if (action === 'play' ? known.length : action !== 'pause' && playing.length) out.denied = ''
  if (out.denied && action !== 'pause') return JSON.stringify(out)
  if (action === 'players') {
    for (const p of playing.concat(known.filter(p => p.state === 'paused'))) {
      let title = '', artist = ''
      try { const t = p.app.currentTrack; title = String(t.name()); artist = String(t.artist()) } catch (e) { }
      out.players.push({playing: p.state === 'playing', title, artist})
    }
    for (const p of known) if (p.state !== 'playing' && p.state !== 'paused') out.players.push({playing: false, title: '', artist: ''})
    return JSON.stringify(out)
  }
  const until = (p, want) => { for (let i = 0; i < 20; i++) { if ((state(p) === 'playing') === want) return true; delay(0.1) } return false }
  const resumes = known.filter(p => p.state === 'paused').concat(known)
  const who = action === 'pause' ? playing : action === 'play' ? (playing.length ? [] : resumes.slice(0, 1)) : playing.concat(resumes).slice(0, 1)
  for (const p of who) {
    let ok = false
    try {
      if (action === 'pause') { p.app.pause(); ok = until(p, false) }
      else if (action === 'play') { p.app.play(); ok = until(p, true) }
      else if (p.state !== 'stopped') {
        if (action === 'next') p.app.nextTrack()
        else { p.app.playerPosition = 0; p.app.previousTrack() }  // in the middle of a song Spotify only starts it again
        ok = true
      }
    } catch (e) { }
    if (ok) { out.done++; out.last = p.name } else out.refused++
  }
  return JSON.stringify(out)
}
"""
# level, "true" or "false" for muted; "" leaves it as it is. A level alone would turn the sound back on
_VOLUME = r"""
on run argv
  set off to output muted of (get volume settings)
  if item 2 of argv is not "" then set off to (item 2 of argv is "true")
  if item 1 of argv is not "" then
    set volume output volume ((item 1 of argv) as integer) output muted off
  else if item 2 of argv is not "" then
    set volume output muted off
  end if
  set now to get volume settings
  return ((output volume of now) as text) & " " & ((output muted of now) as text)
end run
"""


def _env() -> dict[str, str]:
    # an app started with open gets the environment of the one who starts it: none of the engine's settings or keys
    return {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", **{k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "TMPDIR", "LANG") if k in os.environ}}


def _run(args: list[str], script: str = "") -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(args, input=script, capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT_S, env=_env())
    except subprocess.TimeoutExpired as exc:
        raise ComputerError("macOS didn't answer. If it asks whether Sentient may control an app, allow it and try again.") from exc
    except (OSError, ValueError) as exc:
        raise ComputerError("macOS didn't answer.") from exc


def _media(action: str, last: str) -> dict[str, Any]:
    done = _run(["/usr/bin/osascript", "-l", "JavaScript", "-", action, last], _MEDIA)
    try:
        out = json.loads(done.stdout)
    except ValueError as exc:
        raise ComputerError("macOS didn't allow that.") from exc
    if out["denied"]:
        why = NOT_ALLOWED.format(app=out["denied"])
        raise PartlyDone(f"{out['last']} is paused. {why}") if out["done"] else ComputerError(why)
    return out


def _folders() -> list[Path]:
    return [Path("/Applications"), Path("/System/Applications"), Path.home() / "Applications"]


class MacOS:
    def __init__(self) -> None:
        self._last = ""  # the player that was last seen playing

    def _ask(self, action: str) -> dict[str, Any]:
        out = _media(action, self._last)
        self._last = out["last"]
        return out

    def players(self) -> list[Player]:
        found = self._ask("players")["players"]
        if not found:
            raise ComputerError(NO_PLAYER)
        return [{"playing": bool(p["playing"]), "title": p["title"], "artist": p["artist"]} for p in found]

    def media(self, action: MediaAction) -> tuple[int, int]:
        out = self._ask(action)
        return int(out["done"]), int(out["refused"])

    def volume(self, level: int | None = None, mute: bool | None = None) -> tuple[int, bool]:
        done = _run(["/usr/bin/osascript", "-", "" if level is None else str(int(level)), "" if mute is None else str(mute).lower()], _VOLUME)
        now, _, muted = done.stdout.strip().partition(" ")
        if done.returncode or not now.isdigit():  # "missing value": a screen or an amplifier with its own volume
            raise ComputerError("The speakers in use don't let macOS change their volume.")
        return int(now), muted == "true"

    def apps(self) -> list[App]:
        """The apps in the Applications folders and one folder below (Utilities), and the Finder."""
        found = [Path("/System/Library/CoreServices/Finder.app")]
        for folder in _folders():
            found += [*sorted(folder.glob("*.app")), *sorted(p for p in folder.glob("*/*.app") if p.parent.suffix != ".app")]
        return [{"name": p.stem, "id": str(p)} for p in found]

    def open_app(self, app: App) -> None:
        if _run(["/usr/bin/open", "-a", app["id"]]).returncode:
            raise ComputerError(f"macOS couldn't open {app['name']}.")

    def lock(self) -> None:
        # what the Lock Screen menu does. It isn't a documented call, but the documented ways need a permission
        # (pressing the keys) or only turn the screen off
        try:
            failed = ctypes.CDLL("/System/Library/PrivateFrameworks/login.framework/Versions/Current/login").SACLockScreenImmediate()
        except (OSError, AttributeError) as exc:
            raise ComputerError("This version of macOS doesn't let Sentient lock the computer.") from exc
        if failed:
            raise ComputerError("macOS didn't lock the computer.")
