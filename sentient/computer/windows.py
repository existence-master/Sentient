"""Music, volume, apps and the lock screen on Windows (#699), with what Windows brings: nothing to install.

Players and the Start menu go through Windows PowerShell 5.1, which can use the Windows media and Start interfaces.
It runs fixed scripts only: nothing anyone says or writes becomes part of a command. The volume goes through the
Core Audio interface.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from ctypes import POINTER, byref, c_float, c_int, c_long, c_ulong, c_void_p
from typing import Any

from sentient.computer.service import App, ComputerError, MediaAction, Player
from sentient.terminal.guard import command_env

CREATE_NO_WINDOW = 0x08000000
TIMEOUT_S = 15

# Every player that tells Windows what it plays: Spotify, a browser tab, VLC, Media Player
_MEDIA = r"""
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$manager = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,Windows.Media.Control,ContentType=WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Wait-Result($op, $type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); if (-not $t.Wait(4000)) { throw 'timeout' }; $t.Result }
$m = Wait-Result ($manager::RequestAsync()) $manager
$first = $m.GetCurrentSession()
$all = @($m.GetSessions())
if ($first) { $all = @($all | Where-Object { $_.SourceAppUserModelId -eq $first.SourceAppUserModelId }) + @($all | Where-Object { $_.SourceAppUserModelId -ne $first.SourceAppUserModelId }) }
function Test-Playing($s) { $s.GetPlaybackInfo().PlaybackStatus -eq 'Playing' }
"""
_PLAYERS = _MEDIA + r"""
$props = [Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties,Windows.Media.Control,ContentType=WindowsRuntime]
$out = @($all | ForEach-Object {
  $p = $null; try { $p = Wait-Result ($_.TryGetMediaPropertiesAsync()) $props } catch { }
  @{ playing = [bool](Test-Playing $_); title = [string]$p.Title; artist = [string]$p.Artist } })
ConvertTo-Json -Compress -InputObject $out
"""
_DO = {
    "pause": "$who = @($all | Where-Object { Test-Playing $_ }); $how = 'TryPauseAsync'",
    "play": "$who = @(if (-not @($all | Where-Object { Test-Playing $_ })) { $all | Select-Object -First 1 }); $how = 'TryPlayAsync'",
    "next": "$who = @(@($all | Where-Object { Test-Playing $_ }) + $all | Select-Object -First 1); $how = 'TrySkipNextAsync'",
    "previous": "$who = @(@($all | Where-Object { Test-Playing $_ }) + $all | Select-Object -First 1); $how = 'TrySkipPreviousAsync'",
}
_ACT = r"""
$done = 0; $not = 0
foreach ($s in $who) { $ok = $false; try { $ok = Wait-Result ($s.$how()) ([bool]) } catch { }; if ($ok) { $done++ } else { $not++ } }
ConvertTo-Json -Compress -InputObject @($done, $not)
"""
_APPS = r"ConvertTo-Json -Compress -InputObject @(Get-StartApps | ForEach-Object { @{ name = [string]$_.Name; id = [string]$_.AppID } })"


def _windows_dir() -> str:
    return os.environ.get("SYSTEMROOT") or r"C:\Windows"


def _env() -> dict[str, str]:
    env = command_env()
    for key in [k for k in env if k.upper() == "PSMODULEPATH"]:
        del env[key]  # set by PowerShell 7, it keeps 5.1 from finding its own modules
    return env


def _powershell(script: str) -> Any:
    exe = os.path.join(_windows_dir(), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
    head = "$ErrorActionPreference = 'Stop'; [Console]::OutputEncoding = [System.Text.Encoding]::UTF8;\n"
    try:
        done = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-Command", head + script], capture_output=True,
                              timeout=TIMEOUT_S, stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, env=_env())
        if done.returncode == 0:
            return json.loads(done.stdout.decode("utf-8-sig"))
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        raise ComputerError("Windows didn't answer.") from exc
    raise ComputerError("Windows didn't allow that.")


# ------------------------------------------------------------------ the volume (Core Audio, no package needed)
class _Guid(ctypes.Structure):
    _fields_ = [("data", ctypes.c_ubyte * 16)]


def _guid(text: str) -> _Guid:
    import uuid

    return _Guid((ctypes.c_ubyte * 16)(*uuid.UUID(text).bytes_le))


_ENUMERATOR = "bcde0395-e52f-467c-8e3d-c4579291692e"
_I_ENUMERATOR = "a95664d2-9614-4f35-a746-de8db63617e6"
_I_VOLUME = "5cdf2c82-841e-4546-9722-0cf74078229a"
_GET_DEFAULT, _ACTIVATE, _SET_LEVEL, _GET_LEVEL, _SET_MUTE, _GET_MUTE, _RELEASE = 4, 3, 7, 9, 14, 15, 2
_NO_SPEAKER = "No speakers or headphones are connected."


def _com(obj: c_void_p, index: int, types: tuple = (), *args: Any) -> int:
    """Call method ``index`` of a COM object."""
    table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    return ctypes.WINFUNCTYPE(c_long, c_void_p, *types)(table[index])(obj, *args)


def _volume(level: int | None, mute: bool | None) -> tuple[int, bool]:
    ole = ctypes.WinDLL("ole32")
    ole.CoCreateInstance.argtypes = [POINTER(_Guid), c_void_p, c_ulong, POINTER(_Guid), POINTER(c_void_p)]
    ole.CoCreateInstance.restype = c_long
    ours = ole.CoInitializeEx(None, 0) >= 0
    held: list[c_void_p] = []

    def check(code: int, why: str = "Windows didn't change the volume.") -> None:
        if code < 0:
            raise ComputerError(why)

    try:
        for _ in range(3):
            held.append(c_void_p())
        enumerator, device, volume = held
        check(ole.CoCreateInstance(byref(_guid(_ENUMERATOR)), None, 1, byref(_guid(_I_ENUMERATOR)), byref(enumerator)))
        check(_com(enumerator, _GET_DEFAULT, (c_int, c_int, POINTER(c_void_p)), 0, 1, byref(device)), _NO_SPEAKER)
        check(_com(device, _ACTIVATE, (POINTER(_Guid), c_ulong, c_void_p, POINTER(c_void_p)),
                   byref(_guid(_I_VOLUME)), 1, None, byref(volume)), _NO_SPEAKER)
        if level is not None:
            check(_com(volume, _SET_LEVEL, (c_float, c_void_p), level / 100, None))
        if mute is not None:
            check(_com(volume, _SET_MUTE, (c_int, c_void_p), int(mute), None))
        now, off = c_float(), c_int()
        check(_com(volume, _GET_LEVEL, (POINTER(c_float),), byref(now)))
        check(_com(volume, _GET_MUTE, (POINTER(c_int),), byref(off)))
        return round(now.value * 100), bool(off.value)
    finally:
        for obj in reversed(held):
            if obj:
                _com(obj, _RELEASE)
        if ours:
            ole.CoUninitialize()


class Windows:
    def players(self) -> list[Player]:
        return [{"playing": bool(p["playing"]), "title": p["title"], "artist": p["artist"]} for p in _powershell(_PLAYERS)]

    def media(self, action: MediaAction) -> tuple[int, int]:
        done, refused = _powershell(_MEDIA + _DO[action] + _ACT)
        return int(done), int(refused)

    def volume(self, level: int | None = None, mute: bool | None = None) -> tuple[int, bool]:
        return _volume(level, mute)

    def apps(self) -> list[App]:
        return [{"name": a["name"], "id": a["id"]} for a in _powershell(_APPS)]

    def open_app(self, app: App) -> None:
        # through Explorer, so the app belongs to the desktop: it gets none of the engine's settings or keys and stays
        # open when Sentient closes
        try:
            subprocess.Popen([os.path.join(_windows_dir(), "explorer.exe"), f"shell:AppsFolder\\{app['id']}"],
                             env=_env(), close_fds=True)
        except OSError as exc:
            raise ComputerError(f"Windows couldn't open {app['name']}.") from exc

    def lock(self) -> None:
        if not ctypes.WinDLL("user32").LockWorkStation():
            raise ComputerError("Windows didn't lock the computer.")
