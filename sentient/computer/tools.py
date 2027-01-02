"""Tools for the computer Sentient runs on (#699). Registered by ``ComputerService`` where the system can do it. Quick
commands call these same tools without the model."""

from __future__ import annotations

from typing import Any

from sentient.computer.service import ComputerError, MediaAction, PartlyDone
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool
from sentient.tools.rules import OUTSIDE_KEY

NO_PLAYER = "No music or video player is open on this computer."
SHOWN = 8


def _service(ctx: ToolContext) -> Any:
    return ctx.extra["app"].computer


@tool(risk=Risk.write, internal=True)
async def media_control(ctx: ToolContext, action: MediaAction) -> dict:
    """Pause, resume or skip the music or video playing on the user's computer, in whatever app or browser tab it
    plays (on a Mac only in Music and Spotify). It can't choose what to play."""
    try:
        done, refused = await _service(ctx).media(action)
        if done and refused:  # only pausing reaches several
            return {"status": "partial", "action": action,
                    "detail": f"Paused {done} of {done + refused} players. The other didn't stop." if refused == 1
                    else f"Paused {done} of {done + refused} players. The others didn't stop."}
        if done:
            return {"status": "success", "action": action}
        players = await _service(ctx).players()
    except PartlyDone as exc:
        return {"status": "partial", "action": action, "detail": str(exc)}
    except ComputerError as exc:
        return {"error": str(exc)}
    if not players:
        return {"error": NO_PLAYER}
    playing = any(p["playing"] for p in players)
    if action == "pause" and not playing:
        return {"status": "nothing_to_do", "detail": "Nothing is playing."}
    if action == "play" and playing:
        return {"status": "nothing_to_do", "detail": "It is already playing."}
    return {"error": "The player didn't do that."}


def _named(players: list[dict]) -> list[dict]:
    return [{"title": p["title"][:200], "artist": p["artist"][:200]} for p in players]


# a web page or a video sets its own title, so a result with one is marked as outside content (ADR 0018)
@tool(risk=Risk.read, untrusted_output=False)
async def media_now_playing(ctx: ToolContext) -> dict:
    """What song or video is playing on the user's computer right now: its title and artist."""
    try:
        players = await _service(ctx).players()
    except ComputerError as exc:
        return {"error": str(exc)}
    if not players:
        return {"status": "success", "playing": [], "detail": NO_PLAYER}
    return {OUTSIDE_KEY: "a song or video title", "status": "success",
            "playing": _named([p for p in players if p["playing"]]),
            "paused": _named([p for p in players if not p["playing"]])}


@tool(risk=Risk.write, internal=True)
async def computer_volume(ctx: ToolContext, level: int | None = None, change: int = 0, mute: bool | None = None) -> dict:
    """The sound volume of the user's computer. `level`: set it, 0 to 100. `change`: move it instead, 10 for a bit
    louder, -10 for a bit quieter. `mute`: true turns the sound off, false turns it back on. With none of them it only
    says how loud it is."""
    try:
        now, muted = await _service(ctx).volume(level, change, mute)
    except ComputerError as exc:
        return {"error": str(exc)}
    return {"status": "success", "volume": now, "muted": muted}


@tool(risk=Risk.write, describe_fn=lambda a, ctx: {"risk_label": "Opens an app", "target": str((a or {}).get("name") or "")})
async def open_app(ctx: ToolContext, name: str) -> dict:
    """Open an app that is installed on the user's computer, by its name in the Start menu or the Applications folder:
    "Spotify", "Word". It only opens the app: it can't click or type in it. For a website use the browser tools."""
    try:
        opened, several = await _service(ctx).open_app(name)
    except ComputerError as exc:
        return {"error": str(exc)}
    if opened is not None:
        return {"status": "success", "opened": opened["name"]}
    if several:
        return {"error": f"More than one app fits {name}. Ask which one.", "apps": [a["name"] for a in several[:SHOWN]]}
    return {"error": f"No app called {name} is installed on this computer."}


@tool(risk=Risk.write, describe_fn=lambda a, ctx: {"risk_label": "Locks this computer"})
async def lock_computer(ctx: ToolContext) -> dict:
    """Lock the user's computer, so it needs their password or face again. Apps, music and Sentient keep running."""
    try:
        await _service(ctx).lock_screen()
    except ComputerError as exc:
        return {"error": str(exc)}
    return {"status": "success"}


class ComputerPlugin(ToolPlugin):
    id = "computer"
    display_name = "This computer"
    description = "Pause or skip what's playing, change the volume, open an app, lock the screen."
    category = "core"
    icon = "IconDeviceDesktop"
    selection_hint = ("pause the music, next song, what song is this, turn the volume up or down, mute, open or launch an app "
                      "or program on this computer, lock the computer")
    tools = [media_control, media_now_playing, computer_volume, open_app, lock_computer]
