"""Browser tools (plugin ``browser``). Contract: docs/API.md section 12.

Tools are thin wrappers over :class:`BrowserService`. Failures come back to the model as a
friendly ``{"error": ...}``. Clicks, typing with submit and key presses carry a ``risk_fn`` so a
click on "Place order" is approved as ``send`` rather than ``write``.
"""

from __future__ import annotations

import functools
from typing import Any

from sentient.browser import replay
from sentient.browser.service import (
    DEFAULT_PROFILE,
    BrowserError,
    _friendly_playwright_error,
    service_from,
)
from sentient.tools.base import SIGN_IN_KEY, Risk, Tool, ToolContext, ToolPlugin, tool

SAFETY = (
    " Never type passwords, card numbers or one-time codes and never complete a purchase, payment or post without "
    "the user's approval: when a site needs signing in, call browser_ask_user so the user signs in themselves."
)
# chats where the user sits at this computer and sees the browser window
_AT_THE_COMPUTER = ("desktop", "voice")


def _risk(kind: str, arguments: dict | None, ctx: Any) -> Risk | None:
    try:
        return service_from(ctx).risk_for(kind, arguments or {})
    except Exception:
        return Risk.send if kind == "click" else None


def _describe(kind: str, arguments: dict | None, ctx: Any) -> dict:
    try:
        return service_from(ctx).describe_for(kind, arguments or {})
    except Exception:
        return {}


def _refuses_typing(arguments: dict | None, ctx: Any) -> bool:
    return service_from(ctx).refuses_typing(arguments or {})


def _opened(arguments: dict | None, ctx: Any) -> str:
    return str((arguments or {}).get("url") or "")


def _link(arguments: dict | None, ctx: Any) -> str:
    try:
        return service_from(ctx).link_for(arguments or {})
    except Exception:
        return ""


# the web address a call loads, so an address that could carry data to a new site asks first (ADR 0018)
_ADDRESS = {"browser_open": _opened, "browser_click": _link}


def btool(name: str, *, risk: Risk, risk_kind: str | None = None):
    def wrap(fn):
        @functools.wraps(fn)
        async def safe(ctx: ToolContext, **kwargs: Any) -> Any:
            try:
                service = service_from(ctx)
                if not await service.wait_for_user(ctx):
                    return {"error": "The user has the browser and hasn't handed it back. Go on without it, or say so."}
                result = await fn(ctx, **kwargs)
                why = result.get("needs_user") if isinstance(result, dict) else None
                if not why and isinstance(result, dict) and "task_id" in (ctx.extra or {}):  # a task can pause here (tasks/stuck.py)
                    if result.get(SIGN_IN_KEY):
                        result["page"] = service.stopped_for_user()
                    elif result.get("url") and service.active_profile not in ("", DEFAULT_PROFILE):
                        result.setdefault("profile", service.active_profile)
                return await _users_turn(service, ctx, result, str(why)) if why else result
            except BrowserError as exc:
                return {"error": str(exc)}
            except Exception as exc:
                if type(exc).__module__.startswith("playwright"):
                    return {"error": _friendly_playwright_error(exc)}
                raise

        # every browser result shows a page someone else wrote; typing puts text into that page (ADR 0018)
        t: Tool = tool(
            name, risk=risk, untrusted_output=True, exfiltrates=name in {"browser_type", "browser_replay"},
            url_fn=_ADDRESS.get(name),
        )(safe)
        if risk_kind:
            t.risk_fn = functools.partial(_risk, risk_kind)  # type: ignore[attr-defined]
            t.describe_fn = functools.partial(_describe, risk_kind)  # type: ignore[attr-defined]
        if name == "browser_type":
            t.refuses_fn = _refuses_typing
        return t

    return wrap


async def _users_turn(service: Any, ctx: ToolContext, result: dict, why: str) -> dict:
    """A step only the user can do. In a chat at the computer they get the browser and Sentient waits; a task pauses
    (tasks/stuck.py) and its card opens the browser; from a phone the answer says where to do it."""
    page = service.stopped_for_user()
    if "task_id" in (ctx.extra or {}) or ctx.origin != "user":
        return {**result, "page": page} if page else result
    if ctx.channel not in _AT_THE_COMPUTER:
        return {**result, "error": f"Only the user can do this step ({why}), at the computer Sentient runs on: in Sentient, "
                                   "open the Browser panel and press Take over. Tell them that and stop here."}
    page = await service.ask_user(ctx, why)
    # a replay (#166) says how to go on after the step
    return {**page, "then": result["then"]} if result.get("then") and page.get("ok") else page


@btool("browser_open", risk=Risk.read)
async def browser_open(ctx: ToolContext, url: str, profile: str = "") -> dict:
    """Open a web address in Sentient's own browser and return a snapshot of the page: its buttons, links and
    fields with refs like [e12], plus the page text. Use for websites without an integration or when you need to
    click or fill things in; to only read an article, web_fetch is faster. `profile` picks a named browser profile
    (each has its own sign-ins) for this and the following browser calls; leave it empty to use the task's or skill's
    profile, else the default one."""
    return await service_from(ctx).open(ctx, url, profile)


@btool("browser_snapshot", risk=Risk.read)
async def browser_snapshot(ctx: ToolContext) -> dict:
    """Describe the current page: interactive elements with refs like [e12] button "Sign in" and the visible text.
    Call it after anything changes the page; refs from an older snapshot stop working."""
    return await service_from(ctx).snapshot(ctx)


@btool("browser_click", risk=Risk.write, risk_kind="click")
async def browser_click(ctx: ToolContext, ref: str) -> dict:
    """Click the element with this ref (from browser_snapshot), e.g. "e12". Buttons that buy, pay, send, post,
    delete or confirm need the user's approval."""
    return await service_from(ctx).click(ctx, ref)


@btool("browser_type", risk=Risk.write, risk_kind="type")
async def browser_type(ctx: ToolContext, ref: str, text: str, submit: bool = False) -> dict:
    """Replace the text in a field (ref from browser_snapshot) with `text`. submit=true presses Enter afterwards,
    for example to run a search."""
    return await service_from(ctx).type(ctx, ref, text, submit)


@btool("browser_select", risk=Risk.write)
async def browser_select(ctx: ToolContext, ref: str, option: str) -> dict:
    """Choose an option in a dropdown list (a combobox ref from browser_snapshot) by its visible label."""
    return await service_from(ctx).select(ctx, ref, option)


@btool("browser_press", risk=Risk.write, risk_kind="press")
async def browser_press(ctx: ToolContext, key: str) -> dict:
    """Press a key in the page: Enter, Tab, Escape, ArrowDown, PageDown, or a combination like Control+a."""
    return await service_from(ctx).press(ctx, key)


@btool("browser_scroll", risk=Risk.read)
async def browser_scroll(ctx: ToolContext, direction: str = "down") -> dict:
    """Scroll the page: down, up, top, bottom, left or right. Then call browser_snapshot."""
    return await service_from(ctx).scroll(ctx, direction)


@btool("browser_back", risk=Risk.read)
async def browser_back(ctx: ToolContext) -> dict:
    """Go back to the previous page in the current tab."""
    return await service_from(ctx).back(ctx)


@btool("browser_tabs", risk=Risk.read)
async def browser_tabs(ctx: ToolContext, profile: str = "") -> dict:
    """List the open browser tabs with their index, address and title. `profile` works as in browser_open."""
    return await service_from(ctx).tabs(ctx, profile)


@btool("browser_switch_tab", risk=Risk.read)
async def browser_switch_tab(ctx: ToolContext, index: int) -> dict:
    """Make the tab with this index (from browser_tabs) the one the other browser tools act on."""
    return await service_from(ctx).switch_tab(ctx, index)


@btool("browser_extract", risk=Risk.read)
async def browser_extract(ctx: ToolContext, question: str = "") -> dict:
    """Return the readable main text of the current page without menus and scripts. Pass `question` to keep the
    most relevant parts of a long page."""
    return await service_from(ctx).extract(ctx, question)


@btool("browser_screenshot", risk=Risk.read)
async def browser_screenshot(ctx: ToolContext) -> dict:
    """Save a picture of the current page to the files folder (outputs/browser/) and return its file name."""
    return await service_from(ctx).screenshot(ctx)


@btool("browser_replay", risk=Risk.write)
async def browser_replay(ctx: ToolContext, skill: str = "", inputs: dict | None = None, from_step: int = 1) -> dict:
    """Repeat a task the user showed once, step by step and without guessing. Only for a skill whose procedure says to use
    browser_replay. `inputs` holds the values for this time by input name; one you leave out keeps the value the user
    typed when showing it. It returns the final page, or stops at a step and says what to call next. `from_step` goes on
    after such a stop."""
    service = service_from(ctx)
    if not str(skill or "").strip():
        # nothing runs here that the user wasn't asked about: ``_fill_replay`` puts the arguments in before that
        left = service.replay_left
        if left is None or left["run"] != service.run_of(ctx):
            return {"error": "Nothing was done: `skill` is missing. Name the skill whose task to repeat."}
        return {"error": f"Nothing was done: the arguments are missing. First do the step it stopped at, if you haven't. {left['then']}"}
    found = _shown_skill(skill, ctx)
    if found is None:
        return {"error": f"There is no active skill called {skill}."}
    try:
        script = replay.load(found.dir)
        run = replay.Replay(service, ctx, found.name, script, inputs)
        if found.browser_profile:
            service.use_profile(ctx, found.browser_profile)
        service.replay_left = None  # what an earlier stop named is over, also when this one fails halfway
        result = await run.run(int(from_step or 1))
    except replay.ReplayError as exc:
        return {"error": str(exc)}
    service.replay_left = {
        "run": service.run_of(ctx), "then": result["then"], "call": run.next_call, "asks_for": run.asks_for, "done": False,
    } if run.next_call else None
    return result


def _fill_replay(arguments: dict, ctx: Any) -> dict | None:
    """The arguments of a replay that goes on, when the model left them all out (haiku often does, #166): those the stop
    named, once the user allowed that step and it was done. After any other stop it isn't clear what was done."""
    service = service_from(ctx)
    left = service.replay_left
    if any(v not in (None, "", {}) for v in arguments.values()) or left is None or left["run"] != service.run_of(ctx) or not left["done"]:
        return None
    left["done"] = False  # used up: a second empty call in the same answer must not repeat those steps
    return dict(left["call"])


def _shown_skill(name: Any, ctx: Any) -> Any:
    lib = (getattr(ctx, "extra", None) or {}).get("skills")
    return lib.get(str(name or "").strip().lower()) if lib is not None else None


def _replay_risk(arguments: dict | None, ctx: Any) -> Risk | None:
    """Without a skill there is nothing to repeat, and nothing to ask the user about."""
    return None if _shown_skill((arguments or {}).get("skill"), ctx) is not None else Risk.read


def _describe_replay(arguments: dict | None, ctx: Any) -> dict:
    """The approval card names the task and every value it will use, also those left as they were shown."""
    args = arguments or {}
    found = _shown_skill(args.get("skill"), ctx)
    if found is None:
        return {}
    try:
        script = replay.load(found.dir)
        values, _ = replay.values_for(script, args.get("inputs"))
    except replay.ReplayError:
        return {}
    used = ", ".join(f"{i.get('label') or i['name']}: {values[i['name']]}" for i in script["inputs"])
    return {"risk_label": "Repeats a task you showed", "target": f"{found.name} ({used})" if used else found.name}


browser_replay.fill_fn = _fill_replay  # type: ignore[attr-defined]
browser_replay.describe_fn = _describe_replay  # type: ignore[attr-defined]
browser_replay.risk_fn = _replay_risk  # type: ignore[attr-defined]
browser_replay.exfiltrates = lambda arguments, ctx: _shown_skill((arguments or {}).get("skill"), ctx) is not None


@btool("browser_ask_user", risk=Risk.read)
async def browser_ask_user(ctx: ToolContext, step: str) -> dict:
    """Give the user the browser for a step only they can do on the page that is open now: signing in, a one-time code,
    a CAPTCHA, card details. Sentient shows them the window, waits until they are done and returns the page after it.
    `step` says what to do in a few words, for example "sign in to example.com"."""
    if not service_from(ctx).running:
        return {"error": "No page is open. Open the site with browser_open first."}
    return {"error": "Only the user can do this step.", "needs_user": " ".join(str(step or "").split())[:160] or "do the next step on this page"}


@btool("browser_close", risk=Risk.read)
async def browser_close(ctx: ToolContext) -> dict:
    """Close the browser when you are done with websites. It reopens automatically when needed."""
    return await service_from(ctx).close_tool(ctx)


# the safety rules ride on the tools the model uses to act
for _t in (browser_open, browser_click, browser_type, browser_replay):
    _t.description += SAFETY


class BrowserPlugin(ToolPlugin):
    id = "browser"
    display_name = "Web Browser"
    description = (
        "Uses a real web browser (Edge or Chrome) on your computer for websites without an integration: searching, "
        "filling in forms, reading pages. You sign in yourself, and it asks before buying, sending or deleting anything."
    )
    category = "utilities"
    icon = "browser"
    auth = "none"
    selection_hint = (
        "Use to operate a website step by step (open, click, type, choose, read) when no integration or web_fetch "
        "can do the job, for example booking forms, shopping carts or sites that need the user's sign-in."
    )
    tools = [
        browser_open, browser_snapshot, browser_click, browser_type, browser_select, browser_press,
        browser_scroll, browser_back, browser_tabs, browser_switch_tab, browser_extract, browser_screenshot,
        browser_replay, browser_ask_user, browser_close,
    ]
