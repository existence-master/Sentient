"""Doing a recorded workflow again (#166): ``replay.json`` in a skill's folder, written by ``record.py``.

The script runs without a model: each step finds its element by the role and name it had when it was recorded and uses
it through ``BrowserService``, so every rule of the browser tools holds. A replay never buys, sends, posts or deletes:
it stops before such a step and names the ordinary tool for it, which asks the user about the page as it is now (unless
``browser.confirm_purchases`` is off, which turns these questions off for every browser tool). It
also stops, with the page as it looks, when a step's element isn't there, so the model can take over and go on from the
next step.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, NoReturn

from sentient.browser import safety
from sentient.browser.record import KEYS, MAX_STEPS, VERSION, fill, step_text
from sentient.browser.service import BrowserError, PageChanged, UsersTurn
from sentient.browser.snapshot import DESCRIBE_JS, ELEMENT_INFO_JS, REF_ATTR, identity
from sentient.tools.base import Risk

log = logging.getLogger(__name__)

FILE = "replay.json"
MAX_BYTES = 512 * 1024
FIND_TIMEOUT_S = 8.0
KINDS = {"open", "click", "type", "choose", "check", "press", "back", "tab", "sign_in", "user"}
_WITH_TARGET = {"click", "type", "choose", "check", "user"}

# a clickable element that isn't a button or a link, found again by its words
_TEXT_TARGET_JS = (
    "([name, ref]) => {\n" + DESCRIBE_JS
    + r"""
const REF = 'data-sentient-ref';
document.querySelectorAll('[' + REF + '="' + ref + '"]').forEach(el => el.removeAttribute(REF));
const same = Array.from(document.body.querySelectorAll('*')).filter(el => visible(el) &&
  getComputedStyle(el).cursor === 'pointer' && (el.innerText || '').replace(/\s+/g, ' ').trim() === name);
const el = same.filter(el => !same.some(o => o !== el && el.contains(o)));
if (el.length !== 1) return null;
el[0].setAttribute(REF, ref);
return { ...describe(el[0], ref), role: 'text', name };
}"""
)
_TEXT_REF = "e9001"


class ReplayError(ValueError):
    """A plain sentence: the skill has no recorded steps, or they can't be used."""


def load(folder: Path) -> dict:
    """The recorded steps in a skill's folder, checked: the file may have been edited or come from somewhere else."""
    path = folder / FILE
    if not path.is_file() or path.is_symlink():
        raise ReplayError(f"The skill {folder.name} has no recorded steps. Follow its procedure with the browser tools instead.")
    try:
        return _checked(json.loads(path.read_bytes()[: MAX_BYTES + 1]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        log.info("recorded steps of %s can't be used: %s", folder.name, exc)
        raise ReplayError(f"The recorded steps of the skill {folder.name} can't be read ({exc}). Follow its procedure with "
                          "the browser tools instead.") from exc


def _checked(script: Any) -> dict:
    if not isinstance(script, dict) or script.get("version") != VERSION:
        raise ValueError("made by another version of Sentient")
    steps, inputs = script.get("steps"), script.get("inputs") or []
    if not isinstance(steps, list) or not steps or len(steps) > MAX_STEPS * 2:
        raise ValueError("no steps")
    for item in inputs:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", str(item["name"])):
            raise ValueError(f"an input can't be called {item['name']}")
    for step in steps:
        if step.get("do") not in KINDS:
            raise ValueError(f"unknown step {step.get('do')}")
        if step["do"] in _WITH_TARGET and not isinstance(step.get("target"), dict):
            raise ValueError(f"a {step['do']} step without its element")
        if any(not isinstance(name, str) for name in (step.get("target") or {}).get("also") or []):
            raise ValueError("an element with a name that isn't text")
        if step["do"] == "press" and step.get("key") not in KEYS:
            raise ValueError(f"a key it doesn't press: {step.get('key')}")
    return {"version": VERSION, "start_url": str(script.get("start_url") or ""), "inputs": inputs, "steps": steps}


def values_for(script: dict, inputs: dict | None) -> tuple[dict, list[str]]:
    """``(value of every input, names left at the recorded value)``. An unknown name is an error, so a typo never
    quietly repeats what was recorded."""
    given = {str(k): "" if v is None else str(v) for k, v in (inputs or {}).items()}
    known = {i["name"]: str(i.get("example") or "") for i in script["inputs"]}
    if given and not known:
        raise ReplayError("This task has no inputs: it does the same thing every time. If that is what the user wants, call "
                          "browser_replay again with only the skill name.")
    if unknown := sorted(set(given) - set(known)):
        raise ReplayError(f"There is no input called {', '.join(unknown)}. The inputs are: {', '.join(known) or '(none)'}.")
    if blank := sorted(n for n, v in given.items() if re.fullmatch(r"<.*>|\.\.\.|…", v.strip())):
        raise ReplayError(f"Fill in a real value for {', '.join(blank)} from what the user asked for.")
    return {**known, **given}, [n for n in known if n not in given]


def _same(a: Any, b: Any) -> bool:
    return " ".join(str(a or "").split()).casefold() == " ".join(str(b or "").split()).casefold()


def find(elements: list[dict], target: dict) -> dict | None:
    """The element ``target`` describes among a snapshot's, or None when it isn't there or can't be told apart."""
    role, name = target.get("role"), target.get("name")
    of_role = [e for e in elements if e.get("role") == role]
    named = [e for e in of_role if _same(e.get("name"), name)] if name else [e for e in of_role if not e.get("name")]
    if len(named) > 1:
        href = str(named[0].get("href") or "")
        if role == "link" and 1 < len(href) < 100 and not href.startswith(("#", "javascript:")) and all(
            e.get("href") == href for e in named
        ):
            return named[0]  # they all go to the same place
        for key in ("id", "name_attr", "label", "type"):  # the same name twice: something steadier tells them apart
            if target.get(key):
                closer = [e for e in named if _same(e.get(key), target[key])]
                if len(closer) == 1:
                    return closer[0]
        return None  # not by their order: a list can be sorted differently, and the button is then another product's
    if named:
        return named[0]
    if target.get("tag") in {"input", "textarea", "select"} or role == "textbox":  # a field whose words changed: its id or form name
        for key in ("id", "name_attr"):
            if target.get(key):
                closer = [e for e in of_role if e.get(key) == target[key]]
                if len(closer) == 1:
                    return closer[0]
    return None


class _Stop(Exception):
    def __init__(self, result: dict):
        super().__init__(result.get("error") or result.get("paused") or "stopped")
        self.result = result


class Replay:
    def __init__(self, service: Any, ctx: Any, skill: str, script: dict, inputs: dict | None):
        self.service, self.ctx, self.skill, self.script = service, ctx, skill, script
        self.values, self.defaults = values_for(script, inputs)
        self.steps = script["steps"]
        self.downloads: dict[str, list] = {}
        self.clicked = False  # a button was clicked or Enter pressed: it may have sent something, whatever it says
        self.next_call: dict | None = None  # the arguments that go on after a stop
        self.asks_for: tuple | None = None  # what the user has to allow first: ("click" or "press <key>", identity(...))

    async def run(self, from_step: int = 1) -> dict:
        total = len(self.steps)
        if not 1 <= from_step <= total:
            raise ReplayError(f"There is no step {from_step}. The steps are 1 to {total}.")
        if from_step == 1:
            self.service.replay_tabs = []
        number = from_step
        try:
            for number in range(from_step, total + 1):
                step = self.steps[number - 1]
                self.ctx.progress({"kind": "browser", "text": f"Step {number} of {total}: {step_text(step, self.values)}"})
                try:
                    await self._do(step, number)
                except UsersTurn:  # it waited for the user already: no page to ask for, that would wait again
                    self._not_back(number)
                except BrowserError as exc:  # an option that is gone, an address that can't be opened
                    await self._gone(number, str(exc).rstrip("."))
        except _Stop as stop:
            # first, so that it is still there when a long result is cut short
            return {**({"already_clicked": True} if self.clicked else {}), **stop.result, **self.downloads}
        page = await self.service.snapshot(self.ctx)
        self._collect(page)
        out = {"done": True, "steps": total, "url": page["url"], "page": page["text"]}
        if self.defaults:
            out["recorded_values_used"] = {n: self.values[n] for n in self.defaults}
        return {**out, **self.downloads}

    # ------------------------------------------------------------------ steps
    async def _do(self, step: dict, number: int) -> None:
        kind, service, ctx = step["do"], self.service, self.ctx
        await self._users_turn(number)
        if kind == "open":
            if step.get("new_tab"):
                await service.new_tab(ctx)
            self._check(await service.open(ctx, str(step.get("url") or "")), number)
        elif kind == "back":
            self._check(await service.back(ctx), number)
        elif kind == "tab":
            if not service.use_replay_tab(int(step.get("index") or 0)):
                await self._gone(number, "the tab it used isn't open")
        elif kind == "sign_in":
            await self._signed_in(step, number)
        elif kind == "user":
            what = str(step.get("kind") or "private field")
            raise _Stop({**safety.needs_user(what), "step": number, "then": self._go_on(number)})
        elif kind == "press" and not step.get("target"):
            await self._press(step, number, None)
        else:
            act = {"click": self._click, "type": self._type, "choose": self._choose, "check": self._check_box, "press": self._press}[kind]
            while True:
                el = await self._find(step, number)
                try:
                    await act(step, number, el)
                    break
                except PageChanged:  # the user had the browser before it was this step's turn: find it on the page of now
                    continue
        service.note_replay_tab()

    async def _users_turn(self, number: int) -> bool:
        """Wait while the user has the browser (#191). True when they had it: the page can be another one now."""
        if not self.service.with_user:
            return False
        if not await self.service.wait_for_user(self.ctx):
            self._not_back(number)
        return True

    def _not_back(self, number: int) -> NoReturn:
        raise _Stop({"error": f"The user has the browser and hasn't handed it back, so this stopped before step {number}.",
                     "step": number, "then": self._go_on(number - 1)})

    async def _click(self, step: dict, number: int, el: dict) -> None:
        if self._asks(safety.click_risk(el)):
            page = await self._page_text()  # the ref has to be the one in the page the model gets
            now = self._on_page(await self._target(step, number))
            if now is None:
                await self._gone(number, "it was there a moment ago and isn't any more")
            self.asks_for = ("click", identity(page["url"], now))
            await self._pause(number, f'browser_click with ref "{now["ref"]}"', page)
        self.clicked = self.clicked or el.get("role") != "link"
        self._check(await self.service.click(self.ctx, el["ref"], turns=self.turns), number)

    async def _type(self, step: dict, number: int, el: dict) -> None:
        self._check(await self.service.type(self.ctx, el["ref"], fill(step.get("text"), self.values), turns=self.turns), number)

    async def _choose(self, step: dict, number: int, el: dict) -> None:
        self._check(await self.service.select(self.ctx, el["ref"], fill(step.get("option"), self.values), turns=self.turns), number)

    async def _check_box(self, step: dict, number: int, el: dict) -> None:
        if bool(el.get("checked")) != bool(step.get("checked")):
            await self._click(step, number, el)

    async def _press(self, step: dict, number: int, el: dict | None) -> None:
        key = str(step["key"])
        if el is not None:
            page = await self.service._page(self.ctx)
            loc = page.locator(f'[{REF_ATTR}="{el["ref"]}"]').first
            with contextlib.suppress(Exception):
                await loc.focus(timeout=3_000)
                el = {**(await loc.evaluate(ELEMENT_INFO_JS)), "near": el.get("near"), "near_cut": el.get("near_cut")}
            self.service._focused = el
        if self._asks(safety.press_risk(key, el)):
            snap = await self.service.snapshot(self.ctx)
            self.asks_for = (f"press {key}", identity(snap["url"], await self.service.focused_now(self.ctx)))
            await self._pause(number, f'browser_press with key "{key}"', snap)
        self.clicked = self.clicked or key == "Enter"
        self._check(await self.service.press(self.ctx, key, turns=self.turns if el is not None else None), number)

    async def _signed_in(self, step: dict, number: int) -> None:
        page = await self.service.snapshot(self.ctx)
        self._collect(page)
        if any(e.get("type") == "password" for e in self.service.snapshot_elements()):
            site = step.get("site") or "this site"
            raise _Stop({
                "error": f"Step {number} needs the user to be signed in to {site}, and the page asks for a password. "
                         "Call browser_ask_user so they can sign in.",
                "needs_user": f"{site} asks you to sign in", "step": number, "then": self._go_on(number - 1),
            })

    # ------------------------------------------------------------------ finding, checking, stopping
    async def _target(self, step: dict, number: int) -> dict:
        target = step["target"]
        name, *others = (fill(t, self.values) for t in (target.get("name"), *(target.get("also") or [])))
        if (other := next((o for o in others if not _same(o, name)), None)) is not None:
            await self._gone(number, f'two inputs had the same value when it was shown, so it can be "{name}" or "{other}"')
        return {**target, "name": name}

    def _on_page(self, target: dict) -> dict | None:
        """The element in the last snapshot; words that can be clicked were found with it."""
        if target.get("role") == "text":
            return ((self.service._snap or {}).get("refs") or {}).get(_TEXT_REF)
        return find(self.service.snapshot_elements(), target)

    async def _find(self, step: dict, number: int) -> dict:
        target = await self._target(step, number)
        deadline = time.monotonic() + FIND_TIMEOUT_S
        while True:  # a page may still be loading what the step needs
            turns = self.service.turns
            page = await self.service.snapshot(self.ctx)
            self._collect(page)
            el = find(self.service.snapshot_elements(), target) if target.get("role") != "text" else await self._find_text(target)
            if await self._users_turn(number) or self.service.turns != turns:  # also while the snapshot was taken
                deadline = time.monotonic() + FIND_TIMEOUT_S
                continue  # look again: what was found is from before they had it
            if el is not None and not el.get("disabled"):
                self.turns = turns  # its ref is good until the user has the browser again
                return el
            if time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.3)
        why = "it can't be used right now" if el is not None else "it isn't on the page, or there are several like it"
        if el is None and int(target.get("of") or 1) > 1:
            why += f" (it was number {int(target.get('nth') or 0) + 1} of {target['of']} when the user showed it)"
        await self._gone(number, why)
        raise AssertionError("unreachable")

    async def _find_text(self, target: dict) -> dict | None:
        page = await self.service._page(self.ctx)
        el = None
        with contextlib.suppress(Exception):
            el = await page.evaluate(_TEXT_TARGET_JS, [target["name"], _TEXT_REF])
        if el:
            self.service.add_snapshot_element(el)
        return el

    def _asks(self, risk: Risk) -> bool:
        return risk >= Risk.send and self.service.app.config.browser.confirm_purchases

    def _check(self, result: dict, number: int) -> None:
        self._collect(result)
        if result.get("error"):
            raise _Stop({**result, "step": number, "then": self._go_on(number)})

    def _collect(self, result: dict) -> None:
        for key in ("downloads", "download_errors", "dialogs"):
            for item in result.pop(key, None) or []:
                if item not in self.downloads.setdefault(key, []):
                    self.downloads[key].append(item)

    def _go_on(self, done: int) -> str:
        self.next_call = None
        if done >= len(self.steps):
            return "That was the last step. Call browser_snapshot to check how it went."
        given = {n: v for n, v in self.values.items() if n not in self.defaults}
        self.next_call = {"skill": self.skill, "from_step": done + 1, **({"inputs": given} if given else {})}
        return f"To go on after that, call browser_replay with {json.dumps(self.next_call, ensure_ascii=False)}."

    async def _pause(self, number: int, call: str, page: dict) -> None:
        what = step_text(self.steps[number - 1], self.values)
        raise _Stop({
            "paused": f"Nothing was bought, sent or deleted. Step {number} of {len(self.steps)} is: {what}. Only the user can "
                      f"allow that. Call {call} now; it asks them.",
            "step": number, "then": self._go_on(number), "page": page["text"],
        })

    async def _gone(self, number: int, why: str) -> None:
        try:
            page = (await self._page_text())["text"]
        except BrowserError as exc:  # no page to show either
            page = str(exc)
        what = step_text(self.steps[number - 1], self.values)
        raise _Stop({
            "error": f"Stopped at step {number} of {len(self.steps)} ({what}): {why}. Do that step yourself with the browser "
                     "tools, using the page below, or skip it when the page is already past it.",
            "step": number, "then": self._go_on(number), "page": page,
        })

    async def _page_text(self) -> dict:
        """The page for the model. The refs in it are the ones the next call uses."""
        text_target = (self.service._snap or {}).get("refs", {}).get(_TEXT_REF)
        page = await self.service.snapshot(self.ctx)
        self._collect(page)
        if text_target:
            await self._find_text(text_target)
        return page
