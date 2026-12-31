"""Recording a workflow the user shows once in the browser (#166).

``Recorder`` listens in the page through the DevTools protocol. Its script runs in an isolated world: the site can
neither see it nor call it, so a page can't add steps of its own. Only real input counts (``isTrusted``).

What a secret field holds never leaves the page: for a password, a card number, a one-time code and the like, and for
everything in a form that asks for a password, the script reports that the field was used and nothing else.
``Recording`` checks again on this side and also drops card, bank and ID numbers typed into ordinary fields.

``Recording.script()`` turns the events into the steps ``replay.py`` runs: what was typed or chosen becomes an input
with the recorded value as its example, and a later click on something with that value in its name follows the input.
Nothing is written to disk until the user saves the recording as a skill.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from sentient.browser import safety
from sentient.browser.snapshot import DESCRIBE_JS
from sentient.skills.loader import slugify
from sentient.tools import sensitive

log = logging.getLogger(__name__)

WORLD = "sentient-recorder"
BINDING = "sentientRecorded"
MAX_MINUTES = 10
MAX_STEPS = 150
MAX_TEXT = 2_000
VERSION = 1
TARGET_KEYS = ("role", "name", "tag", "type", "id", "name_attr", "label", "placeholder", "nth", "of")
KEYS = {"Enter", "Escape", "ArrowDown", "ArrowUp"}
WARNINGS = {
    "frame": "You used a part of the page that comes from another site (an embedded frame). Sentient can't repeat that.",
    "file": "You picked a file. Sentient can't repeat that step.",
    "full": f"The recording stopped at {MAX_STEPS} steps.",
    "time": f"The recording stopped after {MAX_MINUTES} minutes.",
}
# address parameters that sign somebody in or prove who they are, without "_" and "-"; never written into a script
_SECRET_PARAMS = {
    "token", "code", "otp", "auth", "sig", "signature", "ticket", "nonce", "oobcode", "apikey", "accesstoken",
    "refreshtoken", "idtoken", "authtoken", "logintoken", "secret", "clientsecret", "password", "session", "sessionid",
    "sessiontoken", "sid", "state",
}

# how the browser says that an address came from the user, not from a page
_TYPED = {"typed", "auto_bookmark", "generated", "keyword", "keyword_generated"}

RECORDER_JS = (
    "(() => {\nif (window !== window.top || globalThis.__sentientRecorder) return;\nglobalThis.__sentientRecorder = true;\n"
    + DESCRIBE_JS
    + "const SECRET = "
    + json.dumps([pattern.pattern for _kind, pattern in safety._SENSITIVE_PATTERNS])
    + ".map(p => new RegExp(p));\n"
    + r"""
const send = o => globalThis.BINDING(JSON.stringify(o));
const words = s => String(s || '').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/[_\-.\[\]:\/]+/g, ' ')
  .replace(/\s+/g, ' ').trim().toLowerCase();
const wasPassword = new WeakSet();  // a "show password" button turns the field into a plain one
const inputType = el => (el.getAttribute('type') || '').toLowerCase();
const isText = el => !!el && (el.isContentEditable || el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' &&
  !['button', 'submit', 'reset', 'image', 'checkbox', 'radio', 'file', 'range', 'color', 'hidden'].includes(inputType(el))));
function secret(el) {
  if (wasPassword.has(el) || inputType(el) === 'password') { wasPassword.add(el); return true; }
  const ac = (el.getAttribute('autocomplete') || '').toLowerCase().split(/\s+/);
  if (ac.some(t => t === 'current-password' || t === 'new-password' || t === 'one-time-code' ||
      (t.startsWith('cc-') && t !== 'cc-name'))) return true;
  const text = [el.getAttribute('aria-label'), labelFor(el), el.getAttribute('placeholder'), el.getAttribute('name'),
    el.id, el.getAttribute('title')].map(words).join(' ');
  return SECRET.some(rx => rx.test(text));
}
function signIn(el) {
  const form = el.form || el.closest('form');
  return !!form && Array.from(form.querySelectorAll('input')).some(i => inputType(i) === 'password' || wasPassword.has(i));
}
const nameFor = el => nameOf(el, labelFor(el));
function target(el) {
  const role = roleOf(el), name = nameFor(el);
  const same = Array.from(document.querySelectorAll(SELECTOR)).filter(o => o === el ||
    (roleOf(o) === role && visible(o) && nameFor(o) === name));
  return { role, name, tag: el.tagName.toLowerCase(), type: inputType(el), id: el.id || '', name_attr: el.getAttribute('name') || '',
    label: labelFor(el), placeholder: clip(el.getAttribute('placeholder'), 80), nth: same.indexOf(el), of: same.length,
    autocomplete: el.getAttribute('autocomplete') || '' };
}
const valueOf = el => el.isContentEditable ? el.innerText : el.value;
function typed(el, text) {
  if (secret(el)) send({ do: 'secret', target: target(el), sign_in: signIn(el) });
  else if (signIn(el)) send({ do: 'secret', target: target(el), sign_in: true });
  else send({ do: 'type', target: target(el), text });
}
let dirty = null, enterAt = -1000, newline = null, idle = 0;
function flush() {
  const el = dirty;
  dirty = null;
  if (el) typed(el, valueOf(el));
}
globalThis.__sentientRecorder = flush;
function on(name, fn) {
  window.addEventListener(name, e => {
    if (!e.isTrusted) return;
    const el = e.composedPath()[0];
    try { fn(e, el && el.nodeType === 1 ? el : null); } catch (err) { /* never disturb the page */ }
  }, true);
}
const editable = el => { while (el && el.isContentEditable && el.parentElement && el.parentElement.isContentEditable) el = el.parentElement; return el; };
on('focusin', (e, el) => { if (el && inputType(el) === 'password') wasPassword.add(el); });
on('input', (e, el) => {
  el = editable(el);
  if (!isText(el)) return;
  if (inputType(el) === 'password') wasPassword.add(el);
  if (newline && newline.el === el && /^insert(LineBreak|Paragraph)$/.test(e.inputType || '')) newline.cancelled = true;
  if (dirty !== el) flush();
  dirty = el;
  clearTimeout(idle);  // a page can go away without another event: what was typed is noted after a short pause too
  idle = setTimeout(() => { if (dirty === el) typed(el, valueOf(el)); }, 400);
});
on('change', (e, el) => {
  if (!el) return;
  if (el.tagName === 'SELECT') {
    flush();
    const o = el.selectedOptions[0];
    if (secret(el) || signIn(el)) send({ do: 'secret', target: target(el), sign_in: signIn(el) });
    else if (o) send({ do: 'choose', target: target(el), option: clip(o.label || o.text, 200) });
  } else if (['checkbox', 'radio'].includes(inputType(el))) {
    flush();
    if (signIn(el)) send({ do: 'secret', target: target(el), sign_in: true });
    else send({ do: 'check', target: target(el), checked: !!el.checked });
  } else if (inputType(el) === 'file') { flush(); send({ do: 'file' }); }
  else if (el === dirty) flush();
});
on('focusout', (e, el) => { if (dirty && editable(el) === dirty) flush(); });
on('keydown', (e, el) => {
  if (!el || el.tagName === 'SELECT' || e.isComposing || e.ctrlKey || e.altKey || e.metaKey || !['Enter', 'Escape', 'ArrowDown', 'ArrowUp'].includes(e.key)) return;
  el = editable(el);
  const multi = el.isContentEditable || el.tagName === 'TEXTAREA';
  const press = () => signIn(el) ? send({ do: 'secret', target: target(el), sign_in: true })
    : send({ do: 'press', key: e.key, target: isText(el) ? target(el) : null });
  if (e.key === 'Enter') {
    if (!isText(el) || e.shiftKey) return;  // Enter on a button or link arrives as its click
    if (!multi) { flush(); enterAt = performance.now(); press(); return; }
    // in a message box Enter sends, elsewhere it starts a new line: the page's own reaction tells which
    const note = newline = { el, cancelled: false }, text = valueOf(el), had = dirty === el;
    setTimeout(() => {
      if (note.cancelled) return;
      if (had) { dirty = null; typed(el, text); }
      press();
    }, 0);
    return;
  }
  if (e.key !== 'Escape' && (multi || !(roleOf(el) === 'combobox' || el.getAttribute('aria-autocomplete') || el.getAttribute('aria-controls')))) return;
  flush();
  press();
});
on('click', (e, el) => {
  if (!el || e.detail > 1) return;
  const path = e.composedPath().filter(n => n.nodeType === 1);
  const hit = path.find(n => n.matches(SELECTOR));
  if (hit) {
    if (isText(hit) || hit.tagName === 'SELECT' || ['checkbox', 'radio', 'file', 'range', 'color'].includes(inputType(hit))) return;
    if (e.detail === 0 && performance.now() - enterAt < 200) return;  // the button Enter pressed for the form
    flush();
    if (signIn(hit)) send({ do: 'secret', target: target(hit), sign_in: true });
    else send({ do: 'click', target: target(hit) });
    return;
  }
  const label = path.find(n => n.tagName === 'LABEL');
  if (label && label.control) return;  // its box reports the change
  // something clickable that says nothing about being a button: found again by its words
  const words = path.find(n => n.innerText && n.innerText.trim() && getComputedStyle(n).cursor === 'pointer');
  if (!words) return;
  const text = words.innerText.replace(/\s+/g, ' ').trim();
  if (text.length > 80) return;
  flush();
  send({ do: 'click', target: { role: 'text', name: text, tag: words.tagName.toLowerCase(), nth: 0, of: 1 } });
});
window.addEventListener('blur', () => setTimeout(() => {
  const at = document.activeElement;
  if (at && at.tagName === 'IFRAME') send({ do: 'frame' });
}, 0));
window.addEventListener('pagehide', flush);
})();"""
).replace("BINDING", BINDING)


# ----------------------------------------------------------------------------- the recording (pure, no browser)
def _is_secret(param: str) -> bool:
    return re.sub(r"[^a-z0-9]", "", param.lower()) in _SECRET_PARAMS


def clean_url(url: str) -> str:
    """A web address without a user name, a password or parameters that sign somebody in."""
    parts = urlsplit(url or "")
    host = parts.netloc.rpartition("@")[2]
    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        kept = [(k, v) for k, v in pairs if not _is_secret(k)]
        if len(kept) != len(pairs):
            query = urlencode(kept)
    keys = [p.partition("=")[0] for p in re.split(r"[#&?;/]", unquote(parts.fragment)) if "=" in p]
    fragment = "" if any(_is_secret(k) for k in keys) else parts.fragment
    return urlunsplit((parts.scheme, host, parts.path, query, fragment))


def _host(url: str) -> str:
    return (urlsplit(url or "").hostname or "").removeprefix("www.")


def field_name(target: dict | None) -> str:
    """What a person calls the element, for a step in words."""
    t = target or {}
    for key in ("name", "label", "placeholder", "name_attr", "id"):
        if text := " ".join(str(t.get(key) or "").split()):
            return sensitive.mask(text)[:80]
    return ""


def step_text(step: dict, values: dict | None = None) -> str:
    """One step in plain words. With ``values`` the inputs' values are filled in, else they show as ``{name}``."""
    def shown(template: Any) -> str:
        text = " ".join(str(template or "").split())
        text = fill(text, values) if values is not None else text
        return text if len(text) <= 80 else text[:79] + "…"

    kind, where = step.get("do"), shown(field_name(step.get("target")))
    if kind == "open":
        return f"Open {shown(step.get('url'))}"
    if kind == "click":
        return f'Click "{where}"' if where else f"Click a {(step.get('target') or {}).get('role') or 'button'} without a name"
    if kind == "type":
        return f'Type "{shown(step.get("text"))}"' + (f' in "{where}"' if where else "")
    if kind == "choose":
        return f'Choose "{shown(step.get("option"))}"' + (f' in "{where}"' if where else "")
    if kind == "check":
        return f'{"Tick" if step.get("checked") else "Untick"} "{where}"'
    if kind == "press":
        return f"Press {step.get('key')}" + (f' in "{where}"' if where else "")
    if kind == "back":
        return "Go back a page"
    if kind == "tab":
        return f"Go to tab {int(step.get('index') or 0) + 1}"
    if kind == "sign_in":
        return f"Be signed in to {step.get('site') or 'the site'} (you sign in yourself; nothing was recorded)"
    if kind == "user":
        return f"You fill in the {step.get('kind') or 'private field'} yourself (it was not recorded)"
    return "A step Sentient doesn't know"


_SLOT = re.compile(r"\{([a-z][a-z0-9_]*)\}")


def fill(template: Any, values: dict) -> str:
    """``template`` with every ``{input}`` replaced by its value; other braces stay as they are."""
    return _SLOT.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), str(template or ""))


@dataclass
class Recording:
    profile: str
    start_url: str = ""
    started: float = field(default_factory=time.monotonic)
    active: bool = True
    saving: bool = False  # a skill is being made of it
    steps: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    _tab: int = 0  # the tab a replay would be in at this point

    def warn(self, key: str) -> None:
        if WARNINGS[key] not in self.warnings:
            self.warnings.append(WARNINGS[key])

    def opened_tab(self, tab: int) -> None:
        """A click opened a tab. The replay follows it by itself, so only going back needs a ``tab`` step."""
        self._tab = tab

    def add(self, event: dict, *, tab: int = 0, url: str = "") -> bool:
        """Take one event from the page. False when it was left out."""
        if not self.active or not isinstance(event, dict):
            return False
        step = self._step(event, url)
        if step is None:
            return False
        if len(self.steps) >= MAX_STEPS:
            self.warn("full")
            self.active = False
            return False
        if tab != self._tab:
            if not step.get("new_tab"):
                self.steps.append({"do": "tab", "index": tab})
            self._tab = tab
        last = self.steps[-1] if self.steps else {}
        if step["do"] in {"type", "choose", "check", "user"} and last.get("do") == step["do"] and last.get("target") == step["target"]:
            self.steps[-1] = step  # changed their mind in the same field
        elif step["do"] == "open" and last.get("do") == "open" and last.get("url") == step["url"]:
            return False
        else:
            self.steps.append(step)
        return True

    def _step(self, event: dict, url: str) -> dict | None:
        kind = event.get("do")
        if kind in {"frame", "file"}:
            self.warn(kind)
            return None
        raw = event.get("target") if isinstance(event.get("target"), dict) else {}
        target = {k: raw[k] for k in TARGET_KEYS if raw.get(k) not in ("", None)}
        for key in ("name", "label", "placeholder"):
            if key in target:
                target[key] = sensitive.mask(str(target[key]))[:80]
        site = _host(url)
        if kind == "secret" or (kind in {"type", "choose"} and safety.sensitive_field(raw)):
            if event.get("sign_in"):
                return {"do": "sign_in", "site": site}
            return {"do": "user", "kind": safety.sensitive_field(raw) or "private field", "target": target}
        if kind == "open":
            address = clean_url(str(event.get("url") or ""))
            if not address.startswith(("http://", "https://")):
                return None
            return {"do": "open", "url": address, **({"new_tab": True} if event.get("new_tab") else {})}
        if kind == "back":
            return {"do": "back"}
        if kind == "press":
            if event.get("key") not in KEYS:
                return None
            return {"do": "press", "key": event["key"], **({"target": target} if target else {})}
        if not target.get("role"):
            return None
        if kind == "click":
            return {"do": "click", "target": target}
        if kind == "check":
            return {"do": "check", "target": target, "checked": bool(event.get("checked"))}
        if kind in {"type", "choose"}:
            text = str(event.get("text" if kind == "type" else "option") or "")[:MAX_TEXT]
            if safety.looks_like_card_number(text) or sensitive.find(text):
                found = sensitive.find(text)
                return {"do": "user", "kind": f"{found[0].kind} number" if found else "card number", "target": target}
            step = {"do": kind, "target": target, "text" if kind == "type" else "option": text}
            if str(raw.get("autocomplete") or "").lower() in {"username", "email"} or raw.get("type") == "email":
                step["who"] = True  # the first page of a sign-in asks for this alone
            return step
        return None

    # ------------------------------------------------------------------ the script
    def script(self) -> dict:
        """``{version, start_url, inputs: [{name, label, example}], steps}`` for ``replay.json``."""
        steps = self._without_sign_in()
        inputs: list[dict] = []
        out: list[dict] = []
        for step in steps:
            step = {k: v for k, v in step.items() if k != "who"}
            if target := step.get("target"):
                name = _slots(str(target.get("name") or ""), inputs)
                also = _other_slots(name, inputs)
                step["target"] = {**target, "name": name, **({"also": also} if also else {})}
            for key in ("text", "option"):
                if step.get(key):
                    step[key] = "{" + _input(inputs, step["target"], step[key]) + "}"
            out.append(step)
        start = next((s["url"] for s in out if s["do"] == "open"), self.start_url)
        return {"version": VERSION, "start_url": start, "inputs": inputs, "steps": out}

    def _without_sign_in(self) -> list[dict]:
        """The user signs in themselves, so a sign-in becomes one ``sign_in`` note, together with the page before it
        that asked only for the email or user name."""
        out: list[dict] = []
        for step in self.steps:
            if step["do"] != "sign_in":
                out.append(step)
                continue
            for back in range(1, min(4, len(out)) + 1):
                before = out[-back]
                if before["do"] not in {"type", "click", "press"}:
                    break
                if before.get("who"):
                    del out[-back:]
                    break
            if not any(s["do"] == "sign_in" and s.get("site") == step.get("site") for s in out):
                out.append(step)
        while out and out[-1]["do"] in {"sign_in", "tab"}:
            out.pop()
        return out


def _slots(name: str, inputs: list[dict]) -> str:
    """A recorded name with what the user typed earlier replaced by its input: the result "Trains to Pune" becomes
    "Trains to {to}". Whole words only, so "Par" never turns "Paris" into "{city}is"."""
    for item in sorted(inputs, key=lambda i: -len(i["example"])):
        example = " ".join(item["example"].split())
        if len(example) >= 3:
            name = re.sub(rf"(?<![\w{{]){re.escape(example)}(?![\w}}])", "{" + item["name"] + "}", name, flags=re.IGNORECASE)
    return name


def _other_slots(name: str, inputs: list[dict]) -> list[str]:
    """``name`` with another input in the same place, when both held the same words: "Trains to Pune" after Pune was
    typed in From and in To could follow either."""
    def example(item: dict) -> str:
        return " ".join(item["example"].split()).casefold()

    used = [i for i in inputs if "{" + i["name"] + "}" in name]
    return [name.replace("{" + i["name"] + "}", "{" + o["name"] + "}")
            for i in used for o in inputs if o is not i and example(o) == example(i)]


def _input(inputs: list[dict], target: dict, value: str) -> str:
    label = field_name(target) or "Text"
    base = re.sub(r"[^a-z0-9]+", "_", slugify(label).lower()).strip("_")[:30].strip("_") or "text"
    if not base[0].isalpha():
        base = f"input_{base}"
    names = {i["name"] for i in inputs}
    same = next((i for i in inputs if i["label"] == label and i["example"] == value), None)
    if same:
        return same["name"]
    name, n = base, 1
    while name in names:
        n += 1
        name = f"{base}_{n}"
    inputs.append({"name": name, "label": label, "example": value})
    return name


# ----------------------------------------------------------------------------- listening in the browser
class Recorder:
    """Feeds a ``Recording`` from the tabs of one browser context. ``changed`` is called after every new step."""

    def __init__(self, recording: Recording, changed: Any, spawn: Any):
        self.recording = recording
        self._changed = changed
        self._spawn = spawn
        self._pages: list[Any] = []
        self._sessions: list[Any] = []
        self._at: dict[Any, tuple[int, int]] = {}  # page -> (position in its history, its length)
        self._own_tabs: set[Any] = set()  # opened by the user, not by a click on a page
        self._last_step = 0.0

    async def watch(self, page: Any, *, opened_by_click: bool = False) -> None:
        if page in self._pages or page.is_closed():
            return
        self._pages.append(page)
        tab = len(self._pages) - 1
        if opened_by_click:
            self.recording.opened_tab(tab)
        elif tab:
            self._own_tabs.add(page)
        session = await page.context.new_cdp_session(page)
        self._sessions.append(session)
        session.on("Runtime.bindingCalled", lambda event: self._called(page, tab, event))
        await session.send("Runtime.enable")
        await session.send("Page.enable")
        await session.send("Runtime.addBinding", {"name": BINDING, "executionContextName": WORLD})
        await session.send("Page.addScriptToEvaluateOnNewDocument",
                           {"source": RECORDER_JS, "worldName": WORLD, "runImmediately": True})
        history = await session.send("Page.getNavigationHistory")
        self._at[page] = (history["currentIndex"], len(history["entries"]))
        page.on("framenavigated", lambda frame: frame is page.main_frame and self._spawn(self._navigated(page, tab, session)))

    def _called(self, page: Any, tab: int, event: dict) -> None:
        if event.get("name") != BINDING:
            return
        try:
            payload = json.loads(event.get("payload") or "")
        except ValueError:
            return
        self._last_step = time.monotonic()
        self._take(payload, tab, page.url)

    def _take(self, event: dict, tab: int, url: str) -> None:
        before = len(self.recording.warnings)
        if self.recording.add(event, tab=tab, url=url) or len(self.recording.warnings) != before:
            self._changed()

    async def flush(self) -> None:
        """Send what was typed a moment ago and not noted yet. The answer comes after the steps it sends."""
        for session in self._sessions:
            with contextlib.suppress(Exception):  # a closed tab
                frame = (await session.send("Page.getFrameTree"))["frameTree"]["frame"]["id"]
                world = await session.send("Page.createIsolatedWorld", {"frameId": frame, "worldName": WORLD})
                await session.send("Runtime.evaluate", {"expression": "globalThis.__sentientRecorder?.()",
                                                        "contextId": world["executionContextId"]})

    async def _navigated(self, page: Any, tab: int, session: Any) -> None:
        """An address the user typed (or a bookmark) is a step; one a click led to is not."""
        try:
            history = await session.send("Page.getNavigationHistory")
        except Exception:  # the tab closed meanwhile
            return
        index, entries = history["currentIndex"], history["entries"]
        was_index, was_length = self._at.get(page, (0, 0))
        self._at[page] = (index, len(entries))
        entry = entries[index] if 0 <= index < len(entries) else {}
        if index < was_index and len(entries) == was_length:
            if time.monotonic() - self._last_step > 1.0:  # else a button on the page went back
                self._take({"do": "back"}, tab, page.url)
        elif (index != was_index or len(entries) != was_length or was_length <= 1) and entry.get("transitionType") in _TYPED:
            url = entry.get("userTypedURL") or ""
            url = url if url.startswith(("http://", "https://")) else entry.get("url") or ""
            self._take({"do": "open", "url": url, "new_tab": self._is_new(page)}, tab, page.url)

    def _is_new(self, page: Any) -> bool:
        """The user opened this tab themselves and this is the first page in it."""
        first, self._own_tabs = page in self._own_tabs, self._own_tabs - {page}
        return first

    async def stop(self) -> None:
        self.recording.active = False
        for session in self._sessions:
            try:
                await session.detach()
            except Exception as exc:
                log.debug("browser: recorder was already gone: %s", exc)
        self._sessions.clear()
