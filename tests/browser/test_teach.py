"""Showing a task once and doing it again (#166): the steps, the replay and what is never written down."""

from __future__ import annotations

import asyncio
import json

import pytest

from sentient.browser import replay
from sentient.browser import tools as bt
from sentient.browser.record import MAX_STEPS, Recording, clean_url, step_text
from sentient.browser.service import BrowserError
from sentient.tools.base import Risk, describe_call, effective_risk
from tests.browser.conftest import make_ctx

TRAINS = """<!doctype html><meta charset="utf-8"><title>Trains</title><main><h1>Find a train</h1>
<iframe src="/help.html" width="200" height="60"></iframe>
<form action="/found.html"><label>From <input name="from"></label> <label>To <input name="to"></label>
 <label for="cls">Class</label><select id="cls" name="cls"><option>Sleeper</option><option>First class</option></select>
 <label><input type="checkbox" name="direct"> Direct only</label>
 <button>Search trains</button></form>
<div id="tip" style="cursor:pointer" onclick="document.title='Tip shown'">Show a tip</div>
<div id="note" contenteditable="true" aria-label="Note" style="min-height:20px">x</div></main>"""
FOUND = """<!doctype html><meta charset="utf-8"><title>Results</title><main><h1 id="h"></h1><ul id="list"></ul>
<script>const q = new URLSearchParams(location.search);
document.getElementById('h').textContent = q.get('from') + ' to ' + q.get('to') + ', ' + q.get('cls') + ', direct: ' + q.get('direct');
setTimeout(() => { document.getElementById('list').innerHTML = '<li><a href="/seat.html?to=' + q.get('to') + '">Trains to ' + q.get('to') + '</a></li>'; }, 700);
</script></main>"""
SEAT = """<!doctype html><meta charset="utf-8"><title>Seat</title><main><h1>Choose a seat</h1>
<button onclick="this.textContent='Window chosen'">Window</button>
<button onclick="document.getElementById('o').textContent='ordered'">Place order</button>
<button onclick="document.getElementById('o').textContent+=' rated'">Rate us</button><p id="o">nothing ordered</p></main>"""
LIST = """<!doctype html><meta charset="utf-8"><title>List</title><main><h1>Lamps</h1>
<div class="card">Red lamp <button>Add</button></div><div class="card">Blue lamp <button>Add</button></div>
<label for="speed">Speed</label><select id="speed"><option value="express">Standard</option><option value="standard">Economy</option></select>
<div id="box" contenteditable="true" data-placeholder="Note" style="min-height:20px"></div>
<div id="bare" contenteditable="true" style="min-height:20px"></div>
<button id="del" onclick="document.title='gone'">Delete</button></main>"""
LOGIN = """<!doctype html><meta charset="utf-8"><title>Sign in</title><main>
<form action="/trains.html"><label>Email <input type="email" name="email"></label>
<label>Password <input type="password" id="pw" name="password"></label>
<button type="button" onclick="document.getElementById('pw').type='text'">Show</button><button>Sign in</button></form>
<label>Card number <input name="cardnumber"></label> <label>Remark <input name="remark"></label></main>"""


@pytest.fixture(scope="session")
def shop(site, tmp_path_factory):
    # the site fixture serves a folder: put this file's pages next to the others
    root = next(p for p in tmp_path_factory.getbasetemp().glob("site*") if (p / "index.html").exists())
    for name, html in {"trains.html": TRAINS, "found.html": FOUND, "seat.html": SEAT, "login.html": LOGIN, "list.html": LIST, "twins.html": TWINS}.items():
        (root / name).write_text(html, encoding="utf-8")
    return site


async def settled(browser, count: int) -> None:
    for _ in range(60):
        if len(browser._recording.steps) >= count:
            return
        await asyncio.sleep(0.05)


class Skills:
    """Stands in for the skill library: one active skill with a ``replay.json``."""

    def __init__(self, folder, script):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "replay.json").write_text(json.dumps(script), encoding="utf-8")
        self.dir, self.name, self.browser_profile = folder, folder.name, None

    def get(self, name):
        return self if name == self.name else None


def replay_ctx(browser, tmp_path, script, **config):
    ctx = make_ctx(browser.app, [])
    ctx.extra["skills"] = Skills(tmp_path / "find-trains", script)
    return ctx


async def show_trains(browser, shop) -> dict:
    """What a user does, with real mouse and keyboard input."""
    await browser.start_recording(f"{shop}/trains.html", visible=False)
    page = browser._active
    await page.click("input[name=from]")
    await page.keyboard.type("Bangalore")
    await page.click("input[name=to]")
    await page.keyboard.type("Pun")
    await page.keyboard.type("e")
    await page.focus("#cls")
    await page.keyboard.press("ArrowDown")
    await page.check("input[name=direct]")
    await page.click("text=Search trains")
    await page.click("text=Trains to Pune")
    await page.click("text=Window")
    await settled(browser, 8)
    return (await browser.finish_recording()).script()


# ----------------------------------------------------------------------------- shown once, done again
async def test_a_shown_task_runs_again_on_new_inputs(browser, shop, tmp_path):
    script = await show_trains(browser, shop)
    assert [step_text(s) for s in script["steps"]] == [
        f"Open {shop}/trains.html", 'Type "{from}" in "From"', 'Type "{to}" in "To"',
        'Choose "{class}" in "Class"', 'Tick "Direct only"', 'Click "Search trains"', 'Click "Trains to {to}"', 'Click "Window"',
    ]
    assert {i["name"]: i["example"] for i in script["inputs"]} == {"from": "Bangalore", "to": "Pune", "class": "First class"}
    await browser.discard_recording()

    ctx = replay_ctx(browser, tmp_path, script)
    asked = {"skill": "find-trains", "inputs": {"from": "Mysore", "to": "Goa"}}
    card = await describe_call(bt.browser_replay, asked, ctx, Risk.write)
    assert card["risk_label"] == "Repeats a task you showed" and card["target"].startswith("find-trains (From: Mysore, To: Goa, Class: ")
    res = await bt.browser_replay.call(ctx, asked)
    assert res["done"] and res["url"].endswith("/seat.html?to=Goa") and "Window chosen" in res["page"]
    assert res["recorded_values_used"] == {"class": "First class"}


async def test_a_replay_stops_before_buying_and_goes_on_after(browser, shop, tmp_path):
    script = {"version": 1, "inputs": [], "steps": [
        {"do": "open", "url": f"{shop}/seat.html"}, {"do": "click", "target": {"role": "button", "name": "Place order"}},
        {"do": "click", "target": {"role": "button", "name": "Rate us"}}]}
    ctx = replay_ctx(browser, tmp_path, script)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains"})
    assert "done" not in res and "error" not in res and res["step"] == 2
    assert "nothing ordered" in res["page"] and "Only the user can allow that" in res["paused"] and "already_clicked" not in res
    open_page, order, rate = script["steps"]
    other = replay_ctx(browser, tmp_path / "rated", {**script, "steps": [open_page, rate, order]})
    assert (await bt.browser_replay.call(other, {"skill": "find-trains"}))["already_clicked"] is True
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains"})
    ref = res["paused"].split('ref "')[1].split('"')[0]
    assert f'[{ref}] button "Place order"' in res["page"]  # the ref it names is the one on the page now
    assert browser.risk_for("click", {"ref": ref}).name == "send"  # so the ordinary tool asks
    assert '{"skill": "find-trains", "from_step": 3}' in res["then"]
    lost = await bt.browser_replay.call(ctx, {})  # haiku leaves the arguments out when it goes on
    assert lost["error"].endswith(res["then"]) and await effective_risk(bt.browser_replay, {}, ctx) == Risk.read
    assert await effective_risk(bt.browser_replay, {"skill": "find-trains"}, ctx) == Risk.write
    fill = bt.browser_replay.fill_fn
    await bt.browser_press.call(ctx, {"key": "Tab"})
    await bt.browser_snapshot.call(ctx, {})
    refs = {e["name"]: e["ref"] for e in browser.snapshot_elements()}
    await bt.browser_click.call(ctx, {"ref": refs["Rate us"]})
    assert fill({}, ctx) is None  # neither of these was the order
    await bt.browser_click.call(ctx, {"ref": refs["Place order"]})
    assert fill({"skill": "other"}, ctx) is None and fill({}, ctx) == {"skill": "find-trains", "from_step": 3}
    assert fill({}, ctx) is None  # a second empty call in the same answer would do the later steps twice
    browser.replay_left["done"] = True
    lost = await bt.browser_replay.call(ctx, {})  # nothing runs that the user wasn't asked about
    assert "Nothing was done" in lost["error"]
    ctx.session_id, mine = "another chat", ctx.session_id
    assert fill({}, ctx) is None and "Name the skill" in (await bt.browser_replay.call(ctx, {}))["error"]
    ctx.session_id = mine
    ctx.extra.update(task_id="t1", run_id="r1")
    assert fill({}, ctx) is None and "Name the skill" in (await bt.browser_replay.call(ctx, {}))["error"]  # a task's run
    for key in ("task_id", "run_id"):
        ctx.extra.pop(key)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains", "from_step": 3})
    assert res["done"] and "ordered rated" in res["page"]


TWINS = """<!doctype html><meta charset="utf-8"><title>Twins</title><main><h1>Lamps</h1><p id="o">all there</p>
<button id="red" onclick="o.textContent+=' red-gone'">Delete</button>
<button id="blue" onclick="o.textContent+=' blue-gone'">Delete</button>
<form onsubmit="event.preventDefault(); if (confirm('Sure?')) o.textContent+=' paid'">
<label>Note <input id="note"></label><button>Pay now</button></form>
<form onsubmit="event.preventDefault(); o.textContent+=' bought'"><label>Code <input id="code"></label><button>Buy now</button></form>
<button onclick="o.textContent+=' rated'">Rate us</button></main>"""


async def by_id(browser, ctx, wanted: str) -> str:
    await bt.browser_snapshot.call(ctx, {})
    return next(e["ref"] for e in browser.snapshot_elements() if e.get("id") == wanted)


async def test_only_the_same_element_counts_as_the_step_it_stopped_at(browser, shop, tmp_path):
    script = {"version": 1, "inputs": [], "steps": [
        {"do": "open", "url": f"{shop}/twins.html"}, {"do": "click", "target": {"role": "button", "name": "Delete", "id": "blue"}},
        {"do": "press", "key": "Enter", "target": {"role": "textbox", "name": "Note", "id": "note"}},
        {"do": "click", "target": {"role": "button", "name": "Rate us"}}]}
    ctx, fill = replay_ctx(browser, tmp_path, script), bt.browser_replay.fill_fn
    assert (await bt.browser_replay.call(ctx, {"skill": "find-trains"}))["step"] == 2
    await bt.browser_click.call(ctx, {"ref": await by_id(browser, ctx, "red")})
    assert fill({}, ctx) is None  # the other Delete button
    await bt.browser_click.call(ctx, {"ref": await by_id(browser, ctx, "blue")})
    assert fill({}, ctx) == {"skill": "find-trains", "from_step": 3}
    assert fill({"inputs": {"to": "Delhi"}}, ctx) is None and fill({"from_step": 4}, ctx) is None  # never replaced

    assert (await bt.browser_replay.call(ctx, {"skill": "find-trains", "from_step": 3}))["step"] == 3
    await browser._active.focus("#code")
    assert (await bt.browser_press.call(ctx, {"key": "Enter"}))["ok"] and fill({}, ctx) is None  # another field's Enter
    await browser._active.focus("#note")
    assert (await bt.browser_press.call(ctx, {"key": "Enter"}))["ok"]
    assert "paid" in (await browser._active.inner_text("#o"))  # the page's own "Sure?" was allowed with it
    assert fill({}, ctx) == {"skill": "find-trains", "from_step": 4}


async def test_a_replay_that_fails_halfway_does_not_go_on_from_the_old_stop(browser, shop, tmp_path, monkeypatch):
    from playwright.async_api import Error as PlaywrightError

    script = {"version": 1, "inputs": [], "steps": [
        {"do": "open", "url": f"{shop}/seat.html"}, {"do": "click", "target": {"role": "button", "name": "Place order"}},
        {"do": "click", "target": {"role": "button", "name": "Rate us"}}, {"do": "back"}]}
    ctx = replay_ctx(browser, tmp_path, script)
    await bt.browser_replay.call(ctx, {"skill": "find-trains"})
    await bt.browser_snapshot.call(ctx, {})
    await bt.browser_click.call(ctx, {"ref": next(e["ref"] for e in browser.snapshot_elements() if e["name"] == "Place order")})
    call = bt.browser_replay.fill_fn({}, ctx)

    async def breaks(ctx):
        raise PlaywrightError("Timeout 30000ms exceeded")

    monkeypatch.setattr(browser, "back", breaks)
    assert "error" in await bt.browser_replay.call(ctx, call)
    assert "rated" in await browser._active.inner_text("#o")
    assert bt.browser_replay.fill_fn({}, ctx) is None  # or step 3 would be done twice


async def test_a_replay_hands_over_when_the_page_changed(browser, shop, tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "FIND_TIMEOUT_S", 0.4)
    script = {"version": 1, "inputs": [{"name": "to", "label": "To", "example": "Pune"}], "steps": [
        {"do": "open", "url": f"{shop}/seat.html"},
        {"do": "click", "target": {"role": "button", "name": "Aisle", "nth": 0, "of": 1}},
        {"do": "click", "target": {"role": "button", "name": "Window", "nth": 0, "of": 1}}]}
    ctx = replay_ctx(browser, tmp_path, script)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains", "inputs": {"to": "Goa"}})
    assert "step 2 of 3" in res["error"] and 'button "Window"' in res["page"]
    assert '"from_step": 3, "inputs": {"to": "Goa"}}' in res["then"]


async def test_a_replay_waits_for_the_user_where_a_password_is_asked(browser, shop, tmp_path):
    script = {"version": 1, "inputs": [], "steps": [
        {"do": "open", "url": f"{shop}/login.html"}, {"do": "sign_in", "site": "trains.example"},
        {"do": "user", "kind": "card", "target": {"role": "textbox", "name": "Card number"}}]}
    ctx = replay_ctx(browser, tmp_path, script)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains"})
    assert "sign in" in res["needs_user"] and '"from_step": 2' in res["then"]
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains", "from_step": 3})
    assert "card details" in res["needs_user"]


async def test_words_that_can_be_clicked_and_a_new_tab(browser, shop, tmp_path):
    await browser.start_recording(f"{shop}/trains.html", visible=False)
    page = browser._active
    await page.click("#tip")
    await page.click("#note")
    await page.keyboard.press("End")
    await page.keyboard.type(" and y")
    await asyncio.sleep(0.6)
    await page.goto(f"{shop}/index.html")  # typed into the address bar
    async with page.context.expect_page() as opened:
        await page.click("text=Open help in new tab")
    help_page = await opened.value
    await help_page.wait_for_load_state()
    await page.bring_to_front()
    await page.fill("input[name=q]", "")
    await page.click("input[name=q]")
    await page.keyboard.type("pens")
    await page.keyboard.press("Enter")
    await settled(browser, 8)
    script = (await browser.finish_recording()).script()
    assert [step_text(s) for s in script["steps"]] == [
        f"Open {shop}/trains.html", 'Click "Show a tip"', 'Type "{note}" in "Note"', f"Open {shop}/index.html",
        'Click "Open help in new tab"', "Go to tab 1", 'Type "{search}" in "Search"', 'Press Enter in "Search"',
    ]
    await browser.discard_recording()
    ctx = replay_ctx(browser, tmp_path, script)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains", "inputs": {"search": "ink"}})
    assert res.get("done"), res
    assert res["url"].endswith("/search.html?q=ink")


async def test_the_last_letters_and_editable_boxes_are_noted(browser, shop, tmp_path):
    await browser.start_recording(f"{shop}/list.html", visible=False)
    page = browser._active
    await page.click("#bare")
    await page.keyboard.type("milk")
    await page.keyboard.press("Enter")
    await page.click("#box")
    await page.keyboard.type("eggs and bread")
    rec = await browser.finish_recording()  # right after the last letter
    script = rec.script()
    assert [s.get("text") for s in script["steps"]][-1] == "{note}" and script["inputs"][-1]["example"] == "eggs and bread"
    assert script["steps"][-1]["target"]["name"] == "Note"
    await browser.discard_recording()
    ctx = replay_ctx(browser, tmp_path, script)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains", "inputs": {"note": "jam"}})
    assert res.get("done"), res
    assert 'textbox "Note" value="jam"' in res["page"]


async def test_a_replay_leaves_twins_and_missing_options_to_the_model(browser, shop, tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "FIND_TIMEOUT_S", 0.4)
    add = {"role": "button", "name": "Add", "tag": "button", "nth": 1, "of": 2}
    script = {"version": 1, "inputs": [], "steps": [
        {"do": "open", "url": f"{shop}/list.html"}, {"do": "click", "target": add},
        {"do": "choose", "target": {"role": "combobox", "name": "Speed"}, "option": "Overnight"}]}
    ctx = replay_ctx(browser, tmp_path, script)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains"})
    assert "number 2 of 2 when the user showed it" in res["error"] and res["step"] == 2
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains", "from_step": 3})
    assert "No option 'Overnight'" in res["error"] and res["step"] == 3 and "Lamps" in res["page"] and res["then"]


async def test_an_option_is_first_taken_as_it_was_said(browser, shop):
    ctx = make_ctx(browser.app, [])
    await bt.browser_open.call(ctx, {"url": f"{shop}/list.html"})
    await bt.browser_snapshot.call(ctx, {})
    ref = next(e["ref"] for e in browser.snapshot_elements() if e.get("name") == "Speed")
    for said, value in {"standard": "standard", "Standard": "express", "ECONOMY": "standard"}.items():
        await bt.browser_select.call(ctx, {"ref": ref, "option": said})
        assert await browser._active.eval_on_selector("#speed", "el => el.value") == value
    assert (await bt.browser_select.call(ctx, {"ref": ref, "option": "Economy speed"})).get("ok")  # the list's own name
    assert await browser._active.eval_on_selector("#speed", "el => el.value") == "standard"
    await browser._active.evaluate("() => { document.querySelector('#speed').add(new Option('Economy', 'other')) }")
    await bt.browser_snapshot.call(ctx, {})
    ref = next(e["ref"] for e in browser.snapshot_elements() if e.get("name") == "Speed")
    assert "No option 'economy'" in (await bt.browser_select.call(ctx, {"ref": ref, "option": "economy"}))["error"]  # which?
    assert "Options: Standard, Economy" in (await bt.browser_select.call(ctx, {"ref": ref, "option": "Economy plus"}))["error"]


async def test_a_key_on_a_button_counts_as_a_click(browser, shop):
    browser.app.config.tools.approvals.mode = "ask"
    ctx = make_ctx(browser.app, [])
    await bt.browser_open.call(ctx, {"url": f"{shop}/list.html"})
    await browser._active.focus("#del")
    for key in ("Enter", "Space"):
        assert "looks like it would" in (await browser.press(ctx, key))["error"]
    assert await browser._active.title() == "List"
    assert not (await browser.press(ctx, "Tab")).get("error")


async def test_a_new_recording_is_not_thrown_away_with_the_saved_one(browser, shop):
    await browser.start_recording(f"{shop}/seat.html", visible=False)
    with pytest.raises(BrowserError):
        await browser.close_tool(make_ctx(browser.app, []))
    first = await browser.finish_recording()
    assert (await browser.status())["recording"]["saving"]
    with pytest.raises(BrowserError, match="already saving"):
        await browser.finish_recording()
    await browser.start_recording(f"{shop}/trains.html", visible=False)
    await browser.discard_recording(first)
    assert browser.recording_active and browser._recording is not first
    await browser.discard_recording()

    async def start(page):
        return await browser.start_recording(f"{shop}/{page}.html", visible=False)

    both = await asyncio.gather(start("seat"), start("trains"), return_exceptions=True)  # two windows ask at once
    assert [type(r) for r in both] == [dict, BrowserError] and browser.recording_active
    old, end = await browser.finish_recording(), browser._end_recording

    async def slowly(why=""):
        await end(why)
        browser._end_recording = end
        await start("trains")

    browser._end_recording = slowly
    await browser.discard_recording(old)  # the next one started while this one was ending
    assert browser.recording_active and browser._recording is not old
    again = await browser.finish_recording()
    await browser.recording_not_saved(again)
    assert await browser.finish_recording() is again


# ----------------------------------------------------------------------------- what is never written down
async def test_secrets_never_reach_the_recording(browser, shop):
    seen: list[str] = []
    await browser.start_recording(f"{shop}/login.html?token=abc123&lang=en", visible=False)
    take = browser._recorder._called
    browser._recorder._called = lambda page, tab, event: (seen.append(event["payload"]), take(page, tab, event))
    page = browser._active
    await page.click("input[name=email]")
    await page.keyboard.type("maya@example.com")
    await page.click("#pw")
    await page.keyboard.type("hunter2")
    await page.click("text=Show")  # now a plain text field
    await page.click("#pw")
    await page.keyboard.type("-more")
    await page.click("input[name=cardnumber]")
    await page.keyboard.type("4111 1111")
    await page.click("input[name=remark]")
    await page.keyboard.type("4111 1111 1111 1111")
    await page.click("text=Sign in")
    await page.wait_for_url("**/trains.html**")
    await settled(browser, 7)
    rec = await browser.finish_recording()
    assert seen and not [p for p in seen if "hunter2" in p or "-more" in p or "maya@" in p or '"4111 1111"' in p]
    kept = json.dumps([rec.steps, rec.script(), (await browser.status())["recording"]])
    assert not [s for s in ("hunter2", "-more", "maya@", "4111", "abc123") if s in kept]
    assert "lang=en" in kept
    kinds = [s["do"] for s in rec.script()["steps"]]
    assert kinds.count("sign_in") <= 1 and "type" not in kinds and kinds.count("user") == 2


async def test_the_site_can_neither_see_nor_fool_the_recorder(browser, shop):
    await browser.start_recording(f"{shop}/seat.html", visible=False)
    page = browser._active
    names = await page.evaluate("Object.getOwnPropertyNames(window).filter(n => /sentient/i.test(n))")
    assert names == []
    await page.evaluate("document.querySelector('button').click()")  # a script, not the user
    await asyncio.sleep(0.3)
    assert [s["do"] for s in browser._recording.steps] == ["open"]


async def test_the_assistant_keeps_out_while_the_user_shows_a_task(browser, shop):
    await browser.start_recording(f"{shop}/seat.html", visible=False)
    res = await bt.browser_snapshot.call(make_ctx(browser.app), {})
    assert "showing Sentient a task" in res["error"]
    with pytest.raises(BrowserError):
        await browser.open_for_user()
    with pytest.raises(BrowserError):
        await browser.start_recording(f"{shop}/seat.html", visible=False)
    status = await browser.status()
    assert status["recording"]["active"] and status["recording"]["steps"] == [f"Open {shop}/seat.html"]
    await browser._active.context.close()  # the user closes the window: the steps wait to be saved
    for _ in range(60):
        if not browser.recording_active:
            break
        await asyncio.sleep(0.05)
    assert len((await browser.finish_recording()).steps) == 1
    assert (await browser.discard_recording())["recording"] is None
    with pytest.raises(BrowserError):
        await browser.finish_recording()


# ----------------------------------------------------------------------------- without a browser
def field(name: str, **more) -> dict:
    return {"role": "textbox", "name": name, "tag": "input", "type": "text", "nth": 0, "of": 1, **more}


def test_a_two_page_sign_in_is_left_out():
    rec = Recording("default", "https://mail.example/")
    url = "https://mail.example/login"
    rec.add({"do": "open", "url": "https://mail.example/"}, url=url)
    rec.add({"do": "type", "target": field("Email", type="email"), "text": "maya@example.com"}, url=url)
    rec.add({"do": "click", "target": {"role": "button", "name": "Next"}}, url=url)
    rec.add({"do": "secret", "target": field("Password", type="password"), "sign_in": True}, url=url)
    rec.add({"do": "secret", "target": {"role": "button", "name": "Sign in"}, "sign_in": True}, url=url)
    rec.add({"do": "click", "target": {"role": "link", "name": "Unread"}}, url=url)
    assert [s["do"] for s in rec.script()["steps"]] == ["open", "sign_in", "click"]
    assert rec.script()["inputs"] == []


def test_names_follow_the_inputs_by_whole_words():
    rec = Recording("default")
    rec.add({"do": "type", "target": field("City"), "text": "Par"})
    rec.add({"do": "click", "target": {"role": "option", "name": "Paris, France"}})
    rec.add({"do": "type", "target": field("City"), "text": "Pune"})
    rec.add({"do": "click", "target": {"role": "link", "name": "Hotels in PUNE"}})
    script = rec.script()
    assert [s["target"]["name"] for s in script["steps"]] == ["City", "Paris, France", "City", "Hotels in {city_2}"]
    assert [i["name"] for i in script["inputs"]] == ["city", "city_2"]


def test_changing_your_mind_keeps_the_last_value_and_long_recordings_stop():
    rec = Recording("default")
    rec.add({"do": "type", "target": field("City"), "text": "Pune"})
    rec.add({"do": "type", "target": field("City"), "text": "Goa"})
    assert [s["text"] for s in rec.steps] == ["Goa"]
    for n in range(MAX_STEPS + 5):
        rec.add({"do": "click", "target": {"role": "button", "name": f"B{n}"}})
    assert len(rec.steps) == MAX_STEPS and not rec.active and "stopped" in rec.warnings[0]


def test_clean_url():
    assert clean_url("https://me:pw@shop.example/a?q=1&token=x#access_token=y") == "https://shop.example/a?q=1"
    assert clean_url("https://shop.example/a?q=a%20b#part") == "https://shop.example/a?q=a%20b#part"
    for secret in ("auth_token=x", "api_key=x", "/reset?password=x", "a=1&authToken=x", "api%5Fkey=x"):
        assert clean_url(f"https://shop.example/a#{secret}") == "https://shop.example/a"
    assert clean_url("https://shop.example/a?refreshToken=x&q=1#/list?page=2") == "https://shop.example/a?q=1#/list?page=2"


async def test_a_name_that_could_follow_two_inputs_is_not_guessed():
    rec = Recording("default")
    for name in ("From", "To"):
        rec.add({"do": "type", "target": field(name), "text": "Pune"})
    rec.add({"do": "click", "target": {"role": "link", "name": "Trains to Pune"}})
    script = rec.script()
    target = script["steps"][-1]["target"]
    assert {target["name"], *target["also"]} == {"Trains to {from}", "Trains to {to}"}
    stopped = []

    async def gone(number, why):
        stopped.append(why)

    run = replay.Replay(None, None, "x", script, {"from": "Mysore", "to": "Goa"})
    run._gone = gone
    await run._target(script["steps"][-1], 3)
    assert len(stopped) == 1 and "Mysore" in stopped[0] and "Goa" in stopped[0]
    run.values = {"from": "Mysore", "to": ""}  # an empty value differs too
    await run._target(script["steps"][-1], 3)
    assert len(stopped) == 2
    run.values = {"from": "Goa", "to": "Goa"}
    assert (await run._target(script["steps"][-1], 3))["name"] == "Trains to Goa" and len(stopped) == 2


def test_find_tells_twins_apart_or_gives_up():
    twins = [{"role": "button", "name": "Add", "id": i} for i in ("a", "b")]
    assert replay.find(twins, {"role": "button", "name": "add", "id": "b"})["id"] == "b"
    assert replay.find(twins, {"role": "button", "name": "Add", "nth": 1, "of": 2}) is None  # they may have changed places
    links = [{"role": "link", "name": "Help", "href": "/help"}, {"role": "link", "name": "Help", "href": "/help"}]
    assert replay.find(links, {"role": "link", "name": "Help"}) and not replay.find(
        [*links, {"role": "link", "name": "Help", "href": "/other"}], {"role": "link", "name": "Help"})
    typed_in = [{"role": "textbox", "name": "", "id": "a"}, {"role": "textbox", "name": "Note", "id": "b"}]
    assert replay.find(typed_in, {"role": "textbox", "name": "Old", "tag": "div", "id": "b"})["name"] == "Note"
    renamed = [{"role": "textbox", "name": "Where to?", "name_attr": "to"}]
    assert replay.find(renamed, field("To", name_attr="to"))["name"] == "Where to?"
    assert replay.find([{"role": "button", "name": "Delete", "id": "go"}], {"role": "button", "name": "Save", "id": "go", "tag": "button"}) is None


def test_inputs_are_checked():
    script = {"inputs": [{"name": "to", "example": "Pune"}]}
    assert replay.values_for(script, {}) == ({"to": "Pune"}, ["to"])
    for bad in ({"too": "Goa"}, {"to": "<To>"}, {"to": "..."}):
        with pytest.raises(replay.ReplayError):
            replay.values_for(script, bad)
    with pytest.raises(replay.ReplayError, match="with only the skill name"):  # qwen3:8b made up three
        replay.values_for({"inputs": []}, {"train": "Howrah Mail"})


@pytest.mark.parametrize("script", [
    [], {"version": 2, "steps": [{"do": "back"}]}, {"version": 1, "steps": []}, {"version": 1, "steps": [{"do": "run"}]},
    {"version": 1, "steps": [{"do": "click"}]}, {"version": 1, "steps": [{"do": "press", "key": "Control+w"}]},
    {"version": 1, "steps": [{"do": "click", "target": {"role": "link", "name": "x", "also": [1]}}]},
    {"version": 1, "inputs": [{"name": "A b"}], "steps": [{"do": "back"}]},
])
def test_a_file_that_was_tampered_with_is_refused(tmp_path, script):
    (tmp_path / "replay.json").write_text(json.dumps(script), encoding="utf-8")
    with pytest.raises(replay.ReplayError):
        replay.load(tmp_path)
    with pytest.raises(replay.ReplayError):
        replay.load(tmp_path / "nothing")
