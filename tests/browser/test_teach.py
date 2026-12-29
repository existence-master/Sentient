"""Showing a task once and doing it again (#166): the steps, the replay and what is never written down."""

from __future__ import annotations

import asyncio
import json

import pytest

from sentient.browser import replay
from sentient.browser import tools as bt
from sentient.browser.record import MAX_STEPS, Recording, clean_url, step_text
from sentient.browser.service import BrowserError
from sentient.tools.base import Risk, describe_call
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
LOGIN = """<!doctype html><meta charset="utf-8"><title>Sign in</title><main>
<form action="/trains.html"><label>Email <input type="email" name="email"></label>
<label>Password <input type="password" id="pw" name="password"></label>
<button type="button" onclick="document.getElementById('pw').type='text'">Show</button><button>Sign in</button></form>
<label>Card number <input name="cardnumber"></label> <label>Remark <input name="remark"></label></main>"""


@pytest.fixture(scope="session")
def shop(site, tmp_path_factory):
    # the site fixture serves a folder: put this file's pages next to the others
    root = next(p for p in tmp_path_factory.getbasetemp().glob("site*") if (p / "index.html").exists())
    for name, html in {"trains.html": TRAINS, "found.html": FOUND, "seat.html": SEAT, "login.html": LOGIN}.items():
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
    assert "nothing ordered" in res["page"] and "Only the user can allow that" in res["paused"]
    ref = res["paused"].split('ref "')[1].split('"')[0]
    assert f'[{ref}] button "Place order"' in res["page"]  # the ref it names is the one on the page now
    assert browser.risk_for("click", {"ref": ref}).name == "send"  # so the ordinary tool asks
    await bt.browser_click.call(ctx, {"ref": ref})
    assert 'from_step 3' in res["then"]
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains", "from_step": 3})
    assert res["done"] and "ordered rated" in res["page"]


async def test_a_replay_hands_over_when_the_page_changed(browser, shop, tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "FIND_TIMEOUT_S", 0.4)
    script = {"version": 1, "inputs": [{"name": "to", "label": "To", "example": "Pune"}], "steps": [
        {"do": "open", "url": f"{shop}/seat.html"},
        {"do": "click", "target": {"role": "button", "name": "Aisle", "nth": 0, "of": 1}},
        {"do": "click", "target": {"role": "button", "name": "Window", "nth": 0, "of": 1}}]}
    ctx = replay_ctx(browser, tmp_path, script)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains", "inputs": {"to": "Goa"}})
    assert "step 2 of 3" in res["error"] and 'button "Window"' in res["page"]
    assert 'from_step 3, inputs {"to": "Goa"}' in res["then"]


async def test_a_replay_waits_for_the_user_where_a_password_is_asked(browser, shop, tmp_path):
    script = {"version": 1, "inputs": [], "steps": [
        {"do": "open", "url": f"{shop}/login.html"}, {"do": "sign_in", "site": "trains.example"},
        {"do": "user", "kind": "card", "target": {"role": "textbox", "name": "Card number"}}]}
    ctx = replay_ctx(browser, tmp_path, script)
    res = await bt.browser_replay.call(ctx, {"skill": "find-trains"})
    assert "sign in" in res["needs_user"] and "from_step 2" in res["then"]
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


def test_find_tells_twins_apart_or_gives_up():
    twins = [{"role": "button", "name": "Add", "id": i} for i in ("a", "b")]
    assert replay.find(twins, {"role": "button", "name": "add", "id": "b"})["id"] == "b"
    assert replay.find(twins, {"role": "button", "name": "Add", "nth": 1, "of": 2})["id"] == "b"
    assert replay.find([*twins, {"role": "button", "name": "Add", "id": "c"}], {"role": "button", "name": "Add", "nth": 1, "of": 2}) is None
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
    {"version": 1, "inputs": [{"name": "A b"}], "steps": [{"do": "back"}]},
])
def test_a_file_that_was_tampered_with_is_refused(tmp_path, script):
    (tmp_path / "replay.json").write_text(json.dumps(script), encoding="utf-8")
    with pytest.raises(replay.ReplayError):
        replay.load(tmp_path)
    with pytest.raises(replay.ReplayError):
        replay.load(tmp_path / "nothing")
