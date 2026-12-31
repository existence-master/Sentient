"""The browser goes to the user for a step only they can do, and back (#111, #191). Real hidden browser, local site."""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import threading
import types

import pytest

from sentient.browser import replay, signins
from sentient.browser import service as browser_service
from sentient.browser import tools as bt
from sentient.tasks import stuck
from tests.browser.conftest import make_ctx

LOGIN = """<!doctype html><title>Sign in</title><h1>Sign in to the club</h1>
<form method="post" action="/login"><label>Password <input type="password" name="p"></label><button>Sign in</button></form>"""


class Club(http.server.BaseHTTPRequestHandler):
    """A members page behind a sign-in that is kept in a cookie without an end date, like many sites do."""

    def log_message(self, *args):
        return

    def _page(self, body: str, status: int = 200, **headers: str) -> None:
        self.send_response(status)
        for k, v in {"Content-Type": "text/html; charset=utf-8", **headers}.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        if self.path == "/box":
            return self._page('<!doctype html><title>Box</title><p>Pay here</p><div contenteditable="true" aria-label="Card number"></div>'
                              '<div contenteditable="true" aria-label="Note"></div>')
        if self.path == "/pay":
            return self._page('<!doctype html><title>Pay</title><label>Card number <input name="cc" autocomplete="cc-number"></label>')
        if "member=yes" in (self.headers.get("Cookie") or ""):
            return self._page("<!doctype html><title>Members</title><h1>The next club night is on Friday</h1>")
        if self.path == "/login":
            return self._page(LOGIN)
        return self._page("", 302, Location="/login")

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._page("", 302, Location="/members", Set_Cookie="member=yes; HttpOnly; Path=/")


@pytest.fixture
def club():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Club)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


class Meta:
    def __init__(self):
        self.data: dict[str, str] = {}

    async def get_meta(self, key):
        return self.data.get(key)

    async def set_meta(self, key, value):
        self.data[key] = value


@pytest.fixture
def desk(browser, monkeypatch):
    """The browser with a store; the window for the user stays hidden so none pops up during tests."""
    launch = browser._launch_persistent
    monkeypatch.setattr(browser, "_launch_persistent", lambda prof, headless: launch(prof, True))
    monkeypatch.setattr(browser_service, "TURN_TICK_S", 0.05)
    browser.app.store = Meta()
    return browser


def chat(desk, **kw):
    ctx = make_ctx(desk.app)
    ctx.channel = "desktop"
    for k, v in kw.items():
        setattr(ctx, k, v)
    return ctx


async def until(check, seconds: float = 15.0) -> None:
    for _ in range(int(seconds / 0.05)):
        if check():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("waited in vain")


async def sign_in(desk) -> None:
    """What the user does in the window."""
    await until(lambda: desk._hold is not None and desk._hold["site"])
    await desk._active.fill("input[type=password]", "correct horse")
    await desk._active.click("button")
    await desk._active.wait_for_url("**/members")


async def test_the_user_signs_in_and_sentient_goes_on_from_there(desk, club):
    ctx = chat(desk)
    ctx.progress = (shown := []).append  # what the chat's card shows
    login = await bt.browser_open.call(ctx, {"url": f"{club}/members"})
    assert login["title"] == "Sign in" and 'browser_ask_user now with step "sign in to 127.0.0.1"' in login["sign_in"]
    asking = asyncio.create_task(bt.browser_ask_user.call(ctx, {"step": "sign in to the club"}))
    await sign_in(desk)
    status = await desk.status()
    assert status["hold"] | {"since": ""} == {"why": "sign in to the club", "site": "127.0.0.1", "asked": True, "since": ""}
    assert status["headless"] is False and not asking.done()
    # another step waits as well while the user has the browser
    reading = asyncio.create_task(bt.browser_extract.call(chat(desk), {}))
    await asyncio.sleep(0.3)
    assert not reading.done()
    await desk.hand_back()
    page = await asyncio.wait_for(asking, 20)
    assert page["ok"] and page["title"] == "Members" and "Friday" in page["text"] and "sign_in" not in page
    assert shown[-1]["kind"] == "frame"  # a new picture, not the one of the sign-in page
    assert "Friday" in str(await asyncio.wait_for(reading, 20))
    assert (await desk.status())["hold"] is None

    # later, after the browser closed: still signed in, although the site's cookie has no end date
    await desk.close()
    assert (await bt.browser_open.call(chat(desk), {"url": f"{club}/members"}))["title"] == "Members"

    # Settings: the site is listed, and Sign out really signs out
    assert [(s["profile"], s["site"]) for s in await desk.sign_ins()] == [("default", "127.0.0.1")]
    assert await desk.sign_out("default", "127.0.0.1") == []
    assert (await bt.browser_open.call(chat(desk), {"url": f"{club}/members"}))["title"] == "Sign in"
    await desk.close()
    assert (await bt.browser_open.call(chat(desk), {"url": f"{club}/members"}))["title"] == "Sign in"


async def test_a_password_field_gives_the_user_the_browser_and_not_now_ends_the_wait(desk, club):
    ctx = chat(desk)
    text = (await bt.browser_open.call(ctx, {"url": f"{club}/login"}))["text"]
    ref = text.split("] textbox")[0].rsplit("[", 1)[1]
    typing = asyncio.create_task(bt.browser_type.call(ctx, {"ref": ref, "text": "guess"}))
    await until(lambda: desk._hold is not None and desk._hold["site"])
    assert await desk._active.input_value("input") == ""
    await desk.hand_back(done=False)
    out = await asyncio.wait_for(typing, 20)
    assert "didn't do this step" in out["error"]
    assert await desk.sign_ins() == []  # nobody signed in: nothing to list


async def test_what_the_user_typed_in_a_card_field_never_reaches_the_model(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/pay"})
    await desk.take_over()
    await desk._active.fill("input", "4111 1111 1111 1111")
    await desk.hand_back()
    text = (await bt.browser_snapshot.call(ctx, {}))["text"]
    assert "4111" not in text and "(filled in)" in text


async def test_a_private_box_that_is_not_an_input_stays_out_of_the_page_text(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/box"})
    await desk._active.locator('[aria-label="Card number"]').fill("4111 1111 1111 1111")
    await desk._active.locator('[aria-label="Note"]').fill("Ring twice")
    seen = str(await bt.browser_snapshot.call(ctx, {})) + str(await bt.browser_extract.call(ctx, {}))
    assert "4111" not in seen and seen.count("(filled in)") == 3 and seen.count("Ring twice") == 3
    fresh = await desk.extract(ctx)  # also when nothing was marked before
    assert "4111" not in str(fresh)


async def test_a_step_that_was_already_queued_waits_for_the_user_too(desk, club, monkeypatch):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/pay"})
    await desk.take_over()
    await desk.hand_back()  # the window is visible now, so the page stays the same one
    shown = []
    front = desk._active.bring_to_front

    async def bring_to_front():
        shown.append(desk._lock.locked() and not running)
        await front()

    monkeypatch.setattr(desk._active, "bring_to_front", bring_to_front)
    running = [1]
    async with desk._lock:  # another step is still going
        queued = asyncio.create_task(bt.browser_open.call(ctx, {"url": f"{club}/login"}))
        await until(lambda: len(desk._lock._waiters or ()) == 1)
        taking = asyncio.create_task(desk.take_over())
        await until(lambda: len(desk._lock._waiters or ()) == 2)  # it reached the lock, and waits there
        assert not taking.done() and shown == []  # the user has it once that step can't act any more
        running.clear()
    await asyncio.wait_for(taking, 10)
    assert shown == [True]  # under the lock
    await asyncio.sleep(0.5)
    assert not queued.done() and desk._active.url == f"{club}/pay"
    await desk.hand_back()
    assert (await asyncio.wait_for(queued, 30))["url"] == f"{club}/login"


async def test_a_run_gets_its_page_when_the_step_before_went_on_to_another(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/pay"})
    async with desk._lock:
        taking = asyncio.create_task(desk.take_over(run=("a", "1"), page={"url": f"{club}/pay", "profile": "default"}))
        await until(lambda: desk._lock._waiters)
        await desk._active.goto(f"{club}/box")
    await asyncio.wait_for(taking, 30)
    assert desk._active.url == f"{club}/pay"


async def test_stop_everything_while_the_browser_is_being_handed_over(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/pay"})
    async with desk._lock:
        taking = asyncio.create_task(desk.take_over())
        await until(lambda: desk._lock._waiters)
        await desk.halt()
    await asyncio.wait_for(taking, 10)
    assert not desk.with_user and desk._for_user is False
    assert await desk.sign_out("default", "127.0.0.1") == []  # not "open for you right now"


async def test_an_old_ref_is_refused_until_the_page_is_read_again(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/box"})
    await desk.take_over()
    await desk.hand_back()  # a window now: the next turn keeps the page as it is
    text = (await bt.browser_snapshot.call(ctx, {}))["text"]
    ref = text.split("] ", 1)[0].rsplit("[", 1)[1]
    assert (await bt.browser_click.call(ctx, {"ref": ref})).get("error") is None
    await desk.take_over()
    assert await desk._active.locator(f'[data-sentient-ref="{ref}"]').count() == 1  # the mark is still on the page
    await desk.hand_back()
    assert "browser_snapshot" in (await bt.browser_click.call(ctx, {"ref": ref}))["error"]
    await bt.browser_snapshot.call(ctx, {})
    assert (await bt.browser_click.call(ctx, {"ref": ref})).get("error") is None


async def test_asking_the_user_ends_with_its_own_turn_only(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/pay"})
    asking = asyncio.create_task(desk.ask_user(ctx, "enter the code"))
    await until(lambda: desk._hold is not None and desk._hold["site"])
    desk._release(True)
    await desk.take_over(run=("b", "2"))  # before the one who asked could look
    await asyncio.wait({asking}, timeout=1)
    assert desk.with_user and desk._hold_run == ("b", "2")  # still the other run's
    asking.cancel()
    await asyncio.gather(asking, return_exceptions=True)
    assert desk.with_user

    # asked while another run has the browser: that turn's end isn't an answer
    asking = asyncio.create_task(desk.ask_user(ctx, "enter the code"))
    await asyncio.sleep(0.2)
    await desk.hand_back()
    await until(lambda: desk._hold is not None and desk._hold["why"] == "enter the code" and desk._hold["site"])
    assert not asking.done()
    await desk.hand_back()
    assert (await asyncio.wait_for(asking, 20))["note"].startswith("The user did this step")


async def test_taking_over_keeps_the_page_and_stop_everything_ends_the_wait(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/pay"})
    await desk.take_over()
    assert desk._active.url == f"{club}/pay" and desk._hold["asked"] is False
    tabs = len(desk._usable_pages(desk._context))
    await desk.hand_back()
    await desk.take_over()  # it is a window already: no second tab
    assert len(desk._usable_pages(desk._context)) == tabs
    waiting = asyncio.create_task(bt.browser_snapshot.call(ctx, {}))
    await asyncio.sleep(0.2)
    await desk.halt()
    assert "hasn't handed it back" in (await asyncio.wait_for(waiting, 10))["error"]


async def test_closing_the_window_hands_the_browser_back(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/members"})
    asking = asyncio.create_task(bt.browser_ask_user.call(ctx, {"step": "sign in"}))
    await sign_in(desk)
    await until(lambda: any(c["name"] == "member" for c in desk._session_cookies.get("default", [])))
    await desk._context.close()  # the user closes the window
    page = await asyncio.wait_for(asking, 40)
    assert page["ok"] and page["title"] == "Members"


async def test_a_stopped_turn_lets_go_of_the_browser(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/members"})
    asking = asyncio.create_task(bt.browser_ask_user.call(ctx, {"step": "sign in"}))
    await until(lambda: desk._hold is not None and desk._hold["site"])
    asking.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asking
    assert desk._hold is None

    # also when it is stopped while the window has only just opened
    opened, publish = asyncio.Event(), desk._publish_status

    async def slow():
        if desk._hold is not None and desk._hold["site"]:
            opened.set()
            await asyncio.sleep(5)
        await publish()

    desk._publish_status = slow
    asking = asyncio.create_task(bt.browser_ask_user.call(ctx, {"step": "sign in"}))
    await asyncio.wait_for(opened.wait(), 20)
    asking.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await asking
    assert desk._hold is None


async def test_a_task_or_a_phone_chat_never_opens_a_window(desk, club):
    page = {"url": f"{club}/login", "profile": "default"}
    task = chat(desk)
    task.extra["task_id"] = "t1"
    assert (await bt.browser_open.call(task, {"url": page["url"]}))["page"] == page  # tasks/stuck.py pauses the run there
    out = await bt.browser_ask_user.call(task, {"step": "sign in to the club"})
    assert out["needs_user"] == "sign in to the club" and out["page"] == page and desk._hold is None
    phone = await bt.browser_ask_user.call(chat(desk, channel="telegram"), {"step": "sign in to the club"})
    assert "Take over" in phone["error"] and desk._hold is None
    assert (await bt.browser_ask_user.call(chat(desk, origin="proactive"), {"step": "sign in"}))["page"] == page and desk._hold is None

    # the paused run remembers the page: the card opens it, and handing back answers the run
    pending = stuck.pending("blocked", "sign in to the club", page)
    assert pending["options"] == ["Continue", "Skip this step", "Cancel"] and pending["page"] == page
    done = []

    class Tasks:
        async def user_step_done(self, *run):
            done.append(run)

    desk.app.tasks = Tasks()
    await desk.close()
    await desk.take_over(run=("t1", "r1"), page=page)
    assert desk._active.url == page["url"]
    await desk.hand_back()
    await until(lambda: done == [("t1", "r1")])


async def test_the_browser_goes_back_only_to_the_run_the_user_has_it_for(desk, club):
    done = []

    class Tasks:
        async def user_step_done(self, *run):
            done.append(run)

    desk.app.tasks = Tasks()
    first, second = {"url": f"{club}/login", "profile": "default"}, {"url": f"{club}/pay", "profile": "default"}
    await desk.take_over(run=("a", "1"), page=first)
    with pytest.raises(browser_service.BrowserError, match="for something else right now"):
        await desk.take_over(run=("b", "2"), page=second)  # its page isn't the one that is open
    await desk.take_over(run=("a", "1"), page=first)  # pressed twice
    await desk.hand_back(answered=("b", "2"))  # the other run was answered on its card
    assert desk.with_user and desk._active.url == first["url"]
    await desk.hand_back()
    await until(lambda: done == [("a", "1")])

    await desk.take_over()  # they took it themselves and are on the page a run waits at
    with pytest.raises(browser_service.BrowserError):
        await desk.take_over(run=("b", "2"), page=second)
    await desk.take_over(run=("c", "3"), page={"url": first["url"], "profile": ""})
    await desk.hand_back(answered=("c", "3"))
    assert not desk.with_user and done == [("a", "1")]  # already answered: not told again


async def test_a_signed_out_site_stays_signed_out_after_a_restart(desk, club):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/members"})
    asking = asyncio.create_task(bt.browser_ask_user.call(ctx, {"step": "sign in"}))
    await sign_in(desk)
    await until(lambda: any(c["name"] == "member" for c in desk._session_cookies.get("default", [])))
    await desk.hand_back()
    await asyncio.wait_for(asking, 40)
    await until(lambda: desk.signins is not None and "127.0.0.1" in str(desk.app.store.data))
    await desk.sign_out("default", "127.0.0.1")
    assert not any(c["name"] == "member" for c in desk._session_cookies["default"])
    await desk._context.close()  # closed from outside: nothing is read from it again
    await until(lambda: desk._context is None)
    assert (await bt.browser_open.call(ctx, {"url": f"{club}/members"}))["title"] == "Sign in"


async def test_sign_out_clears_every_address_of_the_site_the_browser_showed(desk, club):
    """Two ports are two addresses of one site, like app.shop.com and shop.com."""
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/members"})
    asking = asyncio.create_task(bt.browser_ask_user.call(ctx, {"step": "sign in"}))
    await sign_in(desk)
    await desk.hand_back()
    await asyncio.wait_for(asking, 40)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Club)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        app = f"http://127.0.0.1:{server.server_address[1]}"
        await bt.browser_open.call(ctx, {"url": f"{app}/pay"})  # the assistant went there, never the user
        await desk._active.evaluate("localStorage.setItem('token', 'still signed in')")
        await until(lambda: app in desk.app.store.data.get(signins.ORIGINS_KEY, ""))
        desk.signins = signins.SignIns(desk.app)  # Sentient started again
        await desk.sign_out("default", "127.0.0.1")
        assert app not in desk.app.store.data[signins.ORIGINS_KEY]
        await bt.browser_open.call(ctx, {"url": f"{app}/pay"})
        assert await desk._active.evaluate("localStorage.getItem('token')") is None
    finally:
        server.shutdown()
        server.server_close()


async def test_a_queued_replay_click_finds_its_element_again_after_the_user_had_the_browser(desk, club, monkeypatch):
    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/box"})
    await desk._active.evaluate("""document.body.innerHTML = '<button onclick="document.title=`right`">Go</button>'""")
    click = desk.click

    async def queued(c, ref, **kw):
        if not desk.turns:  # it waits for its turn, and meanwhile the user changes the page and another chat reads it
            await desk.take_over()
            await desk._active.evaluate("""document.body.innerHTML = '<button onclick="document.title=`wrong`">Other</button>'
                                           + '<button onclick="document.title=`right`">Go</button>'""")
            await desk.hand_back()
            await desk.snapshot(chat(desk))
        return await click(c, ref, **kw)

    monkeypatch.setattr(desk, "click", queued)
    script = {"version": 1, "steps": [{"do": "click", "target": {"role": "button", "name": "Go"}}], "inputs": []}
    out = await replay.Replay(desk, ctx, "x", script, {}).run()
    assert out.get("done"), out
    assert await desk._active.title() == "right"


async def test_sign_out_empties_the_site_inside_another_sites_page(desk, club):
    ctx = chat(desk)
    outer = club.replace("127.0.0.1", "localhost")
    await bt.browser_open.call(ctx, {"url": f"{outer}/pay"})
    await desk._active.evaluate("""url => new Promise(done => {
        const frame = document.createElement('iframe'); frame.onload = done; frame.src = url; document.body.append(frame) })""", f"{club}/box")
    assert [f.url for f in desk._active.frames] == [f"{outer}/pay", f"{club}/box"]
    await desk.sign_out("default", "127.0.0.1")
    assert [f.url for f in desk._active.frames] == [f"{outer}/pay"]  # opened again, as it comes from its server


async def test_sign_out_forgets_what_the_site_kept_for_a_tab(desk, club):
    """Session storage: also in a tab that is on another page now, or that a page of the site opened."""
    ctx, other = chat(desk), club.replace("127.0.0.1", "localhost")
    keep = "sessionStorage.setItem('token', 'x'); localStorage.setItem('token', 'x')"
    await bt.browser_open.call(ctx, {"url": f"{club}/pay"})
    here = desk._active
    await here.evaluate(keep)
    async with here.expect_popup() as opened:
        await here.evaluate("url => { window.open(url) }", f"{other}/pay")
    popup = await opened.value
    await popup.wait_for_url(f"{other}/pay")
    moved = await desk._context.new_page()
    await moved.goto(f"{club}/box")
    await moved.evaluate(keep)
    await moved.goto(f"{other}/box")
    apart = await desk._context.new_page()
    await apart.goto(f"{other}/login")
    await desk.sign_out("default", "127.0.0.1")
    pages = desk._usable_pages(desk._context)
    assert sorted(p.url for p in pages) == sorted(["about:blank", f"{other}/pay", f"{other}/box", f"{other}/login"])
    assert not apart.is_closed() and all(p.is_closed() for p in (here, popup, moved)) and desk._active in pages
    for page in pages:
        await page.goto(f"{club}/pay")
        assert await page.evaluate("[sessionStorage.getItem('token'), localStorage.getItem('token')]") == [None, None], page


async def test_a_replay_has_its_whole_time_again_when_the_user_had_the_browser_during_the_look(desk, club, monkeypatch):
    run = replay.Replay(desk, chat(desk), "x", {"version": 1, "steps": [], "inputs": []}, {})
    now, looks = [0.0], []
    monkeypatch.setattr(replay, "time", types.SimpleNamespace(monotonic=lambda: now[0]))

    async def snapshot(ctx):
        looks.append(1)
        if len(looks) == 1:  # the look waited while the user had the browser for longer than a step may take
            now[0] += replay.FIND_TIMEOUT_S + 2
            desk.turns += 1
        return {"text": "", "url": club}

    monkeypatch.setattr(desk, "snapshot", snapshot)
    monkeypatch.setattr(desk, "snapshot_elements", lambda: [{"ref": "e1", "role": "button", "name": "Pay"}] if len(looks) > 2 else [])
    run.steps = [{"do": "click"}]
    assert (await run._find({"target": {"role": "button", "name": "Pay"}}, 1))["ref"] == "e1"


async def test_a_replay_that_waited_long_enough_doesnt_wait_again_for_the_page(desk, club, monkeypatch):
    waits = []

    async def taken(number):  # they take it right after the step began
        await desk.take_over()
        return False

    async def too_long(ctx):
        waits.append(1)
        return desk._hold is None

    await desk.open(chat(desk), f"{club}/pay")
    steps = [{"do": "open", "url": f"{club}/login"}]
    run = replay.Replay(desk, chat(desk), "x", {"version": 1, "steps": steps, "inputs": []}, {})
    monkeypatch.setattr(run, "_users_turn", taken)
    monkeypatch.setattr(desk, "wait_for_user", too_long)
    out = await run.run()
    assert "hasn't handed it back" in out["error"] and waits == [1] and desk._active.url == f"{club}/pay"


async def test_a_replay_waits_while_the_user_has_the_browser(desk, club):
    steps = [{"do": "open", "url": f"{club}/pay"}, {"do": "open", "url": f"{club}/login"}]
    run = replay.Replay(desk, chat(desk), "x", {"version": 1, "steps": steps, "inputs": []}, {})
    do, taken = run._do, asyncio.Event()

    async def step(what, number):
        if number == 2:
            await desk.take_over()
            taken.set()
        await do(what, number)

    run._do = step
    going = asyncio.create_task(run.run())
    await asyncio.wait_for(taken.wait(), 30)
    await asyncio.sleep(0.5)
    assert not going.done() and desk._active.url == f"{club}/pay"
    await desk.hand_back()
    assert (await asyncio.wait_for(going, 30))["url"] == f"{club}/login"

    run._do = do
    await desk.take_over()
    waiting = asyncio.create_task(run.run())
    await asyncio.sleep(0.2)
    await desk.hand_back(False)
    out = await asyncio.wait_for(waiting, 30)
    assert "hasn't handed it back" in out["error"] and out["step"] == 1 and run.next_call["from_step"] == 1


async def test_a_task_says_which_profile_it_stopped_in(desk, club):
    desk.app.config.browser.profiles["work"] = desk.app.config.browser.profiles["default"].model_copy()
    task = chat(desk)
    task.extra["task_id"] = "t1"
    await bt.browser_open.call(task, {"url": f"{club}/pay", "profile": "work"})
    seen = await bt.browser_snapshot.call(task, {})
    assert seen["profile"] == "work"
    watch = stuck.Watch(None, stall_s=0, error_limit=0)
    watch._result("browser_snapshot", {**seen, "text": "Are you a robot?"}, False)
    assert watch.page == {"url": f"{club}/pay", "profile": "work"}


async def test_a_picture_that_never_comes_does_not_hold_up_the_work(desk, club, monkeypatch):
    class Stuck:
        async def send(self, *args):
            await asyncio.Event().wait()

        detach = send

    async def session(page):
        return Stuck()

    ctx = chat(desk)
    await bt.browser_open.call(ctx, {"url": f"{club}/pay"})
    monkeypatch.setattr(browser_service, "PICTURE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(desk._context, "new_cdp_session", session)
    page = await asyncio.wait_for(bt.browser_open.call(ctx, {"url": f"{club}/login"}), 20)
    assert page["title"] == "Sign in"


@pytest.mark.parametrize("url, site", [
    ("https://login.example.com/a", "example.com"), ("https://www.shop.co.uk", "shop.co.uk"), ("https://irctc.co.in", "irctc.co.in"),
    ("http://127.0.0.1:80/", "127.0.0.1"), ("http://localhost:3000", "localhost"), ("about:blank", ""), ("", ""),
])
def test_site_of(url, site):
    assert signins.site_of(url) == site


def test_a_cookie_belongs_to_its_site_only():
    assert signins.covers("example.com", ".example.com") and signins.covers("example.com", "login.example.com")
    assert not signins.covers("example.com", "notexample.com")
