"""One notification when a connected app signs the user out, and none for anything that passes by itself (#709)."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
import respx

from sentient.integrations.base import IntegrationError, SignedOut
from sentient.integrations.plugins import email_imap, home_assistant
from sentient.integrations.plugins.slack import slack_call
from tests.integrations.test_google import connect_google

GITHUB = "https://api.github.com"


async def notes(app) -> list[tuple]:
    return [(n["title"], n["message"], n["payload"].get("integration") or n["payload"].get("mcp_server"))
            for n in await app.notifications.list() if n["payload"].get("event") == "signed_out"]


async def github(app) -> None:
    await app.integrations.store_credentials("github", {"token": "t"})
    await app.integrations.mark_connected("github", "maya")


def answers(router, *codes: int) -> None:
    """What GitHub answers to the next calls, whatever they ask."""
    router.route(host="api.github.com").mock(side_effect=[
        httpx.Response(c, json={"login": "maya", "items": [], "total_count": 0}) for c in codes])


async def search(app, ctx) -> dict:
    return await app.registry.get("github_search").call(ctx, {"query": "x"})


async def test_google_ends_the_sign_in(app, ctx, keychain):
    await connect_google(app, keychain, "gmail", expires_in=-10)
    with respx.mock() as router:
        router.post("https://oauth2.googleapis.com/token").mock(return_value=httpx.Response(400, json={"error": "invalid_grant"}))
        for _ in range(3):
            await app.registry.get("gmail_list_labels").call(ctx, {})
    assert await notes(app) == [("Gmail is signed out", "Sentient can't see new mail until you connect it again.", "gmail")]
    await app.integrations.mark_connected("gmail", "maya@example.com")
    assert await notes(app) == []


async def test_google_is_down(app, ctx, keychain):
    await connect_google(app, keychain, "gmail", expires_in=-10)
    with respx.mock() as router:
        router.post("https://oauth2.googleapis.com/token").mock(side_effect=[httpx.Response(503), httpx.ConnectError("no internet")])
        for _ in range(2):
            assert "error" in await app.registry.get("gmail_list_labels").call(ctx, {})
    assert await notes(app) == [] and (await app.integrations.integration("gmail"))["status"] == "connected"


async def test_a_refused_token_is_asked_about_twice_and_told_once(app, ctx, keychain):
    await github(app)
    with respx.mock() as router:
        answers(router, 401, 200)  # a bad minute: the check right after it works
        assert "Reconnect GitHub" in (await search(app, ctx))["error"]
    assert await notes(app) == [] and (await app.integrations.integration("github"))["status"] == "connected"
    with respx.mock() as router:
        answers(router, 401, 503)  # can't tell
        await search(app, ctx)
    assert await notes(app) == []
    with respx.mock() as router:
        answers(router, 401, 401, 401, 401)
        await search(app, ctx)
        assert await notes(app) == [("GitHub is signed out", "Sentient can't use it until you connect it again.", "github")]
        for n in await app.notifications.list():
            await app.notifications.delete(n["id"])  # the user has seen it and cleared it
        await search(app, ctx)
    assert await notes(app) == []
    assert (await app.integrations.integration("github"))["status"] == "error"
    with respx.mock() as router:
        answers(router, 200, 401)  # one good answer, and then the check says no
        assert "error" not in await search(app, ctx)
    assert (await app.integrations.integration("github"))["status"] == "error"
    with respx.mock() as router:
        answers(router, 200, 200)  # the token works after all
        assert "error" not in await search(app, ctx)
    assert (await app.integrations.integration("github"))["status"] == "connected"
    with respx.mock() as router:
        answers(router, 401, 401)
        await search(app, ctx)
    assert len(await notes(app)) == 1  # signed out again: told again


async def test_removed_or_never_connected(app, ctx, keychain):
    with respx.mock() as router:
        answers(router, 401)
        with pytest.raises(IntegrationError):
            await app.integrations.connect("github", {"token": "wrong"})
    assert await notes(app) == []
    await github(app)
    with respx.mock() as router:
        answers(router, 401, 401)
        await search(app, ctx)
    assert len(await notes(app)) == 1
    await app.integrations.disconnect("github")
    assert await notes(app) == []


async def test_it_reaches_a_paired_chat(app):
    note = {"kind": "info", "title": "Gmail is signed out", "message": "m", "payload": {"event": "signed_out", "integration": "gmail"}}
    assert await app.channels.format_notification(note) == ("**Gmail is signed out**\nm", None)
    app.config.channels.deliver_task_results = False
    assert await app.channels.format_notification(note) is None


@pytest.mark.parametrize(("error", "out"), [("token_revoked", True), ("token_expired", True), ("missing_scope", False),
                                            ("ratelimited", False)])
async def test_slack(error, out):
    with respx.mock() as router:
        router.route(host="slack.com").mock(return_value=httpx.Response(200, json={"ok": False, "error": error}))
        with pytest.raises(IntegrationError) as exc:
            await slack_call("xoxp-1", "auth.test")
    assert isinstance(exc.value, SignedOut) is out


@pytest.mark.parametrize(("line", "out"), [
    (b"[AUTHENTICATIONFAILED] Invalid credentials (Failure)", True), (b"LOGIN failed.", True),
    (b"Server busy, try again later", False), (b"System overloaded", False), (b"Invalid login. Please try again.", True),
    (b"[ALERT] Too many simultaneous connections. (Failure)", False), (b"[UNAVAILABLE] Temporary authentication failure", False)])
async def test_a_mail_server_that_is_only_busy(monkeypatch, line, out):
    class Client:
        def __init__(self, *a, **k): ...

        async def wait_hello_from_server(self): ...

        async def login(self, *a):
            return SimpleNamespace(result="NO", lines=[line])

    for name in ("IMAP4_SSL", "IMAP4"):
        monkeypatch.setattr(email_imap.aioimaplib, name, Client, raising=False)
    with pytest.raises(IntegrationError) as exc:
        await email_imap.ImapSession({"host": "imap.example.com", "username": "maya", "password": "x"}).open()
    assert isinstance(exc.value, email_imap.ImapAuthError) is out


async def test_the_keychain_cant_be_read_just_now(app, ctx, keychain, monkeypatch):
    await connect_google(app, keychain, "gmail", expires_in=-10)
    monkeypatch.setattr("sentient.integrations.google.get_client", lambda: None)
    assert "keychain" in (await app.registry.get("gmail_list_labels").call(ctx, {}))["error"]
    assert await notes(app) == []
    monkeypatch.undo()


@pytest.mark.parametrize("meanwhile", ["connected again", "disconnected"])
async def test_an_old_refusal_doesnt_count_against_what_came_after(app, meanwhile, monkeypatch):
    await github(app)
    mgr = app.integrations
    old = await mgr.get_credentials("github")

    async def change():
        if meanwhile == "disconnected":
            await mgr.disconnect("github")
        else:
            await mgr.store_credentials("github", {"token": "new"})
            await mgr.mark_connected("github", "maya")

    async def asked(creds, _mgr):
        await change()
        raise SignedOut("no")

    monkeypatch.setattr(mgr.plugin("github"), "test", asked)
    await mgr.signed_out("github", "no")
    await mgr.signed_out("github", "no", used=old)  # a caller that was sure about the old one
    want = "disconnected" if meanwhile == "disconnected" else "connected"
    assert await notes(app) == [] and (await mgr.integration("github"))["status"] == want


async def test_a_good_check_clears_an_earlier_sign_out(app, monkeypatch):
    await github(app)
    mgr = app.integrations
    await mgr.signed_out("github", "no", used=await mgr.get_credentials("github"))
    assert len(await notes(app)) == 1
    await mgr._save_state("github", status="connected", error=None)  # a reconnect that failed can leave it like this

    async def fine(creds, _mgr):
        return "Connected."

    monkeypatch.setattr(mgr.plugin("github"), "test", fine)
    await mgr.signed_out("github", "one call was refused")
    assert await notes(app) == [] and (await mgr.integration("github"))["status"] == "connected"


HOME = {"url": "http://ha.test:8123", "token": "t"}


@pytest.mark.parametrize(("status", "told"), [(401, 1), (403, 0)])
async def test_home_assistant_without_live_updates(app, ctx, status, told):
    app.config.integrations.home_assistant_live = False
    await app.integrations.store_credentials("home_assistant", dict(HOME))
    await app.integrations.mark_connected("home_assistant", "Home")
    home_assistant._CACHE.clear()
    with respx.mock() as router:
        router.route(host="ha.test").mock(return_value=httpx.Response(status))
        res = await app.registry.get("home_assistant_get_state").call(ctx, {"entity_id": "light.desk"})
        assert ("token" if told else "blocked its address") in res["error"]
        with pytest.raises(SignedOut if told else home_assistant.Refused):
            await app.integrations.plugin("home_assistant").validate(dict(HOME), app.integrations)
    assert len(await notes(app)) == told


async def test_a_watcher_that_gets_in_again_clears_it(app, monkeypatch):
    import asyncio

    mgr = app.integrations
    await mgr.store_credentials("email_imap", {"host": "h", "username": "maya", "password": "p", "folders": ["INBOX"]})
    await mgr.mark_connected("email_imap", "maya")
    tries = 0
    class Session:
        mailbox, supports_idle = "INBOX", True
        async def idle_wait(self, _s): await asyncio.sleep(60)
        async def close(self): ...

    async def open_session(c, mailbox="INBOX"):
        nonlocal tries
        tries += 1
        if tries == 1:
            raise email_imap.ImapAuthError("no")
        assert len(await notes(app)) == 1
        return Session()

    async def nothing(*a): ...

    p = mgr.plugin("email_imap")
    monkeypatch.setattr(email_imap, "open_session", open_session)
    monkeypatch.setattr(email_imap, "BACKOFF_BASE_S", 0.01)
    monkeypatch.setattr(type(p), "check_new", nothing)
    task = asyncio.create_task(p.watch(mgr))
    try:
        for _ in range(300):
            if tries > 1 and not await notes(app):
                break
            await asyncio.sleep(0.02)
        assert tries > 1 and await notes(app) == [] and (await mgr.integration("email_imap"))["status"] == "connected"
    finally:
        task.cancel()
