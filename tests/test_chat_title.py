"""A chat is named, never titled with an answer to its first message (#619)."""

from __future__ import annotations

import pytest

from sentient.app import SentientApp
from tests.conftest import FakeProvider


@pytest.mark.parametrize("reply, title", [
    ('"Dentist Tomorrow"', "Dentist Tomorrow"),
    ("I appreciate the request, but I need to be direct: I don't have access to a `delegate_task` tool.", "Start a helper"),
    ("Rain taps the glass,\na quiet drum upon the roof tonight, my dear old friend", "Start a helper"),
    ("明" * 81, "Start a helper"),
    ("", "Start a helper"),
])
async def test_only_a_title_becomes_the_title(config, isolated_home, reply, title):
    llm = FakeProvider()
    llm.text_replies = [reply]
    app = await SentientApp(config, llm=llm, db_path=isolated_home / "title.db", enable_background=False).start()
    try:
        sid = await app.store.create_session(channel="desktop", title="Start a helper")
        await app.agent._auto_title(sid, "Start a helper", "Started.")
        assert (await app.store.get_session(sid))["title"] == title
        asked = llm.text_calls[0]["messages"]
        assert "not to answer" in asked[0]["content"] and asked[1]["content"].startswith("<chat>\nPerson: Start a helper")
    finally:
        await app.stop()
