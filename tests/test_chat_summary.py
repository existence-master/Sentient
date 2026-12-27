"""The summary of a long chat's older part (#576): nothing is lost when it fails, and the user's own instructions
stay word for word."""

from __future__ import annotations

import pytest

from sentient.app import SentientApp
from tests.conftest import FakeProvider


class Summariser(FakeProvider):
    """Scripts the summary calls: a string is the answer, an exception is raised."""

    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)
        self.prompts: list[str] = []

    async def complete_text(self, role, messages, *, model=None):
        self.prompts.append(messages[-1]["content"])
        answer = self.answers.pop(0) if self.answers else "Running summary."
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
async def start(config, isolated_home):
    config.chat.history_window = 4
    config.chat.compress_after_messages = 14
    config.memory.flush_enabled = False
    apps = []

    async def _start(llm):
        app = await SentientApp(
            config, llm=llm, db_path=isolated_home / "summary.db", enable_background=False,
        ).start()
        apps.append(app)
        return app

    yield _start
    for app in apps:
        await app.stop()


async def _fill(app, sid, n, start=0, text="message {i}"):
    for i in range(start, start + n):
        await app.store.add_message(sid, "user" if i % 2 == 0 else "assistant", text.format(i=i))


async def _say(app, sid, text, channel="cli"):
    async for _ in app.agent.run_turn(sid, text, channel=channel):
        pass
    call = [c for c in app.llm.calls if not c.get("json")][-1]
    return call["messages"]


@pytest.mark.parametrize("answer", ["", "  \n", RuntimeError("model offline")])
async def test_a_failed_summary_keeps_the_older_turns_and_is_tried_again(start, answer):
    llm = Summariser(answer, "Second try.")
    app = await start(llm)
    sid = await app.store.create_session(channel="cli")
    await _fill(app, sid, 20)
    await app.store.execute("UPDATE sessions SET context_summary = 'Before.' WHERE id = ?", (sid,))

    await app.agent._maybe_compress(sid)
    session = await app.store.get_session(sid)
    assert session["context_summary"] == "Before." and not session["context_upto"]

    sent = await _say(app, sid, "and now?")
    texts = [str(m["content"]) for m in sent[1:]]
    assert texts[0] == "message 0" and "message 19" in texts  # still in what the model reads
    await app.agent.drain()

    assert len(llm.prompts) == 2 and "message 0" in llm.prompts[1]  # tried again after the next reply
    assert "Second try." in (await app.store.get_session(sid))["context_summary"]
    sent = await _say(app, sid, "thanks")
    assert "message 0" not in [m["content"] for m in sent] and "Second try." in sent[0]["content"]


async def test_older_turns_kept_after_failures_are_bounded(start):
    app = await start(Summariser(*[RuntimeError("offline")] * 5))
    sid = await app.store.create_session(channel="cli")
    await _fill(app, sid, 30, text="{i} " + "x" * 2000)
    sent = await _say(app, sid, "hello")
    assert 4 < len(sent) - 1 < 15  # the window and the newest older turns, not all thirty
