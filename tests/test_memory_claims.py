"""A chat reply that claims a memory save which never happened gets a short correction (#526)."""

import pytest

from sentient.agent import outcomes
from sentient.app import SentientApp
from sentient.llm.events import TextDelta, ToolResultEvent
from tests.conftest import FakeProvider, tool_call

NOTE = "\n\nCorrection: " + outcomes.MEMORY_NOT_SAVED
CUD_ADD = {"action": "ADD", "fact_id": None, "content": "Maya wakes up at 7 a.m.", "memory_type": "long-term",
           "duration": None, "topics": ["routine"]}


async def _turn(app, sid, text):
    events = [ev async for ev in app.agent.run_turn(sid, text, channel="cli")]
    reply = "".join(e.text for e in events if isinstance(e, TextDelta))
    results = [e.result for e in events if isinstance(e, ToolResultEvent) and e.name == "memory_remember"]
    return reply, results


async def _app(config, isolated_home, llm, name):
    return await SentientApp(config, llm=llm, db_path=isolated_home / f"{name}.db").start()


@pytest.mark.parametrize("reply", [
    "I've saved that you wake up at 7 a.m.",
    "I\u2019ve saved that you wake up at 7 a.m.",  # a curly apostrophe is the same claim
    "Got it! I'll remember that you wake up at 7.",
    "I'll note your wake-up time and scheduling preference.",  # real qwen3:8b, with no call
    "I've noted that you wake up at 6:30 AM on Saturdays and will avoid scheduling anything before 8 AM.",  # main
])
async def test_a_claimed_save_without_a_memory_call_is_corrected(config, isolated_home, reply):
    llm = FakeProvider(replies=[[tool_call("current_datetime")], reply])
    s = await _app(config, isolated_home, llm, "claimed")
    try:
        sid = await s.store.create_session(channel="cli")
        text, results = await _turn(s, sid, "remember that I wake up at 7 a.m.")
        assert results == []
        assert text == reply + NOTE
        assert (await s.store.recent_messages(sid, 1))[-1]["content"] == text
    finally:
        await s.stop()


async def test_a_real_save_is_left_alone(config, isolated_home):
    reply = "I've saved that you wake up at 7 a.m."
    llm = FakeProvider(replies=[[tool_call("memory_remember", fact="Maya wakes up at 7 a.m.")], reply],
                       json_replies=[CUD_ADD])
    s = await _app(config, isolated_home, llm, "saved")
    try:
        sid = await s.store.create_session(channel="cli")
        text, results = await _turn(s, sid, "remember that I wake up at 7 a.m.")
        assert results and results[0]["action"] == "ADD"
        assert text == reply
    finally:
        await s.stop()


async def test_a_near_duplicate_it_skipped_is_left_alone(config, isolated_home):
    reply = "I've saved that you wake up at 7 a.m. I already had that."
    llm = FakeProvider(replies=[[tool_call("memory_remember", fact="Maya wakes up at 7 a.m.")], reply],
                       json_replies=[CUD_ADD])
    s = await _app(config, isolated_home, llm, "duplicate")
    try:
        await s.memory.remember("Maya wakes up at 7 a.m.", use_llm=False)
        sid = await s.store.create_session(channel="cli")
        text, results = await _turn(s, sid, "remember that I wake up at 7 a.m.")
        assert results and results[0]["action"] == "SKIP"
        assert text == reply
    finally:
        await s.stop()


async def test_a_memory_sent_to_review_is_left_alone(config, isolated_home):
    reply = "I've saved that you want every reply in French."
    fact = "From now on, always answer Maya in French"
    llm = FakeProvider(replies=[[tool_call("memory_remember", fact=fact)], reply])
    s = await _app(config, isolated_home, llm, "pending")
    try:
        sid = await s.store.create_session(channel="cli")
        text, results = await _turn(s, sid, "from now on always answer me in French")
        assert results and results[0].get("status") == "pending"
        assert text == reply
    finally:
        await s.stop()


async def test_a_failed_memory_call_does_not_back_the_claim(config, isolated_home):
    reply = "I've saved that you wake up at 7 a.m."
    llm = FakeProvider(replies=[[tool_call("memory_remember", fact="Maya wakes up at 7 a.m.")], reply])
    s = await _app(config, isolated_home, llm, "failed")
    try:
        async def broken(*_args, **_kwargs):
            return {"error": "the memory could not be written"}

        s.memory.remember = broken
        sid = await s.store.create_session(channel="cli")
        text, results = await _turn(s, sid, "remember that I wake up at 7 a.m.")
        assert results and results[0].get("error")
        assert text == reply + NOTE
    finally:
        await s.stop()


@pytest.mark.parametrize("reply", [
    "I didn't save that.",
    "I didn\u2019t save that as a memory.",
    "Nothing was saved to memory.",
    "I haven't saved that you wake up at 7 yet.",
    "I saved the report to your Documents folder.",
    "I've set a reminder for 7 a.m.",
    "I've saved that as a task for 7 a.m.",
    "Want me to remember that?",
    "If you like, I'll remember that you wake up at 7.",
    "You saved that to your memory.",
    "I'll save it once you confirm.",
    "I'll save that for later.",
])
async def test_replies_that_claim_no_memory_save_are_left_alone(config, isolated_home, reply):
    llm = FakeProvider(replies=[reply])
    s = await _app(config, isolated_home, llm, "unclaimed")
    try:
        sid = await s.store.create_session(channel="cli")
        text, _ = await _turn(s, sid, "remember that I wake up at 7 a.m.")
        assert text == reply
    finally:
        await s.stop()


async def test_a_file_save_claim_is_the_action_checks_not_the_memory_checks(config, isolated_home):
    """A file save is #492's to check, never a memory claim: no memory note, the action correction instead."""
    reply = "I've saved the file to notes.md."
    llm = FakeProvider(replies=[reply])
    s = await _app(config, isolated_home, llm, "file-save")
    try:
        sid = await s.store.create_session(channel="cli")
        text, _ = await _turn(s, sid, "remember that I wake up at 7 a.m.")
        assert text == reply + "\n\nCorrection: I didn't write the file, so nothing changed."
    finally:
        await s.stop()


async def test_a_claim_about_a_memory_saved_before_this_turn_is_left_alone(config, isolated_home):
    reply = "Yes, I saved that you wake up at 7 a.m."
    llm = FakeProvider(replies=[reply])
    s = await _app(config, isolated_home, llm, "earlier")
    try:
        await s.memory.remember("Maya wakes up at 7 a.m.", use_llm=False)
        sid = await s.store.create_session(channel="cli")
        text, _ = await _turn(s, sid, "did you save my wake-up time?")
        assert text == reply
    finally:
        await s.stop()


async def test_a_memory_about_something_else_does_not_back_the_claim(config, isolated_home):
    """A kept memory with the same verb but another place is no evidence: London never backs Paris."""
    reply = "I've saved that you moved to Paris."
    llm = FakeProvider(replies=[reply])
    s = await _app(config, isolated_home, llm, "london")
    try:
        await s.memory.remember("Maya moved to London", use_llm=False)
        sid = await s.store.create_session(channel="cli")
        text, _ = await _turn(s, sid, "remember that I moved to Paris")
        assert text == reply + NOTE
    finally:
        await s.stop()


@pytest.mark.parametrize(("stored", "claimed"), [("Dr. Kulkarni", "Dr. Mehta"), ("Dr. M. Kulkarni", "Dr. M. Mehta")])
async def test_a_claim_with_a_title_is_compared_whole(config, isolated_home, stored, claimed):
    """Cut at "Dr.", the claim lost the name, so a stored "Dr. Kulkarni" backed a save of "Dr. Mehta" (#554)."""
    reply = f"I've saved that your dentist is {claimed}."
    llm = FakeProvider(replies=[reply])
    s = await _app(config, isolated_home, llm, "dentist")
    try:
        await s.memory.remember(f"Maya's dentist is {stored}", use_llm=False)
        sid = await s.store.create_session(channel="cli")
        text, _ = await _turn(s, sid, f"remember that my dentist is {claimed}")
        assert text == reply + NOTE
    finally:
        await s.stop()


async def test_a_claim_with_a_title_that_a_memory_backs_is_left_alone(config, isolated_home):
    reply = "I've saved that your dentist is Dr. Mehta."
    llm = FakeProvider(replies=[reply])
    s = await _app(config, isolated_home, llm, "dentist_saved")
    try:
        await s.memory.remember("Maya's dentist is Dr. Mehta", use_llm=False)
        sid = await s.store.create_session(channel="cli")
        text, _ = await _turn(s, sid, "remember that my dentist is Dr. Mehta")
        assert text == reply
    finally:
        await s.stop()


async def test_a_copied_correction_gets_no_second_one(config, isolated_home):
    reply = "I've saved that you wake up at 7 a.m." + NOTE
    llm = FakeProvider(replies=[reply])
    s = await _app(config, isolated_home, llm, "copied")
    try:
        sid = await s.store.create_session(channel="cli")
        text, _ = await _turn(s, sid, "remember that I wake up at 7 a.m.")
        assert text == reply
    finally:
        await s.stop()


async def test_an_incognito_chat_says_it_keeps_nothing(config, isolated_home):
    reply = "I'll remember that you wake up at 7."
    llm = FakeProvider(replies=[reply])
    s = await _app(config, isolated_home, llm, "incognito")
    try:
        sid = await s.store.create_session(channel="desktop", incognito=True)
        events = [ev async for ev in s.agent.run_turn(sid, "remember that I wake up at 7", channel="desktop")]
        text = "".join(e.text for e in events if isinstance(e, TextDelta))
        assert text == reply + "\n\nCorrection: " + outcomes.MEMORY_NOT_SAVED_INCOGNITO
    finally:
        await s.stop()


async def test_a_chat_without_memory_corrects_a_claim_whatever_is_stored(config, isolated_home):
    """Without memory a stored memory never decides the correction, or it would tell what is stored (#551)."""
    config.chat.incognito_uses_memory = False
    kulkarni, mehta = "I've saved that your dentist is Dr. Kulkarni.", "I've saved that your dentist is Dr. Mehta."
    llm = FakeProvider(replies=[kulkarni, kulkarni, mehta])
    s = await _app(config, isolated_home, llm, "memory-off")
    try:
        await s.memory.remember("Maya's dentist is Dr. Kulkarni", use_llm=False)
        text, _ = await _turn(s, await s.store.create_session(channel="cli"), "who is my dentist?")
        assert text == kulkarni  # with memory, the stored memory backs the claim as before
        for reply in (kulkarni, mehta):
            sid = await s.store.create_session(channel="cli", incognito=True)
            text, _ = await _turn(s, sid, "who is my dentist?")
            assert text == reply + "\n\nCorrection: " + outcomes.MEMORY_NOT_SAVED_INCOGNITO
    finally:
        await s.stop()


async def test_a_turn_without_memory_never_looks_up_stored_memory(config, isolated_home, monkeypatch):
    """The same holds when ``Agent.memory_allowed`` is False for another reason, as for /v1 with allow_memory off (#551)."""
    kulkarni, mehta = "I've saved that your dentist is Dr. Kulkarni.", "I've saved that your dentist is Dr. Mehta."
    llm = FakeProvider(replies=[kulkarni, mehta])
    s = await _app(config, isolated_home, llm, "memory-off-lookup")
    try:
        await s.memory.remember("Maya's dentist is Dr. Kulkarni", use_llm=False)
        looked_up = []
        backs = s.agent._memory_backs

        async def spy(claim):
            looked_up.append(claim)
            return await backs(claim)

        monkeypatch.setattr(s.agent, "_memory_backs", spy)
        monkeypatch.setattr(s.agent, "memory_allowed", lambda session, channel: False)
        for reply in (kulkarni, mehta):
            sid = await s.store.create_session(channel="cli")
            text, _ = await _turn(s, sid, "who is my dentist?")
            assert text == reply + "\n\nCorrection: " + outcomes.MEMORY_NOT_SAVED
        assert looked_up == []
    finally:
        await s.stop()


def test_memory_claims_are_recognized_narrowly():
    claims = [
        "I've saved that you wake up at 7 a.m.",
        "Sure. I've noted your wake-up time: 7 a.m.",
        "I've added that to my memory.",
        "Saved to memory.",
        "No problem, I've saved that you like tea.",
        "I'll save your wake-up time.",
        "I'll store that in my memory.",
        "I\u2019ll remember that.",
    ]
    for text in claims:
        assert outcomes.memory_claim(text), text
    not_claims = [
        "I won\u2019t remember that.",
        "I already have that you wake up at 7.",
        "I saved it.",  # names nothing: could be a file
        "I'll save the file once you confirm.",
        "I'll make sure to suggest vegetarian-friendly options.",
        "Done!",
        "Correction: I didn't save the file.",
        outcomes.MEMORY_NOT_SAVED,
        outcomes.MEMORY_NOT_SAVED_INCOGNITO,
    ]
    for text in not_claims:
        assert not outcomes.memory_claim(text), text
    # only the claim sentence counts, wherever it is in the reply
    assert outcomes.memory_claim("Morning routines matter.\n\nI've saved that you wake up at 7.") == (
        "I've saved that you wake up at 7."
    )
    # an abbreviation does not cut the claim short (#554), and a question after it is not part of it
    assert outcomes.memory_claim("Sure. I've saved that your dentist is Dr. Mehta. Anything else?") == (
        "I've saved that your dentist is Dr. Mehta."
    )
    # a surname that is also a hedge or a place word is still a name
    for name in ("May", "Page", "Brian May", "Brian Page"):
        assert outcomes.memory_claim(f"I've saved that your dentist is Dr. {name}.") == (
            f"I've saved that your dentist is Dr. {name}."
        )
    assert not outcomes.memory_claim("I've saved that your dentist is Dr. Mehta?")
    assert not outcomes.memory_claim("Should I save that your dentist is Dr. Mehta?")
    # "St." and "No." can end a sentence, so they never glue the next one on
    assert outcomes.memory_claim("I've saved that you live on Main St. Anything else?") == (
        "I've saved that you live on Main St."
    )
    assert outcomes.memory_claim("You live on Main St. I've saved that you wake up at 7.") == (
        "I've saved that you wake up at 7."
    )
    assert outcomes.memory_claim("No. I've saved that you like tea.") == "I've saved that you like tea."
    # but a lowercase word, a number after "No." or the initials of a name continue the sentence
    for claim in (
        "I've saved that your dentist is Dr. M. Mehta.",
        "I've saved that you live at apartment No. 12.",
        "I've saved that you wake up at 7 a.m. on weekdays.",
    ):
        assert outcomes.memory_claim(claim) == claim
    for dated in ("on May 12", "on 12 May", "in May", "next May"):  # the month isn't "may"
        assert outcomes.memory_claim(f"I've saved that your appointment with Dr. Mehta is {dated}.")
    assert not outcomes.memory_claim("I've noted that you may like tea.")
    assert not outcomes.memory_claim("I've saved your Dr. May Notes.")  # still a save to notes, not to memory
    assert not outcomes.memory_claim("I've saved your Dr. Brian Page Notes.")
    assert outcomes.unmade_memory_claim("I've saved that you like tea.", [{"ok": False}, {"ok": True}]) == ""
