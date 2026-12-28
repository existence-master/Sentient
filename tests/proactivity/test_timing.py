"""Tell me now, keep it for the brief, or stay quiet (#574): the pure decision."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from sentient.proactivity import timing
from sentient.proactivity.timing import ASK, BRIEF, NOW, QUIET, Facts, decide

AT = datetime(2026, 10, 12, 14, 0, tzinfo=UTC)  # a Monday afternoon
TONIGHT = AT.replace(hour=21)


@pytest.mark.parametrize(("facts", "outcome", "says"), [
    ({"starts": True, "due_at": AT + timedelta(hours=2)}, NOW, "starts today at 16:00"),
    ({"due_at": AT + timedelta(hours=3)}, NOW, "is due today at 17:00"),
    ({"starts": True, "due_at": TONIGHT + timedelta(minutes=30)}, NOW, "starts today at 21:30"),  # no time after the brief
    ({"starts": True, "due_at": AT + timedelta(days=2)}, BRIEF, "Wed 14 Oct at 14:00, after your next brief"),
    ({"changed_today": True}, NOW, "changes your plans for today"),
    ({"changed_today": True, "repeats": 2, "type_score": -5}, NOW, "changes your plans"),
    ({"person_waiting": "Priya"}, NOW, "Priya is waiting"),
    ({"person_waiting": "Priya", "repeats": 1}, BRIEF, "passed on a suggestion like this"),
    ({"person_waiting": "Priya", "type_score": -3}, BRIEF, "often dismiss"),
    ({"type_score": -2}, ASK, ""),
    ({"waiting_on_them": True}, BRIEF, "Nobody is waiting on you"),
    ({"bulk": True}, BRIEF, "newsletter"),
    ({"source": "heartbeat"}, NOW, "right now"),
    ({"dismissed_at": AT - timedelta(days=1), "changed_today": True}, QUIET, "dismissed this on Sun 11 Oct"),
    ({"dismissed_at": AT - timedelta(days=1), "next_brief": None}, QUIET, "nothing about it has changed"),
    ({"next_brief": None, "bulk": True}, NOW, "No brief is coming up"),  # briefs off: as before
    ({"due_at": AT - timedelta(hours=1)}, ASK, ""),  # already past: no reason to hurry
    ({}, ASK, ""),
])
def test_decide(facts, outcome, says):
    d = decide(Facts(**{"now": AT, "next_brief": TONIGHT, **facts}))
    assert d.outcome == outcome and says in d.reason and d.reason and "\u2014" not in d.reason


def test_times_are_the_users():
    tz = timezone(timedelta(hours=5, minutes=30))
    d = decide(Facts(now=AT, next_brief=AT + timedelta(hours=12), due_at=AT + timedelta(hours=5), tz=tz))
    assert d.reason == "It is due tomorrow at 00:30 and your next brief is tomorrow at 07:30"


@pytest.mark.parametrize(("text", "want"), [
    ("NOW", NOW), ("wait", BRIEF), ("**Wait.**", BRIEF), ("Answer: NOW", NOW),
    ("", None), (None, None), ("NOW or WAIT", None), ("I know the answer", None),
])
def test_parse_answer(text, want):
    assert timing.parse_answer(text) == want
    assert timing.answered(want).outcome == (want or BRIEF)  # no answer means the brief


def test_fingerprint_changes_only_with_something_real():
    event = {"id": "e", "summary": "Review", "start": "2026-10-13T15:00:00+00:00", "end": "2026-10-13T16:00:00+00:00"}
    same = {**event, "start": "2026-10-13T20:30:00+05:30", "updated": "later", "attendees": ["x@example.com"]}
    assert timing.fingerprint(event, "gcalendar") == timing.fingerprint(same, "gcalendar")
    for change in ({"start": "2026-10-12T15:00:00+00:00"}, {"location": "Room 4"}, {"summary": "Budget review"}):
        assert timing.fingerprint(event, "gcalendar") != timing.fingerprint({**event, **change}, "gcalendar")
    mail = {"id": "m1", "thread_id": "t", "body": "Can we meet?"}
    assert timing.fingerprint(mail, "gmail") == timing.fingerprint({**mail, "id": "m2", "body": "can we  meet?"}, "gmail")
    assert timing.fingerprint(mail, "gmail") != timing.fingerprint({**mail, "body": "Can we meet at 5?"}, "gmail")
    assert timing.fingerprint(mail, "gmail") != timing.fingerprint({**mail, "from": "Ravi"}, "gmail")


def test_topic_stays_when_the_words_change():
    mail = {"id": "m1", "sender_email": "ravi@example.com", "subject": "Keys", "body": "Today?"}
    assert timing.topic(mail, "gmail") == timing.topic({**mail, "id": "m2", "subject": "RE: Fwd: keys ", "body": "Friday"}, "gmail")
    assert timing.topic(mail, "gmail") != timing.topic({**mail, "sender_email": "jane@example.com"}, "gmail")
    assert timing.topic({**mail, "subject": ""}, "gmail") is None
    assert timing.topic({**mail, "body": "Ten reads. Unsubscribe"}, "gmail") is None  # the next issue is no new version
    assert timing.topic({"id": "h1", "name": "Deploy alerts"}, "webhook") is None
    assert timing.topic({"id": "ev"}, "gcalendar") == "ev"
    event = {"id": "ev", "summary": "Review", "start": "2026-10-13T15:00:00+00:00", "status": "confirmed"}
    assert timing.fingerprint(event, "gcalendar") != timing.fingerprint({**event, "status": "cancelled"}, "gcalendar")


def test_facts_from_items():
    assert timing.due_time({"start": "2026-10-13T15:00:00Z"}, "gcalendar") == datetime(2026, 10, 13, 15, tzinfo=UTC)
    assert timing.due_time({"body": {"due": "2026-10-13"}}, "webhook") == datetime(2026, 10, 13, 23, 59, tzinfo=UTC)
    assert timing.when(datetime(2026, 10, 13, 23, 59, tzinfo=UTC), AT, UTC) == "tomorrow"
    assert timing.due_time({"body": "due soon", "deadline": "Friday"}, "gmail") is None
    assert timing.reads_like_bulk({"body": "Ten reads. Manage your preferences"})
    assert timing.reads_like_bulk({"headers": {"List-Id": "x"}}) and not timing.reads_like_bulk({"body": "Can we meet?"})
