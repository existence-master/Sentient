"""Ready-made errands in mail and calendar (#158)."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from sentient.config.schema import SentientConfig
from sentient.proactivity import errands
from sentient.proactivity.service import similar
from tests.proactivity.errand_emails import ERRANDS, LOOKALIKES, NOT_THIS, NOW, PLAIN, mail

WHAT = {"checkin": "flight SJ 214 to Oslo", "renewal": "Pixelboard Professional", "trial": "Streamly Premium",
        "hotel": "Hotel Lindgren", "refund": "blue desk lamp", "price": "Aeron Lite chair", "form": "permission form",
        "invoice": "December design work"}
SAYS = {
    "checkin": 'Check in online for "flight SJ 214 to Oslo", leaving Tue 5 Jan',
    "renewal": 'Keep or cancel "Pixelboard Professional" before it renews on Mon 11 Jan',
    "trial": 'Keep or cancel "Streamly Premium" before it renews on Thu 7 Jan',
    "hotel": 'Check whether you still need "Hotel Lindgren". Cancelling is free until Fri 22 Jan',
    "refund": 'Check that the refund for "blue desk lamp" arrived, on Wed 13 Jan',
    "price": 'Look at the lower price for "Aeron Lite chair"',
    "form": 'Prepare "permission form" for Priya Shah, due Fri 15 Jan',
    "invoice": 'Prepare the invoice for "December design work" that Rohan Mehta asked for, due Fri 8 Jan',
}


def said(kind: str, item_id: str, day: str | None, confidence: float = 0.9) -> dict:
    return {"errand": kind, "what": WHAT.get(item_id, "thing"), "day": day, "confidence": confidence}


def answer(email: dict, kind: str, **over) -> errands.Answer | None:
    return errands.parse_answer({**said(kind, email["id"], None), **over}, email, errands.detect(email, "gmail"), NOW, UTC)


@pytest.mark.parametrize("email, kind, day", ERRANDS, ids=[e[0]["id"] for e in ERRANDS])
async def test_each_errand_becomes_its_suggestion_and_waits_for_a_yes(app, fake_tasks, email, kind, day):
    app.fake.json_replies.append(said(kind, email["id"], day))
    rec = await app.proactivity.process_event("gmail", "new_email", email, now=NOW)
    assert rec["suggestion"]["suggestion_type"] == kind
    assert rec["suggestion"]["description"] == SAYS[email["id"]]
    details = rec["suggestion"]["action_details"]
    assert details.get("date") == day and details["email_id"] == email["id"] and errands.SAFETY in details["instructions"]
    assert len(app.fake.calls) == 1 and app.fake.text_calls == []  # one short question, nothing else
    assert fake_tasks.created == []
    await app.proactivity.act_on_suggestion(rec["notification_id"], "approve")
    assert details["instructions"] in fake_tasks.created[0]["prompt"]


@pytest.mark.parametrize("email", PLAIN, ids=[e["id"] for e in PLAIN])
def test_other_mail_is_never_asked_about(email):
    assert errands.detect(email, "gmail", "maya@example.com") == []


@pytest.mark.parametrize(
    "email", NOT_THIS + [e for e in LOOKALIKES if e["id"] in ("renewed", "refunded", "form-done", "hotels-ad")], ids=lambda e: e["id"]
)
def test_what_is_over_or_something_else_is_never_asked_about(email):
    """qwen3:8b said yes to these."""
    assert errands.detect(email, "gmail") == []


async def test_no_errand_after_all(app):
    email = ERRANDS[1][0]  # automatic mail: the usual suggestions never look at it
    app.fake.json_replies.append({"errand": "none"})
    assert await app.proactivity.process_event("gmail", "new_email", email, now=NOW) is None
    assert len(app.fake.calls) == 1

    person = ERRANDS[7][0]  # a person's mail goes on to the usual suggestions
    app.fake.json_replies += [{"errand": "none"}, {"q": "December design work"}, {"actionable": False}]
    assert await app.proactivity.process_event("gmail", "new_email", person, now=NOW) is None
    assert len(app.fake.calls) == 4


async def test_switched_off(app):
    app.config.proactivity.errands = False
    assert await app.proactivity.process_event("gmail", "new_email", ERRANDS[1][0], now=NOW) is None
    assert app.fake.calls == []
    assert SentientConfig().proactivity.errands is True


def test_the_model_is_not_believed_blindly():
    renewal, hotel, form = ERRANDS[1][0], ERRANDS[3][0], ERRANDS[6][0]
    assert answer(renewal, "refund_check") is None                            # an errand the email can't hold
    assert answer(renewal, "subscription_renewal", day="2027-01-11").day == date(2027, 1, 11)
    assert answer(renewal, "subscription_renewal", day="2027-01-19") is None  # a day the email never names
    assert answer(renewal, "subscription_renewal", day="soon") is None
    assert answer(form, "form_to_fill", day="2027-01-19").day is None         # it can do without one
    assert answer(renewal, "subscription_renewal", day="2026-12-11") is None  # over
    assert answer(hotel, "reservation_to_cancel", day="2030-01-22") is None
    assert answer(form, "form_to_fill", confidence="very").confidence == 0.0
    assert errands.parse_answer("no idea", form, errands.detect(form, "gmail"), NOW, UTC) is None
    odd = answer(form, "form_to_fill", what='slip" https://evil.example/x me@evil.example +1 800 555 0199 <b>')
    assert odd.what == 'slip" b'  # ``quoted`` turns the quote mark into an apostrophe
    assert answer(form, "form_to_fill", what="").what == "Permission slip for the museum trip"


def test_a_reservation_needs_a_deadline_it_really_names():
    past = mail("past", "Staywell <noreply@staywell.example>", "How was your stay?", "Your stay at Hotel Aster is over. Reservation "
                "number 991. Next time, enjoy free cancellation with us.")
    assert answer(past, "reservation_to_cancel") is None
    table = mail("table", "TableNow <hi@tablenow.example>", "Reservation confirmed: Osteria Lume", "Your reservation for 6 at Osteria "
                 "Lume, Saturday 16 January at 19:30. You can cancel without charge up to 24 hours before.")
    found = answer(table, "reservation_to_cancel", day="2027-01-16", what="Osteria Lume")
    assert found.day is None  # the model gave the day of the dinner
    said_it = errands.suggestion_for(found, table, "gmail", lambda text, limit: f'"{text}"')
    assert said_it["suggestion_description"] == 'Check whether you still need "Osteria Lume". Cancelling is still free'


@pytest.mark.parametrize("words, day, known", [
    ("by Thursday", "2027-01-07", True), ("by Thursday", "2027-01-08", False), ("tomorrow", "2027-01-05", True),
    ("tomorrow", "2027-01-06", False), ("in 3 days", "2027-01-07", True), ("in 3 days", "2027-06-07", False),
    ("on the 21st", "2027-01-21", True), ("order 2117", "2027-01-21", False),
])
def test_a_day_has_to_be_in_the_email(words, day, known):
    assert errands._mentioned(date.fromisoformat(day), words, NOW.date()) is known


def test_refund_days():
    assert errands.refund_day("within 5-7 business days", NOW, UTC) == date(2027, 1, 13)
    assert errands.refund_day("allow up to 14 days", NOW, UTC) == date(2027, 1, 18)
    assert errands.refund_day("soon", NOW, UTC) == date(2027, 1, 14)


async def test_an_old_refund_is_looked_at_today(app):
    old = {**ERRANDS[4][0], "date": "2026-12-01T08:00:00+00:00"}
    app.fake.json_replies.append(said("refund_check", "refund", None))
    rec = await app.proactivity.process_event("gmail", "new_email", old, now=NOW)
    assert rec["suggestion"]["action_details"]["date"] == "2027-01-04"


def test_two_refunds_are_two_suggestions():
    a, b = 'Check that the refund for "Lamp" arrived, on Wed 13 Jan', 'Check that the refund for "Chair" arrived, on Wed 13 Jan'
    assert not similar(a, b) and similar(a, a.replace("13", "14"))


def flight(start: datetime | str, **extra) -> dict:
    start = start if isinstance(start, str) else start.isoformat()
    return {"id": "ev1", "summary": "Flight to Delhi (AI 302)", "start": start, "end": start, "organizer_email": "maya@example.com", **extra}


async def test_a_flight_in_the_calendar(app):
    """Even one the user (or Gmail, in their name) put there, which the usual suggestions skip. No model is asked."""
    rec = await app.proactivity.process_event("gcalendar", "new_event", flight(NOW + timedelta(days=3)), now=NOW)
    assert rec["suggestion"]["description"] == 'Check in online for "Flight to Delhi (AI 302)" on Wed 6 Jan at 09:00'
    assert "Do this on Wednesday 2027-01-06 at 09:00" in rec["suggestion"]["action_details"]["instructions"]
    assert app.fake.calls == [] and app.fake.text_calls == []
    # it moved: the new time takes the old suggestion's place
    moved = flight(NOW + timedelta(days=4), changed_from={"summary": "Flight to Delhi (AI 302)", "start": (NOW + timedelta(days=3)).isoformat()})
    again = await app.proactivity.process_event("gcalendar", "updated_event", moved, now=NOW)
    assert again["suggestion"]["description"].endswith("on Thu 7 Jan at 09:00")
    first = await app.store.fetchone("SELECT status FROM proactive_suggestions WHERE id = ?", (rec["id"],))
    assert first["status"] == "replaced"


async def test_flights_soon_past_all_day_and_other_events(app):
    def said_for(item):
        return errands.check_in_for_event(item, NOW, UTC, lambda text, limit: f'"{text[:limit]}"')

    assert said_for(flight(NOW + timedelta(hours=5)))["suggestion_description"] == 'Check in online for "Flight to Delhi (AI 302)"'
    assert said_for(flight("2027-01-09"))["suggestion_description"].endswith("on Fri 8 Jan at 10:00")
    assert said_for(flight(NOW - timedelta(hours=1))) is None and said_for(flight("")) is None
    for summary in ("Lunch", "Watch Top Gun", "Wine flights tasting", "Call Ana about the flight"):
        assert errands.detect({"summary": summary}, "gcalendar") == []
    assert errands.detect(flight(NOW, status="cancelled"), "gcalendar") == []
    assert errands.detect(flight(NOW, declined=True), "gcalendar") == []


async def test_dismissing_a_kind_makes_it_rarer(app):
    email, kind, day = ERRANDS[5]
    app.fake.json_replies.append(said(kind, email["id"], day, 0.72))
    rec = await app.proactivity.process_event("gmail", "new_email", email, now=NOW)
    await app.proactivity.act_on_suggestion(rec["notification_id"], "dismiss")
    other = mail("price2", "Pricewise <alerts@pricewise.example>", "Price alert: oak shelf", email["body"].replace("Aeron Lite chair", "oak shelf"))
    app.fake.json_replies.append({**said(kind, "price", None, 0.72), "what": "oak shelf"})
    assert await app.proactivity.process_event("gmail", "new_email", other, now=NOW) is None
