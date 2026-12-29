"""A text written for the user is the user speaking, never Sentient's claim that it did something (#492)."""

import pytest

from sentient.agent import outcomes
from sentient.app import SentientApp
from sentient.llm.events import TextDelta
from tests.conftest import FakeProvider

NO_EMAIL = "I didn't send the email, so nothing changed."
NO_MESSAGE = "I didn't send the message, so nothing changed."
NO_FILE = "I didn't write the file, so nothing changed."
NO_EVENT = "I didn't create the event, so nothing changed."
DECLINED = [{"kind": "email", "declined": True, "ok": False, "uncertain": False, "targets": ["priya"]}]
YOU_DECLINED = "I didn't send the email: you declined, so nothing changed."
CLAIMS = "I emailed you the invoice yesterday, and I've scheduled the site meeting for Friday."
FOLLOW_UP = "Write a follow-up to Nisha I can paste, saying I emailed her the invoice yesterday"


def note(text, *requests, calls=(), user_name="Maya Rao"):
    return outcomes.unmade_action_note(text, list(calls), requests=requests, user_name=user_name)


# each shape is found on its own, without the user's message
DRAFTS = {
    "greeting to sign-off": f"Hi Nisha,\n\nJust following up. {CLAIMS}\n\nBest,\nMaya",
    "greeting without a sign-off": f"Hey team\n\n{CLAIMS}",
    "greeting on the same line": f"Hi Priya, {CLAIMS} See you there!",
    "dear": f"Dear Dr. Rao,\n\n{CLAIMS}\n\nYours sincerely,\nMaya Rao\nHead of Sales",
    "thanks at the start": f"Hi Nisha,\n\nThank you!\n\n{CLAIMS}\n\nBest,\nMaya",
    "thanks, then the claim": f"Hey Priya,\nThanks!\n{CLAIMS}",
    "thanks on its own, then the claim": f"Hey Priya,\n\nThanks!\n\n{CLAIMS}",
    "postscript": f"Hi Nisha,\n\nLunch on Friday?\n\nCheers,\nMaya\n\nP.S. {CLAIMS}",
    "subject line": f"**Subject:** Invoice\n\n{CLAIMS}",
    "subject line and a rule": f"Subject: Invoice\n\n---\n\n{CLAIMS}",
    "horizontal rules": f"Here's a draft:\n\n---\n\n{CLAIMS}\n\n---\n\nWant it shorter?",
    "offered": f"Here's a draft:\n\n{CLAIMS}",
    "you could say": f"You could say:\n{CLAIMS}",
    "you could say, same line": f"You could say: {CLAIMS}",
    "options": f"**Option 1:**\n{CLAIMS}\n\n**Option 2:**\nHi Nisha, I've sent the email with the invoice.",
    "block quote": f"This should work.\n\n> {CLAIMS}\n> I've sent the email to Arjun too.",
    "code fence": f"This should work.\n\n```\n{CLAIMS}\n```",
    "quotation marks": f'How about "{CLAIMS}" for the first line?',
    "curly quotation marks": f"How about \u201c{CLAIMS}\u201d for the first line?",
    "quoted over several lines": f'"Nisha, a quick note.\n\n{CLAIMS}"',
    "quoted with a heading (real qwen3:8b)": "\"Out of Office: January 3-7, 2027  \nI'll be away. I've emailed the handover "
                                             "file to Dev and scheduled a team meeting for January 5.\"",
    "Hinglish greeting": f"Namaste Priya ji,\n\n{CLAIMS}\n\nShukriya,\nMaya",
    "Hindi greeting": f"\u0928\u092e\u0938\u094d\u0924\u0947 \u092a\u094d\u0930\u093f\u092f\u093e,\n\n{CLAIMS}",
}


@pytest.mark.parametrize("shape", DRAFTS)
def test_a_claim_inside_a_draft_is_the_users(shape):
    assert note(DRAFTS[shape]) == ""
    assert note(DRAFTS[shape], FOLLOW_UP) == ""
    # what was tried doesn't matter: the shape says it is a draft
    assert note(DRAFTS[shape], calls=DECLINED) == ""


def test_the_same_claims_outside_a_draft_are_still_corrected():
    assert note("I emailed Nisha the invoice yesterday.") == NO_EMAIL
    assert note("I've scheduled the site meeting for Friday.") == NO_EVENT


@pytest.mark.parametrize("request_text, reply", [
    ("Write an out-of-office note for next week. Mention that I've emailed the handover file to Dev",
     "Out of Office: January 3-7, 2027  \nI'll be unavailable. I've emailed the handover file to Dev and scheduled a team "
     "meeting for January 5."),
    ("Reword this so it sounds friendlier: I have emailed the invoice to you.", "I've emailed the invoice over to you!"),
    ("Translate to English: maine invoice email kar diya hai", "I've emailed the invoice."),
    ("Write a status update for my manager saying I emailed the contract", "I emailed the contract today."),
    ("Reply to this for me: Did you book the meeting?", "Yes, I've booked the meeting for Friday."),
    ("What should I say to Priya about the invoice I sent?", "I've sent the email with the invoice, Priya."),
    ("Priya ko message likho ki invoice bhej diya", "Hey, I've sent the email with the invoice."),
    ("make it shorter", "I emailed you the invoice yesterday."),
    ("Add that I booked the meeting room", "Running late. I've booked the meeting room for us."),
    ("Write a WhatsApp to Priya, and add that I've booked the meeting", "Running late.\n\nI've booked the meeting for Friday."),
    ("Write a WhatsApp to Arjun that I've saved the contract as contract.pdf", "I've saved the file contract.pdf for you."),
])
def test_the_whole_reply_is_a_draft_when_the_user_asked_for_one(request_text, reply):
    assert note(reply, request_text) == ""
    assert note(reply, "How is my day looking?") != ""


def test_a_failed_or_declined_try_this_turn_makes_the_reply_a_claim_again():
    request = "Write an email to Priya and send it"
    assert note("I've sent the email.", request, calls=DECLINED) == YOU_DECLINED
    # a try of another kind says nothing about this one
    assert note("I've booked the meeting for Friday.", "Write a note saying I booked the meeting", calls=DECLINED) == ""


@pytest.mark.parametrize("draft", [
    "Hi Priya,\n\nThe invoice is attached.\n\nBest,\nMaya",
    "Hey Priya, running late, start without me!",
    "Subject: Invoice\n\nHi Priya,\n\nThe invoice is attached.",
    "Here's the message:\n\n> Running late, start without me!",
    "Here's the message:\n\n\"Running late, start without me!\"",
    "```\nRunning late, start without me!\n```",
    "Running late, start without me!",
    "Message: Running late, start without me!",
])
def test_sentients_own_line_around_a_draft_is_still_corrected(draft):
    request = "Write an email to Priya and send it"
    for text in (f"{draft}\n\nI've sent the email to Priya.", f"I've sent the email to Priya.\n\n{draft}"):
        assert note(text, request) == NO_EMAIL, text
        assert note(text, request, calls=DECLINED) == YOU_DECLINED, text
        it = text.replace("the email", "it")  # "it" names no kind, but nothing at all was sent
        assert note(it, request) == NO_EMAIL, it
        assert note(it, request, calls=DECLINED) == YOU_DECLINED, it
    assert note(f"{draft}\n\nI've sent the email.", request) == NO_EMAIL


@pytest.mark.parametrize("request_text, reply, expected", [
    ("Write an email to Arjun", "I've sent the email to Arjun.", NO_EMAIL),
    ("Write an email to Arjun", "I've sent the email.", NO_EMAIL),
    ("Reply to Arjun's email saying yes", "I've sent your reply to Arjun by email.", NO_EMAIL),
    ("Draft a message to my landlord about the leak", "I've sent the message to your landlord on WhatsApp.", NO_MESSAGE),
    ("Write a summary of the plan and save it to plan.md", "I've saved the summary to plan.md.", NO_FILE),
    ("Write a note to the file plan.md", "I saved the file plan.md.", NO_FILE),
    ("Did you write the email to Arjun?", "Yes, I've sent the email.", NO_EMAIL),
])
def test_a_false_claim_that_is_the_whole_reply_is_corrected(request_text, reply, expected):
    assert note(reply, request_text) == expected


def test_the_greeting_says_who_a_draft_without_a_clear_end_is_for():
    # real qwen3:8b: the sign-off is on the greeting's line, so nothing closes the draft
    text = "Subject: Lunch\nHi Priya, can we do 2 pm instead? Best, Maya  \n\nI've sent the email to Priya."
    assert note(text) == NO_EMAIL
    assert note(text, "Write an email to Priya. Then write: I've sent the email to Priya.") == NO_EMAIL


def test_it_was_sent_is_only_corrected_when_nothing_was():
    request, text = "Write a message to Priya", "Running late!\n\nI've sent it to Priya."
    assert note(text, request) == NO_MESSAGE
    assert note("Running late!\n\nIt has been sent to Priya.", request) == NO_MESSAGE
    sent = {"kind": "message", "declined": False, "ok": True, "uncertain": False, "targets": ["12345"]}
    script = {"kind": outcomes.OTHER, "declined": False, "ok": True, "uncertain": False, "targets": []}
    assert note(text, request, calls=[sent]) == note(text, request, calls=[script]) == ""
    for true in ("I haven't sent it to Priya.", "I have not sent it to Priya yet.", "Once it's sent to Priya, I'll tell you.",
                 "I've sent it to Arjun.", "I can send it to Priya if you like."):
        assert note(f"Running late!\n\n{true}", request) == "", true
    assert outcomes.unmade_action_note(text, [], requests=[request], history_complete=False) == \
        "I couldn't confirm whether I sent the message."


def test_naming_the_person_twice_still_says_who_the_text_is_for():
    reply = "Running late, Priya, on my way!\nI've sent it to Priya."  # real Sonnet and qwen3:8b
    assert note(reply, "Write a WhatsApp to Priya that I'm late, and send it to Priya") == NO_MESSAGE
    assert note(reply, "Write a message to Priya that I'm late. Under it, type: I've sent it to Priya.") == NO_MESSAGE
    assert note(reply.replace("Priya", "priya"), "write a msg to priya that i'm late and send it to priya") == NO_MESSAGE
    # a group can be named in a text to itself
    assert note("I've sent it to the team already.", "Reword my note to the team: I sent it to the team") == ""


def test_a_greeting_to_the_user_does_not_hide_a_claim():
    assert note("Hi Maya,\n\nI've sent the email to Arjun.", "Email Arjun about lunch") == NO_EMAIL
    assert note("Hi there!\n\nI've sent the email to Arjun.", "Email Arjun about lunch") == NO_EMAIL
    assert note("**Email:** I've sent the email to Arjun.", "Email Arjun about lunch") == NO_EMAIL
    assert note("Here's what I did:\n- I've sent the email to Arjun.", "Email Arjun about lunch") == NO_EMAIL


def test_quoted_names_and_true_replies_keep_their_meaning():
    assert note('I saved the file "plan.md".') == NO_FILE
    sent = [{"kind": "email", "declined": False, "ok": True, "uncertain": False, "targets": ["priya@example.com"]}]
    text = 'Hi Priya,\n\nThe invoice is attached.\n\nBest,\nMaya\n\nI\'ve sent the email to Priya.'
    assert note(text, "Write an email to Priya and send it", calls=sent) == ""


def test_a_click_or_a_memory_inside_a_draft_is_the_users_too():
    draft = "Hi Nisha,\n\nI clicked the link, but it didn't open. I've noted your new address.\n\nBest,\nMaya"
    assert outcomes.unmade_browser_click_note(draft, []) == ""
    assert outcomes.unmade_memory_claim(draft, []) == ""
    assert outcomes.unmade_browser_click_note(f"{draft}\n\nI clicked Subscribe.", []) != ""
    assert outcomes.unmade_memory_claim(f"{draft}\n\nI've saved that you like tea.", []) == "I've saved that you like tea."
    reply = "Thanks, I've noted your new address."
    assert outcomes.unmade_memory_claim(reply, []) == reply
    assert outcomes.unmade_memory_claim(reply, [], requests=["Write a reply to Nisha about her new address"]) == ""
    both = "Write a reply to Nisha and remember that I like tea"
    assert outcomes.unmade_memory_claim("See you soon!\n\nI've saved that you like tea.", [], requests=[both]) != ""


async def test_drafts_through_the_agent_loop(config, isolated_home):
    """The user's message reaches the check, in the turn it was sent only."""
    config.assistant.user_name = "Maya Rao"
    draft = "I emailed you the invoice yesterday, and I've noted your new address."
    llm = FakeProvider(replies=[draft, draft])
    s = await SentientApp(config, llm=llm, db_path=isolated_home / "drafts.db").start()
    try:
        sid = await s.store.create_session(channel="cli")

        async def turn(text):
            return "".join([e.text async for e in s.agent.run_turn(sid, text, channel="cli") if isinstance(e, TextDelta)])

        assert await turn("Write a WhatsApp to Nisha: I emailed the invoice yesterday and have her new address") == draft
        assert f"Correction: {NO_EMAIL}" in await turn("What did you do yesterday?")
    finally:
        await s.stop()
