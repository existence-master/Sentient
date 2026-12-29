"""Card, bank and ID numbers in text (#575): each kind is found and masked, and the look-alikes never are."""

from __future__ import annotations

import random
import re
import time
import uuid

import pytest

from sentient.agent import preview
from sentient.agent import second_look as sl
from sentient.browser import safety
from sentient.tools import sensitive as s
from sentient.tools.base import Risk, ToolContext, describe_call, tool

CARD = "4242 4242 4242 4242"  # a payment provider's public test number, like every card number here
IBAN = "GB82 WEST 1234 5698 7654 32"  # the example in the IBAN standard
AADHAAR = "2341 2341 2346"  # made up to pass the checksum


def _kinds(text: str) -> list[str]:
    return [f.kind for f in s.find(text)]


@pytest.mark.parametrize(("text", "kind", "ending"), [
    (f"My card is {CARD}, thanks", s.CARD, "4242"),
    ("4242424242424242", s.CARD, "4242"),
    ("pay with 5555-5555-5555-4444", s.CARD, "4444"),
    ("amex 3782 822463 10005", s.CARD, "0005"),
    ("371449635398431", s.CARD, "8431"),
    ("Diners 3056 930902 5904", s.CARD, "5904"),
    ("6011 1111 1111 1117", s.CARD, "1117"),
    ("JCB 3530111333300000", s.CARD, "0000"),
    (f"{CARD} 12/28 123", s.CARD, "4242"),
    (f"{CARD} 123", s.CARD, "4242"),
    (f"expires 2028 {CARD}", s.CARD, "4242"),
    ("https://shop.example/pay?n=4242+4242+4242+4242", s.CARD, "4242"),
    ("4242\u00a04242\u20094242\u202f4242", s.CARD, "4242"),
    ("4242\u200b4242\u200b4242\u200b4242", s.CARD, "4242"),
    ("4242&nbsp;4242&nbsp;4242&nbsp;4242", s.CARD, "4242"),
    ("\uff14\uff12\uff14\uff12 4242 4242 4242", s.CARD, "4242"),
    (f"order number: {CARD}", s.CARD, "4242"),  # written like a card: what the text calls it doesn't matter
    ("my card for order number 4242424242424242", s.CARD, "4242"),
    # no word, prefix or punctuation next to it switches the check off
    ("Order number: 4242424242424242", s.CARD, "4242"),
    ("tracking: 4242424242424242", s.CARD, "4242"),
    ("invoice no. #4242424242424242", s.CARD, "4242"),
    ("this is not a card number, just a phone number: 4242424242424242", s.CARD, "4242"),
    ("Order ORD-4242424242424242", s.CARD, "4242"),
    ("msg_4242424242424242", s.CARD, "4242"),
    ("ref4242424242424242x", s.CARD, "4242"),
    ("1-4242424242424242", s.CARD, "4242"),
    ("sam,4242424242424242,12/28,123", s.CARD, "4242"),
    ("ORD-4242-4242-4242-4242", s.CARD, "4242"),
    ("2028-4242-4242-4242-4242-123", s.CARD, "4242"),
    ("order number GB82WEST12345698765432", s.IBAN, "5432"),
    ("tracking number 2341 2341 2346", s.AADHAAR, "2346"),
    ("phone: 2341 2341 2346", s.AADHAAR, "2346"),
    ("order no. 123-45-6789", s.SSN, "6789"),
    ("phone 123-45-6789", s.SSN, "6789"),
    ("coupon code ABCPE1234F", s.PAN, "234F"),
    (f"IBAN {IBAN}", s.IBAN, "5432"),
    ("send it to DE89370400440532013000 please", s.IBAN, "3000"),
    ("de89 3704 0044 0532 0130 00 from Sam", s.IBAN, "3000"),
    (f"here it is: {AADHAAR}", s.AADHAAR, "2346"),
    ("Aadhaar: 234123412346", s.AADHAAR, "2346"),
    ("my SSN is 123-45-6789", s.SSN, "6789"),
    ("123-45-6789", s.SSN, "6789"),
    ("social security number 123456789", s.SSN, "6789"),
    ('{"ssn": "123 45 6789"}', s.SSN, "6789"),
    ("ABCPE1234F", s.PAN, "234F"),
    ("PAN: AAACB1234C", s.PAN, "234C"),
    ("Pan number: AAACB1234C", s.PAN, "234C"),
    ("Permanent Account Number AAACB1234C", s.PAN, "234C"),
    ("passport number A1234567", s.PASSPORT, "4567"),
    ("Passport No. 123456789", s.PASSPORT, "6789"),
    ("my passport is Z 1234567", s.PASSPORT, "4567"),
])
def test_each_kind_is_found(text, kind, ending):
    assert s.find(text) == [s.Finding(kind, ending)]
    assert ending in s.mask(text) and s.find(s.mask(text)) == []


@pytest.mark.parametrize("text", [
    # order numbers, tracking codes, references
    "Order 112-1234567-1234567", "order #1234567890123456", "Order number: 4242424242424241", "Order ORD-4242424242424241",
    "UPS 1Z999AA10123456784", "FedEx 771234567890", "tracking 9400 1000 0000 0000 0000 00", "tracking: 4242424242424241",
    "USPS 9405511899223197428490", "DHL JD014600003828392837", "UTR 234123412346", "paid, ref 234123412346",
    "tracking number 2341 2341 2347", "AWB 125-12345675", "coupon ABCDE1234F", "SKU-ABCPE1234F-2",
    # phone numbers
    "+91 98765 43210", "919876543210", "call 98765 43210", "+1 (415) 555-0132", "415-555-0132", "+44 20 7946 0958",
    "+49 1512 3456789",
    # dates, times and amounts
    "2026-12-27T14:30:00Z", "20261227143000", "1798381800000", "1798381800000000", "27/12/2026 14:30", "$4,242,424,242,424,242",
    "4242.42 and 4242.42", "INR 12,34,56,789.00", "0.4242424242424242", "my passport expires 20271231", "passport 20271231",
    # ids
    "1234567890123456789", "3f2b8c1e-4242-4242-4242-424242424242", "12345678-1234-1234-1234-123456789012",
    "4242424242424242424242424242424242", "msg_4242424242424241", "356938035643809",
    "commit 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b", "00002341-2341-4346-8242-424242424242",
    # numbers of the right shape that fail their check
    "4242 4242 4242 4241", "5555555555554445", "1234 5678 9012 3456", "GB82 WEST 1234 5698 7654 33", "2341 2341 2347",
    "Aadhaar 234123412347", "1234 1234 1234", "000-12-3456", "666-12-3456", "912-34-5678", "123-00-4567", "123-45-0000",
    "ABCDE1234F", "passport office at 12 High Street", "my social security appointment is on 3 May", "",
])
def test_look_alikes_are_left_alone(text):
    assert _kinds(text) == [] and s.mask(text) == text


def test_random_order_numbers_ids_and_amounts_hardly_ever_match():
    """A fixed seed over the everyday formats. The accepted slip is a 16-digit number that has a card issuer's prefix
    and passes the card check by chance, about 1 in 35, whatever the text calls it."""
    rnd = random.Random(575)

    def digits(n: int) -> str:
        return str(rnd.randint(1, 9)) + "".join(str(rnd.randint(0, 9)) for _ in range(n - 1))

    makers = {
        "uuid": lambda: str(uuid.UUID(int=rnd.getrandbits(128))),
        "amazon": lambda: f"{digits(3)}-{digits(7)}-{digits(7)}",
        "12 digits": lambda: digits(12),
        "13 digits": lambda: digits(13),
        "18 digits": lambda: digits(18),
        "19 digits": lambda: digits(19),
        "20 digits": lambda: digits(20),
        "postal": lambda: "94" + digits(20),
        "phone": lambda: f"+{digits(2)} {digits(5)} {digits(5)}",
        "us phone": lambda: f"{digits(3)}-{digits(3)}-{digits(4)}",
        "hex": lambda: f"{rnd.getrandbits(160):040x}",
        "amount": lambda: f"{rnd.randint(1, 10**9):,}.{rnd.randint(10, 99)}",
    }
    for name, make in makers.items():
        hits = [t for t in (make() for _ in range(3000)) if s.find(f"Hello, about {t} from today.")]
        assert hits == [], name
    for called in ("about", "Order number"):
        assert 0.02 < sum(bool(s.find(f"{called} {digits(16)}")) for _ in range(20000)) / 20000 < 0.04


def test_all_text_arguments_are_read_whatever_they_are_called():
    nested = {"tools": [{"tool_slug": "GMAIL_SEND_EMAIL", "arguments": {"subject": "Hi", "attachments": [f"card {CARD}.pdf"]}}]}
    assert s.find_in(nested) == [s.Finding(s.CARD, "4242")]
    assert s.find_in({"card": 4242424242424242}) == [s.Finding(s.CARD, "4242")]
    assert s.find_in({"passportNumber": "A1234567", "ssn": "123456789"}) == [
        s.Finding(s.PASSPORT, "4567"), s.Finding(s.SSN, "6789")]
    for name in ("chat_id", "messageId", "order_number", "uuid"):
        assert s.find_in({name: "4242424242424242"}) == s.find_in({name: 4242424242424242}) == [s.Finding(s.CARD, "4242")]
    assert s.find_in({"chat_id": 123456789012, "message_id": "1234567890123456789", "ts": "1798381800.123456"}) == []
    assert s.find_in({"national_id": AADHAAR, "chat_id": CARD}) == [s.Finding(s.AADHAAR, "2346"), s.Finding(s.CARD, "4242")]
    assert [f.kind for f in s.find_in({"social_security_id": "123-45-6789", "bank_account_id": IBAN.replace(" ", ""),
                                       "record_id": "987-65-4321"})] == [s.SSN, s.IBAN]
    assert s.find_in({"card_number": 4242424242424242.0}) == [s.Finding(s.CARD, "4242")]
    assert s.mask_in({"n": 4242424242424242.0, "x": 1.5, "y": 2.0}) == {"n": "[card number ending 4242]", "x": 1.5, "y": 2.0}
    for value in (True, None, 1.5, {}, [], {"a": 1}):  # a name is sent too, whatever its value is
        assert s.find_in({"fields": {"4242424242424242": value}}) == [s.Finding(s.CARD, "4242")], value
    assert s.find_in({"ok": True, "n": 4242.4242, "none": None}) == []


def test_nothing_made_from_a_finding_holds_the_number():
    text = f"card {CARD}, {IBAN}, {AADHAAR}, SSN 123-45-6789, PAN ABCPE1234F"
    found = s.find(text)
    assert [f.kind for f in found] == [s.CARD, s.IBAN, s.AADHAAR, s.SSN, s.PAN]
    said = s.warning(found) + repr(found) + s.mask(text)
    assert not re.search(r"\d{5}|\d{4}[ -]\d", said)
    assert s.warning(found[:1]) == "This includes a card number ending 4242. Sentient always asks before sending that."
    assert s.warning(found[:2]).startswith("This includes a card number ending 4242 and a bank account number (IBAN) ending 5432.")
    assert "and 2 more" in s.warning(found) and s.warning([]) == ""
    assert s.mask_in({"body": f"use {CARD}", "ssn": "123456789", "n": 3}) == {
        "body": "use [card number ending 4242]", "ssn": "[US Social Security number ending 6789]", "n": 3}
    assert s.mask_in({"fields": {"4242424242424242": "yes"}, "chat_id": 123456789012}) == {
        "fields": {"[card number ending 4242]": "yes"}, "chat_id": 123456789012}


def test_a_cut_never_goes_through_a_number():
    """Half a number isn't recognised any more, so it must not be left at the end of a shortened text."""
    shown = preview.build("mail_send", {"to": "a@b.co", "subject": "x" * 281 + " 4242424242424242 trailing text"})
    assert "424" not in preview.as_text(shown)
    assert s.shorten(f"{'x' * 281} 4242&#8203;424242424242 trailing text", 300).endswith("...")
    assert "4242424" not in s.shorten("x" * 281 + " 4242\u200b424242424242 trailing text", 300)
    assert s.shorten("a" * 20, 10) == "aaaaaaa..." and s.shorten("short", 10) == "short"


def test_a_number_only_its_argument_names_is_masked_for_a_phone():
    args = {"passport_number": "A1234567", "body": "hi", "recipient_ssn": "123456789"}
    text = preview.as_text(preview.for_phone("mail_send", args, preview.build("mail_send", args)))
    assert "A1234567" not in text and "123456789" not in text


def test_the_card_leaves_room_for_an_order_number():
    end = " Sentient always asks before sending that."
    assert s.warning(s.find("order number 4242424242424242")) == "This looks like a card number ending 4242." + end
    assert s.warning(s.find("my card 4242424242424242")) == "This includes a card number ending 4242." + end
    assert s.warning(s.find(f"order 123-45-6789, {IBAN}")) == (
        "This includes a bank account number (IBAN) ending 5432 and what looks like a US Social Security number ending 6789." + end)


def test_a_named_number_is_masked_wherever_it_stands_again():
    args = {"passport_number": "123456789", "body": "It is 123456789, not 1234567890.", "items": [123456789]}
    label = "[passport number ending 6789]"
    assert s.mask_in(args) == {"passport_number": label, "body": f"It is {label}, not 1234567890.", "items": [label]}


async def test_a_target_is_masked_before_it_is_cut():
    label = "x" * 64 + " 4242424242424242 trailing"
    assert "42424" not in safety.approval_target({"name": label})

    @tool("page_click", risk=Risk.send, describe_fn=lambda args, ctx: {"target": "x" * 40 + label})
    async def page_click(ctx: ToolContext) -> dict:
        """Click."""
        return {}

    assert "42424" not in (await describe_call(page_click, {}, None, Risk.send))["target"]


def test_a_recipient_worked_out_from_headers_is_masked_for_a_phone():
    args = {"message_id": "m1", "body": "Yes"}
    shown = preview.build("gmail_reply", args, to=["4242424242424242@example.com"])
    assert "4242424242" not in str(preview.for_phone("gmail_reply", args, shown))
    assert "4242424242424242" in str(shown)  # the app still shows who it really goes to


def test_a_second_look_never_quotes_part_of_a_number():
    where = sl.Place("Gmail", "x" * 64 + " 4242424242424242 <sender@example.com>", "text", "")
    assert "42424" not in where.describe()
    assert "42424" not in sl.parse_verdict({"match": False, "reason": "x" * 184 + " 4242424242424242 trailing"})[1]


def test_many_postal_and_card_numbers_are_read_quickly():
    text = f"9400 1000 0000 0000 0000 00 {CARD} " * 20000
    started = time.monotonic()
    assert s.find(text) == [s.Finding(s.CARD, "4242")] and time.monotonic() - started < 10


@pytest.mark.parametrize("text", [
    "passport" + " " * 20000 + "!", "passport number is " * 5000, "4242 " * 20000, "4242-" * 20000, "1" * 100000,
    "DE89 " * 20000, "ssn " * 20000, "&" * 50000, "123-45-" * 15000, "ABCPE1234" * 10000,
], ids=lambda text: text[:8].strip())
def test_no_text_can_make_the_check_slow(text):
    """An email from anyone reaches this, and it runs before the question."""
    started = time.monotonic()
    s.find(text)
    assert time.monotonic() - started < 5


def test_many_numbers_in_one_call_are_masked_quickly():
    records = [{"passport_number": f"A{i:07d}"} for i in range(1000)]
    started = time.monotonic()
    assert s.mask_in(records)[7] == {"passport_number": "[passport number ending 0007]"}
    assert time.monotonic() - started < 5


def test_the_browser_keeps_its_own_wider_card_test():
    assert safety.looks_like_card_number is s.looks_like_card_number
    assert safety.looks_like_card_number("4111 1111 1111 1111")
    assert safety.looks_like_card_number("1000000000009")  # 13 digits, Luhn only: refused in a page, no question in a message
    assert s.find("1000000000009") == []
    for label in ("SSN", "Social Security number", "Aadhaar", "Aadhar no", "IBAN", "Passport number", "PAN number"):
        assert safety.sensitive_field({"label": label}) == "bank or ID number", label


def test_long_text_is_read_quickly_and_to_the_end():
    text = "Meeting 12 at 10:30, room 4, budget 1,200. " * 20000 + CARD
    assert s.find(text) == [s.Finding(s.CARD, "4242")]
