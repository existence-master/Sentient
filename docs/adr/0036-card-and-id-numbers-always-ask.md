# 0036. Always ask before a card, bank or ID number leaves

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

The browser tools never type into password, card or ID fields, but an email, a chat message, a calendar invite or a
connected app's change could carry a card number without anyone noticing: under approvals mode "off", an Allow rule,
"Allow for this chat" or a grant ([ADR 0016](0016-lasting-approval-rules.md)) it went out without a question, and
when a card was shown it did not point the number out. A number like that can't be taken back once sent. The check
must be code, not a model ([ADR 0008](0008-effective-risk-and-approvals.md)), and it must be right nearly every
time: a question about every order number would teach people to press Allow.

## Decision

- **One module recognises the numbers** (`sentient/tools/sensitive.py`), for the browser and for sending: cards,
  IBANs, Aadhaar and PAN (India), US Social Security numbers and passports. A kind with a checksum must pass it; one
  without needs its own shape or its name right before it. Bare numbers that are usually something else (12 digits,
  17 to 19 digits, 9 digits) need grouping or a name.
- **A word can add a finding, never remove one.** A number the check recognises asks even when the text calls it an
  "order number", a prefix is glued to it (`ORD-4242...`) or the argument is named `chat_id`: a model or an injected
  instruction chooses those words. When only the look says so, the card says it that way: "This looks like a card
  number ending 4242."
- **Every call that can send data out** (`rules.sends_out`, the test ADR 0018 and 0024 use) is checked over all its
  text arguments. A match asks, whatever the mode, Allow rules, "Allow for this chat" or grants say, and offers only
  "Allow once" and "Deny". It uses the warning of [ADR 0024](0024-second-look-at-outgoing-actions.md), so every
  surface already shows it: "This includes a card number ending 4242." Tasks pause and ask, helpers hold the call,
  scripts are refused, and a call approved from a suggestion asks once more. This adds one item to ADR 0016's list of
  what still asks with approvals "off".
- **It asks even when the user typed the number**, once per message. A yes sends the text unchanged.
- **The user's own paired chat counts as sending.** What nobody can be asked about (an approval message, an undo
  message, a delivered notification) shows the number masked there; the app has the full text.
- **Asking writes no new copy.** A finding holds the last four characters only; the question, the kept answer, logs
  and notifications are built from that. The chat or task itself keeps the call's text, as it always has.
- **Planned, not active yet: values in Sentient's keychain are refused**, with no way to allow it. Every path already
  refuses when `sensitive.holds_saved_secret` says so, but it always says no until the register of known secrets
  exists (#178, PR #561).

## Consequences

A card number can't leave through a tool call unnoticed, whatever was allowed before. People who often send such
numbers get one question each time, and no setting turns it off. Some false alarms remain. About 1 in 35 random
16-digit numbers look exactly like a card number, and 1 in 11 random 12-digit numbers written 4-4-4 pass the Aadhaar
check; any number written 3-2-4 with dashes looks like a Social Security number. Each costs one extra
question. An app whose own chat id happens to pass the card check asks on every message to that chat. Not covered: the contents of attached files and forwarded
emails, a number split over several arguments or spelled out, a chat reply the model writes, bank account numbers
that aren't IBANs, and passwords Sentient doesn't keep.

**Update, 2026-12-29 (#600):** typing into a web page is checked like sending, whether or not the form is submitted,
because the page's scripts can read a field as it is filled. The browser still refuses card numbers and password, card
and ID fields outright, without a question first. Not covered there: a number pressed one key at a time, or split over
several fields.

## Alternatives considered

Refusing outright, as some assistants do: people do need to send their IBAN or passport number, and they can see it.
Leaving out numbers the text calls an order or tracking number (built first, then removed): anyone who can choose the
words could switch the check off. A setting to turn it off: it would be the first thing an attacker asks for. Any number that passes a card check: one
in ten of all long numbers does. Letting a model judge: slower, not repeatable, and it would have to read the number.
