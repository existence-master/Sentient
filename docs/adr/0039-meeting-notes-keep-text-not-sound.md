# 0039. Meeting notes keep the text, never the sound

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Most commitments are made in calls (#160). A bot that joins the call is unwelcome and works with few apps. Recording on
the computer works with every app, but it captures other people, who did not choose Sentient, and a folder of call
recordings is about the most sensitive thing a computer can hold.

## Decision

- **Two streams, no bot.** The microphone is "You" and the sound the computer plays is "Others". That says who spoke
  without comparing voices, so no voice print of anybody is made.
- **Sound lives in memory only.** It becomes text within seconds, is forgotten, and is never written to disk, not even
  for a retry. If the engine stops, the text so far is kept and the rest is lost.
- **Speech always becomes text on this computer**, also when voice chats use a cloud service: the others on the call
  agreed to nothing. The text goes to the user's `primary` model for the notes, and the dialog says which one and
  whether it runs here.
- **Every recording starts with a press.** No automatic start, no calendar trigger. The dialog reminds the user to tell
  the others. A bar on every page and the microphone indicator show it, and either ends it. A client that goes silent
  ends it too.
- **The notes are checked in code.** Items that share too few words with the transcript are dropped; names and dates
  nobody said are emptied.
- **What was said is outside content** ([ADR 0018](0018-untrusted-content-gates-sending.md)). The tools that read
  meetings mark their results, and a task made from an action item is treated like one another app asked for.

## Consequences

- No playback: a wrong line can't be checked against the sound.
- "Others" is one voice, however many people are on the call.
- The desktop captures the computer's sound on Windows only; Electron offers it there without extra helpers. macOS needs a
  small ScreenCaptureKit helper, and Linux a PipeWire one.

## Alternatives considered

- **Keep the sound for some days.** Better retries and playback, but it makes the risk above real for everyone.
- **Tell speakers apart by voice.** Another large model, and voice prints of people who never agreed.
- **A bot in the call.** Works from the cloud only, one integration per app.
