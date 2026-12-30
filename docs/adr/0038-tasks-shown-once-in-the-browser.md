# 0038. Repeat a task the user showed from its recorded steps

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

Small local models are poor at finding their way through a website from a description, and good at calling one tool with
the right values. A user can show a task once in less time than it takes to describe it (issue #166). A recording sees
everything the user types, so it could keep a password. A replay clicks without looking, so it could buy something.

## Decision

- **The user shows it in a window Sentient opened for that**, started and ended by them. The steps stay in memory until
  they save them, and become a skill that waits for review like any other.
- **The recorder runs in an isolated world of the page** through the DevTools protocol. The site can't see it or call
  it, and only real input counts, so a page can't add a step.
- **Secrets don't leave the page.** The recorder's script reports that a password, card, code or ID field was used, never
  what was typed, and the same for every field of a form that asks for a password. The engine checks again and also
  drops card and ID numbers typed into ordinary fields. A sign-in becomes a note that the user signs in.
- **Replaying needs no model.** Steps find their element by role and name, the way the browser tools show a page, and go
  through the same service as those tools, so site lists and refusals apply. What was typed or chosen is an input.
- **A replay never buys, sends, posts or deletes.** It stops before such a step and names the ordinary tool for it, so the
  approval card shows the page as it is now, not as it was when it was recorded. Turning off `browser.confirm_purchases`
  turns this off too, as it does for the ordinary browser tools.
- **When the page changed it stops** and hands the page to the model, which does that step and lets the replay go on.
  It never guesses between two elements that look the same.

## Consequences

- One approval for the whole replay is not offered, so a task that ends in an order still asks for the order.
- Frames from other sites, file pickers, dragging and drawing can't be recorded. The app says so for the first two.
- What the user typed (a city, a name) is in the skill's folder as an example, and the model sees it when it reads
  the skill. The app and the privacy page say so.

## Alternatives considered

- **Record coordinates or CSS paths.** They break with the next redesign and can't be shown to the user for review.
- **Playwright's own recorder.** It writes code for developers, keeps every typed value and shows its tools in the window.
- **Let the model write the steps from a video or a list of clicks.** Slower and less reliable, above all on a local model.
