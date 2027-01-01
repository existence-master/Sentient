# 0040. Cards and MCP App pages run in a frame with no way out

- **Status:** Accepted
- **Date:** 2026-12-31

## Context

Issue #190 asks for interactive cards in the chat: ones the assistant writes itself, and the pages MCP servers send for
their results. Both are programs nobody checked. The assistant may write a card right after reading a web page that
tells it what to write, and an MCP server is another company's software. The window they appear in can reach the engine's
API, which can read mail and run commands.

The window's own rules (its content security policy) allow no inline scripts, and a page given to a frame as text
inherits those rules, so such a page can't run at all without loosening them for the whole window.

## Decision

- Every card runs in a frame that loads an **empty page from the engine**, `GET /cards/frame`. Its headers give it an
  origin of its own and no network. The window's own policy stays as strict as it was; it only gains the right to show
  frames from this computer. The window hands the page over by message, so the address and the answer hold nothing
  private and need no token.
- **No way out.** No requests, images, forms, pop-ups, WebRTC or storage. The main process stops a frame from going to
  any other address, because an address can carry what the card knows. A link opens only after the user has seen it.
  Chromium ignores the CSP rule for WebRTC, so a card could still have sent data to a STUN server; the
  `Connection-Allowlist` header stops that, measured in the Electron we ship. Check it again with a new Electron version.
- An MCP App may name web addresses it needs. Those are opened for its frame only, and never this computer or the home
  network.
- An MCP App's page may call only **look-ups of its own server**. Everything else goes through the assistant, where the
  usual questions are asked, and so does a look-up the user wants to be asked about. It can't write in the chat or the
  message box.
- `show_card` **waits for the window to run the card** and gives script errors back to the model, so it can fix them before
  the user sees a broken card.
- Diagrams (Mermaid) are drawn by the window and shown as an image, which can't run or load anything.

## Consequences

- A card can't use a chart library from the internet or fetch live data. The assistant puts the data into the card.
- MCP App pages that book, send or change something from their own buttons don't work there; the user asks Sentient.
- Cards show only in the window. In other channels the tool says so and the assistant answers with text.
- The app is larger by Mermaid, which loads only when a chat has a diagram.
