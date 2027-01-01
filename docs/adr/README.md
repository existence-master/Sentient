# Architecture decision records

Short records of the decisions that shape Sentient: what we decided, why, and what it costs. Read these before
proposing a change to one of them.

| # | Decision | Status | Date |
|---|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted | 2026-09-12 |
| [0002](0002-desktop-app-with-local-engine.md) | Ship a desktop app that runs a local engine | Accepted | 2026-09-15 |
| [0003](0003-single-sqlite-database.md) | Keep all state in one SQLite file | Accepted | 2026-09-12 |
| [0004](0004-model-roles-through-litellm.md) | Let the user pick a model for every job | Accepted | 2026-09-12 |
| [0005](0005-secrets-in-os-keychain.md) | Keep secrets in the OS keychain and never require a .env | Accepted | 2026-09-12 |
| [0006](0006-contract-first-api.md) | Define the desktop and engine contract first | Accepted | 2026-09-15 |
| [0007](0007-one-agent-loop.md) | Use one agent loop for every surface | Accepted | 2026-09-15 |
| [0008](0008-effective-risk-and-approvals.md) | Decide approvals by each call's effective risk | Accepted | 2026-09-15 |
| [0009](0009-memory-pushed-into-the-prompt.md) | Push memory into every turn and consolidate it nightly | Accepted | 2026-09-15 |
| [0010](0010-self-evolution-with-human-review.md) | Let Sentient write its own skills, with human review (amended: skill checks, #386) | Accepted | 2026-09-12 |
| [0011](0011-device-node-protocol.md) | Connect devices with a small JSON protocol over WebSockets | Accepted | 2026-09-15 |
| [0012](0012-code-execution-sandbox.md) | Run model-written code in a sandbox that calls tools | Accepted | 2026-09-15 |
| [0013](0013-push-before-poll.md) | Prefer change feeds and scripts over model calls | Accepted | 2026-09-15 |
| [0014](0014-github-flow-and-no-secrets-ci.md) | Use GitHub flow with CI that needs no secrets | Accepted | 2026-10-08 |
| [0015](0015-archive-v2-on-a-branch.md) | Archive v2 on a branch instead of keeping it in main | Accepted | 2026-10-08 |
| [0016](0016-lasting-approval-rules.md) | Let people set lasting Allow, Ask or Never rules per app and tool | Accepted | 2026-10-09 |
| [0017](0017-unprompted-work-reads-only.md) | Work nobody asked for can only read | Accepted | 2026-10-09 |
| [0018](0018-untrusted-content-gates-sending.md) | Ask before sending anything once untrusted content is in play | Accepted | 2026-10-09 |
| [0019](0019-host-terminal.md) | Run commands on the host only when turned on, in allowed folders, with approval | Accepted | 2026-10-09 |
| [0020](0020-whatsapp-web-bridge.md) | Link WhatsApp as a device with an in-process WhatsApp Web bridge | Accepted | 2026-10-09 |
| [0021](0021-hold-untrusted-memories-for-review.md) | Hold memories from untrusted sources for the user's review | Accepted | 2026-10-10 |
| [0022](0022-claude-through-your-own-claude-code.md) | Let chats use Claude through the user's own Claude Code, off by default | Accepted | 2026-10-10 |
| [0023](0023-mark-outside-content-in-prompts.md) | Mark outside content in prompts so the model reads it as data | Accepted | 2026-10-11 |
| [0024](0024-second-look-at-outgoing-actions.md) | Take a second look at outgoing actions before they run | Accepted | 2026-10-13 |
| [0025](0025-folders-are-the-users-own-clippings-are-not.md) | Folders the user adds are their own content; web pages clipped into them are not | Accepted | 2026-10-14 |
| [0026](0026-undo-windows-and-reversible-defaults.md) | Hold sends in an undo window and prefer the trash | Accepted | 2026-10-14 |
| [0027](0027-vet-skills-and-mcp-tools-from-outside.md) | Check skills and MCP tools from outside before the model sees them | Accepted | 2026-10-15 |
| [0028](0028-quick-home-commands-are-their-own-yes.md) | Let a quick light command count as its own yes, and make opening the home always ask | Accepted | 2026-10-15 |
| [0029](0029-group-chats-and-trusting-a-chat-again.md) | Treat other people in a group chat as outside content, and let the user trust a chat again | Accepted | 2026-10-15 |
| [0030](0030-numbered-migration-files.md) | Change the database shape through numbered migration files | Accepted | 2026-10-17 |
| [0031](0031-recipients-first-and-a-tool-less-reader.md) | Fix where a message goes before reading what it says, and read outside documents with a tool-less reader | Accepted | 2026-10-17 |
| [0032](0032-claude-code-for-everything-as-an-opt-in.md) | Let people opt in to using their own Claude Code for everything | Accepted | 2026-10-17 |
| [0033](0033-tasks-by-email.md) | Take tasks by email only from allowed real addresses, and treat the email as outside content | Accepted | 2026-10-18 |
| [0034](0034-serve-sentient-to-other-agents-over-mcp.md) | Serve Sentient itself to other agents over MCP, off by default and read-mostly | Accepted | 2026-10-21 |
| [0035](0035-skills-hub-installs-into-review-and-pins-versions.md) | Install skills from the hub into review, check them first, and pin the exact version | Accepted | 2026-10-23 |
| [0036](0036-card-and-id-numbers-always-ask.md) | Always ask before a card, bank or ID number leaves | Accepted | 2026-12-27 |
| [0037](0037-speech-in-a-separate-program.md) | Run speech in a separate program, downloaded as a pack | Accepted | 2026-12-29 |
| [0038](0038-tasks-shown-once-in-the-browser.md) | Repeat a task the user showed from its recorded steps, and stop before anything that can't be undone | Accepted | 2026-12-29 |
| [0039](0039-meeting-notes-keep-text-not-sound.md) | Meeting notes keep the text, never the sound | Accepted | 2026-12-31 |
| [0040](0040-cards-run-in-a-frame-with-no-way-out.md) | Cards and MCP App pages run in a frame with no way out | Accepted | 2026-12-31 |
| [0041](0041-undo-copies-never-outlive-a-delete.md) | Copies kept to undo a dream never outlive a delete | Accepted | 2026-12-31 |

## Adding a record

1. Copy [0000-template.md](0000-template.md) to the next number, for example `0016-short-title.md`.
2. Fill in context, decision, consequences and alternatives. Keep it to one page.
3. Add it to the table above and open a pull request. Discussion happens in review.

Records are never deleted. To change a decision, add a new record and mark the old one
"Superseded by ADR NNNN".
