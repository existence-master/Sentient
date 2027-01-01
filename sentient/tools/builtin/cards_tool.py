"""``show_card``: a small interactive card in the chat (#190)."""

from __future__ import annotations

import re

from sentient.cards import MAX_CARD_CHARS, NOT_LOOKED_AT
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool

# a small model draws a flowchart as a card, badly; the window draws a mermaid block well
_DIAGRAM = re.compile(r"flow\s*-?chart|\bdiagram\b|mind\s*-?map|org\w*[\s-]chart|\bgantt\b|mermaid", re.I)
_TO_USE = re.compile(r"<(?:input|button|select|textarea|canvas)\b|\bon(?:click|input|change)\b|addEventListener", re.I)
_AS_MERMAID = (
    "This is a diagram, not a card. Don't call a tool for it. Write it in your answer as a code block, like this:\n"
    "```mermaid\nflowchart TD\n  A[Boil water] --> B[Add tea]\n  B --> C[Pour]\n```"
)


@tool("show_card", risk=Risk.read, internal=True)
async def show_card(ctx: ToolContext, title: str, html: str) -> dict:
    """Show a small interactive card in the chat, such as a chart, a calculator or a quiz. Not for diagrams and
    flowcharts: write those as a ```mermaid code block in your answer. `html` is the inside of a page
    with its own <style> and <script>, all in one piece: it has no internet, so draw with SVG or canvas and load nothing.
    To fit the window, set no page background and use var(--fg), var(--muted), var(--accent), var(--surface) and
    var(--border) for colours. The answer says whether it worked; if not, fix the html and call it again."""
    app = ctx.extra.get("app")
    if ctx.channel != "desktop" or not ctx.session_id or not ctx.call_id or app is None:
        return {"error": "Cards only show in a chat in the Sentient window. Answer with text instead."}
    if not html.strip():
        return {"error": "The card is empty."}
    if _DIAGRAM.search(f"{title} {html if 'mermaid' in html else ''}".replace("_", " ")) and not _TO_USE.search(html):
        return {"error": _AS_MERMAID}
    if len(html) > MAX_CARD_CHARS:
        return {"error": f"The card is too long: at most {MAX_CARD_CHARS:,} characters."}
    errors = await app.cards.wait(ctx.session_id, ctx.call_id)
    if errors is None:
        return {"shown": True, "note": NOT_LOOKED_AT}
    if errors:
        return {"error": "The card had errors, so the user doesn't see it: " + " | ".join(errors)}
    return {"shown": True}


class CardsPlugin(ToolPlugin):
    id = "cards"
    display_name = "Cards"
    description = "Show small interactive cards in the chat: charts, calculators, quizzes, comparisons."
    category = "core"
    icon = "IconLayoutCards"
    selection_hint = "an interactive card, chart, calculator, quiz, slider or visual comparison to look at or play with"
    tools = [show_card]


PLUGIN = CardsPlugin()
