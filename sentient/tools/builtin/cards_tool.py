"""``show_card``: a small interactive card in the chat (#190)."""

from __future__ import annotations

from sentient.cards import MAX_CARD_CHARS, NOT_LOOKED_AT
from sentient.tools.base import Risk, ToolContext, ToolPlugin, tool


@tool("show_card", risk=Risk.read, internal=True)
async def show_card(ctx: ToolContext, title: str, html: str) -> dict:
    """Show a small interactive card in the chat, such as a chart, a calculator or a quiz. `html` is the inside of a page
    with its own <style> and <script>, all in one piece: it has no internet, so draw with SVG or canvas and load nothing.
    The answer says whether it worked; if not, fix the html and call it again."""
    app = ctx.extra.get("app")
    if ctx.channel != "desktop" or not ctx.session_id or not ctx.call_id or app is None:
        return {"error": "Cards only show in a chat in the Sentient window. Answer with text instead."}
    if not html.strip():
        return {"error": "The card is empty."}
    if len(html) > MAX_CARD_CHARS:
        return {"error": f"The card is too long: at most {MAX_CARD_CHARS:,} characters."}
    errors = await app.cards.wait(ctx.call_id)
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
