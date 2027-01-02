"""Pick which tools to offer the model on a turn.

Small local models degrade when handed dozens of tool schemas: every schema
costs prompt-processing time on a laptop GPU, and choice quality drops. v2
solved this with an extra LLM call per turn (the "Stage 1" router). v3 does it
without an LLM call:

- a few core tools are always offered (clock, memory recall/remember, skills,
  task delegation), and web search with every question;
- every other visible plugin is scored against the user's message by embedding
  similarity to its description and selection hint, plus a keyword boost;
- plugins used recently in the same conversation stay available;
- a few capabilities that embeddings match poorly (browser, code, devices,
  subagents, messaging channels, the terminal) get a boost when trigger phrases appear;
- a tool the user names exactly ("use web_fetch") is always offered, and a
  plugin the user names ("using Composio", "in Notion") comes first;
- the best plugins are added until the tool budget is reached. A plugin with
  more tools than the room left (a large MCP server) offers its best tools,
  scored one by one from their names and descriptions, keeping a server's
  "search/list" and "execute/run" tools together, and leaves room for the
  smaller relevant plugins after it.

Cloud models get a large budget (effectively all tools); local models a small
one. ``chat.tool_selection = "all"`` turns selection off.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

from sentient.tools.rules import brings_untrusted

log = logging.getLogger(__name__)

ALWAYS_TOOLS = (
    "current_datetime",
    "memory_recall",
    "memory_remember",
    "skill_view",
    "create_task_from_prompt",
)
# Offered on every turn too, but only while their app is visible: folder_search exists once the user added folders
# (#176), and their notes may answer anything.
ALWAYS_WHEN_AVAILABLE = ("folder_search",)
# Offered with every question: its answer may have changed since the model was trained, and only the model can tell (#695).
SEARCH_TOOL = "web_search"
# Offered with any tool that reads outside content (email, the web, messages): the tool-less reader that returns only
# the fields asked for (#144, ADR 0031).
READER_TOOL = "read_with_reader"
LOCAL_PREFIXES = ("ollama", "ollama_chat", "lm_studio", "llamafile", "vllm", "hosted_vllm")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "is", "are", "my", "me", "i", "you",
    "it", "this", "that", "what", "whats", "how", "can", "please", "with", "at", "be", "do", "does",
    "there", "now", "right", "your", "from", "about", "tell", "get", "show", "some", "any", "use", "using",
}


# A question, also typed without "?" or an apostrophe ("whats the price of gold"). A request that only starts like one is
# not ("can you do me a favor", "have the report sent", "when you get a minute"): search would take another tool's place.
_ASKS = re.compile(
    r"\?|^\W*(?:(?:hey|hi|hello|ok|okay|so|and|sentient|please|just|(?:can|could|would|will)\s+you|do\s+you\s+know|any\s+idea|"
    r"tell\s+me|let\s+me\s+know|find\s+out|check|i\s+wonder|i(?:\s+want|'d\s+like)\s+to\s+know)\W+)*"
    r"(?:(?:who|what|where|how)s?|whens|whom|whose|when(?!\s+(?:i|we|you)\b)|which|why|is|are|was|were|does|did|has|look\s+up|"
    r"(?:do|have)\s+(?:i|we|they|you|people|any|most|all)|(?:can|will|should)\s+(?!you\b|do\b)|"
    # "do banks open on Sundays", "have mortgage rates changed", never "do the dishes tonight" or "have the report sent"
    r"do\s+(?:the\s+)?(?!this\b)(?:\w+\s+)?\w+s\s+(?!for\b|in\b|on\b|at\b|to\b|with\b|and\b|now\b|today\b|tonight\b|tomorrow\b|please\b)\w+|"
    r"have\s+(?!the\b|my\b|this\b)(?:\w+\s+){0,2}\w+s\s+(?:\w+\s+)?(?:been|gone|\w+e[dn]))\b",
    re.IGNORECASE,
)
# Trigger phrases for capabilities small embedding models match poorly. Keys are tool-name prefixes, so
# the boost applies to whichever plugin registers those tools.
# Other ways to say "email" (#623). They count as that word, not as a trigger: a boost would push out another app the
# same message names ("never delete my emails and never use Slack").
_MAIL = re.compile(r"\b(?:e-?mailed|e-mails?|mailed|inbox|unread|attach(?:ed|ments?)|sent (?:me|us|over))\b")
# Only what money is asked for in: "email Sam that lunch was 50 dollars" is not about exchange rates. Without what reads
# as something else after "in" or "to": "to try", "in PHP", "to Ron", "in real life", "how many won".
_MONEY = (
    "aud", "brl", "cad", "chf", "cny", "czk", "dkk", "eur", "gbp", "hkd", "huf", "idr", "ils", "inr", "isk", "jpy", "krw",
    "mxn", "myr", "nok", "nzd", "pln", "sek", "sgd", "thb", "usd", "zar", "$", "€", "£", "¥", "₹", "₩", "₪",
    "₱", "₺", "฿",
    *(
        f"{country}{name}{end}"
        for countries, name in (
            (("us ", "american ", "australian ", "canadian ", "hong kong ", "new zealand ", "singapore ",
              "aussie ", "kiwi ", "nz ", "united states ", "u.s. "), "dollar"),
            (("british ", "uk "), "pound"), (("indian ",), "rupee"), (("swiss ",), "franc"), (("mexican ", "philippine ", "filipino "), "peso"),
            (("czech ", "danish ", "icelandic ", "norwegian ", "swedish "), "crown"), (("israeli ", "new ", "israeli new "), "shekel"), ((), "euro"), ((), "buck"),
        )
        for country in ("", *countries) for end in ("", "s")
    ),
    "yen", "japanese yen", "yuan", "chinese yuan", "renminbi", "korean won", "south korean won", "brazilian real",
    "brazilian reais", "reais", "czech koruna", "koruna", "danish krone", "danish kroner", "norwegian krone",
    "norwegian kroner", "krone", "kroner", "swedish krona", "swedish kronor", "krona", "kronor", "icelandic króna",
    "icelandic krona", "hungarian forint", "forint", "indonesian rupiah", "rupiah", "malaysian ringgit", "ringgit",
    "polish złoty", "polish zloty", "złoty", "zloty", "romanian leu", "romanian lei", "lei", "thai baht", "baht",
    "turkish lira", "lira", "south african rand", "rand", "sterling", "pound sterling", "pounds sterling", "quid",
    "chinese renminbi", "rmb", "leu", "kronur", "icelandic kronur", "kč", "zł", "元", "円",
    "a$", "au$", "c$", "ca$", "cn¥", "hk$", "jp¥", "mx$", "nz$", "r$", "s$", "sg$", "us$",
)
TOOL_TRIGGERS: dict[str, tuple[str, ...]] = {
    "currency_": (
        "currency", "currencies", "exchange rate", "exchange rates",
        *(f"{before} {money}" for before in ("in", "to", "into", "how many") for money in _MONEY),
    ),
    "browser_": (
        "browser", "website", "web site", "webpage", "web page", "site", "log in", "login", "sign in", "signed in",
        "click", "fill in", "fill out", "form", "checkout", "portal", "url", "http", "https", "www", "book a",
        "add to cart", "online",
    ),
    "document_": (
        "word document", "word file", "docx", "spreadsheet", "excel", "xlsx", "slides", "slide deck", "presentation",
        "powerpoint", "pptx", "pdf", "web page", "html", "report", "document",
    ),
    "execute_code": (
        "code", "script", "python", "calculate", "calculation", "compute", "csv", "excel", "spreadsheet", "json",
        "parse", "convert", "plot", "chart", "statistics", "average", "median", "percentage", "regex", "analyze",
        "analyse", "dataset", "run a program",
    ),
    "show_card": (
        "card", "interactive", "calculator", "quiz", "slider", "widget", "bar chart", "pie chart", "line chart", "flashcard",
    ),
    "device_": (
        "phone", "glasses", "camera", "photo", "picture", "looking at", "what do you see", "can you see", "screen",
        "screenshot", "location", "where am i", "device", "devices", "nearby", "speak on", "show on",
    ),
    "delegate_": (
        "in parallel", "parallel", "background", "delegate", "subagent", "subagents", "sub-agent", "research",
        "deep dive", "investigate", "compare", "each of", "meanwhile", "while i", "several",
    ),
    "coordinate_": (
        "trip", "itinerary", "plan my", "plan a", "plan our", "organise", "organize", "wedding", "party", "move house",
        "moving to", "compare", "options", "research", "in parallel", "deep dive", "everything about", "helpers",
    ),
    "web_fetch": (
        "url", "http", "https", "www", "link", "web page", "webpage", "article", "blog post", "this page",
    ),
    "channel_": ("telegram", "discord", "whatsapp", "message me", "text me"),
    "folder_": (
        "note", "notes", "my notes", "obsidian", "vault", "journal", "diary", "wrote down", "written down", "jotted",
        "documents", "my docs", "my files", "my folder", "meeting notes", "according to my",
    ),
    "meeting_": (
        "meeting", "meetings", "the call", "standup", "agree", "agreed", "agree on", "discussed", "decided", "promised",
        "conversation", "conversations", "action item", "action items",
    ),
    "terminal_": (
        "terminal", "command", "commands", "command line", "shell", "powershell", "bash", "git", "npm", "pip",
        "compile", "run the tests", "my repo", "repository",
    ),
}
TRIGGER_BOOST = 0.45
# A plugin with more tools than the room left keeps at least this many slots when it is offered partially.
MIN_PARTIAL = 4
MIN_ROOM = 2  # an app is offered with at least two tools: one to find something, one to act on it
MAX_LAST_TOOLS = 4  # tools of the last reply that stay offered for the next message, whatever it says
# Words that mark a server's discovery tools and its action tools (search-then-execute MCP servers).
DISCOVER_WORDS = frozenset({"search", "list", "schema", "find", "discover"})
ACT_WORDS = frozenset({"execute", "run", "call", "invoke"})
# Tools that connect the server to the user's apps: also entry points, needed before anything else works.
SETUP_WORDS = frozenset({"connect", "connection", "auth", "login", "account"})


def _compile_triggers() -> dict[str, re.Pattern]:
    out = {}
    for prefix, phrases in TOOL_TRIGGERS.items():
        alts = "|".join(re.escape(p) for p in sorted(phrases, key=len, reverse=True))
        out[prefix] = re.compile(rf"(?<![a-z0-9])(?:{alts})(?![a-z0-9])")
    return out


_TRIGGERS = _compile_triggers()


def triggered_prefixes(text: str) -> set[str]:
    low = text.lower()
    return {prefix for prefix, rx in _TRIGGERS.items() if rx.search(low)}


def is_local_model(model: str) -> bool:
    return model.split("/", 1)[0] in LOCAL_PREFIXES


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in _words(text)}


def _name_pattern(name: str) -> re.Pattern | None:
    parts = _WORD.findall(name.lower())
    if not parts or len("".join(parts)) < 3:
        return None
    return re.compile(r"(?<![a-z0-9])" + r"[\s_-]*".join(re.escape(x) for x in parts) + r"(?![a-z0-9])")


def named_plugins(text: str, plugins: list[dict]) -> set[str]:
    """Ids of the apps and MCP servers the message names ("using Composio", "in Notion").
    Built-in core plugins (memory, files...) are matched by keywords instead: their names are everyday words."""
    low = text.lower()
    out = set()
    for p in plugins:
        if p.get("category", "core") == "core":
            continue
        candidates = {p["display_name"], p["id"].removeprefix("mcp_")}
        if any((rx := _name_pattern(c)) is not None and rx.search(low) for c in candidates):
            out.add(p["id"])
    return out


def named_tools(text: str, plugins: list[dict]) -> list[str]:
    """Tools the message names exactly ("use web_fetch", "COMPOSIO_SEARCH_TOOLS"), in catalog order. An MCP tool
    also answers to its name on the server. Only names with an underscore count: single words are everyday words."""
    low = text.lower()
    out = []
    for p in plugins:
        for t in p["tools"]:
            candidates = {t["name"], t["name"].removeprefix(p["id"] + "_")}
            if any("_" in c and re.search(rf"(?<![a-z0-9_]){re.escape(c)}(?![a-z0-9_])", low) for c in candidates):
                out.append(t["name"])
    return out


def _tool_scores(plugin: dict, words: set[str]) -> list[tuple[float, float, str]]:
    """(keyword score, order key, kind) per tool. The keyword score counts the message's words in the tool's
    name and the start of its description; the order key adds a tie-break that puts entry points (search/list,
    execute/run, connect) first."""
    own = _stems(f"{plugin['id']} {plugin['display_name']}")
    out = []
    for t in plugin["tools"]:
        name = t["name"].removeprefix(plugin["id"] + "_")
        name_words = _stems(name.replace("_", " ")) - own
        desc_words = _stems((t.get("description") or "")[:300]) - own - name_words
        score = 0.3 * len(words & name_words) + 0.1 * min(len(words & desc_words), 3)
        kind = (
            "discover" if name_words & DISCOVER_WORDS
            else "act" if name_words & ACT_WORDS
            else "setup" if name_words & SETUP_WORDS
            else ""
        )
        out.append((score, score + (0.05 if kind else 0.0), kind))
    return out


def _best_tools(tools: list[dict], scored: list[tuple[float, float, str]], k: int) -> list[str]:
    """The ``k`` best tools in score order. A server's discovery tool (search/list/schema) is useless without its
    action tool (execute/run/call) and vice versa, so when one kind is picked the best of the other comes too."""
    order = sorted(range(len(tools)), key=lambda i: (-scored[i][1], i))
    picked = order[:k]
    if k >= 2:
        for need, have in (("act", "discover"), ("discover", "act")):
            kinds = {scored[i][2] for i in picked}
            if have in kinds and need not in kinds:
                extra = next((i for i in order if scored[i][2] == need), None)
                if extra is None:
                    continue
                if len(picked) >= k:
                    # drop the weakest pick that is not the last of its kind
                    for j in reversed(range(len(picked))):
                        kind = scored[picked[j]][2]
                        if not kind or sum(scored[i][2] == kind for i in picked) > 1:
                            picked.pop(j)
                            break
                    else:
                        continue
                picked.append(extra)
    picked.sort(key=lambda i: (-scored[i][1], i))
    return [tools[i]["name"] for i in picked]


def tools_of_last_turn(history: list[dict], registry: Any) -> list[str]:
    """``history`` ends with the message now being answered. The tools the reply before it used, latest first, and those of the same plugin that its latest result named ("call
    browser_click with ref e2 now"). Only names of real tools come out, so a result's text can't add anything else."""
    used: list[str] = []
    named: list[str] = []
    rows = list(reversed(history))
    while rows and rows[0].get("role") == "user":
        rows.pop(0)
    for row in rows:
        if row.get("role") == "user":
            break
        for tc in row.get("tool_calls") or []:
            used.append((tc.get("function") or {}).get("name", ""))
        if row.get("role") == "tool" and not named:
            tool = registry.get(str(row.get("name") or ""))
            words = re.findall(r"[A-Za-z][A-Za-z0-9_]*_[A-Za-z0-9_]+", str(row.get("content") or "")[:20_000])
            named = [w for w in words if tool is not None and (t := registry.get(w)) is not None and t.plugin == tool.plugin] or [""]
    return [n for n in dict.fromkeys([*named, *used]) if n and registry.get(n) is not None][:MAX_LAST_TOOLS]


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class ToolSelector:
    """``owner`` is the Agent: its ``registry``, ``llm`` and ``config`` are read on every call,
    so configuration changes apply immediately."""

    def __init__(self, owner: Any):
        self.owner = owner
        self._plugin_vecs: dict[str, list[float]] = {}
        self._vec_key: tuple = ()

    def budget(self, model: str) -> int:
        c = self.owner.config.chat
        return c.max_tools_local if is_local_model(model) else c.max_tools_cloud

    @staticmethod
    def _plugin_text(p: dict) -> str:
        tools = ", ".join(t["name"].replace("_", " ") for t in p["tools"])
        return f"{p['display_name']}. {p['description']} Use for: {p['selection_hint']}. Tools: {tools}"

    async def _ensure_vectors(self, plugins: list[dict]) -> bool:
        llm = self.owner.llm
        key = (*sorted(p["id"] for p in plugins), llm.model_for("embedding"))
        if key == self._vec_key and self._plugin_vecs:
            return True
        try:
            vecs = await llm.embed([self._plugin_text(p) for p in plugins])
        except Exception as exc:
            log.debug("tool selection without embeddings: %s", exc)
            return False
        self._plugin_vecs = {p["id"]: v for p, v in zip(plugins, vecs, strict=False)}
        self._vec_key = key
        return True

    async def select(
        self, text: str, *, model: str, recent_plugins: set[str] | None = None, last_tools: list[str] | None = None
    ) -> list[str] | None:
        """Tool names to offer, or None to offer every visible tool. ``last_tools``: see ``tools_of_last_turn``."""
        registry = self.owner.registry
        if self.owner.config.chat.tool_selection == "all":
            return None
        visible = registry.tools()
        budget = self.budget(model)
        if len(visible) <= budget:
            return None

        visible_names = {t.name for t in visible}
        chosen: list[str] = [n for n in ALWAYS_TOOLS if n in visible_names]
        plugins = [p for p in registry.catalog() if p["tools"]]
        words = _words(text) | ({"email", "emails"} if _MAIL.search(text.lower()) else set())
        triggers = triggered_prefixes(text) if text.strip() else set()
        qvec: list[float] | None = None
        if text.strip() and await self._ensure_vectors(plugins):
            try:
                [qvec] = await self.owner.llm.embed([text[:2000]])
            except Exception:
                qvec = None

        named = named_plugins(text, plugins) if text.strip() else set()
        for name in named_tools(text, plugins) if text.strip() else []:
            if name not in chosen and len(chosen) < budget:
                chosen.append(name)
        # "yes, go ahead" is about what the last reply was doing, and names none of it (#166)
        last = [n for n in last_tools or () if n in visible_names]
        going_on = {t.plugin for n in last if (t := registry.get(n)) is not None}
        room = max(0, budget - len(chosen))
        # a message that names another app needs room for that app's tools too
        chosen += [n for n in last if n not in chosen][: room // 2 if named - going_on else room]
        # after the tools the user named, so those always fit first
        chosen += [n for n in ALWAYS_WHEN_AVAILABLE if n in visible_names and n not in chosen and len(chosen) < budget]
        before_apps = set(chosen)
        scores: dict[str, float] = {}
        triggered: set[str] = set()
        matched: set[str] = set()  # a word of the message is one of the app's: "inbox" is mail
        for p in plugins:
            score = _cos(qvec, self._plugin_vecs[p["id"]]) if qvec is not None and p["id"] in self._plugin_vecs else 0.0
            vocab = _words(
                f"{p['id']} {p['display_name']} {p['selection_hint']} " + " ".join(t["name"] for t in p["tools"])
            )
            score += min(len(words & vocab), 3) * 0.15
            if words & vocab:
                matched.add(p["id"])
            if recent_plugins and p["id"] in recent_plugins:
                score += 0.5
            if triggers and any(t["name"].startswith(prefix) for prefix in triggers for t in p["tools"]):
                score += TRIGGER_BOOST
                triggered.add(p["id"])
            scores[p["id"]] = score

        top = max(scores.values(), default=0.0)
        # only plugins that are plausibly relevant: named, close to the best match, or used recently
        floor = max(0.15, top * 0.6)
        relevant = [
            p for p in sorted(plugins, key=lambda p: (p["id"] not in named, -scores[p["id"]]))
            if p["id"] in named or scores[p["id"]] >= floor or bool(recent_plugins and p["id"] in recent_plugins)
        ]
        stems = {_stem(w) for w in words}
        for i, p in enumerate(relevant):
            room = budget - len(chosen)
            if room <= 0:
                break
            tools = [t for t in p["tools"] if t["name"] not in chosen]
            if not tools:
                continue
            if len(tools) <= room:
                chosen.extend(t["name"] for t in tools)
                continue
            # too big for the room left: offer its best tools when it was named, is the best match, a trigger
            # phrase points at it, or the message has one of its words or a word of one of its tools
            scored = _tool_scores({**p, "tools": tools}, stems)
            if room < MIN_ROOM or not (
                p["id"] in named or p["id"] in triggered or p["id"] in going_on or p["id"] in matched or i == 0
                or any(s[0] > 0 for s in scored)
            ):
                continue
            # leave room for the smaller relevant plugins after it; a named plugin only for those also named
            # or matching the message better than it does
            keep = min(room, MIN_PARTIAL)
            reserve = 0
            for q in relevant[i + 1:]:
                if p["id"] in named and q["id"] not in named and scores[q["id"]] <= scores[p["id"]]:
                    continue
                n = sum(1 for t in q["tools"] if t["name"] not in chosen)
                if n and reserve + n <= room - keep:
                    reserve += n
            chosen.extend(_best_tools(tools, scored, room - reserve))
        if SEARCH_TOOL in visible_names and SEARCH_TOOL not in chosen and _ASKS.search(text):
            # every app the question is about keeps its place: a full list gives up the least fitting tool of the app
            # with the most, never one of an app's last two (find it, then act on it)
            if len(chosen) >= budget:
                given = [[t for t in p["tools"] if t["name"] in chosen and t["name"] not in before_apps] for p in relevant]
                p, most = max(zip(relevant, given, strict=True), key=lambda x: len(x[1]), default=(None, []))
                if len(most) > MIN_ROOM:
                    best = _best_tools(most, _tool_scores({**p, "tools": most}, stems), len(most) - 1)
                    chosen = [n for n in chosen if n in best or n not in {t["name"] for t in most}]
            if len(chosen) < budget:
                chosen.append(SEARCH_TOOL)
        if READER_TOOL in visible_names and READER_TOOL not in chosen and any(
            (t := registry.get(n)) is not None and brings_untrusted(t)
            for n in chosen if n not in ALWAYS_TOOLS and n not in ALWAYS_WHEN_AVAILABLE
        ):
            chosen.append(READER_TOOL)
        return chosen
