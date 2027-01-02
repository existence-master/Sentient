"""How lists and what is on them are named and compared (#690). Plain functions, no store."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

MAX_NAME, MAX_TEXT = 60, 200
# one list, whatever it is called today
_SAME = {"grocery": "shopping", "groceries": "shopping", "supermarket": "shopping", "shop": "shopping", "grocery shopping": "shopping",
         "todo": "to do"}
# names anyone would use, by ``name_key``
COMMON = {
    "shopping", "packing", "to do", "wish", "reading", "book", "books", "movie", "movies", "watch", "bucket", "gift", "gifts",
    "books to read", "movies to watch", "chores", "ideas", "errands",
}
# said as one thing, not two
_TOGETHER = re.compile(r"\b(?:mac(?:aroni)? and cheese|salt and pepper|fish and chips|half and half|peanut butter and jelly|"
                       r"gin and tonic|rice and beans|bread and butter pudding|salt and vinegar \w+|cookies and cream)\b", re.I)


def clean(text: Any, limit: int) -> str:
    return " ".join(str(text or "").split())[:limit].strip()


def _words(text: Any) -> str:
    """Lower case without punctuation. By what a character is, not ``\\w``, which leaves out Hindi vowel signs."""
    return " ".join("".join(" " if unicodedata.category(c)[0] == "P" else c for c in str(text or "").lower()).split())


def _single(word: str) -> str:
    if len(word) < 4 or not word.endswith("s") or word.endswith("ss"):
        return word
    return word[:-3] + "y" if word.endswith("ies") else word[:-2] if word.endswith("oes") else word[:-1]


def name_key(name: str) -> str:
    """What two names of the same list share: "My shopping list", "groceries" and "Shopping" are one."""
    s = _words(shown_name(name))  # the name as it is kept, cut to its length
    s = re.sub(r"^(?:my|the|our|a|an)\s+", "", s)
    s = re.sub(r"\s+lists?$", "", s)
    return _SAME.get(s, s)


def shown_name(name: str) -> str:
    """ "my shopping list" -> "Shopping"."""
    s = re.sub(r"^(?:my|the|our)\s+", "", clean(name, MAX_NAME), flags=re.I)
    s = re.sub(r"\s+list$", "", s, flags=re.I).strip()
    return s[:1].upper() + s[1:]


def same_words(name: str) -> frozenset[str]:
    """The words that matter in a name: "Packing for Goa" and "Goa packing" are one list."""
    return frozenset(_single(w) for w in name_key(name).split() if w not in {"for", "of", "to", "the", "my", "and", "a"})


def item_key(text: str) -> str:
    """What two ways to say the same thing share: "some Eggs", "the egg" and "eggs"."""
    return " ".join(_single(w) for w in re.sub(r"^(?:the|some|a|an|my|more)\s+", "", _words(text)).split())


def split_items(value: Any) -> list[str]:
    """What to put on a list, however it was said: a list with one entry each, or "eggs, milk and bread"."""
    if isinstance(value, list | tuple):
        parts = list(value)
    else:
        text = _TOGETHER.sub(lambda m: re.sub(r"\s+(and)\s+", "\0\\1\0", m[0], flags=re.I), str(value or ""))
        parts = [p.replace("\0", " ") for p in re.split(r"\s*[,;\n]\s*|\s+and\s+", text, flags=re.I)]
    out: dict[str, str] = {}
    for p in parts:
        text = clean(p.get("text") or p.get("name") or p.get("item") if isinstance(p, dict) else p, MAX_TEXT)
        text = re.sub(r"^(?:and\s+|[-*•]\s*)", "", text, flags=re.I).strip()
        if item_key(text):
            out.setdefault(item_key(text), text)
    return list(out.values())
