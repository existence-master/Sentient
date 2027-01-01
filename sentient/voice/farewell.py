"""Spoken phrases that end a voice conversation (#677).

Decided in code from a short list of phrases, never by the model (like ``sentient.agent.fastpath``). A phrase only
matches when it is *all* the user said (ignoring punctuation, case and polite wrappers such as "ok" or "thanks", or
the assistant's name): "say goodbye to Priya for me" or "stop listening to that playlist" must not end the call.

Languages match the local voice models (``KOKORO_LANG_NAME`` in ``sentient.voice.tts``). Add a new language by adding
an entry to ``END_PHRASES``.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'"})


@dataclass(frozen=True)
class Farewell:
    language: str
    phrase: str
    reply: str


@dataclass(frozen=True)
class _LanguagePack:
    phrases: tuple[str, ...]
    wrappers: tuple[str, ...]
    reply: str


# One easy-to-edit list in the languages spoken by the voice models (en, es, fr, hi, it, pt, ja, zh).
# Avoid greetings that also mean "hello" (such as Italian "ciao", French "salut" or Hindi "नमस्ते")
# and words commonly said mid-task or hallucinated on silence (such as "thank you" or "okay" alone).
END_PHRASES: dict[str, _LanguagePack] = {
    "en": _LanguagePack(
        phrases=(
            "that's all",
            "that is all",
            "that's all for now",
            "goodbye",
            "good bye",
            "bye",
            "bye bye",
            "bye for now",
            "stop listening",
            "we're done",
            "we are done",
            "i'm done",
            "i am done",
            "end conversation",
            "end the conversation",
            "see you",
            "see you later",
            "talk to you later",
        ),
        wrappers=("ok", "okay", "alright", "all right", "well", "thanks", "thank you", "thank you so much", "thanks a lot", "please"),
        reply="Goodbye.",
    ),
    "es": _LanguagePack(
        phrases=(
            "adiós",
            "adios",
            "hasta luego",
            "hasta pronto",
            "chao",
            "chau",
            "eso es todo",
            "es todo",
            "ya terminamos",
            "ya terminé",
            "ya termine",
            "deja de escuchar",
            "para de escuchar",
            "terminar conversación",
            "terminar conversacion",
            "nos vemos",
        ),
        wrappers=("bueno", "ok", "okay", "vale", "gracias", "muchas gracias", "por favor"),
        reply="Hasta luego.",
    ),
    "fr": _LanguagePack(
        phrases=(
            "au revoir",
            "à bientôt",
            "a bientot",
            "adieu",
            "c'est tout",
            "c est tout",
            "on a fini",
            "j'ai fini",
            "arrête d'écouter",
            "arrete d'ecouter",
            "arrête de m'écouter",
            "stop l'écoute",
            "fin de la conversation",
            "terminer la conversation",
            "à plus",
            "a plus",
            "à plus tard",
        ),
        wrappers=("ok", "okay", "bon", "d'accord", "merci", "merci beaucoup", "s'il te plaît", "s'il te plait", "s'il vous plaît", "s'il vous plait"),
        reply="Au revoir.",
    ),
    "hi": _LanguagePack(
        phrases=(
            "अलविदा",
            "बाय",
            "बाय बाय",
            "बस इतना ही",
            "हो गया",
            "अब बस",
            "सुनना बंद करो",
            "सुनना बंद करें",
            "बात खत्म",
            "बातचीत खत्म",
            "बातचीत बंद करो",
            "फिर मिलेंगे",
        ),
        wrappers=("ठीक है", "अच्छा", "धन्यवाद", "शुक्रिया", "थैंक्स"),
        reply="अलविदा।",
    ),
    "it": _LanguagePack(
        phrases=(
            "arrivederci",
            "addio",
            "a presto",
            "a dopo",
            "ci sentiamo",
            "ci vediamo",
            "è tutto",
            "e tutto",
            "tutto qui",
            "basta così",
            "basta cosi",
            "abbiamo finito",
            "ho finito",
            "smetti di ascoltare",
            "smettila di ascoltare",
            "termina conversazione",
            "fine conversazione",
        ),
        wrappers=("ok", "okay", "va bene", "bene", "grazie", "grazie mille", "per favore"),
        reply="Arrivederci.",
    ),
    "pt": _LanguagePack(
        phrases=(
            "tchau",
            "adeus",
            "até logo",
            "ate logo",
            "até mais",
            "ate mais",
            "é só isso",
            "e so isso",
            "por hoje é só",
            "por hoje e so",
            "acabamos",
            "terminei",
            "pare de ouvir",
            "para de ouvir",
            "parar de ouvir",
            "pare de escutar",
            "para de escutar",
            "encerrar conversa",
        ),
        wrappers=("ok", "okay", "tá", "ta", "tudo bem", "obrigado", "obrigada", "muito obrigado", "muito obrigada", "por favor"),
        reply="Até logo.",
    ),
    "ja": _LanguagePack(
        phrases=(
            "さようなら",
            "さよなら",
            "バイバイ",
            "ばいばい",
            "またね",
            "またあとで",
            "また後で",
            "以上です",
            "これで終わり",
            "終わり",
            "おわり",
            "聞くのをやめて",
            "聴くのをやめて",
            "聞き取りをやめて",
            "会話を終了",
            "会話終了",
        ),
        wrappers=("はい", "ありがとう", "ありがとうございます", "どうも", "じゃあ", "では", "お願い", "お願いします"),
        reply="またね。",
    ),
    "zh": _LanguagePack(
        phrases=(
            "再见",
            "再見",
            "拜拜",
            "就这样",
            "就這樣",
            "就这样吧",
            "就這樣吧",
            "就这些",
            "就這些",
            "先这样",
            "先這樣",
            "先这样吧",
            "先這樣吧",
            "结束对话",
            "結束對話",
            "不用听了",
            "不用聽了",
            "别听了",
            "別聽了",
            "停止监听",
            "停止監聽",
        ),
        wrappers=("好的", "好", "谢谢", "謝謝", "谢谢你", "謝謝你", "麻烦了", "那"),
        reply="再见。",
    ),
}


def _normalize(text: str) -> str:
    """Lowercase, fold apostrophes, turn punctuation/symbols into spaces (preserving combining marks for Hindi/Japanese)."""
    lowered = text.lower().translate(_APOSTROPHES)
    chars: list[str] = []
    for ch in lowered:
        if ch == "'":
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S"):
            chars.append(" ")
        else:
            chars.append(ch)
    return " ".join("".join(chars).split())


def _compiled() -> dict[str, tuple[dict[str, str], tuple[tuple[str, ...], ...], str]]:
    out: dict[str, tuple[dict[str, str], tuple[tuple[str, ...], ...], str]] = {}
    for code, pack in END_PHRASES.items():
        phrases = {_normalize(p): p for p in pack.phrases}
        wrappers = tuple(
            sorted(
                (tuple(_normalize(w).split()) for w in pack.wrappers if _normalize(w)),
                key=len,
                reverse=True,
            )
        )
        out[code] = (phrases, wrappers, pack.reply)
    return out


_COMPILED = _compiled()


def _strip_wrappers(tokens: list[str], wrappers: Sequence[tuple[str, ...]]) -> list[str]:
    """Remove leading and trailing polite wrappers / assistant names, never touching the middle."""
    changed = True
    while changed and tokens:
        changed = False
        for w in wrappers:
            n = len(w)
            if len(tokens) >= n and tuple(tokens[:n]) == w:
                tokens = tokens[n:]
                changed = True
                break
            if len(tokens) >= n and tuple(tokens[-n:]) == w:
                tokens = tokens[:-n]
                changed = True
                break
    return tokens


def _candidate_languages(lang: str | None) -> list[str]:
    raw = (lang or "").strip().lower().replace("_", "-")
    if not raw or raw == "auto":
        return list(_COMPILED)
    base = raw.split("-", 1)[0]
    if base == "en":
        return ["en"]
    if base in _COMPILED:
        return [base, "en"]
    return ["en"]


def match_end_phrase(text: str, lang: str | None = None, *, names: Sequence[str] = ()) -> Farewell | None:
    """Return the matched ``Farewell`` if ``text`` is purely a conversation-ending phrase, else None."""
    norm = _normalize(text)
    if not norm:
        return None
    tokens = norm.split()
    name_tokens = tuple(tuple(_normalize(n).split()) for n in names if _normalize(n))
    for code in _candidate_languages(lang):
        phrases, wrappers, reply = _COMPILED[code]
        extra = tuple(sorted((*wrappers, *name_tokens), key=len, reverse=True)) if name_tokens else wrappers
        core = " ".join(_strip_wrappers(list(tokens), extra))
        if core in phrases:
            return Farewell(language=code, phrase=phrases[core], reply=reply)
    return None
