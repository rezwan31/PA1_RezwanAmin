from __future__ import annotations

PROMPT_VERSION = "v2-2026-07-21"


def build_translation_messages(text: str, src: str, tgt: str) -> list[dict]:
    lang = {"de": "German", "en": "English"}
    system = (
        f"You are a precise translator. Translate the user's {lang[src]} text into "
        f"{lang[tgt]}. Preserve all numbers, units and mathematical content exactly. "
        f"Output ONLY the translation, with no explanation and no added text."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]


_SYS_NATIV_DE = (
    "Du bist ein sorgfältiger mathematischer Löser. Die Aufgabe ist auf Deutsch "
    "gestellt. Führe deine gesamte schrittweise Herleitung auf Deutsch durch. "
    "Verwende an keiner Stelle Englisch — auch nicht für Zwischenüberschriften, "
    "Notizen oder Selbstkommentare. Beende deine Antwort mit einer eigenen Zeile "
    "im Format 'Antwort: <Zahl>', die nur die finale Zahl enthält."
)

_SYS_REASON_EN = (
    "You are a careful mathematical solver. Think step by step in English. "
    "End your response with a separate line in the format 'Answer: <number>' "
    "that contains only the final number."
)

_SYS_GEMISCHT = (
    "You are a careful mathematical solver. The problem is given in German. "
    "Do all of your step-by-step reasoning in English. "
    "Use no German at any point — not even for headings, notes or self-comments. "
    "End your response with a separate line in the format 'Answer: <number>' "
    "that contains only the final number."
)


def build_reasoning_messages(condition_key: str, task_text: str) -> list[dict]:
    if condition_key == "1_nativ_de":
        system = _SYS_NATIV_DE
    elif condition_key in ("2_pivot_en", "4_referenz_en"):
        system = _SYS_REASON_EN
    elif condition_key == "3_gemischt":
        system = _SYS_GEMISCHT
    else:
        raise ValueError(f"Unbekannte Bedingung: {condition_key}")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": task_text},
    ]
