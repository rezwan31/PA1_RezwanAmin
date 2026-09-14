from __future__ import annotations

import re

MIN_TRACE_CHARS = 60

_VERFAHREN = "py3langid (naiver Bayes ueber Byte-n-Gramme, 97 Sprachen)"

try:
    from py3langid.langid import LanguageIdentifier, MODEL_FILE

    _IDENT = LanguageIdentifier.from_pickled_model(MODEL_FILE, norm_probs=True)
    VERFUEGBAR = True
    _IMPORT_FEHLER = ""
except Exception as exc:
    _IDENT = None
    VERFUEGBAR = False
    _IMPORT_FEHLER = f"{type(exc).__name__}: {exc}"


def detektor_info() -> dict:
    info = {
        "verfahren": _VERFAHREN,
        "verfahren_version": VERFAHREN_VERSION,
        "verfuegbar": VERFUEGBAR,
        "min_trace_chars": MIN_TRACE_CHARS,
        "sprachraum": "nicht eingeschraenkt (97 Sprachen)",
        "messgroessen": ("Gesamtlabel der Spur (dominierende Sprache) UND "
                         "zeichengewichteter Anteil der Zielsprache ueber "
                         "Absaetze (Code-Switching innerhalb der Spur)"),
    }
    if VERFUEGBAR:
        try:
            from importlib.metadata import version

            info["paket_version"] = version("py3langid")
        except Exception:
            info["paket_version"] = "unbekannt"
        info["anzahl_sprachen"] = len(_IDENT.nb_classes)
    else:
        info["fehler"] = _IMPORT_FEHLER
    return info


def erkenne_sprache(text: str, ignoriere_mindestlaenge: bool = False) -> tuple[str, float]:
    if not VERFUEGBAR:
        return "unavailable", 0.0
    if not text or not text.strip():
        return "unknown", 0.0
    if not ignoriere_mindestlaenge and len(text.strip()) < MIN_TRACE_CHARS:
        return "unknown", 0.0
    sprache, konfidenz = _IDENT.classify(text)
    return str(sprache), float(konfidenz)


def verify_reasoning_language(trace: str, expected_lang: str) -> tuple[str, bool, float]:
    erkannt, konfidenz = erkenne_sprache(trace)
    return erkannt, erkannt == expected_lang, konfidenz


_SEGMENT_TRENNER = re.compile(r"\n\s*\n")

VERFAHREN_VERSION = "v2-2026-07-17-anteil"


def sprachanteil(trace: str, ziel_sprache: str) -> dict:
    leer = {"anteil": None, "abdeckung": None, "segmente": 0,
            "segmente_gemessen": 0, "verteilung": {}}
    if not VERFUEGBAR or not trace or not trace.strip():
        return leer
    segmente = [s.strip() for s in _SEGMENT_TRENNER.split(trace) if s.strip()]
    if not segmente:
        return leer
    gemessen = [s for s in segmente if len(s) >= MIN_TRACE_CHARS]
    if not gemessen:
        return {**leer, "segmente": len(segmente)}
    verteilung: dict[str, int] = {}
    for s in gemessen:
        sprache, _ = _IDENT.classify(s)
        verteilung[str(sprache)] = verteilung.get(str(sprache), 0) + len(s)
    zeichen_gemessen = sum(verteilung.values())
    return {
        "anteil": verteilung.get(ziel_sprache, 0) / zeichen_gemessen,
        "abdeckung": zeichen_gemessen / sum(len(s) for s in segmente),
        "segmente": len(segmente),
        "segmente_gemessen": len(gemessen),
        "verteilung": verteilung,
    }
