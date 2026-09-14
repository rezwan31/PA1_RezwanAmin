from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import config
import sprachverifikation

LAENGEN = [20, 40, 60, 80, 120, 200, 400]


def lade_texte(lang: str) -> list[str]:
    pfad = config.DATA_DIR / f"mgsm_{lang}.tsv"
    if not pfad.exists():
        raise SystemExit(
            f"Aufgabendatei fehlt: {pfad}\n"
            f"Zuerst den Datensatz beziehen: python datensatz/download_mgsm.py"
        )
    texte = []
    with pfad.open(encoding="utf-8") as fh:
        for zeile in fh:
            teile = zeile.rstrip("\n").split("\t")
            if len(teile) == 2 and teile[0].strip():
                texte.append(teile[0])
    return texte


def quote(treffer: int, gesamt: int) -> float:
    return round(100.0 * treffer / gesamt, 1) if gesamt else 0.0


def main() -> int:
    if not sprachverifikation.VERFUEGBAR:
        raise SystemExit(
            "Detektor nicht verfuegbar: " + sprachverifikation.detektor_info().get("fehler", "")
            + "\nInstallation: python -m pip install -r benchmark/requirements.txt"
        )

    info = sprachverifikation.detektor_info()
    print(f"Detektor: {info['verfahren']} (Version {info.get('paket_version')})")
    print(f"Sprachraum: {info['sprachraum']} | Mindestlaenge: {info['min_trace_chars']} Zeichen\n")

    texte = {lang: lade_texte(lang) for lang in (config.LANG_DE, config.LANG_EN)}

    je_sprache: dict[str, dict] = {}
    verwechslungen: dict[str, dict[str, int]] = {}
    for lang, liste in texte.items():
        treffer = 0
        fehler: dict[str, int] = {}
        for t in liste:
            erkannt, _ = sprachverifikation.erkenne_sprache(t)
            if erkannt == lang:
                treffer += 1
            else:
                fehler[erkannt] = fehler.get(erkannt, 0) + 1
        je_sprache[lang] = {
            "n": len(liste),
            "treffer": treffer,
            "trefferquote_prozent": quote(treffer, len(liste)),
        }
        verwechslungen[lang] = dict(sorted(fehler.items(), key=lambda kv: -kv[1]))
        print(f"  {lang}: {treffer}/{len(liste)} erkannt "
              f"({quote(treffer, len(liste))} %)"
              + (f" | Fehlklassifikationen: {verwechslungen[lang]}" if fehler else ""))

    gesamt_n = sum(v["n"] for v in je_sprache.values())
    gesamt_treffer = sum(v["treffer"] for v in je_sprache.values())
    gesamt_quote = quote(gesamt_treffer, gesamt_n)
    print(f"\n  GESAMT: {gesamt_treffer}/{gesamt_n} ({gesamt_quote} %) | "
          f"Fehlerrate: {round(100 - gesamt_quote, 1)} %")

    print("\nTrefferquote ueber die Textlaenge (gekuerzte Texte, ohne Mindestlaenge):")
    laengen_kurve = {}
    for n_zeichen in LAENGEN:
        treffer = gesamt = 0
        for lang, liste in texte.items():
            for t in liste:
                gekuerzt = t[:n_zeichen]
                if not gekuerzt.strip():
                    continue
                erkannt, _ = sprachverifikation.erkenne_sprache(
                    gekuerzt, ignoriere_mindestlaenge=True)
                gesamt += 1
                treffer += int(erkannt == lang)
        laengen_kurve[str(n_zeichen)] = {
            "n_bewertet": gesamt,
            "treffer": treffer,
            "trefferquote_prozent": quote(treffer, gesamt),
        }
        print(f"  {n_zeichen:4d} Zeichen: {quote(treffer, gesamt):5.1f} % "
              f"(n={gesamt})")

    bericht = {
        "erzeugt_utc": datetime.now(timezone.utc).isoformat(),
        "zweck": "Empirische Fehlerrate der Sprach-Identifikation (Kap. 3.4)",
        "detektor": info,
        "pruefmaterial": {
            "quelle": "MGSM-Aufgabentexte (de/en), Sprache durch Konstruktion "
                      "des Benchmarks belegt (Shi et al. 2023)",
            "n_gesamt": gesamt_n,
        },
        "ergebnis_vollstaendige_texte": {
            "je_sprache": je_sprache,
            "gesamt_n": gesamt_n,
            "gesamt_treffer": gesamt_treffer,
            "trefferquote_prozent": gesamt_quote,
            "fehlerrate_prozent": round(100 - gesamt_quote, 1),
            "fehlklassifikationen": verwechslungen,
        },
        "ergebnis_ueber_textlaenge": laengen_kurve,
        "grenze": "Aufgabentexte sind ein In-Domain-Naeherungswert fuer "
                  "Gedankenspuren, aber nicht mit ihnen identisch (Spuren sind "
                  "laenger und formellastiger).",
    }
    ziel = Path(__file__).parent / "sprachverifikation_bericht.json"
    ziel.write_text(json.dumps(bericht, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBericht geschrieben: {ziel.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
