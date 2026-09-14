from __future__ import annotations

import argparse
import os
import statistics
import sys
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER / "benchmark"))

import config
import pipeline
import prompts
import sprachverifikation


AUFGABEN_INDEX = [0, 1, 2, 6, 5, 157]

BEDINGUNGEN = ["1_nativ_de", "4_referenz_en"]

ARME = [
    ("t1.0_pp1.5", 1.0, 1.5, "Modellkarte (Baseline)"),
    ("t0.6_pp0.0", 0.6, 0.0, "gewaehlte Werte"),
    ("t1.0_pp0.0", 1.0, 0.0, "presence isoliert"),
    ("t0.6_pp1.5", 0.6, 1.5, "temperature isoliert"),
]

WIEDERHOLUNGEN_STD = 1
RUN_PRAEFIX = "vorstudie"


_orig_load_task_pairs = pipeline.load_task_pairs


def _ausgewaehlte_paare():
    paare = _orig_load_task_pairs()
    nach_index = {d["index"]: (d, e) for (d, e) in paare}
    fehlend = [i for i in AUFGABEN_INDEX if i not in nach_index]
    if fehlend:
        raise SystemExit(f"Aufgaben-Indizes nicht im Datensatz: {fehlend}")
    return [nach_index[i] for i in AUFGABEN_INDEX]


pipeline.load_task_pairs = _ausgewaehlte_paare


def _arm_setzen(temp: float, pp: float) -> None:
    config.TEMPERATURE_REASONING = temp
    config.PRESENCE_PENALTY_REASONING = pp


def _vorhandener_lauf(chash8: str) -> str | None:
    treffer = sorted(config.RUNS_DIR.glob(f"{RUN_PRAEFIX}_*_{chash8}"))
    return treffer[-1].name if treffer else None


def fahre_arm(label: str, temp: float, pp: float, zweck: str,
              wiederholungen: int, is_mock: bool) -> str:
    _arm_setzen(temp, pp)
    chash8 = pipeline.config_hash()[:8]
    vorhanden = _vorhandener_lauf(chash8)
    print("\n" + "=" * 68)
    print(f"ARM {label}  (temp {temp}, presence {pp}) - {zweck}")
    print(f"  Config-Hash {chash8} | Bedingungen {BEDINGUNGEN} | "
          f"{len(AUFGABEN_INDEX)} Aufgaben x {wiederholungen} Durchlaeufe")
    print("=" * 68)
    run_id = pipeline.run_campaign(
        is_mock=is_mock, limit=len(AUFGABEN_INDEX),
        only_conditions=BEDINGUNGEN, n_runs=wiederholungen,
        praefix=RUN_PRAEFIX, resume_run_id=vorhanden)
    return run_id


def _int(w, s=0):
    try:
        return int(w)
    except (TypeError, ValueError):
        return s


def _float(w):
    try:
        return float(w)
    except (TypeError, ValueError):
        return None


def _quote(zeilen, ckey):
    z = [r for r in zeilen if r.get("condition") == ckey
         and not (r.get("error") or "").strip()]
    n = len(z)
    trunc = sum(1 for r in z if r.get("truncated") == "1")
    anteile = [x for x in (_float(r.get("lang_anteil_ziel")) for r in z) if x is not None]
    sprache_ok = sum(1 for r in z if r.get("lang_verified") == "1")
    return {
        "n": n, "trunc": trunc,
        "trunc_pct": (100.0 * trunc / n) if n else 0.0,
        "anteil_median": (statistics.median(anteile) if anteile else None),
        "sprache_ok": sprache_ok,
    }


def schreibe_zusammenfassung(arm_runs: list[tuple], is_mock: bool) -> Path:
    t = []
    t.append("# Sampling-Vorstudie - Zusammenfassung\n")
    if is_mock:
        t.append("> **MOCK - kein Modell aufgerufen.** Zahlen synthetisch, nur "
                 "Code-Nachweis.\n")
    t.append("> Kennzahl ist die **Kuerzungsquote** (finish_reason == length). "
             "Fuer B1 zusaetzlich der **Deutschanteil-Median** der Gedankenspur "
             "(`lang_anteil_ziel`). Kein Ergebnis der Arbeit im Sinne von Kap. 4.\n")
    t.append("\n| Arm | temp | presence | Zweck | B4 gekuerzt | B1 gekuerzt | "
             "B1 Deutsch-Anteil (Median) | B1 Sprache ok | run_id |")
    t.append("|---|---|---|---|---|---|---|---|---|")
    for (label, temp, pp, zweck, run_id) in arm_runs:
        csv_path, _, _ = pipeline.lauf_pfade(run_id)
        zeilen = pipeline.lies_csv_zeilen(csv_path) if csv_path.exists() else []
        b4 = _quote(zeilen, "4_referenz_en")
        b1 = _quote(zeilen, "1_nativ_de")
        anteil = ("-" if b1["anteil_median"] is None
                  else f"{100.0 * b1['anteil_median']:.1f}%")
        t.append(
            f"| {label} | {temp} | {pp} | {zweck} | "
            f"{b4['trunc']}/{b4['n']} ({b4['trunc_pct']:.0f}%) | "
            f"{b1['trunc']}/{b1['n']} ({b1['trunc_pct']:.0f}%) | "
            f"{anteil} | {b1['sprache_ok']}/{b1['n']} | `{run_id}` |")
    t.append("\n## Lesart\n")
    t.append("- **Rechtfertigung des Wechsels:** B4-Kuerzung im Arm `t1.0_pp1.5` "
             "(Kartenwerte) vs. `t0.6_pp0.0` (gewaehlt). Ein grosser Abstand belegt, "
             "dass die Kartenwerte rechtszensierte, nicht auswertbare Daten "
             "erzeugen und der Wechsel die Messbarkeit herstellt (Validitaet).\n")
    t.append("- **Isolation:** `t1.0_pp0.0` (nur presence gesenkt) und `t0.6_pp1.5` "
             "(nur temperature gesenkt) zeigen, welcher Parameter den groesseren "
             "Beitrag leistet - damit ist die Doppel-Aenderung begruendet, nicht "
             "willkuerlich.\n")
    t.append("- **Sprachdrift:** Der B1-Deutschanteil je presence-Wert beantwortet, "
             "ob presence=0 die Sprachdrift beeinflusst (offener Punkt).\n")
    t.append("\n## Weiterverwendung\n")
    t.append("Die vier Lauf-Ordner (`benchmark/runs/vorstudie_*`) zurueck ins Repo "
             "unter `benchmark/runs/` kopieren und versionieren; run_id + Config-Hash "
             "in Kap. 3.2/4.1 als Beleg-Anker angeben (eigener Vorlauf, keine "
             "Literaturquelle).\n")
    ziel = HIER / "ZUSAMMENFASSUNG.md"
    ziel.write_text("\n".join(t), encoding="utf-8")
    return ziel


def main() -> int:
    ap = argparse.ArgumentParser(description="Sampling-Vorstudie (2x2, B1+B4).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true",
                      help="Trockenlauf ohne Modell (Standard)")
    mode.add_argument("--real", action="store_true",
                      help="echter Lauf gegen LM Studio (beaufsichtigt/ueber Nacht)")
    ap.add_argument("--api-base", default="http://localhost:1234/v1",
                    help="LM-Studio-Endpunkt (Standard: localhost; NICHT im Hash)")
    ap.add_argument("--wiederholungen", type=int, default=WIEDERHOLUNGEN_STD,
                    help=f"Durchlaeufe je Aufgabe/Bedingung (Standard {WIEDERHOLUNGEN_STD})")
    args = ap.parse_args()

    is_mock = not args.real
    config.API_BASE = args.api_base

    gesamt = len(ARME) * len(BEDINGUNGEN) * len(AUFGABEN_INDEX) * args.wiederholungen
    print("Sampling-Vorstudie PA1")
    print(f"  Modus       : {'MOCK (kein Modell)' if is_mock else 'ECHT'}")
    print(f"  Endpunkt    : {config.API_BASE}")
    print(f"  Modell      : {config.MODEL_ID} (Server muss ihn melden)")
    print(f"  Prompt-Vers.: {prompts.PROMPT_VERSION}")
    print(f"  Sprach-ID   : {'verfuegbar' if sprachverifikation.VERFUEGBAR else 'FEHLT (py3langid installieren!)'}")
    print(f"  Arme        : {len(ARME)} (2x2) | Bedingungen {BEDINGUNGEN}")
    print(f"  Aufgaben    : {AUFGABEN_INDEX}")
    print(f"  Gesamt      : {gesamt} Laeufe (Wiederaufnahme moeglich)")

    arm_runs = []
    for (label, temp, pp, zweck) in ARME:
        run_id = fahre_arm(label, temp, pp, zweck, args.wiederholungen, is_mock)
        arm_runs.append((label, temp, pp, zweck, run_id))

    ziel = schreibe_zusammenfassung(arm_runs, is_mock)
    print("\n" + "=" * 68)
    print(f"Fertig. Zusammenfassung: {ziel}")
    print("Kernzahl: B4-Kuerzung 't1.0_pp1.5' (Karte) vs. 't0.6_pp0.0' (gewaehlt).")
    print("Lauf-Ordner unter benchmark/runs/vorstudie_* ins Repo kopieren.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
