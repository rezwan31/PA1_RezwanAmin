from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from download_mgsm import http_get, sha256_bytes

GSM8K_TEST_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
GSM8K_LICENSE = "MIT (openai/grade-school-math)"
EXPECTED_TASKS = 250

SPANNE_LAUT_QUELLE = (2, 8)

STUFEN = [
    ("niedrig", 0, 2),
    ("mittel", 3, 4),
    ("hoch", 5, 10**6),
]

_CALC_RE = re.compile(r"<<[^>]*>>")
_APOSTROPHE_RE = re.compile(r"[’�]")


def stufe_fuer(schritte: int) -> str:
    for name, lo, hi in STUFEN:
        if lo <= schritte <= hi:
            return name
    raise ValueError(f"keine Stufe fuer {schritte} Schritte")


def normalisiere_frage(text: str) -> str:
    t = _APOSTROPHE_RE.sub("'", text)
    return re.sub(r"\s+", " ", t).strip().lower()


def normalisiere_zahl(text: str) -> str:
    return text.strip().replace(",", "").replace(" ", "")


def zaehle_schritte(loesung: str) -> int:
    zeilen = [z for z in loesung.split("\n")
              if z.strip() and not z.strip().startswith("####")]
    return len(zeilen)


def zaehle_annotationen(loesung: str) -> int:
    return len(_CALC_RE.findall(loesung))


def lade_mgsm_en(pfad: Path) -> list[tuple[str, str]]:
    if not pfad.exists():
        raise SystemExit(
            f"MGSM-Datei fehlt: {pfad}\n"
            f"Zuerst den Datensatz beziehen: python datensatz/download_mgsm.py"
        )
    zeilen = []
    with pfad.open(encoding="utf-8") as fh:
        for zeile in fh:
            zeile = zeile.rstrip("\n")
            if not zeile.strip():
                continue
            teile = zeile.split("\t")
            if len(teile) != 2:
                continue
            zeilen.append((teile[0], teile[1]))
    return zeilen


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Komplexitaetsstufen der MGSM-Aufgaben aus GSM8K ableiten.")
    ap.add_argument("--mgsm-dir", default=str(Path(__file__).parent / "mgsm"),
                    help="Verzeichnis mit mgsm_en.tsv (Standard: datensatz/mgsm)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Nur ableiten und berichten, nichts schreiben")
    args = ap.parse_args()

    mgsm_dir = Path(args.mgsm_dir)
    mgsm = lade_mgsm_en(mgsm_dir / "mgsm_en.tsv")
    print(f"MGSM (en): {len(mgsm)} Aufgaben aus {mgsm_dir / 'mgsm_en.tsv'}")

    print(f"[get ] {GSM8K_TEST_URL}")
    rohdaten = http_get(GSM8K_TEST_URL, timeout=60)
    gsm = [json.loads(z) for z in rohdaten.decode("utf-8").splitlines() if z.strip()]
    print(f"       GSM8K-Testset: {len(gsm)} Aufgaben "
          f"(sha256 {sha256_bytes(rohdaten)[:12]}...)")

    index = {normalisiere_frage(g["question"]): g for g in gsm}

    eintraege: dict[str, dict] = {}
    fehltreffer: list[int] = []
    goldkonflikte: list[str] = []
    for i, (frage, gold) in enumerate(mgsm):
        treffer = index.get(normalisiere_frage(frage))
        if treffer is None:
            fehltreffer.append(i)
            continue
        gold_gsm = normalisiere_zahl(treffer["answer"].split("####")[-1])
        if gold_gsm != normalisiere_zahl(gold):
            goldkonflikte.append(f"idx {i}: MGSM={gold!r} vs. GSM8K={gold_gsm!r}")
            continue
        schritte = zaehle_schritte(treffer["answer"])
        eintraege[f"{i:03d}"] = {
            "schritte": schritte,
            "stufe": stufe_fuer(schritte),
            "annotationen": zaehle_annotationen(treffer["answer"]),
        }

    print(f"\nZuordnung: {len(eintraege)}/{len(mgsm)} Aufgaben")
    if fehltreffer:
        print(f"  FEHLTREFFER (kein GSM8K-Gegenstueck): {fehltreffer}", file=sys.stderr)
    if goldkonflikte:
        print("  GOLD-KONFLIKTE:\n    " + "\n    ".join(goldkonflikte), file=sys.stderr)
    if len(eintraege) != EXPECTED_TASKS:
        raise SystemExit(
            f"Abbruch: nur {len(eintraege)} von {EXPECTED_TASKS} Aufgaben "
            f"eindeutig zugeordnet. Ohne vollstaendige Zuordnung wird nichts "
            f"geschrieben (nichts erfinden)."
        )

    verteilung = collections.Counter(e["schritte"] for e in eintraege.values())
    stufen_verteilung = collections.Counter(e["stufe"] for e in eintraege.values())

    print("\nLoesungsschritte je Aufgabe:")
    for schritte in sorted(verteilung):
        print(f"  {schritte} Schritte: {verteilung[schritte]:3d} Aufgaben")
    print("\nKomplexitaetsstufen:")
    for name, lo, hi in STUFEN:
        grenze = f"<= {hi}" if lo == 0 else (f">= {lo}" if hi > 1000 else f"{lo}-{hi}")
        print(f"  {name:8s} ({grenze} Schritte): {stufen_verteilung[name]:3d} Aufgaben")

    lo_soll, hi_soll = SPANNE_LAUT_QUELLE
    lo_ist, hi_ist = min(verteilung), max(verteilung)
    ausserhalb = sum(v for k, v in verteilung.items() if k < lo_soll or k > hi_soll)
    print(f"\nValidierung gegen die Quellen (Cobbe et al. 2021, S. 3; Shi et al. 2023):")
    print(f"  Spanne laut Quelle: {lo_soll}-{hi_soll} Schritte")
    print(f"  Spanne gemessen   : {lo_ist}-{hi_ist} Schritte | ausserhalb: {ausserhalb}")
    if ausserhalb:
        raise SystemExit(
            f"Abbruch: {ausserhalb} Aufgabe(n) liegen ausserhalb der von beiden "
            f"Primaerquellen genannten Spanne {lo_soll}-{hi_soll}. Das Mass misst "
            f"dann etwas anderes als die Quellen beschreiben - nicht verwenden, "
            f"ohne die Abweichung zu klaeren."
        )
    print("  -> Das Mass reproduziert die Angabe der Quellen exakt.")

    annot = collections.Counter(e["annotationen"] for e in eintraege.values())
    annot_ausserhalb = sum(v for k, v in annot.items() if k < lo_soll or k > hi_soll)
    unterzaehlt = sum(1 for e in eintraege.values()
                      if e["annotationen"] < e["schritte"])
    print(f"\nGegenprobe - verworfenes Mass (Taschenrechner-Annotationen):")
    print(f"  Spanne: {min(annot)}-{max(annot)} | ausserhalb {lo_soll}-{hi_soll}: "
          f"{annot_ausserhalb} Aufgaben | zaehlt zu wenig bei: {unterzaehlt} Aufgaben")
    print(f"  -> Grund fuer die Verwerfung, vgl. Cobbe et al. 2021, S. 17 (Anhang C).")

    if args.dry_run:
        print("\nDry-Run abgeschlossen (nichts geschrieben).")
        return 0

    ausgabe = {
        "erzeugt_utc": datetime.now(timezone.utc).isoformat(),
        "quelle": {
            "url": GSM8K_TEST_URL,
            "sha256": sha256_bytes(rohdaten),
            "bytes": len(rohdaten),
            "lizenz": GSM8K_LICENSE,
            "aufgaben_im_testset": len(gsm),
        },
        "mass": {
            "verwendet": "Zahl der Loesungsschritte = Zeilen der "
                         "GSM8K-Referenzloesung ohne die Ergebniszeile (####)",
            "validierung": {
                "spanne_laut_quelle": list(SPANNE_LAUT_QUELLE),
                "belege": ["Cobbe et al. 2021, S. 3: 'These problems take "
                           "between 2 and 8 steps to solve'",
                           "Shi et al. 2023: 'Each problem requires two to eight "
                           "steps to solve according to the official solution'"],
                "spanne_gemessen": [int(min(verteilung)), int(max(verteilung))],
                "aufgaben_ausserhalb": int(ausserhalb),
            },
            "verworfen": {
                "mass": "Zahl der Taschenrechner-Annotationen <<...>>",
                "grund": "Laut Cobbe et al. 2021, S. 17 (Anhang C) maschinell "
                         "erzeugt und unvollstaendig ('not uncommon for it to "
                         "ignore some lines that could be annotated'). Messung "
                         "bestaetigt: Spanne "
                         f"{min(annot)}-{max(annot)}, {annot_ausserhalb} Aufgaben "
                         f"ausserhalb der Quellen-Spanne, bei {unterzaehlt} "
                         "Aufgaben zu wenig gezaehlt.",
            },
            "stufen": {name: ([f">= {lo}"] if hi > 1000 else
                              [f"<= {hi}"] if lo == 0 else [f"{lo}-{hi}"])[0]
                       for name, lo, hi in STUFEN},
        },
        "zuordnung": {
            "verfahren": "normalisierter englischer Aufgabentext; zusaetzlich "
                         "Abgleich der numerischen Loesung",
            "treffer": len(eintraege),
            "erwartet": EXPECTED_TASKS,
        },
        "verteilung_schritte": {str(k): v for k, v in sorted(verteilung.items())},
        "verteilung_stufen": dict(stufen_verteilung),
        "verteilung_annotationen_gegenprobe": {str(k): v for k, v in sorted(annot.items())},
        "by_index": eintraege,
    }
    ziel = mgsm_dir / "komplexitaet.json"
    ziel.write_text(json.dumps(ausgabe, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nGeschrieben: {ziel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
