from __future__ import annotations

import argparse
import collections
import difflib
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import config
from pipeline import extract_final_number

STICHPROBEN_SEED = 20260713
STANDARD_N = 50

COMET_MODELL = os.environ.get("COMET_MODELL", "Unbabel/wmt22-comet-da")


def finde_artefakte(run_id: str | None) -> Path:
    kandidaten = config.finde_laufdateien("runs_*.artefakte.jsonl")
    if not kandidaten:
        raise SystemExit(
            f"Keine Artefakt-Datei in {config.RUNS_DIR}.\n"
            f"Zuerst einen Lauf ausfuehren: python benchmark/pipeline.py --mock")
    if run_id:
        treffer = [p for p in kandidaten if run_id in p.name]
        if not treffer:
            raise SystemExit(
                f"Kein Lauf gefunden fuer --run {run_id}.\n"
                f"Vorhanden: {', '.join(p.parent.name for p in kandidaten)}")
        return treffer[0]
    return max(kandidaten, key=lambda p: p.stat().st_mtime)


def lade_uebersetzungen(pfad: Path, nur_erster_durchlauf: bool = True) -> list[dict]:
    eintraege = []
    with pfad.open(encoding="utf-8") as fh:
        for zeile in fh:
            if not zeile.strip():
                continue
            a = json.loads(zeile)
            if not a.get("uebersetzung_mt_en"):
                continue
            if nur_erster_durchlauf and a.get("run_idx") != 0:
                continue
            eintraege.append(a)
    return eintraege


def pruefe_uebersetzungs_determinismus(alle: list[dict]) -> dict:
    nach_aufgabe: dict[str, set] = collections.defaultdict(set)
    for e in alle:
        nach_aufgabe[e["task_id"]].add(e.get("uebersetzung_mt_en") or "")
    mehrfach = {t: v for t, v in nach_aufgabe.items() if len(v) > 1}

    def normiert(s: str) -> str:
        return "".join(s.split()).lower().replace(",", "").replace(".", "")

    nur_form = sum(1 for v in mehrfach.values() if len({normiert(x) for x in v}) == 1)
    aehnlich = []
    for v in mehrfach.values():
        vals = sorted(v)
        aehnlich.append(min(
            difflib.SequenceMatcher(None, vals[i], vals[j]).ratio()
            for i in range(len(vals)) for j in range(i + 1, len(vals))))
    aehnlich.sort()
    n = len(nach_aufgabe)
    return {
        "n_aufgaben": n,
        "n_identisch": n - len(mehrfach),
        "n_abweichend": len(mehrfach),
        "quote_identisch_prozent": round(100.0 * (n - len(mehrfach)) / n, 1) if n else None,
        "n_abweichend_nur_form": nur_form,
        "aehnlichkeit_min": round(aehnlich[0], 3) if aehnlich else None,
        "aehnlichkeit_median": round(aehnlich[len(aehnlich) // 2], 3) if aehnlich else None,
    }


def ziehe_stichprobe(eintraege: list[dict], komplexitaet: dict, n: int) -> list[dict]:
    nach_stufe: dict[str, list[dict]] = collections.defaultdict(list)
    for e in eintraege:
        k = komplexitaet.get(f"{e['task_index']:03d}")
        stufe = k["stufe"] if k else config.COMPLEXITY_UNKNOWN
        e["_stufe"] = stufe
        nach_stufe[stufe].append(e)

    stufen = [s for s in config.COMPLEXITY_LEVELS if nach_stufe.get(s)]
    stufen += [s for s in nach_stufe if s not in stufen]
    if not stufen:
        return []

    rng = random.Random(STICHPROBEN_SEED)
    pro_stufe = max(1, n // len(stufen))
    gezogen: list[dict] = []
    for stufe in stufen:
        pool = sorted(nach_stufe[stufe], key=lambda e: e["task_index"])
        gezogen += rng.sample(pool, min(pro_stufe, len(pool)))
    if len(gezogen) < n:
        rest = sorted((e for e in eintraege if e not in gezogen),
                      key=lambda e: e["task_index"])
        gezogen += rng.sample(rest, min(n - len(gezogen), len(rest)))
    return sorted(gezogen, key=lambda e: e["task_index"])


def pruefe_zahl_erhalt(eintraege: list[dict]) -> dict:
    geprueft = erhalten = 0
    verletzungen = []
    for e in eintraege:
        rueck = e.get("rueckuebersetzung_de")
        final = e.get("reasoning_final")
        if not rueck or not final:
            continue
        zahl_vorher = extract_final_number(final)
        zahl_nachher = extract_final_number(rueck)
        if zahl_vorher is None:
            continue
        geprueft += 1
        if zahl_vorher == zahl_nachher:
            erhalten += 1
        else:
            verletzungen.append({
                "task_index": e["task_index"],
                "zahl_vor_rueckuebersetzung": zahl_vorher,
                "zahl_nach_rueckuebersetzung": zahl_nachher,
            })
    return {
        "n_geprueft": geprueft,
        "n_zahl_erhalten": erhalten,
        "quote_prozent": round(100.0 * erhalten / geprueft, 1) if geprueft else None,
        "verletzungen": verletzungen[:20],
        "n_verletzungen": len(verletzungen),
    }


def bewerte_mit_comet(stichprobe: list[dict]) -> dict | None:
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        return None
    lokal = Path(COMET_MODELL)
    if lokal.is_dir():
        pfad = lokal / "checkpoints" / "model.ckpt"
        if not pfad.is_file():
            raise SystemExit(
                f"COMET_MODELL zeigt auf {lokal}, dort fehlt aber "
                f"checkpoints/model.ckpt.")
        print(f"  COMET-Modell wird geladen (lokal): {pfad}")
        pfad = str(pfad)
        nur_lokal = True
    else:
        print(f"  COMET-Modell wird geladen: {COMET_MODELL} (Download beim ersten Mal)")
        pfad = download_model(COMET_MODELL)
        nur_lokal = False
    modell = load_from_checkpoint(pfad, local_files_only=nur_lokal)
    kennung = os.environ.get("COMET_MODELL_KENNUNG", "Unbabel/wmt22-comet-da")
    with open(pfad, "rb") as fh:
        pruefsumme = hashlib.sha256(fh.read()).hexdigest()
    daten = [{"src": e["uebersetzung_src_de"],
              "mt": e["uebersetzung_mt_en"],
              "ref": e["uebersetzung_ref_en"]} for e in stichprobe]
    ausgabe = modell.predict(daten, batch_size=8, gpus=0)
    werte = list(ausgabe["scores"])
    sortiert = sorted(werte)
    return {
        "modell": kennung,
        "modell_bezug": "lokaler Checkpoint" if nur_lokal else "Hugging Face",
        "checkpoint_sha256": pruefsumme,
        "n": len(werte),
        "mittelwert": round(sum(werte) / len(werte), 4),
        "median": round(sortiert[len(sortiert) // 2], 4),
        "min": round(min(werte), 4),
        "max": round(max(werte), 4),
        "je_aufgabe": [{"task_index": e["task_index"], "stufe": e["_stufe"],
                        "comet": round(w, 4)}
                       for e, w in zip(stichprobe, werte)],
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="COMET-Stichprobe und Zahl-Erhalt-Check der Pivot-Uebersetzung.")
    ap.add_argument("--run", default=None, help="run_id (Standard: neuester Lauf)")
    ap.add_argument("--n", type=int, default=STANDARD_N,
                    help=f"Stichprobengroesse (Standard: {STANDARD_N})")
    args = ap.parse_args()

    art_pfad = finde_artefakte(args.run)
    print(f"Artefakte: {art_pfad.name}")
    ist_mock = "MOCK" in art_pfad.name
    if ist_mock:
        print("  WARNUNG: MOCK-Lauf - die 'Uebersetzung' ist die Identitaet.\n"
              "  Ergebnisse sind ein Flusstest, KEINE Qualitaetsaussage.")

    eintraege = lade_uebersetzungen(art_pfad, nur_erster_durchlauf=True)
    alle_laeufe = lade_uebersetzungen(art_pfad, nur_erster_durchlauf=False)
    if not eintraege:
        raise SystemExit(
            "Keine Uebersetzungs-Artefakte gefunden. Enthielt der Lauf die "
            "Bedingung 2_pivot_en?")
    print(f"  Aufgaben mit Uebersetzung: {len(eintraege)} "
          f"| Pivot-Laeufe gesamt: {len(alle_laeufe)}")

    komplexitaet = config.load_complexity()
    stichprobe = ziehe_stichprobe(eintraege, komplexitaet, args.n)
    verteilung = collections.Counter(e["_stufe"] for e in stichprobe)
    print(f"  Stichprobe: {len(stichprobe)} Aufgaben "
          f"(geschichtet: {dict(verteilung)}, Seed {STICHPROBEN_SEED})")

    print("\n[1/3] Determinismus der Aufgabenuebersetzung:")
    determinismus = pruefe_uebersetzungs_determinismus(alle_laeufe)
    print(f"  {determinismus['n_identisch']}/{determinismus['n_aufgaben']} "
          f"({determinismus['quote_identisch_prozent']} %) ueber alle Durchlaeufe "
          f"identisch; {determinismus['n_abweichend']} abweichend "
          f"(davon {determinismus['n_abweichend_nur_form']} nur Form), "
          f"Aehnlichkeit min {determinismus['aehnlichkeit_min']} / "
          f"median {determinismus['aehnlichkeit_median']}")

    print("\n[2/3] Zahl-Erhalt der Rueckuebersetzung (ueber ALLE Durchlaeufe):")
    zahl_erhalt = pruefe_zahl_erhalt(alle_laeufe)
    if zahl_erhalt["n_geprueft"]:
        print(f"  {zahl_erhalt['n_zahl_erhalten']}/{zahl_erhalt['n_geprueft']} "
              f"({zahl_erhalt['quote_prozent']} %) behalten die Loesung unveraendert")
        if zahl_erhalt["n_verletzungen"]:
            print(f"  {zahl_erhalt['n_verletzungen']} Verletzung(en), erste: "
                  f"{zahl_erhalt['verletzungen'][:3]}")
    else:
        print("  keine bewertbaren Paare (kein extrahierbares Ergebnis)")

    print("\n[3/3] Referenzbasierte COMET-Bewertung:")
    comet = bewerte_mit_comet(stichprobe)
    if comet is None:
        print("  UEBERSPRUNGEN: Paket 'unbabel-comet' nicht installiert.\n"
              "  Installation (beaufsichtigt, zieht PyTorch nach):\n"
              "      python -m pip install \"unbabel-comet>=2.2\"\n"
              "  Die bewertungsfertige Stichprobe wird unten geschrieben; es wird\n"
              "  KEIN Qualitaetswert geschaetzt.")
    else:
        print(f"  n={comet['n']} | Mittelwert {comet['mittelwert']} | "
              f"Median {comet['median']} | Spanne {comet['min']}-{comet['max']}")

    bericht = {
        "erzeugt_utc": datetime.now(timezone.utc).isoformat(),
        "quelle_artefakte": art_pfad.name,
        "mock": ist_mock,
        "stichprobe": {
            "n": len(stichprobe),
            "seed": STICHPROBEN_SEED,
            "schichtung": "nach Komplexitaetsstufe",
            "verteilung": dict(verteilung),
            "task_indizes": [e["task_index"] for e in stichprobe],
        },
        "n_pivot_laeufe": len(alle_laeufe),
        "uebersetzungs_determinismus": determinismus,
        "zahl_erhalt_rueckuebersetzung": zahl_erhalt,
        "comet": comet,
        "bewertungsfertige_stichprobe": [
            {"task_index": e["task_index"], "stufe": e["_stufe"],
             "src_de": e["uebersetzung_src_de"],
             "mt_en": e["uebersetzung_mt_en"],
             "ref_en": e["uebersetzung_ref_en"]}
            for e in stichprobe
        ],
    }
    ziel = art_pfad.parent / f"{art_pfad.name.split('.')[0]}.comet.json"
    ziel.write_text(json.dumps(bericht, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBericht geschrieben: {ziel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
