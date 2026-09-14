from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
import pipeline


def quantil(werte: list[float], q: float) -> float:
    if not werte:
        return float("nan")
    s = sorted(werte)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = int(pos)
    frac = pos - lo
    if lo + 1 < len(s):
        return float(s[lo] + frac * (s[lo + 1] - s[lo]))
    return float(s[lo])


def kennzahlen(werte: list[float]) -> dict:
    if not werte:
        return {"n": 0}
    return {
        "n": len(werte),
        "median": round(quantil(werte, 0.5), 4),
        "q1": round(quantil(werte, 0.25), 4),
        "q3": round(quantil(werte, 0.75), 4),
        "min": round(min(werte), 4),
        "max": round(max(werte), 4),
        "mittel": round(sum(werte) / len(werte), 4),
    }


def messung_server(paare, limit: int | None):
    client = pipeline.LMStudioClient(
        config.API_BASE, config.API_KEY, config.MODEL_ID, config.REQUEST_TIMEOUT_S)

    meta = pipeline.pruefe_modellserver(client)

    def prompt_tokens(text: str) -> int:
        r = client.chat([{"role": "user", "content": text}],
                        temperature=0.0, max_tokens=1)
        return int(r["prompt_tokens"])

    overhead = prompt_tokens("")
    print(f"Template-Overhead (leerer Nutzerinhalt): {overhead} Token")

    def netto(text: str) -> int:
        return max(prompt_tokens(text) - overhead, 0)

    verfahren = {
        "modus": "server",
        "beschreibung": ("prompt_tokens am laufenden LM-Studio-Server "
                         "(max_tokens=1), abzüglich des konstanten "
                         "Template-Overheads (leerer Nutzerinhalt)."),
        "chat_template": True,
        "template_overhead_tokens": overhead,
        "endpunkt": config.API_BASE,
    }
    modell = {
        "model_id": config.MODEL_ID,
        "quantisierung": meta.get("quantisierung"),
        "format": meta.get("format"),
        "loaded_context_length": meta.get("loaded_context_length"),
        "quelle": meta.get("quelle", config.API_BASE),
    }
    return _durchlaufen(paare, limit, netto, netto, verfahren, modell)


def messung_offline(paare, limit: int | None, modell_id: str):
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise SystemExit(
            "transformers fehlt. Für den Offline-Weg: "
            "python -m pip install transformers\n"
            "Oder den Server-Weg nutzen (ohne --offline).")
    tok = AutoTokenizer.from_pretrained(modell_id)

    def netto(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    verfahren = {
        "modus": "offline",
        "beschreibung": ("transformers.AutoTokenizer, reiner Aufgabentext ohne "
                         "Chat-Template (add_special_tokens=False)."),
        "chat_template": False,
        "hf_modell": modell_id,
    }
    modell = {"model_id": modell_id, "quelle": "huggingface:" + modell_id}
    return _durchlaufen(paare, limit, netto, netto, verfahren, modell)


def _durchlaufen(paare, limit, netto_de, netto_en, verfahren, modell):
    komplexitaet = config.load_complexity()
    paare = paare[:limit] if limit else paare
    n = len(paare)
    zeilen = []
    for i, (task_de, task_en) in enumerate(paare, start=1):
        n_de = netto_de(task_de["question"])
        n_en = netto_en(task_en["question"])
        k = komplexitaet.get(f"{task_de['index']:03d}")
        stufe = k["stufe"] if k else config.COMPLEXITY_UNKNOWN
        zeilen.append({
            "index": task_de["index"],
            "task_id_de": task_de["task_id"],
            "task_id_en": task_en["task_id"],
            "stufe": stufe,
            "tokens_de": n_de,
            "tokens_en": n_en,
            "verhaeltnis_de_en": round(n_de / n_en, 4) if n_en else None,
        })
        if i % 25 == 0 or i == n:
            print(f"  [{i}/{n}] gemessen", file=sys.stderr)
    return zeilen, verfahren, modell


def auswerten(zeilen: list[dict]) -> dict:
    verh = [z["verhaeltnis_de_en"] for z in zeilen if z["verhaeltnis_de_en"]]
    de = [z["tokens_de"] for z in zeilen]
    en = [z["tokens_en"] for z in zeilen]

    nach_stufe = {}
    for stufe in config.COMPLEXITY_LEVELS + [config.COMPLEXITY_UNKNOWN]:
        gruppe = [z for z in zeilen if z["stufe"] == stufe]
        if not gruppe:
            continue
        g_verh = [z["verhaeltnis_de_en"] for z in gruppe if z["verhaeltnis_de_en"]]
        nach_stufe[stufe] = {
            "n": len(gruppe),
            "median_verhaeltnis": round(quantil(g_verh, 0.5), 4) if g_verh else None,
            "median_tokens_de": round(quantil([z["tokens_de"] for z in gruppe], 0.5), 2),
            "median_tokens_en": round(quantil([z["tokens_en"] for z in gruppe], 0.5), 2),
        }

    return {
        "verhaeltnis_de_zu_en": kennzahlen(verh),
        "tokens_de": {**kennzahlen(de), "summe": sum(de)},
        "tokens_en": {**kennzahlen(en), "summe": sum(en)},
        "nach_komplexitaet": nach_stufe,
    }


def bericht_schreiben(pfad: Path, verfahren, modell, material, kz, zeilen):
    bericht = {
        "erzeugt_utc": datetime.now(timezone.utc).isoformat(),
        "zweck": ("Tokenisierungsaufschlag des Deutschen gegenüber dem Englischen "
                  "unter dem eingesetzten Tokenizer (Kap. 2.3 / 3.3 / 6.2)"),
        "verfahren": verfahren,
        "modell": modell,
        "material": material,
        "kennzahlen": kz,
        "je_aufgabe": zeilen,
        "grenze": ("Gemessen ist die EINGABESEITE (Aufgabentexte). Der Aufschlag "
                   "auf der Ausgabeseite (erzeugte Gedankenspuren) folgt aus der "
                   "Hauptkampagne; andere Tokenizer verschieben die Absolutwerte "
                   "(Petrov et al. 2023: Richtung über Tokenizer hinweg stabil)."),
    }
    pfad.write_text(json.dumps(bericht, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return bericht


def konsolen_zusammenfassung(kz):
    v = kz["verhaeltnis_de_zu_en"]
    print("\n=== Tokenisierungsaufschlag DE/EN (eingesetzter Tokenizer) ===")
    print(f"  Aufgaben (Paare)     : n = {v.get('n')}")
    print(f"  Verhältnis DE/EN     : Median {v.get('median')}  "
          f"(Q1 {v.get('q1')} – Q3 {v.get('q3')}; Spanne {v.get('min')}–{v.get('max')})")
    print(f"  Tokens DE (Median)   : {kz['tokens_de'].get('median')}")
    print(f"  Tokens EN (Median)   : {kz['tokens_en'].get('median')}")
    print("  Nach Komplexität     :")
    for stufe, s in kz["nach_komplexitaet"].items():
        print(f"    {stufe:9s} n={s['n']:>3}  Median DE/EN = {s['median_verhaeltnis']}")


def main():
    ap = argparse.ArgumentParser(
        description="Tokenisierungsaufschlag DE/EN unter dem eingesetzten Tokenizer.")
    ap.add_argument("--offline", action="store_true",
                    help="HF-Tokenizer (transformers) statt Server-Weg messen.")
    ap.add_argument("--hf-modell", default="Qwen/Qwen3.5-9B",
                    help="HF-Modell-ID für --offline (Default: Qwen/Qwen3.5-9B).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Nur die ersten N Aufgabenpaare messen (Ausprobieren).")
    ap.add_argument("--out",
                    default=str(Path(__file__).resolve().parent / "tokenisierung_bericht.json"),
                    help="Zielpfad des JSON-Berichts (Default: benchmark/, versioniert "
                         "wie sprachverifikation_bericht.json; datensatz/ ist gitignored).")
    ap.add_argument("--api-base", default=None,
                    help="Server-URL für den Server-Weg (überschreibt config.API_BASE "
                         "nur zur Laufzeit, ändert die Datei/den Config-Hash NICHT). "
                         "Z. B. http://localhost:1234/v1")
    args = ap.parse_args()

    if args.api_base:
        config.API_BASE = args.api_base

    paare = pipeline.load_task_pairs()
    if args.offline:
        zeilen, verfahren, modell = messung_offline(paare, args.limit, args.hf_modell)
    else:
        zeilen, verfahren, modell = messung_server(paare, args.limit)

    kz = auswerten(zeilen)
    material = {
        "quelle": "MGSM-Aufgabentexte (de/en), positionstreu gepaart",
        "n_aufgaben": len(zeilen),
        "limit": args.limit,
    }
    out = Path(args.out)
    bericht_schreiben(out, verfahren, modell, material, kz, zeilen)
    konsolen_zusammenfassung(kz)
    print(f"\nBericht geschrieben: {out}")


if __name__ == "__main__":
    main()
