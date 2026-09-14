from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import config

KONFIDENZ_GENAUIGKEIT = 0.95
ZUSATZVERGLEICHE = [("2_pivot_en", "3_gemischt")]
ANZAHL_VERGLEICHE = 3 + len(ZUSATZVERGLEICHE)
ALPHA_FAMILIE = 0.05
ALPHA_EINZEL = ALPHA_FAMILIE / ANZAHL_VERGLEICHE
BOOTSTRAP_B = 10000
BOOTSTRAP_SEED = 20260713
REFERENZBEDINGUNG = "1_nativ_de"

AUSGABE_DIR = config.REPO_ROOT / "auswertung"

BEDINGUNG_STIL = {
    "1_nativ_de":    {"farbe": "0072B2", "muster": "north east lines"},
    "2_pivot_en":    {"farbe": "D55E00", "muster": "crosshatch"},
    "3_gemischt":    {"farbe": "009E73", "muster": "dots"},
    "4_referenz_en": {"farbe": "CC79A7", "muster": "horizontal lines"},
}


def z_wert(konfidenz: float) -> float:
    return statistics.NormalDist().inv_cdf(1 - (1 - konfidenz) / 2)


def wilson_intervall(k: int, n: int, konfidenz: float = KONFIDENZ_GENAUIGKEIT
                     ) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    z = z_wert(konfidenz)
    p = k / n
    nenner = 1 + z * z / n
    mitte = (p + z * z / (2 * n)) / nenner
    halbe_breite = (z / nenner) * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return p, max(0.0, mitte - halbe_breite), min(1.0, mitte + halbe_breite)


def streuung(werte: list[float]) -> dict:
    if not werte:
        return {"n": 0, "mittelwert": None, "sd": None, "median": None,
                "q1": None, "q3": None, "iqr": None, "min": None, "max": None}
    sortiert = sorted(werte)
    n = len(sortiert)
    if n >= 4:
        q1, _, q3 = statistics.quantiles(sortiert, n=4, method="inclusive")
    else:
        q1 = q3 = statistics.median(sortiert)
    return {
        "n": n,
        "mittelwert": statistics.fmean(sortiert),
        "sd": statistics.stdev(sortiert) if n > 1 else 0.0,
        "median": statistics.median(sortiert),
        "q1": q1, "q3": q3, "iqr": q3 - q1,
        "min": sortiert[0], "max": sortiert[-1],
    }


def gepaarter_cluster_bootstrap(je_aufgabe: dict[str, dict[str, list[int]]],
                                bedingung_a: str, bedingung_b: str,
                                konfidenz: float) -> dict:
    aufgaben = [t for t, d in je_aufgabe.items()
                if d.get(bedingung_a) and d.get(bedingung_b)]
    if not aufgaben:
        return {"differenz": None, "ci_unten": None, "ci_oben": None,
                "n_aufgaben": 0, "signifikant": None}

    def genauigkeit(menge: list[str], bedingung: str) -> float:
        treffer = gesamt = 0
        for t in menge:
            laeufe = je_aufgabe[t][bedingung]
            treffer += sum(laeufe)
            gesamt += len(laeufe)
        return treffer / gesamt if gesamt else 0.0

    punkt = genauigkeit(aufgaben, bedingung_b) - genauigkeit(aufgaben, bedingung_a)

    rng = random.Random(BOOTSTRAP_SEED)
    n = len(aufgaben)
    verteilung = []
    for _ in range(BOOTSTRAP_B):
        ziehung = [aufgaben[rng.randrange(n)] for _ in range(n)]
        verteilung.append(genauigkeit(ziehung, bedingung_b)
                          - genauigkeit(ziehung, bedingung_a))
    verteilung.sort()
    unten_idx = int((1 - konfidenz) / 2 * BOOTSTRAP_B)
    oben_idx = min(BOOTSTRAP_B - 1, int((1 - (1 - konfidenz) / 2) * BOOTSTRAP_B))
    ci_unten, ci_oben = verteilung[unten_idx], verteilung[oben_idx]
    return {
        "differenz": punkt,
        "ci_unten": ci_unten, "ci_oben": ci_oben,
        "konfidenz": konfidenz,
        "n_aufgaben": n,
        "signifikant": not (ci_unten <= 0.0 <= ci_oben),
    }


def _durchschnittsraenge(werte: list[float]) -> list[float]:
    reihenfolge = sorted(range(len(werte)), key=lambda i: werte[i])
    raenge = [0.0] * len(werte)
    i = 0
    while i < len(werte):
        j = i
        while j + 1 < len(werte) and werte[reihenfolge[j + 1]] == werte[reihenfolge[i]]:
            j += 1
        mittel = (i + j) / 2 + 1
        for k in range(i, j + 1):
            raenge[reihenfolge[k]] = mittel
        i = j + 1
    return raenge


def spearman(xs: list[float], ys: list[float]) -> tuple[float | None, int]:
    n = len(xs)
    if n < 3:
        return None, n
    rx = _durchschnittsraenge(xs)
    ry = _durchschnittsraenge(ys)
    mx = statistics.fmean(rx)
    my = statistics.fmean(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        return None, n
    return sxy / (sxx * syy) ** 0.5, n


def finde_lauf(run_id: str | None, erlaube_mock: bool) -> Path:
    alle = config.finde_laufdateien("runs_*.csv")
    if run_id:
        treffer = [p for p in alle if run_id in p.name]
        if not treffer:
            raise SystemExit(
                f"Kein Lauf gefunden fuer --run {run_id}.\n"
                f"Vorhanden: {', '.join(p.parent.name for p in alle) or '(keine)'}")
        return treffer[0]

    kandidaten = [p for p in alle
                  if not p.name.startswith(f"runs_{config.RUN_PRAEFIX_MINI}_")]
    if not erlaube_mock:
        kandidaten = [p for p in kandidaten if config.RUN_PRAEFIX_MOCK not in p.name]
    if not kandidaten:
        raise SystemExit(
            f"Keine auswertbaren Roh-Logs in {config.RUNS_DIR}.\n"
            f"Gefunden: {', '.join(p.parent.name for p in alle) or '(keine)'}\n"
            f"Pilotlaeufe (mini_) und MOCK-Laeufe werden nicht automatisch "
            f"ausgewertet; einen davon gezielt auswerten: --run <run_id> "
            f"(MOCK zusaetzlich mit --erlaube-mock).")
    return max(kandidaten, key=lambda p: p.stat().st_mtime)


def lade_zeilen(pfad: Path) -> list[dict]:
    with pfad.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def ist_mock_lauf(pfad: Path, zeilen: list[dict]) -> bool:
    if "MOCK" in pfad.name:
        return True
    return any(als_int(z.get("mock"), 0) == 1 for z in zeilen)


def als_int(wert: str, standard=None):
    try:
        return int(wert)
    except (TypeError, ValueError):
        return standard


def als_float(wert: str, standard=None):
    try:
        return float(wert)
    except (TypeError, ValueError):
        return standard


def berechne_kennzahlen(zeilen: list[dict]) -> dict:
    bedingungen = [k for k in config.CONDITIONS
                   if any(z["condition"] == k for z in zeilen)]

    fehlerhaft = [z for z in zeilen if z.get("error")]
    gueltig = [z for z in zeilen if not z.get("error")]
    verifiziert = [z for z in gueltig if als_int(z.get("lang_verified"), 0) == 1]

    stichprobe = {}
    for b in bedingungen:
        zb = [z for z in zeilen if z["condition"] == b]
        gb = [z for z in gueltig if z["condition"] == b]
        stichprobe[b] = {
            "name": config.CONDITIONS[b]["name"],
            "nummer": config.CONDITIONS[b]["nummer"],
            "n_laeufe_gesamt": len(zb),
            "n_laeufe_gueltig": len(gb),
            "n_aufgaben": len({z["task_index"] for z in gb}),
            "n_durchlaeufe_je_aufgabe": len({z["run_idx"] for z in gb}),
            "n_fehler": len([z for z in zb if z.get("error")]),
            "n_sprachverifikation_fehlgeschlagen":
                len([z for z in gb if als_int(z.get("lang_verified"), 0) != 1]),
            "n_gekuerzt": len([z for z in gb if als_int(z.get("truncated"), 0) == 1]),
            "n_terminierend": len([z for z in gb if als_int(z.get("truncated"), 0) != 1]),
        }

    def genauigkeit_fuer(menge: list[dict]) -> dict:
        k = sum(als_int(z.get("correct"), 0) for z in menge)
        n = len(menge)
        p, u, o = wilson_intervall(k, n)
        return {"n": n, "k": k, "genauigkeit": p, "ci_unten": u, "ci_oben": o}

    stufen = [s for s in config.COMPLEXITY_LEVELS
              if any(z.get("complexity") == s for z in gueltig)]
    weitere = sorted({z.get("complexity") for z in gueltig} - set(stufen) - {None})
    stufen_alle = stufen + list(weitere)

    genauigkeit = {}
    for b in bedingungen:
        gb = [z for z in gueltig if z["condition"] == b]
        genauigkeit[b] = {
            "gesamt": genauigkeit_fuer(gb),
            "je_stufe": {s: genauigkeit_fuer([z for z in gb if z.get("complexity") == s])
                         for s in stufen_alle},
            "nur_verifiziert": genauigkeit_fuer(
                [z for z in verifiziert if z["condition"] == b]),
        }

    je_aufgabe: dict[str, dict[str, list[int]]] = {}
    for z in gueltig:
        je_aufgabe.setdefault(z["task_index"], {}).setdefault(
            z["condition"], []).append(als_int(z.get("correct"), 0))

    konfidenz_effekt = 1 - ALPHA_EINZEL
    effektgroessen = {}
    if REFERENZBEDINGUNG in bedingungen:
        for b in bedingungen:
            if b == REFERENZBEDINGUNG:
                continue
            effektgroessen[b] = gepaarter_cluster_bootstrap(
                je_aufgabe, REFERENZBEDINGUNG, b, konfidenz_effekt)

    effektgroessen_paare = {}
    for bezug, vergleich in ZUSATZVERGLEICHE:
        if bezug in bedingungen and vergleich in bedingungen:
            effektgroessen_paare[f"{vergleich}__vs__{bezug}"] = {
                "bezug": bezug, "vergleich": vergleich,
                **gepaarter_cluster_bootstrap(
                    je_aufgabe, bezug, vergleich, konfidenz_effekt)}

    token_felder = {
        "reasoning_out": "tokens_reasoning_out",
        "reasoning_in": "tokens_reasoning_in",
        "translation_out": "tokens_translation_out",
        "translation_in": "tokens_translation_in",
    }
    latenz_felder = {
        "reasoning_ms": "latency_reasoning_ms",
        "translation_ms": "latency_translation_ms",
        "gesamt_ms": "latency_total_ms",
    }
    def gesamt_token(z: dict) -> int:
        return sum(als_int(z.get(f), 0) for f in token_felder.values())

    token = {}
    latenz = {}
    for b in bedingungen:
        gb = [z for z in gueltig if z["condition"] == b]
        term = [z for z in gb if als_int(z.get("truncated"), 0) != 1]
        token[b] = {name: streuung([als_int(z.get(feld), 0) for z in term])
                    for name, feld in token_felder.items()}
        token[b]["gesamt"] = streuung([gesamt_token(z) for z in term])
        token[b]["gesamt_je_stufe"] = {
            s: streuung([gesamt_token(z) for z in term if z.get("complexity") == s])
            for s in stufen_alle}
        latenz[b] = {name: streuung([als_int(z.get(feld), 0) for z in term])
                     for name, feld in latenz_felder.items()}

    sprachen = {}
    for b in bedingungen:
        gb = [z for z in gueltig if z["condition"] == b]
        erkannt: dict[str, int] = {}
        for z in gb:
            s = z.get("reasoning_lang_detected") or "unknown"
            erkannt[s] = erkannt.get(s, 0) + 1
        k = len([z for z in gb if als_int(z.get("lang_verified"), 0) == 1])
        p, u, o = wilson_intervall(k, len(gb))
        anteile = [als_float(z.get("lang_anteil_ziel")) for z in gb]
        anteile = [a for a in anteile if a is not None]
        abdeckungen = [als_float(z.get("lang_abdeckung")) for z in gb]
        abdeckungen = [a for a in abdeckungen if a is not None]
        sprachen[b] = {
            "erwartet": config.CONDITIONS[b]["reasoning_lang"],
            "n": len(gb), "k_verifiziert": k,
            "quote": p, "ci_unten": u, "ci_oben": o,
            "erkannte_sprachen": dict(sorted(erkannt.items(), key=lambda kv: -kv[1])),
            "anteil_ziel": streuung(anteile),
            "abdeckung": streuung(abdeckungen),
        }

    terminierung = {}
    for b in bedingungen:
        gb = [z for z in gueltig if z["condition"] == b]
        n = len(gb)
        k = len([z for z in gb if als_int(z.get("truncated"), 0) != 1])
        p, u, o = wilson_intervall(k, n)
        terminierung[b] = {
            "n": n, "k_terminiert": k, "n_gekuerzt": n - k,
            "quote": p, "ci_unten": u, "ci_oben": o,
            "mehrheit_gekuerzt": n > 0 and (n - k) > n / 2,
        }

    def stratum_kennzahlen(menge: list[dict]) -> dict:
        return {
            "n": len(menge),
            "genauigkeit": genauigkeit_fuer(menge),
            "token_gesamt": streuung([gesamt_token(z) for z in menge]),
            "latenz_gesamt": streuung(
                [als_int(z.get("latency_total_ms"), 0) for z in menge]),
        }

    stratifizierung = {}
    for b in bedingungen:
        gb = [z for z in gueltig if z["condition"] == b]
        treu = [z for z in gb if als_int(z.get("lang_verified"), 0) == 1]
        drift = [z for z in gb if als_int(z.get("lang_verified"), 0) != 1]
        stratifizierung[b] = {
            "kriterium": "lang_verified (dominierendes Sprachurteil == Zielsprache)",
            "sprachtreu": stratum_kennzahlen(treu),
            "gedriftet": stratum_kennzahlen(drift),
        }

    korrelation = {}
    for b in bedingungen:
        gb = [z for z in gueltig if z["condition"] == b]
        paare = [(als_float(z.get("lang_anteil_ziel")),
                  gesamt_token(z), als_int(z.get("correct"), 0))
                 for z in gb]
        paare = [(a, t, c) for a, t, c in paare if a is not None]
        anteile = [a for a, _, _ in paare]
        rho_token, n_token = spearman(anteile, [t for _, t, _ in paare])
        rho_correct, _ = spearman(anteile, [float(c) for _, _, c in paare])
        korrelation[b] = {
            "n": n_token,
            "rho_anteil_token": rho_token,
            "rho_anteil_correct": rho_correct,
        }

    return {
        "bedingungen": bedingungen,
        "stufen": stufen_alle,
        "n_zeilen_gesamt": len(zeilen),
        "n_gueltig": len(gueltig),
        "n_fehlerhaft": len(fehlerhaft),
        "stichprobe": stichprobe,
        "genauigkeit": genauigkeit,
        "effektgroessen": effektgroessen,
        "effektgroessen_paare": effektgroessen_paare,
        "token": token,
        "latenz": latenz,
        "sprachverifikation": sprachen,
        "terminierung": terminierung,
        "stratifizierung": stratifizierung,
        "korrelation": korrelation,
        "verfahren": {
            "konfidenz_genauigkeit": KONFIDENZ_GENAUIGKEIT,
            "intervall_genauigkeit": "Wilson-Score",
            "referenzbedingung": REFERENZBEDINGUNG,
            "effekt_verfahren": "gepaarter, geclusterter Bootstrap "
                                "(Ziehungseinheit: Aufgabe)",
            "bootstrap_b": BOOTSTRAP_B,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "mehrfachvergleiche": f"Bonferroni ueber {ANZAHL_VERGLEICHE} Vergleiche "
                                  f"(drei gegen {REFERENZBEDINGUNG}, dazu "
                                  + ", ".join(f"{v} gegen {b}"
                                              for b, v in ZUSATZVERGLEICHE) + ")",
            "alpha_einzel": ALPHA_EINZEL,
            "konfidenz_effekt": konfidenz_effekt,
        },
    }


KOPF_MOCK = (
    "%\n"
    "% !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
    "% !!  MOCK-DATEN - KEINE MESSERGEBNISSE. NICHT IN DIE ARBEIT UEBERNEHMEN.\n"
    "% !!  Erzeugt aus einem Flusstest ohne Modellaufruf. Jede Zahl in dieser\n"
    "% !!  Datei ist bedeutungslos.\n"
    "% !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
    "%\n")

KOPF_PILOT = (
    "%\n"
    "% !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
    "% !!  PILOTLAUF - FUNKTIONSNACHWEIS, KEIN ERGEBNIS DER ARBEIT.\n"
    "% !!  Erzeugt aus einer Kleinststichprobe (wenige Aufgaben je Bedingung,\n"
    "% !!  ein Durchlauf). Die Werte sind echt gemessen, tragen aber KEINE\n"
    "% !!  Aussage. NICHT in die Arbeit uebernehmen.\n"
    "% !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
    "%\n")


def ist_pilotlauf(pfad: Path, zeilen: list[dict]) -> bool:
    run_ids = {z.get("run_id", "") for z in zeilen}
    return (pfad.name.startswith(f"runs_{config.RUN_PRAEFIX_MINI}_")
            or any(r.startswith(f"{config.RUN_PRAEFIX_MINI}_") for r in run_ids))


def pz(wert: float | None, stellen: int = 1) -> str:
    if wert is None:
        return "--"
    return f"{100 * wert:.{stellen}f}".replace(".", ",")


def zahl(wert: float | None, stellen: int = 0) -> str:
    if wert is None:
        return "--"
    return f"{wert:,.{stellen}f}".replace(",", " ").replace(".", ",")


def komma(wert: float | None, stellen: int = 2) -> str:
    if wert is None:
        return "--"
    return f"{wert:.{stellen}f}".replace(".", ",")


SPALTE_BEDINGUNG = "l"
SPALTE_BEDINGUNG_UMBRUCH = "L{2.6cm}"
SPALTE_BEDINGUNG_ENG = "L{1.9cm}"


def kopfzelle(*zeilen: str) -> str:
    if len(zeilen) == 1:
        return f"\\textbf{{{zeilen[0]}}}"
    inhalt = "\\\\".join(f"\\textbf{{{z}}}" for z in zeilen)
    return f"\\makecell{{{inhalt}}}"


def tabellengeruest(*, caption: str, label: str, spalten: str, kopf: str,
                    koerper: str, groesse: str = "\\small") -> str:
    return (
        "\\begin{table}[H]\n"
        "  \\centering\n"
        f"  \\caption{caption}\n"
        f"  \\label{{{label}}}\n"
        f"  {groesse}\n"
        f"  \\begin{{tabular}}{{{spalten}}}\n"
        "    \\toprule\n"
        f"    {kopf} \\\\\n"
        "    \\midrule\n" + koerper + "\n"
        "    \\bottomrule\n"
        "  \\end{tabular}\n"
        "\\end{table}\n")


def schreibe(pfad: Path, inhalt: str, quelle: str, ist_mock: bool = False,
             ist_pilot: bool = False) -> None:
    pfad.parent.mkdir(parents=True, exist_ok=True)
    kopf = ""
    if ist_pilot:
        kopf = KOPF_PILOT + kopf
    if ist_mock:
        kopf = KOPF_MOCK + kopf
    pfad.write_text(kopf + inhalt, encoding="utf-8")
    marker = ("  [MOCK]" if ist_mock else "") + ("  [PILOT]" if ist_pilot else "")
    print(f"  {pfad.relative_to(config.REPO_ROOT)}{marker}")


def tabelle_stichprobe(k: dict, quelle: str) -> str:
    zeilen = []
    for b in k["bedingungen"]:
        s = k["stichprobe"][b]
        t = k["terminierung"][b]
        term = (f"{pz(t['quote'])} [{pz(t['ci_unten'])}; {pz(t['ci_oben'])}]"
                if t["n"] else "--")
        zeilen.append(
            f"    {s['nummer']} & {s['name']} & {s['n_aufgaben']} & "
            f"{s['n_durchlaeufe_je_aufgabe']} & {s['n_laeufe_gueltig']} & "
            f"{s['n_fehler']} & {s['n_sprachverifikation_fehlgeschlagen']} & "
            f"{s['n_gekuerzt']} & {term} \\\\")
    return tabellengeruest(
        caption=(
            "[Stichprobenumfang und Terminierungsrate je Bedingung]{"
            "Stichprobenumfang je Versuchsbedingung. „Läufe“ bezeichnet die Zahl der "
            "auswertbaren Einzelläufe (Aufgaben $\\times$ Durchläufe) nach Abzug der "
            "Fehlläufe. Läufe mit fehlgeschlagener Sprachverifikation bleiben in der "
            "Primäranalyse enthalten und werden hier gesondert ausgewiesen. "
            "„Gekürzt“ sind Läufe, die das Token-Budget erreichen, ohne eine Antwort "
            "zu formulieren (\\texttt{finish\\_reason} = \\texttt{length}); die "
            "„Terminierungsrate“ ist der Anteil der Läufe, die innerhalb des Budgets "
            "terminieren, mit 95-\\%-Wilson-Konfidenzintervall. Sie wird als "
            "gleichrangige Qualitätskennzahl geführt, damit ein nicht terminierender "
            "Lauf nicht stillschweigend als falsche Antwort zählt. "
            "Quelle: Eigene Darstellung.}"),
        label="tab:stichprobe",
        spalten=f"l{SPALTE_BEDINGUNG_UMBRUCH}rrrrrrr",
        kopf=" & ".join([
            kopfzelle("Nr."), kopfzelle("Bedingung"), kopfzelle("Auf-", "gaben"),
            kopfzelle("Durch-", "läufe"), kopfzelle("Läufe"), kopfzelle("Feh-", "ler"),
            kopfzelle("Sprachv.", "fehlg."), kopfzelle("ge-", "kürzt"),
            kopfzelle("Term. (\\%)")]),
        koerper="\n".join(zeilen),
        groesse="\\footnotesize")


def tabelle_genauigkeit(k: dict, quelle: str) -> str:
    stufen = k["stufen"]
    zeilen = []
    for b in k["bedingungen"]:
        g = k["genauigkeit"][b]
        s = k["stichprobe"][b]
        def zelle(e: dict) -> str:
            if not e["n"]:
                return "--"
            return (f"\\makecell[tr]{{{pz(e['genauigkeit'])} "
                    f"[{pz(e['ci_unten'])}; {pz(e['ci_oben'])}]\\\\"
                    f"{{\\scriptsize $n={e['n']}$}}}}")

        felder = [zelle(g["je_stufe"][stufe]) for stufe in stufen]
        felder.append(zelle(g["gesamt"]))
        zeilen.append(f"    {s['nummer']} & {s['name']} & " + " & ".join(felder) + " \\\\")
    return tabellengeruest(
        caption=(
            "[Genauigkeit je Bedingung und Komplexitätsstufe]{Genauigkeit "
            "(Anteil korrekt gelöster Läufe) je Versuchsbedingung und "
            "Komplexitätsstufe, in Prozent mit 95-\\%-Wilson-Konfidenzintervall "
            "in Klammern; $n$ = Zahl der zugrunde liegenden Einzelläufe. "
            "Komplexitätsstufe = Zahl der Rechenschritte der Referenzlösung "
            "($\\leq 2$ niedrig, 3--4 mittel, $\\geq 5$ hoch). "
            "Quelle: Eigene Darstellung.}"),
        label="tab:genauigkeit",
        spalten=f"l{SPALTE_BEDINGUNG_UMBRUCH}" + "r" * (len(stufen) + 1),
        kopf=" & ".join(
            [kopfzelle("Nr."), kopfzelle("Bedingung")]
            + [kopfzelle(s) for s in stufen] + [kopfzelle("gesamt")]),
        koerper="\n".join(zeilen))


def tabelle_effektgroessen(k: dict, quelle: str) -> str:
    if not k["effektgroessen"]:
        return "% Keine Effektgroessen: Referenzbedingung fehlt im Lauf.\n"
    v = k["verfahren"]
    zeilen = []
    ref_nr = config.CONDITIONS[REFERENZBEDINGUNG]["nummer"]
    for b, e in k["effektgroessen"].items():
        nr = config.CONDITIONS[b]["nummer"]
        name = config.CONDITIONS[b]["name"]
        if e["differenz"] is None:
            zeilen.append(f"    {nr} & {name} & -- & -- & -- \\\\")
            continue
        zeilen.append(
            f"    {nr} & {name} & {pz(e['differenz'])} & "
            f"[{pz(e['ci_unten'])}; {pz(e['ci_oben'])}] & "
            f"{'ja' if e['signifikant'] else 'nein'} \\\\")
    for e in k.get("effektgroessen_paare", {}).values():
        nr_v = config.CONDITIONS[e["vergleich"]]["nummer"]
        nr_b = config.CONDITIONS[e["bezug"]]["nummer"]
        name = (f"{config.CONDITIONS[e['vergleich']]['name']} gegen "
                f"{config.CONDITIONS[e['bezug']]['name']}")
        if e["differenz"] is None:
            zeilen.append(f"    \\midrule\n    {nr_v}\\,--\\,{nr_b} & {name} & -- & -- & -- \\\\")
            continue
        zeilen.append(
            f"    \\midrule\n    {nr_v}\\,--\\,{nr_b} & {name} & {pz(e['differenz'])} & "
            f"[{pz(e['ci_unten'])}; {pz(e['ci_oben'])}] & "
            f"{'ja' if e['signifikant'] else 'nein'} \\\\")
    return tabellengeruest(
        caption=(
            f"[Effektgrößen der Bedingungsvergleiche]{{Effektgrößen: "
            f"Differenz der Genauigkeit in Prozentpunkten, in den oberen Zeilen "
            f"gegenüber Bedingung~{ref_nr} "
            f"({config.CONDITIONS[REFERENZBEDINGUNG]['name']}), in der letzten "
            "Zeile im Direktvergleich der beiden englisch denkenden Bedingungen "
            "mit deutscher Aufgabenstellung. "
            "Positive Werte bedeuten eine höhere Genauigkeit als die jeweils "
            "zweitgenannte Bedingung. Intervall aus einem gepaarten, geclusterten "
            f"Bootstrap (Ziehungseinheit: Aufgabe; $B={zahl(v['bootstrap_b'])}$), "
            f"Niveau {pz(v['konfidenz_effekt'], 2)}\\,\\% nach "
            "Bonferroni-Korrektur für die vier Vergleiche dieser Familie. "
            "„Belegt“ bedeutet, dass das Intervall die Null "
            "nicht enthält. Quelle: Eigene Darstellung.}"),
        label="tab:effektgroessen",
        spalten=f"l{SPALTE_BEDINGUNG}rrl",
        kopf=" & ".join([
            kopfzelle("Nr."), kopfzelle("Bedingung"), kopfzelle("$\\Delta$ (PP)"),
            kopfzelle("Konfidenzintervall"), kopfzelle("belegt")]),
        koerper="\n".join(zeilen))


def tabelle_token(k: dict, quelle: str) -> str:
    groessen = [
        ("Reasoning (out)", "reasoning_out"),
        ("Übersetzung (out)", "translation_out"),
        ("gesamt (in+out)", "gesamt"),
    ]
    bloecke = []
    for b in k["bedingungen"]:
        nr = config.CONDITIONS[b]["nummer"]
        name = config.CONDITIONS[b]["name"]
        zeilen = []
        for i, (label, feld) in enumerate(groessen):
            s = k["token"][b][feld]
            kopf = f"{nr} & {name}" if i == 0 else " & "
            zeilen.append(
                f"    {kopf} & {label} & {zahl(s['mittelwert'])} & "
                f"{zahl(s['median'])} & {zahl(s['sd'])} & {zahl(s['iqr'])} \\\\")
        bloecke.append("\n".join(zeilen))
    return tabellengeruest(
        caption=(
            "[Token-Kosten je Bedingung]{Token-Kosten je Versuchsbedingung "
            "in Token pro Einzellauf. Neben dem Mittelwert werden Median und "
            "Streumaße ausgewiesen, da Token-Verteilungen rechtsschief sind; "
            "Ausreißer sind nicht gekappt. „Reasoning“ und „Übersetzung“ bezeichnen "
            "die Ausgabetoken der jeweiligen Stufe, „gesamt“ alle Token eines Laufs "
            "(Ein- und Ausgabe beider Stufen). Bedingungen ohne Übersetzungsschritt "
            "weisen dort null Token aus. Alle Kennzahlen werden ausschließlich über "
            "die \\emph{terminierenden} Läufe gebildet (\\texttt{finish\\_reason} "
            "$\\neq$ \\texttt{length}); gekürzte Läufe sind am Token-Limit "
            "rechtszensiert und bleiben ausgeschlossen (Terminierungsrate in "
            "\\autoref{tab:stichprobe}). Quelle: Eigene Darstellung.}"),
        label="tab:token",
        spalten=f"l{SPALTE_BEDINGUNG}lrrrr",
        kopf=" & ".join([
            kopfzelle("Nr."), kopfzelle("Bedingung"), kopfzelle("Größe"),
            kopfzelle("Mittelw."), kopfzelle("Median"), kopfzelle("SD"),
            kopfzelle("IQR")]),
        koerper="\n    \\midrule\n".join(bloecke))


def tabelle_latenz(k: dict, quelle: str) -> str:
    groessen = [
        ("Übersetzung", "translation_ms"),
        ("Reasoning", "reasoning_ms"),
        ("gesamt", "gesamt_ms"),
    ]
    bloecke = []
    for b in k["bedingungen"]:
        nr = config.CONDITIONS[b]["nummer"]
        name = config.CONDITIONS[b]["name"]
        zeilen = []
        for i, (label, feld) in enumerate(groessen):
            s = k["latenz"][b][feld]
            kopf = f"{nr} & {name}" if i == 0 else " & "
            zeilen.append(
                f"    {kopf} & {label} & {zahl(s['mittelwert'])} & "
                f"{zahl(s['median'])} & {zahl(s['sd'])} & {zahl(s['iqr'])} \\\\")
        bloecke.append("\n".join(zeilen))
    return tabellengeruest(
        caption=(
            "[Latenz je Bedingung und Verarbeitungsstufe]{Latenz je "
            "Versuchsbedingung und Verarbeitungsstufe in Millisekunden pro "
            "Einzellauf. Neben dem Mittelwert werden Median und Streumaße "
            "ausgewiesen, da Latenzverteilungen rechtsschief sind; Ausreißer sind "
            "nicht gekappt. Die Latenz ist eng an die Zahl der erzeugten Token "
            "gekoppelt, da die Ausgabe autoregressiv Token für Token entsteht. "
            "Wie bei den Token-Kosten werden alle Kennzahlen nur über die "
            "\\emph{terminierenden} Läufe gebildet (\\texttt{finish\\_reason} $\\neq$ "
            "\\texttt{length}); gekürzte Läufe bleiben ausgeschlossen. "
            "Quelle: Eigene Darstellung.}"),
        label="tab:latenz",
        spalten=f"l{SPALTE_BEDINGUNG}lrrrr",
        kopf=" & ".join([
            kopfzelle("Nr."), kopfzelle("Bedingung"), kopfzelle("Stufe"),
            kopfzelle("Mittelw."), kopfzelle("Median"), kopfzelle("SD"),
            kopfzelle("IQR")]),
        koerper="\n    \\midrule\n".join(bloecke))


def tabelle_sprachverifikation(k: dict, quelle: str) -> str:
    zeilen = []
    for b in k["bedingungen"]:
        nr = config.CONDITIONS[b]["nummer"]
        name = config.CONDITIONS[b]["name"]
        s = k["sprachverifikation"][b]
        g = k["genauigkeit"][b]
        top = ", ".join(f"{sp}: {n}" for sp, n in list(s["erkannte_sprachen"].items())[:3])
        a = s["anteil_ziel"]
        anteil = ("--" if a["median"] is None else
                  f"{pz(a['median'])} [{pz(a['min'])}; {pz(a['max'])}]")
        zeilen.append(
            f"    {nr} & {name} & {s['erwartet']} & "
            f"{pz(s['quote'])} [{pz(s['ci_unten'])}; {pz(s['ci_oben'])}] & "
            f"{anteil} & {top} & {pz(g['nur_verifiziert']['genauigkeit'])} "
            f"({{\\scriptsize $n={g['nur_verifiziert']['n']}$}}) \\\\")
    abd = [k["sprachverifikation"][b]["abdeckung"]["median"] for b in k["bedingungen"]
           if k["sprachverifikation"][b]["abdeckung"]["median"] is not None]
    abd_txt = (f" Gemessen wurden Absätze ab {config_min_chars()} Zeichen; sie decken "
               f"im Median {pz(min(abd))}--{pz(max(abd))}\\,\\% der Gedankenspur ab."
               if abd else "")
    return tabellengeruest(
        caption=(
            "[Sprachverifikation der Gedankenspur]{Sprachverifikation der "
            "Gedankenspur je Versuchsbedingung. „Quote“ ist der Anteil der Läufe, "
            "deren \\emph{dominierende} Reasoning-Sprache der Bedingung entspricht, "
            "mit 95-\\%-Wilson-Konfidenzintervall. „Anteil“ ist der zeichengewichtete "
            "Anteil der Zielsprache \\emph{innerhalb} der Spur (Median [Min; Max]) und "
            "erfasst damit Sprachwechsel, die die Quote als Einzellabel verdeckt: Eine "
            "überwiegend fremdsprachige Spur mit erheblichem zielsprachigem Anteil "
            "erhält dieselbe Quote wie eine ohne jeden. Die letzte Spalte gibt die "
            "Genauigkeit der Sensitivitätsanalyse an, die ausschließlich "
            "sprachverifizierte Läufe berücksichtigt." + abd_txt +
            " Quelle: Eigene Darstellung.}"),
        label="tab:sprachverifikation",
        spalten=f"l{SPALTE_BEDINGUNG_UMBRUCH}lrrL{{1.7cm}}r",
        kopf=" & ".join([
            kopfzelle("Nr."), kopfzelle("Bedingung"), kopfzelle("er-", "wartet"),
            kopfzelle("Quote (\\%)"), kopfzelle("Anteil (\\%)"),
            kopfzelle("erkannte", "Sprachen"), kopfzelle("Gen. ve-", "rif. (\\%)")]),
        koerper="\n".join(zeilen),
        groesse="\\footnotesize")


def config_min_chars() -> int:
    import sprachverifikation
    return sprachverifikation.MIN_TRACE_CHARS


def tabelle_stratifizierung(k: dict, quelle: str) -> str:
    labels = {"sprachtreu": "sprachtreu", "gedriftet": "gedriftet"}
    zeilen = []
    for b in k["bedingungen"]:
        nr = config.CONDITIONS[b]["nummer"]
        name = config.CONDITIONS[b]["name"]
        for i, stratum in enumerate(("sprachtreu", "gedriftet")):
            s = k["stratifizierung"][b][stratum]
            g = s["genauigkeit"]
            tok = s["token_gesamt"]
            lat = s["latenz_gesamt"]
            gen = ("--" if not g["n"] else
                   f"{pz(g['genauigkeit'])} [{pz(g['ci_unten'])}; {pz(g['ci_oben'])}]")
            tokv = ("--" if tok["median"] is None else
                    f"{zahl(tok['median'])} [{zahl(tok['q1'])}; {zahl(tok['q3'])}]")
            latv = ("--" if lat["median"] is None else
                    f"{zahl(lat['median'])} [{zahl(lat['q1'])}; {zahl(lat['q3'])}]")
            kopf = f"{nr} & {name}" if i == 0 else " & "
            zeilen.append(
                f"    {kopf} & {labels[stratum]} & {s['n']} & {gen} & "
                f"{tokv} & {latv} \\\\")
        zeilen.append("    \\midrule")
    if zeilen and zeilen[-1].strip() == "\\midrule":
        zeilen.pop()
    return tabellengeruest(
        caption=(
            "[Stratifizierung nach realisierter Reasoning-Sprache]{"
            "Sensitivitätsanalyse: Genauigkeit, Gesamt-Token und Gesamt-Latenz je "
            "Versuchsbedingung, aufgeteilt nach der \\emph{tatsächlich} realisierten "
            "Reasoning-Sprache. „Sprachtreu“ umfasst die Läufe, deren dominierendes "
            "Sprachurteil der Zielsprache der Bedingung entspricht, „gedriftet“ die "
            "übrigen; das Kriterium ist das in \\autoref{sec:metriken-pipeline} "
            "beschriebene Sprachurteil, keine nachträglich gesetzte Schwelle. Anders "
            "als die Primäranalyse (nach zugewiesener Bedingung) ist diese Aufteilung "
            "\\emph{beobachtend}: Welche Läufe driften, ist nicht kontrolliert. "
            "Token und Latenz als Median [Interquartilsabstand] je Einzellauf; "
            "Genauigkeit mit 95-\\%-Wilson-Konfidenzintervall; $n$ = Zahl der Läufe "
            "im Stratum. Anders als in \\autoref{tab:token} und \\autoref{tab:latenz} "
            "umfassen Token und Latenz hier auch gekürzte Läufe (am Token-Limit "
            "rechtszensiert), da das Stratum sonst je nach Bedingung zu klein würde; "
            "die um Kürzung bereinigten Kostenkennzahlen stehen dort. Ein leeres "
            "Stratum ($n=0$) ist ein Ergebnis, kein fehlender Wert. "
            "Quelle: Eigene Darstellung.}"),
        label="tab:stratifizierung",
        spalten=f"l{SPALTE_BEDINGUNG_ENG}lrrrr",
        kopf=" & ".join([
            kopfzelle("Nr."), kopfzelle("Bedingung"), kopfzelle("Stratum"),
            kopfzelle("$n$"), kopfzelle("Genauig-", "keit (\\%)"),
            kopfzelle("Token", "gesamt"), kopfzelle("Latenz", "gesamt (ms)")]),
        koerper="\n".join(zeilen),
        groesse="\\footnotesize")


def tabelle_korrelation(k: dict, quelle: str) -> str:
    zeilen = []
    for b in k["bedingungen"]:
        nr = config.CONDITIONS[b]["nummer"]
        name = config.CONDITIONS[b]["name"]
        c = k["korrelation"][b]
        zeilen.append(
            f"    {nr} & {name} & {c['n']} & "
            f"{komma(c['rho_anteil_token'])} & {komma(c['rho_anteil_correct'])} \\\\")
    return tabellengeruest(
        caption=(
            "[Zusammenhang Sprachanteil und Kosten (explorativ)]{"
            "\\emph{Explorative} Rangkorrelation (Spearman) zwischen dem "
            "zeichengewichteten Anteil der Zielsprache innerhalb der Gedankenspur und "
            "den Gesamt-Token bzw. der Korrektheit je Einzellauf. Der Zusammenhang ist "
            "\\emph{korrelativ} und durch die Aufgabenschwierigkeit konfundiert: "
            "schwerere Aufgaben können sowohl längere Spuren als auch stärkere "
            "Sprachdrift begünstigen; er belegt keine Ursache-Wirkungs-Beziehung "
            "(\\autoref{sec:grenzen}). $n$ = Zahl der Läufe mit messbarem Sprachanteil. "
            "Quelle: Eigene Darstellung.}"),
        label="tab:korrelation-sprachdrift",
        spalten=f"l{SPALTE_BEDINGUNG}rrr",
        kopf=" & ".join([
            kopfzelle("Nr."), kopfzelle("Bedingung"), kopfzelle("$n$"),
            kopfzelle("$\\rho$ Anteil--Token"),
            kopfzelle("$\\rho$ Anteil--korrekt")]),
        koerper="\n".join(zeilen))


def lade_comet(pfad: Path) -> dict | None:
    bericht = pfad.parent / (pfad.stem + ".comet.json")
    if not bericht.is_file():
        return None
    return json.loads(bericht.read_text(encoding="utf-8"))


def tabelle_uebersetzungsqualitaet(c: dict, stufen: list[str], quelle: str) -> str:
    cm = c.get("comet")
    ze = c["zahl_erhalt_rueckuebersetzung"]
    st = c["stichprobe"]
    vollerhebung = st["n"] >= sum(st["verteilung"].values())
    zeilen = []
    if cm:
        zeilen.append(
            f"    Übersetzung DE$\\rightarrow$EN & COMET (referenzbasiert) & "
            f"{cm['n']} & {komma(cm['mittelwert'], 3)} & {komma(cm['median'], 3)} & "
            f"{komma(cm['min'], 3)}--{komma(cm['max'], 3)} \\\\")
        je_stufe: dict[str, list[float]] = {}
        for e in cm.get("je_aufgabe", []):
            je_stufe.setdefault(e["stufe"], []).append(e["comet"])
        for stufe in stufen:
            werte = sorted(je_stufe.get(stufe, []))
            if not werte:
                continue
            zeilen.append(
                f"    \\quad davon {stufe} & COMET & {len(werte)} & "
                f"{komma(sum(werte) / len(werte), 3)} & "
                f"{komma(werte[len(werte) // 2], 3)} & "
                f"{komma(werte[0], 3)}--{komma(werte[-1], 3)} \\\\")
    quote = ze["n_zahl_erhalten"] / ze["n_geprueft"]
    zeilen.append(
        f"    Rückübersetzung EN$\\rightarrow$DE & Zahl-Erhalt & "
        f"{ze['n_geprueft']} & \\multicolumn{{3}}{{c}}{{{pz(quote)} \\% "
        f"({ze['n_zahl_erhalten']} von {ze['n_geprueft']})}} \\\\")
    umfang = ("Bewertet sind alle Aufgaben mit Übersetzung (Vollerhebung), "
              "nach Komplexitätsstufe aufgeschlüsselt"
              if vollerhebung else
              f"Bewertet ist eine deterministisch gezogene, nach "
              f"Komplexitätsstufe geschichtete Stichprobe von {st['n']} Aufgaben "
              f"(Seed {st['seed']})")
    modell = cm["modell"] if cm else "--"
    return tabellengeruest(
        caption=(
            "[Güte des Übersetzungsschritts im Englisch-Pivot]{"
            "Güte der beiden Übersetzungsschritte in Bedingung~2. Die Hinrichtung "
            "wird referenzbasiert gegen das englische GSM8K-Original bewertet "
            f"(Modell \\texttt{{{modell}}}); für die Rückrichtung existiert keine "
            "Referenz, geprüft wird dort der Erhalt der numerischen Lösung "
            f"(\\autoref{{sec:metriken-pipeline}}). {umfang}. "
            "Quelle: Eigene Darstellung.}"),
        label="tab:uebersetzungsqualitaet",
        spalten="llrrrr",
        kopf=" & ".join([
            kopfzelle("Schritt"), kopfzelle("Maß"), kopfzelle("$n$"),
            kopfzelle("Mittel"), kopfzelle("Median"), kopfzelle("Spanne")]),
        koerper="\n".join(zeilen))


def farbdefinitionen() -> str:
    return "\n".join(
        f"  \\definecolor{{bed{config.CONDITIONS[b]['nummer']}}}{{HTML}}{{{s['farbe']}}}"
        for b, s in BEDINGUNG_STIL.items() if b in config.CONDITIONS) + "\n"


def _gruppierte_balken(k: dict, werte_fuer, x_kategorien: list[str]) -> str:
    plots = []
    for b in k["bedingungen"]:
        nr = config.CONDITIONS[b]["nummer"]
        stil = BEDINGUNG_STIL[b]
        koords = []
        for i, kat in enumerate(x_kategorien):
            w = werte_fuer(b, kat)
            if w is None:
                continue
            wert, minus, plus = w
            koords.append(f"({i},{wert:.2f}) -= (0,{minus:.2f}) += (0,{plus:.2f})")
        plots.append(
            f"    \\addplot+[ybar, fill=bed{nr}, draw=black!60,\n"
            f"      postaction={{pattern={stil['muster']}, pattern color=black!35}},\n"
            f"      error bars/.cd, y dir=both, y explicit,\n"
            f"      error bar style={{black, thick}}]\n"
            f"      coordinates {{{' '.join(koords)}}};\n"
            f"    \\addlegendentry{{{nr} -- {config.CONDITIONS[b]['name']}}}")
    return "\n".join(plots)


def abbildung_genauigkeit(k: dict, quelle: str) -> str:
    stufen = k["stufen"]

    def werte(b: str, stufe: str):
        e = k["genauigkeit"][b]["je_stufe"][stufe]
        if not e["n"]:
            return None
        p = 100 * e["genauigkeit"]
        return p, p - 100 * e["ci_unten"], 100 * e["ci_oben"] - p

    ticks = ", ".join(str(i) for i in range(len(stufen)))
    labels = ", ".join(stufen)
    return (
        "\\begin{figure}[htbp]\n"
        "  \\centering\n"
        + farbdefinitionen() +
        "  \\begin{tikzpicture}\n"
        "  \\begin{axis}[\n"
        "    ybar=2pt, bar width=7pt,\n"
        "    width=0.95\\textwidth, height=6.5cm,\n"
        "    ymin=0, ymax=100,\n"
        "    ylabel={Genauigkeit (\\% korrekt gelöster Läufe)},\n"
        "    xlabel={Komplexitätsstufe (Zahl der Rechenschritte)},\n"
        f"    xtick={{{ticks}}}, xticklabels={{{labels}}},\n"
        "    enlarge x limits=0.25,\n"
        "    legend style={at={(0.5,-0.32)}, anchor=north, legend columns=2,\n"
        "      draw=black!30, font=\\small},\n"
        "    scaled y ticks=false,\n"
        "    /pgf/number format/.cd, use comma, 1000 sep={\\,},\n"
        "    ymajorgrids=true, grid style={black!12},\n"
        "    tick label style={font=\\small}, label style={font=\\small},\n"
        "  ]\n" + _gruppierte_balken(k, werte, stufen) + "\n"
        "  \\end{axis}\n"
        "  \\end{tikzpicture}\n"
        "  \\caption[Genauigkeit je Bedingung und Komplexitätsstufe]{Genauigkeit "
        "je Versuchsbedingung und Komplexitätsstufe. Fehlerbalken zeigen das "
        "95-\\%-Wilson-Konfidenzintervall. Die Bedingungen sind zusätzlich zur "
        "Farbe durch Füllmuster unterschieden. Quelle: Eigene Darstellung.}\n"
        "  \\label{abb:genauigkeit}\n"
        "\\end{figure}\n")


def abbildung_token(k: dict, quelle: str) -> str:
    stufen = k["stufen"]

    def werte(b: str, stufe: str):
        s = k["token"][b]["gesamt_je_stufe"][stufe]
        if not s["n"]:
            return None
        return s["median"], s["median"] - s["q1"], s["q3"] - s["median"]

    ticks = ", ".join(str(i) for i in range(len(stufen)))
    labels = ", ".join(stufen)
    return (
        "\\begin{figure}[htbp]\n"
        "  \\centering\n"
        + farbdefinitionen() +
        "  \\begin{tikzpicture}\n"
        "  \\begin{axis}[\n"
        "    ybar=2pt, bar width=7pt,\n"
        "    width=0.95\\textwidth, height=6.5cm,\n"
        "    ymin=0,\n"
        "    ylabel={Token je Lauf (Median, Ein- und Ausgabe)},\n"
        "    xlabel={Komplexitätsstufe (Zahl der Rechenschritte)},\n"
        f"    xtick={{{ticks}}}, xticklabels={{{labels}}},\n"
        "    enlarge x limits=0.25,\n"
        "    legend style={at={(0.5,-0.32)}, anchor=north, legend columns=2,\n"
        "      draw=black!30, font=\\small},\n"
        "    scaled y ticks=false,\n"
        "    /pgf/number format/.cd, use comma, 1000 sep={\\,},\n"
        "    ymajorgrids=true, grid style={black!12},\n"
        "    tick label style={font=\\small}, label style={font=\\small},\n"
        "  ]\n" + _gruppierte_balken(k, werte, stufen) + "\n"
        "  \\end{axis}\n"
        "  \\end{tikzpicture}\n"
        "  \\caption[Token-Kosten je Bedingung und Komplexitätsstufe]{Token-Kosten "
        "je Einzellauf (Ein- und Ausgabe beider Verarbeitungsstufen) nach "
        "Versuchsbedingung und Komplexitätsstufe. Balken zeigen den Median, "
        "Fehlerbalken den Interquartilsabstand; Median statt Mittelwert, da die "
        "Verteilungen rechtsschief sind. Berücksichtigt sind nur die "
        "terminierenden Läufe (\\texttt{finish\\_reason} $\\neq$ "
        "\\texttt{length}); gekürzte Läufe sind rechtszensiert und "
        "ausgeschlossen. Die Aufspaltung nach Reasoning- und "
        "Übersetzungstoken zeigt Tabelle~\\ref{tab:token}. "
        "Quelle: Eigene Darstellung.}\n"
        "  \\label{abb:token}\n"
        "\\end{figure}\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Auswertung der Roh-Logs: Kennzahlen, Tabellen, Abbildungen.")
    ap.add_argument("--run", default=None, help="run_id (Standard: neuester echter Lauf)")
    ap.add_argument("--erlaube-mock", action="store_true",
                    help="auch MOCK-Laeufe auswerten (nur zum Test des Skripts)")
    args = ap.parse_args()

    pfad = finde_lauf(args.run, args.erlaube_mock)
    print(f"Rohdaten: {pfad.name}")
    zeilen = lade_zeilen(pfad)
    if not zeilen:
        raise SystemExit("Roh-Log ist leer.")

    ist_mock = ist_mock_lauf(pfad, zeilen)
    if ist_mock and not args.erlaube_mock:
        raise SystemExit(
            f"Abbruch: {pfad.name} enthaelt mit mock=1 markierte Zeilen und ist "
            f"damit KEIN Messlauf.\nZum Testen des Skripts --erlaube-mock "
            f"verwenden; echte Ergebnisse entstehen nur aus einem --real-Lauf.")
    if ist_mock:
        print("  WARNUNG: MOCK-Lauf. Die erzeugten Tabellen und Abbildungen sind\n"
              "  ein Formattest und enthalten KEINE Messergebnisse. Sie duerfen\n"
              "  NICHT in die Arbeit uebernommen werden.")
    ist_pilot = ist_pilotlauf(pfad, zeilen)
    if ist_pilot:
        print("  WARNUNG: PILOTLAUF. Die Zahlen sind echt gemessen, stammen aber aus\n"
              "  einer Kleinststichprobe und tragen KEINE Aussage. Die erzeugten\n"
              "  Dateien tragen einen Warnkopf und duerfen NICHT in die Arbeit.")
    k = berechne_kennzahlen(zeilen)
    print(f"  Zeilen: {k['n_zeilen_gesamt']} | gueltig: {k['n_gueltig']} | "
          f"fehlerhaft: {k['n_fehlerhaft']}")
    print(f"  Bedingungen: {len(k['bedingungen'])} | Stufen: {k['stufen']}")

    print("\nGenauigkeit (gesamt, mit 95-%-Wilson-CI):")
    for b in k["bedingungen"]:
        g = k["genauigkeit"][b]["gesamt"]
        s = k["sprachverifikation"][b]
        a = s["anteil_ziel"]["median"]
        print(f"  {config.CONDITIONS[b]['nummer']} {config.CONDITIONS[b]['name']:28s} "
              f"{pz(g['genauigkeit']):>5s} % [{pz(g['ci_unten'])}; {pz(g['ci_oben'])}] "
              f"(n={g['n']}) | Sprachquote {pz(s['quote'])} % | "
              f"Anteil Zielsprache {'--' if a is None else pz(a)+' %'}")

    print("\nTerminierungsrate (Anteil Laeufe mit Antwort im Token-Budget):")
    for b in k["bedingungen"]:
        t = k["terminierung"][b]
        warn = "  << mehrheitlich gekuerzt" if t["mehrheit_gekuerzt"] else ""
        print(f"  {config.CONDITIONS[b]['nummer']} {config.CONDITIONS[b]['name']:28s} "
              f"{pz(t['quote']):>5s} % [{pz(t['ci_unten'])}; {pz(t['ci_oben'])}] "
              f"(terminiert {t['k_terminiert']}/{t['n']}){warn}")

    print("\nStratifizierung nach realisierter Sprache (Sensitivitaetsanalyse):")
    for b in k["bedingungen"]:
        for stratum in ("sprachtreu", "gedriftet"):
            s = k["stratifizierung"][b][stratum]
            g = s["genauigkeit"]
            tok = s["token_gesamt"]["median"]
            gen = "--" if not g["n"] else f"{pz(g['genauigkeit'])} %"
            print(f"  {config.CONDITIONS[b]['nummer']} {stratum:11s} "
                  f"n={s['n']:>3d} | Genauigkeit {gen:>7s} | "
                  f"Token-Median {'--' if tok is None else zahl(tok)}")
    print("\nKorrelation Deutschanteil <-> Kosten (explorativ, konfundiert):")
    for b in k["bedingungen"]:
        c = k["korrelation"][b]
        print(f"  {config.CONDITIONS[b]['nummer']} {config.CONDITIONS[b]['name']:28s} "
              f"n={c['n']:>3d} | rho(Anteil,Token)={komma(c['rho_anteil_token']):>5s} | "
              f"rho(Anteil,korrekt)={komma(c['rho_anteil_correct']):>5s}")

    if k["effektgroessen"]:
        print(f"\nEffektgroessen gegen {REFERENZBEDINGUNG} "
              f"(Bonferroni-korrigiert, {pz(k['verfahren']['konfidenz_effekt'], 2)} %):")
        for b, e in k["effektgroessen"].items():
            if e["differenz"] is None:
                continue
            print(f"  vs. {config.CONDITIONS[b]['name']:28s} "
                  f"{pz(e['differenz']):>6s} PP [{pz(e['ci_unten'])}; {pz(e['ci_oben'])}] "
                  f"-> {'belegt' if e['signifikant'] else 'nicht belegt'}")
    for e in k.get("effektgroessen_paare", {}).values():
        if e["differenz"] is None:
            continue
        print(f"  {config.CONDITIONS[e['vergleich']]['name']} gegen "
              f"{config.CONDITIONS[e['bezug']]['name']}: "
              f"{pz(e['differenz'])} PP [{pz(e['ci_unten'])}; {pz(e['ci_oben'])}] "
              f"-> {'belegt' if e['signifikant'] else 'nicht belegt'}")

    comet = lade_comet(pfad)
    if comet is None:
        print("\nUebersetzungsguete: kein COMET-Bericht zu diesem Lauf "
              "(benchmark/comet_stichprobe.py noch nicht ausgefuehrt).")
    else:
        ze = comet["zahl_erhalt_rueckuebersetzung"]
        print("\nGuete des Uebersetzungsschritts (Bedingung 2):")
        cm = comet.get("comet")
        if cm:
            print(f"  COMET DE->EN   n={cm['n']:>3d} | Mittel {komma(cm['mittelwert'], 3)} | "
                  f"Median {komma(cm['median'], 3)} | Spanne {komma(cm['min'], 3)}"
                  f"-{komma(cm['max'], 3)} | Modell {cm['modell']}")
        else:
            print("  COMET nicht berechnet (Paket fehlt); nur Zahl-Erhalt geprueft.")
        print(f"  Zahl-Erhalt    {pz(ze['n_zahl_erhalten'] / ze['n_geprueft'])} % "
              f"({ze['n_zahl_erhalten']}/{ze['n_geprueft']} Rueckuebersetzungen "
              f"erhalten die Loesung)")

    quelle = pfad.name
    print("\nGeschrieben:")
    tab = AUSGABE_DIR / "tabellen"
    abb = AUSGABE_DIR / "abbildungen"
    schreibe(tab / "stichprobe.tex", tabelle_stichprobe(k, quelle), quelle, ist_mock, ist_pilot)
    schreibe(tab / "genauigkeit.tex", tabelle_genauigkeit(k, quelle), quelle, ist_mock, ist_pilot)
    schreibe(tab / "effektgroessen.tex", tabelle_effektgroessen(k, quelle), quelle, ist_mock, ist_pilot)
    schreibe(tab / "token.tex", tabelle_token(k, quelle), quelle, ist_mock, ist_pilot)
    schreibe(tab / "latenz.tex", tabelle_latenz(k, quelle), quelle, ist_mock, ist_pilot)
    schreibe(tab / "sprachverifikation.tex", tabelle_sprachverifikation(k, quelle), quelle, ist_mock, ist_pilot)
    schreibe(tab / "stratifizierung.tex", tabelle_stratifizierung(k, quelle), quelle, ist_mock, ist_pilot)
    schreibe(tab / "korrelation.tex", tabelle_korrelation(k, quelle), quelle, ist_mock, ist_pilot)
    if comet is not None:
        schreibe(tab / "uebersetzungsqualitaet.tex",
                 tabelle_uebersetzungsqualitaet(comet, k["stufen"], quelle),
                 quelle, ist_mock, ist_pilot)
    schreibe(abb / "genauigkeit.tex", abbildung_genauigkeit(k, quelle), quelle, ist_mock, ist_pilot)
    schreibe(abb / "token.tex", abbildung_token(k, quelle), quelle, ist_mock, ist_pilot)

    kennzahlen = {
        "erzeugt_utc": datetime.now(timezone.utc).isoformat(),
        "quelle": quelle,
        "mock": ist_mock,
        "pilotlauf": ist_pilot,
        **k,
    }
    if comet is not None:
        kennzahlen["uebersetzungsguete"] = {
            "quelle": (pfad.stem + ".comet.json"),
            "comet": {k2: v for k2, v in (comet.get("comet") or {}).items()
                      if k2 != "je_aufgabe"},
            "zahl_erhalt_rueckuebersetzung": {
                k2: v for k2, v in comet["zahl_erhalt_rueckuebersetzung"].items()
                if k2 != "verletzungen"},
            "uebersetzungs_determinismus": comet.get("uebersetzungs_determinismus"),
            "n_pivot_laeufe": comet.get("n_pivot_laeufe"),
            "stichprobe": {k2: v for k2, v in comet["stichprobe"].items()
                           if k2 != "task_indizes"},
        }
    ziel = AUSGABE_DIR / "kennzahlen.json"
    ziel.write_text(json.dumps(kennzahlen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  {ziel.relative_to(config.REPO_ROOT)}")

    if ist_mock:
        print("\nERINNERUNG: MOCK-Ausgabe - kein Ergebnis der Arbeit.")
    if ist_pilot:
        print("\nERINNERUNG: PILOT-Ausgabe - Funktionsnachweis, kein Ergebnis der Arbeit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
