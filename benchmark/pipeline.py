from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import config
import prompts
import sprachverifikation

MAX_VERSUCHE = 3
WARTEZEIT_S = 5


def formatiere_dauer(sekunden: float) -> str:
    sekunden = max(0, int(sekunden))
    if sekunden < 60:
        return f"{sekunden} s"
    minuten, s = divmod(sekunden, 60)
    if minuten < 60:
        return f"{minuten} min {s} s"
    stunden, m = divmod(minuten, 60)
    if stunden < 24:
        return f"{stunden} h {m} min"
    tage, h = divmod(stunden, 24)
    return f"{tage} d {h} h"


class LMStudioClient:
    def __init__(self, base: str, api_key: str, model_id: str, timeout: int):
        self.url = base.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model_id = model_id
        self.timeout = timeout

    def chat(self, messages, temperature, top_p=None, top_k=None, min_p=None,
             max_tokens=None, seed=None, presence_penalty=None,
             repetition_penalty=None, reasoning_effort=None):
        payload = {"model": self.model_id, "messages": messages, "stream": False}
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        if min_p is not None:
            payload["min_p"] = min_p
        if presence_penalty is not None:
            payload["presence_penalty"] = presence_penalty
        if repetition_penalty is not None:
            payload["repetition_penalty"] = repetition_penalty
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if seed is not None:
            payload["seed"] = seed
        data = json.dumps(payload).encode("utf-8")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            self.url, data=data,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
        )
        letzter_fehler = None
        for versuch in range(1, MAX_VERSUCHE + 1):
            try:
                with opener.open(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                try:
                    details = exc.read().decode("utf-8", "replace")[:500]
                except Exception:
                    details = "(Antwortkörper nicht lesbar)"
                letzter_fehler = RuntimeError(
                    f"HTTP {exc.code} vom Modellserver: {details}")
                if 400 <= exc.code < 500 and exc.code not in (408, 429):
                    raise letzter_fehler
            except Exception as exc:
                letzter_fehler = RuntimeError(f"{type(exc).__name__}: {exc}")
            if versuch < MAX_VERSUCHE:
                print(f"    [warn] Aufruf fehlgeschlagen ({letzter_fehler}) - "
                      f"Versuch {versuch}/{MAX_VERSUCHE}, neuer Versuch in "
                      f"{WARTEZEIT_S * versuch} s", file=sys.stderr)
                time.sleep(WARTEZEIT_S * versuch)
        else:
            raise letzter_fehler
        choice = body["choices"][0]
        msg = choice["message"]
        usage = body.get("usage", {}) or {}
        return {
            "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content"),
            "finish_reason": choice.get("finish_reason") or "",
            "model_actual": body.get("model") or "",
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
        }


class MockClient:
    def __init__(self, model_id: str):
        self.model_id = model_id

    def chat(self, messages, temperature, top_p=None, top_k=None, min_p=None,
             max_tokens=None, seed=None, presence_penalty=None,
             repetition_penalty=None, reasoning_effort=None):
        user = messages[-1]["content"] if messages else ""
        system = messages[0]["content"] if messages else ""
        if "translator" in system.lower():
            content = user
        else:
            deutsch = "auf Deutsch" in system
            if deutsch:
                spur = ("MOCK: Dies ist eine synthetische Gedankenspur auf Deutsch. "
                        "Es wurde kein Modell aufgerufen und hier wird nicht "
                        "gerechnet. Die Zahlen in dieser Spur sind bedeutungslos.")
            else:
                spur = ("MOCK: This is a synthetic reasoning trace in English. "
                        "No model was called and nothing is actually computed here. "
                        "The numbers in this trace are meaningless.")
            marker = "Antwort" if deutsch else "Answer"
            content = f"<think>{spur}</think>\n{marker}: 42"
        approx_in = max(1, len(str(user)) // 4)
        approx_out = max(1, len(content) // 4)
        return {
            "content": content,
            "reasoning_content": None,
            "finish_reason": "stop",
            "prompt_tokens": approx_in,
            "completion_tokens": approx_out,
        }


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>(.*)", re.DOTALL | re.IGNORECASE)


def split_reasoning_trace(resp: dict) -> tuple[str, str]:
    content = resp.get("content", "") or ""
    if resp.get("reasoning_content"):
        return resp["reasoning_content"], content
    m = _THINK_RE.search(content)
    if m:
        trace = m.group(1).strip()
        final = _THINK_RE.sub("", content).strip()
        return trace, final
    m = _THINK_OPEN_RE.search(content)
    if m:
        return m.group(1).strip(), ""
    return "", content


_ANSWER_MARKER_RE = re.compile(r"(?:Answer|Antwort)\s*[:=]\s*(.+)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\d[\d.,]*")


def _normalize_number(token: str):
    t = token.strip().rstrip(".")
    t = re.sub(r"[^\d.,-]", "", t)
    if t in ("", "-"):
        return None
    if re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", t):
        t = t.replace(".", "").replace(",", "")
    else:
        t = t.replace(",", ".")
    try:
        f = float(t)
        return int(f) if f.is_integer() else f
    except ValueError:
        return None


def extract_final_number(final_text: str):
    if not final_text:
        return None
    m = _ANSWER_MARKER_RE.search(final_text)
    search_space = m.group(1) if m else final_text
    nums = _NUMBER_RE.findall(search_space)
    if not nums and not m:
        return None
    if not nums:
        nums = _NUMBER_RE.findall(final_text)
    if not nums:
        return None
    return _normalize_number(nums[-1])


def config_hash() -> str:
    relevant = {
        "model_id": config.MODEL_ID,
        "temp_translation": config.TEMPERATURE_TRANSLATION,
        "reasoning_effort_translation": config.REASONING_EFFORT_TRANSLATION,
        "temp_reasoning": config.TEMPERATURE_REASONING,
        "top_p_reasoning": config.TOP_P_REASONING,
        "top_k_reasoning": config.TOP_K_REASONING,
        "min_p_reasoning": config.MIN_P_REASONING,
        "presence_penalty_reasoning": config.PRESENCE_PENALTY_REASONING,
        "repetition_penalty_reasoning": config.REPETITION_PENALTY_REASONING,
        "seed_base": config.SEED_BASE,
        "n_runs": config.N_RUNS,
        "conditions": sorted(config.CONDITIONS.keys()),
        "prompt_version": prompts.PROMPT_VERSION,
        "max_tokens_reasoning": config.MAX_TOKENS_REASONING,
        "lang_verification": sprachverifikation.detektor_info().get("verfahren"),
        "lang_verification_version": sprachverifikation.VERFAHREN_VERSION,
        "min_trace_chars": sprachverifikation.MIN_TRACE_CHARS,
    }
    blob = json.dumps(relevant, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def dataset_version() -> dict:
    if not config.MANIFEST_FILE.exists():
        return {"fehler": f"Manifest fehlt: {config.MANIFEST_FILE}"}
    m = json.loads(config.MANIFEST_FILE.read_text(encoding="utf-8"))
    return {
        "bezogen_utc": m.get("downloaded_utc"),
        "quelle": m.get("source"),
        "sha256": {name: eintrag.get("sha256")
                   for name, eintrag in (m.get("files") or {}).items()
                   if name.endswith(".tsv")},
    }


def komplexitaet_version() -> dict:
    if not config.KOMPLEXITAET_FILE.exists():
        return {"fehler": f"Datei fehlt: {config.KOMPLEXITAET_FILE}"}
    k = json.loads(config.KOMPLEXITAET_FILE.read_text(encoding="utf-8"))
    return {
        "erzeugt_utc": k.get("erzeugt_utc"),
        "quelle_sha256": (k.get("quelle") or {}).get("sha256"),
        "mass": (k.get("mass") or {}).get("primaer"),
        "verteilung_stufen": k.get("verteilung_stufen"),
    }


def modell_metadaten() -> dict:
    url = config.API_BASE.rstrip("/").removesuffix("/v1") + "/api/v0/models"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=15) as resp:
            daten = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"fehler": f"{type(exc).__name__}: {exc}", "quelle": url}
    for m in daten.get("data", []):
        if m.get("id") == config.MODEL_ID:
            return {
                "quantisierung": m.get("quantization"),
                "architektur": m.get("arch"),
                "format": m.get("compatibility_type"),
                "publisher": m.get("publisher"),
                "max_context_length": m.get("max_context_length"),
                "loaded_context_length": m.get("loaded_context_length"),
                "quelle": url,
            }
    return {"fehler": f"Modell {config.MODEL_ID} nicht in {url}", "quelle": url}


def pruefe_modellserver(client) -> dict:
    print(f"Vorab-Check Modellserver ({config.API_BASE}, Modell {config.MODEL_ID}) ...")
    try:
        r = client.chat(
            [{"role": "system", "content": "Antworte knapp."},
             {"role": "user", "content": "Sag: bereit"}],
            temperature=0.0, max_tokens=8)
    except Exception as exc:
        raise SystemExit(
            f"Vorab-Check fehlgeschlagen: {exc}\n"
            f"Laeuft LM Studio, und ist genau '{config.MODEL_ID}' geladen? "
            f"Modelle listet: {config.API_BASE}/models")
    tatsaechlich = r.get("model_actual") or ""
    if tatsaechlich and tatsaechlich != config.MODEL_ID:
        raise SystemExit(
            f"Abbruch: Der Server hat NICHT das angefragte Modell gerechnet.\n"
            f"  angefragt  : {config.MODEL_ID}\n"
            f"  tatsaechlich: {tatsaechlich}\n"
            f"LM Studio nimmt unbekannte Model-IDs klaglos an und bedient sie mit "
            f"dem geladenen Modell. Ein Lauf unter falscher Modellangabe waere "
            f"wertlos - MODEL_ID pruefen (Tippfehler?) oder das richtige Modell "
            f"laden.")
    print(f"  OK - Server antwortet mit '{tatsaechlich}' "
          f"(finish_reason={r.get('finish_reason')!r}, "
          f"{r.get('completion_tokens')} Token).")

    meta = modell_metadaten()
    if meta.get("fehler"):
        print(f"  [warn] Modell-Metadaten nicht lesbar ({meta['fehler']}). "
              f"Quantisierung und Kontextlänge fehlen dann im Audit-Vermerk.",
              file=sys.stderr)
        return meta
    print(f"  Quantisierung: {meta.get('quantisierung')} | "
          f"Format: {meta.get('format')} | "
          f"Kontext geladen: {meta.get('loaded_context_length')} von "
          f"{meta.get('max_context_length')}")
    geladen = meta.get("loaded_context_length")
    if isinstance(geladen, int) and geladen <= config.MAX_TOKENS_REASONING:
        print(
            f"\n  [WARNUNG] Das geladene Kontextfenster ({geladen} Token) ist nicht\n"
            f"  groesser als MAX_TOKENS_REASONING ({config.MAX_TOKENS_REASONING}).\n"
            f"  Dann deckelt in Wahrheit der KONTEXT die Ausgabe, nicht die\n"
            f"  Konfiguration: erzeugbar sind nur (Kontext - Prompt) Token. Die\n"
            f"  Kuerzung traefe systematisch die Bedingung mit den laengsten\n"
            f"  Gedankenspuren. Kontextlaenge in LM Studio erhoehen oder\n"
            f"  MAX_TOKENS_REASONING senken und die Entscheidung dokumentieren.\n",
            file=sys.stderr)
    return meta


def assert_ready_for_real_run() -> None:
    problems = []
    if "[" in config.MODEL_ID or not config.MODEL_ID.strip():
        problems.append("MODEL_ID ist nicht gesetzt (config.MODEL_ID).")
    for name in ("TEMPERATURE_REASONING", "TOP_P_REASONING"):
        if getattr(config, name) is None:
            problems.append(f"{name} ist None - Wert aus der Qwen-Modellkarte eintragen.")
    if not sprachverifikation.VERFUEGBAR:
        problems.append(
            "Sprach-Identifikation nicht verfuegbar ("
            + sprachverifikation.detektor_info().get("fehler", "")
            + "). Installation: python -m pip install -r benchmark/requirements.txt")
    if not config.KOMPLEXITAET_FILE.exists():
        problems.append(
            f"Komplexitaetszuordnung fehlt ({config.KOMPLEXITAET_FILE.name}). "
            f"Erzeugen: python datensatz/komplexitaet.py")
    if problems:
        raise SystemExit(
            "Echter Lauf nicht möglich, Konfiguration unvollständig:\n  - "
            + "\n  - ".join(problems)
            + "\nEntweder Werte in benchmark/config.py setzen oder --mock verwenden."
        )


def load_tasks(lang: str) -> list[dict]:
    path = config.DATA_DIR / f"mgsm_{lang}.tsv"
    if not path.exists():
        raise SystemExit(
            f"Aufgabendatei fehlt: {path}\n"
            f"Zuerst den Datensatz beziehen: python datensatz/download_mgsm.py"
        )
    tasks = []
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            question, gold = parts
            tasks.append({"task_id": f"{lang}-{i:03d}", "index": i,
                          "question": question, "gold": _normalize_number(gold)})
    return tasks


def load_task_pairs() -> list[tuple[dict, dict]]:
    tasks_de = load_tasks(config.LANG_DE)
    tasks_en = load_tasks(config.LANG_EN)
    if len(tasks_de) != len(tasks_en):
        raise SystemExit(
            f"Aufgabendateien sind nicht gepaart: {len(tasks_de)} deutsche vs. "
            f"{len(tasks_en)} englische Aufgaben.")
    abweichungen = [i for i, (d, e) in enumerate(zip(tasks_de, tasks_en))
                    if d["gold"] != e["gold"]]
    if abweichungen:
        raise SystemExit(
            f"Aufgabenpaarung verletzt: abweichende Loesung an Position(en) "
            f"{abweichungen[:10]}{' ...' if len(abweichungen) > 10 else ''}. "
            f"Die de-/en-Fassung muss dieselbe Aufgabe sein.")
    return list(zip(tasks_de, tasks_en))


def run_one(client, condition_key: str, cond: dict, task_de: dict, task_en: dict,
            run_idx: int, chash: str, is_mock: bool, komplexitaet: dict) -> tuple[dict, dict]:
    row = {f: "" for f in config.LOG_FIELDS}
    seed = config.SEED_BASE + run_idx
    row.update({
        "condition": condition_key, "condition_nr": cond["nummer"],
        "task_type": config.TASK_TYPE,
        "run_idx": run_idx, "model_id": config.MODEL_ID,
        "prompt_version": prompts.PROMPT_VERSION, "config_hash": chash,
        "seed": seed,
        "mock": 1 if is_mock else 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tokens_translation_in": 0, "tokens_translation_out": 0,
        "tokens_reasoning_in": 0, "tokens_reasoning_out": 0,
        "latency_translation_ms": 0, "latency_reasoning_ms": 0,
    })

    source_task = task_en if cond["source_lang"] == "en" else task_de
    gold = source_task["gold"]
    row["task_id"] = source_task["task_id"]
    row["task_index"] = source_task["index"]
    row["gold_answer"] = gold

    k = komplexitaet.get(f"{source_task['index']:03d}")
    row["complexity"] = k["stufe"] if k else config.COMPLEXITY_UNKNOWN
    row["complexity_steps"] = k["schritte"] if k else ""

    artefakte = {
        "condition": condition_key, "task_id": source_task["task_id"],
        "task_index": source_task["index"], "run_idx": run_idx,
    }

    task_text = source_task["question"]
    t_start = time.perf_counter()

    if cond["translate_task"]:
        msgs = prompts.build_translation_messages(task_text, src="de", tgt="en")
        t0 = time.perf_counter()
        r = client.chat(msgs, temperature=config.TEMPERATURE_TRANSLATION,
                        top_p=config.TOP_P_TRANSLATION,
                        reasoning_effort=config.REASONING_EFFORT_TRANSLATION,
                        max_tokens=config.MAX_TOKENS_TRANSLATION)
        row["latency_translation_ms"] += int((time.perf_counter() - t0) * 1000)
        row["tokens_translation_in"] += r["prompt_tokens"]
        row["tokens_translation_out"] += r["completion_tokens"]
        uebersetzung = r["content"].strip()
        if not uebersetzung:
            raise RuntimeError(
                f"Uebersetzung DE->EN leer (finish_reason="
                f"{r.get('finish_reason')!r}, {r['completion_tokens']} Token "
                f"erzeugt). Ohne Uebersetzung waere dies keine Pivot-Bedingung. "
                f"Denkt das Modell trotz reasoning_effort="
                f"{config.REASONING_EFFORT_TRANSLATION!r} noch, oder ist "
                f"MAX_TOKENS_TRANSLATION zu klein?")
        artefakte["uebersetzung_src_de"] = task_text
        artefakte["uebersetzung_mt_en"] = uebersetzung
        artefakte["uebersetzung_ref_en"] = task_en["question"]
        task_text = uebersetzung

    msgs = prompts.build_reasoning_messages(condition_key, task_text)
    t0 = time.perf_counter()
    r = client.chat(
        msgs,
        temperature=config.TEMPERATURE_MOCK if is_mock else config.TEMPERATURE_REASONING,
        top_p=config.TOP_P_REASONING, top_k=config.TOP_K_REASONING,
        min_p=config.MIN_P_REASONING,
        presence_penalty=config.PRESENCE_PENALTY_REASONING,
        repetition_penalty=config.REPETITION_PENALTY_REASONING,
        max_tokens=config.MAX_TOKENS_REASONING,
        seed=seed,
    )
    row["latency_reasoning_ms"] = int((time.perf_counter() - t0) * 1000)
    row["tokens_reasoning_in"] = r["prompt_tokens"]
    row["tokens_reasoning_out"] = r["completion_tokens"]

    row["finish_reason_reasoning"] = r.get("finish_reason", "")
    row["truncated"] = int(r.get("finish_reason") == "length")
    if not is_mock and r.get("model_actual"):
        row["model_id"] = r["model_actual"]

    trace, final_text = split_reasoning_trace(r)
    answer = extract_final_number(final_text)
    artefakte["reasoning_trace"] = trace
    artefakte["reasoning_final"] = final_text

    if cond["translate_answer_back"]:
        msgs = prompts.build_translation_messages(final_text, src="en", tgt="de")
        t0 = time.perf_counter()
        r2 = client.chat(msgs, temperature=config.TEMPERATURE_TRANSLATION,
                         top_p=config.TOP_P_TRANSLATION,
                         reasoning_effort=config.REASONING_EFFORT_TRANSLATION,
                         max_tokens=config.MAX_TOKENS_TRANSLATION)
        row["latency_translation_ms"] += int((time.perf_counter() - t0) * 1000)
        row["tokens_translation_in"] += r2["prompt_tokens"]
        row["tokens_translation_out"] += r2["completion_tokens"]
        artefakte["rueckuebersetzung_de"] = r2["content"]

    detected, verified, konfidenz = sprachverifikation.verify_reasoning_language(
        trace, cond["reasoning_lang"])
    row["reasoning_lang_detected"] = detected
    row["lang_verified"] = int(verified)
    row["lang_confidence"] = round(konfidenz, 4)
    anteil = sprachverifikation.sprachanteil(trace, cond["reasoning_lang"])
    row["lang_anteil_ziel"] = ("" if anteil["anteil"] is None
                               else round(anteil["anteil"], 4))
    row["lang_abdeckung"] = ("" if anteil["abdeckung"] is None
                             else round(anteil["abdeckung"], 4))
    row["lang_segmente_gemessen"] = anteil["segmente_gemessen"]
    artefakte["sprachverteilung"] = anteil["verteilung"]

    row["answer_extracted"] = "" if answer is None else answer
    row["correct"] = int(answer is not None and gold is not None and answer == gold)
    row["latency_total_ms"] = int((time.perf_counter() - t_start) * 1000)
    return row, artefakte


def lauf_pfade(run_id: str) -> tuple[Path, Path, Path]:
    d = config.lauf_verzeichnis(run_id)
    return (d / f"runs_{run_id}.csv",
            d / f"runs_{run_id}.artefakte.jsonl",
            d / f"runs_{run_id}.audit.json")


def lies_csv_zeilen(pfad: Path) -> list[dict]:
    with pfad.open(encoding="utf-8", newline="") as fh:
        zeilen = list(csv.DictReader(fh))
    if zeilen and not (zeilen[-1].get("timestamp") or "").strip():
        print(f"  [warn] Letzte Zeile in {pfad.name} ist unvollstaendig "
              f"(Abbruch mitten im Schreiben?) - sie wird verworfen und der Lauf "
              f"bei --resume wiederholt.", file=sys.stderr)
        zeilen = zeilen[:-1]
    return zeilen


def erledigte_laeufe(zeilen: list[dict]) -> set[tuple[str, str, str]]:
    return {(z.get("condition", ""), str(z.get("task_index", "")),
             str(z.get("run_idx", ""))) for z in zeilen}


def zaehle_kennzahlen(zeilen: list[dict]) -> dict:
    return {
        "rows_written": len(zeilen),
        "rows_with_error": sum(1 for z in zeilen if (z.get("error") or "").strip()),
        "rows_lang_verification_failed": sum(1 for z in zeilen
                                             if z.get("lang_verified") == "0"),
        "rows_truncated": sum(1 for z in zeilen if z.get("truncated") == "1"),
        "modelle_im_log": sorted({z["model_id"] for z in zeilen if z.get("model_id")}),
    }


def modell_unveraendert(vorher: dict, nachher: dict):
    if not vorher or not nachher or vorher.get("fehler") or nachher.get("fehler"):
        return None
    felder = ("quantisierung", "architektur", "format", "loaded_context_length")
    return all(vorher.get(f) == nachher.get(f) for f in felder)


def baue_audit(run_id: str, chash: str, is_mock: bool, n_runs: int,
               cond_keys: list[str], n_tasks: int,
               modell_vorher: dict, modell_nachher: dict,
               nachgetragen: bool = False) -> dict:
    csv_path, art_path, _ = lauf_pfade(run_id)
    kennzahlen = zaehle_kennzahlen(lies_csv_zeilen(csv_path))
    audit = {
        "run_id": run_id, "mock": is_mock,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": config.MODEL_ID, "config_hash": chash,
        "modell_laufzeit_vorher": modell_vorher or {},
        "modell_laufzeit_nachher": modell_nachher or {},
        "modell_laufzeit_unveraendert": modell_unveraendert(modell_vorher, modell_nachher),
        "prompt_version": prompts.PROMPT_VERSION,
        "sampling": {
            "temperature_translation": config.TEMPERATURE_TRANSLATION,
            "reasoning_effort_translation": config.REASONING_EFFORT_TRANSLATION,
            "temperature_reasoning": (config.TEMPERATURE_MOCK if is_mock
                                      else config.TEMPERATURE_REASONING),
            "top_p_reasoning": config.TOP_P_REASONING,
            "top_k_reasoning": config.TOP_K_REASONING,
            "min_p_reasoning": config.MIN_P_REASONING,
            "presence_penalty_reasoning": config.PRESENCE_PENALTY_REASONING,
            "repetition_penalty_reasoning": config.REPETITION_PENALTY_REASONING,
            "quelle_sampling": "Modellkarte Qwen/Qwen3.5-9B, Best Practices, "
                               "Thinking-Mode, general tasks (abgerufen 16.07.2026; "
                               "archiviert als Quellen/qwen35card9b2026.md)",
            "seed_base": config.SEED_BASE,
            "seed_je_durchlauf": [config.SEED_BASE + i for i in range(n_runs)],
            "max_tokens_reasoning": config.MAX_TOKENS_REASONING,
        },
        "conditions": cond_keys, "n_runs": n_runs,
        "n_tasks_per_condition": n_tasks,
        "sprachverifikation": sprachverifikation.detektor_info(),
        "datensatz": dataset_version(),
        "komplexitaet": komplexitaet_version(),
        "rohdaten": {
            "csv": csv_path.name,
            "csv_sha256": sha256_file(csv_path),
            "artefakte": art_path.name,
            "artefakte_sha256": sha256_file(art_path) if art_path.exists() else None,
        },
        "note": "MOCK-Lauf: keine echten Messdaten." if is_mock else "Echter Messlauf.",
    }
    audit.update(kennzahlen)
    if nachgetragen:
        audit["nachtraeglich_erzeugt"] = True
        audit["note"] += (" Vermerk nachtraeglich aus der CSV erzeugt (der Lauf wurde "
                          "abgebrochen). Die Modell-Metadaten stammen vom Zeitpunkt "
                          "des Nachtragens, nicht vom Lauf.")
    return audit


def schreibe_audit(audit: dict) -> Path:
    _, _, audit_path = lauf_pfade(audit["run_id"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False),
                          encoding="utf-8")
    if audit.get("modell_laufzeit_unveraendert") is False:
        print("\n  [WARNUNG] Die Modell-Metadaten haben sich waehrend der Kampagne\n"
              "  GEAENDERT (Quantisierung/Kontextlaenge/Architektur). Die Zeilen des\n"
              "  Laufs stammen dann aus zwei verschiedenen Konfigurationen und sind\n"
              "  nicht vergleichbar - siehe modell_laufzeit_vorher/-_nachher im\n"
              "  Audit-Vermerk.\n", file=sys.stderr)
    if len(audit.get("modelle_im_log") or []) > 1:
        print(f"\n  [WARNUNG] Im Log stehen MEHRERE Modelle: "
              f"{audit['modelle_im_log']}. Alle Bedingungen muessen auf demselben\n"
              f"  Modell laufen; diese Rohdaten sind so nicht auswertbar.\n",
              file=sys.stderr)
    return audit_path


def audit_nachtragen(run_id: str) -> Path:
    csv_path, _, _ = lauf_pfade(run_id)
    if not csv_path.exists():
        raise SystemExit(f"Keine Rohdaten fuer --audit-nachtragen: {csv_path}")
    zeilen = lies_csv_zeilen(csv_path)
    if not zeilen:
        raise SystemExit(f"Rohdaten leer: {csv_path}")

    hashes = {z.get("config_hash") for z in zeilen if z.get("config_hash")}
    if len(hashes) > 1:
        raise SystemExit(
            f"Die Rohdaten tragen MEHRERE Config-Hashes ({sorted(hashes)}). Der Lauf "
            f"waere unter wechselnder Konfiguration entstanden und nicht auswertbar.")
    chash = hashes.pop() if hashes else ""
    if chash != config_hash():
        print(f"  [warn] Die Konfiguration hat sich seit dem Lauf geaendert "
              f"(Log: {chash[:8]}, jetzt: {config_hash()[:8]}). Der Vermerk uebernimmt "
              f"den Hash AUS DEM LOG; die uebrigen Config-Angaben darin (Sampling etc.) "
              f"beschreiben den heutigen Stand und koennen abweichen.", file=sys.stderr)

    cond_keys = sorted({z["condition"] for z in zeilen if z.get("condition")})
    laeufe = [int(z["run_idx"]) for z in zeilen if (z.get("run_idx") or "").isdigit()]
    aufgaben = {z["task_index"] for z in zeilen if (z.get("task_index") or "") != ""}
    is_mock = any(z.get("mock") == "1" for z in zeilen)
    audit = baue_audit(
        run_id=run_id, chash=chash, is_mock=is_mock,
        n_runs=(max(laeufe) + 1) if laeufe else 0,
        cond_keys=cond_keys, n_tasks=len(aufgaben),
        modell_vorher={}, modell_nachher={} if is_mock else modell_metadaten(),
        nachgetragen=True)
    pfad = schreibe_audit(audit)
    print(f"Audit-Vermerk nachgetragen: {pfad}")
    print(f"  Zeilen: {audit['rows_written']} (Fehler: {audit['rows_with_error']}) | "
          f"Bedingungen: {len(cond_keys)} | Aufgaben: {len(aufgaben)} | "
          f"Durchlaeufe: {audit['n_runs']}")
    return pfad


def run_campaign(is_mock: bool, limit: int, only_conditions=None, n_runs=None,
                 praefix: str | None = None, resume_run_id: str | None = None) -> str:
    n_runs = n_runs or config.N_RUNS
    chash = config_hash()
    if not is_mock:
        assert_ready_for_real_run()

    client = MockClient(config.MODEL_ID) if is_mock else LMStudioClient(
        config.API_BASE, config.API_KEY, config.MODEL_ID, config.REQUEST_TIMEOUT_S)
    modell_vorher = {}
    if not is_mock:
        modell_vorher = pruefe_modellserver(client)

    paare = load_task_pairs()
    if limit:
        paare = paare[:limit]
    komplexitaet = config.load_complexity()
    if not komplexitaet:
        print("WARNUNG: keine Komplexitaetszuordnung gefunden - Aufgaben werden "
              f"als '{config.COMPLEXITY_UNKNOWN}' gefuehrt "
              f"(erzeugen: python datensatz/komplexitaet.py)", file=sys.stderr)

    cond_keys = list(config.CONDITIONS.keys())
    if only_conditions:
        cond_keys = [k for k in cond_keys if k in only_conditions]

    if resume_run_id:
        run_id = resume_run_id
        csv_path, art_path, _ = lauf_pfade(run_id)
        if not csv_path.exists():
            raise SystemExit(f"Kein fortsetzbarer Lauf: {csv_path} fehlt.")
        erledigt = erledigte_laeufe(lies_csv_zeilen(csv_path))
        if not run_id.endswith(chash[:8]):
            raise SystemExit(
                f"Abbruch: Die Konfiguration passt nicht zum Lauf.\n"
                f"  Lauf     : {run_id}\n"
                f"  jetzt    : config_hash {chash[:8]}\n"
                f"Eine Wiederaufnahme unter geaenderter Konfiguration wuerde zwei "
                f"Konfigurationen in einer Datei vermischen. Entweder die aeltere "
                f"Konfiguration wiederherstellen oder einen neuen Lauf starten.")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        tag = praefix or (config.RUN_PRAEFIX_MOCK if is_mock else config.RUN_PRAEFIX_REAL)
        if is_mock and config.RUN_PRAEFIX_MOCK not in tag:
            tag = f"{config.RUN_PRAEFIX_MOCK}_{tag}"
        run_id = f"{tag}_{stamp}_{chash[:8]}"
        csv_path, art_path, _ = lauf_pfade(run_id)
        erledigt = set()
    config.lauf_verzeichnis(run_id).mkdir(parents=True, exist_ok=True)

    gesamt = len(cond_keys) * len(paare) * n_runs
    fertig = len(erledigt)
    print(f"Lauf {run_id}")
    print(f"  Plan: {len(cond_keys)} Bedingungen x {len(paare)} Aufgaben x "
          f"{n_runs} Durchlaeufe = {gesamt} Laeufe")
    if resume_run_id:
        print(f"  Wiederaufnahme: {fertig} von {gesamt} Laeufen bereits erledigt, "
              f"{gesamt - fertig} offen.")
        if fertig >= gesamt:
            print("  Nichts zu tun - der Lauf ist vollstaendig. "
                  "Es wird nur der Audit-Vermerk neu erzeugt.")

    dauern = []
    modus = "a" if resume_run_id else "w"
    with csv_path.open(modus, newline="", encoding="utf-8") as fh, \
            art_path.open(modus, encoding="utf-8") as afh:
        writer = csv.DictWriter(fh, fieldnames=config.LOG_FIELDS)
        if not resume_run_id:
            writer.writeheader()
        for ckey in cond_keys:
            cond = config.CONDITIONS[ckey]
            for t_de, t_en in paare:
                quelle = t_en if cond["source_lang"] == "en" else t_de
                for run_idx in range(n_runs):
                    if (ckey, str(quelle["index"]), str(run_idx)) in erledigt:
                        continue
                    t0 = time.perf_counter()
                    try:
                        row, artefakte = run_one(client, ckey, cond, t_de, t_en,
                                                 run_idx, chash, is_mock, komplexitaet)
                        row["run_id"] = run_id
                        artefakte["run_id"] = run_id
                        afh.write(json.dumps(artefakte, ensure_ascii=False) + "\n")
                        status = ("ok" if row["correct"] else "falsch")
                        if row["truncated"]:
                            status = "gekuerzt"
                        if not row["lang_verified"]:
                            status += f"/Sprache {row['reasoning_lang_detected']}"
                    except Exception as exc:
                        row = {f: "" for f in config.LOG_FIELDS}
                        row.update({
                            "run_id": run_id, "condition": ckey,
                            "condition_nr": cond["nummer"],
                            "task_id": quelle["task_id"],
                            "task_index": quelle["index"],
                            "run_idx": run_idx, "model_id": config.MODEL_ID,
                            "prompt_version": prompts.PROMPT_VERSION, "config_hash": chash,
                            "mock": 1 if is_mock else 0,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                        status = f"FEHLER {type(exc).__name__}"
                    writer.writerow(row)
                    fh.flush()
                    afh.flush()

                    fertig += 1
                    dauern.append(time.perf_counter() - t0)
                    schnitt = sum(dauern) / len(dauern)
                    rest = formatiere_dauer(schnitt * (gesamt - fertig))
                    print(f"[{fertig:>{len(str(gesamt))}}/{gesamt} "
                          f"{100 * fertig / gesamt:5.1f}%] {ckey:<13} "
                          f"{quelle['task_id']} r{run_idx} | {dauern[-1]:6.1f}s | "
                          f"Mittel {schnitt:6.1f}s | Rest ca. {rest} | {status}",
                          flush=True)

    audit = baue_audit(run_id=run_id, chash=chash, is_mock=is_mock, n_runs=n_runs,
                       cond_keys=cond_keys, n_tasks=len(paare),
                       modell_vorher=modell_vorher,
                       modell_nachher={} if is_mock else modell_metadaten())
    audit_path = schreibe_audit(audit)
    print(f"\nKampagne fertig: {run_id}")
    print(f"  Ordner: {config.lauf_verzeichnis(run_id)}")
    print(f"  Zeilen: {audit['rows_written']} (Fehler: {audit['rows_with_error']}) | "
          f"Bedingungen: {len(cond_keys)} | Aufgaben/Bedingung: {len(paare)} | "
          f"Durchläufe: {n_runs}")
    print(f"  Sprachverifikation fehlgeschlagen: "
          f"{audit['rows_lang_verification_failed']} | "
          f"gekürzt: {audit['rows_truncated']}")
    print(f"  Rohdaten: {csv_path.name} | Artefakte: {art_path.name} | "
          f"Audit: {audit_path.name}")
    return run_id


def main() -> int:
    ap = argparse.ArgumentParser(description="PA1-Mess-Pipeline (vier Sprachstrategie-Bedingungen).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="Mock-/Dry-Run (Standard): kein Modell, keine echten Daten")
    mode.add_argument("--real", action="store_true", help="Echter Lauf gegen LM Studio (beaufsichtigt)")
    ap.add_argument("--limit", type=int, default=2, help="Aufgaben je Bedingung begrenzen (Standard: 2 für Smoke-Test; 250 = Vollausbau)")
    ap.add_argument("--n-runs", type=int, default=None, help="Durchläufe je Bedingung×Aufgabe (Standard: config.N_RUNS)")
    ap.add_argument("--conditions", nargs="+", default=None, help="nur diese Bedingungs-IDs (Standard: alle vier)")
    ap.add_argument("--resume", metavar="RUN_ID", default=None,
                    help="abgebrochenen Lauf fortsetzen: bereits geloggte Läufe werden "
                         "übersprungen, die Rohdaten fortgeschrieben (gleiche --limit/"
                         "--n-runs/--conditions angeben)")
    ap.add_argument("--audit-nachtragen", metavar="RUN_ID", default=None,
                    help="nur den Audit-Vermerk aus der CSV eines (abgebrochenen) Laufs "
                         "erzeugen; misst nichts")
    args = ap.parse_args()

    if args.audit_nachtragen:
        audit_nachtragen(args.audit_nachtragen)
        return 0

    is_mock = not args.real
    print(f"Modus: {'MOCK (keine echten Messdaten)' if is_mock else 'ECHT'} | "
          f"limit={args.limit} | n_runs={args.n_runs or config.N_RUNS}")
    run_campaign(is_mock=is_mock, limit=args.limit,
                 only_conditions=args.conditions, n_runs=args.n_runs,
                 resume_run_id=args.resume)
    if is_mock:
        print("Hinweis: MOCK-Ausgabe unter benchmark/runs/ ist NICHT versioniert und "
              "enthält KEINE echten Ergebnisse.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
