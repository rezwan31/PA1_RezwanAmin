from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "datensatz" / "mgsm"
RUNS_DIR = REPO_ROOT / "benchmark" / "runs"
KOMPLEXITAET_FILE = DATA_DIR / "komplexitaet.json"
MANIFEST_FILE = DATA_DIR / "manifest.json"

RUN_PRAEFIX_REAL = "real"
RUN_PRAEFIX_MINI = "mini"
RUN_PRAEFIX_MOCK = "MOCK"

ARCHIV_DIR = RUNS_DIR / "_archiv"


def lauf_verzeichnis(run_id: str) -> Path:
    return RUNS_DIR / run_id


def finde_laufdateien(muster: str) -> list[Path]:
    treffer = set(RUNS_DIR.glob(muster)) | set(RUNS_DIR.glob(f"*/{muster}"))
    return sorted(p for p in treffer if ARCHIV_DIR not in p.parents)

MODEL_ID = "qwen3.5-9b"
API_BASE = "http://localhost:1234/v1"
API_KEY = "lm-studio"
REQUEST_TIMEOUT_S = 1200

TEMPERATURE_TRANSLATION = 0.0
TOP_P_TRANSLATION = 1.0
REASONING_EFFORT_TRANSLATION = "none"

TEMPERATURE_REASONING = 1.0
TOP_P_REASONING = 0.95
TOP_K_REASONING = 20
MIN_P_REASONING = 0.0
PRESENCE_PENALTY_REASONING = 1.5
REPETITION_PENALTY_REASONING = 1.0

TEMPERATURE_MOCK = 0.7

SEED_BASE = 20260713

MAX_TOKENS_REASONING = 32768
MAX_TOKENS_TRANSLATION = 1024

N_RUNS = 3

LANG_DE = "de"
LANG_EN = "en"

TASK_TYPE = "math_word_problem"

COMPLEXITY_LEVELS = ["niedrig", "mittel", "hoch"]
COMPLEXITY_UNKNOWN = "unbekannt"


def load_complexity() -> dict:
    if not KOMPLEXITAET_FILE.exists():
        return {}
    daten = json.loads(KOMPLEXITAET_FILE.read_text(encoding="utf-8"))
    return daten.get("by_index", {})


CONDITIONS = {
    "1_nativ_de": {
        "nummer": 1, "name": "nativ Deutsch",
        "source_lang": "de", "reasoning_lang": "de",
        "translate_task": False, "translate_answer_back": False,
    },
    "2_pivot_en": {
        "nummer": 2, "name": "Englisch-Pivot",
        "source_lang": "de", "reasoning_lang": "en",
        "translate_task": True, "translate_answer_back": True,
    },
    "3_gemischt": {
        "nummer": 3, "name": "gemischt",
        "source_lang": "de", "reasoning_lang": "en",
        "translate_task": False, "translate_answer_back": False,
    },
    "4_referenz_en": {
        "nummer": 4, "name": "native englische Referenz",
        "source_lang": "en", "reasoning_lang": "en",
        "translate_task": False, "translate_answer_back": False,
    },
}

LOG_FIELDS = [
    "run_id", "condition", "condition_nr", "task_id", "task_index",
    "task_type", "complexity", "complexity_steps",
    "run_idx", "model_id", "prompt_version", "seed",
    "tokens_translation_in", "tokens_translation_out",
    "tokens_reasoning_in", "tokens_reasoning_out",
    "latency_translation_ms", "latency_reasoning_ms", "latency_total_ms",
    "reasoning_lang_detected", "lang_confidence", "lang_verified",
    "lang_anteil_ziel", "lang_abdeckung", "lang_segmente_gemessen",
    "finish_reason_reasoning", "truncated",
    "answer_extracted", "gold_answer", "correct",
    "error", "mock", "timestamp", "config_hash",
]
