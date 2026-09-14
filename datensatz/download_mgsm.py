from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

GITHUB_RAW_BASE = "https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm"
KNOWN_LANGS = ["en", "de", "es", "fr", "ru", "zh", "ja", "th", "sw", "bn", "te"]
PROVENANCE_FILES = ["README.md", "LICENSE"]
EXPECTED_ROWS = 250
HF_DATASET = "juletxara/mgsm"


def http_get(url: str, timeout: int = 30) -> bytes:
    curl = shutil.which("curl")
    if curl:
        proc = subprocess.run(
            [curl, "-fsSL", "--max-time", str(timeout), url],
            capture_output=True,
        )
        if proc.returncode == 0:
            return proc.stdout
        raise RuntimeError(
            f"curl-Fehler ({proc.returncode}) fuer {url}: "
            f"{proc.stderr.decode('utf-8', 'replace')[:200]}"
        )
    req = urllib.request.Request(url, headers={"User-Agent": "pa1-mgsm-downloader"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def head_ok(url: str, timeout: int = 15) -> bool:
    curl = shutil.which("curl")
    if curl:
        proc = subprocess.run(
            [curl, "-fsSL", "-o", os.devnull, "-w", "%{http_code}",
             "--max-time", str(timeout), url],
            capture_output=True,
        )
        code = proc.stdout.decode("ascii", "replace").strip()
        return proc.returncode == 0 and code == "200"
    try:
        http_get(url, timeout=timeout)
        return True
    except Exception:
        return False


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_tsv(data: bytes) -> tuple[bool, str]:
    text = data.decode("utf-8")
    rows = [r for r in text.split("\n") if r.strip() != ""]
    if len(rows) != EXPECTED_ROWS:
        return False, f"{len(rows)} Zeilen (erwartet {EXPECTED_ROWS})"
    for i, r in enumerate(rows, 1):
        cols = r.split("\t")
        if len(cols) != 2:
            return False, f"Zeile {i}: {len(cols)} Spalten (erwartet 2)"
        if cols[1].strip() == "":
            return False, f"Zeile {i}: leere Loesung"
    return True, f"{len(rows)} Aufgaben, 2 Spalten, alle Loesungen belegt"


def fetch_github(langs: list[str], out: Path, dry_run: bool, force: bool) -> dict:
    manifest: dict = {}
    for lang in langs:
        fname = f"mgsm_{lang}.tsv"
        url = f"{GITHUB_RAW_BASE}/{fname}"
        dest = out / fname
        if dry_run:
            reachable = head_ok(url)
            print(f"  [dry-run] {url} -> {'erreichbar (200)' if reachable else 'NICHT erreichbar'}")
            manifest[fname] = {"url": url, "reachable": reachable}
            if not reachable:
                raise RuntimeError(f"Quelle nicht erreichbar: {url}")
            continue
        if dest.exists() and not force:
            print(f"  [skip] {fname} existiert bereits (--force zum Ueberschreiben)")
            data = dest.read_bytes()
        else:
            print(f"  [get ] {url}")
            data = http_get(url)
            dest.write_bytes(data)
        ok, detail = verify_tsv(data)
        status = "OK" if ok else "FEHLER"
        print(f"        -> Verifikation {status}: {detail}")
        manifest[fname] = {
            "url": url,
            "sha256": sha256_bytes(data),
            "bytes": len(data),
            "verified": ok,
            "detail": detail,
        }
        if not ok:
            raise RuntimeError(f"Verifikation fehlgeschlagen fuer {fname}: {detail}")

    if not dry_run:
        for fname in PROVENANCE_FILES:
            url = f"{GITHUB_RAW_BASE}/{fname}"
            try:
                data = http_get(url)
                (out / fname).write_bytes(data)
                manifest[fname] = {"url": url, "sha256": sha256_bytes(data), "bytes": len(data)}
                print(f"  [get ] {fname} (Provenienz)")
            except Exception as exc:
                print(f"  [warn] {fname} nicht geladen: {exc}")
    return manifest


def fetch_hf(langs: list[str], out: Path, dry_run: bool) -> dict:
    if dry_run:
        print(f"  [dry-run] wuerde ueber datasets-Bibliothek laden: {HF_DATASET} (Splits: {langs})")
        return {"dataset": HF_DATASET, "langs": langs, "mode": "dry-run"}
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit(
            "Die Bibliothek 'datasets' ist nicht installiert. "
            "Installiere sie mit `pip install datasets` oder nutze --source github."
        )
    manifest: dict = {}
    for lang in langs:
        ds = load_dataset(HF_DATASET, lang, split="test")
        dest = out / f"mgsm_{lang}.tsv"
        rows = 0
        with dest.open("w", encoding="utf-8") as fh:
            for ex in ds:
                fh.write(f"{ex['question']}\t{ex['answer_number']}\n")
                rows += 1
        manifest[dest.name] = {"dataset": HF_DATASET, "split": f"{lang}/test", "rows": rows}
        print(f"  [hf  ] {dest.name}: {rows} Aufgaben")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="MGSM (de/en) aus der offiziellen Quelle beziehen.")
    ap.add_argument("--langs", nargs="+", default=["de", "en"],
                    help="Sprachcodes (Standard: de en). Bekannt: " + ", ".join(KNOWN_LANGS))
    ap.add_argument("--out", default=str(Path(__file__).parent / "mgsm"),
                    help="Zielverzeichnis (Standard: datensatz/mgsm)")
    ap.add_argument("--source", choices=["github", "hf"], default="github",
                    help="Bezugsquelle (Standard: github = google-research/url-nlp)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Nur Erreichbarkeit/Plan pruefen, nichts herunterladen/schreiben")
    ap.add_argument("--force", action="store_true",
                    help="Vorhandene Dateien ueberschreiben")
    args = ap.parse_args()

    unknown = [l for l in args.langs if l not in KNOWN_LANGS]
    if unknown:
        print(f"WARNUNG: unbekannte Sprachcodes {unknown} - moeglicherweise nicht im Repo.", file=sys.stderr)

    out = Path(args.out)
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)

    print(f"MGSM-Bezug: source={args.source} langs={args.langs} dry_run={args.dry_run}")
    if args.source == "github":
        manifest = fetch_github(args.langs, out, args.dry_run, args.force)
    else:
        manifest = fetch_hf(args.langs, out, args.dry_run)

    if not args.dry_run:
        meta = {
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "source": args.source,
            "langs": args.langs,
            "expected_rows_per_lang": EXPECTED_ROWS,
            "files": manifest,
        }
        (out / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nManifest geschrieben: {out / 'manifest.json'}")
        print("Download + Verifikation abgeschlossen.")
    else:
        print("\nDry-Run abgeschlossen (nichts geschrieben).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
