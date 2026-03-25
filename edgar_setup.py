#!/usr/bin/env python3
import sys
import subprocess
import argparse
import os
import json
from pathlib import Path

_SKILL_DIR = Path(__file__).resolve().parent
VENV_PYTHON = _SKILL_DIR / "venv" / "bin" / "python"
SETUP_SCRIPT = _SKILL_DIR / "setup.sh"


def _resolve_python() -> str:
    if VENV_PYTHON.exists():
        return str(VENV_PYTHON)
    return sys.executable


def _ensure_venv() -> None:
    if VENV_PYTHON.exists():
        return
    if not SETUP_SCRIPT.exists():
        print(json.dumps({
            "error": f"setup.sh not found at {SETUP_SCRIPT}; cannot initialize skill environment."
        }))
        sys.exit(1)

    bootstrap = subprocess.run(
        ["bash", str(SETUP_SCRIPT)],
        cwd=str(_SKILL_DIR),
        capture_output=True,
        text=True,
    )
    if bootstrap.returncode != 0:
        details = (bootstrap.stderr or bootstrap.stdout).strip()
        print(json.dumps({
            "error": "Failed to initialize skill environment with setup.sh.",
            "details": details,
        }))
        sys.exit(1)

def _check_env():
    if not os.environ.get("OPENAI_API_KEY"):
        print(json.dumps({"error": "OPENAI_API_KEY is missing (needed for Chroma embeddings)."}))
        sys.exit(1)


def _json_for_html(html_path: Path) -> Path:
    return _SKILL_DIR / "data" / "parsed" / f"{html_path.stem}.json"


def _needs_normalize(html_path: Path) -> bool:
    out_json = _json_for_html(html_path)
    if not out_json.exists():
        return True
    try:
        return html_path.stat().st_mtime > out_json.stat().st_mtime
    except OSError:
        return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", required=True)
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--forms", nargs="+", default=None,
                    help="Optional form filter list passed to fetch_filings.py, e.g. --forms 10-K 10-Q")
    ap.add_argument("--force-normalize", action="store_true",
                    help="Re-run normalize_filing.py for all matched HTML filings.")
    ap.add_argument("--force-chunk", action="store_true",
                    help="Force re-embedding all chunks (passes --force to chunk_filings.py).")
    args = ap.parse_args()
    _ensure_venv()
    _check_env()
    python_exec = _resolve_python()

    # 1. Fetch
    fetch_cmd = [
        python_exec,
        "fetch_filings.py",
        args.ticker,
        "--months",
        str(args.months),
        "--output",
        str(_SKILL_DIR / "data" / "filings"),
    ]
    if args.forms:
        fetch_cmd += ["--forms", *args.forms]
    res1 = subprocess.run(fetch_cmd, cwd=str(_SKILL_DIR), capture_output=True, text=True)
    if res1.returncode != 0:
        print(json.dumps({"error": "fetch_filings failed.", "details": res1.stderr}))
        sys.exit(1)

    # 2. Normalize
    ticker = args.ticker.upper()
    filings_root = _SKILL_DIR / "data" / "filings"
    ticker_dir = filings_root / ticker
    html_files = list(ticker_dir.glob(f"{ticker}_*.html"))
    if not html_files:
        # Backward compatibility with older flat layout.
        html_files = list(filings_root.glob(f"{ticker}_*.html"))
    if not html_files:
        print(json.dumps({"error": f"No downloaded HTML filings found for {args.ticker}."}))
        sys.exit(1)

    if args.force_normalize:
        normalize_targets = html_files
    else:
        normalize_targets = [f for f in html_files if _needs_normalize(f)]

    if normalize_targets:
        res2 = subprocess.run(
            [python_exec, "normalize_filing.py"] + [str(f) for f in normalize_targets],
            cwd=str(_SKILL_DIR), capture_output=True, text=True
        )
        if res2.returncode != 0:
            print(json.dumps({"error": "normalize_filing failed.", "details": res2.stderr}))
            sys.exit(1)

    # 3. Chunk
    json_files = list((_SKILL_DIR / "data" / "parsed").glob(f"{ticker}_*.json"))
    if not json_files:
        print(json.dumps({"error": f"No parsed JSON filings found for {args.ticker} after normalize step."}))
        sys.exit(1)

    chunk_cmd = [python_exec, "chunk_filings.py", "--model", "openai"]
    if args.force_chunk:
        chunk_cmd.append("--force")
    chunk_cmd += [str(f) for f in json_files]

    res3 = subprocess.run(
        chunk_cmd,
        cwd=str(_SKILL_DIR), capture_output=True, text=True
    )
    if res3.returncode != 0:
        print(json.dumps({"error": "chunk_filings failed.", "details": res3.stderr}))
        sys.exit(1)

    print(json.dumps({
        "status": "success", 
        "message": f"Successfully ingested latest {args.months} months of SEC filings for {args.ticker}.",
        "html_count": len(html_files),
        "normalized_count": len(normalize_targets),
        "json_count": len(json_files)
    }))

if __name__ == "__main__":
    main()
