#!/usr/bin/env python3
"""
edgar_qa.py
-----------
Thin CLI wrapper for the OpenClaw EDGAR research skill.

This script is invoked by the OpenClaw agent following the instructions in SKILL.md.
It delegates to qa.py in the same skill directory.

Usage:
    python3 edgar_qa.py --question "What are AAPL's key risk factors?" --ticker AAPL
    python3 edgar_qa.py --question "Latest private placements?" --ticker MSFT --form-type 8-K
    python3 edgar_qa.py --question "Who owns >5% of TSLA?" --ticker TSLA --date-gte 2025-01-01
    python3 edgar_qa.py --question "Recent filing overview" --ticker BTDR

Always prints JSON to stdout (agent reads this).
Non-zero exit code on error (agent handles this).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve project root — always the parent of .agents/
# ---------------------------------------------------------------------------

_SKILL_DIR   = Path(__file__).resolve().parent          # .openclaw/skills/edgar-research/
QA_SCRIPT    = _SKILL_DIR / "qa.py"
VENV_PYTHON  = _SKILL_DIR / "venv" / "bin" / "python"
SETUP_SCRIPT = _SKILL_DIR / "setup.sh"

if not QA_SCRIPT.exists():
    _err = {"error": f"qa.py not found at {QA_SCRIPT}. Is the skill installed correctly?"}
    print(json.dumps(_err, indent=2))
    sys.exit(1)


# ---------------------------------------------------------------------------
# Parse arguments  (mirrors qa.py CLI exactly)
# ---------------------------------------------------------------------------

def _parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Ask a question against SEC EDGAR filings for a ticker (OpenClaw skill wrapper).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument("--question",    required=True, help="Natural language question")
    ap.add_argument("--ticker",      required=True, help="Ticker symbol (e.g. AAPL)")
    ap.add_argument("--form-type",   default=None,
                    help="Filter by form (optional), e.g. 10-K | 10-Q | 20-F | 8-K | 6-K | SCHEDULE 13D | DEF 14A")
    ap.add_argument("--filing-date", default=None, help="Exact filing date YYYY-MM-DD")
    ap.add_argument("--date-gte",    default=None, help="Filings on/after YYYY-MM-DD")
    ap.add_argument("--top-k",       type=int, default=8, help="Chunks to retrieve (default: 8)")
    ap.add_argument("--overview-all-docs", action="store_true",
                    help="Build overview context from every matching document (1+ chunk per doc)")
    ap.add_argument("--per-doc-k", type=int, default=1,
                    help="Chunks to keep per document when --overview-all-docs is enabled")
    ap.add_argument("--embed-model", default="openai", choices=["openai"], help="Embedding backend (OpenAI only)")
    ap.add_argument("--llm-provider", default="openai-compatible", choices=["anthropic", "openai", "openai-compatible"])
    ap.add_argument("--llm-model",   default=None, help="LLM model ID (defaults by provider)")
    ap.add_argument("--llm-base-url", default="https://api.deepinfra.com/v1/openai")
    ap.add_argument("--db-path",     default=str(_SKILL_DIR / "data" / "chroma_db"))
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Validate environment
# ---------------------------------------------------------------------------

def _check_env(args: argparse.Namespace) -> list[str]:
    errors = []
    if not os.environ.get("OPENAI_API_KEY"):
        errors.append("OPENAI_API_KEY is not set (needed for embedding).")
    if args.llm_provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            errors.append("ANTHROPIC_API_KEY is not set (needed for anthropic LLM answer generation).")
    elif args.llm_provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            errors.append("OPENAI_API_KEY is not set (needed for OpenAI LLM answer generation).")
    else:
        if not (os.environ.get("LLM_API_KEY") or os.environ.get("DEEPINFRA_API_KEY")):
            errors.append("LLM_API_KEY or DEEPINFRA_API_KEY is not set (needed for openai-compatible LLM answer generation).")
    return errors


# ---------------------------------------------------------------------------
# Build the qa.py command and run it
# ---------------------------------------------------------------------------


def _resolve_python() -> str:
    if VENV_PYTHON.exists():
        return str(VENV_PYTHON)
    return sys.executable


def _ensure_venv() -> None:
    if VENV_PYTHON.exists():
        return
    if not SETUP_SCRIPT.exists():
        out = {"error": f"setup.sh not found at {SETUP_SCRIPT}; cannot initialize skill environment."}
        print(json.dumps(out, indent=2))
        sys.exit(1)

    bootstrap = subprocess.run(
        ["bash", str(SETUP_SCRIPT)],
        cwd=str(_SKILL_DIR),
        capture_output=True,
        text=True,
    )
    if bootstrap.returncode != 0:
        details = (bootstrap.stderr or bootstrap.stdout).strip()
        out = {
            "error": "Failed to initialize skill environment with setup.sh.",
            "details": details,
        }
        print(json.dumps(out, indent=2))
        sys.exit(1)


def _build_cmd(args: argparse.Namespace, python_exec: str) -> list[str]:
    cmd = [
        python_exec, str(QA_SCRIPT),
        args.question,
        "--ticker",      args.ticker,
        "--top-k",       str(args.top_k),
        "--per-doc-k",   str(args.per_doc_k),
        "--embed-model", args.embed_model,
        "--llm-provider", args.llm_provider,
        "--llm-base-url", args.llm_base_url,
        "--db-path",     args.db_path,
        "--json",                           # always emit JSON
    ]
    if args.llm_model:
        cmd += ["--llm-model", args.llm_model]
    if args.form_type:
        cmd += ["--form-type", args.form_type]
    if args.filing_date:
        cmd += ["--filing-date", args.filing_date]
    if args.date_gte:
        cmd += ["--date-gte", args.date_gte]
    if args.overview_all_docs:
        cmd += ["--overview-all-docs"]
    return cmd


def main() -> None:
    args = _parse()
    _ensure_venv()
    python_exec = _resolve_python()

    # --- env check ---
    env_errors = _check_env(args)
    if env_errors:
        out = {"error": " | ".join(env_errors), "question": args.question}
        print(json.dumps(out, indent=2))
        sys.exit(1)

    cmd = _build_cmd(args, python_exec)

    # Run qa.py as a subprocess so its logging goes to stderr (agent ignores it)
    # and its JSON output goes to stdout (agent reads it).
    result = subprocess.run(
        cmd,
        cwd=str(_SKILL_DIR),
        capture_output=False,   # let stderr flow through for debugging
        text=True,
    )

    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
