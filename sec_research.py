#!/usr/bin/env python3
"""
sec_research.py
---------------
Filing-only research entrypoint for edgar-research-core.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

from qa import AnswerWithCitations, answer as filing_answer

MODE_CHOICES = ["filing"]
DEFAULT_LLM_PROVIDER = "openai-compatible"
DEFAULT_OPENAI_COMPAT_BASE_URL = "https://api.deepinfra.com/v1/openai"

_UPPER_TICKER_RE = re.compile(r"\b[A-Z]{1,5}\b")
_EXCLUDED_TICKER_TOKENS = {
    "SEC",
    "ECFR",
    "NASDAQ",
    "RULE",
    "FORM",
    "ETF",
    "AI",
    "USA",
    "USD",
    "IPO",
}
_COMMON_NON_TICKER_TOKENS = {"AND", "THE", "WITH", "FROM", "THIS", "THAT", "WHAT", "WHICH"}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Filing research router.")
    ap.add_argument("--question", default=None, help="User question")
    ap.add_argument("--query", default=None, help="Alias of --question")
    ap.add_argument("--ticker", default=None, help="Ticker for filing questions")
    ap.add_argument("--mode", default="filing", choices=MODE_CHOICES)

    ap.add_argument("--form-type", default=None)
    ap.add_argument("--filing-date", default=None)
    ap.add_argument("--date-gte", default=None)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--overview-all-docs", action="store_true")
    ap.add_argument("--per-doc-k", type=int, default=1)

    ap.add_argument("--llm-provider", default=DEFAULT_LLM_PROVIDER,
                    choices=["anthropic", "openai", "openai-compatible", "extractive"])
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--llm-base-url", default=DEFAULT_OPENAI_COMPAT_BASE_URL)

    ap.add_argument("--db-path", default=None,
                    help="Override filing ChromaDB path")
    ap.add_argument("--collection", default="edgar_chunks")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()
    if not args.question and args.query:
        args.question = args.query
    if not args.question:
        ap.error("one of --question or --query is required")
    return args


def _resolve_llm_key(provider: str) -> Optional[str]:
    p = (provider or "").strip().lower()
    if p == "extractive":
        return None
    if p == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise ValueError("ANTHROPIC_API_KEY is required for --llm-provider anthropic.")
        return key
    if p == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("OPENAI_API_KEY is required for --llm-provider openai.")
        return key
    key = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPINFRA_API_KEY", "")
    if not key:
        raise ValueError("LLM_API_KEY or DEEPINFRA_API_KEY is required for --llm-provider openai-compatible.")
    return key


def _has_local_ticker_data(ticker: str) -> bool:
    t = (ticker or "").strip().upper()
    if not t:
        return False

    base = Path(__file__).resolve().parent
    filings_dir = base / "data" / "filings" / t
    if filings_dir.exists() and filings_dir.is_dir():
        return True

    parsed_dir = base / "data" / "parsed"
    if parsed_dir.exists():
        matches = list(parsed_dir.glob(f"{t}_*.json"))
        if matches:
            return True
    return False


def _extract_ticker_from_question(question: str) -> Optional[str]:
    toks = _UPPER_TICKER_RE.findall(question or "")
    candidates: list[str] = []
    for t in toks:
        if t in _EXCLUDED_TICKER_TOKENS:
            continue
        if t in _COMMON_NON_TICKER_TOKENS:
            continue
        candidates.append(t)

    for t in candidates:
        if _has_local_ticker_data(t):
            return t
    return None


def _run_filing_mode(args: argparse.Namespace, ticker: str, llm_key: str | None) -> dict:
    kwargs = {
        "question": args.question,
        "ticker": ticker,
        "form_type": args.form_type,
        "filing_date": args.filing_date,
        "date_gte": args.date_gte,
        "top_k": args.top_k,
        "overview_all_docs": args.overview_all_docs,
        "per_doc_k": args.per_doc_k,
        "llm_provider": args.llm_provider,
        "llm_model": args.llm_model,
        "llm_api_key": llm_key,
        "llm_base_url": args.llm_base_url,
        "openai_api_key": os.environ.get("OPENAI_API_KEY"),
        "collection": args.collection,
    }
    if args.db_path:
        kwargs["db_path"] = args.db_path

    result: AnswerWithCitations = filing_answer(**kwargs)
    payload = result.to_dict()
    payload.setdefault("mode", "filing")
    return payload


def main() -> None:
    args = _parse_args()

    ticker = args.ticker or _extract_ticker_from_question(args.question)
    llm_key = _resolve_llm_key(args.llm_provider)

    if not os.environ.get("OPENAI_API_KEY") and not (args.llm_provider == "extractive"):
        raise ValueError("OPENAI_API_KEY is required for filing mode embeddings.")

    if not ticker:
        raise ValueError("Ticker is required for filing mode (pass --ticker).")

    payload = _run_filing_mode(args, ticker=ticker, llm_key=llm_key)

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(payload.get("answer", ""))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)
