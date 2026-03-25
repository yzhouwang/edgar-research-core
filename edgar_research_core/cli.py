from __future__ import annotations

import chunk_filings
import edgar_setup
import fetch_filings
import normalize_filing
import qa
import sec_research


def fetch_main() -> None:
    fetch_filings.main()


def normalize_main() -> None:
    normalize_filing.main()


def chunk_main() -> None:
    chunk_filings.main()


def ingest_main() -> None:
    edgar_setup.main()


def qa_main() -> None:
    qa.main()


def research_main() -> None:
    sec_research.main()
