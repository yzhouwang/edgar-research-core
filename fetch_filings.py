import argparse
import os
import time
import re
from pathlib import Path
from datetime import datetime, date, timedelta
from edgar_client import EdgarClient, logger

def compute_cutoff(months: int | None, days: int | None) -> date | None:
    if months is None and days is None:
        return None
    if days is not None:
        return date.today() - timedelta(days=days)

    # months -> approximate to 30 days each to avoid extra dependency
    # (good enough for a demo; if you want exact calendar months, use dateutil.relativedelta)
    return date.today() - timedelta(days=months * 30)

def normalize_form(form: str) -> str:
    """
    Canonicalize SEC form variants so ingestion/filtering is stable.
    We intentionally collapse amendment suffixes (/A) to the base form.
    """
    f = form.strip().upper()
    base = f[:-2] if f.endswith("/A") else f

    if base in {"10-K", "10-Q", "20-F", "8-K", "6-K", "DEF 14A", "F-1", "S-1"}:
        return base
    if base == "424B" or re.match(r"^424B\d+$", base):
        return "424B"
    if base in {"3", "4", "5"}:
        return base
    if base.startswith("SC TO"):
        return "SC TO"
    if base.startswith("SC 13G") or base.startswith("SCHEDULE 13G"):
        return "SCHEDULE 13G"
    if base.startswith("SC 13D") or base.startswith("SCHEDULE 13D"):
        return "SCHEDULE 13D"
    return base

DATA_DIR = Path(__file__).parent / "data" / "filings"

SUPPORTED_FORMS = (
    "10-K",
    "10-Q",
    "20-F",
    "8-K",
    "6-K",
    "SCHEDULE 13G",
    "SCHEDULE 13D",
    "DEF 14A",
    "F-1",
    "S-1",
    "424B",
    "3",
    "4",
    "5",
    "SC TO",
)


def _resolve_target_forms(forms: list[str] | None) -> dict[str, int]:
    if not forms:
        return {form: 100 for form in SUPPORTED_FORMS}

    selected: list[str] = []
    for raw in forms:
        for piece in str(raw).split(","):
            normalized = normalize_form(piece.strip())
            if normalized:
                selected.append(normalized)

    cleaned: list[str] = []
    seen: set[str] = set()
    for form in selected:
        if form in seen:
            continue
        seen.add(form)
        cleaned.append(form)

    unsupported = [f for f in cleaned if f not in SUPPORTED_FORMS]
    if unsupported:
        raise ValueError(
            f"Unsupported form(s): {', '.join(unsupported)}. "
            f"Supported forms: {', '.join(SUPPORTED_FORMS)}"
        )

    if not cleaned:
        raise ValueError("At least one valid form is required when --forms is provided.")

    return {form: 100 for form in cleaned}


def _list_filing_directory_items(client: EdgarClient, cik: str, acc_no_dashes: str) -> list[dict]:
    """Return SEC archive directory entries for one accession."""
    try:
        return client.list_filing_directory(cik, acc_no_dashes)
    except Exception as exc:
        logger.warning(f"Unable to list filing directory for accession {acc_no_dashes}: {exc}")
        return []


def _is_exhibit_99_candidate(name: str) -> bool:
    """Heuristic for event-form exhibit files likely containing substantive disclosure."""
    lower = name.lower()
    if not lower.endswith((".htm", ".html", ".txt", ".xml")):
        return False
    normalized = re.sub(r"[^a-z0-9]+", "", lower)
    return "ex99" in normalized or "exhibit99" in normalized


def _append_event_exhibits(
    client: EdgarClient,
    cik: str,
    accession_num: str,
    primary_doc: str,
    filepath: str,
) -> None:
    """Append EX-99* exhibit bodies into local event-form HTML (6-K / 8-K)."""
    acc_no_dashes = accession_num.replace("-", "")
    items = _list_filing_directory_items(client, cik, acc_no_dashes)
    if not items:
        return

    try:
        merged_html = Path(filepath).read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        logger.warning(f"Could not read local filing file for exhibit merge ({filepath}): {exc}")
        return

    appended = 0
    primary_lower = primary_doc.lower()
    for entry in items:
        name = str(entry.get("name", "")).strip()
        if not name:
            continue
        if "/" in name:
            continue
        if name.lower() == primary_lower:
            continue
        if not _is_exhibit_99_candidate(name):
            continue

        marker = f"EXHIBIT-APPEND:{name}"
        if marker in merged_html:
            continue

        exhibit_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_no_dashes}/{name}"
        try:
            exhibit_body = client.download_filing(exhibit_url)
        except Exception as exc:
            logger.warning(f"Failed to download exhibit {name} for {accession_num}: {exc}")
            continue

        merged_html += (
            f"\n<!-- {marker} -->\n"
            f"<div data-exhibit-source=\"{name}\">\n"
            f"<h2>Exhibit Attachment {name}</h2>\n"
            f"{exhibit_body}\n"
            "</div>\n"
        )
        appended += 1

    if appended:
        try:
            Path(filepath).write_text(merged_html, encoding="utf-8")
            logger.info(f"Appended {appended} EX-99 exhibits into {os.path.basename(filepath)}")
        except Exception as exc:
            logger.warning(f"Failed to persist exhibit merge for {filepath}: {exc}")


def _resolve_ticker_label(submissions: dict, ticker_or_cik: str) -> str:
    """Choose a stable ticker-based label for output folder + filenames."""
    tickers = submissions.get("tickers") or []
    if isinstance(tickers, list) and tickers:
        t = str(tickers[0]).strip().upper()
        if t:
            return t
    return str(ticker_or_cik).strip().upper()

def download_company_filings(
    ticker_or_cik,
    output_dir: str = str(DATA_DIR),
    months: int | None = None,
    days: int | None = None,
    forms: list[str] | None = None,
):
    """
    Downloads filings for a given company within an optional time window.
    Uses filings.recent.filingDate (YYYY-MM-DD) for filtering. :contentReference[oaicite:3]{index=3}
    """
    client = EdgarClient()
    os.makedirs(output_dir, exist_ok=True)

    try:
        submissions = client.get_submissions(ticker_or_cik)
    except Exception as e:
        logger.error(f"Failed to fetch submissions for {ticker_or_cik}: {e}")
        return

    cik = str(submissions.get('cik')).zfill(10)
    ticker_label = _resolve_ticker_label(submissions, ticker_or_cik)
    company_output_dir = Path(output_dir) / ticker_label
    company_output_dir.mkdir(parents=True, exist_ok=True)

    filings = submissions.get("filings", {}).get("recent", {})
    if not filings:
        logger.error("No recent filings found.")
        return

    # Forms supported by this skill.
    target_forms = _resolve_target_forms(forms)
    found_counts = {k: 0 for k in target_forms.keys()}

    forms = filings.get("form", [])
    acc_nums = filings.get("accessionNumber", [])
    primary_docs = filings.get("primaryDocument", [])
    report_dates = filings.get("reportDate", [])
    filing_dates = filings.get("filingDate", [])  # key for timeline filter :contentReference[oaicite:4]{index=4}

    cutoff = compute_cutoff(months=months, days=days)

    for i, raw_form in enumerate(forms):
        form = normalize_form(raw_form)

        # --- timeline filter ---
        raw_fd = filing_dates[i] if i < len(filing_dates) else ""
        fd = None
        try:
            if raw_fd:
                fd = datetime.strptime(raw_fd, "%Y-%m-%d").date()
        except Exception:
            logger.warning(f"Unparseable filingDate='{raw_fd}' for index={i}, form={raw_form}; treating as undated.")

        if cutoff is not None and fd is not None and fd < cutoff:
            # Only skip if we have an actual date AND it's older than the cutoff.
            # A missing date means the SEC submission doesn't record one (common for
            # ownership schedules); include those rather than silently dropping them.
            continue
        # ----------------------

        if form in target_forms and found_counts[form] < target_forms[form]:
            # For ownership forms, reportDate is structurally empty; fall back to filingDate.
            effective_date = report_dates[i] if report_dates[i] else raw_fd
            success = download_filing_doc(
                client, cik, acc_nums[i], primary_docs[i], effective_date, form, ticker_label, str(company_output_dir)
            )
            if success:
                found_counts[form] += 1

        if all(found_counts[k] >= max_count for k, max_count in target_forms.items()):
            break

def download_filing_doc(client, cik, accession_num, primary_doc, report_date, form, label, output_dir):
    # Some older submissions might not have a primary document
    if not primary_doc:
        logger.warning(f"No primary document available for {form} on {report_date}")
        return False

    acc_no_dashes = accession_num.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_no_dashes}/{primary_doc}"
    
    logger.info(f"Targeting {form} for {label} (Report Date: {report_date}). URL: {url}")
    
    # Generate an output file path
    safe_form = form.replace('-', '').replace('/', '').replace(' ', '')
    filename = f"{label.upper()}_{safe_form}_{report_date}.html"
    filepath = os.path.join(output_dir, filename)
    
    # Check if we already have it locally
    if os.path.exists(filepath):
        logger.info(f"File {filepath} already exists locally. Skipping download.")
        if form in {"6-K", "8-K"}:
            _append_event_exhibits(client, cik, accession_num, primary_doc, filepath)
        return True
        
    try:
        content = client.download_filing(url)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        logger.info(f"Successfully saved {filepath} ({len(content)} bytes)")
        if form in {"6-K", "8-K"}:
            _append_event_exhibits(client, cik, accession_num, primary_doc, filepath)
        return True
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download EDGAR filings for Phase A Demo (public only)."
    )
    parser.add_argument("symbol", nargs="?", help="Ticker symbol (e.g., AAPL) or CIK.")
    parser.add_argument("--ticker", default=None, help="Alias for positional symbol.")
    parser.add_argument("--output", default=str(DATA_DIR), help="Output directory.")
    parser.add_argument("--months", type=int, default=None, help="Download filings from the last N months (approx 30d/month).")
    parser.add_argument("--days", type=int, default=None, help="Download filings from the last N days (overrides --months).")
    parser.add_argument(
        "--forms",
        nargs="+",
        default=None,
        help="Optional form filter list, e.g. --forms 10-K 10-Q or --forms 10-K,10-Q",
    )

    args = parser.parse_args()
    symbol = args.symbol or args.ticker
    if not symbol:
        parser.error("symbol is required (pass positional symbol or --ticker)")
    download_company_filings(
        symbol,
        output_dir=args.output,
        months=args.months,
        days=args.days,
        forms=args.forms,
    )


if __name__ == "__main__":
    main()
