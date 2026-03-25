"""
normalize_filing.py
-------------------
Parses raw EDGAR filing HTML (10-K, 10-Q, 20-F, 8-K, 6-K, Schedule 13G/13D,
DEF 14A, F-1/S-1, 424B*, Forms 3/4/5, SC TO-*) into a consistent
internal representation:

    ParsedFiling
      .doc_id          str  – derived from filename
      .form_type       str  – e.g. "10-K", "8-K", "SCHEDULE 13D"
      .ticker          str
      .filing_date     str  – YYYY-MM-DD (from filename)
      .raw_text        str  – full plain text, whitespace-normalised
      .sections        list[Section]

    Section
      .heading         str   – e.g. "Item 5. Operating and Financial Review"
      .section_index   int   – 0-based position in document
      .char_offset     int   – start offset of heading in raw_text
      .paragraphs      list[Paragraph]

    Paragraph
      .text            str
      .para_index      int   – within section
      .char_offset     int   – start offset in raw_text
      .is_table        bool  – True when the source was an HTML <table>
"""

from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# sec-parser (MIT) – used for 20-F parsing pipeline
try:
    import sec_parser as sp
    from sec_parser.processing_steps.empty_element_classifier import EmptyElementClassifier
    from sec_parser.processing_steps.highlighted_text_classifier import HighlightedTextClassifier
    from sec_parser.processing_steps.individual_semantic_element_extractor.individual_semantic_element_extractor import IndividualSemanticElementExtractor
    from sec_parser.processing_steps.individual_semantic_element_extractor.single_element_checks.table_check import TableCheck
    from sec_parser.processing_steps.page_header_classifier import PageHeaderClassifier
    from sec_parser.processing_steps.page_number_classifier import PageNumberClassifier
    from sec_parser.processing_steps.table_classifier import TableClassifier
    from sec_parser.processing_steps.table_of_contents_classifier import TableOfContentsClassifier
    from sec_parser.processing_steps.text_classifier import TextClassifier
    from sec_parser.processing_steps.title_classifier import TitleClassifier
    _SEC_PARSER_AVAILABLE = True
except ImportError:
    _SEC_PARSER_AVAILABLE = False


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Paragraph:
    text: str
    para_index: int
    char_offset: int
    is_table: bool = False


@dataclass
class Section:
    heading: str
    section_index: int
    char_offset: int
    paragraphs: List[Paragraph] = field(default_factory=list)


@dataclass
class ParsedFiling:
    doc_id: str
    form_type: str
    ticker: str
    filing_date: str
    raw_text: str
    sections: List[Section] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_text(t: str) -> str:
    """Collapse whitespace and strip unicode garbage common in SEC filings."""
    t = t.replace("\xa0", " ").replace("\u00c2", "").replace("\u00a0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _clean_heading(t: str) -> str:
    """Like _clean_text but also collapses newlines within a heading string."""
    t = _clean_text(t)
    t = re.sub(r"\s*\n\s*", " ", t)  # collapse embedded newlines
    return re.sub(r" {2,}", " ", t).strip()


def _form_key(form: str) -> str:
    """Normalize a form string into an uppercase alphanumeric lookup key."""
    return re.sub(r"[^A-Z0-9]+", "", (form or "").upper())


def _table_to_text(table_tag) -> str:
    """Flatten an HTML table into a readable pipe-delimited text block."""
    rows = []
    for tr in table_tag.find_all("tr"):
        cells = [_clean_text(td.get_text(separator=" ")) for td in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


_ITEM_RE = re.compile(
    r"^Item\s+(\d+[A-Za-z]?)[\.\s]",
    re.IGNORECASE,
)

_KNOWN_SECTION_HEADERS_6K = re.compile(
    r"^(EXHIBITS?\s+INDEX|SIGNATURES?|EXHIBIT\s+NO\.)",
    re.IGNORECASE,
)

_GENERIC_HEADING_PREFIX_RE = re.compile(
    r"^(ITEM|PART|ARTICLE|SECTION)\s+[A-Z0-9IVX\.\-]+",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Form-specific parsers
# ---------------------------------------------------------------------------

def _make_20f_pipeline():
    """
    Custom sec-parser pipeline for 20-F documents.
    Reuses their element classifiers but omits the 10-Q-specific TopSectionManager
    so that all Items (1–19) are captured via our own regex bucketing.

    Steps (MIT-licensed from alphanome-ai/sec-parser):
    - IndividualSemanticElementExtractor / TableCheck: isolate <table> tags
    - EmptyElementClassifier:         drop empty elements
    - HighlightedTextClassifier:      detect bold/italic CSS styles
    - TitleClassifier:                promote highlighted-only elements to TitleElement with level
    - TableOfContentsClassifier:      tag ToC tables so we can skip them
    - TableClassifier:                wrap remaining tables as TableElement
    - TextClassifier:                 remaining text → TextElement
    - PageHeaderClassifier:           page headers → skip
    - PageNumberClassifier:           page numbers → skip
    """
    return [
        IndividualSemanticElementExtractor(single_element_checks=[TableCheck()]),
        EmptyElementClassifier(),
        HighlightedTextClassifier(),
        TitleClassifier(),
        TableOfContentsClassifier(),
        TableClassifier(),
        TextClassifier(),
        PageHeaderClassifier(),
        PageNumberClassifier(),
    ]


def _parse_20f(soup: BeautifulSoup, raw_text: str) -> List[Section]:
    """
    20-F parser powered by sec-parser (MIT) pipeline.

    sec-parser gives us:
    - Automatic ToC detection & exclusion (TableOfContentsElement) → solves
      the duplicate-heading-offset problem we had before.
    - TitleElement with hierarchy levels (level 0 = top, via CSS boldness).
    - TableElement properly extracted.
    - PageHeaderElement / PageNumberElement classified and skipped.

    We then bucket non-ToC elements into sections using Item-N regex on any
    TitleElement / TopSectionTitle whose text matches the pattern.
    """
    if not _SEC_PARSER_AVAILABLE:
        # Fallback to the old DOM approach if sec-parser is not installed.
        return _parse_20f_fallback(soup, raw_text)

    import warnings as _w
    _w.filterwarnings("ignore")

    html = str(soup)
    try:
        elements = sp.Edgar10QParser(get_steps=_make_20f_pipeline).parse(html)
    except Exception:
        # If the pipeline errors on an unusual document, fall back.
        return _parse_20f_fallback(soup, raw_text)

    sections: List[Section] = []
    current_heading = "Preamble"
    current_paras: List[Paragraph] = []
    section_idx = 0
    para_idx = 0
    running_pos = 0

    # Types that represent section content, not structural noise
    _SKIP_TYPES = {"EmptyElement", "PageHeaderElement", "PageNumberElement",
                   "TableOfContentsElement", "IrrelevantElement"}
    _TITLE_TYPES = {"TitleElement", "TopSectionTitle"}

    def flush(heading: str, paras: List[Paragraph], s_offset: int) -> None:
        nonlocal section_idx
        if not paras and heading != "Preamble":
            return
        sections.append(Section(
            heading=heading,
            section_index=section_idx,
            char_offset=s_offset,
            paragraphs=paras,
        ))
        section_idx += 1

    section_start_offset = 0

    for el in elements:
        el_type = type(el).__name__

        # Skip structural noise that sec-parser already classified
        if el_type in _SKIP_TYPES:
            continue

        el_text = _clean_heading(el.text) if hasattr(el, "text") else ""
        if not el_text:
            continue

        is_tbl = el_type == "TableElement"
        el_offset = running_pos

        # Check if this is an Item section heading.
        # Some filings surface Item headings as plain text elements, not TitleElement.
        if _ITEM_RE.match(el_text) and len(el_text) < 200 and (
            el_type in _TITLE_TYPES or len(el_text.split()) <= 20
        ):
            flush(current_heading, current_paras, section_start_offset)
            current_paras = []
            para_idx = 0
            section_start_offset = el_offset
            current_heading = el_text
            running_pos += len(el_text) + 1
            continue

        # For tables, render as pipe-delimited text
        if is_tbl:
            # sec-parser's TableElement has the original html_tag we can re-render
            try:
                tbl_soup = BeautifulSoup(str(el.html_tag), "lxml")
                para_text = _table_to_text(tbl_soup.find("table") or tbl_soup)
            except Exception:
                para_text = el_text
        else:
            para_text = el_text

        if not para_text:
            continue

        current_paras.append(Paragraph(
            text=para_text,
            para_index=para_idx,
            char_offset=el_offset,
            is_table=is_tbl,
        ))
        para_idx += 1
        running_pos += len(para_text) + 1

    flush(current_heading, current_paras, section_start_offset)
    return sections


def _parse_20f_fallback(soup: BeautifulSoup, raw_text: str) -> List[Section]:
    """Original BS4 DOM-traversal fallback (used when sec-parser is not installed)."""
    sections: List[Section] = []
    current_heading = "Preamble"
    current_paras: List[Paragraph] = []
    section_idx = 0
    para_idx = 0
    running_pos = 0

    def flush(heading, paras, s_offset):
        nonlocal section_idx
        if not paras and heading != "Preamble":
            return
        sections.append(Section(heading=heading, section_index=section_idx,
                                char_offset=s_offset, paragraphs=paras))
        section_idx += 1

    section_start_offset = 0
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "div", "table", "tr"]):
        if el.name in ("div", "tr") and el.find_parent(["p"]):
            continue
        raw_el_text = _clean_text(el.get_text(separator=" "))
        if not raw_el_text:
            continue
        is_tbl = el.name == "table"
        el_offset = running_pos
        bold = el.find(["b", "strong"])
        heading_candidate = _clean_heading(bold.get_text()) if bold else _clean_heading(raw_el_text)
        if _ITEM_RE.match(heading_candidate) and len(heading_candidate) < 200:
            flush(current_heading, current_paras, section_start_offset)
            current_paras = []
            para_idx = 0
            section_start_offset = el_offset
            current_heading = heading_candidate
            running_pos += len(heading_candidate) + 1
            continue
        current_paras.append(Paragraph(
            text=_table_to_text(el) if is_tbl else raw_el_text,
            para_index=para_idx, char_offset=el_offset, is_table=is_tbl))
        para_idx += 1
        running_pos += len(raw_el_text) + 1
    flush(current_heading, current_paras, section_start_offset)
    return sections


def _parse_6k(soup: BeautifulSoup, raw_text: str) -> List[Section]:
    """
    6-K: Headings are bold (<b>) tags that stand alone (short, not inside
    longer narrative text).  Body text is successive <p> / text nodes.
    """
    sections: List[Section] = []
    current_heading = "Preamble"
    current_paras: List[Paragraph] = []
    section_idx = 0
    para_idx = 0
    char_cursor = 0
    section_start_offset = 0

    def flush(heading: str, paras: List[Paragraph], s_offset: int) -> None:
        nonlocal section_idx
        sections.append(Section(
            heading=heading,
            section_index=section_idx,
            char_offset=s_offset,
            paragraphs=paras,
        ))
        section_idx += 1

    def _is_heading(el) -> Optional[str]:
        """Return heading text if this looks like a section heading, else None."""
        if el.name not in ("b", "strong", "p"):
            return None
        txt = _clean_text(el.get_text(separator=" "))
        if not txt or len(txt) > 180:
            return None
        # Must be bold-only or have a bold child that spans the whole text
        has_bold = el.name in ("b", "strong") or el.find(["b", "strong"])
        if not has_bold:
            return None
        # Must look like a known section marker or an Item
        if _ITEM_RE.match(txt) or _KNOWN_SECTION_HEADERS_6K.match(txt):
            return txt
        # Short stand-alone bold (likely a title line, e.g. the exhibit title)
        if el.name in ("b", "strong") and len(txt) < 120:
            return txt
        return None

    for el in soup.find_all(["b", "strong", "p", "table"]):
        if el.find_parent(["b", "strong", "p", "table"]):
            # avoid double-processing nested tags
            if el.name in ("b", "strong") and el.find_parent(["p"]):
                continue

        is_tbl = el.name == "table"
        raw_el_text = _clean_text(el.get_text(separator=" "))
        if not raw_el_text:
            continue

        heading_txt = _is_heading(el)
        if heading_txt:
            flush(current_heading, current_paras, section_start_offset)
            current_paras = []
            para_idx = 0
            offset = raw_text.find(heading_txt[:40], char_cursor)
            if offset == -1:
                offset = char_cursor
            section_start_offset = offset
            char_cursor = max(char_cursor, offset)
            current_heading = heading_txt
            continue

        offset = raw_text.find(raw_el_text[:40], char_cursor)
        if offset == -1:
            offset = char_cursor
        char_cursor = max(char_cursor, offset)

        current_paras.append(Paragraph(
            text=_table_to_text(el) if is_tbl else raw_el_text,
            para_index=para_idx,
            char_offset=offset,
            is_table=is_tbl,
        ))
        para_idx += 1

    flush(current_heading, current_paras, section_start_offset)
    return sections


# SEC Schedule 13G numbered item labels
_13G_ITEM_LABELS = {
    "1": "Names of Reporting Persons",
    "2": "Check the appropriate Box",
    "3": "SEC Use Only",
    "4": "Citizenship or Place of Organization",
    "5": "Sole Voting Power",
    "6": "Shared Voting Power",
    "7": "Sole Dispositive Power",
    "8": "Shared Dispositive Power",
    "9": "Aggregate Amount Beneficially Owned",
    "10": "Excludes Certain Shares",
    "11": "Percent of Class",
    "12": "Type of Reporting Person",
}


def _parse_13g(soup: BeautifulSoup, raw_text: str) -> List[Section]:
    """
    Schedule 13G/13D (including amendments): structured ownership forms with
    numbered items often represented in table layouts.
    May repeat once per reporting person.  We parse each TABLE block as a section.
    """
    sections: List[Section] = []
    section_idx = 0
    char_cursor = 0

    # Each top-level table is typically one "SCHEDULE 13G" block (one filer)
    for tbl_idx, table in enumerate(soup.find_all("table", recursive=True)):
        # Skip nested tables already processed as part of a parent
        if table.find_parent("table"):
            continue

        raw_tbl = _clean_text(table.get_text(separator=" "))
        if not raw_tbl or len(raw_tbl) < 20:
            continue

        # Determine table heading (first meaningful text)
        first_line = _clean_heading(raw_tbl.split("\n")[0])[:120]
        if first_line and len(first_line) <= 90 and not re.match(r"^\d+\s", first_line):
            heading = first_line
        else:
            heading = f"Schedule Block {tbl_idx + 1}"

        search_key = raw_tbl[:40]
        offset = raw_text.find(search_key, char_cursor)
        if offset == -1:
            offset = char_cursor
        char_cursor = max(char_cursor, offset + max(len(raw_tbl), 1))

        # Extract rows as paragraphs
        paras: List[Paragraph] = []
        para_idx = 0
        for tr in table.find_all("tr"):
            cells = [_clean_text(td.get_text(separator=" ")) for td in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c]
            if not cells:
                continue
            row_text = " | ".join(cells)
            # Replace numeric item numbers with descriptive label when possible
            if len(cells) >= 2 and cells[0].strip() in _13G_ITEM_LABELS:
                item_no = cells[0].strip()
                label = _13G_ITEM_LABELS.get(item_no, "")
                row_text = f"Item {item_no} – {label}: {' | '.join(cells[1:])}"

            row_offset = raw_text.find(cells[0][:30], char_cursor)
            if row_offset == -1:
                row_offset = char_cursor

            paras.append(Paragraph(
                text=row_text,
                para_index=para_idx,
                char_offset=row_offset,
                is_table=True,
            ))
            para_idx += 1

        if paras:
            sections.append(Section(
                heading=heading,
                section_index=section_idx,
                char_offset=offset,
                paragraphs=paras,
            ))
            section_idx += 1

    return sections


def _looks_like_caps_heading(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) < 6:
        return False
    upper = sum(1 for ch in letters if ch.isupper())
    return (upper / max(len(letters), 1)) >= 0.8 and len(text.split()) <= 14 and len(text) <= 140


def _generic_heading_candidate(el, text: str) -> Optional[str]:
    """Heuristic heading detector for forms without dedicated parsers."""
    if len(text) > 220:
        return None

    if el.name in {"h1", "h2", "h3", "h4"}:
        return text
    if _ITEM_RE.match(text) or _KNOWN_SECTION_HEADERS_6K.match(text):
        return text
    if _GENERIC_HEADING_PREFIX_RE.match(text):
        return text
    if text.endswith(":") and len(text.split()) <= 14 and len(text) <= 110:
        return text.rstrip(":").strip()
    if _looks_like_caps_heading(text):
        return text
    return None


def _parse_generic(soup: BeautifulSoup, raw_text: str) -> List[Section]:
    """
    Generic parser for form families that do not share 20-F/6-K structure.
    Produces multiple sections when heading-like blocks are detected.
    """
    sections: List[Section] = []
    current_heading = "Preamble"
    current_paras: List[Paragraph] = []
    section_idx = 0
    para_idx = 0
    char_cursor = 0
    section_start_offset = 0

    def flush(heading: str, paras: List[Paragraph], s_offset: int) -> None:
        nonlocal section_idx
        if not paras and heading != "Preamble":
            return
        sections.append(Section(
            heading=heading,
            section_index=section_idx,
            char_offset=s_offset,
            paragraphs=paras,
        ))
        section_idx += 1

    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "div", "li", "table"]):
        if el.name == "table" and el.find_parent("table"):
            continue
        if el.name in {"p", "div", "li"} and el.find_parent("table"):
            continue

        raw_el_text = _clean_text(el.get_text(separator=" "))
        if not raw_el_text:
            continue

        heading_txt = _generic_heading_candidate(el, _clean_heading(raw_el_text))
        if heading_txt:
            flush(current_heading, current_paras, section_start_offset)
            current_paras = []
            para_idx = 0
            offset = raw_text.find(heading_txt[:40], char_cursor)
            if offset == -1:
                offset = char_cursor
            section_start_offset = offset
            char_cursor = max(char_cursor, offset)
            current_heading = heading_txt
            continue

        para_text = _table_to_text(el) if el.name == "table" else raw_el_text
        if not para_text:
            continue

        offset = raw_text.find(para_text[:40], char_cursor)
        if offset == -1:
            offset = char_cursor
        char_cursor = max(char_cursor, offset)

        current_paras.append(Paragraph(
            text=para_text,
            para_index=para_idx,
            char_offset=offset,
            is_table=(el.name == "table"),
        ))
        para_idx += 1

    flush(current_heading, current_paras, section_start_offset)
    return sections


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

_FORM_CANONICAL_BY_KEY = {
    "10K": "10-K",
    "10Q": "10-Q",
    "20F": "20-F",
    "8K": "8-K",
    "6K": "6-K",
    "SCHEDULE13G": "SCHEDULE 13G",
    "SCHEDULE13GA": "SCHEDULE 13G/A",
    "SCHEDULE13D": "SCHEDULE 13D",
    "SCHEDULE13DA": "SCHEDULE 13D/A",
    "DEF14A": "DEF 14A",
    "F1": "F-1",
    "S1": "S-1",
    "424B": "424B",
    "SCTO": "SC TO",
    "3": "3",
    "4": "4",
    "5": "5",
}

_PARSER_BY_FORM_KEY = {
    "10K": _parse_20f,
    "10Q": _parse_20f,
    "20F": _parse_20f,
    "8K": _parse_6k,
    "6K": _parse_6k,
    "SCHEDULE13G": _parse_13g,
    "SCHEDULE13GA": _parse_13g,
    "SCHEDULE13D": _parse_13g,
    "SCHEDULE13DA": _parse_13g,
    "DEF14A": _parse_generic,
    "F1": _parse_generic,
    "S1": _parse_generic,
    "424B": _parse_generic,
    "SCTO": _parse_generic,
    "3": _parse_generic,
    "4": _parse_generic,
    "5": _parse_generic,
}


def parse_filing(filepath: str | Path) -> ParsedFiling:
    """
    Main entry point. Infers form_type, ticker, and filing_date from filename
    and parses the HTML into a ParsedFiling.

    Expected filename format:  TICKER_FORMTYPE_YYYY-MM-DD.html
    e.g.  SUPX_10K_2025-06-30.html
          SUPX_8K_2026-02-11.html
          SUPX_SCHEDULE13DA_2026-01-09.html
    """
    path = Path(filepath)
    stem = path.stem  # e.g. SUPX_20F_2025-06-30

    parts = stem.split("_", 2)
    ticker      = parts[0] if len(parts) > 0 else "UNKNOWN"
    form_raw    = parts[1] if len(parts) > 1 else "UNKNOWN"
    filing_date = parts[2] if len(parts) > 2 else ""

    form_map_key = _form_key(form_raw)
    parser_key = "424B" if form_map_key.startswith("424B") else form_map_key
    form_type_canonical = _FORM_CANONICAL_BY_KEY.get(parser_key, form_raw)

    doc_id = stem  # unique per file

    with open(path, encoding="utf-8", errors="replace") as fh:
        html = fh.read()

    soup = BeautifulSoup(html, "lxml")

    # Build a clean raw_text from the whole document for offset anchoring
    raw_text = _clean_text(soup.get_text(separator="\n"))

    parser_fn = _PARSER_BY_FORM_KEY.get(parser_key, _parse_generic)
    sections = parser_fn(soup, raw_text)

    if not sections:
        # Last-resort fallback: single section with all text.
        sections = [Section(
            heading="Full Document",
            section_index=0,
            char_offset=0,
            paragraphs=[Paragraph(text=raw_text, para_index=0, char_offset=0)],
        )]

    return ParsedFiling(
        doc_id=doc_id,
        form_type=form_type_canonical,
        ticker=ticker,
        filing_date=filing_date,
        raw_text=raw_text,
        sections=sections,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    import sys

    DATA_DIR = Path(__file__).parent / "data" / "parsed"
    ap = argparse.ArgumentParser(description="Parse one or more EDGAR filing HTML files.")
    ap.add_argument("files", nargs="+", help="HTML filing file paths")
    ap.add_argument("--output-dir", default=str(DATA_DIR),
                    help="Directory to write <doc_id>.json files")
    ap.add_argument("--print", dest="print_summary", action="store_true",
                    help="Print a human-readable summary to stdout")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for fp in args.files:
        print(f"Parsing: {fp}", file=sys.stderr)
        try:
            pf = parse_filing(fp)
        except Exception as exc:
            print(f"  ERROR: {exc}", file=sys.stderr)
            continue

        out_path = os.path.join(args.output_dir, f"{pf.doc_id}.json")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(pf.to_json(indent=2))
        print(f"  → {out_path}  ({len(pf.sections)} sections, {len(pf.raw_text)} chars)", file=sys.stderr)

        if args.print_summary:
            for s in pf.sections:
                print(f"  [{s.section_index:02d}] {s.heading[:80]}  ({len(s.paragraphs)} paras, offset={s.char_offset})")


if __name__ == "__main__":
    main()
