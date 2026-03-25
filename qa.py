"""
qa.py
-----
Question-answering over EDGAR filings with own-anchor citations.

Flow:
  1. retrieve(query, ticker=, form_type=, top_k=)  →  List[RetrievedChunk]
  2. build_context_blocks(chunks)                   →  numbered prompt + Citation list
  3. call_llm(question, context_text)               →  answer str  (references [1], [2], …)
  4. return AnswerWithCitations(answer, citations)

Citation labels in the answer look like:
  [1] → Form 20-F · Item 5 · 2025-06-30  (chunk SUPX_20F_2025-06-30__s09_c02)

Usage (module):
    from qa import answer
    r = answer("What are SUPX's key risk factors?", ticker="SUPX", form_type="10-K")
    print(r.answer)
    for c in r.citations:
        print(c)

Usage (CLI):
    python qa.py "What are SUPX's key risk factors?" --ticker SUPX
    python qa.py "Who owns more than 5% of SUPX?" --ticker SUPX --top-k 6 --show-chunks
    python qa.py "Overview recent filings" --ticker SUPX --llm-provider openai-compatible --llm-model moonshotai/Kimi-K2.5
    python qa.py "Overview recent filings" --ticker SUPX --llm-provider openai --llm-model gpt-5.4-mini
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

from openai import OpenAI, BadRequestError

from retriever import Retriever, RetrievedChunk, DEFAULT_MODEL

log = logging.getLogger("qa")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_REF_RE = re.compile(r"\[(\d+)\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_TOP_K    = 8
DEFAULT_LLM_PROVIDER = "openai-compatible"
DEFAULT_LLM_OPENAI_COMPAT = "moonshotai/Kimi-K2.5"
DEFAULT_LLM_OPENAI = "gpt-5.4-mini"
DEFAULT_LLM_ANTHROPIC = "claude-haiku-4-5-20251001"
DEFAULT_LLM_EXTRACTIVE = "extractive"
DEFAULT_LLM      = DEFAULT_LLM_OPENAI_COMPAT
DEFAULT_OPENAI_COMPAT_BASE_URL = "https://api.deepinfra.com/v1/openai"
MAX_TOKENS_LLM   = 1500
INSUFFICIENT_ANSWER = "The provided filings do not contain sufficient information to answer this question."

SYSTEM_PROMPT = """\
You are a precise financial research assistant that answers questions exclusively from
SEC EDGAR filings provided as numbered context blocks.

Rules:
1. Answer ONLY from the provided context. Do NOT use external knowledge.
2. Cite every factual claim using the reference number in [square brackets], e.g. "Revenue was $5.2M [3]."
3. If multiple blocks support the same claim, cite all relevant ones: [1][4].
4. If the context does not contain enough information to answer, say exactly:
   "The provided filings do not contain sufficient information to answer this question."
5. Be concise and specific. Avoid marketing language and generic filler.
6. Prefer this structure when context is sufficient:
   - "Key Developments" (3-6 bullets, each with concrete numbers/dates when available)
   - "Why It Matters" (2-4 bullets linked to financing, operations, legal, or risk)
   - "Timeline" (date -> event, 3-8 bullets)
7. Do not invent significance ranking criteria. If asked for "most important", state the basis from filings
   (e.g., capital size, reported financial impact, legal/regulatory materiality).
8. Do not use uncited claims. Every bullet should contain at least one citation marker.
9. Every claim-level bullet must end with one or more inline citations like [1] or [1][2].
10. For each risk/event bullet, include one short direct filing phrase in double quotes (5-18 words) plus citation.
"""


# ---------------------------------------------------------------------------
# Citation dataclass
# ---------------------------------------------------------------------------

@dataclass
class Citation:
    ref:           int           # [1], [2], … as used in the answer text
    chunk_id:      str
    doc_id:        str
    ticker:        str
    form_type:     str
    section:       str
    filing_date:   str
    para_index:    int           # chunk_index within the section
    char_offset:   int
    score:         float
    snippet:       str = ""
    search_text:   str = ""

    def label(self) -> str:
        """Human-readable citation label."""
        # Shorten section heading to the Item prefix if long
        sec = self.section
        m = re.match(r"(Item\s+[\w.]+\.?)", sec)
        sec_short = m.group(1) if m else sec[:40]
        return f"[{self.ref}] {self.form_type} · {sec_short} · {self.filing_date}"

    def __str__(self) -> str:
        base = (
            f"{self.label()}  (doc={self.doc_id}, chunk={self.chunk_id}, "
            f"para_index={self.para_index}, char_offset={self.char_offset}, score={self.score:.4f})"
        )
        if self.search_text:
            return f'{base}\n      search: "{self.search_text}"'
        if self.snippet:
            return f"{base}\n      preview: {self.snippet}"
        return base


def _extract_search_text(text: str, max_len: int = 220) -> str:
    """
    Return a sentence-like phrase users can search in the filing document.
    Falls back to a normalized leading substring when sentence boundaries are unclear.
    """
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""

    for sent in _SENT_SPLIT_RE.split(clean):
        s = sent.strip()
        if len(s) >= 35 and re.search(r"[A-Za-z\u4e00-\u9fff]", s):
            return s[:max_len]

    if len(clean) >= 20 and re.search(r"[A-Za-z\u4e00-\u9fff]", clean):
        return clean[:max_len]
    return ""


def _chunk_to_citation(ref: int, chunk: RetrievedChunk) -> Citation:
    snippet = re.sub(r"\s+", " ", (chunk.text or "").strip())[:220]
    search_text = _extract_search_text(chunk.text, max_len=220)
    return Citation(
        ref         = ref,
        chunk_id    = chunk.chunk_id,
        doc_id      = chunk.doc_id,
        ticker      = chunk.ticker,
        form_type   = chunk.form_type,
        section     = chunk.section,
        filing_date = chunk.filing_date,
        para_index  = chunk.chunk_index,
        char_offset = chunk.char_offset,
        score       = chunk.score,
        snippet     = snippet,
        search_text = search_text,
    )


# ---------------------------------------------------------------------------
# Context block builder
# ---------------------------------------------------------------------------

def build_context_blocks(chunks: List[RetrievedChunk]) -> tuple[str, List[Citation]]:
    """
    Turn a list of RetrievedChunk into:
      - A formatted context string for the LLM prompt (numbered blocks).
      - A list of Citation objects (one per block) for post-answer resolution.
    """
    lines: List[str] = []
    citations: List[Citation] = []

    for i, chunk in enumerate(chunks, start=1):
        cit = _chunk_to_citation(i, chunk)
        citations.append(cit)

        header = (
            f"[{i}] {chunk.form_type} | {chunk.section} | "
            f"Filed: {chunk.filing_date} | Ticker: {chunk.ticker}"
        )
        lines.append(header)
        lines.append(chunk.text.strip())
        lines.append("")   # blank line separator

    context = "\n".join(lines).strip()
    return context, citations


def _normalize_answer_citations(answer_text: str, citations: List[Citation]) -> tuple[str, List[Citation]]:
    """
    Ensure answer references and citation objects are 1:1 and sequential.
    - Keep only refs that point to retrieved context blocks.
    - Renumber refs in order of first appearance: [3][1] -> [1][2].
    - Drop invalid ref markers (e.g. [99]).
    """
    if not citations:
        return answer_text, []

    max_ref = len(citations)
    ordered_refs: List[int] = []
    seen: set[int] = set()

    for m in _REF_RE.finditer(answer_text):
        ref = int(m.group(1))
        if 1 <= ref <= max_ref and ref not in seen:
            ordered_refs.append(ref)
            seen.add(ref)

    if not ordered_refs and max_ref > 0:
        # If the model forgot inline refs, keep top citations so we can
        # enforce inline markers deterministically.
        ordered_refs = list(range(1, min(max_ref, 3) + 1))

    # Keep same-label citations only if they carry distinct search phrases.
    deduped_old_refs: List[int] = []
    dedup_seen: set[tuple[str, str, str, str]] = set()
    for old_ref in ordered_refs:
        src = citations[old_ref - 1]
        sec = src.section.strip().lower()[:80]
        search_key = re.sub(r"\s+", " ", (src.search_text or src.snippet or "").strip().lower())[:160]
        key = (src.form_type.strip().upper(), sec, src.filing_date.strip(), search_key)
        if key in dedup_seen:
            continue
        dedup_seen.add(key)
        deduped_old_refs.append(old_ref)

    ref_map = {old_ref: i + 1 for i, old_ref in enumerate(deduped_old_refs)}

    def _rewrite_ref(m: re.Match[str]) -> str:
        old_ref = int(m.group(1))
        new_ref = ref_map.get(old_ref)
        if new_ref is None:
            return ""
        return f"[{new_ref}]"

    normalized_answer = _REF_RE.sub(_rewrite_ref, answer_text)
    normalized_answer = re.sub(r"\s+([,.;:])", r"\1", normalized_answer)

    normalized_citations: List[Citation] = []
    for old_ref in deduped_old_refs:
        src = citations[old_ref - 1]
        normalized_citations.append(Citation(
            ref=ref_map[old_ref],
            chunk_id=src.chunk_id,
            doc_id=src.doc_id,
            ticker=src.ticker,
            form_type=src.form_type,
            section=src.section,
            filing_date=src.filing_date,
            para_index=src.para_index,
            char_offset=src.char_offset,
            score=src.score,
            snippet=src.snippet,
            search_text=src.search_text,
        ))

    return normalized_answer, normalized_citations


_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+")


def _enforce_inline_citations(answer_text: str, citations: List[Citation]) -> str:
    """
    Ensure claim bullets carry inline [N] markers.
    If the model misses them, append rotating refs to bullet lines.
    """
    if not citations:
        return answer_text

    refs = [c.ref for c in citations]
    next_idx = 0
    out_lines: List[str] = []
    for raw_line in answer_text.splitlines():
        line = raw_line.rstrip()
        s = line.strip()
        if not s:
            out_lines.append(line)
            continue
        if s.startswith("Searchable Citation Phrases:") or s.startswith("[") or s.startswith("Sources:"):
            out_lines.append(line)
            continue

        if _BULLET_RE.match(s) and _REF_RE.search(s) is None:
            ref = refs[next_idx % len(refs)]
            next_idx += 1
            line = f"{line} [{ref}]"

        out_lines.append(line)
    return "\n".join(out_lines)


def _append_searchable_citation_block(answer_text: str, citations: List[Citation]) -> str:
    """
    Append a deterministic citation block with copy/paste search phrases.
    This ensures downstream renderers always show searchable strings.
    """
    if not citations:
        return answer_text.strip()

    lines: List[str] = [answer_text.strip(), "", "---", "", "Searchable Citation Phrases:"]
    for c in citations:
        lines.append(f"[{c.ref}] {c.form_type} · {c.section[:60]} · {c.filing_date}")
        if c.search_text:
            lines.append(f'  Search: "{c.search_text}"')
            lines.append(f'  Direct phrase: "{c.search_text[:120]}"')
        elif c.snippet:
            lines.append(f'  Search: "{c.snippet}"')
    return "\n".join(lines).strip()


def _should_use_overview_mode(question: str) -> bool:
    q = (question or "").lower()
    overview_markers = [
        "overview",
        "over view",
        "recent filings",
        "recent filing",
        "filing summary",
        "filings summary",
    ]
    return any(m in q for m in overview_markers)


def _fallback_answer_for_empty_llm(citations: List[Citation], max_items: int = 5) -> str:
    lines = [
        "The LLM returned an empty answer. Here are the top filing passages to verify directly:"
    ]
    for c in citations[:max_items]:
        lines.append(f"- [{c.ref}] {c.form_type} · {c.section[:60]} · {c.filing_date}")
        if c.search_text:
            lines.append(f'  Search: "{c.search_text}"')
    return "\n".join(lines)


def _looks_insufficient_answer(answer_text: str) -> bool:
    return INSUFFICIENT_ANSWER.lower() in (answer_text or "").lower()


def _looks_reasoning_leak(answer_text: str) -> bool:
    t = (answer_text or "").lower()
    if not t:
        return True
    markers = [
        "<think>",
        "</think>",
        "用户要求",
        "here are the sec filing excerpts",
        "question:",
        "rules:",
    ]
    return any(m in t for m in markers)


def _auto_rewrite_from_citations(question: str, citations: List[Citation], max_items: int = 6) -> str:
    """
    Deterministic fallback summary when the model claims insufficient context
    even though we have retrieved, cited evidence.
    """
    lines = [
        f"Based on the retrieved filing excerpts for: {question}",
        "",
        "Key points from the filings:",
    ]
    kept = 0
    for c in citations[:max_items]:
        phrase = (c.search_text or c.snippet or "").strip()
        if not phrase:
            continue
        if len(phrase) < 20 or not re.search(r"[A-Za-z\u4e00-\u9fff]", phrase):
            continue
        lines.append(f'- "{phrase}" [{c.ref}]')
        kept += 1
    if kept == 0:
        return INSUFFICIENT_ANSWER
    return "\n".join(lines)


def _strip_model_source_sections(answer_text: str) -> str:
    """
    Remove model-generated trailing source/citation sections so we can render
    a single deterministic citation block.
    """
    cut_markers = {"sources:", "source:", "citations:", "references:"}
    lines = answer_text.splitlines()
    kept: List[str] = []
    for ln in lines:
        if ln.strip().lower() in cut_markers:
            break
        kept.append(ln)
    return "\n".join(kept).strip()


def _trim_leading_noise(answer_text: str) -> str:
    """
    Remove short leaked fragments that appear before the actual structured answer.
    """
    text = (answer_text or "").strip()
    if not text:
        return text

    markers = [
        "## 回答：",
        "### Key Developments",
        "## Key Developments",
        "Key Developments",
        "### 关键发展",
        "## 关键发展",
    ]
    positions = [text.find(m) for m in markers if text.find(m) > 0]
    if not positions:
        return text
    cut = min(positions)
    # only trim when it's a short leaked prefix
    if 0 < cut <= 200:
        return text[cut:].lstrip()
    return text


# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------

def _build_user_message(question: str, context: str) -> str:
    return f"""Here are the SEC filing excerpts you must use to answer the question:

<context>
{context}
</context>

Question: {question}"""


def _call_extractive(question: str, context: str) -> str:
    """
    Lightweight no-network answerer for local quickstarts and tests.
    Builds short bullets directly from top context blocks and preserves [N] refs.
    """
    blocks = context.split("\n\n")
    picks: list[tuple[int, str]] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        header = lines[0]
        m = re.match(r"^\[(\d+)\]", header)
        if not m:
            continue
        ref = int(m.group(1))
        body = " ".join(lines[1:])
        if not body:
            continue
        picks.append((ref, body))
        if len(picks) >= 4:
            break

    if not picks:
        return INSUFFICIENT_ANSWER

    out = [f"Based on retrieved filing context for: {question}", "", "Key Developments:"]
    for ref, body in picks:
        snippet = re.sub(r"\s+", " ", body).strip()[:220].rstrip()
        out.append(f"- {snippet} [{ref}]")
    return "\n".join(out).strip()


def _call_anthropic(
    question: str,
    context: str,
    *,
    model: str = DEFAULT_LLM_ANTHROPIC,
    max_tokens: int = MAX_TOKENS_LLM,
    api_key: Optional[str] = None,
) -> str:
    """Call Anthropic Messages API and return plain text output."""
    try:
        import anthropic  # lazy import so non-anthropic flows do not require this dependency
    except ImportError as exc:
        raise ImportError(
            "anthropic package is required for --llm-provider anthropic. "
            "Install requirements or switch provider."
        ) from exc

    client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", ""))
    user_message = _build_user_message(question, context)

    message = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )
    return message.content[0].text


def _call_openai_compatible(
    question: str,
    context: str,
    *,
    model: str = DEFAULT_LLM_OPENAI_COMPAT,
    max_tokens: int = MAX_TOKENS_LLM,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> str:
    """Call an OpenAI-compatible Chat Completions endpoint (e.g., DeepInfra)."""
    resolved_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("DEEPINFRA_API_KEY", "")
    if not resolved_key:
        raise ValueError("LLM API key is missing. Set LLM_API_KEY or DEEPINFRA_API_KEY.")

    resolved_base_url = base_url or os.environ.get("OPENAI_COMPAT_BASE_URL") or DEFAULT_OPENAI_COMPAT_BASE_URL
    client = OpenAI(api_key=resolved_key, base_url=resolved_base_url)
    user_message = _build_user_message(question, context)

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=0.1,
    )
    choice0 = resp.choices[0]
    content = getattr(choice0.message, "content", None)

    if isinstance(content, str):
        text = content.strip()
        if text:
            return text
    elif isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                val = part.get("text") or part.get("content") or ""
                if val:
                    parts.append(str(val))
            elif isinstance(part, str):
                parts.append(part)
        text = "\n".join(p.strip() for p in parts if p and p.strip()).strip()
        if text:
            return text

    # Some OpenAI-compatible providers expose plain text on choice.text.
    plain_text = getattr(choice0, "text", None)
    if isinstance(plain_text, str) and plain_text.strip():
        return plain_text.strip()

    # Fallback for providers that implement prompt-completions better than chat-completions.
    comp = client.completions.create(
        model=model,
        prompt=f"{SYSTEM_PROMPT}\n\n{user_message}",
        max_tokens=max_tokens,
        temperature=0.1,
    )
    ctext = getattr(comp.choices[0], "text", "") or ""
    return ctext.strip()


def _call_openai(
    question: str,
    context: str,
    *,
    model: str = DEFAULT_LLM_OPENAI,
    max_tokens: int = MAX_TOKENS_LLM,
    api_key: Optional[str] = None,
) -> str:
    """Call OpenAI chat completions directly using OPENAI_API_KEY."""
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
    if not resolved_key:
        raise ValueError("OPENAI_API_KEY is missing for --llm-provider openai.")

    client = OpenAI(api_key=resolved_key)
    user_message = _build_user_message(question, context)
    try:
        # gpt-5.x models accept max_completion_tokens. With older SDKs,
        # we pass it via extra_body so it still reaches the API.
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            extra_body={"max_completion_tokens": max_tokens},
        )
    except BadRequestError as exc:
        # Fallback for models that still expect max_tokens.
        msg = str(exc)
        if "max_completion_tokens" not in msg:
            raise
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            max_tokens=max_tokens,
            temperature=0.1,
        )
    choice0 = resp.choices[0]
    content = getattr(choice0.message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                val = part.get("text") or part.get("content") or ""
                if val:
                    parts.append(str(val))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(p.strip() for p in parts if p and p.strip()).strip()
    return ""


def call_llm(
    question: str,
    context: str,
    *,
    provider: str = DEFAULT_LLM_PROVIDER,
    model: Optional[str] = None,
    max_tokens: int = MAX_TOKENS_LLM,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> str:
    provider_norm = (provider or "").strip().lower()
    if model:
        resolved_model = model
    elif provider_norm == "anthropic":
        resolved_model = DEFAULT_LLM_ANTHROPIC
    elif provider_norm == "openai":
        resolved_model = DEFAULT_LLM_OPENAI
    elif provider_norm == "extractive":
        resolved_model = DEFAULT_LLM_EXTRACTIVE
    else:
        resolved_model = DEFAULT_LLM_OPENAI_COMPAT

    if provider_norm == "anthropic":
        return _call_anthropic(question, context, model=resolved_model, max_tokens=max_tokens, api_key=api_key)
    if provider_norm == "openai":
        return _call_openai(question, context, model=resolved_model, max_tokens=max_tokens, api_key=api_key)
    if provider_norm == "extractive":
        return _call_extractive(question, context)
    if provider_norm == "openai-compatible":
        return _call_openai_compatible(
            question,
            context,
            model=resolved_model,
            max_tokens=max_tokens,
            api_key=api_key,
            base_url=base_url,
        )
    raise ValueError(
        f"Unsupported llm provider: {provider!r}. Use 'anthropic', 'openai', 'openai-compatible', or 'extractive'."
    )


# ---------------------------------------------------------------------------
# Answer dataclass + main entry point
# ---------------------------------------------------------------------------

@dataclass
class AnswerWithCitations:
    question:  str
    answer:    str
    citations: List[Citation] = field(default_factory=list)

    def used_citations(self) -> List[Citation]:
        """Return only citations actually referenced in the answer ([N] pattern)."""
        refs_used = {int(m) for m in re.findall(r"\[(\d+)\]", self.answer)}
        return [c for c in self.citations if c.ref in refs_used]

    def to_dict(self) -> dict:
        return {
            "question":  self.question,
            "answer":    self.answer,
            "citations": [asdict(c) for c in self.used_citations()],
        }

    def pretty(self) -> str:
        lines = ["", f"❓  {self.question}", "", self.answer, ""]
        used = self.used_citations()
        if used:
            lines.append("─" * 60)
            lines.append("Sources:")
            for c in used:
                lines.append(f"  {c}")
        else:
            lines.append("(No citations referenced in answer)")
        return "\n".join(lines)


def answer(
    question: str,
    *,
    ticker: Optional[str] = None,
    form_type: Optional[str] = None,
    filing_date: Optional[str] = None,
    date_gte: Optional[str] = None,
    top_k: int = DEFAULT_TOP_K,
    overview_all_docs: bool = False,
    per_doc_k: int = 1,
    # Retriever config
    retriever: Optional[Retriever] = None,
    embed_model: str = DEFAULT_MODEL,
    db_path: str = str(Path(__file__).parent / "data" / "chroma_db"),
    collection: str = "edgar_chunks",
    # LLM config
    llm_provider: str = DEFAULT_LLM_PROVIDER,
    llm_model: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_base_url: Optional[str] = None,
    openai_api_key: Optional[str] = None,
) -> AnswerWithCitations:
    """
    Full RAG pipeline: retrieve → build context → call LLM → return answer + citations.

    Args:
        question:           Natural language question.
        ticker:             Filter by ticker (e.g. "SUPX").
        form_type:          Filter by form type (e.g. "10-K", "8-K", "SCHEDULE 13D", "DEF 14A").
        filing_date:        Filter by exact filing date "YYYY-MM-DD".
        date_gte:           Filter for filings on or after "YYYY-MM-DD".
        top_k:              Number of chunks to retrieve.
        overview_all_docs:  If True, retrieve at least one chunk per document for full filing coverage.
        per_doc_k:          Chunks to keep per document when overview_all_docs=True.
        retriever:          Pass a pre-built Retriever to avoid re-loading the model.
        embed_model:        Embedding backend, currently "openai" only.
        db_path:            ChromaDB directory.
        collection:         ChromaDB collection name.
        llm_provider:       LLM backend provider ('anthropic' | 'openai' | 'openai-compatible').
        llm_model:          LLM model ID for the selected provider (auto-resolved if omitted).
        llm_api_key:        Overrides provider API key env var.
        llm_base_url:       Base URL for openai-compatible providers.
        openai_api_key:     Overrides OPENAI_API_KEY env var (for embedding).

    Returns:
        AnswerWithCitations with .answer (str) and .citations (List[Citation]).
    """
    # Build or reuse retriever
    if retriever is None:
        retriever = Retriever(
            db_path=db_path,
            collection_name=collection,
            model=embed_model,
            openai_api_key=openai_api_key,
        )

    # Step 1: retrieve
    use_overview = overview_all_docs or _should_use_overview_mode(question)
    if use_overview:
        log.info("Retrieving overview chunks across all matching documents (per_doc_k=%d)…", per_doc_k)
        chunks = retriever.retrieve_covering_docs(
            question,
            ticker=ticker,
            form_type=form_type,
            filing_date=filing_date,
            date_gte=date_gte,
            per_doc_k=per_doc_k,
        )
    else:
        log.info("Retrieving top-%d chunks…", top_k)
        chunks = retriever.retrieve(
            question,
            ticker=ticker,
            form_type=form_type,
            filing_date=filing_date,
            date_gte=date_gte,
            top_k=top_k,
        )
    log.info("Retrieved %d chunks.", len(chunks))

    if not chunks:
        return AnswerWithCitations(
            question=question,
            answer="The provided filings do not contain sufficient information to answer this question.",
            citations=[],
        )

    # Step 2: build context blocks + citation list
    context, citations = build_context_blocks(chunks)

    # Step 3: call LLM
    provider_norm = (llm_provider or "").strip().lower()
    if llm_model:
        resolved_llm_model = llm_model
    elif provider_norm == "anthropic":
        resolved_llm_model = DEFAULT_LLM_ANTHROPIC
    elif provider_norm == "openai":
        resolved_llm_model = DEFAULT_LLM_OPENAI
    elif provider_norm == "extractive":
        resolved_llm_model = DEFAULT_LLM_EXTRACTIVE
    else:
        resolved_llm_model = DEFAULT_LLM_OPENAI_COMPAT
    log.info("Calling LLM provider=%s model=%s…", provider_norm, resolved_llm_model)
    answer_text = call_llm(
        question,
        context,
        provider=provider_norm,
        model=resolved_llm_model,
        api_key=llm_api_key,
        base_url=llm_base_url,
    )
    if not answer_text.strip():
        log.warning("LLM returned empty content; using deterministic fallback answer.")
        answer_text = _fallback_answer_for_empty_llm(citations)
    answer_text = _strip_model_source_sections(answer_text)
    answer_text = _trim_leading_noise(answer_text)
    answer_text, citations = _normalize_answer_citations(answer_text, citations)
    if citations and _looks_reasoning_leak(answer_text):
        log.warning("Detected reasoning/prompt leakage in model output; rewriting from citations.")
        answer_text = _auto_rewrite_from_citations(question, citations, max_items=8)
    if citations and _looks_insufficient_answer(answer_text):
        log.warning("Model returned insufficiency despite available citations; rewriting from top citations.")
        answer_text = _auto_rewrite_from_citations(question, citations)
    answer_text = _enforce_inline_citations(answer_text, citations)
    answer_text = _append_searchable_citation_block(answer_text, citations)

    return AnswerWithCitations(
        question=question,
        answer=answer_text,
        citations=citations,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Ask a question against EDGAR filings.")
    ap.add_argument("question", help="Natural language question")
    ap.add_argument("--ticker",      default=None, help="Filter by ticker, e.g. SUPX")
    ap.add_argument(
        "--form-type",
        default=None,
        help="Filter by form type, e.g. 10-K | 10-Q | 20-F | 8-K | 6-K | SCHEDULE 13D | DEF 14A",
    )
    ap.add_argument("--filing-date", default=None, help="Exact filing date YYYY-MM-DD")
    ap.add_argument("--date-gte",    default=None, help="Filing date >= YYYY-MM-DD")
    ap.add_argument("--top-k",       type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--overview-all-docs", action="store_true",
                    help="Build overview context from every matching document (1+ chunk per doc)")
    ap.add_argument("--per-doc-k", type=int, default=1,
                    help="Chunks to keep per document when --overview-all-docs is enabled")
    ap.add_argument("--embed-model", default=DEFAULT_MODEL, choices=["openai"], help="Embedding backend (OpenAI only)")
    ap.add_argument("--llm-provider", default=DEFAULT_LLM_PROVIDER, choices=["anthropic", "openai", "openai-compatible", "extractive"])
    ap.add_argument("--llm-model",   default=None, help="LLM model ID (defaults by provider)")
    ap.add_argument("--llm-base-url", default=DEFAULT_OPENAI_COMPAT_BASE_URL,
                    help="Base URL for --llm-provider openai-compatible")
    ap.add_argument("--db-path",     default=str(Path(__file__).parent / "data" / "chroma_db"))
    ap.add_argument("--sparse-db",   default=str(Path(__file__).parent / "data" / "sparse_index.db"))
    ap.add_argument("--collection",  default="edgar_chunks")
    ap.add_argument("--use-sample-index", action="store_true",
                    help="Use bundled tiny sample sparse index (sparse-only quickstart; no OPENAI_API_KEY needed for retrieval)")
    ap.add_argument("--show-chunks", action="store_true", help="Print retrieved chunks before answering")
    ap.add_argument("--json",        action="store_true", help="Output result as JSON")
    args = ap.parse_args()

    llm_provider = args.llm_provider
    llm_key: Optional[str] = None
    if llm_provider == "extractive":
        llm_key = None
    elif llm_provider == "anthropic":
        llm_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not llm_key:
            print("Error: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
            sys.exit(1)
    elif llm_provider == "openai":
        llm_key = os.environ.get("OPENAI_API_KEY", "")
        if not llm_key:
            print("Error: OPENAI_API_KEY is not set for --llm-provider openai.", file=sys.stderr)
            sys.exit(1)
    else:
        llm_key = os.environ.get("LLM_API_KEY") or os.environ.get("DEEPINFRA_API_KEY", "")
        if not llm_key:
            print("Error: LLM_API_KEY or DEEPINFRA_API_KEY is not set for openai-compatible LLM.", file=sys.stderr)
            sys.exit(1)

    sparse_db_path = args.sparse_db
    allow_sparse_only = False
    db_path = args.db_path
    if args.use_sample_index:
        from edgar_research_core.sample_index import ensure_sample_sparse_index

        sparse_db_path = ensure_sample_sparse_index()
        allow_sparse_only = True
        db_path = str(Path(__file__).parent / "data" / "sample_chroma_db")

    r = Retriever(
        db_path=db_path,
        sparse_db_path=sparse_db_path,
        collection_name=args.collection,
        model=args.embed_model,
        allow_sparse_only=allow_sparse_only,
    )

    if args.show_chunks:
        chunks = r.retrieve(
            args.question,
            ticker=args.ticker,
            form_type=args.form_type,
            filing_date=args.filing_date,
            date_gte=args.date_gte,
            top_k=args.top_k,
        )
        print(f"\n{'─'*70}")
        print(f"Retrieved {len(chunks)} chunks:")
        for i, c in enumerate(chunks, 1):
            print(f"  [{i}] score={c.score:.4f}  {c.chunk_id}  {c.section[:50]}")
        print(f"{'─'*70}\n")

    result = answer(
        args.question,
        ticker=args.ticker,
        form_type=args.form_type,
        filing_date=args.filing_date,
        date_gte=args.date_gte,
        top_k=args.top_k,
        overview_all_docs=args.overview_all_docs,
        per_doc_k=args.per_doc_k,
        retriever=r,
        embed_model=args.embed_model,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        llm_api_key=llm_key,
        llm_base_url=args.llm_base_url,
        db_path=db_path,
        collection=args.collection,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(result.pretty())


if __name__ == "__main__":
    main()
