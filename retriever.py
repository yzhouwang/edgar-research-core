"""
retriever.py
------------
Semantic retrieval over the ChromaDB edgar_chunks collection, with SEC-aware
reranking and optional hybrid sparse+dense candidate generation.

Highlights:
- Dense retrieval from ChromaDB (OpenAI embeddings)
- Optional sparse BM25 channel built from local Chroma documents
- RRF fusion for hybrid candidate generation
- Transparent heuristic reranker (default)
- Numeric filing timestamp filtering (`filing_ts`) for `date_gte`
- Candidate refill when post-filtering leaves too few results
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chromadb
from openai import OpenAI

log = logging.getLogger("retriever")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "edgar_chunks"
DEFAULT_DB_PATH = str(Path(__file__).parent / "data" / "chroma_db")
DEFAULT_SPARSE_DB_PATH = str(Path(__file__).parent / "data" / "sparse_index.db")
DEFAULT_TOP_K = 8
DEFAULT_MODEL = "openai"

CANDIDATE_MULTIPLIER = 4
MIN_CANDIDATES = 20
MAX_REFILL_ATTEMPTS = 3
RRF_K = 60


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    ticker: str
    form_type: str
    filing_date: str
    section: str
    section_index: int
    chunk_index: int
    char_offset: int
    is_table: bool
    filing_ts: int
    section_type: str
    is_boilerplate: bool
    topic_tags: str
    text: str
    raw_score: float
    score: float
    features: Dict[str, float] = field(default_factory=dict)
    rerank_source: str = "dense"


def _coerce_int(val, default: int = 0) -> int:
    try:
        return int(val)
    except Exception:
        try:
            return int(float(val))
        except Exception:
            return default


def _coerce_float(val, default: float = 0.0) -> float:
    try:
        return float(val)
    except Exception:
        return default


def _coerce_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "y"}
    return False


def _parse_date_yyyy_mm_dd(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None


def _parse_date_to_ts(s: Optional[str]) -> int:
    d = _parse_date_yyyy_mm_dd(s)
    if d is None:
        return 0
    dt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    return int(dt.timestamp())


def _is_on_or_after_date(value: Optional[str], floor: Optional[str]) -> bool:
    if not floor:
        return True
    d_value = _parse_date_yyyy_mm_dd(value)
    d_floor = _parse_date_yyyy_mm_dd(floor)
    if d_floor is None:
        return True
    if d_value is None:
        return False
    return d_value >= d_floor


def _norm(s: Optional[str]) -> str:
    return (s or "").strip().lower()


def _tokenize_query(query: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9%&.-]{3,}", query.lower())


def _tokenize_text(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9%&.-]{2,}", (text or "").lower())


def _tag_set(topic_tags: str) -> set[str]:
    if not topic_tags:
        return set()
    return {x.strip().lower() for x in topic_tags.split("|") if x.strip()}


def _intent_topic_aliases(intent: str) -> set[str]:
    i = (intent or "").strip().lower()
    if not i:
        return set()
    if i == "cyber":
        return {"cyber", "risk_cyber"}
    return {i}


def _where_to_sql(where: Optional[dict]) -> Tuple[str, List[object]]:
    """
    Translate a subset of Chroma-style where clauses into SQL predicates
    against sparse index table `chunk_store`.
    Supports: $and, $eq, $gte on known metadata fields.
    """
    if where is None:
        return "", []

    allowed_cols = {"ticker", "form_type", "filing_date", "doc_id", "filing_ts"}
    clauses: List[str] = []
    params: List[object] = []

    def walk(node: dict) -> None:
        if not isinstance(node, dict):
            return
        if "$and" in node:
            for sub in node.get("$and", []):
                walk(sub)
            return
        for key, cond in node.items():
            if key not in allowed_cols or not isinstance(cond, dict):
                continue
            if "$eq" in cond:
                clauses.append(f"m.{key} = ?")
                params.append(cond["$eq"])
            elif "$gte" in cond:
                clauses.append(f"m.{key} >= ?")
                params.append(cond["$gte"])

    walk(where)
    if not clauses:
        return "", []
    return " AND ".join(clauses), params


def _extract_query_form_hints(query: str) -> set[str]:
    q = query.lower()
    hints: set[str] = set()
    patterns = [
        ("10-k", "10-K"),
        ("10-q", "10-Q"),
        ("20-f", "20-F"),
        ("8-k", "8-K"),
        ("6-k", "6-K"),
        ("def 14a", "DEF 14A"),
        ("schedule 13d", "SCHEDULE 13D"),
        ("schedule 13g", "SCHEDULE 13G"),
        ("form 4", "4"),
        ("form 3", "3"),
        ("form 5", "5"),
        ("sc to", "SC TO"),
    ]
    for needle, form in patterns:
        if needle in q:
            hints.add(form)
    return hints


def _infer_intents(query: str) -> set[str]:
    q = query.lower()
    intents = set()

    if any(x in q for x in [
        "revenue", "net income", "operating expense", "operating expenses",
        "margin", "margins", "cash flow", "profit", "profits", "loss",
        "financial", "liquidity", "earnings", "income statement", "balance sheet",
        "md&a", "mda", "results of operations",
    ]):
        intents.add("financial")

    if any(x in q for x in [
        "director", "directors", "executive", "executives", "senior management",
        "officer", "officers", "board", "management background", "chairman", "ceo", "cfo",
        "proxy", "def 14a", "compensation", "shareholder proposal",
    ]):
        intents.add("governance")

    if any(x in q for x in [
        "cybersecurity", "cyber security", "information security",
        "security policy", "incident response", "cyber risk",
    ]):
        intents.add("cyber")

    if any(x in q for x in [
        "business", "revenue model", "what does", "company do", "products",
        "customers", "markets", "operations", "main business",
    ]):
        intents.add("business")

    if any(x in q for x in [
        "recent", "latest", "announcement", "announcements", "news", "contract",
        "contracts", "agreement", "agreements", "placement", "private placement",
        "6-k", "8-k", "press release", "recent developments", "tender offer",
    ]):
        intents.add("event")

    ownership_regex = [
        r"\bowner\b", r"\bowners\b", r"\bownership\b", r"\bbeneficial\b",
        r"\bstake\b", r"\bshareholder\b", r"\bshareholders\b", r"\binstitutional\b",
        r"\b13d\b", r"\b13g\b", r"\bform\s+3\b", r"\bform\s+4\b", r"\bform\s+5\b",
        r"\b5\s*%\b", r"\b5\s*percent\b",
    ]
    if any(re.search(p, q) for p in ownership_regex):
        intents.add("ownership")

    if any(x in q for x in [
        "exhibit", "exhibits", "appendix", "annex", "attachment", "attached agreement",
    ]):
        intents.add("exhibit")

    return intents


def _keyword_bonus(query: str, text: str, max_bonus: float = 0.06) -> float:
    q_terms = _tokenize_query(query)
    if not q_terms:
        return 0.0
    hay = text.lower()
    hits = 0
    for t in q_terms:
        if t in hay:
            hits += 1
    return min(max_bonus, 0.01 * hits)


def _keyword_overlap_ratio(query_terms: list[str], text: str) -> float:
    if not query_terms:
        return 0.0
    hay = (text or "").lower()
    hits = sum(1 for t in query_terms if t in hay)
    return hits / max(1, len(set(query_terms)))


def _is_boilerplate_chunk(section: str, text: str, section_type: str = "", is_boilerplate_meta: bool = False) -> bool:
    if is_boilerplate_meta:
        return True
    s = _norm(section)
    t = _norm(text)
    st = _norm(section_type)
    if st in {"preamble", "signatures", "toc", "exhibit_index"}:
        return True
    if s in {"preamble", "signatures"}:
        return True
    if "exhibit index" in s or "exhibits index" in s:
        return True
    if s.startswith("item ") and "exhibit" in s:
        return True
    if "table of contents" in s:
        return True
    if "securities and exchange commission" in s:
        return True
    if "securities and exchange commission" in t and "report of foreign private issuer" in t:
        return True
    if "forward-looking statement" in s or "forward looking statement" in s:
        return True
    if "special note regarding" in s and ("forward-looking" in s or "forward looking" in s):
        return True
    if "special note regarding" in t and ("forward-looking" in t or "forward looking" in t):
        return True
    if "safe harbor" in t and ("forward-looking" in t or "forward looking" in t):
        return True
    return False


class SparseIndex:
    """
    Disk-backed sparse retriever over SQLite FTS5 index built at ingestion time.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None

    def _connect(self) -> Optional[sqlite3.Connection]:
        if self._conn is not None:
            return self._conn
        if not self.db_path or not os.path.exists(self.db_path):
            return None
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            self._conn = conn
            return conn
        except Exception:
            return None

    def _build_match_query(self, query: str) -> str:
        terms = [t.replace('"', "").replace("'", "") for t in _tokenize_query(query)]
        terms = [t for t in terms if t]
        if not terms:
            return ""
        return " OR ".join(f'"{t}"' for t in terms[:24])

    def search(self, query: str, where: Optional[dict], top_n: int) -> Tuple[Dict[str, float], Dict[str, dict]]:
        conn = self._connect()
        if conn is None:
            return {}, {}

        match_q = self._build_match_query(query)
        if not match_q:
            return {}, {}

        where_sql, where_params = _where_to_sql(where)
        sql = """
            SELECT
                m.chunk_id, m.doc_id, m.ticker, m.form_type, m.filing_date, m.filing_ts,
                m.section, m.section_index, m.chunk_index, m.char_offset, m.is_table,
                m.section_type, m.is_boilerplate, m.topic_tags, m.text,
                -bm25(chunk_fts) AS score
            FROM chunk_fts f
            JOIN chunk_store m ON m.chunk_id = f.chunk_id
            WHERE f.text MATCH ?
        """
        params: List[object] = [match_q]
        if where_sql:
            sql += f" AND {where_sql}"
            params.extend(where_params)
        sql += " ORDER BY score DESC LIMIT ?"
        params.append(max(1, int(top_n)))

        rows_out: Dict[str, dict] = {}
        score_out: Dict[str, float] = {}
        try:
            cur = conn.execute(sql, params)
            fetched = cur.fetchall()
        except sqlite3.OperationalError:
            # Fallback for rare tokenizer parser failures.
            fallback_q = " ".join(_tokenize_query(query)[:24])
            if not fallback_q:
                return {}, {}
            params[0] = fallback_q
            try:
                cur = conn.execute(sql, params)
                fetched = cur.fetchall()
            except Exception:
                return {}, {}
        except Exception:
            return {}, {}

        for row in fetched:
            cid = str(row["chunk_id"])
            score = float(row["score"]) if row["score"] is not None else 0.0
            score_out[cid] = score
            rows_out[cid] = dict(row)

        return score_out, rows_out


class Retriever:
    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        sparse_db_path: str = DEFAULT_SPARSE_DB_PATH,
        collection_name: str = COLLECTION_NAME,
        model: str = DEFAULT_MODEL,
        openai_api_key: Optional[str] = None,
        rerank: bool = True,
        reranker: str = "simple",
        hybrid: bool = True,
        candidate_multiplier: int = CANDIDATE_MULTIPLIER,
        min_candidates: int = MIN_CANDIDATES,
        min_postfilter_k: int = DEFAULT_TOP_K,
        rrf_k: int = RRF_K,
        debug_trace: bool = False,
        allow_sparse_only: bool = False,
    ) -> None:
        self.model = model
        self.sparse_db_path = sparse_db_path
        self.rerank = rerank
        self.reranker = reranker
        self.hybrid = hybrid
        self.candidate_multiplier = max(1, candidate_multiplier)
        self.min_candidates = max(1, min_candidates)
        self.min_postfilter_k = max(1, min_postfilter_k)
        self.rrf_k = max(1, rrf_k)
        self.debug_trace = debug_trace

        if model != "openai":
            raise ValueError(f"Unsupported model: {model!r}. Only 'openai' is supported.")
        if reranker not in {"simple", "heuristic"}:
            raise ValueError("reranker must be one of: simple, heuristic")

        api_key = openai_api_key or os.environ.get("OPENAI_API_KEY", "")
        if api_key:
            self._oai = OpenAI(api_key=api_key)
            self._dense_enabled = True
        elif allow_sparse_only:
            self._oai = None
            self._dense_enabled = False
            log.warning("OPENAI_API_KEY is not set; running retriever in sparse-only mode.")
        else:
            raise ValueError("OPENAI_API_KEY is not set.")

        # Keep core runtime quiet and offline-friendly in constrained environments.
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
        db = chromadb.PersistentClient(path=db_path)
        self._col = db.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
        self._sparse: Optional[SparseIndex] = None

        try:
            self._collection_count = self._col.count()
            if self._collection_count == 0:
                log.warning("Chroma collection %r is empty.", collection_name)
        except Exception:
            self._collection_count = 0

    def _embed_query(self, text: str) -> List[float]:
        if not self._dense_enabled or self._oai is None:
            raise ValueError("Dense embeddings are disabled (OPENAI_API_KEY missing).")
        resp = self._oai.embeddings.create(input=[text], model=EMBEDDING_MODEL)
        return resp.data[0].embedding

    def _get_sparse_index(self) -> SparseIndex:
        if self._sparse is None:
            self._sparse = SparseIndex(self.sparse_db_path)
        return self._sparse

    def _build_where(
        self,
        *,
        ticker: Optional[str],
        form_type: Optional[str],
        filing_date: Optional[str],
        date_gte: Optional[str],
        use_numeric_date: bool = True,
    ) -> Optional[dict]:
        conditions: list[dict] = []
        if ticker:
            conditions.append({"ticker": {"$eq": ticker}})
        if form_type:
            conditions.append({"form_type": {"$eq": form_type}})
        if filing_date:
            conditions.append({"filing_date": {"$eq": filing_date}})

        if date_gte and use_numeric_date:
            floor_ts = _parse_date_to_ts(date_gte)
            if floor_ts > 0:
                conditions.append({"filing_ts": {"$gte": floor_ts}})

        if len(conditions) == 1:
            return conditions[0]
        if len(conditions) > 1:
            return {"$and": conditions}
        return None

    def _parse_query_results(self, results: dict) -> List[RetrievedChunk]:
        chunks: List[RetrievedChunk] = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
            meta = meta or {}
            raw_score = 1.0 - float(dist)
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    doc_id=str(meta.get("doc_id", "")),
                    ticker=str(meta.get("ticker", "")),
                    form_type=str(meta.get("form_type", "")),
                    filing_date=str(meta.get("filing_date", "")),
                    section=str(meta.get("section", "")),
                    section_index=_coerce_int(meta.get("section_index", 0)),
                    chunk_index=_coerce_int(meta.get("chunk_index", 0)),
                    char_offset=_coerce_int(meta.get("char_offset", 0)),
                    is_table=_coerce_bool(meta.get("is_table", 0)),
                    filing_ts=_coerce_int(meta.get("filing_ts", 0)),
                    section_type=str(meta.get("section_type", "")),
                    is_boilerplate=_coerce_bool(meta.get("is_boilerplate", 0)),
                    topic_tags=str(meta.get("topic_tags", "")),
                    text=doc or "",
                    raw_score=round(raw_score, 4),
                    score=round(raw_score, 4),
                )
            )
        return chunks

    def _chunk_from_sparse_row(self, row: dict) -> RetrievedChunk:
        meta = row or {}
        cid = str(meta.get("chunk_id", ""))
        doc = str(meta.get("text", "") or "")
        return RetrievedChunk(
            chunk_id=str(cid),
            doc_id=str(meta.get("doc_id", "")),
            ticker=str(meta.get("ticker", "")),
            form_type=str(meta.get("form_type", "")),
            filing_date=str(meta.get("filing_date", "")),
            section=str(meta.get("section", "")),
            section_index=_coerce_int(meta.get("section_index", 0)),
            chunk_index=_coerce_int(meta.get("chunk_index", 0)),
            char_offset=_coerce_int(meta.get("char_offset", 0)),
            is_table=_coerce_bool(meta.get("is_table", 0)),
            filing_ts=_coerce_int(meta.get("filing_ts", 0)),
            section_type=str(meta.get("section_type", "")),
            is_boilerplate=_coerce_bool(meta.get("is_boilerplate", 0)),
            topic_tags=str(meta.get("topic_tags", "")),
            text=doc or "",
            raw_score=0.0,
            score=0.0,
        )

    def _query_dense(self, query_vec: List[float], where: Optional[dict], n_results: int) -> List[RetrievedChunk]:
        kwargs: dict = {
            "query_embeddings": [query_vec],
            "n_results": max(1, n_results),
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            kwargs["where"] = where
        results = self._col.query(**kwargs)
        return self._parse_query_results(results)

    def _rrf_fuse(
        self,
        dense_chunks: List[RetrievedChunk],
        sparse_scores: Dict[str, float],
        sparse_rows: Dict[str, dict],
        n_results: int,
    ) -> Tuple[List[RetrievedChunk], Dict[str, float]]:
        if not sparse_scores:
            return dense_chunks, {}

        dense_rank = {c.chunk_id: i + 1 for i, c in enumerate(dense_chunks)}
        sparse_rank = {cid: i + 1 for i, (cid, _s) in enumerate(sorted(sparse_scores.items(), key=lambda x: x[1], reverse=True))}

        by_id: Dict[str, RetrievedChunk] = {c.chunk_id: c for c in dense_chunks}
        for cid, row in sparse_rows.items():
            if cid not in by_id:
                by_id[cid] = self._chunk_from_sparse_row(row)

        fused: List[Tuple[float, RetrievedChunk]] = []
        for cid, chunk in by_id.items():
            d_rank = dense_rank.get(cid)
            s_rank = sparse_rank.get(cid)
            score = 0.0
            if d_rank is not None:
                score += 1.0 / (self.rrf_k + d_rank)
            if s_rank is not None:
                score += 1.0 / (self.rrf_k + s_rank)
            chunk.score = score
            fused.append((score, chunk))

        fused.sort(key=lambda x: (x[0], x[1].raw_score), reverse=True)
        fused_chunks = [c for _, c in fused[: max(1, n_results)]]

        max_sparse = max(sparse_scores.values()) if sparse_scores else 0.0
        sparse_norm = {}
        if max_sparse > 0:
            for cid, s in sparse_scores.items():
                sparse_norm[cid] = s / max_sparse

        return fused_chunks, sparse_norm
    def _rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        sparse_norm: Optional[Dict[str, float]] = None,
        explicit_form_filter: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        sparse_norm = sparse_norm or {}
        query_terms = _tokenize_query(query)
        _ = explicit_form_filter  # keep API stable

        reranked: list[tuple[float, RetrievedChunk]] = []
        for c in chunks:
            sparse_score = max(0.0, min(1.0, sparse_norm.get(c.chunk_id, 0.0)))
            keyword_overlap = max(0.0, min(1.0, _keyword_overlap_ratio(query_terms, c.text)))
            is_boiler = 1.0 if _is_boilerplate_chunk(c.section, c.text, c.section_type, c.is_boilerplate) else 0.0

            # Transparent linear heuristic:
            # dense(0.55) + sparse(0.30) + keyword(0.20) - boilerplate(0.35)
            final_score = (
                (0.55 * max(0.0, min(1.0, c.raw_score)))
                + (0.30 * sparse_score)
                + (0.20 * keyword_overlap)
                - (0.35 * is_boiler)
            )
            c.features = {
                "raw_score": max(0.0, min(1.0, c.raw_score)),
                "sparse_score": sparse_score,
                "keyword_overlap": keyword_overlap,
                "is_boilerplate": is_boiler,
            }
            c.rerank_source = "simple"

            c.score = round(final_score, 6)
            reranked.append((final_score, c))

        reranked.sort(key=lambda x: (x[0], x[1].raw_score), reverse=True)
        out = [c for _, c in reranked]

        if self.debug_trace and out:
            top_show = min(5, len(out))
            for i in range(top_show):
                c = out[i]
                log.info(
                    "trace rank=%s chunk=%s score=%.4f raw=%.4f source=%s features=%s",
                    i + 1,
                    c.chunk_id,
                    c.score,
                    c.raw_score,
                    c.rerank_source,
                    {k: round(v, 4) for k, v in c.features.items()},
                )

        return out

    def _run_candidate_round(
        self,
        query: str,
        query_vec: Optional[List[float]],
        where: Optional[dict],
        n_results: int,
    ) -> Tuple[List[RetrievedChunk], Dict[str, float]]:
        dense_chunks: List[RetrievedChunk] = []
        if self._dense_enabled:
            if query_vec is None:
                raise ValueError("query_vec is required when dense retrieval is enabled")
            dense_chunks = self._query_dense(query_vec, where, n_results)
            if not self.hybrid:
                return dense_chunks, {}

        sparse_scores, sparse_rows = self._get_sparse_index().search(query, where=where, top_n=n_results)
        if self._dense_enabled:
            fused, sparse_norm = self._rrf_fuse(dense_chunks, sparse_scores, sparse_rows, n_results)
            return fused, sparse_norm

        # Sparse-only path (for bundled sample index / local smoke checks)
        ordered = sorted(sparse_scores.items(), key=lambda x: x[1], reverse=True)
        chunks: List[RetrievedChunk] = []
        max_sparse = max(sparse_scores.values()) if sparse_scores else 0.0
        sparse_norm: Dict[str, float] = {}
        for cid, score in ordered[: max(1, n_results)]:
            row = sparse_rows.get(cid, {})
            c = self._chunk_from_sparse_row(row)
            c.raw_score = (score / max_sparse) if max_sparse > 0 else 0.0
            c.score = c.raw_score
            chunks.append(c)
            sparse_norm[cid] = c.raw_score
        return chunks, sparse_norm

    def _finalize_date_filter(
        self,
        chunks: List[RetrievedChunk],
        date_gte: Optional[str],
    ) -> List[RetrievedChunk]:
        if not date_gte:
            return chunks
        return [c for c in chunks if _is_on_or_after_date(c.filing_date, date_gte)]

    def _retrieve_with_refill(
        self,
        query: str,
        query_vec: Optional[List[float]],
        where: Optional[dict],
        date_gte: Optional[str],
        form_type: Optional[str],
        top_k: int,
    ) -> Tuple[List[RetrievedChunk], Dict[str, float]]:
        candidate_k = max(top_k * self.candidate_multiplier, self.min_candidates)
        target_k = max(top_k, self.min_postfilter_k)

        final_chunks: List[RetrievedChunk] = []
        final_sparse_norm: Dict[str, float] = {}

        for _ in range(MAX_REFILL_ATTEMPTS):
            round_chunks, sparse_norm = self._run_candidate_round(query, query_vec, where, candidate_k)
            round_chunks = self._finalize_date_filter(round_chunks, date_gte)

            if self.rerank:
                round_chunks = self._rerank(
                    query,
                    round_chunks,
                    sparse_norm,
                    explicit_form_filter=form_type,
                )
            else:
                round_chunks.sort(key=lambda c: c.raw_score, reverse=True)

            final_chunks = round_chunks
            final_sparse_norm = sparse_norm

            if len(final_chunks) >= target_k:
                break

            if self._collection_count > 0 and candidate_k >= self._collection_count:
                break
            candidate_k = candidate_k * 2

        return final_chunks, final_sparse_norm

    def retrieve(
        self,
        query: str,
        *,
        ticker: Optional[str] = None,
        form_type: Optional[str] = None,
        filing_date: Optional[str] = None,
        date_gte: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> List[RetrievedChunk]:
        query_vec = self._embed_query(query) if self._dense_enabled else None

        where_numeric = self._build_where(
            ticker=ticker,
            form_type=form_type,
            filing_date=filing_date,
            date_gte=date_gte,
            use_numeric_date=True,
        )

        chunks, _ = self._retrieve_with_refill(
            query=query,
            query_vec=query_vec,
            where=where_numeric,
            date_gte=date_gte,
            form_type=form_type,
            top_k=top_k,
        )

        # Backward-compat fallback for indexes that do not have filing_ts metadata.
        if date_gte and not chunks:
            where_fallback = self._build_where(
                ticker=ticker,
                form_type=form_type,
                filing_date=filing_date,
                date_gte=None,
                use_numeric_date=False,
            )
            chunks, _ = self._retrieve_with_refill(
                query=query,
                query_vec=query_vec,
                where=where_fallback,
                date_gte=date_gte,
                form_type=form_type,
                top_k=top_k,
            )

        return chunks[:top_k]

    def _list_doc_entries(self, where: Optional[dict], date_gte: Optional[str] = None) -> List[tuple[str, str]]:
        kwargs: dict = {"include": ["metadatas"]}
        if where is not None:
            kwargs["where"] = where
        res = self._col.get(**kwargs)
        metadatas = res.get("metadatas", []) or []

        by_doc: dict[str, str] = {}
        for meta in metadatas:
            meta = meta or {}
            doc_id = str(meta.get("doc_id", "")).strip()
            if not doc_id:
                continue
            filing_date = str(meta.get("filing_date", "")).strip()
            prev = by_doc.get(doc_id)
            if prev is None or filing_date > prev:
                by_doc[doc_id] = filing_date

        entries = list(by_doc.items())
        if date_gte:
            entries = [e for e in entries if _is_on_or_after_date(e[1], date_gte)]
        entries.sort(key=lambda x: x[1], reverse=True)
        return entries

    def list_filing_years(
        self,
        *,
        ticker: str,
        form_type: str,
    ) -> List[int]:
        t = (ticker or "").strip().upper()
        f = (form_type or "").strip().upper()
        if not t or not f:
            return []

        where = {
            "$and": [
                {"ticker": {"$eq": t}},
                {"form_type": {"$eq": f}},
            ]
        }
        res = self._col.get(where=where, include=["metadatas"])
        metadatas_raw = res.get("metadatas", [])
        metadatas = [] if metadatas_raw is None else list(metadatas_raw)

        years: set[int] = set()
        for meta in metadatas:
            m = meta or {}
            ts = _coerce_int(m.get("filing_ts", 0))
            if ts > 0:
                try:
                    y = datetime.fromtimestamp(ts, tz=timezone.utc).year
                    years.add(int(y))
                    continue
                except Exception:
                    pass
            d = _parse_date_yyyy_mm_dd(str(m.get("filing_date", "")))
            if d is not None:
                years.add(int(d.year))

        return sorted(years, reverse=True)

    def retrieve_section_chunks(
        self,
        *,
        ticker: str,
        form_type: str,
        year: int,
        section_type: str = "risk_factors",
    ) -> tuple[list[RetrievedChunk], list[list[float]]]:
        """
        Fetch all chunks for (ticker, form_type, year, section_type) and return
        a stable aligned pair of (chunks, embeddings).
        """
        t = (ticker or "").strip().upper()
        f = (form_type or "").strip().upper()
        st_target = _norm(section_type)

        if not t:
            raise ValueError("ticker is required")
        if not f:
            raise ValueError("form_type is required")
        if not st_target:
            raise ValueError("section_type is required")
        if year < 1900 or year > 2100:
            raise ValueError("year must be between 1900 and 2100")

        ts_start = int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())
        ts_end = int(datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp())
        where = {
            "$and": [
                {"ticker": {"$eq": t}},
                {"form_type": {"$eq": f}},
                {"filing_ts": {"$gte": ts_start}},
                {"filing_ts": {"$lt": ts_end}},
            ]
        }

        res = self._col.get(where=where, include=["documents", "metadatas", "embeddings"])
        ids_raw = res.get("ids", [])
        docs_raw = res.get("documents", [])
        metas_raw = res.get("metadatas", [])
        embs_raw = res.get("embeddings", [])
        ids = [] if ids_raw is None else list(ids_raw)
        docs = [] if docs_raw is None else list(docs_raw)
        metas = [] if metas_raw is None else list(metas_raw)
        embs = [] if embs_raw is None else list(embs_raw)

        if not (len(ids) == len(docs) == len(metas) == len(embs)):
            raise ValueError("Chroma get payload mismatch for ids/documents/metadatas/embeddings")

        paired: list[tuple[RetrievedChunk, list[float]]] = []
        for cid, doc, meta, emb in zip(ids, docs, metas, embs):
            m = meta or {}
            st = _norm(str(m.get("section_type", "")))
            if st != st_target:
                continue

            section = str(m.get("section", ""))
            text = doc or ""
            is_boiler_meta = _coerce_bool(m.get("is_boilerplate", 0))
            if _is_boilerplate_chunk(section, text, st, is_boiler_meta):
                continue

            if emb is None:
                continue
            try:
                vec = [float(x) for x in emb]
            except Exception:
                continue
            if not vec:
                continue

            chunk = RetrievedChunk(
                chunk_id=str(cid),
                doc_id=str(m.get("doc_id", "")),
                ticker=str(m.get("ticker", "")),
                form_type=str(m.get("form_type", "")),
                filing_date=str(m.get("filing_date", "")),
                section=section,
                section_index=_coerce_int(m.get("section_index", 0)),
                chunk_index=_coerce_int(m.get("chunk_index", 0)),
                char_offset=_coerce_int(m.get("char_offset", 0)),
                is_table=_coerce_bool(m.get("is_table", 0)),
                filing_ts=_coerce_int(m.get("filing_ts", 0)),
                section_type=st,
                is_boilerplate=False,
                topic_tags=str(m.get("topic_tags", "")),
                text=text,
                raw_score=0.0,
                score=0.0,
            )
            paired.append((chunk, vec))

        if not paired:
            return [], []

        paired.sort(
            key=lambda x: (
                x[0].filing_ts,
                x[0].doc_id,
                x[0].section_index,
                x[0].chunk_index,
                x[0].char_offset,
                x[0].chunk_id,
            )
        )
        chunks = [c for c, _ in paired]
        vectors = [v for _, v in paired]
        return chunks, vectors

    def retrieve_covering_docs(
        self,
        query: str,
        *,
        ticker: Optional[str] = None,
        form_type: Optional[str] = None,
        filing_date: Optional[str] = None,
        date_gte: Optional[str] = None,
        per_doc_k: int = 1,
    ) -> List[RetrievedChunk]:
        per_doc_k = max(1, per_doc_k)
        query_vec = self._embed_query(query) if self._dense_enabled else None

        base_where = self._build_where(
            ticker=ticker,
            form_type=form_type,
            filing_date=filing_date,
            date_gte=date_gte,
            use_numeric_date=True,
        )
        doc_entries = self._list_doc_entries(base_where, date_gte=date_gte)

        if not doc_entries and date_gte:
            base_where = self._build_where(
                ticker=ticker,
                form_type=form_type,
                filing_date=filing_date,
                date_gte=None,
                use_numeric_date=False,
            )
            doc_entries = self._list_doc_entries(base_where, date_gte=date_gte)

        if not doc_entries:
            return []

        covered: List[RetrievedChunk] = []
        for doc_id, _ in doc_entries:
            doc_where = {"doc_id": {"$eq": doc_id}}
            where = doc_where if base_where is None else {"$and": [base_where, doc_where]}

            candidate_n = max(per_doc_k * 6, 12)
            doc_chunks, sparse_norm = self._run_candidate_round(query, query_vec, where, candidate_n)
            doc_chunks = self._finalize_date_filter(doc_chunks, date_gte)

            if self.rerank:
                doc_chunks = self._rerank(
                    query,
                    doc_chunks,
                    sparse_norm,
                    explicit_form_filter=form_type,
                )
            else:
                doc_chunks.sort(key=lambda c: c.raw_score, reverse=True)

            preferred = [
                c
                for c in doc_chunks
                if not _is_boilerplate_chunk(c.section, c.text, c.section_type, c.is_boilerplate)
            ]
            chosen = preferred if preferred else doc_chunks
            covered.extend(chosen[:per_doc_k])

        covered.sort(key=lambda c: (c.filing_date, c.score), reverse=True)
        return covered


_default_retriever: Optional[Retriever] = None


def get_retriever(**kwargs) -> Retriever:
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = Retriever(**kwargs)
    return _default_retriever


def retrieve(
    query: str,
    *,
    ticker: Optional[str] = None,
    form_type: Optional[str] = None,
    filing_date: Optional[str] = None,
    date_gte: Optional[str] = None,
    top_k: int = DEFAULT_TOP_K,
    **kwargs,
) -> List[RetrievedChunk]:
    return get_retriever(**kwargs).retrieve(
        query,
        ticker=ticker,
        form_type=form_type,
        filing_date=filing_date,
        date_gte=date_gte,
        top_k=top_k,
    )


def _dcg(binary_rels: List[int], k: int) -> float:
    total = 0.0
    for i, rel in enumerate(binary_rels[:k], start=1):
        total += rel / math.log2(i + 1)
    return total


def _ndcg(binary_rels: List[int], k: int) -> float:
    dcg = _dcg(binary_rels, k)
    ideal = sorted(binary_rels, reverse=True)
    idcg = _dcg(ideal, k)
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def run_benchmark(r: Retriever, benchmark_file: str, top_k: int = DEFAULT_TOP_K) -> dict:
    """
    Benchmark file format:
    [
      {
        "query": "...",
        "relevant_chunk_ids": ["id1", "id2"],
        "ticker": "SUPX",
        "form_type": "10-K",
        "date_gte": "2025-01-01"
      }
    ]
    """
    with open(benchmark_file, encoding="utf-8") as fh:
        rows = json.load(fh)

    mrr_sum = 0.0
    ndcg_sum = 0.0
    n = 0

    for row in rows:
        query = row["query"]
        relevant = set(row.get("relevant_chunk_ids", []))
        if not relevant:
            continue
        results = r.retrieve(
            query,
            ticker=row.get("ticker"),
            form_type=row.get("form_type"),
            filing_date=row.get("filing_date"),
            date_gte=row.get("date_gte"),
            top_k=top_k,
        )

        ranked_ids = [x.chunk_id for x in results]
        rr = 0.0
        binary = []
        for i, cid in enumerate(ranked_ids, start=1):
            hit = 1 if cid in relevant else 0
            binary.append(hit)
            if rr == 0.0 and hit == 1:
                rr = 1.0 / i

        mrr_sum += rr
        ndcg_sum += _ndcg(binary, top_k)
        n += 1

    return {
        "queries": n,
        "mrr": round(mrr_sum / max(1, n), 6),
        "ndcg_at_k": round(ndcg_sum / max(1, n), 6),
        "k": top_k,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Spot-check retrieval from the EDGAR chunk index.")
    ap.add_argument("query", nargs="?", help="Natural language question")
    ap.add_argument("--ticker", default=None, help="Filter by ticker, e.g. SUPX")
    ap.add_argument(
        "--form-type",
        default=None,
        help="Filter by form type, e.g. 10-K | 10-Q | 20-F | 8-K | 6-K | SCHEDULE 13D | DEF 14A",
    )
    ap.add_argument("--filing-date", default=None, help="Filter by exact filing date YYYY-MM-DD")
    ap.add_argument("--date-gte", default=None, help="Filter filing_date >= YYYY-MM-DD")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--db-path", default=DEFAULT_DB_PATH)
    ap.add_argument("--sparse-db", default=DEFAULT_SPARSE_DB_PATH, help="SQLite FTS5 sparse index path")
    ap.add_argument("--collection", default=COLLECTION_NAME)
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=["openai"], help="Embedding backend (OpenAI only)")
    ap.add_argument("--full-text", action="store_true", help="Print full chunk text")
    ap.add_argument("--no-rerank", action="store_true", help="Disable local reranking")
    ap.add_argument("--reranker", default="simple", choices=["simple", "heuristic"], help="Reranking strategy")
    ap.add_argument("--hybrid", default="on", choices=["on", "off"], help="Enable hybrid sparse+dense candidate generation")
    ap.add_argument("--min-postfilter-k", type=int, default=DEFAULT_TOP_K, help="Minimum results to target after filtering")
    ap.add_argument("--show-raw", action="store_true", help="Show raw embedding similarity score")
    ap.add_argument("--debug-trace", action="store_true", help="Show per-result feature trace for reranking")
    ap.add_argument("--candidate-multiplier", type=int, default=CANDIDATE_MULTIPLIER)
    ap.add_argument("--min-candidates", type=int, default=MIN_CANDIDATES)
    ap.add_argument("--benchmark-file", default=None, help="Run offline ranking benchmark from JSON labels")
    args = ap.parse_args()

    r = Retriever(
        db_path=args.db_path,
        sparse_db_path=args.sparse_db,
        collection_name=args.collection,
        model=args.model,
        rerank=not args.no_rerank,
        reranker=args.reranker,
        hybrid=(args.hybrid == "on"),
        candidate_multiplier=args.candidate_multiplier,
        min_candidates=args.min_candidates,
        min_postfilter_k=args.min_postfilter_k,
        debug_trace=args.debug_trace,
        allow_sparse_only=True,
    )

    if args.benchmark_file:
        payload = run_benchmark(r, args.benchmark_file, top_k=args.top_k)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    if not args.query:
        raise SystemExit("query is required unless --benchmark-file is provided")

    results = r.retrieve(
        args.query,
        ticker=args.ticker,
        form_type=args.form_type,
        filing_date=args.filing_date,
        date_gte=args.date_gte,
        top_k=args.top_k,
    )

    print(f"\nQuery : {args.query}")
    print(
        f"Filters: ticker={args.ticker} form_type={args.form_type} "
        f"top_k={args.top_k} rerank={not args.no_rerank} "
        f"reranker={args.reranker} hybrid={args.hybrid}\n"
    )

    if args.show_raw:
        print(f"{'#':<3} {'score':<8} {'raw':<8} {'src':<10} {'chunk_id':<35} {'section'[:45]:<45} {'form':<12} {'date'}")
    else:
        print(f"{'#':<3} {'score':<8} {'src':<10} {'chunk_id':<35} {'section'[:45]:<45} {'form':<12} {'date'}")
    print("-" * 160)

    for i, res in enumerate(results):
        if args.show_raw:
            print(
                f"{i+1:<3} {res.score:<8.4f} {res.raw_score:<8.4f} {res.rerank_source:<10} "
                f"{res.chunk_id:<35} {res.section[:45]:<45} {res.form_type:<12} {res.filing_date}"
            )
        else:
            print(
                f"{i+1:<3} {res.score:<8.4f} {res.rerank_source:<10} "
                f"{res.chunk_id:<35} {res.section[:45]:<45} {res.form_type:<12} {res.filing_date}"
            )

        if args.debug_trace and res.features:
            print(f"    features={{{', '.join(f'{k}:{v:.3f}' for k, v in sorted(res.features.items()))}}}")

        if args.full_text:
            print(f"    {res.text}\n")
        else:
            preview = res.text.replace("\n", " ")
            print(f"    {preview[:180]}...\n")


if __name__ == "__main__":
    main()
