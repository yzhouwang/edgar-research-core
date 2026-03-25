from __future__ import annotations

import json
import sqlite3
from importlib import resources
from pathlib import Path

_SAMPLE_PACKAGE = "edgar_research_core.sample_data"
_SAMPLE_FILE = "sample_chunks.json"


def _load_sample_chunks() -> list[dict]:
    with resources.files(_SAMPLE_PACKAGE).joinpath(_SAMPLE_FILE).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def ensure_sample_sparse_index(db_path: str | None = None) -> str:
    """
    Materialize a tiny bundled sparse index for quick local demos.
    Returns the SQLite DB path.
    """
    if db_path:
        path = Path(db_path)
    else:
        path = Path(__file__).resolve().parent / "sample_data" / "sample_sparse_index.db"
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunk_store (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT,
                ticker TEXT,
                form_type TEXT,
                filing_date TEXT,
                filing_ts INTEGER,
                section TEXT,
                section_index INTEGER,
                chunk_index INTEGER,
                char_offset INTEGER,
                is_table INTEGER,
                section_type TEXT,
                is_boilerplate INTEGER,
                topic_tags TEXT,
                text TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts
            USING fts5(chunk_id UNINDEXED, text, tokenize='unicode61')
            """
        )

        rows = _load_sample_chunks()
        conn.execute("BEGIN")
        for row in rows:
            conn.execute(
                """
                INSERT OR REPLACE INTO chunk_store (
                    chunk_id, doc_id, ticker, form_type, filing_date, filing_ts,
                    section, section_index, chunk_index, char_offset, is_table,
                    section_type, is_boilerplate, topic_tags, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["chunk_id"],
                    row["doc_id"],
                    row["ticker"],
                    row["form_type"],
                    row["filing_date"],
                    int(row["filing_ts"]),
                    row["section"],
                    int(row["section_index"]),
                    int(row["chunk_index"]),
                    int(row["char_offset"]),
                    int(row["is_table"]),
                    row["section_type"],
                    int(row["is_boilerplate"]),
                    row["topic_tags"],
                    row["text"],
                ),
            )
            conn.execute("DELETE FROM chunk_fts WHERE rowid IN (SELECT rowid FROM chunk_fts WHERE chunk_id = ?)", (row["chunk_id"],))
            conn.execute("INSERT INTO chunk_fts (chunk_id, text) VALUES (?, ?)", (row["chunk_id"], row["text"]))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    return str(path)
