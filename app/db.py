import json
import sqlite3
from contextlib import contextmanager

from app import config
from app.schemas import CallAnalysis, CallResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    transcript TEXT NOT NULL,
    intent TEXT,
    sentiment TEXT,
    promised_date TEXT,
    promised_amount REAL,
    compliance_flag INTEGER,
    compliance_reason TEXT,
    summary TEXT,
    keyword_flags TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


@contextmanager
def connect(db_path: str = None):
    conn = sqlite3.connect(db_path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def save(result: CallResult, db_path: str = None) -> int:
    a = result.analysis
    with connect(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO calls (filename, transcript, intent, sentiment, promised_date,
               promised_amount, compliance_flag, compliance_reason, summary, keyword_flags)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                result.filename,
                result.transcript,
                a.intent.value,
                a.sentiment.value,
                a.promised_date,
                a.promised_amount,
                int(a.compliance_flag),
                a.compliance_reason,
                a.summary,
                json.dumps(result.keyword_flags),
            ),
        )
        return cur.lastrowid


def _row_to_result(row: sqlite3.Row) -> CallResult:
    return CallResult(
        id=row["id"],
        filename=row["filename"],
        transcript=row["transcript"],
        keyword_flags=json.loads(row["keyword_flags"] or "[]"),
        analysis=CallAnalysis(
            intent=row["intent"],
            sentiment=row["sentiment"],
            promised_date=row["promised_date"],
            promised_amount=row["promised_amount"],
            compliance_flag=bool(row["compliance_flag"]),
            compliance_reason=row["compliance_reason"],
            summary=row["summary"],
        ),
    )


def list_calls(db_path: str = None) -> list[CallResult]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM calls ORDER BY id DESC").fetchall()
    return [_row_to_result(r) for r in rows]


def get_call(call_id: int, db_path: str = None):
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()
    return _row_to_result(row) if row else None
