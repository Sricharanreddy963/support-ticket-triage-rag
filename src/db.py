import sqlite3
from pathlib import Path

DB_PATH = Path("data/tickets.db")


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                ticket_text TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                classifier_confidence REAL NOT NULL,
                rag_score REAL NOT NULL,
                status TEXT NOT NULL,
                top_source TEXT,
                draft_reply TEXT NOT NULL
            )
            """
        )
        conn.commit()


def log_ticket(
    ticket_text: str,
    category: str,
    priority: str,
    classifier_confidence: float,
    rag_score: float,
    status: str,
    top_source: str | None,
    draft_reply: str,
) -> int:
    init_db()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO tickets (
                ticket_text, category, priority, classifier_confidence,
                rag_score, status, top_source, draft_reply
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_text,
                category,
                priority,
                classifier_confidence,
                rag_score,
                status,
                top_source,
                draft_reply,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def fetch_recent_tickets(limit: int = 50) -> list[dict]:
    init_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM tickets ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
def clear_all_tickets() -> None:
    init_db()
    with get_connection() as conn:
        conn.execute("DELETE FROM tickets")
        conn.commit()

if __name__ == "__main__":
    row_id = log_ticket(
        ticket_text="Test ticket: payment failed",
        category="Billing",
        priority="HIGH",
        classifier_confidence=0.82,
        rag_score=0.71,
        status="AUTO_DRAFTED",
        top_source="billing_sop.txt",
        draft_reply="Sample reply",
    )
    print(f"Inserted test row #{row_id}. Recent rows:", len(fetch_recent_tickets()))
