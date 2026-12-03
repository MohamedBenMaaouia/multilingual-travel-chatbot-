"""Module 6 - the 👍/👎 feedback store: one SQLite file, one row per rated bot answer.

SQLite = a whole database in ONE file, built into Python (sqlite3), no server to install.
    data/feedback/feedback.sqlite      (ignored by git: *.sqlite in .gitignore)
Only the API writes here (src/app/api.py); the Streamlit page sends the rating to the API.
In a real deployment this would be PostgreSQL: the functions below would keep the same names.

One answer = one row, identified by (conversation, turn). Changing the vote UPDATES the row instead of adding one,
so counting thumbs up / down gives the real numbers for the report.
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

DB_FILE = Path(__file__).resolve().parents[2] / "data" / "feedback" / "feedback.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    thread_id    TEXT    NOT NULL,      -- which conversation
    turn         INTEGER NOT NULL,      -- which bot answer in it (0, 1, 2...)
    rated_at     TEXT    NOT NULL,      -- when (ISO time)
    rating       INTEGER NOT NULL,      -- 1 = thumbs up, 0 = thumbs down
    user_message TEXT,
    bot_reply    TEXT,
    lang         TEXT,                  -- conversation language
    route        TEXT,                  -- which agent answered (flights, chat, clarifier...)
    subcategory  TEXT,
    debug_json   TEXT,                  -- everything the debug panel showed, to analyse bad answers later
    PRIMARY KEY (thread_id, turn)
)"""


def connect(db_file=None):
    db_file = Path(db_file or DB_FILE)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_file)
    con.execute(SCHEMA)
    return con


def save_feedback(thread_id, turn, rating, user_message, bot_reply, debug, db_file=None):
    """Insert the rating, or replace it if this answer was already rated."""
    debug = debug or {}
    con = connect(db_file)
    with con:                                       # "with" = commit at the end (or undo everything on an error)
        con.execute(
            "INSERT OR REPLACE INTO feedback VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (thread_id, turn, datetime.now().isoformat(timespec="seconds"), int(rating), user_message, bot_reply,
             debug.get("conversation_language"), debug.get("route"), debug.get("subcategory"),
             json.dumps(debug, ensure_ascii=False, default=str)))
    con.close()


def summary(db_file=None):
    """Counts for the report: {"total", "up", "down"}."""
    con = connect(db_file)
    total, up = con.execute("SELECT COUNT(*), COALESCE(SUM(rating), 0) FROM feedback").fetchone()
    con.close()
    return {"total": total, "up": up, "down": total - up}


if __name__ == "__main__":
    # python -m src.app.feedback   -> print the counts
    print(summary())
