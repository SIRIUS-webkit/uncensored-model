"""
Persistent storage for chat history, conversations, and uploaded files.
Uses SQLite — survives restarts and page refreshes.
"""

import sqlite3
import json
import uuid
import time
import os
import threading

DB_PATH = os.getenv("DB_PATH", "chat_history.db")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")

os.makedirs(UPLOAD_DIR, exist_ok=True)

_local = threading.local()


def _get_conn() -> sqlite3.Connection:
    """One connection per thread (SQLite requirement)."""
    if not hasattr(_local, "conn"):
        _local.conn = sqlite3.connect(DB_PATH)
        _local.conn.row_factory = sqlite3.Row
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA foreign_keys=ON")
    return _local.conn


def init_db():
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (
            id          TEXT PRIMARY KEY,
            title       TEXT NOT NULL DEFAULT 'New Chat',
            system_prompt TEXT NOT NULL DEFAULT '',
            created_at  REAL NOT NULL,
            updated_at  REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            conv_id     TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role        TEXT NOT NULL,
            content     TEXT NOT NULL,
            timestamp   REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS files (
            id          TEXT PRIMARY KEY,
            conv_id     TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            filename    TEXT NOT NULL,
            filepath    TEXT NOT NULL,
            filetype    TEXT NOT NULL,
            text_content TEXT,
            uploaded_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conv_id, timestamp);
        CREATE INDEX IF NOT EXISTS idx_file_conv ON files(conv_id);
    """)
    conn.commit()


# ── Conversations ─────────────────────────────────────────────────────────────

def create_conversation(system_prompt: str = "") -> str:
    conn = _get_conn()
    cid = uuid.uuid4().hex[:12]
    now = time.time()
    conn.execute(
        "INSERT INTO conversations (id, title, system_prompt, created_at, updated_at) VALUES (?,?,?,?,?)",
        (cid, "New Chat", system_prompt, now, now),
    )
    conn.commit()
    return cid


def list_conversations() -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, title, updated_at FROM conversations ORDER BY updated_at DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conv_id: str) -> dict | None:
    conn = _get_conn()
    row = conn.execute("SELECT * FROM conversations WHERE id=?", (conv_id,)).fetchone()
    return dict(row) if row else None


def update_conversation_title(conv_id: str, title: str):
    conn = _get_conn()
    conn.execute(
        "UPDATE conversations SET title=?, updated_at=? WHERE id=?",
        (title, time.time(), conv_id),
    )
    conn.commit()


def delete_conversation(conv_id: str):
    conn = _get_conn()
    # Also delete uploaded files from disk
    files = conn.execute("SELECT filepath FROM files WHERE conv_id=?", (conv_id,)).fetchall()
    for f in files:
        try:
            os.remove(f["filepath"])
        except OSError:
            pass
    conn.execute("DELETE FROM conversations WHERE id=?", (conv_id,))
    conn.commit()


# ── Messages ──────────────────────────────────────────────────────────────────

def add_message(conv_id: str, role: str, content: str):
    conn = _get_conn()
    conn.execute(
        "INSERT INTO messages (conv_id, role, content, timestamp) VALUES (?,?,?,?)",
        (conv_id, role, content, time.time()),
    )
    # Auto-title after first user message
    if role == "user":
        conv = get_conversation(conv_id)
        if conv and conv["title"] == "New Chat":
            title = content[:60] + ("..." if len(content) > 60 else "")
            update_conversation_title(conv_id, title)
    conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (time.time(), conv_id))
    conn.commit()


def get_messages(conv_id: str) -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT role, content FROM messages WHERE conv_id=? ORDER BY timestamp", (conv_id,)
    ).fetchall()
    return [dict(r) for r in rows]


# ── Files ─────────────────────────────────────────────────────────────────────

def save_file(conv_id: str, filename: str, filepath: str, filetype: str, text_content: str = None) -> str:
    conn = _get_conn()
    fid = uuid.uuid4().hex[:12]
    # Copy file to our uploads dir
    dest = os.path.join(UPLOAD_DIR, f"{fid}_{filename}")
    import shutil
    shutil.copy2(filepath, dest)
    conn.execute(
        "INSERT INTO files (id, conv_id, filename, filepath, filetype, text_content, uploaded_at) VALUES (?,?,?,?,?,?,?)",
        (fid, conv_id, filename, dest, filetype, text_content, time.time()),
    )
    conn.commit()
    return fid


def get_files(conv_id: str) -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT id, filename, filetype, text_content, uploaded_at FROM files WHERE conv_id=? ORDER BY uploaded_at",
        (conv_id,),
    ).fetchall()
    return [dict(r) for r in rows]
