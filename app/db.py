import sqlite3
from contextlib import contextmanager
from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, pw_hash TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS spaces(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, name TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, space_id INTEGER NOT NULL, filename TEXT NOT NULL,
  stored_path TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'aguardando', error TEXT, pages INTEGER DEFAULT 0, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL, user_id INTEGER NOT NULL, space_id INTEGER NOT NULL,
  page INTEGER NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, space_id INTEGER NOT NULL, kind TEXT NOT NULL,
  question TEXT, answer TEXT NOT NULL, sources TEXT, doc_ids TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS ai_log(id INTEGER PRIMARY KEY, user_id INTEGER, op TEXT, provider TEXT, model TEXT, prompt_version TEXT,
  chunk_ids TEXT, latency_ms INTEGER, ok INTEGER, error TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS ix_chunks_user ON chunks(user_id, space_id);
CREATE INDEX IF NOT EXISTS ix_docs_user ON documents(user_id, space_id);
"""

def connect():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.FILES_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def init_db():
    with connect() as c:
        c.executescript(SCHEMA)

@contextmanager
def db():
    conn = connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()
