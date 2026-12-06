import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from uuid import uuid4

DB_PATH = "medical_memory.db"
CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

_lock = threading.Lock()
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_conn.row_factory = sqlite3.Row


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_conversation_id(conversation_id: str | None) -> str:
    """Validate and return a safe conversation ID, or raise ValueError."""
    if not conversation_id or not CONVERSATION_ID_RE.match(conversation_id):
        raise ValueError("Invalid conversation ID format.")
    return conversation_id


def generate_title(first_message: str, has_image: bool = False) -> str:
    """Create a concise conversation title from the first user message."""
    cleaned = " ".join((first_message or "").split()).strip()
    if not cleaned:
        return "Image Consultation" if has_image else "New Chat"
    if len(cleaned) <= 48:
        return cleaned
    return cleaned[:45].rstrip() + "..."


def init_db() -> None:
    """Safely create conversations and messages tables alongside LangGraph checkpoints."""
    with _lock:
        with _conn:
            _conn.execute("PRAGMA foreign_keys = ON;")
            _conn.execute("PRAGMA journal_mode = WAL;")
            _conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT 'New Chat',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            _conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
                ON conversations(updated_at DESC)
                """
            )
            _conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    has_image INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                )
                """
            )
            _conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conv_seq
                ON messages(conversation_id, seq ASC)
                """
            )


def create_conversation(title: str = "New Chat", conversation_id: str | None = None) -> dict:
    """Create a new independent conversation thread in SQLite."""
    cid = validate_conversation_id(conversation_id) if conversation_id else str(uuid4())
    clean_title = " ".join((title or "New Chat").split())[:80] or "New Chat"
    now = _utc_now()

    with _lock:
        with _conn:
            _conn.execute("PRAGMA foreign_keys = ON;")
            _conn.execute(
                """
                INSERT OR IGNORE INTO conversations (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (cid, clean_title, now, now),
            )
            row = _conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (cid,),
            ).fetchone()

    return dict(row)


def list_conversations(limit: int = 50) -> list[dict]:
    """Return conversations ordered by most recently updated first."""
    with _lock:
        rows = _conn.execute(
            """
            SELECT c.id, c.title, c.created_at, c.updated_at,
                   COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(conversation_id: str) -> dict | None:
    """Return a conversation's metadata and ordered messages, or None if not found."""
    cid = validate_conversation_id(conversation_id)
    with _lock:
        conv_row = _conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
            (cid,),
        ).fetchone()
        if not conv_row:
            return None

        msg_rows = _conn.execute(
            """
            SELECT id, conversation_id, role, content, sources_json, has_image, created_at, seq
            FROM messages
            WHERE conversation_id = ?
            ORDER BY seq ASC
            """,
            (cid,),
        ).fetchall()

    messages = []
    for row in msg_rows:
        try:
            sources = json.loads(row["sources_json"] or "[]")
        except json.JSONDecodeError:
            sources = []
        messages.append(
            {
                "id": row["id"],
                "conversation_id": row["conversation_id"],
                "role": row["role"],
                "content": row["content"],
                "sources": sources,
                "has_image": bool(row["has_image"]),
                "created_at": row["created_at"],
            }
        )

    return {
        "conversation": dict(conv_row),
        "messages": messages,
    }


def get_recent_history(conversation_id: str, limit: int = 6) -> list[dict[str, str]]:
    """Load the most recent messages for a specific conversation ID from SQLite."""
    cid = validate_conversation_id(conversation_id)
    with _lock:
        rows = _conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE conversation_id = ?
            ORDER BY seq DESC
            LIMIT ?
            """,
            (cid, limit),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


def append_exchange(
    conversation_id: str,
    user_content: str,
    assistant_content: str,
    sources: list | None = None,
    has_image: bool = False,
) -> dict:
    """Atomically store a user + assistant turn in the given conversation."""
    cid = validate_conversation_id(conversation_id)
    now = _utc_now()
    sources_str = json.dumps(sources or [])

    with _lock:
        with _conn:
            _conn.execute("PRAGMA foreign_keys = ON;")
            conv = _conn.execute(
                "SELECT id, title FROM conversations WHERE id = ?",
                (cid,),
            ).fetchone()

            if not conv:
                title = generate_title(user_content, has_image=has_image)
                _conn.execute(
                    """
                    INSERT INTO conversations (id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (cid, title, now, now),
                )
            else:
                new_title = conv["title"]
                if new_title in ("New Chat", ""):
                    new_title = generate_title(user_content, has_image=has_image)
                _conn.execute(
                    """
                    UPDATE conversations
                    SET title = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (new_title, now, cid),
                )

            max_seq_row = _conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE conversation_id = ?",
                (cid,),
            ).fetchone()
            next_seq = int(max_seq_row["max_seq"]) + 1

            _conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, sources_json, has_image, created_at, seq)
                VALUES (?, ?, 'user', ?, '[]', ?, ?, ?)
                """,
                (str(uuid4()), cid, user_content, 1 if has_image else 0, now, next_seq),
            )
            _conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, sources_json, has_image, created_at, seq)
                VALUES (?, ?, 'assistant', ?, ?, 0, ?, ?)
                """,
                (str(uuid4()), cid, assistant_content, sources_str, now, next_seq + 1),
            )

            updated_conv = _conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (cid,),
            ).fetchone()

    return dict(updated_conv)


def update_conversation_title(conversation_id: str, title: str) -> dict | None:
    """Update a conversation's title and updated_at timestamp."""
    cid = validate_conversation_id(conversation_id)
    clean_title = " ".join((title or "").split())[:80]
    if not clean_title:
        raise ValueError("Conversation title cannot be empty.")
    now = _utc_now()

    with _lock:
        with _conn:
            cur = _conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title, now, cid),
            )
            if cur.rowcount == 0:
                return None
            row = _conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (cid,),
            ).fetchone()
    return dict(row)


def delete_conversation(conversation_id: str) -> bool:
    """Delete a conversation, its messages, and its LangGraph checkpoints."""
    cid = validate_conversation_id(conversation_id)
    with _lock:
        with _conn:
            _conn.execute("PRAGMA foreign_keys = ON;")
            cur = _conn.execute("DELETE FROM conversations WHERE id = ?", (cid,))
            _conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (cid,))
            _conn.execute("DELETE FROM writes WHERE thread_id = ?", (cid,))
            return cur.rowcount > 0


# Initialize tables safely on import
init_db()
