"""Lightweight, leak-free SQLite conversation persistence for `lamq6 serve`.

Uses Python stdlib `sqlite3` in WAL mode with zero background threads and
short-lived `contextlib.closing` connections so zero file descriptors stay open
between requests. Completely UI-agnostic.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .protocols import RequestError

APP_NAME = "LookAtMyQuant-6"
MAX_CONVERSATION_BYTES = 16 * 1024 * 1024
MAX_MESSAGES_PER_CONVERSATION = 500
MAX_TITLE_CHARS = 200
AUTO_TITLE_MAX_CHARS = 64
PREVIEW_MAX_CHARS = 140
MAX_MODEL_ID_CHARS = 256
MAX_EFFORT_CHARS = 32
MAX_SYSTEM_PROMPT_CHARS = 65536
MAX_SEARCH_QUERY_CHARS = 200
DEFAULT_LIST_LIMIT = 50
MAX_LIST_LIMIT = 200

VALID_ROLES: frozenset[str] = frozenset({"system", "developer", "user", "assistant", "tool"})
MUTABLE_FIELDS: frozenset[str] = frozenset({
    "title",
    "pinned",
    "messages",
    "model_id",
    "reasoning_effort",
    "system_prompt",
    "tools_enabled",
})

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_WS_RE = re.compile(r"\s+")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    title_locked INTEGER NOT NULL DEFAULT 0,
    pinned INTEGER NOT NULL DEFAULT 0,
    model_id TEXT,
    reasoning_effort TEXT,
    system_prompt TEXT,
    tools_enabled INTEGER NOT NULL DEFAULT 1,
    messages_json TEXT NOT NULL DEFAULT '[]',
    message_count INTEGER NOT NULL DEFAULT 0,
    preview TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_updated
    ON conversations (updated_at DESC, id DESC);
"""


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Apply additive idempotent migrations for existing SQLite conversation databases."""
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(conversations)").fetchall()}
    if "pinned" not in cols:
        conn.execute("ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_conversations_pinned_updated "
        "ON conversations (pinned DESC, updated_at DESC, id DESC)"
    )


def default_conversations_db_path() -> Path:
    """Return the default SQLite path for persisted conversations (zero personal paths)."""
    override = (os.environ.get("LAMQ_CHATS_DB") or "").strip()
    if override:
        return Path(override).expanduser()
    cfg_dir = (os.environ.get("LAMQ_CONFIG_DIR") or "").strip()
    if cfg_dir:
        return Path(cfg_dir).expanduser() / "conversations.sqlite3"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME / "conversations.sqlite3"
    xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / APP_NAME / "conversations.sqlite3"


def _clean_single_line(text: str) -> str:
    return _WS_RE.sub(" ", _CTRL_RE.sub(" ", text)).strip()


def _truncate_word_boundary(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cutoff = limit - 1
    head = text[:cutoff]
    if " " in head:
        trimmed = head.rsplit(" ", 1)[0].strip()
        if len(trimmed) >= max(8, cutoff // 2):
            head = trimmed
    return head.rstrip(" ,;:-") + "…"


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return _clean_single_line(content)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return _clean_single_line(" ".join(parts))
    return ""


def _extract_attachment_label(msg: dict[str, Any]) -> str:
    atts = msg.get("attachments")
    if not isinstance(atts, list):
        return ""
    for item in atts:
        if isinstance(item, dict):
            name = item.get("name")
            if isinstance(name, str):
                cleaned = _clean_single_line(name)
                if cleaned:
                    return cleaned
    return ""


def derive_title(messages: list[dict[str, Any]]) -> str:
    """Derive a concise conversation title from the first non-empty user message."""
    for msg in messages:
        if msg.get("role") != "user":
            continue
        text = _extract_message_text(msg.get("content")) or _extract_attachment_label(msg)
        if text:
            return _truncate_word_boundary(text, AUTO_TITLE_MAX_CHARS)
    return ""


def _derive_preview(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") not in ("assistant", "user"):
            continue
        text = _extract_message_text(msg.get("content")) or _extract_attachment_label(msg)
        if text:
            return _truncate_word_boundary(text, PREVIEW_MAX_CHARS)
    return ""


def _escape_like(query: str) -> str:
    return query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _validate_id(conversation_id: Any) -> str:
    if not isinstance(conversation_id, str) or not _ID_RE.fullmatch(conversation_id):
        raise RequestError(400, "invalid conversation id")
    return conversation_id


def _validate_optional_str(value: Any, *, field: str, max_len: int, empty_as_none: bool = True) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise RequestError(400, f"{field} must be a string or null")
    if empty_as_none:
        cleaned = _clean_single_line(value)
        if not cleaned:
            return None
        if len(cleaned) > max_len:
            raise RequestError(400, f"{field} exceeds {max_len} characters")
        return cleaned
    if len(value) > max_len:
        raise RequestError(400, f"{field} exceeds {max_len} characters")
    return value


def _validate_title(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise RequestError(400, "title must be a string or null")
    cleaned = _clean_single_line(value)
    if len(cleaned) > MAX_TITLE_CHARS:
        raise RequestError(400, f"title exceeds {MAX_TITLE_CHARS} characters")
    return cleaned


def _validate_messages(raw: Any) -> tuple[list[dict[str, Any]], str]:
    if not isinstance(raw, list):
        raise RequestError(400, "messages must be an array")
    if len(raw) > MAX_MESSAGES_PER_CONVERSATION:
        raise RequestError(400, f"messages cannot exceed {MAX_MESSAGES_PER_CONVERSATION} entries")

    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise RequestError(400, f"messages[{idx}] must be an object")
        role = item.get("role")
        if not isinstance(role, str) or role not in VALID_ROLES:
            raise RequestError(400, f"messages[{idx}].role is invalid")
        if "content" in item and item["content"] is not None and not isinstance(item["content"], (str, list)):
            raise RequestError(400, f"messages[{idx}].content must be a string, array, or null")
        if "tool_calls" in item and item["tool_calls"] is not None and not isinstance(item["tool_calls"], list):
            raise RequestError(400, f"messages[{idx}].tool_calls must be an array or null")
        if "usage" in item and item["usage"] is not None and not isinstance(item["usage"], dict):
            raise RequestError(400, f"messages[{idx}].usage must be an object or null")
        if "attachments" in item and item["attachments"] is not None and not isinstance(item["attachments"], list):
            raise RequestError(400, f"messages[{idx}].attachments must be an array or null")

    try:
        serialized = json.dumps(raw, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise RequestError(400, f"messages must be valid JSON: {exc}") from exc

    if len(serialized.encode("utf-8")) > MAX_CONVERSATION_BYTES:
        raise RequestError(413, f"conversation messages exceed {MAX_CONVERSATION_BYTES} bytes")

    return raw, serialized


def _summary_from_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "title_locked": bool(row["title_locked"]),
        "pinned": bool(row["pinned"]),
        "model_id": row["model_id"],
        "reasoning_effort": row["reasoning_effort"],
        "tools_enabled": bool(row["tools_enabled"]),
        "message_count": int(row["message_count"]),
        "preview": row["preview"],
        "created_at": float(row["created_at"]),
        "updated_at": float(row["updated_at"]),
    }


def _full_from_row(row: sqlite3.Row) -> dict[str, Any]:
    summary = _summary_from_row(row)
    try:
        messages = json.loads(row["messages_json"])
        if not isinstance(messages, list):
            messages = []
    except Exception:
        messages = []
    summary["system_prompt"] = row["system_prompt"]
    summary["messages"] = messages
    return summary


class ConversationStore:
    """Thread-safe, zero-background-thread SQLite WAL conversation store."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        self._is_memory = str(db_path) == ":memory:" if db_path is not None else False
        self._db_path: Path | None = None if self._is_memory else (
            Path(db_path).expanduser() if db_path is not None else default_conversations_db_path()
        )
        self._mem_conn: sqlite3.Connection | None = None
        self._closed = False
        self._init_db()

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def _open_connection(self) -> sqlite3.Connection:
        target = ":memory:" if self._is_memory else str(self._db_path)
        conn = sqlite3.connect(target, timeout=5.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA temp_store=MEMORY")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            if self._is_memory:
                conn = self._open_connection()
                conn.executescript(_SCHEMA_SQL)
                _migrate_schema(conn)
                self._mem_conn = conn
                return

            assert self._db_path is not None
            parent = self._db_path.parent
            parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(parent, 0o700)
            except OSError:
                pass

            existed = self._db_path.exists()
            with contextlib.closing(self._open_connection()) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.executescript(_SCHEMA_SQL)
                _migrate_schema(conn)
            if not existed:
                try:
                    os.chmod(self._db_path, 0o600)
                except OSError:
                    pass

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._closed:
            raise RuntimeError("ConversationStore is closed")
        if self._is_memory:
            if self._mem_conn is None:
                raise RuntimeError("ConversationStore is closed")
            yield self._mem_conn
            return
        with contextlib.closing(self._open_connection()) as conn:
            yield conn

    def __enter__(self) -> ConversationStore:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close any open in-memory connection or cleanly checkpoint WAL on shutdown."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._mem_conn is not None:
                try:
                    self._mem_conn.close()
                finally:
                    self._mem_conn = None
                return
            if self._db_path is not None and self._db_path.exists():
                try:
                    with contextlib.closing(self._open_connection()) as conn:
                        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.Error:
                    pass

    def list_conversations(
        self,
        *,
        limit: int = DEFAULT_LIST_LIMIT,
        offset: int = 0,
        q: str | None = None,
    ) -> dict[str, Any]:
        """List conversation summaries ordered by `updated_at DESC` (omits message blobs)."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_LIST_LIMIT):
            raise RequestError(400, f"limit must be an integer between 1 and {MAX_LIST_LIMIT}")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise RequestError(400, "offset must be a non-negative integer")
        search: str | None = None
        if q is not None:
            if not isinstance(q, str):
                raise RequestError(400, "q must be a string")
            cleaned_q = _clean_single_line(q)
            if len(cleaned_q) > MAX_SEARCH_QUERY_CHARS:
                raise RequestError(400, f"q exceeds {MAX_SEARCH_QUERY_CHARS} characters")
            if cleaned_q:
                search = f"%{_escape_like(cleaned_q.lower())}%"

        with self._lock:
            with self._connect() as conn:
                if search is not None:
                    where = "WHERE LOWER(title) LIKE ? ESCAPE '\\' OR LOWER(preview) LIKE ? ESCAPE '\\'"
                    total = int(conn.execute(f"SELECT COUNT(*) FROM conversations {where}", (search, search)).fetchone()[0])
                    rows = conn.execute(
                        f"SELECT id, title, title_locked, pinned, model_id, reasoning_effort, tools_enabled, "
                        f"message_count, preview, created_at, updated_at "
                        f"FROM conversations {where} "
                        f"ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ? OFFSET ?",
                        (search, search, limit, offset),
                    ).fetchall()
                else:
                    total = int(conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0])
                    rows = conn.execute(
                        "SELECT id, title, title_locked, pinned, model_id, reasoning_effort, tools_enabled, "
                        "message_count, preview, created_at, updated_at "
                        "FROM conversations "
                        "ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ? OFFSET ?",
                        (limit, offset),
                    ).fetchall()

        return {
            "object": "list",
            "data": [_summary_from_row(r) for r in rows],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    def create_conversation(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Create and persist a new conversation, returning the full record."""
        data = {} if payload is None else payload
        if not isinstance(data, dict):
            raise RequestError(400, "request body must be a JSON object")
        unknown = sorted(set(data) - MUTABLE_FIELDS)
        if unknown:
            raise RequestError(400, f"unknown fields: {', '.join(unknown)}")

        messages_list, messages_json = _validate_messages(data.get("messages", []))
        title = _validate_title(data.get("title"))
        title_locked = bool(title)
        if not title_locked:
            title = derive_title(messages_list)

        model_id = _validate_optional_str(data.get("model_id"), field="model_id", max_len=MAX_MODEL_ID_CHARS)
        reasoning_effort = _validate_optional_str(
            data.get("reasoning_effort"),
            field="reasoning_effort",
            max_len=MAX_EFFORT_CHARS,
        )
        system_prompt = _validate_optional_str(
            data.get("system_prompt"),
            field="system_prompt",
            max_len=MAX_SYSTEM_PROMPT_CHARS,
            empty_as_none=False,
        )
        raw_pinned = data.get("pinned", False)
        if raw_pinned is None:
            pinned = False
        elif isinstance(raw_pinned, bool):
            pinned = raw_pinned
        else:
            raise RequestError(400, "pinned must be a boolean or null")

        raw_tools = data.get("tools_enabled", True)
        if raw_tools is None:
            tools_enabled = True
        elif isinstance(raw_tools, bool):
            tools_enabled = raw_tools
        else:
            raise RequestError(400, "tools_enabled must be a boolean or null")

        conv_id = f"chat_{secrets.token_hex(12)}"
        now = round(time.time(), 3)
        preview = _derive_preview(messages_list)
        msg_count = len(messages_list)

        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(
                        "INSERT INTO conversations ("
                        "id, title, title_locked, pinned, model_id, reasoning_effort, system_prompt, "
                        "tools_enabled, messages_json, message_count, preview, created_at, updated_at"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            conv_id,
                            title,
                            int(title_locked),
                            int(pinned),
                            model_id,
                            reasoning_effort,
                            system_prompt,
                            int(tools_enabled),
                            messages_json,
                            msg_count,
                            preview,
                            now,
                            now,
                        ),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise

        return {
            "id": conv_id,
            "title": title,
            "title_locked": title_locked,
            "pinned": pinned,
            "model_id": model_id,
            "reasoning_effort": reasoning_effort,
            "tools_enabled": tools_enabled,
            "message_count": msg_count,
            "preview": preview,
            "created_at": now,
            "updated_at": now,
            "system_prompt": system_prompt,
            "messages": messages_list,
        }

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Fetch a single full conversation including `system_prompt` and `messages`."""
        cid = _validate_id(conversation_id)
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT id, title, title_locked, pinned, model_id, reasoning_effort, system_prompt, "
                    "tools_enabled, messages_json, message_count, preview, created_at, updated_at "
                    "FROM conversations WHERE id = ?",
                    (cid,),
                ).fetchone()
        if row is None:
            raise RequestError(404, f"conversation not found: {cid}")
        return _full_from_row(row)

    def update_conversation(self, conversation_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Partially update a persisted conversation and return the full updated record."""
        cid = _validate_id(conversation_id)
        if not isinstance(payload, dict):
            raise RequestError(400, "request body must be a JSON object")
        unknown = sorted(set(payload) - MUTABLE_FIELDS)
        if unknown:
            raise RequestError(400, f"unknown fields: {', '.join(unknown)}")

        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT id, title, title_locked, pinned, model_id, reasoning_effort, system_prompt, "
                        "tools_enabled, messages_json, message_count, preview, created_at, updated_at "
                        "FROM conversations WHERE id = ?",
                        (cid,),
                    ).fetchone()
                    if row is None:
                        conn.execute("ROLLBACK")
                        raise RequestError(404, f"conversation not found: {cid}")

                    title = str(row["title"])
                    title_locked = bool(row["title_locked"])
                    pinned = bool(row["pinned"])
                    model_id = row["model_id"]
                    reasoning_effort = row["reasoning_effort"]
                    system_prompt = row["system_prompt"]
                    tools_enabled = bool(row["tools_enabled"])
                    messages_json = str(row["messages_json"])
                    message_count = int(row["message_count"])
                    preview = str(row["preview"])
                    messages_list: list[dict[str, Any]] | None = None

                    if "messages" in payload:
                        messages_list, messages_json = _validate_messages(payload["messages"])
                        message_count = len(messages_list)
                        preview = _derive_preview(messages_list)

                    if "title" in payload:
                        new_title = _validate_title(payload["title"])
                        if new_title:
                            title = new_title
                            title_locked = True
                        else:
                            title_locked = False
                            if messages_list is None:
                                try:
                                    messages_list = json.loads(messages_json)
                                except Exception:
                                    messages_list = []
                            title = derive_title(messages_list)
                    elif not title_locked and messages_list is not None:
                        derived = derive_title(messages_list)
                        if derived or not title:
                            title = derived

                    if "model_id" in payload:
                        model_id = _validate_optional_str(
                            payload["model_id"],
                            field="model_id",
                            max_len=MAX_MODEL_ID_CHARS,
                        )
                    if "reasoning_effort" in payload:
                        reasoning_effort = _validate_optional_str(
                            payload["reasoning_effort"],
                            field="reasoning_effort",
                            max_len=MAX_EFFORT_CHARS,
                        )
                    if "system_prompt" in payload:
                        system_prompt = _validate_optional_str(
                            payload["system_prompt"],
                            field="system_prompt",
                            max_len=MAX_SYSTEM_PROMPT_CHARS,
                            empty_as_none=False,
                        )
                    if "pinned" in payload:
                        raw_pinned = payload["pinned"]
                        if raw_pinned is None:
                            pass
                        elif isinstance(raw_pinned, bool):
                            pinned = raw_pinned
                        else:
                            raise RequestError(400, "pinned must be a boolean or null")
                    if "tools_enabled" in payload:
                        raw_tools = payload["tools_enabled"]
                        if raw_tools is None:
                            pass
                        elif isinstance(raw_tools, bool):
                            tools_enabled = raw_tools
                        else:
                            raise RequestError(400, "tools_enabled must be a boolean or null")

                    prev_updated = float(row["updated_at"])
                    if set(payload) == {"pinned"}:
                        updated_at = prev_updated
                    else:
                        now = round(time.time(), 3)
                        updated_at = now if now >= prev_updated else prev_updated

                    conn.execute(
                        "UPDATE conversations SET "
                        "title = ?, title_locked = ?, pinned = ?, model_id = ?, reasoning_effort = ?, "
                        "system_prompt = ?, tools_enabled = ?, messages_json = ?, "
                        "message_count = ?, preview = ?, updated_at = ? "
                        "WHERE id = ?",
                        (
                            title,
                            int(title_locked),
                            int(pinned),
                            model_id,
                            reasoning_effort,
                            system_prompt,
                            int(tools_enabled),
                            messages_json,
                            message_count,
                            preview,
                            updated_at,
                            cid,
                        ),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise

        if messages_list is None:
            try:
                messages_list = json.loads(messages_json)
                if not isinstance(messages_list, list):
                    messages_list = []
            except Exception:
                messages_list = []

        return {
            "id": cid,
            "title": title,
            "title_locked": title_locked,
            "pinned": pinned,
            "model_id": model_id,
            "reasoning_effort": reasoning_effort,
            "tools_enabled": tools_enabled,
            "message_count": message_count,
            "preview": preview,
            "created_at": float(row["created_at"]),
            "updated_at": updated_at,
            "system_prompt": system_prompt,
            "messages": messages_list,
        }

    def delete_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Delete a persisted conversation by ID."""
        cid = _validate_id(conversation_id)
        with self._lock:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.execute("DELETE FROM conversations WHERE id = ?", (cid,))
                    if cur.rowcount == 0:
                        conn.execute("ROLLBACK")
                        raise RequestError(404, f"conversation not found: {cid}")
                    conn.execute("COMMIT")
                except Exception:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
        return {"deleted": True, "id": cid}


__all__ = [
    "AUTO_TITLE_MAX_CHARS",
    "ConversationStore",
    "DEFAULT_LIST_LIMIT",
    "MAX_CONVERSATION_BYTES",
    "MAX_LIST_LIMIT",
    "MAX_MESSAGES_PER_CONVERSATION",
    "MAX_SYSTEM_PROMPT_CHARS",
    "MAX_TITLE_CHARS",
    "MUTABLE_FIELDS",
    "PREVIEW_MAX_CHARS",
    "VALID_ROLES",
    "default_conversations_db_path",
    "derive_title",
]
