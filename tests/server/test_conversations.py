"""Unit, persistence, validation, concurrency, and FD/thread leak tests for `runtime_mlx.server.conversations`."""

from __future__ import annotations

import concurrent.futures
import os
import sqlite3
import stat
import threading
import time
from pathlib import Path

import pytest

from runtime_mlx.server.conversations import (
    AUTO_TITLE_MAX_CHARS,
    MAX_CONVERSATION_BYTES,
    MAX_MESSAGES_PER_CONVERSATION,
    ConversationStore,
    default_conversations_db_path,
    derive_title,
)
from runtime_mlx.server.protocols import RequestError


def _open_fd_count() -> int:
    return len(os.listdir("/dev/fd"))


def test_default_conversations_db_path_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_db = tmp_path / "custom" / "chats.sqlite3"
    monkeypatch.setenv("LAMQ_CHATS_DB", str(custom_db))
    assert default_conversations_db_path() == custom_db

    monkeypatch.delenv("LAMQ_CHATS_DB", raising=False)
    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("LAMQ_CONFIG_DIR", str(cfg_dir))
    assert default_conversations_db_path() == cfg_dir / "conversations.sqlite3"


def test_derive_title_handles_text_multimodal_and_word_boundary() -> None:
    assert derive_title([]) == ""
    assert derive_title([{"role": "system", "content": "sys"}, {"role": "assistant", "content": "hi"}]) == ""

    short = derive_title([{"role": "user", "content": "  How does   MLX KV cache work?\n"}])
    assert short == "How does MLX KV cache work?"

    multi = derive_title([
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                {"type": "text", "text": "Explain this benchmark chart"},
            ],
        }
    ])
    assert multi == "Explain this benchmark chart"

    long_prompt = "Summarize the Apple Silicon unified memory bandwidth architecture across M1 M2 M3 M4 chips in detail"
    titled = derive_title([{"role": "user", "content": long_prompt}])
    assert len(titled) <= AUTO_TITLE_MAX_CHARS
    assert titled.endswith("…")


def test_crud_auto_title_and_rich_message_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "sub" / "conversations.sqlite3"
    store = ConversationStore(db_file)
    try:
        # Verify WAL mode and private permissions
        assert stat.S_IMODE(db_file.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(db_file.stat().st_mode) == 0o600
        with sqlite3.connect(str(db_file)) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert str(mode).lower() == "wal"

        # Create empty conversation with edge-case nullable fields
        created = store.create_conversation({
            "model_id": "Qwen4-35B-A3B",
            "reasoning_effort": "",
            "tools_enabled": None,
        })
        cid = created["id"]
        assert cid.startswith("chat_")
        assert created["title"] == ""
        assert created["title_locked"] is False
        assert created["reasoning_effort"] is None
        assert created["tools_enabled"] is True
        assert created["message_count"] == 0
        assert isinstance(created["created_at"], float)
        assert isinstance(created["updated_at"], float)

        # Patch full rich turn (user + assistant reasoning + tool_calls + tool result + final assistant + usage)
        rich_messages = [
            {"role": "user", "content": "Check Apple Silicon MLX latest release"},
            {
                "role": "assistant",
                "content": "",
                "reasoning": "I should search the web for MLX releases.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query":"mlx release"}'},
                    }
                ],
                "state": "complete",
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "web_search",
                "content": '[{"title":"MLX","url":"https://github.com/ml-explore/mlx"}]',
                "details": {"query": "mlx release", "result_count": 1, "truncated": False, "backend": "brave_api"},
            },
            {
                "role": "assistant",
                "content": "The latest MLX release improves Apple Silicon GPU kernels.",
                "reasoning_content": "Summarizing search results cleanly.",
                "usage": {"prompt_tokens": 120, "completion_tokens": 24, "tok_per_sec": 42.5},
                "state": "complete",
                "created_at": 1734912345.678,
            },
        ]
        updated = store.update_conversation(
            cid,
            {
                "messages": rich_messages,
                "reasoning_effort": "high",
                "system_prompt": "Be concise.",
                "tools_enabled": False,
            },
        )
        assert updated["title"] == "Check Apple Silicon MLX latest release"
        assert updated["title_locked"] is False
        assert updated["message_count"] == 4
        assert updated["tools_enabled"] is False
        assert updated["reasoning_effort"] == "high"
        assert updated["system_prompt"] == "Be concise."
        assert updated["messages"] == rich_messages
        assert "MLX release" in updated["preview"]

        # Passing tools_enabled=None on PATCH preserves existing value (no 400, no clobber)
        kept_tools = store.update_conversation(cid, {"tools_enabled": None})
        assert kept_tools["tools_enabled"] is False

        # Explicit rename locks title; subsequent message updates do not overwrite it
        renamed = store.update_conversation(cid, {"title": "MLX Notes"})
        assert renamed["title"] == "MLX Notes"
        assert renamed["title_locked"] is True
        after_more = store.update_conversation(
            cid,
            {"messages": [{"role": "user", "content": "A completely different first message"}]},
        )
        assert after_more["title"] == "MLX Notes"
        assert after_more["title_locked"] is True

        # Clearing title unlocks auto-title and re-derives from messages
        unlocked = store.update_conversation(cid, {"title": ""})
        assert unlocked["title_locked"] is False
        assert unlocked["title"] == "A completely different first message"

        # List summaries MUST omit heavy `messages` and `system_prompt`
        listing = store.list_conversations()
        assert listing["object"] == "list"
        assert listing["total"] == 1
        assert len(listing["data"]) == 1
        summary = listing["data"][0]
        assert summary["id"] == cid
        assert "messages" not in summary
        assert "system_prompt" not in summary
    finally:
        store.close()

    # Survives reopen (server restart simulation)
    with ConversationStore(db_file) as reopened:
        loaded = reopened.get_conversation(cid)
        assert loaded["id"] == cid
        assert loaded["system_prompt"] == "Be concise."
        assert len(loaded["messages"]) == 1

        deleted = reopened.delete_conversation(cid)
        assert deleted == {"deleted": True, "id": cid}
        with pytest.raises(RequestError) as ei:
            reopened.get_conversation(cid)
        assert ei.value.status == 404
        with pytest.raises(RequestError) as ei_del:
            reopened.delete_conversation(cid)
        assert ei_del.value.status == 404


def test_list_ordering_pagination_and_like_escaping(tmp_path: Path) -> None:
    with ConversationStore(tmp_path / "search.sqlite3") as store:
        c1 = store.create_conversation({"title": "100% Apple_Silicon\\Notes"})
        time.sleep(0.01)
        c2 = store.create_conversation({"title": "1000 AppleXSilicon Notes"})
        time.sleep(0.01)
        c3 = store.create_conversation({"title": "Mistral 5 Nano KV Budget"})

        # Newest first
        page1 = store.list_conversations(limit=2, offset=0)
        assert page1["total"] == 3
        assert [c["id"] for c in page1["data"]] == [c3["id"], c2["id"]]
        page2 = store.list_conversations(limit=2, offset=2)
        assert [c["id"] for c in page2["data"]] == [c1["id"]]

        # LIKE wildcards (`%`, `_`, `\`) must match literally, not as SQL wildcards!
        pct = store.list_conversations(q="100%")
        assert [c["id"] for c in pct["data"]] == [c1["id"]]

        under = store.list_conversations(q="Apple_Silicon")
        assert [c["id"] for c in under["data"]] == [c1["id"]]

        slash = store.list_conversations(q="Silicon\\Notes")
        assert [c["id"] for c in slash["data"]] == [c1["id"]]


def test_validation_and_payload_bounds(tmp_path: Path) -> None:
    with ConversationStore(tmp_path / "bounds.sqlite3") as store:
        # Unknown fields
        with pytest.raises(RequestError) as e:
            store.create_conversation({"unknown_key": 1})
        assert e.value.status == 400

        # Invalid role
        with pytest.raises(RequestError) as e:
            store.create_conversation({"messages": [{"role": "admin", "content": "hi"}]})
        assert e.value.status == 400

        # NaN float rejected
        with pytest.raises(RequestError) as e:
            store.create_conversation({"messages": [{"role": "assistant", "content": "hi", "usage": {"x": float("nan")}}]})
        assert e.value.status == 400

        # Too many messages
        with pytest.raises(RequestError) as e:
            store.create_conversation(
                {"messages": [{"role": "user", "content": "a"}] * (MAX_MESSAGES_PER_CONVERSATION + 1)}
            )
        assert e.value.status == 400

        # Huge payload (> 4 MiB) -> 413
        huge_chunk = "x" * (MAX_CONVERSATION_BYTES + 1024)
        with pytest.raises(RequestError) as e:
            store.create_conversation({"messages": [{"role": "user", "content": huge_chunk}]})
        assert e.value.status == 413

        # Invalid conversation ID (path traversal / SQLi)
        with pytest.raises(RequestError) as e:
            store.get_conversation("../etc/passwd")
        assert e.value.status == 400

        # Bad tools_enabled type
        with pytest.raises(RequestError) as e:
            store.create_conversation({"tools_enabled": "yes"})
        assert e.value.status == 400


def test_in_memory_store() -> None:
    with ConversationStore(":memory:") as store:
        c = store.create_conversation({"messages": [{"role": "user", "content": "Hello memory"}]})
        assert store.get_conversation(c["id"])["title"] == "Hello memory"
    with pytest.raises(RuntimeError, match="closed"):
        store.list_conversations()


def test_closed_file_backed_store_rejects_operations_and_double_close_is_safe(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "closed.sqlite3")
    created = store.create_conversation({"title": "Before close"})
    cid = created["id"]
    store.close()
    store.close()  # Idempotent second close

    for op in (
        lambda: store.list_conversations(),
        lambda: store.create_conversation({}),
        lambda: store.get_conversation(cid),
        lambda: store.update_conversation(cid, {"title": "After close"}),
        lambda: store.delete_conversation(cid),
    ):
        with pytest.raises(RuntimeError, match="closed"):
            op()


def test_concurrent_crud_and_zero_fd_or_thread_leaks(tmp_path: Path) -> None:
    db_file = tmp_path / "stress.sqlite3"
    store = ConversationStore(db_file)
    try:
        # Warm up once
        seed = store.create_conversation({"title": "seed"})
        store.delete_conversation(seed["id"])

        fd_before = _open_fd_count()
        threads_before = threading.active_count()

        def worker(idx: int) -> None:
            for j in range(15):
                rec = store.create_conversation(
                    {"messages": [{"role": "user", "content": f"worker {idx} turn {j}"}]}
                )
                cid = rec["id"]
                store.update_conversation(
                    cid,
                    {
                        "messages": [
                            {"role": "user", "content": f"worker {idx} turn {j}"},
                            {"role": "assistant", "content": "reply"},
                        ]
                    },
                )
                got = store.get_conversation(cid)
                assert got["message_count"] == 2
                store.list_conversations(limit=10)
                store.delete_conversation(cid)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(worker, i) for i in range(8)]
            for fut in futs:
                fut.result()

        fd_wave1 = _open_fd_count()
        threads_wave1 = threading.active_count()
        assert fd_wave1 <= fd_before, f"SQLite FD leak detected: {fd_before} -> {fd_wave1}"
        assert threads_wave1 <= threads_before, f"Thread leak detected: {threads_before} -> {threads_wave1}"

        # Second stress wave must leave open FDs and threads completely flat
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(worker, i) for i in range(8)]
            for fut in futs:
                fut.result()

        fd_wave2 = _open_fd_count()
        threads_wave2 = threading.active_count()
        assert fd_wave2 <= fd_wave1, f"SQLite FD leak detected on wave 2: {fd_wave1} -> {fd_wave2}"
        assert threads_wave2 <= threads_wave1, f"Thread leak detected on wave 2: {threads_wave1} -> {threads_wave2}"
        assert store.list_conversations()["total"] == 0
    finally:
        store.close()
