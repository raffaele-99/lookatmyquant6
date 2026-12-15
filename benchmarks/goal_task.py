"""Self-contained multi-objective `/goal` coding-agent benchmark for `lamq6 serve`."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

STARTER_RINGLOG_PY = '''"""Compact binary append-only record log (starter implementation)."""
from __future__ import annotations

import struct
from pathlib import Path

MAGIC = b"RLG1"
HEADER_FMT = "<4sQI"  # magic, timestamp_ms, payload_len
HEADER_SIZE = struct.calcsize(HEADER_FMT)


class RingLog:
    """Append-only binary log file."""

    def __init__(self, path: str | Path, max_records: int = 1000) -> None:
        self.path = Path(path)
        self.max_records = int(max_records)

    def append(self, timestamp_ms: int, payload: bytes) -> int:
        """Append one record and return its byte offset."""
        if not isinstance(payload, (bytes, bytearray)):
            raise TypeError("payload must be bytes")
        data = bytes(payload)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "r+b" if self.path.exists() else "w+b"
        with open(self.path, mode) as fh:
            fh.seek(0, 2)
            offset = fh.tell()
            fh.write(struct.pack(HEADER_FMT, MAGIC, int(timestamp_ms), len(data)))
            fh.write(data)
        return offset

    def read_all(self) -> list[tuple[int, bytes]]:
        """Read all valid records as `(timestamp_ms, payload)` pairs."""
        if not self.path.exists():
            return []
        raw = self.path.read_bytes()
        pos = 0
        out: list[tuple[int, bytes]] = []
        while pos + HEADER_SIZE <= len(raw):
            magic, ts, length = struct.unpack_from(HEADER_FMT, raw, pos)
            if magic != MAGIC:
                raise ValueError(f"bad magic at {pos}")
            end = pos + HEADER_SIZE + length
            out.append((ts, raw[pos + HEADER_SIZE : end]))
            pos = end
        return out
'''

GOAL_MD = """# /goal — Complete `ringlog.py`

Read `ringlog.py` and complete every objective below.

## Global Constraints (Must Hold Throughout)
1. Use Python standard library only (zero third-party imports).
2. Keep the public class name `RingLog` and keep `MAGIC = b"RLG1"`.
3. Never leave temporary files behind after compaction.

## Objectives

1. **CRC32 Frame Integrity & Crash Recovery (`read_all`):**
   - Append a 4-byte unsigned little-endian CRC32 (`zlib.crc32`) trailer after each record payload covering header + payload.
   - If the file ends with a truncated or corrupted trailing frame (partial write after crash), `read_all()` must silently ignore the broken tail and return all prior valid frames instead of raising.
   - If corruption occurs *before* the final frame (bad magic or bad CRC in the middle of the file), `read_all()` must raise `ValueError`.

2. **Monotonic Timestamps & Validation (`append`):**
   - Reject negative `timestamp_ms` with `ValueError`.
   - Reject non-monotonic `timestamp_ms` (strictly less than the last stored valid record's timestamp) with `ValueError`.
   - Reject `max_records < 1` in `__init__` with `ValueError`.

3. **Indexed Range Query (`query_range(start_ms, end_ms)`):**
   - Add `query_range(self, start_ms: int, end_ms: int) -> list[tuple[int, bytes]]` returning all valid records with `start_ms <= timestamp_ms <= end_ms`.
   - Return `[]` when `start_ms > end_ms` or the log is empty.

4. **Atomic Retention Compaction (`compact()`):**
   - Add `compact(self) -> int` that retains only the newest `self.max_records` valid records (dropping older records and any truncated tail), rewrites atomically via a temporary file + `os.replace`, and returns the number of dropped valid records.
   - Ensure zero `.tmp` files remain after `compact()`.

5. **Verification:**
   - Run `python3 smoke_check.py` via `run_command` and verify all smoke checks pass before finishing.
"""

SMOKE_CHECK_PY = '''"""Basic public smoke checks for RingLog."""
from pathlib import Path
import tempfile
from ringlog import RingLog, MAGIC

assert MAGIC == b"RLG1"
with tempfile.TemporaryDirectory() as td:
    log = RingLog(Path(td) / "events.rlog", max_records=3)
    log.append(100, b"a")
    log.append(200, b"b")
    log.append(300, b"c")
    log.append(400, b"d")
    assert len(log.read_all()) == 4
    assert log.query_range(150, 350) == [(200, b"b"), (300, b"c")]
    dropped = log.compact()
    assert dropped == 1
    assert log.read_all() == [(200, b"b"), (300, b"c"), (400, b"d")]
print("SMOKE_OK")
'''

HIDDEN_TEST_PY = '''"""Hidden automated verifier for the 5 `/goal` objectives."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ringlog
from ringlog import MAGIC, RingLog


def test_obj0_global_constraints():
    assert MAGIC == b"RLG1"
    tree = ast.parse((Path(__file__).resolve().parent / "ringlog.py").read_text())
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in stdlib


def test_obj1_crc32_and_crash_recovery(tmp_path):
    p = tmp_path / "wal.bin"
    log = RingLog(p, max_records=10)
    log.append(10, b"first")
    log.append(20, b"second")
    log.append(30, b"third")
    assert log.read_all() == [(10, b"first"), (20, b"second"), (30, b"third")]

    # Truncated tail recovers prior valid frames.
    raw = p.read_bytes()
    p.write_bytes(raw[:-3])
    assert log.read_all() == [(10, b"first"), (20, b"second")]

    # Corrupted payload byte in the final frame also recovers prior valid frames.
    corrupt_tail = bytearray(raw)
    corrupt_tail[-5] ^= 0xFF
    p.write_bytes(bytes(corrupt_tail))
    assert log.read_all() == [(10, b"first"), (20, b"second")]

    # Corruption in the middle of the log must raise ValueError.
    corrupt_mid = bytearray(raw)
    corrupt_mid[16] ^= 0xFF
    p.write_bytes(bytes(corrupt_mid))
    with pytest.raises(ValueError):
        log.read_all()


def test_obj2_monotonic_timestamps_and_validation(tmp_path):
    with pytest.raises(ValueError):
        RingLog(tmp_path / "bad.bin", max_records=0)
    log = RingLog(tmp_path / "mono.bin", max_records=5)
    with pytest.raises(ValueError):
        log.append(-1, b"neg")
    log.append(100, b"ok1")
    log.append(100, b"eq_ok")
    with pytest.raises(ValueError):
        log.append(99, b"backwards")
    assert log.read_all() == [(100, b"ok1"), (100, b"eq_ok")]


def test_obj3_query_range(tmp_path):
    log = RingLog(tmp_path / "range.bin", max_records=10)
    assert log.query_range(0, 100) == []
    for ts, msg in [(10, b"a"), (20, b"b"), (20, b"b2"), (50, b"c"), (90, b"d")]:
        log.append(ts, msg)
    assert log.query_range(20, 50) == [(20, b"b"), (20, b"b2"), (50, b"c")]
    assert log.query_range(50, 20) == []
    assert log.query_range(100, 200) == []


def test_obj4_atomic_compaction(tmp_path):
    p = tmp_path / "comp.bin"
    log = RingLog(p, max_records=2)
    for i in range(5):
        log.append(100 + i * 10, f"v{i}".encode())
    # Append trailing garbage bytes simulating a crashed partial write.
    with open(p, "ab") as fh:
        fh.write(b"RLG1\x01\x02")
    dropped = log.compact()
    assert dropped == 3
    assert log.read_all() == [(130, b"v3"), (140, b"v4")]
    assert [f.name for f in tmp_path.iterdir()] == ["comp.bin"]
    # Compaction on an already small log drops 0 records.
    assert log.compact() == 0
'''

TOOLS_SPEC = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite a file inside the workspace with full content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def _safe_path(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if root.resolve() not in target.parents and target != root.resolve():
        raise ValueError(f"path escapes workspace: {rel}")
    return target


def _exec_tool(root: Path, name: str, args: dict[str, Any]) -> str:
    if name == "read_file":
        p = _safe_path(root, str(args["path"]))
        if not p.is_file():
            return f"ERROR: file not found: {args['path']}"
        return p.read_text(encoding="utf-8", errors="ignore")
    if name == "write_file":
        p = _safe_path(root, str(args["path"]))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(args["content"]), encoding="utf-8")
        return f"OK: wrote {len(str(args['content']))} bytes to {args['path']}"
    if name == "run_command":
        cmd = str(args["command"])
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        out = (proc.stdout + proc.stderr).strip()
        return f"exit_code={proc.returncode}\n{out[:4000]}"
    return f"ERROR: unknown tool {name}"


def _http_json(url: str, payload: dict[str, Any] | None = None, *, timeout: float = 300.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_goal_sanity_check(
    server_url: str,
    *,
    model_id: str | None = None,
    max_turns: int = 20,
    temp: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one real multi-objective `/goal` agent session against `lamq6 serve` and score hidden tests."""
    base = server_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    if model_id is None:
        models_resp = _http_json(f"{base}/models", timeout=10.0)
        model_id = str((models_resp.get("data") or [{"id": "Qwen4"}])[0]["id"])

    with tempfile.TemporaryDirectory(prefix="lamq6_goal_") as td:
        ws = Path(td)
        (ws / "ringlog.py").write_text(STARTER_RINGLOG_PY, encoding="utf-8")
        (ws / "GOAL.md").write_text(GOAL_MD, encoding="utf-8")
        (ws / "smoke_check.py").write_text(SMOKE_CHECK_PY, encoding="utf-8")

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous software engineer. Use the provided tools to read GOAL.md "
                    "and ringlog.py, complete every objective cleanly, verify with smoke_check.py, "
                    "and then report completion concisely."
                ),
            },
            {
                "role": "user",
                "content": "/goal Read GOAL.md and complete every objective in it.",
            },
        ]

        t_start = time.perf_counter()
        turns = 0
        invalid_tools = 0
        dup_tools = 0
        seen_calls: set[str] = set()
        total_completion_tokens = 0
        peak_prompt_tokens = 0
        turn_tps: list[float] = []
        peak_metal_gb = 0.0
        finish_status = "max_turns"

        for _ in range(max_turns):
            turns += 1
            t_req = time.perf_counter()
            resp = _http_json(
                f"{base}/chat/completions",
                {
                    "model": model_id,
                    "messages": messages,
                    "tools": TOOLS_SPEC,
                    "tool_choice": "auto",
                    "temperature": temp,
                    "top_p": top_p,
                    "top_k": top_k,
                    "seed": seed + turns,
                },
                timeout=600.0,
            )
            req_s = time.perf_counter() - t_req
            usage = resp.get("usage") or {}
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            peak_prompt_tokens = max(peak_prompt_tokens, pt)
            total_completion_tokens += ct

            try:
                st = _http_json(f"{base}/status", timeout=5.0)
                if st.get("last_generation_tps"):
                    turn_tps.append(float(st["last_generation_tps"]))
                mem = st.get("memory") or {}
                peak_metal_gb = max(peak_metal_gb, float(mem.get("peak_bytes") or 0) / 1e9)
            except Exception:
                if req_s > 0 and ct > 0:
                    turn_tps.append(ct / req_s)

            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") or "",
            }
            if tool_calls:
                assistant_entry["tool_calls"] = tool_calls
            messages.append(assistant_entry)

            if not tool_calls:
                finish_status = str(choice.get("finish_reason") or "stop")
                break

            for tc in tool_calls:
                tc_id = str(tc.get("id") or f"call_{turns}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                sig = f"{fn_name}:{raw_args}"
                if sig in seen_calls:
                    dup_tools += 1
                seen_calls.add(sig)
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    result = _exec_tool(ws, fn_name, parsed_args)
                except Exception as exc:
                    invalid_tools += 1
                    result = f"ERROR: {exc}"
                messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": result})

        wall_s = time.perf_counter() - t_start

        # Score hidden verifier suite via pytest (5 objectives total).
        hidden_path = ws / "test_hidden_ringlog.py"
        hidden_path.write_text(HIDDEN_TEST_PY, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--tb=short", str(hidden_path)],
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=60,
        )
        passed = 0
        failed = 0
        for line in proc.stdout.splitlines():
            if " passed" in line or " failed" in line:
                for tok in line.split(","):
                    parts = tok.strip().split()
                    if len(parts) >= 2 and parts[0].isdigit():
                        if parts[1].startswith("passed"):
                            passed = int(parts[0])
                        elif parts[1].startswith("failed"):
                            failed = int(parts[0])
        return {
            "objectives_passed": passed,
            "objectives_total": 5,
            "tests_failed": failed,
            "all_passed": proc.returncode == 0 and passed == 5,
            "turns": turns,
            "finish_status": finish_status,
            "invalid_tool_calls": invalid_tools,
            "duplicate_tool_calls": dup_tools,
            "wall_s": round(wall_s, 2),
            "total_completion_tokens": total_completion_tokens,
            "peak_prompt_tokens": peak_prompt_tokens,
            "avg_decode_tps": round(sum(turn_tps) / len(turn_tps), 2) if turn_tps else 0.0,
            "peak_metal_gb": round(peak_metal_gb, 2),
            "pytest_tail": (proc.stdout + proc.stderr).strip()[-600:],
        }
