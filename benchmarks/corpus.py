"""Deterministic real-codebase corpus and exact token-alignment helpers for `lamq6` benchmarks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Fixed ordered source directories providing ~900K+ tokens of real non-repeating code and docs.
_CORPUS_ROOTS = (
    ("runtime_mlx", (".py",)),
    ("docs", (".md",)),
    ("macos/Sources", (".swift",)),
    ("tests/qwen4", (".py",)),
    ("tests/unit", (".py",)),
)


def load_repo_corpus_text(repo_root: Path = REPO_ROOT) -> str:
    """Concatenate tracked repository source files in deterministic alphabetical order."""
    parts: list[str] = []
    for rel_dir, exts in _CORPUS_ROOTS:
        base = repo_root / rel_dir
        if not base.is_dir():
            continue
        files = sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in exts and "__pycache__" not in p.parts)
        for fp in files:
            rel = fp.relative_to(repo_root).as_posix()
            text = fp.read_text(encoding="utf-8", errors="ignore")
            parts.append(f"=== FILE: {rel} ===\n{text}")
    return "\n\n".join(parts)


def render_user_prompt_ids(tok: Any, content: str, *, reasoning_effort: str = "off") -> list[int]:
    """Render a single-user chat message with Qwen4's chat template into integer token IDs."""
    kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
    if reasoning_effort == "off":
        kwargs["enable_thinking"] = False
    else:
        kwargs["reasoning_effort"] = reasoning_effort
    try:
        enc = tok.apply_chat_template([{"role": "user", "content": content}], **kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        kwargs["enable_thinking"] = reasoning_effort != "off"
        enc = tok.apply_chat_template([{"role": "user", "content": content}], **kwargs)
    if isinstance(enc, dict) or hasattr(enc, "input_ids"):
        enc = enc["input_ids"]
    return [int(x) for x in enc]


def build_nested_code_prompts(
    tok: Any,
    depths: list[tuple[str, int]],
    *,
    task_suffix: str,
    reasoning_effort: str = "off",
    repo_root: Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Build nested real-code prompts at exact target token depths (`4K`, `16K`, ..., `256K`).

    The body prefix at depth `L1` is an exact prefix of the body at depth `L2 > L1`, enabling
    clean progressive KV prefill reuse without synthetic filler.
    """
    corpus = load_repo_corpus_text(repo_root)
    corpus_ids = tok.encode(corpus, add_special_tokens=False)
    max_need = max(t for _, t in depths)
    if len(corpus_ids) < max_need:
        raise RuntimeError(f"Repository corpus has {len(corpus_ids):,} tokens, fewer than requested {max_need:,}")

    # Measure fixed wrapper + suffix overhead so each prompt lands close to its exact target depth.
    overhead = len(render_user_prompt_ids(tok, task_suffix, reasoning_effort=reasoning_effort))
    out: list[dict[str, Any]] = []
    for label, target in depths:
        body_len = max(256, target - overhead)
        excerpt = tok.decode(corpus_ids[:body_len], skip_special_tokens=False)
        content = excerpt + task_suffix
        pids = render_user_prompt_ids(tok, content, reasoning_effort=reasoning_effort)
        out.append(
            {
                "label": label,
                "target_tokens": target,
                "body_tokens": body_len,
                "prompt_ids": pids,
                "content": content,
            }
        )
    return out


def build_byte_vocab(tok: Any) -> dict[bytes, int]:
    """Map raw UTF-8 token byte sequences to exact tokenizer integer IDs (GPT-2 byte-BPE inverse)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    char_to_byte = {chr(c): b for b, c in zip(bs, cs)}
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    byte_map: dict[bytes, int] = {}
    for token_str, tid in tok.get_vocab().items():
        if tid in special_ids:
            byte_map[token_str.encode("utf-8")] = int(tid)
            continue
        try:
            raw = bytes(char_to_byte[ch] for ch in token_str)
            byte_map.setdefault(raw, int(tid))
        except KeyError:
            byte_map.setdefault(token_str.encode("utf-8"), int(tid))
    return byte_map


def parse_depths(spec: str) -> list[tuple[str, int]]:
    """Parse depth spec like `4k,16k,32k,64k,128k,256k` into `(label, token_count)` pairs."""
    out: list[tuple[str, int]] = []
    for raw in spec.split(","):
        s = raw.strip().lower()
        if not s:
            continue
        if s.endswith("k"):
            n = int(s[:-1]) * 1024
            label = f"{s[:-1].upper()}K"
        else:
            n = int(s)
            label = str(n)
        out.append((label, n))
    if not out:
        raise ValueError("At least one depth is required")
    return sorted(out, key=lambda item: item[1])
