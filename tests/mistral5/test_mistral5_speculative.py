"""Pure-MLX unit tests for Mistral 5 Nano speculative decoding engine (`speculative.py`)."""
from __future__ import annotations

import os
from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common.capacity import (
    CapacityController,
    InferenceCancelled,
    cancel_scope,
)
from runtime_mlx.mistral5 import metal_kernels as metal
from runtime_mlx.mistral5.cache import PromptCache
from runtime_mlx.mistral5.model import ModelState, probabilities as ref_probabilities
from runtime_mlx.mistral5.repack import DraftHead, HotEmbedCache
from runtime_mlx.mistral5.speculative import (
    generate_optimized,
    nano_probabilities,
    nano_probabilities_sparse,
    sample_nano_token,
)


def _pack_lm6(w_bf16: mx.array, seed: int = 314159) -> tuple[dict, mx.array]:
    """Pack a weight matrix into `lm6` format for real `DraftHead` testing."""
    rows, n = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    table = mx.array(np.linspace(-3.0, 3.0, 64, dtype=np.float16), dtype=mx.float16)
    w_rot = metal.rotate(w_bf16.astype(mx.float32), seed)
    mx.eval(w_rot)
    w_np = np.asarray(w_rot, dtype=np.float32)
    scales_np = np.maximum(np.max(np.abs(w_np), axis=1) / 3.0, 1e-6).astype(np.float16)
    norm = w_np / scales_np.astype(np.float32)[:, None]
    tbl_np = np.asarray(table, dtype=np.float32)
    idx = np.argmin(np.abs(norm[:, :, None] - tbl_np[None, None, :]), axis=-1).astype(np.uint32)
    idx4 = idx.reshape(rows, n // 4, 4)
    packed24 = (
        idx4[..., 0]
        | (idx4[..., 1] << 6)
        | (idx4[..., 2] << 12)
        | (idx4[..., 3] << 18)
    )
    codes_np = np.stack(
        [
            (packed24 & 0xFF).astype(np.uint8),
            ((packed24 >> 8) & 0xFF).astype(np.uint8),
            ((packed24 >> 16) & 0xFF).astype(np.uint8),
        ],
        axis=-1,
    ).reshape(rows, n * 6 // 8)
    p = {
        "rate": "lm6",
        "shape": [rows, n],
        "seed": seed,
        "codes": mx.array(codes_np),
        "scales": mx.array(scales_np),
    }
    mx.eval(p["codes"], p["scales"], table)
    return p, table


class _TinyTargetDecoder:
    """Stateful synthetic Mistral 5 Nano decoder with both a recurrent GDP layer and append-only DSA KV."""

    def __init__(self, config, output_packed, table, *, seed: int = 11, journal_gdp: bool = True):
        self.c = config
        self.draft = False
        self.packed = {"output.weight": output_packed}
        self.tables = {"lm6": table}
        self.weights: dict[str, mx.array] = {}
        self.repacked: dict[str, tuple] = {}
        self.fused: dict[str, tuple] = {}
        self.journal_gdp = journal_gdp
        self.run_calls = 0

        mx.random.seed(seed)
        d = config.dim
        self.w_in = (mx.random.normal((d, d)) * (0.4 / np.sqrt(d))).astype(mx.float32)
        self.w_rec = (mx.random.normal((d, d)) * (0.35 / np.sqrt(d))).astype(mx.float32)
        self.w_q = (mx.random.normal((d, d)) * (0.4 / np.sqrt(d))).astype(mx.float32)
        self.w_k = (mx.random.normal((d, d)) * (0.4 / np.sqrt(d))).astype(mx.float32)
        self.w_v = (mx.random.normal((d, d)) * (0.4 / np.sqrt(d))).astype(mx.float32)
        mx.eval(self.w_in, self.w_rec, self.w_q, self.w_k, self.w_v)

    def run(self, x: mx.array, state: ModelState) -> mx.array:
        self.run_calls += 1
        b, t, d = x.shape
        # Layer 0: GDP recurrent state (journals per-step states ONLY when t <= 4, matching model.py:_gdp!)
        acc = state.cache.get("layers.0.attention.")
        if acc is None:
            acc = mx.zeros((b, d), dtype=mx.float32)
        gdp_outs = []
        gdp_hist = []
        x_f32 = x.astype(mx.float32)
        for s in range(t):
            acc = mx.tanh(0.8 * acc + x_f32[:, s, :] @ self.w_in.T + (acc @ self.w_rec.T) * 0.2)
            gdp_outs.append(acc[:, None, :])
            gdp_hist.append(acc)
        h_gdp = mx.concatenate(gdp_outs, axis=1)
        if state.journal is not None and self.journal_gdp and t <= 4:
            state.journal["layers.0.attention."] = mx.stack(gdp_hist, axis=0)
        state.cache["layers.0.attention."] = acc

        # Layer 1: append-only DSA causal attention over state.append KV cache.
        k_new = (h_gdp @ self.w_k.T).astype(mx.bfloat16)
        v_new = (h_gdp @ self.w_v.T).astype(mx.bfloat16)
        k_buf = state.append("layers.1.attention.k", k_new)
        v_buf = state.append("layers.1.attention.v", v_new)
        end = state.position + t
        k_all = k_buf[:, :end, :].astype(mx.float32)
        v_all = v_buf[:, :end, :].astype(mx.float32)
        q = h_gdp @ self.w_q.T
        scores = (q @ k_all.swapaxes(-1, -2)) * (d**-0.5)
        q_pos = mx.arange(state.position, end)[:, None]
        k_pos = mx.arange(end)[None, :]
        mask = mx.where(k_pos <= q_pos, 0.0, -1e9)
        attn = mx.softmax(scores + mask[None, :, :], axis=-1)
        out = (h_gdp + 0.5 * (attn @ v_all)).astype(mx.bfloat16)
        state.position = end
        return out


class _TinyMTPDecoder:
    """Stateful synthetic MTP drafter using append-only KV cache in `ModelState`."""

    def __init__(self, config, *, noise_scale: float = 0.05, seed: int = 29):
        self.c = config
        self.draft = True
        self.step_calls = 0
        mx.random.seed(seed)
        d = config.dim
        self.w_e = (mx.random.normal((d, d)) * (0.25 / np.sqrt(d))).astype(mx.float32)
        self.w_h = (mx.eye(d, dtype=mx.float32) * 0.85 + mx.random.normal((d, d)) * (noise_scale / np.sqrt(d)))
        mx.eval(self.w_e, self.w_h)

    def draft_step(self, embeddings: mx.array, hidden: mx.array, state: ModelState) -> mx.array:
        self.step_calls += 1
        t = embeddings.shape[1]
        z = (embeddings.astype(mx.float32) @ self.w_e.T + hidden.astype(mx.float32) @ self.w_h.T)
        k_buf = state.append("mtp_layers.0.attention.k", z.astype(mx.bfloat16))
        end = state.position + t
        # Tiny causal average with stored draft KV so draft_state.position matters!
        hist = mx.mean(k_buf[:, :end, :].astype(mx.float32), axis=1, keepdims=True)
        out = (0.9 * z + 0.1 * hist).astype(mx.bfloat16)
        state.position = end
        return out


class _TinyNanoRuntime:
    """Minimal `M5RuntimeMLX`-compatible runtime backed by real `embed.bin` and real `lm6` output head."""

    def __init__(
        self,
        tmp_path,
        *,
        vocab_size: int = 128,
        dim: int = 64,
        mtp_depth: int = 3,
        seed: int = 11,
        journal_gdp: bool = True,
        with_mtp: bool = True,
        out_of_shortlist_bias: tuple[int, float] | None = None,
    ):
        self.config = SimpleNamespace(
            dim=dim,
            vocab_size=vocab_size,
            blocks=[(0, "M", "E"), (1, "*", "E")],
            key_dim=128 if journal_gdp else 32,
            value_dim=64 if journal_gdp else 16,
            kernel=4,
            norm_eps=1e-5,
            decay_floor=None,
            max_position_embeddings=512,
            mtp_layers=1,
            mtp_depth=mtp_depth,
            image_token_id=None,
        )
        rng = np.random.default_rng(seed)
        emb_f32 = (rng.standard_normal((vocab_size, dim)) * 0.5).astype(np.float32)
        emb_bf16 = mx.array(emb_f32, dtype=mx.bfloat16)
        mx.eval(emb_bf16)
        emb_u16 = np.asarray(emb_bf16.view(mx.uint16))
        self.embed_path = tmp_path / f"embed_{seed}_{vocab_size}.bin"
        self.embed_path.write_bytes(emb_u16.tobytes())
        self.fd = os.open(self.embed_path, os.O_RDONLY)
        self._emb_u16 = emb_u16
        self.cache = None
        self.cache_paths = [tmp_path]
        self.embed_calls = 0

        mx.random.seed(seed + 100)
        w_out = (mx.random.normal((vocab_size, dim)) * 0.3).astype(mx.bfloat16)
        if out_of_shortlist_bias is not None:
            start_row, boost = out_of_shortlist_bias
            w_np = np.asarray(w_out.astype(mx.float32)).copy()
            w_np[start_row:] *= boost
            w_out = mx.array(w_np, dtype=mx.bfloat16)
        out_p, tbl = _pack_lm6(w_out, seed=seed + 200)
        self.target = _TinyTargetDecoder(self.config, out_p, tbl, seed=seed, journal_gdp=journal_gdp)
        self.mtp = _TinyMTPDecoder(self.config, seed=seed + 17) if with_mtp else None
        self.stats = None

    def embed(self, ids) -> mx.array:
        self.embed_calls += 1
        arr = np.asarray(ids, dtype=np.int64)
        return mx.array(self._emb_u16[arr]).view(mx.bfloat16)

    def logits(self, hidden: mx.array) -> mx.array:
        p = self.target.packed["output.weight"]
        return metal.dense(hidden.astype(mx.float32), p, self.target.tables["lm6"])

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class _EchoPatternRuntime:
    """Controllable stateful runtime that deterministically echoes prompt patterns to exercise PromptLookup & MTP-1 gate."""

    def __init__(
        self,
        *,
        vocab_size: int = 128,
        dim: int = 64,
        mtp_depth: int = 3,
        next_token_fn=None,
        mtp_next_fn=None,
        has_gdp: bool = True,
        journal_gdp: bool = False,
    ):
        self.config = SimpleNamespace(
            dim=dim,
            vocab_size=vocab_size,
            blocks=[(0, "M", "E"), (1, "*", "E")] if has_gdp else [(0, "*", "E")],
            key_dim=128 if journal_gdp else 32,
            value_dim=64 if journal_gdp else 16,
            kernel=4,
            norm_eps=1e-5,
            decay_floor=None,
            max_position_embeddings=512,
            mtp_layers=1,
            mtp_depth=mtp_depth,
            image_token_id=None,
        )
        self.cache = None
        self.fd = None
        self.stats = None
        self.next_token_fn = next_token_fn
        self.mtp_next_fn = mtp_next_fn or next_token_fn

        # Orthogonal one-hot-like encoding in first scalar channel so hidden state encodes exact token ID + step.
        rt = self

        class _Target:
            def __init__(self):
                self.c = rt.config
                self.packed = {}
                self.weights = {}
                self.repacked = {}
                self.tables = {}
                self.run_calls = 0

            def run(self, x: mx.array, state: ModelState) -> mx.array:
                self.run_calls += 1
                b, t, d = x.shape
                hist = list(state.cache.get("seq", ()))
                toks = [int(round(float(x[0, s, 0].item()))) for s in range(t)]
                outs = []
                journal_hist = []
                for tok in toks:
                    hist.append(tok)
                    nxt = rt.next_token_fn(hist)
                    vec = np.zeros((1, 1, d), dtype=np.float32)
                    vec[0, 0, 0] = float(nxt)
                    outs.append(mx.array(vec, dtype=mx.bfloat16))
                    journal_hist.append(tuple(hist))
                state.cache["seq"] = tuple(hist)
                if state.journal is not None and journal_gdp and t <= 4:
                    state.journal["seq"] = journal_hist
                state.position += t
                return mx.concatenate(outs, axis=1)

        class _MTP:
            def __init__(self):
                self.step_calls = 0

            def draft_step(self, embeddings: mx.array, hidden: mx.array, state: ModelState) -> mx.array:
                self.step_calls += 1
                b, t, d = embeddings.shape
                hist = list(state.cache.get("dseq", ()))[: state.position]
                outs = []
                for s in range(t):
                    tok = int(round(float(embeddings[0, s, 0].item())))
                    hist.append(tok)
                    nxt = rt.mtp_next_fn(hist, int(round(float(hidden[0, s, 0].item()))))
                    vec = np.zeros((1, 1, d), dtype=np.float32)
                    vec[0, 0, 0] = float(nxt)
                    outs.append(mx.array(vec, dtype=mx.bfloat16))
                state.cache["dseq"] = tuple(hist)
                state.position += t
                return mx.concatenate(outs, axis=1)

        self.target = _Target()
        self.mtp = _MTP()

    def embed(self, ids) -> mx.array:
        arr = np.asarray(ids, dtype=np.int64)
        out = np.zeros((*arr.shape, self.config.dim), dtype=np.float32)
        out[..., 0] = arr.astype(np.float32)
        return mx.array(out, dtype=mx.bfloat16)

    def logits(self, hidden: mx.array) -> mx.array:
        # Peak logits strongly at the target token encoded in hidden[..., 0].
        b, t, _ = hidden.shape
        v = self.config.vocab_size
        out = np.full((b, t, v), -10.0, dtype=np.float32)
        for bi in range(b):
            for ti in range(t):
                tid = int(round(float(hidden[bi, ti, 0].item()))) % v
                out[bi, ti, tid] = 10.0
        return mx.array(out, dtype=mx.float32)


def _serial_greedy(runtime, prompt: list[int], max_tokens: int, *, eos_id: int | None = None) -> list[int]:
    """Reference serial greedy decode (speculative=False, use_prompt_lookup=False)."""
    return list(
        generate_optimized(
            runtime,
            prompt,
            max_tokens,
            eos_id=eos_id,
            temp=0.0,
            speculative=False,
            use_prompt_lookup=False,
        )
    )


@pytest.mark.parametrize("shape", [(256,), (4, 256), (2, 16384)])
@pytest.mark.parametrize(
    "temp,min_p,top_p,top_k",
    [
        (0.7, 0.005, 1.0, 0),
        (0.7, 0.005, 0.95, 0),
        (0.4, 0.05, 0.85, 0),
        (1.2, 0.0, 0.9, 0),
        (0.8, 0.005, 0.95, 32),
        (0.8, 0.05, 0.8, 16),
        (0.6, 0.0, 1.0, 1),
        (0.7, 1.0, 0.95, 0),
    ],
)
def test_nano_probabilities_exact_parity(shape, temp, min_p, top_p, top_k):
    mx.random.seed(100 + shape[-1] + top_k)
    logits = mx.random.normal(shape, dtype=mx.float32) * 2.5
    # Add a few peaked tokens so min_p fast path activates on large vocabs.
    peak = mx.zeros(shape, dtype=mx.float32)
    peak = peak.at[..., :4].add(10.0)
    logits = logits + peak
    mx.eval(logits)

    p_ref = ref_probabilities(logits, temp, min_p, top_p, top_k)
    p_dense = nano_probabilities(logits, temp, min_p, top_p, top_k)
    mx.eval(p_ref, p_dense)
    max_err = float(mx.max(mx.abs(p_ref - p_dense)).item())
    assert max_err < 1e-6

    idx, p_sp = nano_probabilities_sparse(logits, temp, min_p, top_p, top_k)
    rebuilt = mx.put_along_axis(mx.zeros_like(logits), idx, p_sp, axis=-1)
    mx.eval(rebuilt)
    sp_err = float(mx.max(mx.abs(p_ref - rebuilt)).item())
    assert sp_err < 1e-6


def test_greedy_bit_exact_across_depths_shortlist_and_hot_embed(tmp_path):
    rt = _TinyNanoRuntime(tmp_path, vocab_size=128, dim=64, mtp_depth=3, seed=5, journal_gdp=True)
    try:
        prompt = [1, 5, 12, 3, 27, 44, 8, 19, 2, 31]
        max_tokens = 24
        ref = _serial_greedy(rt, prompt, max_tokens)
        assert len(ref) == max_tokens

        # Fixed draft_steps = 1, 2, 3 and auto (None) with full head and shortlist head.
        for steps in (1, 2, 3, None):
            out = list(
                generate_optimized(
                    rt,
                    prompt,
                    max_tokens,
                    temp=0.0,
                    draft_steps=steps,
                    use_prompt_lookup=False,
                    draft_head=DraftHead.from_runtime(rt, shortlist_size=64, repack_shortlist=False),
                )
            )
            assert out == ref, f"Mismatch for draft_steps={steps}"

        # Chained GPU HotEmbedCache covering entire shortlist (zero-sync fast path).
        hot_full = HotEmbedCache(rt.fd, 128, 64, num_rows=64)
        out_chain = list(
            generate_optimized(
                rt,
                prompt,
                max_tokens,
                temp=0.0,
                draft_steps=3,
                use_prompt_lookup=False,
                draft_head=DraftHead.from_runtime(rt, shortlist_size=64),
                hot_embed=hot_full,
            )
        )
        assert out_chain == ref

        # Small HotEmbedCache (num_rows=16 < shortlist=64) forces mid-chain rare-token fallback!
        hot_small = HotEmbedCache(rt.fd, 128, 64, num_rows=16)
        out_fallback = list(
            generate_optimized(
                rt,
                prompt,
                max_tokens,
                temp=0.0,
                draft_steps=3,
                use_prompt_lookup=False,
                draft_head=DraftHead.from_runtime(rt, shortlist_size=64),
                hot_embed=hot_small,
            )
        )
        assert out_fallback == ref

        # Q6-repacked DraftHead shortlist still produces bit-exact greedy output (lossless verification!).
        out_q6_head = list(
            generate_optimized(
                rt,
                prompt,
                max_tokens,
                temp=0.0,
                draft_steps=3,
                use_prompt_lookup=False,
                draft_head=DraftHead.from_runtime(rt, shortlist_size=48, repack_shortlist=True),
                hot_embed=hot_small,
            )
        )
        assert out_q6_head == ref
    finally:
        rt.close()


def test_greedy_bit_exact_when_target_prefers_out_of_shortlist_tokens(tmp_path):
    # Target strongly prefers tokens >= 64 while DraftHead only scores [0..64).
    rt = _TinyNanoRuntime(
        tmp_path,
        vocab_size=128,
        dim=64,
        mtp_depth=3,
        seed=9,
        out_of_shortlist_bias=(64, 4.0),
    )
    try:
        prompt = [3, 7, 11, 22, 95, 101]
        ref = _serial_greedy(rt, prompt, 18)
        assert any(t >= 64 for t in ref), "Test setup should emit out-of-shortlist target tokens"

        hot = HotEmbedCache(rt.fd, 128, 64, num_rows=32)
        head = DraftHead.from_runtime(rt, shortlist_size=64)
        out = list(
            generate_optimized(
                rt,
                prompt,
                18,
                temp=0.0,
                draft_steps=3,
                use_prompt_lookup=True,
                draft_head=head,
                hot_embed=hot,
            )
        )
        assert out == ref
    finally:
        rt.close()


def test_prompt_lookup_long_match_full_and_partial_accept_with_gdp_rollback():
    # Prompt contains a 14-token motif repeated verbatim, followed by a divergence to test
    # BOTH full-block (7-token) lookup acceptance AND partial-block GDP rollback!
    motif = list(range(10, 24))  # 14 tokens: [10..23]
    continuation = [24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
    # Suffix of prompt repeats motif[:12] so after token 22 is emitted, PromptLookup finds 12-token match!
    prompt = [1, 2] + motif + continuation + [99, 98] + motif[:11]

    def target_next(seq: list[int]) -> int:
        # After prefix, emit motif[11:] + continuation[:10] then diverge at step 22 -> 77!
        idx = len(seq) - len(prompt)
        script = motif[11:] + continuation[:8] + [77, 78, 79, 80, 81]
        if 0 <= idx < len(script):
            return script[idx]
        return (seq[-1] * 3 + 7) % 100

    # Make MTP disagree on step 0 so we prove long lookup bypassed MTP with 0 wasted MTP compute!
    def bad_mtp(seq: list[int], _h_tok: int) -> int:
        return 0

    rt_ref = _EchoPatternRuntime(next_token_fn=target_next, mtp_next_fn=bad_mtp, has_gdp=True, journal_gdp=False)
    ref = _serial_greedy(rt_ref, prompt, 18)

    rt_opt = _EchoPatternRuntime(next_token_fn=target_next, mtp_next_fn=bad_mtp, has_gdp=True, journal_gdp=False)
    stats: dict = {}
    out = list(
        generate_optimized(
            rt_opt,
            prompt,
            18,
            temp=0.0,
            use_prompt_lookup=True,
            max_lookup=7,
            stats_out=stats,
        )
    )
    assert out == ref
    assert stats["lookup_checks"] >= 1
    assert stats["lookup_matches"] >= 5

    # Also verify PromptLookup accelerates without MTP (`speculative=False`).
    rt_no_mtp = _EchoPatternRuntime(next_token_fn=target_next, has_gdp=True, journal_gdp=False)
    rt_no_mtp.mtp = None
    stats_no_mtp: dict = {}
    out_no_mtp = list(
        generate_optimized(
            rt_no_mtp,
            prompt,
            18,
            temp=0.0,
            speculative=False,
            use_prompt_lookup=True,
            max_lookup=7,
            stats_out=stats_no_mtp,
        )
    )
    assert out_no_mtp == ref
    assert stats_no_mtp["lookup_checks"] >= 1
    assert stats_no_mtp["lookup_matches"] >= 5


def test_prompt_lookup_short_match_gate_accept_and_reject():
    # Prompt has an 8-token repeated phrase (triggers short_match 5..11, NOT 12-token long match).
    phrase = [40, 41, 42, 43, 44, 45, 46, 47]
    tail = [48, 49, 50, 51, 52, 53, 54, 55]
    prompt = [1, 2, 3] + phrase + tail + [90, 91, 92] + phrase[:7]

    def target_next(seq: list[int]) -> int:
        idx = len(seq) - len(prompt)
        script = [47] + tail + [60, 61, 62]
        if 0 <= idx < len(script):
            return script[idx]
        return 63

    # Case 1: MTP confirms candidate 0 (48) -> short_match_gate ACCEPTS!
    rt_ref = _EchoPatternRuntime(next_token_fn=target_next, has_gdp=True, journal_gdp=True)
    ref = _serial_greedy(rt_ref, prompt, 12)

    rt_acc = _EchoPatternRuntime(
        next_token_fn=target_next,
        mtp_next_fn=lambda seq, h_tok: 48 if seq[-1] == 47 else (h_tok + 1) % 100,
        has_gdp=True,
        journal_gdp=True,
    )
    stats_acc: dict = {}
    out_acc = list(
        generate_optimized(
            rt_acc,
            prompt,
            12,
            temp=0.0,
            use_prompt_lookup=True,
            stats_out=stats_acc,
        )
    )
    assert out_acc == ref
    assert stats_acc["short_lookup_checks"] >= 1
    assert stats_acc["short_lookup_matches"] >= 4

    # Case 2: MTP disagrees with candidate 0 -> short_match_gate REJECTS and reuses step 0 with bit-exact output!
    rt_rej = _EchoPatternRuntime(
        next_token_fn=target_next,
        mtp_next_fn=lambda seq, _h_tok: 5,  # disagrees with 48!
        has_gdp=True,
        journal_gdp=True,
    )
    stats_rej: dict = {}
    out_rej = list(
        generate_optimized(
            rt_rej,
            prompt,
            12,
            temp=0.0,
            use_prompt_lookup=True,
            stats_out=stats_rej,
        )
    )
    assert out_rej == ref
    assert stats_rej["short_lookup_checks"] == 0
    assert stats_rej["mtp_blocks"] >= 1


def test_eos_stopping_and_prompt_cache_parity(tmp_path):
    rt = _TinyNanoRuntime(tmp_path, vocab_size=128, dim=64, mtp_depth=3, seed=31)
    try:
        prompt = [4, 8, 15, 16, 23, 42, 7, 11]
        full = _serial_greedy(rt, prompt, 20)
        eos_tok = full[9]
        first_pos = full.index(eos_tok)
        expected_eos = full[: first_pos + 1]
        assert len(expected_eos) < len(full)

        got_eos = list(
            generate_optimized(
                rt,
                prompt,
                20,
                eos_id=eos_tok,
                temp=0.0,
                draft_steps=3,
                hot_embed=HotEmbedCache(rt.fd, 128, 64, 64),
                draft_head=DraftHead.from_runtime(rt, shortlist_size=64),
            )
        )
        assert got_eos == expected_eos

        # PromptCache stores prefix on call 1 and produces identical output on cache hit (call 2).
        pcache = PromptCache(max_entries=4, max_bytes=64 << 20)
        out1 = list(
            generate_optimized(
                rt,
                prompt,
                14,
                temp=0.0,
                prompt_cache=pcache,
                draft_head=DraftHead.from_runtime(rt, shortlist_size=64),
            )
        )
        assert rt.stats.cached_tokens == 0
        out2 = list(
            generate_optimized(
                rt,
                prompt,
                14,
                temp=0.0,
                prompt_cache=pcache,
                draft_head=DraftHead.from_runtime(rt, shortlist_size=64),
            )
        )
        assert rt.stats.cached_tokens == len(prompt)
        assert out1 == full[:14]
        assert out2 == full[:14]
    finally:
        rt.close()


@pytest.mark.parametrize(
    "mode,top_k,shortlist_size,use_lookup",
    [
        ("subset_out_of_shortlist", 0, 8, False),
        ("sparse_topk_shortlist", 6, 8, False),
        ("dense_full_vocab", 0, 0, False),
        ("deterministic_lookup_dense", 0, 8, True),
        ("deterministic_lookup_sparse", 6, 8, True),
    ],
)
def test_sampled_rejection_distribution_exact_parity(mode, top_k, shortlist_size, use_lookup):
    """Verify exact target distribution under temp>0 with min_p, top_p, top_k, and out-of-shortlist target mass."""
    vocab = 16
    temp, min_p, top_p = 0.85, 0.05, 0.92

    # Position 0 (root) deterministically emits token 2.
    # Position 1 (first speculated token!) has target logits putting ~50% mass on tokens 8..15 (OUTSIDE shortlist 0..7)!
    target_logits_step1 = np.array(
        [1.2, 0.8, 0.1, -0.5, -2.0, -3.0, -3.0, -3.0, 1.4, 1.0, 0.3, -0.4, -2.5, -3.0, -3.0, -3.0],
        dtype=np.float32,
    )
    # Biased draft logits disagreeing with target (and blind to tokens >= 8 when shortlisted!).
    draft_logits_step1 = np.array(
        [0.4, 1.5, 0.9, 0.2, -0.3, -1.0, -2.0, -2.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0],
        dtype=np.float32,
    )

    expected_probs = np.asarray(
        ref_probabilities(mx.array(target_logits_step1), temp, min_p, top_p, top_k),
        dtype=np.float64,
    )
    # Confirm non-trivial probability mass outside shortlist when shortlisted.
    assert expected_probs[8:].sum() > 0.40

    class _DistRuntime:
        def __init__(self):
            self.config = SimpleNamespace(
                dim=vocab,
                vocab_size=vocab,
                blocks=[(0, "*", "E")],
                key_dim=32,
                value_dim=16,
                kernel=4,
                norm_eps=1e-5,
                decay_floor=None,
                max_position_embeddings=128,
                mtp_layers=1,
                mtp_depth=1,
                image_token_id=None,
            )
            self.cache = None
            self.fd = None
            self.stats = None
            # Identity output_weight so DraftHead slices [0..shortlist_size) cleanly!
            eye = mx.eye(vocab, dtype=mx.float32)
            mx.eval(eye)
            self.target = SimpleNamespace(
                c=self.config,
                packed={},
                repacked={},
                tables={},
                weights={"output.weight": eye},
                run=self._target_run,
            )
            self.mtp = SimpleNamespace(draft_step=self._mtp_step)

        def embed(self, ids):
            arr = np.asarray(ids, dtype=np.int64)
            return mx.zeros((*arr.shape, vocab), dtype=mx.float32)

        def _target_run(self, x, state):
            t = x.shape[1]
            rows = []
            for j in range(t):
                pos = state.position + j
                if pos == prompt_len - 1:
                    r = np.full(vocab, -30.0, dtype=np.float32)
                    r[2] = 30.0
                else:
                    r = target_logits_step1
                rows.append(mx.array(r))
            state.position += t
            return mx.stack(rows, axis=0)[None, :, :]

        def _mtp_step(self, embeddings, hidden, state):
            t = embeddings.shape[1]
            state.position += t
            return mx.broadcast_to(mx.array(draft_logits_step1)[None, None, :], (1, t, vocab))

        def logits(self, h):
            return h.astype(mx.float32)

    # For lookup modes, craft prompt so after token 2 is emitted, a 12-token match proposes token 1!
    motif = [3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 3, 2]
    prompt = (motif + [1, 9] + motif[:-1]) if use_lookup else [0, 1, 3]
    prompt_len = len(prompt)

    rt = _DistRuntime()
    head = DraftHead.from_runtime(rt, shortlist_size=shortlist_size)

    # Use max_tokens=3 so remaining=2 after root token 2, forcing real speculative verification on step 1!
    seq_a = list(
        generate_optimized(
            rt,
            prompt,
            3,
            temp=temp,
            min_p=min_p,
            top_p=top_p,
            top_k=top_k,
            seed=12345,
            draft_steps=1,
            use_prompt_lookup=use_lookup,
            draft_head=head,
        )
    )
    seq_b = list(
        generate_optimized(
            rt,
            prompt,
            3,
            temp=temp,
            min_p=min_p,
            top_p=top_p,
            top_k=top_k,
            seed=12345,
            draft_steps=1,
            use_prompt_lookup=use_lookup,
            draft_head=head,
        )
    )
    assert seq_a == seq_b
    assert seq_a[0] == 2

    # Empirical distribution test over 1200 independent trials.
    n_trials = 1200
    counts = Counter()
    lookup_hits = 0
    total_blocks = 0
    for trial in range(n_trials):
        st: dict = {}
        toks = list(
            generate_optimized(
                rt,
                prompt,
                3,
                temp=temp,
                min_p=min_p,
                top_p=top_p,
                top_k=top_k,
                seed=5000 + trial,
                draft_steps=1,
                use_prompt_lookup=use_lookup,
                draft_head=head,
                stats_out=st,
            )
        )
        assert toks[0] == 2
        counts[toks[1]] += 1
        lookup_hits += st["lookup_checks"]
        total_blocks += st["blocks"]

    assert total_blocks >= n_trials
    if use_lookup:
        assert lookup_hits >= n_trials

    empirical = np.array([counts[i] / n_trials for i in range(vocab)], dtype=np.float64)
    # Zero-probability tokens (pruned by top_k / top_p / min_p) must NEVER be sampled!
    for i in range(vocab):
        if expected_probs[i] == 0.0:
            assert counts[i] == 0, f"Sampled pruned token {i} in mode={mode}"
    # Every token's empirical frequency must match exact target probability within ~4 std errors.
    max_diff = float(np.max(np.abs(empirical - expected_probs)))
    assert max_diff < 0.045, f"mode={mode}: max_diff={max_diff:.4f}, emp={empirical}, exp={expected_probs}"
    # Out-of-shortlist total mass must match closely too!
    assert abs(empirical[8:].sum() - expected_probs[8:].sum()) < 0.045


def test_capacity_controller_pacing_and_cancellation(tmp_path):
    rt = _TinyNanoRuntime(tmp_path, vocab_size=128, dim=64, mtp_depth=3, seed=41)
    try:
        prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

        # 1. Pre-cancelled request aborts immediately before running target.
        rt.target.run_calls = 0
        with cancel_scope(lambda: True):
            with pytest.raises(InferenceCancelled):
                list(generate_optimized(rt, prompt, 8, temp=0.0, chunk_size=4))
        assert rt.target.run_calls == 0

        # 2. Mid-prefill cancellation aborts after chunk 1 (out of 3 chunks of size 4).
        rt.target.run_calls = 0
        ctrl = CapacityController(initial=100)
        with ctrl.scope(cancel_check=lambda: rt.target.run_calls >= 1):
            with pytest.raises(InferenceCancelled):
                list(generate_optimized(rt, prompt, 8, temp=0.0, chunk_size=4))
        assert rt.target.run_calls == 1

        # 3. Mid-decode cancellation aborts cleanly after yielding initial tokens.
        yielded = []
        with ctrl.scope(cancel_check=lambda: len(yielded) >= 2):
            with pytest.raises(InferenceCancelled):
                for tok in generate_optimized(rt, prompt, 16, temp=0.0, draft_steps=1, chunk_size=16):
                    yielded.append(tok)
        assert 2 <= len(yielded) < 16

        # 4. CapacityController.pace is called once per prefill chunk and once per decode cycle.
        pace_calls = []

        class _SpyController(CapacityController):
            def pace(self, active_s, *, sync_fn=None, cancel_check=None):
                pace_calls.append(active_s)
                return 0.0

        spy = _SpyController(initial=80)
        with spy.scope():
            out = list(
                generate_optimized(
                    rt,
                    prompt,
                    6,
                    temp=0.0,
                    draft_steps=1,
                    use_prompt_lookup=False,
                    chunk_size=4,
                )
            )
        assert len(out) == 6
        # 3 prefill chunks (12 / 4) + at least 2 decode cycles before reaching 6 tokens.
        assert len(pace_calls) >= 5

        # 5. Controller with `.on_step()` hook is also called once per prefill chunk and decode cycle.
        on_step_calls = 0

        class _OnStepController(CapacityController):
            def on_step(self):
                nonlocal on_step_calls
                on_step_calls += 1

        step_ctrl = _OnStepController(initial=100)
        with step_ctrl.scope():
            out2 = list(
                generate_optimized(
                    rt,
                    prompt,
                    6,
                    temp=0.0,
                    draft_steps=1,
                    use_prompt_lookup=False,
                    chunk_size=4,
                )
            )
        assert out2 == out
        assert on_step_calls >= 5
    finally:
        rt.close()


def test_multistep_sampled_chained_fallback_and_confidence_early_exit(tmp_path):
    rt = _TinyNanoRuntime(tmp_path, vocab_size=128, dim=64, mtp_depth=3, seed=53, journal_gdp=True)
    try:
        prompt = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
        hot_small = HotEmbedCache(rt.fd, 128, 64, num_rows=16)
        head = DraftHead.from_runtime(rt, shortlist_size=64)

        # Multi-step sampled (K=3) with subset verification AND mid-chain HotEmbedCache fallback.
        for top_k in (0, 16):
            st: dict = {}
            out_a = list(
                generate_optimized(
                    rt,
                    prompt,
                    16,
                    temp=0.8,
                    min_p=0.01,
                    top_p=0.95,
                    top_k=top_k,
                    seed=777,
                    draft_steps=3,
                    draft_head=head,
                    hot_embed=hot_small,
                    stats_out=st,
                )
            )
            out_b = list(
                generate_optimized(
                    rt,
                    prompt,
                    16,
                    temp=0.8,
                    min_p=0.01,
                    top_p=0.95,
                    top_k=top_k,
                    seed=777,
                    draft_steps=3,
                    draft_head=head,
                    hot_embed=hot_small,
                )
            )
            assert len(out_a) == 16
            assert out_a == out_b
            assert st["blocks"] >= 1
            assert all(0 <= t < 128 for t in out_a)

        # Per-step sync (hot_embed=None) + auto draft_steps=None triggers DraftConfidencePolicy early exit
        # on low-confidence flat draft distributions while remaining bit-exact on greedy decode!
        ref = _serial_greedy(rt, prompt, 14)
        st_ee: dict = {}
        out_ee = list(
            generate_optimized(
                rt,
                prompt,
                14,
                temp=0.0,
                draft_steps=None,
                use_prompt_lookup=False,
                draft_head=head,
                hot_embed=None,
                stats_out=st_ee,
            )
        )
        assert out_ee == ref
        assert st_ee["mtp_early_exits"] >= 1
    finally:
        rt.close()


def test_deferred_delta_gdp_journal_k15_bit_exact():
    from runtime_mlx.mistral5 import metal_kernels as metal

    mx.random.seed(11)
    b, h = 1, 4
    channels = h * (4 * 128 + 3 * 64)
    conv = mx.random.normal((channels, 4)).astype(mx.bfloat16) * 0.2
    a_log = mx.random.normal((h,)).astype(mx.float32) * 0.5
    dt = mx.random.normal((h,)).astype(mx.float32) * 0.2
    weight = mx.random.normal((h * 64,)).astype(mx.bfloat16)
    window = mx.random.normal((b, 3, channels)).astype(mx.bfloat16) * 0.5
    state = mx.random.normal((b, h, 128, 64)).astype(mx.float32) * 0.1

    for length, adversarial in ((8, False), (16, False), (16, True)):
        q = mx.random.normal((b, length, h * 128)).astype(mx.bfloat16)
        k = mx.random.normal((b, length, h * 3 * 128)).astype(mx.bfloat16)
        v = mx.random.normal((b, length, h * 3 * 64)).astype(mx.bfloat16)
        decay = (
            mx.full((b, length, h), 50.0, mx.bfloat16)
            if adversarial
            else mx.random.normal((b, length, h)).astype(mx.bfloat16)
        )
        beta = (
            mx.full((b, length, h * 3), 30.0, mx.bfloat16)
            if adversarial
            else mx.random.normal((b, length, h * 3)).astype(mx.bfloat16)
        )
        gate = mx.random.normal((b, length, h * 64)).astype(mx.bfloat16)

        ref_out, ref_win, ref_st = metal.gdp_step(
            q, k, v, window, conv, decay, a_log, dt, beta, gate, weight, state, save=True
        )
        out, fwin, fst, wlog, flog, klog, elog = metal.gdp_step_delta(
            q, k, v, window, conv, decay, a_log, dt, beta, gate, weight, state
        )
        mx.eval(ref_out, ref_win, ref_st, out, fwin, fst, wlog, flog, klog, elog)
        assert float(mx.max(mx.abs(ref_out - out)).item()) == 0.0
        assert float(mx.max(mx.abs(ref_win[-1] - fwin)).item()) == 0.0
        assert float(mx.max(mx.abs(ref_st[-1] - fst)).item()) == 0.0
        for count in (1, length // 2, length - 1):
            rep_st = metal.gdp_replay_deltas(state, flog, klog, elog, count)
            rep_win = mx.contiguous(
                mx.concatenate([window, wlog[:count].swapaxes(0, 1)], axis=1)[:, count:]
            )
            mx.eval(rep_st, rep_win)
            assert float(mx.max(mx.abs(ref_st[count - 1] - rep_st)).item()) == 0.0
            assert float(mx.max(mx.abs(ref_win[count - 1] - rep_win)).item()) == 0.0

    # End-to-end K=15 long-copy verification with partial acceptance on EchoPatternRuntime.
    phrase = list(range(10, 50))
    prompt = [1, 2, 3] + phrase + [90, 91] + phrase[:21]

    def target_next(seq: list[int]) -> int:
        idx = len(seq) - len(prompt)
        # Emit token 31 (matches phrase[21]), then 10 exact copy tokens, then diverge!
        script = phrase[21:32] + [88, 89, 87, 86]
        if 0 <= idx < len(script):
            return script[idx]
        return 77

    rt_ref = _EchoPatternRuntime(
        next_token_fn=target_next,
        mtp_next_fn=lambda _seq, _h: 0,
        has_gdp=True,
        journal_gdp=True,
    )
    ref = _serial_greedy(rt_ref, prompt, 15)
    rt_opt = _EchoPatternRuntime(
        next_token_fn=target_next,
        mtp_next_fn=lambda _seq, _h: 0,
        has_gdp=True,
        journal_gdp=True,
    )
    stats: dict = {}
    out = list(
        generate_optimized(
            rt_opt,
            prompt,
            15,
            temp=0.0,
            use_prompt_lookup=True,
            max_lookup=15,
            stats_out=stats,
        )
    )
    assert out == ref
    assert stats["lookup_matches"] >= 10


