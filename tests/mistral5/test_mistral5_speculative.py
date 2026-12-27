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

            def run(self, x: mx.array, state: ModelState, **_kwargs) -> mx.array:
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


def test_sprint14_multi_match_sais_grafting_and_dinkelbach():
    """Verify query_rev_sa_multi, Mid-Tree SA-IS Grafting, and DinkelbachStoppingPolicy."""
    from runtime_mlx.common.prompt_lookup import PromptLookup
    from runtime_mlx.common.speculative import DinkelbachStoppingPolicy

    # 1. C11 Multi-Match SA-IS (`n >= 4096`) returns 2 distinct continuations + graft works without mutating!
    rng = np.random.default_rng(1414)
    prompt = rng.integers(100, 50000, size=4200, dtype=np.int32).tolist()
    key_sfx = [11, 22, 33, 44, 55, 66]
    # Branch A at pos 500: key_sfx -> [701, 702, 703, 704]
    prompt[500:510] = key_sfx + [701, 702, 703, 704]
    # Branch B at pos 1800: key_sfx -> [801, 802, 803, 804]
    prompt[1800:1810] = key_sfx + [801, 802, 803, 804]
    # Graft target at pos 2600: [31, 32, 33, 34, 999] -> [901, 902, 903]
    prompt[2600:2608] = [31, 32, 33, 34, 999, 901, 902, 903]
    prompt[-len(key_sfx) :] = key_sfx

    lu = PromptLookup(prompt, budget=64)
    multi = lu.propose_multi(limit=4, min_len=3, max_branches=2)
    assert len(multi) == 2
    first_toks = {sp[0] for _, _, sp in multi}
    assert first_toks == {701, 801}
    for mlen, _ep, sp in multi:
        assert mlen == len(key_sfx)
        assert len(sp) == 4

    # Push [31, 32, 33, 34] and graft with extra_tok=999 (must NOT mutate lu length!)
    lu.push([31, 32, 33, 34])
    n_before = len(lu)
    g_len, g_ep, g_span = lu.propose_graft(999, limit=3, min_len=5)
    assert len(lu) == n_before
    assert g_len >= 5 and g_span == [901, 902, 903] and g_ep > 0

    # 2. DinkelbachStoppingPolicy auto-calibrates threshold from verify latency scaling
    pol = DinkelbachStoppingPolicy(base_steps=3, max_steps=7, ctx_len=32768)
    assert pol.tau_chain(1) == pytest.approx(0.48)
    # High-confidence step continues, low-confidence stops early (strictly tighter than legacy 0.20!)
    assert not pol.should_continue_step(1, 0.30, 0.30, remaining=10)
    assert pol.should_continue_step(1, 0.90, 0.90, remaining=10)
    assert pol.should_continue_step(5, 0.96, 0.85, remaining=10)  # extends past old max_steps=5!
    for _ in range(8):
        pol.record_cycle(verify_t=2, emitted=1.8, cycle_ms=110.0, verify_ms=100.0, draft_steps=1, draft_ms=4.0)
        pol.record_cycle(verify_t=4, emitted=2.7, cycle_ms=220.0, verify_ms=200.0, draft_steps=3, draft_ms=12.0)
    tau_cal = pol.tau_chain(2)
    assert 0.34 <= tau_cal <= 0.62

    # Outlier warmup spike (e.g. 90 ms single cold-residency step) must be clamped and not poison _ema_draft_ms.
    pol_out = DinkelbachStoppingPolicy(base_steps=3, max_steps=6, ctx_len=16384, tau_ceil=0.52)
    pol_out.record_cycle(verify_t=4, emitted=3.0, cycle_ms=140.0, verify_ms=50.0, draft_steps=1, draft_ms=90.0)
    assert pol_out._ema_draft_ms < 5.0

    # 3. End-to-end Mid-Tree SA-IS Grafting bit-exactness on EchoPatternRuntime!
    # Prompt has [10, 11, 12, 13, 50, 51, 52, 53, 54], plus a more recent [10, 11, 12, 13, 77]
    # so root SAM proposes 77, MTP rejects 77 and drafts d_1=50 -> graft finds [10,11,12,13,50] -> grafts [51,52,53]!
    p_graft = [1, 2, 10, 11, 12, 13, 50, 51, 52, 53, 54, 80, 10, 11, 12, 13, 77, 81, 10, 11, 12]

    def target_graft(seq: list[int]) -> int:
        idx = len(seq) - len(p_graft)
        script = [13, 50, 51, 52, 53, 54, 60, 61, 62]
        return script[idx] if 0 <= idx < len(script) else 63

    rt_ref = _EchoPatternRuntime(next_token_fn=target_graft, has_gdp=True, journal_gdp=True)
    ref_g = _serial_greedy(rt_ref, p_graft, 9)
    rt_g = _EchoPatternRuntime(
        next_token_fn=target_graft,
        mtp_next_fn=lambda seq, _h: 50 if seq[-1] == 13 else 7,
        has_gdp=True,
        journal_gdp=True,
    )
    st_g: dict = {}
    out_g = list(generate_optimized(rt_g, p_graft, 9, temp=0.0, use_prompt_lookup=True, stats_out=st_g))
    assert out_g == ref_g
    assert st_g["graft_checks"] >= 1
    assert st_g["graft_matches"] >= 2


def test_sprint15_gdp_tree_step_delta_and_path_replay_exact():
    """Verify DFS branching-state GDP kernel and path replay are bit-exact on ALL 10 paths of a depth-4 tree."""
    from runtime_mlx.common.speculative import build_dfs_tree

    # 10-node, 3-branch-point, depth-4 tree exercising stack depth 2 (push, peek, pop, 3-way fork):
    #   root(0) -> [10 -> 11 -> 12, 10 -> 13, 20 -> 21, 30 -> 31, 40]
    tree = build_dfs_tree(
        0,
        [
            [10, 11, 12],
            [10, 13],
            [20, 21],
            [30, 31],
            [40],
        ],
    )
    assert tree.size == 10
    assert tree.max_stack == 2

    b, t, h = 1, tree.size, 4
    k_dim, v_dim = 128, 64
    ch = h * (4 * k_dim + 3 * v_dim)
    mx.random.seed(1501)
    q = (mx.random.normal((b, t, h * k_dim)) * 0.25).astype(mx.bfloat16)
    k = (mx.random.normal((b, t, h * 3 * k_dim)) * 0.25).astype(mx.bfloat16)
    v = (mx.random.normal((b, t, h * 3 * v_dim)) * 0.25).astype(mx.bfloat16)
    win0 = (mx.random.normal((b, 3, ch)) * 0.2).astype(mx.bfloat16)
    conv = (mx.random.normal((ch, 4)) * 0.25).astype(mx.bfloat16)
    decay = (mx.random.normal((b, t, h)) * 0.5).astype(mx.bfloat16)
    a_log = (mx.random.normal((h,)) * 0.3 - 1.0).astype(mx.float32)
    dt = (mx.random.normal((h,)) * 0.2).astype(mx.float32)
    beta = (mx.random.normal((b, t, h * 3)) * 0.5).astype(mx.bfloat16)
    gate = (mx.random.normal((b, t, h * v_dim)) * 0.3).astype(mx.bfloat16)
    weight = (mx.ones((h * v_dim,)) + mx.random.normal((h * v_dim,)) * 0.1).astype(mx.bfloat16)
    st0 = (mx.random.normal((b, h, k_dim, v_dim)) * 0.1).astype(mx.float32)

    out_tree, wlog, flog, klog, elog = metal.gdp_tree_step_delta(
        q,
        k,
        v,
        win0,
        conv,
        decay,
        a_log,
        dt,
        beta,
        gate,
        weight,
        st0,
        mx.array(tree.parents, mx.int8),
        mx.array(tree.child_counts, mx.uint8),
        max_stack=tree.max_stack,
    )
    mx.eval(out_tree, wlog, flog, klog, elog)

    # Every single one of the 10 root-to-node paths must match sequential linear `gdp_step` bit-for-bit!
    for node in range(tree.size):
        path = tree.path_to(node)
        p_mx = mx.array(path, mx.int32)
        c = len(path)
        out_seq, win_seq, st_seq = metal.gdp_step(
            q[:, p_mx],
            k[:, p_mx],
            v[:, p_mx],
            win0,
            conv,
            decay[:, p_mx],
            a_log,
            dt,
            beta[:, p_mx],
            gate[:, p_mx],
            weight,
            st0,
            save=False,
        )
        st_rep = metal.gdp_replay_deltas_path(st0, flog, klog, elog, p_mx)
        win_rep = mx.contiguous(
            mx.concatenate([win0, wlog[p_mx].swapaxes(0, 1)], axis=1)[:, c:]
        )
        mx.eval(out_seq, win_seq, st_seq, st_rep, win_rep)
        out_diff = float(mx.max(mx.abs(out_tree[:, node].astype(mx.float32) - out_seq[:, -1].astype(mx.float32))).item())
        win_diff = float(mx.max(mx.abs(win_rep.astype(mx.float32) - win_seq.astype(mx.float32))).item())
        st_diff = float(mx.max(mx.abs(st_rep - st_seq)).item())
        assert out_diff == 0.0, f"node {node} path {path}: out_diff={out_diff}"
        assert win_diff == 0.0, f"node {node} path {path}: win_diff={win_diff}"
        assert st_diff <= 1e-6, f"node {node} path {path}: st_diff={st_diff}"


def test_sprint15_tree_indexer_mqa_and_live_kv_compaction_exact():
    """Verify tree-masked dense MQA, sparse top-2048 indexer + MQA, LiveSympQE8KV zerosync, and DSA compaction."""
    from runtime_mlx.common.speculative import build_dfs_tree
    from runtime_mlx.mistral5.live_kv import LiveSympQE8KV
    from runtime_mlx.mistral5.model import compact_dsa_tree_path

    # 7-node 2-branch tree: 0 -> [1 -> 2 -> 3] and 0 -> [4 -> 5 -> 6]
    tree = build_dfs_tree(0, [[11, 12, 13], [21, 22, 23]])
    assert tree.size == 7
    tm_mx = mx.array(tree.tree_mask, dtype=mx.uint16)

    # 1. Dense tree attention (`pos = 64 < 2048`) vs exact sequential path attention
    mx.random.seed(1502)
    pos_d = 64
    t_sz = tree.size
    q_d = (mx.random.normal((1, t_sz, 16, 256)) * 0.25).astype(mx.bfloat16)
    k_pre = (mx.random.normal((1, pos_d + t_sz, 256)) * 0.25).astype(mx.bfloat16)
    v_pre = (mx.random.normal((1, pos_d + t_sz, 256)) * 0.25).astype(mx.bfloat16)
    k_fp8 = metal.pack_fp8(k_pre, 128)
    v_fp8 = metal.pack_fp8(v_pre, 128)
    out_dense_tree = metal.sparse_mqa(q_d, k_fp8, v_fp8, pos_d, None, None, tree_mask=tm_mx)
    mx.eval(out_dense_tree)

    for node in range(t_sz):
        path = tree.path_to(node)
        p_mx = mx.array(path, mx.int32)
        k_seq = mx.concatenate([k_pre[:, :pos_d], k_pre[:, pos_d + p_mx]], axis=1)
        v_seq = mx.concatenate([v_pre[:, :pos_d], v_pre[:, pos_d + p_mx]], axis=1)
        out_seq = metal.sparse_mqa(
            q_d[:, node : node + 1],
            metal.pack_fp8(k_seq, 128),
            metal.pack_fp8(v_seq, 128),
            pos_d + len(path) - 1,
            None,
            None,
        )
        mx.eval(out_seq)
        diff = float(mx.max(mx.abs(out_dense_tree[:, node : node + 1].astype(mx.float32) - out_seq.astype(mx.float32))).item())
        assert diff <= 2e-2, f"dense tree node {node} path {path}: diff={diff}"

    # 2. Sparse top-2048 indexer (`pos = 4096 >= 2048`) + LiveSympQE8KV zerosync tree parity!
    pos_s = 4096
    iq = (mx.random.normal((1, t_sz, 4, 128)) * 0.4).astype(mx.bfloat16)
    ik_all = (mx.random.normal((1, pos_s + t_sz, 128)) * 0.4).astype(mx.bfloat16)
    # Give non-ancestor siblings huge indexer keys so any mask leak would immediately enter top-2048!
    ik_np = np.asarray(ik_all.astype(mx.float32)).copy()
    ik_np[0, pos_s : pos_s + t_sz] *= 15.0
    ik_all = mx.array(ik_np, dtype=mx.bfloat16)
    ik_fp8 = metal.pack_fp8(ik_all, 128)
    iw = mx.ones((1, t_sz, 4), dtype=mx.float32) * 0.25
    cur_s = mx.array([pos_s], dtype=mx.uint32)
    sel_tree = metal.index_topk(iq, ik_fp8, iw, pos_s, 2048, cursor=cur_s, tree_mask=tm_mx)
    mx.eval(sel_tree)
    sel_np = np.asarray(sel_tree, dtype=np.uint32)

    for node in range(t_sz):
        mask_n = tree.tree_mask[node]
        forbidden = {pos_s + c for c in range(t_sz) if not ((mask_n >> c) & 1)}
        chosen = set(sel_np[0, node].tolist())
        assert chosen.isdisjoint(forbidden), f"node {node} leaked forbidden sibling(s): {chosen & forbidden}"

    # Verify LiveSympQE8KV `sparse_mqa_zerosync` matches per-path sequential MQA on the sparse tree!
    k_long = (mx.random.normal((1, pos_s + t_sz, 256)) * 0.25).astype(mx.bfloat16)
    v_long = (mx.random.normal((1, pos_s + t_sz, 256)) * 0.25).astype(mx.bfloat16)
    kl_c, kl_s = metal.pack_fp8(k_long, 128)
    vl_c, vl_s = metal.pack_fp8(v_long, 128)
    live = LiveSympQE8KV(sk=0.18, sv=0.26)
    live.append_block(kl_c[0, :pos_s], kl_s[0, :pos_s], vl_c[0, :pos_s], vl_s[0, :pos_s], ik_fp8[0][0, :pos_s], ik_fp8[1][0, :pos_s])
    cache_z: dict = {}
    pref = "layers.0.attention."
    live.init_gpu_lru_cache(cache_z, pref)
    tail_k = (kl_c[:, pos_s:], kl_s[:, pos_s:])
    tail_v = (vl_c[:, pos_s:], vl_s[:, pos_s:])
    out_z = live.sparse_mqa_zerosync(
        q_d, tail_k, tail_v, sel_tree, cache_z, pref,
        limit_mx=mx.array([pos_s + t_sz], mx.uint32),
        ik_raw=(ik_fp8[0][0], ik_fp8[1][0]),
    )
    out_ref = live.sparse_mqa_fused(
        q_d, tail_k, tail_v, sel_tree,
        limit=pos_s + t_sz,
        ik_raw=(ik_fp8[0][0], ik_fp8[1][0]),
    )
    mx.eval(out_z, out_ref)
    z_diff = float(mx.max(mx.abs(out_z.astype(mx.float32) - out_ref.astype(mx.float32))).item())
    assert z_diff <= 1.5e-2, f"LiveSympQE8KV tree zerosync vs fused diff={z_diff}"

    # 3. Verify `compact_dsa_tree_path` with `live_kv` offset leaves `.gpu_lru_*` untouched and compacts tail exact!
    st_c = ModelState(
        position=pos_s + t_sz,
        cache={
            pref + "k": mx.pad(tail_k[0], [(0, 0), (0, 16), (0, 0)]),
            pref + "k.scale": mx.pad(tail_k[1], [(0, 0), (0, 16), (0, 0)]),
            pref + "indexer.": mx.pad(ik_fp8[0], [(0, 0), (0, 16), (0, 0)]),
            pref + "indexer..scale": mx.pad(ik_fp8[1], [(0, 0), (0, 16), (0, 0)]),
            **cache_z,
        },
        live_kv={pref: live},
    )
    tags_before = mx.array(st_c.cache[pref + "gpu_lru_tags"])
    sec_path = [0, 4, 5]
    compact_dsa_tree_path(st_c, pos_s, sec_path)
    mx.eval(st_c.cache[pref + "k"], st_c.cache[pref + "indexer."], tags_before)
    assert st_c.position == pos_s + len(sec_path)
    assert mx.array_equal(st_c.cache[pref + "gpu_lru_tags"], tags_before)
    for out_i, src_node in enumerate(sec_path):
        assert mx.array_equal(st_c.cache[pref + "k"][0, out_i], tail_k[0][0, src_node])
        assert mx.array_equal(st_c.cache[pref + "indexer."][0, pos_s + out_i], ik_fp8[0][0, pos_s + src_node])


def test_sprint15_verify_tree_greedy_and_sampled_exact():
    """Verify greedy tree verification and lossless sampled Method A + Method B (including out-of-shortlist mass)."""
    from runtime_mlx.common.speculative import (
        build_dfs_tree,
        verify_tree_greedy,
        verify_tree_sampled,
    )

    # Tree: 0 -> [10 -> 11, 20 -> 21]
    tree = build_dfs_tree(0, [[10, 11], [20, 21]])
    # Tokens: [0, 10, 11, 20, 21] (node 0 children: 1 (tok 10), 3 (tok 20))
    # Secondary branch win: node 0 predicts 20, node 3 predicts 21, node 4 predicts 99
    prod, path = verify_tree_greedy(tree, [20, 5, 6, 21, 99])
    assert prod == [20, 21, 99]
    assert path == [0, 3, 4]

    # Root miss: node 0 predicts 77 (neither 10 nor 20)
    prod_m, path_m = verify_tree_greedy(tree, [77, 11, 8, 21, 9])
    assert prod_m == [77]
    assert path_m == [0]

    # Sampled losslessness (Monte Carlo TV check over V=12 with out-of-shortlist tokens 8..11!):
    # 1-level 2-branch tree: 0 -> [1, 2]
    tree1 = build_dfs_tree(0, [[1], [2]])
    p_root = np.array([0.05, 0.22, 0.18, 0.10, 0.08, 0.07, 0.06, 0.04, 0.08, 0.06, 0.04, 0.02], dtype=np.float64)
    p_root /= p_root.sum()
    p_leaf = np.full(12, 1.0 / 12.0, dtype=np.float64)
    t_probs = np.stack([p_root, p_leaf, p_leaf], axis=0)

    # Method A (Deterministic Top-2) exact distribution of first emitted token == p_root!
    rng_a = np.random.default_rng(1510)
    cnt_a = np.zeros(12, dtype=np.float64)
    n_draws = 30000
    for _ in range(n_draws):
        pr, _ = verify_tree_sampled(tree1, t_probs, node_is_det={0: True}, rng=rng_a)
        cnt_a[pr[0]] += 1.0
    tv_a = 0.5 * float(np.sum(np.abs(cnt_a / n_draws - p_root)))
    assert tv_a < 0.015, f"Method A TV={tv_a:.4f}"

    # Method B (Without-Replacement Sequential Residual with shortlist S={0..7}, zero draft mass on 8..11!)
    q_short = np.array([0.10, 0.35, 0.25, 0.12, 0.08, 0.05, 0.03, 0.02, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rng_b = np.random.default_rng(1511)
    cnt_b = np.zeros(12, dtype=np.float64)
    for _ in range(n_draws):
        # Sample 2 distinct children from q_short without replacement, matching real without-repl tree drafting!
        c1 = int(rng_b.choice(12, p=q_short))
        q2 = q_short.copy()
        q2[c1] = 0.0
        q2 /= q2.sum()
        c2 = int(rng_b.choice(12, p=q2))
        tr_b = build_dfs_tree(0, [[c1], [c2]])
        pr, _ = verify_tree_sampled(
            tr_b, t_probs, draft_q_by_node={0: q_short}, node_is_det={0: False}, rng=rng_b
        )
        cnt_b[pr[0]] += 1.0
    emp_b = cnt_b / n_draws
    tv_b = 0.5 * float(np.sum(np.abs(emp_b - p_root)))
    assert tv_b < 0.015, f"Method B TV={tv_b:.4f}"
    # Out-of-shortlist mass (tokens 8..11) must be 100% preserved!
    oos_err = abs(float(emp_b[8:].sum()) - float(p_root[8:].sum()))
    assert oos_err < 0.012, f"Out-of-shortlist mass error={oos_err:.4f}"


def test_sprint15_end_to_end_tree_generation_bit_exact(monkeypatch):
    """End-to-end bit-exact greedy generation exercising BOTH Depth-1 Forks AND 2-Branch Lookup-MTP Hedge Trees."""
    monkeypatch.setenv("LAMQ_M5_TREE_VERIFY", "1")
    from runtime_mlx.mistral5.model import compact_dsa_tree_path

    # Stateful tree-capable decoder with REAL `gdp_tree_step_delta` + `sparse_mqa(tree_mask=...)`!
    class _TreeRealTargetDecoder:
        supports_tree_verify = True

        def __init__(self, config, seed: int = 155):
            self.c = config
            self.draft = False
            self.packed: dict = {}
            self.tables: dict = {}
            self.weights: dict = {}
            self.repacked: dict = {}
            self.fused: dict = {}
            self.bank = SimpleNamespace(cache=None)
            mx.random.seed(seed)
            d, h, k, v = config.dim, config.linear_heads, config.key_dim, config.value_dim
            ch = h * (4 * k + 3 * v)
            self.wq = (mx.random.normal((h * k, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.wk = (mx.random.normal((h * 3 * k, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.wv = (mx.random.normal((h * 3 * v, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.w_dec = (mx.random.normal((h, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.w_beta = (mx.random.normal((h * 3, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.w_gate = (mx.random.normal((h * v, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.wo_gdp = (mx.random.normal((d, h * v)) * (0.3 / np.sqrt(h * v))).astype(mx.bfloat16)
            self.conv = (mx.random.normal((ch, 4)) * 0.2).astype(mx.bfloat16)
            self.a_log = (mx.random.normal((h,)) * 0.2 - 1.2).astype(mx.float32)
            self.dt = (mx.random.normal((h,)) * 0.1).astype(mx.float32)
            self.o_w = mx.ones((h * v,), dtype=mx.bfloat16)
            self.wq_a = (mx.random.normal((16 * 128, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.wk_a = (mx.random.normal((128, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.wv_a = (mx.random.normal((128, d)) * (0.3 / np.sqrt(d))).astype(mx.bfloat16)
            self.wo_a = (mx.random.normal((d, 16 * 128)) * (0.2 / np.sqrt(16 * 128))).astype(mx.bfloat16)
            mx.eval(
                self.wq, self.wk, self.wv, self.w_dec, self.w_beta, self.w_gate, self.wo_gdp,
                self.conv, self.a_log, self.dt, self.o_w, self.wq_a, self.wk_a, self.wv_a, self.wo_a,
            )

        def run(self, x: mx.array, state: ModelState, **_kwargs) -> mx.array:
            b, t, d = x.shape
            h, k, v = self.c.linear_heads, self.c.key_dim, self.c.value_dim
            ch = h * (4 * k + 3 * v)
            q = x @ self.wq.T
            kp = x @ self.wk.T
            vp = x @ self.wv.T
            dec = x @ self.w_dec.T
            bet = x @ self.w_beta.T
            gat = x @ self.w_gate.T
            win = state.cache.get("layers.0.attention.window")
            if win is None:
                win = mx.zeros((b, 3, ch), x.dtype)
            acc = state.cache.get("layers.0.attention.")
            if acc is None:
                acc = mx.zeros((b, h, k, v), mx.float32)
            if state.tree_meta is not None:
                z, wlog, flog, klog, elog = metal.gdp_tree_step_delta(
                    q, kp, vp, win, self.conv, dec, self.a_log, self.dt, bet, gat, self.o_w, acc,
                    state.tree_meta["parents"], state.tree_meta["child_counts"],
                    max_stack=int(state.tree_meta.get("max_stack", 2)),
                )
                if state.journal is not None:
                    state.journal["layers.0.attention.window"] = ("tree_win_delta", win, wlog)
                    state.journal["layers.0.attention."] = ("tree_delta", acc, flog, klog, elog)
                state.cache["layers.0.attention.window"] = win
                state.cache["layers.0.attention."] = acc
            elif state.journal is not None and t >= 2:
                z, nw, ns, wlog, flog, klog, elog = metal.gdp_step_delta(
                    q, kp, vp, win, self.conv, dec, self.a_log, self.dt, bet, gat, self.o_w, acc
                )
                state.journal["layers.0.attention.window"] = ("win_delta", win, wlog)
                state.journal["layers.0.attention."] = ("delta", acc, flog, klog, elog)
                state.cache["layers.0.attention.window"] = nw
                state.cache["layers.0.attention."] = ns
            else:
                z, nw, ns = metal.gdp_step(
                    q, kp, vp, win, self.conv, dec, self.a_log, self.dt, bet, gat, self.o_w, acc,
                    save=(state.journal is not None),
                )
                if state.journal is not None:
                    state.journal["layers.0.attention.window"] = nw
                    state.journal["layers.0.attention."] = ns
                    nw, ns = nw[-1], ns[-1]
                state.cache["layers.0.attention.window"] = nw
                state.cache["layers.0.attention."] = ns
            h1 = x + (z @ self.wo_gdp.T)

            qa = (h1 @ self.wq_a.T).reshape(b, t, 16, 128)
            ka = state.append("layers.1.attention.k", h1 @ self.wk_a.T, fp8=False)
            va = state.append("layers.1.attention.v", h1 @ self.wv_a.T, fp8=False)
            tm = state.tree_meta["tree_mask"] if state.tree_meta is not None else None
            ya = metal.sparse_mqa(qa, ka, va, state.position, None, None, tree_mask=tm)
            out = h1 + (ya.reshape(b, t, -1) @ self.wo_a.T)
            state.position += t
            return out

    class _SplitProbMTP:
        """MTP drafter whose hidden states produce realistic split top1/top2 logits (~0.52 / ~0.38)."""

        def __init__(self, target_out_w: mx.array, dim: int):
            self.w_out_pinv = mx.array(np.linalg.pinv(np.asarray(target_out_w.astype(mx.float32))), mx.float32)
            self.step_calls = 0

        def draft_step(self, embeddings: mx.array, hidden: mx.array, state: ModelState) -> mx.array:
            self.step_calls += 1
            t = embeddings.shape[1]
            state.append("mtp_layers.0.attention.k", hidden)
            state.position += t
            return hidden

    class _TreeTestRuntime:
        def __init__(self, seed: int = 155, with_mtp: bool = True):
            self.config = SimpleNamespace(
                dim=64,
                vocab_size=64,
                blocks=[(0, "M", "E"), (1, "*", "E")],
                linear_heads=2,
                key_dim=128,
                value_dim=64,
                kernel=4,
                norm_eps=1e-5,
                decay_floor=None,
                max_position_embeddings=512,
                mtp_layers=1,
                mtp_depth=3,
                image_token_id=None,
            )
            mx.random.seed(seed)
            self._emb = (mx.random.normal((64, 64)) * 0.4).astype(mx.bfloat16)
            self._w_out = (mx.random.normal((64, 64)) * 0.5).astype(mx.bfloat16)
            mx.eval(self._emb, self._w_out)
            self.target = _TreeRealTargetDecoder(self.config, seed=seed)
            self.mtp = _SplitProbMTP(self._w_out, 64) if with_mtp else None
            self.cache = None
            self.stats = None
            self._draft_mode = False

        def embed(self, ids) -> mx.array:
            return self._emb[mx.array(np.asarray(ids, dtype=np.int32))]

        def logits(self, hidden: mx.array) -> mx.array:
            # Realistic peaked logits where top-2 split ~52% / 38% to exercise Depth-1 Forks + Hedge Trees!
            base = (hidden.astype(mx.float32) @ self._w_out.astype(mx.float32).T) * 2.5
            # Flatten only the single top gap slightly on MTP hidden queries (not affecting target argmax!)
            top1_idx = mx.argmax(base, axis=-1, keepdims=True)
            top1_val = mx.take_along_axis(base, top1_idx, axis=-1)
            masked = mx.where(
                mx.arange(base.shape[-1])[None, None, :] == top1_idx, -1e9, base
            )
            top2_idx = mx.argmax(masked, axis=-1, keepdims=True)
            top2_val = mx.take_along_axis(base, top2_idx, axis=-1)
            # Bring rank-2 within 0.35 logit of rank-1 (never swapping argmax!) -> p1~0.54, p2~0.38!
            boost = mx.maximum(0.0, (top1_val - 0.35) - top2_val)
            is_top2 = mx.arange(base.shape[-1])[None, None, :] == top2_idx
            return mx.where(is_top2, base + boost, base)

    prompt = [3, 7, 11, 15, 19, 23, 27, 3, 7, 11, 15, 2, 4, 6, 8, 10]
    rt_ref = _TreeTestRuntime(seed=155, with_mtp=False)
    ref_toks = list(
        generate_optimized(
            rt_ref, prompt, 24, temp=0.0, speculative=False, use_prompt_lookup=False
        )
    )
    rt_tree = _TreeTestRuntime(seed=155, with_mtp=True)
    st_tree: dict = {}
    tree_toks = list(
        generate_optimized(
            rt_tree, prompt, 24, temp=0.0, speculative=True, use_prompt_lookup=True, stats_out=st_tree
        )
    )
    assert tree_toks == ref_toks, f"Tree tokens diverged!\nref ={ref_toks}\ntree={tree_toks}"
    assert st_tree["tree_checks"] >= 1, f"Expected tree verification to trigger, stats={st_tree}"


def test_dinkelbach_cold_low_al_storm_guard():
    """Verify cold-storm throttling triggers only under combined heavy cold misses and low acceptance."""
    from runtime_mlx.common.speculative import DinkelbachStoppingPolicy

    # 1. High-AL cold regime (e.g. 256K repetitive/structured output): must NOT choke!
    pol_hi = DinkelbachStoppingPolicy(base_steps=3, max_steps=6, ctx_len=262144, tau_ceil=0.82)
    for _ in range(10):
        pol_hi.record_cycle(
            verify_t=4,
            emitted=3.6,
            cycle_ms=140.0,
            verify_ms=128.0,
            draft_steps=3,
            draft_ms=8.0,
            accepted=3,
            pred_acc=3.1,
            cold_misses=120,
            service_ms=0.80,
        )
    assert not pol_hi._in_cold_low_al_storm
    assert not pol_hi.should_drop_step0(0.40)

    # 2. Heavy cold misses + low acceptance (e.g. 128K cold storm): activates physics cost + drop_step0
    pol_lo = DinkelbachStoppingPolicy(base_steps=3, max_steps=6, ctx_len=131072, tau_ceil=0.82)
    for _ in range(10):
        pol_lo.record_cycle(
            verify_t=3,
            emitted=1.5,
            cycle_ms=120.0,
            verify_ms=110.0,
            draft_steps=2,
            draft_ms=6.0,
            accepted=0,
            pred_acc=1.8,
            cold_misses=110,
            service_ms=0.90,
        )
    assert pol_lo._in_cold_low_al_storm
    assert pol_lo.acceptance_cal < 0.65
    assert pol_lo.marginal_verify_ms(2) is not None and pol_lo.marginal_verify_ms(2) > 10.0
    assert pol_lo.should_drop_step0(0.15)
    assert not pol_lo.should_drop_step0(0.95)

    # 3. Bucket hygiene: update_verify_bucket=False must not pollute _verify_ms_by_t
    n_buckets_before = dict(pol_lo._verify_n_by_t)
    pol_lo.record_cycle(
        verify_t=6,
        emitted=6.0,
        cycle_ms=60.0,
        verify_ms=55.0,
        draft_steps=0,
        draft_ms=0.0,
        update_verify_bucket=False,
    )
    assert pol_lo._verify_n_by_t == n_buckets_before





