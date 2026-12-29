"""The one-layer Qwen4 native multi-token predictor on Apple Silicon."""
from __future__ import annotations

from dataclasses import replace
import ctypes
import os
from pathlib import Path
from uuid import uuid4

import mlx.core as mx

from .codec import is_rtr_fmt, qwen4_drafter_format, read_qwen4_mtp_meta

from ..common.dense_stage import build_fast_luts
from ..common.native_metal import mx_ptr_view
from ..common.repack import RepackedQLinearMLX, repacked_matmul
from .cache import Qwen4CacheMLX, _Qwen4RotaryMLX, _pad_capacity, _write_ring
from .drafter import Qwen4DrafterMLX
from .layers import Qwen4DecoderLayerMLX, Qwen4GatedResidualMLX
from .mapped_moe import load_layer_tensors
from .ops import _steering_linear, qwen4_rms_norm_mx


def _mtp_pre_fc_q_impl(
    tok_emb: mx.array,
    h_wide: mx.array,
    norm_emb: mx.array,
    norm_hid: mx.array,
    wqe: mx.array,
    sce: mx.array,
    bie: mx.array,
    wqh: mx.array,
    sch: mx.array,
    bih: mx.array,
    eps: float,
    hc_count: int,
    hidden_size: int,
    bits: int,
) -> mx.array:
    """Fused MTP pre-FC norms + quantized embedding/hidden projections."""
    hidden = h_wide.reshape(h_wide.shape[0], h_wide.shape[1], hc_count, hidden_size)
    hn = qwen4_rms_norm_mx(hidden, norm_hid, eps)
    en = qwen4_rms_norm_mx(tok_emb, norm_emb, eps)
    pe = repacked_matmul(en, wqe, sce, bie, bits)
    ph = repacked_matmul(hn, wqh, sch, bih, bits)
    return (pe[:, :, None] + ph).reshape(h_wide.shape)


@mx.compile
def _mtp_pre_fc_q8_c(
    tok_emb: mx.array, h_wide: mx.array, norm_emb: mx.array, norm_hid: mx.array,
    wqe: mx.array, sce: mx.array, bie: mx.array, wqh: mx.array, sch: mx.array, bih: mx.array,
    eps: float, hc_count: int, hidden_size: int,
) -> mx.array:
    return _mtp_pre_fc_q_impl(tok_emb, h_wide, norm_emb, norm_hid, wqe, sce, bie, wqh, sch, bih, eps, hc_count, hidden_size, 8)


@mx.compile
def _mtp_pre_fc_q4_c(
    tok_emb: mx.array, h_wide: mx.array, norm_emb: mx.array, norm_hid: mx.array,
    wqe: mx.array, sce: mx.array, bie: mx.array, wqh: mx.array, sch: mx.array, bih: mx.array,
    eps: float, hc_count: int, hidden_size: int,
) -> mx.array:
    return _mtp_pre_fc_q_impl(tok_emb, h_wide, norm_emb, norm_hid, wqe, sce, bie, wqh, sch, bih, eps, hc_count, hidden_size, 4)


@mx.compile
def _mtp_pre_fc_q5_c(
    tok_emb: mx.array, h_wide: mx.array, norm_emb: mx.array, norm_hid: mx.array,
    wqe: mx.array, sce: mx.array, bie: mx.array, wqh: mx.array, sch: mx.array, bih: mx.array,
    eps: float, hc_count: int, hidden_size: int,
) -> mx.array:
    return _mtp_pre_fc_q_impl(tok_emb, h_wide, norm_emb, norm_hid, wqe, sce, bie, wqh, sch, bih, eps, hc_count, hidden_size, 5)


@mx.compile
def _mtp_pre_fc_q6_c(
    tok_emb: mx.array, h_wide: mx.array, norm_emb: mx.array, norm_hid: mx.array,
    wqe: mx.array, sce: mx.array, bie: mx.array, wqh: mx.array, sch: mx.array, bih: mx.array,
    eps: float, hc_count: int, hidden_size: int,
) -> mx.array:
    return _mtp_pre_fc_q_impl(tok_emb, h_wide, norm_emb, norm_hid, wqe, sce, bie, wqh, sch, bih, eps, hc_count, hidden_size, 6)


def _default_mtp_kv_mode(cfg, kv_mode: str | None = None) -> str:
    """Resolve KV cache mode for native MTP (defaults to q8_0 when head_dim supports 32-wide groups)."""
    raw = kv_mode if kv_mode is not None else os.environ.get("LAMQ_QWEN4_MTP_KV", "").strip().lower()
    mode = raw if raw in ("bf16", "q8_0", "q4_0") else "q8_0"
    if mode != "bf16" and (cfg.head_dim % 32) != 0:
        return "bf16"
    return mode


class Qwen4NativeMTPCacheMLX(Qwen4CacheMLX):
    """One full-attention layer. Slot zero holds the second prompt token."""

    def __init__(self, cfg, max_seq=2048, kv_mode: str | None = None, *, mapped_expert_bytes: int = 0):
        super().__init__(cfg, max_seq=max_seq, kv_mode=_default_mtp_kv_mode(cfg, kv_mode))
        self.mapped_expert_bytes = mapped_expert_bytes

    def clear(self):
        super().clear()
        self.last_hidden = None
        self.raw_history = None
        self._streaming = False
        self._anchor = None

    @property
    def seen(self):
        return self.seen_tokens

    def start_streaming(self):
        """After storing the prompt, only the first proposal needs a rewind point."""
        self._streaming = True
        self.raw_history = None
        self._anchor = None

    def mark_anchor(self):
        # _write_ring returns a new array on each append, while native Metal mutates
        # qsa_k_raw[0] in place. Snapshot raw bytes (4-8 KB) in 0.3 us with zero MLX ops!
        ring = self.qsa_k_raw[0]
        if getattr(self, "_native_owned", False):
            v = mx_ptr_view(ring)
            self._anchor = (self.seen, ctypes.string_at(v.ptr, v.nbytes))
            return
        self._anchor = self.seen, ring

    def write_raw_ring(self, li, ring, raw, start):
        # A rewind can land inside any compressed group. Keep its original
        # members and their image/text rotations, even after the ring wraps.
        if not self._streaming:
            if self.raw_history is None:
                self.raw_history = mx.zeros((raw.shape[0], self.cap, raw.shape[2]), dtype=raw.dtype)
            self.raw_history[:, start:start + raw.shape[1]] = raw
        super().write_raw_ring(li, ring, raw, start)

    def ensure_capacity(self, needed, batch_size=None):
        ring = self.qsa_k_raw.get(0)
        if batch_size is not None and ring is not None and ring.shape[0] != batch_size:
            raise ValueError("Native MTP cache batch size changed during inference")
        old_cap = self.cap
        super().ensure_capacity(needed, batch_size)
        if self.cap != old_cap and self.raw_history is not None:
            self.raw_history = _pad_capacity(self.raw_history, 1, self.cap)

    def pending_kv_bytes(self, needed, batch_size=1):
        size = super().pending_kv_bytes(needed, batch_size)
        if self._streaming:
            return size
        raw_width = self.cfg.indexer_head_dim + 2 * int(self.cfg.head_dim * self.cfg.partial_rotary_factor)
        existing = 0 if self.raw_history is None else self.cap
        return size + batch_size * (self._capacity_for(needed) - existing) * raw_width * 2

    def truncate(self, pos: int):
        if not isinstance(pos, int) or not 0 <= pos <= self.seen:
            raise ValueError(f"Cannot truncate native MTP cache from {self.seen} to {pos}")
        if pos == self.seen:
            return
        if self._streaming:
            if self._anchor is None or pos != self._anchor[0]:
                raise ValueError("Streaming MTP can only rewind to the saved draft anchor")
            saved = self._anchor[1]
            self._anchor = None
            was_native = getattr(self, "_native_owned", False)
            if isinstance(saved, bytes):
                ring = self.qsa_k_raw[0]
                if was_native and len(saved) == int(ring.nbytes):
                    v = mx_ptr_view(ring)
                    ctypes.memmove(v.ptr, saved, v.nbytes)
                    self.seen_tokens = pos
                    self.last_hidden = None
                    return
                ring = mx.array(memoryview(saved)).view(ring.dtype).reshape(ring.shape)
                was_native = False
            else:
                ring = saved
        else:
            first = max(0, pos - self.raw_ring)
            ring = mx.zeros_like(self.qsa_k_raw[0])
            if pos:
                ring = _write_ring(ring, self.raw_history[:, first:pos], first)
            was_native = False
        self.qsa_k_raw[0] = ring
        self._native_owned = was_native
        self._alloc_gen += 1
        self.seen_tokens = pos
        if self.live_kv_mode == "e8":
            for lv in self.live_kv.values():
                lv.truncate(pos)
        self.last_hidden = None

    def pending_arrays(self):
        return (
            self.k_cache,
            self.k_scale,
            self.k_bias,
            self.v_cache,
            self.v_scale,
            self.v_bias,
            self.qsa_k_cmp,
            self.qsa_k_raw,
            self.raw_history,
            *(a for lv in self.live_kv.values() for a in lv.pending_arrays()),
        )

    def snapshot_cpu(self, n_tokens=None):
        snap = super().snapshot_cpu(n_tokens)
        snap["raw_history"] = None if self.raw_history is None else mx.array(self.raw_history[:, :self.seen])
        snap["last_hidden"] = self.last_hidden
        mx.eval(snap)
        return snap

    def restore_from_snapshot(self, snap):
        super().restore_from_snapshot(snap)
        self._streaming = False
        self._anchor = None
        raw = snap["raw_history"]
        self.raw_history = None if raw is None else _pad_capacity(raw, 1, self.cap)
        self.last_hidden = snap["last_hidden"]


class Qwen4NativeMTPMLX:
    """Project a shifted token and wide target residual, then predict the following token."""

    needs_wide_hidden = True
    default_draft_steps = 3

    def __init__(self, directory, target):
        directory = Path(directory)
        self.packed_dir = directory
        meta = read_qwen4_mtp_meta(directory, target.config)
        self.config = replace(target.config, num_hidden_layers=1, layer_types=("full_attention",), ple_layer_ids=())
        self._prefix_identity = uuid4().hex
        self.embed = target.embed
        self.lm_head = target.lm_head
        self._target = target
        self._native_checked = False
        self._native_engine = None
        theta = self.config.mtp_rope_theta or self.config.rope_theta
        self.rotary = (target if isinstance(target, _Qwen4RotaryMLX) and theta == self.config.rope_theta
                       else _Qwen4RotaryMLX(self.config, theta))

        luts = mx.load(str(directory / "luts.safetensors"))
        fast_luts = build_fast_luts({k: v.astype(mx.float16) for k, v in luts.items() if is_rtr_fmt(k)})
        packed, mapped = load_layer_tensors(directory / "layer_00_packed.safetensors", meta)
        self._mapped_expert_bytes = mapped.nbytes if mapped is not None else 0
        steering = mx.load(str(directory / "steering.safetensors"))
        # The packer stores BF16 steering rows as FP16 when the conversion is lossless.
        for key, dtype in meta.get("steering_dtypes", {}).items():
            if steering[key].dtype == mx.float16:
                steering[key] = steering[key].astype(getattr(mx, dtype))
        self.norm_embedding = steering["mtp.pre_fc_norm_embedding.weight"]
        self.norm_hidden = steering["mtp.pre_fc_norm_hidden.weight"].reshape(-1, self.config.hidden_size)
        self.fc_embedding = steering["mtp.fc_embedding.weight"]
        self.fc_hidden = steering["mtp.fc_hidden.weight"]
        self._fc_q8: tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array] | None = None
        self._fc_bits: int = 8
        self._kv_idx_q4: RepackedQLinearMLX | None = None
        self.layer = Qwen4DecoderLayerMLX(0, packed, meta, steering, luts, fast_luts, self.config,
                                          prefix="mtp.layers.0", mapped=mapped)
        self.final_mixer = Qwen4GatedResidualMLX("mtp.hyper_connection_mixer", None, None, None, steering,
                                                luts, fast_luts, self.config, use_combine=False)
        # Repack drafter-only dense linears to native MLX Q6 by default (preserves Q8 acceptance
        # length while cutting drafter bandwidth by 25%). Target verification keeps exact P(x) = p(x).
        raw_mtp_bits = os.environ.get("LAMQ_QWEN4_MTP_BITS", "").strip()
        raw_mtp_q4 = os.environ.get("LAMQ_QWEN4_MTP_Q4", "").strip().lower()
        if raw_mtp_bits in ("4", "5", "6", "8"):
            q_bits = int(raw_mtp_bits)
        elif raw_mtp_q4 in ("1", "true", "yes", "on"):
            q_bits = 4
        elif raw_mtp_q4 in ("0", "false", "no", "off"):
            q_bits = 8
        else:
            q_bits = 6
        hc_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_HC", "6"))
        if (
            (q_bits in (4, 5, 6) or hc_bits in (5, 6, 8))
            and mx.default_device() == mx.gpu
            and self.config.hidden_size >= 512
            and (self.config.hidden_size % 64) == 0
        ):
            wqe, sce, bie = mx.quantize(self.fc_embedding.astype(mx.bfloat16), group_size=64, bits=q_bits)
            wqh, sch, bih = mx.quantize(self.fc_hidden.astype(mx.bfloat16), group_size=64, bits=q_bits)
            mx.eval(wqe, sce, bie, wqh, sch, bih)
            self._fc_q8 = (wqe, sce, bie, wqh, sch, bih)
            self._fc_bits = q_bits
            self.fc_embedding = None
            self.fc_hidden = None
            fm = self.final_mixer
            fm_bits = 6 if q_bits == 5 else q_bits
            if fm._down_w.shape[0] >= 256 and fm._down_w.shape[1] >= 256 and (fm._down_w.shape[1] % 64) == 0:
                fm._down_m = int(fm._down_w.shape[0])
                fm._dn_q8 = mx.quantize(fm._down_w.astype(mx.bfloat16), group_size=64, bits=fm_bits)
                fm._up_q8 = mx.quantize(fm._up_w.astype(mx.bfloat16), group_size=64, bits=fm_bits)
                mx.eval(fm._dn_q8, fm._up_q8)
                fm._hc_bits = fm_bits
                fm._fast_q8 = True
                fm._down_w = None
                fm._up_w = None
            if q_bits < 8:
                self._repack_layer_dense_to_bits(q_bits)
        self.kv_mode = _default_mtp_kv_mode(self.config)

    def _repack_layer_dense_to_bits(self, q_bits: int) -> None:
        """Re-quantize MTP-only dense layer weights to Q6_G64/Q4_G64 so the 1-layer drafter stays hot in SLC."""
        lyr = self.layer

        def _req_lin(obj):
            if isinstance(obj, RepackedQLinearMLX) and obj.bits > q_bits and (obj.n % 64) == 0:
                w = mx.dequantize(obj.wq, obj.sc, obj.bi, group_size=64, bits=obj.bits).astype(mx.bfloat16)
                wq, sc, bi = mx.quantize(w, group_size=64, bits=q_bits)
                mx.eval(wq, sc, bi)
                return RepackedQLinearMLX(wq, sc, bi, q_bits, obj.m, obj.n)
            return obj

        for attr in ("q_proj", "o_proj"):
            if hasattr(lyr, attr):
                setattr(lyr, attr, _req_lin(getattr(lyr, attr)))
        for attr in ("shared_gu_fused", "shared_down"):
            if hasattr(lyr.mlp, attr):
                setattr(lyr.mlp, attr, _req_lin(getattr(lyr.mlp, attr)))
        hc_q = 6 if q_bits == 5 else q_bits
        for hc in (lyr.attn_hc, lyr.mlp_hc):
            if getattr(hc, "_fast_q8", False) and getattr(hc, "_hc_bits", 8) > hc_q:
                b = int(hc._hc_bits)
                wd = mx.dequantize(*hc._dn_q8, group_size=64, bits=b).astype(mx.bfloat16)
                wu = mx.dequantize(*hc._up_q8, group_size=64, bits=b).astype(mx.bfloat16)
                hc._dn_q8 = mx.quantize(wd, group_size=64, bits=hc_q)
                hc._up_q8 = mx.quantize(wu, group_size=64, bits=hc_q)
                mx.eval(hc._dn_q8, hc._up_q8)
                hc._hc_bits = hc_q
        kvi = getattr(lyr, "_kv_idx_w", None)
        if kvi is not None and kvi.ndim == 2 and (kvi.shape[1] % 64) == 0:
            wq, sc, bi = mx.quantize(kvi.astype(mx.bfloat16), group_size=64, bits=q_bits)
            mx.eval(wq, sc, bi)
            self._kv_idx_q4 = RepackedQLinearMLX(wq, sc, bi, q_bits, int(kvi.shape[0]), int(kvi.shape[1]))

    def make_cache(self, max_seq=2048, kv_mode: str | None = None):
        return Qwen4NativeMTPCacheMLX(
            self.config, max_seq, kv_mode=kv_mode or self.kv_mode, mapped_expert_bytes=self._mapped_expert_bytes,
        )

    def _get_native_engine(self):
        if not self._native_checked:
            self._native_checked = True
            t_eng = (
                self._target._get_native_drafter_engine()
                if hasattr(self._target, "_get_native_drafter_engine")
                else (self._target._get_native_engine() if hasattr(self._target, "_get_native_engine") else None)
            )
            if t_eng is not None and t_eng.bind_mtp(self):
                self._native_engine = t_eng
        return self._native_engine

    def step(self, tok_emb, h_wide, kv_cache=None, *, logits=True, position=None, position_ids_3d=None,
             rope_delta=None):
        """Return optional draft logits and the wide residual for the next proposal."""
        return self._forward(
            tok_emb, h_wide, kv_cache, logits=logits, position=position,
            position_ids_3d=position_ids_3d, rope_delta=rope_delta,
        )

    def update_cache(self, tok_emb, h_wide, kv_cache, *, position_ids_3d=None):
        """Teacher-force accepted target states without building the unused prediction graph."""
        self._forward(tok_emb, h_wide, kv_cache, position_ids_3d=position_ids_3d, cache_only=True)

    def _forward(self, tok_emb, h_wide, kv_cache, *, logits=False, position=None, position_ids_3d=None,
                 rope_delta=None, cache_only=False):
        cfg = self.config
        if tok_emb.ndim != 3 or tok_emb.shape[-1] != cfg.hidden_size or not tok_emb.shape[1]:
            raise ValueError("Expected token embeddings of shape [batch, length, hidden_size]")
        batch, length, _ = tok_emb.shape
        if h_wide.shape != (batch, length, cfg.hc_count * cfg.hidden_size):
            raise ValueError("Expected matching wide hidden states with one residual per hyper-connection stream")
        if kv_cache is None:
            kv_cache = self.make_cache(length)
        start = kv_cache.seen
        if position is not None and position != start + 1:
            raise ValueError(f"Expected absolute next position {start + 1}, got {position}")
        delta = kv_cache.rope_delta if rope_delta is None else int(rope_delta)
        if (
            batch == 1
            and 1 <= length <= 8
            and position_ids_3d is None
            and kv_cache.live_kv_mode == "off"
            and getattr(kv_cache, "_streaming", True)
        ):
            native_eng = self._get_native_engine()
            if native_eng is not None:
                lm_mode = 0 if cache_only else (1 if logits is True else 0)
                out, h_out, _ = native_eng.mtp_forward(
                    tok_emb, h_wide, kv_cache,
                    rope_delta=delta, cache_only=cache_only, logits_mode=lm_mode,
                )
                if cache_only:
                    return None
                return out, h_out
        cos, sin = self.rotary.angles(start + 1, length, delta, position_ids_3d)
        kv_cache.ensure_capacity(start + length, batch_size=batch)

        if self._fc_q8 is not None:
            fn = (
                _mtp_pre_fc_q4_c if self._fc_bits == 4 else (
                    _mtp_pre_fc_q5_c if self._fc_bits == 5 else (
                        _mtp_pre_fc_q6_c if self._fc_bits == 6 else _mtp_pre_fc_q8_c
                    )
                )
            )
            h_flat = fn(
                tok_emb, h_wide, self.norm_embedding, self.norm_hidden,
                *self._fc_q8, cfg.rms_norm_eps, cfg.hc_count, cfg.hidden_size,
            )
        else:
            hidden = h_wide.reshape(batch, length, cfg.hc_count, cfg.hidden_size)
            hn = qwen4_rms_norm_mx(hidden, self.norm_hidden, cfg.rms_norm_eps)
            en = qwen4_rms_norm_mx(tok_emb, self.norm_embedding, cfg.rms_norm_eps)
            h_flat = (_steering_linear(en, self.fc_embedding)[:, :, None] + _steering_linear(hn, self.fc_hidden)).reshape(h_wide.shape)
        if cache_only:
            x, _, _ = self.layer.attn_hc(h_flat)
            self.layer._run_full_attn_common(
                x, cos, sin, self.rotary.cos_table, self.rotary.sin_table, cache=kv_cache,
                start_pos=start, custom_rope=True, cache_only=True,
            )
        elif logits is not False:
            h, h_norm_carry = self.layer.forward_pass1(
                h_flat, None, cos, sin, self.rotary.cos_table,
                self.rotary.sin_table, kv_cache, start_pos=start, custom_rope=True,
                next_norm_w=self.final_mixer.hc_norm,
            )
            mixed = self.final_mixer(h, h_norm=h_norm_carry)
        else:
            h = self.layer.forward_pass1(
                h_flat, None, cos, sin, self.rotary.cos_table,
                self.rotary.sin_table, kv_cache, start_pos=start, custom_rope=True,
            )
            mixed = None
        kv_cache.seen_tokens = start + length
        kv_cache.rope_delta = delta
        kv_cache.last_hidden = None  # Only the target can supply the next teacher-forced residual.
        if cache_only:
            return None
        return (self.lm_head(mixed) if logits is True else mixed), h


def load_qwen4_drafter_mlx(directory, target):
    directory = Path(directory)
    fmt = qwen4_drafter_format(directory)
    if fmt == "qwen4-mtp-1":
        return Qwen4NativeMTPMLX(directory, target)
    if fmt == "qwen4-dflash2-1":
        from .dflash2 import Qwen4DFlash2MLX

        return Qwen4DFlash2MLX(directory, target)
    if fmt == "qwen4-drafter-nvfp4r-1":
        return Qwen4DrafterMLX(directory)
    raise ValueError(f"Unsupported Qwen4 drafter format {fmt!r}")
