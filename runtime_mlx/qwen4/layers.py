"""Qwen4 MLX gated hyper-connection residual and decoder layer (PLE, GDN linear attn, QSA full attn, MoE)."""
from __future__ import annotations

import math
import os
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .codec import (
    ColdExpertBlobStore,
    PLETableReader,
    Qwen4Config,
    compute_qwen4_ngram_ids_np,
)

from ..common.dense_stage import _has_mpp, _u32
from ..common.repack import (
    RepackedQLinearMLX as _RepackedQLinearMLX,
    can_repack_linear_mlx as _can_repack_linear_mlx,
    maybe_repack_fused_mlx as _maybe_repack_fused_mlx,
    maybe_repack_linear_mlx as _maybe_repack_linear_mlx,
    qmm_tile_rows,
    repack_packed_linear_to_mlx_q8 as _repack_packed_linear_to_mlx_q8,
    repacked_matmul,
)
from .cache import Qwen4CacheMLX, _write_ring
from .kernels import (
    _get_q4_gdn_post_k,
    _q4_gdn_pre_dyn_k,
    _q4_gdn_pre_dyn_tiled_k,
    _q4_gdn_pre_k,
    _q4_gdn_pre_tree_k,
    _q4_gdn_step_ab_k,
    _q4_gdn_step_dyn_ab_k,
    _q4_gdn_step_tiled_ab_k,
    _q4_gdn_step_tree_ab_k,
    _q4_hc_combine_norm_k,
    _qsa_attention,
    _qsa_live_kv_attention,
    _qsa_tree_attention,
    _run_q4_gdn_chunk_nax,
    run_q4_hc_nax,
)
from ..common.weight_codecs import bf12_exact_matmul
from .linear import (
    FusedDenseStageMLX,
    PackedQwen4EmbedMLX,
    PackedQwen4LinearMLX,
    PackedQwen4LMHeadMLX,
    _Qwen4DenseStage,
    _default_qwen4_gpu_embed,
    _dense_stage_item,
    _make_packed_linear,
    _maybe_encode_bf12_dense,
    _packed_matvec_mx,
    default_qwen4_prefill_chunk,
)
from .mapped_moe import MappedExperts
from .moe import PackedQwen4MoEMLX, _StreamedMoESide
from .ops import (
    _apply_partial_rope_mx,
    _dense_linear,
    _fa_gate_c,
    _hc_combine_c,
    _hc_inj_c,
    _hc_mix_c,
    _hc_q_body_c,
    _hc_silu_div_c,
    _ple_gate_val_c,
    _shared_swiglu_c,
    _steering_linear,
    moe_route,
    qwen4_rms_norm_gated_mx,
    qwen4_rms_norm_mx,
)


def _paired_prefill(cache: Qwen4CacheMLX | None, length: int) -> bool:
    """Recognise two logical chunks processed in one mapped-expert batch."""
    return length == 2048 and cache is not None and cache.prefill_chunk == 1024


class Qwen4GatedResidualMLX:
    """Multi-stream hyper-connection mixer + block residual injection gate."""

    def __init__(
        self,
        prefix: str,
        layer_idx: int | None,
        layer_tensors: dict[str, mx.array] | None,
        layer_meta: dict[str, Any] | None,
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        use_combine: bool = True,
    ):
        self.hc_count = cfg.hc_count
        self.inv_hc = 1.0 / float(cfg.hc_count)
        self.hidden_size = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        native = prefix.startswith("mtp.")

        def weight(role: str) -> mx.array:
            w = steering[f"{prefix}.{role}.weight"]
            return w if native else w.astype(mx.bfloat16)

        self.hc_norm = weight("hc_norm")
        self.use_combine = use_combine
        self.block_inject = weight("block_inject_weight") if use_combine else None
        self._fast_q8 = False
        self._down_m = 0
        self._dn_q8: tuple[mx.array, mx.array, mx.array] | None = None
        self._up_q8: tuple[mx.array, mx.array, mx.array] | None = None

        if layer_idx is None:
            self._down_w = weight("input_mix_weight_down")
            self._up_w = weight("input_mix_weight_up")
            self.down = lambda x: _steering_linear(x, self._down_w)
            self.up = lambda x: _steering_linear(x, self._up_w)
            return

        sub_base = prefix.split(f"layers.{layer_idx}.")[-1]
        hc_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_HC", "6"))
        self._hc_bits = hc_bits if hc_bits in (4, 5, 6, 8) else 6
        build_stage = hc_bits not in (4, 5, 6, 8)
        dn = _make_packed_linear(
            layer_idx, f"{sub_base}.input_mix_weight_down", layer_tensors, layer_meta, steering, luts, fast_luts,
            build_stage=build_stage,
        )
        up = _make_packed_linear(
            layer_idx, f"{sub_base}.input_mix_weight_up", layer_tensors, layer_meta, steering, luts, fast_luts,
            build_stage=build_stage,
        )
        # Repack real-size (>=256) HC down+inject & up (including rtr5 and native MTP) into native Metal 4 quantized_matmul
        if hc_bits in (4, 5, 6, 8) and _can_repack_linear_mlx(dn) and _can_repack_linear_mlx(up):
            self._down_m = dn.m
            self._dn_q8 = _repack_packed_linear_to_mlx_q8(dn, extra_rows_bf16=self.block_inject, bits=self._hc_bits)
            self._up_q8 = _repack_packed_linear_to_mlx_q8(up, bits=self._hc_bits)
            self._fast_q8 = True
            self.down = None
            self.up = None
        else:
            dn._ensure_stage()
            up._ensure_stage()
            self.down = dn
            self.up = up

    def __call__(self, hyper_input: mx.array, *, h_norm: mx.array | None = None):
        """Mix `hyper_input[B, T, HC*H]` -> `(mixed[B, T, H], hyper_input, inj[B, T, HC])` or `mixed`."""
        if h_norm is None:
            h_norm = qwen4_rms_norm_mx(hyper_input, self.hc_norm, self.eps, group_size=self.hidden_size)
        if self._fast_q8:
            wq_d, sc_d, bi_d = self._dn_q8
            wq_u, sc_u, bi_u = self._up_q8
            b = self._hc_bits
            if self.use_combine:
                # MLX uses a different Q6 reduction order on small batches.
                # Fuse only the large prefill tiles that use the same K traversal.
                rows = h_norm.size // 8192
                if (
                    ((b == 8 and rows >= 128) or (b == 6 and rows >= 1024))
                    and self._down_m == 256
                    and self.hc_count == 4
                    and self.hidden_size == 2048
                    and h_norm.dtype == mx.bfloat16
                    and qmm_tile_rows.get() == 0
                    and mx.default_device() == mx.gpu
                    and _has_mpp()
                    and os.environ.get("LAMQ_QWEN4_NAX_HC", "1") != "0"
                ):
                    mixed, inj = run_q4_hc_nax(h_norm, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u, bits=b)
                    return mixed, hyper_input, inj
                mixed, inj = _hc_q_body_c(
                    h_norm, wq_d, sc_d, bi_d, wq_u, sc_u, bi_u,
                    self._down_m, self.inv_hc, self.hc_count, self.hidden_size, b, qmm_tile_rows.get(),
                )
                return mixed, hyper_input, inj
            dn_all = repacked_matmul(h_norm, wq_d, sc_d, bi_d, b)
            mix_w = _hc_silu_div_c(dn_all[..., : self._down_m], self.inv_hc)
            up_out = repacked_matmul(mix_w, wq_u, sc_u, bi_u, b)
            return _hc_mix_c(up_out, h_norm, self.hc_count, self.hidden_size)
        mix_w = _hc_silu_div_c(self.down(h_norm), self.inv_hc)
        mixed = _hc_mix_c(self.up(mix_w), h_norm, self.hc_count, self.hidden_size)
        if not self.use_combine:
            return mixed
        inj = _hc_inj_c(_steering_linear(h_norm, self.block_inject), self.inv_hc)
        return mixed, hyper_input, inj


class Qwen4DecoderLayerMLX:
    """Single Qwen4 decoder layer combining optional PLE, GDN linear or QSA full attention, and 256-expert MoE."""

    def __init__(
        self,
        layer_idx: int,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        cfg: Qwen4Config,
        ple_reader: PLETableReader | None = None,
        cold_store: ColdExpertBlobStore | None = None,
        *,
        prefix: str | None = None,
        mapped: MappedExperts | None = None,
    ):
        self.layer_idx = layer_idx
        self.cfg = cfg
        self.layer_type = cfg.layer_types[layer_idx]
        pref = prefix or f"model.language_model.layers.{layer_idx}"
        dense_bits = int(os.environ.get("LAMQ_QWEN4_REPACK_DENSE", "5"))

        self.attn_hc = Qwen4GatedResidualMLX(
            f"{pref}.attn_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, use_combine=True,
        )
        self.mlp_hc = Qwen4GatedResidualMLX(
            f"{pref}.mlp_hyper_connection", layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, use_combine=True,
        )
        self.mlp = PackedQwen4MoEMLX(
            layer_idx, layer_tensors, layer_meta, steering, luts, fast_luts, cfg, cold_store=cold_store, prefix=pref,
            mapped=mapped,
        )

        self.has_ple = (layer_idx + 1) in cfg.ple_layer_ids
        if self.has_ple:
            self._init_ple(layer_idx, pref, layer_tensors, layer_meta, steering, luts, fast_luts, ple_reader, dense_bits)

        if self.layer_type == "linear_attention":
            self._init_gdn(layer_idx, pref, layer_tensors, layer_meta, steering, luts, fast_luts, dense_bits)
        else:
            self._init_full_attn(layer_idx, pref, layer_tensors, layer_meta, steering, luts, fast_luts, dense_bits)

    def _init_ple(
        self,
        layer_idx: int,
        pref: str,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        ple_reader: PLETableReader | None,
        dense_bits: int,
    ) -> None:
        assert ple_reader is not None
        self.ple_reader = ple_reader
        self.ple_key_proj = _make_packed_linear(
            layer_idx, "ple.key_proj", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        self.ple_value_proj = _make_packed_linear(
            layer_idx, "ple.value_proj", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        # Only one layer carries PLE (~16M params -> +4MB at Q8), keep Q8 for near-zero error.
        rep_ple_k = _maybe_repack_linear_mlx(self.ple_key_proj, bits=8) if dense_bits in (4, 5, 6, 8) else None
        if rep_ple_k is not None:
            self.ple_key_proj = rep_ple_k
            self.ple_value_proj._ensure_stage()
            kp, vp = self.ple_key_proj, self.ple_value_proj
            self.ple_kv_fused = lambda e, _kp=kp, _vp=vp: (_kp(e), _vp(e))
        else:
            self.ple_kv_fused = FusedDenseStageMLX([self.ple_key_proj, self.ple_value_proj], fast_luts)
        self.ple_norm_key = steering[f"{pref}.ple.norm_key.weight"].astype(mx.bfloat16)
        self.ple_norm_query = steering[f"{pref}.ple.norm_query.weight"].astype(mx.bfloat16)
        self.ple_norm_conv = steering[f"{pref}.ple.norm_conv.weight"].astype(mx.bfloat16)
        self.ple_conv_w = steering[f"{pref}.ple.conv1d.weight"].squeeze(1).T.astype(mx.float32)  # [K, HC*H]
        self.ple_mult = np.array(steering[f"{pref}.ple.ple_embedding.layer_multipliers"], dtype=np.int64)
        self.ple_vsizes = np.array(steering[f"{pref}.ple.ple_embedding.ngram_heads_vocab_sizes"], dtype=np.int64)
        self.ple_offsets = np.array(steering[f"{pref}.ple.ple_embedding.ngram_heads_offsets"], dtype=np.int64)
        self.ple_dilation = self.cfg.ngram_size
        self.ple_state_len = (self.cfg.ple_conv_kernel_size - 1) * self.ple_dilation
        self._ple_inv_sqrt_h = 1.0 / math.sqrt(self.cfg.hidden_size)

    def _init_gdn(
        self,
        layer_idx: int,
        pref: str,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        dense_bits: int,
    ) -> None:
        self.in_proj_qkv = _make_packed_linear(
            layer_idx, "linear_attn.in_proj_qkv", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        self.in_proj_z = _make_packed_linear(
            layer_idx, "linear_attn.in_proj_z", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        self.out_proj = _make_packed_linear(
            layer_idx, "linear_attn.out_proj", layer_tensors, layer_meta, steering, luts, fast_luts,
            build_stage=(dense_bits not in (4, 5, 6, 8)),
        )
        self._qkvz_w: mx.array | None = None
        self._qkvz_split = 0
        can_fuse_qkvz_dense = (
            self.in_proj_qkv.fmt == "fp16"
            and self.in_proj_z.fmt == "fp16"
            and self.in_proj_qkv.lora_A is None
            and self.in_proj_z.lora_A is None
            and self.in_proj_qkv.row_scale is None
            and self.in_proj_z.row_scale is None
            and self.in_proj_qkv.codes.dtype == self.in_proj_z.codes.dtype
        )
        if can_fuse_qkvz_dense:
            qkvz_w = mx.concatenate([self.in_proj_qkv.codes, self.in_proj_z.codes], axis=0)
            qkv_split = self.in_proj_qkv.m
            mx.eval(qkvz_w)
            qkvz_bf12 = _maybe_encode_bf12_dense(qkvz_w)
            self._qkvz_split = qkv_split
            if qkvz_bf12 is not None:
                self._qkvz_w = None
                self._qkvz_bf12 = qkvz_bf12
                del qkvz_w
                self.qkvz_fused = lambda x, _m=qkvz_bf12, _s=qkv_split: (
                    (y := bf12_exact_matmul(x.reshape(-1, x.shape[-1]), _m).astype(x.dtype).reshape(*x.shape[:-1], _m.rows))[..., :_s],
                    y[..., _s:],
                )
            else:
                self._qkvz_w = qkvz_w
                self._qkvz_bf12 = None
                self.qkvz_fused = lambda x, _w=qkvz_w, _s=qkv_split: (
                    (y := _dense_linear(x, _w if _w.dtype == x.dtype else _w.astype(x.dtype)))[..., :_s],
                    y[..., _s:],
                )
            self.in_proj_qkv = None
            self.in_proj_z = None
            if dense_bits in (4, 5, 6, 8):
                rep_out = _maybe_repack_linear_mlx(self.out_proj, bits=dense_bits)
                if rep_out is not None:
                    self.out_proj = rep_out
                else:
                    self.out_proj._ensure_stage()
            if isinstance(self.out_proj, PackedQwen4LinearMLX):
                self.out_proj.try_pack_bf12()
        elif dense_bits in (4, 5, 6, 8):
            rep_qkvz = _maybe_repack_fused_mlx([self.in_proj_qkv, self.in_proj_z], bits=dense_bits)
            if rep_qkvz is not None:
                self.qkvz_fused = rep_qkvz
                self.in_proj_qkv = None
                self.in_proj_z = None
            else:
                self.qkvz_fused = FusedDenseStageMLX([self.in_proj_qkv, self.in_proj_z], fast_luts)
            rep_out = _maybe_repack_linear_mlx(self.out_proj, bits=dense_bits)
            if rep_out is not None:
                self.out_proj = rep_out
            else:
                self.out_proj._ensure_stage()
        else:
            self.qkvz_fused = FusedDenseStageMLX([self.in_proj_qkv, self.in_proj_z], fast_luts)

        dense_eval = [
            lin.codes for lin in (self.in_proj_qkv, self.in_proj_z, self.out_proj)
            if isinstance(lin, PackedQwen4LinearMLX) and lin.fmt == "fp16" and lin.codes is not None
        ]
        if dense_eval:
            mx.eval(*dense_eval)

        in_proj_a = steering[f"{pref}.linear_attn.in_proj_a.weight"].astype(mx.bfloat16)
        in_proj_b = steering[f"{pref}.linear_attn.in_proj_b.weight"].astype(mx.bfloat16)
        self.in_proj_ab = mx.concatenate([in_proj_a, in_proj_b], axis=0)
        self.conv_w = steering[f"{pref}.linear_attn.conv1d.weight"].squeeze(1).T.astype(mx.float32)
        self.A_log = steering[f"{pref}.linear_attn.A_log"].astype(mx.float32)
        self.A_exp_neg = -mx.exp(self.A_log)
        self.dt_bias = steering[f"{pref}.linear_attn.dt_bias"].astype(mx.float32)
        self.gdn_norm_w = steering[f"{pref}.linear_attn.norm.weight"].astype(mx.bfloat16)
        self.gdn_norm_w_f32 = self.gdn_norm_w.astype(mx.float32)
        self.key_dim = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        self.val_dim = self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim
        self._kv_idx_w = None
        self._kv_idx_q8: _RepackedQLinearMLX | None = None
        self._kv_idx_splits = (0, 0)
        self._idx_qk_w = None

    def _init_full_attn(
        self,
        layer_idx: int,
        pref: str,
        layer_tensors: dict[str, mx.array],
        layer_meta: dict[str, Any],
        steering: dict[str, mx.array],
        luts: dict[str, mx.array],
        fast_luts: dict[str, mx.array],
        dense_bits: int,
    ) -> None:
        self.q_proj = _make_packed_linear(
            layer_idx, "self_attn.q_proj", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        self.o_proj = _make_packed_linear(
            layer_idx, "self_attn.o_proj", layer_tensors, layer_meta, steering, luts, fast_luts,
            build_stage=(dense_bits not in (4, 5, 6, 8)),
        )
        if dense_bits in (4, 5, 6, 8):
            rep_q = _maybe_repack_linear_mlx(self.q_proj, bits=dense_bits)
            if rep_q is not None:
                self.q_proj = rep_q
            rep_o = _maybe_repack_linear_mlx(self.o_proj, bits=dense_bits)
            if rep_o is not None:
                self.o_proj = rep_o
            else:
                self.o_proj._ensure_stage()

        native = pref.startswith("mtp.")

        def attn_weight(role: str) -> mx.array:
            w = steering[f"{pref}.self_attn.{role}.weight"]
            return w if native else w.astype(mx.bfloat16)

        self.q_norm = attn_weight("q_norm")
        self.k_norm = attn_weight("k_norm")
        idx_qk_w = attn_weight("indexer.index_qk_proj")
        self.idx_q_norm = attn_weight("indexer.q_layernorm")
        self.idx_k_norm = attn_weight("indexer.k_layernorm")
        self._kv_idx_w: mx.array | None = None
        self._kv_idx_q8: _RepackedQLinearMLX | None = None
        self._kv_idx_splits: tuple[int, int] = (0, 0)
        self._idx_qk_w: mx.array | None = idx_qk_w

        if native:
            # The native MTP packer leaves both K and V in steering at source precision.
            k_weight, v_weight = attn_weight("k_proj"), attn_weight("v_proj")
            if isinstance(self.q_proj, PackedQwen4LinearMLX):
                self.q_proj._ensure_stage()
            if k_weight.dtype == v_weight.dtype == idx_qk_w.dtype:
                self._kv_idx_w = mx.concatenate([k_weight, v_weight, idx_qk_w], axis=0)
                self._kv_idx_splits = (int(k_weight.shape[0]), int(k_weight.shape[0] + v_weight.shape[0]))
                mx.eval(self._kv_idx_w)
                self._idx_qk_w = None
                self.qkv_fused = None
            else:
                q_proj = self.q_proj
                self.qkv_fused = lambda x: (q_proj(x), _steering_linear(x, k_weight), _steering_linear(x, v_weight))
            return

        self.k_proj = _make_packed_linear(
            layer_idx, "self_attn.k_proj", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        self.v_proj = _make_packed_linear(
            layer_idx, "self_attn.v_proj", layer_tensors, layer_meta, steering, luts, fast_luts, build_stage=False,
        )
        can_fuse_kv_idx = (
            self.k_proj.fmt == "fp16"
            and self.v_proj.fmt == "fp16"
            and self.k_proj.lora_A is None
            and self.v_proj.lora_A is None
            and self.k_proj.row_scale is None
            and self.v_proj.row_scale is None
            and self.k_proj.codes.dtype == idx_qk_w.dtype
            and self.v_proj.codes.dtype == idx_qk_w.dtype
        )
        if can_fuse_kv_idx:
            if isinstance(self.q_proj, PackedQwen4LinearMLX):
                self.q_proj._ensure_stage()
            kv_idx_w = mx.concatenate([self.k_proj.codes, self.v_proj.codes, idx_qk_w], axis=0)
            self._kv_idx_splits = (self.k_proj.m, self.k_proj.m + self.v_proj.m)
            repack_kvidx = os.environ.get("LAMQ_QWEN4_REPACK_KVIDX", "1").strip().lower() not in ("0", "false", "no", "off")
            if repack_kvidx and int(kv_idx_w.shape[0]) >= 1024 and int(kv_idx_w.shape[1]) >= 1024 and (int(kv_idx_w.shape[1]) % 64) == 0:
                wq, sc, bi = mx.quantize(kv_idx_w.astype(mx.bfloat16), group_size=64, bits=8)
                mx.eval(wq, sc, bi)
                self._kv_idx_q8 = _RepackedQLinearMLX(wq, sc, bi, 8, int(kv_idx_w.shape[0]), int(kv_idx_w.shape[1]))
                self._kv_idx_w = None
                del kv_idx_w
            else:
                self._kv_idx_w = kv_idx_w
                mx.eval(self._kv_idx_w)
            self._idx_qk_w = None
            self.k_proj = None
            self.v_proj = None
            self.qkv_fused = None
        elif isinstance(self.q_proj, _RepackedQLinearMLX):
            self.k_proj._ensure_stage()
            self.v_proj._ensure_stage()
            q_proj, k_proj, v_proj = self.q_proj, self.k_proj, self.v_proj
            self.qkv_fused = lambda x: (q_proj(x), k_proj(x), v_proj(x))
        else:
            self.qkv_fused = FusedDenseStageMLX([self.q_proj, self.k_proj, self.v_proj], fast_luts)

        if isinstance(self.q_proj, PackedQwen4LinearMLX):
            self.q_proj.try_pack_bf12()
        if isinstance(self.o_proj, PackedQwen4LinearMLX):
            self.o_proj.try_pack_bf12()
        dense_eval = [
            lin.codes for lin in (self.q_proj, self.o_proj, getattr(self, "k_proj", None), getattr(self, "v_proj", None))
            if isinstance(lin, PackedQwen4LinearMLX) and lin.fmt == "fp16" and lin.codes is not None
        ]
        if dense_eval:
            mx.eval(*dense_eval)

    @property
    def in_proj_a(self) -> mx.array:
        return self.in_proj_ab[: self.cfg.linear_num_value_heads]

    @property
    def in_proj_b(self) -> mx.array:
        return self.in_proj_ab[self.cfg.linear_num_value_heads :]

    @property
    def idx_qk_w(self) -> mx.array:
        if self._kv_idx_w is not None:
            return self._kv_idx_w[self._kv_idx_splits[1] :]
        assert self._idx_qk_w is not None
        return self._idx_qk_w

    @staticmethod
    def _depthwise_causal_conv1d(
        x_btc: mx.array, w_kc: mx.array, state: mx.array | None, dilation: int
    ) -> tuple[mx.array, mx.array]:
        """Causal depthwise 1D conv + SiLU on `x_btc[B, T, C]` with kernel `w_kc[K, C]`."""
        B, T, C = x_btc.shape
        K = w_kc.shape[0]
        st_len = (K - 1) * dilation
        if state is None:
            state = mx.zeros((B, st_len, C), dtype=x_btc.dtype)
        cat = mx.concatenate([state, x_btc], axis=1)
        new_state = mx.array(cat[:, -st_len:, :])
        cat_f = cat.astype(mx.float32)
        out = mx.zeros((B, T, C), dtype=mx.float32)
        for ki in range(K):
            off = ki * dilation
            out = out + cat_f[:, off : off + T, :] * w_kc[ki][None, None, :]
        return nn.silu(out).astype(x_btc.dtype), new_state

    def read_ple(self, input_ids_np: np.ndarray, prev_ctx: np.ndarray | None):
        """Read and decode n-gram rows on the CPU without mutating the inference cache."""
        B, T = input_ids_np.shape
        ctx_len = self.cfg.ngram_size - 1
        if prev_ctx is None:
            prev_ctx = np.full((B, ctx_len), self.cfg.eos_token_id, dtype=np.int64)
        ng_ids, new_ctx = compute_qwen4_ngram_ids_np(
            input_ids_np, prev_ctx, self.ple_mult, self.ple_vsizes, self.ple_offsets,
            eos_token_id=self.cfg.eos_token_id, ngram_size=self.cfg.ngram_size, heads_per_ngram=self.cfg.heads_per_ngram,
        )
        rows = self.ple_reader.lookup_rows(ng_ids).reshape(B, T, self.cfg.ple_embed_dim)
        return rows, prev_ctx, new_ctx

    def read_ple_single(self, tok_id: int, ctx_arr: np.ndarray) -> np.ndarray:
        """Read and decode one token's PLE row `[1, 1, ple_embed_dim]` given its exact `[1, ctx_len]` context."""
        ids_np = np.array([[int(tok_id)]], dtype=np.int64)
        ng_ids, _ = compute_qwen4_ngram_ids_np(
            ids_np, ctx_arr, self.ple_mult, self.ple_vsizes, self.ple_offsets,
            eos_token_id=self.cfg.eos_token_id, ngram_size=self.cfg.ngram_size, heads_per_ngram=self.cfg.heads_per_ngram,
        )
        return self.ple_reader.lookup_rows(ng_ids).reshape(1, 1, self.cfg.ple_embed_dim)

    def read_ple_with_prefetched(
        self,
        input_ids_np: np.ndarray,
        prev_ctx: np.ndarray | None,
        prefetched: dict[tuple[bytes, int], Any] | None,
        tree_plan: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bit-exact PLE read reusing per-token prefetched futures and batching any remaining positions."""
        if not prefetched or int(input_ids_np.shape[0]) != 1:
            if tree_plan is not None:
                return self.read_ple_tree(input_ids_np, prev_ctx, tree_plan)
            return self.read_ple(input_ids_np, prev_ctx)
        B, T = input_ids_np.shape
        ngram_size = self.cfg.ngram_size
        ctx_len = ngram_size - 1
        eos_id = self.cfg.eos_token_id
        if prev_ctx is None:
            prev_ctx = np.full((1, ctx_len), eos_id, dtype=np.int64)
        ids = np.asarray(input_ids_np, dtype=np.int64)
        # Compute exact per-position context keys and check prefetched futures.
        hits: list[tuple[int, Any]] = []
        misses: list[int] = []
        if tree_plan is None:
            hist = np.concatenate([prev_ctx, ids], axis=1)
            new_ctx = hist[:, -ctx_len:].copy()
            for t in range(T):
                ctx_t = np.ascontiguousarray(hist[:, t : t + ctx_len], dtype=np.int64)
                fut = prefetched.get((ctx_t.tobytes(), int(ids[0, t])))
                if fut is not None:
                    hits.append((t, fut))
                else:
                    misses.append(t)
        else:
            parents: list[int] = tree_plan["parents"]
            new_ctx = prev_ctx
            for u in range(T):
                ctx_u = np.empty((1, ctx_len), dtype=np.int64)
                cur = parents[u]
                for back in range(1, ctx_len + 1):
                    if cur >= 0:
                        ctx_u[0, ctx_len - back] = ids[0, cur]
                        cur = parents[cur]
                    else:
                        hist_off = 1 - (cur + 1)  # cur == -1 -> 1 step before root
                        idx_p = ctx_len - hist_off
                        ctx_u[0, ctx_len - back] = prev_ctx[0, idx_p] if idx_p >= 0 else eos_id
                        cur -= 1
                fut = prefetched.get((ctx_u.tobytes(), int(ids[0, u])))
                if fut is not None:
                    hits.append((u, fut))
                else:
                    misses.append(u)
        if not hits:
            if tree_plan is not None:
                return self.read_ple_tree(input_ids_np, prev_ctx, tree_plan)
            return self.read_ple(input_ids_np, prev_ctx)
        out = np.empty((1, T, self.cfg.ple_embed_dim), dtype=np.float32)
        if misses:
            # Compute exact n-gram IDs for all positions (microseconds) and batch-lookup ONLY missed rows!
            if tree_plan is None:
                ng_all, _ = compute_qwen4_ngram_ids_np(
                    ids, prev_ctx, self.ple_mult, self.ple_vsizes, self.ple_offsets,
                    eos_token_id=eos_id, ngram_size=ngram_size, heads_per_ngram=self.cfg.heads_per_ngram,
                )
            else:
                parents = tree_plan["parents"]
                hpn = self.cfg.heads_per_ngram
                ng_all = np.empty((1, T, ctx_len * hpn), dtype=np.int64)
                mixed = ids * self.ple_mult[0]
                previous = None
                for shift in range(1, ngram_size):
                    earlier = np.empty((1, T), dtype=np.int64)
                    for u in range(T):
                        cur = u
                        rem_hops = shift
                        while rem_hops > 0 and cur >= 0:
                            cur = parents[cur]
                            rem_hops -= 1
                        if cur >= 0:
                            earlier[0, u] = ids[0, cur]
                        else:
                            back = 1 + rem_hops
                            earlier[0, u] = prev_ctx[0, ctx_len - back] if back <= ctx_len else eos_id
                    previous = earlier if previous is None else np.where(previous == eos_id, eos_id, earlier)
                    mixed ^= previous * self.ple_mult[shift]
                    heads = slice((shift - 1) * hpn, shift * hpn)
                    out_h = ng_all[..., heads]
                    np.remainder(mixed[..., None], self.ple_vsizes[heads], out=out_h)
                    out_h += self.ple_offsets[heads]
            miss_rows = self.ple_reader.lookup_rows(ng_all[:, misses, :]).reshape(1, len(misses), self.cfg.ple_embed_dim)
            for k_m, pos in enumerate(misses):
                out[0, pos] = miss_rows[0, k_m]
        for pos, fut in hits:
            out[0, pos] = fut.result()[0, 0]
        return out, prev_ctx, new_ctx

    def read_ple_tree(self, input_ids_np: np.ndarray, prev_ctx: np.ndarray | None, tree_plan: dict[str, Any]):
        """Read and decode exact ancestor n-gram rows on CPU for a DFS-preorder `SpecTree`."""
        B, T = input_ids_np.shape
        assert B == 1
        ngram_size = self.cfg.ngram_size
        ctx_len = ngram_size - 1
        if prev_ctx is None:
            prev_ctx = np.full((1, ctx_len), self.cfg.eos_token_id, dtype=np.int64)
        parents: list[int] = tree_plan["parents"]
        ids = np.asarray(input_ids_np, dtype=np.int64)
        mult = self.ple_mult
        vsizes = self.ple_vsizes
        offsets = self.ple_offsets
        hpn = self.cfg.heads_per_ngram
        eos_id = self.cfg.eos_token_id
        ng_ids = np.empty((1, T, ctx_len * hpn), dtype=np.int64)
        mixed = ids * mult[0]
        previous = None
        for shift in range(1, ngram_size):
            earlier = np.empty((1, T), dtype=np.int64)
            for u in range(T):
                cur = u
                rem_hops = shift
                while rem_hops > 0 and cur >= 0:
                    cur = parents[cur]
                    rem_hops -= 1
                if cur >= 0:
                    earlier[0, u] = ids[0, cur]
                else:
                    # cur == -1 means 1 step before root (prev_ctx[-1]), plus any remaining hops.
                    back = 1 + rem_hops
                    earlier[0, u] = prev_ctx[0, ctx_len - back] if back <= ctx_len else eos_id
            previous = earlier if previous is None else np.where(previous == eos_id, eos_id, earlier)
            mixed ^= previous * mult[shift]
            heads = slice((shift - 1) * hpn, shift * hpn)
            out = ng_ids[..., heads]
            np.remainder(mixed[..., None], vsizes[heads], out=out)
            out += offsets[heads]
        rows = self.ple_reader.lookup_rows(ng_ids).reshape(1, T, self.cfg.ple_embed_dim)
        return rows, prev_ctx, prev_ctx

    def _run_ple(
        self, hidden_states: mx.array, input_ids_np: np.ndarray, cache: Qwen4CacheMLX | None, *,
        record_hist: bool = False, pending=None, tree_plan: dict[str, Any] | None = None,
    ) -> mx.array:
        """Compute the n-gram residual and update the convolution and token history."""
        B, T, _ = hidden_states.shape
        if pending is None:
            prev = cache.ple_ctx.get(self.layer_idx) if cache is not None else None
            if tree_plan is not None:
                emb_np, prev_ctx, new_ctx = self.read_ple_tree(input_ids_np, prev, tree_plan)
            else:
                emb_np, prev_ctx, new_ctx = self.read_ple(input_ids_np, prev)
        else:
            emb_np, prev_ctx, new_ctx = pending.result()
        if cache is not None:
            if tree_plan is not None:
                cache.ple_ctx_hist[self.layer_idx] = (prev_ctx, input_ids_np)
            else:
                cache.ple_ctx[self.layer_idx] = new_ctx
                if record_hist:
                    cache.ple_ctx_hist[self.layer_idx] = np.concatenate([prev_ctx, input_ids_np], axis=1)

        emb = mx.array(emb_np, dtype=hidden_states.dtype)

        k_raw, val = self.ple_kv_fused(emb)
        gv, gv_norm = _ple_gate_val_c(
            k_raw, hidden_states, val,
            self.ple_norm_key, self.ple_norm_query, self.ple_norm_conv,
            self.cfg.rms_norm_eps, self.cfg.hc_count, self.cfg.hidden_size, self._ple_inv_sqrt_h,
        )

        st = cache.ple_conv.get(self.layer_idx) if cache is not None else None
        if tree_plan is not None:
            st_len = self.ple_state_len
            st_init = st if st is not None else mx.zeros((1, st_len, gv_norm.shape[-1]), dtype=gv_norm.dtype)
            if cache is not None:
                cache.ple_conv_hist[self.layer_idx] = (st_init, gv_norm)
            # Exact causal dilated conv along each tree node's ancestor path.
            cat_f = mx.concatenate([st_init, gv_norm], axis=1).astype(mx.float32)  # [1, st_len + T, C]
            K = int(self.ple_conv_w.shape[0])
            dil = self.ple_dilation
            parents: list[int] = tree_plan["parents"]
            out = mx.zeros((1, T, gv_norm.shape[-1]), dtype=mx.float32)
            for ki in range(K):
                steps_back = (K - 1 - ki) * dil
                src_idx = []
                for u in range(T):
                    cur = u
                    rem = steps_back
                    while rem > 0 and cur >= 0:
                        cur = parents[cur]
                        rem -= 1
                    if cur >= 0:
                        src_idx.append(st_len + cur)
                    else:
                        back = 1 + rem
                        src_idx.append(st_len - back)
                out = out + cat_f[:, mx.array(src_idx, dtype=mx.int32), :] * self.ple_conv_w[ki][None, None, :]
            return gv + nn.silu(out).astype(gv_norm.dtype)

        if record_hist and cache is not None and B == 1:
            st_len = self.ple_state_len
            st_init = st if st is not None else mx.zeros((B, st_len, gv_norm.shape[-1]), dtype=gv_norm.dtype)
            cat_full = mx.concatenate([st_init, gv_norm], axis=1)
            cache.ple_conv_hist[self.layer_idx] = [cat_full[:, t + 1 : t + 1 + st_len, :] for t in range(T)]
        conv_out, new_st = self._depthwise_causal_conv1d(gv_norm, self.ple_conv_w, st, dilation=self.ple_dilation)
        if cache is not None:
            cache.ple_conv[self.layer_idx] = new_st
        return gv + conv_out

    def _run_gdn_metal(
        self,
        mixed_qkv: mx.array,
        z_raw: mx.array,
        ab_p: mx.array,
        cache: Qwen4CacheMLX,
        *,
        out_dtype: mx.Dtype,
        record_hist: bool,
        tree_plan: dict[str, Any] | None = None,
    ) -> mx.array:
        """BF16-native three-launch Metal GDN for single-batch decode, verification, tree verify, and prefill."""
        T = mixed_qkv.shape[1]
        CD = mixed_qkv.shape[-1]
        HK = self.cfg.linear_num_key_heads
        HV = self.cfg.linear_num_value_heads
        DK = self.cfg.linear_key_head_dim
        DV = self.cfg.linear_value_head_dim

        c_st = cache.gdn_conv.get(self.layer_idx)
        c_st_in = mx.zeros((3, CD), dtype=mixed_qkv.dtype) if c_st is None else c_st[0]
        S = cache.gdn_rec.get(self.layer_idx)
        S_in = mx.zeros((HV, DV, DK), dtype=mx.float32) if S is None else S[0]
        post_k = _get_q4_gdn_post_k(self.cfg.rms_norm_eps, self.cfg.output_gate_type == "sigmoid")

        if tree_plan is not None and T > 1:
            t_m = _u32(T)
            (x_gdn,) = _q4_gdn_pre_tree_k(
                inputs=[mixed_qkv[0], c_st_in, self.conv_w, tree_plan["gdn_conv_anc_mx"], t_m],
                template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mixed_qkv.dtype)],
                grid=(CD, 1, 1), threadgroup=(DK, 1, 1),
                output_shapes=[(T, CD)], output_dtypes=[mx.float32],
            )
            (y_gdn,) = _q4_gdn_step_tree_ab_k(
                inputs=[
                    x_gdn, ab_p[0], self.A_exp_neg, self.dt_bias, S_in,
                    tree_plan["parents_mx"], tree_plan["child_counts_mx"], t_m,
                ],
                template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV), ("MAX_STACK", tree_plan["max_stack"])],
                grid=(32, DV, HV), threadgroup=(32, 8, 1),
                output_shapes=[(T, HV * DV)], output_dtypes=[mx.float32],
            )
            cache.gdn_conv_hist[self.layer_idx] = (c_st_in, mixed_qkv[0])
            cache.gdn_rec_rollback[self.layer_idx] = (
                S_in, x_gdn, ab_p[0], self.A_exp_neg, self.dt_bias, HK, HV, DK, DV,
            )
            (core_out,) = post_k(
                inputs=[y_gdn.reshape(-1), z_raw[0].reshape(-1), self.gdn_norm_w_f32],
                template=[("DV", DV), ("ACT", out_dtype)],
                grid=(T * HV * DV, 1, 1), threadgroup=(DV, 1, 1),
                output_shapes=[(T * HV * DV,)], output_dtypes=[out_dtype],
            )
            return self.out_proj(core_out.reshape(1, T, HV * DV))

        if T > 1:
            t_m = _u32(T)
            if T > 32:
                tile_t = 32
                x_gdn, c_st_out = _q4_gdn_pre_dyn_tiled_k(
                    inputs=[mixed_qkv[0], c_st_in, self.conv_w, t_m],
                    template=[("CD", CD), ("HK", HK), ("DK", DK), ("TILE_T", tile_t), ("ACT", mixed_qkv.dtype)],
                    grid=(CD, (T + tile_t - 1) // tile_t, 1), threadgroup=(DK, 1, 1),
                    output_shapes=[(T, CD), (3, CD)], output_dtypes=[mx.float32, mixed_qkv.dtype],
                )
            else:
                x_gdn, c_st_out = _q4_gdn_pre_dyn_k(
                    inputs=[mixed_qkv[0], c_st_in, self.conv_w, t_m],
                    template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mixed_qkv.dtype)],
                    grid=(CD, 1, 1), threadgroup=(DK, 1, 1),
                    output_shapes=[(T, CD), (3, CD)], output_dtypes=[mx.float32, mixed_qkv.dtype],
                )
            tiled = T >= 32 and DK == DV == 128
            if (
                T >= 64
                and not record_hist
                and DK == DV == 128
                and (HV % HK) == 0
                and _has_mpp()
                and os.environ.get("LAMQ_QWEN4_NAX_GDN", "1") != "0"
            ):
                y_gdn, S_out = _run_q4_gdn_chunk_nax(
                    x_gdn, ab_p[0], self.A_exp_neg, self.dt_bias, S_in, t_m,
                    T=T, HK=HK, HV=HV,
                )
            else:
                step = _q4_gdn_step_tiled_ab_k if tiled else _q4_gdn_step_dyn_ab_k
                y_gdn, S_out = step(
                    inputs=[x_gdn, ab_p[0], self.A_exp_neg, self.dt_bias, S_in, t_m],
                    template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                    grid=(32, DV // 8 if tiled else DV, HV),
                    threadgroup=(32, 4 if tiled else 8, 1),
                    output_shapes=[(T, HV * DV), (HV, DV, DK)], output_dtypes=[mx.float32, mx.float32],
                )
            if record_hist:
                # The convolution state is just a three-row window into the input.
                # Keep the two sources and reconstruct it only after a rejection.
                cache.gdn_conv_hist[self.layer_idx] = (c_st_in, mixed_qkv[0])
                cache.gdn_rec_rollback[self.layer_idx] = (
                    S_in, x_gdn, ab_p[0], self.A_exp_neg, self.dt_bias, HK, HV, DK, DV,
                )
        else:
            x_gdn, c_st_out = _q4_gdn_pre_k(
                inputs=[mixed_qkv[0, 0], c_st_in, self.conv_w],
                template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", mixed_qkv.dtype)],
                grid=(CD, 1, 1), threadgroup=(DK, 1, 1),
                output_shapes=[(CD,), (3, CD)], output_dtypes=[mx.float32, mixed_qkv.dtype],
            )
            y_gdn, S_out = _q4_gdn_step_ab_k(
                inputs=[x_gdn, ab_p[0, 0], self.A_exp_neg, self.dt_bias, S_in],
                template=[("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)],
                grid=(32, DV, HV), threadgroup=(32, 8, 1),
                output_shapes=[(HV * DV,), (HV, DV, DK)], output_dtypes=[mx.float32, mx.float32],
            )

        (core_out,) = post_k(
            inputs=[y_gdn.reshape(-1), z_raw[0].reshape(-1), self.gdn_norm_w_f32],
            template=[("DV", DV), ("ACT", out_dtype)],
            grid=(T * HV * DV, 1, 1), threadgroup=(DV, 1, 1),
            output_shapes=[(T * HV * DV,)], output_dtypes=[out_dtype],
        )
        cache.gdn_conv[self.layer_idx] = mx.expand_dims(c_st_out, axis=0)
        cache.gdn_rec[self.layer_idx] = mx.expand_dims(S_out, axis=0)
        if T == 1 and record_hist:
            cache.gdn_conv_hist[self.layer_idx] = [cache.gdn_conv[self.layer_idx]]
            cache.gdn_rec_hist[self.layer_idx] = [cache.gdn_rec[self.layer_idx]]
        return self.out_proj(core_out.reshape(1, T, HV * DV))

    def _run_gdn_fallback(
        self,
        mixed_qkv: mx.array,
        z_raw: mx.array,
        ab_p: mx.array,
        cache: Qwen4CacheMLX | None,
        *,
        out_dtype: mx.Dtype,
        record_hist: bool,
        tree_plan: dict[str, Any] | None = None,
    ) -> mx.array:
        """Generic MLX GDN path for batched inputs, CPU execution, or non-standard head shapes."""
        B, T, _ = mixed_qkv.shape
        HK = self.cfg.linear_num_key_heads
        HV = self.cfg.linear_num_value_heads
        DK = self.cfg.linear_key_head_dim
        DV = self.cfg.linear_value_head_dim

        a_p, b_p = ab_p[..., :HV], ab_p[..., HV:]
        z = z_raw.reshape(B, T, HV, DV)
        c_st = cache.gdn_conv.get(self.layer_idx) if cache is not None else None
        st_len = self.cfg.linear_conv_kernel_dim - 1
        st_init = c_st if c_st is not None else mx.zeros((B, st_len, mixed_qkv.shape[-1]), dtype=mixed_qkv.dtype)
        if tree_plan is not None and B == 1:
            if cache is not None:
                cache.gdn_conv_hist[self.layer_idx] = (st_init[0], mixed_qkv[0])
            cat_f = mx.concatenate([st_init, mixed_qkv], axis=1).astype(mx.float32)
            parents: list[int] = tree_plan["parents"]
            out_c = mx.zeros((1, T, mixed_qkv.shape[-1]), dtype=mx.float32)
            K = int(self.conv_w.shape[0])
            for ki in range(K):
                steps_back = K - 1 - ki
                src_idx = []
                for u in range(T):
                    cur = u
                    rem = steps_back
                    while rem > 0 and cur >= 0:
                        cur = parents[cur]
                        rem -= 1
                    src_idx.append(st_len + cur if cur >= 0 else st_len - 1 - rem)
                out_c = out_c + cat_f[:, mx.array(src_idx, dtype=mx.int32), :] * self.conv_w[ki][None, None, :]
            conv_y = nn.silu(out_c).astype(mixed_qkv.dtype)
        else:
            if record_hist and cache is not None and B == 1:
                cat_c = mx.concatenate([st_init, mixed_qkv], axis=1)
                cache.gdn_conv_hist[self.layer_idx] = [cat_c[:, t + 1 : t + 1 + st_len, :] for t in range(T)]
            conv_y, new_c_st = self._depthwise_causal_conv1d(mixed_qkv, self.conv_w, c_st, dilation=1)
            if cache is not None:
                cache.gdn_conv[self.layer_idx] = new_c_st

        q = conv_y[..., : self.key_dim].reshape(B, T, HK, DK)
        k = conv_y[..., self.key_dim : 2 * self.key_dim].reshape(B, T, HK, DK)
        v = conv_y[..., 2 * self.key_dim :].reshape(B, T, HV, DV)

        rep = HV // HK
        if rep > 1:
            q = mx.repeat(q, rep, axis=2)
            k = mx.repeat(k, rep, axis=2)

        qf = q.astype(mx.float32)
        kf = k.astype(mx.float32)
        vf = v.astype(mx.float32)
        qf = qf * mx.rsqrt(mx.sum(qf * qf, axis=-1, keepdims=True) + 1e-6) * (DK**-0.5)
        kf = kf * mx.rsqrt(mx.sum(kf * kf, axis=-1, keepdims=True) + 1e-6)

        beta = mx.sigmoid(b_p.astype(mx.float32))
        g = self.A_exp_neg * nn.softplus(a_p.astype(mx.float32) + self.dt_bias)

        # Shared [B, HV, DV, DK] layout matches Metal _q4_gdn_step_k with zero transpose.
        S = cache.gdn_rec.get(self.layer_idx) if cache is not None else None
        if S is None:
            S = mx.zeros((B, HV, DV, DK), dtype=mx.float32)

        outs = []
        s_hist_fb = []
        if tree_plan is not None and B == 1:
            parents = tree_plan["parents"]
            s_by_node: dict[int, mx.array] = {-1: S}
            for t in range(T):
                S_p = s_by_node[parents[t]]
                qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
                bt, gt = beta[:, t], mx.exp(g[:, t])
                S_n = S_p * gt[:, :, None, None]
                v_pred = mx.matmul(S_n, mx.expand_dims(kt, axis=-1)).squeeze(-1)
                delta = (vt - v_pred) * bt[:, :, None]
                S_n = S_n + delta[:, :, :, None] * kt[:, :, None, :]
                s_by_node[t] = S_n
                s_hist_fb.append(S_n)
                outs.append(mx.matmul(S_n, mx.expand_dims(qt, axis=-1)).squeeze(-1))
            if cache is not None:
                cache.gdn_rec_hist[self.layer_idx] = s_hist_fb
        else:
            for t in range(T):
                qt, kt, vt = qf[:, t], kf[:, t], vf[:, t]
                bt, gt = beta[:, t], mx.exp(g[:, t])
                S = S * gt[:, :, None, None]
                v_pred = mx.matmul(S, mx.expand_dims(kt, axis=-1)).squeeze(-1)  # [B, HV, DV]
                delta = (vt - v_pred) * bt[:, :, None]
                S = S + delta[:, :, :, None] * kt[:, :, None, :]
                if record_hist and cache is not None and B == 1:
                    s_hist_fb.append(S)
                outs.append(mx.matmul(S, mx.expand_dims(qt, axis=-1)).squeeze(-1))
            if record_hist and cache is not None and B == 1:
                cache.gdn_rec_hist[self.layer_idx] = s_hist_fb
            if cache is not None:
                cache.gdn_rec[self.layer_idx] = S

        core = (mx.expand_dims(outs[0], axis=1) if T == 1 else mx.stack(outs, axis=1)).astype(out_dtype)

        core = qwen4_rms_norm_gated_mx(
            core.reshape(-1, DV),
            z.reshape(-1, DV),
            self.gdn_norm_w,
            eps=self.cfg.rms_norm_eps,
            activation=self.cfg.output_gate_type,
        ).reshape(B, T, -1)
        return self.out_proj(core)

    def _run_gdn(
        self, x: mx.array, cache: Qwen4CacheMLX | None, *, record_hist: bool = False, is_gpu: bool | None = None,
        tree_plan: dict[str, Any] | None = None,
    ) -> mx.array:
        """Gated DeltaNet linear attention block on `x[B, T, H]` -> `[B, T, H]`."""
        if is_gpu is None:
            is_gpu = mx.default_device() == mx.gpu
        B, T, _ = x.shape
        mixed_qkv, z_raw = self.qkvz_fused(x)
        if _paired_prefill(cache, T):
            # MLX changes the BF16 accumulation order for this tall, narrow product.
            ab_p = mx.concatenate([part @ self.in_proj_ab.T for part in mx.split(x, 2, axis=1)], axis=1)
        else:
            ab_p = x @ self.in_proj_ab.T

        HK = self.cfg.linear_num_key_heads
        HV = self.cfg.linear_num_value_heads
        DK = self.cfg.linear_key_head_dim
        DV = self.cfg.linear_value_head_dim
        can_metal = (
            B == 1
            and T > 0
            and is_gpu
            and cache is not None
            and self.cfg.linear_conv_kernel_dim == 4
            and DK == DV
            and (DK % 32) == 0
            and (HV % HK) == 0
        )
        if can_metal:
            return self._run_gdn_metal(
                mixed_qkv, z_raw, ab_p, cache, out_dtype=x.dtype, record_hist=record_hist, tree_plan=tree_plan,
            )
        return self._run_gdn_fallback(
            mixed_qkv, z_raw, ab_p, cache, out_dtype=x.dtype, record_hist=record_hist, tree_plan=tree_plan,
        )

    def _update_qsa_indexer(
        self,
        ik: mx.array,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        cache: Qwen4CacheMLX | None,
        *,
        start_pos: int,
        record_hist: bool,
        custom_rope: bool,
    ) -> mx.array | None:
        """Update the raw indexer ring and pooled group keys `[B, G, D_idx]` for QSA sparse attention."""
        B, T, key_dim = ik.shape
        gs = self.cfg.indexer_compress_ratio
        end_pos = start_pos + T
        li = self.layer_idx
        g_lo, g_hi = start_pos // gs, end_pos // gs
        rope_dim = cos.shape[-1]

        ring = cache.qsa_k_raw.get(li) if cache is not None else None
        # A partial group may start in an image and finish in a later text chunk.
        # Keep its original rotation with the raw keys, including through verify rollback.
        with_rope = custom_rope or (ring is not None and ring.shape[-1] != key_dim)
        raw = ik
        if with_rope:
            shape = (B, T, rope_dim)
            raw = mx.concatenate([ik, mx.broadcast_to(cos, shape), mx.broadcast_to(sin, shape)], axis=-1)

        ik_ext = raw
        if cache is not None:
            if ring is None:
                ring = mx.zeros((B, cache.raw_ring, raw.shape[-1]), dtype=raw.dtype)
                cache.qsa_k_cmp[li] = mx.zeros((B, cache.cap // gs, key_dim), dtype=ik.dtype)
            elif with_rope and ring.shape[-1] == key_dim:
                # The caller appended an image to a previously text-only cache.
                extra = mx.zeros((B, cache.raw_ring, 2 * rope_dim), dtype=raw.dtype)
                prior = start_pos % gs
                if prior:
                    first = start_pos - prior
                    p = first + cache.rope_delta
                    rotations = mx.concatenate([cos_table[p : p + prior], sin_table[p : p + prior]], axis=-1)
                    extra = _write_ring(extra, rotations[None], first)
                ring = mx.concatenate([ring, extra], axis=-1)
            if start_pos % gs:
                prev = mx.arange(g_lo * gs, start_pos) % cache.raw_ring
                ik_ext = mx.concatenate([mx.take(ring, prev, axis=1), raw], axis=1)
            if record_hist:
                cache.qsa_raw_hist[li] = (ring, raw)
            cache.write_raw_ring(li, ring, raw, start_pos)

        groups = None
        if g_hi > g_lo:
            n = g_hi - g_lo
            grouped = ik_ext[:, : n * gs].reshape(B, n, gs, raw.shape[-1])
            if with_rope:
                gk = grouped[..., :key_dim]
                group_cos = grouped[:, :, 0, key_dim : key_dim + rope_dim]
                group_sin = grouped[:, :, 0, key_dim + rope_dim :]
            else:
                gk = grouped
                starts = slice(g_lo * gs, g_hi * gs, gs)
                group_cos, group_sin = cos_table[starts][None], sin_table[starts][None]
            pooled = mx.mean(gk.astype(mx.float32), axis=2).astype(ik.dtype)
            pooled = qwen4_rms_norm_mx(pooled, self.idx_k_norm, self.cfg.rms_norm_eps)
            groups = _apply_partial_rope_mx(pooled[:, :, None], None, group_cos, group_sin, axis=2).squeeze(2)
            if cache is not None:
                cache.qsa_k_cmp[li][:, g_lo:g_hi] = groups
        return cache.qsa_k_cmp[li] if cache is not None else groups

    def _run_full_attn_common(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        *,
        cache: Qwen4CacheMLX | None,
        start_pos: int,
        record_hist: bool = False,
        custom_rope: bool = False,
        cache_only: bool = False,
        tree_plan: dict[str, Any] | None = None,
    ) -> mx.array | None:
        """Full QSA sparse/dense attention block on `x[B, T, H]` -> `[B, T, H]`."""
        B, T, _ = x.shape
        if self._kv_idx_q8 is not None:
            q_raw = None if cache_only else self.q_proj(x)
            kv_idx = self._kv_idx_q8(x)
            s0, s1 = self._kv_idx_splits
            k_raw, v_raw, iqk = kv_idx[..., :s0], kv_idx[..., s0:s1], kv_idx[..., s1:]
        elif self._kv_idx_w is not None:
            q_raw = None if cache_only else self.q_proj(x)
            kv_idx = _steering_linear(x, self._kv_idx_w)
            s0, s1 = self._kv_idx_splits
            k_raw, v_raw, iqk = kv_idx[..., :s0], kv_idx[..., s0:s1], kv_idx[..., s1:]
        else:
            q_raw, k_raw, v_raw = self.qkv_fused(x)
            iqk = _steering_linear(x, self.idx_qk_w)

        k_new = qwen4_rms_norm_mx(
            k_raw.reshape(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim), self.k_norm, self.cfg.rms_norm_eps,
        ).transpose(0, 2, 1, 3)
        v_new = v_raw.reshape(B, T, self.cfg.num_key_value_heads, self.cfg.head_dim).transpose(0, 2, 1, 3)
        if cache_only:
            k_new = _apply_partial_rope_mx(k_new, None, cos, sin, axis=1)
        else:
            q_raw = q_raw.reshape(B, T, self.cfg.num_attention_heads, self.cfg.head_dim * 2)
            q, gate = q_raw[..., : self.cfg.head_dim], q_raw[..., self.cfg.head_dim :].reshape(B, T, -1)
            q = qwen4_rms_norm_mx(q, self.q_norm, self.cfg.rms_norm_eps).transpose(0, 2, 1, 3)
            q, k_new = _apply_partial_rope_mx(q, k_new, cos, sin, axis=1)

        iq_dim = self.cfg.indexer_n_heads * self.cfg.indexer_head_dim
        ik = iqk[..., iq_dim:].reshape(B, T, self.cfg.indexer_head_dim)

        use_live_kv = cache is not None and cache.live_kv_mode == "e8" and B == 1
        if use_live_kv:
            cache.append_kv(self.layer_idx, start_pos, k_new, v_new, allow_flush=(not record_hist and tree_plan is None))
            k_parts = v_parts = None
        else:
            k_parts, v_parts = cache.append_kv(self.layer_idx, start_pos, k_new, v_new) if cache is not None else ((k_new,), (v_new,))

        if tree_plan is not None and cache is not None and B == 1:
            assert not cache_only
            ring_old = cache.qsa_k_raw.get(self.layer_idx)
            cache.qsa_tree_hist[self.layer_idx] = (ring_old, ik, k_new, v_new, cos, sin, custom_rope)
            iq = qwen4_rms_norm_mx(
                iqk[..., :iq_dim].reshape(B, T, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim),
                self.idx_q_norm,
                self.cfg.rms_norm_eps,
            )
            iq = _apply_partial_rope_mx(iq, None, cos, sin, axis=2)
            attn_out = _qsa_tree_attention(
                q,
                iq,
                ik,
                cache.qsa_k_cmp.get(self.layer_idx),
                ring_old,
                k_parts,
                v_parts,
                cache.live_kv.get(self.layer_idx) if use_live_kv else None,
                start=start_pos,
                gs=self.cfg.indexer_compress_ratio,
                budget=self.cfg.indexer_budget,
                bits=cache.bits,
                tree_plan=tree_plan,
                idx_k_norm=self.idx_k_norm,
                eps=self.cfg.rms_norm_eps,
                cos_table=cos_table,
                sin_table=sin_table,
                delta=cache.rope_delta,
                raw_ring_size=cache.raw_ring,
                apply_rope_fn=_apply_partial_rope_mx,
                rms_norm_fn=qwen4_rms_norm_mx,
            )
            attn_out = _fa_gate_c(attn_out.transpose(0, 2, 1, 3).reshape(B, T, -1), gate)
            return self.o_proj(attn_out)

        groups = self._update_qsa_indexer(
            ik, cos, sin, cos_table, sin_table, cache,
            start_pos=start_pos, record_hist=record_hist, custom_rope=custom_rope,
        )
        if cache_only:
            return None

        iq = qwen4_rms_norm_mx(
            iqk[..., :iq_dim].reshape(B, T, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim),
            self.idx_q_norm,
            self.cfg.rms_norm_eps,
        )
        iq = _apply_partial_rope_mx(iq, None, cos, sin, axis=2)
        if use_live_kv:
            attn_out = _qsa_live_kv_attention(
                q, iq, groups, cache.live_kv[self.layer_idx],
                start=start_pos, gs=self.cfg.indexer_compress_ratio, budget=self.cfg.indexer_budget,
            )
        elif _paired_prefill(cache, T):
            # Score tile lengths choose the reduction kernel for the final rows.
            # Keep their original boundaries while sharing the updated KV arrays.
            rows = T // 2
            attn_out = mx.concatenate([
                _qsa_attention(
                    q[:, :, i:i + rows], iq[:, i:i + rows], groups, k_parts, v_parts,
                    start=start_pos + i, gs=self.cfg.indexer_compress_ratio,
                    budget=self.cfg.indexer_budget, bits=cache.bits,
                )
                for i in (0, rows)
            ], axis=2)
        else:
            attn_out = _qsa_attention(
                q, iq, groups, k_parts, v_parts,
                start=start_pos, gs=self.cfg.indexer_compress_ratio,
                budget=self.cfg.indexer_budget, bits=cache.bits if cache is not None else 0,
            )
        attn_out = _fa_gate_c(attn_out.transpose(0, 2, 1, 3).reshape(B, T, -1), gate)
        return self.o_proj(attn_out)

    def forward_pass1(
        self,
        hidden_states: mx.array,
        input_ids_np: np.ndarray,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        cache: Qwen4CacheMLX | None,
        *,
        start_pos: int,
        record_hist: bool = False,
        custom_rope: bool = False,
        h_norm_in: mx.array | None = None,
        next_norm_w: mx.array | None = None,
        norm_tail: int = 0,
        pending_ple=None,
        is_gpu: bool | None = None,
        capture_aux: list[mx.array] | None = None,
        tree_plan: dict[str, Any] | None = None,
    ):
        """Run one decoder layer on wide hyper-connection state `[B, T, HC*H]` with optional fused next-layer norm."""
        if is_gpu is None:
            is_gpu = mx.default_device() == mx.gpu
        if self.has_ple:
            pending = pending_ple.get(self.layer_idx) if pending_ple else None
            hidden_states = hidden_states + self._run_ple(
                hidden_states, input_ids_np, cache, record_hist=record_hist, pending=pending, tree_plan=tree_plan,
            )
            h_norm_in = None

        can_fuse_cn = (
            hidden_states.dtype == mx.bfloat16
            and self.cfg.hidden_size == 2048
            and self.cfg.hc_count == 4
            and abs(self.cfg.rms_norm_eps - 1e-6) < 1e-12
            and is_gpu
        )
        h_in, hyper_in, inj = self.attn_hc(hidden_states, h_norm=h_norm_in)
        if capture_aux is not None:
            capture_aux.append(h_in)
        if self.layer_type == "linear_attention":
            a_out = self._run_gdn(h_in, cache, record_hist=record_hist, is_gpu=is_gpu, tree_plan=tree_plan)
        else:
            a_out = self._run_full_attn_common(
                h_in, cos, sin, cos_table, sin_table, cache=cache, start_pos=start_pos, record_hist=record_hist,
                custom_rope=custom_rope, tree_plan=tree_plan,
            )
        if can_fuse_cn and self.mlp_hc.hc_norm.dtype == mx.bfloat16:
            bt = hyper_in.shape[0] * hyper_in.shape[1]
            hidden_states, mlp_h_norm = _q4_hc_combine_norm_k(
                inputs=[hyper_in, a_out, inj, self.mlp_hc.hc_norm],
                grid=(bt * 4 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[hyper_in.shape, hyper_in.shape],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
        else:
            hidden_states = _hc_combine_c(hyper_in, a_out, inj)
            mlp_h_norm = None

        h_in, hyper_in, inj = self.mlp_hc(hidden_states, h_norm=mlp_h_norm)
        if can_fuse_cn and not (next_norm_w is not None and 0 < norm_tail < hyper_in.shape[1]):
            fused_out = self.mlp.forward_fused_hc(h_in, hyper_in, inj, next_norm_w, is_gpu=is_gpu)
            if fused_out is not None:
                return fused_out if next_norm_w is not None else fused_out[0]
        m_out = self.mlp(h_in, is_gpu=is_gpu)
        if next_norm_w is not None:
            if can_fuse_cn and next_norm_w.dtype == mx.bfloat16:
                # MTP reads every residual, but only the final prompt block used the
                # fused FP32 multiply-add. Keep BF16 rounding on earlier blocks.
                prefix = None
                if 0 < norm_tail < hyper_in.shape[1]:
                    prefix = _hc_combine_c(hyper_in[:, :-norm_tail], m_out[:, :-norm_tail], inj[:, :-norm_tail])
                    hyper_in = hyper_in[:, -norm_tail:]
                    m_out = m_out[:, -norm_tail:]
                    inj = inj[:, -norm_tail:]
                bt = hyper_in.shape[0] * hyper_in.shape[1]
                h, hn = _q4_hc_combine_norm_k(
                    inputs=[hyper_in, m_out, inj, next_norm_w],
                    grid=(bt * 4 * 256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[hyper_in.shape, hyper_in.shape],
                    output_dtypes=[mx.bfloat16, mx.bfloat16],
                )
                if prefix is not None:
                    h = mx.concatenate([prefix, h], axis=1)
                return h, hn
            return _hc_combine_c(hyper_in, m_out, inj), None
        return _hc_combine_c(hyper_in, m_out, inj)

    def forward_attn_and_route(
        self,
        hidden_states: mx.array,
        input_ids_np: np.ndarray,
        cos: mx.array,
        sin: mx.array,
        cos_table: mx.array,
        sin_table: mx.array,
        cache: Qwen4CacheMLX | None,
        *,
        start_pos: int,
        custom_rope: bool = False,
        h_norm_in: mx.array | None = None,
        is_gpu: bool = True,
        pending_ple: dict | None = None,
        capture_aux: list[mx.array] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Run PLE + attention + HC combine + MoE routing + shared expert for pebbled split prefill."""
        if self.has_ple:
            hidden_states = hidden_states + self._run_ple(
                hidden_states, input_ids_np, cache, record_hist=False,
                pending=None if pending_ple is None else pending_ple.get(self.layer_idx),
            )
            h_norm_in = None

        can_fuse_cn = (
            hidden_states.dtype == mx.bfloat16
            and self.cfg.hidden_size == 2048
            and self.cfg.hc_count == 4
            and abs(self.cfg.rms_norm_eps - 1e-6) < 1e-12
            and is_gpu
        )
        h_in, hyper_in, inj = self.attn_hc(hidden_states, h_norm=h_norm_in)
        if capture_aux is not None:
            capture_aux.append(h_in)
        if self.layer_type == "linear_attention":
            a_out = self._run_gdn(h_in, cache, record_hist=False, is_gpu=is_gpu)
        else:
            a_out = self._run_full_attn_common(
                h_in, cos, sin, cos_table, sin_table, cache=cache, start_pos=start_pos,
                record_hist=False, custom_rope=custom_rope,
            )
        if can_fuse_cn and self.mlp_hc.hc_norm.dtype == mx.bfloat16:
            bt = hyper_in.shape[0] * hyper_in.shape[1]
            hidden_states, mlp_h_norm = _q4_hc_combine_norm_k(
                inputs=[hyper_in, a_out, inj, self.mlp_hc.hc_norm],
                grid=(bt * 4 * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[hyper_in.shape, hyper_in.shape],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
        else:
            hidden_states = _hc_combine_c(hyper_in, a_out, inj)
            mlp_h_norm = None

        mlp_in, mlp_hyper, mlp_inj = self.mlp_hc(hidden_states, h_norm=mlp_h_norm)
        x = mlp_in.reshape(-1, mlp_in.shape[-1])
        mlp = self.mlp
        k = mlp.cfg.num_experts_per_tok
        kth = min(k, mlp.E - 1)
        sh_g, sh_u = mlp.shared_gu_fused(x)
        sh = mlp.shared_down(_shared_swiglu_c(sh_g, sh_u))
        sh = _fa_gate_c(sh, _steering_linear(x, mlp.shared_gate_w))
        part, top_w = moe_route(x, mlp.router_w, k, kth, mlp.cfg.norm_topk_prob, is_gpu=is_gpu)
        return x, mlp_hyper, mlp_inj, part, top_w, sh

    def finish_mlp_stage(
        self,
        hyper_in: mx.array,
        m_out: mx.array,
        inj: mx.array,
        *,
        next_norm_w: mx.array | None = None,
        norm_tail: int = 0,
        is_gpu: bool = True,
    ):
        """Apply post-MoE HC residual combine + optional fused next-layer RMSNorm."""
        can_fuse_cn = (
            hyper_in.dtype == mx.bfloat16
            and self.cfg.hidden_size == 2048
            and self.cfg.hc_count == 4
            and abs(self.cfg.rms_norm_eps - 1e-6) < 1e-12
            and is_gpu
        )
        if next_norm_w is not None:
            if can_fuse_cn and next_norm_w.dtype == mx.bfloat16:
                prefix = None
                if 0 < norm_tail < hyper_in.shape[1]:
                    prefix = _hc_combine_c(hyper_in[:, :-norm_tail], m_out[:, :-norm_tail], inj[:, :-norm_tail])
                    hyper_in = hyper_in[:, -norm_tail:]
                    m_out = m_out[:, -norm_tail:]
                    inj = inj[:, -norm_tail:]
                bt = hyper_in.shape[0] * hyper_in.shape[1]
                h, hn = _q4_hc_combine_norm_k(
                    inputs=[hyper_in, m_out, inj, next_norm_w],
                    grid=(bt * 4 * 256, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[hyper_in.shape, hyper_in.shape],
                    output_dtypes=[mx.bfloat16, mx.bfloat16],
                )
                if prefix is not None:
                    h = mx.concatenate([prefix, h], axis=1)
                return h, hn
            return _hc_combine_c(hyper_in, m_out, inj), None
        return _hc_combine_c(hyper_in, m_out, inj), None


__all__ = [
    "FusedDenseStageMLX",
    "PackedQwen4EmbedMLX",
    "PackedQwen4LMHeadMLX",
    "PackedQwen4LinearMLX",
    "PackedQwen4MoEMLX",
    "Qwen4DecoderLayerMLX",
    "Qwen4GatedResidualMLX",
    "_Qwen4DenseStage",
    "_StreamedMoESide",
    "_apply_partial_rope_mx",
    "_default_qwen4_gpu_embed",
    "_dense_stage_item",
    "_make_packed_linear",
    "_packed_matvec_mx",
    "_steering_linear",
    "default_qwen4_prefill_chunk",
    "qwen4_rms_norm_gated_mx",
    "qwen4_rms_norm_mx",
]
