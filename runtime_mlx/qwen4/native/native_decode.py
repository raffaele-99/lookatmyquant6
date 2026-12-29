"""Pure Objective-C++ / Metal 4 single-CB decode bridge for Qwen4-35B-A3B.

Zero-copy wraps MLX weight and cache unified-memory buffers via `newBufferWithBytesNoCopy:`
(0 bytes extra weight RAM) and executes all 40 decoder layers + final mixer + 248K `lm_head`
in a single `MTLCommandBuffer`.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import weakref
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import numpy as np

from ...common.dense_stage import _has_mpp, _is_m4, emit_dense_stage_metal_source
from ...common.metal_ops import HIGH_RAM_BYTES, apple_silicon_memory_bytes
from ...common.moe_stage import emit_moe_plan_metal_source, emit_unified_moe_metal_source
from ...common.native_metal import (
    NATIVE_METAL_DIR,
    LamqPtrView,
    LamqSampleCfg,
    cache_dir,
    compile_objc_dylib,
    mx_ptr_view,
    native_metal_enabled,
)
from ...common.repack import RepackedQFusedMLX, RepackedQLinearMLX
from ...common.weight_codecs import BF12Matrix

if TYPE_CHECKING:
    from ..cache import Qwen4CacheMLX
    from ..model import Qwen4MLXModel

QWEN4_NATIVE_DIR = Path(__file__).resolve().parent

Q4_LIN_NONE = 0
Q4_LIN_BF16 = 1
Q4_LIN_FP16 = 2
Q4_LIN_Q8 = 3
Q4_LIN_Q6 = 4
Q4_LIN_Q4 = 5
Q4_LIN_BF12 = 6
Q4_LIN_Q5 = 7


class Q4LinearDesc(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("M", ctypes.c_uint32),
        ("K", ctypes.c_uint32),
        ("aux", ctypes.c_uint32),
        ("w0", LamqPtrView),
        ("w1", LamqPtrView),
        ("w2", LamqPtrView),
        ("w3", LamqPtrView),
    ]


class Q4HCDesc(ctypes.Structure):
    _fields_ = [
        ("hc_norm", LamqPtrView),
        ("dn", Q4LinearDesc),
        ("up", Q4LinearDesc),
        ("down_m", ctypes.c_uint32),
        ("use_combine", ctypes.c_uint32),
        ("separate_inject", ctypes.c_int32),
        ("block_inject", LamqPtrView),
    ]


class Q4MoESideDesc(ctypes.Structure):
    _fields_ = [
        ("codes", LamqPtrView),
        ("scales", LamqPtrView),
        ("exp_fid", LamqPtrView),
        ("kern_fid", LamqPtrView),
        ("exp_code_off", LamqPtrView),
        ("exp_scale_off", LamqPtrView),
        ("luts", LamqPtrView * 7),
        ("m_rows", ctypes.c_uint32),
        ("n_cols", ctypes.c_uint32),
        ("sg_t1", ctypes.c_uint32),
        ("ntg_t1", ctypes.c_uint32),
        ("sg_grp", ctypes.c_uint32),
        ("ntg_grp", ctypes.c_uint32),
        ("plan_cap", ctypes.c_uint32),
        ("f456_mask", ctypes.c_uint32),
        ("kname_t1", ctypes.c_char_p),
        ("kname_grp", ctypes.c_char_p),
        ("kname_plan", ctypes.c_char_p),
        ("file_backed", ctypes.c_uint32),
    ]


class Q4SplitLayerDesc(ctypes.Structure):
    _fields_ = [
        ("is_split", ctypes.c_int32),
        ("has_dyn_pool", ctypes.c_int32),
        ("gu_f456_mask", ctypes.c_uint32),
        ("dn_f456_mask", ctypes.c_uint32),
        ("gu_luts", LamqPtrView * 7),
        ("dn_luts", LamqPtrView * 7),
        ("gu_fid", ctypes.c_uint8 * 256),
        ("dn_fid", ctypes.c_uint8 * 256),
        ("hot_id_map", ctypes.c_int32 * 256),
        ("hot_gu_codes", LamqPtrView),
        ("hot_gu_scales", LamqPtrView),
        ("hot_gu_coff", LamqPtrView),
        ("hot_gu_soff", LamqPtrView),
        ("hot_dn_codes", LamqPtrView),
        ("hot_dn_scales", LamqPtrView),
        ("hot_dn_coff", LamqPtrView),
        ("hot_dn_soff", LamqPtrView),
        ("hot_sign_bits", LamqPtrView),
        ("hot_sign_offs", LamqPtrView),
        ("pool_words", LamqPtrView),
        ("pool_gu_coff", LamqPtrView),
        ("pool_gu_soff", LamqPtrView),
        ("pool_dn_coff", LamqPtrView),
        ("pool_dn_soff", LamqPtrView),
        ("pool_sign_off", LamqPtrView),
        ("pool_n_slots", ctypes.c_uint32),
        ("pool_n_buckets", ctypes.c_uint32),
        ("pool_bucket_starts", ctypes.POINTER(ctypes.c_uint32)),
        ("pool_slot_byte_off", ctypes.POINTER(ctypes.c_uint64)),
        ("pool_min_bucket", ctypes.POINTER(ctypes.c_int32)),
        ("pool_resident_slot", ctypes.POINTER(ctypes.c_int32)),
        ("pool_slot_experts", ctypes.POINTER(ctypes.c_int32)),
        ("pool_slot_ticks", ctypes.POINTER(ctypes.c_int64)),
        ("pool_tick", ctypes.c_int64),
        ("cold_fd", ctypes.c_int32),
        ("cold_dir_fd", ctypes.c_int32),
        ("cold_ubc_fd", ctypes.c_int32),
        ("ubc_mask", ctypes.c_uint64 * 4),
        ("cold_mm_base", ctypes.POINTER(ctypes.c_uint8)),
        ("cold_mm_len", ctypes.c_uint64),
        ("cold_file_off", ctypes.c_uint64 * 256),
        ("cold_nbytes", ctypes.c_uint32 * 256),
        ("cold_layout", ctypes.c_uint32 * (256 * 5)),
    ]


class Q4SplitPoolSyncDesc(ctypes.Structure):
    _fields_ = [
        ("layer_idx", ctypes.c_uint32),
        ("pool_words", LamqPtrView),
        ("pool_gu_coff", LamqPtrView),
        ("pool_gu_soff", LamqPtrView),
        ("pool_dn_coff", LamqPtrView),
        ("pool_dn_soff", LamqPtrView),
        ("pool_sign_off", LamqPtrView),
        ("pool_n_slots", ctypes.c_uint32),
        ("pool_n_buckets", ctypes.c_uint32),
        ("pool_bucket_starts", ctypes.POINTER(ctypes.c_uint32)),
        ("pool_slot_byte_off", ctypes.POINTER(ctypes.c_uint64)),
        ("pool_min_bucket", ctypes.POINTER(ctypes.c_int32)),
        ("pool_resident_slot", ctypes.POINTER(ctypes.c_int32)),
        ("pool_slot_experts", ctypes.POINTER(ctypes.c_int32)),
        ("pool_slot_ticks", ctypes.POINTER(ctypes.c_int64)),
        ("pool_tick", ctypes.c_int64),
        ("cold_dir_fd", ctypes.c_int32),
        ("cold_ubc_fd", ctypes.c_int32),
        ("ubc_mask", ctypes.c_uint64 * 4),
    ]


class Q4SplitPoolExportDesc(ctypes.Structure):
    _fields_ = [
        ("resident_slot", ctypes.c_int32 * 256),
        ("slot_experts", ctypes.POINTER(ctypes.c_int32)),
        ("slot_ticks", ctypes.POINTER(ctypes.c_int64)),
        ("tick", ctypes.c_int64),
        ("hits", ctypes.c_int64),
        ("misses", ctypes.c_int64),
        ("evictions", ctypes.c_int64),
        ("resident_count", ctypes.c_int32),
    ]


class Q4SplitPoolCounters(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_int64),
        ("misses", ctypes.c_int64),
        ("evictions", ctypes.c_int64),
        ("resident_count", ctypes.c_int32),
    ]


class Q4LayerDesc(ctypes.Structure):
    _fields_ = [
        ("layer_idx", ctypes.c_int32),
        ("is_full_attn", ctypes.c_int32),
        ("has_ple", ctypes.c_int32),
        ("gdn_gate_sigmoid", ctypes.c_int32),
        ("attn_hc", Q4HCDesc),
        ("mlp_hc", Q4HCDesc),
        ("ple_key_proj", Q4LinearDesc),
        ("ple_val_proj", Q4LinearDesc),
        ("ple_norm_key", LamqPtrView),
        ("ple_norm_query", LamqPtrView),
        ("ple_norm_conv", LamqPtrView),
        ("ple_conv_w", LamqPtrView),
        ("gdn_qkvz", Q4LinearDesc),
        ("gdn_out_proj", Q4LinearDesc),
        ("gdn_in_proj_ab", LamqPtrView),
        ("gdn_conv_w", LamqPtrView),
        ("gdn_A_exp_neg", LamqPtrView),
        ("gdn_dt_bias", LamqPtrView),
        ("gdn_norm_w", LamqPtrView),
        ("qsa_q_proj", Q4LinearDesc),
        ("qsa_o_proj", Q4LinearDesc),
        ("qsa_kv_idx_w", LamqPtrView),
        ("qsa_kv_idx_lin", Q4LinearDesc),
        ("qsa_q_norm", LamqPtrView),
        ("qsa_k_norm", LamqPtrView),
        ("qsa_idx_q_norm", LamqPtrView),
        ("qsa_idx_k_norm", LamqPtrView),
        ("sh_gu", Q4LinearDesc),
        ("sh_dn", Q4LinearDesc),
        ("sh_gate_w", LamqPtrView),
        ("router_w", LamqPtrView),
        ("router_w_bf16", ctypes.c_int32),
        ("gu_s_in", LamqPtrView),
        ("dn_s_in_all", LamqPtrView),
        ("gu_side", Q4MoESideDesc),
        ("dn_side", Q4MoESideDesc),
        ("split", Q4SplitLayerDesc),
    ]


class Q4LMHeadDesc(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_uint32),
        ("m0", ctypes.c_uint32),
        ("m1", ctypes.c_uint32),
        ("n_mats", ctypes.c_uint32),
        ("b0_is_bf16", ctypes.c_int32),
        ("b0_dense", LamqPtrView),
        ("s_in", LamqPtrView),
        ("codes", LamqPtrView),
        ("scales", LamqPtrView),
        ("levels", LamqPtrView),
        ("dims", LamqPtrView),
        ("luts", LamqPtrView * 7),
        ("inv_perm", LamqPtrView),
        ("stage_kname", ctypes.c_char_p * 8),
        ("stage_sg", ctypes.c_uint32 * 8),
        ("stage_ntg", ctypes.c_uint32 * 8),
        ("tail_n_mats", ctypes.c_uint32),
        ("tail_m", ctypes.c_uint32),
        ("tail_mat_rows", ctypes.c_uint32 * 8),
        ("tail_hi4", LamqPtrView),
        ("tail_lo1", LamqPtrView),
        ("tail_scales", LamqPtrView),
        ("tail_r2", LamqPtrView),
        ("tail_lut32", LamqPtrView),
        ("tail_s_in", LamqPtrView),
        ("tail_mat_ends", LamqPtrView),
        ("top_to_vocab", LamqPtrView),
        ("tail_to_vocab", LamqPtrView),
        ("pre_q6", Q4LinearDesc),
    ]


class Q4ModelDesc(ctypes.Structure):
    _fields_ = [
        ("n_layers", ctypes.c_uint32),
        ("indexer_budget", ctypes.c_uint32),
        ("indexer_gs", ctypes.c_uint32),
        ("has_gpu_embed", ctypes.c_int32),
        ("has_gpu_rows", ctypes.c_int32),
        ("is_split", ctypes.c_int32),
        ("embed_dense", LamqPtrView),
        ("embed_rows", LamqPtrView),
        ("final_mixer", Q4HCDesc),
        ("lm_head", Q4LMHeadDesc),
        ("layers", ctypes.POINTER(Q4LayerDesc)),
    ]


class Q4CacheDesc(ctypes.Structure):
    _fields_ = [
        ("kv_bits", ctypes.c_uint32),
        ("cap", ctypes.c_uint32),
        ("raw_ring", ctypes.c_uint32),
        ("cos_table", LamqPtrView),
        ("sin_table", LamqPtrView),
        ("gdn_conv", ctypes.POINTER(LamqPtrView)),
        ("gdn_rec", ctypes.POINTER(LamqPtrView)),
        ("gdn_rec_alt", ctypes.POINTER(LamqPtrView)),
        ("ple_conv", ctypes.POINTER(LamqPtrView)),
        ("k_cache", ctypes.POINTER(LamqPtrView)),
        ("k_scale", ctypes.POINTER(LamqPtrView)),
        ("k_bias", ctypes.POINTER(LamqPtrView)),
        ("v_cache", ctypes.POINTER(LamqPtrView)),
        ("v_scale", ctypes.POINTER(LamqPtrView)),
        ("v_bias", ctypes.POINTER(LamqPtrView)),
        ("qsa_k_raw", ctypes.POINTER(LamqPtrView)),
        ("qsa_k_cmp", ctypes.POINTER(LamqPtrView)),
    ]


Q4_PLE_FILL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)


class _ForwardStamp(ctypes.Structure):
    _fields_ = [("stage", ctypes.c_char_p), ("ticks", ctypes.c_uint64)]


class _ForwardProfile(ctypes.Structure):
    _fields_ = [
        ("frequency", ctypes.c_uint64),
        ("count", ctypes.c_uint32),
        ("detailed", ctypes.c_uint32),
        ("replay_delta", ctypes.c_uint32),
        ("candidates", ctypes.c_uint32),
        ("overflow", ctypes.c_uint32),
        ("survivors", ctypes.c_uint32 * 16),
        ("routed_layers", ctypes.c_uint32),
        ("units", ctypes.c_uint32 * 12),
        ("stamps", _ForwardStamp * 1024),
    ]

    def stages_ms(self) -> dict[str, float]:
        stages: dict[str, float] = {}
        if self.frequency and 1 < self.count <= len(self.stamps):
            for i in range(1, self.count):
                stamp = self.stamps[i]
                name = stamp.stage.decode("ascii")
                stages[name] = stages.get(name, 0.0) + stamp.ticks * 1000.0 / self.frequency
        return stages

    def summary(self, args: "Q4ForwardArgs") -> dict[str, Any]:
        stages = self.stages_ms()
        rows = 1 if args.logits_mode == 1 else args.T
        # One unit reads one expert side for 1-4 slots. Account for codes
        # and FP16 row scales. Actual DRAM traffic depends on cache reuse.
        units = {
            name: list(self.units[i * 3:i * 3 + 3])
            for i, name in enumerate(("gu_single", "dn_single", "gu_group", "dn_group"))
        }
        weight_bytes = sum(
            (self.units[i] + self.units[i + 6]) * m * (n * (2 + i % 3) // 8 + 2)
            for i, (m, n) in enumerate([(1024, 2048)] * 3 + [(2048, 512)] * 3)
        )
        return {
            "T": args.T, "top_k": args.sample_top_k, "pending": args.gdn_n_pending,
            "replay_delta": bool(self.replay_delta), "candidates": self.candidates,
            "survivors": list(self.survivors[:rows]), "overflow": bool(self.overflow),
            "routed_layers": self.routed_layers, "units_rtr234": units, "expert_weight_bytes": weight_bytes,
            "gpu_ms": sum(stages.values()) if stages else None, "stages_ms": stages,
        }


class Q4ForwardArgs(ctypes.Structure):
    _fields_ = [
        ("T", ctypes.c_uint32),
        ("start_pos", ctypes.c_uint32),
        ("record_hist", ctypes.c_uint32),
        ("logits_mode", ctypes.c_uint32),
        ("use_x_emb", ctypes.c_uint32),
        ("compute_argmax", ctypes.c_uint32),
        ("token_ids", ctypes.c_int32 * 16),
        ("x_emb_cpu", ctypes.c_void_p),
        ("ple_emb_cpu", ctypes.c_void_p),
        ("x_emb", LamqPtrView),
        ("ple_emb", LamqPtrView),
        ("logits_out", LamqPtrView),
        ("wide_h_out", LamqPtrView),
        ("final_h_out", LamqPtrView),
        ("aux_capture_mask", ctypes.c_uint64),
        ("aux_capture_final", ctypes.c_uint32),
        ("aux_out", LamqPtrView),
        ("tree_mode", ctypes.c_uint32),
        ("tree_depths_packed", ctypes.c_uint32 * 2),
        ("tree_anc", ctypes.c_uint32 * 8),
        ("tree_parents", ctypes.c_int32 * 16),
        ("tree_child_counts", ctypes.c_uint32 * 16),
        ("tree_gdn_anc", ctypes.c_int32 * 48),
        ("argmax_out", ctypes.c_uint32 * 16),
        ("sample_mode", ctypes.c_uint32),
        ("sample_top_k", ctypes.c_uint32),
        ("sample_write_q", ctypes.c_uint32),
        ("sample_temp", ctypes.c_float),
        ("sample_top_p", ctypes.c_float),
        ("sample_min_p", ctypes.c_float),
        ("sample_u", ctypes.c_float * 16),
        ("sample_tok_out", ctypes.c_uint32 * 16),
        ("sample_prob_out", ctypes.c_float * 16),
        ("sample_q_cnt_out", ctypes.c_uint32 * 16),
        ("split_io_mode", ctypes.c_uint32),
        ("split_cold_misses_out", ctypes.c_uint32),
        ("split_cold_bytes_out", ctypes.c_uint64),
        ("ple_fill_cb", Q4_PLE_FILL_CB),
        ("ple_fill_user", ctypes.c_void_p),
        ("gdn_write_off", ctypes.c_uint32),
        ("gdn_n_pending", ctypes.c_uint32),
        ("gdn_pend_slots", ctypes.c_uint8 * 16),
        ("gdn_defer_write", ctypes.c_uint32),
        ("profile", ctypes.POINTER(_ForwardProfile)),
    ]


class Q4MTPDesc(ctypes.Structure):
    _fields_ = [
        ("norm_emb", LamqPtrView),
        ("norm_hid", LamqPtrView),
        ("fc_emb", Q4LinearDesc),
        ("fc_hid", Q4LinearDesc),
        ("layer", Q4LayerDesc),
        ("final_mixer", Q4HCDesc),
        ("draft_stage_mats", ctypes.c_uint32),
        ("draft_stage_rows", ctypes.c_uint32),
        ("draft_tail_mats", ctypes.c_uint32),
        ("draft_tail_rows", ctypes.c_uint32),
        ("draft_stage_kname", ctypes.c_char_p * 8),
        ("draft_stage_sg", ctypes.c_uint32 * 8),
        ("draft_stage_ntg", ctypes.c_uint32 * 8),
        ("kv_idx_lin", Q4LinearDesc),
    ]


class Q4MTPCacheDesc(ctypes.Structure):
    _fields_ = [
        ("kv_bits", ctypes.c_uint32),
        ("cap", ctypes.c_uint32),
        ("raw_ring", ctypes.c_uint32),
        ("raw_width", ctypes.c_uint32),
        ("cos_table", LamqPtrView),
        ("sin_table", LamqPtrView),
        ("k_cache", LamqPtrView),
        ("k_scale", LamqPtrView),
        ("k_bias", LamqPtrView),
        ("v_cache", LamqPtrView),
        ("v_scale", LamqPtrView),
        ("v_bias", LamqPtrView),
        ("qsa_k_raw", LamqPtrView),
        ("qsa_k_cmp", LamqPtrView),
    ]


class Q4MTPArgs(ctypes.Structure):
    _fields_ = [
        ("T", ctypes.c_uint32),
        ("start_pos", ctypes.c_uint32),
        ("rope_delta", ctypes.c_int32),
        ("cache_only", ctypes.c_uint32),
        ("logits_mode", ctypes.c_uint32),
        ("compute_top2", ctypes.c_uint32),
        ("use_gpu_tok", ctypes.c_uint32),
        ("use_io_h_wide", ctypes.c_uint32),
        ("h_wide_row_off", ctypes.c_uint32),
        ("token_ids", ctypes.c_int32 * 16),
        ("tok_emb_cpu", ctypes.c_void_p),
        ("tok_emb", LamqPtrView),
        ("h_wide", LamqPtrView),
        ("top2_ids", ctypes.c_uint32 * 16),
        ("top2_prob", ctypes.c_float * 16),
        ("sample_mode", ctypes.c_uint32),
        ("sample_top_k", ctypes.c_uint32),
        ("sample_write_q", ctypes.c_uint32),
        ("sample_temp", ctypes.c_float),
        ("sample_top_p", ctypes.c_float),
        ("sample_min_p", ctypes.c_float),
        ("sample_u", ctypes.c_float * 16),
        ("sample_tok_out", ctypes.c_uint32 * 16),
        ("sample_prob_out", ctypes.c_float * 16),
        ("sample_q_cnt_out", ctypes.c_uint32 * 16),
        ("chain_steps_out", ctypes.c_uint32),
        ("tree_mode", ctypes.c_uint32),
        ("tree_base_pos", ctypes.c_uint32),
        ("tree_total_nodes", ctypes.c_uint32),
        ("tree_depths_packed", ctypes.c_uint32 * 2),
        ("tree_anc", ctypes.c_uint32 * 8),
        ("profile", ctypes.POINTER(_ForwardProfile)),
    ]


class Q4MTPSyncArgs(ctypes.Structure):
    _fields_ = [
        ("target_sync_mode", ctypes.c_uint32),
        ("target_n_keep", ctypes.c_uint32),
        ("target_start_pos", ctypes.c_uint32),
        ("target_is_linear_prefix", ctypes.c_uint32),
        ("target_path", ctypes.c_uint32 * 16),
        ("upd_T", ctypes.c_uint32),
        ("mtp_start_pos", ctypes.c_uint32),
        ("mtp_rope_delta", ctypes.c_int32),
        ("upd_use_gpu_tok", ctypes.c_uint32),
        ("upd_token_ids", ctypes.c_int32 * 16),
        ("upd_tok_emb_cpu", ctypes.c_void_p),
        ("upd_h_from_io", ctypes.c_uint32),
        ("upd_has_prev_h", ctypes.c_uint32),
        ("upd_h_rows", ctypes.c_uint32 * 16),
        ("upd_prev_h_cpu", ctypes.c_void_p),
        ("upd_h_wide", LamqPtrView),
        ("defer_gdn", ctypes.c_uint32),
        ("gdn_write_off", ctypes.c_uint32),
    ]


class Q4MTPChainGateCfg(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_uint32),
        ("use_cal_samp", ctypes.c_uint32),
        ("n_eos", ctypes.c_uint32),
        ("eos_ids", ctypes.c_uint32 * 8),
        ("ema_step_acc", ctypes.c_float),
        ("cal", ctypes.c_float),
        ("tau_step", ctypes.c_float * 16),
        ("rho_next", ctypes.c_float * 16),
    ]


class Q4DF2LayerDesc(ctypes.Structure):
    _fields_ = [
        ("input_layernorm", LamqPtrView),
        ("post_attention_layernorm", LamqPtrView),
        ("q_norm", LamqPtrView),
        ("k_norm", LamqPtrView),
        ("qkv_proj", Q4LinearDesc),
        ("kv_proj", Q4LinearDesc),
        ("o_proj", Q4LinearDesc),
        ("gate_up_proj", Q4LinearDesc),
        ("down_proj", Q4LinearDesc),
        ("att_conv_base", LamqPtrView),
        ("att_conv_proj", Q4LinearDesc),
        ("mlp_conv_base", LamqPtrView),
        ("mlp_conv_proj", Q4LinearDesc),
    ]


class Q4DFlash2Desc(ctypes.Structure):
    _fields_ = [
        ("n_layers", ctypes.c_uint32),
        ("inter_size", ctypes.c_uint32),
        ("sliding_window", ctypes.c_uint32),
        ("is_causal", ctypes.c_uint32),
        ("conv_taps", ctypes.c_uint32),
        ("cb_bits", ctypes.c_uint32),
        ("rms_norm_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("out_mult", ctypes.c_float),
        ("softcap", ctypes.c_float),
        ("fc", Q4LinearDesc),
        ("hidden_norm", LamqPtrView),
        ("norm", LamqPtrView),
        ("mask_emb", LamqPtrView),
        ("sel_hidden_proj", LamqPtrView),
        ("pred_w", LamqPtrView),
        ("pred_sc", LamqPtrView),
        ("pred_bi", LamqPtrView),
        ("succ_w", LamqPtrView),
        ("succ_sc", LamqPtrView),
        ("succ_bi", LamqPtrView),
        ("wide_stage_mats", ctypes.c_uint32),
        ("wide_stage_rows", ctypes.c_uint32),
        ("wide_tail_mats", ctypes.c_uint32),
        ("wide_tail_rows", ctypes.c_uint32),
        ("wide_d_ids", LamqPtrView),
        ("wide_stage_kname", ctypes.c_char_p * 8),
        ("wide_stage_sg", ctypes.c_uint32 * 8),
        ("wide_stage_ntg", ctypes.c_uint32 * 8),
        ("layers", Q4DF2LayerDesc * 8),
    ]


class Q4DF2CacheDesc(ctypes.Structure):
    _fields_ = [
        ("n_layers", ctypes.c_uint32),
        ("seen", ctypes.c_uint32),
        ("cap", ctypes.c_uint32),
        ("ring_cap", ctypes.c_uint32),
        ("rope_delta", ctypes.c_int32),
        ("k_ring", LamqPtrView * 8),
        ("v_ring", LamqPtrView * 8),
    ]


class Q4DF2ProposeArgs(ctypes.Structure):
    _fields_ = [
        ("blk_len", ctypes.c_uint32),
        ("anchor_id", ctypes.c_uint32),
        ("use_gpu_anchor", ctypes.c_uint32),
        ("anchor_emb_cpu", ctypes.c_void_p),
        ("anchor_emb", LamqPtrView),
        ("cand_ids_out", ctypes.c_int32 * (8 * 16)),
        ("scores_out", ctypes.c_float * (8 * 16 * 16)),
    ]


class Q4DF2SyncProposeArgs(ctypes.Structure):
    _fields_ = [
        ("do_rollback", ctypes.c_uint32),
        ("n_keep", ctypes.c_uint32),
        ("start_pos", ctypes.c_uint32),
        ("blk_len", ctypes.c_uint32),
        ("anchor_id", ctypes.c_uint32),
        ("use_io_aux", ctypes.c_uint32),
        ("use_gpu_anchor", ctypes.c_uint32),
        ("anchor_emb_cpu", ctypes.c_void_p),
        ("aux_hidden", LamqPtrView),
        ("cand_ids_out", ctypes.c_int32 * (8 * 16)),
        ("scores_out", ctypes.c_float * (8 * 16 * 16)),
    ]


_Q4_LIB: ctypes.CDLL | None = None


class _DLTensorHeader(ctypes.Structure):
    # The unversioned DLPack capsule starts with DLTensor.data and DLDevice.
    _fields_ = [("data", ctypes.c_void_p), ("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


_capsule_tensor = ctypes.PYFUNCTYPE(ctypes.POINTER(_DLTensorHeader), ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi)
)


@lru_cache(maxsize=1)
def _mlx_queue_reader():
    """Build against the installed MLX wheel, falling back to MLX-only residency on older wheels."""
    root = Path(mx.__file__).resolve().parent
    inc = root / "include"
    metal_device = inc / "mlx/backend/metal/device.h"
    if not metal_device.is_file() or not (inc / "metal_cpp").is_dir():
        return None
    try:
        path = compile_objc_dylib(
            "qwen4_prefill", [QWEN4_NATIVE_DIR / "qwen4_prefill.mm"],
            headers=[metal_device, inc / "mlx/version.h", inc / "mlx/stream.h"],
            include_dirs=[inc, inc / "metal_cpp"],
            extra_flags=["-DNDEBUG", f"-L{root / 'lib'}", "-lmlx"],
        )
        if path is None:
            return None
        read_queue = ctypes.CDLL(str(path)).q4_mlx_command_queue
    except (AttributeError, OSError, RuntimeError):
        return None
    read_queue.argtypes = []
    read_queue.restype = ctypes.c_void_p
    return read_queue


def _load_q4_metal_lib() -> ctypes.CDLL | None:
    global _Q4_LIB
    if _Q4_LIB is not None:
        return _Q4_LIB
    if not native_metal_enabled():
        return None
    path = compile_objc_dylib(
        "qwen4_metal",
        [NATIVE_METAL_DIR / "lamq_metal_core.mm", QWEN4_NATIVE_DIR / "qwen4_metal.mm"],
        headers=[NATIVE_METAL_DIR / "lamq_metal_core.h", QWEN4_NATIVE_DIR / "qwen4_metal.h"],
        include_dirs=[NATIVE_METAL_DIR, QWEN4_NATIVE_DIR],
    )
    if path is None:
        return None
    lib = ctypes.CDLL(str(path))
    vp = ctypes.c_void_p
    lib.q4_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.q4_engine_create.restype = vp
    lib.q4_engine_destroy.argtypes = [vp]
    lib.q4_engine_destroy.restype = None
    lib.q4_engine_compile_extra.argtypes = [vp, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.q4_engine_compile_extra.restype = ctypes.c_int
    lib.q4_engine_save_archive.argtypes = [vp]
    lib.q4_engine_save_archive.restype = ctypes.c_int
    lib.q4_engine_bind_model.argtypes = [vp, ctypes.POINTER(Q4ModelDesc)]
    lib.q4_engine_bind_model.restype = ctypes.c_int
    lib.q4_engine_sync_split_pool.argtypes = [vp, ctypes.POINTER(Q4SplitPoolSyncDesc)]
    lib.q4_engine_sync_split_pool.restype = ctypes.c_int
    lib.q4_engine_release_split_pools.argtypes = [vp]
    lib.q4_engine_release_split_pools.restype = ctypes.c_int
    lib.q4_engine_export_split_pool.argtypes = [vp, ctypes.c_uint32, ctypes.POINTER(Q4SplitPoolExportDesc)]
    lib.q4_engine_export_split_pool.restype = ctypes.c_int
    lib.q4_engine_split_pool_counters.argtypes = [vp, ctypes.c_uint32, ctypes.POINTER(Q4SplitPoolCounters)]
    lib.q4_engine_split_pool_counters.restype = ctypes.c_int
    lib.q4_engine_update_routers.argtypes = [vp, ctypes.POINTER(LamqPtrView), ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32]
    lib.q4_engine_update_routers.restype = ctypes.c_int
    lib.q4_engine_set_split_ubc.argtypes = [vp, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64)]
    lib.q4_engine_set_split_ubc.restype = ctypes.c_int
    lib.q4_engine_forward.argtypes = [vp, ctypes.POINTER(Q4CacheDesc), ctypes.POINTER(Q4ForwardArgs)]
    lib.q4_engine_forward.restype = ctypes.c_int
    lib.q4_engine_io_logits_ptr.argtypes = [vp]
    lib.q4_engine_io_logits_ptr.restype = ctypes.c_void_p
    lib.q4_engine_io_wide_ptr.argtypes = [vp]
    lib.q4_engine_io_wide_ptr.restype = ctypes.c_void_p
    lib.q4_engine_io_final_ptr.argtypes = [vp]
    lib.q4_engine_io_final_ptr.restype = ctypes.c_void_p
    lib.q4_engine_io_aux_ptr.argtypes = [vp, ctypes.c_uint32]
    lib.q4_engine_io_aux_ptr.restype = ctypes.c_void_p
    lib.q4_engine_io_topk_ids_ptr.argtypes = [vp]
    lib.q4_engine_io_topk_ids_ptr.restype = ctypes.c_void_p
    lib.q4_engine_io_topk_probs_ptr.argtypes = [vp]
    lib.q4_engine_io_topk_probs_ptr.restype = ctypes.c_void_p
    lib.q4_engine_io_mtp_anchor_qr_ptr.argtypes = [vp]
    lib.q4_engine_io_mtp_anchor_qr_ptr.restype = ctypes.c_void_p
    lib.q4_engine_rollback.argtypes = [vp, ctypes.POINTER(Q4CacheDesc), ctypes.c_uint32, ctypes.c_uint32]
    lib.q4_engine_rollback.restype = ctypes.c_int
    lib.q4_engine_rollback_ex.argtypes = [
        vp, ctypes.POINTER(Q4CacheDesc), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.q4_engine_rollback_ex.restype = ctypes.c_int
    lib.q4_engine_flush_gdn.argtypes = [vp, ctypes.POINTER(Q4CacheDesc), ctypes.c_uint32]
    lib.q4_engine_flush_gdn.restype = ctypes.c_int
    lib.q4_engine_flush_gdn_path.argtypes = [
        vp, ctypes.POINTER(Q4CacheDesc), ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
    ]
    lib.q4_engine_flush_gdn_path.restype = ctypes.c_int
    lib.q4_engine_commit_tree.argtypes = [
        vp, ctypes.POINTER(Q4CacheDesc), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.q4_engine_commit_tree.restype = ctypes.c_int
    lib.q4_engine_last_gpu_ms.argtypes = [vp]
    lib.q4_engine_last_gpu_ms.restype = ctypes.c_double
    lib.q4_engine_scratch_bytes.argtypes = [vp]
    lib.q4_engine_scratch_bytes.restype = ctypes.c_uint64
    lib.q4_engine_test_qsa_score.argtypes = [
        vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, LamqPtrView, LamqPtrView, LamqPtrView, LamqPtrView,
    ]
    lib.q4_engine_test_qsa_score.restype = ctypes.c_int
    lib.q4_engine_test_topk.argtypes = [vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, LamqPtrView, LamqPtrView]
    lib.q4_engine_test_topk.restype = ctypes.c_int
    lib.q4_engine_profile_stages.argtypes = [
        vp, ctypes.POINTER(Q4CacheDesc), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_double),
    ]
    lib.q4_engine_profile_stages.restype = ctypes.c_int
    lib.q4_engine_bind_mtp.argtypes = [vp, ctypes.POINTER(Q4MTPDesc)]
    lib.q4_engine_bind_mtp.restype = ctypes.c_int
    lib.q4_engine_set_mtp_prompt_tail_cands.argtypes = [vp, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
    lib.q4_engine_set_mtp_prompt_tail_cands.restype = ctypes.c_int
    lib.q4_engine_mtp_forward.argtypes = [vp, ctypes.POINTER(Q4MTPCacheDesc), ctypes.POINTER(Q4MTPArgs)]
    lib.q4_engine_mtp_forward.restype = ctypes.c_int
    lib.q4_engine_mtp_sync.argtypes = [
        vp, ctypes.POINTER(Q4CacheDesc), ctypes.POINTER(Q4MTPCacheDesc), ctypes.POINTER(Q4MTPSyncArgs),
    ]
    lib.q4_engine_mtp_sync.restype = ctypes.c_int
    lib.q4_engine_mtp_sync_and_step.argtypes = [
        vp,
        ctypes.POINTER(Q4CacheDesc),
        ctypes.POINTER(Q4MTPCacheDesc),
        ctypes.POINTER(Q4MTPSyncArgs),
        ctypes.POINTER(Q4MTPArgs),
    ]
    lib.q4_engine_mtp_sync_and_step.restype = ctypes.c_int
    lib.q4_engine_mtp_chain_sample.argtypes = [
        vp,
        ctypes.POINTER(Q4CacheDesc),
        ctypes.POINTER(Q4MTPCacheDesc),
        ctypes.POINTER(Q4MTPSyncArgs),
        ctypes.POINTER(Q4MTPArgs),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.q4_engine_mtp_chain_sample.restype = ctypes.c_int
    lib.q4_engine_mtp_chain_sample_ex.argtypes = [
        vp,
        ctypes.POINTER(Q4CacheDesc),
        ctypes.POINTER(Q4MTPCacheDesc),
        ctypes.POINTER(Q4MTPSyncArgs),
        ctypes.POINTER(Q4MTPArgs),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(Q4MTPChainGateCfg),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.q4_engine_mtp_chain_sample_ex.restype = ctypes.c_int
    lib.q4_engine_mtp_mixed_ptr.argtypes = [vp]
    lib.q4_engine_mtp_mixed_ptr.restype = vp
    lib.q4_engine_mtp_h_ptr.argtypes = [vp]
    lib.q4_engine_mtp_h_ptr.restype = vp
    lib.q4_engine_mtp_logits_ptr.argtypes = [vp]
    lib.q4_engine_mtp_logits_ptr.restype = vp
    lib.q4_engine_bind_dflash2.argtypes = [vp, ctypes.c_char_p, ctypes.POINTER(Q4DFlash2Desc), ctypes.c_char_p, ctypes.c_size_t]
    lib.q4_engine_bind_dflash2.restype = ctypes.c_int
    lib.q4_engine_df2_append_kv.argtypes = [vp, ctypes.POINTER(Q4DF2CacheDesc), LamqPtrView, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.q4_engine_df2_append_kv.restype = ctypes.c_int
    lib.q4_engine_df2_propose.argtypes = [vp, ctypes.POINTER(Q4DF2CacheDesc), ctypes.POINTER(Q4DF2ProposeArgs)]
    lib.q4_engine_df2_propose.restype = ctypes.c_int
    lib.q4_engine_df2_sync_propose.argtypes = [vp, ctypes.POINTER(Q4CacheDesc), ctypes.POINTER(Q4DF2CacheDesc), ctypes.POINTER(Q4DF2SyncProposeArgs)]
    lib.q4_engine_df2_sync_propose.restype = ctypes.c_int
    lib.q4_engine_clear_dynamic_maps.argtypes = [vp]
    lib.q4_engine_clear_dynamic_maps.restype = None
    lib.q4_engine_register_cache_buffer.argtypes = [vp, LamqPtrView, vp]
    lib.q4_engine_register_cache_buffer.restype = ctypes.c_int
    lib.q4_engine_suspend_residency.argtypes = [vp]
    lib.q4_engine_suspend_residency.restype = None
    lib.q4_engine_set_prefill_queue.argtypes = [vp, vp]
    lib.q4_engine_set_prefill_queue.restype = ctypes.c_int
    lib.q4_engine_unbind_mtp.argtypes = [vp]
    lib.q4_engine_unbind_mtp.restype = None
    lib.q4_engine_set_embed_residency.argtypes = [vp, ctypes.c_uint32]
    lib.q4_engine_set_embed_residency.restype = ctypes.c_int
    lib.q4_engine_sample_io_logits.argtypes = [
        vp,
        ctypes.POINTER(LamqSampleCfg),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.q4_engine_sample_io_logits.restype = ctypes.c_int
    lib.q4_engine_verify_io_logits.argtypes = [
        vp,
        ctypes.POINTER(LamqSampleCfg),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        LamqPtrView,
        LamqPtrView,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.q4_engine_verify_io_logits.restype = ctypes.c_int
    _Q4_LIB = lib
    return lib


def _describe_linear(obj: Any, keep_alive: list[mx.array]) -> Q4LinearDesc | None:
    """Convert a repacked Q8/Q6/Q4 linear, BF12Matrix, or dense BF16/FP16 linear into `Q4LinearDesc`."""
    if isinstance(obj, (RepackedQLinearMLX, RepackedQFusedMLX)):
        bits = int(obj.bits)
        kind = {8: Q4_LIN_Q8, 6: Q4_LIN_Q6, 5: Q4_LIN_Q5, 4: Q4_LIN_Q4}.get(bits)
        if kind is None:
            return None
        wq, sc, bi = mx.contiguous(obj.wq), mx.contiguous(obj.sc), mx.contiguous(obj.bi)
        mx.eval(wq, sc, bi)
        keep_alive.extend([wq, sc, bi])
        m = int(wq.shape[0])
        k = int(sc.shape[1]) * 64
        return Q4LinearDesc(kind, m, k, 0, mx_ptr_view(wq), mx_ptr_view(sc), mx_ptr_view(bi), LamqPtrView(0, 0))
    if isinstance(obj, BF12Matrix):
        mx.eval(obj.sm, obj.c4, obj.esc, obj.row_ptr)
        return Q4LinearDesc(
            Q4_LIN_BF12, int(obj.rows), int(obj.cols), int(obj.e_base),
            mx_ptr_view(obj.sm), mx_ptr_view(obj.c4), mx_ptr_view(obj.esc), mx_ptr_view(obj.row_ptr),
        )
    if isinstance(obj, mx.array):
        if obj.ndim != 2 or obj.dtype not in (mx.bfloat16, mx.float16):
            return None
        w = mx.contiguous(obj)
        mx.eval(w)
        keep_alive.append(w)
        kind = Q4_LIN_BF16 if w.dtype == mx.bfloat16 else Q4_LIN_FP16
        return Q4LinearDesc(kind, int(w.shape[0]), int(w.shape[1]), 0, mx_ptr_view(w), LamqPtrView(0, 0), LamqPtrView(0, 0), LamqPtrView(0, 0))
    # PackedQwen4LinearMLX (dense fp16/bf16 or bf12 overlay)
    if hasattr(obj, "fmt"):
        if getattr(obj, "lora_A", None) is not None or getattr(obj, "row_scale", None) is not None:
            return None
        bf12 = getattr(obj, "_bf12", None)
        if bf12 is not None:
            return _describe_linear(bf12, keep_alive)
        if obj.fmt == "fp16" and getattr(obj, "codes", None) is not None:
            return _describe_linear(obj.codes, keep_alive)
    return None


def _describe_hc(hc: Any, keep_alive: list[mx.array]) -> Q4HCDesc | None:
    if hc.hc_norm.dtype != mx.bfloat16:
        return None
    norm = mx.contiguous(hc.hc_norm)
    mx.eval(norm)
    keep_alive.append(norm)
    if hc._fast_q8:
        wq_d, sc_d, bi_d = (mx.contiguous(a) for a in hc._dn_q8)
        wq_u, sc_u, bi_u = (mx.contiguous(a) for a in hc._up_q8)
        mx.eval(wq_d, sc_d, bi_d, wq_u, sc_u, bi_u)
        keep_alive.extend([wq_d, sc_d, bi_d, wq_u, sc_u, bi_u])
        kind = {8: Q4_LIN_Q8, 6: Q4_LIN_Q6, 5: Q4_LIN_Q5, 4: Q4_LIN_Q4}.get(int(hc._hc_bits))
        if kind is None:
            return None
        dn = Q4LinearDesc(kind, int(wq_d.shape[0]), int(sc_d.shape[1]) * 64, 0, mx_ptr_view(wq_d), mx_ptr_view(sc_d), mx_ptr_view(bi_d), LamqPtrView(0, 0))
        up = Q4LinearDesc(kind, int(wq_u.shape[0]), int(sc_u.shape[1]) * 64, 0, mx_ptr_view(wq_u), mx_ptr_view(sc_u), mx_ptr_view(bi_u), LamqPtrView(0, 0))
        return Q4HCDesc(mx_ptr_view(norm), dn, up, int(hc._down_m), int(bool(hc.use_combine)), 0, LamqPtrView(0, 0))
    # Dense BF16 HC (e.g., final_mixer or non-repacked synthetic model)
    dn_obj = getattr(hc, "_down_w", None) if getattr(hc, "_down_w", None) is not None else hc.down
    up_obj = getattr(hc, "_up_w", None) if getattr(hc, "_up_w", None) is not None else hc.up
    dn = _describe_linear(dn_obj, keep_alive)
    up = _describe_linear(up_obj, keep_alive)
    if dn is None or up is None:
        return None
    sep_inj = 1 if hc.use_combine else 0
    inj_view = LamqPtrView(0, 0)
    if sep_inj:
        if hc.block_inject is None or hc.block_inject.dtype != mx.bfloat16:
            return None
        bi_w = mx.contiguous(hc.block_inject)
        mx.eval(bi_w)
        keep_alive.append(bi_w)
        inj_view = mx_ptr_view(bi_w)
    return Q4HCDesc(mx_ptr_view(norm), dn, up, int(dn.M), int(bool(hc.use_combine)), sep_inj, inj_view)


def can_use_native_qwen4_drafters(model: "Qwen4MLXModel") -> bool:
    """Return True if `model` supports drafter-only Native Metal 4 (works for BOTH whole-RAM and split packs!)."""
    if not native_metal_enabled() or mx.default_device() != mx.gpu:
        return False
    cfg = model.config
    if not (
        cfg.hidden_size == 2048
        and cfg.hc_count == 4
        and abs(cfg.rms_norm_eps - 1e-6) < 1e-12
        and cfg.num_attention_heads == 16
        and cfg.num_key_value_heads == 2
        and cfg.head_dim == 256
        and int(cfg.head_dim * cfg.partial_rotary_factor) == 64
        and cfg.indexer_n_heads == 4
        and cfg.indexer_head_dim == 128
        and cfg.indexer_compress_ratio == 4
        and cfg.num_experts == 256
        and cfg.num_experts_per_tok == 8
        and cfg.norm_topk_prob
        and cfg.moe_intermediate_size == 512
        and cfg.shared_expert_intermediate_size == 512
    ):
        return False
    lm = model.lm_head
    if getattr(lm, "_repacked_q", None) is not None:
        return False
    fg = getattr(lm, "_fast_groups", None)
    return bool(fg and len(fg) == 2 and fg[0]["kind"] == "single" and fg[0]["bucket"]["fmt"] == "fp16" and fg[1]["kind"] == "stage")


def can_use_native_qwen4(model: "Qwen4MLXModel") -> bool:
    """Return True if `model` matches the supported Apple Silicon Metal 4 native target decode geometry."""
    if not can_use_native_qwen4_drafters(model):
        return False
    cfg = model.config
    if not (
        cfg.linear_num_key_heads == 16
        and cfg.linear_num_value_heads == 32
        and cfg.linear_key_head_dim == 128
        and cfg.linear_value_head_dim == 128
        and cfg.linear_conv_kernel_dim == 4
        and cfg.ngram_size == 3
        and cfg.ple_conv_kernel_size == 4
        and cfg.ple_embed_dim == 2048
    ):
        return False
    if model.is_split:
        if os.environ.get("LAMQ_QWEN4_NATIVE_SPLIT", "1").strip().lower() in ("0", "false", "no", "off"):
            return False
        if model.cold_store is None:
            return False
        for layer in model.layers:
            if layer.layer_type != "linear_attention" and layer._kv_idx_w is None and getattr(layer, "_kv_idx_q8", None) is None:
                return False
            sp = getattr(layer.mlp, "_split_experts", None)
            if sp is None or sp.layout is None:
                return False
            for st in (sp.gu, sp.dn):
                fids_set = set(int(f) for f in st.fids)
                if not fids_set or not (fids_set <= {4, 5, 6}):
                    return False
                if getattr(st, "periodic", False) or not getattr(st, "fiber128", True):
                    return False
                tabs = getattr(st, "decode_tables", st.tables)
                if (4 in fids_set and int(tabs[4].size) != 8192 * 8) or (
                    5 in fids_set and int(tabs[5].size) != 32768 * 2
                ) or (6 in fids_set and int(tabs[6].size) != 4096):
                    return False
        return True
    for layer in model.layers:
        mlp = layer.mlp
        if not mlp._fast_moe or mlp._gu_side.has_nvfp4 or mlp._dn_side.has_nvfp4:
            return False
        if mlp._gu_s_out_all is not None or mlp._dn_s_out_all is not None:
            return False
        if mlp._gu_side.n_rg != 1 or mlp._dn_side.n_rg != 1:
            return False
        if layer.layer_type != "linear_attention" and layer._kv_idx_w is None and getattr(layer, "_kv_idx_q8", None) is None:
            return False
    return True


def _ensure_contig_buffers(arr_dicts: tuple[dict[int, Any], ...]) -> bool:
    """Ensure every evaluated cache array in `arr_dicts` is C-contiguous for zero-copy Metal wrapping."""
    fix: list[mx.array] = []
    for d in arr_dicts:
        for k, v in list(d.items()):
            if v is None or v.size == 0:
                continue
            try:
                mx_ptr_view(v)
            except (TypeError, ValueError):
                c = mx.contiguous(v)
                d[k] = c
                fix.append(c)
    if fix:
        mx.eval(*fix)
        return True
    return False


def _detach_unique(arr: mx.array) -> mx.array:
    """Allocate a freshly-owned contiguous Metal buffer copying `arr` (never aliases snapshots)."""
    return mx.contiguous(arr) + mx.zeros((), dtype=arr.dtype)


class Qwen4NativeEngine:
    """Single-CB pure Objective-C++ / Metal 4 decode engine bound to a `Qwen4MLXModel`."""

    def __init__(self, model: "Qwen4MLXModel", *, drafter_only: bool = False):
        self._handle: int = 0
        self.lib = None
        self.model = model
        self.drafter_only = bool(drafter_only)
        self.lib = _load_q4_metal_lib()
        if self.lib is None:
            raise RuntimeError("Native Metal 4 library unavailable")
        self._pair_tables: dict[tuple[int, int], mx.array] = {}
        self._keep_alive: list[Any] = []
        self._mtp_keep_alive: list[Any] = []
        self._df2_keep_alive: list[Any] = []
        self._mtp_weak: Any = None
        self._df2_weak: Any = None
        self._c_strs: list[bytes] = []
        self._compiled_tags: set[str] = set()
        self._last_cache_key: tuple[int, int] | None = None
        self._last_mtp_key: tuple[int, int] | None = None
        self._last_df2_key: tuple[int, int] | None = None
        self._last_rope_key: tuple[int, int] | None = None
        self._last_mtp_rope_key: tuple[int, int] | None = None
        self._is_split: bool = False
        self._has_dyn_pool: bool = False
        self._split_pool_dirty: bool = False
        self._bound_pool_gens: list[int] = []
        self._split_router_keep: list[Any] = []
        self._profile_forward = False
        self._profile_detailed = False
        self.last_forward_profile: dict[str, Any] | None = None
        self.last_mtp_stages_ms: dict[str, float] | None = None
        self._full_lm_bound: bool = True
        self._mtp_draft_v: int = 0
        self._mtp_rotary: Any = None
        self._mtp_prompt_cands_key: tuple[int, int] | None = None
        self.has_mtp_chain_gate: bool = (
            os.environ.get("LAMQ_QWEN4_MTP_CHAIN_GATE", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        self._df2_bound_id: int = 0
        self._s_alt_pool: dict[int, mx.array] | None = None  # engine-wide reusable GDN rollback double-buffer!
        self._logits_bufs: dict[int, mx.array] = {}
        self._wide_bufs: dict[int, mx.array] = {}
        self._fin_bufs: dict[int, mx.array] = {}
        self._aux_bufs: dict[tuple[int, int], mx.array] = {}

        common_src = (NATIVE_METAL_DIR / "lamq_common_kernels.metal").read_bytes()
        q4_src = (QWEN4_NATIVE_DIR / "qwen4_kernels.metal").read_bytes()
        arch_hash = hashlib.sha256(b"q4v1:" + common_src + q4_src).hexdigest()[:12]
        arch_path = cache_dir() / f"metal_qwen4_{arch_hash}.metallib"

        err = ctypes.create_string_buffer(8192)
        h = self.lib.q4_engine_create(str(arch_path).encode("utf-8"), common_src, q4_src, err, len(err))
        if not h:
            raise RuntimeError(f"Failed creating Qwen4 Metal 4 engine:\n{err.value.decode('utf-8', 'replace')}")
        self._handle = int(h)
        try:
            self._bind(model)
            self.lib.q4_engine_save_archive(self._handle)
            # Zero-copy NumPy views into persistent unified-memory Metal IO buffer (0 ms allocation!)
            v_sz = int(model.lm_head.V)
            self._io_logits_np = np.ctypeslib.as_array(
                ctypes.cast(self.lib.q4_engine_io_logits_ptr(self._handle), ctypes.POINTER(ctypes.c_float)),
                shape=(16, v_sz),
            )
            self._io_wide_u16 = np.ctypeslib.as_array(
                ctypes.cast(self.lib.q4_engine_io_wide_ptr(self._handle), ctypes.POINTER(ctypes.c_uint16)),
                shape=(16, 8192),
            )
            self._io_final_u16 = np.ctypeslib.as_array(
                ctypes.cast(self.lib.q4_engine_io_final_ptr(self._handle), ctypes.POINTER(ctypes.c_uint16)),
                shape=(16, 2048),
            )
            self._io_topk_ids_u32 = np.ctypeslib.as_array(
                ctypes.cast(self.lib.q4_engine_io_topk_ids_ptr(self._handle), ctypes.POINTER(ctypes.c_uint32)),
                shape=(16, 64),
            )
            self._io_topk_probs_f32 = np.ctypeslib.as_array(
                ctypes.cast(self.lib.q4_engine_io_topk_probs_ptr(self._handle), ctypes.POINTER(ctypes.c_float)),
                shape=(16, 64),
            )
            self._has_cert4p1 = getattr(model.lm_head, "_cert4p1", None) is not None
            self._cache_desc_cache: dict[tuple, tuple[Q4CacheDesc, list[Any]]] = {}
            self._gdn_pending_cache: "Qwen4CacheMLX | None" = None
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._handle and self.lib is not None:
            self.lib.q4_engine_destroy(self._handle)
            self._handle = 0
            self._keep_alive.clear()
            self._mtp_keep_alive.clear()

    def __del__(self) -> None:
        self.close()

    def _compile_extra(self, tag: str, src: str) -> None:
        if tag in self._compiled_tags:
            return
        err = ctypes.create_string_buffer(8192)
        rc = self.lib.q4_engine_compile_extra(
            self._handle, tag.encode("utf-8"), src.encode("utf-8"), err, len(err),
        )
        if rc != 0:
            raise RuntimeError(f"Metal 4 extra shader {tag} compile failed (rc={rc}):\n{err.value.decode('utf-8', 'replace')}")
        self._compiled_tags.add(tag)

    def _keep_str(self, s: str) -> bytes:
        b = s.encode("utf-8")
        self._c_strs.append(b)
        return b

    def clear_dynamic_maps(self) -> None:
        """Release cached dynamic Metal buffer wrappers (KV/cache arenas) immediately."""
        if self._handle and self.lib is not None:
            self.lib.q4_engine_clear_dynamic_maps(self._handle)
        self._last_cache_key = None
        self._last_mtp_key = None
        self._last_df2_key = None

    def suspend_residency(self) -> None:
        """Detach Metal 4 residency sets and release dynamic wrappers before MLX prefill."""
        if self._handle and self.lib is not None:
            self.lib.q4_engine_suspend_residency(self._handle)
        self._last_cache_key = None
        self._last_mtp_key = None
        self._last_df2_key = None
        self._last_rope_key = None

    def set_prefill_queue(self, active: bool) -> bool:
        """Attach clean slabs to the active MLX queue for the duration of a long prefill."""
        if not self._handle:
            return False
        queue = None
        if active:
            reader = _mlx_queue_reader()
            if reader is None:
                return False
            mx.synchronize()
            queue = reader()
        return bool(self.lib.q4_engine_set_prefill_queue(self._handle, queue))

    def prepare_embeddings(self, capacity: int) -> None:
        """Avoid pinning the entire mapped BF16 table beside a large KV cache."""
        if not self._auto_mmap_embed:
            return
        enabled = capacity < 131072
        if enabled == self.has_gpu_embed:
            return
        if self.lib.q4_engine_set_embed_residency(self._handle, int(enabled)) != 0:
            raise RuntimeError("Failed to change Qwen4 embedding residency")
        self.has_gpu_embed = enabled

    def flush_deferred_gdn(self, cache: "Qwen4CacheMLX | None" = None) -> None:
        """Materialise deferred register-replayed GDN steps (linear or tree) into `gdn_rec`."""
        target = cache if cache is not None else self._gdn_pending_cache
        if target is None:
            return
        slots = list(getattr(target, "_gdn_pending_slots", ()))
        if not slots:
            target._gdn_pending = 0
            if self._gdn_pending_cache is target:
                self._gdn_pending_cache = None
            return
        s_arr = (ctypes.c_uint32 * 16)()
        for i, sl in enumerate(slots):
            s_arr[i] = int(sl)
        cdesc, keep_c = self._build_cache_desc(target, None, swap_rec=False)
        rc = self.lib.q4_engine_flush_gdn_path(self._handle, ctypes.byref(cdesc), s_arr, len(slots))
        del keep_c
        if rc != 0:
            raise RuntimeError(f"q4_engine_flush_gdn_path failed (rc={rc})")
        target._gdn_pending_slots = []
        target._gdn_pending = 0
        if self._gdn_pending_cache is target:
            self._gdn_pending_cache = None

    def _flush_other_pending_gdn(self, cache: "Qwen4CacheMLX") -> None:
        if self._gdn_pending_cache is not None and self._gdn_pending_cache is not cache:
            self.flush_deferred_gdn(self._gdn_pending_cache)

    def _pack_gdn_pending(
        self, cache: "Qwen4CacheMLX", *, for_tree: bool = False, append_rows: int = 0,
    ) -> tuple[int, int, ctypes.Array]:
        """Pack the accepted slots and find space for the next verification block."""
        self._flush_other_pending_gdn(cache)
        slots = list(getattr(cache, "_gdn_pending_slots", ()))
        if len(slots) > 16 or any(not 0 <= int(s) < 32 for s in slots):
            raise ValueError("Invalid deferred GDN history slots")
        n_pend = len(slots)
        pend_arr = (ctypes.c_uint8 * 16)()
        for i, sl in enumerate(slots):
            pend_arr[i] = int(sl) & 0xFF
        write_half = int(getattr(cache, "_gdn_write_half", 0)) & 1
        # Replaying a short prefix costs less than writing 30 full FP32 states.
        # Append only to a contiguous prefix. A tree can leave gaps in either half.
        if not for_tree and append_rows and 0 < n_pend <= 5 and n_pend + append_rows <= 16:
            base = (1 - write_half) * 16
            if slots == list(range(base, base + n_pend)):
                return base + n_pend, n_pend, pend_arr
        return write_half * 16, n_pend, pend_arr

    def _defer_gdn_prefix(self, cache: "Qwen4CacheMLX", woff: int, n_keep: int) -> None:
        """Retain earlier accepted rows and the accepted part of this linear block."""
        base = woff & ~15
        cache._gdn_pending_slots = list(range(base, woff + n_keep))
        cache._gdn_pending = len(cache._gdn_pending_slots)
        cache._gdn_write_half = 1 - (base // 16)
        cache._gdn_flush_fn = lambda c=cache: self.flush_deferred_gdn(c)
        self._gdn_pending_cache = cache

    def unbind_dflash2(self) -> None:
        """Release retained Python references to DFlash2 weights and dynamic buffers."""
        self._df2_keep_alive.clear()
        self._df2_bound_id = 0
        self._df2_weak = None
        self.clear_dynamic_maps()

    def _sync_dynamic_key(self, attr: str, key: tuple[int, int]) -> None:
        """Invalidate Metal dynamic VA cache whenever a cache object or backing allocation generation changes."""
        if getattr(self, attr) != key:
            self.lib.q4_engine_clear_dynamic_maps(self._handle)
            setattr(self, attr, key)

    @staticmethod
    def _is_f456_side(side: Any) -> bool:
        fids_set = set(int(f) for f in side.fids)
        return (
            side.n_rg == 1
            and not side.has_nvfp4
            and not side._periodic
            and side._fiber128
            and not side._stage_rtr
            and side.n_experts == 256
            and bool(fids_set)
            and fids_set <= {4, 5, 6}
            and ((side.m_rows == 1024 and side.n_cols == 2048) or (side.m_rows == 2048 and side.n_cols == 512))
            and (4 not in fids_set or int(side._lut_args[4].size) == 8192 * 8)
            and (5 not in fids_set or int(side._lut_args[5].size) == 32768 * 2)
            and (6 not in fids_set or int(side._lut_args[6].size) == 4096)
        )

    def _decode_lut(self, mask: int, fid: int, src: mx.array) -> mx.array:
        if fid not in (5, 6) or not (mask & (1 << (fid - 4))):
            return src
        key = (fid, id(src))
        if key not in self._pair_tables:
            # Two adjacent 12-bit states share the middle 13 bits of their
            # packed window. Store the possible outer bits in one vector.
            values = np.asarray(src, dtype=np.float16)
            j = np.arange(8192, dtype=np.int32)
            if fid == 5:
                base = values.reshape(-1, 2)[:4096, 1]
                left = [base[(j >> 2) | (b << 11)] for b in range(2)]
            else:
                base = values.reshape(4096)
                left = [base[(j >> 3) | (b << 10)] for b in range(4)]
            right = [base[((j << 1) | b) & 4095] for b in range(2)]
            cols = left + right + ([] if fid == 5 else right)
            self._pair_tables[key] = mx.array(np.stack(cols, axis=1))
            self._keep_alive.append(src)
        return self._pair_tables[key]

    def _build_moe_side_desc(self, side: Any, *, need_plan: bool, keep_alive: list[Any] | None = None) -> Q4MoESideDesc:
        mpp = _has_mpp()
        m4 = _is_m4()
        ka_dst = self._keep_alive if keep_alive is None else keep_alive

        # Fast per-format indirect-dispatch Metal 4 MoE path (rtr2/rtr3/rtr4, <= 128 KiB L1 per dispatch!)
        fids_set = set(int(f) for f in side.fids)
        f456_mask = 0
        if self._is_f456_side(side):
            if 4 in fids_set: f456_mask |= 1
            if 5 in fids_set: f456_mask |= 2
            if 6 in fids_set: f456_mask |= 4

        luts_arr = (LamqPtrView * 7)()
        for i, lt in enumerate(side._lut_args):
            c = mx.contiguous(self._decode_lut(f456_mask, i, lt))
            mx.eval(c)
            ka_dst.append(c)
            luts_arr[i] = mx_ptr_view(c)

        metadata = (side.exp_fid, side._kern_fid, side.exp_code_off, side.exp_scale_off)
        mx.eval(*metadata)
        ka_dst.extend(metadata)
        file_backed = hasattr(side, "native_views")
        if file_backed:
            codes, scales = side.native_views()
            code_view = LamqPtrView(codes.ctypes.data, codes.nbytes)
            scale_view = LamqPtrView(scales.ctypes.data, scales.nbytes)
        else:
            codes, scales = side.codes, side.scales
            mx.eval(codes, scales)
            code_view, scale_view = mx_ptr_view(codes), mx_ptr_view(scales)
        ka_dst.extend((codes, scales))

        if f456_mask != 0:
            return Q4MoESideDesc(
                code_view,
                scale_view,
                mx_ptr_view(side.exp_fid),
                mx_ptr_view(side._kern_fid),
                mx_ptr_view(side.exp_code_off),
                mx_ptr_view(side.exp_scale_off),
                luts_arr,
                int(side.m_rows),
                int(side.n_cols),
                4, 128, 4, 128, 64,
                int(f456_mask),
                None, None, None, file_backed,
            )

        # Fallback: exact UnifiedMoESide kernel for periodic / legacy / synthetic formats!
        if mpp:
            if side._periodic:
                rps_t1 = 2 if (side._fiber128 or side.n_cols >= 1024) else 4
                sg_t1 = 8
                rows_per_tg_t1 = sg_t1 * rps_t1 * 2
                ntg_t1 = max(1, min(1024, (8 * side.m_rows + rows_per_tg_t1 - 1) // rows_per_tg_t1))
            else:
                rps_t1 = 4
                sg_t1 = 32
                rows_per_tg_t1 = sg_t1 * rps_t1 * 2
                ntg_t1 = max(1, min(1024, (8 * side.m_rows + rows_per_tg_t1 - 1) // rows_per_tg_t1))

            if side._fiber128 and side._periodic:
                sg_g = 16 if side.n_cols >= 2048 else 32
                rps_g = 2
                lpr_g = 8
            else:
                sg_g = 16 if side.n_cols >= 2048 else 32
                rps_g = 4
                lpr_g = 8
            rows_per_tg_g = sg_g * rps_g * (32 // lpr_g)
            ntg_g = max(1, min(1024, (64 * side.m_rows + rows_per_tg_g - 1) // rows_per_tg_g))
        else:
            rps_t1 = 4
            sg_t1, ntg_t1 = (4, 60) if m4 else (8, 160)
            sg_g, rps_g, ntg_g, lpr_g = (8, 2, 160, 8) if m4 else (8, 4, 160, 8)

        f128_flag = bool(side._fiber128) and not side._stage_rtr
        name_t1, src_t1 = emit_unified_moe_metal_source(
            side.n_cols, side.fids, "t1", rps_t1, sg_t1,
            n_rg=side.n_rg, stage_rtr=side._stage_rtr, sentinel_safe=False, fiber128=f128_flag,
        )
        self._compile_extra(name_t1, src_t1)

        name_g, src_g = emit_unified_moe_metal_source(
            side.n_cols, side.fids, "grouped", rps_g, sg_g,
            n_rg=side.n_rg, lpr=lpr_g, stage_rtr=side._stage_rtr, fiber128=f128_flag,
        )
        self._compile_extra(name_g, src_g)

        plan_cap = 256 if side._periodic else 128
        name_p = ""
        if need_plan:
            name_p, src_p = emit_moe_plan_metal_source(side.fids, plan_cap=plan_cap, n_experts=side.n_experts)
            self._compile_extra(name_p, src_p)

        return Q4MoESideDesc(
            code_view,
            scale_view,
            mx_ptr_view(side.exp_fid),
            mx_ptr_view(side._kern_fid),
            mx_ptr_view(side.exp_code_off),
            mx_ptr_view(side.exp_scale_off),
            luts_arr,
            int(side.m_rows),
            int(side.n_cols),
            int(sg_t1),
            int(ntg_t1),
            int(sg_g),
            int(ntg_g),
            int(plan_cap),
            0,
            self._keep_str(name_t1),
            self._keep_str(name_g),
            self._keep_str(name_p) if name_p else None,
            file_backed,
        )

    def _build_split_layer_desc(
        self, li: int, sp: Any, store: Any, keep_alive: list[Any], tmp_keep: list[Any],
    ) -> Q4SplitLayerDesc:
        sd = Q4SplitLayerDesc()
        sd.is_split = 1
        pool = sp._dyn_pool
        sd.has_dyn_pool = 1 if pool is not None else 0

        def _f456_mask(fids) -> int:
            s = set(int(f) for f in fids)
            return (1 if 4 in s else 0) | (2 if 5 in s else 0) | (4 if 6 in s else 0)

        sd.gu_f456_mask = _f456_mask(sp.gu.fids)
        sd.dn_f456_mask = _f456_mask(sp.dn.fids)
        for idx_l, lt in enumerate(getattr(sp.gu, "decode_tables", sp.gu.tables)):
            c = mx.contiguous(self._decode_lut(sd.gu_f456_mask, idx_l, lt))
            mx.eval(c)
            keep_alive.append(c)
            sd.gu_luts[idx_l] = mx_ptr_view(c)
        for idx_l, lt in enumerate(getattr(sp.dn, "decode_tables", sp.dn.tables)):
            c = mx.contiguous(self._decode_lut(sd.dn_f456_mask, idx_l, lt))
            mx.eval(c)
            keep_alive.append(c)
            sd.dn_luts[idx_l] = mx_ptr_view(c)

        for e in range(256):
            sd.gu_fid[e] = int(sp.gu_formats[e])
            sd.dn_fid[e] = int(sp.dn_formats[e])
            sd.hot_id_map[e] = -1 if bool(sp.cold[e]) else int(sp.hot_ids[e])

        if pool is None:
            if sp.hot_gu is not None and sp.hot_dn is not None:
                mx.eval(
                    sp.hot_gu.codes, sp.hot_gu.scales, sp.hot_gu.code_offsets, sp.hot_gu.scale_offsets,
                    sp.hot_dn.codes, sp.hot_dn.scales, sp.hot_dn.code_offsets, sp.hot_dn.scale_offsets,
                    sp.hot_signs,
                )
                signs_np = np.asarray(sp.hot_signs, dtype=np.float32)
                n_hot = int(signs_np.shape[0])
                packed_u32 = np.ascontiguousarray(
                    np.packbits((signs_np > 0.0).astype(np.uint8), axis=-1, bitorder="little").view(np.uint32)
                )
                hs_bits = mx.array(packed_u32.reshape(-1))
                hs_offs = mx.array(np.arange(n_hot, dtype=np.uint32) * np.uint32(16))
                mx.eval(hs_bits, hs_offs)
                keep_alive.extend([
                    sp.hot_gu.codes, sp.hot_gu.scales, sp.hot_gu.code_offsets, sp.hot_gu.scale_offsets,
                    sp.hot_dn.codes, sp.hot_dn.scales, sp.hot_dn.code_offsets, sp.hot_dn.scale_offsets,
                    hs_bits, hs_offs,
                ])
                sd.hot_gu_codes = mx_ptr_view(sp.hot_gu.codes)
                sd.hot_gu_scales = mx_ptr_view(sp.hot_gu.scales)
                sd.hot_gu_coff = mx_ptr_view(sp.hot_gu.code_offsets)
                sd.hot_gu_soff = mx_ptr_view(sp.hot_gu.scale_offsets)
                sd.hot_dn_codes = mx_ptr_view(sp.hot_dn.codes)
                sd.hot_dn_scales = mx_ptr_view(sp.hot_dn.scales)
                sd.hot_dn_coff = mx_ptr_view(sp.hot_dn.code_offsets)
                sd.hot_dn_soff = mx_ptr_view(sp.hot_dn.scale_offsets)
                sd.hot_sign_bits = mx_ptr_view(hs_bits)
                sd.hot_sign_offs = mx_ptr_view(hs_offs)
        else:
            mx.eval(
                pool.words, pool._gu_coff, pool._gu_soff,
                pool._dn_coff, pool._dn_soff, pool._sign_off,
            )
            sd.pool_words = mx_ptr_view(pool.words)
            sd.pool_gu_coff = mx_ptr_view(pool._gu_coff)
            sd.pool_gu_soff = mx_ptr_view(pool._gu_soff)
            sd.pool_dn_coff = mx_ptr_view(pool._dn_coff)
            sd.pool_dn_soff = mx_ptr_view(pool._dn_soff)
            sd.pool_sign_off = mx_ptr_view(pool._sign_off)
            sd.pool_n_slots = int(pool.n_slots)
            sd.pool_n_buckets = int(len(pool._bucket_starts))
            b_starts = np.ascontiguousarray(pool._bucket_starts, dtype=np.uint32)
            s_boff = np.ascontiguousarray(pool._slot_byte_off, dtype=np.uint64)
            m_buck = np.ascontiguousarray(pool._min_bucket, dtype=np.int32)
            r_slot = np.ascontiguousarray(pool._resident_slot, dtype=np.int32)
            s_exp = np.ascontiguousarray(pool._slot_experts, dtype=np.int32)
            s_tks = np.ascontiguousarray(pool._slot_ticks, dtype=np.int64)
            tmp_keep.extend([b_starts, s_boff, m_buck, r_slot, s_exp, s_tks])
            sd.pool_bucket_starts = b_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
            sd.pool_slot_byte_off = s_boff.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
            sd.pool_min_bucket = m_buck.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            sd.pool_resident_slot = r_slot.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            sd.pool_slot_experts = s_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            sd.pool_slot_ticks = s_tks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            sd.pool_tick = int(pool._tick)

        sd.cold_fd = int(store._fds.get(li, -1))
        sd.cold_dir_fd = int(store._dir_fds.get(li, -1))
        sd.cold_ubc_fd = int(store._ubc_fds.get(li, -1))
        ubc_set = store._ubc_sets.get(li)
        if ubc_set:
            for e in ubc_set:
                if 0 <= int(e) < 256:
                    sd.ubc_mask[int(e) >> 6] |= (1 << (int(e) & 63))
        mm_view = store._mm_views.get(li)
        if mm_view is not None and mm_view.size > 0:
            sd.cold_mm_base = ctypes.cast(int(mm_view.ctypes.data), ctypes.POINTER(ctypes.c_uint8))
            sd.cold_mm_len = int(store._mm_sizes.get(li, mm_view.size))
        else:
            sd.cold_mm_base = None
            sd.cold_mm_len = 0
        offs_map = store._mm_offsets.get(li) or {
            int(e): (int(v["offset"]), int(v["nbytes"])) for e, v in store._index.get(li, {}).items()
        }
        for e, (off, nb) in offs_map.items():
            if 0 <= e < 256:
                sd.cold_file_off[e] = int(off)
                sd.cold_nbytes[e] = int(nb)
        lay_u32 = np.ascontiguousarray(sp.layout, dtype=np.uint32).reshape(-1)
        for idx_v in range(min(256 * 5, int(lay_u32.size))):
            sd.cold_layout[idx_v] = int(lay_u32[idx_v])
        return sd

    def release_split_pools(self) -> None:
        """Detach and release C++ Metal 4 `pool_words` buffers before Python KKT `resize_budget()`."""
        if not self._handle or not self._is_split or not self._has_dyn_pool:
            return
        self.lib.q4_engine_release_split_pools(self._handle)
        self._bound_pool_gens = [-1] * len(self._bound_pool_gens)

    def sync_split_pools_from_python(self) -> None:
        """Push updated Python `_DynamicExpertPool` slabs/LRU/UBC state to C++ after prefill or KKT resize."""
        if not self._handle or not self._is_split:
            return
        store = self.model.cold_store
        if store is None:
            return
        for li, lyr in enumerate(self.model.layers):
            sp = getattr(lyr.mlp, "_split_experts", None)
            if sp is None:
                continue
            ubc_set = store._ubc_sets.get(li)
            ubc_mask = (ctypes.c_uint64 * 4)()
            if ubc_set:
                for e in ubc_set:
                    if 0 <= int(e) < 256:
                        ubc_mask[int(e) >> 6] |= (1 << (int(e) & 63))
            dir_fd = int(store._dir_fds.get(li, -1))
            ubc_fd = int(store._ubc_fds.get(li, -1))
            pool = sp._dyn_pool
            if pool is None:
                self.lib.q4_engine_set_split_ubc(self._handle, li, dir_fd, ubc_fd, ubc_mask)
                continue
            mx.eval(
                pool.words, pool._gu_coff, pool._gu_soff,
                pool._dn_coff, pool._dn_soff, pool._sign_off,
            )
            b_starts = np.ascontiguousarray(pool._bucket_starts, dtype=np.uint32)
            s_boff = np.ascontiguousarray(pool._slot_byte_off, dtype=np.uint64)
            m_buck = np.ascontiguousarray(pool._min_bucket, dtype=np.int32)
            r_slot = np.ascontiguousarray(pool._resident_slot, dtype=np.int32)
            s_exp = np.ascontiguousarray(pool._slot_experts, dtype=np.int32)
            s_tks = np.ascontiguousarray(pool._slot_ticks, dtype=np.int64)
            sdesc = Q4SplitPoolSyncDesc(
                li,
                mx_ptr_view(pool.words),
                mx_ptr_view(pool._gu_coff),
                mx_ptr_view(pool._gu_soff),
                mx_ptr_view(pool._dn_coff),
                mx_ptr_view(pool._dn_soff),
                mx_ptr_view(pool._sign_off),
                int(pool.n_slots),
                int(len(pool._bucket_starts)),
                b_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                s_boff.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                m_buck.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                r_slot.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                s_tks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                int(pool._tick),
                dir_fd,
                ubc_fd,
                ubc_mask,
            )
            rc = self.lib.q4_engine_sync_split_pool(self._handle, ctypes.byref(sdesc))
            if rc != 0:
                raise RuntimeError(f"q4_engine_sync_split_pool failed on layer {li} (rc={rc})")
            if li < len(self._bound_pool_gens):
                self._bound_pool_gens[li] = int(pool._pool_gen)
        self._split_pool_dirty = False

    def read_split_pool_counters(self) -> dict[int, tuple[int, int, int, int]]:
        """Lock-free read-only snapshot of C++ split pool (hits, misses, evictions, resident) per layer."""
        out: dict[int, tuple[int, int, int, int]] = {}
        if not self._handle or not self._is_split or not self._has_dyn_pool:
            return out
        c = Q4SplitPoolCounters()
        for li, lyr in enumerate(self.model.layers):
            sp = getattr(lyr.mlp, "_split_experts", None)
            if sp is None or sp._dyn_pool is None:
                continue
            if self.lib.q4_engine_split_pool_counters(self._handle, li, ctypes.byref(c)) == 0:
                out[li] = (int(c.hits), int(c.misses), int(c.evictions), int(c.resident_count))
        return out

    def sync_split_pool_to_python(self) -> None:
        """Mirror C++ dynamic pool LRU state & hit/miss/eviction counters back to Python."""
        if not self._handle or not self._is_split or not self._has_dyn_pool or not self._split_pool_dirty:
            return
        for li, lyr in enumerate(self.model.layers):
            sp = getattr(lyr.mlp, "_split_experts", None)
            if sp is None or sp._dyn_pool is None:
                continue
            pool = sp._dyn_pool
            n_s = int(pool.n_slots)
            s_exp = np.empty(n_s, dtype=np.int32)
            s_tks = np.empty(n_s, dtype=np.int64)
            edesc = Q4SplitPoolExportDesc()
            edesc.slot_experts = s_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            edesc.slot_ticks = s_tks.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
            rc = self.lib.q4_engine_export_split_pool(self._handle, li, ctypes.byref(edesc))
            if rc != 0:
                continue
            r_list = [int(edesc.resident_slot[e]) for e in range(256)]
            pool._resident_slot = r_list
            pool._slot_experts = s_exp.tolist()
            pool._slot_ticks = s_tks.tolist()
            pool._tick = int(edesc.tick)
            pool.hits += int(edesc.hits)
            pool.misses += int(edesc.misses)
            pool.evictions += int(edesc.evictions)
            pool.resident_count = int(edesc.resident_count)
            pool.resident_mask[:] = (np.asarray(r_list, dtype=np.int32) >= 0)
            starts = pool._bucket_starts
            n_b = len(starts)
            free_by_b: list[list[int]] = []
            for bi in range(n_b):
                lo = starts[bi]
                hi = starts[bi + 1] if (bi + 1 < n_b) else n_s
                free_by_b.append([s for s in range(hi - 1, lo - 1, -1) if pool._slot_experts[s] < 0])
            pool._free_by_bucket = free_by_b
        self._split_pool_dirty = False

    def update_routers(self, model: "Qwen4MLXModel") -> None:
        """Rebind per-layer router weights after `set_router_mode()` without rebuilding the engine."""
        if not self._handle or self.drafter_only:
            return
        n = len(model.layers)
        r_views = (LamqPtrView * n)()
        r_bf16 = (ctypes.c_int32 * n)()
        keep: list[mx.array] = []
        for li, lyr in enumerate(model.layers):
            rw = mx.contiguous(lyr.mlp.router_w)
            mx.eval(rw)
            keep.append(rw)
            r_views[li] = mx_ptr_view(rw)
            r_bf16[li] = 1 if rw.dtype == mx.bfloat16 else 0
        rc = self.lib.q4_engine_update_routers(self._handle, r_views, r_bf16, n)
        if rc != 0:
            raise RuntimeError(f"q4_engine_update_routers failed (rc={rc})")
        self._split_router_keep = keep

    def _prepare_split_forward(self, fargs: Q4ForwardArgs) -> None:
        if not self._is_split:
            return
        if self._has_dyn_pool:
            need_sync = False
            for li, lyr in enumerate(self.model.layers):
                sp = getattr(lyr.mlp, "_split_experts", None)
                if sp is not None and sp._dyn_pool is not None and int(sp._dyn_pool._pool_gen) != self._bound_pool_gens[li]:
                    need_sync = True
                    break
            if need_sync:
                self.sync_split_pools_from_python()
        env_io = os.environ.get("LAMQ_QWEN4_SPLIT_IO_MODE", "").strip().lower()
        if env_io == "mmap":
            fargs.split_io_mode = 0
        elif env_io == "pread":
            fargs.split_io_mode = 1
        else:
            store = self.model.cold_store
            if store is not None and store.gpu_expert_cache_per_layer_bytes > 0:
                cnt = getattr(self, "_split_io_poll_cnt", 0)
                if (cnt & 15) == 0:
                    self._split_io_tier = store._update_io_pressure()
                self._split_io_poll_cnt = cnt + 1
                tier = getattr(self, "_split_io_tier", 0)
            else:
                tier = 0
            fargs.split_io_mode = 1 if tier >= 1 else 0

    def _finish_split_forward(self, fargs: Q4ForwardArgs) -> None:
        if not self._is_split:
            return
        store = self.model.cold_store
        if store is not None:
            store.misses += int(fargs.split_cold_misses_out)
            store.bytes_read += int(fargs.split_cold_bytes_out)
        if self._has_dyn_pool:
            self._split_pool_dirty = True

    def set_forward_profile(self, enabled: bool = True, *, detailed: bool = False) -> None:
        """Collect resident Metal 4 timestamps in last_forward_profile. Disable during throughput measurements.

        Detailed profiling also records single-step sampled MTP timings in last_mtp_stages_ms.
        Timings include certificate recovery and the gaps between linked command buffers.
        """
        if enabled and self._is_split:
            raise ValueError("Forward timestamps require resident experts")
        self._profile_forward = enabled
        self._profile_detailed = detailed
        self.last_forward_profile = None
        self.last_mtp_stages_ms = None

    def _run_forward(self, cdesc: Q4CacheDesc, fargs: Q4ForwardArgs) -> int:
        self._prepare_split_forward(fargs)
        if self._profile_forward:
            profile = _ForwardProfile(detailed=int(self._profile_detailed))
            fargs.profile = ctypes.pointer(profile)
            self.last_forward_profile = None
        rc = self.lib.q4_engine_forward(self._handle, ctypes.byref(cdesc), ctypes.byref(fargs))
        if rc == 0:
            self._finish_split_forward(fargs)
            if self._profile_forward:
                self.last_forward_profile = profile.summary(fargs)
        return rc

    def _bind(self, model: "Qwen4MLXModel") -> None:
        cfg = model.config
        ka = self._keep_alive
        if self.drafter_only:
            final_hc = Q4HCDesc()
        else:
            final_hc = _describe_hc(model.final_mixer, ka)
            if final_hc is None:
                raise RuntimeError("Unsupported Qwen4 final_mixer for native Metal 4")

        # Bind LM head
        lm = model.lm_head
        b0 = lm._fast_groups[0]["bucket"]
        g1 = lm._fast_groups[1]
        st = g1["stage"]
        b0_w = mx.contiguous(b0["dense"])
        s_in = mx.contiguous(g1["s_in"].astype(mx.float32))
        inv_p = mx.contiguous(lm.inv_perm.astype(mx.int32))
        mx.eval(b0_w, s_in, inv_p, st.codes, st.scales, st.levels, st.dims)
        ka.extend([b0_w, s_in, inv_p])
        lm_luts = (LamqPtrView * 7)()
        for i, lt in enumerate(st._lut_args):
            c = mx.contiguous(lt)
            mx.eval(c)
            ka.append(c)
            lm_luts[i] = mx_ptr_view(c)

        mpp = _has_mpp()
        m4 = _is_m4()
        stage_knames = (ctypes.c_char_p * 8)()
        stage_sgs = (ctypes.c_uint32 * 8)()
        stage_ntgs = (ctypes.c_uint32 * 8)()
        rows = int(st.total_out)
        c4 = getattr(lm, "_cert4p1", None)
        skip_full_lm = (
            c4 is None
            and self.drafter_only
            and (lm.can_wide_draft_vocab or lm.can_draft_vocab)
            and os.environ.get("LAMQ_QWEN4_DFLASH2_DRAFT_VOCAB", "").strip().lower() not in ("0", "false", "no", "off")
        )
        self._full_lm_bound = not skip_full_lm
        if not skip_full_lm:
            for t_blk in range(1, 9):
                if rows >= 131072 and mpp:
                    rps, sg, ntg = (1, 32, 640) if (t_blk == 1 or t_blk >= 7) else (2, 32, 320)
                elif rows >= 65536 and mpp:
                    rps, sg, ntg = 2, 16, 640
                elif rows >= 16384 and mpp:
                    rps, sg, ntg = 2, 8, 640
                elif t_blk > 1:
                    rps, sg, ntg = (2, 4, 40) if m4 and rows <= 3072 else (1, 8, 160)
                else:
                    rps, sg, ntg = (2, 4, 160) if rows <= 3072 else (2, 8, 160)
                kname, ksrc = emit_dense_stage_metal_source(
                    st.n, st.fids, t_blk, rps, sg,
                    stage_rtr=st._stage_rtr, matrix_luts=st._matrix_luts, n_mats_cap=max(32, int(st.n_mats)),
                )
                self._compile_extra(kname, ksrc)
                stage_knames[t_blk - 1] = self._keep_str(kname)
                stage_sgs[t_blk - 1] = sg
                stage_ntgs[t_blk - 1] = ntg

        tail_mat_rows_arr = (ctypes.c_uint32 * 8)()
        if c4 is not None:
            for i, mr in enumerate(c4.mat_rows[:8]):
                tail_mat_rows_arr[i] = int(mr)
            mx.eval(
                c4.hi4, c4.lo1, c4.scales, c4.r2_norm, c4.lut32,
                c4.s_in, c4.mat_ends, c4.top_to_vocab, c4.tail_to_vocab,
            )
            ka.extend([
                c4.hi4, c4.lo1, c4.scales, c4.r2_norm, c4.lut32,
                c4.s_in, c4.mat_ends, c4.top_to_vocab, c4.tail_to_vocab,
            ])

        pre_q6_obj = getattr(lm, "_pre_q6", None)
        pre_q6_desc = _describe_linear(pre_q6_obj, ka) if (c4 is not None and pre_q6_obj is not None) else None
        if pre_q6_desc is None:
            pre_q6_desc = Q4LinearDesc()

        lm_desc = Q4LMHeadDesc(
            int(lm.V),
            int(b0["m"]),
            int(st.total_out),
            int(st.n_mats),
            1 if b0_w.dtype == mx.bfloat16 else 0,
            mx_ptr_view(b0_w),
            mx_ptr_view(s_in),
            mx_ptr_view(st.codes),
            mx_ptr_view(st.scales),
            mx_ptr_view(st.levels),
            mx_ptr_view(st.dims),
            lm_luts,
            mx_ptr_view(inv_p),
            stage_knames,
            stage_sgs,
            stage_ntgs,
            int(c4.n_mats) if c4 is not None else 0,
            int(c4.total_rows) if c4 is not None else 0,
            tail_mat_rows_arr,
            mx_ptr_view(c4.hi4) if c4 is not None else LamqPtrView(0, 0),
            mx_ptr_view(c4.lo1) if c4 is not None else LamqPtrView(0, 0),
            mx_ptr_view(c4.scales) if c4 is not None else LamqPtrView(0, 0),
            mx_ptr_view(c4.r2_norm) if c4 is not None else LamqPtrView(0, 0),
            mx_ptr_view(c4.lut32) if c4 is not None else LamqPtrView(0, 0),
            mx_ptr_view(c4.s_in) if c4 is not None else LamqPtrView(0, 0),
            mx_ptr_view(c4.mat_ends) if c4 is not None else LamqPtrView(0, 0),
            mx_ptr_view(c4.top_to_vocab) if c4 is not None else LamqPtrView(0, 0),
            mx_ptr_view(c4.tail_to_vocab) if c4 is not None else LamqPtrView(0, 0),
            pre_q6_desc,
        )

        # Bind every decoder layer (skipped when drafter_only=True!)
        n_layers = 0 if self.drafter_only else len(model.layers)
        is_split = bool(model.is_split and n_layers > 0)
        self._is_split = is_split
        self._has_dyn_pool = False
        self._bound_pool_gens = []
        tmp_split_keep: list[Any] = []
        layer_arr = (Q4LayerDesc * n_layers)() if n_layers > 0 else None
        for li, lyr in enumerate(model.layers if n_layers > 0 else ()):
            ld = Q4LayerDesc()
            ld.layer_idx = li
            ld.is_full_attn = 0 if lyr.layer_type == "linear_attention" else 1
            ld.has_ple = 1 if lyr.has_ple else 0
            ld.gdn_gate_sigmoid = 1 if cfg.output_gate_type == "sigmoid" else 0

            ahc = _describe_hc(lyr.attn_hc, ka)
            mhc = _describe_hc(lyr.mlp_hc, ka)
            if ahc is None or mhc is None:
                raise RuntimeError(f"Unsupported HC mixer on layer {li}")
            ld.attn_hc = ahc
            ld.mlp_hc = mhc

            if lyr.has_ple:
                pk = _describe_linear(lyr.ple_key_proj, ka)
                pv = _describe_linear(lyr.ple_value_proj, ka)
                if pk is None or pv is None:
                    raise RuntimeError(f"Unsupported PLE projections on layer {li}")
                ld.ple_key_proj = pk
                ld.ple_val_proj = pv
                nk = mx.contiguous(lyr.ple_norm_key)
                nq = mx.contiguous(lyr.ple_norm_query)
                nc = mx.contiguous(lyr.ple_norm_conv)
                cw = mx.contiguous(lyr.ple_conv_w.astype(mx.float32))
                mx.eval(nk, nq, nc, cw)
                ka.extend([nk, nq, nc, cw])
                ld.ple_norm_key = mx_ptr_view(nk)
                ld.ple_norm_query = mx_ptr_view(nq)
                ld.ple_norm_conv = mx_ptr_view(nc)
                ld.ple_conv_w = mx_ptr_view(cw)

            if ld.is_full_attn == 0:
                qkvz_src = (
                    lyr._qkvz_bf12 if getattr(lyr, "_qkvz_bf12", None) is not None
                    else (lyr._qkvz_w if getattr(lyr, "_qkvz_w", None) is not None else lyr.qkvz_fused)
                )
                qkvz = _describe_linear(qkvz_src, ka)
                outp = _describe_linear(lyr.out_proj, ka)
                if qkvz is None or outp is None:
                    raise RuntimeError(f"Unsupported GDN projections on layer {li}")
                ld.gdn_qkvz = qkvz
                ld.gdn_out_proj = outp
                ab = mx.contiguous(lyr.in_proj_ab.astype(mx.bfloat16))
                cw = mx.contiguous(lyr.conv_w.astype(mx.float32))
                ae = mx.contiguous(lyr.A_exp_neg.astype(mx.float32))
                db = mx.contiguous(lyr.dt_bias.astype(mx.float32))
                nw = mx.contiguous(lyr.gdn_norm_w_f32.astype(mx.float32))
                mx.eval(ab, cw, ae, db, nw)
                ka.extend([ab, cw, ae, db, nw])
                ld.gdn_in_proj_ab = mx_ptr_view(ab)
                ld.gdn_conv_w = mx_ptr_view(cw)
                ld.gdn_A_exp_neg = mx_ptr_view(ae)
                ld.gdn_dt_bias = mx_ptr_view(db)
                ld.gdn_norm_w = mx_ptr_view(nw)
            else:
                qp = _describe_linear(lyr.q_proj, ka)
                op = _describe_linear(lyr.o_proj, ka)
                if qp is None or op is None:
                    raise RuntimeError(f"Unsupported QSA projections on layer {li}")
                ld.qsa_q_proj = qp
                ld.qsa_o_proj = op
                kv_q8 = getattr(lyr, "_kv_idx_q8", None)
                qn = mx.contiguous(lyr.q_norm.astype(mx.bfloat16))
                kn = mx.contiguous(lyr.k_norm.astype(mx.bfloat16))
                iqn = mx.contiguous(lyr.idx_q_norm.astype(mx.bfloat16))
                ikn = mx.contiguous(lyr.idx_k_norm.astype(mx.bfloat16))
                if kv_q8 is not None:
                    kv_lin = _describe_linear(kv_q8, ka)
                    if kv_lin is None:
                        raise RuntimeError(f"Unsupported QSA kv_idx_q8 on layer {li}")
                    ld.qsa_kv_idx_lin = kv_lin
                    ld.qsa_kv_idx_w = LamqPtrView(0, 0)
                    mx.eval(qn, kn, iqn, ikn)
                    ka.extend([qn, kn, iqn, ikn])
                else:
                    kvi = mx.contiguous(lyr._kv_idx_w.astype(mx.bfloat16))
                    mx.eval(kvi, qn, kn, iqn, ikn)
                    ka.extend([kvi, qn, kn, iqn, ikn])
                    ld.qsa_kv_idx_w = mx_ptr_view(kvi)
                    ld.qsa_kv_idx_lin = Q4LinearDesc()
                ld.qsa_q_norm = mx_ptr_view(qn)
                ld.qsa_k_norm = mx_ptr_view(kn)
                ld.qsa_idx_q_norm = mx_ptr_view(iqn)
                ld.qsa_idx_k_norm = mx_ptr_view(ikn)

            # MoE
            mlp = lyr.mlp
            sh_gu = _describe_linear(mlp.shared_gu_fused, ka)
            sh_dn = _describe_linear(mlp.shared_down, ka)
            if sh_gu is None or sh_dn is None:
                raise RuntimeError(f"Unsupported shared expert projections on layer {li}")
            ld.sh_gu = sh_gu
            ld.sh_dn = sh_dn
            sgw = mx.contiguous(mlp.shared_gate_w.astype(mx.bfloat16))
            rw = mx.contiguous(mlp.router_w)
            gsin = mx.contiguous(mlp.gu_s_in.astype(mx.float32))
            if is_split:
                mx.eval(sgw, rw, gsin)
                ka.extend([sgw, rw, gsin])
                ld.sh_gate_w = mx_ptr_view(sgw)
                ld.router_w = mx_ptr_view(rw)
                ld.router_w_bf16 = 1 if rw.dtype == mx.bfloat16 else 0
                ld.gu_s_in = mx_ptr_view(gsin)
                sp = mlp._split_experts
                ld.split = self._build_split_layer_desc(li, sp, model.cold_store, ka, tmp_split_keep)
                if sp._dyn_pool is not None:
                    self._has_dyn_pool = True
                    self._bound_pool_gens.append(int(sp._dyn_pool._pool_gen))
                else:
                    self._bound_pool_gens.append(-1)
            else:
                dsin = mx.contiguous(mlp._dn_s_in_all.astype(mx.float32))
                mx.eval(sgw, rw, gsin, dsin)
                ka.extend([sgw, rw, gsin, dsin])
                ld.sh_gate_w = mx_ptr_view(sgw)
                ld.router_w = mx_ptr_view(rw)
                ld.router_w_bf16 = 1 if rw.dtype == mx.bfloat16 else 0
                ld.gu_s_in = mx_ptr_view(gsin)
                ld.dn_s_in_all = mx_ptr_view(dsin)
                gu_is_f456 = self._is_f456_side(mlp._gu_side)
                dn_is_f456 = self._is_f456_side(mlp._dn_side)
                ld.gu_side = self._build_moe_side_desc(mlp._gu_side, need_plan=(not gu_is_f456))
                ld.dn_side = self._build_moe_side_desc(mlp._dn_side, need_plan=(gu_is_f456 and not dn_is_f456))
            layer_arr[li] = ld

        self.has_gpu_embed = False
        has_gpu_embed = 0
        has_gpu_rows = 0
        emb_view = LamqPtrView(0, 0)
        rows_view = LamqPtrView(0, 0)
        if model.embed._gpu_dense is not None:
            has_gpu_embed = 1
            ed = mx.contiguous(model.embed._gpu_dense)
            mx.eval(ed)
            ka.append(ed)
            emb_view = mx_ptr_view(ed)
            if model.embed._gpu_rows is not None:
                has_gpu_rows = 1
                er = mx.contiguous(model.embed._gpu_rows.astype(mx.int32))
                mx.eval(er)
                ka.append(er)
                rows_view = mx_ptr_view(er)
        elif (
            os.environ.get("LAMQ_QWEN4_MMAP_GPU_EMBED", "1") != "0"
            and model.embed._stream is not None
            and model.embed._stream.dtype == "BF16"
            and model.embed._stream._mm_u2 is not None
        ):
            # Zero-copy MAP_SHARED clean-mmap MTLBuffer (~0 MB dirty RAM, 100% bit-exact BF16 GPU embed!).
            st_e = model.embed._stream
            mm_u2 = st_e._mm_u2
            has_gpu_embed = 1
            emb_view = LamqPtrView(int(mm_u2.ctypes.data), int(mm_u2.nbytes))
            ka.append(st_e)
            ka.append(mm_u2)
            if st_e.local_rows is not None:
                has_gpu_rows = 1
                er = mx.contiguous(mx.array(st_e.local_rows, dtype=mx.int32))
                mx.eval(er)
                ka.append(er)
                rows_view = mx_ptr_view(er)
        self.has_gpu_embed = bool(has_gpu_embed)
        self._auto_mmap_embed = (
            self.has_gpu_embed and model.embed._gpu_dense is None
            and "LAMQ_QWEN4_MMAP_GPU_EMBED" not in os.environ
            and 0 < apple_silicon_memory_bytes() < HIGH_RAM_BYTES
        )

        mdesc = Q4ModelDesc(
            n_layers,
            int(cfg.indexer_budget),
            int(cfg.indexer_compress_ratio),
            has_gpu_embed,
            has_gpu_rows,
            1 if is_split else 0,
            emb_view,
            rows_view,
            final_hc,
            lm_desc,
            layer_arr,
        )
        rc = self.lib.q4_engine_bind_model(self._handle, ctypes.byref(mdesc))
        del tmp_split_keep
        if rc != 0:
            raise RuntimeError(f"q4_engine_bind_model failed (rc={rc})")

    def _register_cache_buffers(self, cache: "Qwen4CacheMLX") -> int:
        """Share large MLX KV buffers with Metal without creating a second mapping."""
        registered = 0
        for buffers in (cache.k_cache, cache.v_cache, cache.qsa_k_cmp, cache.k_scale, cache.v_scale, cache.k_bias, cache.v_bias):
            for arr in buffers.values():
                if arr is None or arr.nbytes < 1 << 20:
                    continue
                try:
                    # kDLMetal exports an MTLBuffer. Keep the capsule alive through registration.
                    capsule = arr.__dlpack__(dl_device=(8, 0), copy=False)
                    header = _capsule_tensor(capsule, b"dltensor").contents
                except (AttributeError, BufferError, TypeError, ValueError, RuntimeError):
                    return registered  # Older MLX wheels can still wrap the CPU pointer.
                if header.device_type == 8:
                    registered += self.lib.q4_engine_register_cache_buffer(self._handle, mx_ptr_view(arr), header.data)
        return registered

    def _ensure_cache_ready(self, cache: "Qwen4CacheMLX", end_pos: int, record_hist: bool) -> dict[int, mx.array] | None:
        """Ensure all cache buffers exist, have capacity, are evaluated, and are uniquely owned for in-place Metal writes."""
        # O(1) steady-state fast path: skips 40-layer loop, ensure_capacity, and _ensure_rope every decode step!
        if (
            getattr(cache, "_native_owned", False)
            and not getattr(cache, "_native_aliased", False)
            and end_pos <= int(cache.cap)
            and end_pos <= int(self.model.cos_table.shape[0])
            and self._last_cache_key == (getattr(cache, "_cache_uid", id(cache)), getattr(cache, "_alloc_gen", 0))
            and self._last_rope_key == (id(self.model), getattr(self.model, "_rope_gen", int(self.model.cos_table.shape[0])))
            and (not record_hist or self._s_alt_pool is not None)
        ):
            return self._s_alt_pool if record_hist else None

        cache.ensure_capacity(end_pos, batch_size=1)
        self.prepare_embeddings(cache.cap)
        self.model._ensure_rope(end_pos)
        self._sync_dynamic_key("_last_rope_key", (id(self.model), getattr(self.model, "_rope_gen", int(self.model.cos_table.shape[0]))))
        cfg = self.model.config
        gs = cfg.indexer_compress_ratio
        bits = cache.bits
        to_eval: list[mx.array] = []
        sync = not getattr(cache, "_native_owned", False)
        detach = sync and getattr(cache, "_native_aliased", False)
        reallocated = False

        for li, lyr in enumerate(self.model.layers):
            if lyr.has_ple:
                pc = cache.ple_conv.get(li)
                if pc is None:
                    pc = mx.zeros((1, lyr.ple_state_len, cfg.hc_count * cfg.hidden_size), dtype=mx.bfloat16)
                    cache.ple_conv[li] = pc
                    to_eval.append(pc)
                    reallocated = True
                elif detach:
                    pc = _detach_unique(pc)
                    cache.ple_conv[li] = pc
                    to_eval.append(pc)
                    reallocated = True
            if lyr.layer_type == "linear_attention":
                gc = cache.gdn_conv.get(li)
                if gc is None:
                    gc = mx.zeros((1, 3, 8192), dtype=mx.bfloat16)
                    cache.gdn_conv[li] = gc
                    to_eval.append(gc)
                    reallocated = True
                elif detach:
                    gc = _detach_unique(gc)
                    cache.gdn_conv[li] = gc
                    to_eval.append(gc)
                    reallocated = True
                gr = cache.gdn_rec.get(li)
                if gr is None:
                    gr = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
                    cache.gdn_rec[li] = gr
                    to_eval.append(gr)
                    reallocated = True
                elif detach:
                    gr = _detach_unique(gr)
                    cache.gdn_rec[li] = gr
                    to_eval.append(gr)
                    reallocated = True
            else:
                if li not in cache.k_cache:
                    reallocated = True
                    if bits == 0:
                        cache.k_cache[li] = mx.zeros((1, 2, cache.cap, 256), dtype=mx.bfloat16)
                        cache.v_cache[li] = mx.zeros((1, 2, cache.cap, 256), dtype=mx.bfloat16)
                        to_eval.extend([cache.k_cache[li], cache.v_cache[li]])
                    else:
                        w_dim = 64 if bits == 8 else 32
                        cache.k_cache[li] = mx.zeros((1, 2, cache.cap, w_dim), dtype=mx.uint32)
                        cache.v_cache[li] = mx.zeros((1, 2, cache.cap, w_dim), dtype=mx.uint32)
                        cache.k_scale[li] = mx.zeros((1, 2, cache.cap, 8), dtype=mx.bfloat16)
                        cache.k_bias[li] = mx.zeros((1, 2, cache.cap, 8), dtype=mx.bfloat16)
                        cache.v_scale[li] = mx.zeros((1, 2, cache.cap, 8), dtype=mx.bfloat16)
                        cache.v_bias[li] = mx.zeros((1, 2, cache.cap, 8), dtype=mx.bfloat16)
                        to_eval.extend([
                            cache.k_cache[li], cache.v_cache[li],
                            cache.k_scale[li], cache.k_bias[li], cache.v_scale[li], cache.v_bias[li],
                        ])
                qr = cache.qsa_k_raw.get(li)
                if qr is None:
                    qr = mx.zeros((1, cache.raw_ring, 128), dtype=mx.bfloat16)
                    cache.qsa_k_raw[li] = qr
                    to_eval.append(qr)
                    reallocated = True
                elif detach:
                    qr = _detach_unique(qr)
                    cache.qsa_k_raw[li] = qr
                    to_eval.append(qr)
                    reallocated = True
                qc = cache.qsa_k_cmp.get(li)
                if qc is None:
                    qc = mx.zeros((1, cache.cap // gs, 128), dtype=mx.bfloat16)
                    cache.qsa_k_cmp[li] = qc
                    to_eval.append(qc)
                    reallocated = True
        if sync:
            # Flush any pending MLX prefill/tree/restore ops before binding raw Metal pointers!
            cache.materialize(*to_eval)
            if _ensure_contig_buffers((
                cache.ple_conv, cache.gdn_conv, cache.gdn_rec,
                cache.k_cache, cache.v_cache, cache.k_scale, cache.k_bias, cache.v_scale, cache.v_bias,
                cache.qsa_k_raw, cache.qsa_k_cmp,
            )):
                reallocated = True
            cache._native_cdesc_cache = {}
        elif to_eval:
            mx.eval(*to_eval)
            cache._native_cdesc_cache = {}
        if reallocated:
            cache._alloc_gen = getattr(cache, "_alloc_gen", 0) + 1
        self._sync_dynamic_key("_last_cache_key", (getattr(cache, "_cache_uid", id(cache)), getattr(cache, "_alloc_gen", 0)))
        if cache.cap >= 32768:
            self._register_cache_buffers(cache)
        cache._native_owned = True
        cache._native_aliased = False

        s_alt: dict[int, mx.array] | None = None
        if record_hist:
            if self._s_alt_pool is None:
                self._s_alt_pool = {
                    li: mx.zeros((1, 32, 128, 128), dtype=mx.float32)
                    for li, lyr in enumerate(self.model.layers)
                    if lyr.layer_type == "linear_attention"
                }
                mx.eval(*self._s_alt_pool.values())
            s_alt = self._s_alt_pool
        return s_alt

    def _build_cache_desc(self, cache: "Qwen4CacheMLX", s_alt: dict[int, mx.array] | None, *, swap_rec: bool = False) -> tuple[Q4CacheDesc, list[Any]]:
        gdn0 = next((li for li, lyr in enumerate(self.model.layers) if lyr.layer_type == "linear_attention"), -1)
        cd_map = getattr(cache, "_native_cdesc_cache", None)
        if cd_map is None:
            cd_map = {}
            cache._native_cdesc_cache = cd_map
        ckey = (
            self._handle,
            getattr(cache, "_cache_uid", id(cache)),
            getattr(cache, "_alloc_gen", 0),
            int(cache.cap),
            getattr(self.model, "_rope_gen", int(self.model.cos_table.shape[0])),
            id(cache.gdn_rec[gdn0]) if gdn0 >= 0 else 0,
            id(s_alt[gdn0]) if (s_alt is not None and gdn0 >= 0) else 0,
            swap_rec,
        )
        cached = cd_map.get(ckey)
        if cached is not None:
            return cached
        n = len(self.model.layers)
        Arr = LamqPtrView * n
        gdn_conv, gdn_rec, gdn_alt = Arr(), Arr(), Arr()
        ple_conv = Arr()
        kc, ks, kb, vc, vs, vb = Arr(), Arr(), Arr(), Arr(), Arr(), Arr()
        qraw, qcmp = Arr(), Arr()
        for li, lyr in enumerate(self.model.layers):
            if lyr.has_ple:
                ple_conv[li] = mx_ptr_view(cache.ple_conv[li])
            if lyr.layer_type == "linear_attention":
                gdn_conv[li] = mx_ptr_view(cache.gdn_conv[li])
                if s_alt is not None and swap_rec:
                    # For rollback: read S_prev (in s_alt), write S_kept into cache.gdn_rec!
                    gdn_rec[li] = mx_ptr_view(s_alt[li])
                    gdn_alt[li] = mx_ptr_view(cache.gdn_rec[li])
                else:
                    gdn_rec[li] = mx_ptr_view(cache.gdn_rec[li])
                    gdn_alt[li] = mx_ptr_view(s_alt[li]) if s_alt is not None else LamqPtrView(0, 0)
            else:
                kc[li] = mx_ptr_view(cache.k_cache[li])
                vc[li] = mx_ptr_view(cache.v_cache[li])
                qraw[li] = mx_ptr_view(cache.qsa_k_raw[li])
                qcmp[li] = mx_ptr_view(cache.qsa_k_cmp[li])
                if cache.bits:
                    ks[li] = mx_ptr_view(cache.k_scale[li])
                    kb[li] = mx_ptr_view(cache.k_bias[li])
                    vs[li] = mx_ptr_view(cache.v_scale[li])
                    vb[li] = mx_ptr_view(cache.v_bias[li])
        keep = [gdn_conv, gdn_rec, gdn_alt, ple_conv, kc, ks, kb, vc, vs, vb, qraw, qcmp]
        cdesc = Q4CacheDesc(
            int(cache.bits),
            int(cache.cap),
            int(cache.raw_ring),
            mx_ptr_view(self.model.cos_table),
            mx_ptr_view(self.model.sin_table),
            gdn_conv, gdn_rec, gdn_alt, ple_conv,
            kc, ks, kb, vc, vs, vb, qraw, qcmp,
        )
        if len(cd_map) >= 8:
            cd_map.clear()
        cd_map[ckey] = (cdesc, keep)
        return cdesc, keep

    @staticmethod
    def _f32_to_bf16_u16(emb_np: np.ndarray) -> np.ndarray:
        """Fast IEEE-754 float32 -> bfloat16 round-to-nearest-even (zero MLX dispatch!)."""
        f32_u32 = np.ascontiguousarray(emb_np, dtype=np.float32).view(np.uint32).reshape(-1)
        return ((f32_u32 + np.uint32(0x7FFF) + ((f32_u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)

    def _prepare_ple(
        self,
        ids_np: np.ndarray,
        cache: "Qwen4CacheMLX",
        *,
        record_hist: bool,
        pending_ple=None,
        prefetched_ple: dict[tuple[bytes, int], Any] | None = None,
        tree_plan: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray | None, Any, list[BaseException | None]]:
        """Prepare PLE rows either synchronously (1-CB when already ready) or overlapped with GPU Layer 0."""
        ple_layers = self.model._ple_layers
        err_box: list[BaseException | None] = [None]
        if not ple_layers:
            return None, None, err_box

        # Single PLE layer fast path (Layer 1 on Qwen4-35B-A3B): supports incremental prefetch + Layer-0 overlap!
        can_async = (
            len(ple_layers) == 1
            and not self.model.layers[0].has_ple
            and getattr(self.model, "_ple_pool", None) is not None
            and os.environ.get("LAMQ_QWEN4_ASYNC_PLE", "1") != "0"
        )
        if len(ple_layers) == 1:
            lyr = ple_layers[0]
            li = lyr.layer_idx
            pending = pending_ple.get(li) if pending_ple else None
            prev = cache.ple_ctx.get(li)
            if pending is not None:
                if (not can_async) or pending.done():
                    emb_np, prev_ctx, new_ctx = pending.result()
                    if tree_plan is not None:
                        cache.ple_ctx_hist[li] = (prev_ctx, ids_np)
                    else:
                        cache.ple_ctx[li] = new_ctx
                        if record_hist:
                            cache.ple_ctx_hist[li] = np.concatenate([prev_ctx, ids_np], axis=1)
                    return self._f32_to_bf16_u16(emb_np), None, err_box

                def _cb_pending(_user: int, dst_ptr: int) -> int:
                    try:
                        emb_np, prev_ctx, new_ctx = pending.result()
                        if tree_plan is not None:
                            cache.ple_ctx_hist[li] = (prev_ctx, ids_np)
                        else:
                            cache.ple_ctx[li] = new_ctx
                            if record_hist:
                                cache.ple_ctx_hist[li] = np.concatenate([prev_ctx, ids_np], axis=1)
                        u16 = self._f32_to_bf16_u16(emb_np)
                        ctypes.memmove(dst_ptr, int(u16.ctypes.data), int(u16.nbytes))
                        return 0
                    except BaseException as exc:
                        err_box[0] = exc
                        return -1

                return None, Q4_PLE_FILL_CB(_cb_pending), err_box

            # Resolve hits vs misses against optional incremental prefetch map (zero deadlock!).
            T = int(ids_np.shape[1])
            ngram_size = lyr.cfg.ngram_size
            ctx_len = ngram_size - 1
            eos_id = lyr.cfg.eos_token_id
            prev_arr = prev if prev is not None else np.full((1, ctx_len), eos_id, dtype=np.int64)
            hits: list[tuple[int, Any]] = []
            misses: list[int] = []
            new_ctx_pre: np.ndarray | None = None
            if prefetched_ple and int(ids_np.shape[0]) == 1:
                if tree_plan is None:
                    hist = np.concatenate([prev_arr, ids_np], axis=1)
                    new_ctx_pre = hist[:, -ctx_len:].copy()
                    for t in range(T):
                        ctx_t = np.ascontiguousarray(hist[:, t : t + ctx_len], dtype=np.int64)
                        fut = prefetched_ple.get((ctx_t.tobytes(), int(ids_np[0, t])))
                        if fut is not None:
                            hits.append((t, fut))
                        else:
                            misses.append(t)
                else:
                    parents: list[int] = tree_plan["parents"]
                    new_ctx_pre = prev_arr
                    for u in range(T):
                        ctx_u = np.empty((1, ctx_len), dtype=np.int64)
                        cur = parents[u]
                        for back in range(1, ctx_len + 1):
                            if cur >= 0:
                                ctx_u[0, ctx_len - back] = ids_np[0, cur]
                                cur = parents[cur]
                            else:
                                hist_off = 1 - (cur + 1)
                                idx_p = ctx_len - hist_off
                                ctx_u[0, ctx_len - back] = prev_arr[0, idx_p] if idx_p >= 0 else eos_id
                                cur -= 1
                        fut = prefetched_ple.get((ctx_u.tobytes(), int(ids_np[0, u])))
                        if fut is not None:
                            hits.append((u, fut))
                        else:
                            misses.append(u)

            # Fast 1-CB path when ALL T tokens are already prefetched and completed!
            if hits and not misses and all(f.done() for _, f in hits):
                out = np.empty((1, T, lyr.cfg.ple_embed_dim), dtype=np.float32)
                for pos, fut in hits:
                    out[0, pos] = fut.result()[0, 0]
                if tree_plan is not None:
                    cache.ple_ctx_hist[li] = (prev_arr, ids_np)
                else:
                    assert new_ctx_pre is not None
                    cache.ple_ctx[li] = new_ctx_pre
                    if record_hist:
                        cache.ple_ctx_hist[li] = np.concatenate([prev_arr, ids_np], axis=1)
                return self._f32_to_bf16_u16(out), None, err_box

            if can_async:
                pool = self.model._ple_pool
                if hits:
                    miss_fut = None
                    if misses:
                        # Compute exact n-gram IDs for missed positions and submit ONLY lookup_rows to pool!
                        if tree_plan is None:
                            from ..codec import compute_qwen4_ngram_ids_np
                            ng_all, _ = compute_qwen4_ngram_ids_np(
                                ids_np, prev_arr, lyr.ple_mult, lyr.ple_vsizes, lyr.ple_offsets,
                                eos_token_id=eos_id, ngram_size=ngram_size, heads_per_ngram=lyr.cfg.heads_per_ngram,
                            )
                        else:
                            parents = tree_plan["parents"]
                            hpn = lyr.cfg.heads_per_ngram
                            ng_all = np.empty((1, T, ctx_len * hpn), dtype=np.int64)
                            mixed = ids_np * lyr.ple_mult[0]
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
                                        earlier[0, u] = ids_np[0, cur]
                                    else:
                                        back = 1 + rem_hops
                                        earlier[0, u] = prev_arr[0, ctx_len - back] if back <= ctx_len else eos_id
                                previous = earlier if previous is None else np.where(previous == eos_id, eos_id, earlier)
                                mixed ^= previous * lyr.ple_mult[shift]
                                heads = slice((shift - 1) * hpn, shift * hpn)
                                out_h = ng_all[..., heads]
                                np.remainder(mixed[..., None], lyr.ple_vsizes[heads], out=out_h)
                                out_h += lyr.ple_offsets[heads]
                        ng_miss = np.ascontiguousarray(ng_all[:, misses, :])
                        miss_fut = pool.submit(lyr.ple_reader.lookup_rows, ng_miss)

                    def _cb_hybrid(_user: int, dst_ptr: int) -> int:
                        try:
                            out = np.empty((1, T, lyr.cfg.ple_embed_dim), dtype=np.float32)
                            if miss_fut is not None:
                                mrows = miss_fut.result().reshape(1, len(misses), lyr.cfg.ple_embed_dim)
                                for k_m, pos in enumerate(misses):
                                    out[0, pos] = mrows[0, k_m]
                            for pos, fut in hits:
                                out[0, pos] = fut.result()[0, 0]
                            if tree_plan is not None:
                                cache.ple_ctx_hist[li] = (prev_arr, ids_np)
                            else:
                                assert new_ctx_pre is not None
                                cache.ple_ctx[li] = new_ctx_pre
                                if record_hist:
                                    cache.ple_ctx_hist[li] = np.concatenate([prev_arr, ids_np], axis=1)
                            u16 = self._f32_to_bf16_u16(out)
                            ctypes.memmove(dst_ptr, int(u16.ctypes.data), int(u16.nbytes))
                            return 0
                        except BaseException as exc:
                            err_box[0] = exc
                            return -1

                    return None, Q4_PLE_FILL_CB(_cb_hybrid), err_box

                # Zero prefetched hits: submit full read_ple / read_ple_tree onto _ple_pool while Layer 0 runs!
                if tree_plan is not None:
                    full_fut = pool.submit(lyr.read_ple_tree, ids_np, prev, tree_plan)
                else:
                    full_fut = pool.submit(lyr.read_ple, ids_np, prev)

                def _cb_full(_user: int, dst_ptr: int) -> int:
                    try:
                        emb_np, prev_ctx, new_ctx = full_fut.result()
                        if tree_plan is not None:
                            cache.ple_ctx_hist[li] = (prev_ctx, ids_np)
                        else:
                            cache.ple_ctx[li] = new_ctx
                            if record_hist:
                                cache.ple_ctx_hist[li] = np.concatenate([prev_ctx, ids_np], axis=1)
                        u16 = self._f32_to_bf16_u16(emb_np)
                        ctypes.memmove(dst_ptr, int(u16.ctypes.data), int(u16.nbytes))
                        return 0
                    except BaseException as exc:
                        err_box[0] = exc
                        return -1

                return None, Q4_PLE_FILL_CB(_cb_full), err_box

        # Synchronous fallback (multi-PLE or LAMQ_QWEN4_ASYNC_PLE=0)
        ple_u16: np.ndarray | None = None
        for lyr in ple_layers:
            pending = pending_ple.get(lyr.layer_idx) if pending_ple else None
            if pending is not None:
                emb_np, prev_ctx, new_ctx = pending.result()
            elif prefetched_ple:
                emb_np, prev_ctx, new_ctx = lyr.read_ple_with_prefetched(
                    ids_np, cache.ple_ctx.get(lyr.layer_idx), prefetched_ple, tree_plan=tree_plan,
                )
            elif tree_plan is not None:
                emb_np, prev_ctx, new_ctx = lyr.read_ple_tree(ids_np, cache.ple_ctx.get(lyr.layer_idx), tree_plan)
            else:
                emb_np, prev_ctx, new_ctx = lyr.read_ple(ids_np, cache.ple_ctx.get(lyr.layer_idx))
            if tree_plan is not None:
                cache.ple_ctx_hist[lyr.layer_idx] = (prev_ctx, ids_np)
            else:
                cache.ple_ctx[lyr.layer_idx] = new_ctx
                if record_hist:
                    cache.ple_ctx_hist[lyr.layer_idx] = np.concatenate([prev_ctx, ids_np], axis=1)
            ple_u16 = self._f32_to_bf16_u16(emb_np)
        return ple_u16, None, err_box

    def forward(
        self,
        ids_np: np.ndarray,
        cache: "Qwen4CacheMLX",
        *,
        record_hist: bool = False,
        return_hidden: bool = False,
        return_wide_hidden: bool = False,
        logits_mode: str = "all",
        inputs_embeds: mx.array | None = None,
        aux_layer_ids: tuple[int, ...] | None = None,
        pending_ple=None,
        prefetched_ple=None,
    ):
        T = int(ids_np.shape[1])
        self.flush_deferred_gdn()
        start_pos = int(cache.seen_tokens)
        end_pos = start_pos + T
        s_alt = self._ensure_cache_ready(cache, end_pos, record_hist=record_hist)

        ple_u16, ple_cb, ple_err = self._prepare_ple(
            ids_np, cache, record_hist=record_hist, pending_ple=pending_ple, prefetched_ple=prefetched_ple,
        )

        # Token embeddings: GPU-resident table OR streamed BF16 uint16 direct copy OR mx.array inputs_embeds
        x_emb_mx: mx.array | None = None
        x_emb_u16: np.ndarray | None = None
        use_x_emb = 0
        if inputs_embeds is not None:
            x_emb_mx = mx.contiguous(inputs_embeds.astype(mx.bfloat16))
            mx.eval(x_emb_mx)
            use_x_emb = 1
        elif not self.has_gpu_embed:
            stream = self.model.embed._stream
            if stream is not None and stream.dtype == "BF16":
                x_emb_u16 = np.ascontiguousarray(stream.lookup_bits(ids_np), dtype=np.uint16)
            else:
                x_emb_mx = mx.contiguous(self.model.embed.lookup_np(ids_np).astype(mx.bfloat16))
                mx.eval(x_emb_mx)
            use_x_emb = 1

        lm_mode_i = {"none": 0, "last": 1, "all": 2}[logits_mode]
        t_lm = (1 if lm_mode_i == 1 else T) if lm_mode_i != 0 else 0

        aux_mask = 0
        aux_final = 0
        aux_slots = 0
        if aux_layer_ids is not None:
            n_layers = len(self.model.layers)
            for lid in aux_layer_ids:
                cap_li = lid + 1
                if cap_li < n_layers:
                    aux_mask |= (1 << cap_li)
                    aux_slots += 1
                elif cap_li == n_layers:
                    aux_final = 1
                    aux_slots += 1

        cdesc, keep_c = self._build_cache_desc(cache, s_alt, swap_rec=False)
        tok_arr = (ctypes.c_int32 * 16)()
        for t in range(T):
            tok_arr[t] = int(ids_np[0, t])

        fargs = Q4ForwardArgs(
            T,
            start_pos,
            1 if record_hist else 0,
            lm_mode_i,
            use_x_emb,
            0,  # compute_argmax
            tok_arr,
            ctypes.c_void_p(int(x_emb_u16.ctypes.data)) if x_emb_u16 is not None else None,
            ctypes.c_void_p(int(ple_u16.ctypes.data)) if ple_u16 is not None else None,
            mx_ptr_view(x_emb_mx),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),  # writes to persistent io_buf (zero mx.zeros GPU fill!)
            LamqPtrView(0, T * 8192 * 2) if return_wide_hidden else LamqPtrView(0, 0),
            LamqPtrView(0, T * 2048 * 2) if (return_hidden and not return_wide_hidden and aux_layer_ids is None) else LamqPtrView(0, 0),
            aux_mask,
            aux_final,
            LamqPtrView(0, T * aux_slots * 2048 * 2) if aux_slots > 0 else LamqPtrView(0, 0),
        )
        if ple_cb is not None:
            fargs.ple_fill_cb = ple_cb
        rc = self._run_forward(cdesc, fargs)
        del keep_c, ple_cb
        if ple_err[0] is not None:
            raise ple_err[0]
        if rc != 0:
            raise RuntimeError(f"q4_engine_forward failed (rc={rc})")

        cache.seen_tokens = end_pos
        # The general forward always records in the first half.
        cache._gdn_last_write_off = 0
        cache._gdn_last_deferred_write = False
        if record_hist and s_alt is not None:
            for li in list(s_alt.keys()):
                cache.gdn_rec[li], s_alt[li] = s_alt[li], cache.gdn_rec[li]
            cache._native_rollback = (self, start_pos, T)
        else:
            cache._native_rollback = None

        logits_out = mx.array(self._io_logits_np[:t_lm])[None] if lm_mode_i != 0 else None
        if aux_layer_ids is not None:
            aux_ptr = self.lib.q4_engine_io_aux_ptr(self._handle, aux_slots)
            aux_u16 = np.ctypeslib.as_array(
                ctypes.cast(aux_ptr, ctypes.POINTER(ctypes.c_uint16)),
                shape=(T, aux_slots * 2048),
            )
            aux_out = mx.array(aux_u16).view(mx.bfloat16)[None]
            return logits_out, aux_out
        if return_wide_hidden:
            wide_out = mx.array(self._io_wide_u16[:T]).view(mx.bfloat16)[None]
            return logits_out, wide_out
        if return_hidden:
            fin_out = mx.array(self._io_final_u16[:T]).view(mx.bfloat16)[None]
            return logits_out, fin_out
        return logits_out

    def forward_greedy_token(
        self,
        tok_id: int,
        cache: "Qwen4CacheMLX",
        *,
        pending_ple=None,
        prefetched_ple=None,
    ) -> int:
        """Ultra-fast T=1 greedy decode returning the next token ID directly from unified memory (ZERO MLX ops!)."""
        self.flush_deferred_gdn()
        ids_np = np.array([[int(tok_id)]], dtype=np.int64)
        start_pos = int(cache.seen_tokens)
        end_pos = start_pos + 1
        self._ensure_cache_ready(cache, end_pos, record_hist=False)

        ple_u16, ple_cb, ple_err = self._prepare_ple(
            ids_np, cache, record_hist=False, pending_ple=pending_ple, prefetched_ple=prefetched_ple,
        )

        x_emb_u16: np.ndarray | None = None
        x_emb_mx: mx.array | None = None
        use_x_emb = 0
        if not self.has_gpu_embed:
            stream = self.model.embed._stream
            if stream is not None and stream.dtype == "BF16":
                x_emb_u16 = np.ascontiguousarray(stream.lookup_bits(ids_np), dtype=np.uint16)
            else:
                x_emb_mx = mx.contiguous(self.model.embed.lookup_np(ids_np).astype(mx.bfloat16))
                mx.eval(x_emb_mx)
            use_x_emb = 1

        cdesc, keep_c = self._build_cache_desc(cache, None, swap_rec=False)
        tok_arr = (ctypes.c_int32 * 16)()
        tok_arr[0] = int(tok_id)
        fargs = Q4ForwardArgs(
            1, start_pos, 0, 2, use_x_emb, 1, tok_arr,
            ctypes.c_void_p(int(x_emb_u16.ctypes.data)) if x_emb_u16 is not None else None,
            ctypes.c_void_p(int(ple_u16.ctypes.data)) if ple_u16 is not None else None,
            mx_ptr_view(x_emb_mx),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            0, 0,
            LamqPtrView(0, 0),
        )
        if ple_cb is not None:
            fargs.ple_fill_cb = ple_cb
        rc = self._run_forward(cdesc, fargs)
        del keep_c, ple_cb
        if ple_err[0] is not None:
            raise ple_err[0]
        if rc != 0:
            raise RuntimeError(f"q4_engine_forward(greedy) failed (rc={rc})")
        cache.seen_tokens = end_pos
        cache._native_rollback = None
        return int(fargs.argmax_out[0])

    def sample_io_logits(
        self,
        T: int,
        V: int,
        *,
        temp: float,
        min_p: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        u_arr: np.ndarray,
        inclusive_top_p: bool = True,
        write_sparse_q: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Sample `[T, V]` logits currently resident in `io_buf` directly on Metal 4 GPU (ZERO copy!)."""
        u_f32 = np.ascontiguousarray(u_arr, dtype=np.float32)
        out_tok = np.zeros(T, dtype=np.uint32)
        out_prob = np.zeros(T, dtype=np.float32)
        out_q_cnt = np.zeros(T, dtype=np.uint32) if write_sparse_q else None
        out_q_ids = np.zeros((T, 1024), dtype=np.uint32) if write_sparse_q else None
        out_q_probs = np.zeros((T, 1024), dtype=np.float32) if write_sparse_q else None
        flags = (1 if inclusive_top_p else 0) | (4 if write_sparse_q else 0)
        cfg = LamqSampleCfg(
            T=int(T),
            V=int(V),
            temp=float(temp),
            min_p=float(min_p),
            top_p=float(top_p),
            top_k=int(top_k),
            flags=flags,
            n_parts=64,
        )
        rc = self.lib.q4_engine_sample_io_logits(
            self._handle,
            ctypes.byref(cfg),
            u_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            out_prob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None,
            None,
            out_q_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if out_q_cnt is not None else None,
            out_q_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if out_q_ids is not None else None,
            out_q_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_q_probs is not None else None,
        )
        if rc != 0:
            raise RuntimeError(f"q4_engine_sample_io_logits failed (rc={rc})")
        return out_tok, out_prob, out_q_cnt, out_q_ids, out_q_probs

    def forward_sample_token(
        self,
        tok_id: int,
        cache: "Qwen4CacheMLX",
        *,
        temp: float,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        u_val: float = 0.5,
        pending_ple=None,
        prefetched_ple=None,
    ) -> int:
        """Pure Metal 4 T=1 sampled decode: forward + GPU top_k/top_p/min_p draw with ZERO MLX logits copy!"""
        self.flush_deferred_gdn()
        ids_np = np.array([[int(tok_id)]], dtype=np.int64)
        start_pos = int(cache.seen_tokens)
        end_pos = start_pos + 1
        self._ensure_cache_ready(cache, end_pos, record_hist=False)

        ple_u16, ple_cb, ple_err = self._prepare_ple(
            ids_np, cache, record_hist=False, pending_ple=pending_ple, prefetched_ple=prefetched_ple,
        )

        x_emb_u16: np.ndarray | None = None
        x_emb_mx: mx.array | None = None
        use_x_emb = 0
        if not self.has_gpu_embed:
            stream = self.model.embed._stream
            if stream is not None and stream.dtype == "BF16":
                x_emb_u16 = np.ascontiguousarray(stream.lookup_bits(ids_np), dtype=np.uint16)
            else:
                x_emb_mx = mx.contiguous(self.model.embed.lookup_np(ids_np).astype(mx.bfloat16))
                mx.eval(x_emb_mx)
            use_x_emb = 1

        cdesc, keep_c = self._build_cache_desc(cache, None, swap_rec=False)
        tok_arr = (ctypes.c_int32 * 16)()
        tok_arr[0] = int(tok_id)
        use_1cb = 1 <= int(top_k) <= 64 and float(temp) > 0.0
        fargs = Q4ForwardArgs(
            1, start_pos, 0, 2, use_x_emb, 0, tok_arr,
            ctypes.c_void_p(int(x_emb_u16.ctypes.data)) if x_emb_u16 is not None else None,
            ctypes.c_void_p(int(ple_u16.ctypes.data)) if ple_u16 is not None else None,
            mx_ptr_view(x_emb_mx),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            0, 0,
            LamqPtrView(0, 0),
        )
        if use_1cb:
            fargs.sample_mode = 1
            fargs.sample_top_k = int(top_k)
            fargs.sample_write_q = 0
            fargs.sample_temp = float(temp)
            fargs.sample_top_p = float(top_p)
            fargs.sample_min_p = float(min_p)
            fargs.sample_u[0] = float(u_val)
        if ple_cb is not None:
            fargs.ple_fill_cb = ple_cb
        rc = self._run_forward(cdesc, fargs)
        del keep_c, ple_cb
        if ple_err[0] is not None:
            raise ple_err[0]
        if rc != 0:
            raise RuntimeError(f"q4_engine_forward(sample) failed (rc={rc})")
        cache.seen_tokens = end_pos
        cache._native_rollback = None
        if use_1cb:
            return int(fargs.sample_tok_out[0])
        toks, _, _, _, _ = self.sample_io_logits(
            1, int(self.model.lm_head.V),
            temp=temp, min_p=min_p, top_p=top_p, top_k=top_k,
            u_arr=np.array([u_val], dtype=np.float32),
            inclusive_top_p=True,
            write_sparse_q=False,
        )
        return int(toks[0])

    def forward_verify_sampled(
        self,
        ids_np: np.ndarray,
        cache: "Qwen4CacheMLX",
        *,
        temp: float,
        top_p: float,
        top_k: int,
        proposals: list[int],
        draft_q_sel: np.ndarray | None,
        draft_mode: int,
        draft_q_cnt: np.ndarray | None,
        draft_q_stride: int,
        draft_q_ids_np: np.ndarray | None,
        draft_q_probs_np: np.ndarray | None,
        u_accept: np.ndarray,
        u_final: float,
        min_p: float = 0.0,
        record_hist: bool = True,
        return_hidden: bool = False,
        return_wide_hidden: bool = False,
        inputs_embeds: mx.array | None = None,
        aux_layer_ids: tuple[int, ...] | None = None,
        skip_aux_copy: bool = False,
        skip_wide_copy: bool = False,
        pending_ple=None,
        prefetched_ple=None,
        defer_gdn_write: bool = False,
    ) -> tuple[list[int], int, mx.array | None]:
        """Verify sampled proposals with the exact sparse Leviathan rule for up to 16 target rows."""
        T = int(ids_np.shape[1])
        K = len(proposals)
        use_1cb_verify = 1 <= int(top_k) <= 64 and float(temp) > 0.0
        # The sparse verifier can finish on a proposal. The full-logit
        # verifier always needs a separate bonus row.
        if not 1 <= T <= 16 or not (T == K + 1 or (use_1cb_verify and T == K)):
            raise ValueError("Invalid number of target rows for sampled proposals")
        use_defer_w = bool(defer_gdn_write and record_hist and not self.model.is_split)
        if record_hist:
            gdn_woff, gdn_npend, gdn_pend_pk = self._pack_gdn_pending(cache, append_rows=T if use_defer_w else 0)
        else:
            self.flush_deferred_gdn()
            gdn_woff, gdn_npend, gdn_pend_pk = 0, 0, (ctypes.c_uint8 * 16)()
        start_pos = int(cache.seen_tokens)
        end_pos = start_pos + T
        s_alt = self._ensure_cache_ready(cache, end_pos, record_hist=(record_hist and not use_defer_w))

        ple_u16, ple_cb, ple_err = self._prepare_ple(
            ids_np, cache, record_hist=record_hist, pending_ple=pending_ple, prefetched_ple=prefetched_ple,
        )

        x_emb_mx: mx.array | None = None
        x_emb_u16: np.ndarray | None = None
        use_x_emb = 0
        if inputs_embeds is not None:
            x_emb_mx = mx.contiguous(inputs_embeds.astype(mx.bfloat16))
            mx.eval(x_emb_mx)
            use_x_emb = 1
        elif not self.has_gpu_embed:
            stream = self.model.embed._stream
            if stream is not None and stream.dtype == "BF16":
                x_emb_u16 = np.ascontiguousarray(stream.lookup_bits(ids_np), dtype=np.uint16)
            else:
                x_emb_mx = mx.contiguous(self.model.embed.lookup_np(ids_np).astype(mx.bfloat16))
                mx.eval(x_emb_mx)
            use_x_emb = 1

        aux_mask = 0
        aux_final = 0
        aux_slots = 0
        if aux_layer_ids is not None:
            n_layers = len(self.model.layers)
            for lid in aux_layer_ids:
                cap_li = lid + 1
                if cap_li < n_layers:
                    aux_mask |= (1 << cap_li)
                    aux_slots += 1
                elif cap_li == n_layers:
                    aux_final = 1
                    aux_slots += 1

        cdesc, keep_c = self._build_cache_desc(cache, s_alt, swap_rec=False)
        tok_arr = (ctypes.c_int32 * 16)()
        for t in range(T):
            tok_arr[t] = int(ids_np[0, t])

        fargs = Q4ForwardArgs(
            T, start_pos, 1 if record_hist else 0, 2, use_x_emb, 0, tok_arr,
            ctypes.c_void_p(int(x_emb_u16.ctypes.data)) if x_emb_u16 is not None else None,
            ctypes.c_void_p(int(ple_u16.ctypes.data)) if ple_u16 is not None else None,
            mx_ptr_view(x_emb_mx),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            LamqPtrView(0, T * 8192 * 2) if return_wide_hidden else LamqPtrView(0, 0),
            LamqPtrView(0, T * 2048 * 2) if (return_hidden and not return_wide_hidden and aux_layer_ids is None) else LamqPtrView(0, 0),
            aux_mask,
            aux_final,
            LamqPtrView(0, T * aux_slots * 2048 * 2) if aux_slots > 0 else LamqPtrView(0, 0),
        )
        if use_1cb_verify:
            fargs.sample_mode = 1
            fargs.sample_top_k = int(top_k)
            fargs.sample_write_q = 1
            fargs.sample_temp = float(temp)
            fargs.sample_top_p = float(top_p)
            fargs.sample_min_p = float(min_p)
            for t in range(T):
                fargs.sample_u[t] = float(u_final)
        if ple_cb is not None:
            fargs.ple_fill_cb = ple_cb
        fargs.gdn_write_off = gdn_woff
        fargs.gdn_n_pending = gdn_npend
        fargs.gdn_pend_slots = gdn_pend_pk
        fargs.gdn_defer_write = 1 if use_defer_w else 0
        rc = self._run_forward(cdesc, fargs)
        del keep_c, ple_cb
        if ple_err[0] is not None:
            raise ple_err[0]
        if rc != 0:
            raise RuntimeError(f"q4_engine_forward(verify_sampled) failed (rc={rc})")

        cache.seen_tokens = end_pos
        if gdn_npend > 0:
            cache._gdn_pending_slots = []
            cache._gdn_pending = 0
            if self._gdn_pending_cache is cache:
                self._gdn_pending_cache = None
        cache._gdn_last_write_off = gdn_woff
        cache._gdn_last_deferred_write = use_defer_w
        if record_hist and use_defer_w:
            cache._native_rollback = (self, start_pos, T)
        elif record_hist and s_alt is not None:
            for li in list(s_alt.keys()):
                cache.gdn_rec[li], s_alt[li] = s_alt[li], cache.gdn_rec[li]
            cache._native_rollback = (self, start_pos, T)
        else:
            cache._native_rollback = None
        cache._native_tree_commit = None

        if use_1cb_verify:
            # Exact sparse Leviathan verification on CPU over <= 64 target support tokens (< 3 us, ZERO 2nd GPU CB!)
            p_ids_all = self._io_topk_ids_u32
            p_prs_all = self._io_topk_probs_f32
            n_match = K
            for j in range(K):
                ptok = int(proposals[j])
                pc = int(fargs.sample_q_cnt_out[j])
                pv = 0.0
                row_ids = p_ids_all[j]
                row_prs = p_prs_all[j]
                for idx_p in range(pc):
                    if int(row_ids[idx_p]) == ptok:
                        pv = float(row_prs[idx_p])
                        break
                qv = 1.0 if draft_mode == 0 else (float(draft_q_sel[j]) if draft_q_sel is not None else 0.0)
                uv = float(u_accept[j]) if K > 0 else 0.5
                if not (qv > 0.0 and ((pv >= qv) or (uv * qv < pv))):
                    n_match = j
                    break
            if n_match == K:
                final_tok = int(fargs.sample_tok_out[K]) if K < T else None
            else:
                m = n_match
                pc = int(fargs.sample_q_cnt_out[m])
                row_ids = p_ids_all[m]
                row_prs = p_prs_all[m]
                if draft_mode == 0:
                    q_map = {int(proposals[m]): 1.0}
                else:
                    qc_m = int(draft_q_cnt[m]) if draft_q_cnt is not None else 0
                    q_map = {}
                    if qc_m > 0 and draft_q_ids_np is not None and draft_q_probs_np is not None:
                        qids_m = draft_q_ids_np[m]
                        qprs_m = draft_q_probs_np[m]
                        for iq in range(qc_m):
                            tid_q = int(qids_m[iq])
                            q_map[tid_q] = q_map.get(tid_q, 0.0) + float(qprs_m[iq])
                res_items: list[tuple[int, float]] = []
                tot_r = 0.0
                for idx_p in range(pc):
                    tid_p = int(row_ids[idx_p])
                    rv = float(row_prs[idx_p]) - q_map.get(tid_p, 0.0)
                    if rv > 0.0:
                        res_items.append((tid_p, rv))
                        tot_r += rv
                if tot_r <= 0.0 or not res_items:
                    final_tok = int(fargs.sample_tok_out[m])
                else:
                    res_items.sort(key=lambda x: x[0])
                    u_tgt = min(max(float(u_final), 0.0), 0.99999994) * tot_r
                    acc_r = 0.0
                    final_tok = res_items[-1][0]
                    for tid_p, rv in res_items:
                        acc_r += rv
                        if acc_r > u_tgt:
                            final_tok = tid_p
                            break
            accepted = proposals[:n_match]
            if final_tok is not None:
                accepted.append(final_tok)
        else:
            prop_u32 = np.ascontiguousarray(proposals, dtype=np.uint32)
            qsel_f32 = np.ascontiguousarray(draft_q_sel, dtype=np.float32) if draft_q_sel is not None else None
            qcnt_u32 = np.ascontiguousarray(draft_q_cnt, dtype=np.uint32) if draft_q_cnt is not None else None
            qids_c = np.ascontiguousarray(draft_q_ids_np, dtype=np.uint32) if (draft_mode == 1 and draft_q_ids_np is not None) else None
            qprs_c = np.ascontiguousarray(draft_q_probs_np, dtype=np.float32) if (draft_mode == 1 and draft_q_probs_np is not None) else None
            qids_view = LamqPtrView(int(qids_c.ctypes.data), int(qids_c.nbytes)) if qids_c is not None else LamqPtrView(0, 0)
            qprs_view = LamqPtrView(int(qprs_c.ctypes.data), int(qprs_c.nbytes)) if qprs_c is not None else LamqPtrView(0, 0)
            uacc_f32 = np.ascontiguousarray(u_accept, dtype=np.float32)

            cfg = LamqSampleCfg(
                T=T,
                V=int(self.model.lm_head.V),
                temp=float(temp),
                min_p=float(min_p),
                top_p=float(top_p),
                top_k=int(top_k),
                flags=1,
                n_parts=64,
            )
            out_m = ctypes.c_uint32(0)
            out_f = ctypes.c_uint32(0)
            rc_v = self.lib.q4_engine_verify_io_logits(
                self._handle,
                ctypes.byref(cfg),
                int(K),
                prop_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if K > 0 else None,
                qsel_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if qsel_f32 is not None else None,
                int(draft_mode),
                qcnt_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if qcnt_u32 is not None else None,
                int(draft_q_stride),
                qids_view,
                qprs_view,
                uacc_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if K > 0 else None,
                ctypes.c_float(float(u_final)),
                ctypes.byref(out_m),
                ctypes.byref(out_f),
            )
            if rc_v != 0:
                raise RuntimeError(f"q4_engine_verify_io_logits failed (rc={rc_v})")
            n_match = int(out_m.value)
            accepted = proposals[:n_match] + [int(out_f.value)]

        if aux_layer_ids is not None:
            if skip_aux_copy:
                return accepted, n_match, None
            aux_u16 = np.ctypeslib.as_array(
                ctypes.cast(self.lib.q4_engine_io_aux_ptr(self._handle, aux_slots), ctypes.POINTER(ctypes.c_uint16)),
                shape=(T, aux_slots * 2048),
            )
            return accepted, n_match, mx.array(aux_u16.copy()).view(mx.bfloat16)[None]
        if return_wide_hidden:
            if skip_wide_copy:
                return accepted, n_match, None
            return accepted, n_match, mx.array(self._io_wide_u16[:T]).view(mx.bfloat16)[None]
        if return_hidden:
            return accepted, n_match, mx.array(self._io_final_u16[:T]).view(mx.bfloat16)[None]
        return accepted, n_match, None

    def forward_verify_greedy(
        self,
        ids_np: np.ndarray,
        cache: "Qwen4CacheMLX",
        *,
        record_hist: bool = True,
        return_hidden: bool = False,
        return_wide_hidden: bool = False,
        inputs_embeds: mx.array | None = None,
        aux_layer_ids: tuple[int, ...] | None = None,
        skip_aux_copy: bool = False,
        skip_wide_copy: bool = False,
        pending_ple=None,
        prefetched_ple=None,
        defer_gdn_write: bool = False,
    ) -> tuple[list[int], mx.array | None]:
        """Compute greedy token IDs for up to 16 target rows without copying logits."""
        T = int(ids_np.shape[1])
        use_defer_w = bool(defer_gdn_write and record_hist and not self.model.is_split)
        if record_hist:
            gdn_woff, gdn_npend, gdn_pend_pk = self._pack_gdn_pending(cache)
        else:
            self.flush_deferred_gdn()
            gdn_woff, gdn_npend, gdn_pend_pk = 0, 0, (ctypes.c_uint8 * 16)()
        start_pos = int(cache.seen_tokens)
        end_pos = start_pos + T
        s_alt = self._ensure_cache_ready(cache, end_pos, record_hist=(record_hist and not use_defer_w))

        ple_u16, ple_cb, ple_err = self._prepare_ple(
            ids_np, cache, record_hist=record_hist, pending_ple=pending_ple, prefetched_ple=prefetched_ple,
        )

        x_emb_mx: mx.array | None = None
        x_emb_u16: np.ndarray | None = None
        use_x_emb = 0
        if inputs_embeds is not None:
            x_emb_mx = mx.contiguous(inputs_embeds.astype(mx.bfloat16))
            mx.eval(x_emb_mx)
            use_x_emb = 1
        elif not self.has_gpu_embed:
            stream = self.model.embed._stream
            if stream is not None and stream.dtype == "BF16":
                x_emb_u16 = np.ascontiguousarray(stream.lookup_bits(ids_np), dtype=np.uint16)
            else:
                x_emb_mx = mx.contiguous(self.model.embed.lookup_np(ids_np).astype(mx.bfloat16))
                mx.eval(x_emb_mx)
            use_x_emb = 1

        aux_mask = 0
        aux_final = 0
        aux_slots = 0
        if aux_layer_ids is not None:
            n_layers = len(self.model.layers)
            for lid in aux_layer_ids:
                cap_li = lid + 1
                if cap_li < n_layers:
                    aux_mask |= (1 << cap_li)
                    aux_slots += 1
                elif cap_li == n_layers:
                    aux_final = 1
                    aux_slots += 1

        cdesc, keep_c = self._build_cache_desc(cache, s_alt, swap_rec=False)
        tok_arr = (ctypes.c_int32 * 16)()
        for t in range(T):
            tok_arr[t] = int(ids_np[0, t])

        fargs = Q4ForwardArgs(
            T, start_pos, 1 if record_hist else 0, 2, use_x_emb, 1, tok_arr,
            ctypes.c_void_p(int(x_emb_u16.ctypes.data)) if x_emb_u16 is not None else None,
            ctypes.c_void_p(int(ple_u16.ctypes.data)) if ple_u16 is not None else None,
            mx_ptr_view(x_emb_mx),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            LamqPtrView(0, T * 8192 * 2) if return_wide_hidden else LamqPtrView(0, 0),
            LamqPtrView(0, T * 2048 * 2) if (return_hidden and not return_wide_hidden and aux_layer_ids is None) else LamqPtrView(0, 0),
            aux_mask,
            aux_final,
            LamqPtrView(0, T * aux_slots * 2048 * 2) if aux_slots > 0 else LamqPtrView(0, 0),
        )
        if ple_cb is not None:
            fargs.ple_fill_cb = ple_cb
        fargs.gdn_write_off = gdn_woff
        fargs.gdn_n_pending = gdn_npend
        fargs.gdn_pend_slots = gdn_pend_pk
        fargs.gdn_defer_write = 1 if use_defer_w else 0
        rc = self._run_forward(cdesc, fargs)
        del keep_c, ple_cb
        if ple_err[0] is not None:
            raise ple_err[0]
        if rc != 0:
            raise RuntimeError(f"q4_engine_forward(verify_greedy) failed (rc={rc})")

        cache.seen_tokens = end_pos
        if gdn_npend > 0:
            cache._gdn_pending_slots = []
            cache._gdn_pending = 0
            if self._gdn_pending_cache is cache:
                self._gdn_pending_cache = None
        cache._gdn_last_write_off = gdn_woff
        cache._gdn_last_deferred_write = use_defer_w
        if record_hist and use_defer_w:
            cache._native_rollback = (self, start_pos, T)
        elif record_hist and s_alt is not None:
            for li in list(s_alt.keys()):
                cache.gdn_rec[li], s_alt[li] = s_alt[li], cache.gdn_rec[li]
            cache._native_rollback = (self, start_pos, T)
        else:
            cache._native_rollback = None
        cache._native_tree_commit = None

        toks = [int(fargs.argmax_out[t]) for t in range(T)]
        if aux_layer_ids is not None:
            if skip_aux_copy:
                return toks, None
            aux_ptr = self.lib.q4_engine_io_aux_ptr(self._handle, aux_slots)
            aux_u16 = np.ctypeslib.as_array(
                ctypes.cast(aux_ptr, ctypes.POINTER(ctypes.c_uint16)),
                shape=(T, aux_slots * 2048),
            )
            return toks, mx.array(aux_u16).view(mx.bfloat16)[None]
        if return_wide_hidden:
            if skip_wide_copy:
                return toks, None
            return toks, mx.array(self._io_wide_u16[:T]).view(mx.bfloat16)[None]
        if return_hidden:
            return toks, mx.array(self._io_final_u16[:T]).view(mx.bfloat16)[None]
        return toks, None

    def forward_verify_tree_greedy(
        self,
        ids_np: np.ndarray,
        cache: "Qwen4CacheMLX",
        spec_tree: Any,
        *,
        return_wide_hidden: bool = True,
        skip_wide_copy: bool = False,
        prefetched_ple=None,
    ) -> tuple[list[int], mx.array | None]:
        """Single-CB DFS-preorder SpecTree greedy verification (`T=1..16`, 0 B extra RAM, leaves cache untouched until commit_tree!)."""
        gdn_woff, gdn_npend, gdn_pend_pk = self._pack_gdn_pending(cache, for_tree=True)
        T = int(ids_np.shape[1])
        assert 1 <= T <= 16
        start_pos = int(cache.seen_tokens)
        end_pos = start_pos + T
        # Tree verify leaves cache.gdn_rec untouched (except committing prev pending slots) -> record_hist=False avoids allocating s_alt!
        self._ensure_cache_ready(cache, end_pos, record_hist=False)

        parents = list(spec_tree.parents)
        child_counts = list(spec_tree.child_counts)
        depths = [0] * T
        for u in range(1, T):
            depths[u] = depths[parents[u]] + 1
        depths_packed = (ctypes.c_uint32 * 2)()
        for u in range(T):
            depths_packed[u >> 3] |= (depths[u] & 0xF) << ((u & 7) * 4)
        anc_arr = (ctypes.c_uint32 * 8)()
        for u, m_bits in enumerate(spec_tree.tree_mask):
            anc_arr[u >> 1] |= (int(m_bits) & 0xFFFF) << ((u & 1) * 16)
        gdn_anc = (ctypes.c_int32 * 48)()
        for u in range(T):
            a2 = parents[u]
            a1 = parents[a2] if a2 >= 0 else a2 - 1
            a0 = parents[a1] if a1 >= 0 else a1 - 1
            gdn_anc[u * 3 + 0] = a0
            gdn_anc[u * 3 + 1] = a1
            gdn_anc[u * 3 + 2] = a2

        ple_u16, ple_cb, ple_err = self._prepare_ple(
            ids_np, cache, record_hist=True, prefetched_ple=prefetched_ple, tree_plan={"parents": parents},
        )

        x_emb_mx: mx.array | None = None
        x_emb_u16: np.ndarray | None = None
        use_x_emb = 0
        if not self.has_gpu_embed:
            stream = self.model.embed._stream
            if stream is not None and stream.dtype == "BF16":
                x_emb_u16 = np.ascontiguousarray(stream.lookup_bits(ids_np), dtype=np.uint16)
            else:
                x_emb_mx = mx.contiguous(self.model.embed.lookup_np(ids_np).astype(mx.bfloat16))
                mx.eval(x_emb_mx)
            use_x_emb = 1

        cdesc, keep_c = self._build_cache_desc(cache, None, swap_rec=False)
        tok_arr = (ctypes.c_int32 * 16)()
        par_arr = (ctypes.c_int32 * 16)()
        cc_arr = (ctypes.c_uint32 * 16)()
        for u in range(T):
            tok_arr[u] = int(ids_np[0, u])
            par_arr[u] = int(parents[u])
            cc_arr[u] = int(child_counts[u])

        fargs = Q4ForwardArgs(
            T, start_pos, 1, 2, use_x_emb, 1, tok_arr,
            ctypes.c_void_p(int(x_emb_u16.ctypes.data)) if x_emb_u16 is not None else None,
            ctypes.c_void_p(int(ple_u16.ctypes.data)) if ple_u16 is not None else None,
            mx_ptr_view(x_emb_mx),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            LamqPtrView(0, T * 8192 * 2) if return_wide_hidden else LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            0, 0, LamqPtrView(0, 0),
            1, depths_packed, anc_arr, par_arr, cc_arr, gdn_anc,
        )
        if ple_cb is not None:
            fargs.ple_fill_cb = ple_cb
        fargs.gdn_write_off = gdn_woff
        fargs.gdn_n_pending = gdn_npend
        fargs.gdn_pend_slots = gdn_pend_pk
        fargs.gdn_defer_write = 1
        rc = self._run_forward(cdesc, fargs)
        del keep_c, ple_cb
        if ple_err[0] is not None:
            raise ple_err[0]
        if rc != 0:
            raise RuntimeError(f"q4_engine_forward(verify_tree_greedy) failed (rc={rc})")

        cache.seen_tokens = end_pos
        if gdn_npend > 0:
            cache._gdn_pending_slots = []
            cache._gdn_pending = 0
            if self._gdn_pending_cache is cache:
                self._gdn_pending_cache = None
        cache._gdn_last_write_off = gdn_woff
        cache._gdn_last_deferred_write = True
        cache._native_rollback = None
        cache._native_tree_commit = (self, start_pos, T)
        toks = [int(fargs.argmax_out[t]) for t in range(T)]
        if return_wide_hidden and not skip_wide_copy:
            return toks, mx.array(self._io_wide_u16[:T]).view(mx.bfloat16)[None]
        return toks, None

    def forward_verify_tree_sampled(
        self,
        ids_np: np.ndarray,
        cache: "Qwen4CacheMLX",
        spec_tree: Any,
        *,
        temp: float,
        top_p: float = 1.0,
        top_k: int = 20,
        min_p: float = 0.0,
        u_vals: np.ndarray | None = None,
        return_wide_hidden: bool = True,
        skip_wide_copy: bool = False,
        prefetched_ple=None,
    ) -> tuple[np.ndarray, np.ndarray, list[int], list[int], mx.array | None]:
        """Single-CB DFS-preorder SpecTree sampled verification (`T=1..16`, `1 <= top_k <= 64`, Cert4p1!).

        Returns `(p_ids_u32[T, 64], p_probs_f32[T, 64], p_cnts[T], sample_toks[T], wide_hidden_or_None)`.
        """
        assert self._has_cert4p1 and 1 <= int(top_k) <= 64 and float(temp) > 0.0
        gdn_woff, gdn_npend, gdn_pend_pk = self._pack_gdn_pending(cache, for_tree=True)
        T = int(ids_np.shape[1])
        assert 1 <= T <= 16
        start_pos = int(cache.seen_tokens)
        end_pos = start_pos + T
        self._ensure_cache_ready(cache, end_pos, record_hist=False)

        parents = list(spec_tree.parents)
        child_counts = list(spec_tree.child_counts)
        depths = [0] * T
        for u in range(1, T):
            depths[u] = depths[parents[u]] + 1
        depths_packed = (ctypes.c_uint32 * 2)()
        for u in range(T):
            depths_packed[u >> 3] |= (depths[u] & 0xF) << ((u & 7) * 4)
        anc_arr = (ctypes.c_uint32 * 8)()
        for u, m_bits in enumerate(spec_tree.tree_mask):
            anc_arr[u >> 1] |= (int(m_bits) & 0xFFFF) << ((u & 1) * 16)
        gdn_anc = (ctypes.c_int32 * 48)()
        for u in range(T):
            a2 = parents[u]
            a1 = parents[a2] if a2 >= 0 else a2 - 1
            a0 = parents[a1] if a1 >= 0 else a1 - 1
            gdn_anc[u * 3 + 0] = a0
            gdn_anc[u * 3 + 1] = a1
            gdn_anc[u * 3 + 2] = a2

        ple_u16, ple_cb, ple_err = self._prepare_ple(
            ids_np, cache, record_hist=True, prefetched_ple=prefetched_ple, tree_plan={"parents": parents},
        )

        x_emb_mx: mx.array | None = None
        x_emb_u16: np.ndarray | None = None
        use_x_emb = 0
        if not self.has_gpu_embed:
            stream = self.model.embed._stream
            if stream is not None and stream.dtype == "BF16":
                x_emb_u16 = np.ascontiguousarray(stream.lookup_bits(ids_np), dtype=np.uint16)
            else:
                x_emb_mx = mx.contiguous(self.model.embed.lookup_np(ids_np).astype(mx.bfloat16))
                mx.eval(x_emb_mx)
            use_x_emb = 1

        cdesc, keep_c = self._build_cache_desc(cache, None, swap_rec=False)
        tok_arr = (ctypes.c_int32 * 16)()
        par_arr = (ctypes.c_int32 * 16)()
        cc_arr = (ctypes.c_uint32 * 16)()
        for u in range(T):
            tok_arr[u] = int(ids_np[0, u])
            par_arr[u] = int(parents[u])
            cc_arr[u] = int(child_counts[u])

        fargs = Q4ForwardArgs(
            T, start_pos, 1, 2, use_x_emb, 0, tok_arr,
            ctypes.c_void_p(int(x_emb_u16.ctypes.data)) if x_emb_u16 is not None else None,
            ctypes.c_void_p(int(ple_u16.ctypes.data)) if ple_u16 is not None else None,
            mx_ptr_view(x_emb_mx),
            LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            LamqPtrView(0, T * 8192 * 2) if return_wide_hidden else LamqPtrView(0, 0),
            LamqPtrView(0, 0),
            0, 0, LamqPtrView(0, 0),
            1, depths_packed, anc_arr, par_arr, cc_arr, gdn_anc,
        )
        fargs.sample_mode = 1
        fargs.sample_top_k = int(top_k)
        fargs.sample_write_q = 1
        fargs.sample_temp = float(temp)
        fargs.sample_top_p = float(top_p)
        fargs.sample_min_p = float(min_p)
        for u in range(T):
            fargs.sample_u[u] = float(u_vals[u]) if u_vals is not None else 0.5
        if ple_cb is not None:
            fargs.ple_fill_cb = ple_cb
        fargs.gdn_write_off = gdn_woff
        fargs.gdn_n_pending = gdn_npend
        fargs.gdn_pend_slots = gdn_pend_pk
        fargs.gdn_defer_write = 1
        rc = self._run_forward(cdesc, fargs)
        del keep_c, ple_cb
        if ple_err[0] is not None:
            raise ple_err[0]
        if rc != 0:
            raise RuntimeError(f"q4_engine_forward(verify_tree_sampled) failed (rc={rc})")

        cache.seen_tokens = end_pos
        if gdn_npend > 0:
            cache._gdn_pending_slots = []
            cache._gdn_pending = 0
            if self._gdn_pending_cache is cache:
                self._gdn_pending_cache = None
        cache._gdn_last_write_off = gdn_woff
        cache._gdn_last_deferred_write = True
        cache._native_rollback = None
        cache._native_tree_commit = (self, start_pos, T)
        p_cnts = [int(fargs.sample_q_cnt_out[u]) for u in range(T)]
        sample_toks = [int(fargs.sample_tok_out[u]) for u in range(T)]
        v_h = mx.array(self._io_wide_u16[:T]).view(mx.bfloat16)[None] if (return_wide_hidden and not skip_wide_copy) else None
        return self._io_topk_ids_u32[:T], self._io_topk_probs_f32[:T], p_cnts, sample_toks, v_h

    def commit_tree(self, cache: "Qwen4CacheMLX", path_nodes: list[int], start_pos: int) -> None:
        """Commit accepted tree path across PLE, GDN, QSA KV, and QSA indexer in ONE Metal 4 CB."""
        n_keep = len(path_nodes)
        is_lin = 1 if path_nodes == list(range(n_keep)) else 0
        p_arr = (ctypes.c_uint32 * 16)()
        for i, u in enumerate(path_nodes):
            p_arr[i] = int(u)
        woff = int(getattr(cache, "_gdn_last_write_off", 0))
        cdesc, keep_c = self._build_cache_desc(cache, None, swap_rec=False)
        if woff == 0:
            rc = self.lib.q4_engine_commit_tree(
                self._handle, ctypes.byref(cdesc), p_arr, int(n_keep), int(start_pos), is_lin,
            )
        else:
            sargs = Q4MTPSyncArgs(
                2, int(n_keep), int(start_pos), is_lin, p_arr,
                0, 0, 0, 0, (ctypes.c_int32 * 16)(), None,
                0, 0, (ctypes.c_uint32 * 16)(), None, LamqPtrView(0, 0),
                0, int(woff),
            )
            rc = self.lib.q4_engine_mtp_sync(self._handle, ctypes.byref(cdesc), None, ctypes.byref(sargs))
        del keep_c
        if rc != 0:
            raise RuntimeError(f"q4_engine_commit_tree failed (rc={rc})")
        cache._gdn_pending_slots = []
        cache._gdn_pending = 0
        cache._gdn_last_deferred_write = False
        if self._gdn_pending_cache is cache:
            self._gdn_pending_cache = None

    def rollback(self, cache: "Qwen4CacheMLX", n_keep: int, start_pos: int) -> None:
        """Roll back GDN states, GDN convs, PLE conv, and QSA raw rings to `n_keep` in ONE Metal 4 CB."""
        was_def = bool(getattr(cache, "_gdn_last_deferred_write", False))
        # An eager batch can follow a deferred one and write into the second half.
        woff = int(getattr(cache, "_gdn_last_write_off", 0))
        if was_def:
            cdesc, keep_c = self._build_cache_desc(cache, None, swap_rec=False)
        else:
            s_alt = self._s_alt_pool
            if s_alt is None:
                raise RuntimeError("Missing native rollback double-buffer state")
            cdesc, keep_c = self._build_cache_desc(cache, s_alt, swap_rec=True)
        rc = self.lib.q4_engine_rollback_ex(
            self._handle, ctypes.byref(cdesc), int(n_keep), int(woff), int(start_pos),
        )
        del keep_c
        if rc != 0:
            raise RuntimeError(f"q4_engine_rollback_ex failed (rc={rc})")
        cache._gdn_pending_slots = []
        cache._gdn_pending = 0
        cache._gdn_last_deferred_write = False
        if self._gdn_pending_cache is cache:
            self._gdn_pending_cache = None

    # ------------------------------------------------------------------
    # Native Metal 4 Qwen4 MTP Drafter (1-CB step / top2 / update_cache)
    # ------------------------------------------------------------------
    def bind_mtp(self, drafter: Any) -> bool:
        """Zero-copy bind a `Qwen4NativeMTPMLX` drafter onto this Metal 4 engine."""
        if self._mtp_weak is not None and self._mtp_weak() is drafter:
            return True
        lyr = drafter.layer
        if lyr._kv_idx_w is None or not lyr.mlp._fast_moe or lyr.mlp._gu_side.has_nvfp4 or lyr.mlp._dn_side.has_nvfp4:
            return False
        if lyr.mlp._gu_s_out_all is not None or lyr.mlp._dn_s_out_all is not None:
            return False
        if lyr.mlp._gu_side.n_rg != 1 or lyr.mlp._dn_side.n_rg != 1:
            return False

        ka: list[Any] = []
        ne = mx.contiguous(drafter.norm_embedding.astype(mx.bfloat16))
        nh = mx.contiguous(drafter.norm_hidden.reshape(-1).astype(mx.bfloat16))
        mx.eval(ne, nh)
        ka.extend([ne, nh])

        if drafter._fc_q8 is not None:
            wqe, sce, bie, wqh, sch, bih = (mx.contiguous(a) for a in drafter._fc_q8)
            mx.eval(wqe, sce, bie, wqh, sch, bih)
            ka.extend([wqe, sce, bie, wqh, sch, bih])
            fc_bits = int(getattr(drafter, "_fc_bits", 8))
            fc_kind = {4: Q4_LIN_Q4, 5: Q4_LIN_Q5, 6: Q4_LIN_Q6, 8: Q4_LIN_Q8}.get(fc_bits, Q4_LIN_Q8)
            fc_emb = Q4LinearDesc(fc_kind, int(wqe.shape[0]), int(sce.shape[1]) * 64, 0, mx_ptr_view(wqe), mx_ptr_view(sce), mx_ptr_view(bie), LamqPtrView(0, 0))
            fc_hid = Q4LinearDesc(fc_kind, int(wqh.shape[0]), int(sch.shape[1]) * 64, 0, mx_ptr_view(wqh), mx_ptr_view(sch), mx_ptr_view(bih), LamqPtrView(0, 0))
        else:
            fc_emb = _describe_linear(drafter.fc_embedding, ka)
            fc_hid = _describe_linear(drafter.fc_hidden, ka)
            if fc_emb is None or fc_hid is None:
                return False

        fhc = _describe_hc(drafter.final_mixer, ka)
        ahc = _describe_hc(lyr.attn_hc, ka)
        mhc = _describe_hc(lyr.mlp_hc, ka)
        qp = _describe_linear(lyr.q_proj, ka)
        op = _describe_linear(lyr.o_proj, ka)
        sh_gu = _describe_linear(lyr.mlp.shared_gu_fused, ka)
        sh_dn = _describe_linear(lyr.mlp.shared_down, ka)
        if any(x is None for x in (fhc, ahc, mhc, qp, op, sh_gu, sh_dn)):
            return False

        ld = Q4LayerDesc()
        ld.layer_idx = 0
        ld.is_full_attn = 1
        ld.has_ple = 0
        ld.attn_hc = ahc
        ld.mlp_hc = mhc
        ld.qsa_q_proj = qp
        ld.qsa_o_proj = op
        kvi = mx.contiguous(lyr._kv_idx_w.astype(mx.bfloat16))
        qn = mx.contiguous(lyr.q_norm.astype(mx.bfloat16))
        kn = mx.contiguous(lyr.k_norm.astype(mx.bfloat16))
        iqn = mx.contiguous(lyr.idx_q_norm.astype(mx.bfloat16))
        ikn = mx.contiguous(lyr.idx_k_norm.astype(mx.bfloat16))
        sgw = mx.contiguous(lyr.mlp.shared_gate_w.astype(mx.bfloat16))
        rw = mx.contiguous(lyr.mlp.router_w)
        gsin = mx.contiguous(lyr.mlp.gu_s_in.astype(mx.float32))
        dsin = mx.contiguous(lyr.mlp._dn_s_in_all.astype(mx.float32))
        mx.eval(kvi, qn, kn, iqn, ikn, sgw, rw, gsin, dsin)
        ka.extend([kvi, qn, kn, iqn, ikn, sgw, rw, gsin, dsin])
        ld.qsa_kv_idx_w = mx_ptr_view(kvi)
        ld.qsa_q_norm = mx_ptr_view(qn)
        ld.qsa_k_norm = mx_ptr_view(kn)
        ld.qsa_idx_q_norm = mx_ptr_view(iqn)
        ld.qsa_idx_k_norm = mx_ptr_view(ikn)
        ld.sh_gu = sh_gu
        ld.sh_dn = sh_dn
        ld.sh_gate_w = mx_ptr_view(sgw)
        ld.router_w = mx_ptr_view(rw)
        ld.router_w_bf16 = 1 if rw.dtype == mx.bfloat16 else 0
        ld.gu_s_in = mx_ptr_view(gsin)
        ld.dn_s_in_all = mx_ptr_view(dsin)
        gu_is_f456 = self._is_f456_side(lyr.mlp._gu_side)
        dn_is_f456 = self._is_f456_side(lyr.mlp._dn_side)
        ld.gu_side = self._build_moe_side_desc(lyr.mlp._gu_side, need_plan=(not gu_is_f456), keep_alive=ka)
        ld.dn_side = self._build_moe_side_desc(lyr.mlp._dn_side, need_plan=(gu_is_f456 and not dn_is_f456), keep_alive=ka)

        # Bind 65K draft vocab DenseStage prefix (+ optional Cert4p1 tail, 0 extra weight RAM!)
        lm = self.model.lm_head
        c4 = getattr(lm, "_cert4p1", None)
        d_mats = 0
        d_rows = 0
        d_tail_mats = 0
        d_tail_rows = 0
        d_knames = (ctypes.c_char_p * 8)()
        d_sgs = (ctypes.c_uint32 * 8)()
        d_ntgs = (ctypes.c_uint32 * 8)()
        if lm.can_draft_vocab and lm._draft_cfg is not None:
            tot_mats, tot_rows, _ = lm._draft_cfg
            g1 = lm._fast_groups[1]
            st = g1["stage"]
            if c4 is not None:
                p_mats = int(g1["n_mats"])
                d_mats = min(int(tot_mats), p_mats)
                d_rows = int(sum(g1["bucket_rows"][:d_mats]))
                d_tail_mats = max(0, int(tot_mats) - p_mats)
                d_tail_rows = int(sum(c4.mat_rows[:d_tail_mats]))
            else:
                d_mats, d_rows = int(tot_mats), int(tot_rows)
            if not (c4 is not None and d_mats == int(g1["n_mats"]) and self._full_lm_bound):
                mpp = _has_mpp()
                m4 = _is_m4()
                for t_blk in range(1, 9):
                    if d_rows >= 65536 and mpp:
                        rps, sg, ntg = 2, 16, 640
                    elif d_rows >= 16384 and mpp:
                        rps, sg, ntg = 2, 8, 640
                    elif t_blk > 1:
                        rps, sg, ntg = (2, 4, 40) if m4 and d_rows <= 3072 else (1, 8, 160)
                    else:
                        rps, sg, ntg = (2, 4, 160) if d_rows <= 3072 else (2, 8, 160)
                    kname, ksrc = emit_dense_stage_metal_source(
                        st.n, st.fids, t_blk, rps, sg,
                        stage_rtr=st._stage_rtr, matrix_luts=st._matrix_luts, n_mats_cap=max(32, int(st.n_mats)),
                    )
                    self._compile_extra(kname, ksrc)
                    d_knames[t_blk - 1] = self._keep_str(kname)
                    d_sgs[t_blk - 1] = sg
                    d_ntgs[t_blk - 1] = ntg
        elif not self._full_lm_bound:
            return False

        kv_idx_q4 = getattr(drafter, "_kv_idx_q4", None)
        kv_idx_lin = _describe_linear(kv_idx_q4, ka) if kv_idx_q4 is not None else None
        if kv_idx_lin is None:
            kv_idx_lin = Q4LinearDesc()
        mdesc = Q4MTPDesc(
            mx_ptr_view(ne), mx_ptr_view(nh), fc_emb, fc_hid, ld, fhc,
            int(d_mats), int(d_rows), int(d_tail_mats), int(d_tail_rows), d_knames, d_sgs, d_ntgs, kv_idx_lin,
        )
        rc = self.lib.q4_engine_bind_mtp(self._handle, ctypes.byref(mdesc))
        if rc != 0:
            self.lib.q4_engine_unbind_mtp(self._handle)
            self._mtp_weak = None
            self._mtp_keep_alive.clear()
            return False
        self.lib.q4_engine_save_archive(self._handle)
        if self._df2_weak is not None and self._df2_weak() is None:
            self._df2_keep_alive.clear()
            self._df2_bound_id = 0
        self._mtp_keep_alive = ka
        self._mtp_weak = weakref.ref(drafter)
        self._mtp_draft_v = (int(lm._fast_groups[0]["bucket"]["m"]) + int(d_rows) + int(d_tail_rows)) if (d_mats > 0 or d_tail_mats > 0) else int(lm.V)
        self._mtp_rotary = drafter.rotary
        return True

    def _ensure_mtp_cache_ready(self, kv_cache: Any, end_pos: int, rope_end: int) -> Q4MTPCacheDesc:
        kv_cache.ensure_capacity(end_pos, batch_size=1)
        self._mtp_rotary._ensure_rope(rope_end)
        self._sync_dynamic_key(
            "_last_mtp_rope_key",
            (id(self._mtp_rotary), getattr(self._mtp_rotary, "_rope_gen", int(self._mtp_rotary.cos_table.shape[0]))),
        )
        gs = self.model.config.indexer_compress_ratio
        bits = kv_cache.bits
        sync = not getattr(kv_cache, "_native_owned", False)
        detach = sync and getattr(kv_cache, "_native_aliased", False)
        reallocated = False
        to_eval: list[mx.array] = []
        if 0 not in kv_cache.k_cache:
            reallocated = True
            if bits == 0:
                kv_cache.k_cache[0] = mx.zeros((1, 2, kv_cache.cap, 256), dtype=mx.bfloat16)
                kv_cache.v_cache[0] = mx.zeros((1, 2, kv_cache.cap, 256), dtype=mx.bfloat16)
                to_eval.extend([kv_cache.k_cache[0], kv_cache.v_cache[0]])
            else:
                w_dim = 64 if bits == 8 else 32
                kv_cache.k_cache[0] = mx.zeros((1, 2, kv_cache.cap, w_dim), dtype=mx.uint32)
                kv_cache.v_cache[0] = mx.zeros((1, 2, kv_cache.cap, w_dim), dtype=mx.uint32)
                kv_cache.k_scale[0] = mx.zeros((1, 2, kv_cache.cap, 8), dtype=mx.bfloat16)
                kv_cache.k_bias[0] = mx.zeros((1, 2, kv_cache.cap, 8), dtype=mx.bfloat16)
                kv_cache.v_scale[0] = mx.zeros((1, 2, kv_cache.cap, 8), dtype=mx.bfloat16)
                kv_cache.v_bias[0] = mx.zeros((1, 2, kv_cache.cap, 8), dtype=mx.bfloat16)
                to_eval.extend([
                    kv_cache.k_cache[0], kv_cache.v_cache[0],
                    kv_cache.k_scale[0], kv_cache.k_bias[0], kv_cache.v_scale[0], kv_cache.v_bias[0],
                ])
        qr = kv_cache.qsa_k_raw.get(0)
        if qr is None:
            qr = mx.zeros((1, kv_cache.raw_ring, 256), dtype=mx.bfloat16)
            kv_cache.qsa_k_raw[0] = qr
            to_eval.append(qr)
            reallocated = True
        elif detach:
            qr = _detach_unique(qr)
            kv_cache.qsa_k_raw[0] = qr
            to_eval.append(qr)
            reallocated = True
        qc = kv_cache.qsa_k_cmp.get(0)
        if qc is None:
            qc = mx.zeros((1, kv_cache.cap // gs, 128), dtype=mx.bfloat16)
            kv_cache.qsa_k_cmp[0] = qc
            to_eval.append(qc)
            reallocated = True
        if sync:
            kv_cache.materialize(*to_eval)
            if _ensure_contig_buffers((
                kv_cache.k_cache, kv_cache.v_cache, kv_cache.k_scale, kv_cache.k_bias,
                kv_cache.v_scale, kv_cache.v_bias, kv_cache.qsa_k_raw, kv_cache.qsa_k_cmp,
            )):
                reallocated = True
        elif to_eval:
            mx.eval(*to_eval)
        if reallocated:
            kv_cache._alloc_gen = getattr(kv_cache, "_alloc_gen", 0) + 1
        self._sync_dynamic_key(
            "_last_mtp_key",
            (getattr(kv_cache, "_cache_uid", id(kv_cache)), getattr(kv_cache, "_alloc_gen", 0)),
        )
        kv_cache._native_owned = True
        kv_cache._native_aliased = False
        mkey = (
            self._handle,
            getattr(kv_cache, "_cache_uid", id(kv_cache)),
            getattr(kv_cache, "_alloc_gen", 0),
            int(kv_cache.cap),
            getattr(self._mtp_rotary, "_rope_gen", int(self._mtp_rotary.cos_table.shape[0])),
        )
        cached_md = getattr(kv_cache, "_native_mtp_cdesc", None)
        if cached_md is not None and cached_md[0] == mkey:
            return cached_md[1]
        raw_w = int(kv_cache.qsa_k_raw[0].shape[-1])
        cdesc = Q4MTPCacheDesc(
            int(bits),
            int(kv_cache.cap),
            int(kv_cache.raw_ring),
            raw_w,
            mx_ptr_view(self._mtp_rotary.cos_table),
            mx_ptr_view(self._mtp_rotary.sin_table),
            mx_ptr_view(kv_cache.k_cache[0]),
            mx_ptr_view(kv_cache.k_scale[0]) if bits else LamqPtrView(0, 0),
            mx_ptr_view(kv_cache.k_bias[0]) if bits else LamqPtrView(0, 0),
            mx_ptr_view(kv_cache.v_cache[0]),
            mx_ptr_view(kv_cache.v_scale[0]) if bits else LamqPtrView(0, 0),
            mx_ptr_view(kv_cache.v_bias[0]) if bits else LamqPtrView(0, 0),
            mx_ptr_view(kv_cache.qsa_k_raw[0]),
            mx_ptr_view(kv_cache.qsa_k_cmp[0]),
        )
        kv_cache._native_mtp_cdesc = (mkey, cdesc)
        return cdesc

    def mtp_forward(
        self,
        tok_emb: mx.array,
        h_wide: mx.array,
        kv_cache: Any,
        *,
        rope_delta: int = 0,
        cache_only: bool = False,
        logits_mode: int = 0,
        compute_top2: bool = False,
    ) -> tuple[Any, mx.array | None, tuple[int, float, int, float] | None]:
        """Execute 1-CB Native Metal 4 MTP step (`T=1..8`), returning `(out_or_logits, h_next, top2_tuple)`."""
        T = int(tok_emb.shape[1])
        start_pos = int(kv_cache.seen_tokens)
        end_pos = start_pos + T
        rope_end = end_pos + 1 + max(0, int(rope_delta))
        cdesc = self._ensure_mtp_cache_ready(kv_cache, end_pos, rope_end)
        # Avoid creating MLX graph ops when inputs are already evaluated contiguous BF16!
        te = tok_emb
        hw = h_wide
        need_ev: list[mx.array] = []
        if te.dtype != mx.bfloat16:
            te = te.astype(mx.bfloat16)
            need_ev.append(te)
        if hw.dtype != mx.bfloat16:
            hw = hw.astype(mx.bfloat16)
            need_ev.append(hw)
        if need_ev:
            mx.eval(*need_ev)
        try:
            te_view = mx_ptr_view(te)
        except (TypeError, ValueError):
            te = mx.contiguous(te)
            mx.eval(te)
            te_view = mx_ptr_view(te)
        try:
            hw_view = mx_ptr_view(hw)
        except (TypeError, ValueError):
            hw = mx.contiguous(hw)
            mx.eval(hw)
            hw_view = mx_ptr_view(hw)
        args = Q4MTPArgs(
            T, start_pos, int(rope_delta),
            1 if cache_only else 0,
            int(logits_mode),
            1 if compute_top2 else 0,
            0, 0, 0,
            (ctypes.c_int32 * 16)(),
            None,
            te_view,
            hw_view,
        )
        rc = self.lib.q4_engine_mtp_forward(self._handle, ctypes.byref(cdesc), ctypes.byref(args))
        if rc != 0:
            raise RuntimeError(f"q4_engine_mtp_forward failed (rc={rc})")
        kv_cache.seen_tokens = end_pos
        kv_cache.rope_delta = int(rope_delta)
        kv_cache.last_hidden = None
        if cache_only:
            return None, None, None

        h_out = mx.array(self._io_wide_u16[:T]).view(mx.bfloat16)[None]
        top2 = (
            (int(args.top2_ids[0]), float(args.top2_prob[0]), int(args.top2_ids[1]), float(args.top2_prob[1]))
            if compute_top2
            else None
        )
        if logits_mode == 0:
            mixed = mx.array(self._io_final_u16[:T]).view(mx.bfloat16)[None]
            return mixed, h_out, None
        out_v = self._mtp_draft_v if logits_mode == 2 else int(self.model.lm_head.V)
        if compute_top2:
            # Return zero-copy NumPy view for optional lookup gating without copying 260 KB to MLX!
            return self._io_logits_np[:T, :out_v], h_out, top2
        lg_mx = mx.array(self._io_logits_np[:T, :out_v])[None]
        return lg_mx, h_out, None

    def _mtp_tok_args(self, tok_ids: list[int]) -> tuple[int, ctypes.Array, Any, Any]:
        """Resolve MTP token embeddings with ZERO MLX ops (GPU embed_dense OR BF16 mmap stream)."""
        t_arr = (ctypes.c_int32 * 16)()
        for i, tid in enumerate(tok_ids):
            t_arr[i] = int(tid)
        if self.has_gpu_embed:
            return 1, t_arr, None, None
        stream = self.model.embed._stream
        ids_np = np.array([tok_ids], dtype=np.int64)
        if stream is not None and stream.dtype == "BF16":
            arr = np.ascontiguousarray(stream.lookup_bits(ids_np), dtype=np.uint16)
            return 0, t_arr, ctypes.c_void_p(int(arr.ctypes.data)), arr
        emb_mx = mx.contiguous(self.model.embed.lookup_np(ids_np).astype(mx.bfloat16))
        mx.eval(emb_mx)
        return 0, t_arr, ctypes.c_void_p(int(mx_ptr_view(emb_mx).ptr)), emb_mx

    def mtp_step_fast(
        self,
        tok_id: int,
        h_wide_mx: mx.array | None,
        kv_cache: Any,
        *,
        row_off: int = 0,
        rope_delta: int = 0,
        logits_mode: int = 2,
        compute_top2: bool = True,
    ) -> tuple[np.ndarray, tuple[int, float, int, float]]:
        """ZERO-MLX 1-CB MTP draft step (`T=1`): GPU embed lookup, reads/writes `io_wide_off` directly!"""
        start_pos = int(kv_cache.seen_tokens)
        end_pos = start_pos + 1
        rope_end = end_pos + 1 + max(0, int(rope_delta))
        cdesc = self._ensure_mtp_cache_ready(kv_cache, end_pos, rope_end)
        use_gpu, t_arr, tok_cpu_ptr, keep_tok = self._mtp_tok_args([int(tok_id)])
        use_io_hw = 1 if h_wide_mx is None else 0
        hw_view = LamqPtrView(0, 0)
        keep_hw = None
        if h_wide_mx is not None:
            hw = h_wide_mx
            if hw.dtype != mx.bfloat16:
                hw = hw.astype(mx.bfloat16)
                mx.eval(hw)
            try:
                hw_view = mx_ptr_view(hw)
            except (TypeError, ValueError):
                hw = mx.contiguous(hw)
                mx.eval(hw)
                hw_view = mx_ptr_view(hw)
            keep_hw = hw
        args = Q4MTPArgs(
            1, start_pos, int(rope_delta), 0, int(logits_mode), 1 if compute_top2 else 0,
            use_gpu, use_io_hw, int(row_off), t_arr, tok_cpu_ptr,
            LamqPtrView(0, 0), hw_view,
        )
        rc = self.lib.q4_engine_mtp_forward(self._handle, ctypes.byref(cdesc), ctypes.byref(args))
        del keep_tok, keep_hw
        if rc != 0:
            raise RuntimeError(f"q4_engine_mtp_forward(fast) failed (rc={rc})")
        kv_cache.seen_tokens = end_pos
        kv_cache.rope_delta = int(rope_delta)
        kv_cache.last_hidden = None
        out_v = self._mtp_draft_v if logits_mode == 2 else int(self.model.lm_head.V)
        top2 = (int(args.top2_ids[0]), float(args.top2_prob[0]), int(args.top2_ids[1]), float(args.top2_prob[1]))
        return self._io_logits_np[:1, :out_v], top2

    def mtp_step_sample(
        self,
        tok_id: int,
        h_wide_mx: mx.array | None,
        kv_cache: Any,
        *,
        row_off: int = 0,
        h_wide_u16: np.ndarray | None = None,
        rope_delta: int = 0,
        logits_mode: int = 2,
        temp: float,
        top_p: float = 1.0,
        top_k: int = 20,
        min_p: float = 0.0,
        u_val: float = 0.5,
    ) -> tuple[int, float, int, np.ndarray, np.ndarray]:
        """1-CB Fused Metal 4 MTP draft step + Cert4p1 pruned head + top-K sampler + sparse q (ZERO 2nd CB!)."""
        start_pos = int(kv_cache.seen_tokens)
        end_pos = start_pos + 1
        rope_end = end_pos + 1 + max(0, int(rope_delta))
        cdesc = self._ensure_mtp_cache_ready(kv_cache, end_pos, rope_end)
        use_gpu, t_arr, tok_cpu_ptr, keep_tok = self._mtp_tok_args([int(tok_id)])
        use_io_hw = 1 if (h_wide_mx is None and h_wide_u16 is None) else 0
        hw_view = LamqPtrView(0, 0)
        keep_hw: Any = None
        if h_wide_u16 is not None:
            hw_c = np.ascontiguousarray(h_wide_u16, dtype=np.uint16)
            hw_view = LamqPtrView(int(hw_c.ctypes.data), int(hw_c.nbytes))
            keep_hw = hw_c
        elif h_wide_mx is not None:
            hw = h_wide_mx
            if hw.dtype != mx.bfloat16:
                hw = hw.astype(mx.bfloat16)
                mx.eval(hw)
            try:
                hw_view = mx_ptr_view(hw)
            except (TypeError, ValueError):
                hw = mx.contiguous(hw)
                mx.eval(hw)
                hw_view = mx_ptr_view(hw)
            keep_hw = hw
        args = Q4MTPArgs(
            1, start_pos, int(rope_delta), 0, int(logits_mode), 0,
            use_gpu, use_io_hw, int(row_off), t_arr, tok_cpu_ptr,
            LamqPtrView(0, 0), hw_view,
        )
        args.sample_mode = 1
        args.sample_top_k = int(top_k)
        args.sample_write_q = 1
        args.sample_temp = float(temp)
        args.sample_top_p = float(top_p)
        args.sample_min_p = float(min_p)
        args.sample_u[0] = float(u_val)
        if self._profile_detailed and self._profile_forward:
            profile = _ForwardProfile(detailed=1)
            args.profile = ctypes.pointer(profile)
            self.last_mtp_stages_ms = None
        rc = self.lib.q4_engine_mtp_forward(self._handle, ctypes.byref(cdesc), ctypes.byref(args))
        del keep_tok, keep_hw
        if rc != 0:
            raise RuntimeError(f"q4_engine_mtp_forward(sample) failed (rc={rc})")
        if self._profile_detailed and self._profile_forward:
            self.last_mtp_stages_ms = profile.stages_ms()
        kv_cache.seen_tokens = end_pos
        kv_cache.rope_delta = int(rope_delta)
        kv_cache.last_hidden = None
        qc = int(args.sample_q_cnt_out[0])
        return (
            int(args.sample_tok_out[0]),
            float(args.sample_prob_out[0]),
            qc,
            self._io_topk_ids_u32[0, :qc].copy(),
            self._io_topk_probs_f32[0, :qc].copy(),
        )

    def mtp_step_tree_batch_sample(
        self,
        tok_ids: list[int],
        h_wide_u16: np.ndarray,
        kv_cache: Any,
        *,
        tree_base_pos: int,
        tree_n_prev: int,
        depths: list[int],
        anc_masks: list[int],
        rope_delta: int = 0,
        logits_mode: int = 2,
        temp: float,
        top_p: float = 1.0,
        top_k: int = 20,
        min_p: float = 0.0,
        u_vals: list[float],
    ) -> tuple[list[int], list[float], list[int], np.ndarray, np.ndarray, np.ndarray]:
        """Batched 1-CB Metal 4 MTP SpecTree step (`B=1..16` children in parallel, `tree_n_prev + B <= 16`, skips update_ik!)."""
        B = len(tok_ids)
        assert 1 <= B <= 16 and tree_n_prev + B <= 16
        start_pos = int(tree_base_pos) + int(tree_n_prev)
        end_pos = start_pos + B
        max_d = max(int(d) for d in depths)
        rope_end = int(tree_base_pos) + max_d + 2 + max(0, int(rope_delta))
        cdesc = self._ensure_mtp_cache_ready(kv_cache, end_pos, rope_end)
        use_gpu, t_arr, tok_cpu_ptr, keep_tok = self._mtp_tok_args([int(x) for x in tok_ids])
        hw_c = np.ascontiguousarray(h_wide_u16, dtype=np.uint16)
        assert hw_c.shape == (B, 8192)
        hw_view = LamqPtrView(int(hw_c.ctypes.data), int(hw_c.nbytes))
        depths_pk = (ctypes.c_uint32 * 2)()
        anc_arr = (ctypes.c_uint32 * 8)()
        for i in range(B):
            depths_pk[i >> 3] |= (int(depths[i]) & 0xF) << ((i & 7) * 4)
            anc_arr[i >> 1] |= (int(anc_masks[i]) & 0xFFFF) << ((i & 1) * 16)
        args = Q4MTPArgs(
            B, start_pos, int(rope_delta), 0, int(logits_mode), 0,
            use_gpu, 0, 0, t_arr, tok_cpu_ptr,
            LamqPtrView(0, 0), hw_view,
        )
        args.sample_mode = 1
        args.sample_top_k = int(top_k)
        args.sample_write_q = 1
        args.sample_temp = float(temp)
        args.sample_top_p = float(top_p)
        args.sample_min_p = float(min_p)
        for i in range(B):
            args.sample_u[i] = float(u_vals[i])
        args.tree_mode = 1
        args.tree_base_pos = int(tree_base_pos)
        args.tree_total_nodes = int(tree_n_prev) + B
        args.tree_depths_packed = depths_pk
        args.tree_anc = anc_arr
        rc = self.lib.q4_engine_mtp_forward(self._handle, ctypes.byref(cdesc), ctypes.byref(args))
        del keep_tok, hw_c
        if rc != 0:
            raise RuntimeError(f"q4_engine_mtp_forward(tree_batch_sample) failed (rc={rc})")
        kv_cache.seen_tokens = max(int(kv_cache.seen_tokens), end_pos)
        kv_cache.rope_delta = int(rope_delta)
        kv_cache.last_hidden = None
        toks = [int(args.sample_tok_out[i]) for i in range(B)]
        probs = [float(args.sample_prob_out[i]) for i in range(B)]
        qcnts = [int(args.sample_q_cnt_out[i]) for i in range(B)]
        return (
            toks,
            probs,
            qcnts,
            self._io_topk_ids_u32[:B].copy(),
            self._io_topk_probs_f32[:B].copy(),
            self._io_wide_u16[:B].copy(),
        )

    def _finish_mtp_sync_meta(
        self,
        target_cache: "Qwen4CacheMLX",
        kv_cache: Any,
        sync_mode: int,
        n_keep: int,
        target_start_pos: int,
        path_nodes: list[int] | None,
        m_end: int,
        *,
        deferred_gdn: bool = False,
    ) -> None:
        was_def_w = bool(getattr(target_cache, "_gdn_last_deferred_write", False))
        woff = int(getattr(target_cache, "_gdn_last_write_off", 0))
        if sync_mode == 0:
            if was_def_w:
                self._defer_gdn_prefix(target_cache, woff, int(n_keep))
            else:
                target_cache._gdn_pending_slots = []
                target_cache._gdn_pending = 0
                if self._gdn_pending_cache is target_cache:
                    self._gdn_pending_cache = None
            target_cache._gdn_last_deferred_write = False
        elif sync_mode == 1:
            if deferred_gdn:
                if not was_def_w:
                    s_alt = self._s_alt_pool
                    assert s_alt is not None
                    for li in list(s_alt.keys()):
                        target_cache.gdn_rec[li], s_alt[li] = s_alt[li], target_cache.gdn_rec[li]
                self._defer_gdn_prefix(target_cache, woff, int(n_keep))
            else:
                target_cache._gdn_pending_slots = []
                target_cache._gdn_pending = 0
                if self._gdn_pending_cache is target_cache:
                    self._gdn_pending_cache = None
            target_cache._gdn_last_deferred_write = False
            if target_cache.ple_ctx_hist:
                for li, hist in target_cache.ple_ctx_hist.items():
                    target_cache.ple_ctx[li] = hist[:, n_keep : n_keep + target_cache.cfg.ngram_size - 1].copy()
            target_cache.seen_tokens = target_start_pos + n_keep
        elif sync_mode == 2:
            assert path_nodes is not None
            if deferred_gdn:
                target_cache._gdn_pending_slots = [woff + int(u) for u in path_nodes]
                target_cache._gdn_pending = len(path_nodes)
                target_cache._gdn_write_half = 1 - (woff // 16)
                target_cache._gdn_flush_fn = lambda c=target_cache: self.flush_deferred_gdn(c)
                self._gdn_pending_cache = target_cache
            else:
                target_cache._gdn_pending_slots = []
                target_cache._gdn_pending = 0
                if self._gdn_pending_cache is target_cache:
                    self._gdn_pending_cache = None
            target_cache._gdn_last_deferred_write = False
            if target_cache.ple_ctx_hist:
                ctx_len = target_cache.cfg.ngram_size - 1
                for li, pch in target_cache.ple_ctx_hist.items():
                    prev_ctx, ids_np = pch
                    kept_ids = ids_np[:, path_nodes]
                    full = np.concatenate([prev_ctx, kept_ids], axis=1)
                    target_cache.ple_ctx[li] = full[:, -ctx_len:].copy()
            target_cache.seen_tokens = target_start_pos + n_keep
        target_cache.clear_verify_history()
        kv_cache.seen_tokens = m_end
        kv_cache.last_hidden = None

    def mtp_sync_and_step_sample(
        self,
        target_cache: "Qwen4CacheMLX",
        kv_cache: Any,
        *,
        sync_mode: int,
        n_keep: int,
        target_start_pos: int,
        path_nodes: list[int] | None,
        upd_tok_ids: list[int],
        upd_h_rows: list[int],
        prev_h_u16: np.ndarray | None,
        prev_h_mx: mx.array | None,
        tok_id: int,
        row_off: int,
        rope_delta: int = 0,
        logits_mode: int = 2,
        temp: float,
        top_p: float = 1.0,
        top_k: int = 20,
        min_p: float = 0.0,
        u_val: float = 0.5,
    ) -> tuple[int, float, int, np.ndarray, np.ndarray]:
        """FUSED 1-CB target rollback/commit_tree + batched (upd_T+1) MTP prefix + step-0 sampled DraftHead!"""
        upd_t = len(upd_tok_ids)
        assert upd_t <= 15
        t_cdesc = None
        keep_t = None
        p_arr = (ctypes.c_uint32 * 16)()
        is_lin = 1
        if sync_mode == 1:
            was_def_w = bool(getattr(target_cache, "_gdn_last_deferred_write", False))
            if was_def_w:
                t_cdesc, keep_t = self._build_cache_desc(target_cache, None, swap_rec=False)
            else:
                s_alt = self._s_alt_pool
                if s_alt is None:
                    raise RuntimeError("Missing native rollback double-buffer state")
                t_cdesc, keep_t = self._build_cache_desc(target_cache, s_alt, swap_rec=True)
        elif sync_mode == 2:
            assert path_nodes is not None
            is_lin = 1 if path_nodes == list(range(len(path_nodes))) else 0
            for i, u in enumerate(path_nodes):
                p_arr[i] = int(u)
            t_cdesc, keep_t = self._build_cache_desc(target_cache, None, swap_rec=False)

        m_start = int(kv_cache.seen_tokens)
        m_end = m_start + upd_t + 1
        m_delta = int(rope_delta)
        m_cdesc = self._ensure_mtp_cache_ready(kv_cache, m_end, m_end + 1 + max(0, m_delta))

        use_gpu_upd = 0
        upd_t_arr = (ctypes.c_int32 * 16)()
        upd_tok_ptr = None
        keep_upd_tok = None
        r_arr = (ctypes.c_uint32 * 16)()
        prev_ptr = None
        keep_prev = None
        has_prev = 0
        if upd_t > 0:
            use_gpu_upd, upd_t_arr, upd_tok_ptr, keep_upd_tok = self._mtp_tok_args(list(upd_tok_ids))
            for i, r in enumerate(upd_h_rows):
                r_arr[i] = int(r)
            if prev_h_u16 is not None:
                has_prev = 1
                prev_ptr = ctypes.c_void_p(int(prev_h_u16.ctypes.data))
                keep_prev = prev_h_u16
            elif prev_h_mx is not None:
                has_prev = 1
                hw = prev_h_mx
                if hw.dtype != mx.bfloat16:
                    hw = hw.astype(mx.bfloat16)
                    mx.eval(hw)
                try:
                    pv = mx_ptr_view(hw)
                except (TypeError, ValueError):
                    hw = mx.contiguous(hw)
                    mx.eval(hw)
                    pv = mx_ptr_view(hw)
                prev_ptr = ctypes.c_void_p(int(pv.ptr))
                keep_prev = hw

        use_gpu_st, st_t_arr, st_tok_ptr, keep_st_tok = self._mtp_tok_args([int(tok_id)])
        woff = int(getattr(target_cache, "_gdn_last_write_off", 0))
        defer_gdn = bool(
            sync_mode in (1, 2)
            and not self.model.is_split
            and os.environ.get("LAMQ_Q4_DEFER_GDN", "1") != "0"
        )
        sargs = Q4MTPSyncArgs(
            int(sync_mode), int(n_keep), int(target_start_pos), is_lin, p_arr,
            int(upd_t), m_start, m_delta, use_gpu_upd, upd_t_arr, upd_tok_ptr,
            1, has_prev, r_arr, prev_ptr, LamqPtrView(0, 0),
            1 if defer_gdn else 0, int(woff),
        )
        margs = Q4MTPArgs(
            1, m_start + upd_t, m_delta, 0, int(logits_mode), 0,
            use_gpu_st, 1, int(row_off), st_t_arr, st_tok_ptr,
            LamqPtrView(0, 0), LamqPtrView(0, 0),
        )
        margs.sample_mode = 1
        margs.sample_top_k = int(top_k)
        margs.sample_write_q = 1
        margs.sample_temp = float(temp)
        margs.sample_top_p = float(top_p)
        margs.sample_min_p = float(min_p)
        margs.sample_u[0] = float(u_val)

        if self._profile_detailed and self._profile_forward:
            profile = _ForwardProfile(detailed=1)
            margs.profile = ctypes.pointer(profile)
            self.last_mtp_stages_ms = None
        rc = self.lib.q4_engine_mtp_sync_and_step(
            self._handle,
            ctypes.byref(t_cdesc) if t_cdesc is not None else None,
            ctypes.byref(m_cdesc),
            ctypes.byref(sargs),
            ctypes.byref(margs),
        )
        del keep_t, keep_upd_tok, keep_prev, keep_st_tok
        if rc != 0:
            raise RuntimeError(f"q4_engine_mtp_sync_and_step(sample) failed (rc={rc})")
        if self._profile_detailed and self._profile_forward:
            self.last_mtp_stages_ms = profile.stages_ms()

        self._finish_mtp_sync_meta(
            target_cache, kv_cache, sync_mode, n_keep, target_start_pos, path_nodes, m_end,
            deferred_gdn=defer_gdn,
        )
        kv_cache.rope_delta = m_delta
        qc = int(margs.sample_q_cnt_out[0])
        return (
            int(margs.sample_tok_out[0]),
            float(margs.sample_prob_out[0]),
            qc,
            self._io_topk_ids_u32[0, :qc].copy(),
            self._io_topk_probs_f32[0, :qc].copy(),
        )

    def set_mtp_prompt_tail_cands(
        self,
        cands: np.ndarray | None,
        *,
        version: int = 0,
        owner_id: int = 0,
    ) -> None:
        """Upload per-request prompt+output active Cert4p1 tail rows (`<= 2048` uint2s = 16 KB, Mode C)."""
        if not self._handle or self.lib is None:
            return
        key = (int(owner_id), int(version))
        if owner_id != 0 and self._mtp_prompt_cands_key == key:
            return
        if cands is None or int(cands.size) == 0:
            if self._mtp_prompt_cands_key == (0, 0):
                return
            rc = self.lib.q4_engine_set_mtp_prompt_tail_cands(self._handle, None, 0)
            if rc != 0:
                raise RuntimeError(f"q4_engine_set_mtp_prompt_tail_cands(clear) failed (rc={rc})")
            self._mtp_prompt_cands_key = (0, 0)
            return
        arr = np.ascontiguousarray(cands, dtype=np.uint32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected (N, 2) uint32 prompt tail cands, got {arr.shape}")
        n_c = min(int(arr.shape[0]), 2048)
        rc = self.lib.q4_engine_set_mtp_prompt_tail_cands(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            n_c,
        )
        if rc != 0:
            raise RuntimeError(f"q4_engine_set_mtp_prompt_tail_cands failed (rc={rc})")
        self._mtp_prompt_cands_key = key if owner_id != 0 else None

    def mtp_chain_sample(
        self,
        kv_cache: Any,
        *,
        tok_id: int,
        chain_len: int,
        u_vals: list[float],
        row_off: int = 0,
        h_wide_mx: mx.array | None = None,
        rope_delta: int = 0,
        logits_mode: int = 2,
        temp: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 20,
        min_p: float = 0.0,
        save_anchor_after_0: bool = False,
        fused_sync: tuple[Any, int, int, int, list[int] | None, list[int], list[int], np.ndarray | None, mx.array | None] | None = None,
        gate_cfg: dict[str, Any] | None = None,
    ) -> tuple[list[int], list[float], list[int], list[np.ndarray], list[np.ndarray]]:
        """1-CB Zero-Sync Autoregressive Chained MTP (`K=1..15`) + optional concurrent target sync!"""
        K = int(chain_len)
        assert 1 <= K <= 15 and len(u_vals) >= K
        t_cdesc = None
        keep_t = None
        sargs = None
        keep_upd_tok = None
        keep_prev = None
        upd_t = 0
        sync_mode = 0
        n_keep = 0
        target_start_pos = 0
        path_nodes = None
        target_cache = None
        defer_gdn = False
        m_start = int(kv_cache.seen_tokens)
        m_delta = int(rope_delta)

        if fused_sync is not None:
            target_cache, sync_mode, n_keep, target_start_pos, path_nodes, upd_tok_ids, upd_h_rows, prev_h_u16, prev_h_mx = fused_sync
            upd_t = len(upd_tok_ids)
            assert upd_t <= 15
            p_arr = (ctypes.c_uint32 * 16)()
            is_lin = 1
            if sync_mode == 1:
                was_def_w = bool(getattr(target_cache, "_gdn_last_deferred_write", False))
                if was_def_w:
                    t_cdesc, keep_t = self._build_cache_desc(target_cache, None, swap_rec=False)
                else:
                    s_alt = self._s_alt_pool
                    if s_alt is None:
                        raise RuntimeError("Missing native rollback double-buffer state")
                    t_cdesc, keep_t = self._build_cache_desc(target_cache, s_alt, swap_rec=True)
            elif sync_mode == 2:
                assert path_nodes is not None
                is_lin = 1 if path_nodes == list(range(len(path_nodes))) else 0
                for i, u in enumerate(path_nodes):
                    p_arr[i] = int(u)
                t_cdesc, keep_t = self._build_cache_desc(target_cache, None, swap_rec=False)

            use_gpu_upd = 0
            upd_t_arr = (ctypes.c_int32 * 16)()
            upd_tok_ptr = None
            r_arr = (ctypes.c_uint32 * 16)()
            prev_ptr = None
            has_prev = 0
            if upd_t > 0:
                use_gpu_upd, upd_t_arr, upd_tok_ptr, keep_upd_tok = self._mtp_tok_args(list(upd_tok_ids))
                for i, r in enumerate(upd_h_rows):
                    r_arr[i] = int(r)
                if prev_h_u16 is not None:
                    has_prev = 1
                    prev_ptr = ctypes.c_void_p(int(prev_h_u16.ctypes.data))
                    keep_prev = prev_h_u16
                elif prev_h_mx is not None:
                    has_prev = 1
                    hw = prev_h_mx
                    if hw.dtype != mx.bfloat16:
                        hw = hw.astype(mx.bfloat16)
                        mx.eval(hw)
                    try:
                        pv = mx_ptr_view(hw)
                    except (TypeError, ValueError):
                        hw = mx.contiguous(hw)
                        mx.eval(hw)
                        pv = mx_ptr_view(hw)
                    prev_ptr = ctypes.c_void_p(int(pv.ptr))
                    keep_prev = hw
            woff = int(getattr(target_cache, "_gdn_last_write_off", 0))
            defer_gdn = bool(
                sync_mode in (1, 2)
                and not self.model.is_split
                and os.environ.get("LAMQ_Q4_DEFER_GDN", "1") != "0"
            )
            sargs = Q4MTPSyncArgs(
                int(sync_mode), int(n_keep), int(target_start_pos), is_lin, p_arr,
                int(upd_t), m_start, m_delta, use_gpu_upd, upd_t_arr, upd_tok_ptr,
                1, has_prev, r_arr, prev_ptr, LamqPtrView(0, 0),
                1 if defer_gdn else 0, int(woff),
            )

        m_end = m_start + upd_t + K
        m_cdesc = self._ensure_mtp_cache_ready(kv_cache, m_end, m_end + 1 + max(0, m_delta))
        use_gpu_st, st_t_arr, st_tok_ptr, keep_st_tok = self._mtp_tok_args([int(tok_id)])
        use_io_hw = 1 if h_wide_mx is None else 0
        hw_view = LamqPtrView(0, 0)
        keep_hw = None
        if h_wide_mx is not None:
            hw = h_wide_mx
            if hw.dtype != mx.bfloat16:
                hw = hw.astype(mx.bfloat16)
                mx.eval(hw)
            try:
                hw_view = mx_ptr_view(hw)
            except (TypeError, ValueError):
                hw = mx.contiguous(hw)
                mx.eval(hw)
                hw_view = mx_ptr_view(hw)
            keep_hw = hw

        margs = Q4MTPArgs(
            1, m_start + upd_t, m_delta, 0, int(logits_mode), 0,
            use_gpu_st, use_io_hw, int(row_off), st_t_arr, st_tok_ptr,
            LamqPtrView(0, 0), hw_view,
        )
        margs.sample_mode = 1
        margs.sample_top_k = int(top_k)
        margs.sample_write_q = 1
        margs.sample_temp = float(temp)
        margs.sample_top_p = float(top_p)
        margs.sample_min_p = float(min_p)
        for s_i in range(K):
            margs.sample_u[s_i] = float(u_vals[s_i])
        use_gate = bool(gate_cfg is not None and gate_cfg.get("enabled") and self.has_mtp_chain_gate)
        n_ok_c = ctypes.c_uint32(0)
        if use_gate:
            assert gate_cfg is not None
            gcfg = Q4MTPChainGateCfg()
            gcfg.enabled = 1
            if gate_cfg.get("resident_sampling"):
                gcfg.use_cal_samp = 3 if gate_cfg.get("long_prompt") else 2
            else:
                gcfg.use_cal_samp = int(bool(gate_cfg.get("use_cal_samp", True)))
            eos_list = list(gate_cfg.get("eos_ids") or ())[:8]
            gcfg.n_eos = len(eos_list)
            for ei, eid in enumerate(eos_list):
                gcfg.eos_ids[ei] = int(eid)
            gcfg.ema_step_acc = float(gate_cfg.get("ema_step_acc", 0.72))
            gcfg.cal = float(gate_cfg.get("cal", 1.0))
            tau_src = gate_cfg.get("tau_step") or ()
            rho_src = gate_cfg.get("rho_next") or ()
            for si in range(16):
                gcfg.tau_step[si] = float(tau_src[si]) if si < len(tau_src) else 0.0
                gcfg.rho_next[si] = float(rho_src[si]) if si < len(rho_src) else 1.0
            rc = self.lib.q4_engine_mtp_chain_sample_ex(
                self._handle,
                ctypes.byref(t_cdesc) if t_cdesc is not None else None,
                ctypes.byref(m_cdesc),
                ctypes.byref(sargs) if sargs is not None else None,
                ctypes.byref(margs),
                int(K),
                1 if save_anchor_after_0 else 0,
                ctypes.byref(gcfg),
                ctypes.byref(n_ok_c),
            )
        else:
            rc = self.lib.q4_engine_mtp_chain_sample(
                self._handle,
                ctypes.byref(t_cdesc) if t_cdesc is not None else None,
                ctypes.byref(m_cdesc),
                ctypes.byref(sargs) if sargs is not None else None,
                ctypes.byref(margs),
                int(K),
                1 if save_anchor_after_0 else 0,
                ctypes.byref(n_ok_c),
            )
        del keep_t, keep_upd_tok, keep_prev, keep_st_tok, keep_hw
        if rc != 0:
            raise RuntimeError(f"q4_engine_mtp_chain_sample failed (rc={rc})")

        n_ok = int(n_ok_c.value)
        m_end_actual = m_start + upd_t + int(margs.chain_steps_out)
        if fused_sync is not None:
            assert target_cache is not None
            self._finish_mtp_sync_meta(
                target_cache, kv_cache, sync_mode, n_keep, target_start_pos, path_nodes, m_end_actual,
                deferred_gdn=defer_gdn,
            )
        else:
            kv_cache.seen_tokens = m_end_actual
            kv_cache.last_hidden = None
        kv_cache.rope_delta = m_delta
        if save_anchor_after_0:
            anchor_pos = m_start + upd_t + 1
            anchor_ptr = self.lib.q4_engine_io_mtp_anchor_qr_ptr(self._handle)
            ring_nb = int(kv_cache.qsa_k_raw[0].nbytes)
            kv_cache._anchor = (anchor_pos, ctypes.string_at(anchor_ptr, ring_nb))
            if n_ok == 0:
                kv_cache.truncate(anchor_pos)
        toks_out: list[int] = []
        prs_out: list[float] = []
        qcs_out: list[int] = []
        qids_out: list[np.ndarray] = []
        qprs_out: list[np.ndarray] = []
        for s_i in range(n_ok):
            qc = int(margs.sample_q_cnt_out[s_i])
            toks_out.append(int(margs.sample_tok_out[s_i]))
            prs_out.append(float(margs.sample_prob_out[s_i]))
            qcs_out.append(qc)
            qids_out.append(self._io_topk_ids_u32[s_i, :qc].copy())
            qprs_out.append(self._io_topk_probs_f32[s_i, :qc].copy())
        return toks_out, prs_out, qcs_out, qids_out, qprs_out

    def mtp_sync_and_step_fast(
        self,
        target_cache: "Qwen4CacheMLX",
        kv_cache: Any,
        *,
        sync_mode: int,
        n_keep: int,
        target_start_pos: int,
        path_nodes: list[int] | None,
        upd_tok_ids: list[int],
        upd_h_rows: list[int],
        prev_h_u16: np.ndarray | None,
        prev_h_mx: mx.array | None,
        tok_id: int,
        row_off: int,
        rope_delta: int = 0,
        logits_mode: int = 2,
        compute_top2: bool = True,
    ) -> tuple[np.ndarray, tuple[int, float, int, float]]:
        """FUSED 1-CB target rollback/commit_tree + batched (upd_T+1) MTP prefix + step-0 fast/top2 DraftHead!"""
        upd_t = len(upd_tok_ids)
        assert upd_t <= 15
        t_cdesc = None
        keep_t = None
        p_arr = (ctypes.c_uint32 * 16)()
        is_lin = 1
        if sync_mode == 1:
            was_def_w = bool(getattr(target_cache, "_gdn_last_deferred_write", False))
            if was_def_w:
                t_cdesc, keep_t = self._build_cache_desc(target_cache, None, swap_rec=False)
            else:
                s_alt = self._s_alt_pool
                if s_alt is None:
                    raise RuntimeError("Missing native rollback double-buffer state")
                t_cdesc, keep_t = self._build_cache_desc(target_cache, s_alt, swap_rec=True)
        elif sync_mode == 2:
            assert path_nodes is not None
            is_lin = 1 if path_nodes == list(range(len(path_nodes))) else 0
            for i, u in enumerate(path_nodes):
                p_arr[i] = int(u)
            t_cdesc, keep_t = self._build_cache_desc(target_cache, None, swap_rec=False)

        m_start = int(kv_cache.seen_tokens)
        m_end = m_start + upd_t + 1
        m_delta = int(rope_delta)
        m_cdesc = self._ensure_mtp_cache_ready(kv_cache, m_end, m_end + 1 + max(0, m_delta))

        use_gpu_upd = 0
        upd_t_arr = (ctypes.c_int32 * 16)()
        upd_tok_ptr = None
        keep_upd_tok = None
        r_arr = (ctypes.c_uint32 * 16)()
        prev_ptr = None
        keep_prev = None
        has_prev = 0
        if upd_t > 0:
            use_gpu_upd, upd_t_arr, upd_tok_ptr, keep_upd_tok = self._mtp_tok_args(list(upd_tok_ids))
            for i, r in enumerate(upd_h_rows):
                r_arr[i] = int(r)
            if prev_h_u16 is not None:
                has_prev = 1
                prev_ptr = ctypes.c_void_p(int(prev_h_u16.ctypes.data))
                keep_prev = prev_h_u16
            elif prev_h_mx is not None:
                has_prev = 1
                hw = prev_h_mx
                if hw.dtype != mx.bfloat16:
                    hw = hw.astype(mx.bfloat16)
                    mx.eval(hw)
                try:
                    pv = mx_ptr_view(hw)
                except (TypeError, ValueError):
                    hw = mx.contiguous(hw)
                    mx.eval(hw)
                    pv = mx_ptr_view(hw)
                prev_ptr = ctypes.c_void_p(int(pv.ptr))
                keep_prev = hw

        use_gpu_st, st_t_arr, st_tok_ptr, keep_st_tok = self._mtp_tok_args([int(tok_id)])
        woff = int(getattr(target_cache, "_gdn_last_write_off", 0))
        defer_gdn = bool(
            sync_mode in (1, 2)
            and not self.model.is_split
            and os.environ.get("LAMQ_Q4_DEFER_GDN", "1") != "0"
        )
        sargs = Q4MTPSyncArgs(
            int(sync_mode), int(n_keep), int(target_start_pos), is_lin, p_arr,
            int(upd_t), m_start, m_delta, use_gpu_upd, upd_t_arr, upd_tok_ptr,
            1, has_prev, r_arr, prev_ptr, LamqPtrView(0, 0),
            1 if defer_gdn else 0, int(woff),
        )
        margs = Q4MTPArgs(
            1, m_start + upd_t, m_delta, 0, int(logits_mode), 1 if compute_top2 else 0,
            use_gpu_st, 1, int(row_off), st_t_arr, st_tok_ptr,
            LamqPtrView(0, 0), LamqPtrView(0, 0),
        )

        rc = self.lib.q4_engine_mtp_sync_and_step(
            self._handle,
            ctypes.byref(t_cdesc) if t_cdesc is not None else None,
            ctypes.byref(m_cdesc),
            ctypes.byref(sargs),
            ctypes.byref(margs),
        )
        del keep_t, keep_upd_tok, keep_prev, keep_st_tok
        if rc != 0:
            raise RuntimeError(f"q4_engine_mtp_sync_and_step(fast) failed (rc={rc})")

        self._finish_mtp_sync_meta(
            target_cache, kv_cache, sync_mode, n_keep, target_start_pos, path_nodes, m_end,
            deferred_gdn=defer_gdn,
        )
        kv_cache.rope_delta = m_delta
        out_v = self._mtp_draft_v if logits_mode == 2 else int(self.model.lm_head.V)
        top2 = (int(margs.top2_ids[0]), float(margs.top2_prob[0]), int(margs.top2_ids[1]), float(margs.top2_prob[1]))
        return self._io_logits_np[:1, :out_v], top2

    def mtp_sync_fast(
        self,
        target_cache: "Qwen4CacheMLX",
        kv_cache: Any,
        *,
        sync_mode: int,
        n_keep: int,
        target_start_pos: int,
        path_nodes: list[int] | None = None,
        upd_tok_ids: list[int] = (),
        upd_h_rows: list[int] = (),
        prev_h_u16: np.ndarray | None = None,
        prev_h_mx: mx.array | None = None,
    ) -> None:
        """FUSED 1-CB target rollback/commit_tree + concurrent MTP update_cache with ZERO MLX ops!"""
        upd_t = len(upd_tok_ids)
        t_cdesc = None
        keep_t = None
        p_arr = (ctypes.c_uint32 * 16)()
        is_lin = 1
        was_def_w = bool(getattr(target_cache, "_gdn_last_deferred_write", False))
        woff = int(getattr(target_cache, "_gdn_last_write_off", 0))
        if sync_mode == 1:
            if was_def_w:
                t_cdesc, keep_t = self._build_cache_desc(target_cache, None, swap_rec=False)
            else:
                s_alt = self._s_alt_pool
                if s_alt is None:
                    raise RuntimeError("Missing native rollback double-buffer state")
                t_cdesc, keep_t = self._build_cache_desc(target_cache, s_alt, swap_rec=True)
        elif sync_mode == 2:
            assert path_nodes is not None
            is_lin = 1 if path_nodes == list(range(len(path_nodes))) else 0
            for i, u in enumerate(path_nodes):
                p_arr[i] = int(u)
            t_cdesc, keep_t = self._build_cache_desc(target_cache, None, swap_rec=False)

        m_cdesc = None
        m_start = int(kv_cache.seen_tokens)
        m_delta = int(getattr(kv_cache, "rope_delta", 0))
        use_gpu_tok = 0
        t_arr = (ctypes.c_int32 * 16)()
        tok_cpu_ptr = None
        keep_tok = None
        r_arr = (ctypes.c_uint32 * 16)()
        prev_ptr = None
        keep_prev = None
        has_prev = 0
        if upd_t > 0:
            m_end = m_start + upd_t
            m_cdesc = self._ensure_mtp_cache_ready(kv_cache, m_end, m_end + 1 + max(0, m_delta))
            use_gpu_tok, t_arr, tok_cpu_ptr, keep_tok = self._mtp_tok_args(list(upd_tok_ids))
            for i, r in enumerate(upd_h_rows):
                r_arr[i] = int(r)
            if prev_h_u16 is not None:
                has_prev = 1
                prev_ptr = ctypes.c_void_p(int(prev_h_u16.ctypes.data))
                keep_prev = prev_h_u16
            elif prev_h_mx is not None:
                has_prev = 1
                hw = prev_h_mx
                if hw.dtype != mx.bfloat16:
                    hw = hw.astype(mx.bfloat16)
                    mx.eval(hw)
                try:
                    pv = mx_ptr_view(hw)
                except (TypeError, ValueError):
                    hw = mx.contiguous(hw)
                    mx.eval(hw)
                    pv = mx_ptr_view(hw)
                prev_ptr = ctypes.c_void_p(int(pv.ptr))
                keep_prev = hw

        sargs = Q4MTPSyncArgs(
            int(sync_mode), int(n_keep), int(target_start_pos), is_lin, p_arr,
            int(upd_t), m_start, m_delta, use_gpu_tok, t_arr, tok_cpu_ptr,
            1, has_prev, r_arr, prev_ptr, LamqPtrView(0, 0),
            0, int(woff),
        )
        rc = self.lib.q4_engine_mtp_sync(
            self._handle,
            ctypes.byref(t_cdesc) if t_cdesc is not None else None,
            ctypes.byref(m_cdesc) if m_cdesc is not None else None,
            ctypes.byref(sargs),
        )
        del keep_t, keep_tok, keep_prev
        if rc != 0:
            raise RuntimeError(f"q4_engine_mtp_sync failed (rc={rc})")

        # Update target cache metadata
        if sync_mode == 0:
            if was_def_w:
                self._defer_gdn_prefix(target_cache, woff, int(n_keep))
                self.flush_deferred_gdn(target_cache)
            else:
                target_cache._gdn_pending_slots = []
                target_cache._gdn_pending = 0
                if self._gdn_pending_cache is target_cache:
                    self._gdn_pending_cache = None
            target_cache._gdn_last_deferred_write = False
        elif sync_mode == 1:
            target_cache._gdn_pending_slots = []
            target_cache._gdn_pending = 0
            target_cache._gdn_last_deferred_write = False
            if self._gdn_pending_cache is target_cache:
                self._gdn_pending_cache = None
            if target_cache.ple_ctx_hist:
                for li, hist in target_cache.ple_ctx_hist.items():
                    target_cache.ple_ctx[li] = hist[:, n_keep : n_keep + target_cache.cfg.ngram_size - 1].copy()
            target_cache.seen_tokens = target_start_pos + n_keep
        elif sync_mode == 2:
            assert path_nodes is not None
            if target_cache.ple_ctx_hist:
                ctx_len = target_cache.cfg.ngram_size - 1
                for li, pch in target_cache.ple_ctx_hist.items():
                    prev_ctx, ids_np = pch
                    kept_ids = ids_np[:, path_nodes]
                    full = np.concatenate([prev_ctx, kept_ids], axis=1)
                    target_cache.ple_ctx[li] = full[:, -ctx_len:].copy()
            target_cache.seen_tokens = target_start_pos + n_keep
        target_cache.clear_verify_history()
        if upd_t > 0:
            kv_cache.seen_tokens = m_start + upd_t
            kv_cache.last_hidden = None

    # ------------------------------------------------------------------
    # Native Metal 4 Qwen4 DFlash2 Drafter (1-CB append_kv + 1-CB propose)
    # ------------------------------------------------------------------
    @staticmethod
    def _describe_df2_tuple(desc: tuple[Any, ...], keep_alive: list[mx.array]) -> Q4LinearDesc | None:
        if len(desc) == 4:
            wq, sc, bi, bits = desc
            kind = {8: Q4_LIN_Q8, 6: Q4_LIN_Q6, 5: Q4_LIN_Q5, 4: Q4_LIN_Q4}.get(int(bits))
            if kind is None:
                return None
            wq_c, sc_c, bi_c = mx.contiguous(wq), mx.contiguous(sc), mx.contiguous(bi)
            mx.eval(wq_c, sc_c, bi_c)
            keep_alive.extend([wq_c, sc_c, bi_c])
            return Q4LinearDesc(
                kind, int(wq_c.shape[0]), int(sc_c.shape[1]) * 64, 0,
                mx_ptr_view(wq_c), mx_ptr_view(sc_c), mx_ptr_view(bi_c), LamqPtrView(0, 0),
            )
        w = desc[0]
        if w.dtype not in (mx.bfloat16, mx.float16):
            return None
        wc = mx.contiguous(w)
        mx.eval(wc)
        keep_alive.append(wc)
        return Q4LinearDesc(
            Q4_LIN_BF16 if wc.dtype == mx.bfloat16 else Q4_LIN_FP16,
            int(wc.shape[0]), int(wc.shape[1]), 0,
            mx_ptr_view(wc), LamqPtrView(0, 0), LamqPtrView(0, 0), LamqPtrView(0, 0),
        )

    def bind_dflash2(self, drafter: Any) -> bool:
        """Zero-copy bind a `Qwen4DFlash2MLX` drafter onto this Metal 4 engine."""
        if self._df2_bound_id == id(drafter):
            return True
        if not (
            1 <= drafter.n_layers <= 8
            and drafter.hidden_size == 2048
            and drafter.n_heads == 16
            and drafter.n_kv_heads == 2
            and drafter.head_dim == 128
            and drafter.conv_taps in (0, 2)
            and (drafter.conv_taps == 0 or drafter.conv_group_size == 16)
            and drafter.selector_rank == 256
            and drafter.selector_top_k == 16
            and drafter.codebook_bits in (4, 8, 16)
            and drafter._mask_emb is not None
        ):
            return False

        ka: list[Any] = []
        fc_d = self._describe_df2_tuple(drafter.fc, ka)
        if fc_d is None:
            return False
        hn = mx.contiguous(drafter.hidden_norm.astype(mx.bfloat16))
        nm = mx.contiguous(drafter.norm.astype(mx.bfloat16))
        me = mx.contiguous(drafter._mask_emb.reshape(2048).astype(mx.bfloat16))
        shp = mx.contiguous(drafter.sel_hidden_proj.astype(mx.bfloat16))
        mx.eval(hn, nm, me, shp)
        ka.extend([hn, nm, me, shp])

        cb_bits = int(drafter.codebook_bits)
        pred_w = pred_sc = pred_bi = succ_w = succ_sc = succ_bi = LamqPtrView(0, 0)
        if cb_bits in (4, 8):
            pw, psc, pbi, _ = drafter._pred_table_q
            sw, ssc, sbi, _ = drafter._succ_table_q
            mx.eval(pw, psc, pbi, sw, ssc, sbi)
            ka.extend([pw, psc, pbi, sw, ssc, sbi])
            pred_w, pred_sc, pred_bi = mx_ptr_view(pw), mx_ptr_view(psc), mx_ptr_view(pbi)
            succ_w, succ_sc, succ_bi = mx_ptr_view(sw), mx_ptr_view(ssc), mx_ptr_view(sbi)
        elif cb_bits == 16:
            mx.eval(drafter._pred_table_gpu, drafter._succ_table_gpu)
            ka.extend([drafter._pred_table_gpu, drafter._succ_table_gpu])
            pred_w = mx_ptr_view(drafter._pred_table_gpu)
            succ_w = mx_ptr_view(drafter._succ_table_gpu)

        # Wide (131K) or std (65K) draft vocab DenseStage prefix (+ optional Cert4p1 tail, 0 extra weight RAM!)
        lm = self.model.lm_head
        c4 = getattr(lm, "_cert4p1", None)
        w_mats = 0
        w_rows = 0
        w_tail_mats = 0
        w_tail_rows = 0
        w_dids_view = LamqPtrView(0, 0)
        w_knames = (ctypes.c_char_p * 8)()
        w_sgs = (ctypes.c_uint32 * 8)()
        w_ntgs = (ctypes.c_uint32 * 8)()
        use_wide = drafter.use_draft_vocab_candidates == "wide" and lm.can_wide_draft_vocab
        use_std = drafter.use_draft_vocab_candidates == "std" and (lm.can_wide_draft_vocab or lm.can_draft_vocab)
        cfg_d = lm._wide_draft_cfg if (use_wide or (use_std and lm._wide_draft_cfg is not None)) else (lm._draft_cfg if use_std else None)
        if cfg_d is not None:
            tot_mats, tot_rows, d_ids = cfg_d
            d_ids_c = mx.contiguous(d_ids.astype(mx.int32))
            mx.eval(d_ids_c)
            ka.append(d_ids_c)
            w_dids_view = mx_ptr_view(d_ids_c)
            g1 = lm._fast_groups[1]
            st = g1["stage"]
            if c4 is not None:
                p_mats = int(g1["n_mats"])
                w_mats = min(int(tot_mats), p_mats)
                w_rows = int(sum(g1["bucket_rows"][:w_mats]))
                w_tail_mats = max(0, int(tot_mats) - p_mats)
                w_tail_rows = int(sum(c4.mat_rows[:w_tail_mats]))
            else:
                w_mats, w_rows = int(tot_mats), int(tot_rows)
            if not (c4 is not None and w_mats == int(g1["n_mats"]) and self._full_lm_bound):
                mpp = _has_mpp()
                m4 = _is_m4()
                for t_blk in range(1, 9):
                    if w_rows >= 131072 and mpp:
                        rps, sg, ntg = (1, 32, 640) if t_blk >= 7 else (2, 32, 320)
                    elif w_rows >= 65536 and mpp:
                        rps, sg, ntg = 2, 16, 640
                    elif w_rows >= 16384 and mpp:
                        rps, sg, ntg = 2, 8, 640
                    elif t_blk > 1:
                        rps, sg, ntg = (2, 4, 40) if m4 and w_rows <= 3072 else (1, 8, 160)
                    else:
                        rps, sg, ntg = (2, 4, 160) if w_rows <= 3072 else (2, 8, 160)
                    kname, ksrc = emit_dense_stage_metal_source(
                        st.n, st.fids, t_blk, rps, sg,
                        stage_rtr=st._stage_rtr, matrix_luts=st._matrix_luts, n_mats_cap=max(32, int(st.n_mats)),
                    )
                    self._compile_extra(kname, ksrc)
                    w_knames[t_blk - 1] = self._keep_str(kname)
                    w_sgs[t_blk - 1] = sg
                    w_ntgs[t_blk - 1] = ntg
        elif not self._full_lm_bound:
            return False

        layers_arr = (Q4DF2LayerDesc * 8)()
        for li, blk in enumerate(drafter.layers):
            iln = mx.contiguous(blk["input_layernorm"].astype(mx.bfloat16))
            pln = mx.contiguous(blk["post_attention_layernorm"].astype(mx.bfloat16))
            qn = mx.contiguous(blk["q_norm"].astype(mx.bfloat16))
            kn = mx.contiguous(blk["k_norm"].astype(mx.bfloat16))
            mx.eval(iln, pln, qn, kn)
            ka.extend([iln, pln, qn, kn])
            qkv_d = self._describe_df2_tuple(blk["qkv_proj"], ka)
            kv_d = self._describe_df2_tuple(blk["kv_proj"], ka)
            o_d = self._describe_df2_tuple(blk["o_proj"], ka)
            gu_d = self._describe_df2_tuple(blk["gate_up_proj"], ka)
            dn_d = self._describe_df2_tuple(blk["down_proj"], ka)
            if any(x is None for x in (qkv_d, kv_d, o_d, gu_d, dn_d)):
                return False
            ac_b = mc_b = LamqPtrView(0, 0)
            ac_p = Q4LinearDesc()
            mc_p = Q4LinearDesc()
            if drafter.conv_taps == 2:
                acb = mx.contiguous(blk["att_conv_base"].astype(mx.bfloat16))
                mcb = mx.contiguous(blk["mlp_conv_base"].astype(mx.bfloat16))
                mx.eval(acb, mcb)
                ka.extend([acb, mcb])
                ac_b, mc_b = mx_ptr_view(acb), mx_ptr_view(mcb)
                ac_p = self._describe_df2_tuple(blk["att_conv_proj"], ka)
                mc_p = self._describe_df2_tuple(blk["mlp_conv_proj"], ka)
                if ac_p is None or mc_p is None:
                    return False
            layers_arr[li] = Q4DF2LayerDesc(
                mx_ptr_view(iln), mx_ptr_view(pln), mx_ptr_view(qn), mx_ptr_view(kn),
                qkv_d, kv_d, o_d, gu_d, dn_d, ac_b, ac_p, mc_b, mc_p,
            )

        desc = Q4DFlash2Desc(
            int(drafter.n_layers), int(drafter.inter_size), int(drafter.sliding_window),
            1 if drafter.is_causal else 0, int(drafter.conv_taps), cb_bits,
            float(drafter.rms_norm_eps), float(drafter.rope_theta),
            float(drafter.output_multiplier),
            float(drafter.final_logit_softcapping) if drafter.final_logit_softcapping is not None else 0.0,
            fc_d, mx_ptr_view(hn), mx_ptr_view(nm), mx_ptr_view(me), mx_ptr_view(shp),
            pred_w, pred_sc, pred_bi, succ_w, succ_sc, succ_bi,
            int(w_mats), int(w_rows), int(w_tail_mats), int(w_tail_rows), w_dids_view, w_knames, w_sgs, w_ntgs, layers_arr,
        )
        df2_src = (QWEN4_NATIVE_DIR / "qwen4_dflash2.metal").read_bytes()
        err = ctypes.create_string_buffer(8192)
        rc = self.lib.q4_engine_bind_dflash2(self._handle, df2_src, ctypes.byref(desc), err, len(err))
        if rc != 0:
            raise RuntimeError(f"q4_engine_bind_dflash2 failed (rc={rc}): {err.value.decode('utf-8', 'replace')}")
        self.lib.q4_engine_save_archive(self._handle)
        if self._mtp_weak is not None and self._mtp_weak() is None:
            self.lib.q4_engine_unbind_mtp(self._handle)
            self._mtp_keep_alive.clear()
            self._mtp_weak = None
        self._df2_keep_alive = ka
        self._df2_weak = weakref.ref(drafter)
        self._df2_bound_id = id(drafter)
        return True

    def _build_df2_cache_desc(self, kv_cache: Any, needed_end: int) -> Q4DF2CacheDesc:
        target_cap = kv_cache.ring_cap if needed_end > kv_cache.cap else needed_end
        kv_cache.ensure_capacity(target_cap, batch_size=1)
        if not getattr(kv_cache, "_native_owned", False):
            mx.eval(*kv_cache.k, *kv_cache.v)
            re_eval: list[mx.array] = []
            for li in range(kv_cache.n_layers):
                for buf_list in (kv_cache.k, kv_cache.v):
                    try:
                        mx_ptr_view(buf_list[li])
                    except (TypeError, ValueError):
                        buf_list[li] = mx.contiguous(buf_list[li])
                        re_eval.append(buf_list[li])
            if re_eval:
                mx.eval(*re_eval)
                kv_cache._alloc_gen = getattr(kv_cache, "_alloc_gen", 0) + 1
            kv_cache._native_owned = True
        self._sync_dynamic_key(
            "_last_df2_key",
            (getattr(kv_cache, "_cache_uid", id(kv_cache)), getattr(kv_cache, "_alloc_gen", 0)),
        )
        kr = (LamqPtrView * 8)()
        vr = (LamqPtrView * 8)()
        for li in range(kv_cache.n_layers):
            kr[li] = mx_ptr_view(kv_cache.k[li])
            vr[li] = mx_ptr_view(kv_cache.v[li])
        return Q4DF2CacheDesc(
            int(kv_cache.n_layers), int(kv_cache.seen), int(kv_cache.cap),
            int(kv_cache.ring_cap), int(kv_cache.rope_delta), kr, vr,
        )

    def df2_append_kv(self, aux_hidden: mx.array | None, kv_cache: Any, start_pos: int, *, n_keep: int | None = None) -> None:
        """1-CB Native Metal 4 DFlash2 `append_target_hidden` (`T=1..8`, supports zero-copy `io_aux_off`)."""
        use_io_aux = aux_hidden is None
        T = int(n_keep) if n_keep is not None else int(aux_hidden.shape[1])
        end_pos = start_pos + T
        cdesc = self._build_df2_cache_desc(kv_cache, end_pos)
        ah_view = LamqPtrView(0, 0)
        keep_ah = None
        if not use_io_aux:
            assert aux_hidden is not None
            ah = aux_hidden
            if ah.dtype != mx.bfloat16:
                ah = ah.astype(mx.bfloat16)
                mx.eval(ah)
            try:
                ah_view = mx_ptr_view(ah)
            except (TypeError, ValueError):
                ah = mx.contiguous(ah)
                mx.eval(ah)
                ah_view = mx_ptr_view(ah)
            keep_ah = ah
        rc = self.lib.q4_engine_df2_append_kv(
            self._handle, ctypes.byref(cdesc), ah_view, T, int(start_pos), 1 if use_io_aux else 0,
        )
        del keep_ah
        if rc != 0:
            raise RuntimeError(f"q4_engine_df2_append_kv failed (rc={rc})")
        kv_cache.seen = end_pos

    def _df2_anchor_args(self, anchor_id: int, anchor_emb: mx.array | None) -> tuple[int, Any, LamqPtrView, Any]:
        """Resolve anchor embedding with ZERO MLX ops when GPU embed or BF16 mmap stream is available."""
        if anchor_emb is None:
            if self.has_gpu_embed:
                return 1, None, LamqPtrView(0, 0), None
            stream = self.model.embed._stream
            if stream is not None and stream.dtype == "BF16":
                arr = np.ascontiguousarray(stream.lookup_bits(np.array([[anchor_id]], dtype=np.int64)), dtype=np.uint16)
                return 0, ctypes.c_void_p(int(arr.ctypes.data)), LamqPtrView(0, 0), arr
            anchor_emb = self.model.embed.lookup_np(np.array([[anchor_id]], dtype=np.int64))
        ae = anchor_emb
        if ae.dtype != mx.bfloat16:
            ae = ae.astype(mx.bfloat16)
            mx.eval(ae)
        try:
            ae_view = mx_ptr_view(ae)
        except (TypeError, ValueError):
            ae = mx.contiguous(ae)
            mx.eval(ae)
            ae_view = mx_ptr_view(ae)
        return 0, ctypes.c_void_p(int(ae_view.ptr)), ae_view, ae

    def df2_propose(
        self, anchor_id: int, anchor_emb: mx.array | None, kv_cache: Any, blk_len: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """1-CB Native Metal 4 DFlash2 block forward + 131K top-16 + bilinear lattice -> `(cand_np, scores_np)`."""
        gamma = blk_len - 1
        cdesc = self._build_df2_cache_desc(kv_cache, kv_cache.seen)
        use_gpu, cpu_ptr, ae_view, keep = self._df2_anchor_args(anchor_id, anchor_emb)
        pargs = Q4DF2ProposeArgs(int(blk_len), int(anchor_id), use_gpu, cpu_ptr, ae_view)
        rc = self.lib.q4_engine_df2_propose(self._handle, ctypes.byref(cdesc), ctypes.byref(pargs))
        del keep
        if rc != 0:
            raise RuntimeError(f"q4_engine_df2_propose failed (rc={rc})")
        cand_np = np.ctypeslib.as_array(pargs.cand_ids_out)[: gamma * 16].reshape(gamma, 16).astype(np.int64, copy=True)
        scores_np = np.ctypeslib.as_array(pargs.scores_out)[: gamma * 256].reshape(gamma, 16, 16).astype(np.float32, copy=True)
        return cand_np, scores_np

    def df2_sync_propose(
        self,
        target_cache: "Qwen4CacheMLX | None",
        kv_cache: Any,
        anchor_id: int,
        blk_len: int,
        *,
        do_rollback: bool,
        n_keep: int,
        start_pos: int,
        aux_hidden: mx.array | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """FUSED 1-CB target rollback (optional, concurrent!) + df2_append_kv + df2_propose."""
        if self._gdn_pending_cache is not None:
            self.flush_deferred_gdn()
        gamma = blk_len - 1
        end_pos = start_pos + n_keep
        df_cdesc = self._build_df2_cache_desc(kv_cache, end_pos)
        t_cdesc = None
        keep_t = None
        if do_rollback:
            assert target_cache is not None
            s_alt = self._s_alt_pool
            if s_alt is None:
                raise RuntimeError("Missing native rollback double-buffer state")
            t_cdesc, keep_t = self._build_cache_desc(target_cache, s_alt, swap_rec=True)
        use_io_aux = 1 if aux_hidden is None else 0
        ah_view = LamqPtrView(0, 0)
        keep_ah = None
        if aux_hidden is not None:
            ah = aux_hidden
            if ah.dtype != mx.bfloat16:
                ah = ah.astype(mx.bfloat16)
                mx.eval(ah)
            try:
                ah_view = mx_ptr_view(ah)
            except (TypeError, ValueError):
                ah = mx.contiguous(ah)
                mx.eval(ah)
                ah_view = mx_ptr_view(ah)
            keep_ah = ah
        use_gpu, cpu_ptr, _, keep_a = self._df2_anchor_args(anchor_id, None)
        sargs = Q4DF2SyncProposeArgs(
            1 if do_rollback else 0,
            int(n_keep),
            int(start_pos),
            int(blk_len),
            int(anchor_id),
            use_io_aux,
            use_gpu,
            cpu_ptr,
            ah_view,
        )
        rc = self.lib.q4_engine_df2_sync_propose(
            self._handle,
            ctypes.byref(t_cdesc) if t_cdesc is not None else None,
            ctypes.byref(df_cdesc),
            ctypes.byref(sargs),
        )
        del keep_t, keep_a, keep_ah
        if rc != 0:
            raise RuntimeError(f"q4_engine_df2_sync_propose failed (rc={rc})")
        if do_rollback and target_cache is not None:
            if target_cache.ple_ctx_hist:
                for li, hist in target_cache.ple_ctx_hist.items():
                    target_cache.ple_ctx[li] = hist[:, n_keep : n_keep + target_cache.cfg.ngram_size - 1].copy()
            target_cache.seen_tokens = end_pos
        if target_cache is not None:
            target_cache.clear_verify_history()
        kv_cache.seen = end_pos
        kv_cache.last_hidden = None
        cand_np = np.ctypeslib.as_array(sargs.cand_ids_out)[: gamma * 16].reshape(gamma, 16).astype(np.int64, copy=True)
        scores_np = np.ctypeslib.as_array(sargs.scores_out)[: gamma * 256].reshape(gamma, 16, 16).astype(np.float32, copy=True)
        return cand_np, scores_np

    @property
    def last_gpu_ms(self) -> float:
        return float(self.lib.q4_engine_last_gpu_ms(self._handle)) if self._handle else 0.0

    @property
    def scratch_bytes(self) -> int:
        return int(self.lib.q4_engine_scratch_bytes(self._handle)) if self._handle else 0
