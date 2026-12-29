"""Single-thread MLX inference engine supporting Qwen4 and Inkling-2-Mini models."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from ..catalog import GLIMMER_MANIFEST_FORMATS as GLIMMER_FORMATS, recommend_glimmer_kv_mode
from ..cli_args import mistral5_load_kwargs, qwen4_load_kwargs
from ..common.capacity import (
    DEFAULT_CAPACITY,
    CapacityController,
    InferenceCancelled,
    cancel_scope,
    normalize_capacity,
)
from ..common.mlx_lm_adapter import (
    MLX_LM_FORMAT,
    MlxLmPrefixCache,
    detect_mlx_lm_model_type,
    load_mlx_lm_model,
    read_default_repetition_penalty,
    stream_mlx_lm,
)
from ..mistral5 import FORMATS as NANO_FORMATS

from .parsers import GlimmerOutputParser, OutputParser, Qwen4OutputParser, SPECIAL
from .protocols import (
    EFFORTS,
    ClientGone,
    RequestError,
    _is_loopback,
    _number,
    _prepare_vision,
    _qwen4_effort,
    apply_repetition_guard,
    normalize_messages,
    request_tools,
    server_log,
    tool_parameter_schemas,
)


def _nano_effort(raw: Any, default: Any) -> str:
    """Normalize an OpenAI/CLI reasoning_effort value to Mistral 5 Nano's choices (low, high, max)."""
    from ..mistral5.tokenizer import normalize_effort

    effort = default if raw is None else raw
    if isinstance(effort, dict):
        effort = effort.get("effort")
        if effort is None:
            effort = default
    if isinstance(effort, str):
        e = effort.strip().lower()
        if e not in EFFORTS:
            raise RequestError(400, "unknown reasoning_effort")
        return normalize_effort(e)
    val = _number({"reasoning_effort": effort}, "reasoning_effort", 0.5, low=0, high=1)
    if val < 0.5:
        return "low"
    return "high" if val < 0.85 else "max"


def _collect_qwen4_eos_ids(path: Path, tok: Any, hf: Any) -> set[int]:
    """Gather all EOS token IDs from tokenizer, config JSONs, and Qwen4 special tokens."""
    from ..runtime import _eos_ids

    eos = set(_eos_ids(tok))
    for fname in ("config.json", "generation_config.json"):
        fpath = path / fname
        if not fpath.exists():
            continue
        cfg_json = json.loads(fpath.read_text())
        cfg_eos = cfg_json.get("text_config", cfg_json).get("eos_token_id")
        if isinstance(cfg_eos, int):
            eos.add(cfg_eos)
        elif isinstance(cfg_eos, list):
            eos.update(int(x) for x in cfg_eos)
    convert_fn = getattr(hf, "convert_tokens_to_ids", None)
    unk = getattr(hf, "unk_token_id", None)
    if convert_fn is not None:
        for special_eos in ("<|im_end|>", "<|endoftext|>"):
            tid = convert_fn(special_eos)
            if isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk):
                eos.add(tid)
    return eos


def _glimmer_effort(effort: Any) -> str:
    """Map server/OpenAI reasoning_effort values onto Muse Glimmer 1.5's template enum."""
    if isinstance(effort, str):
        e = effort.strip().lower()
        if e in ("off", "none", "low"):
            return "low"
        if e == "medium":
            return "medium"
        if e == "high":
            return "high"
        if e in ("xhigh", "max"):
            return "xhigh"
    if isinstance(effort, (int, float)):
        if effort < 0.35:
            return "low"
        if effort < 0.65:
            return "medium"
        if effort < 0.85:
            return "high"
        return "xhigh"
    return "medium"


def _collect_glimmer_eos_ids(path: Path, tok: Any, hf: Any) -> set[int]:
    """Gather all EOS token IDs from tokenizer, config JSONs, and Glimmer special tokens."""
    eos = _collect_qwen4_eos_ids(path, tok, hf)
    convert_fn = getattr(hf, "convert_tokens_to_ids", None)
    unk = getattr(hf, "unk_token_id", None)
    if convert_fn is not None:
        for special_eos in ("<|eot|>", "<|eot_id|>", "<|end_of_text|>"):
            tid = convert_fn(special_eos)
            if isinstance(tid, int) and tid >= 0 and (unk is None or tid != unk):
                eos.add(tid)
    return eos


class Engine:
    """Loads the model once and serves either continuous-batched (`--max-batch > 1`) or single-stream requests."""

    def __new__(cls, args: argparse.Namespace | None = None, *_a: Any, **_kw: Any):
        if cls is Engine and args is not None:
            raw_model = getattr(args, "model", None)
            if raw_model:
                from .fermion_engine import FermionNeutrino2Engine, is_neutrino2_checkpoint

                if is_neutrino2_checkpoint(raw_model):
                    return FermionNeutrino2Engine(args)
        return super().__new__(cls)

    def __init__(self, args: argparse.Namespace):
        # MLX arrays carry stream handles bound to their creating thread; run all MLX work on one executor thread.
        self.scheduler = None
        self.max_concurrent = 1
        self.last_generation_tps: float | None = None
        self.effective_prefill_chunk: int | None = None
        self.capacity_controller = CapacityController(
            normalize_capacity(getattr(args, "capacity", DEFAULT_CAPACITY))
        )
        self._prev_wired_limit: int | None = None
        self._working_set_bytes: int = 0
        self._sched_future = None
        self._waiting_lock = threading.Lock()
        self._waiting_requests = 0
        self._tpl_lock = threading.Lock()
        self._tok_prefix_cache: list[tuple[tuple[Any, ...], str, list[int]]] = []
        self._tok_boundary_probe: tuple[tuple[Any, ...], str | None] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lamq6-mlx")
        try:
            self._executor.submit(self._load, args).result()
            if self.scheduler is not None:
                self._sched_future = self._executor.submit(self.scheduler.run_forever)
        except BaseException:
            self.close()
            raise

    def set_capacity(self, value: int) -> int:
        """Update live inference duty-cycle capacity (20-100 in 10% steps)."""
        return self.capacity_controller.set_capacity(value)

    def _has_waiting_request(self) -> bool:
        lock = getattr(self, "_waiting_lock", None)
        if lock is None:
            return False
        with lock:
            return getattr(self, "_waiting_requests", 0) > 0

    def _flush_prompt_cache(self) -> None:
        pc = getattr(self, "prompt_cache", None)
        if pc is None or not hasattr(pc, "flush_pending_disk"):
            return
        if self._has_waiting_request():
            return
        try:
            pc.flush_pending_disk(wait=False, abort_check=self._has_waiting_request)
        except TypeError:
            pc.flush_pending_disk()
        except Exception as exc:
            server_log(f"prompt cache background save skipped: {exc}")

    def schedule_cache_flush(self) -> None:
        """Queue deferred post-generation prompt-cache persistence onto the MLX worker thread."""
        pc = getattr(self, "prompt_cache", None)
        if pc is None or not getattr(pc, "defer_disk_save", False) or not hasattr(pc, "flush_pending_disk"):
            return
        ex = getattr(self, "_executor", None)
        if ex is None:
            return
        try:
            ex.submit(self._flush_prompt_cache)
        except RuntimeError:
            pass

    def close(self) -> None:
        """Stop scheduler, flush/release cache, close model handles, and restore wired memory."""
        sched = getattr(self, "scheduler", None)
        if sched is not None:
            sched.stop()
        sf = getattr(self, "_sched_future", None)
        if sf is not None:
            try:
                sf.result(timeout=5.0)
            except Exception:
                pass
            self._sched_future = None
        ex = getattr(self, "_executor", None)
        pc = getattr(self, "prompt_cache", None)
        if ex is not None and pc is not None:
            def _release_cache() -> None:
                if hasattr(pc, "flush_pending_disk"):
                    try:
                        pc.flush_pending_disk()
                    except Exception:
                        pass
                if hasattr(pc, "close"):
                    try:
                        pc.close()
                    except Exception:
                        pass
                if hasattr(pc, "release_hot"):
                    pc.release_hot()

            try:
                ex.submit(_release_cache).result(timeout=15.0)
            except Exception:
                if hasattr(pc, "close"):
                    try:
                        pc.close()
                    except Exception:
                        pass
                if hasattr(pc, "release_hot"):
                    pc.release_hot()
        elif pc is not None and hasattr(pc, "close"):
            try:
                pc.close()
            except Exception:
                pass
        d = getattr(self, "drafter", None)
        if d is not None and hasattr(d, "close"):
            try:
                d.close()
            except Exception:
                pass
        m = getattr(self, "m", None)
        if m is not None and hasattr(m, "close"):
            try:
                m.close()
            except Exception:
                pass
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=True)
        # Drop references to model weights, tokenizer, caches, and runtime handles so GC + mx.clear_cache() reclaim RAM.
        self.scheduler = None
        self.prompt_cache = None
        self.drafter = None
        self.m = None
        self.rt = None
        self.tok = None
        self.hf = None
        self._tok_prefix_cache = []
        self._tok_boundary_probe = None
        prev_wire = getattr(self, "_prev_wired_limit", None)
        if prev_wire is not None:
            try:
                import mlx.core as mx

                mx.set_wired_limit(prev_wire)
            except Exception:
                pass
            self._prev_wired_limit = None

    def _load(self, args: argparse.Namespace) -> None:
        from ..runtime import detect_format, resolve_path

        self.args = args
        path = resolve_path(args.model)
        fmt = detect_format(path)
        if fmt not in ("inkling2-packed", "qwen4-packed-1", MLX_LM_FORMAT, *NANO_FORMATS, *GLIMMER_FORMATS):
            raise SystemExit(
                f"lamq6 serve supports packed Inkling-2-Mini (inkling2-packed), Qwen4 "
                f"(qwen4-packed-1 / qwen4-packed-1-split), Mistral 5 Nano "
                f"({', '.join(NANO_FORMATS)}), Muse Glimmer 1.5 ({', '.join(sorted(GLIMMER_FORMATS))}), "
                f"and compact MLX-LM ({MLX_LM_FORMAT}) models; "
                f"{args.model} is {fmt}"
            )
        from ..model_config import model_defaults_for_format

        self.fmt = fmt
        self.model_type = detect_mlx_lm_model_type(path) if fmt == MLX_LM_FORMAT else None
        self.default_repetition_penalty = 1.0
        defaults = model_defaults_for_format(fmt, model_type=self.model_type)
        self.model_defaults = defaults
        if getattr(args, "context", None) is None:
            if fmt in NANO_FORMATS:
                max_pos = defaults.default_context
                params_path = path / "params.json"
                if params_path.is_file():
                    max_pos = int(json.loads(params_path.read_bytes()).get("max_position_embeddings", defaults.default_context))
                args.context = min(defaults.default_context, max_pos)
            elif fmt in GLIMMER_FORMATS:
                max_pos = defaults.default_context
                for cfg_name in ("lamq_glimmer_manifest.json", "config.json"):
                    cfg_path = path / cfg_name
                    if cfg_path.is_file():
                        try:
                            cfg_raw = json.loads(cfg_path.read_bytes())
                            tc = cfg_raw.get("text_config", cfg_raw) if isinstance(cfg_raw, dict) else {}
                            raw_pos = tc.get("max_position_embeddings") if isinstance(tc, dict) else None
                            if isinstance(raw_pos, int) and raw_pos >= 2:
                                max_pos = raw_pos
                                break
                        except (OSError, ValueError, TypeError):
                            pass
                args.context = min(defaults.default_context, max_pos)
            elif fmt == MLX_LM_FORMAT:
                max_pos = defaults.default_context
                cfg_path = path / "config.json"
                if cfg_path.is_file():
                    cfg_raw = json.loads(cfg_path.read_bytes())
                    tc = cfg_raw.get("text_config", cfg_raw)
                    max_pos = int(tc.get("max_position_embeddings", defaults.default_context))
                args.context = min(defaults.default_context, max_pos)
            else:
                args.context = defaults.default_context
        eff_sampling = defaults.sampling.resolve(
            temp=getattr(args, "temp", None),
            top_p=getattr(args, "top_p", None),
            top_k=getattr(args, "top_k", None),
            min_p=getattr(args, "min_p", None),
        )
        args.temp = eff_sampling.temp
        args.top_p = eff_sampling.top_p
        args.top_k = eff_sampling.top_k
        args.min_p = eff_sampling.min_p
        if fmt in NANO_FORMATS:
            self._load_mistral5(args, path)
            return
        if fmt in GLIMMER_FORMATS:
            self._load_glimmer(args, path)
            return
        if fmt == "qwen4-packed-1":
            self._load_qwen4(args, path)
            return
        if fmt == MLX_LM_FORMAT:
            self._load_mlx_lm(args, path)
            return
        if getattr(args, "swift", False):
            raise ValueError("--swift requires a whole packed Qwen4 model")
        if getattr(args, "seed", None) is not None:
            raise ValueError("--seed on MLX requires a packed Qwen4 model")
        if getattr(args, "draft_block_size", None) is not None:
            raise ValueError("--draft-steps on MLX requires a packed Qwen4 model")
        if args.prefill_chunk < -1:
            raise ValueError("Inkling --prefill-chunk must be -1, zero, or positive")
        self._load_inkling(args, path)

    def _load_mistral5(self, args: argparse.Namespace, path: Path) -> None:
        import mlx.core as mx

        from ..mistral5.prompt_cache import Mistral5PromptCache
        from ..runtime import Runtime

        if getattr(args, "swift", False):
            raise ValueError("--swift requires a whole packed Qwen4 model")
        if getattr(args, "global_kv", None) or getattr(args, "codec", "full") != "full":
            raise ValueError("Mistral 5 Nano uses native FP8 KV cache and does not support --global-kv or --codec")
        raw_chunk = getattr(args, "prefill_chunk", None)
        if raw_chunk is not None and raw_chunk < -1:
            raise ValueError("Mistral 5 Nano --prefill-chunk must be -1, zero, or positive")

        t0 = time.perf_counter()
        self.rt = Runtime.load(
            path,
            drafter=args.drafter,
            vision=getattr(args, "vision", None),
            vision_mode=getattr(args, "vision_mode", "auto"),
            **mistral5_load_kwargs(args),
        )
        self.m = self.rt.model
        self.tok = self.rt.tokenizer
        self.hf = self.tok
        self.drafter = self.m.mtp
        self.ids = {}
        self.eos_ids = {int(self.tok.eos)}
        self.scheduler = None
        self.max_concurrent = 1

        max_pos = int(self.m.config.max_position_embeddings)
        if args.context > max_pos:
            raise ValueError(f"--context ({args.context}) exceeds model max_position_embeddings ({max_pos})")

        model_root = getattr(self.rt, "model_path", None) or path
        params_path = Path(model_root) / "params.json"
        self._nano_vision_config = (
            json.loads(params_path.read_bytes()).get("vision_encoder") if params_path.is_file() else None
        )

        cache_dir = getattr(args, "prompt_cache_dir", None)
        if cache_dir:
            self.prompt_cache = Mistral5PromptCache(
                max_entries=int(args.prompt_cache or 0),
                cache_dir=cache_dir,
                max_disk_gb=float(getattr(args, "prompt_cache_gb", 20.0)),
                defer_disk_save=True,
            )
        elif args.prompt_cache:
            self.prompt_cache = Mistral5PromptCache(
                max_entries=int(args.prompt_cache),
                defer_disk_save=True,
            )
        else:
            self.prompt_cache = None

        try:
            from ..common.native_metal import native_metal_enabled

            ws = int((mx.device_info() or {}).get("max_recommended_working_set_size", 0) or 0)
            self._working_set_bytes = ws
            m5_native = native_metal_enabled() and os.environ.get("LAMQ_M5_NATIVE_METAL", "1") != "0"
            if ws > 0 and hasattr(mx, "set_wired_limit") and not m5_native:
                self._prev_wired_limit = mx.set_wired_limit(ws)
        except Exception:
            pass

        chunk_eff = int(raw_chunk) if (isinstance(raw_chunk, int) and raw_chunk > 0) else 512
        self.effective_prefill_chunk = chunk_eff
        raw_preset = getattr(args, "preset", "auto") or "auto"
        if getattr(args, "cache_gb", None) is not None:
            self.effective_preset: str | None = f"{args.cache_gb:g}gb"
        elif raw_preset == "auto":
            from ..mistral5.bundle import default_nano_preset

            self.effective_preset = default_nano_preset(getattr(self.m, "meta", None))
        else:
            self.effective_preset = str(raw_preset)
        draft_label = "with mtp" if self.drafter is not None else "serial"
        arena = getattr(self.m, "cache", None)
        residency_note = (
            ", experts=resident"
            if arena is None
            else f", expert_cache={arena.capacity / 1e9:.2f} GB"
        )
        disk_note = f", disk_cache={cache_dir}" if cache_dir else ""
        server_log(
            f"loaded {args.model} ({draft_label}{residency_note}, kv=fp8, embed=stream, "
            f"prefill_chunk={chunk_eff}{disk_note}, single-stream) in "
            f"{time.perf_counter() - t0:.1f}s, {mx.get_active_memory() / 1e9:.2f} GB"
        )

    def _load_glimmer(self, args: argparse.Namespace, path: Path) -> None:
        import mlx.core as mx

        from ..runtime import Runtime

        if getattr(args, "swift", False):
            raise ValueError("--swift requires a whole packed Qwen4 model")
        if getattr(args, "codec", "full") != "full":
            raise ValueError("Muse Glimmer 1.5 does not support --codec latin")
        raw_kv = getattr(args, "global_kv", None)
        if raw_kv is not None and raw_kv not in ("bf16", "q8_0", "q4_0", "sympq_e8"):
            raise ValueError(f"Muse Glimmer 1.5 --global-kv must be bf16, q8_0, q4_0, or sympq_e8 (got {raw_kv!r})")
        raw_sparse_k = getattr(args, "global_sparse_k", None)
        if raw_sparse_k is not None and (
            isinstance(raw_sparse_k, bool) or not isinstance(raw_sparse_k, int) or not 0 <= raw_sparse_k < (1 << 31)
        ):
            raise ValueError("Muse Glimmer 1.5 --global-sparse-k must be an integer in [0, 2^31 - 1]")
        raw_ane_prefill = getattr(args, "ane_prefill", None)
        if raw_ane_prefill is not None and str(raw_ane_prefill).strip().lower() not in ("auto", "on", "off"):
            raise ValueError("Muse Glimmer 1.5 --ane-prefill must be auto, on, or off")
        raw_chunk = getattr(args, "prefill_chunk", None)
        if raw_chunk is not None and raw_chunk < -1:
            raise ValueError("Muse Glimmer 1.5 --prefill-chunk must be -1, zero, or positive")

        t0 = time.perf_counter()
        self.rt = Runtime.load(
            path,
            drafter=args.drafter,
            global_kv=raw_kv,
            global_sparse_k=raw_sparse_k,
            ane_prefill=raw_ane_prefill,
        )
        self.m = self.rt.model
        self.tok = self.rt.tokenizer
        inner = getattr(self.tok, "_tokenizer", None)
        self.hf = inner if (inner is not None and hasattr(inner, "convert_tokens_to_ids")) else self.tok
        self.drafter = self.rt.drafter
        self.ids = {}
        model_root = getattr(self.rt, "model_path", None) or path
        self.eos_ids = _collect_glimmer_eos_ids(Path(model_root), self.tok, self.hf)
        self.scheduler = None
        self.max_concurrent = 1
        self.vision_supported = False

        kv_effective = getattr(self.m, "kv_mode", None) or raw_kv or recommend_glimmer_kv_mode()
        try:
            if getattr(self.m, "packed_dir", None) is None:
                self.m.packed_dir = Path(model_root)
            if getattr(self.m, "kv_mode", None) is None:
                self.m.kv_mode = kv_effective
        except Exception:
            pass

        cfg_obj = getattr(self.m, "config", None) or getattr(self.m, "cfg", None)
        max_pos = getattr(cfg_obj, "max_position_embeddings", None)
        if isinstance(max_pos, int) and max_pos >= 2 and args.context > max_pos:
            raise ValueError(f"--context ({args.context}) exceeds model max_position_embeddings ({max_pos})")

        cache_dir = getattr(args, "prompt_cache_dir", None)
        if cache_dir or args.prompt_cache:
            from ..glimmer.prompt_cache import GlimmerPromptCache

            self.prompt_cache = GlimmerPromptCache(
                cache_dir=cache_dir,
                max_entries=int(args.prompt_cache or 0),
                max_disk_gb=float(getattr(args, "prompt_cache_gb", 20.0)),
            )
        else:
            self.prompt_cache = None

        try:
            ws = int((mx.device_info() or {}).get("max_recommended_working_set_size", 0) or 0)
            self._working_set_bytes = ws
        except Exception:
            pass

        self._glimmer_explicit_chunk = int(raw_chunk) if (isinstance(raw_chunk, int) and raw_chunk > 0) else None
        chunk_eff = self._glimmer_explicit_chunk or 2048
        self.effective_prefill_chunk = chunk_eff
        draft_label = "with dflash2" if self.drafter is not None else "serial"
        disk_note = f", disk_cache={cache_dir}" if cache_dir else ""
        sparse_eff = int(getattr(self.m, "global_sparse_k", 0) or 0)
        sparse_note = f", sparse_k={sparse_eff}" if sparse_eff > 0 else ""
        ane_note = f", ane_prefill={raw_ane_prefill or os.environ.get('LAMQ_GLIMMER_ANE_PREFILL', 'auto')}"
        server_log(
            f"loaded {args.model} ({draft_label}, kv={kv_effective}{sparse_note}{ane_note}, "
            f"prefill_chunk={chunk_eff}{disk_note}, single-stream) in "
            f"{time.perf_counter() - t0:.1f}s, {mx.get_active_memory() / 1e9:.2f} GB"
        )

    def _load_qwen4(self, args: argparse.Namespace, path: Path) -> None:
        import mlx.core as mx

        from ..qwen4 import Qwen4PromptCache, default_qwen4_prefill_chunk
        from ..runtime import Runtime

        t0 = time.perf_counter()
        self.rt = Runtime.load(
            path,
            drafter=args.drafter,
            verify=not args.no_verify,
            global_kv=getattr(args, "global_kv", None),
            **qwen4_load_kwargs(args),
        )
        self.tok = self.rt.tokenizer
        inner = getattr(self.tok, "_tokenizer", None)
        self.hf = inner if (inner is not None and hasattr(inner, "convert_tokens_to_ids")) else self.tok
        self.m = self.rt.model
        self.drafter = self.rt.drafter
        self.ids = {}
        self.eos_ids = _collect_qwen4_eos_ids(getattr(self.rt, "model_path", None) or path, self.tok, self.hf)
        self.scheduler = None
        self.max_concurrent = 1

        cache_dir = getattr(args, "prompt_cache_dir", None)
        if cache_dir:
            self.prompt_cache = Qwen4PromptCache(
                max_entries=int(args.prompt_cache or 0),
                cache_dir=cache_dir,
                max_disk_gb=float(getattr(args, "prompt_cache_gb", 20.0)),
                defer_disk_save=True,
            )
        elif args.prompt_cache:
            self.prompt_cache = Qwen4PromptCache(max_entries=args.prompt_cache, defer_disk_save=True)
        else:
            self.prompt_cache = None

        try:
            mx.set_cache_limit(512 << 20)
        except Exception:
            pass
        try:
            from ..common.native_metal import native_metal_enabled

            ws = int((mx.device_info() or {}).get("max_recommended_working_set_size", 0) or 0)
            self._working_set_bytes = ws
            if ws > 0 and hasattr(mx, "set_wired_limit") and not native_metal_enabled():
                self._prev_wired_limit = mx.set_wired_limit(ws)
        except Exception:
            pass

        mode_note = f", router={self.m.active_router_mode}" if getattr(self.m, "is_split", False) else ""
        cache_mb = int(getattr(self.m, "gpu_expert_cache_mb", 0) or 0)
        expert_cache_note = f", gpu_expert_cache={cache_mb} MiB" if cache_mb > 0 else ""
        kv_val = getattr(self.m, "kv_mode", None)
        kv_note = f", kv={kv_val}" if kv_val else ""
        embed_obj = getattr(self.m, "embed", None)
        embed_note = (
            (", embed=gpu" if getattr(embed_obj, "_gpu_dense", None) is not None else ", embed=stream")
            if embed_obj is not None
            else ""
        )
        chunk_eff = args.prefill_chunk if args.prefill_chunk and args.prefill_chunk > 0 else default_qwen4_prefill_chunk(
            split=getattr(self.m, "is_split", False)
        )
        self.effective_prefill_chunk = int(chunk_eff)
        disk_note = f", disk_cache={cache_dir}" if cache_dir else ""
        if self.drafter is None:
            draft_label = "serial"
        elif getattr(self.drafter, "is_dflash2", False):
            draft_label = f"with dflash2 (Q{self.drafter.bits}, block={self.drafter.block_size})"
        else:
            draft_label = "with drafter"
        server_log(
            f"loaded {args.model} ({draft_label}"
            f"{mode_note}{expert_cache_note}{kv_note}{embed_note}, prefill_chunk={chunk_eff}{disk_note}, single-stream) in "
            f"{time.perf_counter() - t0:.1f}s, {mx.get_active_memory() / 1e9:.2f} GB"
        )

    def _load_mlx_lm(self, args: argparse.Namespace, path: Path) -> None:
        import mlx.core as mx

        if getattr(args, "swift", False):
            raise ValueError("--swift requires a whole packed Qwen4 model")
        if getattr(args, "global_kv", None) or getattr(args, "codec", "full") != "full":
            raise ValueError("Compact MLX-LM models do not support --global-kv or --codec")

        t0 = time.perf_counter()
        model, tok, loaded_cfg = load_mlx_lm_model(path)
        self.rt = None
        self.m = model
        self.tok = tok
        inner = getattr(tok, "_tokenizer", None)
        self.hf = inner if (inner is not None and hasattr(inner, "convert_tokens_to_ids")) else tok
        self.drafter = None
        self.ids = {}
        self.model_type = str(loaded_cfg.get("model_type") or self.model_type or "").strip().lower() or None
        self.default_repetition_penalty = read_default_repetition_penalty(path, self.model_type)
        self.eos_ids = _collect_qwen4_eos_ids(path, self.tok, self.hf)
        self.scheduler = None
        self.max_concurrent = 1
        self.vision_supported = False
        try:
            self.m.packed_dir = path
            self.m.kv_mode = "fp16"
        except Exception:
            pass

        tc = loaded_cfg.get("text_config", loaded_cfg) if isinstance(loaded_cfg, dict) else {}
        max_pos = int(
            getattr(getattr(self.m, "config", None), "max_position_embeddings", None)
            or (tc.get("max_position_embeddings") if isinstance(tc, dict) else None)
            or args.context
        )
        if args.context > max_pos:
            args.context = max_pos

        self.prompt_cache = None if getattr(args, "no_prefix_cache", False) else MlxLmPrefixCache()
        raw_chunk = getattr(args, "prefill_chunk", None)
        chunk_eff = int(raw_chunk) if (isinstance(raw_chunk, int) and raw_chunk > 0) else 2048
        self.effective_prefill_chunk = chunk_eff

        try:
            ws = int((mx.device_info() or {}).get("max_recommended_working_set_size", 0) or 0)
            self._working_set_bytes = ws
        except Exception:
            pass

        server_log(
            f"loaded {args.model} (mlx-lm/{self.model_type or 'auto'}, kv=fp16, "
            f"prefill_chunk={chunk_eff}, single-stream) in "
            f"{time.perf_counter() - t0:.1f}s, {mx.get_active_memory() / 1e9:.2f} GB"
        )

    def _load_inkling(self, args: argparse.Namespace, path: Path) -> None:
        import mlx.core as mx

        from ..legacy.inkling import ContinuousBatchScheduler, PromptCache
        from ..legacy.inkling.generate import _unwrap_model
        from ..runtime import Runtime

        t0 = time.perf_counter()
        self.rt = Runtime.load(
            path,
            drafter=args.drafter,
            verify=not args.no_verify,
            codec=getattr(args, "codec", "full"),
            global_kv=getattr(args, "global_kv", None),
        )
        self.tok = self.rt.tokenizer
        self.hf = getattr(self.tok, "_tokenizer", self.tok)
        self.m = _unwrap_model(self.rt.model)
        self.drafter = self.rt.drafter
        self.ids = {}
        for k, s in SPECIAL.items():
            tid = self.hf.convert_tokens_to_ids(s)
            if not isinstance(tid, int) or tid < 0:
                raise SystemExit(f"tokenizer has no {s}; is this an Inkling-2 model?")
            self.ids[k] = tid
        self.eos_ids = {self.ids["eos"]}

        cache_dir = getattr(args, "prompt_cache_dir", None)
        req_max_batch = max(1, int(getattr(args, "max_batch", 32)))
        kv_mode_active = getattr(self.m.cfg, "global_kv_mode", "fp16")
        kv_single_only = kv_mode_active not in ("fp16", "fp8", "q4", "nested")
        if req_max_batch > 1 and (cache_dir or kv_single_only):
            why = f"--global-kv {kv_mode_active}" if kv_single_only else "--prompt-cache-dir"
            server_log(f"note: falling back to --max-batch 1 because {why} is active")
            req_max_batch = 1

        if req_max_batch > 1 and self.m.cfg.use_fast_metal:
            self.prompt_cache = None
            allow_pfx = (
                not getattr(args, "no_prefix_cache", False)
                and _is_loopback(getattr(args, "host", "127.0.0.1"))
                and not os.environ.get("LAMQ_API_KEY")
            )
            self.scheduler = ContinuousBatchScheduler(
                self.m,
                drafter=self.drafter,
                eos_id=self.ids["eos"],
                max_batch=req_max_batch,
                prefill_step=max(64, int(getattr(args, "prefill_step", 512))),
                dspark_max_batch=max(0, int(getattr(args, "dspark_max_batch", 4))),
                enable_prefix_cache=allow_pfx,
                auto_start=False,
            )
            self.max_concurrent = req_max_batch * 2
        else:
            self.scheduler = None
            self.max_concurrent = 1
            if cache_dir:
                from ..legacy.inkling.prompt_cache import DiskPromptCache

                self.prompt_cache = DiskPromptCache(
                    cache_dir,
                    max_entries=max(1, int(args.prompt_cache or 2)),
                    max_disk_gb=float(getattr(args, "prompt_cache_gb", 20.0)),
                )
            elif args.prompt_cache:
                self.prompt_cache = PromptCache(max_entries=args.prompt_cache)
            else:
                self.prompt_cache = None

        batch_note = f", max_batch={req_max_batch}" if self.scheduler is not None else ", single-stream"
        server_log(
            f"loaded {args.model} ({'with drafter' if self.drafter is not None else 'serial'}{batch_note}) in "
            f"{time.perf_counter() - t0:.1f}s, {mx.get_active_memory() / 1e9:.2f} GB"
        )

    def _repeat_guard_enabled(self) -> bool:
        explicit = getattr(self.args, "repeat_guard", None)
        if isinstance(explicit, bool):
            return explicit
        if getattr(self.args, "no_repeat_guard", False):
            return False
        return os.environ.get("LAMQ_REPEAT_GUARD", "1").strip() not in ("0", "false", "no", "off")

    def _verified_boundary_delim(self, kw_sample: dict[str, Any]) -> tuple[tuple[Any, ...], str | None]:
        """Probe once per tokenizer/template whether incremental encoding at special-token boundaries is bit-exact."""
        tok = self.tok
        tpl_id = (
            id(tok),
            getattr(tok, "chat_template", None),
            getattr(tok, "name_or_path", None),
        )
        probe = getattr(self, "_tok_boundary_probe", None)
        if probe is not None and probe[0] == tpl_id:
            return probe
        delim: str | None = None
        encode_fn = getattr(tok, "encode", None)
        if callable(encode_fn):
            try:
                probe_msgs = [{"role": "user", "content": "hi"}]
                probe_kw = {k: v for k, v in kw_sample.items() if k in ("reasoning_effort", "enable_thinking")}
                rendered = tok.apply_chat_template(probe_msgs, tokenize=False, add_generation_prompt=True, **probe_kw)
                if isinstance(rendered, str):
                    direct = tok.apply_chat_template(probe_msgs, tokenize=True, add_generation_prompt=True, **probe_kw)
                    if isinstance(direct, dict) or hasattr(direct, "input_ids"):
                        direct = direct["input_ids"]
                    direct_ids = [int(x) for x in direct]
                    enc_ids = [int(x) for x in encode_fn(rendered, add_special_tokens=False)]
                    if enc_ids == direct_ids:
                        for cand in ("<|im_start|>", "<|message_user|>", "<|message_model|>", "<|start|>"):
                            if cand not in rendered:
                                continue
                            c_ids = [int(x) for x in encode_fn(cand, add_special_tokens=False)]
                            if len(c_ids) != 1:
                                continue
                            if (
                                [int(x) for x in encode_fn("a" + cand + "b", add_special_tokens=False)]
                                == [int(x) for x in encode_fn("a", add_special_tokens=False)]
                                + c_ids
                                + [int(x) for x in encode_fn("b", add_special_tokens=False)]
                                and [int(x) for x in encode_fn("a\n" + cand + "user\n", add_special_tokens=False)]
                                == [int(x) for x in encode_fn("a\n", add_special_tokens=False)]
                                + [int(x) for x in encode_fn(cand + "user\n", add_special_tokens=False)]
                            ):
                                delim = cand
                                break
            except Exception:
                delim = None
        result = (tpl_id, delim)
        self._tok_boundary_probe = result
        return result

    def _tokenize_rendered_incremental(self, rendered: str, tpl_sig: tuple[Any, ...], delim: str) -> list[int]:
        """Reuse cached token IDs for verified special-token prefixes of `rendered`."""
        lock = getattr(self, "_tpl_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._tpl_lock = lock
        cache = getattr(self, "_tok_prefix_cache", None)
        if cache is None:
            cache = []
            self._tok_prefix_cache = cache

        def _enc(text: str) -> list[int]:
            return [int(x) for x in self.tok.encode(text, add_special_tokens=False)]

        best_str = ""
        best_ids: list[int] | None = None
        with lock:
            for sig, p_str, p_ids in cache:
                if sig != tpl_sig:
                    continue
                plen = len(p_str)
                if plen > len(best_str) and rendered.startswith(p_str):
                    if plen == len(rendered) or rendered.startswith(delim, plen):
                        best_str = p_str
                        best_ids = p_ids

        if best_ids is not None:
            tail = rendered[len(best_str) :]
            if not tail:
                return list(best_ids)
            last_d = tail.rfind(delim)
            new_entries: list[tuple[tuple[Any, ...], str, list[int]]] = []
            if last_d > 0:
                mid_ids = best_ids + _enc(tail[:last_d])
                ids = mid_ids + _enc(tail[last_d:])
                new_entries.append((tpl_sig, rendered[: len(best_str) + last_d], mid_ids))
            else:
                ids = best_ids + _enc(tail)
            new_entries.append((tpl_sig, rendered, ids))
        else:
            last_d = rendered.rfind(delim)
            new_entries = []
            if last_d > 0:
                p_ids = _enc(rendered[:last_d])
                ids = p_ids + _enc(rendered[last_d:])
                new_entries.append((tpl_sig, rendered[:last_d], p_ids))
            else:
                ids = _enc(rendered)
            new_entries.append((tpl_sig, rendered, ids))

        with lock:
            for entry in new_entries:
                cache[:] = [e for e in cache if not (e[0] == entry[0] and e[1] == entry[1])]
                cache.append(entry)
            if len(cache) > 8:
                del cache[:-8]
        return list(ids)

    def _apply_template(self, req: dict, *, tokenize: bool, guard: bool = False, images=None):
        if images is None and getattr(self, "fmt", None) == "qwen4-packed-1":
            images = []
        messages = normalize_messages(req.get("messages"), images=images)
        if guard and self._repeat_guard_enabled():
            messages, _ = apply_repetition_guard(messages, endpoint=str(req.get("_endpoint", "chat")))
        tools, tool_names = request_tools(req)
        effort = req.get("reasoning_effort")
        if isinstance(effort, dict):
            effort = effort.get("effort")
        if isinstance(effort, str):
            effort = effort.strip().lower()
            if effort not in EFFORTS:
                raise RequestError(400, "unknown reasoning_effort")
        else:
            effort = _number({"reasoning_effort": effort}, "reasoning_effort", self.args.reasoning_effort, low=0, high=0.99)
        if getattr(self, "fmt", "inkling2-packed") == "qwen4-packed-1":
            effort = _qwen4_effort(effort)
        elif getattr(self, "fmt", None) in GLIMMER_FORMATS:
            effort = _glimmer_effort(effort)
        elif getattr(self, "fmt", None) == MLX_LM_FORMAT and getattr(self, "model_type", None) == "lfm3":
            effort = "off" if effort in ("off", "none") else "high"
        elif effort == "off":
            effort = "none"
        add_prompt = req.get("add_generation_prompt", True)
        if type(add_prompt) is not bool:
            raise RequestError(400, "add_generation_prompt must be a boolean")
        if getattr(self, "fmt", None) == MLX_LM_FORMAT and getattr(self, "model_type", None) == "lfm3":
            kw: dict[str, Any] = dict(
                tokenize=tokenize,
                add_generation_prompt=add_prompt,
                enable_thinking=(effort != "off"),
            )
        else:
            kw = dict(tokenize=tokenize, add_generation_prompt=add_prompt, reasoning_effort=effort)
        if tools:
            kw["tools"] = tools
        try:
            if tokenize:
                tpl_id, delim = self._verified_boundary_delim(kw)
                if delim is not None:
                    rendered = self.tok.apply_chat_template(messages, **{**kw, "tokenize": False})
                    if isinstance(rendered, str):
                        return self._tokenize_rendered_incremental(rendered, (*tpl_id, delim), delim), effort, tool_names
            try:
                return self.tok.apply_chat_template(messages, **kw), effort, tool_names
            except TypeError:
                if "reasoning_effort" in kw and getattr(self, "fmt", None) in GLIMMER_FORMATS:
                    kw_plain = {k: v for k, v in kw.items() if k != "reasoning_effort"}
                    return self.tok.apply_chat_template(messages, **kw_plain), effort, tool_names
                raise
        except Exception as e:
            raise RequestError(400, "chat template could not render messages and tools") from e

    def _nano_checkpoint(self, ids: list[int]) -> int | None:
        start = self.tok.special.get("[INST]")
        if start is None:
            return None
        end = next((i for i, token in enumerate(ids) if token == start), 0)
        return end if end >= 256 else None

    def _encode_mistral5(
        self,
        messages: list[dict[str, Any]],
        effort: str,
        images: list[str],
        *,
        tools: list[dict[str, Any]] | None,
        public_only: bool,
    ) -> tuple[list[int], list[Any] | None]:
        if not images:
            return [int(x) for x in self.tok.chat(messages, effort, tools=tools)], None
        from PIL import Image

        from ..mistral5.vision import prepare_image
        from ..vision_common import VisionContextError

        vision_cfg = getattr(self, "_nano_vision_config", None)
        if getattr(self.m, "vision", None) is None or vision_cfg is None:
            raise ValueError(
                "image input requires a Pixtral companion (--vision auto or a local path)"
            )
        markers = [(source,) for source in images]
        layout = self.tok.chat(messages, effort, image_tokens=markers, tools=tools)
        spare = self.args.context - 1 - len(layout) - len(markers)
        if spare < 0:
            raise VisionContextError("images exceed the available context")
        pixel_budget = Image.MAX_IMAGE_PIXELS
        ids: list[int] = []
        pixels: list[Any] = []
        for token in layout:
            if isinstance(token, int):
                ids.append(token)
                continue
            grid, image = prepare_image(
                token,
                vision_cfg,
                public_only=public_only,
                visual_budget=spare + 2,
                pixel_budget=pixel_budget,
            )
            spare -= len(grid) - 2
            if pixel_budget is not None:
                pixel_budget -= image.shape[-2] * image.shape[-1]
            ids.extend(grid)
            pixels.append(image)
        return ids, pixels

    def _prepare_mistral5(self, req: dict) -> dict:
        from ..vision_common import VisionContextError

        images: list[str] = []
        messages = normalize_messages(req.get("messages"), images=images)
        if self._repeat_guard_enabled():
            messages, _ = apply_repetition_guard(messages, endpoint=str(req.get("_endpoint", "chat")))
        tools, tool_names = request_tools(req)
        effort = _nano_effort(req.get("reasoning_effort"), getattr(self.args, "reasoning_effort", "medium"))
        try:
            ids, pixels = self._encode_mistral5(
                messages,
                effort,
                images,
                tools=tools or None,
                public_only=req.get("_remote_image_client", False),
            )
        except VisionContextError as exc:
            raise RequestError(400, str(exc), "exceed_context_size_error") from exc
        except (ValueError, OSError) as exc:
            raise RequestError(400, str(exc)) from exc
        if not ids:
            raise RequestError(400, "chat template produced no tokens")
        ctx = self.args.context
        if len(ids) >= ctx:
            raise RequestError(
                400,
                f"the request exceeds the available context size, try increasing it "
                f"(prompt {len(ids)} tokens, context {ctx})",
                "exceed_context_size_error",
            )
        remaining = ctx - len(ids)
        max_tokens = _number(req, "max_completion_tokens", None, low=1, integer=True)
        if max_tokens is None:
            max_tokens = _number(req, "max_tokens", self.args.max_tokens, low=1, integer=True)
        if max_tokens is None:
            max_tokens = remaining
        from ..model_config import model_defaults_for_format

        sdef = model_defaults_for_format(getattr(self, "fmt", None)).sampling.resolve(
            temp=getattr(self.args, "temp", None),
            top_p=getattr(self.args, "top_p", None),
            top_k=getattr(self.args, "top_k", None),
            min_p=getattr(self.args, "min_p", None),
        )
        top_p = _number(req, "top_p", sdef.top_p, low=0, high=1)
        temp = _number(req, "temperature", sdef.temp, low=0, high=2)
        min_p = _number(req, "min_p", sdef.min_p, low=0, high=1)
        vocab_size = int(self.m.config.vocab_size)
        return {
            "ids": ids,
            "effort": effort,
            "tool_names": tool_names,
            "tool_schemas": tool_parameter_schemas(req.get("tools")) if tool_names else {},
            "max_tokens": min(max_tokens, remaining),
            "temp": temp if top_p else 0.0,
            "min_p": min_p,
            "top_p": top_p or 1.0,
            "top_k": min(_number(req, "top_k", sdef.top_k, low=0, integer=True), vocab_size),
            "seed": _number(
                req,
                "seed",
                getattr(self.args, "seed", None),
                low=-(1 << 63),
                high=(1 << 64) - 1,
                integer=True,
            ),
            "use_cache": pixels is None and req.get("cache_prompt", True) is not False,
            "checkpoint_prefix": self._nano_checkpoint(ids) if pixels is None else None,
            "vision": pixels,
        }

    def render(self, req: dict) -> str:
        """Render messages into a formatted chat prompt string."""
        if getattr(self, "fmt", None) in NANO_FORMATS:
            messages = normalize_messages(req.get("messages"))
            tools, _ = request_tools(req)
            effort = _nano_effort(req.get("reasoning_effort"), getattr(self.args, "reasoning_effort", "medium"))
            try:
                ids = self.tok.chat(messages, effort, tools=tools or None)
            except ValueError as e:
                raise RequestError(400, str(e)) from e
            return self.tok.render(ids)
        return self._apply_template(req, tokenize=False, guard=False)[0]

    def tokenize(self, content: str, add_special: bool = False) -> list[int]:
        """Encode plain text into model token IDs."""
        return self.tok.encode(content, add_special_tokens=add_special)

    def prepare(self, req: dict) -> dict:
        """Validate and tokenize a request before sending any response bytes."""
        if getattr(self, "fmt", None) in NANO_FORMATS:
            return self._prepare_mistral5(req)
        images = [] if getattr(self, "fmt", None) == "qwen4-packed-1" else None
        enc, effort, tool_names = self._apply_template(
            dict(req, add_generation_prompt=True), tokenize=True, guard=True, images=images
        )
        if isinstance(enc, dict) or hasattr(enc, "input_ids"):
            enc = enc["input_ids"]
        ids = [int(x) for x in enc]
        ctx = self.args.context
        vision = None
        if images:
            vision = _prepare_vision(self.rt.vision, ids, images, ctx, req)
            ids = vision.ids
        if not ids:
            raise RequestError(400, "chat template produced no tokens")
        if len(ids) >= ctx:
            raise RequestError(
                400,
                f"the request exceeds the available context size, try increasing it "
                f"(prompt {len(ids)} tokens, context {ctx})",
                "exceed_context_size_error",
            )
        remaining = ctx - len(ids)
        max_tokens = _number(req, "max_completion_tokens", None, low=1, integer=True)
        if max_tokens is None:
            max_tokens = _number(req, "max_tokens", self.args.max_tokens, low=1, integer=True)
        if max_tokens is None:
            max_tokens = remaining
        vocab_size = (
            int(self.m.config.vocab_size)
            if getattr(self, "fmt", "inkling2-packed") in ("qwen4-packed-1", MLX_LM_FORMAT, *GLIMMER_FORMATS)
            else self.m.lm_head.order_mx.size
        )
        from ..model_config import model_defaults_for_format

        sdef = model_defaults_for_format(
            getattr(self, "fmt", None),
            model_type=getattr(self, "model_type", None),
        ).sampling.resolve(
            temp=getattr(self.args, "temp", None),
            top_p=getattr(self.args, "top_p", None),
            top_k=getattr(self.args, "top_k", None),
            min_p=getattr(self.args, "min_p", None),
        )
        return {
            "ids": ids,
            "effort": effort,
            "tool_names": tool_names,
            "tool_schemas": tool_parameter_schemas(req.get("tools")) if tool_names else {},
            "max_tokens": min(max_tokens, remaining),
            "temp": _number(req, "temperature", sdef.temp, low=0, high=2),
            "top_p": _number(req, "top_p", sdef.top_p, low=0, high=1),
            "top_k": min(_number(req, "top_k", sdef.top_k, low=0, integer=True), vocab_size),
            "min_p": _number(req, "min_p", sdef.min_p, low=0, high=1),
            "repetition_penalty": _number(
                req,
                "repetition_penalty",
                getattr(self, "default_repetition_penalty", 1.0),
                low=0.5,
                high=2.0,
            ),
            "seed": _number(
                req,
                "seed",
                getattr(self.args, "seed", None),
                low=-(1 << 63),
                high=(1 << 64) - 1,
                integer=True,
            ),
            "use_cache": vision is None and req.get("cache_prompt", True) is not False,
            "vision": vision,
        }

    def run(self, job: dict, emit: Callable[[str, Any], None], gone: Callable[[], bool]) -> tuple[dict, str]:
        """Generate for a prepared request, sending parsed events to `emit`. Returns `(usage, finish_reason)`."""
        if getattr(self, "scheduler", None) is not None:
            return self._run_batched(job, emit, gone)
        lock = getattr(self, "_waiting_lock", None)
        if lock is not None:
            with lock:
                self._waiting_requests = getattr(self, "_waiting_requests", 0) + 1
        decremented = False

        def _entry() -> tuple[dict, str]:
            nonlocal decremented
            if lock is not None:
                with lock:
                    self._waiting_requests = max(0, getattr(self, "_waiting_requests", 1) - 1)
                decremented = True
            return self._run(job, emit, gone)

        try:
            return self._executor.submit(_entry).result()
        finally:
            if lock is not None and not decremented:
                with lock:
                    self._waiting_requests = max(0, getattr(self, "_waiting_requests", 1) - 1)

    def _run_batched(self, job: dict, emit: Callable[[str, Any], None], gone: Callable[[], bool]) -> tuple[dict, str]:
        import queue as _queue

        ids = job["ids"]
        if gone():
            raise ClientGone()
        t0 = time.perf_counter()
        aborted = threading.Event()

        def _is_gone() -> bool:
            if aborted.is_set():
                return True
            if gone():
                aborted.set()
                return True
            return False

        tok_q = self.scheduler.submit(job, _is_gone)
        parser = OutputParser(self.hf, self.ids, job["tool_names"])
        n_gen, reused, prompt_s, finish = 0, 0, 0.0, None
        try:
            while True:
                try:
                    kind, payload = tok_q.get(timeout=0.5)
                except _queue.Empty:
                    if _is_gone():
                        raise ClientGone()
                    continue
                if kind == "err":
                    raise payload
                if kind == "meta":
                    reused = int(payload.get("prompt_cached_tokens", 0) or 0)
                    prompt_s = float(payload.get("prefill_s", 0.0) or 0.0)
                    continue
                if kind == "done":
                    if payload.get("aborted"):
                        raise ClientGone()
                    reused = int(payload.get("prompt_cached_tokens", reused) or 0)
                    prompt_s = float(payload.get("prefill_s", prompt_s) or 0.0)
                    break
                n_gen += 1
                for ev in parser.feed(int(payload)):
                    emit(*ev)
                if parser.done or n_gen >= job["max_tokens"]:
                    aborted.set()
                    break
            for ev in parser.close():
                emit(*ev)
            finish = parser.finish if parser.done else "length"
        finally:
            aborted.set()
            elapsed = time.perf_counter() - t0
            gen_tps = n_gen / max(elapsed - prompt_s, 1e-9)
            if n_gen > 0:
                self.last_generation_tps = gen_tps
            server_log(
                f"[batch] prompt {len(ids)} tok (cached {reused}, prefill {prompt_s:.1f}s) | gen {n_gen} tok "
                f"({gen_tps:.1f} tok/s) | effort {job['effort']} temp {job['temp']} | {finish or 'aborted'}"
            )
        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": n_gen,
            "total_tokens": len(ids) + n_gen,
            "prompt_tokens_details": {"cached_tokens": reused},
        }
        return usage, finish

    def _run_mistral5(
        self,
        job: dict,
        emit: Callable[[str, Any], None],
        gone: Callable[[], bool],
    ) -> tuple[dict, str]:
        import mlx.core as mx

        from ..mistral5.tokenizer import OutputParser as TekkenOutputParser

        ids = job["ids"]
        if gone():
            raise ClientGone()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        slept_s = 0.0
        cap_ctrl = None if job.get("bypass_capacity") else getattr(self, "capacity_controller", None)
        cap_ctx = cap_ctrl.scope(cancel_check=gone) if cap_ctrl is not None else cancel_scope(gone)

        images = job.get("vision")
        live_images: Any = None
        if images is not None:
            def _iter_images():
                for img in images:
                    if gone():
                        raise ClientGone()
                    yield img

            live_images = _iter_images()

        chunk_sz = int(getattr(self, "effective_prefill_chunk", None) or 512)
        gen_kw: dict[str, Any] = dict(
            max_tokens=job["max_tokens"],
            eos_id=self.tok.eos,
            image=live_images,
            temp=job["temp"],
            min_p=job.get("min_p", getattr(self.args, "min_p", 0.005)),
            top_p=job["top_p"],
            top_k=job["top_k"],
            seed=job.get("seed"),
            prompt_cache=self.prompt_cache if job["use_cache"] else None,
            checkpoint_prefix=job.get("checkpoint_prefix"),
            chunk_size=chunk_sz,
        )
        draft_steps = getattr(self.args, "draft_block_size", None)
        if draft_steps is not None:
            gen_kw["draft_steps"] = draft_steps

        parser = TekkenOutputParser(self.tok, tool_names=job["tool_names"])
        n_gen, finish, called = 0, None, False
        gen = None
        with cap_ctx:
            try:
                try:
                    gen = self.m.generate(ids, **gen_kw)
                except TypeError:
                    gen_kw.pop("draft_steps", None)
                    gen = self.m.generate(ids, **gen_kw)

                step_t0 = time.perf_counter()
                last_gone_check = step_t0
                for raw_tok in gen:
                    now = time.perf_counter()
                    step_dt = now - step_t0
                    if now - last_gone_check >= 0.25:
                        last_gone_check = now
                        if gone():
                            raise ClientGone()
                    tok_id = int(raw_tok)
                    n_gen += 1
                    for kind, payload in parser.feed(tok_id):
                        called |= kind == "tool"
                        emit(kind, payload)
                    if tok_id == self.tok.eos:
                        finish = "tool_calls" if called else "stop"
                        break
                    if n_gen >= job["max_tokens"]:
                        finish = "length"
                        break
                    if cap_ctrl is not None and cap_ctrl.capacity < 100 and step_dt >= 1e-3:
                        slept_s += cap_ctrl.pace(step_dt, sync_fn=mx.synchronize, cancel_check=gone)
                        if gone():
                            raise ClientGone()
                    step_t0 = time.perf_counter()
                for kind, payload in parser.flush():
                    called |= kind == "tool"
                    emit(kind, payload)
                if finish is None:
                    finish = "length"
            except InferenceCancelled:
                raise ClientGone()
            finally:
                active_elapsed = max(0.0, time.perf_counter() - t0 - slept_s)
                if gen is not None:
                    gen.close()
                st = getattr(self.m, "stats", None)
                reused = int(getattr(st, "cached_tokens", 0) or 0)
                prompt_s = float(getattr(st, "prefill_seconds", 0.0) or 0.0)
                decode_s = float(getattr(st, "decode_seconds", 0.0) or 0.0)
                if n_gen > 1 and decode_s > 0.0:
                    gen_tps = (n_gen - 1) / decode_s
                else:
                    gen_tps = n_gen / max(active_elapsed - prompt_s, 1e-9)
                if n_gen > 0:
                    self.last_generation_tps = gen_tps
                server_log(
                    f"prompt {len(ids)} tok (cached {reused}, prefill {prompt_s:.1f}s) | gen {n_gen} tok "
                    f"({gen_tps:.1f} tok/s) | effort {job['effort']} temp {job['temp']} | "
                    f"{finish or 'aborted'} | peak {mx.get_peak_memory() / 1e9:.2f} GB"
                )
                uncached_prefill = max(0, len(ids) - reused)
                cache_bytes = int(mx.get_cache_memory())
                active_bytes = int(mx.get_active_memory())
                ws_bytes = int(getattr(self, "_working_set_bytes", 0) or 0)
                high_pressure = (
                    ws_bytes > 0
                    and cache_bytes >= (128 << 20)
                    and (active_bytes + cache_bytes) >= int(ws_bytes * 0.85)
                )
                if uncached_prefill >= 8192 or high_pressure:
                    import gc

                    gc.collect()
                    mx.clear_cache()
                elif cache_bytes >= (512 << 20):
                    mx.clear_cache()

        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": n_gen,
            "total_tokens": len(ids) + n_gen,
            "prompt_tokens_details": {"cached_tokens": reused},
            "completion_tokens_details": {"reasoning_tokens": parser.thinking_tokens},
        }
        return usage, finish

    def _run_mlx_lm(
        self,
        job: dict,
        emit: Callable[[str, Any], None],
        gone: Callable[[], bool],
    ) -> tuple[dict, str]:
        import mlx.core as mx

        ids = job["ids"]
        if gone():
            raise ClientGone()
        stats: dict[str, Any] = {}
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        slept_s = 0.0
        cap_ctrl = None if job.get("bypass_capacity") else getattr(self, "capacity_controller", None)
        cap_ctx = cap_ctrl.scope(cancel_check=gone) if cap_ctrl is not None else cancel_scope(gone)

        def _pace(step_dt: float) -> float:
            nonlocal slept_s
            if cap_ctrl is not None and cap_ctrl.capacity < 100:
                dt = cap_ctrl.pace(step_dt, sync_fn=mx.synchronize, cancel_check=gone)
                slept_s += dt
                return dt
            return 0.0

        starts_in_think = (
            getattr(self, "model_type", None) == "lfm3" and job["effort"] not in ("off", "none")
        )
        parser = Qwen4OutputParser(
            self.hf,
            self.eos_ids,
            job["tool_names"],
            starts_in_think=starts_in_think,
            tool_schemas=job.get("tool_schemas"),
        )
        n_gen, finish = 0, None
        gen = None
        with cap_ctx:
            try:
                gen = stream_mlx_lm(
                    self.m,
                    ids,
                    max_tokens=job["max_tokens"],
                    eos_ids=self.eos_ids,
                    temp=job["temp"],
                    top_p=job["top_p"],
                    top_k=job["top_k"],
                    min_p=job.get("min_p", 0.0),
                    repetition_penalty=job.get("repetition_penalty", getattr(self, "default_repetition_penalty", 1.0)),
                    seed=job.get("seed"),
                    prefill_step_size=int(getattr(self, "effective_prefill_chunk", None) or 2048),
                    prompt_cache=self.prompt_cache if job["use_cache"] else None,
                    stats_out=stats,
                    cancel_check=gone,
                    pace_fn=_pace,
                )
                for tok_id in gen:
                    n_gen += 1
                    for ev in parser.feed(int(tok_id)):
                        emit(*ev)
                    if parser.done or n_gen >= job["max_tokens"]:
                        break
                for ev in parser.close():
                    emit(*ev)
                finish = parser.finish if parser.done else "length"
            except InferenceCancelled:
                raise ClientGone()
            finally:
                if gen is not None:
                    gen.close()
                active_elapsed = max(0.0, time.perf_counter() - t0 - slept_s)
                reused = int(stats.get("prompt_cached_tokens", stats.get("cached_tokens", 0)) or 0)
                prompt_s = float(stats.get("prompt_s", 0.0) or 0.0)
                decode_s = float(stats.get("decode_s", 0.0) or 0.0)
                if n_gen > 1 and decode_s > 0.0:
                    gen_tps = (n_gen - 1) / decode_s
                else:
                    gen_tps = n_gen / max(active_elapsed - prompt_s, 1e-9)
                if n_gen > 0:
                    self.last_generation_tps = gen_tps
                server_log(
                    f"prompt {len(ids)} tok (cached {reused}, prefill {prompt_s:.1f}s) | gen {n_gen} tok "
                    f"({gen_tps:.1f} tok/s) | effort {job['effort']} temp {job['temp']} | "
                    f"{finish or 'aborted'} | peak {mx.get_peak_memory() / 1e9:.2f} GB"
                )
                if int(mx.get_cache_memory()) >= (512 << 20):
                    mx.clear_cache()

        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": n_gen,
            "total_tokens": len(ids) + n_gen,
            "prompt_tokens_details": {"cached_tokens": reused},
        }
        return usage, finish

    def _run_glimmer(
        self,
        job: dict,
        emit: Callable[[str, Any], None],
        gone: Callable[[], bool],
    ) -> tuple[dict, str]:
        import mlx.core as mx

        from ..glimmer import stream_glimmer

        ids = job["ids"]
        if gone():
            raise ClientGone()
        stats: dict[str, Any] = {}
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        cap_ctrl = None if job.get("bypass_capacity") else getattr(self, "capacity_controller", None)
        cap_ctx = cap_ctrl.scope(cancel_check=gone) if cap_ctrl is not None else cancel_scope(gone)

        chunk_sz = getattr(self, "_glimmer_explicit_chunk", None)
        parser = GlimmerOutputParser(
            self.hf,
            self.eos_ids,
            job["tool_names"],
            tool_schemas=job.get("tool_schemas"),
        )
        n_gen, finish, last_check = 0, None, time.perf_counter()
        gen = None
        with cap_ctx:
            try:
                gen = stream_glimmer(
                    self.m,
                    ids,
                    max_tokens=job["max_tokens"],
                    temp=job["temp"],
                    top_p=job["top_p"],
                    top_k=job["top_k"],
                    min_p=job.get("min_p", 0.0),
                    seed=job.get("seed"),
                    eos_ids=self.eos_ids,
                    drafter=self.drafter,
                    prompt_cache=self.prompt_cache if job["use_cache"] else None,
                    prefill_chunk=chunk_sz,
                    draft_steps=getattr(self.args, "draft_block_size", None),
                    stats_out=stats,
                )
                for chunk in gen:
                    for tok_id in chunk:
                        n_gen += 1
                        for ev in parser.feed(int(tok_id)):
                            emit(*ev)
                        if parser.done or n_gen >= job["max_tokens"]:
                            break
                    if parser.done or n_gen >= job["max_tokens"]:
                        break
                    if time.perf_counter() - last_check > 0.25:
                        last_check = time.perf_counter()
                        if gone():
                            raise ClientGone()
                for ev in parser.close():
                    emit(*ev)
                finish = parser.finish if parser.done else "length"
            except InferenceCancelled:
                raise ClientGone()
            finally:
                elapsed = time.perf_counter() - t0
                if gen is not None:
                    gen.close()
                reused = int(stats.get("prompt_cached_tokens", stats.get("cached_tokens", 0)) or 0)
                prompt_s = float(stats.get("prompt_s", 0.0) or 0.0)
                rounds_s = float(stats.get("rounds_s", 0.0) or 0.0)
                decode_s = rounds_s if rounds_s > 0.0 else max(elapsed - prompt_s, 1e-9)
                gen_tps = n_gen / decode_s if decode_s > 0.0 else 0.0
                if n_gen > 0:
                    self.last_generation_tps = gen_tps
                server_log(
                    f"prompt {len(ids)} tok (cached {reused}, prefill {prompt_s:.1f}s) | gen {n_gen} tok "
                    f"({gen_tps:.1f} tok/s) | effort {job['effort']} temp {job['temp']} | "
                    f"{finish or 'aborted'} | peak {mx.get_peak_memory() / 1e9:.2f} GB"
                )
                uncached_prefill = max(0, len(ids) - reused)
                cache_bytes = int(mx.get_cache_memory())
                active_bytes = int(mx.get_active_memory())
                ws_bytes = int(getattr(self, "_working_set_bytes", 0) or 0)
                high_pressure = (
                    ws_bytes > 0
                    and cache_bytes >= (128 << 20)
                    and (active_bytes + cache_bytes) >= int(ws_bytes * 0.85)
                )
                if uncached_prefill >= 8192 or high_pressure:
                    import gc

                    gc.collect()
                    mx.clear_cache()
                elif cache_bytes >= (512 << 20):
                    mx.clear_cache()

        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": n_gen,
            "total_tokens": len(ids) + n_gen,
            "prompt_tokens_details": {"cached_tokens": reused},
        }
        return usage, finish

    def _run(self, job: dict, emit: Callable[[str, Any], None], gone: Callable[[], bool]) -> tuple[dict, str]:
        if getattr(self, "fmt", "inkling2-packed") in NANO_FORMATS:
            return self._run_mistral5(job, emit, gone)
        if getattr(self, "fmt", None) in GLIMMER_FORMATS:
            return self._run_glimmer(job, emit, gone)
        if getattr(self, "fmt", None) == MLX_LM_FORMAT:
            return self._run_mlx_lm(job, emit, gone)
        import mlx.core as mx

        ids = job["ids"]
        if gone():
            raise ClientGone()
        stats: dict[str, Any] = {}
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        cap_ctrl = None if job.get("bypass_capacity") else getattr(self, "capacity_controller", None)
        cap_ctx = cap_ctrl.scope(cancel_check=gone) if cap_ctrl is not None else cancel_scope(gone)
        with cap_ctx:
            if getattr(self, "fmt", "inkling2-packed") == "qwen4-packed-1":
                from ..qwen4 import stream_qwen4

                if not job["use_cache"] and self.prompt_cache is not None and hasattr(self.prompt_cache, "release_hot"):
                    self.prompt_cache.release_hot()
                visual = self.rt.vision.encode(job["vision"]) if job.get("vision") is not None else {}
                gen = stream_qwen4(
                    self.m,
                    ids,
                    max_tokens=job["max_tokens"],
                    temp=job["temp"],
                    top_p=job["top_p"],
                    top_k=job["top_k"],
                    seed=job.get("seed"),
                    eos_ids=self.eos_ids,
                    drafter=self.drafter,
                    stats_out=stats,
                    prefill_chunk=self.args.prefill_chunk,
                    draft_steps=getattr(self.args, "draft_block_size", None),
                    prompt_cache=self.prompt_cache if job["use_cache"] else None,
                    **visual,
                )
                del visual
                parser: Any = Qwen4OutputParser(
                    self.hf,
                    self.eos_ids,
                    job["tool_names"],
                    starts_in_think=(job["effort"] != "off"),
                    tool_schemas=job.get("tool_schemas"),
                )
            else:
                from ..legacy.inkling import stream_dspark, stream_serial

                common = dict(
                    max_tokens=job["max_tokens"],
                    eos_ids={self.ids["eos"]},
                    temp=job["temp"],
                    top_p=job["top_p"],
                    top_k=job["top_k"],
                    stats_out=stats,
                    prefill_chunk=self.args.prefill_chunk,
                    prompt_cache=self.prompt_cache if job["use_cache"] else None,
                )
                gen = stream_dspark(self.m, self.drafter, ids, **common) if self.drafter is not None else stream_serial(self.m, ids, **common)
                parser = OutputParser(self.hf, self.ids, job["tool_names"])

            n_gen, finish, last_check = 0, None, time.perf_counter()
            try:
                for chunk in gen:
                    for tok_id in chunk:
                        n_gen += 1
                        for ev in parser.feed(int(tok_id)):
                            emit(*ev)
                        if parser.done or n_gen >= job["max_tokens"]:
                            break
                    if parser.done or n_gen >= job["max_tokens"]:
                        break
                    if time.perf_counter() - last_check > 0.25:
                        last_check = time.perf_counter()
                        if gone():
                            raise ClientGone()
                for ev in parser.close():
                    emit(*ev)
                finish = parser.finish if parser.done else "length"
            except InferenceCancelled:
                raise ClientGone()
            finally:
                elapsed = time.perf_counter() - t0
                gen.close()
                if "prefill_chunk" in stats:
                    self.effective_prefill_chunk = int(stats["prefill_chunk"])
                reused = int(stats.get("prompt_cached_tokens", stats.get("cached_tokens", 0)) or 0)
                prompt_s = float(stats.get("prompt_s", 0.0) or 0.0)
                gen_tps = n_gen / max(elapsed - prompt_s, 1e-9)
                if n_gen > 0:
                    self.last_generation_tps = gen_tps
                server_log(
                    f"prompt {len(ids)} tok (cached {reused}, prefill {prompt_s:.1f}s) | gen {n_gen} tok "
                    f"({gen_tps:.1f} tok/s) | effort {job['effort']} temp {job['temp']} | "
                    f"{finish or 'aborted'} | peak {mx.get_peak_memory() / 1e9:.2f} GB"
                )
                uncached_prefill = max(0, len(ids) - reused)
                cache_bytes = int(mx.get_cache_memory())
                active_bytes = int(mx.get_active_memory())
                ws_bytes = int(getattr(self, "_working_set_bytes", 0) or 0)
                high_pressure = (
                    ws_bytes > 0
                    and cache_bytes >= (128 << 20)
                    and (active_bytes + cache_bytes) >= int(ws_bytes * 0.85)
                )
                if uncached_prefill >= 8192 or high_pressure:
                    import gc

                    gc.collect()
                    mx.clear_cache()
                elif cache_bytes >= (512 << 20):
                    mx.clear_cache()
        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": n_gen,
            "total_tokens": len(ids) + n_gen,
            "prompt_tokens_details": {"cached_tokens": reused},
        }
        return usage, finish

    def warmup(self) -> None:
        """Compile Metal kernels for prefill, greedy, and sampled paths before the first real request."""
        t0 = time.perf_counter()
        if getattr(self, "fmt", "inkling2-packed") in ("qwen4-packed-1", *NANO_FORMATS, *GLIMMER_FORMATS):
            ctx = int(getattr(self.args, "context", 0) or 0)
            prefill_text = ("Warmup. " * 64 + "Say OK.") if ctx >= 512 else "Say OK."
            passes = (
                {"messages": [{"role": "user", "content": prefill_text}], "max_tokens": 4, "temperature": 0.0},
                {
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 4,
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "top_k": 20,
                },
            )
        else:
            passes = (
                {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 4, "temperature": 0.0},
                {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 4, "temperature": 0.7},
            )
        for req in passes:
            job = self.prepare(req)
            job["use_cache"] = False
            job["bypass_capacity"] = True
            self.run(job, lambda *a: None, lambda: False)
        server_log(f"warmup {time.perf_counter() - t0:.1f}s")
