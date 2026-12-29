"""Shared MLX CLI argument builders and Qwen4 MLX benchmark subcommand."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from .qwen4.codec import QWEN4_FULL_TABLE_REPO

QWEN4_PREFILL_HELP = "prompt tokens per chunk. Qwen4 selects 256, 512 or 1024 from the hardware and available memory."
PREFILL_CHUNK_HELP = QWEN4_PREFILL_HELP + " Inkling uses -1 for automatic selection and 0 for one pass."

CUDA_UPSTREAM_MSG = (
    "LookAtMyQuant-6 (lamq6) targets Apple Silicon MLX only; "
    "for NVIDIA CUDA support use upstream https://github.com/ShinMegamiBoson/lookatmyquant"
)


def validate_mlx_device(device: str) -> None:
    """Validate that `--device` selects Apple Silicon MLX."""
    if device == "mlx":
        return
    if device == "cuda" or (device.startswith("cuda:") and device[5:].isdecimal()):
        raise ValueError(CUDA_UPSTREAM_MSG)
    raise ValueError(f"--device must be mlx (got {device!r}); {CUDA_UPSTREAM_MSG}")


def add_drafter_args(parser: argparse.ArgumentParser) -> None:
    """Register speculative-decoding drafter and MTP CLI options."""
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--drafter",
        metavar="PATH_OR_REPO",
        help="speculative drafter path, repository, or preset (auto, mtp, dflash2, none)",
    )
    source.add_argument(
        "--mtp",
        dest="drafter",
        action="store_const",
        const="mtp",
        help="use the native MTP companion, including on Qwen4 split models",
    )
    source.add_argument(
        "--dflash2",
        dest="drafter",
        action="store_const",
        const="dflash2",
        help="use the DFlash2 parallel block-diffusion drafter on Qwen4 or Muse Glimmer 1.5",
    )
    source.add_argument(
        "--no-mtp",
        dest="drafter",
        action="store_const",
        const=False,
        help="run the target alone, even when its manifest declares a companion",
    )
    parser.add_argument(
        "--draft-block-size",
        "--draft-steps",
        type=int,
        dest="draft_block_size",
        metavar="N",
        help="fixed draft length without prompt lookup (native MTP normally uses 3, Eagle-3 uses 2)",
    )


def validate_draft_args(args: argparse.Namespace) -> None:
    """Reject incompatible or non-positive speculative draft-step arguments."""
    steps = getattr(args, "draft_block_size", None)
    if steps is not None and (args.drafter in (False, "none") or steps < 1):
        raise ValueError("--draft-block-size / --draft-steps requires enabled drafting and a positive size")


def add_qwen4_args(parser: argparse.ArgumentParser) -> None:
    """Register Qwen4 split-router, GPU expert cache, and PLE n-gram table CLI options."""
    parser.add_argument("--router-mode", help="split Qwen4 router mode (see available modes in lamq6 info)")
    parser.add_argument(
        "--gpu-expert-cache-mb",
        type=int,
        default=None,
        metavar="MB",
        help=(
            "dynamic GPU LRU expert cache budget in MiB for split Qwen4 checkpoints "
            "(default: LAMQ_QWEN4_GPU_EXPERT_CACHE_MB or 0)"
        ),
    )
    parser.add_argument(
        "--ple-ram-mb",
        type=float,
        default=0.0,
        help="RAM budget in MB for hot compressed n-gram buckets (default 0, stream from disk)",
    )
    table = parser.add_mutually_exclusive_group()
    table.add_argument("--ple-table", metavar="PATH_OR_HF_REPO", help="use this Qwen4 n-gram fact table")
    table.add_argument(
        "--full-table",
        dest="ple_table",
        action="store_const",
        const=QWEN4_FULL_TABLE_REPO,
        help="use the published full 16-bit Qwen4 n-gram fact table",
    )
    parser.add_argument(
        "--swift",
        action="store_true",
        help="apply the Swift-Qwen4-35B-A3B BF16 attention overlay (whole checkpoints only)",
    )


def validate_qwen4_args(args: argparse.Namespace) -> None:
    """Reject invalid Qwen4 CLI options."""
    cache_mb = getattr(args, "gpu_expert_cache_mb", None)
    if cache_mb is not None and cache_mb < 0:
        raise ValueError("--gpu-expert-cache-mb must be nonnegative")


def add_vision_args(parser: argparse.ArgumentParser) -> None:
    """Register Qwen4 multimodal vision bundle and loading-mode options."""
    from .vision_common import VISION_MODES, VISION_VARIANTS

    parser.add_argument(
        "--vision",
        metavar="VARIANT_OR_SOURCE",
        help=(
            f"Qwen4 vision bundle. Use auto, {', '.join(VISION_VARIANTS)}, a local path, "
            "or a Hugging Face repo ID with an optional :variant suffix"
        ),
    )
    parser.add_argument(
        "--vision-mode",
        choices=VISION_MODES,
        default="auto",
        help="where to keep Qwen4 vision weights",
    )


def add_mistral5_args(parser: argparse.ArgumentParser) -> None:
    """Register Mistral 5 Nano residency preset, cache budget, MTP variant, and min-p options."""
    from .mistral5.bundle import add_args

    add_args(parser)


def validate_mistral5_args(args: argparse.Namespace) -> None:
    """Reject invalid Mistral 5 Nano CLI options."""
    import math

    cache_gb = getattr(args, "cache_gb", None)
    if cache_gb is not None and (not math.isfinite(cache_gb) or cache_gb < 0):
        raise ValueError("--cache-gb must be finite and nonnegative")
    min_p = getattr(args, "min_p", 0.005)
    if min_p is not None and not 0.0 <= min_p <= 1.0:
        raise ValueError("--min-p must be in [0, 1]")


def mistral5_load_kwargs(args: argparse.Namespace) -> dict:
    """Extract Mistral 5 Nano loader keyword arguments from parsed CLI args."""
    options: dict = {}
    preset = getattr(args, "preset", None)
    if preset is not None:
        options["preset"] = preset
    cache_gb = getattr(args, "cache_gb", None)
    if cache_gb is not None:
        options["cache_gb"] = float(cache_gb)
    mtp_variant = getattr(args, "mtp_variant", None)
    if mtp_variant is not None:
        options["mtp_variant"] = mtp_variant
    min_p = getattr(args, "min_p", None)
    if min_p is not None:
        options["min_p"] = float(min_p)
    return options


def qwen4_load_kwargs(args: argparse.Namespace) -> dict:
    """Extract non-default Qwen4 loader keyword arguments from parsed CLI args."""
    options: dict = {}
    if getattr(args, "router_mode", None) is not None:
        options["router_mode"] = args.router_mode
    if getattr(args, "gpu_expert_cache_mb", None) is not None:
        options["gpu_expert_cache_mb"] = int(args.gpu_expert_cache_mb)
    if getattr(args, "ple_ram_mb", 0.0):
        options["ple_ram_mb"] = args.ple_ram_mb
    if getattr(args, "ple_table", None) is not None:
        options["ple_table"] = args.ple_table
    if getattr(args, "vision", None) is not None:
        options["vision"] = args.vision
    if getattr(args, "vision_mode", "auto") != "auto":
        options["vision_mode"] = args.vision_mode
    if getattr(args, "swift", False):
        options["swift"] = True
    return options


def _benchmark_prompt_ids(args: argparse.Namespace, tokenizer) -> list[int]:
    """Encode `--prompt` via the model chat template or return raw `--tokens`."""
    if args.tokens is not None:
        return args.tokens
    tpl = getattr(tokenizer, "chat_template", "") or ""
    messages = [{"role": "user", "content": args.prompt}]
    if "reasoning_effort" in tpl:
        effort = args.reasoning_effort
        if effort == "none" and "'off'" in tpl and "'none'" not in tpl:
            effort = "off"
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=effort,
        )
    else:
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=(args.reasoning_effort != "none"),
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return tokenizer.encode(text, add_special_tokens=False)


def _mlx_benchmark_result(args: argparse.Namespace) -> dict:
    """Load a packed Qwen4 MLX model, stream `max_tokens`, and collect timing metrics."""
    from .runtime import Runtime, _eos_ids, detect_format, resolve_path

    if args.codec != "full":
        raise ValueError("--codec latin is unavailable for Qwen4 MLX")
    if args.max_tokens < 1 or not 0 <= args.temperature <= 2:
        raise ValueError("--max-tokens must be positive and --temperature must be in [0, 2]")
    if args.tokens is not None and args.reasoning_effort != "none":
        raise ValueError("--reasoning-effort applies to --prompt, not pre-encoded --tokens")
    if args.prefill_chunk is not None and args.prefill_chunk < -1:
        raise ValueError("--prefill-chunk must be -1, 0, or a positive token count")

    started = time.perf_counter()
    if getattr(args, "swift", False):
        from .runtime import _reject_split_swift_spec

        _reject_split_swift_spec(args.model)
    path = resolve_path(args.model)
    fmt = detect_format(path)
    from .model_config import model_defaults_for_format

    eff_sampling = model_defaults_for_format(fmt).sampling.resolve(
        temp=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=getattr(args, "min_p", None),
    )
    if fmt in ("mistral5-nano-lamq-v1", "mistral5-nano-lamq-mixed-v1"):
        from .mistral5.tokenizer import normalize_effort

        rt = Runtime.load(
            path,
            drafter=args.drafter,
            **mistral5_load_kwargs(args),
        )
        with closing(rt.model) as model:
            load_seconds = time.perf_counter() - started
            if args.tokens is not None:
                inputs = list(args.tokens)
            else:
                effort = normalize_effort(args.reasoning_effort)
                inputs = rt.tokenizer.chat([{"role": "user", "content": args.prompt}], effort)
            if not inputs or len(inputs) + args.max_tokens - 1 > model.config.max_position_embeddings:
                raise ValueError("prompt is empty or prompt and generation exceed the model context")
            if any(t < 0 or t >= model.config.vocab_size for t in inputs):
                raise ValueError("Token ID outside the model vocabulary")
            chunk_sz = args.prefill_chunk if (args.prefill_chunk is not None and args.prefill_chunk > 0) else 512
            gen_kw: dict = dict(
                max_tokens=args.max_tokens,
                eos_id=rt.tokenizer.eos,
                temp=eff_sampling.temp,
                min_p=eff_sampling.min_p,
                top_p=eff_sampling.top_p or 1.0,
                top_k=eff_sampling.top_k,
                seed=args.seed,
                chunk_size=chunk_sz,
            )
            if args.draft_block_size is not None:
                gen_kw["draft_steps"] = args.draft_block_size
            output: list[int] = []
            first = last = None
            start = time.perf_counter()
            try:
                gen_n = model.generate(inputs, **gen_kw)
            except TypeError:
                gen_kw.pop("draft_steps", None)
                gen_n = model.generate(inputs, **gen_kw)
            with closing(gen_n) as toks:
                for tok_id in toks:
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    output.append(int(tok_id))
            ttft = first - start if first is not None else None
            st = model.stats
            return {
                "engine": "mlx",
                "preset": getattr(args, "preset", "auto"),
                "prompt_tokens": inputs,
                "generated_tokens": output,
                "text": rt.tokenizer.decode(output),
                "load_seconds": load_seconds,
                "prefill_seconds": st.prefill_seconds,
                "time_to_first_token_seconds": ttft,
                "decode_tokens_per_second": (len(output) - 1) / (last - first) if len(output) > 1 and last > first else None,
                "accepted": st.accepted,
                "proposed": st.proposed,
                "blocks": st.blocks,
            }
    if fmt in ("glimmer-lamq-1", "muse_glimmer"):
        from .glimmer import stream_glimmer

        rt = Runtime.load(
            path,
            drafter=args.drafter,
            global_kv=args.global_kv,
            global_sparse_k=getattr(args, "global_sparse_k", None),
            ane_prefill=getattr(args, "ane_prefill", None),
        )
        with closing(rt.model) as model:
            load_seconds = time.perf_counter() - started
            inputs = _benchmark_prompt_ids(args, rt.tokenizer)
            if not inputs or len(inputs) + args.max_tokens - 1 > model.config.max_position_embeddings:
                raise ValueError("prompt is empty or prompt and generation exceed the model context")
            if any(t < 0 or t >= model.config.vocab_size for t in inputs):
                raise ValueError("Token ID outside the model vocabulary")
            eos = _eos_ids(rt.tokenizer)
            for name in ("config.json", "generation_config.json"):
                if (path / name).is_file():
                    cfg = json.loads((path / name).read_text())
                    stops = cfg.get("text_config", cfg).get("eos_token_id")
                    eos.update([stops] if isinstance(stops, int) else stops or [])

            chunk_sz = args.prefill_chunk if (args.prefill_chunk is not None and args.prefill_chunk > 0) else None
            stats: dict = {}
            output: list[int] = []
            first = last = None
            start = time.perf_counter()
            with closing(
                stream_glimmer(
                    model,
                    inputs,
                    max_tokens=args.max_tokens,
                    temp=eff_sampling.temp,
                    top_p=eff_sampling.top_p,
                    top_k=eff_sampling.top_k,
                    min_p=eff_sampling.min_p,
                    seed=args.seed,
                    eos_ids=eos,
                    drafter=rt.drafter,
                    prefill_chunk=chunk_sz,
                    draft_steps=args.draft_block_size,
                    stats_out=stats,
                )
            ) as chunks:
                for chunk in chunks:
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    output.extend(chunk)
            ttft = first - start if first is not None else None
            return {
                **stats,
                "engine": "mlx",
                "format": fmt,
                "prompt_tokens": inputs,
                "generated_tokens": output,
                "text": rt.tokenizer.decode(output, skip_special_tokens=True) if rt.tokenizer is not None else "",
                "load_seconds": load_seconds,
                "prefill_seconds": stats.get("prompt_s", ttft),
                "time_to_first_token_seconds": ttft,
                "decode_tokens_per_second": (len(output) - 1) / (last - first) if len(output) > 1 and last > first else None,
            }
    if fmt != "qwen4-packed-1":
        raise ValueError("MLX benchmarking requires a packed Qwen4, Mistral 5 Nano, or Muse Glimmer 1.5 model")
    from .qwen4 import stream_qwen4

    rt = Runtime.load(path, drafter=args.drafter, global_kv=args.global_kv, **qwen4_load_kwargs(args))
    with closing(rt.model) as model:
        load_seconds = time.perf_counter() - started
        inputs = _benchmark_prompt_ids(args, rt.tokenizer)
        if not inputs or len(inputs) + args.max_tokens - 1 > model.config.max_position_embeddings:
            raise ValueError("prompt is empty or prompt and generation exceed the model context")
        if any(t < 0 or t >= model.config.vocab_size for t in inputs):
            raise ValueError("Token ID outside the model vocabulary")
        eos = _eos_ids(rt.tokenizer)
        for name in ("config.json", "generation_config.json"):
            if (path / name).is_file():
                cfg = json.loads((path / name).read_text())
                stops = cfg.get("text_config", cfg).get("eos_token_id")
                eos.update([stops] if isinstance(stops, int) else stops or [])

        stats: dict = {}
        output: list[int] = []
        first = last = None
        start = time.perf_counter()
        with closing(
            stream_qwen4(
                model,
                inputs,
                max_tokens=args.max_tokens,
                temp=eff_sampling.temp,
                eos_ids=eos,
                top_p=eff_sampling.top_p,
                top_k=eff_sampling.top_k,
                seed=args.seed,
                drafter=rt.drafter,
                draft_steps=args.draft_block_size,
                prefill_chunk=args.prefill_chunk,
                stats_out=stats,
            )
        ) as chunks:
            for chunk in chunks:
                last = time.perf_counter()
                if first is None:
                    first = last
                output.extend(chunk)
        ttft = first - start if first is not None else None
        return {
            **stats,
            "engine": "mlx",
            "prompt_tokens": inputs,
            "generated_tokens": output,
            "text": rt.tokenizer.decode(output, skip_special_tokens=True),
            "load_seconds": load_seconds,
            "prefill_seconds": stats.get("prompt_s", ttft),
            "time_to_first_token_seconds": ttft,
            "decode_tokens_per_second": (len(output) - 1) / (last - first) if len(output) > 1 and last > first else None,
        }


def benchmark_result(args: argparse.Namespace) -> dict:
    """Validate benchmark options and run the Apple Silicon MLX benchmark."""
    validate_mlx_device(args.device)
    validate_draft_args(args)
    validate_qwen4_args(args)
    validate_mistral5_args(args)
    if (args.top_p is not None and not 0 <= args.top_p <= 1) or (args.top_k is not None and args.top_k < 0):
        raise ValueError("--top-p must be in [0, 1] and --top-k must be nonnegative")
    if args.seed is not None and not -(1 << 63) <= args.seed < (1 << 64):
        raise ValueError("--seed must be a 64-bit integer")
    sparse_k = getattr(args, "global_sparse_k", None)
    if sparse_k is not None and not 0 <= sparse_k < (1 << 31):
        raise ValueError("--global-sparse-k must be in [0, 2^31 - 1]")
    return _mlx_benchmark_result(args)


def benchmark(args: argparse.Namespace) -> int:
    """Execute `lamq6 benchmark`, print JSON results, and optionally save to `--json`."""
    result = benchmark_result(args)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json:
        args.json.write_text(text + "\n")
    print(text)
    return 0


def add_benchmark_command(sub: argparse._SubParsersAction) -> None:
    """Attach the `benchmark` subcommand to the `lamq6` CLI parser."""
    bench = sub.add_parser("benchmark", help="report token IDs and generation timing on Qwen4 MLX")
    bench.add_argument("model", help="local model directory or Hugging Face repo ID")
    prompt = bench.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt", help="chat prompt to format and encode")
    prompt.add_argument("--tokens", type=int, nargs="+", help="pre-encoded input token IDs")
    bench.add_argument("--device", default="mlx", help="Apple Silicon MLX device (mlx)")
    bench.add_argument("--max-tokens", type=int, default=32, help="maximum tokens to generate")
    bench.add_argument("--reasoning-effort", default="none", help="chat template reasoning effort for --prompt")
    bench.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (0.0 for greedy)")
    bench.add_argument("--top-p", type=float, default=None, help="nucleus sampling probability (default: model-specific)")
    bench.add_argument("--top-k", type=int, default=None, help="sampling vocabulary limit (0 uses all tokens; default: model-specific)")
    bench.add_argument("--seed", type=int, help="random seed for Qwen4 sampling")
    add_drafter_args(bench)
    bench.add_argument("--codec", choices=("full", "latin"), default="full")
    bench.add_argument(
        "--global-kv",
        default=None,
        help="Qwen4 or Muse Glimmer 1.5 KV cache dtype (bf16, q8_0, q4_0, or sympq_e8 on Glimmer)",
    )
    bench.add_argument(
        "--global-sparse-k",
        type=int,
        default=None,
        metavar="N",
        help="Muse Glimmer 1.5 global sparse token budget above 16K context (default: 8192; set 0 for exact dense)",
    )
    bench.add_argument(
        "--ane-prefill",
        choices=("auto", "on", "off"),
        default=None,
        help="Muse Glimmer 1.5 Apple Neural Engine FFN split prefill mode (auto, on, or off)",
    )
    bench.add_argument("--prefill-chunk", type=int, default=None, help=QWEN4_PREFILL_HELP)
    add_qwen4_args(bench)
    add_mistral5_args(bench)
    bench.add_argument("--json", type=Path, help="optional path to write benchmark JSON")
    bench.set_defaults(func=benchmark)


def _cmd_repack_glimmer(args: argparse.Namespace) -> int:
    """Repack a Muse Glimmer 1.5 checkpoint into a `glimmer-lamq-1` bundle."""
    if args.shortlist_size < 0:
        raise ValueError("--shortlist-size must be nonnegative")
    from .glimmer.repack import repack_glimmer
    from .runtime import resolve_path

    src_path = resolve_path(args.source)
    dst_path = Path(args.output).expanduser()
    drafter_src = resolve_path(args.drafter_src) if args.drafter_src else None
    bf16_embed_src = resolve_path(args.bf16_embed_src) if args.bf16_embed_src else None
    bf16_head_src = resolve_path(args.bf16_head_src) if args.bf16_head_src else None
    shortlist_frequencies = (
        Path(args.shortlist_frequencies).expanduser() if args.shortlist_frequencies else None
    )

    out_path = repack_glimmer(
        src_path,
        dst_path,
        recipe=args.recipe,
        fuse_qkvg=not args.no_fuse_qkvg,
        fuse_gate_up=not args.no_fuse_gate_up,
        mlp_bits=args.mlp_bits,
        attn_bits=args.attn_bits,
        group_size=args.group_size,
        use_zp16=not args.no_zp16,
        use_bf12_attn=bool(args.bf12_attn),
        lm_head_mode=args.lm_head_mode,
        hot_embed=not args.no_hot_embed,
        language_only=not args.keep_vision,
        drafter_src=drafter_src,
        shortlist_size=int(args.shortlist_size),
        overwrite=bool(args.overwrite),
        bf16_embed_src=bf16_embed_src,
        bf16_head_src=bf16_head_src,
        shortlist_frequencies=shortlist_frequencies,
        stq_scale_dtype=args.stq_scale_dtype,
        preserve_f16=not args.no_preserve_f16,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "source": str(src_path),
                    "output": str(out_path),
                    "recipe": args.recipe,
                    "language_only": not args.keep_vision,
                    "drafter_src": str(drafter_src) if drafter_src is not None else None,
                    "bf16_embed_src": str(bf16_embed_src) if bf16_embed_src is not None else None,
                    "bf16_head_src": str(bf16_head_src) if bf16_head_src is not None else None,
                    "shortlist_frequencies": str(shortlist_frequencies) if shortlist_frequencies is not None else None,
                },
                indent=2,
            )
        )
    else:
        print(str(out_path))
    return 0


def add_repack_glimmer_command(sub: argparse._SubParsersAction) -> None:
    """Attach the `repack-glimmer` subcommand to the `lamq6` CLI parser."""
    rp = sub.add_parser(
        "repack-glimmer",
        help="repack a Muse Glimmer 1.5 checkpoint into a glimmer-lamq-1 bundle",
    )
    rp.add_argument("source", help="local Muse Glimmer 1.5 directory or Hugging Face repo ID")
    rp.add_argument("output", help="explicit destination directory for the glimmer-lamq-1 bundle")
    rp.add_argument(
        "--recipe",
        choices=("auto", "affine", "stq", "bf12-attn"),
        default="auto",
        help="repack recipe (default: auto)",
    )
    rp.add_argument("--mlp-bits", type=int, choices=(3, 4, 5, 6, 8), default=None, help="override MLP affine bit width")
    rp.add_argument("--attn-bits", type=int, choices=(4, 5, 6, 8, 16), default=None, help="override attention bit width")
    rp.add_argument("--group-size", type=int, choices=(32, 64, 128), default=64, help="quantisation group size (default: 64)")
    rp.add_argument("--no-fuse-qkvg", action="store_true", help="keep Q, K, V, and Gate projections separate")
    rp.add_argument("--no-fuse-gate-up", action="store_true", help="keep MLP gate and up projections separate")
    rp.add_argument("--no-zp16", action="store_true", help="disable ZP16 palette compression on Q4 layers")
    rp.add_argument("--bf12-attn", action="store_true", help="pack BF16 attention projections with lossless BF12-Exact")
    rp.add_argument(
        "--lm-head-mode",
        choices=("auto", "cert4p1", "cert5p1", "affine", "q4", "q5", "q6", "q8", "bf16", "keep"),
        default="auto",
        help="output head packing mode (default: auto)",
    )
    rp.add_argument("--no-hot-embed", action="store_true", help="keep input embeddings in safetensors instead of mmap hot_embed.bf16")
    rp.add_argument("--keep-vision", action="store_true", help="retain vision tower weights instead of text-only stripping")
    rp.add_argument("--bf16-embed-src", metavar="PATH_OR_REPO", default=None, help="optional Meta BF16 shard or dir for embed_tokens")
    rp.add_argument("--bf16-head-src", metavar="PATH_OR_REPO", default=None, help="optional Meta BF16 shard or dir for lm_head")
    rp.add_argument("--drafter-src", metavar="PATH_OR_REPO", default=None, help="optional DFlash-2 drafter directory or HF repo to repack")
    rp.add_argument("--shortlist-size", type=int, default=65536, help="draft vocabulary shortlist size (0 disables shortlist)")
    rp.add_argument("--shortlist-frequencies", metavar="PATH", default=None, help="optional .npy/.safetensors/.json token frequency vector")
    rp.add_argument(
        "--stq-scale-dtype",
        choices=("float16", "float32", "keep"),
        default="float16",
        help="storage dtype for STQ suh/svh scales (default: float16)",
    )
    rp.add_argument("--no-preserve-f16", action="store_true", help="allow casting F16 scales/norms to BF16 during repack")
    rp.add_argument("--overwrite", action="store_true", help="overwrite an existing destination directory")
    rp.add_argument("--json", action="store_true", help="emit JSON summary")
    rp.set_defaults(func=_cmd_repack_glimmer)
