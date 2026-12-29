"""Command-line interface for LookAtMyQuant-6 (`lamq6`) on Apple Silicon MLX.

lamq6 generate shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB -p "What is 17 * 23?"
lamq6 chat shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB
lamq6 info shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB
lamq6 serve shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB --port 5267
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from contextlib import closing
from functools import partial
import json
import sys

from .cli_args import (
    PREFILL_CHUNK_HELP,
    add_benchmark_command,
    add_drafter_args,
    add_mistral5_args,
    add_qwen4_args,
    add_repack_glimmer_command,
    add_vision_args,
    mistral5_load_kwargs,
    qwen4_load_kwargs,
    validate_draft_args,
    validate_mistral5_args,
    validate_mlx_device,
    validate_qwen4_args,
)
from .qwen4.codec import PLETableResolutionError
from .runtime import Chunk, Runtime, inspect_model


def _add_runtime_args(parser: argparse.ArgumentParser, *, default_max_tokens: int) -> None:
    """Register shared Apple Silicon MLX generation and model-loading arguments."""
    parser.add_argument("model", help="local model directory or Hugging Face repo ID")
    parser.add_argument("--device", default="mlx", help="Apple Silicon MLX device (mlx)")
    parser.add_argument("--seed", type=int, help="random seed for Qwen4 sampling")
    add_drafter_args(parser)
    parser.add_argument(
        "--mode",
        choices=("linear", "chat-fork", "copy-wide", "autodyn16", "autospec", "dense"),
        default=None,
        help="MLX speculative verifier strategy (e.g. linear/chat-fork/copy-wide, or autodyn16/autospec/dense for Turbo4)",
    )
    parser.add_argument("--block-size", type=int, help="MLX draft block size (8 or 16)")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=default_max_tokens,
        help="maximum tokens to generate",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=None,
        help="sampling temperature (0.0 for greedy; default: model-specific)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="nucleus sampling probability when --temp > 0 (default: model-specific)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="sampling vocabulary limit (0 uses all tokens; default: model-specific)",
    )
    parser.add_argument("--prefill-chunk", type=int, help=PREFILL_CHUNK_HELP)
    parser.add_argument(
        "--global-kv",
        default=None,
        help=(
            "Qwen4 MLX defaults to q8_0 (supports bf16, q8_0, q4_0). "
            "Muse Glimmer 1.5 defaults to q4_0 on <= 28 GiB RAM and q8_0 above 28 GiB (supports bf16, q8_0, q4_0, sympq_e8). "
            "Inkling MLX defaults to fp16 and supports fp16, q8, fp8, q4, lm4, lm4_3, lm2_1, "
            "k2v1, or k2v1_disk (NVMe-offloaded Q8 + 4K RAM LRU)"
        ),
    )
    parser.add_argument(
        "--global-sparse-k",
        type=int,
        default=None,
        metavar="N",
        help="Muse Glimmer 1.5 global sparse token budget above 16K context (default: 8192; set 0 for exact dense)",
    )
    parser.add_argument(
        "--ane-prefill",
        choices=("auto", "on", "off"),
        default=None,
        help="Muse Glimmer 1.5 Apple Neural Engine FFN split prefill mode (auto, on, or off)",
    )
    parser.add_argument("--system", default=None, help="optional system message")
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="enable thinking mode in the chat template",
    )
    parser.add_argument(
        "--max-thinking-tokens",
        type=int,
        default=None,
        help="optional cap on Inkling <|content_thinking|> tokens before forcing <|content_text|>",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip local checksum verification for opgraph-packed-1 models",
    )
    parser.add_argument(
        "--full-vocab",
        action="store_true",
        help="score the full vocabulary for drafter proposals",
    )
    parser.add_argument(
        "--codec",
        choices=("full", "latin"),
        default="full",
        help="Inkling output-head vocabulary codec: full (200K) or latin (~118.5K ASCII/Latin/code/math)",
    )
    add_qwen4_args(parser)
    add_mistral5_args(parser)
    parser.add_argument(
        "--dense-drafter",
        action="store_true",
        help="keep drafter weights dense float16 instead of 8-bit rows",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="disable adaptive serial fallback when drafter acceptance drops",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="print throughput and acceptance statistics to stderr",
    )


def _load_from_args(args: argparse.Namespace) -> Runtime:
    """Load an Apple Silicon MLX `Runtime` configured from parsed CLI flags."""
    return Runtime.load(
        args.model,
        drafter=args.drafter,
        verify=not args.no_verify,
        drafter_int8=not args.dense_drafter,
        full_vocab=args.full_vocab,
        codec=getattr(args, "codec", "full"),
        global_kv=getattr(args, "global_kv", None),
        global_sparse_k=getattr(args, "global_sparse_k", None),
        ane_prefill=getattr(args, "ane_prefill", None),
        **qwen4_load_kwargs(args),
        **mistral5_load_kwargs(args),
    )


def _format_stats(last: Chunk) -> str:
    """Format prompt/decode throughput, speculative acceptance, and vision stats."""
    parts = [
        f"prompt={last.prompt_tokens} tok ({last.prompt_tps:.1f} tok/s)",
        f"gen={last.generation_tokens} tok ({last.generation_tps:.1f} tok/s)",
    ]
    if last.tokens_per_check is not None:
        parts.append(f"tok/check={last.tokens_per_check:.2f}")
    if last.stats and last.stats.get("serial_steps"):
        parts.append(f"serial={last.stats['serial_steps']}")
    if last.stats and last.stats.get("vision_stats"):
        vision = last.stats["vision_stats"]
        parts.append(
            f"vision={vision['resolved_mode']} {vision.get('variant', 'bf16')} "
            f"({vision.get('avg_bpw', 16.0):.2f} bits/weight), "
            f"{vision['encode_ms']:.1f} ms, {vision['visual_tokens']} image tokens"
        )
    if last.finish_reason:
        parts.append(f"stop={last.finish_reason}")
    return " | ".join(parts)


def _cmd_generate(args: argparse.Namespace) -> int:
    """Run one-shot generation from `-p/--prompt` or stdin."""
    prompt = args.prompt
    if prompt is None or prompt == "-":
        if sys.stdin.isatty() and prompt is None:
            print("error: pass -p/--prompt or pipe input on stdin", file=sys.stderr)
            return 2
        prompt = sys.stdin.read()

    rt = _load_from_args(args)
    try:
        with closing(
            rt.stream(
                prompt,
                max_tokens=args.max_tokens,
                chat=not args.raw,
                system=args.system,
                thinking=args.thinking,
                temp=args.temp,
                top_p=args.top_p,
                top_k=args.top_k,
                min_p=getattr(args, "min_p", None),
                seed=args.seed,
                mode=args.mode or "linear",
                block_size=8 if args.block_size is None else args.block_size,
                draft_steps=args.draft_block_size,
                adaptive=not args.no_adaptive,
                prefill_chunk=-1 if args.prefill_chunk is None else args.prefill_chunk,
                max_thinking_tokens=args.max_thinking_tokens,
                **({"images": args.image} if args.image else {}),
            )
        ) as chunks:
            return _write_generation(args, chunks)
    finally:
        if hasattr(rt.model, "close"):
            rt.model.close()


def _write_generation(args: argparse.Namespace, chunks: Iterator[Chunk]) -> int:
    """Stream text chunks to stdout or emit a single structured JSON summary."""
    parts = []
    last = None
    for chunk in chunks:
        if chunk.text:
            if args.json:
                parts.append(chunk.text)
            else:
                print(chunk.text, end="", flush=True)
        last = chunk
    if args.json:
        result = last if last is not None else Chunk(text="")
        print(
            json.dumps(
                {
                    "text": "".join(parts),
                    "prompt_tokens": result.prompt_tokens,
                    "generation_tokens": result.generation_tokens,
                    "prompt_tps": round(result.prompt_tps, 2),
                    "generation_tps": round(result.generation_tps, 2),
                    "finish_reason": result.finish_reason,
                    "tokens_per_check": round(result.tokens_per_check, 3) if result.tokens_per_check is not None else None,
                    **(
                        {"vision_stats": result.stats["vision_stats"]}
                        if result.stats and "vision_stats" in result.stats
                        else {}
                    ),
                },
                ensure_ascii=False,
            )
        )
    else:
        print(flush=True)
        if args.stats and last is not None:
            print(f"[{_format_stats(last)}]", file=sys.stderr)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    """Start an interactive multi-turn terminal chat session on MLX."""
    rt = _load_from_args(args)
    stream_chat = partial(
        rt.stream_chat,
        max_tokens=args.max_tokens,
        thinking=args.thinking,
        temp=args.temp,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=getattr(args, "min_p", None),
        seed=args.seed,
        mode=args.mode or "linear",
        block_size=8 if args.block_size is None else args.block_size,
        draft_steps=args.draft_block_size,
        adaptive=not args.no_adaptive,
        prefill_chunk=-1 if args.prefill_chunk is None else args.prefill_chunk,
        max_thinking_tokens=args.max_thinking_tokens,
    )
    try:
        return _chat_loop(args, stream_chat)
    finally:
        if hasattr(rt.model, "close"):
            rt.model.close()


def _chat_loop(args: argparse.Namespace, stream_chat: Callable) -> int:
    """Read user turns from stdin and stream assistant replies until `/exit` or EOF."""
    base_messages: list[dict[str, str]] = []
    if args.system:
        base_messages.append({"role": "system", "content": args.system})
    messages = list(base_messages)
    print("Interactive chat ready. Commands: /reset, /exit", file=sys.stderr)
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            messages = list(base_messages)
            print("Conversation cleared.", file=sys.stderr)
            continue
        messages.append({"role": "user", "content": user})
        parts: list[str] = []
        last = None
        try:
            with closing(stream_chat(messages)) as chunks:
                for chunk in chunks:
                    if chunk.text:
                        sys.stdout.write(chunk.text)
                        sys.stdout.flush()
                        parts.append(chunk.text)
                    last = chunk
        except KeyboardInterrupt:
            print(file=sys.stderr)
        sys.stdout.write("\n")
        sys.stdout.flush()
        if args.stats and last is not None:
            print(f"[{_format_stats(last)}]", file=sys.stderr)
        messages.append({"role": "assistant", "content": "".join(parts)})
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    """Inspect a packed model checkpoint without loading its weights."""
    info = inspect_model(args.model)
    if info["format"] == "qwen4-packed-1":
        info["format"] = info["manifest_format"]
    print(json.dumps(info, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    """Run a legacy Sentinel prompt/response audit."""
    from .legacy.sentinel import Sentinel

    response = args.response
    if response is None or response == "-":
        response = sys.stdin.read()
    sentinel = Sentinel.load(
        args.model,
        adapter=args.adapter,
        verify=not args.no_verify,
        profile=args.profile,
    )
    verdict = sentinel.audit(
        args.prompt,
        response,
        mode=args.audit_mode,
        threshold=args.threshold,
    )
    if args.json:
        print(json.dumps(verdict.to_dict(), indent=2))
    else:
        status = "FLAGGED" if verdict.flagged else "CLEAN"
        print(
            f"{status}  score={verdict.score:.3f} (threshold={verdict.threshold:.2f}, "
            f"mode={verdict.mode}, passes={verdict.passes_used}, {verdict.elapsed_ms:.1f} ms)"
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Launch the HTTP API server (`lamq6 serve`)."""
    from .server import serve

    return int(serve(args))


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `lamq6` argument parser and register all subcommands."""
    ap = argparse.ArgumentParser(
        prog="lamq6",
        description="Run LookAtMyQuant-6 quantized models on Apple Silicon MLX.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="generate text from a prompt or stdin")
    _add_runtime_args(p_gen, default_max_tokens=256)
    add_vision_args(p_gen)
    p_gen.add_argument(
        "--image",
        action="append",
        metavar="SOURCE",
        help="image path, URL, or base64 image data URI (repeat for multiple images)",
    )
    p_gen.add_argument(
        "-p",
        "--prompt",
        default=None,
        help="prompt text (omit or pass '-' to read stdin)",
    )
    p_gen.add_argument(
        "--raw",
        action="store_true",
        help="send the prompt verbatim without applying a chat template",
    )
    p_gen.add_argument("--json", action="store_true", help="emit JSON output instead of streaming text")
    p_gen.set_defaults(func=_cmd_generate)

    p_chat = sub.add_parser("chat", help="interactive multi-turn chat on Apple Silicon MLX")
    _add_runtime_args(p_chat, default_max_tokens=512)
    p_chat.set_defaults(func=_cmd_chat)

    p_info = sub.add_parser(
        "info",
        help="inspect a packed model's format and architecture without loading weights",
    )
    p_info.add_argument("model", help="local model directory or Hugging Face repo ID")
    p_info.set_defaults(func=_cmd_info)

    p_audit = sub.add_parser(
        "audit",
        help="audit a prompt/response pair with a packed LookAtMyQuant Sentinel model",
    )
    p_audit.add_argument("model", help="local Sentinel directory or Hugging Face repo ID")
    p_audit.add_argument("-p", "--prompt", required=True, help="user prompt that produced the response")
    p_audit.add_argument(
        "-r",
        "--response",
        default=None,
        help="assistant response to audit (omit or pass '-' to read stdin)",
    )
    p_audit.add_argument("--adapter", default=None, help="optional path to an Auditor LoRA directory or safetensors file")
    p_audit.add_argument("--profile", default=None, help="optional path to a cached sentinel_profile.npz")
    p_audit.add_argument(
        "--audit-mode",
        choices=("fast", "phle", "dual", "cascade"),
        default="dual",
        help="audit strategy: fast (1 pass), phle (4 passes), dual (5 passes), or cascade (1->5 early exit)",
    )
    p_audit.add_argument("--threshold", type=float, default=1.5, help="flagging threshold on the calibrated score")
    p_audit.add_argument("--no-verify", action="store_true", help="skip local checksum verification")
    p_audit.add_argument("--json", action="store_true", help="emit JSON verdict")
    p_audit.set_defaults(func=_cmd_audit)

    from .server import add_serve_args
    from .service import add_app_command, add_service_command, add_status_command

    p_serve = sub.add_parser("serve", help="OpenAI- and Anthropic-compatible HTTP server")
    add_serve_args(p_serve)
    p_serve.set_defaults(func=_cmd_serve)

    add_status_command(sub)
    add_service_command(sub)
    add_app_command(sub)
    add_benchmark_command(sub)
    add_repack_glimmer_command(sub)
    return ap


def _validate_generate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate `generate` and `chat` arguments before loading model weights."""
    try:
        validate_mlx_device(args.device)
        validate_draft_args(args)
        validate_qwen4_args(args)
        validate_mistral5_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.temp is not None and not 0 <= args.temp <= 2:
        parser.error("--temp must be in [0, 2]")
    if (args.top_p is not None and not 0 <= args.top_p <= 1) or (args.top_k is not None and args.top_k < 0):
        parser.error("--top-p must be in [0, 1] and --top-k must be nonnegative")
    if args.seed is not None and not -(1 << 63) <= args.seed < (1 << 64):
        parser.error("--seed must be a 64-bit integer")
    sparse_k = getattr(args, "global_sparse_k", None)
    if sparse_k is not None and not 0 <= sparse_k < (1 << 31):
        parser.error("--global-sparse-k must be in [0, 2^31 - 1]")


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and dispatch the requested `lamq6` subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("generate", "chat"):
        _validate_generate(args, parser)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, PLETableResolutionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
