"""Pure-MLX adapter for compact `mlx-lm` checkpoints, including native LFM3 support.

Keeps `mlx` and `mlx_lm` imports strictly lazy so `import runtime_mlx` works
without MLX installed. Supports `model_type == "lfm3"` natively (reusing
`mlx_lm` layers/caches until upstream PR #2016 lands in a release) and delegates
all other `mlx_lm`-supported model types (e.g. `gemma4`, `lfm2_moe`, `ministral3`)
directly to `mlx_lm.utils.load_model`.
"""

from __future__ import annotations

import importlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

MLX_LM_FORMAT = "mlx-lm"

# Architectures we support directly or through installed `mlx_lm.models`.
_NATIVE_MODEL_TYPES: frozenset[str] = frozenset({"lfm3"})


def read_hf_config(path: Path) -> dict[str, Any] | None:
    """Read `config.json` from a local model directory if present and valid."""
    cfg_path = path / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def detect_mlx_lm_model_type(path: Path) -> str | None:
    """Return `model_type` if `path` looks like a standard MLX safetensors checkpoint."""
    cfg = read_hf_config(path)
    if cfg is None:
        return None
    model_type = cfg.get("model_type")
    if not isinstance(model_type, str) or not model_type.strip():
        return None
    has_weights = (path / "model.safetensors").is_file() or (path / "model.safetensors.index.json").is_file()
    if not has_weights:
        has_weights = any(path.glob("*.safetensors"))
    if not has_weights:
        return None
    return model_type.strip().lower()


def is_mlx_lm_checkpoint(path: Path) -> bool:
    """Return True if `path` is a supported MLX safetensors checkpoint without LAMQ manifests."""
    if (path / "artifact.json").exists() or (path / "manifest.json").exists() or (path / "lamq.json").exists():
        return False
    mtype = detect_mlx_lm_model_type(path)
    if not mtype:
        return False
    if mtype in _NATIVE_MODEL_TYPES:
        return True
    # Only claim standard MLX checkpoints that declare MLX quantization metadata
    # or match an installed `mlx_lm` model architecture.
    cfg = read_hf_config(path) or {}
    if isinstance(cfg.get("quantization"), dict) or isinstance(cfg.get("quantization_config"), dict):
        return True
    return False


def read_default_repetition_penalty(path: Path, model_type: str | None = None) -> float:
    """Resolve model-recommended repetition penalty from checkpoint metadata."""
    for fname in ("generation_config.json", "config.json"):
        fpath = path / fname
        if not fpath.is_file():
            continue
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(data, dict):
            continue
        val = data.get("repetition_penalty")
        if val is None and isinstance(data.get("generation_config"), dict):
            val = data["generation_config"].get("repetition_penalty")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return float(val)
    if (model_type or "").lower() == "lfm3":
        return 1.1
    return 1.0


def _build_lfm3_classes() -> tuple[type[Any], type[Any]]:
    """Build native pure-MLX `Lfm3ForCausalLM` and `Lfm3ModelArgs` lazily."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.activations import swiglu
    from mlx_lm.models.base import (
        BaseModelArgs,
        create_attention_mask,
        create_ssm_mask,
        scaled_dot_product_attention,
    )
    from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
    from mlx_lm.models.lfm2 import ShortConv
    from mlx_lm.models.rope_utils import initialize_rope

    @dataclass
    class Lfm3ModelArgs(BaseModelArgs):
        model_type: str
        vocab_size: int
        hidden_size: int
        intermediate_size: int
        num_hidden_layers: int
        num_attention_heads: int
        num_key_value_heads: int
        max_position_embeddings: int
        norm_eps: float
        conv_bias: bool
        conv_L_cache: int
        layer_types: list[str]
        rope_parameters: dict[str, dict[str, Any]]
        head_dim: int | None = None
        sliding_window: int | None = None
        use_sandwich_norm: bool = True
        tie_word_embeddings: bool = True

        def __post_init__(self) -> None:
            if self.head_dim is None:
                self.head_dim = self.hidden_size // self.num_attention_heads
            self.rope_parameters = {
                layer_type: (
                    {**params, "rope_type": "proportional"}
                    if params.get("partial_rotary_factor", 1.0) < 1.0
                    and params.get("rope_type", "default") == "default"
                    else params
                )
                for layer_type, params in self.rope_parameters.items()
            }

    class Lfm3Attention(nn.Module):
        def __init__(self, args: Lfm3ModelArgs, layer_type: str) -> None:
            super().__init__()
            dim = args.hidden_size
            self.n_heads = args.num_attention_heads
            self.n_kv_heads = args.num_key_value_heads
            self.head_dim = int(args.head_dim or (dim // self.n_heads))
            self.scale = self.head_dim**-0.5

            self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
            self.gate_proj = nn.Linear(dim, self.n_heads, bias=False)

            self.q_norm = nn.RMSNorm(self.head_dim, eps=args.norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=args.norm_eps)

            rope = args.rope_parameters[layer_type]
            self.rope = initialize_rope(
                dims=self.head_dim,
                base=rope["rope_theta"],
                traditional=False,
                scaling_config=rope,
                max_position_embeddings=args.max_position_embeddings,
            )

        def __call__(
            self,
            x: mx.array,
            mask: mx.array | None = None,
            cache: Any | None = None,
        ) -> mx.array:
            B, L, _ = x.shape
            queries = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
            keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
            values = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)

            queries = self.q_norm(queries).transpose(0, 2, 1, 3)
            keys = self.k_norm(keys).transpose(0, 2, 1, 3)
            values = values.transpose(0, 2, 1, 3)

            offset = cache.offset if cache is not None else 0
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)

            output = scaled_dot_product_attention(
                queries, keys, values, cache=cache, mask=mask, scale=self.scale
            )
            gate = mx.sigmoid(self.gate_proj(x))
            output = output.transpose(0, 2, 1, 3) * gate[..., None]
            return self.o_proj(output.reshape(B, L, self.n_heads * self.head_dim))

    class Lfm3MLP(nn.Module):
        def __init__(self, args: Lfm3ModelArgs) -> None:
            super().__init__()
            self.w1 = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
            self.w2 = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
            self.w3 = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.w2(swiglu(self.w1(x), self.w3(x)))

    class Lfm3DecoderLayer(nn.Module):
        def __init__(self, args: Lfm3ModelArgs, layer_idx: int) -> None:
            super().__init__()
            self.layer_type = args.layer_types[layer_idx]
            self.is_attention_layer = self.layer_type != "conv"
            self.use_sandwich_norm = args.use_sandwich_norm

            if self.is_attention_layer:
                self.self_attn = Lfm3Attention(args, self.layer_type)
            else:
                self.conv = ShortConv(args, layer_idx)
            self.feed_forward = Lfm3MLP(args)

            self.operator_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)
            self.ffn_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)
            if self.use_sandwich_norm:
                self.post_operator_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)
                self.post_ffn_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)

        def __call__(
            self,
            x: mx.array,
            mask: mx.array | None = None,
            cache: Any | None = None,
        ) -> mx.array:
            if self.is_attention_layer:
                r = self.self_attn(self.operator_norm(x), mask=mask, cache=cache)
            else:
                r = self.conv(self.operator_norm(x), mask=mask, cache=cache)
            if self.use_sandwich_norm:
                r = self.post_operator_norm(r)
            h = x + r

            r = self.feed_forward(self.ffn_norm(h))
            if self.use_sandwich_norm:
                r = self.post_ffn_norm(r)
            return h + r

    class Lfm3Model(nn.Module):
        def __init__(self, args: Lfm3ModelArgs) -> None:
            super().__init__()
            self.args = args
            self.vocab_size = args.vocab_size
            self.num_hidden_layers = args.num_hidden_layers
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
            self.layers = [Lfm3DecoderLayer(args, layer_idx=i) for i in range(args.num_hidden_layers)]
            self.embedding_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)

            layer_types = args.layer_types
            self.fa_idx = layer_types.index("full_attention") if "full_attention" in layer_types else None
            self.swa_idx = layer_types.index("sliding_attention") if "sliding_attention" in layer_types else None
            self.conv_idx = layer_types.index("conv") if "conv" in layer_types else None

        def __call__(
            self,
            inputs: mx.array,
            cache: list[Any] | None = None,
            input_embeddings: mx.array | None = None,
        ) -> mx.array:
            h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
            if cache is None:
                cache = [None] * len(self.layers)

            masks: dict[str, Any] = {}
            if self.fa_idx is not None:
                masks["full_attention"] = create_attention_mask(h, cache[self.fa_idx])
            if self.swa_idx is not None:
                masks["sliding_attention"] = create_attention_mask(
                    h, cache[self.swa_idx], window_size=self.args.sliding_window
                )
            if self.conv_idx is not None:
                masks["conv"] = create_ssm_mask(h, cache[self.conv_idx])

            for layer, layer_cache in zip(self.layers, cache, strict=True):
                h = layer(h, masks[layer.layer_type], cache=layer_cache)

            return self.embedding_norm(h)

    class Lfm3ForCausalLM(nn.Module):
        model_args = Lfm3ModelArgs

        def __init__(self, args: Lfm3ModelArgs) -> None:
            super().__init__()
            self.args = args
            self.config = args
            self.model_type = args.model_type
            self.model = Lfm3Model(args)
            if not args.tie_word_embeddings:
                self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

        def __call__(
            self,
            inputs: mx.array,
            cache: list[Any] | None = None,
            input_embeddings: mx.array | None = None,
        ) -> mx.array:
            out = self.model(inputs, cache, input_embeddings)
            if self.args.tie_word_embeddings:
                return self.model.embed_tokens.as_linear(out)
            return self.lm_head(out)

        def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
            sanitized: dict[str, mx.array] = {}
            for name, param in weights.items():
                name = name.removeprefix("language_model.")
                name = name.replace(".self_attn.g_proj.", ".self_attn.gate_proj.")
                if self.args.tie_word_embeddings and name.startswith("lm_head."):
                    continue
                if name.endswith("conv.weight") and param.ndim == 3 and param.shape[-1] > param.shape[1]:
                    param = param.transpose(0, 2, 1)
                sanitized[name] = param
            return sanitized

        @property
        def layers(self) -> list[Lfm3DecoderLayer]:
            return self.model.layers

        def make_cache(self) -> list[Any]:
            caches: list[Any] = []
            for layer in self.layers:
                if layer.layer_type == "conv":
                    caches.append(ArraysCache(size=1))
                elif layer.layer_type == "sliding_attention":
                    caches.append(RotatingKVCache(max_size=int(self.args.sliding_window or 256)))
                else:
                    caches.append(KVCache())
            return caches

    return Lfm3ForCausalLM, Lfm3ModelArgs


def _cache_offset(prompt_cache: list[Any]) -> int | None:
    """Return the token offset of the first KVCache-style layer in `prompt_cache`."""
    for layer_cache in prompt_cache:
        off = getattr(layer_cache, "offset", None)
        if isinstance(off, int):
            return off
    return None


class MlxLmPrefixCache:
    """Single-slot exact-prefix prompt cache safe for hybrid conv + SWA + full-attention caches."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens: list[int] | None = None
        self._cache: list[Any] | None = None

    @property
    def memory_entries(self) -> int:
        with self._lock:
            return 1 if self._cache is not None else 0

    def take_exact_prefix(self, ids: list[int]) -> tuple[list[Any] | None, int]:
        """Claim cached state when stored tokens are a strict prefix of `ids` (never trims conv/SWA)."""
        with self._lock:
            if self._tokens is None or self._cache is None:
                return None, 0
            n = len(self._tokens)
            if 0 < n < len(ids) and ids[:n] == self._tokens:
                cache = self._cache
                self._tokens = None
                self._cache = None
                return cache, n
            # Prefix diverged; drop stale state immediately to free GPU KV memory.
            self._tokens = None
            self._cache = None
            return None, 0

    def store(self, tokens: list[int], cache: list[Any]) -> None:
        """Persist `cache` only when its KV offset exactly matches `len(tokens)`."""
        offset = _cache_offset(cache)
        if offset is not None and offset != len(tokens):
            return
        with self._lock:
            self._tokens = list(tokens)
            self._cache = cache

    def release_hot(self) -> None:
        with self._lock:
            self._tokens = None
            self._cache = None

    def close(self) -> None:
        self.release_hot()


def load_mlx_lm_model(path: Path) -> tuple[Any, Any, dict[str, Any]]:
    """Load an `mlx-lm` or native LFM3 checkpoint and its tokenizer on Apple Silicon MLX."""
    from mlx_lm.tokenizer_utils import load as load_tokenizer
    from mlx_lm.utils import _get_classes, load_model

    cfg = read_hf_config(path)
    if cfg is None:
        raise FileNotFoundError(f"config.json not found in {path}")
    model_type = str(cfg.get("model_type") or "").strip().lower()

    if model_type == "lfm3":
        lfm3_cls, lfm3_args = _build_lfm3_classes()

        def _resolver(config: dict[str, Any]) -> tuple[type[Any], type[Any]]:
            if str(config.get("model_type") or "").strip().lower() == "lfm3":
                return lfm3_cls, lfm3_args
            return _get_classes(config)

        model, loaded_cfg = load_model(path, strict=True, get_model_classes=_resolver)
    else:
        model, loaded_cfg = load_model(path, strict=True)

    # Ensure `model.config` exposes standard metadata (`vocab_size`, `max_position_embeddings`, `model_type`).
    if not hasattr(model, "config"):
        model.config = getattr(model, "args", loaded_cfg)
    tokenizer = load_tokenizer(path)
    return model, tokenizer, loaded_cfg


def stream_mlx_lm(
    model: Any,
    ids: list[int],
    *,
    max_tokens: int,
    eos_ids: set[int],
    temp: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
    prefill_step_size: int = 2048,
    prompt_cache: MlxLmPrefixCache | None = None,
    stats_out: dict[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    pace_fn: Callable[[float], float] | None = None,
) -> Iterator[int]:
    """Stream generated token IDs from an `mlx-lm` model with prefix caching and cancellation."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    from .capacity import InferenceCancelled

    generate_mod = importlib.import_module("mlx_lm.generate")

    if seed is not None:
        mx.random.seed(int(seed))

    cache: list[Any] | None = None
    reused = 0
    if prompt_cache is not None:
        cache, reused = prompt_cache.take_exact_prefix(ids)
    if cache is None:
        cache = make_prompt_cache(model)
        reused = 0

    suffix_ids = ids[reused:]
    prompt_arr = mx.array(suffix_ids, dtype=mx.int32)
    sampler = make_sampler(
        temp=float(temp),
        top_p=float(top_p) if top_p < 1.0 else 0.0,
        min_p=float(min_p),
        top_k=int(top_k),
    )
    logits_processors = (
        make_logits_processors(repetition_penalty=float(repetition_penalty))
        if repetition_penalty and repetition_penalty != 1.0
        else None
    )

    prefill_t0 = time.perf_counter()
    prefill_done_at: float | None = None
    gen_tokens: list[int] = []
    clean_end = False

    def _on_prefill_progress(done: int, total: int) -> None:
        nonlocal prefill_done_at
        if cancel_check is not None and cancel_check():
            raise InferenceCancelled()
        if done >= total and prefill_done_at is None:
            prefill_done_at = time.perf_counter()

    step_gen = generate_mod.generate_step(
        prompt_arr,
        model,
        max_tokens=max(1, int(max_tokens)),
        sampler=sampler,
        logits_processors=logits_processors,
        prompt_cache=cache,
        prefill_step_size=max(64, int(prefill_step_size or 2048)),
        prompt_progress_callback=_on_prefill_progress,
    )

    step_t0 = time.perf_counter()
    try:
        for raw_tok, _logprobs in step_gen:
            step_dt = time.perf_counter() - step_t0
            if cancel_check is not None and cancel_check():
                raise InferenceCancelled()
            tok_id = int(raw_tok)
            gen_tokens.append(tok_id)
            is_last = tok_id in eos_ids or len(gen_tokens) >= max_tokens
            if is_last:
                clean_end = True
            yield tok_id
            if is_last:
                break
            if pace_fn is not None:
                pace_fn(step_dt)
            step_t0 = time.perf_counter()
        else:
            clean_end = True
    finally:
        step_gen.close()
        now = time.perf_counter()
        prompt_s = max(0.0, (prefill_done_at or now) - prefill_t0)
        decode_s = max(0.0, now - (prefill_done_at or now))
        if stats_out is not None:
            stats_out["prompt_cached_tokens"] = reused
            stats_out["prompt_s"] = prompt_s
            stats_out["decode_s"] = decode_s
            stats_out["prefill_chunk"] = max(64, int(prefill_step_size or 2048))
        if clean_end and prompt_cache is not None and cache is not None:
            try:
                mx.eval([c.state for c in cache])
                prompt_cache.store(ids + gen_tokens, cache)
            except Exception:
                prompt_cache.release_hot()
