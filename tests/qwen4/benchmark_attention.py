"""Compare one resident Qwen4 layer with a local baseline using identical synthetic Q8 caches."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from functools import partial
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import mlx.core as mx
import numpy as np

from runtime_mlx.common.dense_stage import build_fast_luts
from runtime_mlx.qwen4 import model
from runtime_mlx.qwen4.codec import Qwen4Config, is_rtr_fmt

LAYER = 3
LENGTHS = (1024, 16384, 32768, 131072, 262144)


def _baseline(root: Path):
    # Keep the two implementations in separate packages within one Metal process.
    spec = spec_from_file_location("_baseline_mlx", root / "runtime_mlx" / "__init__.py")
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return import_module(f"{spec.name}.qwen4.model")


def _cache(runtime, cfg):
    cache = runtime.Qwen4CacheMLX(cfg, max_seq=max(LENGTHS), kv_mode="q8_0")
    for i, names in enumerate((cache._kv_names[:3], cache._kv_names[3:])):
        mx.random.seed(1017 + i)
        x = mx.random.normal((1, cfg.num_key_value_heads, cache.cap, cfg.head_dim), dtype=mx.bfloat16)
        parts = mx.quantize(x, group_size=32, bits=8)
        mx.eval(*parts)
        for name, part in zip(names, parts, strict=True):
            getattr(cache, name)[LAYER] = part
        del x
    mx.random.seed(199)
    groups = cache.cap // cfg.indexer_compress_ratio
    cache.qsa_k_raw[LAYER] = mx.random.normal((1, cache.raw_ring, cfg.indexer_head_dim), dtype=mx.bfloat16)
    cache.qsa_k_cmp[LAYER] = mx.random.normal((1, groups, cfg.indexer_head_dim), dtype=mx.bfloat16)
    cache.materialize()
    return cache


def _compare(before, after):
    for fn in (before, after):
        mx.eval(fn())
    if not mx.array_equal(before(), after()).item():
        raise RuntimeError("Layer outputs differ before timing")
    samples = [[], []]
    for trial in range(20):
        for i in ((0, 1) if trial % 2 == 0 else (1, 0)):
            fn = (before, after)[i]
            mx.synchronize()
            start = time.perf_counter_ns()
            for _ in range(4):
                mx.eval(fn())
            samples[i].append((time.perf_counter_ns() - start) / 4000)
    if not mx.array_equal(before(), after()).item():
        raise RuntimeError("Layer outputs differ after timing")
    return {"baseline_us": statistics.median(samples[0]), "current_us": statistics.median(samples[1]),
            "faster_pairs": sum(b < a for a, b in zip(*samples, strict=True))}


def _measure(plans, cfg, rope, end, rows):
    start = end - rows
    cos, sin = rope.angles(start, rows, 0, None)
    mx.random.seed(5478 + rows)
    hidden = mx.random.normal((1, rows, cfg.hidden_size * cfg.hc_count), dtype=mx.bfloat16)
    x = mx.random.normal((1, rows, cfg.hidden_size), dtype=mx.bfloat16)
    tokens = np.zeros((1, rows), dtype=np.int64)
    mx.eval(hidden, x, cos, sin)

    def attention(layer, cache):
        return layer._run_full_attn_common(
            x, cos, sin, rope.cos_table, rope.sin_table, cache=cache, start_pos=start, record_hist=rows > 1,
        )

    def forward(layer, cache):
        return layer.forward_pass1(
            hidden, tokens, cos, sin, rope.cos_table, rope.sin_table, cache,
            start_pos=start, record_hist=rows > 1, is_gpu=True,
        )

    result = {"end": end, "rows": rows}
    for name, call in (("attention", attention), ("layer", forward)):
        result[name] = _compare(*(partial(call, *plan) for plan in plans))
    print(json.dumps({**result, "peak_bytes": mx.get_peak_memory()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local resident Qwen4 checkpoint")
    parser.add_argument("baseline", type=Path, help="Trusted source directory for the baseline revision")
    args = parser.parse_args()
    root = args.checkpoint
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("format") != "qwen4-packed-1" or not (args.baseline / "runtime_mlx").is_dir():
        parser.error("Supply a resident Qwen4 checkpoint and a local baseline source directory")

    mx.set_cache_limit(96 << 20)
    mx.reset_peak_memory()
    cfg = Qwen4Config.from_dict(json.loads((root / "config.json").read_text()))
    rope = model._Qwen4RotaryMLX(cfg, cfg.rope_theta)
    tables = mx.load(str(root / "luts.safetensors"))
    fast = build_fast_luts({k: v.astype(mx.float16) for k, v in tables.items() if is_rtr_fmt(k)})
    steering = mx.load(str(root / "steering.safetensors"))
    plans = []
    for runtime in (_baseline(args.baseline), model):
        weights = mx.load(str(root / f"layer_{LAYER:02}_packed.safetensors"))
        meta = json.loads((root / f"layer_{LAYER:02}_meta.json").read_text())
        layer = runtime.Qwen4DecoderLayerMLX(LAYER, weights, meta, steering, tables, fast, cfg)
        plans.append((layer, _cache(runtime, cfg)))
    for end in LENGTHS:
        for rows in (1, 4, 8):
            _measure(plans, cfg, rope, end, rows)


if __name__ == "__main__":
    main()
