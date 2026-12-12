"""Base Qwen4 vision tower with staged weight loading and bounded host/device tiling."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from itertools import pairwise
import math
from threading import Lock
from time import perf_counter
from traceback import clear_frames

import numpy as np

from ..vision_common import (
    VISION_MODES,
    compute_vision_interp_and_pos,
    read_vision_bundle,
    read_vision_linears,
)

_PACKED_FIELDS = ("codes", "scales", "in_sign_bits")


def _ranges(count: int, size: int):
    """Yield contiguous `[start, min(start + size, count))` slices across `count` items."""
    for start in range(0, count, size):
        yield slice(start, min(start + size, count))


class _Qwen4VisionTower:
    """Shared vision-tower orchestration; only resident mode keeps weights between encodes."""

    # Bound expanded MLP and interpolation temporaries for the released 1152-wide tower.
    _patch_rows = 512
    # Above this many patches, keep activations in host BF16 and upload bounded tiles.
    _device_patch_limit = 2048
    _attention_elements = 1 << 20

    def __init__(self, bundle_dir, mode, is_split):
        if mode not in VISION_MODES:
            raise ValueError(f"Unknown Qwen4 vision mode {mode!r}")
        self.mode = mode
        self.is_split = is_split
        self.manifest, cfg, self.preprocessor_config, self.weight_path = read_vision_bundle(bundle_dir)
        self.vision_config = cfg
        self.heads = cfg["num_heads"]
        self.head_dim = cfg["hidden_size"] // self.heads
        self.merge = cfg["spatial_merge_size"]
        self.grid_side = math.isqrt(cfg["num_position_embeddings"])
        self.theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 10000.0))
        if self.grid_side**2 != cfg["num_position_embeddings"] or cfg["hidden_size"] % (4 * self.heads):
            raise ValueError("Vision requires a square position table and equally sized heads divisible by four")
        self.block_activation = cfg.get("hidden_act", "gelu_pytorch_tanh")
        if self.block_activation not in ("gelu_pytorch_tanh", "gelu"):
            raise ValueError(f"Unsupported Qwen4 vision hidden_act {self.block_activation!r}")
        self.stages = ("patch", *(f"blocks.{i}" for i in range(cfg["depth"])), "merger")
        self.linears = read_vision_linears(self.weight_path.parent, self.manifest)
        self._linear_groups = self._group_keys(self.linears)
        self._packed_fields = {f"{key}.{field}" for key in self.linears for field in _PACKED_FIELDS}
        self._weight_bytes = self.manifest.get("weight_bytes") or self.weight_path.stat().st_size
        self._decode_constants = {}
        self._lock = Lock()
        self.weights = None
        self.vision_stats = {
            "resolved_mode": None if mode == "auto" else self._resolve_mode(),
            "variant": self.manifest.get("variant", "bf16"), "avg_bpw": self.manifest.get("avg_bpw", 16.0),
            "resident_bytes": 0, "peak_weight_bytes": 0, "peak_transient_bytes": 0,
            "peak_workspace_bytes": None, "output_bytes": 0, "host_staged": False,
            "encode_ms": 0.0, "visual_tokens": 0,
        }
        if mode == "resident":
            try:
                self.weights = self._load_resident()
            except Exception as exc:
                clear_frames(exc.__traceback__)
                self._clear_cache(mode)
                raise
            self.vision_stats["resident_bytes"] = self._all_bytes(self.weights)

    @staticmethod
    def _group_keys(keys):
        groups = {}
        for raw in keys:
            name = raw.removeprefix("model.visual.")
            if name.startswith("blocks."):
                block, number, name = name.split(".", 2)
                stage = f"{block}.{number}"
            elif name.startswith("merger."):
                stage, name = name.split(".", 1)
            elif name.startswith(("patch_embed.", "pos_embed.")):
                stage = "patch"
            else:
                continue
            group = groups.setdefault(stage, {})
            if name in group:
                raise ValueError(f"Duplicate vision weight {raw!r}")
            group[name] = raw
        return groups

    def _load_luts(self, mode):
        if not self.linears:
            return {}
        path = self.weight_path.parent / self.manifest["luts_file"]
        with self._open_weights(path, mode) as (keys, get_tensor):
            keys = set(keys)
            if keys != {desc["lut_key"] for desc in self.linears.values()}:
                raise ValueError("Packed vision lookup-table inventory differs from metadata")
            luts = {key: get_tensor(key) for key in keys}
            self._evaluate(luts)
            return luts

    def _load_resident(self):
        if not self.linears:
            with self._reader("resident") as read:
                return self._load_all(read)
        with self._open_weights(self.weight_path, "resident") as (keys, get_tensor):
            packed = {key: get_tensor(key) for key in tuple(keys)}
        luts = self._load_luts("resident")
        self._evaluate(packed)
        return {"packed": packed, "luts": luts}

    def _stage_reader(self, keys, get_tensor, luts):
        keys = set(keys)
        if not self._packed_fields <= keys or any(key + ".weight" in keys for key in self.linears):
            raise ValueError("Packed vision tensor inventory differs from metadata")
        kept = self._group_keys(sorted(keys - self._packed_fields))

        def read(stage):
            if stage not in kept and stage not in self._linear_groups:
                raise KeyError(stage)
            group = {name: get_tensor(raw) for name, raw in kept.get(stage, {}).items()}
            for name, raw in self._linear_groups.get(stage, {}).items():
                desc = self.linears[raw]
                parts = [get_tensor(f"{raw}.{field}") for field in _PACKED_FIELDS]
                weight = self._dequantize_linear(desc, *parts, luts[desc["lut_key"]])
                self._evaluate(weight)
                group[name + ".weight"] = weight
                del parts
            return group

        return read

    @contextmanager
    def _reader(self, mode):
        try:
            if mode == "resident" and self.weights is not None:
                if self.linears:
                    packed = self.weights["packed"]
                    yield self._stage_reader(packed.keys(), packed.__getitem__, self.weights["luts"])
                else:
                    yield self.weights.__getitem__
            else:
                luts = self._load_luts(mode)
                try:
                    with self._open_weights(self.weight_path, mode) as (keys, get_tensor):
                        yield self._stage_reader(keys, get_tensor, luts)
                finally:
                    luts.clear()
        finally:
            self._decode_constants.clear()

    def _load_all(self, read):
        weights = {stage: read(stage) for stage in self.stages}
        try:
            self._evaluate(weights)
        except BaseException:
            weights.clear()
            raise
        return weights

    @staticmethod
    def _all_bytes(weights):
        return sum(w.nbytes for group in weights.values() for w in group.values())

    def _tiles(self, count, size, compute, axis=0):
        """Evaluate independent row or head ranges before allocating the next range."""
        if count <= size:
            return compute(slice(None))
        parts = []
        for start in range(0, count, size):
            part = compute(slice(start, start + size))
            self._evaluate(part)
            parts.append(part)
        return self._concat(parts, axis)

    def _heads_per_tile(self, patches):
        # Bound FP32 rotary intermediates to roughly one million elements.
        return max(1, self._attention_elements // (patches * self.head_dim))

    def _staged_patch(self, pixels, w, indices, coefficients):
        x = np.empty((len(indices), self.vision_config["hidden_size"]), np.uint16)
        for rows in _ranges(len(x), self._patch_rows):
            x[rows] = self._to_bits(self._patch(pixels[rows], w, indices[rows], coefficients[rows]))
        return x

    def _staged_merger(self, x, w, mode):
        unit = self.merge**2
        out = np.empty((len(x) // unit, self.vision_config["out_hidden_size"]), np.uint16)
        for rows in _ranges(len(out), max(1, self._patch_rows // unit)):
            patches = self._from_bits(x[rows.start * unit:rows.stop * unit], mode)
            out[rows] = self._to_bits(self._merger(patches, w))
        return out

    def _online_attention(self, queries, key_bits, value_bits, key_rows, mode):
        """Combine exact softmax numerators and denominators across bounded key tiles."""
        queries = self._as_float(queries)
        running_max = denominator = numerator = None
        for rows in _ranges(key_bits.shape[1], key_rows):
            keys = self._as_float(self._from_bits(key_bits[:, rows], mode))
            values = self._as_float(self._from_bits(value_bits[:, rows], mode))
            scores = (queries @ keys.swapaxes(-1, -2)) * (self.head_dim**-0.5)
            tile_max = self._amax(scores, -1, True)
            new_max = tile_max if running_max is None else self._maximum(running_max, tile_max)
            probabilities = self._exp(scores - new_max)
            mass = probabilities.sum(-1, True)
            weighted = probabilities @ values
            if running_max is not None:
                correction = self._exp(running_max - new_max)
                mass = mass + correction * denominator
                weighted = weighted + correction * numerator
            running_max, denominator, numerator = new_max, mass, weighted
            self._evaluate((running_max, denominator, numerator))
        return self._as_bf16(numerator / denominator)

    def _native_attention(self, q, k, v):
        # A non-fused backend can materialize query-by-key scores. Limit those
        # even if a device lacks a flash kernel for this head shape or dtype.
        score_rows = max(1, self._attention_elements // (k.shape[0] * k.shape[1]))
        return self._tiles(q.shape[1], score_rows, lambda rows: self._sdpa(q[:, rows], k, v), axis=1)

    def _attend_host_heads(self, query_bits, key_bits, value_bits, mode):
        # Host buffers are (heads, frame patches, head dimension). Each query
        # sees every key in its frame, even when one full head exceeds the budget.
        heads, frame, dim = key_bits.shape
        # Up to 4 MiB each of BF16 keys and values fit alongside a block's
        # weights. Above that size, bound both FP32 key casts and score tiles.
        key_rows = frame if heads * frame * dim <= 2 * self._attention_elements else max(
            1, self._attention_elements // (heads * dim)
        )
        query_rows = self._patch_rows
        if key_rows == frame:
            keys = self._from_bits(key_bits, mode)
            values = self._from_bits(value_bits, mode)
        else:
            query_rows = min(query_rows, max(1, self._attention_elements // (heads * key_rows)))
        for rows in _ranges(frame, query_rows):
            q = self._from_bits(query_bits[:, rows], mode)
            if key_rows == frame:
                result = self._native_attention(q, keys, values)
            else:
                result = self._online_attention(q, key_bits, value_bits, key_rows, mode)
            # Queries are consumed exactly once, so their host storage can hold the output.
            query_bits[:, rows] = self._to_bits(result)

    def _staged_frame(self, x, w, positions, mode):
        n = len(x)
        qkv = np.empty((3, self.heads, n, self.head_dim), np.uint16)
        for rows in _ranges(n, self._patch_rows):
            tile = self._from_bits(x[rows], mode)
            projected = self._linear(self._norm(tile, w, "norm1"), w, "attn.qkv")
            q, k, v = projected.reshape(len(tile), 3, self.heads, self.head_dim).swapaxes(0, 1)
            cos, sin = self._rotary(positions[rows], mode)
            qkv[0, :, rows] = self._to_bits(self._rotate(q, cos, sin).swapaxes(0, 1))
            qkv[1, :, rows] = self._to_bits(self._rotate(k, cos, sin).swapaxes(0, 1))
            qkv[2, :, rows] = self._to_bits(v.swapaxes(0, 1))
        del tile, projected, q, k, v, cos, sin

        for heads in _ranges(self.heads, self._heads_per_tile(n)):
            self._attend_host_heads(qkv[0, heads], qkv[1, heads], qkv[2, heads], mode)

        for rows in _ranges(n, self._patch_rows):
            values = qkv[0, :, rows].swapaxes(0, 1).reshape(-1, self.heads * self.head_dim)
            residual = self._from_bits(x[rows], mode)
            residual = residual + self._linear(self._from_bits(values, mode), w, "attn.proj")
            x[rows] = self._to_bits(self._feed_forward(residual, w))

    def _run(self, mode, pixels, geometry, baseline):
        stream = mode == "stream" or (bool(self.linears) and mode in ("resident", "cpu"))
        decoded_resident = mode == "resident" and not self.linears
        indices, coefficients, positions, boundaries = geometry
        lengths = (boundaries[1:] - boundaries[:-1]).tolist()
        staged = len(indices) > self._device_patch_limit
        self.vision_stats["host_staged"] = staged
        if not staged:
            cos, sin = self._rotary(positions, mode)
        with (nullcontext(None) if decoded_resident else self._reader(mode)) as read:
            weights = self.weights if decoded_resident else None
            if not stream and weights is None:
                weights = self._load_all(read)
            if weights is not None:
                self.vision_stats["peak_weight_bytes"] = self._all_bytes(weights)
            try:
                x = pixels
                for stage in self.stages:
                    group = read(stage) if stream else weights[stage]
                    try:
                        if stream:
                            if mode == "resident":
                                # Kept tensors already live in the compact cache. Count
                                # only this stage's reconstructed matrices a second time.
                                nbytes = self.vision_stats["resident_bytes"] + sum(
                                    group[name + ".weight"].nbytes for name in self._linear_groups.get(stage, {})
                                )
                            else:
                                nbytes = sum(w.nbytes for w in group.values())
                            self.vision_stats["peak_weight_bytes"] = max(self.vision_stats["peak_weight_bytes"], nbytes)
                        if staged and stage == "patch":
                            x = self._staged_patch(x, group, indices, coefficients)
                        elif staged and stage == "merger":
                            x = self._staged_merger(x, group, mode)
                        elif staged:
                            for start, end in pairwise(boundaries):
                                self._staged_frame(x[start:end], group, positions[start:end], mode)
                        elif stage == "patch":
                            x = self._patch(x, group, indices, coefficients)
                        elif stage == "merger":
                            x = self._merger(x, group)
                        else:
                            x = self._block(x, group, cos, sin, lengths)
                        if stream and not staged:
                            self._evaluate(x)
                    finally:
                        if stream:
                            group.clear()
                    if stream and mode != "resident":
                        self._clear_cache(mode)
                if not staged:
                    self._evaluate(x)
            finally:
                if weights is not None and weights is not self.weights:
                    for group in weights.values():
                        group.clear()
                    weights.clear()
        if staged:
            # The output is on the host. Release transient weights before the
            # single contiguous upload, which itself may be larger than 100 MB.
            if mode != "resident":
                self._clear_cache(mode)
            self.vision_stats["peak_workspace_bytes"] = self._end_memory_measurement(baseline, mode)
            x = self._from_bits(x, mode)
            self._evaluate(x)
        return self._output(x)

    def encode(self, pixel_values, grid_thw):
        """Encode flattened patches in merger order, returning BF16 visual token embeddings.

        `peak_weight_bytes` counts resident weight payload plus additional decoded execution
        weights, including host weights in CPU mode. `peak_transient_bytes` measures the device
        allocator increase above its starting allocation, including activations and output.
        For host-staged calls, `peak_workspace_bytes` measures the peak before the final upload,
        and `output_bytes` is the contiguous BF16 result size for either path.
        """
        with self._lock, self._inference():
            start = perf_counter()
            mode = self._resolve_mode()
            self.vision_stats.update(resolved_mode=mode, visual_tokens=0, peak_weight_bytes=0, peak_transient_bytes=0,
                                     peak_workspace_bytes=None, output_bytes=0, host_staged=False)
            baseline = self._begin_memory_measurement()
            try:
                geometry = compute_vision_interp_and_pos(self._host_grid(grid_thw), self.grid_side, self.merge)
                total = int(geometry[-1][-1])
                cfg = self.vision_config
                width = cfg["in_channels"] * cfg["temporal_patch_size"] * cfg["patch_size"] ** 2
                if tuple(pixel_values.shape) != (total, width) or not total:
                    raise ValueError(f"Expected nonempty pixel_values with shape ({total}, {width})")
                while True:
                    try:
                        embeddings = self._run(mode, pixel_values, geometry, baseline)
                        break
                    except Exception as exc:
                        # A retained traceback can otherwise keep lazy MLX graphs
                        # or intermediate GPU tensors alive even after unloading.
                        clear_frames(exc.__traceback__)
                        if not (isinstance(exc, self._oom_error) and self.mode == "auto" and mode != "cpu"):
                            raise
                    # Release the failed call's traceback and tensors before retrying.
                    self._clear_cache(mode)
                    mode = "stream" if mode == "offload" else "cpu"
                    self.vision_stats["resolved_mode"] = mode
                self.vision_stats["visual_tokens"] = int(embeddings.shape[0])
                self.vision_stats["output_bytes"] = embeddings.nbytes
                return embeddings
            finally:
                if mode != "resident":
                    self._clear_cache(mode)
                self.vision_stats["peak_transient_bytes"] = self._end_memory_measurement(baseline, mode)
                self.vision_stats["encode_ms"] = (perf_counter() - start) * 1000
