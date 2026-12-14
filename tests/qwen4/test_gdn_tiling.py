"""Check tiled Metal recurrence and exact rejection boundaries."""
import mlx.core as mx
import pytest

from runtime_mlx.common.metal_ops import (
    gdn_pre_dyn_kernel,
    gdn_pre_dyn_tiled_kernel,
    gdn_step_dyn_ab_kernel,
    gdn_step_multi_ab_kernel,
    gdn_step_tiled_ab_kernel,
)
from runtime_mlx.qwen4.cache import Qwen4CacheMLX
from runtime_mlx.qwen4.codec import Qwen4Config

HK, HV, DK, DV = 1, 2, 128, 128
CD = 2 * HK * DK + HV * DV
HEADS = [("HK", HK), ("HV", HV), ("DK", DK), ("DV", DV)]


def _inputs(length):
    return [
        mx.random.normal((length, CD)) * 0.04,
        mx.random.normal((length, 2 * HV), dtype=mx.bfloat16),
        -mx.exp(mx.random.normal((HV,))),
        mx.random.normal((HV,)),
        mx.random.normal((HV, DV, DK)),
    ]


@pytest.mark.parametrize("length", [32, 33, 65, 256])
def test_tiled_gdn_matches_single_row_recurrence(length):
    inputs = _inputs(length) + [mx.array([length], mx.uint32)]
    outputs = []
    for kernel, rows, tg_y in [(gdn_step_dyn_ab_kernel, 1, 8), (gdn_step_tiled_ab_kernel, 8, 4)]:
        outputs.append(kernel(
            inputs=inputs, template=HEADS, grid=(32, DV // rows, HV), threadgroup=(32, tg_y, 1),
            output_shapes=[(length, HV * DV), (HV, DV, DK)],
            output_dtypes=[mx.float32, mx.float32],
        ))
    for reference, actual in zip(*outputs, strict=True):
        assert mx.array_equal(reference, actual).item()


@pytest.mark.parametrize("keep", [1, 2, 3, 4, 7, 8])
def test_gdn_rollback_replays_only_retained_tokens(keep):
    x, ab, decay, bias, state = _inputs(9)
    previous = mx.random.normal((3, CD), dtype=mx.bfloat16)
    raw = mx.random.normal((9, CD), dtype=mx.bfloat16)
    cache = Qwen4CacheMLX(Qwen4Config())
    cache.gdn_conv_hist[0] = (previous, raw)
    cache.gdn_rec_rollback[0] = (state, x, ab, decay, bias, HK, HV, DK, DV)
    cache.rollback_verify(keep, start_pos=11)
    _, expected = gdn_step_multi_ab_kernel(
        inputs=[x[:keep], ab[:keep], decay, bias, state], template=[("T_STEPS", keep), *HEADS],
        grid=(32, DV, HV), threadgroup=(32, 1, 1),
        output_shapes=[(keep, HV * DV), (HV, DV, DK)], output_dtypes=[mx.float32, mx.float32],
    )
    conv = mx.concatenate([previous, raw[:keep]])[-3:]
    assert cache.seen_tokens == 11 + keep
    assert not cache.gdn_conv_hist and not cache.gdn_rec_rollback
    assert mx.array_equal(cache.gdn_conv[0], conv[None]).item()
    assert mx.array_equal(cache.gdn_rec[0], expected[None]).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("length", [1, 2, 3, 4, 31, 32, 33, 64, 65, 130, 256])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_tiled_gdn_pre_conv_matches_sequential_bit_exact(length, dtype):
    mx.random.seed(17 + length)
    qkv = (mx.random.normal((length, CD)) * 0.25).astype(dtype)
    cs = (mx.random.normal((3, CD)) * 0.2).astype(dtype)
    conv_w = (mx.random.normal((4, CD)) * 0.2).astype(mx.float32)
    t_m = mx.array([length], mx.uint32)
    ref_x, ref_cs = gdn_pre_dyn_kernel(
        inputs=[qkv, cs, conv_w, t_m],
        template=[("CD", CD), ("HK", HK), ("DK", DK), ("ACT", dtype)],
        grid=(CD, 1, 1), threadgroup=(DK, 1, 1),
        output_shapes=[(length, CD), (3, CD)], output_dtypes=[mx.float32, dtype],
    )
    tile_t = 32
    tiled_x, tiled_cs = gdn_pre_dyn_tiled_kernel(
        inputs=[qkv, cs, conv_w, t_m],
        template=[("CD", CD), ("HK", HK), ("DK", DK), ("TILE_T", tile_t), ("ACT", dtype)],
        grid=(CD, (length + tile_t - 1) // tile_t, 1), threadgroup=(DK, 1, 1),
        output_shapes=[(length, CD), (3, CD)], output_dtypes=[mx.float32, dtype],
    )
    mx.eval(ref_x, ref_cs, tiled_x, tiled_cs)
    assert mx.array_equal(ref_x, tiled_x).item()
    assert mx.array_equal(ref_cs, tiled_cs).item()
