"""Check tiled Metal recurrence and exact rejection boundaries."""
import mlx.core as mx
import pytest

from runtime_mlx.common.metal_ops import (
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
    for kernel, rows in [(gdn_step_dyn_ab_kernel, 1), (gdn_step_tiled_ab_kernel, 4)]:
        outputs.append(kernel(
            inputs=inputs, template=HEADS, grid=(32, DV // rows, HV), threadgroup=(32, 8, 1),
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
