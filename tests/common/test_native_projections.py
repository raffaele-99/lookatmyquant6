"""Check Metal projection layouts with integral inputs and exact FP32 sums."""

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx.common import native_metal


pytestmark = pytest.mark.skipif(
    not native_metal.native_metal_enabled() or mx.default_device() != mx.gpu,
    reason="Requires a Metal GPU",
)


def _inputs(rows, cols, bits, tokens=4):
    rng = np.random.default_rng(rows)
    x = mx.array(rng.integers(-4, 5, (tokens, cols)), mx.bfloat16)
    weights = mx.array(rng.integers(2**32, size=(rows, cols * bits // 32), dtype=np.uint32))
    scales = mx.ones((rows, cols // 64), mx.bfloat16)
    biases = mx.full(scales.shape, -(1 << (bits - 1)), mx.bfloat16)
    w = mx.dequantize(weights, scales, biases, group_size=64, bits=bits)
    expected = (x.astype(mx.float32) @ w.astype(mx.float32).T).astype(mx.bfloat16)
    return [x, weights, scales, biases], expected


@pytest.mark.parametrize("rows,cols", [(16, 1024), (13, 1024), (16, 576), (13, 576)])
def test_q5_paired_tiles(rows, cols):
    source = (native_metal.NATIVE_METAL_DIR / "lamq_common_kernels.metal").read_text()
    header = source[source.index("inline void unpack_q5_16h("):source.index("#define DEF_Q5_KERNEL")]
    full = rows % 8 == 0 and cols % 512 == 0
    kernel = mx.fast.metal_kernel(
        name="test_q5_paired_tiles", header=header,
        input_names=["x", "weights", "scales", "biases"], output_names=["out", "checked"],
        source="""
            const uint tg = threadgroup_position_in_grid.x;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            impl_q5_g64<4, FULL>(x, weights, scales, biases, out, M, K, tg, sg, lane);
            impl_q5_g64<4, false>(x, weights, scales, biases, checked, M, K, tg, sg, lane);
        """,
    )
    inputs, expected = _inputs(rows, cols, 5)
    out, checked = kernel(
        inputs=inputs, template=[("M", rows), ("K", cols), ("FULL", full)],
        grid=(((rows + 7) // 8) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(4, rows)] * 2, output_dtypes=[mx.bfloat16] * 2,
    )
    assert mx.array_equal(out, checked).item()
    assert mx.array_equal(out, expected).item()


@pytest.mark.parametrize("bits", [5, 6])
@pytest.mark.parametrize("tokens,cols", [(7, 64), (13, 192)])
def test_nax_quant_partial_tiles(bits, tokens, cols):
    from runtime_mlx.common.dense_stage import _has_mpp

    if not _has_mpp():
        pytest.skip("Requires Metal tensor operations")
    source = (native_metal.NATIVE_METAL_DIR / "lamq_common_kernels.metal").read_text()
    header = source[:source.index("// 1. Q8_G64")]
    for name in ("unpack_q5_16_raw", "unpack_q6_16_raw"):
        start = source.index(f"inline void {name}(")
        header += source[start:source.index("\n}", start) + 2] + "\n"
    start = source.index("template <uint BITS, int BM, typename OutT>\ninline void impl_nax_quant_bn32_gemm")
    header += source[start:source.index("kernel void lamq_nax8_q6_g64_bn32_gemm", start)]
    kernel = mx.fast.metal_kernel(
        name="test_nax_quant_partial_tiles", header=header,
        input_names=["x", "weights", "scales", "biases"], output_names=["out"],
        source="""
            threadgroup bfloat tg_w[2][32 * 64], tg_x[2][BM * 64];
            Dims4 dims = {TOKENS, M, K, 0};
            impl_nax_quant_bn32_gemm<BITS, BM, bfloat>(
                x, weights, scales, biases, out, dims, threadgroup_position_in_grid.xy,
                thread_position_in_threadgroup.x, tg_w, tg_x);
        """,
    )
    rows = 37
    inputs, expected = _inputs(rows, cols, bits, tokens)
    out, = kernel(
        inputs=inputs, grid=(256, 1, 1), threadgroup=(128, 1, 1),
        template=[("TOKENS", tokens), ("M", rows), ("K", cols), ("BITS", bits), ("BM", 8 if tokens <= 8 else 16)],
        output_shapes=[expected.shape], output_dtypes=[mx.bfloat16],
    )
    assert mx.array_equal(out, expected).item()


@pytest.mark.parametrize("threads", [64, 128])
def test_q6_hc_rows(threads):
    source = (native_metal.NATIVE_METAL_DIR / "lamq_common_kernels.metal").read_text()
    start = source.rindex("template <uint TT>", 0, source.index("inline void impl_q6_g64_widek("))
    kernel = mx.fast.metal_kernel(
        name="test_q6_hc_rows", header=source[start:source.index("#define DEF_Q6_SPLITK_KERNEL")],
        input_names=["x", "weights", "scales", "biases"], output_names=["out"],
        source="""
            const uint row = thread_position_in_grid.x / 32u;
            const uint lane = thread_index_in_simdgroup;
            impl_q6_g64_widek<4>(x, weights, scales, biases, out, 260, 8192, row, lane);
        """,
    )
    inputs, expected = _inputs(260, 8192, 6)
    out, = kernel(
        inputs=inputs, grid=(260 * 32, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[expected.shape], output_dtypes=[mx.bfloat16],
    )
    assert mx.array_equal(out, expected).item()
