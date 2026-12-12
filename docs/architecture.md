# Architecture, Engine Internals, and Tests

## Repository Layout

- `AGENTS.md`: Repository scope, ASD-STE100 documentation rules, and engineering conventions for agents.
- `docs/`: Technical documentation ([CLI](cli.md), [Server](server.md), [Qwen4-35B-A3B](qwen4-35b-a3b.md), [Benchmarks](benchmarks.md)).
- `pyproject.toml`: Package metadata and the `lamq6` CLI entry point.
- `runtime_mlx/cli.py`, `runtime_mlx/runtime.py`: CLI dispatcher and unified `load` / `Runtime` Python API.
- `runtime_mlx/server.py`, `runtime_mlx/chat.html`: HTTP server (`lamq6 serve`) and browser chat page.
- `runtime_mlx/common/`: Shared MLX Metal kernels, streaming `.safetensors` I/O, Q8/Q4 repacking, and speculative verification.
- `runtime_mlx/qwen4/`: `Qwen4-35B-A3B` model engine, Qwen4-specific Metal kernels, prompt cache, MTP drafter, and vision encoder.
- `runtime_mlx/inkling/fast_kernels.py`: Shared Metal 4 and MPP periodic trellis and MoE kernels used by `runtime_mlx/qwen4/`.
- `runtime_cuda/`: Pure-Python codec metadata imported by `runtime_mlx` (plus upstream CUDA code).
- `tests/`: Unit tests for Qwen4 CLI, MTP, and vision components.
- Upstream files: Legacy upstream compiler scripts and older runtimes kept for compatibility.

## Engine Internals

The `Qwen4-35B-A3B` engine lives in `runtime_mlx/qwen4/`. It builds on shared primitives in `runtime_mlx/common/` and periodic MoE kernels in `runtime_mlx/inkling/fast_kernels.py`. Environment variable toggles for these paths are listed in [CLI Reference](cli.md#environment-variables).

### Decode Path

#### Native MLX Q8 Dense Repacking

At load time, the runtime repacks dense `rtr5`, `lm5`, `lm6`, and `lm8` matrices into native MLX 8-bit linear layers.

Repacked layers:
- Hyper-connection projections (including the native MTP layer)
- Shared experts
- Gated DeltaNet `qkv+z` and `out_proj`
- Full-attention `q_proj` and `o_proj`

Unchanged packed layers:
- `k_proj` and `v_proj`
- `lm_head`

#### Unpadded Small-Batch Matmuls

Dense linear stages skip `T=2..8` to `16` padding during MTP verification.

#### Fused Metal Decode Kernels

Dedicated Metal kernels implement the following decode operations:
- Multi-step Gated DeltaNet (GDN) recurrence with lazy verification rollback
- Cross-layer hyper-connection combine plus group-2048 RMSNorm
- WHT-2048 and multi-sign WHT-2048 transforms
- SwiGLU fused with WHT-512

#### Periodic MoE Pair Lookup Tables

Periodic MoE `GU` projections with `n >= 1024` use 2-weight L1 pair tables (`rtr2_g2`, `rtr3_g2`). Accumulation uses FP32.

#### Draft Vocabulary Pruning and Sparse Verification

During MTP drafting, `DenseStage.matmul_rotated_f16_prefix` scores only the first `N` frequency buckets. The default `N = 10` covers `65,812` rows (~90 MB read instead of ~385 MB).

Target verification always scores the full 248,320-token vocabulary. Sampling verification uses sparse top-K rejection sampling.

### Prefill and Long-Context Path

#### Dynamic-T Metal GDN Prefill

Each GDN layer processes an entire prefill chunk in a single Metal kernel launch.

#### Neural Accelerator (MPP) MoE Prefill

Whole-RAM MoE prefill uses the following optimisations:
- Prefill chunking up to `4096 // k` tokens (`512` tokens for `k = 8`)
- Shared sorted expert offsets between `GU` and `DN`
- `rtr2` and `rtr3` pair lookup tables inside `dec_mpp`

#### Fused Sparse-Gather QSA SDPA

A single Metal kernel computes sparse-gather online-softmax attention on `bf16`, `q8_0`, and `q4_0` KV caches.
- Prefill executes in a single pass.
- Decode and verification use an 8-way split-K reduction in 8 KB threadgroup memory.

#### Group Selection Scaling

`score_tile` scales down to `4` so temporary buffers stay at or below 16 MiB up to 1M context. When group count exceeds 2,048, top-K selection uses `mx.argpartition`.

### Streaming Disk Cache Implementation

In pure-disk mode (`--prompt-cache 0`), `Qwen4PromptCache` writes and reads standard `.safetensors` files via a 1-tensor-at-a-time streaming layer. Tensors transfer directly between disk and live `Qwen4CacheMLX` and `Qwen4NativeMTPCacheMLX` buffers without materialising full snapshot copies.

## Tests

Run shared primitive, kernel, server, disk cache, periodic MoE cache, and CLI tests:

```sh
pytest runtime_mlx/test_common_mlx.py runtime_mlx/test_server.py runtime_mlx/test_periodic_moe_cache.py runtime_mlx/test_cli_cuda.py
```

Run non-PyTorch Qwen4 CLI, MTP, and vision-variant tests:

```sh
pytest -k "not vision_projector" \
       tests/test_qwen4_chat_benchmark_cli.py \
       tests/test_qwen4_mtp_cli.py \
       tests/test_qwen4_mtp_defaults.py \
       tests/test_qwen4_table_cli.py \
       tests/test_qwen4_vision_variants.py
```

`runtime_mlx/test_chat_browser.py` requires Playwright.

## Credits

Forked from [ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant) under the [MIT License](../LICENSE). Research papers live at [lookatmyquant.com](https://lookatmyquant.com/).

### Ideas from Cary Palmer's Kintsugi

Adopted from [Kintsugi](https://github.com/professorpalmer/kintsugi-method):

- Cross-restart disk prompt cache (`--prompt-cache-dir` and `--prompt-cache-gb` in `lamq6 serve`)
- Stateless tool-loop repetition guard (disable with `--no-repeat-guard` in `lamq6 serve`)
- Anthropic `/v1/messages` and OpenAI `/v1/responses` endpoints in `lamq6 serve`

### Runtime Speedups from Actual's `aci-cpp`

Adopted from [In Search of Perfection: aci-cpp vs. llama.cpp](https://actual.inc/blog/in-search-of-perfection):

- Fused, chunked Gated DeltaNet prefill (Qwen4 dynamic-T Metal GDN kernels)
- Split-span parallel reduction for attention (Qwen4 8-way split-K QSA SDPA)

### Upstream Contributors

- [Patrick Dugan](https://github.com/patrickdugan): Native CUDA engine
- [Ian B](https://github.com/ifkb99): Triton CUDA runtime
- [Mark Pesce](https://github.com/mpesce): `lamq serve` prompt caching and chunked prefill
- [Noah Lindner](https://github.com/Octember): Threadgroup-staged trellis tables for Apple Silicon
- [Dmitry (Dee) Kargaev](https://github.com/deeflect): Apple M4 Metal tuning and quantised KV cache
- [Dung Duc Huynh](https://github.com/jellydn): M1 Max Metal threadgroup crash report
- [Max Ng](https://github.com/maxwindiff): M1 threadgroup-safe Metal kernels
- [Amlandeep Bhadra](https://github.com/koko1123): Browser chat UI for `lamq serve` (`--ui`)
