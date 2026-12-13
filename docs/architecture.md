# Architecture, Engine Internals, and Tests

## Repository Layout

The repository root contains nine entries:

- `AGENTS.md`: Repository scope, ASD-STE100 documentation rules, and engineering conventions.
- `LICENSE`: MIT licence.
- `README.md`: Concise project overview, quickstart, and documentation index.
- `pyproject.toml`: Package metadata, `lamq6` CLI entry point, and `ruff` configuration.
- `docs/`: Canonical guides for [CLI](cli.md), [Server](server.md), [macOS App](macos-app.md), [Qwen4-35B-A3B](qwen4-35b-a3b.md), and [Benchmarks](benchmarks.md).
- `macos/`: Native Swift 6 menu bar application (`LookAtMyQuant-6.app`) and bundle packager.
- `runtime_mlx/`: Pure Apple Silicon MLX runtime organised into four subpackages.
- `tests/`: Pure MLX pytest suite with zero PyTorch dependency.

Top-level modules in `runtime_mlx/` handle CLI dispatch, runtime loading, hardware recommendations, and macOS service control:

- `cli.py` and `cli_args.py`: CLI command parser and shared argument builders.
- `runtime.py`: Unified `load` and `Runtime` Python API.
- `catalog.py` and `service.py`: Hardware cataloguing, LaunchAgent control, and app launching.
- `lamq.py` and `vision_common.py`: Core trellis helpers and shared vision utilities.

Subpackages under `runtime_mlx/`:

- `runtime_mlx/common/`: Shared Metal kernels, packed dense and MoE stages, streaming `.safetensors` I/O, repacking, speculative verification, metadata, and downloads.
- `runtime_mlx/qwen4/`: `Qwen4-35B-A3B` model orchestration, layers, Metal kernels, KV and disk prompt caches, MTP drafter, codec, and vision encoder.
- `runtime_mlx/server/`: Modular HTTP server package and built-in browser chat page (`chat.html`).
- `runtime_mlx/legacy/`: Upstream non-Qwen4 MLX backends for Inkling, Qwen3.5, Turbo4, Gemma 4, and Sentinel.

Test suites under `tests/`:

- `tests/unit/`: CLI, shared MLX primitives, HTTP server, macOS service CLI, and browser chat tests.
- `tests/qwen4/`: End-to-end synthetic MLX Qwen4, MTP, table selection, vision variant, and periodic MoE tests.
- `tests/legacy/`: Compatibility tests for legacy MLX backends.

## Engine Internals

The `Qwen4-35B-A3B` engine in `runtime_mlx/qwen4/` imports only shared primitives from `runtime_mlx/common/`. Importing `runtime_mlx.qwen4` loads zero modules from `runtime_mlx.legacy`. Environment variable toggles live in [CLI Reference](cli.md#environment-variables).

### Load-Time Optimisations

- `DenseStage` and `UnifiedMoESide` concatenate weight tensors on MLX directly without CPU NumPy copies.
- Dense layers marked for repacking skip temporary `DenseStage` construction at load time.
- Pure-NumPy sign decoding removes intermediate array round-trips during expert loading.
- Optional `weight_overlay` manifests in `qwen4/swift_overlay.py` validate and merge per-layer BF16 overrides at load time. See [Swift-Qwen4 BF16 Attention Overlay](qwen4-35b-a3b.md#swift-qwen4-bf16-attention-overlay).

### Decode Path

#### Native MLX Q8 Dense Repacking and Exact BF16 Fusions

At load time, the runtime repacks dense `rtr5`, `lm5`, `lm6`, and `lm8` matrices into native MLX 8-bit linear layers.

Repacked layers:
- Hyper-connection projections and the native MTP layer
- Shared experts and `ple.key_proj`
- Gated DeltaNet `qkv+z` and `out_proj`
- Full-attention `q_proj` and `o_proj`

Exact BF16 fusions:
- `in_proj_a` and `in_proj_b` fuse into one `in_proj_ab` projection across all 30 GDN layers.
- `k_proj`, `v_proj`, and `index_qk_proj` fuse into one projection across all 10 full-attention layers and native MTP.
- Final-layer hyper-connection combine fuses with `final_mixer.hc_norm`.

`lm_head` remains in unpadded `DenseStage` by default.

#### Unpadded Small-Batch Matmuls

Dense linear stages skip `T=2..8` to `16` padding during MTP verification.
On MPP hardware, large vocabulary projections process two output rows per input load.

#### Fused Metal Decode Kernels

Dedicated Metal kernels implement these decode operations:
- BF16-native Gated DeltaNet recurrence kernels with V-head barrier skip and lazy verification rollback
- Single-barrier SwiGLU fused with WHT-512 using SIMD register shuffles
- Cross-layer hyper-connection combine plus group-2048 RMSNorm
- WHT-2048 and multi-sign WHT-2048 transforms
- Fused FP32 QSA indexer scorer reading BF16 compressed keys directly

#### Periodic MoE Pair Lookup Tables

Periodic MoE `GU` projections with `n >= 1024` use 2-weight L1 pair tables (`rtr2_g2`, `rtr3_g2`). Accumulation uses FP32.

Both expert projections share one routing plan for 9 to 256 routed slots.

#### Draft Vocabulary Pruning, Sparse Verification, and SSD-Embed Reuse

During MTP drafting, `DenseStage.matmul_rotated_f16_prefix` scores only the first `N` frequency buckets. The default `N = 10` covers `65,812` rows (~90 MB read instead of ~385 MB).

Target verification scores the full 248,320-token vocabulary. Sampling verification uses sparse top-K rejection sampling.

On Macs with 24 GB RAM or less, streamed BF16 embeddings reuse draft lookups across verification and teacher forcing. This cuts `os.pread` calls per MTP cycle from 9 to 4.

#### Prompt Lookup

During greedy text generation, native MTP can reuse passages that match the last 12 tokens.
`common/prompt_lookup.py` proposes up to seven tokens after a full match.
The target splits eight-row quantised projections into four-row tiles to preserve rounding.
During generation, MTP keeps one rewind point for rejected drafts.

#### Split Checkpoints

`qwen4/split_moe.py` runs resident experts while up to six workers read cold experts.
Each disk batch holds up to 32 experts and 256 routed slots.
Both projections share the same read buffer.
Each layer caches frequently used experts within its share of the [memory budget](qwen4-35b-a3b.md#disk-streaming-splits-qwen4-packed-1-split).

#### Text Streaming

The CLI and Python API retain incomplete UTF-8 sequences between chunks.
The server buffers tool arguments without copying the entire call for each token.

### Prefill and Long-Context Path

For chunks of at least 128 tokens, a worker reads the next n-gram table batch during GPU execution.
On Macs below 28 GiB, prefill caps unused MLX buffers at 512 MiB for inputs of at least 256 tokens.

#### Dynamic-T Metal GDN Prefill

Convolution, recurrence and the output gate each use one Metal launch per chunk.
For 128-channel heads, each SIMD group updates four state rows in batches of at least 32 tokens.
After a rejected draft, the recurrence replays only the accepted prefix.

#### Neural Accelerator (MPP) MoE Prefill

Whole-RAM MoE prefill uses these optimisations:
- Up to 8,192 routed slots per dispatch
- 64-token expert tiles from 4,096 slots, otherwise 32-token tiles
- Shared sorted expert offsets between `GU` and `DN`
- `rtr2` and `rtr3` pair lookup tables inside `dec_mpp`

Larger [prefill chunks](cli.md#prefill-chunk-size) retain the original router and MTP block sizes to preserve rounding.

#### Fused Sparse-Gather QSA SDPA and Indexer Scoring

A single Metal kernel computes sparse-gather online-softmax attention on `bf16`, `q8_0`, and `q4_0` KV caches.
- Prefill tiles with more than eight queries execute in one pass.
- Smaller tiles use an eight-way split-K reduction in 8 KB of threadgroup memory.
- The fused QSA indexer kernel removes 80 to 335 MB per token of FP32 copies at 64K to 256K context.
- The indexer shares each key load across up to four queries without changing FP32 reduction order.
- Prefill aligns uneven tiles to multiples of eight and preserves the final split-K boundary.
- Metal reads group indices and causal lengths directly.

#### Group Selection Scaling

The indexer pads long rows to multiples of 1,024 groups so consecutive steps reuse the compiled graph.
For wide rows, QSA and sampling use `common/topk.py` to rank blocks by maximum score.
The final sort covers only the best K blocks and favours lower indices for ties.

### Streaming Disk Cache Implementation

In pure-disk mode (`--prompt-cache 0`), `Qwen4PromptCache` writes and reads `.safetensors` files one tensor at a time via `mmap`. Tensors transfer directly between disk and live `Qwen4CacheMLX` and `Qwen4NativeMTPCacheMLX` buffers without materialising full snapshot copies.

## Tests

Run the full pure-MLX Python test suite with zero PyTorch dependency:

```sh
.venv/bin/pytest
```

This command runs all tests in `tests/unit/`, `tests/qwen4/`, and `tests/legacy/`. `tests/unit/test_chat_browser.py` skips automatically unless Playwright is installed.

### Qwen4 Benchmarks

Use the same local checkpoint, MTP and script for both revisions.
Set `PYTHONPATH` to the source directory under test.
Compare prompt and output hashes before comparing [timings](benchmarks.md#apple-m6-runtime-comparison).

```sh
PYTHONPATH=. .venv/bin/python tests/qwen4/benchmark_decode.py "$CHECKPOINT" "$MTP"

# Fill 262,079 positions and reuse the same disk prompt cache on an external SSD.
PYTHONPATH=. .venv/bin/python tests/qwen4/benchmark_decode.py "$CHECKPOINT" "$MTP" \
  --length 262079 --long-cache-dir "$EXTERNAL_DIR"

# Compare one resident layer with a trusted baseline source directory.
PYTHONPATH=. .venv/bin/python tests/qwen4/benchmark_attention.py "$CHECKPOINT" "$BASELINE"
```

### macOS App

Run native Swift unit tests and verify the signed macOS app bundle:

```sh
cd macos && swift test && bash build_app.sh
```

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
