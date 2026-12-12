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

For 9 to 256 routed slots, both expert projections share one routing plan.
Each projection reads its own weight formats.
The shared MoE dispatcher has no model imports.
On MPP hardware, each periodic decode threadgroup contains four SIMD groups.

#### Draft Vocabulary Pruning, Sparse Verification, and SSD-Embed Reuse

During MTP drafting, `DenseStage.matmul_rotated_f16_prefix` scores only the first `N` frequency buckets. The default `N = 10` covers `65,812` rows (~90 MB read instead of ~385 MB).

Target verification scores the full 248,320-token vocabulary. Sampling verification uses sparse top-K rejection sampling.

Sampling and QSA share the [block selection algorithm](#group-selection-scaling).

On Macs with 24 GB RAM or less, streamed BF16 embeddings reuse draft lookups across verification and teacher forcing. This cuts `os.pread` calls per MTP cycle from 9 to 4.

#### Prompt Lookup

Automatic greedy text generation with native MTP checks for repeated passages.
`common/prompt_lookup.py` indexes the preceding 12 tokens in the prompt and generated text.
The position table uses at most 2 MiB per request.
The runtime checks the complete suffix before it proposes a continuation.
The target verifies each candidate and supplies the first correction.
A complete match permits up to seven proposals in the next block.
The target batches eight rows as two four-row tiles for quantised projections.
This preserves the rounding order of the default verification block.
Shorter final blocks use the default draft depth or fewer proposals.
After a poor match, the learned drafter handles four blocks.
The MTP cache receives only verified target states.

#### Native MTP Cache

Teacher forcing computes only the KV and indexer updates for accepted target states.
The prompt cache retains the raw indexer history for arbitrary rewinds.
After the last prompt snapshot, generation keeps one indexer ring at the first draft position.
This removes the per-token raw history allocation during uncached generation.
The last verification block skips cache repairs when generation ends.

#### Text Streaming

The CLI and Python API decode new byte-level tokens incrementally.
The decoder holds incomplete UTF-8 sequences until the next chunk or the end of the stream.
The server checks the final `<` in each text fragment for a partial tag.
It buffers tool arguments without copying the entire call for each token.

#### Split Checkpoints

The cold expert cache reads independent misses with up to six workers.
NumPy views share the original disk record.
The cache counts the complete record against its memory limit.
Split models divide this budget among layers with cold experts.
Each layer retains frequently used records and reduces older access scores after each batch.

`qwen4/split_moe.py` batches trellis experts without output rotations.
The runtime packs resident weights once and keeps signs only for resident experts.
Metal can process resident experts while the host prepares the next disk batch.
Above 256 resident slots, the runtime groups rows by expert before it divides them into batches.
Each disk batch contains at most 32 experts and 256 routed slots.
The reader places standard expert records in one buffer.
Both projections share its codes and scales through separate offsets.
The cache copies only the records it retains from this buffer.
The split path applies the 512-point Hadamard transform after MLX rounds the activation.
The final reduction restores the original router order.

### Prefill and Long-Context Path

#### Streamed Inputs

The embedding reader transfers the original 16-bit rows to MLX.
Single-token reads skip sorting and deduplication.
Both storage modes honour the checkpoint row map.

The n-gram table reader groups disk reads into batches for each worker.
Each longer n-gram reuses the shorter hash and adds one XOR term.
For chunks of at least 128 tokens, one CPU worker reads ahead while Metal finishes the current chunk.
Only the model thread updates the prompt history.
Small requests share one inverse Hadamard transform across quantised buckets.
Large requests process each bucket separately to limit temporary memory.

#### Dynamic-T Metal GDN Prefill

The convolution, recurrence and output gate each use one Metal launch per chunk.
At 32 or more tokens, each SIMD group updates four state rows for the 128-channel heads.
Each lane computes one token's gates for a group of 32 tokens.
The recurrence consumes these gates in token order.
Verification retains the convolution inputs and the previous recurrent state.
After rejection, a separate kernel restores only the retained state.

#### Neural Accelerator (MPP) MoE Prefill

Whole-RAM MoE prefill uses these optimisations:
- Up to 8192 routed slots per MPP dispatch
- 64-token expert tiles for 4096 or more routed slots
- 32-token expert tiles for smaller dispatches
- Shared sorted expert offsets between `GU` and `DN`
- `rtr2` and `rtr3` pair lookup tables inside `dec_mpp`

The [prefill chunk size](cli.md#prefill-chunk-size) depends on the available unified memory.
Automatic batching groups complete blocks within each attention mode.
The router, HC down projections and MTP retain their original row blocks to preserve rounding.
The rotary tables grow only when a requested position exceeds their capacity.
The runtime computes new angles once and reuses them for both halves of each rotation.

#### GPU Scheduling

Whole checkpoints submit the first layer before the host reads the n-gram table.
The host then submits work every four layers during prefill and decode.

#### Fused Sparse-Gather QSA SDPA and Indexer Scoring

A single Metal kernel computes sparse-gather online-softmax attention on `bf16`, `q8_0`, and `q4_0` KV caches.
- Prefill tiles with more than eight queries execute in one pass.
- Smaller tiles use an eight-way split-K reduction in 8 KB of threadgroup memory.
- The fused QSA indexer kernel removes 80 to 335 MB per token of FP32 copies at 64K to 256K context.
- Tiles with four 128-channel heads can share each key load across two, three or four queries.
- Vector sums preserve the FP32 reduction order for each query.
- Prefill aligns uneven tiles to multiples of eight when this avoids partial vectors.
- The final split-K tile keeps its original boundaries.
- Metal reads compressed group indices and one causal length per query.
- Each thread computes token positions and checks the partial group during the gather.

#### Group Selection Scaling

`score_tile` decreases to four queries to limit temporary score buffers.
For wide GPU rows, `common/topk.py` ranks blocks by their maximum scores.
The Metal scorer pads long rows to multiples of 1,024 groups.
This lets consecutive decode steps reuse the same compiled graph.
Only the best K blocks can contain the best K scores.
The final sort uses the original index order to resolve ties.
Smaller rows use direct selection.

### Streaming Disk Cache Implementation

In pure-disk mode (`--prompt-cache 0`), `Qwen4PromptCache` writes and reads `.safetensors` files one tensor at a time via `mmap`. Tensors transfer directly between disk and live `Qwen4CacheMLX` and `Qwen4NativeMTPCacheMLX` buffers without materialising full snapshot copies.

## Tests

Run the full pure-MLX Python test suite with zero PyTorch dependency:

```sh
.venv/bin/pytest
```

This command runs all tests in `tests/unit/`, `tests/qwen4/`, and `tests/legacy/`. `tests/unit/test_chat_browser.py` skips automatically unless Playwright is installed.

Compare Qwen4 revisions with the same local checkpoint and MTP directories.
Use the same benchmark script for both revisions.
The script limits unused MLX buffers to 512 MiB, as the server does.

```sh
PYTHONPATH=. .venv/bin/python tests/qwen4/benchmark_decode.py "$CHECKPOINT" "$MTP"
```

Run zero warms each case with nine tokens.
The measured runs generate 65 tokens per case and ignore stop tokens.
Compare the prompt and output hashes before you compare timing results.
Decode timing excludes the first token.

To compare code generation at the context limit, select a directory on an external SSD.

```sh
PYTHONPATH=. .venv/bin/python tests/qwen4/benchmark_decode.py "$CHECKPOINT" "$MTP" \
  --length 262079 --long-cache-dir "$EXTERNAL_DIR"
```

This test uses Q4 KV and the same code request after a catalogue excerpt.
The first run stores the prefix in the `qwen4-benchmark` subdirectory.
Use the same directory for both revisions.
Each measured run must restore 262,078 tokens.
The script reports the prompt duration separately from decode throughput.

Use a single resident layer to compare attention when the complete checkpoint exceeds the available memory.
Set `BASELINE` to a trusted source directory for the previous revision.

```sh
PYTHONPATH=. .venv/bin/python tests/qwen4/benchmark_attention.py "$CHECKPOINT" "$BASELINE"
```

The script loads layer 3 from the resident checkpoint and generates identical synthetic Q8 caches.
It checks exact output equality before and after 20 alternating timing pairs.
Each sample averages four evaluations.
The script reports median latency in microseconds for attention and the complete layer.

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
