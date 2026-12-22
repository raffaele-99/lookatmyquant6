# Architecture, Engine Internals, and Tests

## Repository Layout

The repository root contains nine entries:

- `AGENTS.md`: Repository scope, ASD-STE100 documentation rules, and engineering conventions.
- `LICENSE`: MIT licence.
- `README.md`: Concise project overview, quickstart, and documentation index.
- `pyproject.toml`: Package metadata, `lamq6` CLI entry point, and `ruff` configuration.
- `benchmarks/`: Reproducible 4K to 256K speed, Alibaba API accuracy, and `/goal` harness.
- `docs/`: Canonical guides for [CLI](cli.md), [Server](server.md), [macOS App](macos-app.md), [Qwen4-35B-A3B](qwen4-35b-a3b.md), [Mistral 5 Nano](mistral5-nano.md), and [Benchmarks](benchmarks.md).
- `macos/`: Native Swift 6 menu bar application (`LookAtMyQuant-6.app`) and bundle packager.
- `runtime_mlx/`: Pure Apple Silicon MLX runtime organised into five subpackages.
- `tests/`: Pure MLX pytest suite with zero PyTorch dependency.

Top-level modules in `runtime_mlx/` handle CLI dispatch, runtime loading, hardware recommendations, and macOS service control:

- `cli.py` and `cli_args.py`: CLI command parser and shared argument builders.
- `runtime.py`: Unified `load` and `Runtime` Python API.
- `catalog.py` and `service.py`: Hardware cataloguing, LaunchAgent control, and app launching.
- `lamq.py` and `vision_common.py`: Core trellis helpers and shared vision utilities.

Subpackages under `runtime_mlx/`:

- `runtime_mlx/common/`: Shared Metal kernels, packed dense and MoE stages, `weight_codecs.py`, streaming `.safetensors` I/O, repacking, speculative verification, and downloads.
- `runtime_mlx/qwen4/`: `Qwen4-35B-A3B` model orchestration, layers, Metal kernels, KV and disk prompt caches, MTP and `DFlash2` drafters, codec, and vision encoder.
- `runtime_mlx/mistral5/`: `Mistral 5 Nano` layers, Metal and MPP kernels, spine repacking, Tekken tokenizer, speculative drafting, prompt cache, KV codecs, and vision.
- `runtime_mlx/server/`: Modular HTTP server package and built-in browser chat page (`chat.html`).
- `runtime_mlx/legacy/`: Upstream non-Qwen4 MLX backends for Inkling, Qwen3.5, Turbo4, Gemma 4, and Sentinel.

Test suites under `tests/`:

- `tests/unit/`: CLI, shared MLX primitives, HTTP server, macOS service CLI, and browser chat tests.
- `tests/qwen4/`: End-to-end synthetic MLX Qwen4, MTP, table selection, vision variant, and periodic MoE tests.
- `tests/mistral5/`: Pure-MLX Mistral 5 Nano kernel, MPP prefill, >2K compiled decode, repack, speculative, and server tests.
- `tests/legacy/`: Compatibility tests for legacy MLX backends.

## Engine Internals

The `Qwen4-35B-A3B` engine in `runtime_mlx/qwen4/` imports only shared primitives from `runtime_mlx/common/`. Importing `runtime_mlx.qwen4` loads zero modules from `runtime_mlx.legacy`. Environment variable toggles live in [CLI Reference](cli.md#environment-variables).

### Load-Time Optimisations

- `DenseStage` and `UnifiedMoESide` concatenate weight tensors on MLX directly without CPU NumPy copies.
- Dense layers marked for repacking skip temporary `DenseStage` construction at load time.
- Pure-NumPy sign decoding removes intermediate array round-trips during expert loading.
- Optional `weight_overlay` manifests in `qwen4/swift_overlay.py` validate, merge, and materialise per-layer BF16 overrides at load time. See [Swift-Qwen4 BF16 Attention Overlay](qwen4-35b-a3b.md#swift-qwen4-bf16-attention-overlay).

### Decode Path

#### Native MLX Q8 Dense Repacking and Exact BF16 Fusions

At load time, the runtime repacks `rtr5`, `lm5`, and `lm6` matrices into native MLX 6-bit linear layers.
`lm8` matrices, shared experts, `ple.key_proj`, hyper-connections, and native MTP steering projections repack into MLX 8-bit layers.

Repacked layers:
- Hyper-connection projections and native MTP layers (`Q8`)
- Shared experts and `ple.key_proj` (`Q8`)
- Gated DeltaNet `qkv+z` and `out_proj` (`Q6` on `lm6`)
- Full-attention `q_proj` and `o_proj` (`Q6` on `lm6`)

Exact BF16 fusions:
- `in_proj_a` and `in_proj_b` fuse into one `in_proj_ab` projection across all 30 GDN layers.
- Dense BF16 `in_proj_qkv` and `in_proj_z` overlays fuse into one projection across all 30 GDN layers.
- `k_proj`, `v_proj`, and `index_qk_proj` fuse into one projection across all 10 full-attention layers and native MTP.
- Final-layer hyper-connection combine fuses with `final_mixer.hc_norm`.

`lm_head` remains in unpadded `DenseStage` by default.

#### Unpadded Small-Batch Matmuls

Dense linear stages skip `T=2..8` to `16` padding during MTP verification.

#### Fused Metal Decode Kernels

Dedicated Metal kernels implement these decode operations:
- BF16-native Gated DeltaNet recurrence kernels with V-head barrier skip and lazy verification rollback
- Single-barrier SwiGLU fused with WHT-512 using SIMD register shuffles
- Cross-layer hyper-connection combine plus group-2048 RMSNorm
- WHT-2048 and multi-sign WHT-2048 transforms
- Exact FP32 256-expert MoE router GEMV and parallel top-8 softmax for `T=1..8`
- Fused FP32 QSA indexer scorer reading BF16 compressed keys directly

#### MoE Pair Lookup Tables and Occupancy

MoE `GU` and `DN` projections use 2-weight L1 pair tables (`rtr2_g2`, `rtr3_g2`) with FP32 accumulation. On Apple M5 and M6 GPUs, grouped MoE `GU` projections with at least 2,048 columns run 16 simdgroups per threadgroup. Other integer and periodic trellis packs launch up to 32 simdgroups per threadgroup. Cold routed experts unpack bit-packed input signs on GPU via `rht512_bits_kernel`.

#### Draft Vocabulary Pruning, Sparse Verification, and Embed Reuse

During MTP drafting, `DenseStage.matmul_rotated_f16_prefix` scores only the first `N` frequency buckets. The default `N = 10` covers `65,812` rows (~90 MB read instead of ~385 MB). On M5 and M6, full `lm_head` passes run 32 simdgroups per threadgroup. They launch 320 threadgroups for `T=1..6` and 640 threadgroups for `T>=7`.

Target verification scores the full 248,320-token vocabulary. Sampling verification uses sparse top-K or exact draft-subset rejection sampling.

Whole checkpoints cache draft-vocabulary BF16 embeddings on GPU (`257 MiB` at `N = 10`) to remove per-step host syncs. Streamed BF16 embeddings read via `mmap` with a 4 MiB row cache on 24 GB Macs. Native MTP stores its drafter KV cache in `q8_0` by default (`LAMQ_QWEN4_MTP_KV`). Above 32K tokens, MTP materialises KV data, scales, and biases between steps so MLX donates buffers in-place. On 24 GB Macs at 64K or longer context, decode caps the MLX buffer cache at `256 MiB`.

#### Speculative Prompt Lookup and Confidence-Gated MTP

`PromptLookup` indexes exact 12-token suffixes and bounded 8-token and 5-token tables within 3 MiB. Long matches propose directly with zero MTP compute. After two full 7-token matches, copy streaks ramp proposal lengths to 11 and 15 tokens. Shorter 5-to-11-token suffixes run one MTP step and verify 5 to 7 tokens when step zero confirms the proposal. Sampled runs verify deterministic lookup proposals with exact Leviathan rejection sampling on sparse top-K or dense target distributions.

In automatic mode (`--draft-steps` omitted), MTP adapts draft depth between 1 and 6 tokens from drafter confidence. Below 32K tokens on whole checkpoints, Stage 1 chains 3 draft steps with zero per-step host syncs. Stage 2 chains 2 or 3 extra steps only when Stage 1 cumulative confidence exceeds the threshold. At 32K or longer context and on split checkpoints, per-step sync enables early exit at 1 or 2 tokens. Passing `--draft-steps N` locks a fixed draft length.

#### DFlash2 Parallel Block-Diffusion Drafting

Passing `--dflash2` loads a 5-layer parallel block-diffusion drafter (`runtime_mlx/qwen4/dflash2.py`). Target passes capture five intermediate hyper-connection hidden states (`layers 20, 24, 28, 32, 36`). The drafter keeps a bounded `2048`-token sliding-window ring KV cache (`<= 10.6 MB` at 256K). Candidate generation scores the `131,348`-row shortlist (`11` buckets) by default. Selector codebooks quantise to `Q4` (`72 MB`) under 28 GiB RAM. Macs with 28 GiB or more use `Q8` (`135 MB`). Each cycle proposes up to seven tokens in one parallel pass using grouped convolutions and a bilinear selector. Short 5-to-11-token prompt-lookup suffixes gate on slot-zero selector probability. In automatic mode, selector confidence truncates the verified prefix (`2` to `7` tokens) using whole-RAM or split-specific verify cost profiles. Greedy verification matches the target model. Sampled runs align proposal `top_p` and `top_k` support and verify with lossless Leviathan rejection sampling.

#### Split-MoE and N-Gram Table Streaming

Cold routed experts stream from read-only `mmap` files into a 2-slot reusable staging ring. The default host LRU cache is `0 MiB`.

When `--gpu-expert-cache-mb` is positive, `SplitExpertsMLX` allocates a per-layer dynamic GPU LRU expert pool across all 40 layers. The pool divides the MiB budget evenly across layers. Each layer caps its dynamic slot count at its cold expert count. Cache hits run hot and cached experts on GPU with zero disk reads. Cache misses fetch only missing experts from `ColdExpertBlobStore`. In-place MLX buffer donation overwrites evicted slots without copying full layer buffers. Dynamic caching preserves numerical parity with uncached execution under `stock` routing. Setting the budget to `0` allocates zero dynamic GPU cache memory.

The compact n-gram table maps `ple_ngram.bin` into read-only `mmap` for zero-syscall bucket gathers. A background worker prefetches Layer 1 n-gram lookups during decode. Chunked prefill computes the next chunk's n-gram rows one chunk ahead.

### Prefill and Long-Context Path

#### Dynamic-T Metal GDN Prefill

GDN prefill uses time-tiled pre-convolution and 8-row tiled recurrence Metal kernels.

#### Neural Accelerator (MPP) MoE Prefill

MoE prefill uses these optimisations on Apple M5 and M6 GPUs:
- Prefill chunking up to `1024` tokens based on available Metal working set
- Untiled hyper-connection down projections to avoid 4x weight rereads
- Shared sorted expert offsets between `GU` and `DN`
- `rtr2` and `rtr3` pair lookup tables inside `dec_mpp`
- Streamed 96-expert MPP GEMM waves for split checkpoints using a transient 2-slot staging ring freed after prefill

#### Fused Sparse-Gather QSA SDPA and Indexer Scoring

A single Metal kernel computes sparse-gather online-softmax attention on `bf16`, `q8_0`, and `q4_0` KV caches.
- Prefill executes in one pass.
- Decode and verification use an 8-way split-K reduction in 8 KB threadgroup memory.
- The fused QSA indexer kernel removes 80 to 335 MB per token of FP32 copies at 64K to 256K context.

#### Group Selection Scaling

`score_tile` scales down to `4` so temporary buffers stay at or below 16 MiB up to 1M context. Wide multi-query tiles fuse block maxima into the scorer and rank candidates with `common/topk.py`.

### Streaming Disk Cache Implementation

In pure-disk mode (`--prompt-cache 0`), `Qwen4PromptCache` streams `.safetensors` files one tensor at a time. Bounded delta saves stage host bytes and write on a background CPU thread. Tensors transfer directly between disk and live target, MTP, and `DFlash2` cache buffers without materialising full snapshot copies.

### Mistral 5 Nano Engine Internals

`runtime_mlx/mistral5/` imports only shared primitives from `runtime_mlx/common/`. Importing `runtime_mlx.mistral5` loads zero `qwen4` or `legacy` modules.

- **Compiled sparse decode past 2K:** Keeps all 32 GDP layers, 28 MoE layers, zero-sync DSA layers, and pinned MTP compiled through 256K tokens.
- **Chunked-slab pebbled prefill (`_layers_pebble`):** Streams `512`-token activation slabs across `16,384`-token expert windows and borrows unused slab pages for prefill staging. Cuts prefill transient RAM to `0.67 GB`.
- **Zero-serial spine and head codecs (`common/weight_codecs.py`, `repack.py`):** Runs `lm6` spine and MTP matrices with zero-`tg_x` exact FP32 fused `LM6` and `16`-weight `BF12-Exact` router GEMV. Prunes `lm_head` with single-pass `B=1..8` `Cert5p1` bounds.
- **C11 priority arena ring and online lookahead (`_arena_ring.c`, `arena_ring.py`, `lookahead.py`):** Manages zero-copy confirmed-LA admission, an 8-worker priority `pread` pool, Dual-FD UBC L2 hits, and Lagrange KKT quotas. Uses a rank-32 bilinear router predictor to prefetch all 28 MoE layers.
- **`Fiber128-Triple` deduplicated MoE decode (`metal_kernels.py`):** Deduplicates expert routes across `T=1..12` and unpacks 3-weight `Fiber128` LUT groups across all seven trellis rates and `mtp_rtr2`.
- **In-place DSA KV donation and GDP delta replay:** Transfers append-only DSA KV ownership into verification state while journaling compact rank-3 GDP deltas for `T>=2`. Eliminates KV copy-on-write allocations at long context.
- **Shared-KV MQA and MPP indexer (`metal_kernels.py`, `mpp_kernels.py`):** Shares one KV head across all 16 query heads for `T=1..8`. Uses `mpp::tensor_ops::matmul2d` with bit-shift FP8 E4M3 decoding and tiled FlashIndexer prefill.
- **Zero-sync compressed live KV (`kv_codec.py`, `live_indexer.py`, `live_kv.py`):** Uses a pigeonhole-proof 4096-slot + 2048-overflow GPU LRU inside compiled attention for `LiveSympQE8KV` and `LiveSchurChol4KV`. Keeps raw FP8 indexer keys through 256K and switches to `LiveSplitPlaneIndexer` at 384K or longer context.
- **Renewal-optimal speculative decoding (`speculative.py`, `_string_automata.c`):** Combines multi-branch SA-IS lookup, mid-tree SA-IS grafting, online Dinkelbach stopping, MRSP cold-tail pruning, and opt-in DFS branching-state tree verification (`LAMQ_M5_TREE_VERIFY=1`).
- **Streaming disk prompt cache (`prompt_cache.py`):** Streams delta-chained DSA KV, GDP states, and compressed `live_kv` stores via `common/safetensors_stream.py`. Supports deferred background writes and pure-disk zero-RAM mode.

## Tests

Run the full pure-MLX Python test suite with zero PyTorch dependency:

```sh
.venv/bin/pytest
```

This command runs all tests in `tests/unit/`, `tests/qwen4/`, and `tests/legacy/`. `tests/unit/test_chat_browser.py` skips automatically unless Playwright is installed.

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
