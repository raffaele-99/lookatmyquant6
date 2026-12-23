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
- `catalog.py`, `model_config.py`, and `service.py`: Hardware cataloguing, per-model defaults, LaunchAgent control, and app launching.
- `lamq.py` and `vision_common.py`: Core trellis helpers and shared vision utilities.

Subpackages under `runtime_mlx/`:

- `runtime_mlx/common/`: Shared Metal kernels, `Fiber128-Triple` stages, codecs, priority `pread` pool, KKT quotas, lookahead, speculative helpers, and streaming I/O. `sysmem.py` reads host RAM, swap, and macOS VM pressure via Mach `host_statistics64` and `sysctlbyname`. `mlx_lm_adapter.py` loads compact MLX checkpoints including native `LFM3`.
- `runtime_mlx/qwen4/`: `Qwen4-35B-A3B` model orchestration, layers, Metal kernels, `SympQ-E8` live KV, disk prompt cache, drafters, split MoE, and vision encoder.
- `runtime_mlx/mistral5/`: `Mistral 5 Nano` layers, Metal and MPP kernels, spine repacking, Tekken tokenizer, speculative drafting, prompt cache, KV codecs, and vision.
- `runtime_mlx/server/`: Modular HTTP server, management, conversation, tool, and resumable run APIs, plus the static Web UI (`ui/`).
- `runtime_mlx/legacy/`: Upstream non-Qwen4 MLX backends for Inkling, Qwen3.5, Turbo4, Gemma 4, and Sentinel.

Server modules under `runtime_mlx/server/` implement the routes documented in [HTTP Server](server.md#endpoints):

- `app.py` and `engine.py`: Early-bind HTTP server, `ServerState` telemetry, model bootstrap, and inference engine orchestration.
- `handlers.py`, `protocols.py`, `parsers.py`, and `sse.py`: Route dispatch, API translation, host and origin checks, output parsing, and SSE streaming.
- `management.py`: Live `RuntimeSettings`, catalogue projection, and thread-safe `ModelLifecycleManager` for model unload and switch workflows.
- `conversations.py`: Thread-safe SQLite WAL `ConversationStore` backing `/v1/conversations`.
- `web_tools.py`: `WebToolExecutor` implementing `web_search`, `web_fetch`, and SSRF guards for `/v1/tools`.
- `connectors.py`: `ConnectorManager` implementing read-only Mail IMAP and Local Folders connectors with private `0o600` config storage.
- `runs.py`: `RunManager` and `AgentRun` coordinating background multi-round runs, SQLite persistence, and bounded SSE replay.
- `static_ui.py`: Allowlisted static asset resolver for `/` and `/ui/*` with traversal guards and strict CSP headers.
- `ui/`: Zero-build ES module Web UI for chat and remote management. Contains `index.html`, `app.js`, `lib/`, `primitives/`, `styles/`, and `views/`.
  - `ui/lib/attachments.js`: Browser image resizing, UTF-8 file ingestion, and strict-CSP `data:` URL attachment validation.
  - `ui/lib/gestures.js`: Strict-CSP touch gesture arbitration, drawer drag physics, swipe-to-reveal row trays, and press feedback.
  - `ui/lib/viewport.js`: Visual viewport keyboard compensation, reduced-motion observers, and WAAPI motion slots.
  - `ui/primitives/activity_block.js`: Collapsible chronological activity timeline rendering per-round reasoning, tool calls, and live status.

Test suites under `tests/`:

- `tests/unit/`: CLI, shared MLX primitives, system memory telemetry, HTTP server, macOS service CLI, and Web UI tests. Covers Web UI touch gestures, drawer physics, and viewport handling in `test_webui_gestures.py`.
- `tests/server/`: REST management API, model lifecycle, and Tailscale Serve host and origin security tests. Also covers conversations, web tools, connectors, and resumable runs in `test_conversations.py`, `test_conversations_api.py`, `test_web_tools.py`, `test_connectors.py`, `test_tools_api.py`, and `test_runs_api.py`.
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
- BF16-native Gated DeltaNet recurrence kernels with V-head barrier skip, tree register-stack verification, and lazy rollback
- Single-barrier SwiGLU fused with WHT-512 using SIMD register shuffles
- Cross-layer hyper-connection combine plus group-2048 RMSNorm
- WHT-2048 and multi-sign WHT-2048 transforms
- Exact FP32 256-expert MoE router GEMV reading BF16 weights directly (`-41.9 MB`) and parallel top-8 softmax for `T=1..8`
- Lossless `BF12-Exact` packing on `--swift` BF16 attention projections (`-640 MB`, bit-exact)
- Fused FP32 QSA indexer scorer reading BF16 compressed keys directly

#### MoE Multi-Weight Lookup Tables and Occupancy

MoE `GU` and `DN` projections use `Fiber128-Triple` tables (`rtr2_g3`, `rtr3_g3`) and periodic multi-weight decode with FP32 accumulation. On Apple M5 and M6 GPUs, grouped MoE `GU` projections with at least 2,048 columns run 16 simdgroups per threadgroup. Other integer and periodic trellis packs launch up to 32 simdgroups per threadgroup. Cold routed experts unpack bit-packed input signs on GPU via `rht512_bits_kernel`.

#### Draft Vocabulary Pruning, Sparse Verification, and Embed Reuse

During MTP drafting, `DenseStage.matmul_rotated_f16_prefix` scores only the first `N` frequency buckets. The default `N = 10` covers `65,812` rows (~90 MB read instead of ~385 MB). On M5 and M6, full `lm_head` passes run 32 simdgroups per threadgroup. They launch 320 threadgroups for `T=1..6` and 640 threadgroups for `T>=7`.

Target verification scores the full 248,320-token vocabulary. Sampling verification uses sparse top-K or exact draft-subset rejection sampling.

Whole checkpoints cache draft-vocabulary BF16 embeddings on GPU (`257 MiB` at `N = 10`) to remove per-step host syncs. Streamed BF16 embeddings read via `mmap` with a 4 MiB row cache on 24 GB Macs. Native MTP stores its drafter KV cache in `q8_0` by default (`LAMQ_QWEN4_MTP_KV`). Above 32K tokens, MTP materialises KV data, scales, and biases between steps so MLX donates buffers in-place. On 24 GB Macs at 64K or longer context, decode caps the MLX buffer cache at `256 MiB`.

#### Speculative Prompt Lookup, Dinkelbach MTP, and Resident Tree Verification

`PromptLookup` indexes exact 12-token suffixes and bounded 8-token and 5-token tables within 3 MiB. Long matches propose directly with zero MTP compute. After two full 7-token matches, copy streaks ramp proposal lengths to 11 and 15 tokens. Multi-branch lookup (`propose_multi`) and mid-tree grafting (`propose_graft`) verify candidate spans on step-zero MTP probabilities. Sampled runs gate deterministic lookup proposals strictly on probability thresholds and verify with exact Leviathan rejection sampling.

In automatic mode (`--draft-steps` omitted), `DinkelbachStoppingPolicy` adapts MTP draft depth from step timings and drafter confidence. Depth spans `1` to `7` tokens on whole packs and `1` to `6` on splits. On whole greedy runs, `LAMQ_QWEN4_TREE_VERIFY=1` enables DFS tree verification across all 30 GDN, 1 PLE, and 10 QSA layers. It supports 2-branch Lookup-MTP hedge trees and depth-1 sibling forks with zero extra DRAM state. Passing `--draft-steps N` locks a fixed draft length.

#### DFlash2 Parallel Block-Diffusion Drafting

Passing `--dflash2` loads a 5-layer parallel block-diffusion drafter (`runtime_mlx/qwen4/dflash2.py`). Target passes capture five intermediate hyper-connection hidden states (`layers 20, 24, 28, 32, 36`). The drafter keeps a bounded `2048`-token sliding-window ring KV cache (`<= 10.6 MB` at 256K). Candidate generation scores the `131,348`-row shortlist (`11` buckets) by default. Selector codebooks quantise to `Q4` (`72 MB`) under 28 GiB RAM. Macs with 28 GiB or more use `Q8` (`135 MB`). Each cycle proposes up to seven tokens in one parallel pass using grouped convolutions and a bilinear selector. Short 5-to-11-token prompt-lookup suffixes gate on slot-zero selector probability. In automatic mode, selector confidence truncates the verified prefix (`2` to `7` tokens) using whole-RAM or split-specific verify cost profiles. Greedy verification matches the target model. Sampled runs align proposal `top_p` and `top_k` support and verify with lossless Leviathan rejection sampling.

#### Split-MoE and N-Gram Table Streaming

Cold routed experts stream from read-only files into a 2-slot reusable staging ring. The default host LRU cache is `0 MiB`.

When `--gpu-expert-cache-mb` is positive, `SplitExpertsMLX` allocates a per-layer dynamic GPU LRU expert pool across all 40 layers. After prefill, `common/kkt_quota.py` reallocates per-layer cache budgets via Lagrange KKT multipliers toward high-miss layers. Initial GPU seeding and quota resizing read via `F_NOCACHE` descriptors so GPU experts never duplicate in OS cache. Multi-expert decode misses read through the 8-worker C11 priority `pread` pool (`common/pread_pool.py`). Under memory pressure, Exclusive Dual-FD routes warm Rank-2 experts through cached descriptors while bypassing Rank-3 experts. When storage latency exceeds 0.5 ms, an online rank-32 bilinear predictor (`common/lookahead.py`) prefetches next-layer cold misses. Pebbled prefill groups up to 2,048 tokens per MoE pass to halve cold reads. In-place MLX buffer donation overwrites evicted slots without copying full layer buffers. Setting the budget to `0` allocates zero dynamic GPU cache memory.

The compact n-gram table maps `ple_ngram.bin` into read-only `mmap` for zero-syscall bucket gathers. A background worker prefetches Layer 1 n-gram lookups during decode. Chunked prefill computes the next chunk's n-gram rows one chunk ahead.

#### Zero-Sync `SympQ-E8` Live KV Compression (`qwen4/live_kv.py`)

When pending `q8_0` KV exceeds 88% of the Metal working set, QSA and MTP migrate to `Qwen4SympQE8Layer`. Force this mode with `LAMQ_QWEN4_LIVE_KV=e8`. Past keys and values compress via Sink-32 exact FP8, Symplectic-Dual KLT, and 4-lane `E_8` 9-bit tANS (`common/kv_tans.py`, `~1.84x` vs `q8_0`). Decode runs a zero-CPU-sync 4160-slot GPU LRU probe and fused transform-space 8:1 GQA split-K attention kernel.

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
- **Zero-serial spine and head codecs (`common/weight_codecs.py`, `repack.py`):** Runs `lm6` spine and MTP matrices with zero-spill `T`-outer FP32 fused `LM6` and `16`-weight `BF12-Exact` router GEMV. Prunes `lm_head` with single-pass `B=1..8` `Cert5p1` bounds.
- **C11 priority arena ring and online lookahead (`_arena_ring.c`, `arena_ring.py`, `lookahead.py`):** Manages zero-copy slot admission, an 8-worker priority `pread` pool, and stall-weighted per-layer quotas. Runs per-token calibrated C11 rank-32 lookahead with disk-cached router SVDs across all 28 MoE layers.
- **Split deduplicated MoE decode (`metal_kernels.py`):** Splits resident and pending deduplicated routes across `T=1..12` so GPU compute overlaps pending SSD reads. Uses dedicated `rtr1p75` and 3-weight `128 KiB` lookup kernels across all seven trellis rates.
- **In-place DSA KV donation and GDP delta replay:** Transfers append-only DSA KV ownership into verification state while journaling compact rank-3 GDP deltas for `T>=2`. Eliminates KV copy-on-write allocations at long context.
- **Shared-KV MQA and MPP indexer (`metal_kernels.py`, `mpp_kernels.py`):** Shares one KV head across all 16 query heads for `T=1..8`. Uses `mpp::tensor_ops::matmul2d` with bit-shift FP8 E4M3 decoding and tiled FlashIndexer prefill.
- **Zero-sync compressed live KV (`kv_codec.py`, `live_indexer.py`, `live_kv.py`):** Uses an overflow-proof 4096-slot GPU LRU inside compiled attention for `LiveSympQE8KV` and `LiveSchurChol4KV`. Keeps raw FP8 indexer keys through 256K and switches to `LiveSplitPlaneIndexer` at 384K or longer context.
- **Adaptive speculative decoding (`speculative.py`, `_string_automata.c`):** Combines multi-branch SA-IS lookup, mid-tree SA-IS grafting, adaptive draft stopping, mid-flight tail pruning, and opt-in exact tree verification (`LAMQ_M5_TREE_VERIFY=1`).
- **Streaming disk prompt cache (`prompt_cache.py`):** Streams delta-chained DSA KV, GDP states, routing histograms, and compressed live KV via `common/safetensors_stream.py`. Supports deferred background writes and pure-disk zero-RAM mode.

## Tests

Run the full pure-MLX Python test suite with zero PyTorch dependency:

```sh
.venv/bin/pytest
```

This command runs all tests in `tests/unit/`, `tests/server/`, `tests/qwen4/`, `tests/mistral5/`, and `tests/legacy/`. `tests/unit/test_chat_browser.py` skips automatically unless Playwright is installed.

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
