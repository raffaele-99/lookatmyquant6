# Architecture, Engine Internals, and Tests

## Repository Layout

### Project Files

- `AGENTS.md` defines repository scope, ASD-STE100 documentation rules, and engineering conventions.
- `LICENSE` contains the MIT licence.
- `README.md` provides the overview, installation steps, and documentation index.
- `pyproject.toml` defines package metadata, the `lamq6` CLI entry point, and development tools.
- `benchmarks/` contains speed, memory, and accuracy [benchmarks](benchmarks.md).
- `docs/` contains the technical guides.
- `macos/` contains the native Swift 6 [menu bar app](macos-app.md) and bundle packager.
- `runtime_mlx/` contains the Apple Silicon MLX runtime.
- `tests/` contains Python tests.

### Runtime Modules

- `cli.py` and `cli_args.py` define the [CLI](cli.md) and shared argument builders.
- `runtime.py` implements the [Python API](cli.md#python-api).
- `catalog.py` and `model_config.py` select checkpoints and model defaults for each Mac.
- `service.py` handles LaunchAgents and app startup.
- `tailscale.py` reads and updates Tailscale Serve state.
- `lamq.py` and `vision_common.py` provide trellis and vision utilities.

### Runtime Packages

- `runtime_mlx/common/` provides shared Metal kernels, `Fiber128-Triple` stages, codecs, priority reads, quotas, and speculative helpers.
  Its `sysmem.py` module reads host RAM, swap, and macOS memory pressure.
  Its `native_metal/` subpackage wraps MLX allocations zero-copy into native Objective-C++ and Metal 4 engines.
- `runtime_mlx/qwen4/` implements Qwen4 layers, split MoE, vision, and drafters.
  It also handles `SympQ-E8` live KV and the disk prompt cache.
  Its `native/` subpackage runs pure Metal 4 decode without MLX dispatch.
- `runtime_mlx/mistral5/` implements Mistral 5 Nano layers, Metal kernels, the Tekken tokeniser, speculative drafting, and vision.
  It also handles spine repacking and KV codecs.
  Its `native/` subpackage runs pure Metal 4 target and MTP decode.
- `runtime_mlx/glimmer/` implements [Muse Glimmer 1.5](muse-glimmer-1.5.md) text layers, hybrid KV cache, repacking, and disk prompt cache.
  Its `native/` subpackage runs Metal 4 decode, INT8 NAX prefill, and DFlash-2 drafting.
- `runtime_mlx/server/` provides HTTP inference, telemetry, and model management.
- `runtime_mlx/legacy/` isolates compatibility backends from the three model packages.

### HTTP Server

The modules in `runtime_mlx/server/` implement the [HTTP endpoints](server.md#endpoints).

- `app.py` binds the listener before loading the model and tracks telemetry in `ServerState`.
- `engine.py` prepares requests and coordinates inference.
- `handlers.py` checks hosts, origins, and authentication before dispatching requests.
- `protocols.py` translates requests and responses between API formats.
- `parsers.py` separates model output into reasoning, text, and tool calls.
- `sse.py` streams inference results as server-sent events through a decoupled writer queue.
- `profiles.py` persists and applies [saved server profiles](server.md#saved-profiles).
- `management.py` manages live `RuntimeSettings`, the model catalogue, and vision capability reporting.
  Its `ModelLifecycleManager` coordinates model loading, switching, and unloading.

### Test Suites

- `tests/unit/` covers CLI commands, shared MLX primitives, system memory, inference APIs, and service configuration.
- `tests/server/` covers management requests, model lifecycle, Tailscale forwarding, and host and origin checks.
- `tests/qwen4/` covers synthetic MLX Qwen4 checkpoints, MTP, n-gram table selection, vision, and periodic MoE.
- `tests/mistral5/` covers kernels, MPP prefill, compiled decode, repacking, speculative decoding, and server integration.
- `tests/glimmer/` covers Muse Glimmer 1.5 parity, Metal 4 kernels, repacking, CLI wiring, and server routing.
- `tests/legacy/` checks compatibility with earlier MLX backends.

## Engine Internals

The `Qwen4-35B-A3B` engine in `runtime_mlx/qwen4/` imports only shared primitives from `runtime_mlx/common/`. Importing `runtime_mlx.qwen4` loads zero modules from `runtime_mlx.legacy`. Environment variable toggles live in [CLI Reference](cli.md#environment-variables).

### Load-Time Optimisations

- `qwen4/mapped_moe.py` maps immutable `rtr2`, `rtr3`, and `rtr4` MoE slabs directly from the original safetensors files.
- Clean read-only `mmap` skips materialising 10.22 GB of expert weights in dirty MLX memory.
  This cuts model load time below 2 s.
- `DenseStage` and `UnifiedMoESide` concatenate weight tensors on MLX directly without CPU NumPy copies.
- Dense layers marked for repacking skip temporary `DenseStage` construction at load time.
- Pure-NumPy sign decoding removes intermediate array round-trips during expert loading.
- Optional `weight_overlay` manifests in `qwen4/swift_overlay.py` validate, merge, and materialise per-layer BF16 overrides at load time. See [Swift-Qwen4 BF16 Attention Overlay](qwen4-35b-a3b.md#swift-qwen4-bf16-attention-overlay).

### Decode Path

#### Native MLX Q8 Dense Repacking and Exact BF16 Fusions

At load time, the runtime repacks dense projections into native MLX 5-bit `Q5_G64` layers by default.
Hyper-connection projections and native MTP steering layers repack into native MLX 6-bit `Q6_G64` layers.

##### Repacked Layers

- Hyper-connection projections and native MTP layers (`Q6`)
- Shared experts and `ple.key_proj` (`Q5`)
- Gated DeltaNet `qkv+z` and `out_proj` (`Q5`)
- Full-attention `q_proj` and `o_proj` (`Q5`)

##### Exact BF16 Fusions

- `in_proj_a` and `in_proj_b` fuse into one `in_proj_ab` projection across all 30 GDN layers.
- Dense BF16 `in_proj_qkv` and `in_proj_z` overlays fuse into one projection across all 30 GDN layers.
- `k_proj`, `v_proj`, and `index_qk_proj` fuse into one projection across all 10 full-attention layers and native MTP.
- Final-layer hyper-connection combine fuses with `final_mixer.hc_norm`.

`lm_head` remains in unpadded `DenseStage` by default.

#### Unpadded Small-Batch Matmuls

Dense linear stages skip `T=2..8` to `16` padding during MTP verification.

#### Fused Metal Decode Kernels

Dedicated Metal kernels implement the following decode operations.

- BF16-native Gated DeltaNet recurrence kernels with V-head barrier skip, tree register-stack verification, and lazy rollback
- Single-barrier SwiGLU fused with WHT-512 using SIMD register shuffles
- Cross-layer hyper-connection combine plus group-2048 RMSNorm
- WHT-2048 and multi-sign WHT-2048 transforms
- Exact FP32 256-expert MoE router GEMV reading BF16 weights directly (`-41.9 MB`) and parallel top-8 softmax for `T=1..8`
- Lossless `BF12-Exact` packing on `--swift` BF16 attention projections (`-640 MB`, bit-exact)
- Fused FP32 QSA indexer scorer with 8-bit Metal 4 NAX screening and exact BF16 top-512 rescoring

#### Native Metal 4 Decode Engine

The `qwen4/native/` package compiles a cached Objective-C++ library and Metal 4 binary archive on first run.
It wraps MLX weight and KV buffers zero-copy with zero extra weight memory.
Clean-mapped MoE safetensors files share a dedicated Metal 4 file residency set across decode and prefill queues.
`LamqMtl4Pass` uses concurrent Metal 4 encoding with explicit barriers across all 40 layers.
Whole checkpoints encode all layers, `Cert4p1`-pruned `lm_head`, and GPU top-K or Leviathan sampling into one command buffer.
Verification supports up to 16 tokens per batch with full-head fallback and zero-copy clean-mmap GPU embeddings.
Double-buffered Metal 4 NAX `BN=32` kernels and paired `Q5` tiles accelerate dense projections and `Cert4p1` tail filtering.
Deferred GDN history replay, parallel gate prep, and four-row recurrence reduce repeated accepted-prefix work during speculative verification.
Split checkpoints use an adaptive 41-command-buffer or 81-command-buffer schedule across both uncached and GPU-LRU modes.
Cold expert reads dispatch through `mmap` or the C11 `pread` pool directly from C++.
Sparse QSA attention, native MTP, and `DFlash2` drafting execute natively inside the same engine.
Disable this path with `LAMQ_DISABLE_NATIVE_METAL=1`.

#### MoE Multi-Weight Lookup Tables and Occupancy

MoE `GU` and `DN` projections use `Fiber128-Triple` tables (`rtr2_g3`, `rtr3_g3`) and periodic multi-weight decode with FP32 accumulation. On M5 and M6, grouped MoE `GU` projections with at least 2,048 columns run 16 simdgroups per threadgroup. Other integer and periodic trellis packs launch up to 32 simdgroups per threadgroup. Cold routed experts unpack bit-packed input signs on GPU via `rht512_bits_kernel`.

#### Draft Vocabulary Pruning, Sparse Verification, and Embed Reuse

During MTP drafting, `DenseStage.matmul_rotated_f16_prefix` scores only the first `N` frequency buckets. The default `N = 10` covers `65,812` rows (~90 MB read instead of ~385 MB). On M5 and M6, full `lm_head` passes run 32 simdgroups per threadgroup. They launch 320 threadgroups for `T=1..6` and 640 threadgroups for `T>=7`.

Target verification scores the full 248,320-token vocabulary. Sampling verification uses sparse top-K or exact draft-subset rejection sampling.

Whole checkpoints cache draft-vocabulary BF16 embeddings on GPU (`257 MiB` at `N = 10`) to remove per-step host syncs. Streamed BF16 embeddings read via `mmap` with a 4 MiB row cache on 24 GB Macs. Above 32K tokens, MTP materialises KV data, scales, and biases between steps so MLX donates buffers in-place. On 24 GB Macs at 64K or longer context, decode caps the MLX buffer cache at `256 MiB`.

#### Speculative Prompt Lookup, Dinkelbach MTP, and Resident Tree Verification

`PromptLookup` indexes exact 12-token suffixes and bounded 8-token and 5-token tables within 3 MiB. Long matches propose directly with zero MTP compute. After two full 7-token matches, copy streaks ramp proposal lengths to 11 and 15 tokens. Multi-branch lookup (`propose_multi`) and mid-tree grafting (`propose_graft`) verify candidate spans on step-zero MTP probabilities. Sampled runs gate deterministic lookup proposals strictly on probability thresholds and verify with exact Leviathan rejection sampling.

In automatic mode (`--draft-steps` omitted), `DinkelbachStoppingPolicy` accounts for per-token marginal verification costs and drafter confidence.
At 64K or longer context, MTP expands its shortlist with rare prompt tokens while preserving exact Leviathan verification.
This trims low-yield verification rows while preserving exact Leviathan acceptance.
Depth adapts dynamically on whole packs and splits.
On whole greedy runs, `LAMQ_QWEN4_TREE_VERIFY=1` enables DFS tree verification across all 30 GDN, 1 PLE, and 10 QSA layers. It supports 2-branch Lookup-MTP hedge trees and depth-1 sibling forks with zero extra DRAM state.

#### DFlash2 Parallel Block-Diffusion Drafting

The [DFlash2 drafter](qwen4-35b-a3b.md#dflash2-drafter) uses hidden states from layers 20, 24, 28, 32, and 36.
Each cycle proposes up to seven tokens in one parallel pass using grouped convolutions and a bilinear selector.
Short 5-to-11-token prompt-lookup suffixes depend on the first selector probability.
Selector confidence limits the verified prefix to two to seven tokens in automatic mode.
The runtime uses separate cost profiles for whole and split checkpoints.
Greedy verification matches the target model.
Sampled runs align proposal `top_p` and `top_k` support and verify with lossless Leviathan rejection sampling.
See [Speculative Drafting](cli.md#speculative-drafting) for selector precision and vocabulary defaults.

#### Split-MoE and N-Gram Table Streaming

Cold routed experts stream from read-only files into a 2-slot reusable staging ring. The default host LRU cache is `0 MiB`.

When `--gpu-expert-cache-mb` is positive, `SplitExpertsMLX` allocates a per-layer dynamic GPU LRU expert pool across all 40 layers. After prefill, `common/kkt_quota.py` reallocates per-layer cache budgets via Lagrange KKT multipliers toward high-miss layers. Initial GPU seeding and quota resizing read via `F_NOCACHE` descriptors so GPU experts never duplicate in OS cache. Multi-expert decode misses read through the 8-worker C11 priority `pread` pool (`common/pread_pool.py`). Under memory pressure, Exclusive Dual-FD routes warm Rank-2 experts through cached descriptors while bypassing Rank-3 experts. When storage latency exceeds 0.5 ms, an online rank-32 bilinear predictor (`common/lookahead.py`) prefetches next-layer cold misses. Pebbled prefill groups up to 2,048 tokens per MoE pass to halve cold reads. In-place MLX buffer donation overwrites evicted slots without copying full layer buffers. Setting the budget to `0` allocates zero dynamic GPU cache memory.

The compact n-gram table maps hot buckets in `ple_ngram.bin` into read-only `mmap` with random-access hints.
Small decode lookups split across worker threads at queue depth 16 to overlap page faults.
During prefill batches, large cold tail buckets stream across worker threads via `F_NOCACHE` `pread` calls.
This keeps unified memory flat at long context without polluting the OS page cache.
During native Metal 4 decode, Layer 0 executes in parallel with Layer 1 n-gram lookups via chained command buffers.
MTP and `DFlash2` runs prefetch per-token n-gram rows on a background worker during drafting and sync.
Chunked and pebbled split prefill compute the next chunk's n-gram rows ahead of Layer 1.

#### Zero-Sync `SympQ-E8` Live KV Compression (`qwen4/live_kv.py`)

QSA and MTP switch to `Qwen4SympQE8Layer` at the [Qwen4 memory threshold](qwen4-35b-a3b.md#memory-requirements).
The codec combines Sink-32 exact FP8, Symplectic-Dual KLT, and four-lane `E_8` 9-bit tANS.
Decode uses a 4,160-slot GPU LRU probe and a fused transform-space 8:1 GQA split-K attention kernel.

### Prefill and Long-Context Path

#### Dynamic-T Metal GDN Prefill

GDN prefill uses time-tiled pre-convolution and chunkwise WY-representation Metal 4 Neural Accelerator kernels on M5 and M6.
The `C=32` chunk kernels run FP16 `matmul2d` passes with persistent FP32 state.
Other Apple Silicon GPUs use 8-row tiled Metal recurrence kernels.

#### Neural Accelerator (MPP) MoE Prefill

Prefill uses the following optimisations on Apple M5 and M6 GPUs.

- Prefill chunking up to `2048` interior tokens based on available Metal working set
- Two-launch `K=64` NAX Q8 hyper-connection kernels with coalesced `h_norm` reads and zero `[T, 8192]` buffer
- Fused multi-wave MoE gather-reduction, shared-expert add, four-stream hyper-connection combine, and group-2048 RMSNorm
- Shared sorted expert offsets between `GU` and `DN`
- Hybrid L1 lookup tables inside `dec_mpp` using 8 KiB scalar tables for `rtr1`, `rtr3`, and narrow `rtr2`
- Streamed 128-expert MPP GEMM waves for split checkpoints across a transient 2-slot staging ring
- Per-layer evaluation under tight 24 GB headroom to keep 256K prefill out of swap

#### Fused Sparse-Gather QSA SDPA and Indexer Scoring

Dedicated Metal kernels compute sparse-gather online-softmax attention on `bf16`, `q8_0`, and `q4_0` KV caches.
- On M5 and M6, prefill runs a `BQ=2` block-union NAX sparse SDPA kernel with 128-byte KV loads.
- Decode and verification use the scalar FP32-weighted kernel, with 8-way split-K reduction for `T<=8`.
- On M5 and M6, a Metal 4 NAX indexer scores 64-group tiles and fuses block maxima in registers.
- At 64K to 256K, `qwen4/qsa_prefill.py` selects exact top-512 groups from block maxima in threadgroup memory.
- Long-context prefill stages fresh KV allocation in 32K steps and flushes per-layer buffers during cache growth.

#### Group Selection Scaling

`score_tile` scales down to `4` so temporary buffers stay at or below 16 MiB up to 1M context. Wide multi-query tiles fuse block maxima into the scorer and rank candidates with `common/topk.py`.

### Streaming Disk Prompt Cache

In pure-disk mode (`--prompt-cache 0`), `Qwen4PromptCache` streams `.safetensors` files one tensor at a time. Tensors transfer directly between disk and live target, MTP, and `DFlash2` cache buffers without materialising full snapshot copies.

### Mistral 5 Nano Engine Internals

`runtime_mlx/mistral5/` imports only shared primitives from `runtime_mlx/common/`. Importing `runtime_mlx.mistral5` loads zero `qwen4` or `legacy` modules.

#### Compiled Decode and Prefill

- Past 2K, sparse decode keeps GDP, MoE, DSA, and pinned MTP layers compiled through 256K tokens.
- Under `24gb_mac`, the top seven high-entropy MoE layers, `mtp_rtr2`, and 32,768 hot embeddings map via read-only `mmap`.
  Metal 4 wraps those clean file pages zero-copy in a dedicated file residency set without adding dirty memory.
  The remaining 21 MoE layers share a 4.45 GB L1 arena that trims smoothly to 3.69 GB at 256K.
  After each streamed non-mmap layer read, `msync(..., MS_INVALIDATE)` reclaims APFS page-cache leaks immediately.
  Long prefill releases native file residency and caps MLX wired memory at 10.0 GB to prevent swap-outs at 256K.
- `_layers_pebble` streams 512-token activation slabs across 16,384-token windows, or 32,768-token windows at 32K to 64K on MPP.
  A persistent per-window packed workspace avoids transient buffer churn across all 28 MoE layers.
  A FIFO staging ring (`_PrefillRing`) caps unbound eager reads at three batches and prunes unrouted experts upon binding.
  Prefill hoists `BF12-Exact` dequantisation once per layer, compiles GDP decay and beta ops, and scopes `mx.eval`.
- On M5 and M6 MPP, `repack.py` repacks `lm6` spine and MTP matrices to native MLX `Q6_G64`.
  This removes four-seed Hadamard rotations during prefill and reduces native `kv_only_step` latency to 0.3 ms.
  Non-MPP Macs retain zero-bloat fused FP32 `LM6`, and router GEMV uses 4-simdgroup `BF12-Exact` blocks.
  Single-pass `Cert5p1` bounds prune `lm_head` for `B=1..8`.
- On M5 and M6, mixed MoE prefill pre-rotates token latents once per window and groups buckets by rate.
  Default permutation combine uses direct packed output writes, an 8 MiB SLC-pinned batch budget, and depth-2 asynchronous evaluation.
  High-occupancy buckets use asymmetric `32×256` NAX tiles and a single-barrier vectorised 4096-point Hadamard transform.
  In 32K windows, experts with at least 768 tokens unpack once through an 8 KiB SRAM table into FP16 matmuls.
  Zero-copy strided `bfloat4` convolution and `bfloat4` residual writes remove intermediate prefill buffer copies.
- `_arena_ring.c` and `arena_ring.py` manage zero-copy slot admission, eight priority `pread` workers, and stall-weighted layer quotas.
  Priority-0 cold misses coalesce adjacent file runs via `preadv`, and Priority-1 reads sort by offset with `F_RDADVISE` hints.
  `lookahead.py` uses disk-cached router SVDs for rank-32 lookahead across all 28 MoE layers.
- `metal_kernels.py` separates resident and pending routes for `T=1..12` to overlap GPU work with SSD reads.
  Dedicated `rtr1p75` and three-weight 128 KiB lookup kernels cover all seven trellis rates.
- `mistral5/native/` compiles a cached Objective-C++ library and Metal 4 binary archive for target and MTP decode.
  The target engine uses a 32-slot Metal 4 ring, command-buffer coalescing, C11 `FastArenaRing`, zero-transpose GDP, and coalesced `Fiber128` MoE decode.
  Direct GPU `HotEmbed` lookups and ping-pong hidden-state buffers remove steady-state MLX evaluation syncs between target and MTP.
  Deduplicated `T=5..8` MoE kernels avoid double expert reads during speculative verification.
  Fused C++ survivor-only sampling and Leviathan verification run over `Cert5p1` outputs tightened by the top `hi5` row.
  Zero-`tg_x` `32×128` NAX8 `LM6` kernels accelerate `T>=7` spine verification alongside fused NAX DSA indexer histograms.
  Wide-K `Q4_G64` kernels unpack into `half4` registers, and NAX8 `Q4_G64` runs for `T>=6`.
  Multi-depth native Metal 4 DFS tree verification supports `max_stack<=4` GDP stacks and asynchronous GDP and DSA path commits.
  The pinned MTP engine shares Target's Metal 4 queue and residency set and supports `mtp_rtr2` and MXFP4 `mtp_stock`.
  It fuses prior KV updates with the next draft step in one command buffer.
  Its `hi5` draft head scores common rows at full width and screens tail rows at `K=1024` before exact continuation.
  Disable this path with `LAMQ_M5_NATIVE_METAL=0`.

#### Verification and KV State

- Verification takes ownership of append-only DSA KV buffers to prevent copy-on-write allocations.
  GDP records compact rank-3 deltas for `T>=2`.
- Prefill appends FP8 KV and indexer tensors in-place via a fused Metal kernel with one batched command-buffer barrier per layer.
- `metal_kernels.py` and `mpp_kernels.py` share one KV head across 16 query heads for `T=1..8`.
  Sparse MQA prefill uses `64×16×128` QK and `16×128×64` PV tiles with FP32 score staging.
  The MPP FlashIndexer engages at 2,560 keys using one threadgroup per key block, cooperative `cT.store`, and 512-token chunks.
- `kv_codec.py`, `live_indexer.py`, and `live_kv.py` use a 4,096-slot GPU LRU for `LiveSympQE8KV` and `LiveSchurChol4KV`.
  The indexer keeps raw FP8 keys through 256K and switches to `LiveSplitPlaneIndexer` at 384K.
- `speculative.py` and `_string_automata.c` combine multi-branch SA-IS lookup with mid-tree grafting.
  Adaptive stopping and early pruning limit draft length.
  See [Speculative Drafting](cli.md#speculative-drafting) for the tree verification switch.
- `prompt_cache.py` streams DSA KV deltas, GDP state, routing histograms, and compressed live KV through `common/safetensors_stream.py`.

### Muse Glimmer 1.5 Prefill

For up to 256 rows, the short STQ path packs rotated activations in NAX lane order.
Each SIMD group decodes PAIR1 weights directly into INT8 registers.
The kernel reuses these weights across multiple 32-row panels.
It stores INT32 dot products for the inverse Hadamard transform.
The MLP combines the gate and up transforms with SwiGLU and the down input rotation.
Larger batches retain the staged weight schedule.

Prefill sessions reuse matching file-backed Metal buffers from the native decoder.
The session retains the weight arrays until it releases these buffers.

## Tests

Run the complete Python test suite from the repository root.

```sh
.venv/bin/pytest
```

Run the Swift tests, rebuild the macOS app, and verify the signature.

```sh
(cd macos && swift test && bash build_app.sh)
codesign --verify --deep --strict macos/dist/LookAtMyQuant-6.app
```

## Credits

Forked from [ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant) under the [MIT License](../LICENSE). Research papers live at [lookatmyquant.com](https://lookatmyquant.com/).

### Ideas from Cary Palmer's Kintsugi

[Kintsugi](https://github.com/professorpalmer/kintsugi-method) informed these server features.

- [Disk prompt cache](server.md#disk-prompt-cache)
- [Stateless tool-loop repetition guard](server.md#generation)
- [Anthropic Messages and OpenAI Responses endpoints](server.md#inference-apis)

### Runtime Speedups from Actual's `aci-cpp`

[In Search of Perfection: aci-cpp vs. llama.cpp](https://actual.inc/blog/in-search-of-perfection) informed these kernel optimisations.

- Fused, chunked Gated DeltaNet prefill (Qwen4 dynamic-T Metal GDN kernels)
- Split-span parallel reduction for attention (Qwen4 8-way split-K QSA SDPA)

### Upstream Contributors

- [Patrick Dugan](https://github.com/patrickdugan) contributed the native upstream engine.
- [Ian B](https://github.com/ifkb99) contributed the upstream Triton runtime.
- [Mark Pesce](https://github.com/mpesce): `lamq serve` prompt caching and chunked prefill
- [Noah Lindner](https://github.com/Octember): Threadgroup-staged trellis tables for Apple Silicon
- [Dmitry (Dee) Kargaev](https://github.com/deeflect): Apple M4 Metal tuning and quantised KV cache
- [Dung Duc Huynh](https://github.com/jellydn): M1 Max Metal threadgroup crash report
- [Max Ng](https://github.com/maxwindiff): M1 threadgroup-safe Metal kernels
