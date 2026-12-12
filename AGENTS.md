# Agent Instructions (`LookAtMyQuant-6` / `lamq6`)

## Repository Scope

This repository is `LookAtMyQuant-6` (`lamq6`), a fork of `ShinMegamiBoson/lookatmyquant`.

- Focus on Apple Silicon MLX performance and memory efficiency for `Qwen4-35B-A3B`.
- Keep `lamq6` as the primary CLI entry point (`lamq` remains a compatibility alias in `pyproject.toml`).
- Do not delete `runtime_cuda/`. `runtime_mlx/` imports shared pure-Python codec and CLI metadata from it.
- Keep `main` tracking upstream. Place fork work on the active fork branch.

## Documentation Architecture

Keep `README.md` concise. README is **purely:** overview, performance summary, install, minimal usage, docs index, and license.

Do not move technical references, flag lists, or benchmark tables into `README.md`.

Each documentation topic has one canonical file under `docs/`. Link to the canonical section instead of repeating content across files:

- `docs/cli.md`: Subcommands, hardware-aware defaults, shared CLI options, environment variables, and Python API.
- `docs/server.md`: `lamq6 serve`, external SSD procedure, HTTP endpoints, disk prompt cache behaviour, server-only options, and security.
- `docs/qwen4-35b-a3b.md`: Model specifications, checkpoints, companion packages, and KV cache memory budgets.
- `docs/benchmarks.md`: Measured throughput, numerical parity, and upstream accuracy baselines (always include exact commit hashes).
- `docs/architecture.md`: Repository layout, MLX engine internals, test commands, and upstream credits.

### Scope Boundaries

- Document Apple Silicon MLX and `Qwen4-35B-A3B` only.
- Do not add documentation for CUDA, NVIDIA GPUs, Modal jobs, GGUF, or legacy upstream models (Inkling, Qwen3.5, Qwen3.8, Sentinel, Sovereign).
- Preserve user-edited prose and `[!NOTE]` callouts unless asked to modify them.

## Documentation Style (ASD-STE100)

Write all technical documentation in ASD-STE100 style.

### Sentence Discipline

- Keep every prose sentence at or under 20 words.
- Express one technical fact per sentence.
- Do not use semicolons or em-dash prose chains. Split compound thoughts into separate sentences or bullet points.
- Do not pack multiple clauses or lists inside parentheses mid-sentence. Move them to a sub-list or table.
- Use active voice and plain verbs. Use imperative mood for procedures and simple present tense for specifications.

### Tone and Terminology

- Avoid marketing adjectives and AI-diary phrasing (`virtually`, `seamlessly`, `dramatically`, `sweet spot`, `flagship`, `bloat`, `out of the box`).
- Use plain reference headings (`Overview`, `Endpoints`, `Tests`) instead of changelog-style headlines.
- Do not repeat context qualifiers (`running packed Qwen4-35B-A3B checkpoints on Apple Silicon MLX`) in every intro or heading.
- Use British spelling in prose (`optimisations`, `quantisation`, `behaviour`, `materialising`). Keep American spelling inside code identifiers and upstream proper nouns.
- Use consistent terms across all docs: `unified memory` (or `RAM`), `disk prompt cache`, `n-gram table`, and `MTP`.

### Tables vs. Lists

- Never put prose sentences inside Markdown tables.
- Use tables only for numeric data, key/value specifications, or side-by-side comparison matrices with short cells.
- Use grouped subsections and bullet lists for CLI flags, environment variables, HTTP endpoints, repository layouts, and credits.

## Engineering Conventions

### Defaults Over Flag Sprawl

- Build hardware-aware settings into the binary instead of documenting long CLI commands.
- Keep flags opt-in only when they choose user storage paths (`--prompt-cache-dir`) or expose extra surfaces (`--ui`).
- Never default large caches or temporary files to the internal SSD without explicit user configuration.

### Modularity and Reusability

- Avoid growing monolithic files such as `runtime_mlx/qwen4/model.py`.
- Extract general-purpose Apple Silicon MLX primitives into shared modules so future models inherit them cleanly.
- Examples include streaming `.safetensors` I/O, load-time native MLX Q8 repacking, sparse top-K speculative verification, and shared Metal kernels.

### Keep Docs in Sync

- When a code change alters flags, defaults, environment variables, modules, or kernels, update the canonical doc immediately.
- Do not leak personal filesystem paths (`/Users/...`, personal volume names) into tracked files.

## Verification Checklist

### MLX Tests (No PyTorch in `.venv`)

Run these suites after code changes:

```sh
.venv/bin/pytest runtime_mlx/test_server.py runtime_mlx/test_periodic_moe_cache.py runtime_mlx/test_cli_cuda.py
.venv/bin/pytest -k "not vision_projector" \
    tests/test_qwen4_chat_benchmark_cli.py \
    tests/test_qwen4_mtp_cli.py \
    tests/test_qwen4_mtp_defaults.py \
    tests/test_qwen4_table_cli.py \
    tests/test_qwen4_vision_variants.py
```

Do not run standalone verification scripts (`runtime_mlx/test_core.py`, `runtime_mlx/test_trellis.py`) via `pytest`.

### Documentation Audit

Verify these conditions after any documentation edit:

- Zero broken relative links or heading anchors across `README.md` and `docs/`.
- Zero prose sentences over 20 words or containing semicolons.
- Zero prose sentences inside Markdown table cells.
- Zero duplicate explanations across `docs/`.
- Zero personal filesystem paths in tracked files.
