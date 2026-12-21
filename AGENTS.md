# Agent Instructions (`LookAtMyQuant-6` / `lamq6`)

## Repository Scope

This repository is `LookAtMyQuant-6` (`lamq6`), an Apple Silicon MLX fork of `ShinMegamiBoson/lookatmyquant`.

- Focus on Apple Silicon MLX performance, memory efficiency, and native macOS usability for `Qwen4-35B-A3B` and `Mistral 5 Nano` (`NemoChonk-Nano-95B-A7B`).
- Keep `lamq6` as the sole CLI entry point in `pyproject.toml`.
- Keep the repository pure Apple Silicon MLX with zero PyTorch or CUDA runtime dependencies.
- Keep `macos/` zero-dependency Swift 6 with `prompt_cache_dir` defaulting to off and zero personal paths.
- Keep `upstream/main` tracking upstream. Land fork work on `main` or feature branches.

## Documentation Architecture

Keep `README.md` concise. README is **purely:** overview, performance summary, install, minimal usage, docs index, and license.

Do not move technical references, flag lists, or benchmark tables into `README.md`.

Each documentation topic has one canonical file under `docs/`. Link to the canonical section instead of repeating content across files:

- `docs/cli.md`: Subcommands, hardware-aware defaults, shared CLI options, environment variables, and Python API.
- `docs/server.md`: `lamq6 serve`, external SSD procedure, HTTP endpoints, disk prompt cache behaviour, server-only options, and security.
- `docs/macos-app.md`: Native macOS menu bar app (`LookAtMyQuant-6.app`), `lamq6 service` LaunchAgent CLI, onboarding, storage safety, and telemetry endpoints.
- `docs/qwen4-35b-a3b.md`: Qwen4 model specifications, checkpoints, companion packages, and KV cache memory budgets.
- `docs/mistral5-nano.md`: Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`) specifications, checkpoints, streaming presets, companions, and KV budgets.
- `docs/benchmarks.md`: Measured throughput, numerical parity, and upstream accuracy baselines (always include exact commit hashes).
- `docs/architecture.md`: Repository layout, MLX engine internals, test commands, and upstream credits.

### Scope Boundaries

- Document Apple Silicon MLX, `Qwen4-35B-A3B`, `Mistral 5 Nano`, and native macOS tooling only.
- Do not add documentation for CUDA, NVIDIA GPUs, Modal jobs, GGUF, or legacy upstream models.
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
- Do not repeat context qualifiers in every intro or heading.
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

- Maintain a strict package DAG: `runtime_mlx/common/` -> `qwen4/`, `mistral5/`, `server/`, and `legacy/`.
- Place model-agnostic Apple Silicon MLX primitives in `runtime_mlx/common/`.
- Keep `runtime_mlx/qwen4/` and `runtime_mlx/mistral5/` independent of each other and of `runtime_mlx/legacy/`. Importing either must load zero legacy modules.
- Keep `runtime_mlx/server/` split into focused modules with flat control flow.
- Keep `macos/` Swift sources split into small, focused views and extensions with zero third-party packages.

### Keep Docs in Sync

- When a code change alters flags, defaults, environment variables, modules, or kernels, update the canonical doc immediately.
- Do not leak personal filesystem paths (`/Users/...`, personal volume names) into tracked files.

## Verification Checklist

### Python MLX Tests (No PyTorch in `.venv`)

Run the full test suite after Python code changes:

```sh
.venv/bin/pytest
```

### Native macOS App Tests and Packaging

Run Swift tests and rebuild the signed app bundle after `macos/` or shared config changes:

```sh
cd macos && swift test && bash build_app.sh
codesign --verify --deep --strict macos/dist/LookAtMyQuant-6.app
```

### Documentation Audit

Verify these conditions after any documentation edit:

- Zero broken relative links or heading anchors across `README.md`, `AGENTS.md`, and `docs/`.
- Zero prose sentences over 20 words or containing semicolons.
- Zero prose sentences inside Markdown table cells.
- Zero duplicate explanations across `docs/`.
- Zero personal filesystem paths in tracked files.
