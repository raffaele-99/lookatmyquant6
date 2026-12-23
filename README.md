<p align="center">
  <img src="docs/assets/lamq6.svg" width="320" alt="LamQ6">
</p>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="docs/assets/benchmarks-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.png">
  <img src="docs/assets/benchmarks.png" alt="LamQ6 vs upstream on M6 with Qwen4-35B-A3B 11.8 GB. At 256K, LamQ6 prefilled 12.15× faster. LamQ6 decoded 50.83 tokens/s at 256K. The upstream run crashed during decode.">
</picture>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-mistral5-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="docs/assets/benchmarks-mistral5-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-mistral5-dark.png">
  <img src="docs/assets/benchmarks-mistral5.png" alt="LamQ6 vs upstream on M6 with Mistral 5 Nano 10.8 GB split (24 GB quant). At 16K, LamQ6 decoded 24.39× faster and prefilled 1.91× faster, scaling to 256K at 14.40 tokens/s.">
</picture>

## LamQ6

**LamQ6** is a specialised fork of [ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant).

It focuses solely on optimising Qwen4's performance on a baseline M6.

> [!NOTE]
> If you want pure speed and don't care about quality, you shouldn't use this fork.
>
> This is because I don't push changes that degrade LamQ6's Top-K adherence. This keeps output quality identical to upstream, but leaves considerable speed gains on the table.

## Performance

Detailed performance numbers are in [Benchmarks](docs/benchmarks.md).

## Offloading

Since these memory-saving methods rely on SSD offloading, I would recommend running everything off of an external SSD to prevent wearing down your internal drive. An external drive is easier to replace than an internal one.

> [!TIP]
> If you connect over Thunderbolt 4, there should not be any speed decrease. 

---

## Install

No dependencies.

```sh
git clone https://github.com/raffaele-99/lookatmyquant6.git
cd lookatmyquant6
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

*(Standard `pip install -e .` works too.)*

---

## Usage 

Installation carries a `lamq6` binary. You can use this to both generate locally and to serve a model over HTTP.

Some things:
- You'll need to pick a model. Valid `<model>` strings are listed [upstream](https://github.com/ShinMegamiBoson/lookatmyquant).
- By default, the binary will check your Mac's hardware to auto-adjust some settings at runtime.
  - See [CLI & Python API](docs/cli.md#hardware-aware-defaults) for all defaults and options.
- You can also install the optional [macOS menu bar app](#macos-menu-bar-app) to manage the server outside of the CLI.

### Generating 

You can generate directly in the CLI:

```sh
lamq6 generate <model> -p "What is 17 times 23? Show all reasoning steps."
```


### Serving

The CLI offers a server with both OpenAI and Anthropic endpoints.

```sh
lamq6 serve <model>
```

You can enable prompt caching by passing your desired cache location. 

```sh
lamq6 serve <model> --prompt-cache-dir /path/to/prompt-cache
```

**I strongly recommend doing this**. You will lose a lot of performance without prompt caching. 


### macOS Menu Bar App

After installing the CLI, you can build and install the native macOS menu bar app (`LookAtMyQuant-6.app`) with:

```sh
lamq6 app --build --install
```

See [macOS App & Service](docs/macos-app.md) for further details.


### Python API

```python
from runtime_mlx import Runtime

rt = Runtime.load("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB")
for chunk in rt.stream("Solve 3x + 4y = 31 and 5x - 2y = 17.", max_tokens=1536):
    print(chunk.text, end="", flush=True)
```

---

## Documentation

Upstream had a lot of technical documentation inside the README. I've not followed that choice.

| Guide | What it covers |
|---|---|
| [CLI & Python API](docs/cli.md) | `lamq6` subcommands, hardware defaults, environment variables, and Python API |
| [HTTP Server (`lamq6 serve`)](docs/server.md) | OpenAI/Anthropic/Responses endpoints, external SSD setup, streaming disk prompt cache, options, and security |
| [macOS App & Service](docs/macos-app.md) | `LookAtMyQuant-6.app` menu bar UI, onboarding, Start on Login, and `lamq6 service` |
| [Qwen4-35B-A3B](docs/qwen4-35b-a3b.md) | Checkpoints, companion packages, KV memory budgets, and usage |
| [Mistral 5 Nano (95B-A7B)](docs/mistral5-nano.md) | NemoChonk-Nano checkpoints, streaming presets, MTP, vision, and KV budgets |
| [Benchmarks](docs/benchmarks.md) | Apple M6 `lamq6` speed, Alibaba API accuracy, and peak RAM across 4K to 256K |
| [Architecture & Tests](docs/architecture.md) | Repository layout, MLX engine internals, test commands, and upstream credits |

---

## Upstream & License

Forked from [ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant) under the [MIT License](LICENSE). Research papers and published checkpoints live at [lookatmyquant.com](https://lookatmyquant.com/) and [Hugging Face (`shinmegamiboson`)](https://huggingface.co/shinmegamiboson).
