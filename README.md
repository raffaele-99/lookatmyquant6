<p align="center">
  <img src="docs/assets/lamq6.svg" width="320" alt="LamQ6">
</p>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="docs/assets/benchmarks-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.png">
  <img src="docs/assets/benchmarks.png" alt="LamQ6 vs upstream on M6 with Qwen4-35B-A3B 11.8 GB. At 128K, LamQ6 decoded 109.78 tokens/s with MTP. At 256K, LamQ6 prefilled 20.29× faster at 1024.6 tokens/s and decoded 102.07 tokens/s under 7.72 GB physical RAM. The upstream run crashed during decode.">
</picture>

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-mistral5-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="docs/assets/benchmarks-mistral5-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-mistral5-dark.png">
  <img src="docs/assets/benchmarks-mistral5.png" alt="LamQ6 vs upstream on M6 with Mistral 5 Nano 24 GB quant (24gb_mac). At 16K, LamQ6 decoded 61.54× faster with MTP at 9.10 GB unified memory. At 32K, LamQ6 prefilled 1010.0 tokens/s at 9.75 GB unified memory.">
</picture>

## LamQ6

**LamQ6** is a specialised fork of [ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant).

It runs Qwen4-35B-A3B, Mistral 5 Nano, and Muse Glimmer 1.5 on Apple Silicon with MLX.
Use the `lamq6` CLI for local generation and HTTP inference.
The native macOS menu bar app manages the server.

> [!NOTE]
> If you want pure speed and don't care about quality, you shouldn't use this fork.
>
> This is because I don't push changes that degrade LamQ6's Top-K adherence. This keeps output quality identical to upstream, but leaves considerable speed gains on the table.

## Performance

On a 24 GB M6 Mac mini, Qwen4 `11.8 GB` prefills 1025 tokens/s at 256K.
It decodes 102.1 tokens/s at 256K with MTP under 7.72 GB physical RAM.
At 128K, Qwen4 reaches 109.8 tokens/s with MTP under 5.49 GB unified memory.
Mistral 5 Nano prefills 1010 tokens/s at 32K and decodes 60.3 tokens/s at 16K under 10.0 GB RAM.
Muse Glimmer 1.5 prefills 721 tokens/s at 4K and 654 tokens/s at 256K with GPU+ANE offload.
With DFlash-2, Muse Glimmer 1.5 decodes up to 70.7 tokens/s on coding prompts and 48.5 tokens/s at 256K.
See [Benchmarks](docs/benchmarks.md) for measurements and test conditions.

### Offloading

I recommend an [external SSD](docs/server.md#external-ssd-procedure) to reduce internal drive wear during offloading.
An external drive is easier to replace than an internal one.

> [!TIP]
> If you connect over Thunderbolt 4, there should not be any speed decrease.

---

## Install

Use Python 3.10 or later on an Apple Silicon Mac.

```sh
git clone https://github.com/raffaele-99/lookatmyquant6.git
cd lookatmyquant6
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
```

You can also use `python -m pip install -e .` in an active virtual environment.

---

## Usage

Choose a [Qwen4](docs/qwen4-35b-a3b.md#checkpoints), [Mistral 5 Nano](docs/mistral5-nano.md#checkpoints), or [Muse Glimmer 1.5](docs/muse-glimmer-1.5.md#checkpoints) checkpoint.
`lamq6` selects [defaults](docs/cli.md#hardware-aware-defaults) for your Mac.

### Local generation

```sh
MODEL="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"
lamq6 generate "$MODEL" -p "What is 17 times 23? Show all reasoning steps."
```

### HTTP inference

Start the [OpenAI and Anthropic endpoints](docs/server.md#endpoints) with the same checkpoint.

```sh
lamq6 serve "$MODEL"
```

I strongly recommend the [disk prompt cache](docs/server.md#disk-prompt-cache) for repeated prompts.

### macOS Menu Bar App

After installing the CLI, build and install `LookAtMyQuant-6.app`.

```sh
lamq6 app --build --install
```

Copy the API URL from the menu bar to connect a client.

---

## Documentation

| Guide | What it covers |
|---|---|
| [CLI & Python API](docs/cli.md) | Commands, hardware defaults, environment variables, Python API |
| [HTTP Server (`lamq6 serve`)](docs/server.md) | Inference, management, external SSD, disk prompt cache, security |
| [macOS App & Service](docs/macos-app.md) | Onboarding, API clients, login options, `lamq6 service` |
| [Qwen4-35B-A3B](docs/qwen4-35b-a3b.md) | Checkpoints, companion packages, KV memory budgets, and usage |
| [Mistral 5 Nano (95B-A7B)](docs/mistral5-nano.md) | NemoChonk-Nano checkpoints, streaming presets, MTP, vision, and KV budgets |
| [Muse Glimmer 1.5 (30B)](docs/muse-glimmer-1.5.md) | Checkpoints, repacking, DFlash-2 drafting, and hybrid KV budgets |
| [Benchmarks](docs/benchmarks.md) | Apple M6 `lamq6` speed, Alibaba API accuracy, and peak RAM across 4K to 256K |
| [Architecture & Tests](docs/architecture.md) | Repository layout, MLX engine internals, test commands, and upstream credits |

---

## Upstream & Licence

Forked from [ShinMegamiBoson/lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant) under the [MIT License](LICENSE). Research papers and published checkpoints live at [lookatmyquant.com](https://lookatmyquant.com/) and [Hugging Face (`shinmegamiboson`)](https://huggingface.co/shinmegamiboson).
