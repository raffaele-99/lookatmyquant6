"""Wiring, CLI, server management, DAG isolation, and ASD-STE100 doc tests for Muse Glimmer 1.5."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from runtime_mlx.catalog import (
    GLIMMER_BUNDLE_FORMAT,
    GLIMMER_CATALOG,
    GLIMMER_DEFAULT_DRAFTER,
    GLIMMER_HF_FORMAT,
    GLIMMER_MANIFEST_FILE,
    GlimmerVariant,
    glimmer_fit_rating,
    is_glimmer_model,
    lookup_glimmer_variant,
    recommend_glimmer,
    recommend_glimmer_kv_mode,
    resolve_variant_shorthand,
    scan_local_models,
)
from runtime_mlx.cli import build_parser, main as cli_main
from runtime_mlx.model_config import (
    GLIMMER_DEFAULTS,
    model_defaults_for_family,
    model_defaults_for_format,
)
from runtime_mlx.runtime import Runtime, detect_format, inspect_model, load
from runtime_mlx.server import (
    ModelLifecycleManager,
    RuntimeSettings,
    ServerState,
    add_serve_args,
)
from runtime_mlx.server.engine import Engine
from runtime_mlx.server.management import (
    SUPPORTED_SERVE_FORMATS,
    _available_efforts_for_engine,
    _engine_drafter_name,
    _normalize_effort_for_engine,
    build_catalog_payload,
    engine_vision_supported,
)
from runtime_mlx.server.protocols import RequestError

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDITED_DOCS: tuple[Path, ...] = (
    REPO_ROOT / "docs" / "muse-glimmer-1.5.md",
    REPO_ROOT / "README.md",
    REPO_ROOT / "AGENTS.md",
    REPO_ROOT / "docs" / "architecture.md",
    REPO_ROOT / "docs" / "cli.md",
)


def _make_glimmer_bundle(root: Path, name: str = "glimmer-bundle", *, use_manifest_json: bool = False) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    mfile = "manifest.json" if use_manifest_json else GLIMMER_MANIFEST_FILE
    (d / mfile).write_text(
        json.dumps(
            {
                "format": GLIMMER_BUNDLE_FORMAT,
                "model_type": GLIMMER_HF_FORMAT,
                "recipe": "stq-4bit",
                "hidden_size": 6656,
                "num_hidden_layers": 52,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "ram_weights_gb": 13.5,
                "total_disk_gb": 16.15,
            }
        ),
        encoding="utf-8",
    )
    (d / "config.json").write_text(
        json.dumps(
            {
                "model_type": GLIMMER_HF_FORMAT,
                "hidden_size": 6656,
                "num_hidden_layers": 52,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "eos_token_id": [1, 2],
                "tie_word_embeddings": False,
            }
        ),
        encoding="utf-8",
    )
    (d / "model.safetensors").write_bytes(b"0" * 32)
    return d


def _make_hf_glimmer_dir(root: Path, name: str = "glimmer-hf", *, nested_vlm: bool = False) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if nested_vlm:
        cfg = {
            "model_type": "muse_glimmer_vlm",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {
                "model_type": GLIMMER_HF_FORMAT,
                "hidden_size": 6656,
                "num_hidden_layers": 52,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "tie_word_embeddings": False,
            },
        }
    else:
        cfg = {
            "model_type": GLIMMER_HF_FORMAT,
            "architectures": ["MuseGlimmerForCausalLM"],
            "hidden_size": 6656,
            "num_hidden_layers": 52,
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
            "tie_word_embeddings": False,
        }
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"1" * 64)
    return d


class _FakeTokenizer:
    eos_token_id = 2
    eos_token_ids = [2]
    chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=True, **kwargs):
        rendered = " ".join(str(m.get("content", "")) for m in messages)
        return [10, 11, 12] if tokenize else rendered

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [10, 11]

    def decode(self, token_ids, skip_special_tokens: bool = True, **_kwargs) -> str:
        mapping = {42: "hello", 43: " world", 2: "<|eot_id|>"}
        return "".join(mapping.get(int(t), "" if skip_special_tokens else f"<{t}>") for t in token_ids)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"<|eot_id|>": 2}.get(tok, -1)


def _install_fake_glimmer_modules(monkeypatch: pytest.MonkeyPatch, calls: dict) -> None:
    """Install lightweight mock `runtime_mlx.glimmer` modules for standalone wiring tests."""
    pkg = types.ModuleType("runtime_mlx.glimmer")
    bundle_mod = types.ModuleType("runtime_mlx.glimmer.bundle")
    repack_mod = types.ModuleType("runtime_mlx.glimmer.repack")
    pc_mod = types.ModuleType("runtime_mlx.glimmer.prompt_cache")

    def fake_load_glimmer(
        path_or_repo,
        *,
        kv_mode=None,
        language_only=True,
        use_native_metal=None,
        global_sparse_k=None,
        ane_prefill=None,
    ):
        calls["load_glimmer"] = {
            "path": Path(path_or_repo),
            "kv_mode": kv_mode,
            "language_only": language_only,
            "use_native_metal": use_native_metal,
            "global_sparse_k": global_sparse_k,
            "ane_prefill": ane_prefill,
        }
        model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=202048, max_position_embeddings=1048576),
            kv_mode=kv_mode or "q4_0",
            global_sparse_k=0 if global_sparse_k is None else int(global_sparse_k),
            ane_prefill=ane_prefill,
            packed_dir=Path(path_or_repo),
            close=lambda: calls.setdefault("closed", True),
        )
        return model, _FakeTokenizer()

    def fake_stream_glimmer(
        model,
        prompt_ids,
        *,
        max_tokens=256,
        temp=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        seed=None,
        eos_ids=None,
        drafter=None,
        prompt_cache=None,
        prefill_chunk=512,
        draft_steps=None,
        use_prompt_lookup=True,
        stats_out=None,
    ):
        calls["stream_glimmer"] = {
            "prompt_ids": list(prompt_ids),
            "max_tokens": max_tokens,
            "temp": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "seed": seed,
            "drafter": drafter,
            "prompt_cache": prompt_cache,
            "prefill_chunk": prefill_chunk,
            "draft_steps": draft_steps,
        }
        if stats_out is not None:
            stats_out.update({"prompt_s": 0.01, "rounds_s": 0.02, "decode_tokens": 2, "prompt_cached_tokens": 0})
        yield [42, 43, 2]

    def fake_inspect_glimmer_dict(path_or_repo):
        p = Path(path_or_repo)
        if not p.is_dir():
            return None
        return {
            "path": str(p),
            "format": GLIMMER_BUNDLE_FORMAT if (p / GLIMMER_MANIFEST_FILE).is_file() else GLIMMER_HF_FORMAT,
            "model_type": GLIMMER_HF_FORMAT,
            "hidden_size": 6656,
            "num_hidden_layers": 52,
            "vocab_size": 202048,
            "inspected_by": "mock_glimmer_bundle",
        }

    def fake_repack_glimmer(src_path, dst_path, **kwargs):
        calls["repack_glimmer"] = {"src_path": Path(src_path), "dst_path": Path(dst_path), **kwargs}
        Path(dst_path).mkdir(parents=True, exist_ok=True)
        return Path(dst_path)

    class FakeGlimmerPromptCache:
        def __init__(self, cache_dir=None, *, max_entries=0, max_disk_gb=20.0):
            self.cache_dir = cache_dir
            self.max_entries = max_entries
            self.max_disk_gb = max_disk_gb
            calls["prompt_cache_init"] = {
                "cache_dir": cache_dir,
                "max_entries": max_entries,
                "max_disk_gb": max_disk_gb,
            }

        def close(self):
            pass

    def fake_load_glimmer_drafter(path_or_repo, *, target_model=None):
        calls["load_glimmer_drafter"] = {
            "path": Path(path_or_repo),
            "target_model": target_model,
        }
        return SimpleNamespace(is_dflash2=True, path=Path(path_or_repo), close=lambda: None)

    pkg.load_glimmer = fake_load_glimmer  # type: ignore[attr-defined]
    pkg.load_glimmer_drafter = fake_load_glimmer_drafter  # type: ignore[attr-defined]
    pkg.stream_glimmer = fake_stream_glimmer  # type: ignore[attr-defined]
    pkg.bundle = bundle_mod  # type: ignore[attr-defined]
    pkg.repack = repack_mod  # type: ignore[attr-defined]
    pkg.prompt_cache = pc_mod  # type: ignore[attr-defined]
    bundle_mod.inspect_glimmer_dict = fake_inspect_glimmer_dict  # type: ignore[attr-defined]
    repack_mod.repack_glimmer = fake_repack_glimmer  # type: ignore[attr-defined]
    pc_mod.GlimmerPromptCache = FakeGlimmerPromptCache  # type: ignore[attr-defined]

    import runtime_mlx as runtime_mlx_pkg

    monkeypatch.setitem(sys.modules, "runtime_mlx.glimmer", pkg)
    monkeypatch.setitem(sys.modules, "runtime_mlx.glimmer.bundle", bundle_mod)
    monkeypatch.setitem(sys.modules, "runtime_mlx.glimmer.repack", repack_mod)
    monkeypatch.setitem(sys.modules, "runtime_mlx.glimmer.prompt_cache", pc_mod)
    monkeypatch.setattr(runtime_mlx_pkg, "glimmer", pkg, raising=False)


def test_detect_format_and_inspect_glimmer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = _make_glimmer_bundle(tmp_path, "bundle-primary", use_manifest_json=False)
    bundle_alt = _make_glimmer_bundle(tmp_path, "bundle-alt", use_manifest_json=True)
    hf_text = _make_hf_glimmer_dir(tmp_path, "hf-text", nested_vlm=False)
    hf_vlm = _make_hf_glimmer_dir(tmp_path, "hf-vlm", nested_vlm=True)

    assert detect_format(bundle) == GLIMMER_BUNDLE_FORMAT
    assert detect_format(bundle_alt) == GLIMMER_BUNDLE_FORMAT
    assert detect_format(hf_text) == GLIMMER_HF_FORMAT
    assert detect_format(hf_vlm) == GLIMMER_HF_FORMAT

    # Config-only directory without safetensors weights must fail detection.
    cfg_only = tmp_path / "cfg-only"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text(json.dumps({"model_type": GLIMMER_HF_FORMAT}), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        detect_format(cfg_only)

    # Inspect works standalone (even without runtime_mlx.glimmer installed) and delegates when installed.
    info_standalone = inspect_model(bundle)
    assert info_standalone["format"] == GLIMMER_BUNDLE_FORMAT
    assert info_standalone["hidden_size"] == 6656
    assert info_standalone["num_hidden_layers"] == 52

    calls: dict = {}
    _install_fake_glimmer_modules(monkeypatch, calls)
    info_mocked = inspect_model(bundle)
    assert info_mocked["inspected_by"] == "mock_glimmer_bundle"
    assert info_mocked["format"] == GLIMMER_BUNDLE_FORMAT


def test_glimmer_catalog_hardware_defaults_and_scan(tmp_path: Path) -> None:
    assert len(GLIMMER_CATALOG) >= 4
    tcq4 = lookup_glimmer_variant("netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit")
    tcq3 = lookup_glimmer_variant("Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-3bit")
    assert isinstance(tcq4, GlimmerVariant)
    assert isinstance(tcq3, GlimmerVariant)
    assert tcq4.text_only_default is True
    assert tcq4.default_drafter == GLIMMER_DEFAULT_DRAFTER
    assert tcq4.defaults == GLIMMER_DEFAULTS

    assert resolve_variant_shorthand("glimmer") == tcq4
    assert resolve_variant_shorthand("muse-glimmer-1.5") == tcq4
    assert resolve_variant_shorthand("glimmer-3bit") == tcq3
    assert resolve_variant_shorthand("glimmer-mixed") is not None
    assert resolve_variant_shorthand("glimmer-qad") is not None

    assert model_defaults_for_format(GLIMMER_BUNDLE_FORMAT) == GLIMMER_DEFAULTS
    assert model_defaults_for_format(GLIMMER_HF_FORMAT) == GLIMMER_DEFAULTS
    assert model_defaults_for_format("mlx-lm", model_type="muse_glimmer") == GLIMMER_DEFAULTS
    assert model_defaults_for_family("glimmer") == GLIMMER_DEFAULTS
    assert GLIMMER_DEFAULTS.default_context == 131072

    # 24 GB Mac defaults to q4_0 global KV; >28 GiB defaults to q8_0.
    rec24, kv24 = recommend_glimmer(24.0)
    assert rec24 == tcq4 and kv24 == "q4_0"
    assert recommend_glimmer_kv_mode(24.0) == "q4_0"
    assert recommend_glimmer_kv_mode(32.0) == "q8_0"
    rec16, kv16 = recommend_glimmer(16.0)
    assert rec16 == tcq3 and kv16 == "q4_0"

    assert glimmer_fit_rating(tcq4, 24.0) == "ideal"
    assert glimmer_fit_rating(tcq3, 24.0) == "ideal"
    assert glimmer_fit_rating(tcq3, 16.0) == "tight"
    assert glimmer_fit_rating(tcq4, 16.0) == "too_large"

    bundle = _make_glimmer_bundle(tmp_path, "local-glimmer")
    hf_dir = _make_hf_glimmer_dir(tmp_path, "local-hf-glimmer", nested_vlm=True)
    assert is_glimmer_model(str(bundle)) is True
    assert is_glimmer_model(str(hf_dir)) is True
    assert is_glimmer_model(tcq4.repo_id) is True
    assert is_glimmer_model("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB") is False

    # scan_local_models discovers cached Glimmer Hugging Face snapshots.
    hf_home = tmp_path / "hf"
    repo_dir = hf_home / "hub" / "models--netprojects--Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-4bit"
    snap = repo_dir / "snapshots" / "abc123"
    blobs = repo_dir / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"model_type": GLIMMER_HF_FORMAT}), encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"0" * 16)
    (blobs / "blob0").write_bytes(b"0" * 2048)

    scanned = scan_local_models(hf_home)
    entry = scanned[tcq4.repo_id]
    assert entry["downloaded"] is True
    assert entry["size_bytes"] == 2048
    assert entry["snapshot_path"] == str(snap)


def test_runtime_lazy_load_stream_and_dag_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = _make_glimmer_bundle(tmp_path, "glimmer-rt")
    drafter_dir = tmp_path / "dflash2-draft"
    drafter_dir.mkdir()
    calls: dict = {}
    _install_fake_glimmer_modules(monkeypatch, calls)

    # Top-level `load` routes into runtime_mlx.glimmer.load_glimmer lazily.
    model, tok = load(bundle, global_kv="q8_0")
    assert model.kv_mode == "q8_0"
    assert tok is not None
    assert calls["load_glimmer"]["language_only"] is True
    assert calls["load_glimmer"]["kv_mode"] == "q8_0"

    # Runtime.load supports explicit drafter path, rejects --mtp and --vision cleanly.
    rt = Runtime.load(bundle, drafter=drafter_dir, global_kv="q4_0")
    assert rt.format == GLIMMER_BUNDLE_FORMAT
    assert rt.drafter_path == drafter_dir
    res = rt.generate("Hi", max_tokens=8, temp=0.0, top_k=0, seed=7)
    assert res.text == "hello world"
    assert calls["stream_glimmer"]["seed"] == 7
    assert calls["stream_glimmer"]["drafter"] is not None

    with pytest.raises(ValueError, match="DFlash-2"):
        Runtime.load(bundle, drafter="mtp")
    with pytest.raises(ValueError, match="text-only"):
        Runtime.load(bundle, vision="4.0bpw")

    # Strict package DAG check in clean subprocesses.
    checks = (
        "import sys; import runtime_mlx, runtime_mlx.catalog, runtime_mlx.model_config; "
        "bad = [m for m in sys.modules if any(m.startswith(p) for p in ('mlx', 'torch', 'runtime_mlx.glimmer', 'runtime_mlx.qwen4', 'runtime_mlx.mistral5', 'runtime_mlx.legacy'))]; "
        "assert not bad, f'unexpected eager imports: {bad}'",
        "import sys; import runtime_mlx.cli; "
        "bad = [m for m in sys.modules if any(m.startswith(p) for p in ('torch', 'runtime_mlx.glimmer', 'runtime_mlx.mistral5', 'runtime_mlx.legacy'))]; "
        "assert not bad, f'unexpected cli eager imports: {bad}'",
        "import sys; import runtime_mlx.qwen4; "
        "bad = [m for m in sys.modules if m.startswith(('runtime_mlx.glimmer', 'runtime_mlx.mistral5', 'runtime_mlx.legacy', 'torch'))]; "
        "assert not bad, f'qwen4 DAG violation: {bad}'",
        "import sys; import runtime_mlx.mistral5; "
        "bad = [m for m in sys.modules if m.startswith(('runtime_mlx.glimmer', 'runtime_mlx.qwen4', 'runtime_mlx.legacy', 'torch'))]; "
        "assert not bad, f'mistral5 DAG violation: {bad}'",
    )
    for snippet in checks:
        proc = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def test_cli_repack_glimmer_and_generate_parsing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _make_hf_glimmer_dir(tmp_path, "src-glimmer")
    dst = tmp_path / "dst-glimmer"
    drafter = tmp_path / "draft-glimmer"
    drafter.mkdir()
    embed_shard = tmp_path / "embed.safetensors"
    head_shard = tmp_path / "head.safetensors"
    freq_file = tmp_path / "freq.npy"
    embed_shard.write_bytes(b"0" * 16)
    head_shard.write_bytes(b"0" * 16)
    freq_file.write_bytes(b"0" * 16)
    calls: dict = {}
    _install_fake_glimmer_modules(monkeypatch, calls)

    parser = build_parser()
    gen_args = parser.parse_args(
        [
            "generate",
            str(src),
            "--dflash2",
            "--global-kv",
            "sympq_e8",
            "--global-sparse-k",
            "4096",
            "--ane-prefill",
            "on",
            "-p",
            "hi",
        ]
    )
    assert gen_args.drafter == "dflash2"
    assert gen_args.global_kv == "sympq_e8"
    assert gen_args.global_sparse_k == 4096
    assert gen_args.ane_prefill == "on"

    bench_args = parser.parse_args(
        ["benchmark", str(src), "--prompt", "hi", "--global-sparse-k", "8192", "--ane-prefill", "off"]
    )
    assert bench_args.global_sparse_k == 8192
    assert bench_args.ane_prefill == "off"

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli_main(
            [
                "repack-glimmer",
                str(src),
                str(dst),
                "--recipe",
                "affine",
                "--mlp-bits",
                "4",
                "--attn-bits",
                "6",
                "--group-size",
                "64",
                "--bf12-attn",
                "--lm-head-mode",
                "cert5p1",
                "--bf16-embed-src",
                str(embed_shard),
                "--bf16-head-src",
                str(head_shard),
                "--drafter-src",
                str(drafter),
                "--shortlist-size",
                "32768",
                "--shortlist-frequencies",
                str(freq_file),
                "--stq-scale-dtype",
                "float32",
                "--no-preserve-f16",
                "--overwrite",
                "--json",
            ]
        )
    assert code == 0 and err.getvalue() == ""
    payload = json.loads(out.getvalue())
    assert payload["output"] == str(dst)
    assert payload["language_only"] is True
    assert payload["bf16_embed_src"] == str(embed_shard)
    assert payload["bf16_head_src"] == str(head_shard)
    assert payload["shortlist_frequencies"] == str(freq_file)
    rp = calls["repack_glimmer"]
    assert rp["src_path"] == src
    assert rp["dst_path"] == dst
    assert rp["recipe"] == "affine"
    assert rp["mlp_bits"] == 4
    assert rp["attn_bits"] == 6
    assert rp["use_bf12_attn"] is True
    assert rp["lm_head_mode"] == "cert5p1"
    assert rp["hot_embed"] is True
    assert rp["language_only"] is True
    assert rp["drafter_src"] == drafter
    assert rp["bf16_embed_src"] == embed_shard
    assert rp["bf16_head_src"] == head_shard
    assert rp["shortlist_size"] == 32768
    assert rp["shortlist_frequencies"] == freq_file
    assert rp["stq_scale_dtype"] == "float32"
    assert rp["preserve_f16"] is False
    assert rp["overwrite"] is True

    # Negative shortlist size is rejected cleanly.
    with pytest.raises(SystemExit) as exc:
        cli_main(["repack-glimmer", str(src), str(dst), "--shortlist-size", "-1"])
    assert exc.value.code == 2

    # `lamq6 info` reports glimmer metadata as JSON.
    info_out = io.StringIO()
    with contextlib.redirect_stdout(info_out):
        assert cli_main(["info", str(src)]) == 0
    assert json.loads(info_out.getvalue())["model_type"] == GLIMMER_HF_FORMAT


def test_server_engine_and_management_glimmer_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle = _make_glimmer_bundle(tmp_path, "glimmer-serve-bundle")
    calls: dict = {}
    _install_fake_glimmer_modules(monkeypatch, calls)

    assert GLIMMER_BUNDLE_FORMAT in SUPPORTED_SERVE_FORMATS
    assert GLIMMER_HF_FORMAT in SUPPORTED_SERVE_FORMATS

    p = argparse.ArgumentParser()
    add_serve_args(p)
    args = p.parse_args([str(bundle), "--no-warmup", "--global-kv", "q4_0"])
    # prompt_cache_dir must default to off.
    assert args.prompt_cache_dir is None

    eng = Engine(args)
    try:
        assert eng.fmt == GLIMMER_BUNDLE_FORMAT
        assert eng.args.context == 131072
        assert eng.prompt_cache is None
        assert engine_vision_supported(eng) is False
        assert _engine_drafter_name(eng, eng.args, False) == "none"
        assert _available_efforts_for_engine(eng) == ["off", "low", "medium", "high"]
        assert _normalize_effort_for_engine("none", eng) == "off"
        assert _normalize_effort_for_engine("xhigh", eng) == "high"

        eng.drafter = object()
        assert _engine_drafter_name(eng, eng.args, False) == "dflash2"
        eng.drafter = None

        job = eng.prepare({"messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 8})
        events: list[tuple[str, object]] = []
        usage, finish = eng.run(job, lambda k, v: events.append((k, v)), lambda: False)
        assert finish == "stop"
        assert usage["completion_tokens"] >= 1
        assert "".join(str(v) for k, v in events if k == "content") == "hello world"

        state = ServerState(
            model=str(bundle),
            model_id="glimmer-serve-bundle",
            host="127.0.0.1",
            phase="ready",
            engine=eng,
            settings=RuntimeSettings.from_args(args),
        )
        snap = state.snapshot()
        assert snap["format"] == GLIMMER_BUNDLE_FORMAT
        assert snap["kv_mode"] == "q4_0"
        assert snap["vision_supported"] is False
        assert snap["prompt_cache"]["enabled"] is False

        settings_snap = state.settings.snapshot(state)
        assert settings_snap["load_options"]["kv_mode"] == "q4_0"
        assert settings_snap["model_defaults"]["family"] == "glimmer"
    finally:
        eng.close()

    # Catalog & lifecycle preflight/build_load_args support Glimmer and reject incompatible options.
    hf_home = tmp_path / "ai" / "huggingface"
    hf_home.mkdir(parents=True)
    local_models = tmp_path / "ai" / "models"
    local_glimmer = _make_glimmer_bundle(local_models, "Muse-Glimmer-Local")

    state_idle = ServerState(engine=None, phase="unloaded")
    cat = build_catalog_payload(state_idle, hf_home=hf_home)
    by_id = {m["id"]: m for m in cat["models"]}
    assert GLIMMER_CATALOG[0].repo_id in by_id
    assert by_id[GLIMMER_CATALOG[0].repo_id]["family"] == "glimmer"
    assert by_id[GLIMMER_CATALOG[0].repo_id]["text_only_default"] is True
    assert str(local_glimmer) in by_id
    assert by_id[str(local_glimmer)]["family"] == "glimmer"

    base_args = p.parse_args([str(local_glimmer), "--no-warmup"])
    mgr = ModelLifecycleManager(
        state=state_idle,
        base_args=base_args,
        engine_factory=lambda _a: None,
        hf_home=str(hf_home),
    )
    plan = mgr._preflight_load({"model": str(local_glimmer), "global_kv": "q8_0", "drafter": "dflash2"})
    assert plan["is_glimmer"] is True
    built = mgr._build_load_args(plan, "Muse-Glimmer-Local")
    assert built.global_kv == "q8_0"
    assert built.drafter == "dflash2"
    assert built.swift is False
    assert built.router_mode is None

    plan_e8 = mgr._preflight_load(
        {"model": str(local_glimmer), "global_kv": "sympq_e8", "global_sparse_k": 4096, "ane_prefill": "off"}
    )
    assert plan_e8["is_glimmer"] is True
    built_e8 = mgr._build_load_args(plan_e8, "Muse-Glimmer-Local")
    assert built_e8.global_kv == "sympq_e8"
    assert built_e8.global_sparse_k == 4096
    assert built_e8.ane_prefill == "off"

    with pytest.raises(RequestError):
        mgr._preflight_load({"model": str(local_glimmer), "ane_prefill": "bogus"})
    with pytest.raises(RequestError):
        mgr._preflight_load({"model": str(local_glimmer), "global_sparse_k": -1})
    with pytest.raises(RequestError):
        mgr._preflight_load({"model": str(local_glimmer), "swift": True})
    with pytest.raises(RequestError):
        mgr._preflight_load({"model": str(local_glimmer), "global_kv": "fp8"})


def test_glimmer_output_parser_effort_and_bundled_drafter(tmp_path: Path) -> None:
    """Verify Glimmer channel/ATEM tool parsing, template effort mapping, and bundled --dflash2 resolution."""
    from runtime_mlx.runtime import _resolve_glimmer_drafter_path
    from runtime_mlx.server.engine import _glimmer_effort
    from runtime_mlx.server.parsers import GlimmerOutputParser

    # 1. Template effort mapping matches Muse Glimmer 1.5's exact enum.
    for raw, want in (
        ("off", "low"), ("none", "low"), ("low", "low"),
        ("medium", "medium"), ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh"),
        (0.0, "low"), (0.5, "medium"), (0.75, "high"), (0.95, "xhigh"),
    ):
        assert _glimmer_effort(raw) == want

    # 2. Bundled dflash2/ directory takes priority over HF download when --dflash2 is passed.
    bundle = _make_glimmer_bundle(tmp_path, "glimmer-with-draft")
    bundled_draft = bundle / "dflash2"
    bundled_draft.mkdir()
    assert _resolve_glimmer_drafter_path(bundle, "dflash2") == bundled_draft

    # 3. GlimmerOutputParser splits to=self reasoning, to=user content, and <atem:function_calls> tools.
    vocab = {
        "<|start|>": 200022, "<|message|>": 200023, "<|eom|>": 200007, "<|eot|>": 200008,
        " to=self": 10, "think step": 11, "assistant to=user": 12, "final answer": 13,
        "assistant to=get_weather": 14,
        '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Zurich</atem:parameter>\n<atem:parameter name="days">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>': 15,
    }
    rev = {v: k for k, v in vocab.items()}

    class _ChanTok:
        def convert_tokens_to_ids(self, s: str) -> int:
            return vocab.get(s, -1)

        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return "".join(rev.get(int(i), "") for i in ids)

    tok = _ChanTok()
    parser = GlimmerOutputParser(
        tok, {200008}, {"get_weather"},
        tool_schemas={"get_weather": {"parameters": {"properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}},
    )
    evs: list = []
    for tid in (10, 200023, 11, 200007, 200022, 12, 200023, 13, 200007, 200022, 14, 200023, 15, 200008):
        evs.extend(parser.feed(tid))
    evs.extend(parser.close())
    assert parser.done is True and parser.finish == "tool_calls"
    assert ("reasoning", "think step") in evs
    assert ("content", "final answer") in evs
    tool_evs = [v for k, v in evs if k == "tool"]
    assert len(tool_evs) == 1
    assert tool_evs[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_evs[0]["function"]["arguments"]) == {"city": "Zurich", "days": 3}


def test_global_sparse_k_runtime_policy_and_model_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify --global-sparse-k wiring across Runtime.load, server Engine, GlimmerModel, and DFlash-2 policy."""
    from runtime_mlx.common.dflash2 import GlimmerDFlash2Policy, glimmer_context_marginal_ms
    from runtime_mlx.glimmer.model import DEFAULT_GLIMMER_GLOBAL_SPARSE_K, _normalize_global_sparse_k

    # Hybrid QSA defaults to 8192 tokens above 16K context; 0 explicitly selects exact dense.
    monkeypatch.delenv("LAMQ_GLIMMER_GLOBAL_SPARSE_K", raising=False)
    assert DEFAULT_GLIMMER_GLOBAL_SPARSE_K == 8192
    assert _normalize_global_sparse_k(None) == 8192
    assert _normalize_global_sparse_k(0) == 0
    monkeypatch.setenv("LAMQ_GLIMMER_GLOBAL_SPARSE_K", "0")
    assert _normalize_global_sparse_k(None) == 0
    monkeypatch.delenv("LAMQ_GLIMMER_GLOBAL_SPARSE_K", raising=False)

    # Policy caps 256K prior slope when global_sparse_k > 0 while preserving exact dense slope at 0.
    dense_ms = glimmer_context_marginal_ms(262144, "q4_0", global_sparse_k=0)
    sparse_ms = glimmer_context_marginal_ms(262144, "q4_0", global_sparse_k=4096)
    assert dense_ms > 5.0
    assert 0.5 < sparse_ms < 1.0
    pol_sparse = GlimmerDFlash2Policy(ctx_len=262144, kv_mode="q4_0", global_sparse_k=4096)
    pol_dense = GlimmerDFlash2Policy(ctx_len=262144, kv_mode="q4_0", global_sparse_k=0)
    assert pol_sparse._verify_slope < 1.0 < pol_dense._verify_slope

    bundle = _make_glimmer_bundle(tmp_path, "glimmer-sparse")
    calls: dict = {}
    _install_fake_glimmer_modules(monkeypatch, calls)

    rt = Runtime.load(bundle, global_kv="q4_0", global_sparse_k=4096, ane_prefill="on")
    assert calls["load_glimmer"]["global_sparse_k"] == 4096
    assert calls["load_glimmer"]["ane_prefill"] == "on"
    assert rt.model.global_sparse_k == 4096
    assert rt.model.ane_prefill == "on"

    with pytest.raises(ValueError, match="global-sparse-k"):
        Runtime.load(bundle, global_sparse_k=-1)
    with pytest.raises(ValueError, match="ane-prefill"):
        Runtime.load(bundle, ane_prefill="invalid")

    p = argparse.ArgumentParser()
    add_serve_args(p)
    args = p.parse_args([str(bundle), "--no-warmup", "--global-sparse-k", "8192", "--ane-prefill", "off"])
    eng = Engine(args)
    try:
        assert calls["load_glimmer"]["global_sparse_k"] == 8192
        assert calls["load_glimmer"]["ane_prefill"] == "off"
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# Automated ASD-STE100, broken-link, heading-anchor, and personal-path audit
# ---------------------------------------------------------------------------


def _github_anchor(heading: str) -> str:
    """Compute the GitHub Flavored Markdown heading anchor slug."""
    text = re.sub(r"`([^`]*)`", r"\1", heading)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.strip().lower()
    # Strip punctuation except spaces and hyphens, then turn spaces into hyphens.
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"\s", "-", text)
    return text


def _collect_heading_anchors(md_path: Path) -> set[str]:
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    for line in md_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^#{1,6}\s+(.*)$", line)
        if not m:
            continue
        base = _github_anchor(m.group(1))
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        anchors.add(base if idx == 0 else f"{base}-{idx}")
    return anchors


def _strip_inline_code_and_links(text: str) -> str:
    text = re.sub(r"`[^`]*`", " CODE ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text


def _extract_prose_sentences(md_path: Path) -> list[tuple[int, str]]:
    """Extract prose sentences outside fenced code blocks, tables, HTML, and blockquotes."""
    sentences: list[tuple[int, str]] = []
    in_fence = False
    for lineno, raw in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped:
            continue
        if stripped.startswith(("#", "|", ">", "<", "---", "***")):
            continue
        # Strip leading markdown list marker.
        line = re.sub(r"^(?:[-*+]|\d+\.)\s+", "", stripped)
        # Skip pure label lines ending with ':' or pure markdown links.
        cleaned = _strip_inline_code_and_links(line)
        # Split into sentences on '. ', '? ', '! ' (avoiding decimal numbers like 13.5 or 1.5).
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", cleaned)
        parts = re.split(r"(?<=[.!?])\s+", protected)
        for part in parts:
            s = part.replace("<DOT>", ".").strip()
            if s:
                sentences.append((lineno, s))
    return sentences


def _count_ste_words(sentence: str) -> int:
    # Remove bold/italic markers and punctuation while preserving word tokens.
    no_md = re.sub(r"[*_~]", "", sentence)
    tokens = re.findall(r"[A-Za-z0-9]+(?:[-'./+][A-Za-z0-9]+)*", no_md)
    return len(tokens)


def test_docs_links_anchors_and_personal_paths() -> None:
    anchor_cache: dict[Path, set[str]] = {}
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    personal_user_re = re.compile("/" + r"Users/[A-Za-z0-9._-]+")
    personal_volume_re = re.compile("/" + r"Volumes/(?!Data\b)[A-Za-z0-9._ -]+")

    for doc in AUDITED_DOCS:
        assert doc.is_file(), f"missing doc: {doc}"
        raw_text = doc.read_text(encoding="utf-8")
        # Zero personal filesystem paths.
        assert not personal_user_re.search(raw_text), f"personal user path found in {doc}"
        assert not personal_volume_re.search(raw_text), f"personal volume path found in {doc}"

        in_fence = False
        for lineno, line in enumerate(raw_text.splitlines(), start=1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in link_re.finditer(line):
                target = m.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                if target.startswith("#"):
                    dest_path = doc
                    anchor = target[1:]
                else:
                    path_part, _, anchor = target.partition("#")
                    dest_path = (doc.parent / path_part).resolve()
                    assert dest_path.exists(), f"broken relative link {target!r} at {doc}:{lineno}"
                if anchor:
                    if dest_path not in anchor_cache:
                        anchor_cache[dest_path] = _collect_heading_anchors(dest_path)
                    assert anchor in anchor_cache[dest_path], (
                        f"broken heading anchor #{anchor} in {dest_path.name} referenced from {doc.name}:{lineno}"
                    )


def test_docs_asd_ste100_compliance() -> None:
    us_spellings = re.compile(
        r"\b(optimizations?|quantizations?|quantized|behaviors?|materializing|normalizations?|tokenizations?|minimizes?|maximizes?)\b",
        re.IGNORECASE,
    )
    marketing_words = re.compile(
        r"\b(virtually|seamlessly|dramatically|sweet spot|flagship|bloat|out of the box)\b",
        re.IGNORECASE,
    )

    for doc in AUDITED_DOCS:
        # 1. Check every prose sentence for <= 20 words, zero semicolons, zero em-dash chains.
        for lineno, sent in _extract_prose_sentences(doc):
            words = _count_ste_words(sent)
            assert words <= 20, f"ASD-STE100 >20 words ({words}) at {doc.name}:{lineno}: {sent}"
            assert ";" not in sent, f"ASD-STE100 semicolon at {doc.name}:{lineno}: {sent}"
            assert "\u2014" not in sent, f"ASD-STE100 em-dash prose chain at {doc.name}:{lineno}: {sent}"
            if doc.name == "muse-glimmer-1.5.md":
                assert not marketing_words.search(sent), (
                    f"ASD-STE100 marketing phrasing at {doc.name}:{lineno}: {sent}"
                )
                assert not us_spellings.search(sent), (
                    f"ASD-STE100 US spelling in prose at {doc.name}:{lineno}: {sent}"
                )

        # 2. Check Markdown table cells contain zero prose sentences.
        in_fence = False
        for lineno, raw in enumerate(doc.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence or not stripped.startswith("|"):
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                continue
            for cell in cells:
                plain = _strip_inline_code_and_links(cell).strip()
                assert not plain.endswith("."), (
                    f"ASD-STE100 prose sentence inside table cell at {doc.name}:{lineno}: {cell}"
                )
                assert ";" not in plain, (
                    f"ASD-STE100 semicolon inside table cell at {doc.name}:{lineno}: {cell}"
                )
