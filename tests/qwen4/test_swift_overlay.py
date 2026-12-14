"""Unit and end-to-end pure-MLX tests for the Swift-Qwen4 BF16 attention overlay."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from runtime_mlx import cli as lamq_cli
from runtime_mlx.qwen4 import Qwen4MLXModel, Qwen4PromptCache, load_qwen4_drafter_mlx, stream_qwen4
from runtime_mlx.qwen4.codec import Qwen4Config, qwen4_drafter_source
from runtime_mlx.qwen4.linear import PackedQwen4LinearMLX
from runtime_mlx.qwen4.prompt_cache import _qwen4_disk_fingerprint
from runtime_mlx.qwen4.swift_overlay import (
    DEFAULT_BASE_REPO,
    DEFAULT_BASE_REVISION,
    DEFAULT_SWIFT_REVISION,
    EXPECTED_35B_TENSOR_BYTES,
    EXPECTED_35B_TENSOR_COUNT,
    PINNED_SWIFT_SHARDS,
    build_swift_overlay,
    default_swift_overlay_dir,
    ensure_swift_overlay,
    expected_attention_projections,
    resolve_local_base_dir,
    verify_overlay_dir,
)
from runtime_mlx.qwen4.swift_overlay import main as swift_overlay_main
from runtime_mlx.runtime import Runtime, detect_format, inspect_model
from runtime_mlx.server import add_serve_args
from runtime_mlx.server.engine import Engine

try:
    from tests.qwen4.test_qwen4_mlx_e2e import _build_synthetic_qwen4_and_mtp
except ModuleNotFoundError:
    from test_qwen4_mlx_e2e import _build_synthetic_qwen4_and_mtp

_TEST_REV = "0123456789abcdef0123456789abcdef01234567"
_REPO_ROOT = str(Path(__file__).resolve().parents[2])


def _make_swift_source(
    base_dir: Path, swift_dir: Path, *, seed: int = 999, sharded: bool = True,
    bad_dtype_key: str | None = None, bad_shape_key: str | None = None,
) -> dict[str, mx.array]:
    swift_dir.mkdir(parents=True, exist_ok=True)
    cfg_raw = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    (swift_dir / "config.json").write_text(json.dumps(cfg_raw), encoding="utf-8")
    projections = expected_attention_projections(Qwen4Config.from_dict(cfg_raw))
    rng = np.random.default_rng(seed)
    all_weights: dict[str, mx.array] = {}
    shards: dict[str, dict[str, mx.array]] = {}

    for li, specs in projections.items():
        sname = f"model-0000{li + 1}-of-00003.safetensors" if sharded else "model.safetensors"
        bucket = shards.setdefault(sname, {})
        bucket[f"model.language_model.layers.{li}.unused.weight"] = mx.array(rng.standard_normal((16, 16)).astype(np.float32), dtype=mx.bfloat16)
        for spec in specs:
            shape = (spec.shape[0] + 2, spec.shape[1]) if spec.swift_key == bad_shape_key else spec.shape
            dtype = mx.float16 if spec.swift_key == bad_dtype_key else mx.bfloat16
            arr = mx.array(rng.standard_normal(shape).astype(np.float32) * 0.05, dtype=dtype)
            mx.eval(arr)
            bucket[spec.swift_key] = all_weights[spec.swift_key] = arr

    if sharded:
        wmap = {"model.language_model.embed_tokens.weight": "model-00003-of-00003.safetensors"}
        for sname, tensors in shards.items():
            mx.save_safetensors(str(swift_dir / sname), tensors)
            wmap.update(dict.fromkeys(tensors, sname))
        (swift_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}), encoding="utf-8")
    else:
        mx.save_safetensors(str(swift_dir / "model.safetensors"), shards["model.safetensors"])
    return all_weights


def _make_standalone_ref(base_dir: Path, ref_dir: Path, swift_weights: dict[str, mx.array]) -> Path:
    shutil.copytree(base_dir, ref_dir)
    projections = expected_attention_projections(Qwen4Config.from_dict(json.loads((ref_dir / "config.json").read_text(encoding="utf-8"))))
    for li, specs in projections.items():
        packed, meta_p = ref_dir / f"layer_{li:02d}_packed.safetensors", ref_dir / f"layer_{li:02d}_meta.json"
        lt, meta = mx.load(str(packed)), json.loads(meta_p.read_text(encoding="utf-8"))
        for spec in specs:
            for k in [k for k in lt if k.startswith(f"lin.{spec.sub}.")]:
                del lt[k]
            lt[spec.overlay_key] = swift_weights[spec.swift_key]
            meta["linears"][spec.sub] = {"fmt": "fp16", "shape": list(spec.shape), "out_rot": False}
        mx.save_safetensors(str(packed), lt)
        meta_p.write_text(json.dumps(meta), encoding="utf-8")
    return ref_dir


class _MockHFServer:
    def __init__(self, swift_dir: Path, repo_id: str, revision: str):
        self.swift_dir, self.repo_id, self.revision = swift_dir, repo_id, revision
        self.mode = "ok"
        self.range_requests: list[tuple[str, int, int]] = []
        self.auth_seen: list[str | None] = []
        self.range_hits = self.etag_n = self.transient_left = 0
        self.expire_once = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def pinned_shards(self) -> dict[str, tuple[int, str]]:
        return {fp.name: (len(raw := fp.read_bytes()), hashlib.sha256(raw).hexdigest()) for fp in self.swift_dir.glob("*.safetensors")}

    def __enter__(self) -> _MockHFServer:
        srv = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send(self, code: int, headers: dict[str, str], body: bytes = b"") -> None:
                self.send_response(code)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_HEAD(self) -> None:
                srv.auth_seen.append(self.headers.get("Authorization"))
                pref = f"/{srv.repo_id}/resolve/{srv.revision}/"
                fp = srv.swift_dir / self.path[len(pref) :] if self.path.startswith(pref) else None
                if fp is None or not fp.is_file():
                    return self._send(404, {"Content-Length": "0"})
                raw = fp.read_bytes()
                oid = "0" * 64 if srv.mode == "wrong_oid" else hashlib.sha256(raw).hexdigest()
                size = len(raw) + 123 if srv.mode == "wrong_size" else len(raw)
                commit = "f" * 40 if srv.mode == "wrong_commit" else srv.revision
                self._send(302, {"Location": f"/cdn/{fp.name}", "X-Repo-Commit": commit, "X-Linked-Size": str(size), "X-Linked-ETag": f'"{oid}"', "Content-Length": "0"})

            def do_GET(self) -> None:
                srv.auth_seen.append(self.headers.get("Authorization"))
                pref = f"/{srv.repo_id}/resolve/{srv.revision}/"
                if self.path.startswith(pref):
                    fp = srv.swift_dir / self.path[len(pref) :]
                    if not fp.is_file():
                        return self._send(404, {"Content-Length": "0"})
                    raw = fp.read_bytes()
                    commit = "f" * 40 if srv.mode == "wrong_commit" else srv.revision
                    return self._send(200, {"X-Repo-Commit": commit, "Content-Length": str(len(raw))}, raw)
                if not self.path.startswith("/cdn/"):
                    return self._send(404, {"Content-Length": "0"})
                fp = srv.swift_dir / self.path[len("/cdn/") :]
                if not fp.is_file():
                    return self._send(404, {"Content-Length": "0"})
                if srv.expire_once:
                    srv.expire_once = False
                    return self._send(403, {"Content-Length": "0"})
                if srv.transient_left > 0:
                    srv.transient_left -= 1
                    return self._send(503, {"Content-Length": "0"})
                raw, rng = fp.read_bytes(), self.headers.get("Range")
                if srv.mode == "ignore_range" or not rng or not rng.startswith("bytes="):
                    return self._send(200, {"Content-Length": str(len(raw))}, raw)
                start, end = (int(x) for x in rng[len("bytes=") :].split("-", 1))
                srv.range_requests.append((fp.name, start, end))
                srv.range_hits += 1
                body = raw[start : end + 1]
                cr = f"bytes {start}-{end + 1}/{len(raw)}" if srv.mode == "bad_content_range" else f"bytes {start}-{end}/{len(raw)}"
                if srv.mode == "drift_etag":
                    srv.etag_n += 1
                    etag = f'"etag-{srv.etag_n}"'
                else:
                    etag = f'"cdn-{fp.name}"'
                if srv.mode == "truncate_body" and srv.range_hits > 2:
                    self.close_connection = True
                    return self._send(206, {"Content-Range": cr, "ETag": etag, "Content-Length": str(len(body)), "Connection": "close"}, body[:-4])
                return self._send(206, {"Content-Range": cr, "ETag": etag, "Content-Length": str(len(body))}, body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def test_cli_warning_free_and_runtime_import_isolation(tmp_path: Path):
    env = {**os.environ, "PYTHONPATH": _REPO_ROOT}
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-m", "runtime_mlx.qwen4.swift_overlay", "--help"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "usage: python -m runtime_mlx.qwen4.swift_overlay" in proc.stdout

    # Normal runtime imports and loading a non-overlay model must not load builder/network/legacy modules.
    base_dir, _ = _build_synthetic_qwen4_and_mtp(tmp_path)
    iso = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; from runtime_mlx.qwen4 import Qwen4MLXModel; "
            "from runtime_mlx.qwen4.prompt_cache import _qwen4_disk_fingerprint; "
            f"m = Qwen4MLXModel({str(base_dir)!r}); _qwen4_disk_fingerprint(m); m.close(); "
            "bad = [k for k in sys.modules if k == 'runtime_mlx.qwen4.swift_overlay' or k == 'urllib.request' or k.startswith('runtime_mlx.legacy')]; "
            "assert not bad, bad",
        ],
        capture_output=True, text=True, env=env, check=False,
    )
    assert iso.returncode == 0, iso.stderr


def test_qwen4_35b_projection_inventory_and_pins():
    cfg = Qwen4Config.from_dict({})
    by_layer = expected_attention_projections(cfg)
    assert len(by_layer) == 40
    gdn = [i for i, lt in enumerate(cfg.layer_types) if lt == "linear_attention"]
    full = [i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention"]
    assert (len(gdn), len(full)) == (30, 10)
    assert [s.sub for s in by_layer[gdn[0]]] == ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]
    assert [s.sub for s in by_layer[full[0]]] == ["self_attn.k_proj", "self_attn.o_proj", "self_attn.q_proj", "self_attn.v_proj"]
    specs = [s for lst in by_layer.values() for s in lst]
    assert (len(specs), sum(s.nbytes for s in specs)) == (EXPECTED_35B_TENSOR_COUNT, EXPECTED_35B_TENSOR_BYTES)
    assert (len(DEFAULT_BASE_REVISION), len(DEFAULT_SWIFT_REVISION), len(PINNED_SWIFT_SHARDS)) == (40, 40, 5)


def test_local_overlay_e2e_parity_mtp_streamed_tables_and_prompt_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    base_dir, mtp_dir = _build_synthetic_qwen4_and_mtp(tmp_path)
    base_manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    base_manifest.update({
        "mtp_repo": str(mtp_dir), "gpu_weight_bytes": 50_000_000,
        "format_counts": {"lm8": 16, "rtr4": 20, "fp16": 3},
        "per_role_avg_bpw": {"linear_attn.in_proj_qkv.weight": 7.0, "self_attn.q_proj.weight": 5.6, "self_attn.k_proj.weight": 16.0},
    })
    (base_dir / "manifest.json").write_text(json.dumps(base_manifest), encoding="utf-8")
    base_before = {p.name: p.read_bytes() for p in base_dir.iterdir() if p.is_file()}

    swift_dir = tmp_path / "swift_src"
    swift_weights = _make_swift_source(base_dir, swift_dir, sharded=True)
    overlay_dir = tmp_path / "swift_overlay"

    assert build_swift_overlay(overlay_dir, base_dir=base_dir, swift_source=swift_dir, dry_run=True, quiet=True)["tensor_count"] == 7
    assert not overlay_dir.exists()

    summary = build_swift_overlay(overlay_dir, base_dir=base_dir, swift_source=swift_dir, quiet=True)
    assert verify_overlay_dir(overlay_dir, check_hashes=True)["overlay_sha256"] == summary["overlay_sha256"]
    assert {p.name: p.read_bytes() for p in base_dir.iterdir() if p.is_file()} == base_before
    for name in ("embed_packed.safetensors", "head_packed.safetensors", "steering.safetensors", "layer_00_packed.safetensors", "ple_shard_00.bin"):
        assert (overlay_dir / name).is_symlink() and (overlay_dir / name).resolve() == (base_dir / name).resolve()
    assert detect_format(overlay_dir) == "qwen4-packed-1"
    assert inspect_model(overlay_dir)["weight_overlay"]["tensor_count"] == 7

    ref_dir = _make_standalone_ref(base_dir, tmp_path / "standalone_ref", swift_weights)
    monkeypatch.setenv("LAMQ_QWEN4_GPU_EMBED", "0")
    base_model, overlay_model, ref_model = Qwen4MLXModel(base_dir, kv_mode="q8_0"), Qwen4MLXModel(overlay_dir, kv_mode="q8_0"), Qwen4MLXModel(ref_dir, kv_mode="q8_0")
    try:
        assert qwen4_drafter_source(None, overlay_model) == mtp_dir
        gdn, fa = overlay_model.layers[0], overlay_model.layers[1]
        for lin in (gdn.out_proj, fa.q_proj, fa.o_proj):
            assert isinstance(lin, PackedQwen4LinearMLX) and lin.fmt == "fp16" and lin.codes.dtype == mx.bfloat16
        assert gdn._qkvz_w is not None and gdn._qkvz_w.dtype == mx.bfloat16
        assert gdn.in_proj_qkv is None and gdn.in_proj_z is None
        assert mx.array_equal(gdn._qkvz_w[: gdn._qkvz_split], swift_weights["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]).item()
        assert mx.array_equal(gdn._qkvz_w[gdn._qkvz_split :], swift_weights["model.language_model.layers.0.linear_attn.in_proj_z.weight"]).item()
        assert fa._kv_idx_w is not None and fa._kv_idx_w.dtype == mx.bfloat16
        s0, s1 = fa._kv_idx_splits
        assert mx.array_equal(fa._kv_idx_w[:s0], swift_weights["model.language_model.layers.1.self_attn.k_proj.weight"]).item()
        assert mx.array_equal(fa._kv_idx_w[s0:s1], swift_weights["model.language_model.layers.1.self_attn.v_proj.weight"]).item()

        # Verify overlay weights are materialised during __init__, not lazily on first forward.
        eager_dir = tmp_path / "eager_overlay"
        shutil.copytree(overlay_dir, eager_dir, symlinks=True)
        eager_model = Qwen4MLXModel(eager_dir, kv_mode="q8_0")
        try:
            for ov_file in eager_dir.glob("layer_*_overlay.safetensors"):
                ov_file.unlink()
            lg_eager, _ = eager_model.prefill([5, 19, 42], eager_model.make_cache(max_seq=32), chunk=3)
            mx.eval(lg_eager)
            assert not bool(mx.any(mx.isnan(lg_eager)).item())
        finally:
            eager_model.close()

        prompt = [5, 19, 42, 77, 13, 88, 101, 23, 64, 9, 17, 31, 55, 72]
        lg_base, _ = base_model.prefill(prompt, base_model.make_cache(max_seq=128), chunk=6)
        lg_ov, h_ov = overlay_model.prefill(prompt, overlay_model.make_cache(max_seq=128), chunk=6)
        lg_ref, h_ref = ref_model.prefill(prompt, ref_model.make_cache(max_seq=128), chunk=6)
        lg_full, _ = overlay_model.prefill(prompt, overlay_model.make_cache(max_seq=128), chunk=len(prompt))
        mx.eval(lg_base, lg_ov, h_ov, lg_ref, h_ref, lg_full)
        assert mx.array_equal(lg_ov, lg_ref).item() and mx.array_equal(h_ov, h_ref).item()
        assert not mx.array_equal(lg_ov, lg_base).item()
        assert mx.allclose(lg_ov, lg_full, atol=2e-2, rtol=1e-2).item()

        drafter = load_qwen4_drafter_mlx(mtp_dir, overlay_model)
        serial = [t for blk in stream_qwen4(overlay_model, prompt, max_tokens=10, eos_ids={-1}) for t in blk]
        assert [t for blk in stream_qwen4(overlay_model, prompt, max_tokens=10, drafter=drafter, eos_ids={-1}) for t in blk] == serial

        # Distinct prompt-cache disk identity sharing one cache_dir, while base fingerprint excludes overlay fields.
        fp_base, fp_ov = _qwen4_disk_fingerprint(base_model), _qwen4_disk_fingerprint(overlay_model)
        assert fp_base != fp_ov
        legacy_h = hashlib.sha256()
        p_base = base_dir.resolve()
        legacy_h.update(str(p_base).encode() + (p_base / "manifest.json").read_bytes() + (p_base / "config.json").read_bytes())
        legacy_h.update(f"|router={base_model.active_router_mode}|kv={base_model.kv_mode}|ple={p_base}".encode())
        if base_model.ple_reader is not None:
            legacy_h.update(f"|ple_id={json.dumps(base_model.ple_reader.cache_identity, separators=(',', ':'))}".encode())
        rc = base_model._repack_config
        legacy_h.update(f"|repack={rc[0]},{rc[1]},{rc[2]}|drafter=none".encode())
        assert fp_base == legacy_h.hexdigest()[:24]

        pc = Qwen4PromptCache(max_entries=0, min_tokens=4, cache_dir=tmp_path / "shared_cache")
        ov_s1: dict[str, Any] = {}
        ov_s2: dict[str, Any] = {}
        list(stream_qwen4(base_model, prompt, max_tokens=4, prompt_cache=pc, eos_ids={-1}))
        list(stream_qwen4(overlay_model, prompt, max_tokens=4, prompt_cache=pc, stats_out=ov_s1, eos_ids={-1}))
        list(stream_qwen4(overlay_model, prompt + [11], max_tokens=4, prompt_cache=pc, stats_out=ov_s2, eos_ids={-1}))
        assert ov_s1["prompt_cached_tokens"] == 0 and ov_s2["prompt_cached_tokens"] == len(prompt) - 1

        reloaded = Qwen4MLXModel(overlay_dir, kv_mode="q8_0")
        try:
            assert _qwen4_disk_fingerprint(reloaded) == fp_ov
        finally:
            reloaded.close()
        ov0 = overlay_dir / "layer_00_overlay.safetensors"
        st = ov0.stat()
        os.utime(ov0, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        assert _qwen4_disk_fingerprint(overlay_model) != fp_ov
    finally:
        base_model.close()
        overlay_model.close()
        ref_model.close()


def test_remote_http_byte_range_and_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    base_dir, _ = _build_synthetic_qwen4_and_mtp(tmp_path)
    swift_dir = tmp_path / "swift_src"
    _make_swift_source(base_dir, swift_dir, sharded=True)
    local_sha = build_swift_overlay(tmp_path / "local_out", base_dir=base_dir, swift_source=swift_dir, quiet=True)["overlay_sha256"]

    repo_id = "example-org/Swift-Qwen4-Test"
    with _MockHFServer(swift_dir, repo_id, _TEST_REV) as srv:
        srv.expire_once = True
        srv.transient_left = 1
        remote_out = tmp_path / "remote_out"
        remote_sum = build_swift_overlay(
            remote_out, base_dir=base_dir, swift_source=repo_id, swift_revision=_TEST_REV, hf_base_url=srv.base_url, quiet=True,
        )
        assert remote_sum["overlay_sha256"] == local_sha
        assert verify_overlay_dir(remote_out, check_hashes=True)["overlay_sha256"] == local_sha
        assert len(srv.range_requests) >= 11
        assert all(a is None for a in srv.auth_seen)  # Public reads never send implicit credentials.

        from runtime_mlx.qwen4 import swift_overlay as mod

        monkeypatch.setattr(mod, "PINNED_SWIFT_SHARDS", srv.pinned_shards())
        monkeypatch.setattr(mod, "DEFAULT_SWIFT_REPO", repo_id)
        monkeypatch.setattr(mod, "DEFAULT_SWIFT_REVISION", _TEST_REV)

        for mode, exc_t, pat in (
            ("wrong_oid", RuntimeError, "OID mismatch"),
            ("wrong_size", RuntimeError, "size mismatch"),
            ("ignore_range", RuntimeError, "non-partial HTTP 200"),
            ("bad_content_range", RuntimeError, "Content-Range mismatch"),
            ("wrong_commit", RuntimeError, "Commit mismatch"),
            ("drift_etag", RuntimeError, "ETag changed"),
            ("truncate_body", EOFError, "Truncated HTTP 206"),
        ):
            srv.mode, srv.range_hits = mode, 0
            out = tmp_path / f"fail_{mode}"
            with pytest.raises(exc_t, match=pat):
                build_swift_overlay(out, base_dir=base_dir, swift_source=repo_id, swift_revision=_TEST_REV, hf_base_url=srv.base_url, quiet=True)
            assert not (out / "manifest.json").exists()

    with pytest.raises(ValueError, match="pinned 40-character"):
        build_swift_overlay(tmp_path / "bad_rev", base_dir=base_dir, swift_source=repo_id, swift_revision="main", quiet=True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
        build_swift_overlay(tmp_path / "offline_remote", base_dir=base_dir, swift_source=repo_id, swift_revision=_TEST_REV, quiet=True)


def test_safe_force_invalid_inputs_and_malformed_declarations(tmp_path: Path):
    base_dir, _ = _build_synthetic_qwen4_and_mtp(tmp_path)
    swift_dir = tmp_path / "swift_good"
    _make_swift_source(base_dir, swift_dir, sharded=True)

    # Path and --force safety: never overwrite base, nested dirs, unrelated files, subdirs, or HF snapshots.
    for bad_out in (base_dir, base_dir / "nested"):
        with pytest.raises(ValueError, match="separate"):
            build_swift_overlay(bad_out, base_dir=base_dir, swift_source=swift_dir, force=True, quiet=True)

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "keep.txt").write_text("do not touch", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        build_swift_overlay(unrelated, base_dir=base_dir, swift_source=swift_dir, quiet=True)
    with pytest.raises(FileExistsError, match="unrelated file"):
        build_swift_overlay(unrelated, base_dir=base_dir, swift_source=swift_dir, force=True, quiet=True)

    with_sub = tmp_path / "with_sub"
    (with_sub / "child").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="subdirectory"):
        build_swift_overlay(with_sub, base_dir=base_dir, swift_source=swift_dir, force=True, quiet=True)

    other_base = tmp_path / "other_base"
    shutil.copytree(base_dir, other_base)
    with pytest.raises(FileExistsError, match="non-overlay"):
        build_swift_overlay(other_base, base_dir=base_dir, swift_source=swift_dir, force=True, quiet=True)

    sym_snap = tmp_path / "sym_snap"
    sym_snap.mkdir()
    for fp in base_dir.iterdir():
        if fp.is_file():
            os.symlink(fp, sym_snap / fp.name)
    with pytest.raises(FileExistsError, match="symlinked manifest"):
        build_swift_overlay(sym_snap, base_dir=base_dir, swift_source=swift_dir, force=True, quiet=True)

    # Valid --force rebuild succeeds on both completed and interrupted overlay directories,
    # and an existing verified overlay can be reused offline as --swift for another base checkpoint.
    valid_ov = tmp_path / "valid_ov"
    orig_sum = build_swift_overlay(valid_ov, base_dir=base_dir, swift_source=swift_dir, quiet=True)
    build_swift_overlay(valid_ov, base_dir=base_dir, swift_source=swift_dir, force=True, quiet=True)
    (valid_ov / "manifest.json").unlink()  # Interrupted build
    build_swift_overlay(valid_ov, base_dir=base_dir, swift_source=swift_dir, force=True, quiet=True)
    assert verify_overlay_dir(valid_ov, check_hashes=True)["tensor_count"] == 7

    reused_ov = tmp_path / "reused_ov"
    reused_sum = build_swift_overlay(reused_ov, base_dir=other_base, swift_source=valid_ov, quiet=True)
    assert reused_sum["overlay_sha256"] == orig_sum["overlay_sha256"]
    assert reused_sum["overlay_source"] == "local_overlay"
    assert verify_overlay_dir(reused_ov, check_hashes=True)["overlay_sha256"] == orig_sum["overlay_sha256"]

    # Single-file Swift + CLI verify-only tamper detection.
    single_swift = tmp_path / "swift_single"
    _make_swift_source(base_dir, single_swift, sharded=False)
    single_ov = tmp_path / "single_ov"
    assert swift_overlay_main(["-o", str(single_ov), "--base", str(base_dir), "--swift", str(single_swift), "--quiet"]) == 0
    assert swift_overlay_main(["-o", str(single_ov), "--verify-only"]) == 0
    ov0 = single_ov / "layer_00_overlay.safetensors"
    raw = bytearray(ov0.read_bytes())
    raw[-1] ^= 0x01
    ov0.write_bytes(bytes(raw))
    assert swift_overlay_main(["-o", str(single_ov), "--verify-only"]) == 1

    # Invalid Swift dtype/shape, split base, stacked overlay, and steering LoRA conflict fail cleanly.
    bad_dt = tmp_path / "bad_dt"
    _make_swift_source(base_dir, bad_dt, bad_dtype_key="model.language_model.layers.0.linear_attn.in_proj_z.weight")
    with pytest.raises(ValueError, match="Expected BF16"):
        build_swift_overlay(tmp_path / "o_dt", base_dir=base_dir, swift_source=bad_dt, quiet=True)
    bad_shp = tmp_path / "bad_shp"
    _make_swift_source(base_dir, bad_shp, bad_shape_key="model.language_model.layers.1.self_attn.q_proj.weight")
    with pytest.raises(ValueError, match="Expected shape"):
        build_swift_overlay(tmp_path / "o_shp", base_dir=base_dir, swift_source=bad_shp, quiet=True)
    with pytest.raises(ValueError, match="already a weight overlay"):
        build_swift_overlay(tmp_path / "o_stack", base_dir=valid_ov, swift_source=swift_dir, quiet=True)

    lora_base = tmp_path / "lora_base"
    shutil.copytree(base_dir, lora_base)
    st = mx.load(str(lora_base / "steering.safetensors"))
    st["lora.0.linear_attn.in_proj_qkv.A"] = mx.zeros((4, 256), dtype=mx.float32)
    mx.save_safetensors(str(lora_base / "steering.safetensors"), st)
    with pytest.raises(ValueError, match="lora.0.linear_attn.in_proj_qkv.A"):
        build_swift_overlay(tmp_path / "o_lora", base_dir=lora_base, swift_source=swift_dir, quiet=True)

    # Load-time rejection of malformed overlay declarations and corrupt files.
    def _clone(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(valid_ov, dst, symlinks=True)
        return dst

    for idx, bad_val in enumerate((False, "", "bad", [], {}, {"version": True, "kind": "layer_linear_overlay", "layer_file_pattern": "layer_{layer:02d}_overlay.safetensors"}, {"version": 1, "kind": "layer_linear_overlay", "layer_file_pattern": "static_{layer:.0s}.safetensors"}, {"version": 1, "kind": "layer_linear_overlay", "layer_file_pattern": "../layer_{layer:02d}_overlay.safetensors"}, {"version": 1, "kind": "layer_linear_overlay", "layer_file_pattern": "layer_{layer:02d}_overlay.safetensors", "tensor_count": True})):
        d = _clone(f"malformed_{idx}")
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        m["weight_overlay"] = bad_val
        (d / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(ValueError):
            Qwen4MLXModel(d)

    missing = _clone("load_missing")
    (missing / "layer_01_overlay.safetensors").unlink()
    with pytest.raises(FileNotFoundError):
        Qwen4MLXModel(missing)

    trunc = _clone("load_trunc")
    f0 = trunc / "layer_00_overlay.safetensors"
    f0.write_bytes(f0.read_bytes()[:-16])
    with pytest.raises(ValueError):
        Qwen4MLXModel(trunc)

    wrong_dt = _clone("load_wrong_dt")
    t0 = mx.load(str(wrong_dt / "layer_00_overlay.safetensors"))
    t0["lin.linear_attn.out_proj.dense"] = t0["lin.linear_attn.out_proj.dense"].astype(mx.float16)
    mx.save_safetensors(str(wrong_dt / "layer_00_overlay.safetensors"), t0)
    with pytest.raises(ValueError, match="Expected BF16"):
        Qwen4MLXModel(wrong_dt)


def test_hf_cache_lookup_python_m_cli_runtime_and_serve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
):
    base_src, mtp_dir = _build_synthetic_qwen4_and_mtp(tmp_path)
    bm = json.loads((base_src / "manifest.json").read_text(encoding="utf-8"))
    bm["mtp_repo"] = str(mtp_dir)
    (base_src / "manifest.json").write_text(json.dumps(bm), encoding="utf-8")

    hf_home = tmp_path / "hf_home"
    blobs = hf_home / "hub" / ("models--" + DEFAULT_BASE_REPO.replace("/", "--")) / "blobs"
    snap = blobs.parent / "snapshots" / DEFAULT_BASE_REVISION
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    for fp in base_src.iterdir():
        if fp.is_file():
            shutil.copy2(fp, blobs / f"blob_{fp.name}")
            os.symlink(Path("../..") / "blobs" / f"blob_{fp.name}", snap / fp.name)

    assert resolve_local_base_dir(None, hf_home=hf_home) == snap
    with pytest.raises(FileNotFoundError, match="Pass --base"):
        resolve_local_base_dir(None, hf_home=tmp_path / "empty_hf")

    swift_dir, out_dir = tmp_path / "swift_src", tmp_path / "hf_overlay"
    _make_swift_source(base_src, swift_dir, sharded=True)
    env = {**os.environ, "PYTHONPATH": _REPO_ROOT, "HF_HOME": str(hf_home)}
    proc = subprocess.run(
        [sys.executable, "-W", "error", "-m", "runtime_mlx.qwen4.swift_overlay", "-o", str(out_dir), "--swift", str(swift_dir), "--quiet"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["tensor_count"] == 7
    assert (out_dir / "layer_00_packed.safetensors").resolve(strict=True) == (blobs / "blob_layer_00_packed.safetensors").resolve()
    ov_meta = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["weight_overlay"]
    assert (ov_meta["base_repo"], ov_meta["base_revision"]) == (DEFAULT_BASE_REPO, DEFAULT_BASE_REVISION)
    assert str(tmp_path) not in json.dumps(ov_meta)

    assert lamq_cli.main(["info", str(out_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["weight_overlay"]["hybrid"] is True

    class _TinyTok:
        eos_token_id, unk_token_id, chat_template = 255, 0, "reasoning_effort"
        apply_chat_template = lambda self, msgs, *, tokenize=True, **kw: [5, 19, 42, 77, 13, 88] if tokenize else "hi"  # noqa: E731
        encode = lambda self, text, add_special_tokens=False: [5, 19, 42, 77, 13, 88]  # noqa: E731
        decode = lambda self, ids, skip_special_tokens=True: " ".join(str(i) for i in ids)  # noqa: E731
        convert_tokens_to_ids = lambda self, tok: 255 if tok == "<|im_end|>" else -1  # noqa: E731

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _TinyTok())
    rt = Runtime.load(out_dir, global_kv="q8_0")
    try:
        assert rt.drafter is not None and list(rt.stream("hi", max_tokens=6, temp=0.7, top_k=20, seed=42))[-1].generation_tokens > 0
    finally:
        rt.model.close()

    ap = argparse.ArgumentParser()
    add_serve_args(ap)
    eng = Engine(ap.parse_args([str(out_dir), "--prompt-cache", "0", "--prompt-cache-dir", str(tmp_path / "srv_cache")]))
    try:
        job = eng.prepare({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "temperature": 0.0})
        usage, finish = eng.run(job, lambda *a: None, lambda: False)
        assert usage["completion_tokens"] == 4 and finish in ("stop", "length")
    finally:
        eng.close()


def test_ensure_swift_overlay_cache_reuse_progress_and_cli_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from runtime_mlx.cli_args import qwen4_load_kwargs
    from runtime_mlx.server.app import ServerState, _default_model_id, resolve_model_with_progress

    base_dir, mtp_dir = _build_synthetic_qwen4_and_mtp(tmp_path)
    bm = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    bm["mtp_repo"] = str(mtp_dir)
    (base_dir / "manifest.json").write_text(json.dumps(bm), encoding="utf-8")

    other_base = tmp_path / "other_base"
    shutil.copytree(base_dir, other_base)

    swift_dir = tmp_path / "swift_src"
    _make_swift_source(base_dir, swift_dir, sharded=True)
    hf_home = tmp_path / "hf_home"
    monkeypatch.setenv("HF_HOME", str(hf_home))

    repo_id = "example-org/Swift-Qwen4-Test"
    with _MockHFServer(swift_dir, repo_id, _TEST_REV) as srv:
        from runtime_mlx.qwen4 import swift_overlay as mod

        monkeypatch.setattr(mod, "PINNED_SWIFT_SHARDS", srv.pinned_shards())
        monkeypatch.setattr(mod, "DEFAULT_SWIFT_REPO", repo_id)
        monkeypatch.setattr(mod, "DEFAULT_SWIFT_REVISION", _TEST_REV)

        # Cancellation mid-build leaves no manifest.json and subsequent call recovers cleanly.
        cancel_calls = [0]

        def _cancel_after_two() -> bool:
            cancel_calls[0] += 1
            return cancel_calls[0] > 2

        with pytest.raises(RuntimeError, match="cancelled"):
            ensure_swift_overlay(
                base_dir, hf_home=hf_home, swift_source=repo_id, swift_revision=_TEST_REV,
                hf_base_url=srv.base_url, cancel_check=_cancel_after_two, quiet=True,
            )
        expected_dir = default_swift_overlay_dir(base_dir, hf_home=hf_home, swift_revision=_TEST_REV)
        assert not (expected_dir / "manifest.json").exists()

        # Full build reports monotonic byte progress and caches inside <hf_home>/lamq6-overlays/.
        progress_events: list[tuple[int, int, str]] = []
        ov_dir = ensure_swift_overlay(
            base_dir, hf_home=hf_home, swift_source=repo_id, swift_revision=_TEST_REV,
            hf_base_url=srv.base_url,
            progress_cb=lambda done, total, label: progress_events.append((done, total, label)),
            quiet=True,
        )
        assert ov_dir == expected_dir
        assert verify_overlay_dir(ov_dir, check_hashes=True)["tensor_count"] == 7
        assert len(progress_events) >= 2
        assert all(a[0] <= b[0] for a, b in zip(progress_events, progress_events[1:]))
        assert progress_events[-1][0] == progress_events[-1][1] > 0

        # Second call reuses the cached overlay with zero network requests and zero progress callbacks.
        hits_before = srv.range_hits
        recheck_events: list[tuple[int, int, str]] = []
        assert ensure_swift_overlay(
            base_dir, hf_home=hf_home, swift_source=repo_id, swift_revision=_TEST_REV,
            hf_base_url=srv.base_url,
            progress_cb=lambda d, t, lbl: recheck_events.append((d, t, lbl)),
            quiet=True,
        ) == ov_dir
        assert srv.range_hits == hits_before
        assert recheck_events == []

        # Passing an already-built overlay directory is idempotent.
        assert ensure_swift_overlay(ov_dir, hf_home=hf_home, quiet=True) == ov_dir

        # Building for a second tier automatically reuses the cached sibling overlay offline.
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        ov_other = ensure_swift_overlay(
            other_base, hf_home=hf_home, swift_source=repo_id, swift_revision=_TEST_REV,
            hf_base_url=srv.base_url, quiet=True,
        )
        assert ov_other != ov_dir
        assert verify_overlay_dir(ov_other, check_hashes=True)["overlay_source"] == "local_overlay"
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

        # Split checkpoints are rejected cleanly.
        split_base = tmp_path / "split_base"
        shutil.copytree(base_dir, split_base)
        sm = json.loads((split_base / "manifest.json").read_text(encoding="utf-8"))
        sm["format"] = "qwen4-packed-1-split"
        (split_base / "manifest.json").write_text(json.dumps(sm), encoding="utf-8")
        with pytest.raises(ValueError, match="split checkpoints are not supported"):
            ensure_swift_overlay(split_base, hf_home=hf_home, quiet=True)

        # resolve_model_with_progress reports Swift overlay state and _default_model_id adds Swift- prefix.
        assert _default_model_id("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB", swift=True) == "Swift-Qwen4-35B-A3B-LookAtMyQuant-11.8GB"
        assert _default_model_id("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB", swift=False) == "Qwen4-35B-A3B-LookAtMyQuant-11.8GB"
        assert _default_model_id("/tmp/Swift-Qwen4-custom", swift=True) == "Swift-Qwen4-custom"

        state = ServerState(model=str(base_dir), model_id="test", swift_overlay=True, phase="starting")
        resolved = resolve_model_with_progress(str(base_dir), state, swift=True)
        assert Path(resolved) == ov_dir
        assert state.snapshot()["swift_overlay"] is True

        # Reject split catalog repo ID upfront before downloading.
        with pytest.raises(ValueError, match="split checkpoints are not supported"):
            resolve_model_with_progress(
                "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB", state, swift=True,
            )

        # Verify CLI parsers register --swift across generate, chat, serve, and benchmark.
        parser = lamq_cli.build_parser()
        for sub_argv in (
            ["generate", str(base_dir), "--swift", "-p", "hi"],
            ["chat", str(base_dir), "--swift"],
            ["serve", str(base_dir), "--swift"],
            ["benchmark", str(base_dir), "--prompt", "hi", "--swift"],
        ):
            parsed = parser.parse_args(sub_argv)
            assert parsed.swift is True
            assert qwen4_load_kwargs(parsed)["swift"] is True

        # Runtime.load(..., swift=True) resolves and loads the cached overlay cleanly.
        class _TinyTok:
            eos_token_id, unk_token_id, chat_template = 255, 0, "reasoning_effort"
            apply_chat_template = lambda self, msgs, *, tokenize=True, **kw: [5, 19, 42] if tokenize else "hi"  # noqa: E731
            encode = lambda self, text, add_special_tokens=False: [5, 19, 42]  # noqa: E731
            decode = lambda self, ids, skip_special_tokens=True: "ok"  # noqa: E731
            convert_tokens_to_ids = lambda self, tok: 255 if tok == "<|im_end|>" else -1  # noqa: E731

        import transformers

        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _TinyTok())
        rt = Runtime.load(base_dir, swift=True, global_kv="q8_0")
        try:
            assert rt.model_path == ov_dir
            assert rt.model.manifest.get("weight_overlay") is not None
        finally:
            rt.model.close()
