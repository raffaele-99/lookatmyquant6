"""Integration tests for server management APIs: sysmem telemetry, catalog, unload/load lifecycle, settings, and static UI."""

from __future__ import annotations

import argparse
import http.client
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from runtime_mlx.catalog import MISTRAL5_CATALOG, QWEN4_CATALOG
from runtime_mlx.server import (
    BoundedHTTPServer,
    ModelLifecycleManager,
    RuntimeSettings,
    ServerState,
    add_serve_args,
    make_handler,
)


def _call(
    port: int,
    method: str,
    path: str,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10.0)
    try:
        hdrs = dict(headers or {})
        payload = raw_body
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _make_base_args(model: str, **overrides) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    add_serve_args(p)
    args = p.parse_args([model, "--no-warmup"])
    for k, v in overrides.items():
        setattr(args, k, v)
    return args


def _make_local_checkpoint(root: Path, name: str, fmt: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"format": fmt}), encoding="utf-8")
    (d / "weights.bin").write_bytes(b"0" * 2048)
    return d


def _make_hf_cached_repo(hf_home: Path, repo_id: str, fmt: str, size_bytes: int = 4096) -> Path:
    repo_dir = hf_home / "hub" / ("models--" + repo_id.replace("/", "--"))
    snap = repo_dir / "snapshots" / "rev123"
    blobs = repo_dir / "blobs"
    snap.mkdir(parents=True, exist_ok=True)
    blobs.mkdir(parents=True, exist_ok=True)
    (snap / "manifest.json").write_text(json.dumps({"format": fmt}), encoding="utf-8")
    (blobs / "blob0").write_bytes(b"x" * size_bytes)
    return snap


class StubEngine:
    """Lightweight stub engine tracking load args, close calls, and active inference blocking."""

    def __init__(self, args: argparse.Namespace, *, fmt: str = "qwen4-packed-1", max_pos: int = 262144) -> None:
        self.args = argparse.Namespace(**vars(args))
        self.fmt = fmt
        self.drafter = object() if getattr(args, "drafter", None) is not False else None
        self.closed = False
        self.warmed = False
        self.prompt_cache = None
        self.m = SimpleNamespace(
            packed_dir=Path(str(args.model)),
            kv_mode="fp8" if fmt.startswith("mistral5") else (getattr(args, "global_kv", None) or "q8_0"),
            config=SimpleNamespace(max_position_embeddings=max_pos),
            embed=SimpleNamespace(_gpu_dense=None),
        )
        from runtime_mlx.model_config import model_defaults_for_format

        defaults = model_defaults_for_format(fmt)
        if getattr(self.args, "context", None) is None:
            self.args.context = min(defaults.default_context, max_pos)
        eff = defaults.sampling.resolve(
            temp=getattr(self.args, "temp", None),
            top_p=getattr(self.args, "top_p", None),
            top_k=getattr(self.args, "top_k", None),
            min_p=getattr(self.args, "min_p", None),
        )
        self.args.temp = eff.temp
        self.args.top_p = eff.top_p
        self.args.top_k = eff.top_k
        self.args.min_p = eff.min_p
        self.block_event: threading.Event | None = None
        self.release_event: threading.Event | None = None

    def warmup(self) -> None:
        self.warmed = True

    def close(self) -> None:
        self.closed = True
        self.m = None
        self.drafter = None
        self.prompt_cache = None

    def prepare(self, req: dict) -> dict:
        return {"hold": req.get("messages", [{}])[0].get("content") == "hold"}

    def run(self, job: dict, emit, gone):
        if job.get("hold") and self.block_event is not None and self.release_event is not None:
            self.block_event.set()
            self.release_event.wait(5.0)
        emit("content", "ok")
        return {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}, "stop"


def _wait_phase(port: int, targets: set[str], timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        st, _, raw = _call(port, "GET", "/v1/status")
        assert st == 200
        last = json.loads(raw)
        if last.get("phase") in targets:
            return last
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for phase in {targets}; last={last}")


def test_catalog_and_status_system_memory(tmp_path: Path) -> None:
    hf_home = tmp_path / "hf"
    q4_14 = QWEN4_CATALOG[1]  # 14.0GB
    m5_24 = MISTRAL5_CATALOG[2]  # Nano 24GB
    _make_hf_cached_repo(hf_home, q4_14.repo_id, "qwen4-packed-1", size_bytes=8192)
    _make_hf_cached_repo(hf_home, m5_24.repo_id, "mistral5-nano-lamq-v1", size_bytes=16384)
    custom_dir = _make_local_checkpoint(tmp_path, "custom-qwen4", "qwen4-packed-1")

    base_args = _make_base_args(str(custom_dir))
    eng = StubEngine(base_args)
    state = ServerState(
        model=str(custom_dir),
        model_id="custom-qwen4",
        host="127.0.0.1",
        phase="ready",
        engine=eng,
        management_enabled=True,
        settings=RuntimeSettings.from_args(base_args),
    )
    lifecycle = ModelLifecycleManager(
        state=state,
        base_args=base_args,
        engine_factory=lambda a: StubEngine(a),
        hf_home=str(hf_home),
    )
    srv = BoundedHTTPServer(
        ("127.0.0.1", 0),
        make_handler(eng, "custom-qwen4", state=state, lifecycle=lifecycle, hf_home=str(hf_home)),
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port
        st, _, raw = _call(port, "GET", "/v1/status")
        assert st == 200
        snap = json.loads(raw)
        assert snap["management_enabled"] is True
        sm = snap["system_memory"]
        assert sm["total_bytes"] > 0
        assert sm["available_bytes"] >= 0
        assert "swap_used_bytes" in sm and "pressure" in sm

        st, _, raw = _call(port, "GET", "/v1/catalog")
        assert st == 200
        cat = json.loads(raw)
        assert cat["hardware"]["total_ram_bytes"] > 0
        assert cat["switch_available_bytes"] >= 0
        by_id = {m["id"]: m for m in cat["models"]}
        assert by_id[q4_14.repo_id]["downloaded"] is True
        assert by_id[q4_14.repo_id]["disk_bytes"] == 8192
        assert by_id[m5_24.repo_id]["downloaded"] is True
        assert by_id[m5_24.repo_id]["available_presets"] == ["auto", "all", "24gb_mac", "16gb", "12gb"]
        assert "24gb_mac" in by_id[m5_24.repo_id]["preset_memory_gb"]
        assert str(custom_dir) in by_id and by_id[str(custom_dir)]["source"] == "local"
        assert by_id[str(custom_dir)]["active"] is True

        # ?downloaded_only=true filters catalog cleanly.
        st_dl, _, raw_dl = _call(port, "GET", "/v1/catalog?downloaded_only=true")
        assert st_dl == 200
        dl_models = json.loads(raw_dl)["models"]
        assert all(m["downloaded"] for m in dl_models)
        assert {m["id"] for m in dl_models} == {q4_14.repo_id, m5_24.repo_id, str(custom_dir)}
    finally:
        lifecycle.close_all()
        srv.shutdown()
        srv.server_close()


def test_unload_and_switch_lifecycle_and_busy_guards(tmp_path: Path) -> None:
    hf_home = tmp_path / "hf"
    cache_dir = tmp_path / "prompt_cache"
    cache_dir.mkdir()
    (cache_dir / "qwen4_1_aa.safetensors").write_bytes(b"1" * 512)
    (cache_dir / "keep.txt").write_text("keep", encoding="utf-8")

    q4_14 = QWEN4_CATALOG[1]
    m5_24 = MISTRAL5_CATALOG[2]
    _make_hf_cached_repo(hf_home, q4_14.repo_id, "qwen4-packed-1")
    _make_hf_cached_repo(hf_home, m5_24.repo_id, "mistral5-nano-lamq-v1")

    base_args = _make_base_args(q4_14.repo_id, context=262144, global_kv="q8_0", prompt_cache_dir=str(cache_dir))
    created: list[StubEngine] = []
    events: list[str] = []

    def engine_factory(a: argparse.Namespace) -> StubEngine:
        is_m5 = "Mistral-5-Nano" in str(a.model) or "mistral5" in str(a.model).lower()
        fmt = "mistral5-nano-lamq-v1" if is_m5 else "qwen4-packed-1"
        max_pos = 131072 if is_m5 else 262144
        # Verify previous engine was closed BEFORE the new engine is instantiated (never 2 models in RAM).
        assert all(prev.closed for prev in created), "previous engine must be closed before loading next model"
        events.append(f"load:{fmt}")
        eng = StubEngine(a, fmt=fmt, max_pos=max_pos)
        created.append(eng)
        return eng

    initial_eng = StubEngine(base_args, fmt="qwen4-packed-1", max_pos=262144)
    created.append(initial_eng)
    state = ServerState(
        model=q4_14.repo_id,
        model_id="Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
        host="127.0.0.1",
        phase="ready",
        engine=initial_eng,
        management_enabled=True,
        settings=RuntimeSettings.from_args(base_args),
        prompt_cache_dir=str(cache_dir),
    )
    lifecycle = ModelLifecycleManager(
        state=state,
        base_args=base_args,
        engine_factory=engine_factory,
        hf_home=str(hf_home),
    )
    srv = BoundedHTTPServer(
        ("127.0.0.1", 0),
        make_handler(initial_eng, state.model_id, state=state, lifecycle=lifecycle, hf_home=str(hf_home)),
    )
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port

        # 1. Active generation blocks both unload and switch with HTTP 409.
        entered = threading.Event()
        release = threading.Event()
        initial_eng.block_event = entered
        initial_eng.release_event = release
        holder = threading.Thread(
            target=lambda: _call(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hold"}]})
        )
        holder.start()
        assert entered.wait(5.0)
        assert _call(port, "POST", "/v1/model/unload")[0] == 409
        assert _call(port, "POST", "/v1/model/load", {"model": m5_24.repo_id})[0] == 409
        release.set()
        holder.join(timeout=5.0)

        # 2. Pre-flight validation rejects invalid/not-downloaded models BEFORE unloading active model.
        st_ndl, _, raw_ndl = _call(port, "POST", "/v1/model/load", {"model": QWEN4_CATALOG[0].repo_id})
        assert st_ndl == 400 and json.loads(raw_ndl)["error"]["type"] == "model_not_downloaded"
        assert state.is_ready and not initial_eng.closed

        st_sw, _, _ = _call(port, "POST", "/v1/model/load", {"model": m5_24.repo_id, "swift": True})
        assert st_sw == 400 and state.is_ready and not initial_eng.closed

        # 3. Synchronous unload releases engine, transitions to unloaded, keeps server alive.
        with patch("gc.collect") as mock_gc:
            st_un, _, raw_un = _call(port, "POST", "/v1/model/unload")
            assert st_un == 200
            body_un = json.loads(raw_un)
            assert body_un["status"] == "unloaded" and body_un["phase"] == "unloaded"
            assert body_un["already_unloaded"] is False
            assert initial_eng.closed is True
            assert mock_gc.call_count >= 1

        # Idempotent second unload (also accepts `{}`).
        st_un2, _, raw_un2 = _call(port, "POST", "/v1/model/unload", body={})
        assert st_un2 == 200 and json.loads(raw_un2)["already_unloaded"] is True

        # Unloaded state semantics across endpoints.
        assert _call(port, "GET", "/health")[0] == 503
        st_m, _, raw_m = _call(port, "GET", "/v1/models")
        assert st_m == 200 and json.loads(raw_m) == {"object": "list", "data": []}
        st_chat, _, raw_chat = _call(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        assert st_chat == 503 and json.loads(raw_chat)["error"]["type"] == "model_unloaded"

        # Cache clear still works cleanly when unloaded.
        st_cc, _, raw_cc = _call(port, "POST", "/v1/cache/clear")
        assert st_cc == 200 and json.loads(raw_cc)["removed_files"] == 1
        assert (cache_dir / "keep.txt").is_file()

        # 4. Switch from unloaded -> Mistral 5 Nano (verifies Qwen4 global_kv/262K context do not leak).
        st_load, _, raw_load = _call(
            port,
            "POST",
            "/v1/model/load",
            {"model": "nano-24gb", "preset": "24gb_mac"},
        )
        assert st_load == 202
        assert json.loads(raw_load)["model"] == m5_24.repo_id

        ready_snap = _wait_phase(port, {"ready", "error"})
        assert ready_snap["phase"] == "ready", ready_snap
        assert ready_snap["model"] == m5_24.repo_id
        assert ready_snap["context_length"] == 131072
        assert ready_snap["kv_mode"] == "fp8"
        assert ready_snap["preset"] == "24gb_mac"

        # Dynamic model_id updated in /v1/models and settings reflect Mistral 5 family defaults!
        models_after = json.loads(_call(port, "GET", "/v1/models")[2])
        assert models_after["data"][0]["id"] == "Mistral-5-Nano-LookAtMyQuant-24GB"
        assert models_after["data"][1]["id"] == "Mistral5-Nano"
        settings_m5 = json.loads(_call(port, "GET", "/v1/settings")[2])
        assert settings_m5["sampling"]["effective"]["min_p"] == 0.005
        assert settings_m5["sampling"]["effective"]["top_k"] == 0
        assert settings_m5["reasoning_effort"] in settings_m5["available_reasoning_efforts"]
        assert settings_m5["reasoning_effort"] == "high"
        assert settings_m5["available_reasoning_efforts"] == ["low", "high", "max"]

        # 5. Direct switch Mistral 5 -> Qwen4 14GB closes Mistral 5 BEFORE loading Qwen4!
        st_sw2, _, _ = _call(port, "POST", "/v1/model/load", {"model": q4_14.repo_id})
        assert st_sw2 == 202
        ready_q4 = _wait_phase(port, {"ready", "error"})
        assert ready_q4["phase"] == "ready", ready_q4
        assert ready_q4["model"] == q4_14.repo_id
        assert created[1].closed is True
        settings_q4 = json.loads(_call(port, "GET", "/v1/settings")[2])
        assert settings_q4["sampling"]["effective"]["top_k"] == 20
        assert settings_q4["sampling"]["effective"]["top_p"] == 0.95
        assert settings_q4["reasoning_effort"] in settings_q4["available_reasoning_efforts"]
        assert settings_q4["reasoning_effort"] == "high"
        assert settings_q4["available_reasoning_efforts"] == ["off", "low", "high", "xhigh"]
    finally:
        lifecycle.close_all()
        srv.shutdown()
        srv.server_close()


def test_load_error_keeps_server_alive_and_recoverable(tmp_path: Path) -> None:
    d_bad = _make_local_checkpoint(tmp_path, "bad-model", "qwen4-packed-1")
    d_good = _make_local_checkpoint(tmp_path, "good-model", "qwen4-packed-1")
    base_args = _make_base_args(str(d_good))

    def flaky_factory(a: argparse.Namespace) -> StubEngine:
        if "bad-model" in str(a.model):
            raise RuntimeError("simulated OOM during load")
        return StubEngine(a)

    state = ServerState(
        model=None,
        model_id=None,
        host="127.0.0.1",
        phase="unloaded",
        engine=None,
        management_enabled=True,
        settings=RuntimeSettings.from_args(base_args),
    )
    lifecycle = ModelLifecycleManager(state=state, base_args=base_args, engine_factory=flaky_factory)
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(None, "", state=state, lifecycle=lifecycle))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port
        assert _call(port, "POST", "/v1/model/load", {"model": str(d_bad)})[0] == 202
        err_snap = _wait_phase(port, {"error"})
        assert err_snap["status"] == "error" and "simulated OOM" in err_snap["error"]

        # Recover directly into good model without restarting the server.
        assert _call(port, "POST", "/v1/model/load", {"model": str(d_good)})[0] == 202
        ok_snap = _wait_phase(port, {"ready", "error"})
        assert ok_snap["phase"] == "ready"
        assert _call(port, "GET", "/health")[0] == 200
    finally:
        lifecycle.close_all()
        srv.shutdown()
        srv.server_close()


def test_load_external_volume_safety_checks(tmp_path: Path) -> None:
    fake_vols = tmp_path / "Volumes"
    fake_vols.mkdir()
    base_args = _make_base_args(QWEN4_CATALOG[1].repo_id)
    state = ServerState(model=None, model_id=None, phase="unloaded", settings=RuntimeSettings.from_args(base_args))
    lifecycle = ModelLifecycleManager(
        state=state,
        base_args=base_args,
        engine_factory=lambda a: StubEngine(a),
        hf_home="/Volumes/UnpluggedSSD/hf",
        volumes_root=fake_vols,
        is_mounted=lambda _p: False,
    )
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(None, "", state=state, lifecycle=lifecycle))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port
        st, _, raw = _call(
            port,
            "POST",
            "/v1/model/load",
            {"model": QWEN4_CATALOG[1].repo_id, "allow_download": True},
        )
        assert st == 400
        err = json.loads(raw)["error"]
        assert err["type"] == "storage_unavailable" and "UnpluggedSSD" in err["message"]
    finally:
        lifecycle.close_all()
        srv.shutdown()
        srv.server_close()


def test_live_runtime_settings_patch_validation_and_reset(tmp_path: Path) -> None:
    base_args = _make_base_args("local-qwen4")
    eng = StubEngine(base_args, fmt="qwen4-packed-1", max_pos=262144)
    state = ServerState(
        model="local-qwen4",
        model_id="local-qwen4",
        phase="ready",
        engine=eng,
        management_enabled=True,
        settings=RuntimeSettings.from_args(base_args),
    )
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(eng, "local-qwen4", state=state))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port
        st, _, raw = _call(port, "GET", "/v1/settings")
        assert st == 200
        s0 = json.loads(raw)
        assert s0["capacity"] == 100
        assert s0["reasoning_effort"] in s0["available_reasoning_efforts"]
        assert s0["reasoning_effort"] == "high"
        assert s0["sampling"]["effective"] == {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
        assert s0["sampling"]["overrides"] == {"temp": None, "top_p": None, "top_k": None, "min_p": None}

        # PATCH accepts any canonical EFFORTS value ("none", "medium", "max") and normalizes output to active model's choices.
        for raw_eff, expected_norm in (("none", "off"), ("medium", "high"), ("max", "xhigh")):
            st_e, _, raw_e = _call(port, "PATCH", "/v1/settings", {"reasoning_effort": raw_eff})
            assert st_e == 200
            se = json.loads(raw_e)
            assert se["reasoning_effort"] == expected_norm
            assert se["reasoning_effort"] in se["available_reasoning_efforts"]

        # Partial PATCH updates live engine immediately.
        st, _, raw = _call(
            port,
            "PATCH",
            "/v1/settings",
            {
                "capacity": 60,
                "reasoning_effort": "low",
                "repeat_guard": False,
                "temp": 0.4,
                "top_k": 40,
                "max_tokens": 1024,
                "context_length": 65536,
            },
        )
        assert st == 200
        s1 = json.loads(raw)
        assert s1["capacity"] == 60 and state.capacity == 60
        assert s1["reasoning_effort"] == "low" and eng.args.reasoning_effort == "low"
        assert s1["repeat_guard"] is False and eng.args.no_repeat_guard is True
        assert s1["sampling"]["effective"]["temp"] == 0.4 and eng.args.temp == 0.4
        assert s1["sampling"]["effective"]["top_k"] == 40 and eng.args.top_k == 40
        assert s1["sampling"]["overrides"]["top_p"] is None
        assert s1["context_length"] == 65536 and eng.args.context == 65536
        assert s1["max_tokens"] == 1024 and eng.args.max_tokens == 1024

        # Reset sampling restores model family defaults cleanly.
        st, _, raw = _call(port, "POST", "/v1/settings", {"reset_sampling": True, "context_length": None})
        assert st == 200
        s2 = json.loads(raw)
        assert s2["sampling"]["overrides"] == {"temp": None, "top_p": None, "top_k": None, "min_p": None}
        assert s2["sampling"]["effective"] == {"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
        assert s2["context_length"] == 262144

        # Invalid patches fail atomically with HTTP 400 and mutate nothing.
        assert _call(port, "PATCH", "/v1/settings", {"unknown_field": 1})[0] == 400
        assert _call(port, "PATCH", "/v1/settings", {"capacity": 75})[0] == 400
        assert _call(port, "PATCH", "/v1/settings", {"temp": 5.0, "capacity": 90})[0] == 400
        assert state.capacity == 60
        assert _call(port, "PATCH", "/v1/settings", {"context_length": 999999})[0] == 400
    finally:
        srv.shutdown()
        srv.server_close()

    # Non-loopback network listener blocks all mutating management endpoints with 403.
    srv_net = BoundedHTTPServer(
        ("127.0.0.1", 0),
        make_handler(eng, "net", api_key="secret", loopback=False),
    )
    threading.Thread(target=srv_net.serve_forever, daemon=True).start()
    try:
        auth = {"Authorization": "Bearer secret"}
        assert _call(srv_net.server_port, "GET", "/v1/settings", headers=auth)[0] == 200
        assert _call(srv_net.server_port, "PATCH", "/v1/settings", {"capacity": 50}, headers=auth)[0] == 403
        assert _call(srv_net.server_port, "POST", "/v1/model/unload", headers=auth)[0] == 403
        assert _call(srv_net.server_port, "POST", "/v1/model/load", {"model": "x"}, headers=auth)[0] == 403
    finally:
        srv_net.shutdown()
        srv_net.server_close()


def test_static_ui_mount_mime_csp_and_traversal_defense(tmp_path: Path) -> None:
    ui_dir = tmp_path / "ui"
    (ui_dir / "styles").mkdir(parents=True)
    (ui_dir / "lib").mkdir(parents=True)
    (ui_dir / "index.html").write_text("<!doctype html><title>UI</title>", encoding="utf-8")
    (ui_dir / "app.js").write_text("console.log('ok');\n", encoding="utf-8")
    (ui_dir / "styles" / "tokens.css").write_text(":root { --fg: #111; }\n", encoding="utf-8")
    (ui_dir / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")
    (ui_dir / ".secret").write_text("nope", encoding="utf-8")
    (ui_dir / "helper.py").write_text("print('no')\n", encoding="utf-8")

    outside = tmp_path / "outside.js"
    outside.write_text("secret", encoding="utf-8")
    (ui_dir / "escape.js").symlink_to(outside)

    eng = StubEngine(_make_base_args("m"))
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(eng, "m", ui=True, ui_dir=ui_dir))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port
        for route, expected_mime in (
            ("/", "text/html; charset=utf-8"),
            ("/ui", "text/html; charset=utf-8"),
            ("/ui/", "text/html; charset=utf-8"),
            ("/ui/app.js", "application/javascript; charset=utf-8"),
            ("/ui/app.js?v=2", "application/javascript; charset=utf-8"),
            ("/ui/styles/tokens.css", "text/css; charset=utf-8"),
            ("/ui/favicon.svg", "image/svg+xml"),
        ):
            st, hdrs, _ = _call(port, "GET", route)
            assert st == 200, (route, st)
            assert hdrs["content-type"] == expected_mime
            assert "script-src 'self'" in hdrs["content-security-policy"]
            assert hdrs["x-content-type-options"] == "nosniff"

        for bad_route in (
            "/ui/../outside.js",
            "/ui/..%2foutside.js",
            "/ui/%2e%2e/outside.js",
            "/ui/styles/../../outside.js",
            "/ui/.secret",
            "/ui/helper.py",
            "/ui/escape.js",
            "/ui/missing.js",
            "/ui/styles\\tokens.css",
        ):
            st, _, _ = _call(port, "GET", bad_route)
            assert st == 404, (bad_route, st)
    finally:
        srv.shutdown()
        srv.server_close()


def test_static_ui_concurrent_es_module_burst() -> None:
    """Simultaneous HTTP/2-style proxy fan-out for all UI assets must not drop sockets (502)."""
    from concurrent.futures import ThreadPoolExecutor

    from runtime_mlx.server.static_ui import UI_DIR

    assets = sorted(
        f"/ui/{p.relative_to(UI_DIR).as_posix()}"
        for p in UI_DIR.rglob("*")
        if p.is_file() and p.suffix in {".js", ".css", ".svg", ".html"}
    )
    assert len(assets) >= 25, len(assets)

    eng = StubEngine(_make_base_args("m"))
    srv = BoundedHTTPServer(("127.0.0.1", 0), make_handler(eng, "m", ui=True))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = srv.server_port
        barrier = threading.Barrier(len(assets))

        def _fetch(route: str) -> tuple[str, int]:
            barrier.wait(timeout=5.0)
            st, _, _ = _call(port, "GET", route)
            return route, st

        with ThreadPoolExecutor(max_workers=len(assets)) as pool:
            results = list(pool.map(_fetch, assets))
        failed = [(route, st) for route, st in results if st != 200]
        assert not failed, f"dropped or failed static UI requests under burst: {failed}"
    finally:
        srv.shutdown()
        srv.server_close()
