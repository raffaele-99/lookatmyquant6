"""Unit and HTTP tests for saved server profiles (`ServiceConfig`, `/v1/profiles`, `lamq6 service profile`)."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from runtime_mlx.cli import main as cli_main
from runtime_mlx.server.app import ServerState
from runtime_mlx.server.handlers import make_handler
from runtime_mlx.server.management import ModelLifecycleManager, RuntimeSettings
from runtime_mlx.service import (
    ServerProfile,
    ServiceConfig,
    default_profiles_for_hardware,
    load_config,
    normalize_profile_id,
    save_config,
)


def _make_fake_qwen4_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "manifest.json").write_text(json.dumps({"format": "qwen4-packed-1"}), encoding="utf-8")
    return path


class _FakeEngine:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = argparse.Namespace(**vars(args))
        self.fmt = "qwen4-packed-1"
        self.is_qwen4 = True
        self.drafter = (
            None
            if args.drafter is False
            else SimpleNamespace(
                is_dflash2=(args.drafter == "dflash2"),
                name="dflash2" if args.drafter == "dflash2" else "mtp",
            )
        )
        self.m = SimpleNamespace(packed_dir=Path(args.model), kv_mode=args.global_kv or "q8_0")
        self.max_concurrent = 1
        self.closed = False
        self.warmed = False

    def warmup(self) -> None:
        self.warmed = True

    def close(self) -> None:
        self.closed = True


def _http_json(port: int, method: str, path: str, body: dict | None = None, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    hdrs = dict(headers or {})
    raw = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=raw, headers=hdrs)
    resp = conn.getresponse()
    data = resp.read().decode("utf-8")
    conn.close()
    return resp.status, json.loads(data) if data else {}


def test_default_profiles_and_config_round_trip(tmp_path: Path) -> None:
    assert normalize_profile_id("  My Coding Profile!!  ") == "my-coding-profile"

    # Whole-checkpoint Mac (>=24 GB) seeds Chat (mtp) and Coding (dflash2).
    profs_24 = default_profiles_for_hardware(24.0)
    assert [p.id for p in profs_24] == ["chat", "coding"]
    assert profs_24[0].drafter == "mtp" and profs_24[0].temp == 0.7 and profs_24[0].reasoning_effort == "high"
    assert profs_24[1].drafter == "dflash2" and profs_24[1].temp == 0.0 and profs_24[1].reasoning_effort == "off"

    # Split-tier Mac (16 GB) uses MTP for both profiles since split checkpoints do not use DFlash2.
    profs_16 = default_profiles_for_hardware(16.0)
    assert profs_16[1].drafter == "mtp"

    cfg_path = tmp_path / "config.json"
    cfg = ServiceConfig.default_for_hardware(24.0)
    cfg.apply_profile("coding")
    assert cfg.active_profile == "coding"
    assert cfg.drafter == "dflash2"
    assert cfg.temp == 0.0
    assert cfg.reasoning_effort == "off"

    custom = cfg.capture_profile("Fast Split")
    custom.model = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB"
    custom.drafter = "mtp"
    custom.gpu_expert_cache_mb = 4096
    cfg.upsert_profile(custom)
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path, ram_gb=24.0)
    assert loaded.active_profile == "coding"
    assert [p.id for p in loaded.profiles] == ["chat", "coding", "fast-split"]
    assert loaded.find_profile("Fast Split") is not None
    assert loaded.find_profile("fast-split").gpu_expert_cache_mb == 4096

    # Deleting the active profile clears active_profile cleanly.
    assert loaded.delete_profile("coding") is not None
    assert loaded.active_profile is None


def test_http_profiles_crud_and_live_apply(tmp_path: Path) -> None:
    model_a = _make_fake_qwen4_dir(tmp_path / "qwen4_a")
    model_b = _make_fake_qwen4_dir(tmp_path / "qwen4_b")
    cfg_path = tmp_path / "config.json"

    cfg = ServiceConfig(
        model=str(model_a),
        drafter="mtp",
        reasoning_effort="high",
        temp=0.7,
        top_p=0.95,
        top_k=20,
        active_profile="chat",
        profiles=[
            ServerProfile(
                id="chat",
                name="Chat",
                model=str(model_a),
                drafter="mtp",
                reasoning_effort="high",
                temp=0.7,
                top_p=0.95,
                top_k=20,
            ),
            ServerProfile(
                id="coding",
                name="Coding",
                model=str(model_b),
                drafter="dflash2",
                reasoning_effort="off",
                temp=0.0,
                top_p=None,
                top_k=None,
            ),
        ],
    )
    save_config(cfg, cfg_path)

    base_args = argparse.Namespace(
        model=str(model_a),
        model_id="qwen4_a",
        host="127.0.0.1",
        port=0,
        context=32768,
        global_kv="q8_0",
        reasoning_effort="high",
        router_mode=None,
        gpu_expert_cache_mb=None,
        drafter="mtp",
        swift=False,
        preset="auto",
        cache_gb=None,
        capacity=100,
        temp=0.7,
        top_p=0.95,
        top_k=20,
        min_p=None,
        max_tokens=None,
        seed=None,
        no_repeat_guard=False,
        no_warmup=False,
        prompt_cache_dir=None,
        prompt_cache_gb=20.0,
        device="cpu",
    )
    init_eng = _FakeEngine(base_args)
    state = ServerState(
        model=str(model_a),
        model_id="qwen4_a",
        host="127.0.0.1",
        port=0,
        phase="ready",
        engine=init_eng,
        management_enabled=True,
        settings=RuntimeSettings.from_args(base_args),
        active_profile="chat",
    )
    lifecycle = ModelLifecycleManager(
        state=state,
        base_args=base_args,
        engine_factory=_FakeEngine,
    )
    lifecycle.register_engine(init_eng)
    handler = make_handler(
        init_eng,
        "qwen4_a",
        loopback=True,
        state=state,
        lifecycle=lifecycle,
        config_path=cfg_path,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. List profiles and verify status includes active_profile.
        code, data = _http_json(port, "GET", "/v1/profiles")
        assert code == 200
        assert data["active_profile"] == "chat"
        assert [p["id"] for p in data["profiles"]] == ["chat", "coding"]

        code, st = _http_json(port, "GET", "/v1/status")
        assert code == 200 and st["active_profile"] == "chat"

        # 2. Snapshot live state into a new profile via from_current=True.
        code, up = _http_json(port, "POST", "/v1/profiles", {"name": "Daily Chat", "from_current": True})
        assert code == 200
        assert up["profile"]["id"] == "daily-chat"
        assert up["profile"]["model"] == str(model_a)
        assert up["profile"]["drafter"] == "mtp"
        assert up["profile"]["temp"] == 0.7

        # 3. Apply the Coding profile -> unloads old engine, switches to model_b + dflash2 + temp=0.0 + effort=off!
        code, res = _http_json(port, "POST", "/v1/profiles/coding/apply", {})
        assert code == 202
        assert res["active_profile"] == "coding"

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, st = _http_json(port, "GET", "/v1/status")
            if st["phase"] == "ready":
                break
            time.sleep(0.05)

        assert init_eng.closed is True
        assert st["phase"] == "ready"
        assert st["active_profile"] == "coding"
        assert st["drafter"] == "dflash2"
        assert st["reasoning_effort"] == "off"
        assert state.engine.args.temp == 0.0
        assert state.engine.args.top_p is None
        assert state.engine.args.top_k is None

        # Persisted config.json updated atomically too.
        saved = load_config(cfg_path)
        assert saved.active_profile == "coding"
        assert saved.drafter == "dflash2"
        assert saved.temp == 0.0

        # 4. Deleting a non-existent profile returns 404; deleting daily-chat returns 200.
        code, _ = _http_json(port, "DELETE", "/v1/profiles/nope")
        assert code == 404
        code, d_res = _http_json(port, "DELETE", "/v1/profiles/daily-chat")
        assert code == 200 and d_res["deleted"] == "daily-chat"

        # 5. Applying a missing profile returns 404 without disturbing the active engine.
        code, _ = _http_json(port, "POST", "/v1/profiles/unknown/apply", {})
        assert code == 404
        assert state.active_profile == "coding"
    finally:
        srv.shutdown()
        srv.server_close()
        lifecycle.close_all()


def test_http_profiles_rejects_non_loopback_mutations(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    save_config(ServiceConfig.default_for_hardware(24.0), cfg_path)
    state = ServerState(host="0.0.0.0", port=0, phase="unloaded", management_enabled=False)
    handler = make_handler(None, "test", api_key="secret", loopback=False, state=state, config_path=cfg_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_port
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        hdrs = {"Authorization": "Bearer secret"}
        code, _ = _http_json(port, "GET", "/v1/profiles", headers=hdrs)
        assert code == 200
        code, _ = _http_json(port, "POST", "/v1/profiles", {"name": "X", "model": "11.8gb"}, headers=hdrs)
        assert code == 403
        code, _ = _http_json(port, "POST", "/v1/profiles/chat/apply", {}, headers=hdrs)
        assert code == 403
        code, _ = _http_json(port, "DELETE", "/v1/profiles/chat", headers=hdrs)
        assert code == 403
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_service_profile_subcommands(tmp_path: Path, capsys) -> None:
    cfg_path = tmp_path / "config.json"
    env = {
        "LAMQ_CONFIG_DIR": str(tmp_path),
        "LAMQ_LAUNCH_AGENTS_DIR": str(tmp_path / "agents"),
    }
    save_config(ServiceConfig.default_for_hardware(24.0), cfg_path)

    with patch.dict(os.environ, env, clear=False), patch("runtime_mlx.service.fetch_server_status", return_value=None):
        assert cli_main(["service", "profile", "list", "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)
        assert [p["id"] for p in listed["profiles"]] == ["chat", "coding"]

        assert (
            cli_main(
                [
                    "service",
                    "profile",
                    "save",
                    "Mr Fox",
                    "--model",
                    "nano-24gb",
                    "--preset",
                    "12gb",
                    "--reasoning-effort",
                    "high",
                    "--temp",
                    "0.7",
                    "--json",
                ]
            )
            == 0
        )
        saved = json.loads(capsys.readouterr().out)
        assert saved["saved"]["id"] == "mr-fox"
        assert saved["saved"]["preset"] == "12gb"
        assert saved["saved"]["temp"] == 0.7

        assert cli_main(["service", "profile", "apply", "mr-fox", "--json"]) == 0
        applied = json.loads(capsys.readouterr().out)
        assert applied["applied"]["id"] == "mr-fox"
        assert applied["live_reload"] is False

        reloaded = load_config(cfg_path)
        assert reloaded.active_profile == "mr-fox"
        assert reloaded.preset == "12gb"

        assert cli_main(["service", "profile", "delete", "mr-fox", "--json"]) == 0
        deleted = json.loads(capsys.readouterr().out)
        assert deleted["deleted"] == "mr-fox"
        assert load_config(cfg_path).active_profile is None
