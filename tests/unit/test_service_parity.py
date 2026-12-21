"""Unit tests for CLI <-> Menu Bar App operational parity (`status`, lifecycle, config, capacity, Tailscale)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

from runtime_mlx.catalog import resolve_variant_shorthand
from runtime_mlx.cli import main as cli_main
from runtime_mlx.service import LAUNCH_AGENT_LABEL, ServiceConfig, save_config
from runtime_mlx.tailscale import (
    TailscaleServeState,
    disable_arguments,
    enable_arguments,
    parse_serve_status_json,
    parse_status_json,
    preferred_https_port,
)


def test_tailscale_json_parsers_and_port_fallback() -> None:
    running, dns = parse_status_json(json.dumps({
        "BackendState": "Running",
        "Self": {"DNSName": "mac-mini.tail1234.ts.net."},
    }))
    assert running is True and dns == "mac-mini.tail1234.ts.net"

    r_stop, dns_stop = parse_status_json(json.dumps({"BackendState": "Stopped", "Self": {"DNSName": ""}}))
    assert r_stop is False and dns_stop is None

    serve_json = json.dumps({
        "Web": {
            "mac-mini.tail1234.ts.net:443": {
                "Handlers": {"/": {"Proxy": "http://127.0.0.1:5267"}},
            }
        }
    })
    serving, port, url, occupied = parse_serve_status_json(serve_json, target_port=5267)
    assert serving is True and port == 443 and url == "https://mac-mini.tail1234.ts.net"
    assert occupied == frozenset({443})

    # When another service owns port 443, fall back to 8443 cleanly.
    serving_other, _, _, occupied_other = parse_serve_status_json(serve_json, target_port=8000)
    assert serving_other is False and occupied_other == frozenset({443})
    assert preferred_https_port(occupied_other) == 8443
    assert enable_arguments(8000, occupied_other) == ["serve", "--bg", "--https=8443", "http://127.0.0.1:8000"]
    assert enable_arguments(5267) == ["serve", "--bg", "5267"]
    assert disable_arguments(443) == ["serve", "--https=443", "off"]


def test_resolve_variant_shorthand() -> None:
    assert resolve_variant_shorthand("18.6gb").repo_id.endswith("-18.6GB")
    assert resolve_variant_shorthand("14gb").repo_id.endswith("-14.0GB")
    assert resolve_variant_shorthand("11.8gb").repo_id.endswith("-11.8GB")
    assert resolve_variant_shorthand("5.3gb").repo_id.endswith("-5.3-17.5GB")
    assert resolve_variant_shorthand("3.5gb").repo_id.endswith("-3.5-17.1GB")
    assert resolve_variant_shorthand("nano-38gb").repo_id == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB"
    assert resolve_variant_shorthand("nano-32gb").repo_id == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB"
    assert resolve_variant_shorthand("nano-24gb").repo_id == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"
    assert resolve_variant_shorthand("mistral5-24gb").repo_id == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"
    assert resolve_variant_shorthand("mistral5-32gb").repo_id == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB"
    assert resolve_variant_shorthand("mistral5-38gb").repo_id == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB"
    assert resolve_variant_shorthand("nonexistent-model") is None


def test_stop_terminates_menu_bar_managed_server_without_launchagent(tmp_path: Path, capsys) -> None:
    env = {
        "LAMQ_CONFIG_DIR": str(tmp_path / "config"),
        "LAMQ_LOG_DIR": str(tmp_path / "logs"),
        "LAMQ_LAUNCH_AGENTS_DIR": str(tmp_path / "agents"),
    }
    cfg_path = tmp_path / "config" / "config.json"
    save_config(ServiceConfig(model="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB", port=5267), cfg_path)

    live_payload = {"phase": "ready", "pid": 42424, "model_id": "qwen4-35b"}
    terminated: list[int] = []

    def fake_terminate(cfg, live, timeout=5.0):
        terminated.append(int(live["pid"]))
        return int(live["pid"])

    with (
        patch.dict(os.environ, env, clear=False),
        patch("runtime_mlx.service.platform.system", return_value="Darwin"),
        patch("runtime_mlx.service._is_service_loaded", return_value=False),
        patch("runtime_mlx.service.fetch_server_status", return_value=live_payload),
        patch("runtime_mlx.service._parent_process_name", return_value="LookAtMyQuantApp"),
        patch("runtime_mlx.service._terminate_live_server", side_effect=fake_terminate),
    ):
        rc = cli_main(["service", "stop"])
        assert rc == 0
        assert terminated == [42424]
        out = capsys.readouterr().out
        assert "pid 42424" in out and "Menu Bar App" in out


def test_start_launches_detached_when_no_launchagent_and_is_idempotent(tmp_path: Path, capsys) -> None:
    env = {
        "LAMQ_CONFIG_DIR": str(tmp_path / "config"),
        "LAMQ_LOG_DIR": str(tmp_path / "logs"),
        "LAMQ_LAUNCH_AGENTS_DIR": str(tmp_path / "agents"),
    }
    cfg_path = tmp_path / "config" / "config.json"
    save_config(ServiceConfig(model="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB", port=5267), cfg_path)

    launched: list[Path] = []

    def fake_launch(cfg, cp, lp):
        launched.append(cp)
        return 55555

    with (
        patch.dict(os.environ, env, clear=False),
        patch("runtime_mlx.service.platform.system", return_value="Darwin"),
        patch("runtime_mlx.service._launch_detached_server", side_effect=fake_launch),
        patch("runtime_mlx.service.fetch_server_status", return_value=None),
    ):
        rc = cli_main(["service", "load", "--wait", "0"])
        assert rc == 0
        assert launched == [cfg_path]
        # Must NOT silently create a LaunchAgent plist when running in standalone/menu-bar mode.
        assert not (tmp_path / "agents" / f"{LAUNCH_AGENT_LABEL}.plist").exists()

    # When already running, `start` is idempotent and does not spawn a second server.
    launched.clear()
    with (
        patch.dict(os.environ, env, clear=False),
        patch("runtime_mlx.service.platform.system", return_value="Darwin"),
        patch("runtime_mlx.service._is_service_loaded", return_value=False),
        patch("runtime_mlx.service._parent_process_name", return_value="LookAtMyQuantApp"),
        patch("runtime_mlx.service._launch_detached_server", side_effect=fake_launch),
        patch("runtime_mlx.service.fetch_server_status", return_value={"phase": "ready", "pid": 55555}),
    ):
        capsys.readouterr()
        rc = cli_main(["service", "start", "--wait", "0"])
        assert rc == 0
        assert launched == []
        assert "Already running" in capsys.readouterr().out


def test_top_level_status_capacity_tailscale_and_config(tmp_path: Path, capsys) -> None:
    env = {
        "LAMQ_CONFIG_DIR": str(tmp_path / "config"),
        "LAMQ_LOG_DIR": str(tmp_path / "logs"),
        "LAMQ_LAUNCH_AGENTS_DIR": str(tmp_path / "agents"),
    }
    cfg_path = tmp_path / "config" / "config.json"
    save_config(ServiceConfig(model="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB", port=5267), cfg_path)

    live_snap = {
        "phase": "ready",
        "pid": 77777,
        "uptime_s": 125.0,
        "model": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB",
        "model_id": "qwen4-35b",
        "kv_mode": "q8_0",
        "context_length": 262144,
        "drafter": "mtp",
        "swift_overlay": False,
        "capacity": 100,
        "last_generation_tps": 64.2,
        "memory": {"active_bytes": 12_560_000_000, "recommended_working_set_bytes": 16_000_000_000},
    }
    ts_on = TailscaleServeState(
        installed=True,
        running=True,
        is_serving=True,
        active_https_port=443,
        serve_url="https://mac-mini.tail1234.ts.net",
        node_dns_name="mac-mini.tail1234.ts.net",
        cli_path="/opt/homebrew/bin/tailscale",
        occupied_https_ports=frozenset({443}),
    )

    with (
        patch.dict(os.environ, env, clear=False),
        patch("runtime_mlx.service.platform.system", return_value="Darwin"),
        patch("runtime_mlx.service._is_service_loaded", return_value=False),
        patch("runtime_mlx.service._is_menu_bar_app_running", return_value=True),
        patch("runtime_mlx.service._parent_process_name", return_value="LookAtMyQuantApp"),
        patch("runtime_mlx.service.fetch_server_status", return_value=live_snap),
        patch("runtime_mlx.service.query_tailscale_state", return_value=ts_on),
        patch("runtime_mlx.service.set_tailscale_serve", return_value=(ts_on, None)),
        patch("runtime_mlx.service._post_capacity_live", return_value=(True, 200, '{"capacity": 60}')) as post_cap,
    ):
        # 1. Top-level `lamq6 status --json`
        capsys.readouterr()
        assert cli_main(["status", "--json"]) == 0
        st = json.loads(capsys.readouterr().out)
        assert st["manager"] == "menu_bar_app"
        assert st["pid"] == 77777
        assert st["menu_bar_app_running"] is True
        assert st["tailscale"]["api_base_url"] == "https://mac-mini.tail1234.ts.net/v1"

        # 2. Human-readable `lamq6 status`
        assert cli_main(["status"]) == 0
        txt = capsys.readouterr().out
        assert "Menu Bar App" in txt and "https://mac-mini.tail1234.ts.net/v1" in txt and "64.2 tok/s" in txt

        # 3. Live capacity update (`lamq6 service capacity 60`)
        assert cli_main(["service", "capacity", "60"]) == 0
        post_cap.assert_called_once()
        assert json.loads(cfg_path.read_text())["capacity"] == 60
        assert "60%" in capsys.readouterr().out

        # 4. Tailscale control (`lamq6 service tailscale on`)
        assert cli_main(["service", "tailscale", "on"]) == 0
        assert "https://mac-mini.tail1234.ts.net/v1" in capsys.readouterr().out

        # 5. Config switch with shorthand (`lamq6 service config --model 14gb --swift --dflash2`) without creating plist
        assert cli_main(["service", "config", "--model", "14gb", "--swift", "--dflash2"]) == 0
        updated = json.loads(cfg_path.read_text())
        assert updated["model"] == "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"
        assert updated["swift_overlay"] is True
        assert updated["drafter"] == "dflash2"
        assert not (tmp_path / "agents" / f"{LAUNCH_AGENT_LABEL}.plist").exists()

        # 6. Config switch to Mistral 5 Nano shorthand (`lamq6 service config --model nano-24gb --preset 24gb_mac`)
        assert cli_main(["service", "config", "--model", "nano-24gb", "--preset", "24gb_mac"]) == 0
        updated_nano = json.loads(cfg_path.read_text())
        assert updated_nano["model"] == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"
        assert updated_nano["preset"] == "24gb_mac"
        assert updated_nano["swift_overlay"] is False
        assert updated_nano["drafter"] is None
        assert not (tmp_path / "agents" / f"{LAUNCH_AGENT_LABEL}.plist").exists()

        # 7. Resetting --preset auto clears preset back to null
        assert cli_main(["service", "config", "--preset", "auto"]) == 0
        assert json.loads(cfg_path.read_text())["preset"] is None
