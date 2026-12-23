"""Unit tests for `runtime_mlx/catalog.py`, `runtime_mlx/service.py`, and `lamq6 service`/`app` CLI.

Uses isolated temporary directories and mocked `launchctl` calls; never touches real
`~/Library/LaunchAgents` or user home configuration.
"""

from __future__ import annotations

import json
import os
import plistlib
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_mlx.catalog import (  # noqa: E402
    MISTRAL5_CATALOG,
    QWEN4_CATALOG,
    fit_rating,
    hf_hub_dir,
    is_mistral5_model,
    list_external_volumes,
    lookup_mistral5_variant,
    mistral5_fit_rating,
    recommend_mistral5,
    recommend_qwen4,
    resolve_variant_shorthand,
    scan_local_models,
)
from runtime_mlx.cli import main as cli_main  # noqa: E402
from runtime_mlx.service import (  # noqa: E402
    LAUNCH_AGENT_LABEL,
    ServiceConfig,
    build_launch_agent_plist,
    build_serve_argv,
    check_external_volumes,
    clear_disk_cache_offline,
    load_config,
    rotate_log_if_needed,
    save_config,
    write_launch_agent_plist,
)


def test_hardware_recommendations_across_ram_tiers() -> None:
    v64, r64 = recommend_qwen4(64.0)
    assert v64.repo_id.endswith("-18.6GB") and r64 is None

    v32, r32 = recommend_qwen4(32.0)
    assert v32.repo_id.endswith("-18.6GB") and r32 is None

    v24, r24 = recommend_qwen4(24.0)
    assert v24.repo_id.endswith("-14.0GB") and r24 is None

    v16, r16 = recommend_qwen4(16.0)
    assert v16.repo_id.endswith("-3.5-17.1GB") and r16 == "balanced"

    v8, r8 = recommend_qwen4(8.0)
    assert v8.repo_id.endswith("-3.5-17.1GB") and r8 == "fast"

    # Verify fit ratings match memory tiers
    by_short = {v.short_name: v for v in QWEN4_CATALOG}
    assert fit_rating(by_short["18.6 GB"], 32.0) == "ideal"
    assert fit_rating(by_short["14.0 GB"], 24.0) == "ideal"
    assert fit_rating(by_short["18.6 GB"], 24.0) == "tight"
    assert fit_rating(by_short["3.5 GB Split"], 16.0) == "ideal"
    assert fit_rating(by_short["5.3 GB Split"], 16.0) == "fits"
    assert fit_rating(by_short["11.8 GB"], 16.0) == "tight"
    assert fit_rating(by_short["14.0 GB"], 16.0) == "too_large"
    assert fit_rating(by_short["3.5 GB Split"], 8.0) == "ideal"
    assert fit_rating(by_short["11.8 GB"], 8.0) == "too_large"


def test_config_round_trip_and_ssd_safe_defaults(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = ServiceConfig.default_for_hardware(ram_gb=24.0)
    # Never default large disk caches to internal SSD without opt-in
    assert cfg.prompt_cache_dir is None
    assert cfg.hf_home is None
    assert cfg.auto_start_server is False
    assert cfg.swift_overlay is False
    assert cfg.model.endswith("-14.0GB")
    assert cfg.port == 5267

    import argparse
    from runtime_mlx.server import DEFAULT_PORT, add_serve_args

    ap = argparse.ArgumentParser()
    add_serve_args(ap)
    assert ap.parse_args(["dummy-model"]).port == DEFAULT_PORT == cfg.port

    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path, ram_gb=24.0)
    assert loaded == cfg

    # Defensive decoding when an older/partial config omits newer keys
    cfg_path.write_text(json.dumps({"port": 9090, "prompt_cache_dir": "/Volumes/Data/cache"}), encoding="utf-8")
    partial = load_config(cfg_path, ram_gb=32.0)
    assert partial.port == 9090
    assert partial.prompt_cache_dir == "/Volumes/Data/cache"
    assert partial.model.endswith("-18.6GB")
    assert partial.global_kv == "q8_0"


def test_legacy_service_config_ignores_retired_keys(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    for enabled in (True, False):
        cfg_path.write_text(json.dumps({"ui": enabled, "model": "custom-model", "port": 9000}), encoding="utf-8")
        cfg = load_config(cfg_path, ram_gb=24.0)
        assert cfg.model == "custom-model"
        assert cfg.port == 9000
        assert "ui" not in cfg.to_dict()
        save_config(cfg, cfg_path)
        assert "ui" not in json.loads(cfg_path.read_text(encoding="utf-8"))


def test_external_volume_guard(tmp_path: Path) -> None:
    from runtime_mlx.service import _http_base_url

    fake_volumes = tmp_path / "Volumes"
    fake_volumes.mkdir()

    cfg = ServiceConfig.default_for_hardware(ram_gb=24.0)
    cfg.hf_home = "/Volumes/TestDrive/ai/huggingface"
    cfg.require_external_volume = True

    # Disconnected external volume -> clear warning
    err = check_external_volumes(cfg, volumes_root=fake_volumes, is_mounted=lambda _p: False)
    assert err is not None and "TestDrive" in err

    # Non-empty stale stub directory on internal SSD (NOT a mount point) -> MUST still be blocked even with require_external_volume=False!
    drive = fake_volumes / "TestDrive"
    drive.mkdir()
    (drive / "ai").mkdir()
    cfg.require_external_volume = False
    err_stub = check_external_volumes(cfg, volumes_root=fake_volumes, is_mounted=lambda _p: False)
    assert err_stub is not None and "TestDrive" in err_stub

    # Actual mount point -> passes
    cfg.require_external_volume = True
    assert check_external_volumes(cfg, volumes_root=fake_volumes, is_mounted=lambda p: p == drive) is None

    # Local /Volumes/... model path is also validated
    cfg_local_model = ServiceConfig.default_for_hardware(ram_gb=24.0)
    cfg_local_model.model = "/Volumes/MissingModelDrive/qwen4"
    err_model = check_external_volumes(cfg_local_model, volumes_root=fake_volumes, is_mounted=lambda _p: False)
    assert err_model is not None and "MissingModelDrive" in err_model

    # require_external_volume=True blocks internal SSD hf_home=None, internal hf_home, and internal prompt_cache_dir
    cfg_internal = ServiceConfig.default_for_hardware(ram_gb=24.0)
    cfg_internal.require_external_volume = True
    assert check_external_volumes(cfg_internal, volumes_root=fake_volumes) is not None

    cfg_internal.hf_home = str(tmp_path / "hf")
    assert check_external_volumes(cfg_internal, volumes_root=fake_volumes) is not None

    cfg_mixed = ServiceConfig.default_for_hardware(ram_gb=24.0)
    cfg_mixed.hf_home = "/Volumes/TestDrive/ai/huggingface"
    cfg_mixed.prompt_cache_dir = str(tmp_path / "internal-cache")
    cfg_mixed.require_external_volume = True
    assert check_external_volumes(cfg_mixed, volumes_root=fake_volumes, is_mounted=lambda p: p == drive) is not None

    # Local internal path with require_external_volume=False passes
    cfg_local = ServiceConfig.default_for_hardware(ram_gb=24.0)
    cfg_local.hf_home = str(tmp_path / "hf")
    assert check_external_volumes(cfg_local, volumes_root=fake_volumes) is None

    # Wildcard and IPv6 host normalization in _http_base_url
    assert _http_base_url(ServiceConfig(host="0.0.0.0", port=5267)) == "http://127.0.0.1:5267"
    assert _http_base_url(ServiceConfig(host="", port=5267)) == "http://127.0.0.1:5267"
    assert _http_base_url(ServiceConfig(host="::", port=5267)) == "http://[::1]:5267"
    assert _http_base_url(ServiceConfig(host="::1", port=5267)) == "http://[::1]:5267"
    assert _http_base_url(ServiceConfig(host="[::1]", port=5267)) == "http://[::1]:5267"


def test_list_external_volumes_skips_hidden_and_root_symlink(tmp_path: Path) -> None:
    vols = tmp_path / "Volumes"
    vols.mkdir()
    (vols / ".timemachine").mkdir()
    (vols / "Macintosh HD").symlink_to("/")
    (vols / "WorkSSD").mkdir()
    found = list_external_volumes(volumes_root=vols)
    names = [v["name"] for v in found]
    assert names == ["WorkSSD"], names
    assert found[0]["free_bytes"] >= 0 and found[0]["total_bytes"] >= 0


def test_scan_local_models_and_hf_hub_dir(tmp_path: Path) -> None:
    hf_root = tmp_path / "hf"
    hub = hf_hub_dir(hf_root)
    assert hub == hf_root / "hub"

    repo_dir = hub / "models--shinmegamiboson--Qwen4-35B-A3B-LookAtMyQuant-14.0GB"
    snap = repo_dir / "snapshots" / "abc123"
    blobs = repo_dir / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir(parents=True)
    (snap / "manifest.json").write_text('{"format": "qwen4-packed-1"}')
    (blobs / "blob1").write_bytes(b"x" * 2048)
    (blobs / "partial.incomplete").write_bytes(b"y" * 512)

    scanned = scan_local_models(hf_root)
    entry = scanned["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"]
    assert entry["downloaded"] is True
    assert entry["size_bytes"] == 2048
    assert entry["snapshot_path"] == str(snap)
    assert scanned["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-18.6GB"]["downloaded"] is False


def test_plist_generation_and_serve_argv(tmp_path: Path) -> None:
    cfg = ServiceConfig.default_for_hardware(ram_gb=24.0)
    cfg.port = 8089
    cfg.hf_home = "/Volumes/FastSSD/hf"
    cfg.prompt_cache_dir = "/Volumes/FastSSD/cache"
    cfg.prompt_cache_gb = 30.0
    cfg.start_on_login = True
    cfg.full_table = True
    cfg.router_mode = "balanced"

    argv = build_serve_argv(cfg)
    assert argv[0] == cfg.model
    assert "--port" in argv and "8089" in argv
    assert "--prompt-cache-dir" in argv and "/Volumes/FastSSD/cache" in argv
    assert "--prompt-cache-gb" in argv and "30.0" in argv
    assert "--full-table" in argv
    assert "--router-mode" in argv and "balanced" in argv
    assert "--swift" not in argv

    cfg.swift_overlay = True
    assert "--swift" in build_serve_argv(cfg)

    # When prompt_cache_dir is None (default), --prompt-cache-dir is omitted
    cfg_no_cache = ServiceConfig.default_for_hardware(ram_gb=24.0)
    assert "--prompt-cache-dir" not in build_serve_argv(cfg_no_cache)

    cfg_path = tmp_path / "config.json"
    log_path = tmp_path / "logs" / "server.log"
    plist_path = tmp_path / "LaunchAgents" / f"{LAUNCH_AGENT_LABEL}.plist"
    written = write_launch_agent_plist(
        cfg,
        plist_path=plist_path,
        config_path=cfg_path,
        log_path=log_path,
        program_arguments=["/usr/local/bin/lamq6"],
    )
    assert written == plist_path and plist_path.exists()
    parsed = plistlib.loads(plist_path.read_bytes())
    assert parsed["Label"] == LAUNCH_AGENT_LABEL
    assert parsed["ProgramArguments"] == ["/usr/local/bin/lamq6", "service", "run", "--config", str(cfg_path)]
    assert parsed["RunAtLoad"] is True
    assert parsed["KeepAlive"] == {"SuccessfulExit": False}
    assert parsed["EnvironmentVariables"]["HF_HOME"] == "/Volumes/FastSSD/hf"
    assert parsed["StandardOutPath"] == str(log_path)


def test_log_rotation_and_offline_cache_clean(tmp_path: Path) -> None:
    log_file = tmp_path / "server.log"
    log_file.write_bytes(b"a" * 512)
    assert rotate_log_if_needed(log_file, max_bytes=1024) is False
    assert rotate_log_if_needed(log_file, max_bytes=100) is True
    assert not log_file.exists() and (tmp_path / "server.log.1").stat().st_size == 512

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "qwen4_1.safetensors").write_bytes(b"0" * 1000)
    (cache_dir / "qwen4_1.meta.json").write_text("{}")
    (cache_dir / ".qwen4_x.tmp").write_bytes(b"123")
    (cache_dir / "readme.txt").write_text("keep")

    res = clear_disk_cache_offline(cache_dir)
    assert res["removed_files"] == 3 and res["cleared_bytes"] >= 1000
    assert (cache_dir / "readme.txt").exists()


def test_service_cli_install_status_start_stop_uninstall(tmp_path: Path, capsys) -> None:
    env = {
        "LAMQ_CONFIG_DIR": str(tmp_path / "config"),
        "LAMQ_LOG_DIR": str(tmp_path / "logs"),
        "LAMQ_LAUNCH_AGENTS_DIR": str(tmp_path / "agents"),
    }
    launchctl_calls: list[list[str]] = []
    loaded = [False]

    def fake_launchctl(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        launchctl_calls.append(cmd)
        if cmd[0] == "print":
            return subprocess.CompletedProcess(["launchctl", *cmd], 0 if loaded[0] else 1, "", "")
        if cmd[0] == "bootstrap":
            loaded[0] = True
            return subprocess.CompletedProcess(["launchctl", *cmd], 0, "", "")
        if cmd[0] == "kickstart":
            loaded[0] = True
            return subprocess.CompletedProcess(["launchctl", *cmd], 0, "", "")
        if cmd[0] == "bootout":
            loaded[0] = False
            return subprocess.CompletedProcess(["launchctl", *cmd], 0, "", "")
        return subprocess.CompletedProcess(["launchctl", *cmd], 0, "", "")

    with (
        patch.dict(os.environ, env, clear=False),
        patch("runtime_mlx.service.platform.system", return_value="Darwin"),
        patch("runtime_mlx.service._run_launchctl", side_effect=fake_launchctl),
        patch("runtime_mlx.service._is_menu_bar_app_running", return_value=False),
        patch("runtime_mlx.service.query_tailscale_state") as tailscale,
        patch("runtime_mlx.service.fetch_server_status", return_value=None),
    ):
        tailscale.return_value.to_dict.return_value = {"installed": False}
        rc = cli_main([
            "service", "install",
            "--model", "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
            "--port", "8123",
            "--start-on-login",
        ])
        assert rc == 0
        plist_path = tmp_path / "agents" / f"{LAUNCH_AGENT_LABEL}.plist"
        cfg_path = tmp_path / "config" / "config.json"
        assert plist_path.exists() and cfg_path.exists()

        # Verify config & plist contents
        cfg = json.loads(cfg_path.read_text())
        assert cfg["port"] == 8123 and cfg["start_on_login"] is True and cfg["prompt_cache_dir"] is None

        # Start & status --json
        assert cli_main(["service", "start", "--wait", "0"]) == 0
        assert loaded[0] is True

        capsys.readouterr()
        assert cli_main(["service", "status", "--json"]) == 0
        status_out = json.loads(capsys.readouterr().out)
        assert status_out["installed"] is True and status_out["loaded"] is True
        assert status_out["endpoint"] == "http://127.0.0.1:8123/v1"

        # Stop & uninstall
        assert cli_main(["service", "stop"]) == 0
        assert loaded[0] is False
        assert cli_main(["service", "uninstall"]) == 0
        assert not plist_path.exists() and cfg_path.exists()

    assert any(c[0] == "bootstrap" for c in launchctl_calls)
    assert any(c[0] == "bootout" for c in launchctl_calls)


def test_service_run_exits_cleanly_when_external_drive_disconnected(tmp_path: Path, capsys) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = ServiceConfig.default_for_hardware(ram_gb=24.0)
    cfg.hf_home = "/Volumes/NonExistentTestVolumeXYZ/hf"
    cfg.require_external_volume = True
    save_config(cfg, cfg_path)

    with (
        patch.dict(os.environ, {"LAMQ_LOG_DIR": str(tmp_path / "logs")}, clear=False),
        patch("runtime_mlx.server.main") as mock_serve,
    ):
        rc = cli_main(["service", "run", "--config", str(cfg_path)])
    assert rc == 0  # Clean exit so launchd KeepAlive(SuccessfulExit=false) does not spin-loop
    mock_serve.assert_not_called()
    assert "NonExistentTestVolumeXYZ" in capsys.readouterr().err


def test_swift_catalog_recommendations_overlay_scan_and_service_install(tmp_path: Path) -> None:
    from runtime_mlx.catalog import SWIFT_OVERLAY_REVISION_PREFIX, swift_overlays_dir

    v32, r32 = recommend_qwen4(32.0, swift=True)
    assert v32.repo_id.endswith("-18.6GB") and r32 is None
    v24, r24 = recommend_qwen4(24.0, swift=True)
    assert v24.repo_id.endswith("-11.8GB") and r24 is None

    by_short = {v.short_name: v for v in QWEN4_CATALOG}
    assert fit_rating(by_short["11.8 GB"], 24.0, swift=True) == "ideal"
    assert fit_rating(by_short["14.0 GB"], 24.0, swift=True) == "fits"
    assert fit_rating(by_short["18.6 GB"], 24.0, swift=True) == "too_large"
    assert fit_rating(by_short["3.5 GB Split"], 24.0, swift=True) == "too_large"

    hf_root = tmp_path / "hf"
    ov_dir = swift_overlays_dir(hf_root) / f"swift-shinmegamiboson--Qwen4-35B-A3B-LookAtMyQuant-11.8GB-abc123-{SWIFT_OVERLAY_REVISION_PREFIX}"
    ov_dir.mkdir(parents=True)
    (ov_dir / "manifest.json").write_text('{"format":"qwen4-packed-1","weight_overlay":{"kind":"layer_linear_overlay"}}')
    (ov_dir / "layer_00_overlay.safetensors").write_bytes(b"z" * 1024)
    scanned = scan_local_models(hf_root)
    assert scanned["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB"]["swift_overlay_ready"] is True
    assert scanned["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB"]["swift_overlay_bytes"] >= 1024
    assert scanned["shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB"]["swift_overlay_ready"] is False

    env = {
        "LAMQ_CONFIG_DIR": str(tmp_path / "config"),
        "LAMQ_LOG_DIR": str(tmp_path / "logs"),
        "LAMQ_LAUNCH_AGENTS_DIR": str(tmp_path / "agents"),
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch("runtime_mlx.service.platform.system", return_value="Darwin"),
    ):
        assert cli_main([
            "service", "install",
            "--model", "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB",
            "--swift",
        ]) == 0
        cfg_path = tmp_path / "config" / "config.json"
        cfg = json.loads(cfg_path.read_text())
        assert cfg["swift_overlay"] is True

        # Switching to a split model without --swift automatically clears swift_overlay.
        assert cli_main([
            "service", "install",
            "--model", "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
        ]) == 0
        cfg = json.loads(cfg_path.read_text())
        assert cfg["swift_overlay"] is False

        # Explicitly requesting --swift with a split checkpoint errors cleanly.
        import pytest

        with pytest.raises(SystemExit):
            cli_main([
                "service", "install",
                "--model", "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
                "--swift",
            ])


def test_gpu_expert_cache_mb_service_config_argv_and_cli(tmp_path: Path) -> None:
    import pytest

    # Default is 0 (disabled) and omitted from LaunchAgent / serve argv.
    cfg = ServiceConfig.default_for_hardware(ram_gb=24.0)
    assert cfg.gpu_expert_cache_mb == 0
    assert "--gpu-expert-cache-mb" not in build_serve_argv(cfg)

    # Negative values also omit --gpu-expert-cache-mb and clamp to 0 on decode.
    cfg.gpu_expert_cache_mb = -512
    assert "--gpu-expert-cache-mb" not in build_serve_argv(cfg)

    cfg_path = tmp_path / "config.json"
    cfg.gpu_expert_cache_mb = 4096
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path, ram_gb=24.0)
    assert loaded.gpu_expert_cache_mb == 4096

    argv = build_serve_argv(loaded)
    idx = argv.index("--gpu-expert-cache-mb")
    assert argv[idx + 1] == "4096"

    # Older/partial configs without gpu_expert_cache_mb or with negative/null values decode to 0.
    cfg_path.write_text(json.dumps({"port": 5267}), encoding="utf-8")
    assert load_config(cfg_path, ram_gb=24.0).gpu_expert_cache_mb == 0
    cfg_path.write_text(json.dumps({"gpu_expert_cache_mb": -128}), encoding="utf-8")
    assert load_config(cfg_path, ram_gb=24.0).gpu_expert_cache_mb == 0
    cfg_path.write_text(json.dumps({"gpu_expert_cache_mb": None}), encoding="utf-8")
    assert load_config(cfg_path, ram_gb=24.0).gpu_expert_cache_mb == 0

    env = {
        "LAMQ_CONFIG_DIR": str(tmp_path / "svc_cfg"),
        "LAMQ_LOG_DIR": str(tmp_path / "svc_logs"),
        "LAMQ_LAUNCH_AGENTS_DIR": str(tmp_path / "svc_agents"),
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch("runtime_mlx.service.platform.system", return_value="Darwin"),
    ):
        assert cli_main([
            "service", "install",
            "--model", "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-17.1GB",
            "--gpu-expert-cache-mb", "4096",
        ]) == 0
        svc_cfg_path = tmp_path / "svc_cfg" / "config.json"
        saved = json.loads(svc_cfg_path.read_text(encoding="utf-8"))
        assert saved["gpu_expert_cache_mb"] == 4096
        assert "--gpu-expert-cache-mb" in build_serve_argv(load_config(svc_cfg_path))

        # Setting 0 disables the flag again and omits it from argv.
        assert cli_main([
            "service", "install",
            "--gpu-expert-cache-mb", "0",
        ]) == 0
        saved_zero = json.loads(svc_cfg_path.read_text(encoding="utf-8"))
        assert saved_zero["gpu_expert_cache_mb"] == 0
        assert "--gpu-expert-cache-mb" not in build_serve_argv(load_config(svc_cfg_path))

        # Negative values are rejected as a CLI error.
        with pytest.raises(SystemExit) as exc:
            cli_main(["service", "install", "--gpu-expert-cache-mb", "-1"])
        assert exc.value.code == 2


def test_mistral5_catalog_recommendations_detection_and_scan(tmp_path: Path) -> None:
    assert len(MISTRAL5_CATALOG) == 3
    by_repo = {v.repo_id: v for v in MISTRAL5_CATALOG}
    v38 = by_repo["shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB"]
    v32 = by_repo["shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB"]
    v24 = by_repo["shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"]

    assert v38.family == "mistral5"
    assert v38.resident_memory_gb == 38.4 and v38.disk_gb == 40.0
    assert v32.resident_memory_gb == 32.5 and v32.disk_gb == 34.1
    assert v24.resident_memory_gb == 24.0 and v24.disk_gb == 25.7
    assert v24.effective_memory_gb(preset="all") == 24.0
    assert v24.effective_memory_gb(preset="24gb_mac") == 10.8
    assert v24.effective_memory_gb(preset="16gb") == 13.3
    assert v24.effective_memory_gb(preset="12gb") == 10.3

    # Hardware-aware recommendations across Mac RAM tiers
    rec64, p64 = recommend_mistral5(64.0)
    assert rec64 == v38 and p64 == "all"
    rec48, p48 = recommend_mistral5(48.0)
    assert rec48 == v38 and p48 == "all"
    rec32, p32 = recommend_mistral5(32.0)
    assert rec32 == v24 and p32 == "all"
    rec24, p24 = recommend_mistral5(24.0)
    assert rec24 == v24 and p24 == "24gb_mac"
    rec16, p16 = recommend_mistral5(16.0)
    assert rec16 == v24 and p16 == "16gb"
    rec12, p12 = recommend_mistral5(12.0)
    assert rec12 == v24 and p12 == "12gb"

    assert mistral5_fit_rating(v38, 64.0) == "ideal"
    assert mistral5_fit_rating(v32, 48.0) == "ideal"
    assert mistral5_fit_rating(v24, 32.0) == "ideal"
    assert mistral5_fit_rating(v38, 24.0) == "fits"
    assert mistral5_fit_rating(v24, 24.0) == "ideal"
    assert mistral5_fit_rating(v24, 16.0) == "ideal"
    assert mistral5_fit_rating(v38, 16.0) == "tight"
    assert mistral5_fit_rating(v24, 12.0) == "tight"
    assert mistral5_fit_rating(v38, 12.0) == "too_large"
    assert mistral5_fit_rating(v24, 8.0) == "too_large"

    # Lookup and model family detection (HF repos, NemoChonk names, local manifests)
    assert lookup_mistral5_variant(v24.repo_id) == v24
    assert lookup_mistral5_variant("Mistral-5-Nano-LookAtMyQuant-32GB") == v32
    assert is_mistral5_model(v38.repo_id) is True
    assert is_mistral5_model("custom-org/NemoChonk-Nano-95B-A7B") is True
    assert is_mistral5_model("shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB") is False

    local_nano = tmp_path / "my-local-model"
    local_nano.mkdir()
    (local_nano / "manifest.json").write_text('{"format": "mistral5-nano-lamq-v1"}', encoding="utf-8")
    assert is_mistral5_model(str(local_nano)) is True

    local_mixed = tmp_path / "my-mixed-model"
    local_mixed.mkdir()
    (local_mixed / "manifest.json").write_text('{"format": "mistral5-nano-lamq-mixed-v1"}', encoding="utf-8")
    assert is_mistral5_model(str(local_mixed)) is True

    local_qwen = tmp_path / "my-qwen-model"
    local_qwen.mkdir()
    (local_qwen / "manifest.json").write_text('{"format": "qwen4-packed-1"}', encoding="utf-8")
    assert is_mistral5_model(str(local_qwen)) is False

    # scan_local_models detects Mistral 5 Nano snapshots in HF cache
    hf_root = tmp_path / "hf"
    hub = hf_hub_dir(hf_root)
    repo_dir = hub / "models--shinmegamiboson--Mistral-5-Nano-LookAtMyQuant-24GB"
    snap = repo_dir / "snapshots" / "deadbeef"
    blobs = repo_dir / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir(parents=True)
    (snap / "manifest.json").write_text('{"format": "mistral5-nano-lamq-v1"}', encoding="utf-8")
    (blobs / "experts").write_bytes(b"z" * 4096)
    (blobs / "tmp.incomplete").write_bytes(b"q" * 1024)

    scanned = scan_local_models(hf_root)
    entry = scanned["shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"]
    assert entry["downloaded"] is True
    assert entry["size_bytes"] == 4096
    assert entry["snapshot_path"] == str(snap)
    assert scanned["shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-38GB"]["downloaded"] is False


def test_mistral5_service_config_argv_and_cli(tmp_path: Path) -> None:
    import pytest

    # Config round-trip and defensive decoding for preset and cache_gb
    cfg_path = tmp_path / "config.json"
    cfg = ServiceConfig(
        model="shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB",
        model_id="nano-24",
        host="127.0.0.1",
        port=5267,
        context=131072,
        global_kv="q4_0",
        reasoning_effort="high",
        router_mode="balanced",
        gpu_expert_cache_mb=4096,
        drafter="mtp_rtr2",
        full_table=True,
        swift_overlay=True,
        preset=None,
        cache_gb=None,
        capacity=80,
        temp=0.2,
        top_p=0.9,
        top_k=40,
        prompt_cache_dir="/Volumes/FastSSD/cache",
        prompt_cache_gb=25.0,
    )
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path, ram_gb=24.0)
    assert loaded.preset is None and loaded.cache_gb is None

    # Auto preset omits --preset; Qwen4-only flags are NEVER emitted for Mistral 5 Nano
    argv_auto = build_serve_argv(loaded)
    assert argv_auto[0] == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"
    for forbidden in ("--global-kv", "--full-table", "--swift", "--router-mode", "--gpu-expert-cache-mb", "--preset", "--cache-gb"):
        assert forbidden not in argv_auto, f"{forbidden} must not appear in Mistral 5 Nano argv: {argv_auto}"
    assert "--host" in argv_auto and "--port" in argv_auto
    assert "--model-id" in argv_auto and "nano-24" in argv_auto
    assert "--context" in argv_auto and "131072" in argv_auto
    assert "--reasoning-effort" in argv_auto and "high" in argv_auto
    assert "--drafter" in argv_auto and "mtp_rtr2" in argv_auto
    assert "--capacity" in argv_auto and "80" in argv_auto
    assert "--temp" in argv_auto and "0.2" in argv_auto
    assert "--top-p" in argv_auto and "0.9" in argv_auto
    assert "--top-k" in argv_auto and "40" in argv_auto
    assert "--prompt-cache" in argv_auto and "--prompt-cache-dir" in argv_auto and "--prompt-cache-gb" in argv_auto

    # Explicit preset, cache_gb, and --no-mtp
    loaded.preset = "24gb_mac"
    loaded.cache_gb = 11.5
    loaded.drafter = "none"
    loaded.prompt_cache_dir = None
    save_config(loaded, cfg_path)
    reloaded = load_config(cfg_path, ram_gb=24.0)
    assert reloaded.preset == "24gb_mac" and reloaded.cache_gb == 11.5

    argv_explicit = build_serve_argv(reloaded)
    assert argv_explicit[argv_explicit.index("--preset") + 1] == "24gb_mac"
    assert argv_explicit[argv_explicit.index("--cache-gb") + 1] == "11.5"
    assert "--no-mtp" in argv_explicit and "--drafter" not in argv_explicit
    assert "--prompt-cache-dir" not in argv_explicit

    # Local directory detected via manifest.json also omits Qwen4-only flags
    local_dir = tmp_path / "local-checkpoint"
    local_dir.mkdir()
    (local_dir / "manifest.json").write_text('{"format": "mistral5-nano-lamq-v1"}', encoding="utf-8")
    local_cfg = ServiceConfig(model=str(local_dir), full_table=True, swift_overlay=True, router_mode="fast", gpu_expert_cache_mb=2048)
    local_argv = build_serve_argv(local_cfg)
    for forbidden in ("--global-kv", "--full-table", "--swift", "--router-mode", "--gpu-expert-cache-mb"):
        assert forbidden not in local_argv

    # Defensive decoding normalizes "auto" preset and negative cache_gb to None
    cfg_path.write_text(json.dumps({"preset": "auto", "cache_gb": -2.0}), encoding="utf-8")
    normalized = load_config(cfg_path, ram_gb=24.0)
    assert normalized.preset is None and normalized.cache_gb is None

    # CLI install/config with Mistral 5 Nano shorthands, preset, cache-gb, and swift rejection
    env = {
        "LAMQ_CONFIG_DIR": str(tmp_path / "m5_cfg"),
        "LAMQ_LOG_DIR": str(tmp_path / "m5_logs"),
        "LAMQ_LAUNCH_AGENTS_DIR": str(tmp_path / "m5_agents"),
    }
    with (
        patch.dict(os.environ, env, clear=False),
        patch("runtime_mlx.service.platform.system", return_value="Darwin"),
    ):
        # First set Qwen4 with swift + dflash2 + full_table
        assert cli_main([
            "service", "install",
            "--model", "14gb",
            "--swift",
            "--full-table",
            "--dflash2",
        ]) == 0
        # Switch to Mistral 5 Nano shorthand -> automatically clears Qwen4-only settings
        assert cli_main([
            "service", "install",
            "--model", "nano-24gb",
            "--preset", "24gb_mac",
            "--cache-gb", "11.5",
        ]) == 0
        saved = json.loads((tmp_path / "m5_cfg" / "config.json").read_text(encoding="utf-8"))
        assert saved["model"] == "shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-24GB"
        assert saved["preset"] == "24gb_mac"
        assert saved["cache_gb"] == 11.5
        assert saved["swift_overlay"] is False
        assert saved["full_table"] is False
        assert saved["router_mode"] is None
        assert saved["drafter"] is None

        # Explicitly requesting --swift on Mistral 5 Nano raises CLI error
        with pytest.raises(SystemExit):
            cli_main(["service", "install", "--model", "nano-32gb", "--swift"])

        # Negative --cache-gb raises CLI error
        with pytest.raises(SystemExit):
            cli_main(["service", "install", "--cache-gb", "-1"])
