"""Unit tests for CapacityController, `/v1/capacity` HTTP control, and `lamq6` config/CLI wiring."""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime_mlx.common.capacity import (  # noqa: E402
    DEFAULT_CAPACITY,
    VALID_CAPACITIES,
    CapacityController,
    current_capacity_controller,
    normalize_capacity,
    snap_capacity,
)
from runtime_mlx.server import BoundedHTTPServer, ServerState, add_serve_args, make_handler  # noqa: E402
from runtime_mlx.service import ServiceConfig, build_serve_argv, load_config, save_config  # noqa: E402


def test_normalize_and_snap_capacity() -> None:
    assert VALID_CAPACITIES == (20, 30, 40, 50, 60, 70, 80, 90, 100)
    for pct in VALID_CAPACITIES:
        assert normalize_capacity(pct) == pct

    for bad in (0, 10, 15, 25, 55, 105, 110, -20, True, False, 50.0, "50", None):
        with pytest.raises(ValueError):
            normalize_capacity(bad)

    assert snap_capacity(None) == DEFAULT_CAPACITY
    assert snap_capacity(True) == DEFAULT_CAPACITY
    assert snap_capacity("bad") == DEFAULT_CAPACITY
    assert snap_capacity(float("nan")) == DEFAULT_CAPACITY
    assert snap_capacity(5) == 20
    assert snap_capacity(24) == 20
    assert snap_capacity(26) == 30
    assert snap_capacity(60) == 60
    assert snap_capacity(150) == 100


def test_capacity_controller_pacing_wakeup_cancel_and_qos() -> None:
    ctrl = CapacityController(100, max_pause_s=5.0, poll_s=0.05)
    sync_calls = 0

    def _sync() -> None:
        nonlocal sync_calls
        sync_calls += 1

    # At 100% capacity, pace is a zero-sleep no-op and skips sync_fn.
    assert ctrl.pace(0.2, sync_fn=_sync) == 0.0
    assert sync_calls == 0

    # At 50% capacity, sleep duration matches active_s (~0.05s) and calls sync_fn once.
    ctrl.set_capacity(50)
    t0 = time.monotonic()
    slept = ctrl.pace(0.05, sync_fn=_sync)
    dt = time.monotonic() - t0
    assert sync_calls == 1
    assert slept >= 0.04 and dt < 0.3

    # Raising capacity to 100% mid-sleep wakes the sleeping worker immediately.
    ctrl.set_capacity(20)
    woke = {}

    def _worker() -> None:
        t_start = time.monotonic()
        woke["slept"] = ctrl.pace(2.0)
        woke["wall"] = time.monotonic() - t_start

    th = threading.Thread(target=_worker)
    th.start()
    time.sleep(0.05)
    ctrl.set_capacity(100)
    th.join(timeout=2.0)
    assert not th.is_alive()
    assert woke["wall"] < 0.4

    # Cancel check aborts long sleep promptly.
    ctrl.set_capacity(20)
    cancelled = False

    def _cancel_worker() -> None:
        t_start = time.monotonic()
        ctrl.pace(2.0, cancel_check=lambda: cancelled)
        woke["cancel_wall"] = time.monotonic() - t_start

    th2 = threading.Thread(target=_cancel_worker)
    th2.start()
    time.sleep(0.05)
    cancelled = True
    th2.join(timeout=2.0)
    assert not th2.is_alive()
    assert woke["cancel_wall"] < 0.4

    # Scope binds current_capacity_controller() and updates/restores thread QoS cleanly.
    qos_events: list[bool] = []
    with patch("runtime_mlx.common.capacity.set_thread_qos", side_effect=lambda low: qos_events.append(low) or True):
        from runtime_mlx.common import capacity as cap_mod

        cap_mod._TLS.qos_low = None
        ctrl.set_capacity(60)
        assert current_capacity_controller() is None
        with ctrl.scope():
            assert current_capacity_controller() is ctrl
            assert qos_events[-1] is True
            ctrl.set_capacity(100)
            ctrl.apply_qos()
            assert qos_events[-1] is False
            ctrl.set_capacity(40)
            ctrl.apply_qos()
            assert qos_events[-1] is True
        assert current_capacity_controller() is None
        assert qos_events[-1] is False


def _http_json(port: int, method: str, path: str, payload: dict | None = None, *, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        hdrs = dict(headers or {})
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, json.loads(raw)
    finally:
        conn.close()


def test_http_capacity_endpoint_live_and_validation() -> None:
    fake_engine = SimpleNamespace(max_concurrent=1, args=SimpleNamespace(context=262144, reasoning_effort="medium"))
    state = ServerState(model="dummy", model_id="dummy", host="127.0.0.1", port=0, phase="ready", engine=fake_engine)
    handler = make_handler(fake_engine, "dummy", loopback=True, state=state)
    srv = BoundedHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        st, body = _http_json(port, "GET", "/v1/status")
        assert st == 200 and body["capacity"] == 100

        st, body = _http_json(port, "GET", "/v1/capacity")
        assert st == 200 and body == {"capacity": 100}

        # Live update works even while a request is active (does not block on semaphore).
        state.begin_request()
        try:
            st, body = _http_json(port, "POST", "/v1/capacity", {"capacity": 40})
            assert st == 200 and body == {"capacity": 40}
            assert state.capacity == 40
            assert fake_engine.capacity_controller.capacity == 40
        finally:
            state.end_request(served=False)

        st, body = _http_json(port, "GET", "/v1/status")
        assert st == 200 and body["capacity"] == 40

        for bad in ({"capacity": 10}, {"capacity": 55}, {"capacity": 110}, {"capacity": True}, {}):
            st, _ = _http_json(port, "POST", "/v1/capacity", bad)
            assert st == 400
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)


def test_http_capacity_rejected_off_loopback() -> None:
    fake_engine = SimpleNamespace(max_concurrent=1, args=SimpleNamespace(context=262144, reasoning_effort="medium"))
    state = ServerState(model="dummy", model_id="dummy", host="0.0.0.0", port=0, phase="ready", engine=fake_engine)
    handler = make_handler(fake_engine, "dummy", api_key="secret", loopback=False, state=state)
    srv = BoundedHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        st, _ = _http_json(
            port,
            "POST",
            "/v1/capacity",
            {"capacity": 50},
            headers={"Authorization": "Bearer secret"},
        )
        assert st == 403
        assert state.capacity == 100
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)


def test_service_config_and_cli_capacity_wiring(tmp_path: Path) -> None:
    ap = argparse.ArgumentParser()
    add_serve_args(ap)
    assert ap.parse_args(["dummy"]).capacity == 100
    assert ap.parse_args(["dummy", "--capacity", "30"]).capacity == 30
    with pytest.raises(SystemExit):
        ap.parse_args(["dummy", "--capacity", "15"])

    cfg = ServiceConfig.default_for_hardware(ram_gb=24.0)
    assert cfg.capacity == 100
    assert "--capacity" not in build_serve_argv(cfg)

    cfg.capacity = 60
    argv = build_serve_argv(cfg)
    assert argv[argv.index("--capacity") + 1] == "60"

    cfg_path = tmp_path / "config.json"
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path, ram_gb=24.0)
    assert loaded.capacity == 60

    # Defensive snap on hand-edited config values.
    cfg_path.write_text(json.dumps({"capacity": 12}), encoding="utf-8")
    assert load_config(cfg_path, ram_gb=24.0).capacity == 20
