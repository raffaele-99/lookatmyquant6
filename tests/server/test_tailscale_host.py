"""Tests for Tailscale Serve host header handling on loopback servers."""
from __future__ import annotations

import json
import threading
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from runtime_mlx.server.app import ServerState
from runtime_mlx.server.handlers import make_handler


def _start_loopback_server():
    state = ServerState(model="test", model_id="qwen4", host="127.0.0.1", port=0, phase="ready")
    handler = make_handler(types.SimpleNamespace(), "qwen4", api_key=None, loopback=True, ui=False, state=state)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def _get_health(port: int, headers: dict[str, str]) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/health", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_tailscale_serve_host_accepted_with_forwarded_headers() -> None:
    srv = _start_loopback_server()
    try:
        port = srv.server_port
        # Standard Tailscale Serve forwards *.ts.net with Tailscale-User-Login and X-Forwarded-Proto: https.
        code, body = _get_health(
            port,
            {
                "Host": "mac-mini.tail1234.ts.net",
                "Tailscale-User-Login": "user@example.com",
                "X-Forwarded-Proto": "https",
            },
        )
        assert code == 200 and body["status"] == "ok"

        # Tagged tailnet device (X-Forwarded-Proto: https without Tailscale-User-Login).
        code2, body2 = _get_health(
            port,
            {"Host": "mac-mini.tail1234.ts.net:8443", "X-Forwarded-Proto": "https"},
        )
        assert code2 == 200 and body2["status"] == "ok"
    finally:
        srv.shutdown()
        srv.server_close()


def test_tailscale_serve_rejects_spoofed_or_unforwarded_hosts() -> None:
    srv = _start_loopback_server()
    try:
        port = srv.server_port
        # .ts.net without Tailscale proxy headers must still be rejected.
        code, _ = _get_health(port, {"Host": "mac-mini.tail1234.ts.net"})
        assert code == 403

        # Non-.ts.net host must always be rejected even with X-Forwarded-Proto.
        code2, _ = _get_health(
            port,
            {"Host": "evil.example.com", "X-Forwarded-Proto": "https", "Tailscale-User-Login": "x"},
        )
        assert code2 == 403

        # Cross-origin browser request against Tailscale host must still be rejected.
        code3, _ = _get_health(
            port,
            {
                "Host": "mac-mini.tail1234.ts.net",
                "X-Forwarded-Proto": "https",
                "Origin": "https://evil.example.com",
            },
        )
        assert code3 == 403
    finally:
        srv.shutdown()
        srv.server_close()
