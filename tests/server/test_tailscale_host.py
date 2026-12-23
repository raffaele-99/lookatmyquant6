"""Tests for Tailscale Serve host/origin/security handling across inference, UI, and management endpoints."""
from __future__ import annotations

import http.client
import json
import threading
import types
from http.server import ThreadingHTTPServer
from pathlib import Path

from runtime_mlx.server.app import ServerState
from runtime_mlx.server.handlers import make_handler


def _start_server(
    *,
    ui: bool = False,
    api_key: str | None = None,
    loopback: bool = True,
    ui_dir: Path | None = None,
):
    eng = types.SimpleNamespace(
        args=types.SimpleNamespace(context=4096, reasoning_effort="medium", no_repeat_guard=False),
        fmt="qwen4-packed-1",
        close=lambda: None,
    )
    state = ServerState(
        model="shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB",
        model_id="qwen4",
        host="127.0.0.1" if loopback else "0.0.0.0",
        port=0,
        ui_enabled=ui,
        phase="ready",
        engine=eng,
        management_enabled=loopback,
    )
    handler = make_handler(eng, "qwen4", api_key=api_key, loopback=loopback, ui=ui, state=state, ui_dir=ui_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def _req(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        hdrs = dict(headers or {})
        raw: bytes | None = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def test_tailscale_serve_host_accepted_with_forwarded_headers() -> None:
    srv = _start_server()
    try:
        port = srv.server_port
        # Standard Tailscale Serve forwards *.ts.net with Tailscale-User-Login and X-Forwarded-Proto: https.
        code, _, raw = _req(
            port,
            "GET",
            "/health",
            headers={
                "Host": "mac-mini.tail1234.ts.net",
                "Tailscale-User-Login": "user@example.com",
                "X-Forwarded-Proto": "https",
            },
        )
        assert code == 200 and json.loads(raw)["status"] == "ok"

        # Tagged tailnet device (X-Forwarded-Proto: https without Tailscale-User-Login).
        code2, _, raw2 = _req(
            port,
            "GET",
            "/health",
            headers={"Host": "mac-mini.tail1234.ts.net:8443", "X-Forwarded-Proto": "https"},
        )
        assert code2 == 200 and json.loads(raw2)["status"] == "ok"
    finally:
        srv.shutdown()
        srv.server_close()


def test_tailscale_serve_rejects_spoofed_or_unforwarded_hosts() -> None:
    srv = _start_server()
    try:
        port = srv.server_port
        # .ts.net without Tailscale proxy headers must still be rejected.
        assert _req(port, "GET", "/health", headers={"Host": "mac-mini.tail1234.ts.net"})[0] == 403

        # Malformed .ts.net hostnames must be rejected even with forwarded headers.
        for bad_host in (".ts.net", "ts.net", "bad..ts.net", "-bad.tail1234.ts.net", "evil.example.com"):
            code, _, _ = _req(
                port,
                "GET",
                "/health",
                headers={"Host": bad_host, "X-Forwarded-Proto": "https", "Tailscale-User-Login": "x"},
            )
            assert code == 403, bad_host

        # Cross-origin browser request against Tailscale host must still be rejected.
        code3, _, _ = _req(
            port,
            "GET",
            "/health",
            headers={
                "Host": "mac-mini.tail1234.ts.net",
                "X-Forwarded-Proto": "https",
                "Origin": "https://evil.example.com",
            },
        )
        assert code3 == 403

        # Cross-site API request with omitted Origin must also be rejected via Sec-Fetch-Site.
        for bad_site in ("cross-site", "same-site"):
            code4, _, _ = _req(
                port,
                "GET",
                "/v1/status",
                headers={
                    "Host": "mac-mini.tail1234.ts.net",
                    "X-Forwarded-Proto": "https",
                    "Sec-Fetch-Site": bad_site,
                },
            )
            assert code4 == 403, bad_site

        # Direct address-bar navigation (Sec-Fetch-Site: none, no Origin) stays allowed.
        code5, _, _ = _req(
            port,
            "GET",
            "/v1/status",
            headers={
                "Host": "mac-mini.tail1234.ts.net",
                "X-Forwarded-Proto": "https",
                "Sec-Fetch-Site": "none",
            },
        )
        assert code5 == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_tailscale_serve_ui_and_management_same_origin(tmp_path: Path) -> None:
    ui_dir = tmp_path / "ui"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<!doctype html><html></html>", encoding="utf-8")
    (ui_dir / "app.js").write_text("export const v = 1;\n", encoding="utf-8")

    srv = _start_server(ui=True, ui_dir=ui_dir)
    try:
        port = srv.server_port
        ts_base = {
            "Host": "mac-mini.tail1234.ts.net",
            "Tailscale-User-Login": "user@example.com",
            "X-Forwarded-Proto": "https",
        }
        ts_same_origin = {
            **ts_base,
            "Origin": "https://mac-mini.tail1234.ts.net",
            "Sec-Fetch-Site": "same-origin",
        }

        # Top-level UI load (no Origin, Sec-Fetch-Site: none or cross-site bookmark).
        st, hdrs, _ = _req(port, "GET", "/", headers={**ts_base, "Sec-Fetch-Site": "none"})
        assert st == 200 and "text/html" in hdrs["content-type"]

        # ES module script fetch sends CORS-mode Origin + Sec-Fetch-Site: same-origin.
        st_js, hdrs_js, _ = _req(port, "GET", "/ui/app.js", headers=ts_same_origin)
        assert st_js == 200 and "application/javascript" in hdrs_js["content-type"]

        # Management GET, PATCH, and POST work cleanly over same-origin Tailscale Serve.
        st_cat, _, raw_cat = _req(port, "GET", "/v1/catalog", headers=ts_same_origin)
        assert st_cat == 200 and "models" in json.loads(raw_cat)

        st_patch, _, raw_patch = _req(
            port, "PATCH", "/v1/settings", headers=ts_same_origin, body={"capacity": 70, "repeat_guard": False}
        )
        assert st_patch == 200
        patched = json.loads(raw_patch)
        assert patched["capacity"] == 70 and patched["repeat_guard"] is False

        # Safari same-origin Origin: null + Sec-Fetch-Site: same-origin works on PATCH and POST.
        safari_same = {**ts_base, "Origin": "null", "Sec-Fetch-Site": "same-origin"}
        st_saf, _, _ = _req(port, "PATCH", "/v1/settings", headers=safari_same, body={"capacity": 80})
        assert st_saf == 200

        # Non-443 Tailscale Serve port (e.g., :8443) matches https://host:8443 origin.
        ts_8443 = {
            "Host": "mac-mini.tail1234.ts.net:8443",
            "X-Forwarded-Proto": "https",
            "Origin": "https://mac-mini.tail1234.ts.net:8443",
            "Sec-Fetch-Site": "same-origin",
        }
        assert _req(port, "GET", "/v1/settings", headers=ts_8443)[0] == 200

        # Cross-origin management mutations over Tailscale are strictly blocked.
        evil = {**ts_base, "Origin": "https://evil.example.com", "Sec-Fetch-Site": "cross-site"}
        assert _req(port, "PATCH", "/v1/settings", headers=evil, body={"capacity": 20})[0] == 403
        assert _req(port, "POST", "/v1/model/unload", headers=evil)[0] == 403
        assert _req(port, "POST", "/v1/model/unload", headers={**ts_base, "Sec-Fetch-Site": "cross-site"})[0] == 403

        # Valid same-origin unload over Tailscale succeeds.
        st_un, _, raw_un = _req(port, "POST", "/v1/model/unload", headers=ts_same_origin)
        assert st_un == 200 and json.loads(raw_un)["phase"] == "unloaded"
    finally:
        srv.shutdown()
        srv.server_close()


def test_tailscale_serve_enforces_api_key_when_configured(tmp_path: Path) -> None:
    ui_dir = tmp_path / "ui"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<!doctype html><html></html>", encoding="utf-8")

    srv = _start_server(ui=True, api_key="ts-secret", ui_dir=ui_dir)
    try:
        port = srv.server_port
        ts_same = {
            "Host": "mac-mini.tail1234.ts.net",
            "X-Forwarded-Proto": "https",
            "Origin": "https://mac-mini.tail1234.ts.net",
            "Sec-Fetch-Site": "same-origin",
        }
        # Static UI loads without key so the browser can prompt for credentials.
        assert _req(port, "GET", "/", headers={"Host": "mac-mini.tail1234.ts.net", "X-Forwarded-Proto": "https"})[0] == 200
        # Management and status APIs require the key.
        assert _req(port, "GET", "/v1/status", headers=ts_same)[0] == 401
        assert _req(port, "PATCH", "/v1/settings", headers=ts_same, body={"capacity": 50})[0] == 401
        auth = {**ts_same, "Authorization": "Bearer ts-secret"}
        assert _req(port, "GET", "/v1/status", headers=auth)[0] == 200
        assert _req(port, "PATCH", "/v1/settings", headers=auth, body={"capacity": 50})[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()
