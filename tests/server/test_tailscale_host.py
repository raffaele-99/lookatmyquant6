"""Tailscale Serve host validation for the inference and management APIs."""

from __future__ import annotations

import http.client
import json
import secrets
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from runtime_mlx.server import BoundedHTTPServer, make_handler

# No configured tailnet or external DNS lookup is needed.
TS_HOST = f"node.{secrets.token_hex(6)}.ts.net"
FORWARDED = {"Host": TS_HOST, "X-Forwarded-Proto": "https"}


@pytest.fixture
def server(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[BoundedHTTPServer]:
    engine = SimpleNamespace(
        args=SimpleNamespace(context=4096, reasoning_effort="medium", no_repeat_guard=False),
        fmt="qwen4-packed-1",
        close=lambda: None,
    )
    handler = make_handler(engine, "qwen4", api_key=getattr(request, "param", None), hf_home=str(tmp_path))
    with BoundedHTTPServer(("127.0.0.1", 0), handler) as srv:
        threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
        try:
            yield srv
        finally:
            srv.shutdown()


def _req(
    server: BoundedHTTPServer,
    method: str,
    path: str,
    *,
    headers: dict[str, str],
    body: dict | None = None,
) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5.0)
    try:
        raw = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=raw, headers={"Content-Type": "application/json", **headers})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_tailscale_serve_host_accepted_with_forwarded_headers(server: BoundedHTTPServer) -> None:
    for headers in (
        {**FORWARDED, "Tailscale-User-Login": "user@example.test"},
        {"Host": TS_HOST, "Tailscale-User-Login": "user@example.test"},
        {"Host": f"{TS_HOST}:8443", "X-Forwarded-Proto": "https"},
    ):
        assert _req(server, "GET", "/health", headers=headers) == (200, {"status": "ok"})
    code, models = _req(server, "GET", "/v1/models", headers=FORWARDED)
    assert code == 200 and models["data"][0]["id"] == "qwen4"


def test_tailscale_serve_rejects_spoofed_or_unforwarded_hosts(server: BoundedHTTPServer) -> None:
    assert _req(server, "GET", "/health", headers={"Host": TS_HOST})[0] == 403
    for bad_host in (".ts.net", "ts.net", "bad..ts.net", f"-{TS_HOST}", "example.test", f"{TS_HOST}.example.test"):
        headers = {**FORWARDED, "Host": bad_host, "Tailscale-User-Login": "user@example.test"}
        assert _req(server, "GET", "/health", headers=headers)[0] == 403, bad_host

    for refused in (
        {"Origin": "https://example.test"},
        {"Origin": f"https://{TS_HOST}", "Sec-Fetch-Site": "same-origin"},
        {"Origin": "null", "Sec-Fetch-Site": "same-origin"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
    ):
        headers = {**FORWARDED, **refused}
        assert _req(server, "GET", "/v1/status", headers=headers)[0] == 403
        assert _req(server, "POST", "/v1/model/unload", headers=headers)[0] == 403

    for site in ("none", "same-origin"):
        assert _req(server, "GET", "/v1/status", headers={**FORWARDED, "Sec-Fetch-Site": site})[0] == 200


def test_tailscale_serve_management(server: BoundedHTTPServer) -> None:
    code, catalogue = _req(server, "GET", "/v1/catalog", headers=FORWARDED)
    assert code == 200 and "models" in catalogue
    code, settings = _req(server, "PATCH", "/v1/settings", headers=FORWARDED, body={"capacity": 70, "repeat_guard": False})
    assert code == 200 and settings["capacity"] == 70 and settings["repeat_guard"] is False
    code, unloaded = _req(server, "POST", "/v1/model/unload", headers=FORWARDED)
    assert code == 200 and unloaded["phase"] == "unloaded"


API_KEY = secrets.token_hex(16)


@pytest.mark.parametrize("server", [API_KEY], indirect=True, ids=["authenticated"])
def test_tailscale_serve_enforces_api_key_when_configured(server: BoundedHTTPServer) -> None:
    assert _req(server, "GET", "/v1/status", headers=FORWARDED)[0] == 401
    assert _req(server, "PATCH", "/v1/settings", headers=FORWARDED, body={"capacity": 50})[0] == 401
    auth = {**FORWARDED, "Authorization": f"Bearer {API_KEY}"}
    assert _req(server, "GET", "/v1/status", headers=auth)[0] == 200
    assert _req(server, "PATCH", "/v1/settings", headers=auth, body={"capacity": 50})[0] == 200
