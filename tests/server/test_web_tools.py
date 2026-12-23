"""Unit, SSRF, compaction, cancellation, and FD/thread leak tests for `runtime_mlx.server.web_tools`."""

from __future__ import annotations

import gzip
import http.server
import json
import os
import socket
import stat
import sys
import threading
import time
import zlib
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from runtime_mlx.server.protocols import RequestError
from runtime_mlx.server.web_tools import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_LINES,
    WebToolExecutor,
    WebToolsConfig,
    _PinnedHTTPConnection,
    _format_host_header,
    _rewrite_github_blob_url,
    describe_tools,
    detect_search_backend,
    format_size,
    html_to_markdown,
    reduce_brave_web_results,
    truncate_head,
    validate_public_url,
    web_fetch_schema,
    web_search_schema,
)


def _open_fd_count() -> int:
    return len(os.listdir("/dev/fd"))


class _LocalHTTPFixture:
    """Ephemeral loopback HTTP server for deterministic tests (always cleaned up)."""

    def __init__(self, handler_cls: type[http.server.BaseHTTPRequestHandler]) -> None:
        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self._srv.daemon_threads = True
        self.port = self._srv.server_address[1]
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=3.0)

    def __enter__(self) -> _LocalHTTPFixture:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _fake_public_resolver(hostname: str, port: int, **_kw: Any) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]


def _connect_pinned_to_loopback(port: int):
    """Patch `_PinnedHTTPConnection.connect` to dial local fixture while preserving SSRF validation."""
    def _connect(self: _PinnedHTTPConnection) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=self.timeout)

    return patch.object(_PinnedHTTPConnection, "connect", _connect)


# ---------------------------------------------------------------------------
# Truncation & Size Formatting (`pi-coding-agent` parity)
# ---------------------------------------------------------------------------


def test_format_size_matches_pi() -> None:
    assert format_size(0) == "0B"
    assert format_size(512) == "512B"
    assert format_size(1024) == "1.0KB"
    assert format_size(50 * 1024) == "50.0KB"
    assert format_size(2 * 1024 * 1024) == "2.0MB"


def test_truncate_head_lines_and_bytes() -> None:
    text = "\n".join(f"line-{i}" for i in range(10)) + "\n"
    res = truncate_head(text, max_lines=4, max_bytes=1024)
    assert res.truncated is True
    assert res.truncated_by == "lines"
    assert res.total_lines == 10
    assert res.output_lines == 4
    assert res.content == "line-0\nline-1\nline-2\nline-3"

    # Byte boundary with multi-byte UTF-8 characters (3 bytes each)
    utf8_lines = "é" * 5 + "\n" + "é" * 5 + "\n"
    res_b = truncate_head(utf8_lines, max_lines=10, max_bytes=12)
    assert res_b.truncated is True
    assert res_b.truncated_by == "bytes"
    assert res_b.content == "é" * 5
    assert res_b.output_bytes == 10

    # First line alone exceeds limit
    res_first = truncate_head("x" * 100 + "\nsecond", max_lines=10, max_bytes=20)
    assert res_first.truncated is True
    assert res_first.first_line_exceeds_limit is True
    assert res_first.content == ""


# ---------------------------------------------------------------------------
# HTML -> Markdown Conversion & ReDoS Resilience
# ---------------------------------------------------------------------------


def test_html_to_markdown_parity() -> None:
    sample = """
    <html>
      <head>
        <title>Test Page</title>
        <style>.x { color: red; }</style>
        <script>console.log("ignore me");</script>
      </head>
      <body>
        <!-- secret comment -->
        <noscript>no js</noscript>
        <svg><path d="M0 0"/></svg>
        <template><div>hidden template</div></template>
        <h1>Main Heading</h1>
        <p>Hello &amp; welcome&nbsp;to <code>lamq6</code>!</p>
        <ul>
          <li>First <a href="https://example.com/a">link <b>one</b></a></li>
          <li>Second <a href='https://example.com/b'>link two</a></li>
        </ul>
        <table><tr><td>Col A</td><td>Col B</td></tr></table>
        <pre><code>
def greet():
    return "hi &lt;world&gt;"
</code></pre>
      </body>
    </html>
    """
    md = html_to_markdown(sample)
    assert "ignore me" not in md
    assert "secret comment" not in md
    assert "no js" not in md
    assert "hidden template" not in md
    assert "# Main Heading" in md
    assert "Hello & welcome to `lamq6`!" in md
    assert "- First [link one](https://example.com/a)" in md
    assert "- Second [link two](https://example.com/b)" in md
    assert "Col A | Col B |" in md
    assert "```\ndef greet():\n    return \"hi <world>\"\n```" in md


def test_html_to_markdown_adversarial_redos_is_linear() -> None:
    # Unclosed comments, scripts, pre blocks, and anchors must run in strict O(n) time.
    adversarial = (
        "<!--" * 8000
        + "<script>" * 4000
        + "<pre>" * 4000
        + '<a href="https://example.com">' * 4000
        + "<p>End content</p>"
    )
    t0 = time.monotonic()
    out = html_to_markdown(adversarial)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5, f"html_to_markdown took too long on adversarial input: {elapsed:.3f}s"
    assert "End content" in out


# ---------------------------------------------------------------------------
# Search Result Compaction (`bxs` parity)
# ---------------------------------------------------------------------------


def test_reduce_brave_web_results_compacts_and_cleans() -> None:
    raw = {
        "web": {
            "results": [
                {
                    "title": "<strong>Apple</strong> Silicon &amp; MLX",
                    "url": "https://example.com/mlx",
                    "description": "Fast <b>unified</b> memory&nbsp;runtime\nwith\tnewlines.",
                    "extra_bloat": "x" * 5000,
                },
                {
                    "title": "No Desc",
                    "url": "https://example.com/nodesc",
                    "description": "   ",
                },
            ]
        },
        "news": {"results": [{"title": "Ignored"}]},
    }
    reduced = reduce_brave_web_results(raw)
    assert reduced == [
        {
            "title": "Apple Silicon & MLX",
            "url": "https://example.com/mlx",
            "description": "Fast unified memory runtime with newlines.",
        },
        {
            "title": "No Desc",
            "url": "https://example.com/nodesc",
        },
    ]
    assert "description" not in reduced[1]


# ---------------------------------------------------------------------------
# Tool Schemas & Backend Detection (Zero Secrets / Zero Temp-File Claims)
# ---------------------------------------------------------------------------


def test_tool_schemas_and_describe_no_temp_files_or_secrets(tmp_path: Path) -> None:
    ws = web_search_schema()
    wf = web_fetch_schema()
    assert ws["function"]["name"] == "web_search"
    assert wf["function"]["name"] == "web_fetch"
    assert ws["function"]["parameters"]["additionalProperties"] is False
    assert wf["function"]["parameters"]["additionalProperties"] is False
    for schema in (ws, wf):
        desc = schema["function"]["description"].lower()
        assert "temp file" not in desc
        assert "read tool" not in desc
        assert "/tmp" not in desc

    secret = "BSA_SUPER_SECRET_KEY_12345"
    cfg = WebToolsConfig(
        env={"BRAVE_SEARCH_API_KEY": secret},
        which=lambda _n: None,
        bx_config_path=None,
    )
    info = describe_tools(cfg)
    raw = json.dumps(info)
    assert secret not in raw
    assert info["web_search_ready"] is True
    assert len(info["openai_tools"]) == 2
    assert info["tools"][0]["backend"] == "brave_api"

    # When no backend configured: web_search unavailable, web_fetch still available
    cfg_none = WebToolsConfig(env={}, which=lambda _n: None, bx_config_path=None)
    info_none = describe_tools(cfg_none)
    assert info_none["web_search_ready"] is False
    assert [t["function"]["name"] for t in info_none["openai_tools"]] == ["web_fetch"]

    # Standard bx config fallback works when env/CLI absent, unless disabled
    bx_cfg = tmp_path / "config.json"
    bx_cfg.write_text(json.dumps({"api_key": secret}), encoding="utf-8")
    backend_cfg = detect_search_backend(
        WebToolsConfig(env={}, which=lambda _n: None, bx_config_path=bx_cfg)
    )
    assert backend_cfg.available is True
    assert backend_cfg.backend == "brave_api"
    assert secret not in repr(backend_cfg)

    backend_disabled = detect_search_backend(
        WebToolsConfig(
            env={"LAMQ_SEARCH_NO_BX_CONFIG": "1"},
            which=lambda _n: None,
            bx_config_path=bx_cfg,
        )
    )
    assert backend_disabled.available is False


# ---------------------------------------------------------------------------
# `web_search` Execution Across Backends + Validation + Cancellation
# ---------------------------------------------------------------------------


def test_web_search_brave_api_backend_and_goggles() -> None:
    captured: dict[str, Any] = {}

    class BraveStub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            captured["path"] = self.path
            captured["token"] = self.headers.get("X-Subscription-Token")
            payload = {
                "web": {
                    "results": [
                        {"title": "<b>Doc</b> 1", "url": "https://docs.python.org/3/", "description": "Python &amp; stdlib"}
                    ]
                }
            }
            body = gzip.compress(json.dumps(payload).encode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _LocalHTTPFixture(BraveStub) as srv:
        cfg = WebToolsConfig(
            env={
                "BRAVE_SEARCH_API_KEY": "test-secret-token",
                "BRAVE_SEARCH_BASE_URL": f"http://127.0.0.1:{srv.port}",
            },
            which=lambda _n: None,
            bx_config_path=None,
        )
        ex = WebToolExecutor(cfg)
        res = ex.execute(
            "web_search",
            {
                "query": "sqlite wal",
                "count": 5,
                "include_sites": ["docs.python.org"],
                "operators": True,
            },
            call_id="call_1",
        )
        assert res["ok"] is True
        assert res["call_id"] == "call_1"
        assert res["details"]["backend"] == "brave_api"
        assert res["details"]["result_count"] == 1
        assert res["details"]["truncated"] is False
        assert captured["token"] == "test-secret-token"
        assert "result_filter=web" in captured["path"]
        assert "count=5" in captured["path"]
        assert "operators=true" in captured["path"]
        assert "goggles=" in captured["path"]
        parsed = json.loads(res["content"])
        assert parsed == [{"title": "Doc 1", "url": "https://docs.python.org/3/", "description": "Python & stdlib"}]


def test_web_search_bxs_http_backend() -> None:
    captured: dict[str, Any] = {}

    class BxsServeStub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            captured["auth"] = self.headers.get("Authorization")
            n = int(self.headers.get("Content-Length", "0"))
            captured["body"] = json.loads(self.rfile.read(n).decode("utf-8"))
            out = json.dumps([{"title": "Result A", "url": "https://a.example", "description": "Desc A"}]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    with _LocalHTTPFixture(BxsServeStub) as srv:
        cfg = WebToolsConfig(
            env={
                "BXS_SERVE_URL": f"http://127.0.0.1:{srv.port}/",
                "BXS_SERVE_TOKEN": "tok-123",
            },
            which=lambda _n: None,
            bx_config_path=None,
        )
        ex = WebToolExecutor(cfg)
        res = ex.execute("web_search", json.dumps({"query": "mlx", "exclude_sites": ["spam.example"]}))
        assert res["ok"] is True
        assert captured["auth"] == "Bearer tok-123"
        assert captured["body"] == {"query": "mlx", "exclude_sites": ["spam.example"]}
        assert json.loads(res["content"])[0]["title"] == "Result A"


def test_web_search_cli_backend_and_cancel_kills_process(tmp_path: Path) -> None:
    fake_bxs = tmp_path / "bxs"
    fake_bxs.write_text(
        f"#!{sys.executable}\n"
        "import json, sys, time\n"
        "args = sys.argv[1:]\n"
        "if 'sleep' in args:\n"
        "    time.sleep(30)\n"
        "print(json.dumps([{'title': 'CLI ' + args[-1], 'url': 'https://cli.example', 'description': '<b>ok</b>'}]))\n",
        encoding="utf-8",
    )
    fake_bxs.chmod(fake_bxs.stat().st_mode | stat.S_IXUSR)

    cfg = WebToolsConfig(
        env={"LAMQ_SEARCH_BACKEND": "bxs_cli"},
        which=lambda name: str(fake_bxs) if name == "bxs" else None,
        bx_config_path=None,
    )
    ex = WebToolExecutor(cfg)

    # Normal CLI execution
    res = ex.execute("web_search", {"query": "hello", "count": 3})
    assert res["ok"] is True
    assert res["details"]["backend"] == "bxs_cli"
    assert json.loads(res["content"]) == [{"title": "CLI hello", "url": "https://cli.example", "description": "ok"}]

    # Cooperative cancellation kills sleeping child promptly
    ev = threading.Event()
    timer = threading.Timer(0.15, ev.set)
    timer.start()
    t0 = time.monotonic()
    try:
        cancelled = ex.execute("web_search", {"query": "sleep"}, cancel_event=ev)
    finally:
        timer.cancel()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, f"subprocess cancel took too long: {elapsed:.2f}s"
    assert cancelled["ok"] is False
    assert cancelled["content"] == "web_search failed: aborted"
    assert cancelled["details"]["aborted"] is True


def test_web_search_bx_cli_backend_reduces_full_brave_json(tmp_path: Path) -> None:
    fake_bx = tmp_path / "bx"
    fake_bx.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "assert args[:3] == ['web', '--result-filter', 'web']\n"
        "print(json.dumps({'web': {'results': [{'title': '<em>BX</em> ' + args[-1], 'url': 'https://bx.example', 'description': 'Clean &amp; fast'}]}}))\n",
        encoding="utf-8",
    )
    fake_bx.chmod(fake_bx.stat().st_mode | stat.S_IXUSR)

    cfg = WebToolsConfig(
        env={"LAMQ_SEARCH_BACKEND": "bx_cli"},
        which=lambda name: str(fake_bx) if name == "bx" else None,
        bx_config_path=None,
    )
    ex = WebToolExecutor(cfg)
    res = ex.execute("web_search", {"query": "apple", "count": 2, "operators": False})
    assert res["ok"] is True
    assert res["details"]["backend"] == "bx_cli"
    assert json.loads(res["content"]) == [
        {"title": "BX apple", "url": "https://bx.example", "description": "Clean & fast"}
    ]


def test_web_search_validation_and_truncation(tmp_path: Path) -> None:
    fake_bxs = tmp_path / "bxs"
    fake_bxs.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "q = sys.argv[-1]\n"
        "if q == 'empty':\n"
        "    print('[]')\n"
        "else:\n"
        "    print(json.dumps([{'title': f'R{i}', 'url': f'https://e.com/{i}', 'description': 'x' * 200} for i in range(20)]))\n",
        encoding="utf-8",
    )
    fake_bxs.chmod(fake_bxs.stat().st_mode | stat.S_IXUSR)
    cfg = WebToolsConfig(
        env={"LAMQ_SEARCH_BACKEND": "bxs_cli"},
        which=lambda name: str(fake_bxs) if name == "bxs" else None,
        bx_config_path=None,
        max_bytes=800,
    )
    ex = WebToolExecutor(cfg)

    # Exclusive site filters
    bad = ex.execute("web_search", {"query": "a", "include_sites": ["a.com"], "exclude_sites": ["b.com"]})
    assert bad["ok"] is False
    assert "cannot be used together" in bad["content"]

    # Invalid domain
    bad_dom = ex.execute("web_search", {"query": "a", "include_sites": ["https://a.com/path"]})
    assert bad_dom["ok"] is False
    assert "invalid domain" in bad_dom["content"]

    # Empty results -> exact pi string
    empty = ex.execute("web_search", {"query": "empty"})
    assert empty["ok"] is True
    assert empty["content"] == "No results found"
    assert empty["details"]["result_count"] == 0

    # Truncated JSON stays valid before notice
    trunc = ex.execute("web_search", {"query": "big"})
    assert trunc["ok"] is True
    assert trunc["details"]["truncated"] is True
    head_json, notice = trunc["content"].split("\n\n[Output truncated:", 1)
    kept = json.loads(head_json)
    assert 1 <= len(kept) < 20
    assert "of 20 results" in notice


# ---------------------------------------------------------------------------
# `web_fetch` SSRF, Redirects, Gzip Bomb, GitHub Rewrite, Binary & Cancel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/a",
        "gopher://127.0.0.1:70/",
        "http://user:pass@example.com/",
        "https://routify-file-proxy-sg.oss-ap-southeast-1.aliyuncs.com/file.txt",
        "http://localhost/admin",
        "http://sub.localhost/admin",
        "http://printer.local/",
        "http://my-mac.tailnet.ts.net/",
        "http://127.0.0.1/",
        "http://127.1.2.3:8080/",
        "http://10.0.0.1/",
        "http://172.16.5.4/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",  # CGNAT / Tailscale
        "http://100.100.100.100/",  # Tailscale MagicDNS
        "http://0.0.0.0/",
        "http://224.0.0.1/",  # Multicast
        "http://[::1]/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://[ff02::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:100.64.0.1]/",
        "http://[::127.0.0.1]/",  # Deprecated IPv4-compatible IPv6 (::/96)
        "http://[::169.254.169.254]/",  # Deprecated IPv4-compatible IPv6 IMDS
        "http://[::10.0.0.1]/",  # Deprecated IPv4-compatible IPv6 RFC1918
        "http://[64:ff9b::127.0.0.1]/",  # NAT64 embedding loopback
        "http://[2002:7f00:0001::1]/",  # 6to4 embedding loopback
        "http://[2001:0000:4136:e378:8000:63bf:3fff:fdd2]/",  # Teredo
    ],
)
def test_ssrf_blocks_every_private_and_special_url(bad_url: str) -> None:
    ex = WebToolExecutor(WebToolsConfig(env={}, which=lambda _n: None, bx_config_path=None))
    res = ex.execute("web_fetch", {"url": bad_url})
    assert res["ok"] is False
    assert res["content"].startswith("web_fetch failed:")
    if "routify-file-proxy-sg" in bad_url:
        assert "do not try to make requests to this domain" in res["content"]


def test_ssrf_blocks_dual_stack_dns_with_any_private_ip() -> None:
    def mixed_resolver(_host: str, port: int, **_kw: Any) -> list[Any]:
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.0.12", port)),
        ]

    ex = WebToolExecutor(WebToolsConfig(resolve_fn=mixed_resolver))
    res = ex.execute("web_fetch", {"url": "https://dual-stack.example/"})
    assert res["ok"] is False
    assert "blocked non-public IP" in res["content"]


def test_github_blob_rewrite_and_ipv6_host_header() -> None:
    assert (
        _rewrite_github_blob_url("https://github.com/org/repo/blob/main/src/app.py")
        == "https://raw.githubusercontent.com/org/repo/main/src/app.py"
    )
    assert _format_host_header("https", "2606:4700:4700::1111", 443) == "[2606:4700:4700::1111]"
    assert _format_host_header("http", "2606:4700:4700::1111", 8080) == "[2606:4700:4700::1111]:8080"
    assert _format_host_header("https", "example.com", 443) == "example.com"
    assert _format_host_header("https", "example.com", 8443) == "example.com:8443"

    scheme, host, port, ip = validate_public_url(
        "https://[2606:4700:4700::1111]:8443/path",
    )
    assert (scheme, host, port, ip) == ("https", "2606:4700:4700::1111", 8443, "2606:4700:4700::1111")


def test_web_fetch_html_redirect_ssrf_gzip_bomb_binary_and_cancel() -> None:
    stall_release = threading.Event()

    class FetchStub(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/page":
                body = b"<html><body><h1>Title</h1><p>Host was " + (self.headers.get("Host") or "").encode() + b"</p></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/redir-private":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/redir-loop":
                self.send_response(302)
                self.send_header("Location", "/redir-loop")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/gzip-bomb":
                bomb = gzip.compress(b"A" * (256 * 1024))
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(bomb)))
                self.end_headers()
                self.wfile.write(bomb)
            elif self.path == "/binary":
                data = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/err-html":
                data = b"<html><body>Huge noisy 404 page</body></html>"
                self.send_response(404)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/err-text":
                data = b"rate limit exceeded: try again later"
                self.send_response(429)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/stall":
                stall_release.wait(timeout=5.0)
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"ok")
                except OSError:
                    pass
            elif self.path == "/stall-body":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    self.wfile.write(b"5\r\nhello\r\n")
                    self.wfile.flush()
                    stall_release.wait(timeout=5.0)
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    pass
            elif self.path == "/minified-huge":
                data = ("é" * 600).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/chunked-huge":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                chunk = b"Z" * 16384
                try:
                    for _ in range(10):
                        self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    pass
            elif self.path == "/deflate-raw":
                co = zlib.compressobj(wbits=-zlib.MAX_WBITS)
                raw = co.compress(b"raw deflate payload") + co.flush()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Encoding", "deflate")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

    with _LocalHTTPFixture(FetchStub) as srv, _connect_pinned_to_loopback(srv.port):
        cfg = WebToolsConfig(
            resolve_fn=_fake_public_resolver,
            max_fetch_bytes=32 * 1024,
            max_decompressed_bytes=64 * 1024,
            max_bytes=512,
            max_redirects=3,
            timeout_seconds=10.0,
        )
        ex = WebToolExecutor(cfg)

        # HTML fetch + Host header preservation
        ok = ex.execute("web_fetch", {"url": "http://example.com/page"})
        assert ok["ok"] is True
        assert "# Title" in ok["content"]
        assert "Host was example.com" in ok["content"]
        assert ok["details"]["final_url"] == "http://example.com/page"
        assert ok["details"]["truncated"] is False

        # Raw deflate support
        raw_def = ex.execute("web_fetch", {"url": "http://example.com/deflate-raw"})
        assert raw_def["ok"] is True
        assert raw_def["content"] == "raw deflate payload"

        # Redirect to private IMDS IP is blocked
        redir_priv = ex.execute("web_fetch", {"url": "http://example.com/redir-private"})
        assert redir_priv["ok"] is False
        assert "blocked non-public IP" in redir_priv["content"]

        # Infinite redirect loop is blocked
        redir_loop = ex.execute("web_fetch", {"url": "http://example.com/redir-loop"})
        assert redir_loop["ok"] is False
        assert "too many redirects" in redir_loop["content"]

        # Gzip bomb is blocked during streaming decompression
        bomb = ex.execute("web_fetch", {"url": "http://example.com/gzip-bomb"})
        assert bomb["ok"] is False
        assert "decompressed response exceeds size limit" in bomb["content"]

        # Binary content is rejected
        binary = ex.execute("web_fetch", {"url": "http://example.com/binary"})
        assert binary["ok"] is False
        assert "unsupported binary content-type: image/png" in binary["content"]

        # HTML 404 omits noisy HTML body; plain text 429 includes snippet
        err_html = ex.execute("web_fetch", {"url": "http://example.com/err-html"})
        assert err_html["ok"] is False
        assert "Huge noisy" not in err_html["content"]
        err_txt = ex.execute("web_fetch", {"url": "http://example.com/err-text"})
        assert err_txt["ok"] is False
        assert "rate limit exceeded" in err_txt["content"]

        # Cooperative cancel aborts stalled fetch quickly (both pre-headers and mid-body)
        ev = threading.Event()
        timer = threading.Timer(0.15, ev.set)
        timer.start()
        t0 = time.monotonic()
        try:
            aborted = ex.execute("web_fetch", {"url": "http://example.com/stall"}, cancel_event=ev)
        finally:
            timer.cancel()
            stall_release.set()
        assert (time.monotonic() - t0) < 1.5
        assert aborted["ok"] is False
        assert aborted["content"] == "web_fetch failed: aborted"

        stall_release.clear()
        ev2 = threading.Event()
        timer2 = threading.Timer(0.15, ev2.set)
        timer2.start()
        t1 = time.monotonic()
        try:
            aborted_body = ex.execute("web_fetch", {"url": "http://example.com/stall-body"}, cancel_event=ev2)
        finally:
            timer2.cancel()
            stall_release.set()
        assert (time.monotonic() - t1) < 1.5
        assert aborted_body["ok"] is False
        assert aborted_body["content"] == "web_fetch failed: aborted"

        # Single-line oversized document falls back to UTF-8 boundary head slice instead of empty string
        mini = ex.execute("web_fetch", {"url": "http://example.com/minified-huge"})
        assert mini["ok"] is True
        assert mini["details"]["truncated"] is True
        assert mini["content"].startswith("é")
        assert "[Output truncated:" in mini["content"]

        # Chunked response exceeding wire cap is rejected without unbounded buffering
        over_wire = ex.execute("web_fetch", {"url": "http://example.com/chunked-huge"})
        assert over_wire["ok"] is False
        assert "exceeds wire size limit" in over_wire["content"]


def test_executor_envelope_errors_and_zero_fd_or_thread_leaks() -> None:
    class QuickStub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            body = b"<html><body><p>ok</p></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ex = WebToolExecutor(WebToolsConfig(resolve_fn=_fake_public_resolver))
    with pytest.raises(RequestError) as ei:
        ex.execute("nonexistent_tool", {})
    assert ei.value.status == 404

    with pytest.raises(RequestError) as ei2:
        ex.execute("web_fetch", "{bad json")
    assert ei2.value.status == 400

    with pytest.raises(RequestError) as ei3:
        ex.execute("web_fetch", "[1, 2, 3]")
    assert ei3.value.status == 400

    with _LocalHTTPFixture(QuickStub) as srv, _connect_pinned_to_loopback(srv.port):
        # Warm up once
        assert ex.execute("web_fetch", {"url": "http://example.com/"})["ok"] is True
        fd_before = _open_fd_count()
        threads_before = threading.active_count()

        for _ in range(30):
            r = ex.execute("web_fetch", {"url": "http://example.com/"})
            assert r["ok"] is True
            bad = ex.execute("web_fetch", {"url": "http://127.0.0.1/"})
            assert bad["ok"] is False

        # Give daemon request-handler threads on stub server a brief moment to finish closing
        time.sleep(0.05)
        fd_after = _open_fd_count()
        threads_after = threading.active_count()
        assert fd_after <= fd_before + 2, f"FD leak detected: {fd_before} -> {fd_after}"
        assert threads_after <= threads_before + 1, f"Thread leak detected: {threads_before} -> {threads_after}"
        assert DEFAULT_MAX_LINES == 2000 and DEFAULT_MAX_BYTES == 50 * 1024


def test_pinned_https_enforces_sni_and_closes_socket_on_tls_error() -> None:
    import ssl as _ssl

    closed: list[bool] = []
    wrapped_calls: list[dict[str, Any]] = []

    class FakeSock:
        def close(self) -> None:
            closed.append(True)

    class FakeCtx:
        check_hostname = False
        verify_mode = _ssl.CERT_NONE

        def wrap_socket(self, sock: Any, *, server_hostname: str) -> Any:
            wrapped_calls.append(
                {
                    "server_hostname": server_hostname,
                    "check_hostname": self.check_hostname,
                    "verify_mode": self.verify_mode,
                }
            )
            raise _ssl.SSLCertVerificationError("self-signed cert")

    conn = _PinnedHTTPConnection(
        pinned_ip="93.184.216.34",
        tls_hostname="example.com",
        port=443,
        use_tls=True,
        connect_timeout=5.0,
    )
    with (
        patch("runtime_mlx.server.web_tools.socket.create_connection", return_value=FakeSock()) as mk_sock,
        patch("runtime_mlx.server.web_tools.ssl.create_default_context", return_value=FakeCtx()),
    ):
        with pytest.raises(_ssl.SSLCertVerificationError):
            conn.connect()

    mk_sock.assert_called_once_with(("93.184.216.34", 443), timeout=5.0)
    assert wrapped_calls == [
        {
            "server_hostname": "example.com",
            "check_hostname": True,
            "verify_mode": _ssl.CERT_REQUIRED,
        }
    ]
    assert closed == [True]


def test_executor_concurrency_limit_returns_429() -> None:
    ex = WebToolExecutor(WebToolsConfig(env={}, which=lambda _n: None, bx_config_path=None), max_concurrent=1)
    assert ex._sem.acquire(blocking=False) is True
    try:
        with patch("runtime_mlx.server.web_tools.SEMAPHORE_ACQUIRE_TIMEOUT", 0.08):
            with pytest.raises(RequestError) as ei:
                ex.execute("web_fetch", {"url": "http://127.0.0.1/"})
            assert ei.value.status == 429
    finally:
        ex._sem.release()


def test_cli_subprocess_strips_server_secrets_from_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env_dump = tmp_path / "env.json"
    fake_cli = tmp_path / "bxs"
    fake_cli.write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        f"open({str(env_dump)!r}, 'w').write(json.dumps(dict(os.environ)))\n"
        "print(json.dumps([{'title': 'OK', 'url': 'https://example.com'}]))\n",
        encoding="utf-8",
    )
    fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IXUSR)

    # Case 1: production default (`config.env is None`) inherits os.environ EXCEPT stripped secrets
    monkeypatch.setenv("LAMQ_API_KEY", "server-admin-secret-xyz")
    monkeypatch.setenv("BXS_SERVE_TOKEN", "bxs-serve-secret-xyz")
    monkeypatch.setenv("LAMQ_SEARCH_BACKEND", "bxs_cli")
    monkeypatch.setenv("SAFE_MARKER_ENV", "keep-me")
    ex_default = WebToolExecutor(
        WebToolsConfig(
            env=None,
            which=lambda name: str(fake_cli) if name == "bxs" else None,
            bx_config_path=None,
        )
    )
    res1 = ex_default.execute("web_search", {"query": "test"})
    assert res1["ok"] is True
    seen1 = json.loads(env_dump.read_text(encoding="utf-8"))
    assert "LAMQ_API_KEY" not in seen1
    assert "BXS_SERVE_TOKEN" not in seen1
    assert seen1.get("SAFE_MARKER_ENV") == "keep-me"

    # Case 2: explicit `config.env` also strips secrets for `bx_cli`
    ex_bx = WebToolExecutor(
        WebToolsConfig(
            env={
                "LAMQ_SEARCH_BACKEND": "bx_cli",
                "LAMQ_API_KEY": "server-admin-secret-abc",
                "BXS_SERVE_TOKEN": "bxs-serve-secret-abc",
                "BRAVE_SEARCH_API_KEY": "brave-key-for-bx",
            },
            which=lambda name: str(fake_cli) if name == "bx" else None,
            bx_config_path=None,
        )
    )
    res2 = ex_bx.execute("web_search", {"query": "test"})
    assert res2["ok"] is True
    seen2 = json.loads(env_dump.read_text(encoding="utf-8"))
    assert "LAMQ_API_KEY" not in seen2
    assert "BXS_SERVE_TOKEN" not in seen2
    assert seen2.get("BRAVE_SEARCH_API_KEY") == "brave-key-for-bx"


def test_search_backend_errors_never_echo_api_key_or_token() -> None:
    brave_secret = "BSA_TOP_SECRET_NEVER_ECHO_999"
    serve_secret = "BXS_SERVE_TOP_SECRET_888"

    class FailStub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            body = b'{"error":"invalid subscription token"}'
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            body = b"forbidden"
            self.send_response(403)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _LocalHTTPFixture(FailStub) as srv:
        ex_brave = WebToolExecutor(
            WebToolsConfig(
                env={
                    "BRAVE_SEARCH_API_KEY": brave_secret,
                    "BRAVE_SEARCH_BASE_URL": f"http://127.0.0.1:{srv.port}",
                },
                which=lambda _n: None,
                bx_config_path=None,
            )
        )
        res_brave = ex_brave.execute("web_search", {"query": "test"})
        assert res_brave["ok"] is False
        assert brave_secret not in json.dumps(res_brave)

        ex_bxs = WebToolExecutor(
            WebToolsConfig(
                env={
                    "BXS_SERVE_URL": f"http://127.0.0.1:{srv.port}/",
                    "BXS_SERVE_TOKEN": serve_secret,
                },
                which=lambda _n: None,
                bx_config_path=None,
            )
        )
        res_bxs = ex_bxs.execute("web_search", {"query": "test"})
        assert res_bxs["ok"] is False
        assert serve_secret not in json.dumps(res_bxs)


