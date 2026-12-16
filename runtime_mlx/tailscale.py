"""Tailscale CLI discovery, status parsing, and `tailscale serve` control.

Mirrors `macos/Sources/LookAtMyQuantCore/TailscaleService.swift` so the CLI
and native macOS Menu Bar App share identical port selection and state parsing.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any

CANDIDATE_HTTPS_PORTS: tuple[int, ...] = (443, 8443, 10000)

DEFAULT_CLI_PATHS: tuple[str, ...] = (
    "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
    "/opt/homebrew/bin/tailscale",
    "/usr/local/bin/tailscale",
)


@dataclass(frozen=True)
class TailscaleServeState:
    """Snapshot of local Tailscale status and `tailscale serve` proxy state."""

    installed: bool
    running: bool
    is_serving: bool
    active_https_port: int | None = None
    serve_url: str | None = None
    node_dns_name: str | None = None
    cli_path: str | None = None
    occupied_https_ports: frozenset[int] = field(default_factory=frozenset)

    @property
    def api_base_url(self) -> str | None:
        return f"{self.serve_url}/v1" if self.serve_url else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "installed": self.installed,
            "running": self.running,
            "is_serving": self.is_serving,
            "active_https_port": self.active_https_port,
            "serve_url": self.serve_url,
            "api_base_url": self.api_base_url,
            "node_dns_name": self.node_dns_name,
            "cli_path": self.cli_path,
            "occupied_https_ports": sorted(self.occupied_https_ports),
        }


def discover_tailscale_cli(candidates: tuple[str, ...] = DEFAULT_CLI_PATHS) -> str | None:
    """Locate an executable `tailscale` CLI binary if installed."""
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return shutil.which("tailscale")


def parse_status_json(raw: str | bytes) -> tuple[bool, str | None]:
    """Parse `tailscale status --json` into `(running, dns_name)`."""
    try:
        root = json.loads(raw)
    except (ValueError, TypeError):
        return False, None
    if not isinstance(root, dict):
        return False, None
    running = str(root.get("BackendState") or "") == "Running"
    self_node = root.get("Self")
    dns_name: str | None = None
    if isinstance(self_node, dict):
        raw_dns = str(self_node.get("DNSName") or "").strip().rstrip(".")
        if raw_dns:
            dns_name = raw_dns
    return running, dns_name


def _split_host_port(host_port: str) -> tuple[str, int] | None:
    if ":" not in host_port:
        return None
    host, port_str = host_port.rsplit(":", 1)
    if not host:
        return None
    try:
        return host, int(port_str)
    except ValueError:
        return None


def parse_serve_status_json(
    raw: str | bytes,
    *,
    target_port: int,
) -> tuple[bool, int | None, str | None, frozenset[int]]:
    """Parse `tailscale serve status --json` and check whether `target_port` is proxied."""
    try:
        root = json.loads(raw)
    except (ValueError, TypeError):
        return False, None, None, frozenset()
    if not isinstance(root, dict):
        return False, None, None, frozenset()

    web = root.get("Web")
    if not isinstance(web, dict):
        return False, None, None, frozenset()

    target_proxies = {
        f"http://127.0.0.1:{target_port}",
        f"http://localhost:{target_port}",
        f"http://[::1]:{target_port}",
    }
    occupied: set[int] = set()
    matched_port: int | None = None
    matched_url: str | None = None

    for host_port in sorted(web):
        parsed = _split_host_port(str(host_port))
        if parsed is None:
            continue
        host, https_port = parsed
        occupied.add(https_port)
        if matched_port is not None:
            continue
        entry = web.get(host_port)
        if not isinstance(entry, dict):
            continue
        handlers = entry.get("Handlers")
        root_handler = handlers.get("/") if isinstance(handlers, dict) else None
        proxy = str(root_handler.get("Proxy") or "").strip().rstrip("/") if isinstance(root_handler, dict) else ""
        if proxy in target_proxies:
            matched_port = https_port
            matched_url = f"https://{host}" if https_port == 443 else f"https://{host}:{https_port}"

    return matched_port is not None, matched_port, matched_url, frozenset(occupied)


def preferred_https_port(occupied_https_ports: set[int] | frozenset[int] = frozenset()) -> int:
    """Return the cleanest unoccupied HTTPS port for `tailscale serve` (preferring 443)."""
    for port in CANDIDATE_HTTPS_PORTS:
        if port not in occupied_https_ports:
            return port
    return 443


def enable_arguments(local_port: int, occupied_https_ports: set[int] | frozenset[int] = frozenset()) -> list[str]:
    """Build `tailscale` CLI arguments to proxy `local_port` over private tailnet HTTPS."""
    https_port = preferred_https_port(occupied_https_ports)
    if https_port == 443:
        return ["serve", "--bg", str(local_port)]
    return ["serve", "--bg", f"--https={https_port}", f"http://127.0.0.1:{local_port}"]


def disable_arguments(https_port: int = 443) -> list[str]:
    """Build `tailscale` CLI arguments to disable `tailscale serve` on `https_port`."""
    return ["serve", f"--https={https_port}", "off"]


def _run_tailscale(cli: str, args: list[str], *, timeout: float = 8.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [cli, *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def query_tailscale_state(*, target_port: int, cli_path: str | None = None) -> TailscaleServeState:
    """Inspect local Tailscale availability and whether `target_port` is actively served."""
    cli = cli_path or discover_tailscale_cli()
    if not cli:
        return TailscaleServeState(installed=False, running=False, is_serving=False)

    try:
        st_res = _run_tailscale(cli, ["status", "--json"], timeout=5.0)
    except (OSError, subprocess.TimeoutExpired):
        return TailscaleServeState(installed=True, running=False, is_serving=False, cli_path=cli)

    if st_res.returncode != 0:
        return TailscaleServeState(installed=True, running=False, is_serving=False, cli_path=cli)

    running, dns_name = parse_status_json(st_res.stdout)
    if not running:
        return TailscaleServeState(
            installed=True,
            running=False,
            is_serving=False,
            node_dns_name=dns_name,
            cli_path=cli,
        )

    try:
        serve_res = _run_tailscale(cli, ["serve", "status", "--json"], timeout=5.0)
        serve_out = serve_res.stdout if serve_res.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        serve_out = ""

    is_serving, active_port, serve_url, occupied = parse_serve_status_json(serve_out, target_port=target_port)
    return TailscaleServeState(
        installed=True,
        running=True,
        is_serving=is_serving,
        active_https_port=active_port,
        serve_url=serve_url,
        node_dns_name=dns_name,
        cli_path=cli,
        occupied_https_ports=occupied,
    )


def set_tailscale_serve(
    *,
    enable: bool,
    local_port: int,
    cli_path: str | None = None,
) -> tuple[TailscaleServeState, str | None]:
    """Enable or disable `tailscale serve` for `local_port`, returning `(new_state, error_message)`."""
    state = query_tailscale_state(target_port=local_port, cli_path=cli_path)
    if not state.installed or not state.cli_path:
        return state, "Tailscale CLI not found."
    if not state.running:
        return state, "Tailscale is installed but not running."
    if enable and state.is_serving:
        return state, None
    if not enable and not state.is_serving:
        return state, None

    args = (
        enable_arguments(local_port, state.occupied_https_ports)
        if enable
        else disable_arguments(state.active_https_port or 443)
    )
    try:
        res = _run_tailscale(state.cli_path, args, timeout=10.0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return state, f"Tailscale Serve failed: {exc}"

    updated = query_tailscale_state(target_port=local_port, cli_path=state.cli_path)
    if res.returncode != 0:
        msg = (res.stderr or res.stdout).strip() or f"Tailscale Serve exited with code {res.returncode}."
        return updated, msg
    return updated, None
