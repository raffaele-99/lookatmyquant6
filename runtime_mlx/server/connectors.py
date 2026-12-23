"""Read-only, opt-in local connectors (IMAP Mail and Local Folders) for `lamq6 serve`.

Pure Python stdlib implementation with zero `mlx` or third-party dependencies:
- Local `0o600` JSON config store (`integrations.json`) with atomic writes and env defaults.
- Strictly read-only IMAP Mail connector (`EXAMINE` + `BODY.PEEK[]`, 10s socket timeout,
  guaranteed socket/FD cleanup, loopback-only TLS relaxation for Proton Mail Bridge).
- Strictly sandboxed Local Folders connector (off by default, symlink-resolved containment,
  hidden/VCS/build exclusion, binary rejection, bounded walk, cooperative cancellation).
"""

from __future__ import annotations

import codecs
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import email
import email.header
import email.message
import email.policy
import email.utils
import imaplib
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import ssl
import stat
import tempfile
import threading
import time
from typing import Any

from ..service import default_config_path
from .protocols import RequestError
from .web_tools import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_LINES,
    format_size,
    html_to_markdown,
    truncate_head,
)

MAIL_TOOL_NAMES: tuple[str, ...] = ("mail_list_folders", "mail_search", "mail_read")
FOLDERS_TOOL_NAMES: tuple[str, ...] = ("files_search", "files_read")
CONNECTOR_TOOL_NAMES: tuple[str, ...] = MAIL_TOOL_NAMES + FOLDERS_TOOL_NAMES

DEFAULT_MAIL_HOST = "127.0.0.1"
DEFAULT_MAIL_PORT = 1143
DEFAULT_MAIL_TLS = "starttls"
DEFAULT_MAIL_VERIFY_TLS = False
VALID_TLS_MODES: tuple[str, ...] = ("starttls", "ssl", "none")

IMAP_TIMEOUT_SECONDS = 10.0
DEFAULT_MAIL_SEARCH_COUNT = 15
MAX_MAIL_SEARCH_COUNT = 25
MAX_MAIL_DAYS = 3650
MAX_MAIL_QUERY_CHARS = 512
MAX_MAIL_FOLDER_CHARS = 256
MAX_MAIL_HOST_CHARS = 255
MAX_MAIL_USERNAME_CHARS = 320
MAX_MAIL_PASSWORD_CHARS = 1024

DEFAULT_FILES_SEARCH_COUNT = 15
MAX_FILES_SEARCH_COUNT = 50
DEFAULT_FILES_READ_MAX_LINES = 200
MAX_FILES_READ_LINES = DEFAULT_MAX_LINES
MAX_LOCAL_FOLDERS = 32
MAX_WALK_FILES = 5000
FILES_WALK_DEADLINE_SECONDS = 10.0
MAX_FILE_SCAN_BYTES = 2 * 1024 * 1024
MAX_FILE_READ_SCAN_BYTES = 16 * 1024 * 1024
BINARY_SNIFF_BYTES = 8192
MAX_SNIPPET_CHARS = 240
MAX_ERROR_CHARS = 500

DEFAULT_MAX_CONCURRENT_CONNECTORS = 4
SEMAPHORE_ACQUIRE_TIMEOUT = 5.0
CANCEL_POLL_SECONDS = 0.05

_IMAP_MONTHS: tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)

SKIP_DIR_NAMES: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".DS_Store",
    ".Trash",
    ".Spotlight-V100",
    ".fseventsd",
})

_BINARY_EXTENSIONS: frozenset[str] = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".heic", ".heif", ".bmp", ".ico", ".tiff", ".tif",
    ".pdf", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".dmg", ".pkg", ".iso",
    ".app", ".dylib", ".so", ".dll", ".exe", ".o", ".a", ".pyc", ".pyo", ".wasm", ".class", ".jar",
    ".sqlite", ".sqlite3", ".db", ".wal", ".shm",
    ".mp3", ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".wav", ".flac", ".aac", ".m4a", ".ogg", ".opus",
    ".ttf", ".otf", ".woff", ".woff2", ".eot",
    ".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".onnx", ".bin",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".pages", ".numbers", ".key",
})

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_CTRL_KEEP_NL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_WS_RE = re.compile(r"\s+")
_UID_META_RE = re.compile(rb"\bUID\s+(\d+)\b", re.IGNORECASE)
_LIST_LINE_RE = re.compile(rb"^\(([^)]*)\)\s+(NIL|\"(?:\\.|[^\"])*\")\s+(.+)$")

_MAIL_PATCH_KEYS: frozenset[str] = frozenset({
    "enabled",
    "host",
    "port",
    "tls",
    "verify_tls",
    "username",
    "password",
    "clear_password",
})
_FOLDERS_PATCH_KEYS: frozenset[str] = frozenset({"enabled", "folders"})
_TOP_PATCH_KEYS: frozenset[str] = frozenset({"mail", "folders"})


class _ConnectorRuntimeError(Exception):
    """Expected connector failure returned cleanly as `ok: false`."""


class _ConnectorCancelledError(Exception):
    """Connector call cancelled via `cancel_event`."""


@dataclass(frozen=True)
class MailConfig:
    """Effective runtime configuration for the read-only IMAP Mail connector."""

    enabled: bool = False
    host: str = DEFAULT_MAIL_HOST
    port: int = DEFAULT_MAIL_PORT
    tls: str = DEFAULT_MAIL_TLS
    verify_tls: bool = DEFAULT_MAIL_VERIFY_TLS
    username: str = ""
    password: str = field(default="", repr=False)


@dataclass(frozen=True)
class FoldersConfig:
    """Effective runtime configuration for the read-only Local Folders connector."""

    enabled: bool = False
    folders: tuple[str, ...] = ()


@dataclass(frozen=True)
class IntegrationsConfig:
    """Combined effective configuration for all local connectors."""

    mail: MailConfig = field(default_factory=MailConfig)
    folders: FoldersConfig = field(default_factory=FoldersConfig)


# --------------------------------------------------------------------------- helpers


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise _ConnectorCancelledError("aborted")


def _is_loopback_host(host: str) -> bool:
    """Return True strictly for loopback hosts (`127.0.0.1`, `localhost`, `::1`, or `127.0.0.0/8`)."""
    raw = host.strip().lower()
    if not raw:
        return False
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    if raw == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return False
    return bool(ip.is_loopback)


def _strip_host_brackets(host: str) -> str:
    s = host.strip()
    if s.startswith("[") and s.endswith("]"):
        return s[1:-1]
    return s


def _sanitize_error(message: str, secrets: Sequence[str] = ()) -> str:
    """Redact any secret material and collapse control characters in error messages."""
    text = str(message) if message is not None else "unknown error"
    for secret in secrets:
        if isinstance(secret, str) and secret:
            text = text.replace(secret, "[REDACTED]")
    text = _CTRL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    if not text:
        return "unknown error"
    if len(text) > MAX_ERROR_CHARS:
        return text[: MAX_ERROR_CHARS - 3].rstrip() + "..."
    return text


def _clean_line_text(text: str) -> str:
    return _WS_RE.sub(" ", _CTRL_RE.sub(" ", text)).strip()


def _utf8_head_slice(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    end = max_bytes
    while end > 0 and (raw[end] & 0xC0) == 0x80:
        end -= 1
    return raw[:end].decode("utf-8", errors="ignore")


def _format_truncated_text(
    text: str,
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[str, bool, int, int]:
    """Truncate multi-line text with `truncate_head` and append a compact notice if clipped."""
    trunc = truncate_head(text, max_lines=max_lines, max_bytes=max_bytes)
    if trunc.first_line_exceeds_limit:
        sliced = _utf8_head_slice(text, max_bytes)
        sliced_bytes = len(sliced.encode("utf-8"))
        out = (
            f"{sliced}\n\n"
            f"[Output truncated: showing {format_size(sliced_bytes)} "
            f"of {format_size(trunc.total_bytes)}.]"
        )
        return out, True, len(out.encode("utf-8")), trunc.total_bytes
    if trunc.truncated:
        omitted_lines = trunc.total_lines - trunc.output_lines
        omitted_bytes = trunc.total_bytes - trunc.output_bytes
        out = (
            f"{trunc.content}\n\n"
            f"[Output truncated: showing {trunc.output_lines} of {trunc.total_lines} lines "
            f"({format_size(trunc.output_bytes)} of {format_size(trunc.total_bytes)}). "
            f"{omitted_lines} lines ({format_size(omitted_bytes)}) omitted.]"
        )
        return out, True, len(out.encode("utf-8")), trunc.total_bytes
    return trunc.content, False, trunc.output_bytes, trunc.total_bytes


def _serialize_compact_json_list(
    items: list[dict[str, Any]] | list[str],
    *,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[str, bool, int, int]:
    """Serialize a list as single-line compact JSON bounded to `max_bytes`."""
    full_json = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    total_bytes = len(full_json.encode("utf-8"))
    if total_bytes <= max_bytes:
        return full_json, False, total_bytes, total_bytes

    kept: list[Any] = []
    cur_bytes = 2  # "[]"
    for item in items:
        encoded = json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        extra = len(encoded) + (1 if kept else 0)
        if cur_bytes + extra > max_bytes:
            break
        kept.append(item)
        cur_bytes += extra

    if kept:
        kept_json = json.dumps(kept, ensure_ascii=False, separators=(",", ":"))
        out_bytes = len(kept_json.encode("utf-8"))
        notice = (
            f"\n\n[Output truncated: showing {len(kept)} of {len(items)} items "
            f"({format_size(out_bytes)} of {format_size(total_bytes)}).]"
        )
        return kept_json + notice, True, out_bytes, total_bytes

    sliced = _utf8_head_slice(full_json, max_bytes)
    out_bytes = len(sliced.encode("utf-8"))
    notice = (
        f"\n\n[Output truncated: showing {format_size(out_bytes)} of {format_size(total_bytes)}.]"
    )
    return sliced + notice, True, out_bytes, total_bytes


# --------------------------------------------------------------------------- config store (0o600)


def default_integrations_path(env: Mapping[str, str] | None = None) -> Path:
    """Resolve `integrations.json` path from `LAMQ_INTEGRATIONS_PATH` or next to `config.json`."""
    src_env = os.environ if env is None else env
    override = (src_env.get("LAMQ_INTEGRATIONS_PATH") or "").strip()
    if override:
        return Path(override).expanduser()
    cfg_dir_override = (src_env.get("LAMQ_CONFIG_DIR") or "").strip()
    if cfg_dir_override:
        return Path(cfg_dir_override).expanduser() / "integrations.json"
    return default_config_path().parent / "integrations.json"


def _parse_env_folders(raw: str) -> list[str]:
    stripped = raw.strip()
    if not stripped:
        return []
    entries: list[str]
    if stripped.startswith("["):
        try:
            loaded = json.loads(stripped)
        except ValueError:
            loaded = None
        if isinstance(loaded, list):
            entries = [item.strip() for item in loaded if isinstance(item, str) and item.strip()]
        else:
            entries = []
    else:
        entries = [part.strip() for part in stripped.split(os.pathsep) if part.strip()]

    out: list[str] = []
    seen: set[str] = set()
    for item in entries:
        if "\x00" in item:
            continue
        if not Path(item).expanduser().is_absolute():
            continue
        if item not in seen:
            seen.add(item)
            out.append(item)
        if len(out) >= MAX_LOCAL_FOLDERS:
            break
    return out


def _env_defaults(env: Mapping[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    mail: dict[str, Any] = {
        "enabled": False,
        "host": DEFAULT_MAIL_HOST,
        "port": DEFAULT_MAIL_PORT,
        "tls": DEFAULT_MAIL_TLS,
        "verify_tls": DEFAULT_MAIL_VERIFY_TLS,
        "username": "",
        "password": "",
    }
    folders: dict[str, Any] = {
        "enabled": False,
        "folders": [],
    }

    raw_host = (env.get("LAMQ_IMAP_HOST") or "").strip()
    if raw_host and len(raw_host) <= MAX_MAIL_HOST_CHARS and not _CTRL_RE.search(raw_host) and not any(c.isspace() for c in raw_host):
        mail["host"] = raw_host
        mail["verify_tls"] = not _is_loopback_host(raw_host)

    raw_port = (env.get("LAMQ_IMAP_PORT") or "").strip()
    if raw_port:
        try:
            p = int(raw_port)
            if 1 <= p <= 65535:
                mail["port"] = p
        except ValueError:
            pass

    raw_user = (env.get("LAMQ_IMAP_USER") or "").strip()
    if raw_user and len(raw_user) <= MAX_MAIL_USERNAME_CHARS and "\r" not in raw_user and "\n" not in raw_user and "\x00" not in raw_user:
        mail["username"] = raw_user

    raw_pass = env.get("LAMQ_IMAP_PASSWORD")
    if isinstance(raw_pass, str) and raw_pass and len(raw_pass) <= MAX_MAIL_PASSWORD_CHARS and "\r" not in raw_pass and "\n" not in raw_pass and "\x00" not in raw_pass:
        mail["password"] = raw_pass

    raw_tls = (env.get("LAMQ_IMAP_TLS") or "").strip().lower()
    if raw_tls in VALID_TLS_MODES:
        if raw_tls == "none" and not _is_loopback_host(mail["host"]):
            pass
        else:
            mail["tls"] = raw_tls

    raw_folders = env.get("LAMQ_LOCAL_FOLDERS") or ""
    if raw_folders.strip():
        folders["folders"] = _parse_env_folders(raw_folders)

    return mail, folders


def _read_raw_integrations_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _ensure_private_dir(parent: Path) -> None:
    """Create parent directory and enforce `0o700` when owned by us and not a system/home root."""
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        st = os.stat(parent)
        resolved = parent.resolve()
        home_resolved = Path.home().resolve()
        if (
            st.st_uid == os.geteuid()
            and not (st.st_mode & stat.S_ISVTX)
            and resolved != Path("/")
            and resolved != home_resolved
        ):
            os.chmod(parent, 0o700)
    except OSError:
        pass


def _write_private_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with `0o700` parent dir and `0o600` file permissions before bytes land."""
    _ensure_private_dir(path.parent)
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".integrations.", suffix=".tmp", dir=str(path.parent))
    closed = False
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(encoded)
        written = 0
        while written < len(encoded):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write while saving integrations config")
            written += n
        os.fsync(fd)
        os.close(fd)
        closed = True
        os.replace(tmp_name, path)
        os.chmod(path, 0o600)
    except BaseException:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _validate_mail_host(raw: Any) -> str:
    if not isinstance(raw, str):
        raise RequestError(400, "mail.host must be a non-empty string")
    host = raw.strip()
    if not host or len(host) > MAX_MAIL_HOST_CHARS:
        raise RequestError(400, "mail.host must be a non-empty string")
    if _CTRL_RE.search(host) or any(ch.isspace() for ch in host):
        raise RequestError(400, "mail.host must not contain whitespace or control characters")
    return host


def _validate_mail_port(raw: Any) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or not (1 <= raw <= 65535):
        raise RequestError(400, "mail.port must be an integer between 1 and 65535")
    return raw


def _validate_mail_tls(raw: Any) -> str:
    if not isinstance(raw, str):
        raise RequestError(400, "mail.tls must be 'starttls', 'ssl', or 'none'")
    mode = raw.strip().lower()
    if mode not in VALID_TLS_MODES:
        raise RequestError(400, "mail.tls must be 'starttls', 'ssl', or 'none'")
    return mode


def _validate_mail_username(raw: Any) -> str:
    if not isinstance(raw, str):
        raise RequestError(400, "mail.username must be a string")
    user = raw.strip()
    if len(user) > MAX_MAIL_USERNAME_CHARS or "\r" in user or "\n" in user or "\x00" in user:
        raise RequestError(400, "mail.username contains invalid characters")
    return user


def _validate_mail_password(raw: Any) -> str:
    if not isinstance(raw, str):
        raise RequestError(400, "mail.password must be a string or null")
    if len(raw) > MAX_MAIL_PASSWORD_CHARS or "\r" in raw or "\n" in raw or "\x00" in raw:
        raise RequestError(400, "mail.password contains invalid characters")
    return raw


def _validate_folders_list(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        raise RequestError(400, "folders.folders must be a list of folder paths")
    if len(raw) > MAX_LOCAL_FOLDERS:
        raise RequestError(400, f"folders.folders cannot exceed {MAX_LOCAL_FOLDERS} entries")
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise RequestError(400, "each folder path must be a non-empty string")
        cleaned = item.strip()
        if not cleaned or "\x00" in cleaned or "\r" in cleaned or "\n" in cleaned:
            raise RequestError(400, "each folder path must be a valid non-empty string")
        if not Path(cleaned).expanduser().is_absolute():
            raise RequestError(400, f"folder path must be absolute: {cleaned!r}")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _enforce_mail_tls_policy(host: str, tls: str, verify_tls: bool) -> None:
    if not _is_loopback_host(host):
        if tls == "none":
            raise RequestError(
                400,
                "mail.tls='none' is only allowed for loopback hosts (127.0.0.1, localhost, ::1)",
            )
        if not verify_tls:
            raise RequestError(
                400,
                "mail.verify_tls=false is only allowed for loopback hosts (127.0.0.1, localhost, ::1)",
            )


def _merge_saved_with_env(raw_saved: dict[str, Any], env: Mapping[str, str]) -> IntegrationsConfig:
    mail_d, folders_d = _env_defaults(env)

    saved_mail = raw_saved.get("mail")
    if isinstance(saved_mail, dict):
        if isinstance(saved_mail.get("enabled"), bool):
            mail_d["enabled"] = saved_mail["enabled"]
        if isinstance(saved_mail.get("host"), str) and saved_mail["host"].strip():
            h = saved_mail["host"].strip()
            if len(h) <= MAX_MAIL_HOST_CHARS and not _CTRL_RE.search(h) and not any(c.isspace() for c in h):
                mail_d["host"] = h
        raw_port = saved_mail.get("port")
        if not isinstance(raw_port, bool) and isinstance(raw_port, int) and 1 <= raw_port <= 65535:
            mail_d["port"] = raw_port
        raw_tls = saved_mail.get("tls")
        if isinstance(raw_tls, str) and raw_tls.strip().lower() in VALID_TLS_MODES:
            mail_d["tls"] = raw_tls.strip().lower()
        if isinstance(saved_mail.get("verify_tls"), bool):
            mail_d["verify_tls"] = saved_mail["verify_tls"]
        if isinstance(saved_mail.get("username"), str):
            u = saved_mail["username"].strip()
            if len(u) <= MAX_MAIL_USERNAME_CHARS and "\r" not in u and "\n" not in u and "\x00" not in u:
                mail_d["username"] = u
        if "password" in saved_mail and isinstance(saved_mail["password"], str):
            pw = saved_mail["password"]
            if len(pw) <= MAX_MAIL_PASSWORD_CHARS and "\r" not in pw and "\n" not in pw and "\x00" not in pw:
                mail_d["password"] = pw

    # Defense in depth: remote hosts never inherit verify_tls=False
    if not _is_loopback_host(mail_d["host"]) and "verify_tls" not in (saved_mail if isinstance(saved_mail, dict) else {}):
        mail_d["verify_tls"] = True

    saved_folders = raw_saved.get("folders")
    if isinstance(saved_folders, dict):
        if isinstance(saved_folders.get("enabled"), bool):
            folders_d["enabled"] = saved_folders["enabled"]
        if isinstance(saved_folders.get("folders"), list):
            clean_folders: list[str] = []
            seen: set[str] = set()
            for item in saved_folders["folders"]:
                if isinstance(item, str):
                    s = item.strip()
                    if s and "\x00" not in s and Path(s).expanduser().is_absolute() and s not in seen:
                        seen.add(s)
                        clean_folders.append(s)
                        if len(clean_folders) >= MAX_LOCAL_FOLDERS:
                            break
            folders_d["folders"] = clean_folders

    return IntegrationsConfig(
        mail=MailConfig(
            enabled=bool(mail_d["enabled"]),
            host=str(mail_d["host"]),
            port=int(mail_d["port"]),
            tls=str(mail_d["tls"]),
            verify_tls=bool(mail_d["verify_tls"]),
            username=str(mail_d["username"]),
            password=str(mail_d["password"]),
        ),
        folders=FoldersConfig(
            enabled=bool(folders_d["enabled"]),
            folders=tuple(folders_d["folders"]),
        ),
    )


def _apply_mail_patch(
    base: MailConfig,
    patch: dict[str, Any],
    *,
    has_saved_password: bool,
) -> tuple[MailConfig, bool | None]:
    """Validate and apply a partial mail patch.

    Returns `(updated_mail_config, password_action)` where `password_action` is:
    - `True` if password was explicitly set
    - `False` if password was explicitly cleared (`clear_password: true`)
    - `None` if password was left unchanged
    """
    if not isinstance(patch, dict):
        raise RequestError(400, "mail configuration must be a JSON object")
    unknown = sorted(set(patch) - _MAIL_PATCH_KEYS)
    if unknown:
        raise RequestError(400, f"unknown mail fields: {', '.join(unknown)}")

    enabled = base.enabled
    if "enabled" in patch:
        if not isinstance(patch["enabled"], bool):
            raise RequestError(400, "mail.enabled must be a boolean")
        enabled = patch["enabled"]

    host = _validate_mail_host(patch["host"]) if "host" in patch else base.host
    port = _validate_mail_port(patch["port"]) if "port" in patch else base.port
    tls = _validate_mail_tls(patch["tls"]) if "tls" in patch else base.tls

    if "verify_tls" in patch:
        if not isinstance(patch["verify_tls"], bool):
            raise RequestError(400, "mail.verify_tls must be a boolean")
        verify_tls = patch["verify_tls"]
    else:
        verify_tls = base.verify_tls
        if not _is_loopback_host(host):
            verify_tls = True

    username = _validate_mail_username(patch["username"]) if "username" in patch else base.username

    clear_pw = False
    if "clear_password" in patch:
        if not isinstance(patch["clear_password"], bool):
            raise RequestError(400, "mail.clear_password must be a boolean")
        clear_pw = patch["clear_password"]

    password = base.password
    password_action: bool | None = None
    if "password" in patch and patch["password"] is not None:
        pw_val = _validate_mail_password(patch["password"])
        if pw_val:
            if clear_pw:
                raise RequestError(400, "cannot set mail.password and mail.clear_password together")
            password = pw_val
            password_action = True
        elif clear_pw:
            password = ""
            password_action = False
        # Empty string without clear_password preserves existing password safely
    elif clear_pw:
        password = ""
        password_action = False

    _ = has_saved_password
    _enforce_mail_tls_policy(host, tls, verify_tls)

    return (
        MailConfig(
            enabled=enabled,
            host=host,
            port=port,
            tls=tls,
            verify_tls=verify_tls,
            username=username,
            password=password,
        ),
        password_action,
    )


def _apply_folders_patch(base: FoldersConfig, patch: dict[str, Any]) -> FoldersConfig:
    if not isinstance(patch, dict):
        raise RequestError(400, "folders configuration must be a JSON object")
    unknown = sorted(set(patch) - _FOLDERS_PATCH_KEYS)
    if unknown:
        raise RequestError(400, f"unknown folders fields: {', '.join(unknown)}")

    enabled = base.enabled
    if "enabled" in patch:
        if not isinstance(patch["enabled"], bool):
            raise RequestError(400, "folders.enabled must be a boolean")
        enabled = patch["enabled"]

    folders = tuple(_validate_folders_list(patch["folders"])) if "folders" in patch else base.folders
    return FoldersConfig(enabled=enabled, folders=folders)


# --------------------------------------------------------------------------- IMAP Mail connector (READ-ONLY)


def _build_imap_ssl_context(host: str, *, verify_tls: bool) -> ssl.SSLContext:
    """Create an `SSLContext`; remote hosts ALWAYS enforce `CERT_REQUIRED` + hostname checks."""
    is_loop = _is_loopback_host(host)
    if not verify_tls and not is_loop:
        raise _ConnectorRuntimeError(
            "verify_tls=false is only allowed for loopback hosts (127.0.0.1, localhost, ::1)"
        )
    ctx = ssl.create_default_context()
    if not verify_tls:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    else:
        ctx.check_hostname = True
        ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def _quote_imap_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _validate_imap_folder(folder: Any) -> str:
    if folder is None:
        return "INBOX"
    if not isinstance(folder, str):
        raise _ConnectorRuntimeError("folder must be a string")
    cleaned = folder.strip()
    if not cleaned:
        raise _ConnectorRuntimeError("folder must be a non-empty string")
    if len(cleaned) > MAX_MAIL_FOLDER_CHARS or "\r" in cleaned or "\n" in cleaned or "\x00" in cleaned:
        raise _ConnectorRuntimeError("folder contains invalid characters")
    return cleaned


def _decode_rfc2047(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw)
    if not text:
        return ""
    try:
        decoded_parts: list[str] = []
        for chunk, charset in email.header.decode_header(text):
            if isinstance(chunk, bytes):
                enc = charset or "utf-8"
                try:
                    decoded_parts.append(chunk.decode(enc, errors="replace"))
                except LookupError:
                    decoded_parts.append(chunk.decode("utf-8", errors="replace"))
            else:
                decoded_parts.append(str(chunk))
        return _clean_line_text("".join(decoded_parts))
    except Exception:
        return _clean_line_text(text)


def _format_email_date(raw_date: Any) -> str:
    text = _decode_rfc2047(raw_date)
    if not text:
        return ""
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.isoformat(timespec="seconds")
    except Exception:
        pass
    return text


def _unescape_imap_quoted(raw: bytes) -> str:
    if len(raw) >= 2 and raw.startswith(b'"') and raw.endswith(b'"'):
        inner = raw[1:-1]
        inner = inner.replace(b'\\"', b'"').replace(b"\\\\", b"\\")
        return inner.decode("utf-8", errors="replace")
    return raw.decode("utf-8", errors="replace")


def _parse_list_response(data: Sequence[Any] | None) -> list[str]:
    """Parse IMAP `LIST "" "*"` response rows into selectable mailbox names."""
    if not data:
        return []
    folders: list[str] = []
    seen: set[str] = set()
    for entry in data:
        flags_bytes = b""
        name: str | None = None
        if isinstance(entry, tuple) and len(entry) >= 2 and isinstance(entry[0], bytes) and isinstance(entry[1], bytes):
            m = _LIST_LINE_RE.match(entry[0].strip())
            if m:
                flags_bytes = m.group(1)
            name = entry[1].decode("utf-8", errors="replace")
        elif isinstance(entry, bytes):
            stripped = entry.strip()
            if not stripped:
                continue
            m = _LIST_LINE_RE.match(stripped)
            if not m:
                continue
            flags_bytes = m.group(1)
            name = _unescape_imap_quoted(m.group(3).strip())
        if not name:
            continue
        flags_lower = flags_bytes.lower()
        if b"\\noselect" in flags_lower or b"\\nonexistent" in flags_lower:
            continue
        if name not in seen:
            seen.add(name)
            folders.append(name)
    return folders


def _parse_imap_fetch_items(data: Sequence[Any] | None) -> list[tuple[str | None, tuple[bytes, ...], bytes]]:
    """Extract `(uid_str, flags, payload_bytes)` tuples from `imaplib` `UID FETCH` output."""
    if not data:
        return []
    out: list[tuple[str | None, tuple[bytes, ...], bytes]] = []
    n = len(data)
    i = 0
    while i < n:
        item = data[i]
        if isinstance(item, tuple) and len(item) >= 2 and isinstance(item[0], bytes) and isinstance(item[1], bytes):
            meta = item[0]
            payload = item[1]
            # Some servers (Dovecot, Gmail, Bridge) put FLAGS / UID after the literal before ')'.
            if i + 1 < n and isinstance(data[i + 1], bytes):
                meta = meta + b" " + data[i + 1]
                i += 1
            uid_m = _UID_META_RE.search(meta)
            uid_str = uid_m.group(1).decode("ascii") if uid_m else None
            flags = imaplib.ParseFlags(meta)
            out.append((uid_str, flags, payload))
        i += 1
    return out


def _decode_part_bytes(payload: bytes, charset: str | None) -> str:
    if not payload:
        return ""
    for enc in (charset, "utf-8", "latin-1"):
        if not enc:
            continue
        try:
            return payload.decode(enc, errors="replace")
        except LookupError:
            continue
    return payload.decode("utf-8", errors="replace")


def _extract_email_body_and_attachments(
    msg: email.message.Message,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract clean plain/markdown text body and metadata-only attachment list (no binary dumps)."""
    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[dict[str, Any]] = []

    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.is_multipart():
            continue
        ctype = (part.get_content_type() or "application/octet-stream").lower()
        disposition = (part.get_content_disposition() or "").lower()
        raw_filename = part.get_filename()
        filename = _decode_rfc2047(raw_filename) if raw_filename else ""

        payload_bytes = part.get_payload(decode=True)
        if not isinstance(payload_bytes, (bytes, bytearray)):
            raw_payload = part.get_payload()
            payload_bytes = raw_payload.encode("utf-8", errors="replace") if isinstance(raw_payload, str) else b""
        else:
            payload_bytes = bytes(payload_bytes)

        is_attachment = (
            disposition == "attachment"
            or bool(filename)
            or ctype not in ("text/plain", "text/html")
        )
        if is_attachment:
            attachments.append({
                "filename": filename or "unnamed",
                "content_type": ctype,
                "size_bytes": len(payload_bytes),
            })
            continue

        charset = part.get_content_charset()
        decoded = _decode_part_bytes(payload_bytes, charset)
        decoded = _CTRL_KEEP_NL_RE.sub("", decoded.replace("\r\n", "\n").replace("\r", "\n"))
        if ctype == "text/plain":
            if decoded.strip():
                plain_parts.append(decoded.strip())
        elif ctype == "text/html":
            md = html_to_markdown(decoded)
            if md:
                html_parts.append(md)

    if plain_parts:
        body = "\n\n".join(plain_parts)
    elif html_parts:
        body = "\n\n".join(html_parts)
    else:
        body = ""
    return body, attachments


class _SafeIMAP4SSL(imaplib.IMAP4_SSL):
    """`IMAP4_SSL` variant that closes the raw TCP socket immediately if TLS wrapping fails."""

    def _create_socket(self, timeout: float | None) -> socket.socket:
        sock = imaplib.IMAP4._create_socket(self, timeout)
        try:
            return self.ssl_context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            try:
                sock.close()
            except OSError:
                pass
            raise


class _IMAPSession:
    """Context manager guaranteeing strict timeout, loopback-checked TLS, and leak-free teardown."""

    def __init__(
        self,
        cfg: MailConfig,
        *,
        timeout: float = IMAP_TIMEOUT_SECONDS,
        cancel_event: threading.Event | None = None,
        imap_cls: type[imaplib.IMAP4] = imaplib.IMAP4,
        imap_ssl_cls: type[imaplib.IMAP4_SSL] = _SafeIMAP4SSL,
    ) -> None:
        self._cfg = cfg
        self._timeout = max(0.5, float(timeout))
        self._cancel_event = cancel_event
        self._imap_cls = imap_cls
        self._imap_ssl_cls = imap_ssl_cls
        self._conn: imaplib.IMAP4 | None = None
        self._deadline = time.monotonic() + self._timeout

    def _remaining_timeout(self) -> float:
        _check_cancelled(self._cancel_event)
        rem = self._deadline - time.monotonic()
        if rem <= 0:
            raise _ConnectorRuntimeError("IMAP operation timed out")
        return max(0.05, rem)

    def _refresh_socket_timeout(self) -> None:
        rem = self._remaining_timeout()
        sock = getattr(self._conn, "sock", None)
        if sock is not None:
            try:
                sock.settimeout(rem)
            except OSError:
                pass

    def __enter__(self) -> _IMAPSession:
        _check_cancelled(self._cancel_event)
        if not self._cfg.host:
            raise _ConnectorRuntimeError("IMAP host is not configured")
        if not self._cfg.username:
            raise _ConnectorRuntimeError("IMAP username is not configured")
        if not self._cfg.password:
            raise _ConnectorRuntimeError("IMAP password is not configured")

        # Defense-in-depth TLS enforcement at connect time.
        if not _is_loopback_host(self._cfg.host):
            if self._cfg.tls == "none":
                raise _ConnectorRuntimeError("tls='none' is only allowed for loopback hosts")
            if not self._cfg.verify_tls:
                raise _ConnectorRuntimeError("verify_tls=false is only allowed for loopback hosts")

        connect_host = _strip_host_brackets(self._cfg.host)
        rem = self._remaining_timeout()
        conn: imaplib.IMAP4 | None = None
        try:
            if self._cfg.tls == "ssl":
                ctx = _build_imap_ssl_context(self._cfg.host, verify_tls=self._cfg.verify_tls)
                conn = self._imap_ssl_cls(connect_host, self._cfg.port, ssl_context=ctx, timeout=rem)
            elif self._cfg.tls == "starttls":
                ctx = _build_imap_ssl_context(self._cfg.host, verify_tls=self._cfg.verify_tls)
                conn = self._imap_cls(connect_host, self._cfg.port, timeout=rem)
                self._conn = conn
                self._refresh_socket_timeout()
                typ, data = conn.starttls(ssl_context=ctx)
                if typ != "OK":
                    raise _ConnectorRuntimeError(f"IMAP STARTTLS failed: {data}")
            elif self._cfg.tls == "none":
                conn = self._imap_cls(connect_host, self._cfg.port, timeout=rem)
            else:
                raise _ConnectorRuntimeError(f"unsupported IMAP TLS mode: {self._cfg.tls!r}")

            self._conn = conn
            self._refresh_socket_timeout()
            typ, data = conn.login(self._cfg.username, self._cfg.password)
            if typ != "OK":
                raise _ConnectorRuntimeError("IMAP authentication failed")
            return self
        except (_ConnectorRuntimeError, _ConnectorCancelledError):
            self._close_conn()
            raise
        except TimeoutError:
            self._close_conn()
            raise _ConnectorRuntimeError("IMAP connection timed out") from None
        except ssl.SSLError as exc:
            self._close_conn()
            raise _ConnectorRuntimeError(
                f"IMAP TLS error: {_sanitize_error(str(exc), (self._cfg.password,))}"
            ) from None
        except (imaplib.IMAP4.error, OSError) as exc:
            self._close_conn()
            raise _ConnectorRuntimeError(
                _sanitize_error(str(exc), (self._cfg.password,))
            ) from None

    def _close_conn(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is None:
            return
        try:
            sock = getattr(conn, "sock", None)
            if sock is not None:
                try:
                    sock.settimeout(min(2.0, self._timeout))
                except OSError:
                    pass
            conn.logout()
        except Exception:
            pass
        finally:
            try:
                conn.shutdown()
            except Exception:
                pass
            for attr in ("file", "sock"):
                obj = getattr(conn, attr, None)
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self._close_conn()

    @property
    def conn(self) -> imaplib.IMAP4:
        assert self._conn is not None
        self._refresh_socket_timeout()
        return self._conn

    def examine(self, folder: str) -> int:
        """Open `folder` strictly read-only via IMAP `EXAMINE` and return message count."""
        c = self.conn
        typ, data = c.select(_quote_imap_string(folder), readonly=True)
        if typ != "OK":
            raise _ConnectorRuntimeError(f"cannot open folder {folder!r}")
        if data and isinstance(data[0], (bytes, bytearray)):
            try:
                return int(data[0].decode("ascii", errors="ignore").strip())
            except ValueError:
                return 0
        return 0

    def list_folders(self) -> list[str]:
        c = self.conn
        typ, data = c.list('""', '"*"')
        if typ != "OK":
            raise _ConnectorRuntimeError("IMAP LIST failed")
        return _parse_list_response(data)

    def uid_search(self, criteria: Sequence[str | bytes]) -> list[str]:
        c = self.conn
        args = tuple(criteria) if criteria else ("ALL",)
        typ, data = c.uid("SEARCH", *args)
        if typ != "OK":
            raise _ConnectorRuntimeError("IMAP SEARCH failed")
        if not data or not isinstance(data[0], (bytes, bytearray)):
            return []
        raw_tokens = data[0].decode("ascii", errors="ignore").split()
        uids = [tok for tok in raw_tokens if tok.isdigit()]
        uids.sort(key=int)
        return uids

    def uid_fetch_headers(self, uids: Sequence[str]) -> list[tuple[str | None, tuple[bytes, ...], bytes]]:
        if not uids:
            return []
        c = self.conn
        uid_set = ",".join(uids)
        typ, data = c.uid("FETCH", uid_set, "(FLAGS BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
        if typ != "OK":
            raise _ConnectorRuntimeError("IMAP header FETCH failed")
        return _parse_imap_fetch_items(data)

    def uid_fetch_message(self, uid: str) -> tuple[tuple[bytes, ...], bytes]:
        c = self.conn
        typ, data = c.uid("FETCH", uid, "(FLAGS BODY.PEEK[])")
        if typ != "OK":
            raise _ConnectorRuntimeError(f"IMAP FETCH failed for UID {uid}")
        items = _parse_imap_fetch_items(data)
        for item_uid, flags, raw_bytes in items:
            if item_uid is None or item_uid == uid:
                return flags, raw_bytes
        if items:
            return items[0][1], items[0][2]
        raise _ConnectorRuntimeError(f"message UID {uid} not found")


def _build_imap_search_criteria(
    *,
    query: str | None,
    sender: str | None,
    subject: str | None,
    unread_only: bool,
    days: int | None,
) -> tuple[list[str | bytes], bool]:
    """Build IMAP `UID SEARCH` arguments. Returns `(criteria, uses_non_ascii)`."""
    base_parts: list[str] = []
    if unread_only:
        base_parts.append("UNSEEN")
    if days is not None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        date_tok = f"{cutoff.day:02d}-{_IMAP_MONTHS[cutoff.month - 1]}-{cutoff.year}"
        base_parts.extend(["SINCE", date_tok])

    text_terms: list[tuple[str, str]] = []
    if sender:
        text_terms.append(("FROM", sender))
    if subject:
        text_terms.append(("SUBJECT", subject))
    if query:
        text_terms.append(("TEXT", query))

    non_ascii = any(not val.isascii() for _, val in text_terms)
    if not non_ascii:
        out: list[str | bytes] = list(base_parts)
        for key, val in text_terms:
            out.extend([key, _quote_imap_string(val)])
        return (out or ["ALL"]), False

    utf8_out: list[str | bytes] = [b"CHARSET", b"UTF-8", *(p.encode("ascii") for p in base_parts)]
    for key, val in text_terms:
        utf8_out.append(key.encode("ascii"))
        utf8_out.append(_quote_imap_string(val).encode("utf-8"))
    return utf8_out, True


# --------------------------------------------------------------------------- Local Folders connector (READ-ONLY)


def _is_hidden_or_skipped_relpath(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        if not part or part.startswith(".") or part in SKIP_DIR_NAMES:
            return True
    return False


def _is_likely_binary_extension(path: Path) -> bool:
    return path.suffix.lower() in _BINARY_EXTENSIONS


def _open_regular_file_nofollow(resolved_path: Path) -> int:
    """Open an already-resolved regular file with `O_NOFOLLOW` and verify `S_ISREG`."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(resolved_path), flags)
    except OSError as exc:
        raise _ConnectorRuntimeError(f"cannot open file: {exc.strerror or exc}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _ConnectorRuntimeError("target is not a regular file")
        return fd
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _check_utf8_text_prefix(sample: bytes) -> bool:
    """Return True if `sample` contains no NUL bytes and decodes as valid UTF-8."""
    if b"\x00" in sample:
        return False
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    try:
        decoder.decode(sample, final=False)
        return True
    except UnicodeDecodeError:
        return False


def _check_dir_readable(path: Path) -> tuple[bool, bool]:
    """Return `(exists_dir, readable)` using `os.scandir` so macOS TCC denials are caught."""
    if not path.is_dir():
        return False, False
    try:
        with os.scandir(path) as it:
            next(it, None)
        return True, True
    except OSError:
        return True, False


def _resolve_allowed_roots(configured: Sequence[str]) -> list[tuple[str, Path]]:
    """Resolve existing, readable configured folders to `(display_root, canonical_path)` pairs."""
    roots: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for raw in configured:
        expanded = Path(raw).expanduser()
        try:
            resolved = expanded.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        exists, readable = _check_dir_readable(resolved)
        if not (exists and readable):
            continue
        if resolved not in seen:
            seen.add(resolved)
            roots.append((str(resolved), resolved))
    return roots


def _resolve_sandboxed_file(
    raw_path: str,
    allowed_roots: Sequence[tuple[str, Path]],
) -> tuple[Path, Path, str]:
    """Resolve `raw_path` strictly inside `allowed_roots`. Returns `(resolved_file, root, rel_posix)`."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise _ConnectorRuntimeError("path must be a non-empty string")
    cleaned = raw_path.strip()
    if "\x00" in cleaned or "\r" in cleaned or "\n" in cleaned:
        raise _ConnectorRuntimeError("path contains invalid characters")
    if not allowed_roots:
        raise _ConnectorRuntimeError("no readable allowlisted local folders are configured")

    def _verify_inside(candidate: Path, root: Path) -> tuple[Path, Path, str] | None:
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            return None
        except (OSError, RuntimeError) as exc:
            raise _ConnectorRuntimeError(f"cannot resolve path: {exc}") from None
        if not resolved.is_relative_to(root):
            return None
        rel = resolved.relative_to(root)
        if not rel.parts:
            raise _ConnectorRuntimeError("path points to a directory, not a file")
        if _is_hidden_or_skipped_relpath(rel.parts):
            raise _ConnectorRuntimeError("access to hidden or excluded path is not allowed")
        try:
            st = os.stat(resolved)
        except OSError as exc:
            raise _ConnectorRuntimeError(f"cannot stat file: {exc.strerror or exc}") from None
        if not stat.S_ISREG(st.st_mode):
            raise _ConnectorRuntimeError("path is not a regular file")
        return resolved, root, rel.as_posix()

    expanded = Path(cleaned).expanduser()
    if expanded.is_absolute():
        try:
            resolved_abs = expanded.resolve(strict=True)
        except FileNotFoundError:
            raise _ConnectorRuntimeError(f"file not found: {cleaned}") from None
        except (OSError, RuntimeError) as exc:
            raise _ConnectorRuntimeError(f"cannot resolve path: {exc}") from None
        for _, root in allowed_roots:
            if resolved_abs.is_relative_to(root):
                verified = _verify_inside(resolved_abs, root)
                if verified is not None:
                    return verified
        raise _ConnectorRuntimeError("path is outside allowlisted local folders")

    # Relative path: check each allowed root cleanly (still resolving symlinks and enforcing containment).
    matches: list[tuple[Path, Path, str]] = []
    seen_files: set[Path] = set()
    outside_detected = False
    for _, root in allowed_roots:
        candidates = [root / cleaned]
        prefix = f"{root.name}/"
        if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
            candidates.append(root / cleaned[len(prefix) :])
        for cand in candidates:
            try:
                resolved_cand = cand.resolve(strict=True)
            except FileNotFoundError:
                continue
            except (OSError, RuntimeError):
                continue
            if not resolved_cand.is_relative_to(root):
                outside_detected = True
                continue
            verified = _verify_inside(resolved_cand, root)
            if verified is not None and verified[0] not in seen_files:
                seen_files.add(verified[0])
                matches.append(verified)

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        roots_list = ", ".join(str(m[1]) for m in matches)
        raise _ConnectorRuntimeError(
            f"ambiguous relative path {cleaned!r} matched multiple folders ({roots_list}); pass the full path"
        )
    if outside_detected:
        raise _ConnectorRuntimeError("path is outside allowlisted local folders")
    raise _ConnectorRuntimeError(f"file not found in allowlisted local folders: {cleaned}")


def _select_search_roots(
    folder_filter: str | None,
    allowed_roots: Sequence[tuple[str, Path]],
) -> list[tuple[Path, Path]]:
    """Return `[(scan_dir, allowlist_root), ...]` matching optional `folder_filter`."""
    if folder_filter is None:
        return [(root, root) for _, root in allowed_roots]

    cleaned = folder_filter.strip()
    if not cleaned:
        return [(root, root) for _, root in allowed_roots]
    if "\x00" in cleaned or "\r" in cleaned or "\n" in cleaned:
        raise _ConnectorRuntimeError("folder contains invalid characters")

    expanded = Path(cleaned).expanduser()
    if expanded.is_absolute():
        try:
            target = expanded.resolve(strict=True)
        except (OSError, RuntimeError):
            raise _ConnectorRuntimeError(f"folder not found: {cleaned}") from None
        if not target.is_dir():
            raise _ConnectorRuntimeError(f"folder is not a directory: {cleaned}")
        for _, root in allowed_roots:
            if target.is_relative_to(root):
                rel = target.relative_to(root)
                if rel.parts and _is_hidden_or_skipped_relpath(rel.parts):
                    raise _ConnectorRuntimeError("access to hidden or excluded folder is not allowed")
                return [(target, root)]
        raise _ConnectorRuntimeError("folder is outside allowlisted local folders")

    # Match by root basename or relative subfolder inside an allowlisted root.
    selected: list[tuple[Path, Path]] = []
    for _, root in allowed_roots:
        if root.name == cleaned:
            selected.append((root, root))
            continue
        sub = root / cleaned
        try:
            resolved_sub = sub.resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if resolved_sub.is_dir() and resolved_sub.is_relative_to(root):
            rel = resolved_sub.relative_to(root)
            if not (rel.parts and _is_hidden_or_skipped_relpath(rel.parts)):
                selected.append((resolved_sub, root))

    if not selected:
        raise _ConnectorRuntimeError(f"folder is not in allowlisted local folders: {cleaned}")
    return selected


# --------------------------------------------------------------------------- OpenAI tool schemas


def mail_list_folders_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "mail_list_folders",
            "description": (
                "List selectable read-only IMAP mail folders. "
                "Returns a compact JSON array of mailbox names."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    }


def mail_search_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "mail_search",
            "description": (
                "Search read-only IMAP mail headers without marking messages as read. "
                "Returns compact JSON [{uid, folder, date, from, subject, unread}] newest first; "
                "use mail_read with a uid to read the message body."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search text matching message headers or body",
                    },
                    "sender": {
                        "type": "string",
                        "description": "Filter by sender name or email address",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Filter by subject substring",
                    },
                    "folder": {
                        "type": "string",
                        "description": "Mailbox folder name (default 'INBOX')",
                    },
                    "unread_only": {
                        "type": "boolean",
                        "description": "Only return unread messages (default false)",
                    },
                    "days": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_MAIL_DAYS,
                        "description": "Only return messages from the last N days",
                    },
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_MAIL_SEARCH_COUNT,
                        "description": f"Maximum messages to return (default {DEFAULT_MAIL_SEARCH_COUNT}, max {MAX_MAIL_SEARCH_COUNT})",
                    },
                },
                "additionalProperties": False,
            },
        },
    }


def mail_read_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "mail_read",
            "description": (
                "Read a single email by UID in read-only mode (never marks unread emails as read). "
                "Returns headers, attachment metadata only, and plain-text or markdown body "
                f"truncated to {DEFAULT_MAX_LINES} lines or {format_size(DEFAULT_MAX_BYTES)}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "uid": {
                        "type": "string",
                        "description": "Message UID returned by mail_search",
                    },
                    "folder": {
                        "type": "string",
                        "description": "Mailbox folder name (default 'INBOX')",
                    },
                },
                "required": ["uid"],
                "additionalProperties": False,
            },
        },
    }


def files_search_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "files_search",
            "description": (
                "Search allowlisted local folders (read-only) for matching relative paths and UTF-8 text lines. "
                "Returns compact JSON [{path, root, line, snippet}]; use files_read to read a file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Case-insensitive text or filename substring to search for",
                    },
                    "folder": {
                        "type": "string",
                        "description": "Optional allowlisted folder path, folder name, or subfolder to narrow the search",
                    },
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_FILES_SEARCH_COUNT,
                        "description": f"Maximum matches to return (default {DEFAULT_FILES_SEARCH_COUNT}, max {MAX_FILES_SEARCH_COUNT})",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def files_read_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "files_read",
            "description": (
                "Read a line-numbered UTF-8 slice of a file inside an allowlisted local folder (read-only). "
                f"Output is truncated to {DEFAULT_MAX_LINES} lines or {format_size(DEFAULT_MAX_BYTES)}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path (relative to an allowlisted folder or full path inside one)",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based starting line number (default 1)",
                    },
                    "max_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_FILES_READ_LINES,
                        "description": f"Maximum lines to read (default {DEFAULT_FILES_READ_MAX_LINES}, max {MAX_FILES_READ_LINES})",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }


# --------------------------------------------------------------------------- ConnectorManager


class ConnectorManager:
    """Thread-safe manager for private, read-only local connectors and their `0o600` config store."""

    def __init__(
        self,
        *,
        config_path: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        imap_timeout: float = IMAP_TIMEOUT_SECONDS,
        files_walk_deadline: float = FILES_WALK_DEADLINE_SECONDS,
        max_walk_files: int = MAX_WALK_FILES,
        max_lines: int = DEFAULT_MAX_LINES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT_CONNECTORS,
        imap_cls: type[imaplib.IMAP4] = imaplib.IMAP4,
        imap_ssl_cls: type[imaplib.IMAP4_SSL] = _SafeIMAP4SSL,
    ) -> None:
        self._explicit_path = Path(config_path).expanduser() if config_path is not None else None
        self._env = env
        self._imap_timeout = max(0.5, float(imap_timeout))
        self._files_walk_deadline = max(0.1, float(files_walk_deadline))
        self._max_walk_files = max(1, int(max_walk_files))
        self._max_lines = max(1, int(max_lines))
        self._max_bytes = max(256, int(max_bytes))
        self._max_concurrent = max(1, int(max_concurrent))
        self._imap_cls = imap_cls
        self._imap_ssl_cls = imap_ssl_cls
        self._lock = threading.RLock()
        self._sem = threading.BoundedSemaphore(self._max_concurrent)

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def config_path(self) -> Path:
        if self._explicit_path is not None:
            return self._explicit_path
        return default_integrations_path(self._active_env())

    def _active_env(self) -> Mapping[str, str]:
        return os.environ if self._env is None else self._env

    def _load_locked(self) -> tuple[dict[str, Any], IntegrationsConfig]:
        raw = _read_raw_integrations_json(self.config_path)
        cfg = _merge_saved_with_env(raw, self._active_env())
        return raw, cfg

    def _mail_availability(self, cfg: MailConfig) -> tuple[bool, str | None]:
        if not cfg.enabled:
            return False, "Mail connector is disabled"
        if not cfg.host:
            return False, "IMAP host is not configured"
        if not cfg.username:
            return False, "IMAP username is not configured"
        if not cfg.password:
            return False, "IMAP password is not configured"
        if not _is_loopback_host(cfg.host) and (cfg.tls == "none" or not cfg.verify_tls):
            return False, "Remote IMAP hosts require TLS with certificate verification"
        return True, None

    def _folders_availability(self, cfg: FoldersConfig) -> tuple[bool, str | None]:
        if not cfg.enabled:
            return False, "Local Folders connector is disabled"
        if not cfg.folders:
            return False, "No local folders configured"
        if not _resolve_allowed_roots(cfg.folders):
            return False, "No configured local folders are currently accessible"
        return True, None

    def _format_integrations(self, cfg: IntegrationsConfig) -> dict[str, Any]:
        mail_avail, mail_reason = self._mail_availability(cfg.mail)
        folders_avail, folders_reason = self._folders_availability(cfg.folders)
        return {
            "mail": {
                "enabled": cfg.mail.enabled,
                "available": mail_avail,
                "reason": mail_reason,
                "host": cfg.mail.host,
                "port": cfg.mail.port,
                "tls": cfg.mail.tls,
                "verify_tls": cfg.mail.verify_tls,
                "username": cfg.mail.username,
                "has_password": bool(cfg.mail.password),
                "read_only": True,
            },
            "folders": {
                "enabled": cfg.folders.enabled,
                "available": folders_avail,
                "reason": folders_reason,
                "folders": list(cfg.folders.folders),
                "read_only": True,
            },
        }

    def describe_integrations(self) -> dict[str, Any]:
        """Return masked integration settings (`password` is NEVER returned)."""
        with self._lock:
            _, cfg = self._load_locked()
            return self._format_integrations(cfg)

    def connector_status(self) -> dict[str, dict[str, Any]]:
        """Return compact availability summary for `GET /v1/tools`."""
        desc = self.describe_integrations()
        return {
            "mail": {
                "enabled": desc["mail"]["enabled"],
                "available": desc["mail"]["available"],
                "reason": desc["mail"]["reason"],
            },
            "folders": {
                "enabled": desc["folders"]["enabled"],
                "available": desc["folders"]["available"],
                "reason": desc["folders"]["reason"],
            },
        }

    def update_integrations(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate and atomically persist a partial integrations update (`0o600`)."""
        if not isinstance(patch, dict):
            raise RequestError(400, "request body must be a JSON object")
        unknown = sorted(set(patch) - _TOP_PATCH_KEYS)
        if unknown:
            raise RequestError(400, f"unknown integration keys: {', '.join(unknown)}")

        with self._lock:
            raw_saved, current = self._load_locked()
            saved_mail_obj = raw_saved.get("mail") if isinstance(raw_saved.get("mail"), dict) else {}
            had_saved_pw = isinstance(saved_mail_obj.get("password"), str) and bool(saved_mail_obj.get("password"))

            new_mail = current.mail
            pw_action: bool | None = None
            if "mail" in patch:
                new_mail, pw_action = _apply_mail_patch(
                    current.mail,
                    patch["mail"],
                    has_saved_password=had_saved_pw,
                )

            new_folders = current.folders
            if "folders" in patch:
                new_folders = _apply_folders_patch(current.folders, patch["folders"])

            to_save: dict[str, Any] = {
                "schema_version": 1,
                "mail": {
                    "enabled": new_mail.enabled,
                    "host": new_mail.host,
                    "port": new_mail.port,
                    "tls": new_mail.tls,
                    "verify_tls": new_mail.verify_tls,
                    "username": new_mail.username,
                },
                "folders": {
                    "enabled": new_folders.enabled,
                    "folders": list(new_folders.folders),
                },
            }

            if pw_action is True:
                to_save["mail"]["password"] = new_mail.password
            elif pw_action is False:
                to_save["mail"]["password"] = ""
            elif "password" in saved_mail_obj and isinstance(saved_mail_obj["password"], str):
                to_save["mail"]["password"] = saved_mail_obj["password"]

            _write_private_json_atomic(self.config_path, to_save)
            updated_cfg = _merge_saved_with_env(to_save, self._active_env())
            return self._format_integrations(updated_cfg)

    def test_mail(self, override: dict[str, Any] | None = None) -> dict[str, Any]:
        """Connect, login, `EXAMINE INBOX`, and list folders in strictly read-only mode."""
        with self._lock:
            raw_saved, current = self._load_locked()
            saved_mail_obj = raw_saved.get("mail") if isinstance(raw_saved.get("mail"), dict) else {}
            had_saved_pw = isinstance(saved_mail_obj.get("password"), str) and bool(saved_mail_obj.get("password"))
            mail_cfg = current.mail
            if override is not None:
                mail_cfg, _ = _apply_mail_patch(mail_cfg, override, has_saved_password=had_saved_pw)

        if not mail_cfg.host:
            return {"ok": False, "message": "IMAP host is not configured"}
        if not mail_cfg.username:
            return {"ok": False, "message": "IMAP username is not configured"}
        if not mail_cfg.password:
            return {"ok": False, "message": "IMAP password is not configured"}

        try:
            with _IMAPSession(
                mail_cfg,
                timeout=self._imap_timeout,
                imap_cls=self._imap_cls,
                imap_ssl_cls=self._imap_ssl_cls,
            ) as sess:
                inbox_count = sess.examine("INBOX")
                folders = sess.list_folders()
        except _ConnectorRuntimeError as exc:
            return {
                "ok": False,
                "message": _sanitize_error(str(exc), (mail_cfg.password,)),
            }
        except Exception as exc:
            return {
                "ok": False,
                "message": _sanitize_error(str(exc), (mail_cfg.password,)),
            }

        return {
            "ok": True,
            "message": (
                f"Connected to {mail_cfg.host}:{mail_cfg.port} "
                f"({inbox_count} messages in INBOX, {len(folders)} folders)"
            ),
            "inbox_count": inbox_count,
            "folders": folders,
        }

    def test_folders(self, override: dict[str, Any] | None = None) -> dict[str, Any]:
        """Verify each configured local folder exists and is readable."""
        with self._lock:
            _, current = self._load_locked()
            folders_cfg = current.folders
            if override is not None:
                folders_cfg = _apply_folders_patch(folders_cfg, override)

        if not folders_cfg.folders:
            return {
                "ok": False,
                "folders": [],
                "message": "No local folders configured",
            }

        results: list[dict[str, Any]] = []
        accessible = 0
        for raw_path in folders_cfg.folders:
            expanded = Path(raw_path).expanduser()
            exists, readable = _check_dir_readable(expanded)
            if exists and readable:
                accessible += 1
            results.append({
                "path": raw_path,
                "exists": exists,
                "readable": readable,
            })

        total = len(results)
        ok = accessible == total
        if ok:
            msg = f"All {total} local folder{'s' if total != 1 else ''} verified readable"
        else:
            msg = f"{accessible} of {total} local folders are accessible"
        return {
            "ok": ok,
            "folders": results,
            "message": msg,
        }

    def test_integration(self, name: str, override: dict[str, Any] | None = None) -> dict[str, Any]:
        """Dispatch connection/path validation for `'mail'` or `'folders'`."""
        if not isinstance(name, str):
            raise RequestError(400, "connector must be 'mail' or 'folders'")
        key = name.strip().lower()
        if key == "mail":
            return self.test_mail(override=override)
        if key == "folders":
            return self.test_folders(override=override)
        raise RequestError(400, f"unknown connector: {name!r} (expected 'mail' or 'folders')")

    def connector_tool_entries(self) -> list[dict[str, Any]]:
        """Return `GET /v1/tools`-compatible tool descriptors for all local connectors."""
        with self._lock:
            _, cfg = self._load_locked()
        mail_avail, mail_reason = self._mail_availability(cfg.mail)
        folders_avail, folders_reason = self._folders_availability(cfg.folders)

        return [
            {
                "name": "mail_list_folders",
                "connector": "mail",
                "available": mail_avail,
                "backend": "imap_readonly",
                "reason": mail_reason,
                "schema": mail_list_folders_schema(),
            },
            {
                "name": "mail_search",
                "connector": "mail",
                "available": mail_avail,
                "backend": "imap_readonly",
                "reason": mail_reason,
                "schema": mail_search_schema(),
            },
            {
                "name": "mail_read",
                "connector": "mail",
                "available": mail_avail,
                "backend": "imap_readonly",
                "reason": mail_reason,
                "schema": mail_read_schema(),
            },
            {
                "name": "files_search",
                "connector": "folders",
                "available": folders_avail,
                "backend": "local_fs_readonly",
                "reason": folders_reason,
                "schema": files_search_schema(),
            },
            {
                "name": "files_read",
                "connector": "folders",
                "available": folders_avail,
                "backend": "local_fs_readonly",
                "reason": folders_reason,
                "schema": files_read_schema(),
            },
        ]

    def has_tool(self, name: str) -> bool:
        return isinstance(name, str) and name in CONNECTOR_TOOL_NAMES

    def _acquire_slot(self, cancel_event: threading.Event | None) -> bool:
        deadline = time.monotonic() + SEMAPHORE_ACQUIRE_TIMEOUT
        while True:
            _check_cancelled(cancel_event)
            if self._sem.acquire(blocking=False):
                return True
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            if self._sem.acquire(blocking=True, timeout=min(CANCEL_POLL_SECONDS, rem)):
                return True

    def execute(
        self,
        name: str,
        arguments: dict[str, Any] | str | None,
        *,
        call_id: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Validate envelope, acquire bounded slot, run connector tool, and return standard result dict."""
        if not self.has_tool(name):
            raise RequestError(404, f"unknown tool: {name}")

        parsed_args: dict[str, Any]
        if arguments is None:
            parsed_args = {}
        elif isinstance(arguments, str):
            stripped = arguments.strip()
            if not stripped:
                parsed_args = {}
            else:
                try:
                    loaded = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise RequestError(400, f"arguments must be valid JSON: {exc.msg}") from exc
                if not isinstance(loaded, dict):
                    raise RequestError(400, "arguments must be a JSON object")
                parsed_args = loaded
        elif isinstance(arguments, dict):
            parsed_args = arguments
        else:
            raise RequestError(400, "arguments must be a JSON object or JSON string")

        try:
            acquired = self._acquire_slot(cancel_event)
        except _ConnectorCancelledError:
            return {
                "call_id": call_id,
                "name": name,
                "ok": False,
                "content": f"{name} failed: aborted",
                "error": "aborted",
                "details": {"aborted": True},
            }

        if not acquired:
            raise RequestError(429, "too many concurrent tool calls", "rate_limit_error")

        try:
            with self._lock:
                _, cfg = self._load_locked()

            if name == "mail_list_folders":
                return self._exec_mail_list_folders(cfg.mail, parsed_args, call_id=call_id, cancel_event=cancel_event)
            if name == "mail_search":
                return self._exec_mail_search(cfg.mail, parsed_args, call_id=call_id, cancel_event=cancel_event)
            if name == "mail_read":
                return self._exec_mail_read(cfg.mail, parsed_args, call_id=call_id, cancel_event=cancel_event)
            if name == "files_search":
                return self._exec_files_search(cfg.folders, parsed_args, call_id=call_id, cancel_event=cancel_event)
            return self._exec_files_read(cfg.folders, parsed_args, call_id=call_id, cancel_event=cancel_event)
        finally:
            self._sem.release()

    # ------------------------------------------------------------------ Mail tool executors

    def _exec_mail_list_folders(
        self,
        mail_cfg: MailConfig,
        params: dict[str, Any],
        *,
        call_id: str | None,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            if params:
                unknown = ", ".join(sorted(params))
                raise _ConnectorRuntimeError(f"unknown parameters: {unknown}")
            avail, reason = self._mail_availability(mail_cfg)
            if not avail:
                raise _ConnectorRuntimeError(reason or "Mail connector is not available")

            with _IMAPSession(
                mail_cfg,
                timeout=self._imap_timeout,
                cancel_event=cancel_event,
                imap_cls=self._imap_cls,
                imap_ssl_cls=self._imap_ssl_cls,
            ) as sess:
                folders = sess.list_folders()

            content, truncated, out_bytes, total_bytes = _serialize_compact_json_list(
                folders,
                max_bytes=self._max_bytes,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return {
                "call_id": call_id,
                "name": "mail_list_folders",
                "ok": True,
                "content": content,
                "error": None,
                "details": {
                    "folder_count": len(folders),
                    "truncated": truncated,
                    "output_bytes": out_bytes,
                    "total_bytes": total_bytes,
                    "elapsed_ms": elapsed_ms,
                },
            }
        except _ConnectorCancelledError:
            return {
                "call_id": call_id,
                "name": "mail_list_folders",
                "ok": False,
                "content": "mail_list_folders failed: aborted",
                "error": "aborted",
                "details": {"aborted": True, "elapsed_ms": int((time.monotonic() - t0) * 1000)},
            }
        except Exception as exc:
            msg = _sanitize_error(str(exc), (mail_cfg.password,))
            return {
                "call_id": call_id,
                "name": "mail_list_folders",
                "ok": False,
                "content": f"mail_list_folders failed: {msg}",
                "error": msg,
                "details": {"folder_count": 0, "elapsed_ms": int((time.monotonic() - t0) * 1000)},
            }

    def _exec_mail_search(
        self,
        mail_cfg: MailConfig,
        params: dict[str, Any],
        *,
        call_id: str | None,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        folder = "INBOX"
        query_label = ""
        try:
            allowed_keys = {"query", "sender", "subject", "folder", "unread_only", "days", "count"}
            unknown = sorted(set(params) - allowed_keys)
            if unknown:
                raise _ConnectorRuntimeError(f"unknown parameters: {', '.join(unknown)}")

            def _opt_str(key: str) -> str | None:
                val = params.get(key)
                if val is None:
                    return None
                if not isinstance(val, str):
                    raise _ConnectorRuntimeError(f"{key} must be a string")
                s = val.strip()
                if not s:
                    return None
                if len(s) > MAX_MAIL_QUERY_CHARS or "\r" in s or "\n" in s or "\x00" in s:
                    raise _ConnectorRuntimeError(f"{key} contains invalid characters or exceeds length limit")
                return s

            query = _opt_str("query")
            sender = _opt_str("sender")
            subject = _opt_str("subject")
            folder = _validate_imap_folder(params.get("folder"))
            query_label = query or subject or sender or ""

            raw_unread = params.get("unread_only", False)
            if not isinstance(raw_unread, bool):
                raise _ConnectorRuntimeError("unread_only must be a boolean")
            unread_only = raw_unread

            raw_days = params.get("days")
            days: int | None = None
            if raw_days is not None:
                if isinstance(raw_days, bool) or not isinstance(raw_days, int) or not (1 <= raw_days <= MAX_MAIL_DAYS):
                    raise _ConnectorRuntimeError(f"days must be an integer between 1 and {MAX_MAIL_DAYS}")
                days = raw_days

            raw_count = params.get("count", DEFAULT_MAIL_SEARCH_COUNT)
            if isinstance(raw_count, bool) or not isinstance(raw_count, int) or not (1 <= raw_count <= MAX_MAIL_SEARCH_COUNT):
                raise _ConnectorRuntimeError(f"count must be an integer between 1 and {MAX_MAIL_SEARCH_COUNT}")
            count = raw_count

            avail, reason = self._mail_availability(mail_cfg)
            if not avail:
                raise _ConnectorRuntimeError(reason or "Mail connector is not available")

            criteria, non_ascii = _build_imap_search_criteria(
                query=query,
                sender=sender,
                subject=subject,
                unread_only=unread_only,
                days=days,
            )

            with _IMAPSession(
                mail_cfg,
                timeout=self._imap_timeout,
                cancel_event=cancel_event,
                imap_cls=self._imap_cls,
                imap_ssl_cls=self._imap_ssl_cls,
            ) as sess:
                sess.examine(folder)
                client_filter = False
                try:
                    uids = sess.uid_search(criteria)
                except _ConnectorRuntimeError:
                    if not non_ascii:
                        raise
                    # Fallback for IMAP servers without CHARSET UTF-8 support: narrow with ASCII filters + client filter.
                    ascii_criteria, _ = _build_imap_search_criteria(
                        query=None,
                        sender=None,
                        subject=None,
                        unread_only=unread_only,
                        days=days,
                    )
                    uids = sess.uid_search(ascii_criteria)
                    client_filter = True

                total_matches = len(uids)
                fetch_limit = min(len(uids), max(count * 4, 100)) if client_filter else count
                selected_uids = list(reversed(uids[-fetch_limit:])) if fetch_limit > 0 else []
                fetched = sess.uid_fetch_headers(selected_uids) if selected_uids else []

            by_uid: dict[str, dict[str, Any]] = {}
            for item_uid, flags, hdr_bytes in fetched:
                if not item_uid:
                    continue
                msg = email.message_from_bytes(hdr_bytes, policy=email.policy.compat32)
                entry = {
                    "uid": item_uid,
                    "folder": folder,
                    "date": _format_email_date(msg.get("Date")),
                    "from": _decode_rfc2047(msg.get("From")),
                    "subject": _decode_rfc2047(msg.get("Subject")),
                    "unread": b"\\Seen" not in flags,
                }
                by_uid[item_uid] = entry

            ordered: list[dict[str, Any]] = []
            for uid in selected_uids:
                item = by_uid.get(uid)
                if item is None:
                    continue
                if client_filter:
                    if sender and sender.lower() not in item["from"].lower():
                        continue
                    if subject and subject.lower() not in item["subject"].lower():
                        continue
                    if query and (
                        query.lower() not in item["subject"].lower()
                        and query.lower() not in item["from"].lower()
                    ):
                        continue
                ordered.append(item)
                if len(ordered) >= count:
                    break

            if client_filter:
                total_matches = len(ordered)

            content, truncated, out_bytes, total_bytes = _serialize_compact_json_list(
                ordered,
                max_bytes=self._max_bytes,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return {
                "call_id": call_id,
                "name": "mail_search",
                "ok": True,
                "content": content,
                "error": None,
                "details": {
                    "query": query_label,
                    "folder": folder,
                    "result_count": len(ordered),
                    "total_matches": total_matches,
                    "truncated": truncated,
                    "output_bytes": out_bytes,
                    "total_bytes": total_bytes,
                    "elapsed_ms": elapsed_ms,
                },
            }
        except _ConnectorCancelledError:
            return {
                "call_id": call_id,
                "name": "mail_search",
                "ok": False,
                "content": "mail_search failed: aborted",
                "error": "aborted",
                "details": {
                    "query": query_label,
                    "folder": folder,
                    "result_count": 0,
                    "truncated": False,
                    "aborted": True,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                },
            }
        except Exception as exc:
            msg = _sanitize_error(str(exc), (mail_cfg.password,))
            return {
                "call_id": call_id,
                "name": "mail_search",
                "ok": False,
                "content": f"mail_search failed: {msg}",
                "error": msg,
                "details": {
                    "query": query_label,
                    "folder": folder,
                    "result_count": 0,
                    "truncated": False,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                },
            }

    def _exec_mail_read(
        self,
        mail_cfg: MailConfig,
        params: dict[str, Any],
        *,
        call_id: str | None,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        folder = "INBOX"
        uid_str = ""
        try:
            unknown = sorted(set(params) - {"uid", "folder"})
            if unknown:
                raise _ConnectorRuntimeError(f"unknown parameters: {', '.join(unknown)}")

            raw_uid = params.get("uid")
            if isinstance(raw_uid, int) and not isinstance(raw_uid, bool) and raw_uid > 0:
                uid_str = str(raw_uid)
            elif isinstance(raw_uid, str) and raw_uid.strip().isascii() and raw_uid.strip().isdigit() and int(raw_uid.strip()) > 0:
                uid_str = raw_uid.strip()
            else:
                raise _ConnectorRuntimeError("uid must be a positive integer string")

            folder = _validate_imap_folder(params.get("folder"))
            avail, reason = self._mail_availability(mail_cfg)
            if not avail:
                raise _ConnectorRuntimeError(reason or "Mail connector is not available")

            with _IMAPSession(
                mail_cfg,
                timeout=self._imap_timeout,
                cancel_event=cancel_event,
                imap_cls=self._imap_cls,
                imap_ssl_cls=self._imap_ssl_cls,
            ) as sess:
                sess.examine(folder)
                flags, raw_bytes = sess.uid_fetch_message(uid_str)

            try:
                msg = email.message_from_bytes(raw_bytes, policy=email.policy.default)
            except Exception:
                msg = email.message_from_bytes(raw_bytes, policy=email.policy.compat32)

            sender = _decode_rfc2047(msg.get("From"))
            to_hdr = _decode_rfc2047(msg.get("To"))
            cc_hdr = _decode_rfc2047(msg.get("Cc"))
            date_hdr = _format_email_date(msg.get("Date"))
            subject = _decode_rfc2047(msg.get("Subject"))
            unread = b"\\Seen" not in flags
            body, attachments = _extract_email_body_and_attachments(msg)

            header_lines = [
                f"From: {sender}",
                f"To: {to_hdr}",
            ]
            if cc_hdr:
                header_lines.append(f"Cc: {cc_hdr}")
            header_lines.extend([
                f"Date: {date_hdr}",
                f"Subject: {subject}",
                f"Folder: {folder}",
                f"UID: {uid_str}",
                f"Unread: {'yes' if unread else 'no'}",
            ])
            if attachments:
                att_json = json.dumps(attachments, ensure_ascii=False, separators=(",", ":"))
                header_lines.append(f"Attachments: {att_json}")

            formatted = "\n".join(header_lines) + ("\n\n" + body if body else "\n\n[No text body]")
            content, truncated, out_bytes, total_bytes = _format_truncated_text(
                formatted,
                max_lines=self._max_lines,
                max_bytes=self._max_bytes,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return {
                "call_id": call_id,
                "name": "mail_read",
                "ok": True,
                "content": content,
                "error": None,
                "details": {
                    "uid": uid_str,
                    "folder": folder,
                    "subject": subject,
                    "from": sender,
                    "date": date_hdr,
                    "unread": unread,
                    "attachment_count": len(attachments),
                    "attachments": attachments,
                    "truncated": truncated,
                    "output_bytes": out_bytes,
                    "total_bytes": total_bytes,
                    "elapsed_ms": elapsed_ms,
                },
            }
        except _ConnectorCancelledError:
            return {
                "call_id": call_id,
                "name": "mail_read",
                "ok": False,
                "content": "mail_read failed: aborted",
                "error": "aborted",
                "details": {
                    "uid": uid_str,
                    "folder": folder,
                    "aborted": True,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                },
            }
        except Exception as exc:
            msg = _sanitize_error(str(exc), (mail_cfg.password,))
            return {
                "call_id": call_id,
                "name": "mail_read",
                "ok": False,
                "content": f"mail_read failed: {msg}",
                "error": msg,
                "details": {
                    "uid": uid_str,
                    "folder": folder,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                },
            }

    # ------------------------------------------------------------------ Local Folders tool executors

    def _exec_files_search(
        self,
        folders_cfg: FoldersConfig,
        params: dict[str, Any],
        *,
        call_id: str | None,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        query_label = ""
        folder_label: str | None = None
        files_scanned = 0
        try:
            unknown = sorted(set(params) - {"query", "folder", "count"})
            if unknown:
                raise _ConnectorRuntimeError(f"unknown parameters: {', '.join(unknown)}")

            raw_query = params.get("query")
            if not isinstance(raw_query, str) or not raw_query.strip():
                raise _ConnectorRuntimeError("query must be a non-empty string")
            query = raw_query.strip()
            if len(query) > MAX_MAIL_QUERY_CHARS or "\x00" in query:
                raise _ConnectorRuntimeError("query is too long or contains invalid characters")
            query_label = query

            raw_folder = params.get("folder")
            if raw_folder is not None and not isinstance(raw_folder, str):
                raise _ConnectorRuntimeError("folder must be a string")
            folder_label = raw_folder.strip() if isinstance(raw_folder, str) and raw_folder.strip() else None

            raw_count = params.get("count", DEFAULT_FILES_SEARCH_COUNT)
            if isinstance(raw_count, bool) or not isinstance(raw_count, int) or not (1 <= raw_count <= MAX_FILES_SEARCH_COUNT):
                raise _ConnectorRuntimeError(f"count must be an integer between 1 and {MAX_FILES_SEARCH_COUNT}")
            count = raw_count

            avail, reason = self._folders_availability(folders_cfg)
            if not avail:
                raise _ConnectorRuntimeError(reason or "Local Folders connector is not available")

            allowed_roots = _resolve_allowed_roots(folders_cfg.folders)
            search_targets = _select_search_roots(folder_label, allowed_roots)
            needle = query.lower()
            deadline = time.monotonic() + self._files_walk_deadline

            matches: list[dict[str, Any]] = []
            seen_inodes: set[tuple[int, int]] = set()
            limit_hit = False

            for scan_dir, root in search_targets:
                root_str = str(root)
                for dirpath, dirnames, filenames in os.walk(scan_dir, followlinks=False):
                    _check_cancelled(cancel_event)
                    if time.monotonic() >= deadline:
                        limit_hit = True
                        break

                    # Prune hidden, VCS, and build directories in-place.
                    dirnames[:] = sorted(
                        d for d in dirnames
                        if d and not d.startswith(".") and d not in SKIP_DIR_NAMES
                    )
                    filenames.sort()

                    for fname in filenames:
                        _check_cancelled(cancel_event)
                        if time.monotonic() >= deadline or files_scanned >= self._max_walk_files:
                            limit_hit = True
                            break
                        if not fname or fname.startswith(".") or fname in SKIP_DIR_NAMES:
                            continue

                        files_scanned += 1
                        candidate = Path(dirpath) / fname
                        try:
                            resolved = candidate.resolve(strict=True)
                        except (OSError, RuntimeError):
                            continue
                        if not resolved.is_relative_to(root):
                            continue
                        rel = resolved.relative_to(root)
                        if _is_hidden_or_skipped_relpath(rel.parts):
                            continue
                        try:
                            st = os.stat(resolved)
                        except OSError:
                            continue
                        if not stat.S_ISREG(st.st_mode):
                            continue

                        ino_key = (st.st_dev, st.st_ino)
                        if ino_key in seen_inodes:
                            continue
                        seen_inodes.add(ino_key)

                        if _is_likely_binary_extension(resolved):
                            continue

                        rel_posix = rel.as_posix()
                        path_matched = needle in rel_posix.lower()
                        line_match_added = False

                        try:
                            fd = _open_regular_file_nofollow(resolved)
                        except _ConnectorRuntimeError:
                            continue
                        try:
                            with os.fdopen(fd, "rb") as fh:
                                head = fh.read(BINARY_SNIFF_BYTES)
                                if not _check_utf8_text_prefix(head):
                                    continue
                                if st.st_size <= MAX_FILE_SCAN_BYTES:
                                    raw_all = head + fh.read(MAX_FILE_SCAN_BYTES - len(head))
                                else:
                                    raw_all = None
                        except OSError:
                            continue

                        if raw_all is not None:
                            try:
                                text = raw_all.decode("utf-8")
                            except UnicodeDecodeError:
                                continue

                            for lineno, line in enumerate(text.splitlines(), start=1):
                                if needle in line.lower():
                                    snippet = _clean_line_text(line)
                                    if len(snippet) > MAX_SNIPPET_CHARS:
                                        snippet = snippet[: MAX_SNIPPET_CHARS - 3].rstrip() + "..."
                                    matches.append({
                                        "path": rel_posix,
                                        "root": root_str,
                                        "line": lineno,
                                        "snippet": snippet,
                                    })
                                    line_match_added = True
                                    if len(matches) >= count:
                                        break
                        if len(matches) >= count:
                            break
                        if path_matched and not line_match_added:
                            matches.append({
                                "path": rel_posix,
                                "root": root_str,
                                "line": 0,
                                "snippet": f"[path match] {rel_posix}",
                            })
                            if len(matches) >= count:
                                break

                    if limit_hit or len(matches) >= count:
                        break
                if limit_hit or len(matches) >= count:
                    break

            content, truncated, out_bytes, total_bytes = _serialize_compact_json_list(
                matches,
                max_bytes=self._max_bytes,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return {
                "call_id": call_id,
                "name": "files_search",
                "ok": True,
                "content": content,
                "error": None,
                "details": {
                    "query": query_label,
                    "folder": folder_label,
                    "result_count": len(matches),
                    "files_scanned": files_scanned,
                    "walk_limit_hit": limit_hit,
                    "truncated": truncated,
                    "output_bytes": out_bytes,
                    "total_bytes": total_bytes,
                    "elapsed_ms": elapsed_ms,
                },
            }
        except _ConnectorCancelledError:
            return {
                "call_id": call_id,
                "name": "files_search",
                "ok": False,
                "content": "files_search failed: aborted",
                "error": "aborted",
                "details": {
                    "query": query_label,
                    "folder": folder_label,
                    "result_count": 0,
                    "files_scanned": files_scanned,
                    "aborted": True,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                },
            }
        except Exception as exc:
            msg = _sanitize_error(str(exc))
            return {
                "call_id": call_id,
                "name": "files_search",
                "ok": False,
                "content": f"files_search failed: {msg}",
                "error": msg,
                "details": {
                    "query": query_label,
                    "folder": folder_label,
                    "result_count": 0,
                    "files_scanned": files_scanned,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                },
            }

    def _exec_files_read(
        self,
        folders_cfg: FoldersConfig,
        params: dict[str, Any],
        *,
        call_id: str | None,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        path_label = ""
        try:
            unknown = sorted(set(params) - {"path", "start_line", "max_lines"})
            if unknown:
                raise _ConnectorRuntimeError(f"unknown parameters: {', '.join(unknown)}")

            raw_path = params.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise _ConnectorRuntimeError("path must be a non-empty string")
            path_label = raw_path.strip()

            raw_start = params.get("start_line", 1)
            if isinstance(raw_start, bool) or not isinstance(raw_start, int) or raw_start < 1:
                raise _ConnectorRuntimeError("start_line must be an integer >= 1")
            start_line = raw_start

            raw_max = params.get("max_lines", DEFAULT_FILES_READ_MAX_LINES)
            if isinstance(raw_max, bool) or not isinstance(raw_max, int) or not (1 <= raw_max <= MAX_FILES_READ_LINES):
                raise _ConnectorRuntimeError(f"max_lines must be an integer between 1 and {MAX_FILES_READ_LINES}")
            max_lines = raw_max

            _check_cancelled(cancel_event)
            avail, reason = self._folders_availability(folders_cfg)
            if not avail:
                raise _ConnectorRuntimeError(reason or "Local Folders connector is not available")

            allowed_roots = _resolve_allowed_roots(folders_cfg.folders)
            resolved_file, root, rel_posix = _resolve_sandboxed_file(path_label, allowed_roots)
            if _is_likely_binary_extension(resolved_file):
                raise _ConnectorRuntimeError(f"binary files are not supported: {rel_posix}")

            fd = _open_regular_file_nofollow(resolved_file)
            end_target = start_line + max_lines - 1
            selected_lines: list[str] = []
            total_lines = 0
            bytes_read = 0
            scan_capped = False

            with os.fdopen(fd, "rb") as fh:
                head = fh.read(BINARY_SNIFF_BYTES)
                if not _check_utf8_text_prefix(head):
                    raise _ConnectorRuntimeError(f"binary or non-UTF-8 file is not supported: {rel_posix}")
                fh.seek(0)

                decoder = codecs.getincrementaldecoder("utf-8")("strict")
                buf = ""
                chunk_size = 65536
                while True:
                    _check_cancelled(cancel_event)
                    chunk = fh.read(chunk_size)
                    if not chunk:
                        try:
                            buf += decoder.decode(b"", final=True)
                        except UnicodeDecodeError:
                            raise _ConnectorRuntimeError(f"binary or non-UTF-8 file is not supported: {rel_posix}") from None
                        if buf:
                            total_lines += 1
                            if start_line <= total_lines <= end_target:
                                selected_lines.append(f"{total_lines}: {buf.rstrip(chr(13))}")
                        break

                    if b"\x00" in chunk:
                        raise _ConnectorRuntimeError(f"binary or non-UTF-8 file is not supported: {rel_posix}")
                    bytes_read += len(chunk)
                    if bytes_read > MAX_FILE_READ_SCAN_BYTES:
                        scan_capped = True
                        if total_lines >= end_target or selected_lines:
                            break
                        raise _ConnectorRuntimeError(
                            f"file exceeds maximum readable scan limit ({format_size(MAX_FILE_READ_SCAN_BYTES)})"
                        )
                    try:
                        buf += decoder.decode(chunk, final=False)
                    except UnicodeDecodeError:
                        raise _ConnectorRuntimeError(f"binary or non-UTF-8 file is not supported: {rel_posix}") from None

                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        total_lines += 1
                        if start_line <= total_lines <= end_target:
                            selected_lines.append(f"{total_lines}: {line.rstrip(chr(13))}")

            if total_lines == 0:
                formatted = f"# {rel_posix} (empty file)"
                actual_end = 0
            elif not selected_lines:
                formatted = (
                    f"# {rel_posix} (file has {total_lines} lines; "
                    f"start_line {start_line} is past end of file)"
                )
                actual_end = total_lines
            else:
                actual_end = start_line + len(selected_lines) - 1
                total_label = f"{total_lines}+" if scan_capped else str(total_lines)
                header = f"# {rel_posix} (lines {start_line}-{actual_end} of {total_label})"
                formatted = header + "\n" + "\n".join(selected_lines)

            content, truncated, out_bytes, total_bytes = _format_truncated_text(
                formatted,
                max_lines=self._max_lines,
                max_bytes=self._max_bytes,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return {
                "call_id": call_id,
                "name": "files_read",
                "ok": True,
                "content": content,
                "error": None,
                "details": {
                    "path": rel_posix,
                    "root": str(root),
                    "start_line": start_line,
                    "end_line": actual_end,
                    "total_lines": total_lines,
                    "truncated": truncated,
                    "output_bytes": out_bytes,
                    "total_bytes": total_bytes,
                    "elapsed_ms": elapsed_ms,
                },
            }
        except _ConnectorCancelledError:
            return {
                "call_id": call_id,
                "name": "files_read",
                "ok": False,
                "content": "files_read failed: aborted",
                "error": "aborted",
                "details": {
                    "path": path_label,
                    "aborted": True,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                },
            }
        except Exception as exc:
            msg = _sanitize_error(str(exc))
            return {
                "call_id": call_id,
                "name": "files_read",
                "ok": False,
                "content": f"files_read failed: {msg}",
                "error": msg,
                "details": {
                    "path": path_label,
                    "elapsed_ms": int((time.monotonic() - t0) * 1000),
                },
            }


__all__ = [
    "CONNECTOR_TOOL_NAMES",
    "ConnectorManager",
    "DEFAULT_FILES_READ_MAX_LINES",
    "DEFAULT_FILES_SEARCH_COUNT",
    "DEFAULT_MAIL_HOST",
    "DEFAULT_MAIL_PORT",
    "DEFAULT_MAIL_SEARCH_COUNT",
    "DEFAULT_MAIL_TLS",
    "DEFAULT_MAIL_VERIFY_TLS",
    "FILES_WALK_DEADLINE_SECONDS",
    "FOLDERS_TOOL_NAMES",
    "FoldersConfig",
    "IMAP_TIMEOUT_SECONDS",
    "IntegrationsConfig",
    "MAIL_TOOL_NAMES",
    "MAX_FILES_READ_LINES",
    "MAX_FILES_SEARCH_COUNT",
    "MAX_LOCAL_FOLDERS",
    "MAX_MAIL_SEARCH_COUNT",
    "MAX_WALK_FILES",
    "MailConfig",
    "SKIP_DIR_NAMES",
    "VALID_TLS_MODES",
    "default_integrations_path",
    "files_read_schema",
    "files_search_schema",
    "mail_list_folders_schema",
    "mail_read_schema",
    "mail_search_schema",
]
