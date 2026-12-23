"""Decoupled static UI asset mount with strict traversal, symlink, MIME, and CSP rules."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote

UI_DIR = Path(__file__).with_name("ui")
UI_PAGE = UI_DIR / "index.html"

UI_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data:; connect-src 'self'; manifest-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Cache-Control": "no-cache",
}

ALLOWED_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/json; charset=utf-8",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

_FORBIDDEN_RAW_TOKENS = ("\x00", "\\", "%00", "%2f", "%5c", "%2e")


def resolve_ui_asset(ui_dir: Path, raw_rel_path: str) -> tuple[Path, str] | None:
    """Safely resolve a relative path inside `ui_dir` to `(resolved_file, content_type)`."""
    if not raw_rel_path:
        return None
    lowered = raw_rel_path.lower()
    if any(tok in lowered for tok in _FORBIDDEN_RAW_TOKENS):
        return None

    decoded = unquote(raw_rel_path)
    if "\x00" in decoded or "\\" in decoded or decoded.startswith("/"):
        return None

    segments = decoded.split("/")
    if any(not seg or seg in (".", "..") or seg.startswith(".") for seg in segments):
        return None

    try:
        root = ui_dir.resolve(strict=True)
    except OSError:
        return None
    if not root.is_dir():
        return None

    cur = root
    for seg in segments:
        cur = cur / seg
        try:
            resolved_step = cur.resolve(strict=True)
        except OSError:
            return None
        if not resolved_step.is_relative_to(root):
            return None

    target = cur.resolve()
    if not target.is_relative_to(root) or not target.is_file():
        return None

    mime = ALLOWED_MIME_TYPES.get(target.suffix.lower())
    if mime is None:
        return None
    return target, mime


def read_ui_asset(ui_dir: Path, raw_rel_path: str) -> tuple[bytes, str] | None:
    """Read an allowlisted static UI file from `ui_dir`, returning `(body, content_type)` or `None`."""
    found = resolve_ui_asset(ui_dir, raw_rel_path)
    if found is None:
        return None
    target, mime = found
    try:
        return target.read_bytes(), mime
    except OSError:
        return None
