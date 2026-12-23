"""Unit, security, mock-IMAP, sandbox, TLS, and leak tests for `runtime_mlx/server/connectors.py`."""

from __future__ import annotations

import ast
import base64
from email.message import EmailMessage
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
import gc
import json
import os
from pathlib import Path
import re
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from runtime_mlx.server.connectors import (
    CONNECTOR_TOOL_NAMES,
    ConnectorManager,
    DEFAULT_MAIL_HOST,
    DEFAULT_MAIL_PORT,
    DEFAULT_MAIL_TLS,
    _build_imap_ssl_context,
    _is_loopback_host,
    default_integrations_path,
)
from runtime_mlx.server.protocols import RequestError


def _open_fd_count() -> int:
    gc.collect()
    try:
        return len(os.listdir("/dev/fd"))
    except OSError:
        return 0


def _generate_self_signed_localhost_cert(tmp_path: Path) -> tuple[Path, Path] | None:
    openssl = shutil.which("openssl")
    if not openssl:
        return None
    cert_path = tmp_path / "localhost.crt"
    key_path = tmp_path / "localhost.key"
    res = subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-nodes",
            "-subj",
            "/CN=127.0.0.1",
        ],
        capture_output=True,
        check=False,
        timeout=15.0,
    )
    if res.returncode != 0 or not cert_path.is_file() or not key_path.is_file():
        return None
    return cert_path, key_path


def _build_plain_email(
    *,
    sender: str,
    to: str,
    subject: str,
    date: str,
    body: str,
    cc: str | None = None,
) -> bytes:
    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = to
    if cc:
        msg["Cc"] = cc
    msg["Subject"] = subject
    msg["Date"] = date
    msg.set_content(body)
    return msg.as_bytes()


def _build_multipart_email_with_attachment(
    *,
    sender: str,
    to: str,
    subject: str,
    date: str,
    plain_body: str | None,
    html_body: str | None,
    attachment_name: str,
    attachment_bytes: bytes,
    attachment_subtype: str = "pdf",
) -> bytes:
    outer = MIMEMultipart("mixed")
    outer["From"] = sender
    outer["To"] = to
    outer["Subject"] = subject
    outer["Date"] = date

    alt = MIMEMultipart("alternative")
    if plain_body is not None:
        alt.attach(MIMEText(plain_body, "plain", "utf-8"))
    if html_body is not None:
        alt.attach(MIMEText(html_body, "html", "utf-8"))
    outer.attach(alt)

    att = MIMEApplication(attachment_bytes, _subtype=attachment_subtype)
    att.add_header("Content-Disposition", "attachment", filename=attachment_name)
    outer.attach(att)
    return outer.as_bytes()


class _MockIMAPServer:
    """Minimal real TCP loopback IMAP4 server for wire-level read-only, TLS, and leak tests."""

    def __init__(
        self,
        *,
        username: str = "alice@example.com",
        password: str = "bridge-secret-pw",
        folders: dict[str, list[dict[str, Any]]] | None = None,
        noselect_folders: list[str] | None = None,
        tls_mode: str = "none",  # "none" | "starttls" | "ssl"
        certfile: Path | None = None,
        keyfile: Path | None = None,
        flags_after_literal: bool = False,
        hang_on_connect: bool = False,
        drop_after_login: bool = False,
        echo_password_on_auth_fail: bool = False,
        reject_charset_utf8: bool = False,
    ) -> None:
        self.username = username
        self.password = password
        self.folders: dict[str, list[dict[str, Any]]] = folders if folders is not None else {"INBOX": []}
        self.noselect_folders = list(noselect_folders or [])
        self.tls_mode = tls_mode
        self.certfile = certfile
        self.keyfile = keyfile
        self.flags_after_literal = flags_after_literal
        self.hang_on_connect = hang_on_connect
        self.drop_after_login = drop_after_login
        self.echo_password_on_auth_fail = echo_password_on_auth_fail
        self.reject_charset_utf8 = reject_charset_utf8

        self.commands: list[str] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._client_socks: list[socket.socket] = []

        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind(("127.0.0.1", 0))
        self._server_sock.listen(16)
        self._server_sock.settimeout(0.2)
        self.port: int = self._server_sock.getsockname()[1]

        self._ssl_ctx: ssl.SSLContext | None = None
        if tls_mode in ("starttls", "ssl") and certfile and keyfile:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=str(certfile), keyfile=str(keyfile))
            self._ssl_ctx = ctx

        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        try:
            self._server_sock.close()
        except OSError:
            pass
        with self._lock:
            socks = list(self._client_socks)
        for s in socks:
            try:
                s.close()
            except OSError:
                pass
        self._thread.join(timeout=3.0)

    def _record(self, cmd_line: str) -> None:
        with self._lock:
            self.commands.append(cmd_line)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._server_sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with self._lock:
                self._client_socks.append(conn)
            threading.Thread(target=self._serve_client, args=(conn,), daemon=True).start()

    @staticmethod
    def _unquote(tok: str) -> str:
        t = tok.strip()
        if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
            return t[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        return t

    @staticmethod
    def _extract_headers(raw_msg: bytes, wanted: set[str]) -> bytes:
        split_idx = raw_msg.find(b"\r\n\r\n")
        sep = b"\r\n"
        if split_idx == -1:
            split_idx = raw_msg.find(b"\n\n")
            sep = b"\n"
        head_block = raw_msg[:split_idx] if split_idx != -1 else raw_msg
        lines = head_block.split(sep)
        out: list[bytes] = []
        keep = False
        for line in lines:
            if line.startswith((b" ", b"\t")):
                if keep:
                    out.append(line)
                continue
            if b":" in line:
                name = line.split(b":", 1)[0].strip().lower().decode("ascii", errors="ignore")
                keep = name in wanted
                if keep:
                    out.append(line)
            else:
                keep = False
        return b"\r\n".join(out) + b"\r\n\r\n"

    def _serve_client(self, raw_sock: socket.socket) -> None:
        sock: socket.socket = raw_sock
        try:
            sock.settimeout(5.0)
            if self.hang_on_connect:
                self._stop.wait(timeout=0.8)
                return
            if self.tls_mode == "ssl" and self._ssl_ctx is not None:
                sock = self._ssl_ctx.wrap_socket(sock, server_side=True)

            rfile = sock.makefile("rb")
            selected_folder: str | None = None
            selected_readonly = False
            authed = False

            def send(line: bytes) -> None:
                sock.sendall(line)

            caps = "IMAP4rev1 STARTTLS" if self.tls_mode == "starttls" else "IMAP4rev1"
            send(f"* OK [CAPABILITY {caps}] Mock IMAP ready\r\n".encode("ascii"))

            while not self._stop.is_set():
                raw_line = rfile.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    continue
                parts = line.split(" ", 2)
                tag = parts[0]
                cmd = parts[1].upper() if len(parts) > 1 else ""
                rest = parts[2] if len(parts) > 2 else ""
                self._record(f"{cmd} {rest}".strip())

                if cmd == "CAPABILITY":
                    send(f"* CAPABILITY {caps}\r\n{tag} OK CAPABILITY completed\r\n".encode("ascii"))
                elif cmd == "STARTTLS":
                    if self._ssl_ctx is None:
                        send(f"{tag} NO STARTTLS unavailable\r\n".encode("ascii"))
                        continue
                    send(f"{tag} OK Begin TLS negotiation\r\n".encode("ascii"))
                    rfile.close()
                    sock = self._ssl_ctx.wrap_socket(sock, server_side=True)
                    rfile = sock.makefile("rb")
                elif cmd == "LOGIN":
                    m = re.match(r'^(".*?"|\S+)\s+(".*?"|\S+)$', rest)
                    u = self._unquote(m.group(1)) if m else ""
                    p = self._unquote(m.group(2)) if m else ""
                    if u == self.username and p == self.password:
                        authed = True
                        send(f"{tag} OK LOGIN completed\r\n".encode("ascii"))
                        if self.drop_after_login:
                            return
                    else:
                        detail = f"Invalid credentials for {u} password={p}" if self.echo_password_on_auth_fail else "Authentication failed"
                        send(f"{tag} NO {detail}\r\n".encode("utf-8"))
                elif cmd in ("EXAMINE", "SELECT"):
                    if not authed:
                        send(f"{tag} NO Not authenticated\r\n".encode("ascii"))
                        continue
                    mailbox = self._unquote(rest)
                    if mailbox not in self.folders:
                        send(f"{tag} NO Mailbox does not exist\r\n".encode("ascii"))
                        continue
                    selected_folder = mailbox
                    selected_readonly = cmd == "EXAMINE"
                    count = len(self.folders[mailbox])
                    mode_tag = "[READ-ONLY]" if selected_readonly else "[READ-WRITE]"
                    send(
                        f"* {count} EXISTS\r\n"
                        f"* FLAGS (\\Answered \\Flagged \\Deleted \\Seen \\Draft)\r\n"
                        f"{tag} OK {mode_tag} {cmd} completed\r\n".encode("ascii")
                    )
                elif cmd == "LIST":
                    if not authed:
                        send(f"{tag} NO Not authenticated\r\n".encode("ascii"))
                        continue
                    for ns in self.noselect_folders:
                        send(f'* LIST (\\HasChildren \\Noselect) "/" "{ns}"\r\n'.encode("utf-8"))
                    for fname in self.folders:
                        send(f'* LIST (\\HasNoChildren) "/" "{fname}"\r\n'.encode("utf-8"))
                    send(f"{tag} OK LIST completed\r\n".encode("ascii"))
                elif cmd == "UID":
                    if not authed or selected_folder is None:
                        send(f"{tag} NO Select a mailbox first\r\n".encode("ascii"))
                        continue
                    sub_parts = rest.split(" ", 1)
                    sub_cmd = sub_parts[0].upper()
                    sub_rest = sub_parts[1] if len(sub_parts) > 1 else ""
                    msgs = self.folders[selected_folder]

                    if sub_cmd == "SEARCH":
                        if self.reject_charset_utf8 and "CHARSET UTF-8" in sub_rest.upper():
                            send(f"{tag} NO [BADCHARSET] UTF-8 not supported\r\n".encode("ascii"))
                            continue
                        matched_uids: list[str] = []
                        upper_rest = sub_rest.upper()
                        want_unseen = "UNSEEN" in upper_rest
                        from_m = re.search(r'FROM\s+"([^"]*)"', sub_rest, re.IGNORECASE)
                        subj_m = re.search(r'SUBJECT\s+"([^"]*)"', sub_rest, re.IGNORECASE)
                        text_m = re.search(r'TEXT\s+"([^"]*)"', sub_rest, re.IGNORECASE)

                        for mobj in msgs:
                            if want_unseen and "\\Seen" in mobj["flags"]:
                                continue
                            raw_text = mobj["raw"].decode("utf-8", errors="replace").lower()
                            if from_m and from_m.group(1).lower() not in raw_text:
                                continue
                            if subj_m and subj_m.group(1).lower() not in raw_text:
                                continue
                            if text_m and text_m.group(1).lower() not in raw_text:
                                continue
                            matched_uids.append(str(mobj["uid"]))
                        send(f"* SEARCH {' '.join(matched_uids)}\r\n{tag} OK UID SEARCH completed\r\n".encode("ascii"))

                    elif sub_cmd == "FETCH":
                        f_parts = sub_rest.split(" ", 1)
                        uid_set = set(f_parts[0].split(","))
                        fetch_spec = f_parts[1] if len(f_parts) > 1 else ""
                        is_peek = "BODY.PEEK" in fetch_spec.upper()
                        is_headers = "HEADER.FIELDS" in fetch_spec.upper()

                        for seq_idx, mobj in enumerate(msgs, start=1):
                            uid_s = str(mobj["uid"])
                            if uid_s not in uid_set:
                                continue
                            if not is_peek and not selected_readonly:
                                mobj["flags"].add("\\Seen")
                            flags_str = " ".join(sorted(mobj["flags"]))
                            if is_headers:
                                payload = self._extract_headers(mobj["raw"], {"from", "subject", "date"})
                                item_label = "BODY[HEADER.FIELDS (FROM SUBJECT DATE)]"
                            else:
                                payload = mobj["raw"]
                                item_label = "BODY[]"

                            if self.flags_after_literal:
                                header_line = f"* {seq_idx} FETCH (UID {uid_s} {item_label} {{{len(payload)}}}\r\n".encode("ascii")
                                trailer = f" FLAGS ({flags_str}))\r\n".encode("ascii")
                            else:
                                header_line = f"* {seq_idx} FETCH (UID {uid_s} FLAGS ({flags_str}) {item_label} {{{len(payload)}}}\r\n".encode("ascii")
                                trailer = b")\r\n"
                            send(header_line + payload + trailer)
                        send(f"{tag} OK UID FETCH completed\r\n".encode("ascii"))
                    else:
                        send(f"{tag} BAD Unsupported UID subcommand\r\n".encode("ascii"))
                elif cmd == "LOGOUT":
                    send(f"* BYE Mock IMAP logging out\r\n{tag} OK LOGOUT completed\r\n".encode("ascii"))
                    break
                else:
                    send(f"{tag} BAD Unsupported command {cmd}\r\n".encode("ascii"))
        except Exception:
            pass
        finally:
            try:
                sock.close()
            except OSError:
                pass


# --------------------------------------------------------------------------- 1. Pure stdlib & config store


def test_module_uses_pure_stdlib_and_zero_mlx() -> None:
    connectors_src = Path(__file__).resolve().parents[2] / "runtime_mlx" / "server" / "connectors.py"
    tree = ast.parse(connectors_src.read_text(encoding="utf-8"), filename=str(connectors_src))
    allowed_relative = {
        (2, "service"),
        (1, "protocols"),
        (1, "web_tools"),
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top in sys.stdlib_module_names, f"non-stdlib import: {alias.name}"
                assert top != "mlx"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                assert (node.level, node.module) in allowed_relative, (
                    f"unexpected relative import: level={node.level} module={node.module}"
                )
            else:
                assert node.module is not None
                top = node.module.split(".", 1)[0]
                assert top in sys.stdlib_module_names, f"non-stdlib import: {node.module}"
                assert top != "mlx"


def test_config_store_permissions_atomic_password_masking_and_env_merge(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "secure_cfg"
    cfg_path = cfg_dir / "integrations.json"

    # Default path resolution from env
    assert default_integrations_path({"LAMQ_INTEGRATIONS_PATH": str(cfg_path)}) == cfg_path
    assert default_integrations_path({"LAMQ_CONFIG_DIR": str(cfg_dir)}) == cfg_path

    # Defaults with empty env
    mgr = ConnectorManager(config_path=cfg_path, env={})
    desc = mgr.describe_integrations()
    assert desc["mail"]["enabled"] is False
    assert desc["mail"]["host"] == DEFAULT_MAIL_HOST
    assert desc["mail"]["port"] == DEFAULT_MAIL_PORT
    assert desc["mail"]["tls"] == DEFAULT_MAIL_TLS
    assert desc["mail"]["verify_tls"] is False
    assert desc["mail"]["has_password"] is False
    assert "password" not in desc["mail"]
    assert desc["mail"]["read_only"] is True
    assert desc["folders"]["enabled"] is False
    assert desc["folders"]["folders"] == []
    assert desc["folders"]["read_only"] is True

    # Save password and verify 0o700 dir + 0o600 file + zero .tmp leftovers + never exposes password
    notes_dir = tmp_path / "Notes"
    notes_dir.mkdir()
    updated = mgr.update_integrations({
        "mail": {
            "enabled": True,
            "username": "user@proton.me",
            "password": "super-secret-bridge-password",
        },
        "folders": {
            "enabled": True,
            "folders": [str(notes_dir)],
        },
    })
    assert updated["mail"]["has_password"] is True
    assert "password" not in updated["mail"]
    assert updated["mail"]["available"] is True
    assert updated["folders"]["available"] is True

    dir_mode = stat.S_IMODE(os.stat(cfg_dir).st_mode)
    file_mode = stat.S_IMODE(os.stat(cfg_path).st_mode)
    assert dir_mode == 0o700, oct(dir_mode)
    assert file_mode == 0o600, oct(file_mode)
    assert [p.name for p in cfg_dir.iterdir()] == ["integrations.json"]

    # PATCH without password, with password=None, and with password="" MUST preserve saved password
    for patch in (
        {"mail": {"port": 1144}},
        {"mail": {"password": None}},
        {"mail": {"password": ""}},
    ):
        res = mgr.update_integrations(patch)
        assert res["mail"]["has_password"] is True
        assert "password" not in res["mail"]
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["mail"]["password"] == "super-secret-bridge-password"

    # Setting both password and clear_password is rejected
    with pytest.raises(RequestError) as exc_both:
        mgr.update_integrations({"mail": {"password": "abc", "clear_password": True}})
    assert exc_both.value.status == 400

    # Explicit clear_password: True clears the password
    cleared = mgr.update_integrations({"mail": {"clear_password": True}})
    assert cleared["mail"]["has_password"] is False
    assert cleared["mail"]["available"] is False
    assert "password" not in cleared["mail"]

    # Env var defaults merge cleanly with saved JSON (and saved JSON wins where set)
    env_cfg_path = tmp_path / "env_cfg" / "integrations.json"
    notes_a = tmp_path / "FolderA"
    notes_b = tmp_path / "FolderB"
    notes_a.mkdir()
    notes_b.mkdir()
    env = {
        "LAMQ_IMAP_HOST": "localhost",
        "LAMQ_IMAP_PORT": "1145",
        "LAMQ_IMAP_USER": "env@example.com",
        "LAMQ_IMAP_PASSWORD": "env-password",
        "LAMQ_IMAP_TLS": "starttls",
        "LAMQ_LOCAL_FOLDERS": f"{notes_a}{os.pathsep}{notes_b}",
    }
    env_mgr = ConnectorManager(config_path=env_cfg_path, env=env)
    env_desc = env_mgr.describe_integrations()
    assert env_desc["mail"]["host"] == "localhost"
    assert env_desc["mail"]["port"] == 1145
    assert env_desc["mail"]["username"] == "env@example.com"
    assert env_desc["mail"]["has_password"] is True
    assert "password" not in env_desc["mail"]
    assert env_desc["folders"]["folders"] == [str(notes_a), str(notes_b)]

    # Enabling via PATCH without sending password preserves the env password cleanly
    env_enabled = env_mgr.update_integrations({"mail": {"enabled": True}})
    assert env_enabled["mail"]["enabled"] is True
    assert env_enabled["mail"]["has_password"] is True
    assert env_enabled["mail"]["available"] is True

    # JSON array syntax in LAMQ_LOCAL_FOLDERS also works
    env_json_mgr = ConnectorManager(
        config_path=tmp_path / "env_json" / "integrations.json",
        env={"LAMQ_LOCAL_FOLDERS": json.dumps([str(notes_a)])},
    )
    assert env_json_mgr.describe_integrations()["folders"]["folders"] == [str(notes_a)]


def test_validation_and_loopback_tls_policy(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg" / "integrations.json"
    mgr = ConnectorManager(config_path=cfg_path, env={})

    # Loopback detection edge cases
    for loop in ("127.0.0.1", "localhost", "LOCALHOST", "::1", "[::1]", "127.0.0.2"):
        assert _is_loopback_host(loop) is True
    for remote in ("imap.fastmail.com", "imap.gmail.com", "192.168.1.5", "0.0.0.0", "::", "localhost.evil.com", "::ffff:127.0.0.1"):
        assert _is_loopback_host(remote) is False

    # Loopback hosts allow verify_tls=False and tls="none"
    for loop_host in ("127.0.0.1", "localhost", "::1"):
        res = mgr.update_integrations({"mail": {"host": loop_host, "tls": "none", "verify_tls": False}})
        assert res["mail"]["host"] == loop_host
        assert res["mail"]["tls"] == "none"
        assert res["mail"]["verify_tls"] is False

    # Remote hosts REJECT verify_tls=False and tls="none"
    for bad_patch in (
        {"mail": {"host": "imap.fastmail.com", "tls": "ssl", "verify_tls": False}},
        {"mail": {"host": "imap.fastmail.com", "tls": "starttls", "verify_tls": False}},
        {"mail": {"host": "imap.fastmail.com", "tls": "none", "verify_tls": True}},
        {"mail": {"host": "192.168.1.10", "tls": "ssl", "verify_tls": False}},
        {"mail": {"host": "0.0.0.0", "tls": "none", "verify_tls": True}},
        {"mail": {"port": 0}},
        {"mail": {"port": 65536}},
        {"mail": {"port": True}},
        {"mail": {"port": "1143"}},
        {"mail": {"host": ""}},
        {"mail": {"host": "bad host"}},
        {"mail": {"tls": "plaintext"}},
        {"mail": {"username": "bad\r\nuser"}},
        {"mail": {"password": "bad\npass"}},
        {"folders": {"folders": ["relative/path"]}},
        {"folders": {"folders": [""]}},
        {"unknown_section": {}},
        {"mail": {"bogus": 1}},
        {"folders": {"bogus": 1}},
    ):
        with pytest.raises(RequestError) as exc:
            mgr.update_integrations(bad_patch)
        assert exc.value.status == 400, bad_patch

    # Switching from loopback (verify_tls=False) to remote without verify_tls auto-upgrades verify_tls=True
    remote_res = mgr.update_integrations({"mail": {"host": "imap.fastmail.com", "port": 993, "tls": "ssl"}})
    assert remote_res["mail"]["verify_tls"] is True

    # SSLContext verification directly
    remote_ctx = _build_imap_ssl_context("imap.fastmail.com", verify_tls=True)
    assert remote_ctx.verify_mode == ssl.CERT_REQUIRED
    assert remote_ctx.check_hostname is True

    loop_ctx = _build_imap_ssl_context("127.0.0.1", verify_tls=False)
    assert loop_ctx.verify_mode == ssl.CERT_NONE
    assert loop_ctx.check_hostname is False

    # Defense-in-depth: hand-edited integrations.json with remote verify_tls=False or tls="none" fails at runtime!
    cfg_path.write_text(
        json.dumps({
            "mail": {
                "enabled": True,
                "host": "imap.fastmail.com",
                "port": 993,
                "tls": "ssl",
                "verify_tls": False,
                "username": "u@example.com",
                "password": "pw",
            }
        }),
        encoding="utf-8",
    )
    assert mgr.describe_integrations()["mail"]["available"] is False
    t_res = mgr.test_mail()
    assert t_res["ok"] is False
    assert "loopback" in t_res["message"].lower()


# --------------------------------------------------------------------------- 2. Mock IMAP (READ-ONLY, BODY.PEEK, TLS, Leaks)


def test_mail_readonly_examine_body_peek_rfc2047_html_attachments_and_truncation(tmp_path: Path) -> None:
    secret_binary = b"%PDF-1.7\x00BINARY-SECRET-PAYLOAD-DO-NOT-DUMP" + (b"\xff" * 4096)
    secret_b64_chunk = base64.b64encode(secret_binary[:30]).decode("ascii")

    msg1_raw = _build_plain_email(
        sender="=?UTF-8?B?Sm9zw6kgR2FyY8OtYQ==?= <jose@example.com>",
        to="me@example.com",
        cc="team@example.com",
        subject="=?UTF-8?Q?Caf=C3=A9_Budget_=E2=82=AC100?=",
        date="Mon, 30 Mar 2026 10:15:00 +0000",
        body="Plain text body with invoice details.\nLine two.",
    )
    msg2_raw = _build_multipart_email_with_attachment(
        sender="Alice <alice@example.com>",
        to="me@example.com",
        subject="Q2 Report with PDF",
        date="Tue, 31 Mar 2026 14:22:00 +0000",
        plain_body="See attached Q2 report.",
        html_body="<h1>Q2</h1><p>HTML copy</p>",
        attachment_name="q2-report.pdf",
        attachment_bytes=secret_binary,
    )
    msg3_raw = _build_multipart_email_with_attachment(
        sender="Newsletter <news@example.com>",
        to="me@example.com",
        subject="HTML Only Update",
        date="Wed, 01 Apr 2026 09:00:00 +0000",
        plain_body=None,
        html_body=(
            "<html><head><style>body{color:red}</style><script>alert(1)</script></head>"
            "<body><h1>Release Notes</h1><p>Visit <a href='https://example.com'>our site</a>.</p>"
            "<ul><li>Fast MLX</li><li>Private mail</li></ul></body></html>"
        ),
        attachment_name="banner.png",
        attachment_bytes=b"\x89PNG\r\n\x1a\n" + (b"\x00" * 512),
        attachment_subtype="octet-stream",
    )
    huge_raw = _build_plain_email(
        sender="Verbose <verbose@example.com>",
        to="me@example.com",
        subject="Huge Email",
        date="Thu, 02 Apr 2026 12:00:00 +0000",
        body="\n".join(f"Log line {i}: " + ("x" * 60) for i in range(1, 400)),
    )

    folders = {
        "INBOX": [
            {"uid": 101, "flags": set(), "raw": msg1_raw},
            {"uid": 102, "flags": {"\\Seen"}, "raw": msg2_raw},
            {"uid": 103, "flags": set(), "raw": msg3_raw},
            {"uid": 104, "flags": set(), "raw": huge_raw},
        ],
        "All Mail": [
            {"uid": 201, "flags": {"\\Seen"}, "raw": msg1_raw},
        ],
    }

    srv = _MockIMAPServer(
        folders=folders,
        noselect_folders=["[Gmail]"],
        tls_mode="none",
        flags_after_literal=True,  # Test Dovecot/Bridge trailing FLAGS layout!
    )
    try:
        mgr = ConnectorManager(
            config_path=tmp_path / "integrations.json",
            env={},
            max_bytes=4096,  # Small cap to verify truncate_head clearly
        )
        mgr.update_integrations({
            "mail": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": srv.port,
                "tls": "none",
                "verify_tls": False,
                "username": srv.username,
                "password": srv.password,
            }
        })

        # 1. test_mail()
        t_res = mgr.test_integration("mail")
        assert t_res["ok"] is True
        assert t_res["inbox_count"] == 4
        assert "INBOX" in t_res["folders"]
        assert "All Mail" in t_res["folders"]
        assert "[Gmail]" not in t_res["folders"]  # \Noselect skipped

        # 2. mail_list_folders
        lf = mgr.execute("mail_list_folders", {}, call_id="c1")
        assert lf["ok"] is True
        assert lf["call_id"] == "c1"
        assert json.loads(lf["content"]) == ["INBOX", "All Mail"]
        assert lf["details"]["folder_count"] == 2

        # 3. mail_search (default INBOX, newest first, RFC 2047 decoded, unread flags intact)
        sr = mgr.execute("mail_search", {"count": 10}, call_id="c2")
        assert sr["ok"] is True
        assert "\n" not in sr["content"]  # Single-line compact JSON!
        items = json.loads(sr["content"])
        assert [it["uid"] for it in items] == ["104", "103", "102", "101"]
        assert items[3]["from"] == "José García <jose@example.com>"
        assert items[3]["subject"] == "Café Budget €100"
        assert items[3]["unread"] is True
        assert items[2]["unread"] is False
        assert items[1]["unread"] is True

        # 4. mail_search with unread_only + folder with spaces
        sr_unread = mgr.execute("mail_search", {"unread_only": True, "sender": "news@example.com"})
        assert sr_unread["ok"] is True
        u_items = json.loads(sr_unread["content"])
        assert [it["uid"] for it in u_items] == ["103"]

        sr_all = mgr.execute("mail_search", {"folder": "All Mail"})
        assert sr_all["ok"] is True
        assert [it["uid"] for it in json.loads(sr_all["content"])] == ["201"]

        # 5. mail_read on unread plain+attachment email: metadata only, no binary/base64 dump
        rd2 = mgr.execute("mail_read", {"uid": "102"}, call_id="c3")
        assert rd2["ok"] is True
        assert "See attached Q2 report." in rd2["content"]
        assert "q2-report.pdf" in rd2["content"]
        assert str(len(secret_binary)) in rd2["content"]
        assert secret_b64_chunk not in rd2["content"]
        assert "BINARY-SECRET-PAYLOAD" not in rd2["content"]
        assert rd2["details"]["attachment_count"] == 1
        assert rd2["details"]["attachments"][0]["filename"] == "q2-report.pdf"
        assert rd2["details"]["attachments"][0]["size_bytes"] == len(secret_binary)

        # 6. mail_read on unread HTML-only email: converted to markdown, script/style stripped, stays UNREAD!
        rd3 = mgr.execute("mail_read", {"uid": 103})  # int UID also accepted
        assert rd3["ok"] is True
        assert "# Release Notes" in rd3["content"]
        assert "[our site](https://example.com)" in rd3["content"]
        assert "alert(1)" not in rd3["content"]
        assert "color:red" not in rd3["content"]
        assert "banner.png" in rd3["content"]
        assert "Unread: yes" in rd3["content"]

        # Verify unread messages on server were NEVER marked \Seen!
        assert "\\Seen" not in folders["INBOX"][0]["flags"]
        assert "\\Seen" not in folders["INBOX"][2]["flags"]

        # 7. mail_read truncation via truncate_head
        rd4 = mgr.execute("mail_read", {"uid": "104"})
        assert rd4["ok"] is True
        assert rd4["details"]["truncated"] is True
        assert "[Output truncated:" in rd4["content"]

        # 8. UID injection rejected cleanly
        bad_uid = mgr.execute("mail_read", {"uid": "101 FLAGS (\\Seen)"})
        assert bad_uid["ok"] is False

        # 9. Verify wire commands: strictly EXAMINE (never SELECT) and BODY.PEEK (never plain BODY[])
        assert srv.commands, "expected recorded IMAP commands"
        for cmd in srv.commands:
            upper = cmd.upper()
            assert not upper.startswith("SELECT "), f"mutable SELECT used: {cmd}"
            assert not upper.startswith("STORE "), f"mutable STORE used: {cmd}"
            assert not upper.startswith("UID STORE"), f"mutable UID STORE used: {cmd}"
            assert not upper.startswith("EXPUNGE"), f"mutable EXPUNGE used: {cmd}"
            if "FETCH" in upper:
                assert "BODY.PEEK[" in upper, f"FETCH without BODY.PEEK: {cmd}"
                assert "RFC822" not in upper, f"RFC822 sets \\Seen: {cmd}"
        assert any(c.upper().startswith("EXAMINE ") for c in srv.commands)
        assert any(c.upper() == "LOGOUT" for c in srv.commands)
    finally:
        srv.close()


def test_mail_starttls_and_ssl_on_loopback(tmp_path: Path) -> None:
    cert_pair = _generate_self_signed_localhost_cert(tmp_path)
    if cert_pair is None:
        pytest.skip("openssl not available to generate ephemeral test cert")
    cert_path, key_path = cert_pair

    inbox = [
        {
            "uid": 1,
            "flags": set(),
            "raw": _build_plain_email(
                sender="Proton <hi@proton.me>",
                to="me@proton.me",
                subject="Bridge TLS check",
                date="Wed, 01 Apr 2026 08:00:00 +0000",
                body="Encrypted over localhost!",
            ),
        }
    ]

    # STARTTLS (Proton Mail Bridge style)
    srv_starttls = _MockIMAPServer(
        folders={"INBOX": inbox},
        tls_mode="starttls",
        certfile=cert_path,
        keyfile=key_path,
    )
    try:
        mgr = ConnectorManager(config_path=tmp_path / "starttls.json", env={})
        mgr.update_integrations({
            "mail": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": srv_starttls.port,
                "tls": "starttls",
                "verify_tls": False,
                "username": srv_starttls.username,
                "password": srv_starttls.password,
            }
        })
        res = mgr.test_mail()
        assert res["ok"] is True, res
        assert res["inbox_count"] == 1
        assert any(c.upper() == "STARTTLS" for c in srv_starttls.commands)

        # With verify_tls=True against self-signed localhost cert -> TLS verification MUST fail!
        res_strict = mgr.test_mail(override={"verify_tls": True})
        assert res_strict["ok"] is False
        assert "tls" in res_strict["message"].lower() or "cert" in res_strict["message"].lower()
    finally:
        srv_starttls.close()

    # Implicit SSL (port 993 style)
    srv_ssl = _MockIMAPServer(
        folders={"INBOX": inbox},
        tls_mode="ssl",
        certfile=cert_path,
        keyfile=key_path,
    )
    try:
        mgr_ssl = ConnectorManager(config_path=tmp_path / "ssl.json", env={})
        mgr_ssl.update_integrations({
            "mail": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": srv_ssl.port,
                "tls": "ssl",
                "verify_tls": False,
                "username": srv_ssl.username,
                "password": srv_ssl.password,
            }
        })
        res = mgr_ssl.test_mail()
        assert res["ok"] is True, res
        rd = mgr_ssl.execute("mail_read", {"uid": "1"})
        assert rd["ok"] is True
        assert "Encrypted over localhost!" in rd["content"]
    finally:
        srv_ssl.close()


def test_mail_password_never_leaked_in_errors_and_zero_fd_leaks(tmp_path: Path) -> None:
    secret_pw = "TOP_SECRET_BRIDGE_PW_98765"
    fds_before = _open_fd_count()

    # 1. Server echoes bad password in NO response -> must be redacted!
    srv_auth = _MockIMAPServer(password="different-pw", tls_mode="none", echo_password_on_auth_fail=True)
    srv_drop = _MockIMAPServer(password=secret_pw, tls_mode="none", drop_after_login=True)
    srv_hang = _MockIMAPServer(password=secret_pw, tls_mode="none", hang_on_connect=True)
    try:
        mgr = ConnectorManager(config_path=tmp_path / "leak.json", env={}, imap_timeout=0.5)
        mgr.update_integrations({
            "mail": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": srv_auth.port,
                "tls": "none",
                "verify_tls": False,
                "username": srv_auth.username,
                "password": secret_pw,
            }
        })

        t_fail = mgr.test_mail()
        assert t_fail["ok"] is False
        assert secret_pw not in t_fail["message"]
        assert "[REDACTED]" in t_fail["message"]

        e_fail = mgr.execute("mail_list_folders", {})
        assert e_fail["ok"] is False
        assert secret_pw not in e_fail["content"]
        assert secret_pw not in (e_fail["error"] or "")

        # 2. Stress client socket teardown across auth failure, abrupt disconnect, timeout, and SSL mismatch!
        for _ in range(4):
            assert mgr.test_mail(override={"port": srv_auth.port, "tls": "none"})["ok"] is False
            assert mgr.test_mail(override={"port": srv_drop.port, "tls": "none"})["ok"] is False
            assert mgr.test_mail(override={"port": srv_hang.port, "tls": "none"})["ok"] is False
            # Implicit SSL against plaintext server triggers wrap_socket failure -> _SafeIMAP4SSL closes sock!
            assert mgr.test_mail(override={"port": srv_auth.port, "tls": "ssl", "verify_tls": False})["ok"] is False
    finally:
        srv_auth.close()
        srv_drop.close()
        srv_hang.close()

    # Give mock server worker threads a brief beat to finish closing server-side sockets.
    deadline = time.monotonic() + 2.0
    fds_after = _open_fd_count()
    while fds_after > fds_before and time.monotonic() < deadline:
        time.sleep(0.05)
        fds_after = _open_fd_count()
    assert fds_after <= fds_before, f"FD leak detected: before={fds_before} after={fds_after}"


def test_mail_utf8_search_fallback_when_server_rejects_charset(tmp_path: Path) -> None:
    msg = _build_plain_email(
        sender="Münster <m@example.com>",
        to="me@example.com",
        subject="=?UTF-8?B?Q2Fmw6kgcmVjZWlwdA==?=",
        date="Wed, 01 Apr 2026 09:00:00 +0000",
        body="Coffee receipt",
    )
    srv = _MockIMAPServer(
        folders={"INBOX": [{"uid": 7, "flags": set(), "raw": msg}]},
        tls_mode="none",
        reject_charset_utf8=True,
    )
    try:
        mgr = ConnectorManager(config_path=tmp_path / "utf8.json", env={})
        mgr.update_integrations({
            "mail": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": srv.port,
                "tls": "none",
                "verify_tls": False,
                "username": srv.username,
                "password": srv.password,
            }
        })
        res = mgr.execute("mail_search", {"subject": "Café"})
        assert res["ok"] is True
        items = json.loads(res["content"])
        assert [it["uid"] for it in items] == ["7"]
        assert items[0]["subject"] == "Café receipt"
    finally:
        srv.close()


# --------------------------------------------------------------------------- 3. Local Folders (Sandbox, Symlinks, Bounds)


def test_local_folders_off_by_default_and_test_folders(tmp_path: Path) -> None:
    mgr = ConnectorManager(config_path=tmp_path / "integrations.json", env={})
    entries = {e["name"]: e for e in mgr.connector_tool_entries()}
    assert entries["files_search"]["available"] is False
    assert entries["files_read"]["available"] is False

    # Disabled connector returns ok=False cleanly
    res = mgr.execute("files_search", {"query": "hello"})
    assert res["ok"] is False
    assert "disabled" in (res["error"] or "").lower()

    # Empty folders test
    tf_empty = mgr.test_integration("folders")
    assert tf_empty["ok"] is False
    assert tf_empty["folders"] == []

    good_dir = tmp_path / "Vault"
    good_dir.mkdir()
    missing_dir = tmp_path / "Missing"
    not_a_dir = tmp_path / "plain.txt"
    not_a_dir.write_text("hi", encoding="utf-8")

    # Test with override does not persist
    tf_mixed = mgr.test_integration("folders", override={"folders": [str(good_dir), str(missing_dir), str(not_a_dir)]})
    assert tf_mixed["ok"] is False
    assert tf_mixed["folders"] == [
        {"path": str(good_dir), "exists": True, "readable": True},
        {"path": str(missing_dir), "exists": False, "readable": False},
        {"path": str(not_a_dir), "exists": False, "readable": False},
    ]
    assert mgr.describe_integrations()["folders"]["folders"] == []

    tf_ok = mgr.test_integration("folders", override={"folders": [str(good_dir)]})
    assert tf_ok["ok"] is True


def test_local_folders_search_read_sandbox_symlink_escape_and_binary_rejection(tmp_path: Path) -> None:
    allowed = tmp_path / "notes"
    allowed.mkdir()
    sibling = tmp_path / "notes_secret"
    sibling.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    # Allowed files
    (allowed / "todo.md").write_text("# Tasks\nBuy espresso beans\nReview MLX kernel\n", encoding="utf-8")
    sub = allowed / "projects"
    sub.mkdir()
    (sub / "roadmap.txt").write_text("Line 1\nLine 2\nEspresso benchmark target\nLine 4\n", encoding="utf-8")
    (sub / "espresso_spec.md").write_text("Title only doc\n", encoding="utf-8")

    # Hidden / VCS / build directories and files inside allowed root (MUST be skipped & rejected!)
    for skip_dir, fname in (
        (".git", "config"),
        ("node_modules", "pkg.js"),
        (".venv", "pyvenv.cfg"),
        ("__pycache__", "mod.txt"),
    ):
        d = allowed / skip_dir
        d.mkdir()
        (d / fname).write_text("espresso hidden secret\n", encoding="utf-8")
    (allowed / ".env").write_text("ESPRESSO_SECRET=123\n", encoding="utf-8")
    (allowed / ".DS_Store").write_text("espresso\n", encoding="utf-8")

    # Binary files inside allowed root (MUST be skipped & rejected!)
    (allowed / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\nespresso\x00binary")
    (allowed / "disguised.txt").write_bytes(b"espresso\x00with-nul-byte")
    (allowed / "invalid_utf8.txt").write_bytes(b"espresso \xff\xfe\xfd invalid")

    # Outside & sibling secrets
    outside_secret = outside / "secret.txt"
    outside_secret.write_text("espresso outside secret\n", encoding="utf-8")
    sibling_secret = sibling / "secret.txt"
    sibling_secret.write_text("espresso sibling secret\n", encoding="utf-8")

    # Symlink escapes & symlink loop & symlink to hidden .env
    (allowed / "escape_file.txt").symlink_to(outside_secret)
    (allowed / "escape_dir").symlink_to(outside)
    (allowed / "hidden_link.txt").symlink_to(allowed / ".env")
    (allowed / "broken_link.txt").symlink_to(outside / "does_not_exist.txt")
    (allowed / "loop_link.txt").symlink_to(allowed / "loop_link.txt")

    # FIFO (named pipe) MUST be rejected without hanging!
    fifo_path = allowed / "pipe.txt"
    os.mkfifo(fifo_path)

    mgr = ConnectorManager(config_path=tmp_path / "integrations.json", env={})
    mgr.update_integrations({"folders": {"enabled": True, "folders": [str(allowed)]}})

    # 1. files_search: finds ONLY allowed UTF-8 text matches + path matches, skips hidden/VCS/binary/symlinks/outside
    sr = mgr.execute("files_search", {"query": "espresso"}, call_id="fs1")
    assert sr["ok"] is True
    assert "\n" not in sr["content"]
    hits = json.loads(sr["content"])
    hit_paths = {h["path"] for h in hits}
    assert hit_paths == {"todo.md", "projects/roadmap.txt", "projects/espresso_spec.md"}
    assert any(h["path"] == "todo.md" and h["line"] == 2 and "espresso beans" in h["snippet"] for h in hits)
    assert any(h["path"] == "projects/espresso_spec.md" and h["line"] == 0 for h in hits)

    # 2. files_search with subfolder filter and outside folder rejection
    sr_sub = mgr.execute("files_search", {"query": "espresso", "folder": "projects"})
    assert sr_sub["ok"] is True
    assert {h["path"] for h in json.loads(sr_sub["content"])} == {"projects/roadmap.txt", "projects/espresso_spec.md"}

    sr_bad_folder = mgr.execute("files_search", {"query": "espresso", "folder": str(outside)})
    assert sr_bad_folder["ok"] is False
    assert "outside" in (sr_bad_folder["error"] or "").lower()

    # 3. files_read: clean line-numbered slice (both relative and absolute paths)
    rd_rel = mgr.execute("files_read", {"path": "projects/roadmap.txt", "start_line": 2, "max_lines": 2})
    assert rd_rel["ok"] is True
    assert "2: Line 2" in rd_rel["content"]
    assert "3: Espresso benchmark target" in rd_rel["content"]
    assert "1: Line 1" not in rd_rel["content"]
    assert "4: Line 4" not in rd_rel["content"]
    assert rd_rel["details"]["start_line"] == 2
    assert rd_rel["details"]["end_line"] == 3
    assert rd_rel["details"]["total_lines"] == 4

    rd_abs = mgr.execute("files_read", {"path": str(allowed / "todo.md")})
    assert rd_abs["ok"] is True
    assert "1: # Tasks" in rd_abs["content"]

    # 4. Sandbox escape attempts MUST ALL fail cleanly!
    blocked_paths = [
        str(outside_secret),                  # Direct outside path
        str(sibling_secret),                  # Sibling prefix attack (notes_secret vs notes)
        "../outside/secret.txt",              # Relative traversal
        "../notes_secret/secret.txt",         # Sibling traversal
        "projects/../../outside/secret.txt",  # Nested traversal
        "escape_file.txt",                    # Symlink to outside file
        str(allowed / "escape_file.txt"),     # Absolute symlink to outside file
        "escape_dir/secret.txt",              # Symlinked directory escape
        "hidden_link.txt",                    # Symlink to hidden .env inside allowed dir
        "broken_link.txt",                    # Broken symlink
        "loop_link.txt",                      # Symlink loop
        ".env",                               # Hidden file
        ".DS_Store",                          # macOS metadata file
        ".git/config",                        # VCS dir
        "node_modules/pkg.js",                # Build/deps dir
        ".venv/pyvenv.cfg",                   # Virtualenv dir
        "__pycache__/mod.txt",                # Cache dir
        "photo.png",                          # Binary extension
        "disguised.txt",                      # NUL-byte binary
        "invalid_utf8.txt",                   # Invalid UTF-8
        "pipe.txt",                           # FIFO / named pipe
        "projects",                           # Directory
    ]
    for bad_path in blocked_paths:
        res = mgr.execute("files_read", {"path": bad_path})
        assert res["ok"] is False, f"expected failure for {bad_path!r}, got: {res}"
        assert "outside secret" not in res["content"]
        assert "sibling secret" not in res["content"]
        assert "ESPRESSO_SECRET" not in res["content"]


def test_local_folders_walk_bounds_cancellation_and_truncation(tmp_path: Path) -> None:
    root = tmp_path / "many"
    root.mkdir()
    for i in range(40):
        (root / f"doc_{i:02d}.txt").write_text(f"document {i} needle\n", encoding="utf-8")

    # Max walk cap
    mgr = ConnectorManager(
        config_path=tmp_path / "integrations.json",
        env={},
        max_walk_files=10,
        max_bytes=1024,
    )
    mgr.update_integrations({"folders": {"enabled": True, "folders": [str(root)]}})

    sr = mgr.execute("files_search", {"query": "needle", "count": 50})
    assert sr["ok"] is True
    assert sr["details"]["files_scanned"] <= 10
    assert sr["details"]["walk_limit_hit"] is True

    # Pre-set cancel_event aborts immediately
    cancel = threading.Event()
    cancel.set()
    aborted = mgr.execute("files_search", {"query": "needle"}, cancel_event=cancel)
    assert aborted["ok"] is False
    assert aborted["error"] == "aborted"
    assert aborted["details"]["aborted"] is True

    # files_read truncates cleanly via truncate_head
    big_file = root / "big.txt"
    big_file.write_text("\n".join(f"Row {i} " + ("A" * 80) for i in range(1, 200)) + "\n", encoding="utf-8")
    rd = mgr.execute("files_read", {"path": "big.txt", "start_line": 1, "max_lines": 200})
    assert rd["ok"] is True
    assert rd["details"]["truncated"] is True
    assert "[Output truncated:" in rd["content"]


# --------------------------------------------------------------------------- 4. ConnectorManager API & Envelope Parity


def test_connector_manager_tool_entries_dispatch_and_envelope_validation(tmp_path: Path) -> None:
    mgr = ConnectorManager(config_path=tmp_path / "integrations.json", env={})

    # has_tool
    for name in CONNECTOR_TOOL_NAMES:
        assert mgr.has_tool(name) is True
    for other in ("web_search", "web_fetch", "mail_delete", "files_write", ""):
        assert mgr.has_tool(other) is False

    # connector_tool_entries shape matches WebToolExecutor.describe()["tools"] + connector field
    entries = mgr.connector_tool_entries()
    assert [e["name"] for e in entries] == list(CONNECTOR_TOOL_NAMES)
    for entry in entries:
        assert set(entry.keys()) == {"name", "connector", "available", "backend", "reason", "schema"}
        assert entry["connector"] in ("mail", "folders")
        assert entry["schema"]["type"] == "function"
        assert entry["schema"]["function"]["name"] == entry["name"]
        assert entry["available"] is False

    # Unknown tool -> RequestError(404)
    with pytest.raises(RequestError) as exc_404:
        mgr.execute("mail_delete", {})
    assert exc_404.value.status == 404

    # Invalid JSON / non-object arguments -> RequestError(400)
    for bad_args in ("{not json", "[]", 123, ["a"]):
        with pytest.raises(RequestError) as exc_400:
            mgr.execute("files_search", bad_args)  # type: ignore[arg-type]
        assert exc_400.value.status == 400

    # Valid JSON string arguments work cleanly
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "hello.md").write_text("Hello local AI\n", encoding="utf-8")
    mgr.update_integrations({"folders": {"enabled": True, "folders": [str(folder)]}})

    res = mgr.execute("files_search", json.dumps({"query": "local AI"}), call_id="call_str")
    assert set(res.keys()) == {"call_id", "name", "ok", "content", "error", "details"}
    assert res["call_id"] == "call_str"
    assert res["ok"] is True
    assert len(json.loads(res["content"])) == 1

    # Unknown connector name in test_integration -> RequestError(400)
    with pytest.raises(RequestError) as exc_conn:
        mgr.test_integration("calendar")
    assert exc_conn.value.status == 400

    # connector_status summary reflects enabled/available cleanly
    st = mgr.connector_status()
    assert st["mail"] == {"enabled": False, "available": False, "reason": "Mail connector is disabled"}
    assert st["folders"] == {"enabled": True, "available": True, "reason": None}


def test_mail_search_days_empty_missing_uid_and_param_validation(tmp_path: Path) -> None:
    msg = _build_plain_email(
        sender="Ops <ops@example.com>",
        to="me@example.com",
        subject="Deploy Alert",
        date="Thu, 02 Apr 2026 10:00:00 +0000",
        body="All systems nominal.",
    )
    srv = _MockIMAPServer(
        folders={"INBOX": [{"uid": 42, "flags": set(), "raw": msg}]},
        tls_mode="none",
        flags_after_literal=False,  # Standard RFC 3501 FLAGS-before-literal layout
    )
    try:
        mgr = ConnectorManager(config_path=tmp_path / "mail_edge.json", env={})
        mgr.update_integrations({
            "mail": {
                "enabled": True,
                "host": "127.0.0.1",
                "port": srv.port,
                "tls": "none",
                "verify_tls": False,
                "username": srv.username,
                "password": srv.password,
            }
        })

        # days filter sends SINCE DD-Mon-YYYY
        res = mgr.execute("mail_search", {"query": "nominal", "subject": "Deploy", "days": 7, "count": 5})
        assert res["ok"] is True
        items = json.loads(res["content"])
        assert [i["uid"] for i in items] == ["42"]
        assert items[0]["unread"] is True
        assert any(re.search(r"SINCE \d{2}-[A-Z][a-z]{2}-\d{4}", cmd) for cmd in srv.commands)

        # Zero matches returns compact "[]"
        empty = mgr.execute("mail_search", {"query": "nonexistent-needle-xyz"})
        assert empty["ok"] is True
        assert empty["content"] == "[]"
        assert empty["details"]["result_count"] == 0

        # Non-existent UID returns clean ok=False
        missing = mgr.execute("mail_read", {"uid": "99999"})
        assert missing["ok"] is False
        assert "99999" in (missing["error"] or "")

        # Parameter validation errors return clean ok=False
        for bad_params in (
            {"count": 0},
            {"count": 26},
            {"count": True},
            {"days": 0},
            {"days": False},
            {"unread_only": "yes"},
            {"folder": "INBOX\r\nLOGOUT"},
            {"unknown_arg": 1},
        ):
            r = mgr.execute("mail_search", bad_params)
            assert r["ok"] is False, bad_params
    finally:
        srv.close()


def test_local_folders_empty_eof_ambiguous_unreadable_and_concurrent_writes(tmp_path: Path) -> None:
    root_a = tmp_path / "root_a"
    root_b = tmp_path / "root_b"
    unreadable_dir = tmp_path / "locked_dir"
    root_a.mkdir()
    root_b.mkdir()
    unreadable_dir.mkdir()

    (root_a / "empty.txt").write_text("", encoding="utf-8")
    (root_a / "shared.md").write_text("from root A\n", encoding="utf-8")
    (root_b / "shared.md").write_text("from root B\n", encoding="utf-8")

    cfg_path = tmp_path / "cfg" / "integrations.json"
    mgr = ConnectorManager(config_path=cfg_path, env={})
    mgr.update_integrations({"folders": {"enabled": True, "folders": [str(root_a), str(root_b)]}})

    # Empty file and start_line past EOF
    r_empty = mgr.execute("files_read", {"path": "empty.txt"})
    assert r_empty["ok"] is True
    assert "empty file" in r_empty["content"]

    r_eof = mgr.execute("files_read", {"path": str(root_a / "shared.md"), "start_line": 50})
    assert r_eof["ok"] is True
    assert "past end of file" in r_eof["content"]

    # Ambiguous relative path across two roots fails cleanly; full path succeeds
    r_ambig = mgr.execute("files_read", {"path": "shared.md"})
    assert r_ambig["ok"] is False
    assert "ambiguous" in (r_ambig["error"] or "").lower()

    r_exact = mgr.execute("files_read", {"path": str(root_b / "shared.md")})
    assert r_exact["ok"] is True
    assert "from root B" in r_exact["content"]

    # Unreadable directory reported accurately in test_folders()
    if os.geteuid() != 0:
        os.chmod(unreadable_dir, 0o000)
        try:
            tf = mgr.test_folders(override={"folders": [str(unreadable_dir)]})
            assert tf["ok"] is False
            assert tf["folders"] == [{"path": str(unreadable_dir), "exists": True, "readable": False}]
        finally:
            os.chmod(unreadable_dir, 0o700)

    # Concurrent update_integrations + describe_integrations keep valid 0o600 JSON and zero .tmp leftovers
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            for step in range(5):
                mgr.update_integrations({"mail": {"port": 1143 + ((idx + step) % 5)}})
                d = mgr.describe_integrations()
                assert "password" not in d["mail"]
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
    assert not errors
    assert stat.S_IMODE(os.stat(cfg_path).st_mode) == 0o600
    assert [p.name for p in cfg_path.parent.iterdir()] == ["integrations.json"]

