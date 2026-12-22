"""Exercise `lamq6` CLI and server with native MTP fixtures on Apple Silicon MLX."""

from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from http.client import HTTPConnection
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from runtime_mlx import cli as lamq
from runtime_mlx import server
from runtime_mlx.qwen4.codec import QWEN4_MTP_REPO
from tests.qwen4.test_qwen4_table_cli import mlx_qwen4_pack  # noqa: F401


@pytest.fixture(scope="module")
def native_pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("public-mtp")
    with ZipFile(Path(__file__).resolve().parents[1] / "fixtures" / "qwen4_mtp" / "rtr3.zip") as bundle:
        bundle.extractall(root)
    return root / "rtr3"


@pytest.fixture
def hub_bundle(mlx_qwen4_pack, monkeypatch):
    """Replace remote Hub transport with the synthetic MLX native MTP bundle."""
    _, mtp_dir, _ = mlx_qwen4_pack
    files = [p.name for p in mtp_dir.iterdir()]
    listing = [SimpleNamespace(rfilename=name, lfs=None) for name in files]
    monkeypatch.setattr(
        "huggingface_hub.HfApi.model_info",
        lambda *a, **kw: SimpleNamespace(sha="test-revision", siblings=listing),
    )
    requested = []

    def download(repo_id, *, allow_patterns=None, **_kw):
        assert repo_id == QWEN4_MTP_REPO
        if allow_patterns is not None:
            assert all(any(fnmatch(name, p) for p in allow_patterns) for name in files)
        requested.append(repo_id)
        return str(mtp_dir)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    return requested


def test_mtp_info(native_pack, capsys):
    manifest = json.loads((native_pack / "manifest.json").read_text())
    assert lamq.main(["info", str(native_pack)]) == 0
    info = json.loads(capsys.readouterr().out)
    for key in ("format", "base_model", "mtp_revision", "tier", "sha256", "weight_bytes", "serialized_bytes"):
        assert info[key] == manifest[key]


@pytest.mark.parametrize("command", ["generate", "serve", "benchmark"])
def test_mtp_alias_and_width_parser(command):
    parser = lamq.build_parser()
    extra = ["--tokens", "42"] if command == "benchmark" else []
    for choice, expected in (
        (["--mtp"], "mtp"),
        (["--drafter", "mtp"], "mtp"),
        (["--drafter", "auto"], "auto"),
        (["--drafter", QWEN4_MTP_REPO], QWEN4_MTP_REPO),
    ):
        base = [command, "model", *extra, *choice]
        assert parser.parse_args(base).drafter == expected
        assert parser.parse_args(base).draft_block_size is None
        for flag in ("--draft-block-size", "--draft-steps"):
            assert parser.parse_args([*base, flag, "1"]).draft_block_size == 1
    with pytest.raises(SystemExit):
        parser.parse_args([command, "model", *extra, "--mtp", "--drafter", "another/bundle"])
    assert parser.parse_args([command, "model", *extra, "--no-mtp"]).drafter is False
    with pytest.raises(SystemExit):
        parser.parse_args([command, "model", *extra, "--mtp", "--no-mtp"])


def test_public_drafter_dispatch(mlx_qwen4_pack):
    from runtime_mlx import Runtime

    target, mtp_dir, table = mlx_qwen4_pack
    rt = Runtime.load(target, drafter=mtp_dir, ple_table=table)
    try:
        assert (rt.drafter.needs_wide_hidden, rt.drafter.default_draft_steps) == (True, 3)
    finally:
        rt.model.close()


def test_generate_and_serve_mtp(mlx_qwen4_pack, hub_bundle, monkeypatch, capsys):
    from runtime_mlx import qwen4

    target, _, table = mlx_qwen4_pack
    calls = []
    real_stream = qwen4.stream_qwen4

    def observe(*args, **kwargs):
        drafter = kwargs.get("drafter")
        if drafter is not None:
            calls.append((drafter.needs_wide_hidden, kwargs["draft_steps"]))
        yield from real_stream(*args, **kwargs)

    monkeypatch.setattr(qwen4, "stream_qwen4", observe)
    options = [str(target), "--ple-table", str(table)]
    generate = ["generate", *options, "--raw", "-p", "42", "--json", "--max-tokens", "8", "--temp", "0"]
    assert lamq.main(generate) == 0
    expected = json.loads(capsys.readouterr().out)
    assert lamq.main([*generate, "--drafter", "mtp", "--draft-steps", "1"]) == 0
    actual = json.loads(capsys.readouterr().out)
    assert actual["text"] == expected["text"] and actual["generation_tokens"] == expected["generation_tokens"]

    def complete(port, http_server):
        import time

        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                conn = HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    resp.read()
                    if resp.status == 200:
                        break
                finally:
                    conn.close()
                time.sleep(0.02)

            connection = HTTPConnection("127.0.0.1", port, timeout=30)
            try:
                request = {"messages": [{"role": "user", "content": "42"}], "max_tokens": 8, "temperature": 0}
                connection.request("POST", "/v1/chat/completions", json.dumps(request), {"Content-Type": "application/json"})
                reply = connection.getresponse()
                body = json.load(reply)
                assert reply.status == 200, body
                assert body["usage"]["completion_tokens"] == expected["generation_tokens"]
            finally:
                connection.close()
        finally:
            http_server.shutdown()

    real_serve_forever = server.BoundedHTTPServer.serve_forever

    def serve_one(http_server):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(complete, http_server.server_port, http_server)
            real_serve_forever(http_server)
            future.result(timeout=30)

    monkeypatch.delenv("LAMQ_API_KEY", raising=False)
    monkeypatch.setattr(server.BoundedHTTPServer, "serve_forever", serve_one)
    assert lamq.main(["serve", *options, "--mtp", "--draft-block-size", "5", "--port", "0", "--context", "24", "--no-warmup"]) == 0
    assert calls == [(True, 1), (True, 5)]
    assert hub_bundle == [QWEN4_MTP_REPO, QWEN4_MTP_REPO]
