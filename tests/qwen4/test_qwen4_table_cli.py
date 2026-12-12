"""Public Qwen4 MLX fact-table selection and metadata-only inspection."""

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from safetensors.numpy import save_file

from runtime_mlx import cli as lamq
from runtime_mlx import server as mlx_server
from runtime_mlx.qwen4.codec import QWEN4_FULL_TABLE_REPO
from tests.qwen4.test_qwen4_mlx_e2e import _build_synthetic_qwen4_and_mtp


def write_json(path, data):
    path.write_text(json.dumps(data))


COMMANDS = [
    (lamq.main, ["generate", "-p", "hi"]),
    (lamq.main, ["chat"]),
    (lamq.main, ["serve", "--port", "0"]),
    (lamq.main, ["benchmark", "--prompt", "hi"]),
    (mlx_server.main, ["--port", "0"]),
]


@pytest.mark.parametrize("main,command", COMMANDS)
def test_conflicting_flags_are_a_parser_error(main, command, capsys):
    for flags in (
        ["--full-table", "--ple-table", "another/table"],
        ["--ple-table", "another/table", "--full-table"],
    ):
        with pytest.raises(SystemExit) as exc:
            main([*command, "model", *flags])
        assert exc.value.code == 2
        message = capsys.readouterr().err
        assert "--ple-table" in message and "--full-table" in message
        assert "not allowed" in message


@pytest.mark.parametrize("main,command", COMMANDS)
@pytest.mark.parametrize(
    "flag,expected",
    [
        (["--ple-table", "some/table"], "some/table"),
        (["--full-table"], QWEN4_FULL_TABLE_REPO),
    ],
)
def test_command_forwards_options_to_backend(main, command, flag, expected, tmp_path, monkeypatch, capsys):
    pytest.importorskip("mlx.core")
    write_json(tmp_path / "manifest.json", {"format": "qwen4-packed-1-split"})
    load = Mock(side_effect=ValueError("Unknown router mode 'missing'; available: stock, fast"))
    monkeypatch.setattr("runtime_mlx.Runtime.load", load)
    try:
        code = main([*command, str(tmp_path), "--router-mode", "missing", "--ple-ram-mb", "8", *flag])
    except SystemExit as exc:
        code = exc.code
    assert code == 2
    assert "Unknown router mode 'missing'; available: stock, fast" in capsys.readouterr().err
    load.assert_called_once()
    kw = load.call_args.kwargs
    assert (kw["ple_table"], kw["router_mode"], kw["ple_ram_mb"]) == (expected, "missing", 8.0)


def info(main, path, capsys):
    assert main(["info", str(path)]) == 0
    return json.loads(capsys.readouterr().out)


def test_local_info_table_selection_and_sizes(tmp_path, capsys, monkeypatch):
    def no_download(*args, **kwargs):
        pytest.fail("Inspecting a local pack must never fetch its declared fact table")

    monkeypatch.setattr("huggingface_hub.snapshot_download", no_download)
    write_json(
        tmp_path / "manifest.json",
        {
            "format": "qwen4-packed-1",
            "gpu_weight_bytes": 6_000_000_000,
            "ple_gb": 6.88,
            "ple_table_repo": "external/full-table",
        },
    )
    write_json(tmp_path / "ple_ngram_meta.json", {"format": "v2"})
    got = info(lamq.main, tmp_path, capsys)
    assert got["format"] == "qwen4-packed-1" and got["ram_weights_gb"] == 6
    assert got["ple_table_mode"] == "full 16-bit BF16 (external)"
    assert got["ple_table_repo"] == "external/full-table" and got["ple_gb"] is None
    (tmp_path / "ple_ngram.bin").write_bytes(b"data")
    got = info(lamq.main, tmp_path, capsys)
    assert got["ple_table_mode"] == "compact compressed (local)" and got["ple_gb"] == 6.88

    (tmp_path / "ple_ngram.bin").unlink()
    write_json(tmp_path / "ple_ngram_meta.json", {"format": "bf16_sharded", "shards": ["part.bin"]})
    (tmp_path / "part.bin").write_bytes(b"\x00" * 256)
    got = info(lamq.main, tmp_path, capsys)
    assert got["ple_table_mode"] == "full 16-bit BF16 (local)" and got["ple_gb"] == 256 / 1e9


@pytest.mark.parametrize("with_manifest", [False, True])
def test_split_info_checks_steering_header(with_manifest, tmp_path, capsys):
    if with_manifest:
        write_json(tmp_path / "manifest.json", {"format": "qwen4-packed-1-split", "router_modes": ["stock"]})
    steering = tmp_path / "steering.safetensors"
    save_file({f"split.routers.{m}.layer_00": np.ones(2, np.float32) for m in ("fast", "stock", "balanced")}, steering)
    (tmp_path / "layer_00_cold.bin").write_bytes(b"cold")
    (tmp_path / "layer_00_packed.safetensors").write_bytes(b"hot")
    (tmp_path / "embed_packed.safetensors").write_bytes(b"streamed embedding")
    got = info(lamq.main, tmp_path, capsys)
    assert got["format"] == "qwen4-packed-1-split"
    assert got["ram_weights_gb"] == (steering.stat().st_size + 3) / 1e9
    assert got["cold_experts_gb"] == 4 / 1e9
    assert sorted(got["router_modes"]) == ["balanced", "fast", "stock"]
    assert got["ple_table_mode"] == "none"


def test_hub_info_reads_only_model_metadata(tmp_path, capsys, monkeypatch):
    write_json(tmp_path / "manifest.json", {"format": "qwen4-packed-1-split", "ple_table_repo": "external/table"})
    files = {"steering.safetensors": 2_000, "layer_00_cold.bin": 8_000_000_000}
    api = Mock()
    api.model_info.return_value.siblings = [SimpleNamespace(rfilename=k, size=v) for k, v in files.items()]
    api.parse_safetensors_file_metadata.return_value.tensors = {"split.routers.balanced.layer_00": object()}
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: api)
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    got = info(lamq.main, "example/model", capsys)
    download.assert_called_once()
    kw = download.call_args.kwargs
    assert kw["repo_id"] == "example/model"
    assert set(kw["allow_patterns"]) == {"manifest.json", "config.json", "ple_ngram_meta.json"}
    api.parse_safetensors_file_metadata.assert_called_once_with(
        "example/model", "steering.safetensors", revision=tmp_path.name
    )
    assert got["cold_experts_gb"] == 8 and got["router_modes"] == ["balanced"]
    assert got["ple_table_repo"] == "external/table" and got["ple_table_mode"] == "full 16-bit BF16 (external)"


@pytest.fixture(scope="module")
def mlx_qwen4_pack(tmp_path_factory):
    """Build a pure-MLX synthetic Qwen4 target + native MTP drafter + external PLE table (zero PyTorch)."""
    pytest.importorskip("mlx.core")
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("public-qwen4-mlx")
    target_dir, mtp_dir = _build_synthetic_qwen4_and_mtp(root)
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(256)}, unk_token="0"))
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="0", eos_token="255")
    hf_tokenizer.chat_template = "{{ messages[-1]['content'] }}"
    hf_tokenizer.save_pretrained(target_dir)

    ple_meta = json.loads((target_dir / "ple_ngram_meta.json").read_text())
    table = root / "external_ple"
    table.mkdir()
    (table / "rows.bin").write_bytes(bytes(ple_meta["total_bytes"]))
    write_json(
        table / "ple_ngram_meta.json",
        {
            "format": "bf16_sharded",
            "dtype": "bfloat16",
            "num_rows": ple_meta["num_rows"],
            "dim": ple_meta["dim"],
            "rows_per_shard": ple_meta["num_rows"],
            "shards": ["rows.bin"],
            "total_bytes": ple_meta["total_bytes"],
        },
    )
    return target_dir, mtp_dir, table


@pytest.mark.parametrize("entry", ["load", "runtime", "runtime-with-drafter"])
def test_mlx_public_load_selects_external_table(entry, mlx_qwen4_pack):
    from runtime_mlx import Runtime, load

    target, mtp_dir, table = mlx_qwen4_pack
    if entry == "load":
        model, _ = load(target, ple_table=table)
    else:
        rt = Runtime.load(target, drafter=mtp_dir if entry == "runtime-with-drafter" else None, ple_table=table)
        model = rt.model
    try:
        assert model.ple_reader.dir == table
    finally:
        model.close()


def test_generate_full_table_and_offline_error(mlx_qwen4_pack, monkeypatch, capsys):
    target, _, table = mlx_qwen4_pack
    download = Mock(return_value=str(table))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    args = ["generate", str(target), "-p", "42", "--raw", "--max-tokens", "1", "--json"]
    assert lamq.main([*args, "--full-table"]) == 0
    assert json.loads(capsys.readouterr().out)["generation_tokens"] == 1
    download.assert_called_once_with(QWEN4_FULL_TABLE_REPO)

    download.reset_mock()
    download.side_effect = OSError("offline")
    with pytest.raises(SystemExit) as missing_table:
        lamq.main([*args, "--full-table"])
    assert missing_table.value.code == 2
    error = capsys.readouterr().err
    assert QWEN4_FULL_TABLE_REPO in error and "local cache" in error and "Traceback" not in error


def test_standalone_server_generates_with_selected_table(mlx_qwen4_pack, monkeypatch):
    target, _, table = mlx_qwen4_pack
    download = Mock(return_value=str(table))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.delenv("LAMQ_API_KEY", raising=False)

    def complete(port, srv):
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

            client = HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                body = {"messages": [{"role": "user", "content": "42"}], "max_tokens": 1}
                client.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                response = client.getresponse()
                result = json.loads(response.read())
                assert response.status == 200, result
                assert result["usage"]["completion_tokens"] == 1
            finally:
                client.close()
        finally:
            srv.shutdown()

    real_serve_forever = mlx_server.BoundedHTTPServer.serve_forever

    def serve_one(srv):
        with ThreadPoolExecutor(max_workers=1) as clients:
            request = clients.submit(complete, srv.server_port, srv)
            real_serve_forever(srv)
            request.result(timeout=15)

    monkeypatch.setattr(mlx_server.BoundedHTTPServer, "serve_forever", serve_one)
    assert mlx_server.main([str(target), "--full-table", "--context", "16", "--port", "0", "--no-warmup"]) == 0
    download.assert_called_once_with(QWEN4_FULL_TABLE_REPO)
