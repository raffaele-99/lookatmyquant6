"""Raw-token and chat MLX benchmarks and option validation through `lamq6`."""

import json

import pytest

from runtime_mlx import cli as lamq
from tests.qwen4.test_qwen4_table_cli import mlx_qwen4_pack  # noqa: F401


@pytest.mark.parametrize("prompt_args", [["--prompt", "42"], ["--tokens", "42"]])
def test_mlx_benchmark_streams_exact_ids_and_timings(mlx_qwen4_pack, prompt_args, tmp_path, monkeypatch, capsys):
    from runtime_mlx import qwen4

    model_dir, _, table = mlx_qwen4_pack
    streamed_ids = []
    real_stream = qwen4.stream_qwen4

    def observe(model, ids, **kwargs):
        assert model.ple_reader.dir == table
        assert ids == [42] and kwargs["prefill_chunk"] == 2
        for chunk in real_stream(model, ids, **kwargs):
            streamed_ids.extend(chunk)
            yield chunk

    monkeypatch.setattr(qwen4, "stream_qwen4", observe)
    output = tmp_path / "result.json"
    assert (
        lamq.main(
            [
                "benchmark",
                str(model_dir),
                *prompt_args,
                "--ple-table",
                str(table),
                "--max-tokens",
                "3",
                "--prefill-chunk",
                "2",
                "--json",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["engine"] == "mlx" and report["prompt_tokens"] == [42]
    assert report["generated_tokens"] == streamed_ids and len(streamed_ids) == 3
    assert report["text"] == " ".join(map(str, streamed_ids))
    for metric in ("load_seconds", "prefill_seconds", "time_to_first_token_seconds", "decode_tokens_per_second"):
        assert report[metric] > 0


def test_mlx_benchmark_reports_generated_stop_token(mlx_qwen4_pack, tmp_path, capsys):
    model_dir, _, table = mlx_qwen4_pack
    for file in model_dir.iterdir():
        if file.name != "generation_config.json":
            (tmp_path / file.name).symlink_to(file)
    # Every possible first token ends this run, regardless of hardware.
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": list(range(256))}))
    assert (
        lamq.main(
            ["benchmark", str(tmp_path), "--tokens", "42", "--ple-table", str(table), "--max-tokens", "8"]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert len(report["generated_tokens"]) == 1
    assert report["time_to_first_token_seconds"] > 0 and report["decode_tokens_per_second"] is None


@pytest.mark.parametrize(
    "command,flags",
    [
        (["chat", "model"], ["--device", "cuda"]),
        (["benchmark", "model", "--tokens", "42"], ["--device", "cuda"]),
        (["benchmark", "model", "--tokens", "42"], ["--seed", str(1 << 64)]),
        (["benchmark", "model", "--tokens", "42"], ["--draft-block-size", "0"]),
        (["benchmark", "model", "--tokens", "42"], ["--codec", "latin"]),
    ],
)
def test_rejects_unsupported_options(command, flags, capsys):
    with pytest.raises(SystemExit) as exc:
        lamq.main([*command, *flags])
    assert exc.value.code == 2 and capsys.readouterr().err.strip()
