"""Streaming output must match a single decode, including split UTF-8 sequences."""
from types import SimpleNamespace

import pytest

from runtime_mlx.runtime import _IncrementalDecoder


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_incremental_byte_level_utf8(width):
    from tokenizers import Tokenizer, decoders, models

    # Byte-level tokens for a space and the two separate bytes of é.
    backend = Tokenizer(models.WordLevel({"a": 0, "Ġ": 1, "Ã": 2, "©": 3, "<end>": 4}))
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(["<end>"])
    tokenizer = SimpleNamespace(backend_tokenizer=backend, clean_up_tokenization_spaces=False)
    decoder = _IncrementalDecoder(tokenizer)
    ids = [0, 1, 2, 3, 4] * 20 + [2]
    parts = [decoder.push(ids[i:i + width]) for i in range(0, len(ids), width)]
    assert "\ufffd" not in "".join(parts)
    assert "".join(parts) + decoder.finalize() == "a é" * 20 + "\ufffd"
    assert not decoder._tokens
    assert decoder.finalize() == ""


def test_other_tokenizers_keep_their_decode_semantics():
    calls = []

    def decode(token_ids, skip_special_tokens):
        assert skip_special_tokens
        calls.append(list(token_ids))
        return " ".join(map(str, token_ids))

    decoder = _IncrementalDecoder(SimpleNamespace(decode=decode))
    assert decoder.push([1]) == "1"
    assert decoder.push([2, 3]) == " 2 3"
    assert decoder.finalize() == ""
    assert calls == [[1], [1, 2, 3]]
