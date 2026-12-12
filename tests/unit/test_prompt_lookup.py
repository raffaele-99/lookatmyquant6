"""Exact suffix matches for speculative text generation."""
from runtime_mlx.common.prompt_lookup import PromptLookup


def test_lookup_in_prompt_and_generated_text():
    passage = list(range(30, 94))
    lookup = PromptLookup(passage + [100] + passage[:11], 90)
    assert lookup.propose(3) == []
    lookup.push(passage[11:12])
    assert lookup.propose(3) == passage[12:15]
    lookup.push(passage[12:16])
    assert lookup.propose(7) == passage[16:23]
    extra = list(range(300, 341))
    lookup.push(extra + [17] + extra[:12])
    assert lookup.propose(3) == extra[12:15]


def test_overlapping_match_backoff_and_budget():
    lookup = PromptLookup([12, 13] * 7, 20)
    assert lookup.propose(7) == [12, 13, 12, 13, 12, 13, 12]
    lookup.reject()
    for _ in range(4):
        lookup.push([12, 13])
        assert lookup.propose(3) == []
    assert lookup.propose(1) == [12]
    assert lookup.propose(0) == []


def test_hash_collision_never_substitutes_an_unrelated_suffix():
    lookup = PromptLookup([], 40)
    lookup._mask = 0
    lookup.push(list(range(40)))
    assert lookup.propose(7) == []


def test_full_window_near_the_end_of_the_prompt():
    prompt = list(range(262080))
    lookup = PromptLookup(prompt, 64)
    lookup.push(prompt[-32:-20])
    assert lookup.propose(7) == prompt[-20:-13]
    assert len(lookup._positions) * lookup._positions.itemsize <= 2 << 20
