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


def test_incremental_sync_prefix_truncate_and_capacity_growth():
    passage_a = list(range(100, 160))
    passage_b = list(range(300, 340))
    prompt1 = passage_a + [999] + passage_b
    lookup = PromptLookup(prompt1, 32)
    assert len(lookup) == len(prompt1)

    # Incremental append reuses the existing index and finds matches across old + new suffix.
    prompt2 = prompt1 + [888] + passage_a[:12]
    lookup.sync_prefix(prompt2, len(prompt1), 32)
    assert len(lookup) == len(prompt2)
    assert lookup.propose(5) == passage_a[12:17]

    # Truncate back to a checkpoint before passage_b and branch with new tokens:
    # stale tail matches from passage_b must disappear cleanly without false proposals.
    cut = len(passage_a) + 1
    branch = prompt1[:cut] + [777] + passage_b[:12]
    lookup.sync_prefix(branch, cut, 32)
    assert len(lookup) == len(branch)
    assert lookup.propose(5) == []
    # Matches strictly inside the retained prefix remain valid.
    lookup.push([666] + passage_a[:12])
    assert lookup.propose(4) == passage_a[12:16]

    # Growing past the initial power-of-two table bucket expands and re-indexes cleanly.
    small = PromptLookup(list(range(20)), 8)
    orig_size = len(small._positions)
    big_suffix = list(range(20, 4000)) + list(range(20, 32))
    small.sync_prefix(list(range(20)) + big_suffix, 20, 64)
    assert len(small._positions) > orig_size
    assert small.propose(6) == list(range(32, 38))
