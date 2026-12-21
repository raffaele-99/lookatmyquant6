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


def test_short_suffix_lookup_confirm_backoff_and_memory_cap():
    passage = list(range(100, 140))
    # 6-token suffix match (no 12-token match)
    lookup = PromptLookup(passage + [999] + passage[:6], 64)
    assert lookup.propose(5) == []
    assert lookup.propose_short(5) == passage[6:11]
    assert lookup.last_short_match_len == 6

    # Rejecting a short probe backs off only short probes (2 steps), leaving long probes active.
    lookup.reject_short()
    assert lookup.propose_short(5) == []
    assert lookup.propose_short(5) == []
    assert lookup.propose_short(5) == passage[6:11]

    # Confirming promotes `_source`; pushing matching tokens transitions straight into long `propose()`.
    lookup.confirm_short()
    lookup.push(passage[6:13])  # total matched suffix now 13 >= 12
    assert lookup.propose(7) == passage[13:20]

    # Medium (n=8..11) table takes priority over short (n=5..7) when both exist.
    med = list(range(500, 530))
    other = list(range(600, 610))
    # Place 9-token match earlier, then only its 5-token tail later with different continuation.
    lk2 = PromptLookup(med[:20] + [777] + other[:3] + med[4:9] + [888, 889] + med[:9], 32)
    assert lk2.propose(5) == []
    assert lk2.propose_short(6) == med[9:15]
    assert lk2.last_short_match_len == 9

    # Truncation clears stale short/medium tail slots cleanly without false proposals.
    cut = 21
    # `other[:3] + med[4:6]` only appeared after `cut` (followed by `[888, 889]`); must vanish.
    lk2.sync_prefix(med[:20] + [777, 778] + other[:3] + med[4:6], cut, 32)
    assert lk2.propose_short(3) == []
    # A retained-prefix match (`med[4:9]`) never returns the truncated continuation `[888, 889]`.
    lk2.push(med[6:9])
    short_out = lk2.propose_short(3)
    assert short_out in ([], med[9:12])
    # Matches strictly inside the retained prefix remain valid.
    lk2.push([901] + med[10:15])
    assert lk2.propose_short(3) == med[15:18]

    # Short hash collision never substitutes an unrelated suffix.
    lk_col = PromptLookup([], 40)
    lk_col._sub_mask = 0
    lk_col.push(list(range(40)))
    assert lk_col.propose_short(5) == []

    # Full-window memory across all three hash tables stays <= 3 MiB.
    big = PromptLookup(list(range(262080)), 64)
    total_bytes = (
        len(big._positions) * big._positions.itemsize
        + len(big._med_positions) * big._med_positions.itemsize
        + len(big._short_positions) * big._short_positions.itemsize
    )
    assert total_bytes <= 3 << 20


def test_long_context_sais_sam_duval_exact_recall():
    # Early-prompt 8-gram and 12-gram matches must survive at 65K+ (100% with SA-IS, >=90% CRT fallback).
    n = 65536
    prompt = [((i * 2654435761) >> 15) & 0x1FFFF for i in range(n)]
    lk = PromptLookup(prompt, 512)
    hits12 = 0
    hits8 = 0
    probes = [100 + k * 700 for k in range(20)]
    for pos in probes:
        lk.truncate(n)
        lk.push(prompt[pos : pos + 12])
        if lk.propose(15) == prompt[pos + 12 : pos + 27] and lk.last_match_len >= 12:
            hits12 += 1
        pos8 = pos + 50
        lk.truncate(n)
        lk.push(prompt[pos8 : pos8 + 8])
        if lk.propose_short(7) == prompt[pos8 + 8 : pos8 + 15] and lk.last_short_match_len >= 8:
            hits8 += 1
    if lk._sa is not None:
        assert hits12 == len(probes) and hits8 == len(probes)
    else:
        assert hits12 >= 18 and hits8 >= 18

    # Cross-boundary OnlineSAM match spanning prompt tail into generated output.
    lk.truncate(n)
    tail_phrase = prompt[-10:] + [200001, 200002, 200003, 200004, 200005, 200006]
    lk.push(tail_phrase[10:] + [200099] + tail_phrase[:13])
    assert lk.propose(3) == tail_phrase[13:16]

    # Duval / Reverse-KMP minimal suffix periodicity detects 13-token periodic structure.
    row = list(range(5000, 5013))
    lk_per = PromptLookup([1, 2, 3] + row + row, 64)
    assert lk_per.propose(15) == (row + row)[:15]
    assert lk_per.last_match_len >= 26

    # Arbitrary uint32 token IDs > 524288 use coordinate compression safely.
    big_ids = [1_000_000 + (i % 500) for i in range(5000)]
    lk_big = PromptLookup(big_ids[:4500] + [9_999_999] + big_ids[100:115], 64)
    assert lk_big.propose(7) == big_ids[115:122]
