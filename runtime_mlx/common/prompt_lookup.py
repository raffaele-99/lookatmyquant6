"""Propose previously seen token sequences for speculative verification."""
from __future__ import annotations

from array import array
from binascii import crc32


class PromptLookup:
    """Index exact suffixes in a request with bounded tables of token positions."""

    _MATCH = 12
    _MED_MATCH = 8
    _SHORT_MATCH = 5

    def __init__(self, prompt: list[int], budget: int):
        # At most 2 MiB for the 12-token table, plus 1 MiB total for 8- and 5-token tables.
        total = len(prompt) + budget
        bits = max(10, min(19, total.bit_length() + 1))
        sub_bits = max(10, min(17, total.bit_length() + 1))
        self._positions = array("I", [0]) * (1 << bits)
        self._mask = len(self._positions) - 1
        self._med_positions = array("I", [0]) * (1 << sub_bits)
        self._short_positions = array("I", [0]) * (1 << sub_bits)
        self._sub_mask = len(self._short_positions) - 1
        self._ids = array("I")
        self._source = 0
        self._cooldown = 0
        self._short_cooldown = 0
        self._pending_short_end = 0
        self._pending_short_len = 0
        self.push(prompt)

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def in_cooldown(self) -> bool:
        """Return True while post-rejection cooldown is active."""
        return self._cooldown > 0

    @property
    def last_short_match_len(self) -> int:
        """Exact matched suffix length (5..11) of the most recent short proposal."""
        return self._pending_short_len

    def reset_cursor(self) -> None:
        """Clear continuation state and backoff before starting a new turn."""
        self._source = 0
        self._cooldown = 0
        self._short_cooldown = 0
        self._pending_short_end = 0
        self._pending_short_len = 0

    def ensure_capacity(self, total_tokens: int) -> None:
        """Grow the hash tables when the sequence crosses a larger power-of-two bucket."""
        bit_len = int(total_tokens).bit_length() + 1
        bits = max(10, min(19, bit_len))
        sub_bits = max(10, min(17, bit_len))
        grow_main = (1 << bits) > len(self._positions)
        grow_sub = (1 << sub_bits) > len(self._short_positions)
        if not grow_main and not grow_sub:
            return
        view = memoryview(self._ids)
        n = len(view)
        crc = crc32
        if grow_main:
            pos = array("I", [0]) * (1 << bits)
            mask = len(pos) - 1
            m = self._MATCH
            for end in range(m, n):
                pos[crc(view[end - m : end]) & mask] = end
            self._positions = pos
            self._mask = mask
        if grow_sub:
            med = array("I", [0]) * (1 << sub_bits)
            short = array("I", [0]) * (1 << sub_bits)
            sub_mask = len(short) - 1
            mm = self._MED_MATCH
            sm = self._SHORT_MATCH
            for end in range(mm, n):
                med[crc(view[end - mm : end]) & sub_mask] = end
            for end in range(sm, n):
                short[crc(view[end - sm : end]) & sub_mask] = end
            self._med_positions = med
            self._short_positions = short
            self._sub_mask = sub_mask

    def truncate(self, length: int) -> None:
        """Rewind indexed history to `length` tokens and clear stale tail slots in O(removed)."""
        cur = len(self._ids)
        if length >= cur:
            return
        if length <= 0:
            self._ids = array("I")
            self._positions = array("I", [0]) * len(self._positions)
            self._med_positions = array("I", [0]) * len(self._med_positions)
            self._short_positions = array("I", [0]) * len(self._short_positions)
            self.reset_cursor()
            return
        view = memoryview(self._ids)
        crc = crc32
        pos = self._positions
        mask = self._mask
        m = self._MATCH
        for end in range(max(m, length), cur):
            slot = crc(view[end - m : end]) & mask
            if pos[slot] >= length:
                pos[slot] = 0
        med = self._med_positions
        short = self._short_positions
        sub_mask = self._sub_mask
        mm = self._MED_MATCH
        for end in range(max(mm, length), cur):
            slot = crc(view[end - mm : end]) & sub_mask
            if med[slot] >= length:
                med[slot] = 0
        sm = self._SHORT_MATCH
        for end in range(max(sm, length), cur):
            slot = crc(view[end - sm : end]) & sub_mask
            if short[slot] >= length:
                short[slot] = 0
        del view
        del self._ids[length:]
        if self._source >= length:
            self._source = 0
        self._cooldown = 0
        self._short_cooldown = 0
        self._pending_short_end = 0
        self._pending_short_len = 0

    def sync_prefix(self, prompt: list[int], reused: int, budget: int) -> None:
        """Reuse the first `reused` already-indexed tokens and index only `prompt[reused:]`."""
        self.truncate(reused)
        self.ensure_capacity(len(prompt) + budget)
        if reused < len(prompt):
            self.push(prompt[reused:])
        self.reset_cursor()

    def push(self, tokens: list[int]) -> None:
        """Index only prefixes that now have at least one known successor."""
        prev_len = len(self._ids)
        self._ids.extend(tokens)
        if self._source:
            self._source += len(tokens)
        view = memoryview(self._ids)
        n = len(view)
        crc = crc32
        pos = self._positions
        mask = self._mask
        m = self._MATCH
        for end in range(max(m, prev_len), n):
            pos[crc(view[end - m : end]) & mask] = end
        med = self._med_positions
        short = self._short_positions
        sub_mask = self._sub_mask
        mm = self._MED_MATCH
        for end in range(max(mm, prev_len), n):
            med[crc(view[end - mm : end]) & sub_mask] = end
        sm = self._SHORT_MATCH
        for end in range(max(sm, prev_len), n):
            short[crc(view[end - sm : end]) & sub_mask] = end

    def _extract_span(self, end: int, limit: int) -> list[int]:
        tokens = self._ids[end : end + limit]
        if not tokens:
            return []
        if len(tokens) < limit:
            # If the suffix overlaps its source, complete the periodic sequence.
            tokens *= (limit + len(tokens) - 1) // len(tokens)
        return tokens[:limit].tolist()

    def propose(self, limit: int) -> list[int]:
        """Return candidate IDs for long exact matches (n >= 12). Collisions only miss."""
        if self._cooldown:
            self._cooldown -= 1
            return []
        n = len(self._ids)
        m = self._MATCH
        if n <= m or limit < 1:
            return []
        view = memoryview(self._ids)
        suffix = view[-m:]
        # Continue a verified passage before probing the table again.
        end = self._source
        if not (m <= end < n) or view[end - m : end] != suffix:
            end = self._positions[crc32(suffix) & self._mask]
            if not (m <= end < n) or view[end - m : end] != suffix:
                self._source = 0
                return []
        self._source = end
        return self._extract_span(end, limit)

    def propose_short(self, limit: int) -> list[int]:
        """Return candidate IDs for shorter exact suffixes (n = 5..11) for MTP-1 gating."""
        self._pending_short_end = 0
        self._pending_short_len = 0
        if self._cooldown:
            return []
        if self._short_cooldown:
            self._short_cooldown -= 1
            return []
        n = len(self._ids)
        if n <= self._SHORT_MATCH or limit < 1:
            return []
        view = memoryview(self._ids)
        sub_mask = self._sub_mask
        end = 0
        matched = 0
        if n > self._MED_MATCH:
            mm = self._MED_MATCH
            suffix_m = view[-mm:]
            cand_end = self._med_positions[crc32(suffix_m) & sub_mask]
            if mm <= cand_end < n and view[cand_end - mm : cand_end] == suffix_m:
                end = cand_end
                matched = mm
        if not end:
            sm = self._SHORT_MATCH
            suffix_s = view[-sm:]
            cand_end = self._short_positions[crc32(suffix_s) & sub_mask]
            if sm <= cand_end < n and view[cand_end - sm : cand_end] == suffix_s:
                end = cand_end
                matched = sm
        if not end:
            return []
        # Extend backwards up to _MATCH - 1 so the caller knows the exact short match length.
        max_ext = min(self._MATCH - 1, end, n - 1)
        ids = self._ids
        while matched < max_ext and ids[end - matched - 1] == ids[n - matched - 1]:
            matched += 1
        self._pending_short_end = end
        self._pending_short_len = matched
        return self._extract_span(end, limit)

    def confirm_short(self) -> None:
        """Promote the pending short match cursor after MTP step 0 confirms it."""
        if self._pending_short_end:
            self._source = self._pending_short_end
            self._short_cooldown = 0

    def reject_short(self) -> None:
        """Back off briefly from short-suffix probes after MTP step 0 disagrees."""
        self._pending_short_end = 0
        self._pending_short_len = 0
        self._short_cooldown = 2

    def reject(self) -> None:
        """Give the learned drafter the next few attempts after a poor match."""
        self._source = 0
        self._pending_short_end = 0
        self._pending_short_len = 0
        self._cooldown = 4
