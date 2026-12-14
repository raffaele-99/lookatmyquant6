"""Propose previously seen token sequences for greedy verification."""
from __future__ import annotations

from array import array
from binascii import crc32


class PromptLookup:
    """Index exact suffixes in a request with a bounded table of token positions."""

    _MATCH = 12

    def __init__(self, prompt: list[int], budget: int):
        # At most 2 MiB for the index, plus one uint32 per token.
        bits = max(10, min(19, (len(prompt) + budget).bit_length() + 1))
        self._positions = array("I", [0]) * (1 << bits)
        self._mask = len(self._positions) - 1
        self._ids = array("I")
        self._source = 0
        self._cooldown = 0
        self.push(prompt)

    def __len__(self) -> int:
        return len(self._ids)

    def reset_cursor(self) -> None:
        """Clear continuation state and backoff before starting a new turn."""
        self._source = 0
        self._cooldown = 0

    def ensure_capacity(self, total_tokens: int) -> None:
        """Grow the hash table when the sequence crosses a larger power-of-two bucket."""
        bits = max(10, min(19, int(total_tokens).bit_length() + 1))
        if (1 << bits) <= len(self._positions):
            return
        self._positions = array("I", [0]) * (1 << bits)
        self._mask = len(self._positions) - 1
        view = memoryview(self._ids)
        for end in range(self._MATCH, len(view)):
            self._positions[crc32(view[end - self._MATCH : end]) & self._mask] = end

    def truncate(self, length: int) -> None:
        """Rewind indexed history to `length` tokens and clear stale tail slots in O(removed)."""
        cur = len(self._ids)
        if length >= cur:
            return
        if length <= 0:
            self._ids = array("I")
            self._positions = array("I", [0]) * len(self._positions)
            self._source = 0
            self._cooldown = 0
            return
        view = memoryview(self._ids)
        for end in range(max(self._MATCH, length), cur):
            slot = crc32(view[end - self._MATCH : end]) & self._mask
            if self._positions[slot] >= length:
                self._positions[slot] = 0
        del view
        del self._ids[length:]
        if self._source >= length:
            self._source = 0
        self._cooldown = 0

    def sync_prefix(self, prompt: list[int], reused: int, budget: int) -> None:
        """Reuse the first `reused` already-indexed tokens and index only `prompt[reused:]`."""
        self.truncate(reused)
        self.ensure_capacity(len(prompt) + budget)
        if reused < len(prompt):
            self.push(prompt[reused:])
        self.reset_cursor()

    def push(self, tokens: list[int]) -> None:
        """Index only prefixes that now have at least one known successor."""
        first = max(self._MATCH, len(self._ids))
        self._ids.extend(tokens)
        if self._source:
            self._source += len(tokens)
        view = memoryview(self._ids)
        for end in range(first, len(view)):
            self._positions[crc32(view[end - self._MATCH:end]) & self._mask] = end

    def propose(self, limit: int) -> list[int]:
        """Return candidate IDs. A hash collision can only cause a missed proposal."""
        if self._cooldown:
            self._cooldown -= 1
            return []
        if len(self._ids) <= self._MATCH or limit < 1:
            return []
        view = memoryview(self._ids)
        suffix = view[-self._MATCH:]
        # Continue a verified passage before probing the table again.
        end = self._source
        if not end or view[end - self._MATCH:end] != suffix:
            end = self._positions[crc32(suffix) & self._mask]
            if not end or view[end - self._MATCH:end] != suffix:
                self._source = 0
                return []
        self._source = end
        tokens = self._ids[end:end + limit]
        if len(tokens) < limit:
            # If the suffix overlaps its source, complete the periodic sequence.
            tokens *= (limit + len(tokens) - 1) // len(tokens)
        return tokens[:limit].tolist()

    def reject(self) -> None:
        """Give the learned drafter the next few attempts after a poor match."""
        self._source = 0
        self._cooldown = 4
