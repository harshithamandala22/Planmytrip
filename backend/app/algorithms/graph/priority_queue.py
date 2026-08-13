"""Binary min-heap priority queue for Dijkstra / A*.

Uses Python's ``heapq`` (binary heap). Supports lazy deletion for decrease-key
semantics: outdated entries are skipped on pop rather than eagerly updated,
which is the standard efficient approach for Dijkstra with a binary heap.

Time complexity of each operation:
- push: O(log n)
- pop_min: amortized O(log n) (may skip stale entries)
- peek: O(1) amortized after skipping stales

Do not sort the entire collection on each pop -- that would be O(n log n)
per extraction and defeat Dijkstra's complexity advantages.
"""

from __future__ import annotations

import heapq
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from app.core.exceptions import ValidationAppError

T = TypeVar("T", bound=Hashable)


@dataclass
class PriorityQueue(Generic[T]):
    """Min-priority queue keyed by float priority."""

    _heap: list[tuple[float, int, T]] = field(default_factory=list)
    _entry_count: int = 0
    _best_priority: dict[T, float] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self._best_priority)

    def __bool__(self) -> bool:
        return bool(self._best_priority)

    def is_empty(self) -> bool:
        return not self._best_priority

    def push(self, item: T, priority: float) -> None:
        """Insert or improve the priority of ``item``.

        If ``item`` already exists with a better (lower) priority, the new
        entry is ignored. If the new priority is better, a fresh heap entry
        is pushed and the old one is marked stale via ``_best_priority``.
        """
        current = self._best_priority.get(item)
        if current is not None and priority >= current:
            return

        self._entry_count += 1
        heapq.heappush(self._heap, (priority, self._entry_count, item))
        self._best_priority[item] = priority

    def pop_min(self) -> tuple[T, float]:
        """Remove and return the ``(item, priority)`` with the lowest priority."""
        while self._heap:
            priority, _seq, item = heapq.heappop(self._heap)
            best = self._best_priority.get(item)
            if best is None or priority > best:
                # Stale entry from a previous worse push -- skip.
                continue
            del self._best_priority[item]
            return item, priority

        raise ValidationAppError(
            "Cannot pop from an empty priority queue.",
            details={"operation": "pop_min"},
        )

    def peek(self) -> tuple[T, float]:
        """Return the current minimum without removing it."""
        while self._heap:
            priority, _seq, item = self._heap[0]
            best = self._best_priority.get(item)
            if best is None or priority > best:
                heapq.heappop(self._heap)
                continue
            return item, priority

        raise ValidationAppError(
            "Cannot peek an empty priority queue.",
            details={"operation": "peek"},
        )

    def contains(self, item: T) -> bool:
        return item in self._best_priority
