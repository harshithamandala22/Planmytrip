from __future__ import annotations

import pytest

from app.algorithms.graph.priority_queue import PriorityQueue
from app.core.exceptions import ValidationAppError


def test_push_and_pop_min() -> None:
    pq: PriorityQueue[str] = PriorityQueue()
    pq.push("b", 2.0)
    pq.push("a", 1.0)
    pq.push("c", 3.0)
    assert pq.pop_min() == ("a", 1.0)
    assert pq.pop_min() == ("b", 2.0)
    assert pq.pop_min() == ("c", 3.0)


def test_duplicate_priorities_are_stable() -> None:
    pq: PriorityQueue[str] = PriorityQueue()
    pq.push("first", 1.0)
    pq.push("second", 1.0)
    item1, p1 = pq.pop_min()
    item2, p2 = pq.pop_min()
    assert p1 == p2 == 1.0
    assert {item1, item2} == {"first", "second"}


def test_decrease_key_keeps_better_priority() -> None:
    pq: PriorityQueue[str] = PriorityQueue()
    pq.push("x", 10.0)
    pq.push("x", 3.0)
    assert pq.pop_min() == ("x", 3.0)
    assert pq.is_empty()


def test_worse_priority_ignored() -> None:
    pq: PriorityQueue[str] = PriorityQueue()
    pq.push("x", 2.0)
    pq.push("x", 5.0)
    assert pq.pop_min() == ("x", 2.0)


def test_empty_pop_raises() -> None:
    pq: PriorityQueue[str] = PriorityQueue()
    with pytest.raises(ValidationAppError):
        pq.pop_min()


def test_peek() -> None:
    pq: PriorityQueue[str] = PriorityQueue()
    pq.push("a", 4.0)
    assert pq.peek() == ("a", 4.0)
    assert len(pq) == 1
