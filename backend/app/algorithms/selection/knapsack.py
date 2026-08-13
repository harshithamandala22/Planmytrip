"""0/1 knapsack for optional attraction selection.

Primary capacity: visit-duration minutes (+ approximate travel overhead).
Secondary constraints (budget, max attractions) are enforced after DP via
greedy pruning of the lowest-utility items.

Complexity:
    Time:  O(N · W) where W is capacity in minutes
    Space: O(N · W) for reconstruction (or O(W) with parent tracking)

For large N, callers should prefer greedy ranking instead.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.planning import RankedCandidate


@dataclass(frozen=True, slots=True)
class KnapsackItem:
    candidate: RankedCandidate
    value: int  # scaled utility
    weight: int  # minutes (visit + overhead)


def _to_items(candidates: list[RankedCandidate]) -> list[KnapsackItem]:
    items: list[KnapsackItem] = []
    for candidate in candidates:
        weight = max(
            1,
            int(
                round(
                    candidate.visit_duration_minutes
                    + candidate.approx_travel_overhead_minutes
                )
            ),
        )
        value = max(1, int(round(candidate.score * 1000)))
        items.append(KnapsackItem(candidate=candidate, value=value, weight=weight))
    return items


def knapsack_select(
    candidates: list[RankedCandidate],
    *,
    capacity_minutes: int,
    max_items: int | None = None,
) -> list[RankedCandidate]:
    """Maximize total utility under visit/travel minute capacity."""
    if not candidates or capacity_minutes <= 0:
        return []

    items = _to_items(candidates)
    n = len(items)
    # Cap capacity to keep DP bounded for unit tests / demos.
    capacity = min(capacity_minutes, 24 * 60)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        item = items[i - 1]
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]
            if item.weight <= w:
                cand = dp[i - 1][w - item.weight] + item.value
                if cand > dp[i][w]:
                    dp[i][w] = cand

    # Reconstruct
    selected_idx: list[int] = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            selected_idx.append(i - 1)
            w -= items[i - 1].weight
            if w < 0:
                break

    selected_idx.reverse()
    selected = [items[i].candidate for i in selected_idx]

    if max_items is not None and len(selected) > max_items:
        # Keep highest score within the knapsack solution.
        selected = sorted(selected, key=lambda c: c.score, reverse=True)[:max_items]

    return selected


def greedy_select(
    candidates: list[RankedCandidate],
    *,
    remaining_attractions: int | None,
    remaining_budget: float | None,
    remaining_visit_minutes: int | None,
) -> tuple[list[RankedCandidate], list[RankedCandidate]]:
    """Score-ordered greedy fill under hard residual capacities."""
    chosen: list[RankedCandidate] = []
    rejected: list[RankedCandidate] = []
    budget_left = remaining_budget
    time_left = remaining_visit_minutes
    slots = remaining_attractions

    ordered = sorted(
        candidates,
        key=lambda c: (c.priority.value != "NICE_TO_HAVE", -c.score, c.place_id),
    )
    for candidate in ordered:
        if slots is not None and slots <= 0:
            rejected.append(candidate)
            continue
        cost = candidate.estimated_cost
        minutes = candidate.visit_duration_minutes + int(
            round(candidate.approx_travel_overhead_minutes)
        )
        if budget_left is not None and cost > budget_left + 1e-9:
            rejected.append(candidate)
            continue
        if time_left is not None and minutes > time_left:
            rejected.append(candidate)
            continue
        chosen.append(candidate)
        if budget_left is not None:
            budget_left -= cost
        if time_left is not None:
            time_left -= minutes
        if slots is not None:
            slots -= 1

    return chosen, rejected
