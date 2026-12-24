# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator
from typing import NoReturn

import pytest

import data_designer.engine.models.request_admission.queue as queue_module
from data_designer.engine.models.request_admission.queue import RequestFairQueue, RequestQueueView, RequestWaiter
from data_designer.engine.models.request_admission.resources import (
    RequestAdmissionItem,
    RequestDomain,
    RequestGroupSpec,
    RequestResourceKey,
)


def _waiter(group: str, index: int, *, weight: float = 1.0, deadline: float | None = None) -> RequestWaiter:
    resource = RequestResourceKey("nvidia", group, RequestDomain.CHAT)
    return RequestWaiter(
        waiter_id=f"{group}-{index}",
        item=RequestAdmissionItem(resource=resource, group=RequestGroupSpec(resource, weight=weight)),
        enqueued_at=float(index),
        deadline_monotonic=deadline,
    )


def _select_and_commit(queue: RequestFairQueue) -> RequestWaiter | None:
    selection = queue.select_next(lambda _waiter, _view: True)
    if selection is None:
        return None
    return queue.commit(selection)


def test_request_fair_queue_equal_groups_round_robin() -> None:
    queue = RequestFairQueue()
    for group in ["a", "b", "c"]:
        for index in range(2):
            assert queue.enqueue(_waiter(group, index))

    selected = [_select_and_commit(queue) for _ in range(6)]

    assert [waiter.item.group.key.model_id for waiter in selected if waiter is not None] == [
        "a",
        "b",
        "c",
        "a",
        "b",
        "c",
    ]


def test_request_fair_queue_weighted_groups() -> None:
    queue = RequestFairQueue()
    for index in range(6):
        assert queue.enqueue(_waiter("a", index, weight=2.0))
        assert queue.enqueue(_waiter("b", index))

    selected = [_select_and_commit(queue) for _ in range(6)]
    counts = Counter(waiter.item.group.key.model_id for waiter in selected if waiter is not None)

    assert counts == {"a": 4, "b": 2}


@pytest.mark.parametrize(("removed_index", "remaining_indexes"), [(0, [1, 2]), (1, [0, 2])])
def test_remove_keeps_group_active_when_waiters_remain(
    removed_index: int,
    remaining_indexes: list[int],
) -> None:
    queue = RequestFairQueue()
    waiters = [_waiter("group", index) for index in range(3)]
    for waiter in waiters:
        assert queue.enqueue(waiter)

    assert queue.remove(waiters[removed_index].waiter_id) is waiters[removed_index]
    selected = [_select_and_commit(queue) for _ in remaining_indexes]

    assert selected == [waiters[index] for index in remaining_indexes]


def test_repeated_group_activation_does_not_increase_selection_work(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = RequestFairQueue()
    for index in range(100):
        waiter = _waiter("group", index)
        assert queue.enqueue(waiter)
        assert _select_and_commit(queue) is waiter

    waiter = _waiter("group", 100)
    assert queue.enqueue(waiter)
    heappop_calls = 0
    original_heappop = queue_module.heapq.heappop

    def counting_heappop(
        heap: list[tuple[float, int, RequestResourceKey]],
    ) -> tuple[float, int, RequestResourceKey]:
        nonlocal heappop_calls
        heappop_calls += 1
        return original_heappop(heap)

    monkeypatch.setattr(queue_module.heapq, "heappop", counting_heappop)

    selection = queue.select_next(lambda _waiter, _view: True)

    assert selection is not None
    assert selection.waiter is waiter
    assert heappop_calls == 1


def test_removed_groups_do_not_increase_selection_work(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = RequestFairQueue()
    for index in range(100):
        waiter = _waiter(f"removed-{index}", index)
        assert queue.enqueue(waiter)
        assert queue.remove(waiter.waiter_id) is waiter

    waiter = _waiter("active", 100)
    assert queue.enqueue(waiter)
    heappop_calls = 0
    original_heappop = queue_module.heapq.heappop

    def counting_heappop(
        heap: list[tuple[float, int, RequestResourceKey]],
    ) -> tuple[float, int, RequestResourceKey]:
        nonlocal heappop_calls
        heappop_calls += 1
        return original_heappop(heap)

    monkeypatch.setattr(queue_module.heapq, "heappop", counting_heappop)

    selection = queue.select_next(lambda _waiter, _view: True)

    assert selection is not None
    assert selection.waiter is waiter
    assert heappop_calls == 1


def _mixed_waiter(index: int, deadline: float | None = None) -> RequestWaiter:
    # Domains share a provider/model, and some groups differ from their resource.
    domains = [RequestDomain.CHAT, RequestDomain.EMBEDDING, RequestDomain.IMAGE]
    model = f"model-{index % 2}"
    resource = RequestResourceKey("nvidia", model, domains[index % 3])
    group = RequestResourceKey("nvidia", model, domains[index % 4 % 3])
    return RequestWaiter(
        waiter_id=f"mixed-{index}",
        item=RequestAdmissionItem(resource=resource, group=RequestGroupSpec(group)),
        enqueued_at=float(index),
        deadline_monotonic=deadline,
    )


def _recount(queue: RequestFairQueue) -> RequestQueueView:
    items = [waiter.item for waiter in queue._queued.values()]
    return RequestQueueView(
        queued_total=len(items),
        queued_by_group=dict(Counter(item.group.key for item in items)),
        queued_demand_by_resource=dict(Counter(item.resource for item in items)),
        aggregate_provider_model_waiters=dict(Counter(item.resource.provider_model_key for item in items)),
    )


@pytest.mark.parametrize("seed", range(20))
def test_view_matches_recount_after_random_mutations(seed: int) -> None:
    rng = random.Random(seed)
    queue = RequestFairQueue()
    pool = [_mixed_waiter(index, rng.choice([None, rng.uniform(0.0, 30.0)])) for index in range(12)]
    history: list[tuple[RequestQueueView, RequestQueueView]] = []

    for step in range(300):
        operation = rng.choice(["enqueue", "remove", "commit", "stale_commit", "expire"])
        if operation == "enqueue":
            queue.enqueue(rng.choice(pool))
        elif operation == "remove":
            queue.remove(rng.choice(pool).waiter_id)
        elif operation == "expire":
            now = step / 10
            expected = {
                waiter.waiter_id
                for waiter in queue._queued.values()
                if waiter.deadline_monotonic is not None and now >= waiter.deadline_monotonic
            }
            due = queue.pop_due(now)
            assert sorted(waiter.waiter_id for waiter in due) == sorted(expected)
            for waiter in due:
                assert queue.remove(waiter.waiter_id) is waiter
        else:
            selection = queue.select_next(lambda _waiter, _view: True)
            if selection is not None and operation == "commit":
                assert queue.commit(selection) is selection.waiter
            elif selection is not None:
                later = _mixed_waiter(100 + step)
                assert queue.enqueue(later)
                assert queue.commit(selection) is None
                assert queue.contains(selection.waiter_id)
                assert queue.remove(later.waiter_id) is later

        view = queue.view()
        assert view == _recount(queue)
        assert queue.queued_total == view.queued_total
        history.append((view, _recount(queue)))

    assert all(view == expected for view, expected in history)


class _NoIterationDict(dict[str, RequestWaiter]):
    def __iter__(self) -> Iterator[str]:
        raise AssertionError("queue operation iterated over every waiter")

    def keys(self) -> NoReturn:
        raise AssertionError("queue operation iterated over every waiter")

    def values(self) -> NoReturn:
        raise AssertionError("queue operation iterated over every waiter")

    def items(self) -> NoReturn:
        raise AssertionError("queue operation iterated over every waiter")


def test_queue_operations_do_not_iterate_over_waiters() -> None:
    queue = RequestFairQueue()
    queue._queued = _NoIterationDict()
    waiters = [_waiter("group", index, deadline=10.0 + index) for index in range(4)]

    for waiter in waiters:
        assert queue.enqueue(waiter)
    assert queue.view().queued_total == 4
    assert _select_and_commit(queue) is waiters[0]
    assert queue.remove(waiters[1].waiter_id) is waiters[1]
    assert queue.pop_due(12.0) == [waiters[2]]
    assert queue.queued_total == 2


def test_pop_due_returns_due_waiters_in_deadline_order() -> None:
    queue = RequestFairQueue()
    later = _waiter("group", 0, deadline=20.0)
    unbounded = _waiter("group", 1)
    sooner = _waiter("group", 2, deadline=10.0)
    pending = _waiter("group", 3, deadline=30.0)
    for waiter in [later, unbounded, sooner, pending]:
        assert queue.enqueue(waiter)

    assert queue.pop_due(9.0) == []
    assert queue.pop_due(20.0) == [sooner, later]
    assert queue.contains(sooner.waiter_id)


def test_stale_deadline_does_not_expire_reenqueued_waiter_id() -> None:
    queue = RequestFairQueue()
    assert queue.enqueue(_waiter("group", 0, deadline=10.0))
    assert queue.remove("group-0") is not None
    replacement = _waiter("group", 0, deadline=20.0)
    assert queue.enqueue(replacement)

    assert queue.pop_due(15.0) == []
    assert queue.pop_due(20.0) == [replacement]


def test_nan_deadline_does_not_block_other_expiry() -> None:
    queue = RequestFairQueue()
    never = _waiter("group", 0, deadline=float("nan"))
    due = _waiter("group", 1, deadline=10.0)
    assert queue.enqueue(never)
    assert queue.enqueue(due)

    assert queue.pop_due(100.0) == [due]


@pytest.mark.parametrize("leave", ["commit", "remove"])
def test_deadline_heap_stays_bounded(leave: str) -> None:
    queue = RequestFairQueue()

    for index in range(1000):
        waiter = _waiter("group", index, deadline=1_000_000.0)
        assert queue.enqueue(waiter)
        if leave == "commit":
            assert _select_and_commit(queue) is waiter
        else:
            assert queue.remove(waiter.waiter_id) is waiter
        assert len(queue._deadlines) <= 2 * queue.queued_total + 64
