# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import heapq
import math
from collections import Counter, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from data_designer.engine.models.request_admission.resources import RequestAdmissionItem, RequestResourceKey
from data_designer.engine.models.resources import ProviderModelKey

if TYPE_CHECKING:
    from data_designer.engine.models.request_admission.controller import RequestAdmissionLease


@dataclass
class RequestWaiter:
    waiter_id: str
    item: RequestAdmissionItem
    enqueued_at: float
    deadline_monotonic: float | None = None
    assigned_lease: RequestAdmissionLease | None = None
    wakeup: Callable[[], None] | None = None


@dataclass(frozen=True)
class RequestQueueView:
    queued_total: int
    queued_by_group: Mapping[RequestResourceKey, int]
    queued_demand_by_resource: Mapping[RequestResourceKey, int]
    aggregate_provider_model_waiters: Mapping[ProviderModelKey, int]


@dataclass(frozen=True)
class RequestQueueSelection:
    waiter: RequestWaiter
    item: RequestAdmissionItem
    waiter_id: str
    queue_view: RequestQueueView
    sequence_version: int


class RequestFairQueue:
    """Weighted fair waiter queue used by request admission."""

    def __init__(self) -> None:
        self._queues: dict[RequestResourceKey, deque[RequestWaiter]] = {}
        self._queued: dict[str, RequestWaiter] = {}
        self._waiter_groups: dict[str, RequestResourceKey] = {}
        self._queued_by_group: Counter[RequestResourceKey] = Counter()
        self._demand_by_resource: Counter[RequestResourceKey] = Counter()
        self._provider_model_waiters: Counter[ProviderModelKey] = Counter()
        # (deadline, sequence, waiter_id); an entry is live while _deadline_sequences holds its sequence.
        self._deadlines: list[tuple[float, int, str]] = []
        self._deadline_sequences: dict[str, int] = {}
        self._deadline_sequence = 0
        self._group_finish: dict[RequestResourceKey, float] = {}
        self._active_heap_entries: dict[RequestResourceKey, tuple[float, int]] = {}
        self._sequence = 0
        self._sequence_version = 0
        self._virtual_time = 0.0

    @property
    def has_waiters(self) -> bool:
        return bool(self._queued)

    @property
    def queued_total(self) -> int:
        return len(self._queued)

    def contains(self, waiter_id: str) -> bool:
        return waiter_id in self._queued

    def enqueue(self, waiter: RequestWaiter) -> bool:
        if waiter.waiter_id in self._queued:
            return False
        key = waiter.item.group.key
        queue = self._queues.setdefault(key, deque())
        queue.append(waiter)
        self._queued[waiter.waiter_id] = waiter
        self._waiter_groups[waiter.waiter_id] = key
        self._count(waiter, 1)
        self._push_deadline(waiter)
        self._activate_group(key)
        self._sequence_version += 1
        return True

    def remove(self, waiter_id: str) -> RequestWaiter | None:
        waiter = self._queued.pop(waiter_id, None)
        if waiter is None:
            return None
        self._count(waiter, -1)
        self._drop_deadline(waiter_id)
        key = self._waiter_groups.pop(waiter_id, None)
        if key is not None:
            self._purge_queue_head(key)
            if not self._queues.get(key):
                self._active_heap_entries.pop(key, None)
        self._sequence_version += 1
        return waiter

    def select_next(
        self, is_eligible: Callable[[RequestWaiter, RequestQueueView], bool]
    ) -> RequestQueueSelection | None:
        view = self.view()
        heap_copy = [(finish, sequence, key) for key, (finish, sequence) in self._active_heap_entries.items()]
        heapq.heapify(heap_copy)
        active_seen: set[RequestResourceKey] = set()
        while heap_copy:
            finish, sequence, key = heapq.heappop(heap_copy)
            if key in active_seen:
                continue
            if self._active_heap_entries.get(key) != (finish, sequence):
                continue
            active_seen.add(key)
            waiter = self._first_valid_waiter(key)
            if waiter is None:
                continue
            if not is_eligible(waiter, view):
                continue
            return RequestQueueSelection(
                waiter=waiter,
                item=waiter.item,
                waiter_id=waiter.waiter_id,
                queue_view=view,
                sequence_version=self._sequence_version,
            )
        return None

    def commit(self, selection: RequestQueueSelection) -> RequestWaiter | None:
        if selection.sequence_version != self._sequence_version:
            return None
        key = self._waiter_groups.get(selection.waiter_id)
        if key is None or key != selection.item.group.key:
            return None
        queue = self._queues.get(key)
        if queue is None:
            return None
        self._purge_queue_head(key)
        if not queue or queue[0].waiter_id != selection.waiter_id:
            return None

        waiter = queue.popleft()
        self._count(self._queued.pop(waiter.waiter_id), -1)
        self._waiter_groups.pop(waiter.waiter_id, None)
        self._drop_deadline(waiter.waiter_id)
        self._active_heap_entries.pop(key, None)
        weight = max(selection.item.group.weight, 1.0)
        finish = self._group_finish.get(key, self._virtual_time)
        self._virtual_time = max(self._virtual_time, finish)
        self._group_finish[key] = self._virtual_time + (1.0 / weight)
        self._sequence_version += 1
        self._purge_queue_head(key)
        if queue:
            self._activate_group(key)
        return waiter

    def pop_due(self, now: float) -> list[RequestWaiter]:
        """Consume deadlines at or before ``now``; the caller removes the returned waiters."""
        due: list[RequestWaiter] = []
        while self._deadlines and self._deadlines[0][0] <= now:
            _, sequence, waiter_id = heapq.heappop(self._deadlines)
            if self._deadline_sequences.get(waiter_id) == sequence:
                del self._deadline_sequences[waiter_id]
                due.append(self._queued[waiter_id])
        return due

    def view(self) -> RequestQueueView:
        return RequestQueueView(
            queued_total=self.queued_total,
            queued_by_group=dict(self._queued_by_group),
            queued_demand_by_resource=dict(self._demand_by_resource),
            aggregate_provider_model_waiters=dict(self._provider_model_waiters),
        )

    def _count(self, waiter: RequestWaiter, delta: int) -> None:
        resource = waiter.item.resource
        for counts, key in (
            (self._queued_by_group, waiter.item.group.key),
            (self._demand_by_resource, resource),
            (self._provider_model_waiters, resource.provider_model_key),
        ):
            counts[key] += delta
            if not counts[key]:
                del counts[key]

    def _push_deadline(self, waiter: RequestWaiter) -> None:
        deadline = waiter.deadline_monotonic
        # NaN compares false against everything and would stall the heap; such a waiter never expires.
        if deadline is None or math.isnan(deadline):
            return
        self._deadline_sequence += 1
        self._deadline_sequences[waiter.waiter_id] = self._deadline_sequence
        heapq.heappush(self._deadlines, (deadline, self._deadline_sequence, waiter.waiter_id))

    def _drop_deadline(self, waiter_id: str) -> None:
        self._deadline_sequences.pop(waiter_id, None)
        if len(self._deadlines) <= 2 * self.queued_total + 64:
            return
        self._deadlines = [entry for entry in self._deadlines if self._deadline_sequences.get(entry[2]) == entry[1]]
        heapq.heapify(self._deadlines)

    def _activate_group(self, key: RequestResourceKey) -> None:
        self._purge_queue_head(key)
        queue = self._queues.get(key)
        if not queue or key in self._active_heap_entries:
            return
        self._sequence += 1
        finish = self._group_finish.get(key, self._virtual_time)
        self._active_heap_entries[key] = (finish, self._sequence)

    def _first_valid_waiter(self, key: RequestResourceKey) -> RequestWaiter | None:
        queue = self._queues.get(key)
        if queue is None:
            return None
        for waiter in queue:
            if waiter.waiter_id in self._queued and self._waiter_groups.get(waiter.waiter_id) == key:
                return waiter
        return None

    def _purge_queue_head(self, key: RequestResourceKey) -> None:
        queue = self._queues.get(key)
        if queue is None:
            return
        while queue:
            waiter = queue[0]
            if waiter.waiter_id in self._queued and self._waiter_groups.get(waiter.waiter_id) == key:
                break
            queue.popleft()
