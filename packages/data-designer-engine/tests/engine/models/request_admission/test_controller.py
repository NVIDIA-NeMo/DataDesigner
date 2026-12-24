# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from data_designer.engine.models.request_admission.config import RequestAdmissionConfig
from data_designer.engine.models.request_admission.controller import (
    RELEASED_LEASE_HISTORY_LIMIT,
    AdaptiveRequestAdmissionController,
    RequestAdmissionDenied,
    RequestAdmissionError,
    RequestAdmissionLease,
)
from data_designer.engine.models.request_admission.outcomes import RequestReleaseOutcome
from data_designer.engine.models.request_admission.queue import RequestWaiter
from data_designer.engine.models.request_admission.resources import (
    RequestAdmissionItem,
    RequestDomain,
    RequestGroupSpec,
    RequestResourceKey,
)
from data_designer.engine.models.resources import ProviderModelKey
from data_designer.engine.observability import RequestAdmissionEventKind, subscribe_request_admission_events
from data_designer.engine.testing import InMemoryAdmissionEventSink


def _item(domain: RequestDomain = RequestDomain.CHAT, timeout: float | None = None) -> RequestAdmissionItem:
    resource = RequestResourceKey("nvidia", "nemotron", domain)
    return RequestAdmissionItem(
        resource=resource,
        group=RequestGroupSpec(resource),
        queue_wait_timeout_seconds=timeout,
    )


def _controller(
    cap: int = 2, config: RequestAdmissionConfig | None = None, *, freeze: bool = False
) -> AdaptiveRequestAdmissionController:
    controller = AdaptiveRequestAdmissionController(config)
    controller.register(
        provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=cap, freeze=freeze
    )
    return controller


class _BrokenRequestSink:
    def emit_request_event(self, _event: object) -> None:
        raise RuntimeError("sink boom")


class _RejectingRequestSink(InMemoryAdmissionEventSink):
    def accepts_request_event(self, _event_kind: RequestAdmissionEventKind) -> bool:
        return False


def test_request_admission_acquires_and_releases_lease() -> None:
    controller = _controller(cap=1)
    item = _item()

    decision = controller.try_acquire(item)

    assert isinstance(decision, RequestAdmissionLease)
    assert controller.pressure.snapshot(item.resource).in_flight_count == 1  # type: ignore[union-attr]
    result = controller.release(decision, RequestReleaseOutcome(kind="success"))
    assert result.released is True
    assert controller.pressure.snapshot(item.resource).in_flight_count == 0  # type: ignore[union-attr]


def test_request_admission_enforces_provider_model_aggregate_cap() -> None:
    controller = _controller(cap=1)
    chat = _item(RequestDomain.CHAT)
    embedding = _item(RequestDomain.EMBEDDING)
    lease = controller.try_acquire(chat)
    assert isinstance(lease, RequestAdmissionLease)

    denied = controller.try_acquire(embedding)

    assert isinstance(denied, RequestAdmissionDenied)
    assert denied.reason == "no_capacity"


@pytest.mark.parametrize("initial_cap,new_cap", [(1, 10), (10, 1)])
@pytest.mark.parametrize("method", ["register", "validate_registration"])
def test_request_admission_rejects_conflicting_alias_cap(initial_cap: int, new_cap: int, method: str) -> None:
    controller = _controller(cap=initial_cap, freeze=True)

    with pytest.raises(ValueError, match="already registered with max_parallel_requests"):
        getattr(controller, method)(
            provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=new_cap
        )

    snapshot = controller.global_snapshot("nvidia", "nemotron")
    assert snapshot.static_cap == initial_cap
    assert snapshot.raw_caps == {"default": initial_cap}


def test_request_admission_accepts_identical_alias_cap() -> None:
    controller = _controller(cap=2, freeze=True)
    controller.register(provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=2)

    lease = controller.try_acquire(_item())
    assert isinstance(lease, RequestAdmissionLease)
    assert controller.global_snapshot("nvidia", "nemotron").static_cap == 2
    controller.release(lease, RequestReleaseOutcome(kind="success"))


@pytest.mark.parametrize("provider,model", [("other-provider", "nemotron"), ("nvidia", "other-model")])
def test_request_admission_alias_caps_are_independent(provider: str, model: str) -> None:
    controller = _controller(cap=1, freeze=True)
    controller.register(provider_name=provider, model_id=model, alias="default", max_parallel_requests=10, freeze=True)

    assert controller.global_snapshot("nvidia", "nemotron").static_cap == 1
    assert controller.global_snapshot(provider, model).static_cap == 10


@pytest.mark.parametrize("initial_cap,new_cap", [(1, 10), (10, 1)])
def test_request_admission_unfrozen_alias_can_be_reconfigured(initial_cap: int, new_cap: int) -> None:
    controller = _controller(cap=initial_cap)
    controller.register(provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=new_cap)

    assert controller.global_snapshot("nvidia", "nemotron").static_cap == new_cap


def test_request_admission_rejects_freezing_conflicting_alias_cap() -> None:
    controller = _controller(cap=1)

    with pytest.raises(ValueError, match="already registered with max_parallel_requests"):
        controller.register(
            provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=10, freeze=True
        )

    controller.register(provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=10)
    assert controller.global_snapshot("nvidia", "nemotron").static_cap == 10


def test_request_admission_validation_does_not_register_alias() -> None:
    controller = AdaptiveRequestAdmissionController()
    controller.validate_registration(
        provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=1, freeze=True
    )

    assert controller.global_snapshots() == {}


def test_request_admission_registers_batch() -> None:
    controller = AdaptiveRequestAdmissionController()
    key = ProviderModelKey("nvidia", "nemotron")
    other_key = ProviderModelKey("other", "nemotron")
    controller.register_many({(key, "a"): 4, (key, "b"): 2, (other_key, "a"): 3}, freeze=True)

    assert controller.global_snapshot("nvidia", "nemotron").static_cap == 2
    assert controller.global_snapshot("other", "nemotron").static_cap == 3
    with pytest.raises(ValueError, match="already registered with max_parallel_requests=4"):
        controller.register(provider_name="nvidia", model_id="nemotron", alias="a", max_parallel_requests=5)


def test_request_admission_rejects_batch_without_changes() -> None:
    controller = _controller(cap=4, freeze=True)
    controller.register(provider_name="nvidia", model_id="nemotron", alias="ordinary", max_parallel_requests=4)
    key = ProviderModelKey("nvidia", "nemotron")
    other_key = ProviderModelKey("other", "nemotron")
    before = controller.global_snapshot("nvidia", "nemotron")

    with pytest.raises(ValueError, match="already registered with max_parallel_requests=4"):
        controller.register_many(
            {(other_key, "new"): 1, (key, "ordinary"): 4, (key, "new"): 1, (key, "default"): 2}, freeze=True
        )

    after = controller.global_snapshot("nvidia", "nemotron")
    assert after.raw_caps == before.raw_caps
    assert after.domains == before.domains
    assert after.sequence == before.sequence
    assert controller.global_snapshot("other", "nemotron") is None
    controller.register(provider_name="nvidia", model_id="nemotron", alias="ordinary", max_parallel_requests=5)
    assert controller.global_snapshot("nvidia", "nemotron").raw_caps["ordinary"] == 5


def test_request_admission_duplicate_release_does_not_corrupt_counts() -> None:
    controller = _controller(cap=1)
    item = _item()
    lease = controller.try_acquire(item)
    assert isinstance(lease, RequestAdmissionLease)

    first = controller.release(lease, RequestReleaseOutcome(kind="success"))
    second = controller.release(lease, RequestReleaseOutcome(kind="success"))

    assert first.released is True
    assert second.released is False
    assert second.reason == "duplicate"
    assert controller.pressure.snapshot(item.resource).active_lease_count == 0  # type: ignore[union-attr]


def test_request_admission_stale_release_requires_exact_lease() -> None:
    controller = _controller(cap=1)
    item = _item()
    lease = controller.try_acquire(item)
    assert isinstance(lease, RequestAdmissionLease)
    stale = RequestAdmissionLease(
        lease_id=lease.lease_id,
        item=lease.item,
        acquired_at=lease.acquired_at,
        current_adaptive_limit=lease.current_adaptive_limit + 1,
        effective_max=lease.effective_max,
        controller_generation=lease.controller_generation,
    )

    stale_result = controller.release(stale, RequestReleaseOutcome(kind="provider_failure"))
    snapshot = controller.pressure.snapshot(item.resource)

    assert stale_result.released is False
    assert stale_result.reason == "stale_lease"
    assert snapshot is not None
    assert snapshot.in_flight_count == 1
    assert snapshot.active_lease_count == 1

    released = controller.release(lease, RequestReleaseOutcome(kind="success"))

    assert released.released is True
    assert controller.pressure.snapshot(item.resource).active_lease_count == 0  # type: ignore[union-attr]


def test_request_admission_rate_limit_decreases_and_sets_cooldown() -> None:
    controller = _controller(
        cap=4,
        config=RequestAdmissionConfig(
            multiplicative_decrease_factor=0.5,
            cooldown_seconds=10,
        ),
    )
    item = _item()
    lease = controller.try_acquire(item)
    assert isinstance(lease, RequestAdmissionLease)

    controller.release(lease, RequestReleaseOutcome(kind="rate_limited", retry_after_seconds=1.0))
    denied = controller.try_acquire(item)
    snapshot = controller.pressure.snapshot(item.resource)

    assert isinstance(denied, RequestAdmissionDenied)
    assert denied.reason == "cooldown"
    assert snapshot is not None
    assert snapshot.current_limit == 2
    assert snapshot.cooldown_remaining_seconds > 0


def test_request_admission_broadcasts_global_feedback_events() -> None:
    events = []
    unsubscribe = subscribe_request_admission_events(events.append)
    try:
        controller = _controller(
            cap=4,
            config=RequestAdmissionConfig(
                multiplicative_decrease_factor=0.5,
                cooldown_seconds=10,
            ),
        )
        item = _item()
        lease = controller.try_acquire(item)
        assert isinstance(lease, RequestAdmissionLease)

        controller.release(lease, RequestReleaseOutcome(kind="rate_limited"))
    finally:
        unsubscribe()

    event_kinds = {event.event_kind for event in events}
    assert "request_rate_limited" in event_kinds
    assert "request_limit_decreased" in event_kinds


def test_request_admission_rate_limit_burst_decreases_once_per_cascade() -> None:
    controller = _controller(
        cap=8,
        config=RequestAdmissionConfig(
            multiplicative_decrease_factor=0.5,
            cooldown_seconds=10,
        ),
    )
    item = _item()
    leases = [controller.try_acquire(item) for _ in range(8)]
    assert all(isinstance(lease, RequestAdmissionLease) for lease in leases)

    for lease in leases:
        controller.release(lease, RequestReleaseOutcome(kind="rate_limited"))
    snapshot = controller.pressure.snapshot(item.resource)

    assert snapshot is not None
    assert snapshot.current_limit == 4
    assert snapshot.rate_limit_ceiling == 8
    assert snapshot.consecutive_rate_limits == 8


def test_request_admission_fresh_rate_limit_after_burst_decreases_again() -> None:
    controller = _controller(
        cap=8,
        config=RequestAdmissionConfig(
            multiplicative_decrease_factor=0.5,
            cooldown_seconds=0,
        ),
    )
    item = _item()
    leases = [controller.try_acquire(item) for _ in range(8)]
    assert all(isinstance(lease, RequestAdmissionLease) for lease in leases)

    for lease in leases:
        controller.release(lease, RequestReleaseOutcome(kind="rate_limited"))
    snapshot = controller.pressure.snapshot(item.resource)
    assert snapshot is not None
    assert snapshot.current_limit == 4
    assert snapshot.rate_limit_ceiling == 8

    fresh_lease = controller.try_acquire(item)
    assert isinstance(fresh_lease, RequestAdmissionLease)
    assert fresh_lease.current_adaptive_limit == 4

    controller.release(fresh_lease, RequestReleaseOutcome(kind="rate_limited"))
    snapshot = controller.pressure.snapshot(item.resource)

    assert snapshot is not None
    assert snapshot.current_limit == 2
    assert snapshot.rate_limit_ceiling == 8
    assert snapshot.consecutive_rate_limits == 9


def test_request_admission_additive_recovery_after_successes() -> None:
    item = _item()
    controller = _controller(
        cap=3,
        config=RequestAdmissionConfig(
            initial_limits={item.resource: 1},
            successes_until_increase=1,
            additive_increase_step=1,
        ),
    )

    lease = controller.try_acquire(item)
    assert isinstance(lease, RequestAdmissionLease)
    controller.release(lease, RequestReleaseOutcome(kind="success"))

    assert controller.pressure.snapshot(item.resource).current_limit == 2  # type: ignore[union-attr]


def test_request_admission_startup_ramp_starts_at_one_and_progresses_to_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr("data_designer.engine.models.request_admission.controller.time.monotonic", lambda: now)
    controller = _controller(cap=4, config=RequestAdmissionConfig(startup_ramp_seconds=10.0))
    item = _item()

    first = controller.try_acquire(item)
    assert isinstance(first, RequestAdmissionLease)
    second = controller.try_acquire(item)
    assert isinstance(second, RequestAdmissionDenied)
    assert second.reason == "no_capacity"
    assert controller.pressure.snapshot(item.resource).current_limit == 1  # type: ignore[union-attr]
    controller.release(first, RequestReleaseOutcome(kind="success"))

    now = 105.0
    halfway_leases = [controller.try_acquire(item) for _ in range(2)]
    assert all(isinstance(lease, RequestAdmissionLease) for lease in halfway_leases)
    denied = controller.try_acquire(item)
    assert isinstance(denied, RequestAdmissionDenied)
    assert denied.reason == "no_capacity"
    assert controller.pressure.snapshot(item.resource).current_limit == 2  # type: ignore[union-attr]
    for lease in halfway_leases:
        assert isinstance(lease, RequestAdmissionLease)
        controller.release(lease, RequestReleaseOutcome(kind="success"))

    now = 110.0
    full_ramp_leases = [controller.try_acquire(item) for _ in range(4)]
    assert all(isinstance(lease, RequestAdmissionLease) for lease in full_ramp_leases)
    assert controller.pressure.snapshot(item.resource).current_limit == 4  # type: ignore[union-attr]
    for lease in full_ramp_leases:
        assert isinstance(lease, RequestAdmissionLease)
        controller.release(lease, RequestReleaseOutcome(kind="success"))


def test_request_admission_rate_limit_aborts_startup_ramp(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 100.0
    monkeypatch.setattr("data_designer.engine.models.request_admission.controller.time.monotonic", lambda: now)
    controller = _controller(
        cap=4,
        config=RequestAdmissionConfig(
            cooldown_seconds=0.0,
            multiplicative_decrease_factor=0.5,
            startup_ramp_seconds=10.0,
        ),
    )
    item = _item()
    lease = controller.try_acquire(item)
    assert isinstance(lease, RequestAdmissionLease)

    controller.release(lease, RequestReleaseOutcome(kind="rate_limited"))
    now = 110.0

    assert controller.pressure.snapshot(item.resource).current_limit == 1  # type: ignore[union-attr]
    next_lease = controller.try_acquire(item)
    assert isinstance(next_lease, RequestAdmissionLease)
    denied = controller.try_acquire(item)
    assert isinstance(denied, RequestAdmissionDenied)
    assert denied.reason == "no_capacity"
    controller.release(next_lease, RequestReleaseOutcome(kind="success"))


def test_request_admission_blocking_timeout_raises_typed_error() -> None:
    controller = _controller(cap=1)
    first = _item()
    second = _item(timeout=0.01)
    lease = controller.try_acquire(first)
    assert isinstance(lease, RequestAdmissionLease)

    with pytest.raises(RequestAdmissionError) as exc_info:
        controller.acquire_sync(second)

    assert exc_info.value.decision.reason == "queue_timeout"


def test_request_admission_zero_sync_timeout_is_immediate() -> None:
    controller = _controller(cap=1)
    lease = controller.try_acquire(_item())
    assert isinstance(lease, RequestAdmissionLease)

    with pytest.raises(RequestAdmissionError) as exc_info:
        controller.acquire_sync(_item(RequestDomain.EMBEDDING, timeout=0.0))

    assert exc_info.value.decision.reason == "queue_timeout"
    snapshot = controller.pressure.snapshot(RequestResourceKey("nvidia", "nemotron", RequestDomain.EMBEDDING))
    assert snapshot is not None
    assert snapshot.waiters == 0
    controller.release(lease, RequestReleaseOutcome(kind="success"))


def test_request_admission_sync_unregistered_provider_raises_hard_denial() -> None:
    controller = AdaptiveRequestAdmissionController()

    with pytest.raises(RequestAdmissionError) as exc_info:
        controller.acquire_sync(_item())

    assert exc_info.value.decision.reason == "hard_policy_denial"
    snapshot = controller.pressure.snapshot(_item().resource)
    assert snapshot is not None
    assert snapshot.waiters == 0


def test_request_admission_logs_sink_failures(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="data_designer.engine.models.request_admission.controller")
    controller = AdaptiveRequestAdmissionController(event_sink=_BrokenRequestSink())

    controller.register(provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=1)

    assert "Request admission event sink raised; dropping event." in caplog.text


def test_request_admission_honors_sink_interest_filter() -> None:
    sink = _RejectingRequestSink()
    controller = AdaptiveRequestAdmissionController(event_sink=sink)

    controller.register(provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=1)

    assert sink.request_events == []


def test_request_lease_released_event_records_release_outcome() -> None:
    sink = InMemoryAdmissionEventSink()
    controller = AdaptiveRequestAdmissionController(event_sink=sink)
    controller.register(provider_name="nvidia", model_id="nemotron", alias="default", max_parallel_requests=1)
    item = _item()
    lease = controller.try_acquire(item)
    assert isinstance(lease, RequestAdmissionLease)

    controller.release(lease, RequestReleaseOutcome(kind="provider_failure"))

    release_events = [event for event in sink.request_events if event.event_kind == "request_lease_released"]
    assert release_events
    assert release_events[-1].reason_or_outcome == "provider_failure"


@pytest.mark.asyncio(loop_scope="session")
async def test_acquire_sync_rejects_running_event_loop() -> None:
    controller = _controller(cap=1)

    with pytest.raises(RuntimeError, match="would block the running event loop"):
        controller.acquire_sync(_item())


@pytest.mark.asyncio(loop_scope="session")
async def test_try_acquire_does_not_bypass_queued_waiter_for_same_provider_model() -> None:
    controller = _controller(cap=1)
    first = _item(RequestDomain.CHAT)
    queued = _item(RequestDomain.EMBEDDING, timeout=2)
    incoming = _item(RequestDomain.IMAGE)
    lease = controller.try_acquire(first)
    assert isinstance(lease, RequestAdmissionLease)

    queued_task = asyncio.create_task(controller.acquire_async(queued))
    await asyncio.sleep(0)

    denied = controller.try_acquire(incoming)

    assert isinstance(denied, RequestAdmissionDenied)
    assert denied.reason == "no_capacity"
    snapshot = controller.pressure.snapshot(queued.resource)
    assert snapshot is not None
    assert snapshot.waiters == 1
    controller.release(lease, RequestReleaseOutcome(kind="success"))
    queued_lease = await queued_task
    controller.release(queued_lease, RequestReleaseOutcome(kind="success"))


@pytest.mark.asyncio(loop_scope="session")
async def test_request_admission_zero_async_timeout_is_immediate() -> None:
    controller = _controller(cap=1)
    lease = controller.try_acquire(_item())
    assert isinstance(lease, RequestAdmissionLease)

    with pytest.raises(RequestAdmissionError) as exc_info:
        await controller.acquire_async(_item(RequestDomain.EMBEDDING, timeout=0.0))

    assert exc_info.value.decision.reason == "queue_timeout"
    snapshot = controller.pressure.snapshot(RequestResourceKey("nvidia", "nemotron", RequestDomain.EMBEDDING))
    assert snapshot is not None
    assert snapshot.waiters == 0
    controller.release(lease, RequestReleaseOutcome(kind="success"))


@pytest.mark.asyncio(loop_scope="session")
async def test_acquire_async_does_not_assign_expired_waiter_after_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(
        "data_designer.engine.models.request_admission.controller.time",
        SimpleNamespace(monotonic=lambda: now),
    )
    controller = _controller(cap=1)
    monkeypatch.setattr(controller, "_wait_seconds_locked", lambda _item, _now, _deadline: 10.0)
    lease = controller.try_acquire(_item(RequestDomain.CHAT))
    assert isinstance(lease, RequestAdmissionLease)
    queued = _item(RequestDomain.EMBEDDING, timeout=0.01)

    queued_task = asyncio.create_task(controller.acquire_async(queued))
    await asyncio.sleep(0)
    snapshot = controller.pressure.snapshot(queued.resource)
    assert snapshot is not None
    assert snapshot.waiters == 1

    now = 101.0
    controller.release(lease, RequestReleaseOutcome(kind="success"))
    with pytest.raises(RequestAdmissionError) as exc_info:
        await asyncio.wait_for(queued_task, timeout=0.5)

    assert exc_info.value.decision.reason == "queue_timeout"
    snapshot = controller.pressure.snapshot(queued.resource)
    assert snapshot is not None
    assert snapshot.waiters == 0
    assert snapshot.active_lease_count == 0
    assert snapshot.in_flight_count == 0


@pytest.mark.asyncio(loop_scope="session")
async def test_acquire_async_wakes_when_release_assigns_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = _controller(cap=1)
    monkeypatch.setattr(controller, "_wait_seconds_locked", lambda _item, _now, _deadline: 10.0)
    lease = controller.try_acquire(_item(RequestDomain.CHAT))
    assert isinstance(lease, RequestAdmissionLease)
    queued = _item(RequestDomain.EMBEDDING, timeout=30.0)

    queued_task = asyncio.create_task(controller.acquire_async(queued))
    for _ in range(20):
        snapshot = controller.pressure.snapshot(queued.resource)
        if snapshot is not None and snapshot.waiters == 1:
            break
        await asyncio.sleep(0)
    else:
        raise AssertionError("async waiter did not enqueue")

    controller.release(lease, RequestReleaseOutcome(kind="success"))
    queued_lease = await asyncio.wait_for(queued_task, timeout=0.5)

    controller.release(queued_lease, RequestReleaseOutcome(kind="success"))


@pytest.mark.asyncio(loop_scope="session")
async def test_acquire_async_unregistered_provider_raises_hard_denial(monkeypatch: pytest.MonkeyPatch) -> None:
    controller = AdaptiveRequestAdmissionController()
    monkeypatch.setattr(controller, "_wait_seconds_locked", lambda _item, _now, _deadline: 10.0)
    queued = _item(RequestDomain.CHAT, timeout=30.0)

    with pytest.raises(RequestAdmissionError) as exc_info:
        await asyncio.wait_for(controller.acquire_async(queued), timeout=0.5)

    assert exc_info.value.decision.reason == "hard_policy_denial"
    snapshot = controller.pressure.snapshot(queued.resource)
    assert snapshot is not None
    assert snapshot.waiters == 0


def test_request_admission_released_history_is_bounded() -> None:
    controller = _controller(cap=1)
    first_lease: RequestAdmissionLease | None = None
    for _ in range(RELEASED_LEASE_HISTORY_LIMIT + 5):
        lease = controller.try_acquire(_item())
        assert isinstance(lease, RequestAdmissionLease)
        first_lease = first_lease or lease
        controller.release(lease, RequestReleaseOutcome(kind="success"))

    assert len(controller._released) == RELEASED_LEASE_HISTORY_LIMIT
    assert len(controller._released_order) == RELEASED_LEASE_HISTORY_LIMIT
    assert controller._released_order.maxlen == RELEASED_LEASE_HISTORY_LIMIT
    assert first_lease is not None
    assert controller.release(first_lease, RequestReleaseOutcome(kind="success")).reason == "unknown_lease"


@pytest.mark.asyncio(loop_scope="session")
async def test_async_cancellation_after_waiter_assignment_releases_lease() -> None:
    controller = _controller(cap=1)
    first = _item(RequestDomain.CHAT)
    queued = _item(RequestDomain.EMBEDDING, timeout=1.0)
    lease = controller.try_acquire(first)
    assert isinstance(lease, RequestAdmissionLease)

    queued_task = asyncio.create_task(controller.acquire_async(queued))
    await asyncio.sleep(0)
    controller.release(lease, RequestReleaseOutcome(kind="success"))
    queued_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await queued_task

    snapshot = controller.pressure.snapshot(queued.resource)
    assert snapshot is not None
    assert snapshot.active_lease_count == 0
    assert snapshot.in_flight_count == 0
    assert snapshot.waiters == 0


@pytest.mark.asyncio(loop_scope="session")
async def test_admission_order_across_weighted_groups_with_cancel_and_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(
        "data_designer.engine.models.request_admission.controller.time",
        SimpleNamespace(monotonic=lambda: now),
    )
    controller = _controller(cap=1)
    monkeypatch.setattr(controller, "_wait_seconds_locked", lambda _item, _now, _deadline: 10.0)
    hold = controller.try_acquire(_item())
    assert isinstance(hold, RequestAdmissionLease)
    groups = {"c": (RequestDomain.CHAT, 2.0), "e": (RequestDomain.EMBEDDING, 1.0), "i": (RequestDomain.IMAGE, 1.0)}
    timeouts = {"e0": 30.0, "c2": 5.0, "i2": 5.0, "e3": 30.0}
    admitted: list[str] = []
    leases: asyncio.Queue[RequestAdmissionLease] = asyncio.Queue()

    async def acquire(name: str) -> None:
        domain, weight = groups[name[0]]
        resource = RequestResourceKey("nvidia", "nemotron", domain)
        item = RequestAdmissionItem(
            resource=resource,
            group=RequestGroupSpec(resource, weight=weight),
            queue_wait_timeout_seconds=timeouts.get(name),
        )
        lease = await controller.acquire_async(item)
        admitted.append(name)
        leases.put_nowait(lease)

    names = [f"{group}{index}" for index in range(4) for group in groups] + ["c4"]
    tasks = {name: asyncio.create_task(acquire(name)) for name in names}
    await asyncio.sleep(0)
    tasks["e1"].cancel()
    await asyncio.sleep(0)

    lease = hold
    for step in range(len(names) - len(["e1", "c2", "i2"])):
        if step == 2:
            now = 110.0
        controller.release(lease, RequestReleaseOutcome(kind="success"))
        lease = await asyncio.wait_for(leases.get(), timeout=0.5)
    controller.release(lease, RequestReleaseOutcome(kind="success"))
    outcomes = await asyncio.wait_for(asyncio.gather(*tasks.values(), return_exceptions=True), timeout=0.5)
    results = dict(zip(tasks, outcomes, strict=True))

    assert [name for name, result in results.items() if isinstance(result, RequestAdmissionError)] == ["c2", "i2"]
    assert isinstance(results["e1"], asyncio.CancelledError)
    assert admitted == ["c0", "e0", "i0", "c1", "e2", "i1", "c3", "c4", "e3", "i3"]


@pytest.mark.asyncio(loop_scope="session")
async def test_cancelling_queued_waiter_with_deadline_admits_the_next_waiter() -> None:
    controller = _controller(cap=1)
    lease = controller.try_acquire(_item(RequestDomain.CHAT))
    assert isinstance(lease, RequestAdmissionLease)
    queued = _item(RequestDomain.EMBEDDING, timeout=30.0)

    cancelled_task = asyncio.create_task(controller.acquire_async(queued))
    behind_task = asyncio.create_task(controller.acquire_async(queued))
    await asyncio.sleep(0)
    snapshot = controller.pressure.snapshot(queued.resource)
    assert snapshot is not None
    assert snapshot.waiters == 2
    cancelled_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_task

    view = controller._queue.view()
    assert view.queued_total == 1
    assert view.queued_by_group == {queued.group.key: 1}
    snapshot = controller.pressure.snapshot(queued.resource)
    assert snapshot is not None
    assert snapshot.waiters == 1
    controller.release(lease, RequestReleaseOutcome(kind="success"))
    behind_lease = await asyncio.wait_for(behind_task, timeout=0.5)
    controller.release(behind_lease, RequestReleaseOutcome(kind="success"))


def test_failed_wakeup_does_not_strand_other_expired_waiters() -> None:
    controller = _controller(cap=1)
    item = _item()

    def fail() -> None:
        raise RuntimeError("Event loop is closed")

    for waiter_id, wakeup in [("closed-loop", fail), ("healthy", None)]:
        waiter = RequestWaiter(waiter_id, item, enqueued_at=0.0, deadline_monotonic=10.0, wakeup=wakeup)
        controller._enqueue_waiter_locked(waiter, [])

    with pytest.raises(RuntimeError, match="Event loop is closed"):
        controller._expire_waiters_locked(100.0)

    assert controller._queue.queued_total == 0
    snapshot = controller.pressure.snapshot(item.resource)
    assert snapshot is not None
    assert snapshot.waiters == 0
