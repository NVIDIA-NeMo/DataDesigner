---
date: 2026-12-10
status: draft
issue: 1214
---

# Plan: Make request admission cost independent of the number of queued waiters

## Problem

Tracked in [#1214](https://github.com/NVIDIA-NeMo/DataDesigner/issues/1214).

Request admission does work proportional to the number of queued waiters (N) on every enqueue,
admission attempt, and poll. Paths below are under
`packages/data-designer-engine/src/data_designer/engine/models/request_admission/`.

- `queue.py:148-162`: `RequestFairQueue.view()` recounts every waiter. `select_next()` calls it
  unconditionally (`queue.py:96`).
- `controller.py:490-498`: `_queued_waiter_ahead_locked()`, reached from `try_acquire()`, runs the full
  expiry scan and `select_next()`.
- `controller.py:504`: `_enqueue_waiter_locked()` builds a full view to read `queued_total`.
- `controller.py:516-520`: `_expire_waiters_locked()` copies and scans every waiter.
- `controller.py:522-542`: `_admit_waiters_locked()` runs expiry and selection in a loop.

Enqueuing or draining N waiters is therefore O(N²). The larger cost is polling: each waiter wakes at
least every 50 ms (`_wait_seconds_locked`) and runs `_admit_waiters_locked()`, so each polling
interval costs O(N²) even when nothing can be admitted.

## Measurements

Python 3.12.3, AMD Ryzen 5 5600X.

Queue alone, one group (enqueue calls `view()`; drain calls `waiters()`, `select_next()`, `commit()`):

| N | Enqueue N | Drain N |
|---|---|---|
| 1,000 | 0.72 s | 0.73 s |
| 2,000 | 2.9 s | 2.9 s |
| 4,000 | 11.6 s | 11.6 s |
| 8,000 | 46.2 s | 47.3 s |

Real controller, `max_parallel_requests=1` with the slot held, median event loop lag:

| Waiters | Current | Prototype |
|---|---|---|
| 64 | 0.001 s | 0.001 s |
| 256 | 0.055 s | 0.000 s |
| 1,024 | 1.557 s | 0.001 s |

The prototype monkeypatches `view()` to skip the recount and disables the expiry scan. It shows the
upper bound of the improvement, not the behavior of the final implementation.

Through `DataDesigner.create()` with a 50 ms mock model and `max_parallel_requests=4`, an
`async def` custom column with `model_aliases` (one run per case):

| Rows | Max waiters | Current | Prototype | Median loop lag, current | Median loop lag, prototype |
|---|---|---|---|---|---|
| 256 | 252 | 8.4 s | 6.4 s | 0.001 s | 0.001 s |
| 1,000 | 996 | 470.6 s | 23.8 s | 0.484 s | 0.001 s |
| 2,000 | 1,020 | 2,138.2 s | 45.8 s | 1.639 s | 0.001 s |

Median loop lag is how much later than requested a 50 ms sleep on the engine event loop woke up.

A built-in LLM column peaked at 1 waiter and a synchronous custom column at 12.

The `create()` runs used Python 3.13.14, Ubuntu 24.04.5, AMD Ryzen 5 5600X, DataDesigner source at f0ff3b522, pydantic 2.14.4, httpx 0.29.0, pandas 3.1.2, pyarrow 24.0.0, numpy 2.5.5. The 1,000-row async case was repeated on `main` at ea772cb50: 474.1 s current, 23.8 s prototype, 996 max waiters, 0.478 s median loop lag.

## Goals

- `enqueue`, `remove`, `commit`, and `view` do not iterate over all waiters.
- Expiry costs O(1) when nothing is due, and O(log N) amortized per expired waiter.
- The deadline heap stays bounded by the number of live waiters.
- Fair ordering and the `select_next` / `commit` transaction semantics are unchanged.

## Non-goals

- Changing the 50 ms polling interval or replacing polling with wakeups only.
- Changing `_first_valid_waiter()`. `remove()`, `commit()`, and `_activate_group()` already purge the
  deque head, so it normally returns on the first element.

## Affected subsystems

The change stays inside request admission in `data-designer-engine`: `RequestFairQueue` (`queue.py`),
`AdaptiveRequestAdmissionController` (`controller.py`), and their tests under
`packages/data-designer-engine/tests/engine/models/request_admission/`. Every caller of the controller
benefits, through `try_acquire()`, `acquire_sync()`, and `acquire_async()`, without changing how it
calls them. There are no changes to public APIs, configuration, serialized formats, package import
direction, or the task scheduler (`engine/dataset_builders/scheduling/`). The queue semantics in
`plans/645/request-admission.md` stay as described.

## Design

1. **Incremental counters** in `RequestFairQueue` for group, resource, and provider/model counts.
   Increment in `enqueue()`, decrement in `remove()` and `commit()`, delete keys that reach zero.
   `view()` returns copies, so its cost depends on the number of keys. This follows `FairTaskQueue`
   (`engine/dataset_builders/scheduling/queue.py`, #728).
2. **`queued_total` property**, used by `_enqueue_waiter_locked()`.
3. **Deadline min-heap** in `RequestFairQueue` with `(deadline_monotonic, sequence, waiter_id)`
   entries, only for waiters that have a deadline. The controller pops due waiters instead of
   scanning. `default_queue_wait_timeout_seconds` defaults to `None` (`config.py:21`), so the heap is
   empty unless a timeout is configured.
4. **Heap compaction.** Admitted or removed waiters leave stale heap entries until their deadline.
   Rebuild the heap from live waiters when it exceeds twice their number (plus a small floor), to
   avoid the kind of unbounded growth fixed in #945.

## Trade-offs

- Counters add state that can drift from `_queued`. A differential test covers this.
- Computing the view only on demand was considered. No caller reads `selection.queue_view` or the
  view passed to `is_eligible` today, but removing them changes the internal interface and is not
  needed once the view no longer depends on N.

## Tests

- Randomized enqueue/remove/commit sequences: the incremental view equals a full recount after
  every step.
- A structural check that these operations do not iterate over `_queued`. No wall-clock assertions.
- Expiry with mixed deadline and no-deadline waiters, and a bounded heap size after many
  admissions with long deadlines.
- Existing request admission tests, `make check-all-fix`, `make test`.

## Delivery

1. Review this plan.
2. One implementation change: counters and `queued_total` first, then the deadline heap, each with its
   tests. Rerun the `create()` cases from #1214 and record the results here.

## Open questions

- Should custom model columns also get a scheduler-side request cap, as built-in columns did in #730?
  That would shorten this queue for the measured path and is a separate change.
- Is the linear cost of N waiters waking every 50 ms acceptable after this change?
