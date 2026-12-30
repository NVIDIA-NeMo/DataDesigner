---
date: 2026-12-10
status: implemented-pending-merge
issue: 1214
---

# Plan: Make per-attempt request admission cost independent of the number of queued waiters

## Problem

Tracked in [#1214](https://github.com/NVIDIA-NeMo/DataDesigner/issues/1214).

Request admission does work proportional to the number of queued waiters (N) on every enqueue,
admission attempt, and poll. Paths below are under
`packages/data-designer-engine/src/data_designer/engine/models/request_admission/`. Line numbers in
this document refer to the code before the change.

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

The measurements run `DataDesigner.create()` with a mock model that answers in about 50 ms,
`max_parallel_requests=4`, and an `async def` custom column with `model_aliases`. Custom model columns
have no request-resource cap (#730 capped built-in ones), so their requests build a long queue.

| Rows | Max waiters | Current | Prototype | Median loop lag, current | Median loop lag, prototype |
|---|---|---|---|---|---|
| 256 | 252 | 6.0 s | 3.6 s | 0.003 s | 0.001 s |
| 1,000 | 996 | 473.7 s | 13.5 s | 0.537 s | 0.001 s |

Each figure is from one run. Median loop lag is how much later than requested a 50 ms sleep on the
engine event loop woke up.

The scripts are the ones in #1214 with one fix: the mock handler class sets
`disable_nagle_algorithm = True`. Without it, each response took about 91 ms instead of 50 ms, which
set the pace of the prototype runs.

The runs used Python 3.13.14, Ubuntu 24.04.5, AMD Ryzen 5 5600X, DataDesigner source on `main` at
78c8da0d0, pydantic 2.14.4, httpx 0.29.0, pandas 3.1.2, pyarrow 24.0.0, numpy 2.5.5.

The prototype monkeypatches `view()` to skip the recount and disables the expiry scan. It shows the
upper bound of the improvement, not the behavior of the final implementation.

### Success measurement

The 1,000-row case above is the baseline for this change. The implementation PR reports total time and
median loop lag for this case at its base commit and with the change, both on the same machine. On the
machine used above, the target is 20 s or less; the prototype took 13.5 s with 0.001 s median loop lag.
The prototype drops expiry altogether, so its time is a lower bound.

The case sets no queue timeout, so it measures the counters and the empty-heap path. Unit tests cover
deadline expiry and cancellation.

### Results

Measured with the implementation at 1246855c9 and its base commit ea772cb50, on the same machine with
the same scripts and package versions as above.

| Rows | Max waiters | Base | Implementation | Median loop lag, base | Median loop lag, implementation |
|---|---|---|---|---|---|
| 256 | 252 | 6.2 s | 4.0 s | 0.003 s | 0.001 s |
| 1,000 | 996 | 481.7 s | 13.5 s | 0.551 s | 0.001 s |

Each figure is from one run. The 1,000-row case meets the 20 s target.

## Goals

- `enqueue`, `remove`, `commit`, and `view` do not iterate over all waiters, apart from amortized O(1)
  heap compaction.
- Expiry costs O(1) when the heap head is not due, and O(log N) per heap entry popped, including
  stale ones.
- The deadline heap holds at most `2 × queued waiters + 64` entries.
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
   entries, only for waiters that have a deadline. `sequence` comes from its own counter, separate
   from `_sequence` and `_sequence_version`. The queue does not read the clock: the controller passes
   `now` in, so tests that patch `controller.time` keep working. The queue returns all due waiters that
   are still queued without removing them, and the controller removes them through
   `_remove_waiter_locked()`, which keeps `AdaptiveRequestLimitState.waiters` correct. It removes all of
   them before waking any, because their heap entries are already popped and a wakeup that raises must
   not leave the rest queued.
   `default_queue_wait_timeout_seconds` defaults to `None` (`config.py:21`), so the heap is empty
   unless a timeout is configured.
   - An entry is live only if its waiter is still queued and its `sequence` matches the one recorded
     for that waiter. An entry left by a removed waiter therefore cannot expire a later waiter that
     reuses the `waiter_id`. The controller creates a new `uuid4` per request, but the queue API
     allows reuse.
   - NaN deadlines are not pushed. The controller does not validate timeouts, and NaN compares false
     against every value, so a NaN at the top of the heap could keep due waiters from expiring. Such a
     waiter never expires, as today.
4. **Heap compaction.** Admitted or removed waiters leave stale heap entries until their deadline.
   `remove()` and `commit()` check the heap size. When it exceeds `2 × queued waiters + 64`, they drop
   the entries that are no longer live and re-heapify, to avoid the kind of unbounded growth fixed in
   #945.

## Fairness, cancellation, and timeouts

### Fairness

- Selection order comes from the per-group FIFO deques, `_active_heap_entries`, `_group_finish`, and
  `_virtual_time`. The change does not touch them.
- Neither `is_eligible` callback reads the queue view (`controller.py:494`, `controller.py:528`), so
  the counters cannot change which waiter is picked.
- The heap removes the same set of waiters as the scan (every deadline `<= now`) before each
  `select_next()`. Only the order of wakeups among waiters expiring in the same pass can differ.

### Cancellation

- A queued waiter cancelled in `acquire_async()` goes through `_remove_waiter_locked()` and
  `queue.remove()`. Counters drop there, and its heap entry becomes stale.
- A waiter cancelled after assignment has already left the queue through `commit()`. Only its lease is
  released, as `local_cancelled`. This is unchanged.
- Terminal denial (`controller.py:249-253`, `controller.py:307-311`) removes waiters the same way.
- Counters change only when `_queued` gains or loses a member. `remove()` returns `None` for a waiter
  already gone, so expiry followed by cancellation cannot decrement twice. Purging a removed waiter
  from its group deque later does not touch the counters.

### Timeouts

- A waiter leaves on timeout either through its own deadline check in `acquire_sync()` /
  `acquire_async()`, or through `_expire_waiters_locked()` run by another caller. Both end in
  `queue.remove()` and raise `queue_timeout` in the waiting caller, as today.
- A popped heap entry is acted on only if it is live (Design 3); stale entries are skipped.
- Expiry still runs before `select_next()` in `_admit_waiters_locked()` and
  `_queued_waiter_ahead_locked()`, so an expired waiter is never assigned a lease. Expired async
  waiters are still woken; sync waiters see the deadline on their next timed wait.
- A zero timeout raises before the waiter is enqueued, so it never reaches the heap.

## Trade-offs

- Counters add state that can drift from `_queued`. A differential test covers this.
- Scanning only while some queued waiter has a deadline is simpler than a heap. No current path sets a
  queue timeout (`engine/models/factory.py:117-130` does not pass `default_queue_wait_timeout_seconds`,
  and `ModelRequestExecutor` sets none per item), so that would cover production today. The heap is
  kept because the simpler option scans every waiter again as soon as a timeout is configured.
- Computing the view only on demand was considered. No caller reads `selection.queue_view` or the
  view passed to `is_eligible` today, but removing them changes the internal interface and is not
  needed once the view no longer depends on N.

## Tests

- Randomized enqueue/remove/commit sequences, including duplicate enqueues, repeated removals, and
  stale commits: the incremental view equals a full recount after every step, and a view returned
  earlier stays unchanged after later mutations.
- A structural check that these operations do not iterate over `_queued`. No wall-clock assertions.
- Fairness: at controller level with `controller.time` patched, a fixed sequence of enqueue, cancel,
  expire, and admit across weighted groups. The admitted order is recorded on unchanged code as a
  literal list and must match after the change.
- Cancellation: cancel a queued async waiter that has a deadline while another waiter is queued behind
  it, then check that the view equals a recount, the snapshot waiter count drops by one, and the waiter
  behind it is admitted next. The existing controller test covers only cancellation after assignment.
- Timeouts: expiry with mixed deadline and no-deadline waiters, a waiter expired by another caller
  still raising `queue_timeout`, stale entries expiring nothing, a waiter re-enqueued under the same
  id with a later deadline, a NaN deadline alongside a due finite one, a wakeup that raises while other
  waiters are due, and a bounded heap after many admissions with long deadlines.
- Existing request admission tests, `make check-all-fix`, `make test`.

## Delivery

1. Review this plan.
2. One implementation PR with two commits: counters and `queued_total` first, then the deadline heap,
   each with its tests. Rerun the cases in Measurements and record the results here.

## Open questions

- Should custom model columns also get a scheduler-side request cap, as built-in columns did in #730?
  That would shorten this queue for the measured path and is a separate change.
- Is the linear cost of N waiters waking every 50 ms acceptable after this change?
