"""Contract tests proving deterministic background-task waiting, leak detection, and bounded cleanup.

Exercises real ``handlers._schedule_telegram_drain_runner_locked`` / ``drain_runner``,
``handlers._invalidate_telegram_dialogue_runtime_state``, and ``MaxBotApplication.spawn_ai_user_task``
without modifying production runtime code.
"""

from __future__ import annotations

import asyncio
from collections import deque
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

import handlers
from ai_request_singleflight import single_flight
from max_messenger_bot.app import MaxBotApplication
from tests.async_drain_helpers import (
    DrainCleanupError,
    assert_global_runtime_idle,
    assert_max_runtime_idle,
    assert_telegram_runtime_idle,
    await_max_user_task,
    await_telegram_drain,
    cleanup_max_user_task,
    cleanup_telegram_user_runtime,
    reset_telegram_runtime_for_test_isolation,
)


@pytest_asyncio.fixture(autouse=True)
async def _isolate_drain_runtime():
    await reset_telegram_runtime_for_test_isolation()
    try:
        yield
        assert_global_runtime_idle()
    finally:
        await reset_telegram_runtime_for_test_isolation()


def _pending_other_tasks() -> list[asyncio.Task]:
    current = asyncio.current_task()
    return [t for t in asyncio.all_tasks() if t is not current and not t.done()]


@pytest.mark.asyncio
async def test_await_telegram_drain_timeout_during_initial_delay_cleans_up_without_leaks():
    """CRITICAL: initial_delay runs BEFORE try/finally in drain_runner.

    Timing out during initial_delay must still clear user_processing_tasks,
    user_message_buffers, user_message_buffer_leases, release single_flight,
    and leave zero pending tasks.
    """
    user_id = 91001
    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["delayed message"]
    handlers.user_message_buffer_leases[user_id] = lease

    task = handlers._schedule_telegram_drain_runner_locked(
        user_id,
        MagicMock(),
        None,
        initial_delay=5.0,
    )
    assert handlers.user_processing_tasks[user_id] is task

    with pytest.raises(TimeoutError):
        await await_telegram_drain(user_id, timeout=0.05)

    assert task.done()
    assert_telegram_runtime_idle(user_id, observed_tasks=(task,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_await_telegram_drain_timeout_during_active_turn_cleans_up_without_leaks(monkeypatch):
    """Timing out while process_buffered_messages is mid-flight cancels cleanly and releases lease."""
    user_id = 91002
    started = asyncio.Event()
    gate = asyncio.Event()

    async def slow_process(*args, **kwargs):
        started.set()
        await gate.wait()

    monkeypatch.setattr(handlers, "process_buffered_messages", slow_process)

    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["in-flight message"]
    handlers.user_message_buffer_leases[user_id] = lease

    task = handlers._schedule_telegram_drain_runner_locked(
        user_id,
        MagicMock(),
        None,
        initial_delay=0.0,
    )
    await started.wait()

    with pytest.raises(TimeoutError):
        await await_telegram_drain(user_id, timeout=0.05)

    assert task.done()
    assert_telegram_runtime_idle(user_id, observed_tasks=(task,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_await_telegram_drain_external_cancellation_during_initial_delay_cleans_up():
    """External cancellation of the waiter during initial_delay releases lease and leaves zero leaks."""
    user_id = 91003
    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["cancel me"]
    handlers.user_message_buffer_leases[user_id] = lease

    drain_task = handlers._schedule_telegram_drain_runner_locked(
        user_id,
        MagicMock(),
        None,
        initial_delay=5.0,
    )

    waiter = asyncio.create_task(await_telegram_drain(user_id, timeout=10.0))
    # Two zero-delay yields ensure both drain_task (inside initial_delay) and waiter
    # (suspended in asyncio.wait) have started without wall-clock sleeps.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    waiter.cancel()

    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert drain_task.done()
    assert_telegram_runtime_idle(user_id, observed_tasks=(drain_task,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_await_telegram_drain_rescheduling_shares_single_deadline_deterministically(monkeypatch):
    """Rescheduled drain_runner tasks must share one monotonic deadline, not reset per task.

    Uses a controlled clock and asyncio.Event synchronization (zero wall-clock sleeps) so
    the assertion is mathematically deterministic regardless of CI runner load.
    """
    user_id = 91004
    fake_now = [100.0]
    completed_turns: list[str] = []
    completed_task_ids: list[int] = []
    turn2_gate = asyncio.Event()
    turn3_block = asyncio.Event()
    recorded_drain_timeouts: list[float] = []

    real_wait = asyncio.wait

    async def spying_wait(fs, *, timeout=None, **kwargs):
        # Record only drain_runner waits (exclude cleanup's invalidate-tg-* wait).
        tasks = list(fs)
        if timeout is not None and not any(t.get_name().startswith("invalidate-tg-") for t in tasks):
            recorded_drain_timeouts.append(timeout)
            if len(recorded_drain_timeouts) == 2:
                # Release turn-2 only after await_telegram_drain enters wait() on task 2
                # with the shrunk remaining budget (0.4s).
                turn2_gate.set()
        return await real_wait(fs, timeout=timeout, **kwargs)

    async def rescheduling_process(uid, *args, **kwargs):
        current = asyncio.current_task()
        assert current is not None
        msgs = handlers.user_message_buffers.pop(uid, [])
        if msgs == ["turn-1"]:
            fake_now[0] += 0.6  # Consumes 0.6s of the 1.0s shared budget -> 0.4s left
            completed_turns.append("turn-1")
            completed_task_ids.append(id(current))
            handlers.user_message_buffers[uid] = ["turn-2"]
        elif msgs == ["turn-2"]:
            # Wait until waiter is actively waiting on task 2 so we deterministically verify
            # that task 2 receives remaining=0.4s (not a reset 1.0s).
            await turn2_gate.wait()
            fake_now[0] += 0.6  # Total virtual elapsed = 1.2s > 1.0s shared budget
            completed_turns.append("turn-2")
            completed_task_ids.append(id(current))
            handlers.user_message_buffers[uid] = ["turn-3"]
        else:
            # If task 3 starts on the same tick before waiter wakes up, block until cancelled.
            await turn3_block.wait()

    monkeypatch.setattr(handlers, "process_buffered_messages", rescheduling_process)
    monkeypatch.setattr(asyncio, "wait", spying_wait)

    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["turn-1"]
    handlers.user_message_buffer_leases[user_id] = lease
    handlers._schedule_telegram_drain_runner_locked(user_id, MagicMock(), None, initial_delay=0.0)

    with pytest.raises(TimeoutError):
        await await_telegram_drain(user_id, timeout=1.0, clock=lambda: fake_now[0])

    # Both turns ran on two distinct drain_runner Tasks, and timeout shrank from 1.0 -> 0.4
    # before task 3 was aborted on the expired shared deadline (never completing turn-3).
    assert completed_turns == ["turn-1", "turn-2"]
    assert len(set(completed_task_ids)) == 2
    assert recorded_drain_timeouts == [pytest.approx(1.0), pytest.approx(0.4)]
    assert_telegram_runtime_idle(user_id)
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_await_telegram_drain_completes_rescheduled_turns_and_propagates_exceptions(monkeypatch):
    """Real multi-task drain_runner handoff completes deterministically; runner exceptions propagate cleanly."""
    user_id = 91005
    seen_turns: list[str] = []
    seen_task_ids: list[int] = []

    async def two_task_process(uid, *args, **kwargs):
        current = asyncio.current_task()
        assert current is not None
        seen_task_ids.append(id(current))
        msgs = handlers.user_message_buffers.pop(uid, [])
        seen_turns.extend(msgs)
        # Normal turns break out of the loop and spawn a brand-new drain_runner Task in outer finally.
        if msgs == ["normal-1"]:
            handlers.user_message_buffers[uid] = ["normal-2"]

    monkeypatch.setattr(handlers, "process_buffered_messages", two_task_process)

    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["normal-1"]
    handlers.user_message_buffer_leases[user_id] = lease
    handlers._schedule_telegram_drain_runner_locked(user_id, MagicMock(), None, initial_delay=0.0)

    await await_telegram_drain(user_id, timeout=5.0)

    assert seen_turns == ["normal-1", "normal-2"]
    assert len(set(seen_task_ids)) == 2, "Must bridge handoff across two distinct drain_runner Tasks"
    assert_telegram_runtime_idle(user_id)
    assert _pending_other_tasks() == []

    # Verify exception propagation + cleanup of any queued follow-up work
    followup_block = asyncio.Event()

    async def crashing_process(uid, *args, **kwargs):
        if kwargs.get("isolated_prompt") == "after-crash":
            # Follow-up task scheduled by outer finally waits until cancelled by cleanup.
            await followup_block.wait()
            return
        handlers.user_message_buffers.pop(uid, None)
        handlers.user_isolated_turn_queues.setdefault(uid, deque()).append("after-crash")
        raise RuntimeError("boom inside drain_runner")

    monkeypatch.setattr(handlers, "process_buffered_messages", crashing_process)
    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["trigger-crash"]
    handlers.user_message_buffer_leases[user_id] = lease
    handlers._schedule_telegram_drain_runner_locked(user_id, MagicMock(), None, initial_delay=0.0)

    with pytest.raises(RuntimeError, match="boom inside drain_runner"):
        await await_telegram_drain(user_id, timeout=5.0)

    assert_telegram_runtime_idle(user_id)
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_await_telegram_drain_fails_loudly_when_nothing_scheduled():
    with pytest.raises(AssertionError, match="Expected Telegram drain runner to be scheduled"):
        await await_telegram_drain(91006, timeout=1.0, require_scheduled=True)


@pytest.mark.asyncio
async def test_cleanup_telegram_diagnoses_exception_and_preserves_primary_error(monkeypatch):
    """Exceptions during cleanup must NEVER be swallowed; primary error stays in __cause__."""
    user_id = 91007
    started = asyncio.Event()
    gate = asyncio.Event()

    async def process_that_fails_on_cancel(*args, **kwargs):
        started.set()
        try:
            await gate.wait()
        finally:
            raise RuntimeError("cleanup boom in finally")

    monkeypatch.setattr(handlers, "process_buffered_messages", process_that_fails_on_cancel)

    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["fail-on-cancel"]
    handlers.user_message_buffer_leases[user_id] = lease
    handlers._schedule_telegram_drain_runner_locked(user_id, MagicMock(), None, initial_delay=0.0)
    await started.wait()

    with pytest.raises(DrainCleanupError, match="cleanup boom in finally") as exc_info:
        await await_telegram_drain(user_id, timeout=0.03, cleanup_timeout=1.0)

    assert isinstance(exc_info.value.__cause__, TimeoutError)
    assert_telegram_runtime_idle(user_id)
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_cleanup_telegram_bounds_hung_uncancellable_task_and_diagnoses_error(monkeypatch):
    """A task ignoring CancelledError must NOT hang cleanup; timeout is bounded and diagnosed."""
    user_id = 91008
    started = asyncio.Event()
    release_hung_task = asyncio.Event()

    async def uncancellable_process(*args, **kwargs):
        started.set()
        while not release_hung_task.is_set():
            try:
                await release_hung_task.wait()
            except asyncio.CancelledError:
                # Deliberately misbehave by ignoring cancellation until released.
                pass

    monkeypatch.setattr(handlers, "process_buffered_messages", uncancellable_process)

    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["hang-on-cancel"]
    handlers.user_message_buffer_leases[user_id] = lease
    hung_task = handlers._schedule_telegram_drain_runner_locked(
        user_id, MagicMock(), None, initial_delay=0.0
    )
    await started.wait()

    try:
        with pytest.raises(DrainCleanupError, match="timed out|did not finish cancellation") as exc_info:
            await await_telegram_drain(user_id, timeout=0.02, cleanup_timeout=0.05)

        assert isinstance(exc_info.value.__cause__, TimeoutError)
        assert not hung_task.done()
    finally:
        # Unblock the deliberately hung task so teardown finishes with zero leaks.
        release_hung_task.set()
        await asyncio.wait_for(hung_task, timeout=2.0)

    assert_telegram_runtime_idle(user_id, observed_tasks=(hung_task,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_idle_assertions_detect_leaked_task_and_lease_without_masking():
    """Read-only idle assertions must detect leaks instead of silently clearing them."""
    user_id = 91009
    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["leaked"]
    handlers.user_message_buffer_leases[user_id] = lease
    task = handlers._schedule_telegram_drain_runner_locked(
        user_id, MagicMock(), None, initial_delay=5.0
    )
    try:
        with pytest.raises(AssertionError, match="user_processing_tasks.*single_flight"):
            assert_telegram_runtime_idle(user_id, observed_tasks=(task,))
        with pytest.raises(AssertionError, match="user_processing_tasks.*single_flight"):
            assert_global_runtime_idle()
    finally:
        await cleanup_telegram_user_runtime(user_id, extra_tasks=(task,))

    assert_telegram_runtime_idle(user_id, observed_tasks=(task,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_await_max_user_task_detects_broken_done_callback_without_masking():
    """Normal await_max_user_task must NEVER manually pop app.user_tasks to hide a broken callback."""
    app = MaxBotApplication(client=AsyncMock())
    user_id = 92010

    async def quick():
        return None

    # Intentionally register without spawn_ai_user_task's pop done-callback.
    task = asyncio.create_task(quick())
    app.user_tasks[user_id] = task

    try:
        with pytest.raises(AssertionError, match="MAX done-callback failed to remove finished task"):
            await await_max_user_task(app, user_id, timeout=5.0)
    finally:
        app.user_tasks.pop(user_id, None)

    assert_max_runtime_idle(app, user_id, observed_tasks=(task,))


@pytest.mark.asyncio
async def test_await_max_user_task_lifecycle_timeout_cancel_exception_and_hung_cleanup():
    """Verify await_max_user_task on real spawn_ai_user_task across normal, error, timeout, cancel, and hang."""
    app = MaxBotApplication(client=AsyncMock())

    # 1. Normal completion: checks user_tasks, background_tasks, single_flight, and coroutine closure
    uid_ok = 92001
    lease_ok = single_flight.try_claim("max", uid_ok)
    assert lease_ok is not None
    ok_gate = asyncio.Event()
    finished = False

    async def ok_coro():
        nonlocal finished
        await ok_gate.wait()
        finished = True

    coro_ok = ok_coro()
    app.spawn_ai_user_task(uid_ok, coro_ok, lease_ok)
    task_ok = app.user_tasks[uid_ok]
    assert task_ok in app.background_tasks
    ok_gate.set()

    await await_max_user_task(app, uid_ok, timeout=5.0)
    assert finished is True
    assert coro_ok.cr_frame is None
    assert_max_runtime_idle(app, uid_ok, observed_tasks=(task_ok,))

    # 2. Exception propagation + lease release + done-callback cleanup
    uid_err = 92002
    lease_err = single_flight.try_claim("max", uid_err)
    assert lease_err is not None

    async def err_coro():
        raise RuntimeError("max task crash")

    coro_err = err_coro()
    app.spawn_ai_user_task(uid_err, coro_err, lease_err)
    task_err = app.user_tasks[uid_err]
    with pytest.raises(RuntimeError, match="max task crash"):
        await await_max_user_task(app, uid_err, timeout=5.0)
    assert coro_err.cr_frame is None
    assert_max_runtime_idle(app, uid_err, observed_tasks=(task_err,))

    # 3. Timeout cleanup while task is actively running inside coro
    uid_to = 92003
    lease_to = single_flight.try_claim("max", uid_to)
    assert lease_to is not None
    started_to = asyncio.Event()

    async def hanging_coro():
        started_to.set()
        await asyncio.Event().wait()

    coro_to = hanging_coro()
    app.spawn_ai_user_task(uid_to, coro_to, lease_to)
    task_to = app.user_tasks[uid_to]
    await started_to.wait()

    with pytest.raises(TimeoutError):
        await await_max_user_task(app, uid_to, timeout=0.03)
    assert coro_to.cr_frame is None
    assert_max_runtime_idle(app, uid_to, observed_tasks=(task_to,))
    assert _pending_other_tasks() == []

    # 4. External cancellation cleanup while task is actively running inside coro
    uid_cancel = 92004
    lease_cancel = single_flight.try_claim("max", uid_cancel)
    assert lease_cancel is not None
    started_cancel = asyncio.Event()

    async def hanging_coro_cancel():
        started_cancel.set()
        await asyncio.Event().wait()

    coro_cancel = hanging_coro_cancel()
    app.spawn_ai_user_task(uid_cancel, coro_cancel, lease_cancel)
    task_cancel = app.user_tasks[uid_cancel]
    await started_cancel.wait()

    waiter = asyncio.create_task(await_max_user_task(app, uid_cancel, timeout=10.0))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert coro_cancel.cr_frame is None
    assert_max_runtime_idle(app, uid_cancel, observed_tasks=(task_cancel,))
    assert _pending_other_tasks() == []

    # 5. Hung un-cancellable MAX task is bounded by cleanup_timeout and raises DrainCleanupError
    uid_hung = 92005
    lease_hung = single_flight.try_claim("max", uid_hung)
    assert lease_hung is not None
    started_hung = asyncio.Event()
    release_hung = asyncio.Event()

    async def uncancellable_max_coro():
        started_hung.set()
        while not release_hung.is_set():
            try:
                await release_hung.wait()
            except asyncio.CancelledError:
                pass

    coro_hung = uncancellable_max_coro()
    app.spawn_ai_user_task(uid_hung, coro_hung, lease_hung)
    task_hung = app.user_tasks[uid_hung]
    await started_hung.wait()

    try:
        with pytest.raises(DrainCleanupError, match="did not finish cancellation") as exc_info:
            await await_max_user_task(app, uid_hung, timeout=0.02, cleanup_timeout=0.05)
        assert isinstance(exc_info.value.__cause__, TimeoutError)
    finally:
        release_hung.set()
        await asyncio.wait_for(task_hung, timeout=2.0)
        await asyncio.sleep(0)

    assert coro_hung.cr_frame is None
    assert_max_runtime_idle(app, uid_hung, observed_tasks=(task_hung,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_max_early_failure_before_await_max_user_task():
    """Verify early test failure before await_max_user_task:

    - When runner has already entered coro, emergency cleanup_max_user_task settles
      user_tasks, background_tasks, single_flight, and closes coro cleanly.
    - When cancelled before runner's first step, cleanup_max_user_task does NOT mask
      the leaked single_flight lease and explicitly raises DrainCleanupError.
    """
    app = MaxBotApplication(client=AsyncMock())

    # Part A: Early failure AFTER runner started executing coro
    uid_started = 92020
    lease_started = single_flight.try_claim("max", uid_started)
    assert lease_started is not None
    entered = asyncio.Event()

    async def active_coro():
        entered.set()
        await asyncio.Event().wait()

    coro_started = active_coro()
    app.spawn_ai_user_task(uid_started, coro_started, lease_started)
    task_started = app.user_tasks[uid_started]
    await entered.wait()

    # Simulate early failure before await_max_user_task -> emergency teardown runs
    try:
        raise RuntimeError("early assertion failure before await_max_user_task")
    except RuntimeError:
        await cleanup_max_user_task(app, uid_started, extra_tasks=(task_started,))

    assert coro_started.cr_frame is None
    assert_max_runtime_idle(app, uid_started, observed_tasks=(task_started,))

    # Part B: Early failure BEFORE runner's first step -> cleanup exposes production lease leak
    uid_unstarted = 92021
    lease_unstarted = single_flight.try_claim("max", uid_unstarted)
    assert lease_unstarted is not None

    async def never_started_coro():
        return "never runs"

    coro_unstarted = never_started_coro()
    app.spawn_ai_user_task(uid_unstarted, coro_unstarted, lease_unstarted)
    task_unstarted = app.user_tasks[uid_unstarted]

    try:
        # Cancel immediately (without yielding) via emergency cleanup -> must diagnose leaked lease!
        with pytest.raises(DrainCleanupError, match="max single_flight lease still active"):
            await cleanup_max_user_task(app, uid_unstarted, extra_tasks=(task_unstarted,))
        assert uid_unstarted not in app.user_tasks
        assert task_unstarted not in app.background_tasks
        assert coro_unstarted.cr_frame is not None
    finally:
        # Release leaked lease and close unawaited coroutine so test teardown stays clean.
        single_flight.release(lease_unstarted)
        coro_unstarted.close()

    assert_max_runtime_idle(app, uid_unstarted, observed_tasks=(task_unstarted,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Confirmed production bug in MaxBotApplication.spawn_ai_user_task "
        "(max_messenger_bot/app.py:263-282): cancelling the task before runner() starts its "
        "first step bypasses runner()'s try/finally, leaking the single_flight lease permanently "
        "and leaving coro unclosed."
    ),
)
async def test_max_spawn_ai_user_task_cancel_before_first_step_production_bug():
    """Reproducing test for production bug: cancelling MAX AI task before runner's first step."""
    app = MaxBotApplication(client=AsyncMock())
    user_id = 93001
    lease = single_flight.try_claim("max", user_id)
    assert lease is not None

    async def ai_coro():
        return "never runs"

    coro = ai_coro()
    app.spawn_ai_user_task(user_id, coro, lease)
    task = app.user_tasks[user_id]
    assert task in app.background_tasks

    # Cancel BEFORE yielding to event loop so runner() never executes its first bytecode step.
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)

    try:
        # Done callbacks clean up user_tasks and background_tasks...
        assert user_id not in app.user_tasks
        assert task not in app.background_tasks
        # ...but production bug leaks single_flight lease AND leaves coro unclosed:
        assert not single_flight.is_busy("max", user_id)
        assert coro.cr_frame is None
    finally:
        single_flight.release(lease)
        if coro.cr_frame is not None:
            coro.close()


@pytest.mark.asyncio
@pytest.mark.xfail(
    strict=True,
    reason=(
        "Confirmed production bug in MaxBotApplication.spawn_ai_user_task "
        "(max_messenger_bot/app.py:266-271): unlike spawn_user_task (lines 245-248), "
        "cancelling runner() while waiting on per-user lock releases single_flight but "
        "leaves coro unclosed (RuntimeWarning: coroutine was never awaited)."
    ),
)
async def test_max_spawn_ai_user_task_cancel_while_waiting_on_lock_production_bug():
    """Reproducing test for production bug: cancelling MAX AI task while waiting on per-user lock."""
    app = MaxBotApplication(client=AsyncMock())
    user_id = 93002
    lock = app._user_locks.setdefault(user_id, asyncio.Lock())
    await lock.acquire()

    lease = single_flight.try_claim("max", user_id)
    assert lease is not None

    async def ai_coro():
        return "never runs"

    coro = ai_coro()
    try:
        app.spawn_ai_user_task(user_id, coro, lease)
        task = app.user_tasks[user_id]
        # Yield once so runner() enters try: and suspends on `async with lock:`.
        await asyncio.sleep(0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0)

        # user_tasks, background_tasks, and single_flight ARE cleaned up here...
        assert user_id not in app.user_tasks
        assert task not in app.background_tasks
        assert not single_flight.is_busy("max", user_id)
        # ...but production bug leaves coro unclosed because spawn_ai_user_task lacks coro.close():
        assert coro.cr_frame is None
    finally:
        lock.release()
        single_flight.release(lease)
        if coro.cr_frame is not None:
            coro.close()
