"""Contract tests proving deterministic background-task waiting and zero-leak cleanup.

Verifies every lifecycle edge case of ``tests/async_drain_helpers.py`` against real
``handlers._schedule_telegram_drain_runner_locked`` / ``drain_runner`` and
``MaxBotApplication.spawn_ai_user_task`` without modifying production runtime code.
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
    await_max_user_task,
    await_telegram_drain,
    cleanup_all_telegram_runtime,
)


@pytest_asyncio.fixture(autouse=True)
async def _isolate_drain_runtime():
    await cleanup_all_telegram_runtime()
    yield
    await cleanup_all_telegram_runtime()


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
    assert user_id not in handlers.user_processing_tasks
    assert user_id not in handlers.user_message_buffers
    assert user_id not in handlers.user_message_buffer_leases
    assert not single_flight.is_busy("telegram", user_id)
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
    assert user_id not in handlers.user_processing_tasks
    assert user_id not in handlers.user_message_buffers
    assert user_id not in handlers.user_message_buffer_leases
    assert not single_flight.is_busy("telegram", user_id)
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
    await asyncio.sleep(0.02)
    waiter.cancel()

    with pytest.raises(asyncio.CancelledError):
        await waiter

    assert drain_task.done()
    assert user_id not in handlers.user_processing_tasks
    assert user_id not in handlers.user_message_buffers
    assert user_id not in handlers.user_message_buffer_leases
    assert not single_flight.is_busy("telegram", user_id)
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_await_telegram_drain_rescheduling_shares_single_deadline(monkeypatch):
    """Rescheduled drain_runner tasks must share one monotonic deadline, not reset per task."""
    user_id = 91004
    seen_task_ids: set[int] = set()

    async def rescheduling_process(uid, *args, **kwargs):
        current = asyncio.current_task()
        assert current is not None
        seen_task_ids.add(id(current))
        handlers.user_message_buffers.pop(uid, None)
        await asyncio.sleep(0.06)
        # Re-enqueue normal buffer so drain_runner hits `break` after the turn
        # and spawns a brand-new replacement Task in outer `finally`.
        handlers.user_message_buffers[uid] = [f"turn-{len(seen_task_ids) + 1}"]

    monkeypatch.setattr(handlers, "process_buffered_messages", rescheduling_process)

    lease = single_flight.try_claim("telegram", user_id)
    assert lease is not None
    handlers.user_message_buffers[user_id] = ["first"]
    handlers.user_message_buffer_leases[user_id] = lease
    handlers._schedule_telegram_drain_runner_locked(user_id, MagicMock(), None, initial_delay=0.0)

    loop = asyncio.get_running_loop()
    start = loop.time()
    with pytest.raises(TimeoutError):
        await await_telegram_drain(user_id, timeout=0.16)
    elapsed = loop.time() - start

    # Must span multiple distinct rescheduled tasks yet bound the whole loop near 0.16s.
    assert len(seen_task_ids) >= 2
    assert elapsed < 0.6
    assert user_id not in handlers.user_processing_tasks
    assert not handlers._has_user_turn_work(user_id)
    assert user_id not in handlers.user_message_buffer_leases
    assert not single_flight.is_busy("telegram", user_id)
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
        # Enqueue a follow-up normal turn before returning; normal turns break out of the
        # loop and spawn a brand-new drain_runner Task in outer finally.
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
    assert user_id not in handlers.user_processing_tasks
    assert not single_flight.is_busy("telegram", user_id)
    assert _pending_other_tasks() == []

    # Now verify exception propagation + cleanup of any queued follow-up work
    async def crashing_process(uid, *args, **kwargs):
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

    assert user_id not in handlers.user_processing_tasks
    assert not handlers._has_user_turn_work(user_id)
    assert user_id not in handlers.user_message_buffer_leases
    assert not single_flight.is_busy("telegram", user_id)
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_await_telegram_drain_fails_loudly_when_nothing_scheduled():
    with pytest.raises(AssertionError, match="Expected Telegram drain runner to be scheduled"):
        await await_telegram_drain(91006, timeout=1.0, require_scheduled=True)


@pytest.mark.asyncio
async def test_await_max_user_task_lifecycle_timeout_cancel_and_exception():
    """Verify await_max_user_task handles normal completion, exception, timeout, and cancellation."""
    app = MaxBotApplication(client=AsyncMock())

    # 1. Normal completion
    uid_ok = 92001
    lease_ok = single_flight.try_claim("max", uid_ok)
    assert lease_ok is not None
    finished = False

    async def ok_coro():
        nonlocal finished
        await asyncio.sleep(0.01)
        finished = True

    app.spawn_ai_user_task(uid_ok, ok_coro(), lease_ok)
    await await_max_user_task(app, uid_ok, timeout=5.0)
    assert finished is True
    assert uid_ok not in app.user_tasks
    assert not single_flight.is_busy("max", uid_ok)

    # 2. Exception propagation + lease release
    uid_err = 92002
    lease_err = single_flight.try_claim("max", uid_err)
    assert lease_err is not None

    async def err_coro():
        raise RuntimeError("max task crash")

    app.spawn_ai_user_task(uid_err, err_coro(), lease_err)
    with pytest.raises(RuntimeError, match="max task crash"):
        await await_max_user_task(app, uid_err, timeout=5.0)
    assert uid_err not in app.user_tasks
    assert not single_flight.is_busy("max", uid_err)

    # 3. Timeout cleanup + lease release
    uid_to = 92003
    lease_to = single_flight.try_claim("max", uid_to)
    assert lease_to is not None

    async def hanging_coro():
        await asyncio.Event().wait()

    app.spawn_ai_user_task(uid_to, hanging_coro(), lease_to)
    with pytest.raises(TimeoutError):
        await await_max_user_task(app, uid_to, timeout=0.05)
    assert uid_to not in app.user_tasks
    assert not single_flight.is_busy("max", uid_to)
    assert _pending_other_tasks() == []

    # 4. External cancellation cleanup + lease release
    uid_cancel = 92004
    lease_cancel = single_flight.try_claim("max", uid_cancel)
    assert lease_cancel is not None
    app.spawn_ai_user_task(uid_cancel, hanging_coro(), lease_cancel)

    waiter = asyncio.create_task(await_max_user_task(app, uid_cancel, timeout=10.0))
    await asyncio.sleep(0.02)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert uid_cancel not in app.user_tasks
    assert not single_flight.is_busy("max", uid_cancel)
    assert _pending_other_tasks() == []
