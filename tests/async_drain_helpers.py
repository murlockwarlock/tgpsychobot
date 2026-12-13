"""Deterministic helpers for awaiting and cleaning up background user turn tasks in tests.

Why not ``asyncio.sleep(...)`` or plain ``asyncio.wait_for(task, timeout)``?
1. Fixed sleeps race against Telegram's ``drain_runner`` debounce (``initial_delay=0.8``)
   plus DB/AI/SendMessage latency on busy CI runners.
2. In ``handlers._schedule_telegram_drain_runner_locked``, ``await asyncio.sleep(initial_delay)``
   runs *before* the ``try/finally`` block of ``drain_runner()``. Cancelling the task
   directly via ``asyncio.wait_for`` during ``initial_delay`` bypasses ``finally``, leaking
   ``user_processing_tasks``, ``user_message_buffers``, ``user_message_buffer_leases``,
   and the ``single_flight`` lease.
3. Waiting across rescheduled ``drain_runner`` handoffs must share a single monotonic
   deadline rather than extending the timeout for each rescheduled task.

These helpers wait with non-cancelling ``asyncio.wait`` against one shared deadline and
delegate cancellation/cleanup to ``handlers._invalidate_telegram_dialogue_runtime_state``
and ``handlers._cancel_task``.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Iterable
from typing import Any


async def _cancel_and_settle_task(task: asyncio.Task[Any]) -> None:
    """Cancel a task if still running, or retrieve its exception if already done."""
    if task is asyncio.current_task():
        return
    if not task.done():
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    elif not task.cancelled():
        # Retrieve exception so Python does not emit 'Task exception was never retrieved'
        # while the caller is handling TimeoutError or CancelledError.
        try:
            task.exception()
        except Exception:
            pass


async def cleanup_telegram_user_runtime(
    user_id: int,
    *,
    extra_tasks: Iterable[asyncio.Task[Any]] = (),
) -> None:
    """Atomically stop and clear Telegram drain_runner state and single_flight lease for a user."""
    import handlers

    observed: list[asyncio.Task[Any]] = [t for t in extra_tasks if t is not None]

    # Repeat defensively in case a shutting-down runner spawned a replacement task
    # right before invalidation acquired the scheduling lock.
    for _ in range(10):
        existing = handlers.user_processing_tasks.get(user_id)
        if existing is not None and existing not in observed:
            observed.append(existing)
        try:
            await handlers._invalidate_telegram_dialogue_runtime_state(user_id)
        except Exception:
            # Never mask the caller's TimeoutError/CancelledError during cleanup.
            pass
        if (
            user_id not in handlers.user_processing_tasks
            and not handlers._has_user_turn_work(user_id)
            and user_id not in handlers.user_message_buffer_leases
        ):
            break

    for task in observed:
        await _cancel_and_settle_task(task)


async def cleanup_all_telegram_runtime() -> None:
    """Reset all tracked Telegram drain_runner state, locks, and single_flight leases.

    Avoids importing ``handlers`` or ``ai_request_singleflight`` if a test never loaded them.
    """
    handlers_mod = sys.modules.get("handlers")
    if handlers_mod is not None:
        user_ids: set[Any] = set()
        user_ids.update(handlers_mod.user_processing_tasks.keys())
        user_ids.update(handlers_mod.user_message_buffers.keys())
        user_ids.update(handlers_mod.user_message_buffer_leases.keys())
        user_ids.update(handlers_mod.user_isolated_turn_queues.keys())
        for uid in list(user_ids):
            await cleanup_telegram_user_runtime(uid)
        handlers_mod.user_scheduling_locks.clear()

    sf_mod = sys.modules.get("ai_request_singleflight")
    if sf_mod is not None:
        sf_mod.single_flight.clear()


async def await_telegram_drain(
    user_id: int,
    *,
    timeout: float = 10.0,
    require_scheduled: bool = True,
    verify_idle: bool = True,
) -> None:
    """Deterministically await Telegram ``drain_runner`` (including rescheduled turns).

    - Uses a single monotonic deadline across the entire wait loop.
    - Uses non-cancelling ``asyncio.wait`` so timeout/cancellation always cleans up via
      ``handlers._invalidate_telegram_dialogue_runtime_state`` (preventing leaks when
      ``drain_runner`` is still inside ``initial_delay`` before ``try/finally``).
    - Propagates exceptions raised by ``drain_runner`` after cleaning up residual state.
    - Optionally verifies post-conditions (no task, no pending work, no buffer lease,
      and ``single_flight`` released).
    """
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout}")

    import handlers
    from ai_request_singleflight import single_flight

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    observed_tasks: list[asyncio.Task[Any]] = []

    while True:
        task = handlers.user_processing_tasks.get(user_id)
        if task is None:
            if handlers._has_user_turn_work(user_id):
                remaining = deadline - loop.time()
                if remaining <= 0:
                    await cleanup_telegram_user_runtime(user_id, extra_tasks=observed_tasks)
                    raise TimeoutError(
                        f"Timed out waiting for Telegram drain runner handoff for user_id={user_id} after {timeout:.2f}s"
                    )
                try:
                    await asyncio.sleep(min(0.005, remaining))
                except asyncio.CancelledError:
                    await cleanup_telegram_user_runtime(user_id, extra_tasks=observed_tasks)
                    raise
                continue
            if require_scheduled and not observed_tasks:
                raise AssertionError(
                    f"Expected Telegram drain runner to be scheduled for user_id={user_id}"
                )
            break

        if task not in observed_tasks:
            observed_tasks.append(task)

        remaining = deadline - loop.time()
        if remaining <= 0:
            await cleanup_telegram_user_runtime(user_id, extra_tasks=observed_tasks)
            raise TimeoutError(
                f"Timed out waiting for Telegram drain runner for user_id={user_id} after {timeout:.2f}s"
            )

        try:
            done, _ = await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError:
            await cleanup_telegram_user_runtime(user_id, extra_tasks=observed_tasks)
            raise

        if task not in done:
            await cleanup_telegram_user_runtime(user_id, extra_tasks=observed_tasks)
            raise TimeoutError(
                f"Timed out waiting for Telegram drain runner for user_id={user_id} after {timeout:.2f}s"
            )

        try:
            task.result()
        except BaseException:
            await cleanup_telegram_user_runtime(user_id, extra_tasks=observed_tasks)
            raise

        # If a cancelled/finished task was somehow left registered, stop spinning.
        if handlers.user_processing_tasks.get(user_id) is task:
            await cleanup_telegram_user_runtime(user_id, extra_tasks=observed_tasks)
            raise AssertionError(
                f"Finished Telegram drain runner task remained registered for user_id={user_id}"
            )

    if verify_idle:
        assert user_id not in handlers.user_processing_tasks, (
            f"Leaked user_processing_tasks entry for user_id={user_id}"
        )
        assert not handlers._has_user_turn_work(user_id), (
            f"Unprocessed Telegram turn work remained for user_id={user_id}"
        )
        assert user_id not in handlers.user_message_buffer_leases, (
            f"Leaked user_message_buffer_leases entry for user_id={user_id}"
        )
        assert not single_flight.is_busy("telegram", user_id), (
            f"Leaked telegram single_flight lease for user_id={user_id}"
        )


async def cleanup_max_user_task(
    app: Any,
    user_id: int,
    *,
    extra_tasks: Iterable[asyncio.Task[Any]] = (),
) -> None:
    """Cancel and settle tracked MAX user task(s) cleanly."""
    observed: list[asyncio.Task[Any]] = [t for t in extra_tasks if t is not None]
    existing = app.user_tasks.get(user_id)
    if existing is not None and existing not in observed:
        observed.append(existing)

    for task in observed:
        await _cancel_and_settle_task(task)

    # Allow done callbacks to pop app.user_tasks; pop explicitly if still pointing to cleaned task.
    await asyncio.sleep(0)
    if app.user_tasks.get(user_id) in observed:
        app.user_tasks.pop(user_id, None)


async def await_max_user_task(
    app: Any,
    user_id: int,
    *,
    timeout: float = 10.0,
    require_scheduled: bool = True,
    verify_idle: bool = True,
) -> None:
    """Deterministically await a MAX ``MaxBotApplication.user_tasks[user_id]`` task.

    - Uses one shared monotonic deadline across the whole wait.
    - Uses non-cancelling ``asyncio.wait`` and explicit cleanup on timeout/cancellation.
    - Flushes done callbacks so ``app.user_tasks[user_id]`` is popped before returning or raising.
    """
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout}")

    from ai_request_singleflight import single_flight

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    observed_tasks: list[asyncio.Task[Any]] = []

    while True:
        task = app.user_tasks.get(user_id)
        if task is None:
            if require_scheduled and not observed_tasks:
                raise AssertionError(
                    f"Expected MAX user task to be scheduled for user_id={user_id}"
                )
            break

        if task not in observed_tasks:
            observed_tasks.append(task)

        remaining = deadline - loop.time()
        if remaining <= 0:
            await cleanup_max_user_task(app, user_id, extra_tasks=observed_tasks)
            raise TimeoutError(
                f"Timed out waiting for MAX user task for user_id={user_id} after {timeout:.2f}s"
            )

        try:
            done, _ = await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError:
            await cleanup_max_user_task(app, user_id, extra_tasks=observed_tasks)
            raise

        if task not in done:
            await cleanup_max_user_task(app, user_id, extra_tasks=observed_tasks)
            raise TimeoutError(
                f"Timed out waiting for MAX user task for user_id={user_id} after {timeout:.2f}s"
            )

        # Let add_done_callback pop app.user_tasks[user_id] before checking result/looping.
        if app.user_tasks.get(user_id) is task:
            await asyncio.sleep(0)

        try:
            task.result()
        except BaseException:
            await cleanup_max_user_task(app, user_id, extra_tasks=observed_tasks)
            raise

        if app.user_tasks.get(user_id) is task:
            app.user_tasks.pop(user_id, None)

    if verify_idle:
        assert user_id not in app.user_tasks, (
            f"Leaked app.user_tasks entry for user_id={user_id}"
        )
        assert not single_flight.is_busy("max", user_id), (
            f"Leaked max single_flight lease for user_id={user_id}"
        )
