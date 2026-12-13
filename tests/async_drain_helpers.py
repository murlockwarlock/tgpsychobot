"""Deterministic helpers for awaiting and diagnosing background user turn tasks in tests.

Design invariants:
- Never mask runtime leaks or broken done-callbacks: normal completion paths strictly
  assert that production code itself cleared ``handlers.user_processing_tasks``,
  ``user_message_buffers``, ``user_message_buffer_leases``, ``MaxBotApplication.user_tasks``,
  ``MaxBotApplication.background_tasks``, and ``single_flight`` leases.
- Wait against a single monotonic deadline (optionally injectable ``clock`` for
  deterministic unit tests) across rescheduled ``drain_runner`` tasks.
- Use non-cancelling ``asyncio.wait`` so timeouts/cancellations delegate cleanup to
  ``handlers._invalidate_telegram_dialogue_runtime_state`` (avoiding bypassed
  ``try/finally`` when ``drain_runner`` is still inside ``initial_delay``).
- Bound cleanup itself with ``cleanup_timeout`` and never swallow cleanup failures:
  if cleanup raises, times out on a hung task, or leaves runtime invariants violated,
  raise ``DrainCleanupError`` chained ``from primary_exc`` so the primary error is
  preserved and cleanup failures can never pass silently.
- Keep forced cross-test reset (``reset_telegram_runtime_for_test_isolation``) strictly
  separate from runtime-idle verification (``assert_*_runtime_idle``).
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable, Iterable
from typing import Any


DEFAULT_CLEANUP_TIMEOUT = 5.0


class DrainCleanupError(Exception):
    """Raised when abnormal-exit cleanup fails, times out, or violates runtime invariants.

    Intentionally inherits from ``Exception`` directly (not ``TimeoutError``,
    ``RuntimeError``, or ``AssertionError``) so cleanup failures cannot silently match
    ``pytest.raises(TimeoutError)`` or ``pytest.raises(RuntimeError)``.
    """


def collect_telegram_user_leaks(
    user_id: int,
    *,
    observed_tasks: Iterable[asyncio.Task[Any]] = (),
) -> list[str]:
    """Read-only check for leftover Telegram drain_runner state or single_flight lease."""
    import handlers
    from ai_request_singleflight import single_flight

    leaks: list[str] = []
    if user_id in handlers.user_processing_tasks:
        leaks.append(f"user_processing_tasks still contains user_id={user_id}")
    if handlers._has_user_turn_work(user_id):
        leaks.append(f"unprocessed turn work remains for user_id={user_id}")
    if user_id in handlers.user_message_buffer_leases:
        leaks.append(f"user_message_buffer_leases still contains user_id={user_id}")
    if single_flight.is_busy("telegram", user_id):
        leaks.append(f"telegram single_flight lease still active for user_id={user_id}")
    for task in observed_tasks:
        if task is not None and not task.done():
            leaks.append(f"observed Telegram task {task.get_name()!r} is still running")
    return leaks


def assert_telegram_runtime_idle(
    user_id: int,
    *,
    observed_tasks: Iterable[asyncio.Task[Any]] = (),
) -> None:
    """Strictly verify production Telegram drain runtime left zero tasks, work, or leases."""
    leaks = collect_telegram_user_leaks(user_id, observed_tasks=observed_tasks)
    if leaks:
        raise AssertionError(
            f"Telegram runtime is not idle for user_id={user_id}: {'; '.join(leaks)}"
        )


def collect_max_user_leaks(
    app: Any,
    user_id: int,
    *,
    observed_tasks: Iterable[asyncio.Task[Any]] = (),
) -> list[str]:
    """Read-only check for leftover MAX task tracking or single_flight lease."""
    from ai_request_singleflight import single_flight

    leaks: list[str] = []
    if user_id in app.user_tasks:
        leaks.append(f"app.user_tasks still contains user_id={user_id}")
    for task in observed_tasks:
        if task is None:
            continue
        if not task.done():
            leaks.append(f"observed MAX task {task.get_name()!r} is still running")
        if task in app.background_tasks:
            leaks.append(f"app.background_tasks still contains {task.get_name()!r}")
    if single_flight.is_busy("max", user_id):
        leaks.append(f"max single_flight lease still active for user_id={user_id}")
    return leaks


def assert_max_runtime_idle(
    app: Any,
    user_id: int,
    *,
    observed_tasks: Iterable[asyncio.Task[Any]] = (),
) -> None:
    """Strictly verify production MAX runtime left zero tasks or leases."""
    leaks = collect_max_user_leaks(app, user_id, observed_tasks=observed_tasks)
    if leaks:
        raise AssertionError(
            f"MAX runtime is not idle for user_id={user_id}: {'; '.join(leaks)}"
        )


def collect_global_runtime_leaks() -> list[str]:
    """Read-only audit of global Telegram drain dicts and single_flight active leases.

    Avoids importing modules that a test never loaded.
    """
    leaks: list[str] = []
    handlers_mod = sys.modules.get("handlers")
    if handlers_mod is not None:
        if handlers_mod.user_processing_tasks:
            leaks.append(f"user_processing_tasks={sorted(handlers_mod.user_processing_tasks.keys())}")
        if handlers_mod.user_message_buffers:
            leaks.append(f"user_message_buffers={sorted(handlers_mod.user_message_buffers.keys())}")
        if handlers_mod.user_message_buffer_leases:
            leaks.append(
                f"user_message_buffer_leases={sorted(handlers_mod.user_message_buffer_leases.keys())}"
            )
        non_empty_isolated = [
            uid for uid, q in handlers_mod.user_isolated_turn_queues.items() if q
        ]
        if non_empty_isolated:
            leaks.append(f"user_isolated_turn_queues={sorted(non_empty_isolated)}")

    sf_mod = sys.modules.get("ai_request_singleflight")
    if sf_mod is not None:
        with sf_mod.single_flight._lock:
            active_keys = sorted(sf_mod.single_flight._active_leases.keys())
        if active_keys:
            leaks.append(f"single_flight._active_leases={active_keys}")
    return leaks


def assert_global_runtime_idle() -> None:
    """Fail loudly if a test finished leaving leaked Telegram drain state or single_flight leases."""
    leaks = collect_global_runtime_leaks()
    if leaks:
        raise AssertionError(f"Leaked runtime state after test: {'; '.join(leaks)}")


async def _cancel_and_settle_task(
    task: asyncio.Task[Any],
    *,
    cleanup_timeout: float,
    primary_task: asyncio.Task[Any] | None = None,
) -> list[str]:
    """Cancel a task with a bounded timeout and report any cancellation failure or hang."""
    if task is asyncio.current_task():
        return []
    errors: list[str] = []
    if not task.done():
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=max(cleanup_timeout, 0.0))
        if task not in done:
            errors.append(
                f"task {task.get_name()!r} did not finish cancellation within {cleanup_timeout:.2f}s"
            )
            return errors

    if not task.cancelled():
        exc = task.exception()
        if exc is not None and task is not primary_task:
            errors.append(
                f"task {task.get_name()!r} raised {type(exc).__name__}: {exc} during cleanup"
            )
    return errors


async def cleanup_telegram_user_runtime(
    user_id: int,
    *,
    extra_tasks: Iterable[asyncio.Task[Any]] = (),
    cleanup_timeout: float = DEFAULT_CLEANUP_TIMEOUT,
    primary_task: asyncio.Task[Any] | None = None,
) -> None:
    """Stop and validate cleanup of Telegram drain_runner state for one user.

    By contract, ``handlers._invalidate_telegram_dialogue_runtime_state(user_id)``
    acquires ``_get_user_scheduling_lock(user_id)`` (the same lock held by
    ``drain_runner``'s ``finally`` before rescheduling), atomically clears task/buffer/
    isolated-queue/lease state, releases ``single_flight``, and cancels+awaits the task.
    A single bounded invocation must therefore leave the user's runtime idle; any
    exception, hang, or leftover state is reported explicitly via ``DrainCleanupError``.
    """
    if cleanup_timeout <= 0:
        raise ValueError(f"cleanup_timeout must be positive, got {cleanup_timeout}")

    import handlers

    loop = asyncio.get_running_loop()
    cleanup_deadline = loop.time() + cleanup_timeout
    observed: list[asyncio.Task[Any]] = [t for t in extra_tasks if t is not None]
    existing = handlers.user_processing_tasks.get(user_id)
    if existing is not None and existing not in observed:
        observed.append(existing)

    errors: list[str] = []

    inv_task = asyncio.create_task(
        handlers._invalidate_telegram_dialogue_runtime_state(user_id),
        name=f"invalidate-tg-{user_id}",
    )
    remaining = max(cleanup_deadline - loop.time(), 0.0)
    done, _ = await asyncio.wait({inv_task}, timeout=remaining)
    if inv_task not in done:
        inv_task.cancel()
        try:
            await asyncio.wait({inv_task}, timeout=0.05)
        finally:
            if inv_task.done() and not inv_task.cancelled():
                inv_task.exception()
        errors.append(
            f"handlers._invalidate_telegram_dialogue_runtime_state({user_id}) "
            f"timed out after {cleanup_timeout:.2f}s (hung un-cancellable task)"
        )
    elif not inv_task.cancelled():
        exc = inv_task.exception()
        if exc is not None:
            errors.append(
                f"invalidation raised {type(exc).__name__}: {exc}"
            )
    else:
        errors.append("invalidation task was cancelled unexpectedly")

    # Settle any previously observed task that was already replaced before invalidation.
    for task in observed:
        if task is primary_task and task.done():
            continue
        remaining = max(cleanup_deadline - loop.time(), 0.0)
        errors.extend(
            await _cancel_and_settle_task(
                task,
                cleanup_timeout=remaining,
                primary_task=primary_task,
            )
        )

    leaks = collect_telegram_user_leaks(user_id, observed_tasks=observed)
    errors.extend(leaks)

    if errors:
        raise DrainCleanupError(
            f"Telegram runtime cleanup failed for user_id={user_id}: {'; '.join(errors)}"
        )


async def reset_telegram_runtime_for_test_isolation(
    *,
    cleanup_timeout: float = DEFAULT_CLEANUP_TIMEOUT,
) -> None:
    """Forced isolation reset for fixture setup/teardown ONLY.

    Do NOT call this to prove clean runtime completion; call ``assert_global_runtime_idle``
    or ``assert_telegram_runtime_idle`` BEFORE invoking this isolation reset so leaks are
    diagnosed rather than masked.
    """
    handlers_mod = sys.modules.get("handlers")
    if handlers_mod is not None:
        user_ids: set[Any] = set()
        user_ids.update(handlers_mod.user_processing_tasks.keys())
        user_ids.update(handlers_mod.user_message_buffers.keys())
        user_ids.update(handlers_mod.user_message_buffer_leases.keys())
        user_ids.update(handlers_mod.user_isolated_turn_queues.keys())
        for uid in list(user_ids):
            try:
                await cleanup_telegram_user_runtime(uid, cleanup_timeout=cleanup_timeout)
            except DrainCleanupError:
                # Best-effort forced clear so subsequent tests start from a clean slate;
                # leaks in passing tests were already surfaced by assert_global_runtime_idle().
                handlers_mod.user_processing_tasks.pop(uid, None)
                handlers_mod.user_message_buffers.pop(uid, None)
                handlers_mod.user_message_buffer_leases.pop(uid, None)
                handlers_mod.user_isolated_turn_queues.pop(uid, None)
        handlers_mod.user_scheduling_locks.clear()

    sf_mod = sys.modules.get("ai_request_singleflight")
    if sf_mod is not None:
        sf_mod.single_flight.clear()


async def await_telegram_drain(
    user_id: int,
    *,
    timeout: float = 10.0,
    cleanup_timeout: float = DEFAULT_CLEANUP_TIMEOUT,
    require_scheduled: bool = True,
    verify_idle: bool = True,
    clock: Callable[[], float] | None = None,
) -> None:
    """Deterministically await Telegram ``drain_runner`` (including rescheduled tasks).

    - Enforces one shared monotonic deadline across all rescheduled tasks.
    - Uses non-cancelling ``asyncio.wait`` and delegates abnormal-exit cleanup to
      ``cleanup_telegram_user_runtime`` (using ``_invalidate_telegram_dialogue_runtime_state``).
    - Preserves the primary exception (``TimeoutError``, ``CancelledError``, or task error);
      if cleanup itself fails or violates invariants, raises ``DrainCleanupError`` chained
      ``from primary_exc``.
    """
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout}")
    if cleanup_timeout <= 0:
        raise ValueError(f"cleanup_timeout must be positive, got {cleanup_timeout}")

    import handlers

    loop = asyncio.get_running_loop()
    now_fn = clock or loop.time
    deadline = now_fn() + timeout
    observed_tasks: list[asyncio.Task[Any]] = []

    async def _fail_with_cleanup(
        primary_exc: BaseException,
        *,
        primary_task: asyncio.Task[Any] | None = None,
    ) -> None:
        try:
            await cleanup_telegram_user_runtime(
                user_id,
                extra_tasks=observed_tasks,
                cleanup_timeout=cleanup_timeout,
                primary_task=primary_task,
            )
        except DrainCleanupError as cleanup_exc:
            raise cleanup_exc from primary_exc
        raise primary_exc

    while True:
        task = handlers.user_processing_tasks.get(user_id)
        if task is None:
            if handlers._has_user_turn_work(user_id):
                remaining = deadline - now_fn()
                if remaining <= 0:
                    await _fail_with_cleanup(
                        TimeoutError(
                            f"Timed out waiting for Telegram drain runner handoff for "
                            f"user_id={user_id} after {timeout:.2f}s"
                        )
                    )
                try:
                    await asyncio.sleep(min(0.005, remaining))
                except asyncio.CancelledError as cancel_exc:
                    await _fail_with_cleanup(cancel_exc)
                continue
            if require_scheduled and not observed_tasks:
                raise AssertionError(
                    f"Expected Telegram drain runner to be scheduled for user_id={user_id}"
                )
            break

        if task not in observed_tasks:
            observed_tasks.append(task)

        remaining = deadline - now_fn()
        if remaining <= 0:
            await _fail_with_cleanup(
                TimeoutError(
                    f"Timed out waiting for Telegram drain runner for user_id={user_id} "
                    f"after {timeout:.2f}s"
                )
            )

        try:
            done, _ = await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError as cancel_exc:
            await _fail_with_cleanup(cancel_exc)

        if task not in done:
            await _fail_with_cleanup(
                TimeoutError(
                    f"Timed out waiting for Telegram drain runner for user_id={user_id} "
                    f"after {timeout:.2f}s"
                )
            )

        try:
            task.result()
        except BaseException as task_exc:
            await _fail_with_cleanup(task_exc, primary_task=task)

        # Normal completion invariant: drain_runner's finally must have unregistered `task`.
        if handlers.user_processing_tasks.get(user_id) is task:
            await _fail_with_cleanup(
                AssertionError(
                    f"Finished Telegram drain runner task remained registered for user_id={user_id}"
                ),
                primary_task=task,
            )

    if verify_idle:
        assert_telegram_runtime_idle(user_id, observed_tasks=observed_tasks)


async def cleanup_max_user_task(
    app: Any,
    user_id: int,
    *,
    extra_tasks: Iterable[asyncio.Task[Any]] = (),
    cleanup_timeout: float = DEFAULT_CLEANUP_TIMEOUT,
    primary_task: asyncio.Task[Any] | None = None,
) -> None:
    """Emergency teardown for MAX user tasks with strict invariant verification.

    Cancels and awaits pending tasks within ``cleanup_timeout``, lets production done-callbacks
    execute, and verifies that ``app.user_tasks``, ``app.background_tasks``, and
    ``single_flight`` are clean without manually masking broken callbacks or leaked leases.
    """
    if cleanup_timeout <= 0:
        raise ValueError(f"cleanup_timeout must be positive, got {cleanup_timeout}")

    loop = asyncio.get_running_loop()
    cleanup_deadline = loop.time() + cleanup_timeout

    observed: list[asyncio.Task[Any]] = [t for t in extra_tasks if t is not None]
    existing = app.user_tasks.get(user_id)
    if existing is not None and existing not in observed:
        observed.append(existing)

    errors: list[str] = []
    for task in observed:
        if task is primary_task and task.done():
            continue
        remaining = max(cleanup_deadline - loop.time(), 0.0)
        errors.extend(
            await _cancel_and_settle_task(
                task,
                cleanup_timeout=remaining,
                primary_task=primary_task,
            )
        )

    # Flush already-scheduled done-callbacks without manually popping app.user_tasks.
    await asyncio.sleep(0)

    leaks = collect_max_user_leaks(app, user_id, observed_tasks=observed)
    errors.extend(leaks)

    if errors:
        raise DrainCleanupError(
            f"MAX runtime cleanup failed for user_id={user_id}: {'; '.join(errors)}"
        )


async def await_max_user_task(
    app: Any,
    user_id: int,
    *,
    timeout: float = 10.0,
    cleanup_timeout: float = DEFAULT_CLEANUP_TIMEOUT,
    require_scheduled: bool = True,
    verify_idle: bool = True,
    clock: Callable[[], float] | None = None,
) -> None:
    """Deterministically await ``MaxBotApplication.user_tasks[user_id]`` without masking callbacks.

    - Uses one shared monotonic deadline across the whole wait.
    - Uses non-cancelling ``asyncio.wait`` and delegates abnormal-exit cleanup to
      ``cleanup_max_user_task``, preserving the primary exception in ``__cause__`` if
      cleanup fails.
    - On normal completion, verifies that production done-callbacks themselves removed the
      task from both ``app.user_tasks`` and ``app.background_tasks`` (never calls manual pop).
    """
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout}")
    if cleanup_timeout <= 0:
        raise ValueError(f"cleanup_timeout must be positive, got {cleanup_timeout}")

    loop = asyncio.get_running_loop()
    now_fn = clock or loop.time
    deadline = now_fn() + timeout
    observed_tasks: list[asyncio.Task[Any]] = []

    async def _fail_with_cleanup(
        primary_exc: BaseException,
        *,
        primary_task: asyncio.Task[Any] | None = None,
    ) -> None:
        try:
            await cleanup_max_user_task(
                app,
                user_id,
                extra_tasks=observed_tasks,
                cleanup_timeout=cleanup_timeout,
                primary_task=primary_task,
            )
        except DrainCleanupError as cleanup_exc:
            raise cleanup_exc from primary_exc
        raise primary_exc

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

        remaining = deadline - now_fn()
        if remaining <= 0:
            await _fail_with_cleanup(
                TimeoutError(
                    f"Timed out waiting for MAX user task for user_id={user_id} "
                    f"after {timeout:.2f}s"
                )
            )

        try:
            done, _ = await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError as cancel_exc:
            await _fail_with_cleanup(cancel_exc)

        if task not in done:
            await _fail_with_cleanup(
                TimeoutError(
                    f"Timed out waiting for MAX user task for user_id={user_id} "
                    f"after {timeout:.2f}s"
                )
            )

        # Flush scheduled done-callbacks once, then verify production callbacks worked.
        await asyncio.sleep(0)

        try:
            task.result()
        except BaseException as task_exc:
            await _fail_with_cleanup(task_exc, primary_task=task)

        if app.user_tasks.get(user_id) is task:
            raise AssertionError(
                f"MAX done-callback failed to remove finished task from app.user_tasks "
                f"for user_id={user_id}"
            )
        if task in app.background_tasks:
            raise AssertionError(
                f"MAX done-callback failed to remove finished task from app.background_tasks "
                f"for user_id={user_id}"
            )

    if verify_idle:
        assert_max_runtime_idle(app, user_id, observed_tasks=observed_tasks)
