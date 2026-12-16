"""Non-blocking, bounded background cleanup for temporary service messages.

Deleting ephemeral UI placeholders (e.g. "Думаю...", "Анализирую изображение...")
is optional and must never block the mandatory user turn lifecycle or hold a
``single_flight`` lease after the user-visible outcome has been delivered and
persisted.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Hashable
from dataclasses import dataclass, field
import inspect
import logging
import time
from typing import Any
import weakref

from error_reporting import exception_summary

DEFAULT_MESSAGE_CLEANUP_TIMEOUT_SEC = 10.0
DEFAULT_MAX_PENDING_CLEANUPS = 256

_BENIGN_DELETE_ERROR_MARKERS = (
    "message to delete not found",
    "message can't be deleted",
    "message not found",
    "not_found",
)


def is_benign_delete_error(exc: BaseException) -> bool:
    """Return True when a delete failure indicates the message is already gone or undeletable."""
    status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    if status == 404:
        return True
    detail = f"{getattr(exc, 'message', '')} {exc}".lower()
    return any(marker in detail for marker in _BENIGN_DELETE_ERROR_MARKERS)


@dataclass
class _LoopCleanupState:
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    in_flight_keys: dict[Hashable, asyncio.Task[Any]] = field(default_factory=dict)
    closing: bool = False


def _create_eager_task(
    loop: asyncio.AbstractEventLoop,
    coro: Any,
    *,
    name: str,
) -> asyncio.Task[Any]:
    """Start ``coro`` eagerly up to its first suspending ``await`` on both uvloop and stdlib loops.

    ``uvloop.Loop.create_task`` accepts ``eager_start`` without raising ``TypeError`` in some
    versions while silently deferring execution, whereas ``asyncio.Task(..., eager_start=True)``
    executes eagerly on both stdlib and uvloop event loops (Python 3.12+).
    """
    try:
        return asyncio.Task(coro, loop=loop, name=name, eager_start=True)
    except TypeError:
        return loop.create_task(coro, name=name)


class BackgroundCleanupTracker:
    """Per-event-loop tracker for bounded, deduplicated fire-and-forget cleanup tasks."""

    def __init__(
        self,
        platform: str,
        *,
        logger: logging.Logger | None = None,
        default_timeout: float = DEFAULT_MESSAGE_CLEANUP_TIMEOUT_SEC,
        max_pending: int = DEFAULT_MAX_PENDING_CLEANUPS,
    ) -> None:
        self.platform = platform
        self.logger = logger or logging.getLogger(__name__)
        self.default_timeout = float(default_timeout)
        self.max_pending = int(max_pending)
        self._states: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopCleanupState] = (
            weakref.WeakKeyDictionary()
        )

    def _get_state(self, loop: asyncio.AbstractEventLoop) -> _LoopCleanupState:
        state = self._states.get(loop)
        if state is None:
            state = _LoopCleanupState()
            self._states[loop] = state
        return state

    def pending_count(self, loop: asyncio.AbstractEventLoop | None = None) -> int:
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return 0
        state = self._states.get(loop)
        return len(state.tasks) if state is not None else 0

    def begin_shutdown(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        if not loop.is_closed():
            self._get_state(loop).closing = True

    def reopen(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        if loop is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        state = self._states.get(loop)
        if state is not None:
            state.closing = False

    def schedule(
        self,
        operation_factory: Callable[[], Awaitable[Any]],
        *,
        label: str,
        timeout: float | None = None,
        dedup_key: Hashable | None = None,
    ) -> asyncio.Task[Any] | None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.logger.warning(
                "Skipped %s message cleanup (%s): no running event loop",
                self.platform,
                label,
            )
            return None

        if loop.is_closed():
            return None

        state = self._get_state(loop)
        if state.closing:
            self.logger.debug(
                "Skipped %s message cleanup (%s): shutdown in progress",
                self.platform,
                label,
            )
            return None
        if dedup_key is not None:
            existing = state.in_flight_keys.get(dedup_key)
            if existing is not None and not existing.done():
                self.logger.debug(
                    "Skipped duplicate in-flight %s message cleanup (%s)",
                    self.platform,
                    label,
                )
                return existing

        if len(state.tasks) >= self.max_pending:
            self.logger.warning(
                "Skipped %s message cleanup (%s): pending limit reached (%s)",
                self.platform,
                label,
                self.max_pending,
            )
            return None

        effective_timeout = self.default_timeout if timeout is None else max(0.0, float(timeout))
        task_name = f"{self.platform}-msg-cleanup:{label}"

        async def _run_cleanup() -> None:
            try:
                async with asyncio.timeout(effective_timeout):
                    await operation_factory()
            except asyncio.CancelledError:
                self.logger.info(
                    "Cancelled %s message cleanup (%s)",
                    self.platform,
                    label,
                )
                raise
            except TimeoutError:
                self.logger.warning(
                    "Timed out %s message cleanup (%s) after %.2fs",
                    self.platform,
                    label,
                    effective_timeout,
                )
            except Exception as exc:
                if is_benign_delete_error(exc):
                    self.logger.info(
                        "Ignored benign %s message cleanup error (%s): %s: %s",
                        self.platform,
                        label,
                        type(exc).__name__,
                        exception_summary(exc),
                    )
                else:
                    self.logger.warning(
                        "Failed %s message cleanup (%s): %s: %s",
                        self.platform,
                        label,
                        type(exc).__name__,
                        exception_summary(exc),
                    )

        coro = _run_cleanup()
        try:
            task = _create_eager_task(loop, coro, name=task_name)
        except BaseException:
            if inspect.getcoroutinestate(coro) == inspect.CORO_CREATED:
                coro.close()
            raise

        if task.done():
            if not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    self.logger.warning(
                        "Unexpected base exception in %s message cleanup (%s): %s",
                        self.platform,
                        label,
                        type(exc).__name__,
                    )
            return task

        state.tasks.add(task)
        if dedup_key is not None:
            state.in_flight_keys[dedup_key] = task

        def _on_done(done_task: asyncio.Task[Any]) -> None:
            state.tasks.discard(done_task)
            if dedup_key is not None and state.in_flight_keys.get(dedup_key) is done_task:
                state.in_flight_keys.pop(dedup_key, None)
            if not done_task.cancelled():
                try:
                    exc = done_task.exception()
                except BaseException:
                    exc = None
                if exc is not None:
                    self.logger.warning(
                        "Unexpected base exception in %s message cleanup (%s): %s",
                        self.platform,
                        label,
                        type(exc).__name__,
                    )

        task.add_done_callback(_on_done)
        return task

    async def wait_all(self, *, timeout: float = 5.0) -> None:
        loop = asyncio.get_running_loop()
        state = self._states.get(loop)
        if state is None or not state.tasks:
            return
        deadline = time.monotonic() + max(0.0, float(timeout))
        while state.tasks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for {len(state.tasks)} {self.platform} message cleanup task(s)"
                )
            snapshot = list(state.tasks)
            _, pending = await asyncio.wait(snapshot, timeout=remaining)
            if pending:
                raise TimeoutError(
                    f"Timed out waiting for {len(pending)} {self.platform} message cleanup task(s)"
                )

    async def cancel_pending(self, *, timeout: float = 5.0, close: bool = False) -> int:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return 0
        state = self._get_state(loop) if close else self._states.get(loop)
        if state is None:
            return 0
        if close:
            state.closing = True
        if not state.tasks:
            return 0

        cancelled_tasks: set[asyncio.Task[Any]] = set()
        deadline = time.monotonic() + max(0.0, float(timeout))
        for _ in range(5):
            pending = [t for t in state.tasks if not t.done()]
            if not pending:
                break
            for task in pending:
                if task.cancel():
                    cancelled_tasks.add(task)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.logger.warning(
                    "Timed out cancelling %s %s message cleanup task(s)",
                    len(pending),
                    self.platform,
                )
                break
            done, still_pending = await asyncio.wait(pending, timeout=remaining)
            for done_task in done:
                if not done_task.cancelled():
                    try:
                        done_task.exception()
                    except BaseException:
                        pass
            if still_pending:
                self.logger.warning(
                    "Timed out cancelling %s %s message cleanup task(s)",
                    len(still_pending),
                    self.platform,
                )
                break

        if cancelled_tasks:
            self.logger.info(
                "Cancelled %s pending %s message cleanup task(s)",
                len(cancelled_tasks),
                self.platform,
            )
        return len(cancelled_tasks)
