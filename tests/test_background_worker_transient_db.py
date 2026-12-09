from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncpg.exceptions as asyncpg_exc
import pytest
from sqlalchemy.exc import DBAPIError, DisconnectionError, InterfaceError, OperationalError

os.environ.setdefault("BOT_TOKEN", "test")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("BASE_WEBHOOK_URL", "https://example.test")

import background_worker
import main as bot_main


class _FakePgError(Exception):
    def __init__(self, message: str, *, sqlstate: str | None = None, pgcode: str | None = None):
        super().__init__(message)
        if sqlstate is not None:
            self.sqlstate = sqlstate
        if pgcode is not None:
            self.pgcode = pgcode


@pytest.mark.parametrize(
    "exc",
    [
        asyncpg_exc.CannotConnectNowError("the database system is in recovery mode"),
        asyncpg_exc.CannotConnectNowError("the database system is not yet accepting connections"),
        asyncpg_exc.AdminShutdownError("terminating connection due to administrator command"),
        asyncpg_exc.CrashShutdownError("terminating connection due to crash of another server process"),
        asyncpg_exc.ConnectionDoesNotExistError("connection does not exist"),
        asyncpg_exc.ConnectionFailureError("connection failure"),
        asyncpg_exc.TooManyConnectionsError("sorry, too many clients already"),
        DBAPIError(
            "SELECT 1",
            {},
            asyncpg_exc.CannotConnectNowError("the database system is in recovery mode"),
            connection_invalidated=False,
        ),
        OperationalError("SELECT 1", {}, Exception("db down")),
        InterfaceError("SELECT 1", {}, Exception("interface closed")),
        DisconnectionError("pool disconnected"),
        ConnectionRefusedError("Connection refused"),
        _FakePgError("recovery", sqlstate="57P03"),
        _FakePgError("admin shutdown", pgcode="57P01"),
        RuntimeError("the database system is starting up"),
        RuntimeError("the database system is shutting down"),
    ],
)
def test_is_transient_db_error_recognizes_recovery_and_connection_errors(exc):
    assert background_worker._is_transient_db_error(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        asyncpg_exc.DiskFullError('could not extend file "base/52228/58710": No space left on device'),
        DBAPIError(
            "INSERT INTO ai_logs ...",
            {},
            asyncpg_exc.DiskFullError('could not extend file "base/52228/58710": No space left on device'),
            connection_invalidated=False,
        ),
        _FakePgError("disk full", sqlstate="53100"),
        ValueError("Не удалось извлечь текст из файла."),
        TimeoutError("Telegram get_file timed out"),
        RuntimeError("unexpected parser crash"),
    ],
)
def test_is_transient_db_error_does_not_suppress_disk_full_or_app_errors(exc):
    assert background_worker._is_transient_db_error(exc) is False


def test_is_transient_db_error_handles_nested_cause_and_cycles():
    root = asyncpg_exc.CannotConnectNowError("the database system is in recovery mode")
    outer = RuntimeError("wrapper")
    outer.__cause__ = root
    assert background_worker._is_transient_db_error(outer) is True

    # Ensure cyclic exception links terminate safely
    a = RuntimeError("cycle a")
    b = RuntimeError("cycle b")
    a.__cause__ = b
    b.__cause__ = a
    assert background_worker._is_transient_db_error(a) is False


@pytest.mark.asyncio
async def test_process_queue_recovers_silently_from_short_pg_recovery_mode(monkeypatch):
    attempts = 0

    async def fake_claim():
        nonlocal attempts
        attempts += 1
        if attempts <= 3:
            raise asyncpg_exc.CannotConnectNowError("the database system is in recovery mode")
        if attempts == 4:
            return None
        raise asyncio.CancelledError

    notify_mock = AsyncMock()
    sleep_delays: list[float] = []

    async def fake_sleep(delay):
        sleep_delays.append(delay)

    monkeypatch.setattr(background_worker, "_claim_next_indexing_job", fake_claim)
    monkeypatch.setattr(background_worker, "notify_admins_about_error", notify_mock)
    monkeypatch.setattr(background_worker.asyncio, "sleep", fake_sleep)

    with pytest.raises(asyncio.CancelledError):
        await background_worker.process_queue(SimpleNamespace())

    assert attempts == 5
    assert sleep_delays[:3] == [background_worker.TRANSIENT_DB_RETRY_DELAY] * 3
    assert sleep_delays[3] == 10
    notify_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_process_queue_alerts_only_at_threshold_for_extended_pg_recovery(monkeypatch):
    attempts = 0

    async def fake_claim():
        nonlocal attempts
        attempts += 1
        if attempts <= background_worker.TRANSIENT_DB_ALERT_THRESHOLD:
            raise asyncpg_exc.CannotConnectNowError("the database system is in recovery mode")
        raise asyncio.CancelledError

    notify_mock = AsyncMock()
    monkeypatch.setattr(background_worker, "_claim_next_indexing_job", fake_claim)
    monkeypatch.setattr(background_worker, "notify_admins_about_error", notify_mock)
    monkeypatch.setattr(background_worker.asyncio, "sleep", AsyncMock())

    with pytest.raises(asyncio.CancelledError):
        await background_worker.process_queue(SimpleNamespace())

    assert notify_mock.await_count == 1
    assert notify_mock.await_args.kwargs["title"] == "Повторный сбой подключения к БД"
    assert notify_mock.await_args.kwargs["stage"] == "process_queue"


@pytest.mark.asyncio
async def test_process_queue_immediately_alerts_on_disk_full_error(monkeypatch):
    attempts = 0

    async def fake_claim():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise asyncpg_exc.DiskFullError("could not extend file: No space left on device")
        raise asyncio.CancelledError

    notify_mock = AsyncMock()
    monkeypatch.setattr(background_worker, "_claim_next_indexing_job", fake_claim)
    monkeypatch.setattr(background_worker, "notify_admins_about_error", notify_mock)
    monkeypatch.setattr(background_worker.asyncio, "sleep", AsyncMock())

    with pytest.raises(asyncio.CancelledError):
        await background_worker.process_queue(SimpleNamespace())

    assert notify_mock.await_count == 1
    assert notify_mock.await_args.kwargs["title"] == "Критический сбой очереди индексации"


@pytest.mark.asyncio
async def test_process_mailings_survives_pg_recovery_mode_without_crashing(monkeypatch):
    attempts = 0

    async def fake_refresh(_session_maker):
        nonlocal attempts
        attempts += 1
        if attempts <= 6:
            raise asyncpg_exc.CannotConnectNowError("the database system is in recovery mode")
        raise asyncio.CancelledError

    notify_mock = AsyncMock()
    sleep_delays: list[float] = []

    async def fake_sleep(delay):
        sleep_delays.append(delay)

    monkeypatch.setattr(background_worker, "refresh_translation_cache", fake_refresh)
    monkeypatch.setattr(background_worker, "notify_admins_about_error", notify_mock)
    monkeypatch.setattr(background_worker.asyncio, "sleep", fake_sleep)

    with pytest.raises(asyncio.CancelledError):
        await background_worker.process_mailings(SimpleNamespace())

    assert attempts == 7
    assert sleep_delays.count(background_worker.TRANSIENT_DB_RETRY_DELAY) == 6
    # Only the 5th consecutive failure triggers a single repeated-DB-failure alert; worker stays alive
    assert notify_mock.await_count == 1
    assert notify_mock.await_args.kwargs["title"] == "Повторный сбой подключения к БД"
    assert notify_mock.await_args.kwargs["stage"] == "process_mailings"


@pytest.mark.asyncio
async def test_process_mailings_still_propagates_disk_full_error(monkeypatch):
    async def fake_refresh(_session_maker):
        raise asyncpg_exc.DiskFullError("No space left on device")

    monkeypatch.setattr(background_worker, "refresh_translation_cache", fake_refresh)
    monkeypatch.setattr(background_worker.asyncio, "sleep", AsyncMock())

    with pytest.raises(asyncpg_exc.DiskFullError):
        await background_worker.process_mailings(SimpleNamespace())


def test_bg_restart_count_resets_after_stable_uptime_window():
    count = 0
    # Rapid crash loop increments continuously
    for elapsed in (5.0, 10.0, 20.0, 40.0, 80.0):
        count = bot_main._compute_next_bg_restart_count(count, elapsed)
    assert count == bot_main.MAX_BG_RESTARTS

    # After running stably for >= reset window, counter resets to 1
    assert (
        bot_main._compute_next_bg_restart_count(4, bot_main.BG_RESTART_RESET_WINDOW_SECONDS)
        == 1
    )
    assert (
        bot_main._compute_next_bg_restart_count(4, bot_main.BG_RESTART_RESET_WINDOW_SECONDS + 120.0)
        == 1
    )
