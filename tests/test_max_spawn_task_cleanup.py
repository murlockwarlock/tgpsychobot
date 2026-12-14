"""Lifecycle, cancellation, isolation, recovery, and shutdown tests for MAX background tasks.

Covers:
- MaxBotApplication.spawn_ai_user_task & spawn_user_task normal completion, exceptions,
  cancellation before runner()'s first step, cancellation while awaiting per-user lock,
  cancellation during in-flight AI execution, and task creation/registration failures.
- Generation-lease isolation: stale lease never releases a newer lease; other MAX users
  and Telegram instances remain untouched.
- Real MAX end-to-end recovery via MaxBotApplication.handle_message -> run_ai_dialogue ->
  max_ai transport double -> client.send_message after each cancellation mode.
- Real create_web_app() on_shutdown handling of polling_task and active/queued/unstarted
  background tasks with zero leaks and zero RuntimeWarnings.
"""

from __future__ import annotations

import asyncio
import gc
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

import ai_integration
import database
import max_messenger_bot.ai as max_ai
import max_messenger_bot.app as max_app_module
import max_messenger_bot.legacy as max_legacy
import max_messenger_bot.services.common as max_common
import max_messenger_bot.storage as max_storage
from ai_request_singleflight import single_flight
from database import AIConfig, Base, BotGeneralConfig, SubscriptionConfig, User
from max_messenger_bot.app import MaxBotApplication
from max_messenger_bot.models import IncomingMessage, Sender
from max_messenger_bot.storage import StorageBase
from tests.async_drain_helpers import (
    assert_global_runtime_idle,
    assert_max_runtime_idle,
    await_max_user_task,
    reset_telegram_runtime_for_test_isolation,
)


def _pending_other_tasks() -> list[asyncio.Task]:
    current = asyncio.current_task()
    return [t for t in asyncio.all_tasks() if t is not current and not t.done()]


class _RecordingMaxClient:
    """Minimal MAX client transport double recording outbound messages."""

    def __init__(self) -> None:
        self.sent_messages: list[tuple[int, str]] = []
        self.entered = False
        self.exited = False
        self.bot_name = "test_max_bot"
        self.polling_entered = asyncio.Event()
        self.polling_block = asyncio.Event()

    async def __aenter__(self) -> "_RecordingMaxClient":
        self.entered = True
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.exited = True

    async def get_me(self) -> dict:
        return {"user_id": 519010411655, "is_bot": True, "username": "test_max_bot"}

    async def get_updates(self, *args, **kwargs) -> dict:
        self.polling_entered.set()
        await self.polling_block.wait()
        return {"updates": [], "marker": None}

    async def set_commands(self, commands: list[dict]) -> None:
        return None

    async def set_webhook(self, *args, **kwargs) -> None:
        return None

    async def send_action(self, chat_id: int, action: str = "typing_on") -> None:
        return None

    async def send_message(self, chat_id: int, text: str, **kwargs) -> dict:
        self.sent_messages.append((chat_id, text))
        return {"message_id": f"mid_{len(self.sent_messages)}"}

    async def delete_message(self, message_id: str) -> None:
        return None


@pytest_asyncio.fixture(autouse=True)
async def _isolate_runtime_and_check_leaks():
    await reset_telegram_runtime_for_test_isolation()
    try:
        yield
        gc.collect()
        assert_global_runtime_idle()
    finally:
        await reset_telegram_runtime_for_test_isolation()


@pytest_asyncio.fixture
async def max_test_db(tmp_path, monkeypatch):
    """Isolated SQLite database wired into MAX services for real handle_message E2E tests."""
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'max_spawn_cleanup.db'}",
        poolclass=NullPool,
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(StorageBase.metadata.create_all)

    async with sessions() as session:
        session.add(
            AIConfig(
                id=1,
                provider="OpenAI",
                openai_model="gpt-5.6-terra",
                openai_api_key="test-openai-key",
                allow_fallback=False,
            )
        )
        session.add(SubscriptionConfig(id=1, subscriptions_enabled=False))
        session.add(
            BotGeneralConfig(
                id=1,
                profile_collect_name=False,
                profile_collect_gender=False,
                profile_collect_age=False,
                ai_processing_message_enabled=False,
            )
        )
        for uid, name in ((71001, "Alice"), (71002, "Bob")):
            session.add(
                User(
                    id=uid,
                    username=f"max_{uid}",
                    first_name=name,
                    name=name,
                    gender="female",
                    age="29",
                    birth_day=1,
                    birth_month=1,
                    birth_year=1997,
                    accepted_disclaimer=True,
                    current_dialogue_id=1,
                )
            )
        await session.commit()

    monkeypatch.setattr(database, "async_session_maker", sessions)
    monkeypatch.setattr(ai_integration, "async_session_maker", sessions)
    monkeypatch.setattr(max_ai, "async_session_maker", sessions)
    monkeypatch.setattr(max_legacy, "async_session_maker", sessions)
    monkeypatch.setattr(max_storage, "async_session_maker", sessions)
    monkeypatch.setattr(max_app_module, "async_session_maker", sessions)
    monkeypatch.setattr(max_common, "async_session_maker", sessions)

    try:
        yield sessions
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_max_spawn_ai_user_task_normal_exception_and_in_flight_cancel():
    """Verify normal completion, exception, and active in-flight cancellation leave zero leaks."""
    app = MaxBotApplication(client=_RecordingMaxClient())

    # 1. Normal completion
    u_ok = 70001
    lease_ok = single_flight.try_claim("max", u_ok)
    assert lease_ok is not None
    ran_ok = False

    async def ok_coro():
        nonlocal ran_ok
        await asyncio.sleep(0)
        ran_ok = True

    coro_ok = ok_coro()
    app.spawn_ai_user_task(u_ok, coro_ok, lease_ok)
    task_ok = app.user_tasks[u_ok]
    assert task_ok in app.background_tasks
    await await_max_user_task(app, u_ok)
    assert ran_ok is True
    assert coro_ok.cr_frame is None
    assert_max_runtime_idle(app, u_ok, observed_tasks=(task_ok,))

    # 2. Exception inside AI task
    u_err = 70002
    lease_err = single_flight.try_claim("max", u_err)
    assert lease_err is not None

    async def err_coro():
        raise RuntimeError("provider failure inside MAX task")

    coro_err = err_coro()
    app.spawn_ai_user_task(u_err, coro_err, lease_err)
    task_err = app.user_tasks[u_err]
    with pytest.raises(RuntimeError, match="provider failure inside MAX task"):
        await await_max_user_task(app, u_err)
    assert coro_err.cr_frame is None
    assert_max_runtime_idle(app, u_err, observed_tasks=(task_err,))

    # 3. Cancellation DURING active in-flight AI request
    u_flight = 70003
    lease_flight = single_flight.try_claim("max", u_flight)
    assert lease_flight is not None
    entered = asyncio.Event()
    finally_ran = False

    async def inflight_coro():
        nonlocal finally_ran
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            finally_ran = True

    coro_flight = inflight_coro()
    app.spawn_ai_user_task(u_flight, coro_flight, lease_flight)
    task_flight = app.user_tasks[u_flight]
    await entered.wait()

    task_flight.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task_flight

    assert finally_ran is True
    assert coro_flight.cr_frame is None
    assert_max_runtime_idle(app, u_flight, observed_tasks=(task_flight,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_max_spawn_user_task_cancel_before_first_step_and_while_waiting_lock():
    """Verify spawn_user_task closes unstarted coroutines on pre-start and lock-wait cancel."""
    app = MaxBotApplication(client=_RecordingMaxClient())

    # 1. Cancel BEFORE runner()'s first step
    u1 = 70010
    on_complete_called = False

    async def on_complete():
        nonlocal on_complete_called
        on_complete_called = True

    async def coro_fn_1():
        return "never runs"

    coro1 = coro_fn_1()
    task1 = app.spawn_user_task(u1, coro1, on_complete=on_complete)
    assert app.user_tasks[u1] is task1
    assert task1 in app.background_tasks
    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task1

    assert on_complete_called is False
    assert coro1.cr_frame is None
    assert u1 not in app.user_tasks
    assert task1 not in app.background_tasks

    # 2. Cancel WHILE waiting on per-user lock
    u2 = 70011
    lock = app._user_locks.setdefault(u2, asyncio.Lock())
    await lock.acquire()
    async def coro_fn_2():
        return "never runs"

    coro2 = coro_fn_2()
    try:
        task2 = app.spawn_user_task(u2, coro2, on_complete=on_complete)
        await asyncio.sleep(0)  # runner() enters and suspends on lock.acquire()
        task2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task2

        assert on_complete_called is False
        assert coro2.cr_frame is None
        assert u2 not in app.user_tasks
        assert task2 not in app.background_tasks
    finally:
        lock.release()

    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_max_spawn_ai_user_task_create_task_and_registration_failures_clean_up(monkeypatch):
    """Exceptions during asyncio.create_task or _track_task must close all coroutines and release lease."""
    app = MaxBotApplication(client=_RecordingMaxClient())

    # 1. asyncio.create_task fails before task exists (must close BOTH runner_coro and coro)
    u1 = 70020
    lease1 = single_flight.try_claim("max", u1)
    assert lease1 is not None

    async def failing_create_coro():
        return "never runs"

    coro1 = failing_create_coro()
    real_create_task = asyncio.create_task

    def boom_create_task(c, *args, **kwargs):
        raise RuntimeError("create_task failed")

    monkeypatch.setattr(asyncio, "create_task", boom_create_task)
    with pytest.raises(RuntimeError, match="create_task failed"):
        app.spawn_ai_user_task(u1, coro1, lease1)
    monkeypatch.setattr(asyncio, "create_task", real_create_task)

    assert coro1.cr_frame is None
    assert_max_runtime_idle(app, u1)

    # 2. _track_task fails AFTER asyncio.create_task succeeded
    u2 = 70021
    lease2 = single_flight.try_claim("max", u2)
    assert lease2 is not None

    async def failing_track_coro():
        return "never runs"

    coro2 = failing_track_coro()
    monkeypatch.setattr(
        max_app_module,
        "_track_task",
        lambda tasks, task: (_ for _ in ()).throw(RuntimeError("_track_task failed")),
    )
    with pytest.raises(RuntimeError, match="_track_task failed"):
        app.spawn_ai_user_task(u2, coro2, lease2)

    # Lease and coro must already be cleaned up synchronously; yield to let cancelled task finish.
    assert coro2.cr_frame is None
    assert u2 not in app.user_tasks
    assert not single_flight.is_busy("max", u2)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_max_spawn_registration_failure_preserves_existing_previous_task_state_and_lease(
    monkeypatch,
):
    """When _track_task fails while a previous task for the same user is active:

    - Part A: _spawn_message_topic_task / spawn_user_task failing _track_task MUST NOT
      lose the active AI previous_task in user_tasks, background_tasks, or its single_flight lease.
    - Part B: spawn_ai_user_task failing _track_task MUST release its own lease, close its own coro,
      and preserve an existing active plain previous_task in user_tasks and background_tasks.
    - Part C: Normal _spawn_message_topic_task queues cleanly behind an active task and runs in order.
    """
    app = MaxBotApplication(client=_RecordingMaxClient())
    real_track_task = max_app_module._track_task

    # --- Part A: active AI previous_task preserved when _spawn_message_topic_task fails _track_task ---
    u1 = 70025
    prev_lease = single_flight.try_claim("max", u1)
    assert prev_lease is not None
    prev_started = asyncio.Event()
    prev_release = asyncio.Event()
    prev_finished = False

    async def prev_ai_coro_fn():
        nonlocal prev_finished
        prev_started.set()
        await prev_release.wait()
        prev_finished = True

    prev_coro = prev_ai_coro_fn()
    app.spawn_ai_user_task(u1, prev_coro, prev_lease)
    prev_task = app.user_tasks[u1]
    await asyncio.wait_for(prev_started.wait(), timeout=5.0)

    monkeypatch.setattr(
        max_app_module,
        "_track_task",
        lambda tasks, task: (_ for _ in ()).throw(RuntimeError("_track_task failed for topic")),
    )

    async def topic_coro_fn():
        return "never runs"

    topic_coro = topic_coro_fn()
    with pytest.raises(RuntimeError, match="_track_task failed for topic"):
        await app._spawn_message_topic_task(u1, topic_coro)

    monkeypatch.setattr(max_app_module, "_track_task", real_track_task)

    assert topic_coro.cr_frame is None
    assert app.user_tasks.get(u1) is prev_task
    assert prev_task in app.background_tasks
    assert not prev_task.done()
    assert single_flight.is_busy("max", u1) is True

    # Let failed task's cancellation & _on_done run; prev_task must still remain registered & intact.
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert app.user_tasks.get(u1) is prev_task
    assert prev_task in app.background_tasks
    assert single_flight.is_busy("max", u1) is True

    prev_release.set()
    await await_max_user_task(app, u1)
    assert prev_finished is True
    assert prev_coro.cr_frame is None
    assert_max_runtime_idle(app, u1, observed_tasks=(prev_task,))

    # --- Part B: active plain previous_task preserved when spawn_ai_user_task fails _track_task ---
    u2 = 70026
    plain_started = asyncio.Event()
    plain_release = asyncio.Event()
    plain_finished = False

    async def prev_plain_coro_fn():
        nonlocal plain_finished
        plain_started.set()
        await plain_release.wait()
        plain_finished = True

    prev_plain_coro = prev_plain_coro_fn()
    prev_plain_task = app.spawn_user_task(u2, prev_plain_coro)
    await asyncio.wait_for(plain_started.wait(), timeout=5.0)

    new_lease = single_flight.try_claim("max", u2)
    assert new_lease is not None
    monkeypatch.setattr(
        max_app_module,
        "_track_task",
        lambda tasks, task: (_ for _ in ()).throw(RuntimeError("_track_task failed for ai")),
    )

    async def failing_ai_coro_fn():
        return "never runs"

    failing_ai_coro = failing_ai_coro_fn()
    with pytest.raises(RuntimeError, match="_track_task failed for ai"):
        app.spawn_ai_user_task(u2, failing_ai_coro, new_lease)

    monkeypatch.setattr(max_app_module, "_track_task", real_track_task)

    assert failing_ai_coro.cr_frame is None
    assert not single_flight.is_busy("max", u2)
    assert app.user_tasks.get(u2) is prev_plain_task
    assert prev_plain_task in app.background_tasks
    assert not prev_plain_task.done()

    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert app.user_tasks.get(u2) is prev_plain_task
    assert prev_plain_task in app.background_tasks

    plain_release.set()
    await await_max_user_task(app, u2)
    assert plain_finished is True
    assert prev_plain_coro.cr_frame is None
    assert_max_runtime_idle(app, u2, observed_tasks=(prev_plain_task,))

    # --- Part C: normal _spawn_message_topic_task sequential handoff behind active task ---
    u3 = 70027
    order: list[str] = []
    first_started = asyncio.Event()
    first_release = asyncio.Event()

    async def first_task_fn():
        order.append("first_start")
        first_started.set()
        await first_release.wait()
        order.append("first_end")

    async def queued_topic_fn():
        order.append("topic_run")

    lease3 = single_flight.try_claim("max", u3)
    assert lease3 is not None
    app.spawn_ai_user_task(u3, first_task_fn(), lease3)
    first_task = app.user_tasks[u3]
    await asyncio.wait_for(first_started.wait(), timeout=5.0)

    # Active previous task exists -> _spawn_message_topic_task returns queued task without awaiting it
    queued_task = await app._spawn_message_topic_task(u3, queued_topic_fn())
    assert queued_task is not first_task
    assert app.user_tasks.get(u3) is queued_task
    assert order == ["first_start"]

    first_release.set()
    await await_max_user_task(app, u3)
    assert order == ["first_start", "first_end", "topic_run"]
    assert_max_runtime_idle(app, u3, observed_tasks=(first_task, queued_task))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_max_stale_lease_never_releases_new_lease_or_pops_new_task():
    """Repeated cleanup / stale generation lease must never affect a newer active turn for the same user."""
    app = MaxBotApplication(client=_RecordingMaxClient())
    user_id = 70030

    lease_a = single_flight.try_claim("max", user_id)
    assert lease_a is not None

    async def coro_a_fn():
        return "old turn"

    coro_a = coro_a_fn()
    app.spawn_ai_user_task(user_id, coro_a, lease_a)
    task_a = app.user_tasks[user_id]
    task_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task_a

    assert not single_flight.is_busy("max", user_id)

    # Immediately start a brand-new turn B for the same user
    lease_b = single_flight.try_claim("max", user_id)
    assert lease_b is not None
    assert lease_b.token != lease_a.token
    gate_b = asyncio.Event()
    started_b = asyncio.Event()

    async def coro_b_fn():
        started_b.set()
        await gate_b.wait()

    coro_b = coro_b_fn()
    app.spawn_ai_user_task(user_id, coro_b, lease_b)
    task_b = app.user_tasks[user_id]
    await started_b.wait()

    # Stale release of lease_a must return False and leave lease_b & task_b untouched
    assert single_flight.release(lease_a) is False
    assert single_flight.is_busy("max", user_id) is True
    assert app.user_tasks.get(user_id) is task_b
    assert task_b in app.background_tasks

    # Complete turn B cleanly
    gate_b.set()
    await await_max_user_task(app, user_id)
    assert coro_b.cr_frame is None
    assert_max_runtime_idle(app, user_id, observed_tasks=(task_b,))
    assert _pending_other_tasks() == []


@pytest.mark.asyncio
async def test_max_next_request_succeeds_after_all_cancellation_modes_and_preserves_isolation(
    max_test_db, monkeypatch
):
    """After cancel-before-start, cancel-on-lock, and cancel-in-flight:

    - The same user's next real MaxBotApplication.handle_message() runs real AI dialogue
      through the test transport and delivers the expected reply.
    - Another MAX user and a Telegram instance for the same numeric user_id are untouched.
    """
    client = _RecordingMaxClient()
    app = MaxBotApplication(client=client)

    user_1 = 71001
    user_2 = 71002

    # Active Telegram lease for the SAME numeric user_id must remain completely isolated.
    tg_lease = single_flight.try_claim("telegram", user_1)
    assert tg_lease is not None

    # Active concurrent MAX turn for another user (user_2) must remain untouched.
    u2_started = asyncio.Event()
    u2_release = asyncio.Event()
    inflight_u1_started = asyncio.Event()
    inflight_u1_gate = asyncio.Event()
    ai_prompts_seen: list[tuple[int, str]] = []

    async def fake_openai_transport(api_key, model, messages, temperature=None, *args, **kwargs):
        request_layout = kwargs.get("request_layout")
        if request_layout is not None and getattr(request_layout, "current_user_content", None):
            last_user = str(request_layout.current_user_content)
        else:
            last_user = next(
                (m["content"] for m in reversed(messages or []) if m.get("role") == "user"),
                "",
            )
        if "MSG_USER2_ACTIVE" in last_user:
            ai_prompts_seen.append((user_2, last_user))
            u2_started.set()
            await u2_release.wait()
            return "Ответ для второго MAX-пользователя"
        if "MSG_U1_INFLIGHT_CANCEL" in last_user:
            ai_prompts_seen.append((user_1, last_user))
            inflight_u1_started.set()
            await inflight_u1_gate.wait()
            return "Не должно быть доставлено"
        ai_prompts_seen.append((user_1, last_user))
        return f"Ответ ИИ на: {last_user}"

    monkeypatch.setattr(max_ai, "_call_openai", fake_openai_transport)

    def _msg(uid: int, mid: str, text: str) -> IncomingMessage:
        return IncomingMessage(
            raw={},
            message_id=mid,
            chat_id=uid,
            sender=Sender(user_id=uid, username=f"max_{uid}", first_name="User", last_name=None),
            text=text,
        )

    try:
        # Start concurrent active turn for user_2
        await app.handle_message(_msg(user_2, "u2_m1", "MSG_USER2_ACTIVE"))
        await asyncio.wait_for(u2_started.wait(), timeout=5.0)
        assert single_flight.is_busy("max", user_2) is True

        # --- Case 1: Cancel user_1 BEFORE runner()'s first step ---
        await app.handle_message(_msg(user_1, "u1_pre", "Отмена до старта"))
        t_pre = app.user_tasks[user_1]
        t_pre.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_pre

        assert_max_runtime_idle(app, user_1, observed_tasks=(t_pre,))
        assert single_flight.is_busy("max", user_2) is True
        assert single_flight.is_busy("telegram", user_1) is True

        # Next real request from user_1 MUST succeed and deliver AI response
        await app.handle_message(_msg(user_1, "u1_after_pre", "Запрос после pre-start отмены"))
        await await_max_user_task(app, user_1)
        assert any(
            cid == user_1 and "Ответ ИИ на: Запрос после pre-start отмены" in txt
            for cid, txt in client.sent_messages
        )

        # --- Case 2: Cancel user_1 WHILE waiting on per-user lock ---
        lock_u1 = app._user_locks.setdefault(user_1, asyncio.Lock())
        await lock_u1.acquire()
        try:
            await app.handle_message(_msg(user_1, "u1_lock", "Отмена на ожидании lock"))
            t_lock = app.user_tasks[user_1]
            await asyncio.sleep(0)  # runner() enters and blocks on lock.acquire()
            t_lock.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t_lock
            assert_max_runtime_idle(app, user_1, observed_tasks=(t_lock,))
        finally:
            lock_u1.release()

        assert single_flight.is_busy("max", user_2) is True
        assert single_flight.is_busy("telegram", user_1) is True

        # Next real request from user_1 MUST succeed and deliver AI response
        await app.handle_message(_msg(user_1, "u1_after_lock", "Запрос после lock отмены"))
        await await_max_user_task(app, user_1)
        assert any(
            cid == user_1 and "Ответ ИИ на: Запрос после lock отмены" in txt
            for cid, txt in client.sent_messages
        )

        # --- Case 3: Cancel user_1 DURING active in-flight AI request ---
        await app.handle_message(_msg(user_1, "u1_inflight", "MSG_U1_INFLIGHT_CANCEL"))
        t_inflight = app.user_tasks[user_1]
        await asyncio.wait_for(inflight_u1_started.wait(), timeout=5.0)
        t_inflight.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_inflight
        assert_max_runtime_idle(app, user_1, observed_tasks=(t_inflight,))

        assert single_flight.is_busy("max", user_2) is True
        assert single_flight.is_busy("telegram", user_1) is True

        # Next real request from user_1 MUST succeed and deliver AI response
        await app.handle_message(_msg(user_1, "u1_after_inflight", "Запрос после in-flight отмены"))
        await await_max_user_task(app, user_1)
        assert any(
            cid == user_1 and "Ответ ИИ на: Запрос после in-flight отмены" in txt
            for cid, txt in client.sent_messages
        )

        # Finish user_2's untouched turn and verify its response was delivered cleanly
        u2_release.set()
        await await_max_user_task(app, user_2)
        assert any(
            cid == user_2 and "Ответ для второго MAX-пользователя" in txt
            for cid, txt in client.sent_messages
        )
        assert single_flight.is_busy("telegram", user_1) is True
    finally:
        u2_release.set()
        single_flight.release(tg_lease)

    assert _pending_other_tasks() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("use_polling", [False, True], ids=["webhook_mode", "polling_mode"])
async def test_max_on_shutdown_cleanly_cancels_polling_and_all_background_tasks(
    max_test_db, monkeypatch, use_polling
):
    """Real create_web_app() on_shutdown in BOTH webhook and polling modes must:

    - Synchronously cancel polling_task (when polling) and all background tasks BEFORE the
      first await so unstarted tasks are genuinely cancelled before runner()'s first step
      (proven via unlocked locks + entered==False + task.cancelled()==True).
    - Cleanly cancel lock-waiting and active in-flight AI tasks.
    - Leave zero leaks in user_tasks, background_tasks, single_flight, coroutines, or pending tasks.
    """
    fake_client = _RecordingMaxClient()
    fake_settings = SimpleNamespace(
        max_token="test_max_token",
        max_api_base="https://max.test",
        bot_name="test_max_bot",
        webhook_base_url="",
        webhook_path="/max/webhook",
        webhook_secret="",
        use_polling=use_polling,
        polling_timeout=30,
        polling_limit=50,
        update_types=("message_created", "message_callback"),
        host="127.0.0.1",
        port=8099,
    )

    import notification_routing

    monkeypatch.setenv("SKIP_LIVE_BOT_VERIFICATION", "1")
    monkeypatch.setattr(max_app_module, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(max_app_module, "validate_webhook_runtime_settings", lambda s: None)
    monkeypatch.setattr(
        notification_routing,
        "validate_process_notification_configuration_async",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        notification_routing,
        "detect_current_instance",
        lambda: {
            "pm2_name": "max_id519010411655_bot_new",
            "platform": "max",
            "platform_id": 519010411655,
            "username": "id519010411655_bot",
        },
    )
    monkeypatch.setattr(max_app_module, "init_db", AsyncMock(return_value=None))
    monkeypatch.setattr(max_app_module, "init_storage", AsyncMock(return_value=None))
    monkeypatch.setattr(max_app_module, "MaxApiClient", lambda token, base: fake_client)

    web_app = await max_app_module.create_web_app()
    bot_app: MaxBotApplication = web_app["bot_app"]
    assert fake_client.entered is True

    web_app.freeze()
    await web_app.startup()

    polling_task = web_app.get("polling_task")
    if use_polling:
        assert polling_task is not None
        await asyncio.wait_for(fake_client.polling_entered.wait(), timeout=5.0)
    else:
        assert polling_task is None

    # 1. In-flight AI task (already running inside coro)
    u_inflight = 72001
    lease_inflight = single_flight.try_claim("max", u_inflight)
    assert lease_inflight is not None
    inflight_started = asyncio.Event()
    inflight_finally_ran = False

    async def inflight_ai():
        nonlocal inflight_finally_ran
        inflight_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            inflight_finally_ran = True

    coro_inflight = inflight_ai()
    bot_app.spawn_ai_user_task(u_inflight, coro_inflight, lease_inflight)
    task_inflight = bot_app.user_tasks[u_inflight]
    await asyncio.wait_for(inflight_started.wait(), timeout=5.0)

    # 2. Lock-waiting AI task (runner entered try: and is suspended on `async with lock:`)
    u_lock = 72002
    lock_u = bot_app._user_locks.setdefault(u_lock, asyncio.Lock())
    await lock_u.acquire()
    lease_lock = single_flight.try_claim("max", u_lock)
    assert lease_lock is not None
    lock_waiting_entered = False

    async def lock_waiting_ai():
        nonlocal lock_waiting_entered
        lock_waiting_entered = True
        return "never runs"

    coro_lock = lock_waiting_ai()
    bot_app.spawn_ai_user_task(u_lock, coro_lock, lease_lock)
    task_lock = bot_app.user_tasks[u_lock]
    await asyncio.sleep(0)  # allow runner() to enter try: and block on lock.acquire()
    assert bool(lock_u._waiters), "runner() must be deterministically suspended waiting on lock"

    # 3. Unstarted AI task (unlocked lock, ZERO yields before shutdown -> proves cancel before step 1!)
    u_unstarted = 72003
    lease_unstarted = single_flight.try_claim("max", u_unstarted)
    assert lease_unstarted is not None
    unstarted_ai_entered = False

    async def unstarted_ai():
        nonlocal unstarted_ai_entered
        unstarted_ai_entered = True
        return "never runs"

    coro_unstarted = unstarted_ai()
    bot_app.spawn_ai_user_task(u_unstarted, coro_unstarted, lease_unstarted)
    task_unstarted_ai = bot_app.user_tasks[u_unstarted]

    # 4. Unstarted plain user task (unlocked lock, ZERO yields before shutdown!)
    u_plain = 72004
    unstarted_plain_entered = False

    async def unstarted_plain():
        nonlocal unstarted_plain_entered
        unstarted_plain_entered = True
        return "never runs"

    coro_plain = unstarted_plain()
    task_unstarted_plain = bot_app.spawn_user_task(u_plain, coro_plain)

    assert len(bot_app.background_tasks) == 4
    assert set(bot_app.user_tasks.keys()) == {u_inflight, u_lock, u_unstarted, u_plain}

    try:
        # Immediately invoke real aiohttp shutdown lifecycle (zero yields after spawning 3 & 4)
        await web_app.shutdown()
    finally:
        lock_u.release()

    if use_polling:
        assert polling_task is not None and polling_task.done() and polling_task.cancelled()

    # Mathematical proof: with unlocked locks, entered==False + cancelled()==True proves
    # on_shutdown cancelled both unstarted tasks BEFORE runner()'s first step in BOTH modes.
    assert unstarted_ai_entered is False
    assert task_unstarted_ai.cancelled() is True
    assert unstarted_plain_entered is False
    assert task_unstarted_plain.cancelled() is True
    assert lock_waiting_entered is False
    assert task_lock.cancelled() is True
    assert inflight_finally_ran is True
    assert task_inflight.cancelled() is True

    assert fake_client.exited is True
    assert bot_app.user_tasks == {}
    assert bot_app.background_tasks == set()
    assert coro_inflight.cr_frame is None
    assert coro_lock.cr_frame is None
    assert coro_unstarted.cr_frame is None
    assert coro_plain.cr_frame is None
    assert not single_flight.is_busy("max", u_inflight)
    assert not single_flight.is_busy("max", u_lock)
    assert not single_flight.is_busy("max", u_unstarted)
    assert _pending_other_tasks() == []
