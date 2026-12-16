"""Regression tests for non-blocking cleanup of temporary AI processing/thinking messages."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

os.environ.setdefault("TESTING", "true")
os.environ.setdefault("BOT_TOKEN", "123456:TEST_BOT_TOKEN")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("BASE_WEBHOOK_URL", "https://example.test")

from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageReplyMarkup,
    EditMessageText,
    GetFile,
    SendChatAction,
    SendDocument,
    SendMessage,
    SendPhoto,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    File as TelegramFile,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    PhotoSize,
    Update,
    User as TelegramUser,
    Voice,
)
import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import ai_integration
from ai_integration import AIServiceError
from ai_request_singleflight import AI_BUSY_MESSAGE, single_flight
from ai_retry_policy import clear_retry_claims
import automation_events
import certificate_followup_service as cfs
import database
from database import (
    AIConfig,
    Base,
    BotGeneralConfig,
    CertificateIssuanceReceipt,
    MediaCollection,
    MediaLibrary,
    Message as DBMessage,
    SubscriptionConfig,
    Topic,
    User,
    media_collection_items,
    topic_collection_association,
)
from event_service import _user_tx_locks
import handlers
from max_messenger_bot import ai as max_ai, app as max_app, storage as max_storage
from max_messenger_bot.models import MAX_ID_OFFSET
from max_messenger_bot.services import common as max_common
from media_template_renderer import bind_source, normalized_source
import media_templates
from message_cleanup import BackgroundCleanupTracker
from response_buttons import build_action_callback_data
from tests.test_media_templates import source_png


def _reset_runtime_state() -> None:
    clear_retry_claims()
    single_flight.clear()
    _user_tx_locks.clear()
    handlers.user_message_buffers.clear()
    handlers.user_message_buffer_event_ids.clear()
    handlers.user_message_buffer_leases.clear()
    handlers.user_processing_tasks.clear()
    handlers.user_isolated_turn_queues.clear()
    handlers.user_scheduling_locks.clear()
    handlers._ai_button_claims.clear()
    handlers.user_locks.clear()


@pytest_asyncio.fixture
async def clean_env(monkeypatch):
    _reset_runtime_state()
    handlers.reset_telegram_ai_runtime_shutdown()
    max_common.reopen_message_cleanups()
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(max_storage.StorageBase.metadata.create_all)
    sf = async_sessionmaker(engine, expire_on_commit=False)
    for mod in (database, handlers, ai_integration, automation_events, max_common, max_ai, max_app, max_storage):
        if hasattr(mod, "async_session_maker"):
            monkeypatch.setattr(mod, "async_session_maker", sf)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setenv("BOT_INSTANCE_ID", "test_cleanup_instance")

    # Reduce Telegram debounce delay from 0.8s so tests stay fast without bypassing scheduling.
    orig_ensure = handlers._ensure_telegram_drain_runner

    def _fast_ensure(user_id, bot, state=None, *, initial_delay=0.0):
        return orig_ensure(user_id, bot, state, initial_delay=0.0)

    monkeypatch.setattr(handlers, "_ensure_telegram_drain_runner", _fast_ensure)

    async with sf() as session:
        session.add(
            AIConfig(
                id=1,
                provider="Gemini",
                gemini_model="gemini-2.5-flash",
                gemini_api_key="test-key",
                system_prompt="SYS_PROMPT",
                allow_image_edit=True,
                allow_image_generation=True,
            )
        )
        session.add(
            BotGeneralConfig(
                id=1,
                ai_processing_message_enabled=True,
                ai_processing_message_text="⏳ Думаю...",
                telegram_default_language="ru",
                addressing_style="informal",
                profile_collect_name=False,
                profile_collect_gender=False,
                profile_collect_age=False,
            )
        )
        session.add(SubscriptionConfig(id=1, subscriptions_enabled=False))
        session.add(Topic(id=1, name="Topic 1", is_active=True, system_prompt="T1"))
        session.add(Topic(id=2, name="Topic 2", is_active=True, system_prompt="T2"))
        session.add(
            User(
                id=101,
                name="Alice",
                first_name="Alice",
                accepted_disclaimer=True,
                current_dialogue_id=1,
                current_topic_id=1,
            )
        )
        session.add(
            User(
                id=102,
                name="Bob",
                first_name="Bob",
                accepted_disclaimer=True,
                current_dialogue_id=1,
                current_topic_id=1,
            )
        )
        session.add(
            User(
                id=MAX_ID_OFFSET + 501,
                name="MaxUser",
                first_name="MaxUser",
                accepted_disclaimer=True,
                current_dialogue_id=1,
                current_topic_id=1,
            )
        )
        await session.commit()

    yield sf
    await handlers.cancel_pending_message_cleanups(timeout=2.0)
    await max_common.cancel_pending_message_cleanups(timeout=2.0)
    handlers.reset_telegram_ai_runtime_shutdown()
    max_common.reopen_message_cleanups()
    assert handlers.pending_message_cleanup_count() == 0
    assert max_common.pending_message_cleanup_count() == 0
    _reset_runtime_state()
    await engine.dispose()


class ControlledTelegramSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[object] = []
        self.sent_messages: dict[int, str] = {}
        self.edited_messages: dict[int, list[str]] = {}
        self.deleted_ids: list[tuple[int, int]] = []
        self._next_mid = 1000
        self.delete_started: dict[int, asyncio.Event] = {}
        self.delete_release: dict[int, asyncio.Event] = {}
        self.delete_errors: dict[int, BaseException] = {}
        self.delete_started_any = asyncio.Event()
        self.block_all_deletes_release: asyncio.Event | None = None
        self.edit_errors: dict[int, BaseException] = {}
        self.sent_markups: dict[int, InlineKeyboardMarkup | None] = {}
        self.sent_documents: list[SendDocument] = []
        self.sent_photos: list[SendPhoto] = []
        self.callback_answers: list[AnswerCallbackQuery] = []
        self.file_bytes: bytes = b"fake-bytes"
        self.closed = False
        self.on_close_hook = None

    async def close(self) -> None:
        if callable(self.on_close_hook):
            self.on_close_hook()
        self.closed = True

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if isinstance(method, SendMessage):
            self._next_mid += 1
            mid = self._next_mid
            self.sent_messages[mid] = method.text or ""
            self.sent_markups[mid] = method.reply_markup
            return Message(
                message_id=mid,
                date=datetime.now(timezone.utc),
                chat=Chat(id=int(method.chat_id), type="private"),
                from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
                text=method.text or "",
                reply_markup=method.reply_markup if isinstance(method.reply_markup, InlineKeyboardMarkup) else None,
            ).as_(bot)
        if isinstance(method, EditMessageText):
            mid = int(method.message_id)
            if mid in self.edit_errors:
                raise self.edit_errors[mid]
            self.edited_messages.setdefault(mid, []).append(method.text or "")
            self.sent_messages[mid] = method.text or ""
            return Message(
                message_id=mid,
                date=datetime.now(timezone.utc),
                chat=Chat(id=int(method.chat_id), type="private"),
                from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
                text=method.text or "",
            ).as_(bot)
        if isinstance(method, (SendDocument, SendPhoto)):
            self._next_mid += 1
            mid = self._next_mid
            if isinstance(method, SendDocument):
                self.sent_documents.append(method)
            else:
                self.sent_photos.append(method)
            self.sent_messages[mid] = method.caption or f"[{type(method).__name__}]"
            return Message(
                message_id=mid,
                date=datetime.now(timezone.utc),
                chat=Chat(id=int(method.chat_id), type="private"),
                from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
                caption=method.caption or "",
            ).as_(bot)
        if isinstance(method, GetFile):
            return TelegramFile(
                file_id=method.file_id,
                file_unique_id=f"u-{method.file_id}",
                file_path=f"files/{method.file_id}.bin",
            )
        if isinstance(method, AnswerCallbackQuery):
            self.callback_answers.append(method)
            return True
        if isinstance(method, EditMessageReplyMarkup):
            return True
        if isinstance(method, DeleteMessage):
            mid = int(method.message_id)
            self.delete_started.setdefault(mid, asyncio.Event()).set()
            self.delete_started_any.set()
            if mid in self.delete_release:
                await self.delete_release[mid].wait()
            elif self.block_all_deletes_release is not None:
                await self.block_all_deletes_release.wait()
            if mid in self.delete_errors:
                raise self.delete_errors[mid]
            self.deleted_ids.append((int(method.chat_id), mid))
            return True
        if isinstance(method, SendChatAction):
            return True
        return True

    async def stream_content(self, url: str, headers=None, timeout: int = 30, chunk_size: int = 65536, raise_for_status: bool = True):
        yield self.file_bytes


def _make_tg_dispatcher(session: ControlledTelegramSession) -> tuple[Bot, Dispatcher]:
    bot = Bot("123456:TEST_BOT_TOKEN", session=session)
    handlers.router._parent_router = None
    dp = Dispatcher()
    dp.include_router(handlers.router)
    return bot, dp


async def _close_tg_dispatcher(bot: Bot, dp: Dispatcher) -> None:
    dp.sub_routers.clear()
    handlers.router._parent_router = None
    await bot.session.close()


async def _feed_tg_text(dp: Dispatcher, bot: Bot, user_id: int, text: str, update_id: int) -> None:
    await dp.feed_update(
        bot,
        Update(
            update_id=update_id,
            message=Message(
                message_id=update_id,
                date=datetime.now(timezone.utc),
                chat=Chat(id=user_id, type="private"),
                from_user=TelegramUser(id=user_id, is_bot=False, first_name="User"),
                text=text,
            ),
        ),
    )


async def _feed_tg_callback(
    dp: Dispatcher,
    bot: Bot,
    user_id: int,
    data: str,
    update_id: int,
    *,
    message_id: int = 500,
    markup: InlineKeyboardMarkup | None = None,
) -> None:
    await dp.feed_update(
        bot,
        Update(
            update_id=update_id,
            callback_query=CallbackQuery(
                id=f"cb-{update_id}",
                chat_instance=f"ci-{user_id}",
                from_user=TelegramUser(id=user_id, is_bot=False, first_name="User"),
                data=data,
                message=Message(
                    message_id=message_id,
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=user_id, type="private"),
                    from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
                    text="msg",
                    reply_markup=markup,
                ),
            ),
        ),
    )


class ControlledMaxClient:
    def __init__(self) -> None:
        self._next_mid = 1
        self.sent: list[tuple[str, str]] = []
        self.edited: list[tuple[str, str]] = []
        self.deleted: list[str] = []
        self.delete_started: dict[str, asyncio.Event] = {}
        self.delete_release: dict[str, asyncio.Event] = {}
        self.delete_errors: dict[str, BaseException] = {}
        self.fail_edit_for: set[str] = set()
        self.block_all_deletes_release: asyncio.Event | None = None
        self.closed = False
        self.on_close_hook = None
        self.bot_name = "test_max_bot"

    async def send_message(self, *, chat_id=None, user_id=None, text="", attachments=None, format_="html"):
        mid = f"mid.{self._next_mid}"
        self._next_mid += 1
        self.sent.append((mid, text))
        return {"message": {"body": {"mid": mid}}}

    async def edit_message(self, message_id: str, *, text=None, attachments=None, format_="html"):
        if message_id in self.fail_edit_for:
            raise RuntimeError("edit failed")
        self.edited.append((message_id, text or ""))
        return {"ok": True}

    async def delete_message(self, message_id: str):
        self.delete_started.setdefault(message_id, asyncio.Event()).set()
        if message_id in self.delete_release:
            await self.delete_release[message_id].wait()
        elif self.block_all_deletes_release is not None:
            await self.block_all_deletes_release.wait()
        if message_id in self.delete_errors:
            raise self.delete_errors[message_id]
        self.deleted.append(message_id)
        return {"ok": True}

    async def upload_file(self, media_type: str, path: str):
        return {"token": "tok-1"}

    async def send_media_attachment(self, *, chat_id=None, media_type="file", token="", caption=None):
        mid = f"mid.{self._next_mid}"
        self._next_mid += 1
        self.sent.append((mid, caption or f"[{media_type}]"))
        return {"message": {"body": {"mid": mid}}}

    async def answer_callback(self, callback_id: str, **kwargs):
        return {"ok": True}

    async def download_attachment(self, token: str):
        return b"img"

    async def download_attachment_url(self, url: str):
        return b"img"

    async def get_me(self):
        return {"username": "test_max_bot"}

    async def set_commands(self, commands):
        return {"ok": True}

    async def set_webhook(self, *args, **kwargs):
        return {"ok": True}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        if callable(self.on_close_hook):
            self.on_close_hook()
        self.closed = True


@pytest.mark.asyncio
async def test_telegram_hung_delete_message_does_not_trigger_false_ai_busy(clean_env, monkeypatch):
    """Core TG regression: while deleteMessage for turn 1's processing message is held, turn 2 is accepted without AI_BUSY."""
    tg = ControlledTelegramSession()
    release_delete_1 = asyncio.Event()
    tg.delete_started[1001] = asyncio.Event()
    tg.delete_release[1001] = release_delete_1

    model = AsyncMock(side_effect=["Первый ответ ИИ", "Второй ответ ИИ"])
    monkeypatch.setattr(ai_integration, "_call_gemini_api", model)

    bot, dp = _make_tg_dispatcher(tg)
    try:
        # Turn 1
        await _feed_tg_text(dp, bot, 101, "Первый вопрос", update_id=1)
        task1 = handlers.user_processing_tasks.get(101)
        assert task1 is not None
        # Wait until deleteMessage for processing message 1001 has started (held open)
        await asyncio.wait_for(tg.delete_started[1001].wait(), timeout=2.0)
        # First reply must already be sent and saved before deleteMessage completes.
        assert "Думаю..." in tg.sent_messages[1001]
        assert "Первый ответ ИИ" in tg.sent_messages.values()
        async with clean_env() as session:
            rows_1 = (
                await session.scalars(
                    select(DBMessage).where(DBMessage.user_id == 101).order_by(DBMessage.id.asc())
                )
            ).all()
            assert [(r.role, r.content) for r in rows_1] == [
                ("user", "Первый вопрос"),
                ("assistant", "Первый ответ ИИ"),
            ]
        # Turn 1 must finish and release single_flight without waiting on deleteMessage!
        try:
            await asyncio.wait_for(asyncio.shield(task1), timeout=0.5)
        except TimeoutError:
            # Capture the user-visible consequence (false AI_BUSY) on buggy code without cancelling task1 yet.
            was_busy = single_flight.is_busy("telegram", 101)
            await _feed_tg_text(dp, bot, 101, "Второй вопрос", update_id=2)
            sent_texts = list(tg.sent_messages.values())
            task1.cancel()
            try:
                await task1
            except BaseException:
                pass
            pytest.fail(
                f"Turn 1 hung on deleteMessage(1001): is_busy={was_busy}, "
                f"sent_texts={sent_texts}"
            )
        assert not single_flight.is_busy("telegram", 101)
        assert (101, 1001) not in tg.deleted_ids

        # Turn 2 while deleteMessage(1001) is STILL hanging
        await _feed_tg_text(dp, bot, 101, "Второй вопрос", update_id=2)
        task2 = handlers.user_processing_tasks.get(101)
        assert task2 is not None, "Turn 2 was dropped / rejected with AI_BUSY"
        await asyncio.wait_for(task2, timeout=2.0)

        all_texts = list(tg.sent_messages.values())
        assert "Второй ответ ИИ" in all_texts
        assert not any("не так быстро" in t.lower() for t in all_texts), all_texts
        assert model.await_count == 2

        # Both user & assistant messages persisted in DB
        async with clean_env() as session:
            rows = (
                await session.scalars(
                    select(DBMessage).where(DBMessage.user_id == 101).order_by(DBMessage.id.asc())
                )
            ).all()
            assert [(r.role, r.content) for r in rows] == [
                ("user", "Первый вопрос"),
                ("assistant", "Первый ответ ИИ"),
                ("user", "Второй вопрос"),
                ("assistant", "Второй ответ ИИ"),
            ]

        # Now release hung deleteMessage(1001) -> ONLY processing messages are deleted, never replies
        release_delete_1.set()
        if hasattr(handlers, "wait_pending_message_cleanups"):
            await handlers.wait_pending_message_cleanups(timeout=2.0)
        else:
            await asyncio.sleep(0.05)

        deleted_mids = {mid for _, mid in tg.deleted_ids}
        assert 1001 in deleted_mids
        reply_mids = {mid for mid, txt in tg.sent_messages.items() if txt in ("Первый ответ ИИ", "Второй ответ ИИ")}
        assert reply_mids.isdisjoint(deleted_mids), (reply_mids, deleted_mids)
        if hasattr(handlers, "pending_message_cleanup_count"):
            assert handlers.pending_message_cleanup_count() == 0
    finally:
        release_delete_1.set()
        await _close_tg_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_max_hung_delete_message_does_not_trigger_false_ai_busy(clean_env, monkeypatch):
    """Core MAX regression: while delete_message for turn 1's thinking/progress message is held, turn 2 is accepted without AI_BUSY."""
    client = ControlledMaxClient()
    # Force fallback delete path on turn 1 (edit_message into text fails, so thinking_message_id mid.1 is deleted).
    client.fail_edit_for.add("mid.1")
    release_delete_1 = asyncio.Event()
    client.delete_started["mid.1"] = asyncio.Event()
    client.delete_release["mid.1"] = release_delete_1

    model = AsyncMock(side_effect=["MAX первый ответ", "MAX второй ответ"])
    monkeypatch.setattr(max_ai, "_dispatch_provider", model)

    app = max_app.MaxBotApplication(client)
    try:
        await app.handle_update({
            "update_type": "message_created",
            "update_id": "mx-1",
            "message": {"sender": {"user_id": 501, "name": "M"}, "recipient": {"chat_id": 501}, "body": {"mid": "in-1", "text": "Вопрос 1"}},
        })
        await asyncio.wait_for(client.delete_started["mid.1"].wait(), timeout=2.0)
        task1 = app.user_tasks.get(MAX_ID_OFFSET + 501)
        if task1 is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task1), timeout=0.5)
            except TimeoutError:
                was_busy = single_flight.is_busy("max", MAX_ID_OFFSET + 501)
                await app.handle_update({
                    "update_type": "message_created",
                    "update_id": "mx-2",
                    "message": {"sender": {"user_id": 501, "name": "M"}, "recipient": {"chat_id": 501}, "body": {"mid": "in-2", "text": "Вопрос 2"}},
                })
                task1.cancel()
                try:
                    await task1
                except BaseException:
                    pass
                pytest.fail(
                    f"MAX turn 1 hung on delete_message('mid.1'): "
                    f"is_busy={was_busy}, "
                    f"sent={client.sent}"
                )
        assert not single_flight.is_busy("max", MAX_ID_OFFSET + 501)
        assert "mid.1" not in client.deleted

        # Turn 2 while delete_message("mid.1") is STILL hanging
        await app.handle_update({
            "update_type": "message_created",
            "update_id": "mx-2",
            "message": {"sender": {"user_id": 501, "name": "M"}, "recipient": {"chat_id": 501}, "body": {"mid": "in-2", "text": "Вопрос 2"}},
        })
        task2 = app.user_tasks.get(MAX_ID_OFFSET + 501)
        if task2 is not None:
            await asyncio.wait_for(task2, timeout=2.0)

        all_texts = [t for _, t in client.sent] + [t for _, t in client.edited]
        assert any("MAX второй ответ" in t for t in all_texts), all_texts
        assert not any("не так быстро" in t.lower() for t in all_texts), all_texts
        assert model.await_count == 2

        release_delete_1.set()
        if hasattr(max_common, "wait_pending_message_cleanups"):
            await max_common.wait_pending_message_cleanups(timeout=2.0)
        assert client.deleted == ["mid.1"]
        # Turn 2 edited mid.2 into "MAX второй ответ" — must NOT be deleted!
        assert any(mid != "mid.1" and "MAX второй ответ" in t for mid, t in client.edited)
    finally:
        release_delete_1.set()


@pytest.mark.asyncio
async def test_max_hung_delete_on_gen_img_does_not_block_next_turn(clean_env, monkeypatch):
    """MAX normal delivery path: GEN_IMG finishes sending image, gen_status delete hangs, turn 2 still succeeds without AI_BUSY."""
    client = ControlledMaxClient()
    release_delete = asyncio.Event()
    client.delete_started["mid.1"] = asyncio.Event()
    client.delete_release["mid.1"] = release_delete

    model = AsyncMock(side_effect=["GEN_IMG: [sunny cat]", "Отличный кот!"])
    monkeypatch.setattr(max_ai, "_dispatch_provider", model)
    monkeypatch.setattr(max_common, "generate_image", AsyncMock(return_value=b"png-bytes"))

    app = max_app.MaxBotApplication(client)
    try:
        await app.handle_update({
            "update_type": "message_created",
            "update_id": "mx-g1",
            "message": {"sender": {"user_id": 501, "name": "M"}, "recipient": {"chat_id": 501}, "body": {"mid": "in-g1", "text": "Нарисуй кота"}},
        })
        await asyncio.wait_for(client.delete_started["mid.1"].wait(), timeout=2.0)
        task1 = app.user_tasks.get(MAX_ID_OFFSET + 501)
        if task1 is not None:
            await asyncio.wait_for(task1, timeout=1.0)
        assert not single_flight.is_busy("max", MAX_ID_OFFSET + 501)
        assert any(t == "[image]" for _, t in client.sent)

        await app.handle_update({
            "update_type": "message_created",
            "update_id": "mx-g2",
            "message": {"sender": {"user_id": 501, "name": "M"}, "recipient": {"chat_id": 501}, "body": {"mid": "in-g2", "text": "Как тебе?"}},
        })
        task2 = app.user_tasks.get(MAX_ID_OFFSET + 501)
        if task2 is not None:
            await asyncio.wait_for(task2, timeout=2.0)

        all_texts = [t for _, t in client.sent] + [t for _, t in client.edited]
        assert any("Отличный кот!" in t for t in all_texts)
        assert not any("не так быстро" in t.lower() for t in all_texts)
        release_delete.set()
        await max_common.wait_pending_message_cleanups(timeout=2.0)
        assert client.deleted == ["mid.1"]
    finally:
        release_delete.set()


@pytest.mark.asyncio
async def test_genuinely_active_ai_still_returns_ai_busy_tg_and_max(clean_env, monkeypatch):
    """single_flight policy is unchanged while an AI request is genuinely in flight."""
    # Telegram
    tg = ControlledTelegramSession()
    ai_started = asyncio.Event()
    ai_release = asyncio.Event()

    async def slow_tg_ai(*args, **kwargs):
        ai_started.set()
        await ai_release.wait()
        return "Готово"

    tg_model = AsyncMock(side_effect=slow_tg_ai)
    monkeypatch.setattr(ai_integration, "_call_gemini_api", tg_model)
    bot, dp = _make_tg_dispatcher(tg)
    try:
        await _feed_tg_text(dp, bot, 101, "Долгий вопрос", update_id=10)
        await asyncio.wait_for(ai_started.wait(), timeout=2.0)
        assert single_flight.is_busy("telegram", 101)

        await _feed_tg_text(dp, bot, 101, "Ещё один вопрос", update_id=11)
        assert any("не так быстро" in t.lower() for t in tg.sent_messages.values())

        ai_release.set()
        task1 = handlers.user_processing_tasks.get(101)
        if task1 is not None:
            await asyncio.wait_for(task1, timeout=2.0)
        assert tg_model.await_count == 1
        assert not single_flight.is_busy("telegram", 101)
    finally:
        ai_release.set()
        await _close_tg_dispatcher(bot, dp)

    # MAX
    client = ControlledMaxClient()
    mx_started = asyncio.Event()
    mx_release = asyncio.Event()

    async def slow_mx_ai(*args, **kwargs):
        mx_started.set()
        await mx_release.wait()
        return "MAX готово"

    mx_model = AsyncMock(side_effect=slow_mx_ai)
    monkeypatch.setattr(max_ai, "_dispatch_provider", mx_model)
    app = max_app.MaxBotApplication(client)
    try:
        await app.handle_update({
            "update_type": "message_created",
            "update_id": "mx-b1",
            "message": {"sender": {"user_id": 501, "name": "M"}, "recipient": {"chat_id": 501}, "body": {"mid": "in-b1", "text": "Долгий"}},
        })
        await asyncio.wait_for(mx_started.wait(), timeout=2.0)
        assert single_flight.is_busy("max", MAX_ID_OFFSET + 501)

        await app.handle_update({
            "update_type": "message_created",
            "update_id": "mx-b2",
            "message": {"sender": {"user_id": 501, "name": "M"}, "recipient": {"chat_id": 501}, "body": {"mid": "in-b2", "text": "Второй"}},
        })
        assert any("не так быстро" in t.lower() for _, t in client.sent)

        mx_release.set()
        task1 = app.user_tasks.get(MAX_ID_OFFSET + 501)
        if task1 is not None:
            await asyncio.wait_for(task1, timeout=2.0)
        assert mx_model.await_count == 1
        assert not single_flight.is_busy("max", MAX_ID_OFFSET + 501)
    finally:
        mx_release.set()


@pytest.mark.asyncio
async def test_cleanup_error_modes_dedup_limit_and_logging(clean_env, caplog):
    """Verify bounded timeout, ProxyError/network/404/not-found logging, dedup, and max_pending bound."""
    caplog.set_level(logging.INFO)
    tg = ControlledTelegramSession()
    bot = Bot("123456:TEST_BOT_TOKEN", session=tg)
    try:
        # 1. Bounded timeout cancels hung deleteMessage and logs WARNING
        never = asyncio.Event()
        tg.delete_release[2001] = never
        msg_timeout = Message(
            message_id=2001,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
            text="tmp",
        ).as_(bot)
        handlers._schedule_ai_processing_message_cleanup(msg_timeout, user_id=101, context="test.timeout", timeout=0.05)
        await handlers.wait_pending_message_cleanups(timeout=1.0)
        assert handlers.pending_message_cleanup_count() == 0
        assert any(r.levelno == logging.WARNING and "Timed out telegram message cleanup" in r.message for r in caplog.records)

        # 2. ProxyError / TelegramNetworkError logs WARNING
        class ProxyError(OSError):
            pass

        caplog.clear()
        tg.delete_errors[2002] = ProxyError("proxy connect failed")
        tg.delete_errors[2003] = TelegramNetworkError(method=DeleteMessage(chat_id=101, message_id=2003), message="reset")
        for mid in (2002, 2003):
            m = Message(
                message_id=mid,
                date=datetime.now(timezone.utc),
                chat=Chat(id=101, type="private"),
                from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
                text="tmp",
            ).as_(bot)
            handlers._schedule_ai_processing_message_cleanup(m, user_id=101, context="test.net")
        assert sum(1 for r in caplog.records if r.levelno == logging.WARNING and "Failed to delete AI processing message" in r.message) == 2

        # 3. Benign message-not-found (TG) & 404 (MAX) log INFO (not WARNING)
        caplog.clear()
        tg.delete_errors[2004] = TelegramBadRequest(
            method=DeleteMessage(chat_id=101, message_id=2004),
            message="Bad Request: message to delete not found",
        )
        m_gone = Message(
            message_id=2004,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
            text="tmp",
        ).as_(bot)
        handlers._schedule_ai_processing_message_cleanup(m_gone, user_id=101, context="test.gone")
        assert any(r.levelno == logging.INFO and "Ignored benign delete error" in r.message for r in caplog.records)
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)

        class Http404(RuntimeError):
            status = 404

        caplog.clear()
        mx_records: list[logging.LogRecord] = []

        class _Capture(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                mx_records.append(record)

        capture = _Capture(logging.INFO)
        max_common.log.addHandler(capture)
        orig_level = max_common.log.level
        max_common.log.setLevel(logging.INFO)
        try:
            mx_client = ControlledMaxClient()
            mx_client.delete_errors["mid.404"] = Http404("not_found")
            max_common.schedule_max_message_cleanup(mx_client, "mid.404", user_id=501, chat_id=501, context="test.mx404")
        finally:
            max_common.log.removeHandler(capture)
            max_common.log.setLevel(orig_level)
        assert any(r.levelno == logging.INFO and "Ignored benign max message cleanup error" in r.getMessage() for r in mx_records)
        assert not any(r.levelno >= logging.WARNING for r in mx_records)

        # 4. Dedup prevents concurrent duplicate deletes of the same (bot, chat_id, message_id)
        release = asyncio.Event()
        tg.delete_release[2005] = release
        m_dup = Message(
            message_id=2005,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
            text="tmp",
        ).as_(bot)
        t1 = handlers._schedule_ai_processing_message_cleanup(m_dup, user_id=101, context="dup1")
        t2 = handlers._schedule_ai_processing_message_cleanup(m_dup, bot=bot, chat_id=101, user_id=101, context="dup2")
        assert t1 is t2
        assert handlers.pending_message_cleanup_count() == 1
        release.set()
        await handlers.wait_pending_message_cleanups(timeout=1.0)
        assert tg.deleted_ids.count((101, 2005)) == 1

        # 5. max_pending bound drops excess tasks cleanly with WARNING
        caplog.clear()
        tracker = BackgroundCleanupTracker("test", logger=logging.getLogger("test.cleanup"), max_pending=2)
        gate = asyncio.Event()

        async def hold():
            await gate.wait()

        assert tracker.schedule(hold, label="a") is not None
        assert tracker.schedule(hold, label="b") is not None
        assert tracker.schedule(hold, label="c") is None
        assert tracker.pending_count() == 2
        assert any(r.levelno == logging.WARNING and "pending limit reached (2)" in r.message for r in caplog.records)
        gate.set()
        await tracker.wait_all(timeout=1.0)
        assert tracker.pending_count() == 0
    finally:
        await bot.session.close()


@pytest.mark.asyncio
async def test_ai_error_and_cancellation_with_hung_cleanup(clean_env, monkeypatch):
    """AIServiceError and CancelledError release single_flight immediately even when deleteMessage hangs."""
    tg = ControlledTelegramSession()
    release_all = asyncio.Event()
    tg.block_all_deletes_release = release_all

    ai_started = asyncio.Event()
    ai_hang = asyncio.Event()
    call_idx = 0

    async def scripted_ai(*args, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            raise AIServiceError("boom")
        if call_idx == 2:
            ai_started.set()
            await ai_hang.wait()
            return "never"
        return "После отмены всё ок"

    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=scripted_ai))
    bot, dp = _make_tg_dispatcher(tg)
    try:
        # 1. AI error with hung deleteMessage
        await _feed_tg_text(dp, bot, 101, "Ошибка", update_id=20)
        t1 = handlers.user_processing_tasks.get(101)
        assert t1 is not None
        await asyncio.wait_for(t1, timeout=2.0)
        assert not single_flight.is_busy("telegram", 101)

        # 2. Cancellation via canonical _invalidate_telegram_dialogue_runtime_state while deleteMessage hangs
        await _feed_tg_text(dp, bot, 101, "Отмени меня", update_id=21)
        await asyncio.wait_for(ai_started.wait(), timeout=2.0)
        await asyncio.wait_for(handlers._invalidate_telegram_dialogue_runtime_state(101), timeout=1.0)
        assert not single_flight.is_busy("telegram", 101)

        # 3. Follow-up message still succeeds while both previous deletes hang
        await _feed_tg_text(dp, bot, 101, "Новый запрос", update_id=22)
        t3 = handlers.user_processing_tasks.get(101)
        assert t3 is not None
        await asyncio.wait_for(t3, timeout=2.0)
        assert "После отмены всё ок" in tg.sent_messages.values()
        assert not any("не так быстро" in t.lower() for t in tg.sent_messages.values())

        release_all.set()
        await handlers.wait_pending_message_cleanups(timeout=2.0)
        assert len(tg.deleted_ids) == 3
    finally:
        ai_hang.set()
        release_all.set()
        await _close_tg_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_topic_switch_and_new_dialogue_during_hung_cleanup(clean_env, monkeypatch):
    """Topic switch and /new_dialogue succeed immediately via real Dispatcher while cleanup hangs."""
    tg = ControlledTelegramSession()
    release_all = asyncio.Event()
    # Block only turn 1's AI processing message cleanup (1001), not the /new_dialogue confirmation menu dismiss.
    tg.delete_release[1001] = release_all

    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=["Ответ 1", "Ответ в теме 2"]))
    bot, dp = _make_tg_dispatcher(tg)
    try:
        await _feed_tg_text(dp, bot, 101, "Привет", update_id=30)
        t1 = handlers.user_processing_tasks.get(101)
        await asyncio.wait_for(t1, timeout=2.0)
        assert handlers.pending_message_cleanup_count() == 1

        # /new_dialogue via real Dispatcher
        await asyncio.wait_for(_feed_tg_text(dp, bot, 101, "/new_dialogue", update_id=31), timeout=2.0)
        reset_mid = max(mid for mid, mk in tg.sent_markups.items() if isinstance(mk, InlineKeyboardMarkup))
        reset_markup = tg.sent_markups[reset_mid]
        confirm_cb = next(
            btn.callback_data
            for row in reset_markup.inline_keyboard
            for btn in row
            if btn.callback_data and "reset" in btn.callback_data and "cancel" not in btn.callback_data
        )
        await asyncio.wait_for(
            _feed_tg_callback(dp, bot, 101, confirm_cb, update_id=32, message_id=reset_mid, markup=reset_markup),
            timeout=2.0,
        )

        # Switch to Topic 2 via real Dispatcher
        await asyncio.wait_for(_feed_tg_callback(dp, bot, 101, "select_topic_2", update_id=33), timeout=2.0)
        async with clean_env() as session:
            user = await session.get(User, 101)
            assert user.current_topic_id == 2

        await _feed_tg_text(dp, bot, 101, "Вопрос в теме 2", update_id=34)
        t2 = handlers.user_processing_tasks.get(101)
        await asyncio.wait_for(t2, timeout=2.0)
        assert "Ответ в теме 2" in tg.sent_messages.values()
        assert not any("не так быстро" in t.lower() for t in tg.sent_messages.values())

        release_all.set()
        await handlers.wait_pending_message_cleanups(timeout=2.0)
        assert handlers.pending_message_cleanup_count() == 0
    finally:
        release_all.set()
        await _close_tg_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_concurrent_users_and_isolated_bot_instances_same_message_id(clean_env, monkeypatch):
    """Concurrent users and two Bot instances sharing (chat_id, message_id) do not collide or block each other."""
    tg_a = ControlledTelegramSession()
    tg_b = ControlledTelegramSession()
    release_a = asyncio.Event()
    release_b = asyncio.Event()
    tg_a.delete_release[1001] = release_a
    tg_b.delete_release[1001] = release_b

    bot_a = Bot("111111:TOKEN_A", session=tg_a)
    bot_b = Bot("222222:TOKEN_B", session=tg_b)
    handlers.router._parent_router = None
    dp = Dispatcher()
    dp.include_router(handlers.router)

    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value="Ок"))
    try:
        # Two separate Bot instances deleting identical (chat_id=101, message_id=1001)
        msg_a = Message(
            message_id=1001,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=1, is_bot=True, first_name="A"),
            text="tmp",
        ).as_(bot_a)
        msg_b = Message(
            message_id=1001,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=2, is_bot=True, first_name="B"),
            text="tmp",
        ).as_(bot_b)
        ta = handlers._schedule_ai_processing_message_cleanup(msg_a, user_id=101, context="instA")
        tb = handlers._schedule_ai_processing_message_cleanup(msg_b, user_id=101, context="instB")
        assert ta is not tb
        assert handlers.pending_message_cleanup_count() == 2

        # Users 101 and 102 run concurrently while instA/instB cleanups remain hung
        await asyncio.gather(
            _feed_tg_text(dp, bot_a, 101, "От Алисы", update_id=40),
            _feed_tg_text(dp, bot_a, 102, "От Боба", update_id=41),
        )
        await asyncio.wait_for(
            asyncio.gather(handlers.user_processing_tasks[101], handlers.user_processing_tasks[102]),
            timeout=2.0,
        )
        assert not single_flight.is_busy("telegram", 101)
        assert not single_flight.is_busy("telegram", 102)

        release_a.set()
        release_b.set()
        await handlers.wait_pending_message_cleanups(timeout=2.0)
        assert (101, 1001) in tg_a.deleted_ids
        assert (101, 1001) in tg_b.deleted_ids
    finally:
        release_a.set()
        release_b.set()
        dp.sub_routers.clear()
        handlers.router._parent_router = None
        await bot_a.session.close()
        await bot_b.session.close()


@pytest.mark.asyncio
async def test_processing_message_disabled_in_config(clean_env, monkeypatch):
    """When ai_processing_message_enabled=False, no DeleteMessage is sent and no cleanup task is created."""
    async with clean_env() as session:
        cfg = await session.get(BotGeneralConfig, 1)
        cfg.ai_processing_message_enabled = False
        await session.commit()

    tg = ControlledTelegramSession()
    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value="Ответ без заглушки"))
    bot, dp = _make_tg_dispatcher(tg)
    try:
        await _feed_tg_text(dp, bot, 101, "Привет", update_id=50)
        await asyncio.wait_for(handlers.user_processing_tasks[101], timeout=2.0)
        assert not any(isinstance(c, DeleteMessage) for c in tg.calls)
        assert handlers.pending_message_cleanup_count() == 0
        assert "Ответ без заглушки" in tg.sent_messages.values()
    finally:
        await _close_tg_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_edited_thinking_message_is_never_deleted_tg_and_max(clean_env, monkeypatch):
    """Once a temporary thinking message is edited into a real reply, it is never overwritten or deleted."""
    # Telegram process_user_prompt: edit_text succeeds, then later send_show_images raises
    tg = ControlledTelegramSession()
    bot = Bot("123456:TEST_BOT_TOKEN", session=tg)
    storage = MemoryStorage()
    state = FSMContext(storage=storage, key=StorageKey(bot_id=123456, chat_id=101, user_id=101))
    monkeypatch.setattr(handlers, "get_ai_response", AsyncMock(return_value="Финальный ответ пользователю"))
    show_calls = 0

    async def boom_after_text(*args, **kwargs):
        nonlocal show_calls
        show_calls += 1
        if show_calls == 2:
            raise RuntimeError("after-text failure")

    monkeypatch.setattr(handlers, "send_show_images", boom_after_text)
    monkeypatch.setattr(handlers, "_report_ai_failure", AsyncMock())
    try:
        user_msg = Message(
            message_id=60,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=101, is_bot=False, first_name="Alice"),
            text="Вопрос",
        ).as_(bot)
        await handlers.process_user_prompt(user_msg, 101, "Вопрос", bot, state)
        assert not any(isinstance(c, DeleteMessage) for c in tg.calls)
        assert tg.sent_messages[1001] == "Финальный ответ пользователю"
        assert len(tg.sent_messages) == 2  # error sent as a new message, not overwriting 1001
        assert handlers.pending_message_cleanup_count() == 0
    finally:
        await bot.session.close()

    # MAX _execute_ai_dialogue_turn: edit_message succeeds -> never deleted
    client = ControlledMaxClient()
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(return_value="MAX отредактированный ответ"))
    await max_common.run_ai_dialogue(client, chat_id=501, user_id=MAX_ID_OFFSET + 501, prompt_text="Привет")
    assert client.deleted == []
    assert client.edited == [("mid.1", "MAX отредактированный ответ")]
    assert max_common.pending_message_cleanup_count() == 0


@pytest.mark.asyncio
async def test_process_user_prompt_hung_delete_fallback_and_cancel(clean_env, monkeypatch):
    """process_user_prompt falls back to new message without hanging when edit_text fails and deleteMessage hangs, and cleans up on cancel."""
    tg = ControlledTelegramSession()
    release_all = asyncio.Event()
    tg.block_all_deletes_release = release_all
    tg.edit_errors[1001] = RuntimeError("cannot edit")
    bot = Bot("123456:TEST_BOT_TOKEN", session=tg)
    state = FSMContext(storage=MemoryStorage(), key=StorageKey(bot_id=123456, chat_id=101, user_id=101))
    monkeypatch.setattr(handlers, "get_ai_response", AsyncMock(return_value="Fallback ответ"))
    try:
        user_msg = Message(
            message_id=70,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=101, is_bot=False, first_name="Alice"),
            text="Вопрос",
        ).as_(bot)
        await asyncio.wait_for(handlers.process_user_prompt(user_msg, 101, "Вопрос", bot, state), timeout=2.0)
        assert "Fallback ответ" in tg.sent_messages.values()
        assert 1001 in tg.delete_started

        # CancelledError during AI call schedules cleanup of unedited thinking_msg (1003)
        started = asyncio.Event()
        hang = asyncio.Event()

        async def slow(*args, **kwargs):
            started.set()
            await hang.wait()

        monkeypatch.setattr(handlers, "get_ai_response", slow)
        task = asyncio.create_task(handlers.process_user_prompt(user_msg, 101, "Отмена", bot, state))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
        assert 1003 in tg.delete_started

        release_all.set()
        await handlers.wait_pending_message_cleanups(timeout=2.0)
        assert {mid for _, mid in tg.deleted_ids} == {1001, 1003}
    finally:
        release_all.set()
        await bot.session.close()


@pytest.mark.asyncio
async def test_telegram_photo_message_hung_cleanup_releases_single_flight(clean_env, monkeypatch):
    """Real Dispatcher photo flow with hung delete_message on processing_msg and m_gen_status releases single_flight immediately."""
    tg = ControlledTelegramSession()
    tg.file_bytes = source_png()
    release_all = asyncio.Event()
    tg.block_all_deletes_release = release_all

    monkeypatch.setattr(ai_integration, "analyze_image_content", AsyncMock(return_value="Красивое фото GEN_IMG: blue sky"))
    monkeypatch.setattr(ai_integration, "generate_image", AsyncMock(return_value=source_png()))
    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value="Спасибо за фото!"))

    bot, dp = _make_tg_dispatcher(tg)
    try:
        photo_update = Update(
            update_id=80,
            message=Message(
                message_id=80,
                date=datetime.now(timezone.utc),
                chat=Chat(id=101, type="private"),
                from_user=TelegramUser(id=101, is_bot=False, first_name="Alice"),
                photo=[PhotoSize(file_id="ph-1", file_unique_id="phu-1", width=64, height=64)],
                caption="Посмотри",
            ),
        )
        await asyncio.wait_for(dp.feed_update(bot, photo_update), timeout=3.0)
        assert not single_flight.is_busy("telegram", 101)
        assert len(tg.sent_photos) == 1
        assert len(tg.delete_started) == 2  # processing_msg + m_gen_status

        await _feed_tg_text(dp, bot, 101, "Следующий вопрос", update_id=81)
        await asyncio.wait_for(handlers.user_processing_tasks[101], timeout=2.0)
        assert "Спасибо за фото!" in tg.sent_messages.values()
        assert not any("не так быстро" in t.lower() for t in tg.sent_messages.values())

        release_all.set()
        await handlers.wait_pending_message_cleanups(timeout=2.0)
        assert len(tg.deleted_ids) == 3
    finally:
        release_all.set()
        await _close_tg_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_voice_message_hung_cleanup_and_transcription_preserved(clean_env, monkeypatch):
    """Voice handler: hung delete on TelegramBadRequest fallback doesn't block; edited transcription is preserved on cancel; no-sub cleans up non-blockingly."""
    async with clean_env() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.transcription_provider = "OpenAI"
        cfg.openai_api_key = "sk-test-voice"
        cfg.max_voice_duration_sec = 180
        await session.commit()

    tg = ControlledTelegramSession()
    release_all = asyncio.Event()
    tg.block_all_deletes_release = release_all
    transcribe_mock = AsyncMock(return_value="Привет голосом")
    monkeypatch.setattr(handlers, "transcribe_voice_message", transcribe_mock)
    monkeypatch.setattr(handlers, "process_user_prompt", AsyncMock())
    monkeypatch.setattr(handlers, "_sync_user_birthdate_from_telegram", AsyncMock())

    bot, dp = _make_tg_dispatcher(tg)
    try:
        # (a) TelegramBadRequest on edit_text -> schedules non-blocking delete of thinking_msg 1001
        tg.edit_errors[1001] = TelegramBadRequest(
            method=EditMessageText(chat_id=101, message_id=1001, text="x"),
            message="Bad Request: can't parse",
        )
        voice_u1 = Update(
            update_id=90,
            message=Message(
                message_id=90,
                date=datetime.now(timezone.utc),
                chat=Chat(id=101, type="private"),
                from_user=TelegramUser(id=101, is_bot=False, first_name="Alice"),
                voice=Voice(file_id="v-1", file_unique_id="vu-1", duration=5),
            ),
        )
        await asyncio.wait_for(dp.feed_update(bot, voice_u1), timeout=2.0)
        assert not single_flight.is_busy("telegram", 101)
        assert 1001 in tg.delete_started
        assert any("Привет голосом" in t for t in tg.sent_messages.values())

        # (b) Successful edit_text into transcription, then CancelledError during process_user_prompt -> transcription NOT deleted!
        monkeypatch.setattr(handlers, "process_user_prompt", AsyncMock(side_effect=asyncio.CancelledError))
        voice_u2 = Update(
            update_id=91,
            message=Message(
                message_id=91,
                date=datetime.now(timezone.utc),
                chat=Chat(id=101, type="private"),
                from_user=TelegramUser(id=101, is_bot=False, first_name="Alice"),
                voice=Voice(file_id="v-2", file_unique_id="vu-2", duration=5),
            ),
        )
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(dp.feed_update(bot, voice_u2), timeout=2.0)
        assert not single_flight.is_busy("telegram", 101)
        assert 1003 in tg.edited_messages
        assert 1003 not in tg.delete_started

        # (c) No subscription -> rejected BEFORE download/transcription; paywall sent, single_flight released
        async with clean_env() as session:
            sub = await session.get(SubscriptionConfig, 1)
            sub.subscriptions_enabled = True
            await session.commit()
        monkeypatch.setattr(handlers, "process_user_prompt", AsyncMock())
        calls_before = transcribe_mock.await_count
        voice_u3 = Update(
            update_id=92,
            message=Message(
                message_id=92,
                date=datetime.now(timezone.utc),
                chat=Chat(id=101, type="private"),
                from_user=TelegramUser(id=101, is_bot=False, first_name="Alice"),
                voice=Voice(file_id="v-3", file_unique_id="vu-3", duration=5),
            ),
        )
        await asyncio.wait_for(dp.feed_update(bot, voice_u3), timeout=2.0)
        assert not single_flight.is_busy("telegram", 101)
        assert transcribe_mock.await_count == calls_before
        assert any("подписк" in t.lower() for t in tg.sent_messages.values())

        release_all.set()
        await handlers.wait_pending_message_cleanups(timeout=2.0)
        assert {mid for _, mid in tg.deleted_ids} == {1001}
    finally:
        release_all.set()
        await _close_tg_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_ai_button_and_retry_with_hung_cleanup(clean_env, monkeypatch):
    """ai_btn: and ai_retry: callbacks release single_flight immediately while deleteMessage hangs."""
    tg = ControlledTelegramSession()
    release_all = asyncio.Event()
    tg.block_all_deletes_release = release_all

    monkeypatch.setattr(
        ai_integration,
        "_call_gemini_api",
        AsyncMock(side_effect=["Ответ на кнопку", TimeoutError("provider timeout"), "Ответ после retry", "Обычный ответ"]),
    )
    bot, dp = _make_tg_dispatcher(tg)
    try:
        # 1. ai_btn:
        cb_data = build_action_callback_data("continue_topic", 0)
        btn_markup = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="Дальше", callback_data=cb_data)]])
        await asyncio.wait_for(
            _feed_tg_callback(dp, bot, 101, cb_data, update_id=100, message_id=900, markup=btn_markup),
            timeout=2.0,
        )
        assert not single_flight.is_busy("telegram", 101)
        assert "Ответ на кнопку" in tg.sent_messages.values()

        # 2. Trigger retryable failure to obtain real ai_retry:<id> button, then click it
        await _feed_tg_text(dp, bot, 101, "Сбойни", update_id=101)
        await asyncio.wait_for(handlers.user_processing_tasks[101], timeout=2.0)
        retry_entry = next(
            (mid, mk, btn.callback_data)
            for mid, mk in tg.sent_markups.items()
            if isinstance(mk, InlineKeyboardMarkup)
            for row in mk.inline_keyboard
            for btn in row
            if btn.callback_data and btn.callback_data.startswith("ai_retry:")
        )
        retry_mid, retry_mk, retry_cb = retry_entry
        await asyncio.wait_for(
            _feed_tg_callback(dp, bot, 101, retry_cb, update_id=102, message_id=retry_mid, markup=retry_mk),
            timeout=2.0,
        )
        await asyncio.wait_for(handlers.user_processing_tasks[101], timeout=2.0)
        assert not single_flight.is_busy("telegram", 101)
        assert "Ответ после retry" in tg.sent_messages.values()

        # 3. Follow-up ordinary text succeeds while all deletes are still hung
        await _feed_tg_text(dp, bot, 101, "И ещё", update_id=103)
        await asyncio.wait_for(handlers.user_processing_tasks[101], timeout=2.0)
        assert "Обычный ответ" in tg.sent_messages.values()
        assert not any("не так быстро" in t.lower() for t in tg.sent_messages.values())

        release_all.set()
        await handlers.wait_pending_message_cleanups(timeout=2.0)
        assert len(tg.deleted_ids) == 4
    finally:
        release_all.set()
        await _close_tg_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_max_image_kickoff_and_voice_non_blocking_cleanup(clean_env, monkeypatch):
    """MAX image (edit/gen status), hidden kickoff (scope change), and voice (cancel) clean up non-blockingly."""
    client = ControlledMaxClient()
    release_all = asyncio.Event()
    client.block_all_deletes_release = release_all

    # 1. Image with EDIT_IMG
    monkeypatch.setattr(max_ai, "analyze_image", AsyncMock(return_value="EDIT_IMG: [brighter]"))
    monkeypatch.setattr(max_common, "edit_image", AsyncMock(return_value=b"edited"))
    await asyncio.wait_for(
        max_common.run_ai_dialogue_with_image(client, chat_id=501, user_id=MAX_ID_OFFSET + 501, image_bytes=b"raw", caption="осветли"),
        timeout=2.0,
    )
    assert "mid.1" in client.delete_started

    # 2. Hidden kickoff scope mismatch while delete_message hangs
    async def change_scope_during_ai(*args, **kwargs):
        async with clean_env() as session:
            u = await session.get(User, MAX_ID_OFFSET + 501)
            u.current_topic_id = 2
            await session.commit()
        return "Запоздалый ответ"

    monkeypatch.setattr(max_common, "get_ai_response", change_scope_during_ai)
    outcome = await asyncio.wait_for(
        max_common.run_hidden_ai_kickoff(
            client,
            chat_id=501,
            user_id=MAX_ID_OFFSET + 501,
            synthetic_prompt="kick",
            expected_dialogue_id=1,
            expected_topic_id=1,
        ),
        timeout=2.0,
    )
    assert outcome.status == "scope_changed"
    kickoff_mid = [mid for mid, txt in client.sent if "Думаю" in txt][-1]
    assert kickoff_mid in client.delete_started

    # 3. Voice cancelled during transcribe_audio schedules cleanup of unedited thinking_message_id
    started = asyncio.Event()
    hang = asyncio.Event()

    async def slow_transcribe(*args, **kwargs):
        started.set()
        await hang.wait()

    monkeypatch.setattr(max_ai, "transcribe_audio", slow_transcribe)
    vtask = asyncio.create_task(max_common.run_ai_dialogue_with_voice(client, chat_id=501, user_id=MAX_ID_OFFSET + 501, audio_bytes=b"ogg"))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    vtask.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(vtask, timeout=1.0)
    voice_mid = [mid for mid, txt in client.sent if "Распознаю" in txt][-1]
    assert voice_mid in client.delete_started

    release_all.set()
    await max_common.wait_pending_message_cleanups(timeout=2.0)
    assert { "mid.1", kickoff_mid, voice_mid }.issubset(set(client.deleted))


@pytest.mark.asyncio
async def test_certificate_issuance_and_continuation_with_hung_cleanup(clean_env, monkeypatch):
    """PR #108: hung deleteMessage does not delay continuation, yet single_flight stays held until continuation finishes."""
    png = source_png()
    w, _ = normalized_source(png).size
    base = {
        "font_key": "certificate_regular",
        "min_font_size": 12,
        "max_font_size": 30,
        "align": "center",
        "valign": "middle",
        "color": "#FFFFFF",
        "uppercase": False,
        "max_lines": 1,
        "required": True,
    }
    tpl_cfg = bind_source(
        png,
        {
            "student": {**base, "label": "Слушатель", "bbox": [20, 20, w - 20, 90], "sample_value": "Анна"},
            "issue_date": {**base, "label": "Дата", "bbox": [20, 120, w - 20, 190], "sample_value": "07.11.2026"},
        },
    )
    async with clean_env() as session:
        coll = MediaCollection(id=1, name="certs")
        media = MediaLibrary(
            id=10,
            file_id="tpl-file-1",
            file_name="diploma_test",
            media_type="photo",
            category="certs",
            render_template_enabled=True,
            render_template_config=tpl_cfg,
        )
        session.add_all([coll, media])
        await session.flush()
        await session.execute(media_collection_items.insert().values(collection_id=1, media_id=10))
        await session.execute(topic_collection_association.insert().values(topic_id=1, collection_id=1))
        await session.commit()

    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 6, 21, 5, 0, tzinfo=timezone.utc))

    tg = ControlledTelegramSession()
    tg.file_bytes = png
    release_all = asyncio.Event()
    tg.block_all_deletes_release = release_all

    cont_started = asyncio.Event()
    cont_release = asyncio.Event()
    call_num = 0

    async def scripted_ai(*args, **kwargs):
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            return 'Готово!\n[RENDER_IMG_MEDIA: diploma_test | {"student": "Анна"}]'
        if call_num == 2:
            cont_started.set()
            await cont_release.wait()
            return "Поздравляю с получением документа!"
        return "Рад помочь!"

    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=scripted_ai))
    bot, dp = _make_tg_dispatcher(tg)
    try:
        await _feed_tg_text(dp, bot, 101, "Выдай диплом Анне", update_id=110)
        # Continuation must start promptly even though deleteMessage(1001) is still hanging!
        await asyncio.wait_for(cont_started.wait(), timeout=3.0)
        assert len(tg.sent_documents) == 1
        assert 1001 in tg.delete_started
        assert (101, 1001) not in tg.deleted_ids

        # While continuation is actively running, single_flight MUST remain held (not released early!).
        assert single_flight.is_busy("telegram", 101)
        await _feed_tg_text(dp, bot, 101, "Слишком рано", update_id=111)
        assert any("не так быстро" in t.lower() for t in tg.sent_messages.values())

        # Finish continuation -> turn finishes & releases single_flight even while deleteMessage(1001) hangs.
        cont_release.set()
        await asyncio.wait_for(handlers.user_processing_tasks[101], timeout=3.0)
        assert not single_flight.is_busy("telegram", 101)
        assert "Поздравляю с получением документа!" in tg.sent_messages.values()

        async with clean_env() as session:
            receipt = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == 101))
            assert receipt is not None
            assert receipt.continuation_status == cfs.CONT_COMPLETED

        # Next user message succeeds without AI_BUSY while deleteMessage(1001) is still hanging.
        busy_count_before = sum(1 for t in tg.sent_messages.values() if "не так быстро" in t.lower())
        await _feed_tg_text(dp, bot, 101, "Спасибо!", update_id=112)
        await asyncio.wait_for(handlers.user_processing_tasks[101], timeout=2.0)
        assert "Рад помочь!" in tg.sent_messages.values()
        busy_count_after = sum(1 for t in tg.sent_messages.values() if "не так быстро" in t.lower())
        assert busy_count_after == busy_count_before

        release_all.set()
        await handlers.wait_pending_message_cleanups(timeout=2.0)
        assert handlers.pending_message_cleanup_count() == 0
    finally:
        cont_release.set()
        release_all.set()
        await _close_tg_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_shutdown_cancels_active_cleanups_before_closing_transport(clean_env, monkeypatch):
    """Both Telegram main.on_shutdown and MAX create_web_app on_shutdown cancel active cleanup tasks before closing transport."""
    import main as tg_main

    events: list[str] = []
    tg = ControlledTelegramSession()
    tg.delete_release[3001] = asyncio.Event()
    tg.on_close_hook = lambda: events.append(f"tg_close:pending={handlers.pending_message_cleanup_count()}")
    bot = Bot("123456:TEST_BOT_TOKEN", session=tg)
    msg = Message(
        message_id=3001,
        date=datetime.now(timezone.utc),
        chat=Chat(id=101, type="private"),
        from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
        text="tmp",
    ).as_(bot)
    task_tg = handlers._schedule_ai_processing_message_cleanup(msg, user_id=101, context="shutdown.tg", timeout=60.0)
    assert handlers.pending_message_cleanup_count() == 1

    await tg_main.on_shutdown(bot, Dispatcher())
    assert task_tg.cancelled()
    assert handlers.pending_message_cleanup_count() == 0
    assert events == ["tg_close:pending=0"]

    # MAX shutdown via create_web_app
    import notification_routing

    mx_events: list[str] = []
    mx_client = ControlledMaxClient()
    mx_client.delete_release["mid.shut"] = asyncio.Event()
    mx_client.on_close_hook = lambda: mx_events.append(f"mx_close:pending={max_common.pending_message_cleanup_count()}")
    fake_settings = SimpleNamespace(
        use_polling=False,
        webhook_base_url="",
        webhook_path="/max/webhook",
        webhook_secret="",
        update_types=None,
        bot_name="test_max_bot",
        max_api_base="https://max.test",
        max_token="tok",
    )
    monkeypatch.setenv("SKIP_LIVE_BOT_VERIFICATION", "1")
    monkeypatch.setattr(notification_routing, "validate_process_notification_configuration_async", AsyncMock())
    monkeypatch.setattr(notification_routing, "detect_current_instance", lambda: {"id": "test_max", "username": "test_max_bot", "pm2_name": "test-max"})
    monkeypatch.setattr(max_app, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(max_app, "validate_webhook_runtime_settings", lambda s: None)
    monkeypatch.setattr(max_app, "init_db", AsyncMock())
    monkeypatch.setattr(max_app, "init_storage", AsyncMock())
    monkeypatch.setattr(max_app, "MaxApiClient", lambda *a, **kw: mx_client)
    web_app = await max_app.create_web_app()
    task_mx = max_common.schedule_max_message_cleanup(mx_client, "mid.shut", user_id=501, chat_id=501, context="shutdown.mx", timeout=60.0)
    assert max_common.pending_message_cleanup_count() == 1
    web_app.freeze()
    await web_app.shutdown()
    assert task_mx.cancelled()
    assert max_common.pending_message_cleanup_count() == 0
    assert mx_events == ["mx_close:pending=0"]


def test_uvloop_eager_start_and_non_blocking_cleanup():
    """Verify eager_start works on uvloop.Loop (production loop) without leaking tasks."""
    uvloop = pytest.importorskip("uvloop")

    async def _run():
        tracker = BackgroundCleanupTracker("uv", logger=logging.getLogger("test.uv"))
        called: list[str] = []

        async def instant():
            called.append("instant")

        t_fast = tracker.schedule(instant, label="fast")
        assert called == ["instant"]
        assert t_fast is not None and t_fast.done()
        assert tracker.pending_count() == 0

        gate = asyncio.Event()

        async def slow():
            called.append("slow_start")
            await gate.wait()
            called.append("slow_end")

        t_slow = tracker.schedule(slow, label="slow", timeout=30.0)
        assert called == ["instant", "slow_start"]
        assert t_slow is not None and not t_slow.done()
        assert tracker.pending_count() == 1

        cancelled = await tracker.cancel_pending(timeout=1.0)
        assert cancelled == 1
        assert tracker.pending_count() == 0

    uvloop.run(_run())


@pytest.mark.asyncio
async def test_telegram_shutdown_drains_active_ai_and_recovery_tasks_and_blocks_late_cleanups(clean_env, monkeypatch):
    """Codex P2 regression: on_shutdown stops scheduling, cancels active user_processing_tasks & cert recovery, and blocks late cleanups before closing bot.session."""
    import main as tg_main

    tg = ControlledTelegramSession()
    bot, dp = _make_tg_dispatcher(tg)
    ai_started = asyncio.Event()
    ai_hang = asyncio.Event()
    rec_started = asyncio.Event()
    rec_hang = asyncio.Event()
    shutdown_started = False
    deletes_after_shutdown: list[int] = []
    close_snapshots: list[dict] = []

    orig_make_request = tg.make_request

    async def tracking_make_request(b, method, timeout=None):
        if shutdown_started and isinstance(method, DeleteMessage):
            deletes_after_shutdown.append(int(method.message_id))
        return await orig_make_request(b, method, timeout=timeout)

    monkeypatch.setattr(tg, "make_request", tracking_make_request)

    async def slow_ai(*args, **kwargs):
        ai_started.set()
        await ai_hang.wait()
        return "never"

    async def slow_reconcile(*args, **kwargs):
        rec_started.set()
        await rec_hang.wait()

    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=slow_ai))
    monkeypatch.setattr(handlers, "reconcile_stuck_receipts", slow_reconcile)

    try:
        # 1. Start active Telegram AI turn (processing_message 1001 already sent, awaiting AI)
        await _feed_tg_text(dp, bot, 101, "Долгий запрос", update_id=200)
        await asyncio.wait_for(ai_started.wait(), timeout=2.0)
        user_task = handlers.user_processing_tasks.get(101)
        assert user_task is not None and not user_task.done()
        assert single_flight.is_busy("telegram", 101)

        # 2. Start active certificate recovery task
        recovery_task = asyncio.create_task(handlers.process_pending_telegram_certificate_continuations(bot))
        await asyncio.wait_for(rec_started.wait(), timeout=2.0)

        # 3. Also schedule a previously hung cleanup task
        tg.delete_release[3002] = asyncio.Event()
        hung_msg = Message(
            message_id=3002,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
            text="tmp",
        ).as_(bot)
        hung_cleanup = handlers._schedule_ai_processing_message_cleanup(hung_msg, user_id=101, context="pre_shutdown", timeout=60.0)
        assert handlers.pending_message_cleanup_count() == 1

        tg.on_close_hook = lambda: close_snapshots.append(
            {
                "user_task_done": user_task.done(),
                "recovery_task_done": recovery_task.done(),
                "hung_cleanup_cancelled": hung_cleanup.cancelled(),
                "tracked_user_tasks": len(handlers.user_processing_tasks),
                "pending_cleanups": handlers.pending_message_cleanup_count(),
                "is_busy_101": single_flight.is_busy("telegram", 101),
            }
        )

        shutdown_started = True
        await tg_main.on_shutdown(bot, dp)

        assert close_snapshots == [
            {
                "user_task_done": True,
                "recovery_task_done": True,
                "hung_cleanup_cancelled": True,
                "tracked_user_tasks": 0,
                "pending_cleanups": 0,
                "is_busy_101": False,
            }
        ]
        # Neither the unwinding user_task's processing_message (1001) nor a late cleanup may hit deleteMessage after shutdown starts.
        assert deletes_after_shutdown == []
        late_msg = Message(
            message_id=3003,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type="private"),
            from_user=TelegramUser(id=999, is_bot=True, first_name="Bot"),
            text="late",
        ).as_(bot)
        assert handlers._schedule_ai_processing_message_cleanup(late_msg, user_id=101, context="late") is None
        assert handlers.pending_message_cleanup_count() == 0

        # Scheduling a new drain_runner after shutdown refuses cleanly and releases its buffered lease.
        late_lease = single_flight.try_claim("telegram", 102)
        assert late_lease is not None
        handlers.user_message_buffers[102] = ["after shutdown"]
        handlers.user_message_buffer_leases[102] = late_lease
        assert handlers._schedule_telegram_drain_runner_locked(102, bot) is None
        assert not single_flight.is_busy("telegram", 102)
        assert 102 not in handlers.user_processing_tasks
        assert 102 not in handlers.user_message_buffers
    finally:
        ai_hang.set()
        rec_hang.set()
        handlers.reset_telegram_ai_runtime_shutdown()
        dp.sub_routers.clear()
        handlers.router._parent_router = None


@pytest.mark.asyncio
async def test_telegram_shutdown_drains_direct_voice_photo_and_button_handlers(clean_env, monkeypatch):
    """Verify on_shutdown cancels & awaits direct Telegram AI handlers (voice, photo, ai_btn) and releases their leases before closing bot.session."""
    import main as tg_main

    async with clean_env() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.transcription_provider = "OpenAI"
        cfg.openai_api_key = "sk-test-shutdown"
        cfg.max_voice_duration_sec = 180
        session.add(
            User(
                id=103,
                name="Carol",
                first_name="Carol",
                accepted_disclaimer=True,
                current_dialogue_id=1,
                current_topic_id=1,
            )
        )
        await session.commit()

    tg = ControlledTelegramSession()
    tg.file_bytes = source_png()
    bot, dp = _make_tg_dispatcher(tg)

    voice_started, voice_hang = asyncio.Event(), asyncio.Event()
    photo_started, photo_hang = asyncio.Event(), asyncio.Event()
    btn_started, btn_hang = asyncio.Event(), asyncio.Event()
    shutdown_started = False
    deletes_after_shutdown: list[int] = []
    close_snapshots: list[dict] = []

    orig_make_request = tg.make_request

    async def tracking_make_request(b, method, timeout=None):
        if shutdown_started and isinstance(method, DeleteMessage):
            deletes_after_shutdown.append(int(method.message_id))
        return await orig_make_request(b, method, timeout=timeout)

    monkeypatch.setattr(tg, "make_request", tracking_make_request)

    async def slow_transcribe(*args, **kwargs):
        voice_started.set()
        await voice_hang.wait()
        return "never"

    async def slow_vision(*args, **kwargs):
        photo_started.set()
        await photo_hang.wait()
        return "never"

    async def slow_btn_ai(*args, **kwargs):
        btn_started.set()
        await btn_hang.wait()
        return "never"

    transcribe_mock = AsyncMock(side_effect=slow_transcribe)
    monkeypatch.setattr(handlers, "transcribe_voice_message", transcribe_mock)
    monkeypatch.setattr(ai_integration, "analyze_image_content", AsyncMock(side_effect=slow_vision))
    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=slow_btn_ai))

    loop = asyncio.get_running_loop()
    try:
        voice_update = Update(
            update_id=301,
            message=Message(
                message_id=301,
                date=datetime.now(timezone.utc),
                chat=Chat(id=101, type="private"),
                from_user=TelegramUser(id=101, is_bot=False, first_name="Alice"),
                voice=Voice(file_id="v-shut", file_unique_id="vu-shut", duration=3),
            ),
        )
        photo_update = Update(
            update_id=302,
            message=Message(
                message_id=302,
                date=datetime.now(timezone.utc),
                chat=Chat(id=102, type="private"),
                from_user=TelegramUser(id=102, is_bot=False, first_name="Bob"),
                photo=[PhotoSize(file_id="p-shut", file_unique_id="pu-shut", width=64, height=64)],
            ),
        )
        cb_data = build_action_callback_data("go_next", 0)
        btn_markup = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="Go", callback_data=cb_data)]])

        t_voice = asyncio.create_task(dp.feed_update(bot, voice_update))
        t_photo = asyncio.create_task(dp.feed_update(bot, photo_update))
        t_btn = asyncio.create_task(_feed_tg_callback(dp, bot, 103, cb_data, update_id=303, message_id=901, markup=btn_markup))

        await asyncio.wait_for(asyncio.gather(voice_started.wait(), photo_started.wait(), btn_started.wait()), timeout=3.0)
        assert single_flight.is_busy("telegram", 101)
        assert single_flight.is_busy("telegram", 102)
        assert single_flight.is_busy("telegram", 103)

        tg.on_close_hook = lambda: close_snapshots.append(
            {
                "voice_done": t_voice.done(),
                "photo_done": t_photo.done(),
                "btn_done": t_btn.done(),
                "busy": (
                    single_flight.is_busy("telegram", 101),
                    single_flight.is_busy("telegram", 102),
                    single_flight.is_busy("telegram", 103),
                ),
                "active_registry": len(handlers._active_telegram_ai_tasks.get(loop, {})),
                "pending_cleanups": handlers.pending_message_cleanup_count(),
            }
        )

        shutdown_started = True
        await tg_main.on_shutdown(bot, dp)

        assert close_snapshots == [
            {
                "voice_done": True,
                "photo_done": True,
                "btn_done": True,
                "busy": (False, False, False),
                "active_registry": 0,
                "pending_cleanups": 0,
            }
        ]
        assert deletes_after_shutdown == []

        # New direct voice request after shutdown exits cleanly without transcribing or leaking single_flight lease.
        calls_before = transcribe_mock.await_count
        await dp.feed_update(bot, voice_update.model_copy(update={"update_id": 304}))
        assert transcribe_mock.await_count == calls_before
        assert not single_flight.is_busy("telegram", 101)
    finally:
        voice_hang.set()
        photo_hang.set()
        btn_hang.set()
        handlers.reset_telegram_ai_runtime_shutdown()
        dp.sub_routers.clear()
        handlers.router._parent_router = None
