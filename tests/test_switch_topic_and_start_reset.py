"""End-to-end architectural, concurrency (ABA/cycle/recovery), and UI journey tests
for AI-driven `[SWITCH_TOPIC: ID|MAIN]` navigation and `/start` return-to-main setting.

All conversational tests intercept at the raw outbound HTTP boundary (`httpx.AsyncClient.post`)
while running the real `ai_integration` / `max_messenger_bot.ai` request builder, real SQLite
database, real `aiogram.Dispatcher` with strict Pydantic + HTML + callback-limit validation,
and real `MaxBotApplication` webhook update dispatcher.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

os.environ.setdefault("TESTING", "true")
os.environ.setdefault("BOT_TOKEN", "123456:TEST_BOT_TOKEN")
os.environ.setdefault("BOT_INSTANCE_ID", "psychobot-switch-topic-test")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("BASE_WEBHOOK_URL", "https://example.test")

from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramNetworkError
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageReplyMarkup,
    EditMessageText,
    GetChat,
    GetFile,
    GetMe,
    SendChatAction,
    SendDocument,
    SendMessage,
    SendPhoto,
    SetMyCommands,
    TelegramMethod,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    ChatFullInfo,
    Document,
    File as TgFile,
    InlineKeyboardButton,
    Message,
    PhotoSize,
    Update,
    User as TgUser,
    Voice,
)
import httpx
import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import admin_content_authoring
import ai_integration
from ai_request_builder import build_response_language_directive
from ai_request_singleflight import AI_BUSY_MESSAGE, single_flight
import automation_admin
import certificate_followup_service as cfs
import database
from database import (
    AIConfig,
    AILog,
    Base,
    BotGeneralConfig,
    CertificateIssuanceReceipt,
    Content,
    EventScenario,
    FollowupCampaign,
    FollowupStep,
    MediaCollection,
    MediaLibrary,
    Message as DBMessage,
    SubscriptionConfig,
    SubscriptionPlan,
    TestConfig as DBTestConfig,
    TestQuestion as DBTestQuestion,
    TestSession as DBTestSession,
    Topic,
    User,
    UserSubscription,
    media_collection_items,
    topic_collection_association,
)
import event_admin_telegram
from event_service import _user_tx_locks
import followups
import handlers
from max_messenger_bot.api import MaxApiClient
from max_messenger_bot.app import MaxBotApplication
from max_messenger_bot.models import MAX_ID_OFFSET
from max_messenger_bot.services import (
    common as max_common,
    topics as max_topics,
)
from max_messenger_bot.storage import StorageBase
from media_image_edit import extract_media_edit_directive
from media_template_renderer import bind_source
from media_templates import extract_template_directive
from memory_mode import MEMORY_MODE_GLOBAL, MEMORY_MODE_RESET, MEMORY_MODE_TOPIC
from provider_models import get_default_model
from response_buttons import (
    MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS,
    AutoNavigationChain,
    TopicSwitchDirective,
    extract_response_buttons,
    extract_topic_switch_directive,
)
from result_history import SYSTEM_EVENT_ROLE, select_ai_history_messages
from system_events import AITurnScopeSnapshot
from tests.test_media_templates import source_png
from topic_management import delete_topic_with_dependencies
from translation_service import refresh_translation_cache


_TELEGRAM_HTML_TAGS = frozenset({
    "b", "strong", "i", "em", "u", "ins", "s", "strike", "del",
    "span", "tg-spoiler", "a", "tg-emoji", "code", "pre", "blockquote",
})


class _StrictTelegramHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        assert tag in _TELEGRAM_HTML_TAGS, f"Unsupported Telegram HTML tag: <{tag}>"
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack and self.stack[-1] == tag, f"Unbalanced closing tag </{tag}>; open={self.stack}"
        self.stack.pop()

    def handle_startendtag(self, tag: str, attrs) -> None:
        raise AssertionError(f"Self-closing HTML tag unsupported by Telegram: <{tag}/>")


def _utf16_len(value: str) -> int:
    return len(value.encode("utf-16-le")) // 2


def _assert_valid_telegram_html(text: str) -> None:
    parser = _StrictTelegramHTMLParser()
    parser.feed(text)
    parser.close()
    assert not parser.stack, f"Unclosed Telegram HTML tags: {parser.stack}\n{text}"


def _assert_inline_keyboard_limits(markup) -> str:
    rows = getattr(markup, "inline_keyboard", None)
    if rows is None:
        return ""
    total = 0
    for row in rows:
        assert 1 <= len(row) <= 8, f"Row must have 1..8 buttons, got {len(row)}"
        for btn in row:
            total += 1
            assert btn.text and btn.text.strip(), f"Empty button text in {btn!r}"
            if btn.callback_data is not None:
                encoded = btn.callback_data.encode("utf-8")
                assert 1 <= len(encoded) <= 64, f"Callback data exceeds 64 bytes ({len(encoded)}): {btn.callback_data!r}"
    assert total <= 100, f"InlineKeyboardMarkup exceeds 100 buttons: {total}"
    raw_json = markup.model_dump_json(exclude_none=True)
    assert len(raw_json.encode("utf-8")) <= 10_240
    return raw_json


class ValidatingTelegramSession(BaseSession):
    """Real aiogram BaseSession validating every outgoing method, HTML payload, and keyboard."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[TelegramMethod[Any]] = []
        self._msg_seq = 500
        self._answered_query_ids: set[str] = set()
        self.fail_next_send_matching: str | None = None
        self.file_contents: dict[str, bytes] = {}
        self.sent_documents: list[tuple[str, bytes, str | None]] = []

    async def close(self) -> None:
        return None

    async def make_request(self, bot: Bot, method: TelegramMethod[Any], timeout: int | None = None) -> Any:
        markup = getattr(method, "reply_markup", None)
        if markup is not None and getattr(markup, "inline_keyboard", None) is not None:
            _assert_inline_keyboard_limits(markup)
        if isinstance(method, (EditMessageText, SendMessage)) and method.text is not None:
            assert _utf16_len(method.text) <= 4096, f"Message exceeds 4096 UTF-16 units: {_utf16_len(method.text)}"
            assert method.text.strip(), "Attempted to send empty text message to Telegram!"
            parse_mode = getattr(method, "parse_mode", None)
            if parse_mode in (None, "HTML", "html") or str(parse_mode).endswith("DEFAULT"):
                _assert_valid_telegram_html(method.text)
            if self.fail_next_send_matching and self.fail_next_send_matching in method.text:
                self.fail_next_send_matching = None
                raise TelegramNetworkError(method=method, message="Simulated Telegram send failure")
        if isinstance(method, AnswerCallbackQuery):
            if method.text is not None:
                assert len(method.text) <= 200
            assert method.callback_query_id not in self._answered_query_ids, (
                f"Duplicate AnswerCallbackQuery for {method.callback_query_id}"
            )
            self._answered_query_ids.add(method.callback_query_id)
            self.calls.append(method)
            return True

        self.calls.append(method)
        now = datetime.now(timezone.utc)
        if isinstance(method, GetMe):
            return TgUser(id=999, is_bot=True, first_name="Psychobot", username="psychobot_test_bot")
        if isinstance(method, GetChat):
            return ChatFullInfo(
                id=int(method.chat_id),
                type=ChatType.PRIVATE,
                accent_color_id=0,
                max_reaction_count=0,
            )
        if isinstance(method, SetMyCommands):
            return True
        if isinstance(method, SendChatAction):
            return True
        if isinstance(method, DeleteMessage):
            return True
        if isinstance(method, EditMessageReplyMarkup):
            return True
        if isinstance(method, GetFile):
            return TgFile(file_id=method.file_id, file_unique_id=f"u-{method.file_id}", file_path=f"files/{method.file_id}")
        if isinstance(method, EditMessageText):
            return Message(
                message_id=int(method.message_id or 1),
                date=now,
                chat=Chat(id=int(method.chat_id or 1), type=ChatType.PRIVATE),
                text=method.text or "",
                reply_markup=method.reply_markup if hasattr(method.reply_markup, "inline_keyboard") else None,
            ).as_(bot)
        if isinstance(method, SendMessage):
            self._msg_seq += 1
            return Message(
                message_id=self._msg_seq,
                date=now,
                chat=Chat(id=int(method.chat_id), type=ChatType.PRIVATE),
                text=method.text or "",
                reply_markup=method.reply_markup if hasattr(method.reply_markup, "inline_keyboard") else None,
            ).as_(bot)
        if isinstance(method, SendDocument):
            self._msg_seq += 1
            doc = method.document
            fname = getattr(doc, "filename", "doc.txt")
            data = getattr(doc, "data", b"")
            self.sent_documents.append((fname, data, method.caption))
            return Message(
                message_id=self._msg_seq,
                date=now,
                chat=Chat(id=int(method.chat_id), type=ChatType.PRIVATE),
                document=Document(file_id=f"doc-{self._msg_seq}", file_unique_id=f"u-{self._msg_seq}", file_name=fname),
                caption=method.caption,
            ).as_(bot)
        if isinstance(method, SendPhoto):
            self._msg_seq += 1
            return Message(
                message_id=self._msg_seq,
                date=now,
                chat=Chat(id=int(method.chat_id), type=ChatType.PRIVATE),
                caption=method.caption,
            ).as_(bot)
        return True

    async def stream_content(self, url: str, headers: dict[str, Any] | None = None, timeout: int = 30, chunk_size: int = 65536, raise_for_status: bool = True):
        for key, payload in self.file_contents.items():
            if key in url:
                yield payload
                return
        yield b""


def _validate_max_api_payload(path: str, json_data: dict[str, Any] | None) -> None:
    if path != "/messages" or not isinstance(json_data, dict):
        return
    text = json_data.get("text")
    attachments = json_data.get("attachments") or []
    assert (isinstance(text, str) and text.strip()) or attachments, f"Empty MAX message payload: {json_data}"
    if isinstance(text, str) and text:
        assert len(text) <= 4096
    for att in attachments:
        if isinstance(att, dict) and att.get("type") == "inline_keyboard":
            buttons = att.get("payload", {}).get("buttons", [])
            for row in buttons:
                assert 1 <= len(row) <= 8
                for btn in row:
                    assert btn.get("text") and str(btn["text"]).strip()
                    if btn.get("type") == "callback":
                        payload = str(btn.get("payload") or "")
                        assert 1 <= len(payload.encode("utf-8")) <= 64, f"MAX callback > 64B: {payload}"


class FakeOpenRouterTransport:
    """Deterministic OpenRouter HTTP responder capturing real constructed AI request payloads."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.responses: list[Any] = []

    def queue(self, *items: Any) -> None:
        self.responses.extend(items)

    async def handle_post(self, url: str, *args: Any, **kwargs: Any) -> httpx.Response:
        body = kwargs.get("json")
        if body is None and "content" in kwargs:
            raw = kwargs["content"]
            body = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        assert isinstance(body, dict), f"Expected JSON body for {url}, got {body!r}"
        self.requests.append({"url": str(url), "json": body})
        assert self.responses, f"Unexpected extra LLM request #{len(self.requests)}: {body.get('messages')}"
        nxt = self.responses.pop(0)
        if callable(nxt):
            result = nxt(body)
            if asyncio.iscoroutine(result):
                result = await result
            text = result
        else:
            text = nxt
        return httpx.Response(
            200,
            json={
                "id": f"gen-test-{len(self.requests)}",
                "model": body.get("model", get_default_model("OpenRouter", "chat")),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 35,
                    "total_tokens": 155,
                },
            },
            request=httpx.Request("POST", str(url)),
        )


def _system_prompt_of(req: dict[str, Any]) -> str:
    messages = req["json"].get("messages") or []
    sys_msgs = [m.get("content", "") for m in messages if m.get("role") == "system"]
    return "\n\n".join(str(c) for c in sys_msgs)


def _all_message_contents(req: dict[str, Any]) -> str:
    messages = req["json"].get("messages") or []
    return "\n".join(f"[{m.get('role')}]: {m.get('content')}" for m in messages)


def _reset_global_runtime_state() -> None:
    from topic_navigation_recovery import clear_local_superseded_navigations

    clear_local_superseded_navigations()
    single_flight.clear()
    _user_tx_locks.clear()
    handlers.user_message_buffers.clear()
    handlers.user_message_buffer_event_ids.clear()
    handlers.user_message_buffer_leases.clear()
    handlers.user_isolated_turn_queues.clear()
    handlers.user_processing_tasks.clear()
    handlers.user_scheduling_locks.clear()
    handlers.user_locks.clear()
    handlers._ai_button_claims.clear()


async def _drain_all_telegram_tasks(timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        tasks = [t for t in list(handlers.user_processing_tasks.values()) if t is not None and not t.done()]
        if not tasks:
            await asyncio.sleep(0.02)
            tasks_retry = [t for t in list(handlers.user_processing_tasks.values()) if t is not None and not t.done()]
            if not tasks_retry:
                return
            tasks = tasks_retry
        await asyncio.gather(*tasks, return_exceptions=True)


async def _drain_all_max_tasks(app: MaxBotApplication, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        tasks = [t for t in list(app.background_tasks) if not t.done()]
        if not tasks:
            await asyncio.sleep(0.02)
            if not [t for t in list(app.background_tasks) if not t.done()]:
                return
            continue
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest_asyncio.fixture
async def runtime_env(tmp_path, monkeypatch):
    monkeypatch.setenv("BOT_INSTANCE_ID", "psychobot-switch-topic-test")
    _reset_global_runtime_state()
    db_path = tmp_path / "switch_topic_e2e.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(StorageBase.metadata.create_all)

    for mod in list(sys.modules.values()):
        if mod is not None and hasattr(mod, "async_session_maker"):
            monkeypatch.setattr(mod, "async_session_maker", sessions)
    monkeypatch.setattr(database, "engine", engine)

    # Zero initial buffer delay in tests so real drain_runner runs deterministically fast without fake sleeps
    orig_schedule = handlers._schedule_telegram_drain_runner_locked

    def _fast_schedule(uid, bot, state=None, initial_delay=0.0):
        return orig_schedule(uid, bot, state=state, initial_delay=0.0 if initial_delay == 0.8 else initial_delay)

    monkeypatch.setattr(handlers, "_schedule_telegram_drain_runner_locked", _fast_schedule)

    llm = FakeOpenRouterTransport()

    async def _patched_post(self, url, *args, **kwargs):
        return await llm.handle_post(url, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "post", _patched_post)

    async with sessions() as session:
        session.add_all([
            AIConfig(
                id=1,
                provider="OpenRouter",
                openrouter_api_key="sk-or-test-key",
                openrouter_model=get_default_model("OpenRouter", "chat"),
                vision_provider="OpenRouter",
                vision_model=get_default_model("OpenRouter", "chat"),
                transcription_provider="OpenAI",
                openai_api_key="sk-openai-test-key",
                system_prompt="MAIN_DISPATCHER_PROMPT_MARKER: Ты главный ИИ-диспетчер.",
                memory_mode=MEMORY_MODE_TOPIC,
            ),
            BotGeneralConfig(
                id=1,
                profile_collect_name=False,
                profile_collect_gender=False,
                profile_collect_age=False,
                ai_processing_message_enabled=True,
                ai_processing_message_text="Думаю...",
                reset_topic_on_start=False,
            ),
            SubscriptionConfig(
                id=1,
                subscriptions_enabled=False,
                topics_enabled=True,
                referral_enabled=True,
                referral_bonus_days_referrer=2,
                referral_bonus_days_referral=3,
            ),
            Content(key="start_message", text_content="Добро пожаловать на стартовый экран!", is_visible=True),
            Content(key="disclaimer", text_content="Текст дисклеймера", is_visible=False),
            Content(key="about_me", button_title="Об авторе", text_content="Раздел об авторе", is_visible=True),
        ])
        await session.commit()
    await refresh_translation_cache(sessions)

    # Set up real Telegram Dispatcher with isolated fresh Router copy? Note: aiogram Routers bind to one parent
    # Dispatcher, so detach after teardown just like existing dispatcher tests.
    routers = [
        handlers.router,
        automation_admin.router,
        admin_content_authoring.router,
        event_admin_telegram.router,
    ]
    for r in routers:
        r._parent_router = None
    storage = MemoryStorage()
    dp = Dispatcher(storage=storage)
    for r in routers:
        dp.include_router(r)

    tg_session = ValidatingTelegramSession()
    bot = Bot(token="123456:TEST_BOT_TOKEN", session=tg_session, default=handlers.DefaultBotProperties(parse_mode="HTML") if hasattr(handlers, "DefaultBotProperties") else None)

    # Set up real MAX application with validating transport
    max_captured: list[dict[str, Any]] = []
    max_fail_next_matching: list[str] = []

    async def _fake_max_request(method: str, path: str, *, params=None, json_data=None, expected_status=200):
        _validate_max_api_payload(path, json_data)
        if path in ("/messages",) and isinstance(json_data, dict):
            txt = str(json_data.get("text") or "")
            if max_fail_next_matching and max_fail_next_matching[0] in txt:
                max_fail_next_matching.pop(0)
                raise RuntimeError("Simulated MAX API failure")
        max_captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": f"max-mid-{len(max_captured)}"}}}
        return {}

    max_client = MaxApiClient(token="max-test-token", base_url="http://max.local")
    max_client.bot_name = "psychobot_max"
    max_client._request = _fake_max_request
    max_uploaded_files: list[tuple[str, str]] = []

    async def _fake_max_upload_file(media_type: str, file_path: str) -> dict[str, Any]:
        content_str = Path(file_path).read_text(encoding="utf-8")
        max_uploaded_files.append((media_type, content_str))
        return {"token": f"max-file-tok-{len(max_uploaded_files)}"}

    max_client.upload_file = _fake_max_upload_file
    max_bot_app = MaxBotApplication(client=max_client)

    update_counter = 1000

    async def tg_send_text(user_id: int, text: str, *, is_admin: bool = False, first_name: str = "Client") -> list[TelegramMethod[Any]]:
        nonlocal update_counter
        update_counter += 1
        before = len(tg_session.calls)
        msg = Message(
            message_id=update_counter,
            date=datetime.now(timezone.utc),
            chat=Chat(id=user_id, type=ChatType.PRIVATE),
            from_user=TgUser(id=user_id, is_bot=False, first_name=first_name, username=f"user_{user_id}"),
            text=text,
        ).as_(bot)
        await dp.feed_update(bot, Update(update_id=update_counter, message=msg))
        await _drain_all_telegram_tasks()
        await handlers._message_cleanup_tracker.wait_all()
        return tg_session.calls[before:]

    async def tg_click(user_id: int, message: Message, callback_data: str, *, first_name: str = "Client") -> list[TelegramMethod[Any]]:
        nonlocal update_counter
        update_counter += 1
        before = len(tg_session.calls)
        cb = CallbackQuery(
            id=f"cb-{update_counter}",
            from_user=TgUser(id=user_id, is_bot=False, first_name=first_name, username=f"user_{user_id}"),
            chat_instance=f"ci-{user_id}",
            message=message,
            data=callback_data,
        ).as_(bot)
        await dp.feed_update(bot, Update(update_id=update_counter, callback_query=cb))
        await _drain_all_telegram_tasks()
        await handlers._message_cleanup_tracker.wait_all()
        return tg_session.calls[before:]

    async def max_send_text(raw_uid: int, text: str, *, update_type: str = "message_created", payload: str | None = None, update_id_override: str | None = None) -> list[dict[str, Any]]:
        nonlocal update_counter
        update_counter += 1
        before = len(max_captured)
        upd: dict[str, Any] = {
            "update_type": update_type,
            "update_id": update_id_override or f"max-upd-{update_counter}",
            "chat_id": raw_uid,
            "user": {"user_id": raw_uid, "name": f"MaxUser{raw_uid}", "username": f"max_{raw_uid}"},
            "message": {
                "mid": f"in-mid-{update_counter}",
                "body": {"mid": f"in-mid-{update_counter}", "text": text},
                "recipient": {"chat_id": raw_uid},
                "sender": {"user_id": raw_uid, "name": f"MaxUser{raw_uid}", "username": f"max_{raw_uid}"},
            },
        }
        if payload is not None:
            upd["payload"] = payload
        await max_bot_app.handle_update(upd)
        await _drain_all_max_tasks(max_bot_app)
        await max_common._message_cleanup_tracker.wait_all()
        return max_captured[before:]

    async def max_click(raw_uid: int, payload: str, *, attachments: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        nonlocal update_counter
        update_counter += 1
        before = len(max_captured)
        await max_bot_app.handle_update({
            "update_type": "message_callback",
            "update_id": f"max-cb-upd-{update_counter}",
            "callback": {
                "callback_id": f"max-cb-{update_counter}",
                "payload": payload,
                "sender": {"user_id": raw_uid, "name": f"MaxUser{raw_uid}", "username": f"max_{raw_uid}"},
            },
            "message": {
                "mid": "max-screen-mid",
                "recipient": {"chat_id": raw_uid},
                "body": {"attachments": attachments or []},
            },
        })
        await _drain_all_max_tasks(max_bot_app)
        await max_common._message_cleanup_tracker.wait_all()
        return max_captured[before:]

    try:
        yield {
            "sessions": sessions,
            "llm": llm,
            "dp": dp,
            "bot": bot,
            "tg_session": tg_session,
            "tg_send_text": tg_send_text,
            "tg_click": tg_click,
            "max_app": max_bot_app,
            "max_client": max_client,
            "max_captured": max_captured,
            "max_fail_next_matching": max_fail_next_matching,
            "max_send_text": max_send_text,
            "max_click": max_click,
        }
    finally:
        await _drain_all_telegram_tasks()
        await _drain_all_max_tasks(max_bot_app)
        await handlers._message_cleanup_tracker.wait_all()
        await max_common._message_cleanup_tracker.wait_all()
        for r in routers:
            r._parent_router = None
        _reset_global_runtime_state()
        await engine.dispose()


def _tg_visible_texts(calls: list[TelegramMethod[Any]]) -> list[str]:
    texts: list[str] = []
    for c in calls:
        if isinstance(c, (SendMessage, EditMessageText)) and c.text:
            if c.text.strip() not in ("Думаю...", "🤖 Думаю..."):
                texts.append(c.text)
    return texts


def _tg_buttons(calls: list[TelegramMethod[Any]]) -> list[InlineKeyboardButton]:
    btns: list[InlineKeyboardButton] = []
    for c in calls:
        if isinstance(c, (SendMessage, EditMessageText)) and getattr(c.reply_markup, "inline_keyboard", None):
            for row in c.reply_markup.inline_keyboard:
                btns.extend(row)
    return btns


def _max_visible_texts(calls: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    for item in calls:
        if item["path"] == "/messages":
            txt = str(item["body"].get("text") or "")
            if txt and txt.strip() not in ("Думаю...", "🤖 Думаю..."):
                out.append(txt)
    return out


def _max_buttons(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    btns: list[dict[str, Any]] = []
    for item in calls:
        if item["path"] == "/messages":
            for att in item["body"].get("attachments") or []:
                if isinstance(att, dict) and att.get("type") == "inline_keyboard":
                    for row in att.get("payload", {}).get("buttons", []):
                        btns.extend(row)
    return btns


# ==============================================================================
# 1. PARSER CONTRACT, QUOTES/CODE ISOLATION, BUTTON REGRESSION & CONFLICTS
# ==============================================================================

def test_switch_topic_parser_strict_syntax_quotes_code_and_button_isolation():
    # Valid numeric & MAIN
    ext_num = extract_topic_switch_directive("Предлагаю перейти к работе с тревожностью.\n\n[SWITCH_TOPIC: 19]")
    assert ext_num.directive == TopicSwitchDirective("topic", 19, "[SWITCH_TOPIC: 19]")
    assert ext_num.clean_text == "Предлагаю перейти к работе с тревожностью."
    assert ext_num.conflict_reason is None

    ext_main = extract_topic_switch_directive("Возвращаю в основной диалог.\n[SWITCH_TOPIC: MAIN]")
    assert ext_main.directive == TopicSwitchDirective("main", None, "[SWITCH_TOPIC: MAIN]")
    assert ext_main.clean_text == "Возвращаю в основной диалог."

    # Directive-only response
    ext_only = extract_topic_switch_directive("  [SWITCH_TOPIC: 42]  ")
    assert ext_only.directive == TopicSwitchDirective("topic", 42, "[SWITCH_TOPIC: 42]")
    assert ext_only.clean_text == ""

    # Never rendered as an action button even if passed directly to extract_response_buttons
    clean_btn, rows_btn = extract_response_buttons("Текст\n[SWITCH_TOPIC: 19]\n[SWITCH_TOPIC: MAIN]")
    assert rows_btn == []

    # Existing explicit topic service buttons keep working byte-for-byte
    clean_svc, rows_svc = extract_response_buttons(
        "Нажмите кнопку:\n[Перейти к теме](btn:svc:topic:19) | [Основной диалог](btn:svc:topic:main)"
    )
    assert clean_svc == "Нажмите кнопку:"
    assert len(rows_svc) == 1 and len(rows_svc[0]) == 2
    assert rows_svc[0][0].value == "svc:topic:19"
    assert rows_svc[0][1].value == "svc:topic:main"

    # Quotes, examples, inline code, fenced code blocks, indented code MUST NOT execute
    non_executable_samples = [
        "```\n[SWITCH_TOPIC: 19]\n```",
        "~~~\n[SWITCH_TOPIC: MAIN]\n~~~",
        "`[SWITCH_TOPIC: 19]`",
        "Пример команды: `[SWITCH_TOPIC: 19]`",
        "> [SWITCH_TOPIC: 19]",
        "    [SWITCH_TOPIC: 19]",
        "\t[SWITCH_TOPIC: 19]",
        "Пример использования: [SWITCH_TOPIC: 19]",
        "«[SWITCH_TOPIC: 19]»",
        '"[SWITCH_TOPIC: MAIN]"',
        "- [SWITCH_TOPIC: 19]",
    ]
    for sample in non_executable_samples:
        res = extract_topic_switch_directive(sample)
        assert res.directive is None, f"Must not execute from quote/code/example: {sample!r}"
        assert res.had_switch_directive is False
        _, parsed_rows = extract_response_buttons(res.clean_text)
        assert parsed_rows == [], f"Must never turn into button: {sample!r}"

    # Malformed standalone service lines are stripped without mutating state
    malformed_samples = [
        "Ответ\n[SWITCH_TOPIC: 0]",
        "Ответ\n[SWITCH_TOPIC: -5]",
        "Ответ\n[SWITCH_TOPIC: anxiety]",
        "Ответ\n[SWITCH_TOPIC: main]",
        "Ответ\n[SWITCH_TOPIC]",
        "Ответ\n[SWITCH_TOPIC: ]",
        "Ответ\n[SWITCH_TOPIC: 9999999999]",
        "Ответ\nSWITCH_TOPIC: 19",
        "Ответ\n[SWITCH_TOPIC: 19 | 20]",
    ]
    for bad in malformed_samples:
        res = extract_topic_switch_directive(bad)
        assert res.directive is None, f"Malformed directive must not execute: {bad!r}"
        assert res.had_switch_directive is True
        assert res.conflict_reason is not None
        assert "SWITCH_TOPIC" not in res.clean_text
        assert res.clean_text == "Ответ"

    # Conflicting multiple directives -> all stripped, none executed
    for multi in (
        "Текст\n[SWITCH_TOPIC: 19]\n[SWITCH_TOPIC: 20]",
        "Текст\n[SWITCH_TOPIC: 19]\n[SWITCH_TOPIC: MAIN]",
        "Текст\n[SWITCH_TOPIC: 19]\n[SWITCH_TOPIC: 19]",
        "Текст\n[SWITCH_TOPIC: 19]\n[SWITCH_TOPIC: bad]",
    ):
        res = extract_topic_switch_directive(multi)
        assert res.directive is None
        assert res.had_switch_directive is True
        assert res.conflict_reason in ("multiple_switch_directives", "conflicting_invalid_switch_directive")
        assert res.clean_text == "Текст"


def test_media_templates_image_edit_history_and_locale_directive_contracts():
    # RENDER_IMG_MEDIA + SWITCH_TOPIC conflict -> rejected
    tpl_dir, _ = extract_template_directive(
        'Текст\n[RENDER_IMG_MEDIA: cert.png | {"name": "Иван"}]\n[SWITCH_TOPIC: 19]'
    )
    assert tpl_dir is None

    # EDIT_IMG_MEDIA + SWITCH_TOPIC conflict -> rejected & stripped
    edit_dir, edit_clean = extract_media_edit_directive(
        "Текст\n[EDIT_IMG_MEDIA: card.png | add glow]\n[SWITCH_TOPIC: 19]"
    )
    assert edit_dir is None
    assert "SWITCH_TOPIC" not in edit_clean

    # result_history defense-in-depth stripping
    msg = SimpleNamespace(
        role="assistant",
        content="Переключаю.\n[SWITCH_TOPIC: 19]",
        ai_context_content="Переключаю.\n[SWITCH_TOPIC: 19]",
        topic_id=None,
        topic=None,
    )
    selected = select_ai_history_messages([msg], limit_first=2, limit_recent=10)
    assert len(selected) == 1
    assert selected[0].content == "Переключаю."
    assert "SWITCH_TOPIC" not in selected[0].content

    # Directive-only row does not resurrect raw directive from ai_context_content
    msg_only = SimpleNamespace(
        role="assistant",
        content="",
        ai_context_content="[SWITCH_TOPIC: 19]",
        topic_id=None,
        topic=None,
    )
    assert select_ai_history_messages([msg_only], limit_first=2, limit_recent=10) == []

    # Language directive keeps [SWITCH_TOPIC: ...] byte-for-byte in EN/PT
    assert "[SWITCH_TOPIC: ...]" in build_response_language_directive("en")
    assert "[SWITCH_TOPIC: ...]" in build_response_language_directive("pt")


# ==============================================================================
# 2. CORE AI JOURNEYS (TG & MAX, ALL MEMORY MODES, ACTUAL REQUEST PAYLOAD PROOF)
# ==============================================================================

@pytest.mark.asyncio
@pytest.mark.parametrize("memory_mode", [MEMORY_MODE_RESET, MEMORY_MODE_TOPIC, MEMORY_MODE_GLOBAL])
async def test_telegram_full_ai_navigation_journeys_and_memory_modes(runtime_env, memory_mode):
    """Covers Journeys 1, 2, 3, 4, 6, 7, 9, 10:
    Main -> Topic 19 -> Topic 20 -> Topic 19 (revisit) -> MAIN across all 3 memory modes,
    proving actual constructed LLM request system prompts, history scoping, exports, and AILog audit.
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    tg_send_text = runtime_env["tg_send_text"]
    tg_click = runtime_env["tg_click"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    bot: Bot = runtime_env["bot"]

    uid = 7001
    admin_id = 9001
    async with sessions() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.memory_mode = memory_mode
        session.add_all([
            User(id=uid, first_name="Алексей", name="Алексей", gender="male", accepted_disclaimer=True),
            User(id=admin_id, first_name="Admin", is_admin=True, can_view_history=True, accepted_disclaimer=True),
            Topic(
                id=19,
                name="Работа с тревожностью",
                system_prompt="TOPIC_19_ANXIETY_PROMPT_MARKER: Ты специалист по тревожности.",
                start_message="Добро пожаловать в тему работы с тревожностью!",
                is_active=True,
                auto_start_dialogue=False,
            ),
            Topic(
                id=20,
                name="Качество сна",
                system_prompt="TOPIC_20_SLEEP_PROMPT_MARKER: Ты сомнолог.",
                start_message="Добро пожаловать в тему сна!",
                is_active=True,
                auto_start_dialogue=False,
            ),
        ])
        await session.commit()

    # Step 1: Main dialogue -> AI outputs prose + [SWITCH_TOPIC: 19]
    llm.queue("Предлагаю перейти к работе с тревожностью.\n\n[SWITCH_TOPIC: 19]")
    calls_1 = await tg_send_text(uid, "Меня беспокоит сильная тревога")
    texts_1 = _tg_visible_texts(calls_1)
    btns_1 = _tg_buttons(calls_1)

    assert any("Предлагаю перейти к работе с тревожностью." in t for t in texts_1)
    assert any("Добро пожаловать в тему работы с тревожностью!" in t for t in texts_1)
    assert not any("SWITCH_TOPIC" in t for t in texts_1)
    assert not any("SWITCH_TOPIC" in (b.text or "") or "SWITCH_TOPIC" in (b.callback_data or "") for b in btns_1)
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    async with sessions() as session:
        u = await session.get(User, uid)
        assert u.current_topic_id == 19
        # Verify AILog diagnostic audit kept raw_response while DBMessage stripped directive
        log_row = (await session.execute(select(AILog).where(AILog.user_id == uid).order_by(AILog.id.desc()))).scalars().first()
        assert log_row is not None and "[SWITCH_TOPIC: 19]" in (log_row.raw_response or "")
        assistant_msgs = (
            await session.execute(
                select(DBMessage).where(DBMessage.user_id == uid, DBMessage.role == "assistant")
            )
        ).scalars().all()
        assert len(assistant_msgs) == 1
        assert assistant_msgs[0].topic_id is None  # Saved in SOURCE (Main) dialogue!
        assert "SWITCH_TOPIC" not in assistant_msgs[0].content
        assert "SWITCH_TOPIC" not in (assistant_msgs[0].ai_context_content or "")

    # Step 2: Next user message uses Topic 19's system prompt; directive-only switch [SWITCH_TOPIC: 20]
    llm.queue("[SWITCH_TOPIC: 20]")
    calls_2 = await tg_send_text(uid, "А ещё я плохо сплю из-за тревоги")
    texts_2 = _tg_visible_texts(calls_2)
    assert "TOPIC_19_ANXIETY_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
    assert "MAIN_DISPATCHER_PROMPT_MARKER" not in _system_prompt_of(llm.requests[-1])
    if memory_mode == MEMORY_MODE_GLOBAL:
        assert "Меня беспокоит сильная тревога" in _all_message_contents(llm.requests[-1])
    else:
        assert "Меня беспокоит сильная тревога" not in _all_message_contents(llm.requests[-1])
    # Directive-only response sends NO empty text and delivers Topic 20 welcome cleanly
    assert any("Добро пожаловать в тему сна!" in t for t in texts_2)
    assert not any("SWITCH_TOPIC" in t for t in texts_2)

    # Step 3: In Topic 20 -> next request uses Topic 20's system prompt -> switch back to previously visited Topic 19
    if memory_mode in (MEMORY_MODE_TOPIC, MEMORY_MODE_GLOBAL):
        llm.queue(
            "Возвращаемся к тревожности.\n[SWITCH_TOPIC: 19]",
            "С возвращением к теме тревожности! Продолжим с того места, где остановились.",
        )
    else:
        llm.queue("Возвращаемся к тревожности.\n[SWITCH_TOPIC: 19]")
    calls_3 = await tg_send_text(uid, "Давайте вернемся к тревоге")
    texts_3 = _tg_visible_texts(calls_3)
    if memory_mode in (MEMORY_MODE_TOPIC, MEMORY_MODE_GLOBAL):
        assert "TOPIC_20_SLEEP_PROMPT_MARKER" in _system_prompt_of(llm.requests[-2])
        assert "TOPIC_19_ANXIETY_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
        assert any("Продолжаем тему" in t for t in texts_3)
        assert any("С возвращением к теме тревожности!" in t for t in texts_3)
    else:
        assert "TOPIC_20_SLEEP_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
        assert any("Добро пожаловать в тему работы с тревожностью!" in t for t in texts_3)

    async with sessions() as session:
        u = await session.get(User, uid)
        assert u.current_topic_id == 19

    # Step 4: Now in Topic 19 -> AI outputs [SWITCH_TOPIC: MAIN] -> returns to Main & runs Main continuation kickoff
    llm.queue(
        "Практика завершена, возвращаю в основной режим.\n\n[SWITCH_TOPIC: MAIN]",
        "С возвращением в основной диалог! Чем займёмся дальше?",
    )
    calls_4 = await tg_send_text(uid, "Спасибо, упражнение помогло")
    texts_4 = _tg_visible_texts(calls_4)
    assert "TOPIC_19_ANXIETY_PROMPT_MARKER" in _system_prompt_of(llm.requests[-2])
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
    assert any("Мы вернулись в основной диалог" in t for t in texts_4)
    assert any("С возвращением в основной диалог!" in t for t in texts_4)
    assert not any("SWITCH_TOPIC" in t for t in texts_4)

    async with sessions() as session:
        u = await session.get(User, uid)
        assert u.current_topic_id is None

    # Step 5: Next user message in Main uses Main system prompt, and dialogue export has ZERO leaked directives
    llm.queue("Отлично, продолжаем в основном диалоге.")
    await tg_send_text(uid, "Что дальше?")
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
    assert "SWITCH_TOPIC" not in _all_message_contents(llm.requests[-1])

    # Verify dialogue history export (.txt and .json) has zero SWITCH_TOPIC leakage
    admin_anchor = Message(
        message_id=9900,
        date=datetime.now(timezone.utc),
        chat=Chat(id=admin_id, type=ChatType.PRIVATE),
        from_user=TgUser(id=admin_id, is_bot=False, first_name="Admin"),
        text="/admin",
    ).as_(bot)
    tg_session.sent_documents.clear()
    exp_menu_calls = await tg_click(admin_id, admin_anchor, f"export_set_topic_{uid}_all", first_name="Admin")
    exp_btns = _tg_buttons(exp_menu_calls)
    txt_btn = next(b for b in exp_btns if (b.callback_data or "").startswith(f"run_single_txt_no_{uid}_"))
    json_btn = next(b for b in exp_btns if (b.callback_data or "").startswith(f"run_single_json_no_{uid}_"))
    await tg_click(admin_id, admin_anchor, txt_btn.callback_data, first_name="Admin")
    await tg_click(admin_id, admin_anchor, json_btn.callback_data, first_name="Admin")
    assert len(tg_session.sent_documents) == 2
    for fname, doc_bytes, _ in tg_session.sent_documents:
        exported = doc_bytes.decode("utf-8")
        assert "SWITCH_TOPIC" not in exported, f"Leaked SWITCH_TOPIC in export {fname}:\n{exported}"


@pytest.mark.asyncio
async def test_telegram_and_max_auto_start_and_long_acyclic_5_hop_chain(runtime_env):
    """Covers Journeys 4, 5, 8, 11, 12 + Refinement 2:
    Proves 5-hop autonomous acyclic pipeline (Main -> T1 -> T2 -> T3 -> T4 -> T5 with auto_start_dialogue=True)
    is NOT artificially capped at 3 hops, and verifies full parity on MAX!
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    tg_send_text = runtime_env["tg_send_text"]
    max_send_text = runtime_env["max_send_text"]

    tg_uid = 7010
    max_raw_uid = 8010
    async with sessions() as session:
        session.add(User(id=tg_uid, first_name="TG", name="TG", gender="female", accepted_disclaimer=True))
        for stage in range(1, 6):
            session.add(
                Topic(
                    id=100 + stage,
                    name=f"Этап {stage}",
                    system_prompt=f"STAGE_{stage}_PROMPT_MARKER",
                    start_message=f"Вход в этап {stage}",
                    is_active=True,
                    auto_start_dialogue=True,
                )
            )
        await session.commit()

    # Queue 6 responses: Main -> 101 -> 102 -> 103 -> 104 -> 105 (5 autonomous hops!)
    llm.queue(
        "Маршрутизирую на этап 1.\n[SWITCH_TOPIC: 101]",
        "Этап 1 выполнен.\n[SWITCH_TOPIC: 102]",
        "Этап 2 выполнен.\n[SWITCH_TOPIC: 103]",
        "Этап 3 выполнен.\n[SWITCH_TOPIC: 104]",
        "Этап 4 выполнен.\n[SWITCH_TOPIC: 105]",
        "Добро пожаловать в финальный Этап 5! Расскажите подробнее.",
    )
    llm.requests.clear()
    tg_calls = await tg_send_text(tg_uid, "Запусти полный маршрут диагностики")
    assert len(llm.requests) == 6
    expected_markers = [
        "MAIN_DISPATCHER_PROMPT_MARKER",
        "STAGE_1_PROMPT_MARKER",
        "STAGE_2_PROMPT_MARKER",
        "STAGE_3_PROMPT_MARKER",
        "STAGE_4_PROMPT_MARKER",
        "STAGE_5_PROMPT_MARKER",
    ]
    for req, marker in zip(llm.requests, expected_markers):
        assert marker in _system_prompt_of(req)
    tg_texts = _tg_visible_texts(tg_calls)
    assert any("Добро пожаловать в финальный Этап 5!" in t for t in tg_texts)
    assert not any("SWITCH_TOPIC" in t for t in tg_texts)
    async with sessions() as session:
        assert (await session.get(User, tg_uid)).current_topic_id == 105

    # Now verify the exact same 5-hop auto-start chain + return to MAIN on MAX!
    # Ensure MAX user has name & disclaimer accepted so onboarding doesn't pause the chain
    max_db_uid = MAX_ID_OFFSET + max_raw_uid
    await max_common.ensure_user(max_db_uid, "max_u", "Max User", public_name="Max User")
    async with sessions() as session:
        mu = await session.get(User, max_db_uid)
        mu.name = "MaxClient"
        mu.accepted_disclaimer = True
        await session.commit()

    llm.requests.clear()
    llm.queue(
        "MAX старт маршрута.\n[SWITCH_TOPIC: 101]",
        "[SWITCH_TOPIC: 102]",
        "Шаг 2.\n[SWITCH_TOPIC: 103]",
        "Шаг 3.\n[SWITCH_TOPIC: 104]",
        "Шаг 4.\n[SWITCH_TOPIC: 105]",
        "Финал маршрута MAX в теме 105!",
    )
    max_calls = await max_send_text(max_raw_uid, "Запусти маршрут в MAX")
    assert len(llm.requests) == 6
    for req, marker in zip(llm.requests, expected_markers):
        assert marker in _system_prompt_of(req)
    max_texts = _max_visible_texts(max_calls)
    assert any("Финал маршрута MAX в теме 105!" in t for t in max_texts)
    assert not any("SWITCH_TOPIC" in t for t in max_texts)
    assert not any("SWITCH_TOPIC" in str(b) for b in _max_buttons(max_calls))
    async with sessions() as session:
        assert (await session.get(User, max_db_uid)).current_topic_id == 105

    # MAX: Topic 105 -> [SWITCH_TOPIC: MAIN] -> Main resume kickoff -> next user message in Main
    llm.requests.clear()
    llm.queue(
        "Возвращаю в общий диалог MAX.\n[SWITCH_TOPIC: MAIN]",
        "Рад видеть снова в основном диалоге MAX!",
    )
    max_return_calls = await max_send_text(max_raw_uid, "Завершить тему")
    assert "STAGE_5_PROMPT_MARKER" in _system_prompt_of(llm.requests[0])
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[1])
    assert any("Мы вернулись в основной диалог" in t for t in _max_visible_texts(max_return_calls))
    assert any("Рад видеть снова в основном диалоге MAX!" in t for t in _max_visible_texts(max_return_calls))
    async with sessions() as session:
        assert (await session.get(User, max_db_uid)).current_topic_id is None


@pytest.mark.asyncio
async def test_voice_direct_prompt_and_gates_never_bypassed_on_switch(runtime_env, monkeypatch):
    """Proves `process_user_prompt` (voice/direct turn) executes `SWITCH_TOPIC` and
    mandatory profile/disclaimer/subscription gates are NEVER bypassed on auto-switch.
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    dp: Dispatcher = runtime_env["dp"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    tg_click = runtime_env["tg_click"]

    uid = 7025
    async with sessions() as session:
        # Disclaimer initially hidden so voice turn in Main starts; inside LLM callback we enable
        # disclaimer before [SWITCH_TOPIC: 31] executes, proving fresh gate verification right before topic entry!
        disc = await session.get(Content, "disclaimer")
        disc.is_visible = False
        sub_cfg = await session.get(SubscriptionConfig, 1)
        sub_cfg.subscriptions_enabled = True
        session.add_all([
            SubscriptionPlan(id=1, name="Базовый", duration_value=30, duration_unit="days", price=990.0, is_active=True),
            User(
                id=uid,
                first_name="Голос",
                name="Голос",
                gender="female",
                accepted_disclaimer=False,
            ),
            UserSubscription(
                user_id=uid,
                plan_id=1,
                start_date=datetime.utcnow() - timedelta(days=1),
                end_date=datetime.utcnow() + timedelta(days=10),
                auto_renewal=False,
            ),
            Topic(
                id=31,
                name="Голосовая тема",
                system_prompt="VOICE_TOPIC_31_PROMPT_MARKER",
                start_message="Приветствие голосовой темы 31",
                is_active=True,
                auto_start_dialogue=True,
            ),
        ])
        await session.commit()

    tg_session.file_contents["voice_1"] = b"OggS\x00\x02fake_ogg_bytes"
    monkeypatch.setattr(handlers, "transcribe_voice_message", AsyncMock(return_value="Хочу в голосовую тему"))
    monkeypatch.setattr(ai_integration, "transcribe_voice_message", AsyncMock(return_value="Хочу в голосовую тему"))

    async def _enable_disclaimer_before_switch(_body):
        async with sessions() as s:
            d = await s.get(Content, "disclaimer")
            d.is_visible = True
            u_row = await s.get(User, uid)
            u_row.accepted_disclaimer = False
            await s.commit()
        return "Перевожу по голосовому запросу.\n[SWITCH_TOPIC: 31]"

    # Voice message calls process_user_prompt -> AI emits [SWITCH_TOPIC: 31] -> Topic 31 has auto_start=True,
    # BUT disclaimer is now visible and user.accepted_disclaimer is False, so disclaimer gate MUST block auto_start!
    llm.requests.clear()
    llm.queue(_enable_disclaimer_before_switch)
    voice_msg = Message(
        message_id=3100,
        date=datetime.now(timezone.utc),
        chat=Chat(id=uid, type=ChatType.PRIVATE),
        from_user=TgUser(id=uid, is_bot=False, first_name="Голос"),
        voice=Voice(file_id="voice_1", file_unique_id="vu_1", duration=4),
    ).as_(bot)
    before = len(tg_session.calls)
    await dp.feed_update(bot, Update(update_id=3101, message=voice_msg))
    await _drain_all_telegram_tasks()
    calls_voice = tg_session.calls[before:]

    # Exactly 1 LLM call ran (auto-start did NOT bypass disclaimer!)
    assert len(llm.requests) == 1
    texts_voice = _tg_visible_texts(calls_voice)
    assert any("Приветствие голосовой темы 31" in t for t in texts_voice)
    assert any("Текст дисклеймера" in t for t in texts_voice)
    disc_msg = next(
        m for m in reversed(calls_voice)
        if isinstance(m, SendMessage) and "Текст дисклеймера" in (m.text or "")
    )
    disc_rendered = Message(
        message_id=3102,
        date=datetime.now(timezone.utc),
        chat=Chat(id=uid, type=ChatType.PRIVATE),
        text=disc_msg.text,
        reply_markup=disc_msg.reply_markup,
    ).as_(bot)

    # Now accept disclaimer -> Topic 31 auto-start kickoff runs with VOICE_TOPIC_31_PROMPT_MARKER!
    llm.queue("Автостарт темы 31 после принятия дисклеймера!")
    calls_after_disc = await tg_click(uid, disc_rendered, "disclaimer_accepted", first_name="Голос")
    assert len(llm.requests) == 2
    assert "VOICE_TOPIC_31_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
    assert any("Автостарт темы 31 после принятия дисклеймера!" in t for t in _tg_visible_texts(calls_after_disc))


# ==============================================================================
# 3. NEGATIVE, BOUNDARY, CYCLES, ABA CONCURRENCY & CRASH/RECOVERY PROOFS
# ==============================================================================

@pytest.mark.asyncio
async def test_negative_targets_permissions_user_input_and_conflicting_directives(runtime_env):
    """Proves non-existent, deleted, inactive, admin-only (for non-admin), already-current,
    user-typed `[SWITCH_TOPIC: ...]`, and conflicting directives (`START_TEST`, `GEN_IMG`,
    navigation buttons) never cause unauthorized or partial topic transitions.
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    tg_send_text = runtime_env["tg_send_text"]

    uid = 7040
    async with sessions() as session:
        session.add_all([
            User(id=uid, first_name="Regular", name="Regular", gender="male", is_admin=False, accepted_disclaimer=True),
            Topic(id=41, name="Активная тема", system_prompt="PROMPT_41", is_active=True, admin_only=False),
            Topic(id=42, name="Отключённая тема", system_prompt="PROMPT_42", is_active=False, admin_only=False),
            Topic(id=43, name="Секретная админ-тема", system_prompt="PROMPT_43", is_active=True, admin_only=True),
            Topic(id=44, name="Удаляемая тема", system_prompt="PROMPT_44", is_active=True, admin_only=False),
            DBTestConfig(id=1, is_enabled=True),
            DBTestQuestion(id=1, text="Вопрос 1?", category="cat", sort_order=1),
        ])
        await session.commit()
        await delete_topic_with_dependencies(session, 44)
        await session.commit()

    # 1. User types [SWITCH_TOPIC: 41] directly in their own message -> must NOT switch!
    llm.queue("Я вижу ваш текст, остаёмся в основном диалоге.")
    await tg_send_text(uid, "[SWITCH_TOPIC: 41]")
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id is None

    # 2. Non-existent ID (9999), deleted topic (44), disabled topic (42), admin_only topic (43), MAIN when already MAIN
    for bad_directive in (
        "[SWITCH_TOPIC: 9999]",
        "[SWITCH_TOPIC: 44]",
        "[SWITCH_TOPIC: 42]",
        "[SWITCH_TOPIC: 43]",
        "[SWITCH_TOPIC: MAIN]",
    ):
        llm.queue(f"Попытка перехода.\n{bad_directive}")
        calls = await tg_send_text(uid, "Проверка недоступной цели")
        texts = _tg_visible_texts(calls)
        assert not any("SWITCH_TOPIC" in t for t in texts)
        async with sessions() as session:
            u = await session.get(User, uid)
            assert u.current_topic_id is None, f"User state mutated on {bad_directive}"
            nav_events = (
                await session.execute(
                    select(DBMessage).where(DBMessage.user_id == uid, DBMessage.role == SYSTEM_EVENT_ROLE)
                )
            ).scalars().all()
            assert nav_events == [], f"Unexpected system_event created on {bad_directive}"

    # 3. Valid switch to Topic 41, then repeat [SWITCH_TOPIC: 41] when ALREADY in Topic 41 -> strict no-op!
    llm.queue("Переходим в 41.\n[SWITCH_TOPIC: 41]")
    await tg_send_text(uid, "Переключи в 41")
    async with sessions() as session:
        u_before = await session.get(User, uid)
        assert u_before.current_topic_id == 41
        d_before = u_before.current_dialogue_id
        events_before = (
            await session.execute(
                select(DBMessage.id).where(DBMessage.user_id == uid, DBMessage.role == SYSTEM_EVENT_ROLE)
            )
        ).scalars().all()

    llm.queue("Мы уже в теме 41.\n[SWITCH_TOPIC: 41]")
    calls_repeat = await tg_send_text(uid, "Повтор в ту же тему")
    assert not any("Вы уже находитесь" in t for t in _tg_visible_texts(calls_repeat))
    async with sessions() as session:
        u_after = await session.get(User, uid)
        assert u_after.current_topic_id == 41
        assert u_after.current_dialogue_id == d_before
        events_after = (
            await session.execute(
                select(DBMessage.id).where(DBMessage.user_id == uid, DBMessage.role == SYSTEM_EVENT_ROLE)
            )
        ).scalars().all()
        assert events_after == events_before  # Zero duplicate system events!

    # 4. Conflict: [START_TEST] + [SWITCH_TOPIC: MAIN] -> neither test nor switch runs!
    llm.queue("Конфликт теста и перехода.\n[START_TEST]\n[SWITCH_TOPIC: MAIN]")
    calls_conflict_test = await tg_send_text(uid, "Конфликт 1")
    assert any("Конфликт теста и перехода." in t for t in _tg_visible_texts(calls_conflict_test))
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 41
        assert await session.get(DBTestSession, uid) is None

    # 5. Conflict: GEN_IMG + [SWITCH_TOPIC: MAIN] -> neither image generation nor switch runs!
    llm.queue("Конфликт картинки и перехода.\nGEN_IMG: [a calm lake]\n[SWITCH_TOPIC: MAIN]")
    calls_conflict_img = await tg_send_text(uid, "Конфликт 2")
    assert any("Конфликт картинки и перехода." in t for t in _tg_visible_texts(calls_conflict_img))
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 41

    # 6. Conflict: explicit navigation button + [SWITCH_TOPIC: MAIN] -> auto-switch suppressed, button kept
    llm.queue("Выберите вручную:\n[В основной](btn:svc:topic:main)\n[SWITCH_TOPIC: MAIN]")
    calls_conflict_btn = await tg_send_text(uid, "Конфликт 3")
    assert any((b.callback_data or "").startswith("ai_btn:svc:topic:main") for b in _tg_buttons(calls_conflict_btn))
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 41


@pytest.mark.asyncio
async def test_cycle_detection_including_through_main_and_resource_budget(runtime_env):
    """Refinement 2 proof:
    1) Direct cycle A <-> B terminates immediately when B emits `[SWITCH_TOPIC: A]`.
    2) Cycle through MAIN (`Topic A -> MAIN -> Topic A` in one autonomous chain) terminates at MAIN,
       AND a subsequent real user message starts a fresh chain allowing `MAIN -> Topic A` again!
    3) Runaway acyclic waterfall (> MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS) stops at centralized budget.
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    tg_send_text = runtime_env["tg_send_text"]

    uid = 7050
    async with sessions() as session:
        session.add(User(id=uid, first_name="CycleUser", name="CycleUser", gender="male", accepted_disclaimer=True))
        for tid in range(201, 216):
            session.add(
                Topic(
                    id=tid,
                    name=f"Узел {tid}",
                    system_prompt=f"NODE_{tid}_PROMPT",
                    is_active=True,
                    auto_start_dialogue=True,
                )
            )
        await session.commit()

    # 1. Direct cycle: Main -> 201 -> 202 -> 201 (suppressed immediately on back-edge to 201!)
    llm.requests.clear()
    llm.queue(
        "[SWITCH_TOPIC: 201]",
        "В 201, перехожу в 202.\n[SWITCH_TOPIC: 202]",
        "В 202, пытаюсь зациклиться обратно в 201.\n[SWITCH_TOPIC: 201]",
    )
    await tg_send_text(uid, "Проверка цикла A-B-A")
    assert len(llm.requests) == 3
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 202

    # 2. Cycle through MAIN: user is in 202 -> AI returns [SWITCH_TOPIC: MAIN] -> Main resume kickoff
    # attempts to bounce back [SWITCH_TOPIC: 202] -> BLOCKED as cycle!
    llm.requests.clear()
    llm.queue(
        "Выходим в основной.\n[SWITCH_TOPIC: MAIN]",
        "Диспетчер пытается вернуть обратно в 202 без сообщения пользователя!\n[SWITCH_TOPIC: 202]",
    )
    await tg_send_text(uid, "Хочу выйти из темы 202")
    assert len(llm.requests) == 2
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id is None  # Stays in MAIN, bounce blocked!

    # Now a REAL user message arrives in MAIN -> fresh chain starts -> [SWITCH_TOPIC: 202] IS allowed!
    llm.requests.clear()
    llm.queue(
        "По новому запросу пользователя переходим в 202.\n[SWITCH_TOPIC: 202]",
        "Снова в 202 по явному сообщению пользователя!",
    )
    await tg_send_text(uid, "Теперь я сам прошу вернуться в 202")
    assert len(llm.requests) == 2
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 202

    # 3. Runaway acyclic waterfall: 202 -> 203 -> 204 -> ... -> 215 stops cleanly at MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS (10)
    llm.requests.clear()
    waterfall_responses = [f"[SWITCH_TOPIC: {target}]" for target in range(203, 203 + MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS + 1)]
    llm.queue(*waterfall_responses)
    await tg_send_text(uid, "Запусти длинный водопад")
    # 1 user turn + MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS autonomous kickoffs = 11 LLM calls total; 11th switch suppressed!
    assert len(llm.requests) == MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS + 1
    assert len(llm.responses) == 0
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 202 + MAX_AUTONOMOUS_TOPIC_SWITCH_HOPS


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_mode", [MEMORY_MODE_GLOBAL, MEMORY_MODE_TOPIC])
async def test_aba_concurrency_invalidation_telegram_and_max(runtime_env, memory_mode):
    """Refinement 1 & 6 proof (ABA problem in `global` and `topic` memory modes on BOTH Telegram and MAX):
    1) AI request starts in Topic A (held in-flight via asyncio.Event).
    2) User manually switches Topic A -> Topic B, and then Topic B -> Topic A
       (restoring identical `(current_dialogue_id, current_topic_id)`!).
    3) Stale in-flight AI response arrives with `"Старый ответ\n[SWITCH_TOPIC: 303]"`.
    4) Prove stale response is DROPPED: user stays in Topic A (NOT switched to 303),
       stale text is NOT delivered and NOT saved to history!
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    dp: Dispatcher = runtime_env["dp"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]

    uid = 7060 if memory_mode == MEMORY_MODE_GLOBAL else 7061
    max_raw = 8060 if memory_mode == MEMORY_MODE_GLOBAL else 8061
    max_uid = MAX_ID_OFFSET + max_raw

    async with sessions() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.memory_mode = memory_mode
        for tid in (301, 302, 303):
            if await session.get(Topic, tid) is None:
                session.add(
                    Topic(
                        id=tid,
                        name=f"ABA Topic {tid}",
                        system_prompt=f"ABA_PROMPT_{tid}",
                        is_active=True,
                        auto_start_dialogue=False,
                    )
                )
        session.add_all([
            User(id=uid, first_name="ABA_TG", name="ABA_TG", gender="male", accepted_disclaimer=True),
            User(id=max_uid, first_name="ABA_MAX", name="ABA_MAX", gender="male", accepted_disclaimer=True),
        ])
        await session.commit()

    # Enter Topic 301 canonically first so UserTopicState(301) is established
    sw_init = await handlers._perform_telegram_topic_switch(uid, 301)
    await handlers._complete_telegram_topic_entry(uid, uid, sw_init, bot, dp.fsm.get_context(bot, uid, uid))
    await _drain_all_telegram_tasks()

    async with sessions() as session:
        u0 = await session.get(User, uid)
        orig_d_id = u0.current_dialogue_id
        assert u0.current_topic_id == 301

    in_flight_started = asyncio.Event()
    release_stale_llm = asyncio.Event()

    async def _slow_aba_response(_body):
        in_flight_started.set()
        await release_stale_llm.wait()
        return "УСТАРЕВШИЙ ОТВЕТ ИЗ ПРОШЛОЙ ЭПОХИ\n[SWITCH_TOPIC: 303]"

    llm.queue(_slow_aba_response)

    # Launch AI turn in Topic 301
    msg_in = Message(
        message_id=6100,
        date=datetime.now(timezone.utc),
        chat=Chat(id=uid, type=ChatType.PRIVATE),
        from_user=TgUser(id=uid, is_bot=False, first_name="ABA_TG"),
        text="Долгий запрос в теме 301",
    ).as_(bot)
    await dp.feed_update(bot, Update(update_id=6101, message=msg_in))
    await asyncio.wait_for(in_flight_started.wait(), timeout=3.0)

    # Concurrent user message while busy -> gets AI_BUSY_MESSAGE without deadlock
    msg_busy = Message(
        message_id=6102,
        date=datetime.now(timezone.utc),
        chat=Chat(id=uid, type=ChatType.PRIVATE),
        from_user=TgUser(id=uid, is_bot=False, first_name="ABA_TG"),
        text="Параллельное сообщение",
    ).as_(bot)
    before_busy = len(tg_session.calls)
    await dp.feed_update(bot, Update(update_id=6103, message=msg_busy))
    assert any(AI_BUSY_MESSAGE[:25] in t for t in _tg_visible_texts(tg_session.calls[before_busy:]))

    # Manual ABA navigation while LLM is still in flight: 301 -> 302 -> 301!
    sw_b = await handlers._perform_telegram_topic_switch(uid, 302)
    assert sw_b.status == "switched"
    sw_a_again = await handlers._perform_telegram_topic_switch(uid, 301)
    assert sw_a_again.status == "switched"

    async with sessions() as session:
        u_mid = await session.get(User, uid)
        # Verify ABA precondition: (current_dialogue_id, current_topic_id) COINCIDES with turn start!
        assert u_mid.current_topic_id == 301
        assert u_mid.current_dialogue_id == orig_d_id

    # Now release the stale LLM response containing [SWITCH_TOPIC: 303]
    before_release = len(tg_session.calls)
    release_stale_llm.set()
    await _drain_all_telegram_tasks()
    await handlers._message_cleanup_tracker.wait_all()
    post_release_texts = _tg_visible_texts(tg_session.calls[before_release:])

    assert not any("УСТАРЕВШИЙ ОТВЕТ" in t for t in post_release_texts)
    async with sessions() as session:
        u_final = await session.get(User, uid)
        assert u_final.current_topic_id == 301, "ABA bug: stale response switched user to Topic 303!"
        stale_msgs = (
            await session.execute(
                select(DBMessage).where(DBMessage.user_id == uid, DBMessage.content.like("%УСТАРЕВШИЙ%"))
            )
        ).scalars().all()
        assert stale_msgs == []

    # Prove exact same ABA protection on MAX (`_execute_ai_dialogue_turn`)
    max_client: MaxApiClient = runtime_env["max_client"]
    max_captured: list[dict[str, Any]] = runtime_env["max_captured"]
    await max_topics.select_topic(max_client, max_raw, max_uid, 301)
    async with sessions() as session:
        mu0 = await session.get(User, max_uid)
        max_orig_d = mu0.current_dialogue_id
        assert mu0.current_topic_id == 301

    max_started = asyncio.Event()
    max_release = asyncio.Event()

    async def _slow_max_aba(_body):
        max_started.set()
        await max_release.wait()
        return "УСТАРЕВШИЙ MAX ОТВЕТ\n[SWITCH_TOPIC: 303]"

    llm.queue(_slow_max_aba)
    max_turn_task = asyncio.create_task(max_common.run_ai_dialogue(max_client, max_raw, max_uid, "Запрос MAX в 301"))
    await asyncio.wait_for(max_started.wait(), timeout=3.0)

    # ABA switch in MAX: 301 -> 302 -> 301
    await max_topics.select_topic(max_client, max_raw, max_uid, 302)
    # select_topic back to 301 triggers resume kickoff in topic/global mode, so queue its response
    llm.queue("Приветствие при возврате MAX в 301.")
    await max_topics.select_topic(max_client, max_raw, max_uid, 301)
    async with sessions() as session:
        mu_mid = await session.get(User, max_uid)
        assert mu_mid.current_topic_id == 301
        assert mu_mid.current_dialogue_id == max_orig_d

    before_max_rel = len(max_captured)
    max_release.set()
    await max_turn_task
    await max_common._message_cleanup_tracker.wait_all()
    assert not any("УСТАРЕВШИЙ MAX ОТВЕТ" in t for t in _max_visible_texts(max_captured[before_max_rel:]))
    async with sessions() as session:
        assert (await session.get(User, max_uid)).current_topic_id == 301


@pytest.mark.asyncio
async def test_delivery_failure_atomicity_restart_recovery_and_certificate_idempotency(runtime_env, monkeypatch):
    """Refinement 3 proof:
    1) Telegram/MAX transport failure while delivering visible response aborts BEFORE atomic
       `(history + topic_switch)` commit — user stays in source topic, thinking message cleaned up.
    2) Simulated DB commit failure rolls back BOTH assistant message and topic switch atomically.
    3) Duplicate MAX webhook `update_id` redelivery is deduplicated and never double-switches.
    4) Durable `CertificateIssuanceReceipt` recovery executing a continuation with `[SWITCH_TOPIC: MAIN]`
       finalizes the receipt first, switches once, and subsequent recovery sweeps perform 0 work.
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    tg_send_text = runtime_env["tg_send_text"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    bot: Bot = runtime_env["bot"]
    max_send_text = runtime_env["max_send_text"]
    max_fail_next_matching: list[str] = runtime_env["max_fail_next_matching"]

    uid = 7070
    max_raw = 8070
    max_uid = MAX_ID_OFFSET + max_raw
    async with sessions() as session:
        session.add_all([
            User(id=uid, first_name="RelTG", name="RelTG", gender="male", accepted_disclaimer=True),
            User(id=max_uid, first_name="RelMAX", name="RelMAX", gender="male", accepted_disclaimer=True),
            Topic(id=71, name="Надёжная тема 71", system_prompt="REL_71_PROMPT", is_active=True, auto_start_dialogue=False),
        ])
        await session.commit()

    # 1a. Telegram delivery failure during visible transition text -> no topic switch committed!
    tg_session.fail_next_send_matching = "Сбойная доставка"
    llm.queue("Сбойная доставка перед переходом.\n[SWITCH_TOPIC: 71]")
    await tg_send_text(uid, "Проверка сбоя доставки TG")
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id is None

    # 1b. MAX delivery failure during visible transition text -> no topic switch committed!
    max_fail_next_matching.append("Сбойная MAX доставка")
    llm.queue("Сбойная MAX доставка.\n[SWITCH_TOPIC: 71]")
    await max_send_text(max_raw, "Проверка сбоя доставки MAX")
    async with sessions() as session:
        assert (await session.get(User, max_uid)).current_topic_id is None

    # 2. Duplicate MAX update_id redelivery -> executes once, duplicate ignored!
    llm.requests.clear()
    llm.queue("Еднократный переход.\n[SWITCH_TOPIC: 71]")
    await max_send_text(max_raw, "Переведи в 71", update_id_override="dup-upd-71")
    await max_send_text(max_raw, "Переведи в 71", update_id_override="dup-upd-71")
    assert len(llm.requests) == 1
    async with sessions() as session:
        assert (await session.get(User, max_uid)).current_topic_id == 71

    # 3. Simulated process restart right after atomic `(history + topic_switch)` commit:
    # User in TG switches to 71, runtime memory cleared (simulating restart), next message uses REL_71_PROMPT!
    llm.queue("Успешный переход в 71.\n[SWITCH_TOPIC: 71]")
    await tg_send_text(uid, "Перейди в 71")
    _reset_global_runtime_state()  # Simulate process restart wiping all in-memory locks/queues
    llm.requests.clear()
    llm.queue("Ответ уже после рестарта в теме 71.")
    await tg_send_text(uid, "Сообщение после рестарта")
    assert "REL_71_PROMPT" in _system_prompt_of(llm.requests[-1])

    # 4. Certificate continuation recovery idempotency with [SWITCH_TOPIC: MAIN]
    png_bytes = source_png()
    tpl_cfg = bind_source(png_bytes)
    async with sessions() as session:
        col = MediaCollection(id=77, name="Certs")
        media = MediaLibrary(
            id=770,
            file_id="tg_cert_file_id",
            file_name="cert_71.png",
            media_type="photo",
            source_platform="telegram",
            source_image_bytes=png_bytes,
            render_template_enabled=True,
            render_template_config=tpl_cfg,
        )
        session.add_all([col, media])
        await session.flush()
        await session.execute(media_collection_items.insert().values(collection_id=77, media_id=770))
        await session.execute(topic_collection_association.insert().values(topic_id=71, collection_id=77))
        u_tg = await session.get(User, uid)
        receipt = CertificateIssuanceReceipt(
            user_id=uid,
            topic_id=71,
            dialogue_id=u_tg.current_dialogue_id,
            issuance_key="cert-recovery-key-1",
            status=cfs.STATUS_CERT_SENT,
            chat_id=uid,
            certificate_message_id="555",
            event_status=cfs.EVENT_PENDING,
            continuation_status=cfs.CONT_PENDING,
            issued_snapshot_json=json.dumps({
                "template_name": "cert_71.png",
                "values": {"recipient": "Иван"},
                "field_labels": {"recipient": "Получатель"},
            }),
        )
        session.add(receipt)
        await session.commit()
        receipt_id = receipt.id

    llm.requests.clear()
    llm.queue(
        "Поздравляем с сертификатом! Возвращаю в основной диалог.\n[SWITCH_TOPIC: MAIN]",
        "С возвращением в основной диалог после сертификата!",
    )
    processed_first = await handlers.process_pending_telegram_certificate_continuations(bot, grace_seconds=0.0)
    await _drain_all_telegram_tasks()
    assert processed_first == 1
    async with sessions() as session:
        rec = await session.get(CertificateIssuanceReceipt, receipt_id)
        assert rec.continuation_status == cfs.CONT_COMPLETED
        assert (await session.get(User, uid)).current_topic_id is None

    # Second recovery pass after completion must do 0 work and 0 LLM calls!
    llm.requests.clear()
    processed_second = await handlers.process_pending_telegram_certificate_continuations(bot, grace_seconds=0.0)
    assert processed_second == 0
    assert llm.requests == []


# ==============================================================================
# 4. ADMIN UI A -> Я -> A JOURNEYS & /start RESET-TO-MAIN PARITY (TG & MAX)
# ==============================================================================

@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_telegram_admin_general_settings_start_reset_and_topic_editor_full_journey(runtime_env):
    """Full A -> Я -> A journey through real Dispatcher & real keyboards:
    1) Admin -> General Settings -> toggle `Возврат в основной диалог по /start` ON -> reopen -> confirm.
    2) User in Topic 119 runs plain `/start`:
       - exits Topic 119 to main dialogue WITHOUT triggering any AI call (so Main dispatcher does not bounce back!),
       - preserves history per memory mode,
       - repeated `/start` in main is idempotent (no dialogue increment even in `reset` mode!),
       - next user message uses Main system prompt!
    3) Deep links (`/start topic_119`, `/start sub`, `/start ref`, `/start ref_<id>`, `/start test`,
       `/start <event_code>`, `/start about_me`) and deferred `/start` after profile onboarding keep full priority!
    4) Toggle OFF via real Admin button -> `/start` preserves active topic!
    5) Paginated Topic Editor displays actual `ID темы: 119`, `[SWITCH_TOPIC: 119]`, `[SWITCH_TOPIC: MAIN]`,
       and admin copies/saves that exact directive into main prompt and executes a working transition!
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    tg_send_text = runtime_env["tg_send_text"]
    tg_click = runtime_env["tg_click"]
    bot: Bot = runtime_env["bot"]

    admin_id = 9100
    client_id = 7100
    async with sessions() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.memory_mode = MEMORY_MODE_RESET
        session.add_all([
            User(id=admin_id, first_name="Admin", name="Admin", is_admin=True, accepted_disclaimer=True),
            User(id=client_id, first_name="Клиент", name="Клиент", gender="female", accepted_disclaimer=True),
            DBTestConfig(id=1, is_enabled=True),
            DBTestQuestion(id=10, text="Тестовый вопрос?", category="base", sort_order=1),
            EventScenario(
                id=5,
                code="webinar_q4",
                event_type="webinar",
                title="Вебинар",
                starts_at=datetime.utcnow() + timedelta(days=2),
                duration_minutes=60,
                link="https://example.test/live",
                is_active=True,
            ),
        ])
        total_needed = handlers.PAGE_SIZE + 3  # guarantees 2 pages (Topic 119 on page 2)
        start_tid = 120 - total_needed
        for idx in range(total_needed):
            tid = start_tid + idx
            session.add(
                Topic(
                    id=tid,
                    name=f"Тема {tid}",
                    sort_order=idx,
                    system_prompt=f"TOPIC_{tid}_SYSTEM_PROMPT_MARKER",
                    start_message=f"Приветствие темы {tid}",
                    is_active=True,
                    show_in_list=True,
                )
            )
        await session.commit()

    # --- Part A: Admin -> General Settings -> Toggle ON -> Back -> Reopen -> Confirm ---
    admin_calls = await tg_send_text(admin_id, "/admin", is_admin=True, first_name="Admin")
    panel_msg = next(c for c in reversed(admin_calls) if isinstance(c, SendMessage) and c.reply_markup)
    anchor = Message(
        message_id=panel_msg.message_id if hasattr(panel_msg, "message_id") else 501,
        date=datetime.now(timezone.utc),
        chat=Chat(id=admin_id, type=ChatType.PRIVATE),
        text=panel_msg.text,
        reply_markup=panel_msg.reply_markup,
    ).as_(bot)

    gen_calls = await tg_click(admin_id, anchor, "admin_general_settings", first_name="Admin")
    gen_screen = next(c for c in reversed(gen_calls) if isinstance(c, (EditMessageText, SendMessage)))
    assert "Возврат в основной диалог по /start: <b>ВЫКЛ</b>" in (gen_screen.text or "")
    toggle_btn = next(
        b for b in _tg_buttons([gen_screen])
        if b.callback_data == "admin_general_toggle_reset_topic_on_start"
    )
    assert toggle_btn.text == "Возврат в основной диалог по /start: ❌ ВЫКЛ"

    # Click real toggle button -> becomes ВКЛ
    toggled_calls = await tg_click(admin_id, anchor, toggle_btn.callback_data, first_name="Admin")
    toggled_screen = next(c for c in reversed(toggled_calls) if isinstance(c, (EditMessageText, SendMessage)))
    assert "Возврат в основной диалог по /start: <b>ВКЛ</b>" in (toggled_screen.text or "")
    assert any(
        b.callback_data == "admin_general_toggle_reset_topic_on_start"
        and b.text == "Возврат в основной диалог по /start: ✅ ВКЛ"
        for b in _tg_buttons([toggled_screen])
    )

    # Back to admin panel -> reopen General Settings -> confirm saved value
    back_btn = next(b for b in _tg_buttons([toggled_screen]) if b.callback_data == "admin_panel")
    back_calls = await tg_click(admin_id, anchor, back_btn.callback_data, first_name="Admin")
    assert any("Добро пожаловать в админ-панель" in (c.text or "") for c in back_calls if isinstance(c, EditMessageText))

    reopen_calls = await tg_click(admin_id, anchor, "admin_general_settings", first_name="Admin")
    reopen_screen = next(c for c in reversed(reopen_calls) if isinstance(c, EditMessageText))
    assert "Возврат в основной диалог по /start: <b>ВКЛ</b>" in (reopen_screen.text or "")

    # --- Part B: Topic Editor paginated A -> Я -> A journey for Topic 119 ---
    await tg_click(admin_id, anchor, "admin_panel", first_name="Admin")
    topics_p0_calls = await tg_click(admin_id, anchor, "admin_topics_page_0", first_name="Admin")
    p0_screen = next(c for c in reversed(topics_p0_calls) if isinstance(c, EditMessageText))
    next_page_btn = next(b for b in _tg_buttons([p0_screen]) if b.callback_data == "admin_topics_page_1")
    topics_p1_calls = await tg_click(admin_id, anchor, next_page_btn.callback_data, first_name="Admin")
    p1_screen = next(c for c in reversed(topics_p1_calls) if isinstance(c, EditMessageText))
    assert "Стр. 2/2" in (p1_screen.text or "")

    t119_btn = next(b for b in _tg_buttons([p1_screen]) if "Тема 119" in b.text)
    editor_calls = await tg_click(admin_id, anchor, t119_btn.callback_data, first_name="Admin")
    editor_screen = next(c for c in reversed(editor_calls) if isinstance(c, EditMessageText))
    editor_text = editor_screen.text or ""
    assert "<b>ID темы:</b> <code>119</code>" in editor_text
    assert "<b>Автоматический переход:</b>\n<code>[SWITCH_TOPIC: 119]</code>" in editor_text
    assert "<code>[SWITCH_TOPIC: MAIN]</code>" in editor_text

    # Open Topic 119 system prompt screen -> verify hints -> return to Topic 119 -> return to page 1 list -> admin panel
    prompt_btn = next(b for b in _tg_buttons([editor_screen]) if "Системный промпт" in b.text)
    prompt_calls = await tg_click(admin_id, anchor, prompt_btn.callback_data, first_name="Admin")
    prompt_screen = next(c for c in reversed(prompt_calls) if isinstance(c, EditMessageText))
    assert "[SWITCH_TOPIC: 119]" in (prompt_screen.text or "")
    assert "[SWITCH_TOPIC: MAIN]" in (prompt_screen.text or "")

    back_to_topic_btn = next(b for b in _tg_buttons([prompt_screen]) if "Назад" in b.text)
    back_topic_calls = await tg_click(admin_id, anchor, back_to_topic_btn.callback_data, first_name="Admin")
    back_topic_screen = next(c for c in reversed(back_topic_calls) if isinstance(c, EditMessageText))
    assert "<b>ID темы:</b> <code>119</code>" in (back_topic_screen.text or "")

    back_to_list_btn = next(b for b in _tg_buttons([back_topic_screen]) if b.text == "⬅️ К списку тем")
    assert back_to_list_btn.callback_data == "admin_topics_page_1"
    list_return_calls = await tg_click(admin_id, anchor, back_to_list_btn.callback_data, first_name="Admin")
    assert "Стр. 2/2" in (next(c for c in reversed(list_return_calls) if isinstance(c, EditMessageText)).text or "")

    # --- Part C: Real user `/start` behavior when ON vs deep links vs OFF ---
    # 1. `/start topic_119` deep link enters Topic 119 (priority over plain /start!)
    llm.requests.clear()
    start_topic_calls = await tg_send_text(client_id, "/start topic_119")
    assert any("Приветствие темы 119" in t for t in _tg_visible_texts(start_topic_calls))
    async with sessions() as session:
        u = await session.get(User, client_id)
        assert u.current_topic_id == 119
        d_in_topic = u.current_dialogue_id

    # Save a message in Topic 119 to prove `/start` does NOT delete history
    llm.queue("Ответ внутри темы 119.")
    await tg_send_text(client_id, "Вопрос в теме 119")
    assert "TOPIC_119_SYSTEM_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    # 2. Other deep links while inside Topic 119 (`/start about_me`, `/start webinar_q4`, `/start ref`) do NOT reset topic!
    await tg_send_text(client_id, "/start about_me")
    await tg_send_text(client_id, "/start webinar_q4")
    await tg_send_text(client_id, "/start ref")
    async with sessions() as session:
        assert (await session.get(User, client_id)).current_topic_id == 119

    # 3. Plain `/start` with setting ON -> exits Topic 119 to main, shows start screen, triggers ZERO AI calls!
    llm.requests.clear()
    plain_start_calls = await tg_send_text(client_id, "/start")
    assert llm.requests == [], "Plain /start must NOT trigger an unrequested AI call!"
    assert any("Добро пожаловать на стартовый экран!" in t for t in _tg_visible_texts(plain_start_calls))

    async with sessions() as session:
        u_after_start = await session.get(User, client_id)
        assert u_after_start.current_topic_id is None
        d_after_start = u_after_start.current_dialogue_id
        assert d_after_start == d_in_topic + 1  # reset memory mode incremented dialogue_id cleanly
        # History of Topic 119 is NOT deleted!
        old_msgs = (
            await session.execute(
                select(DBMessage).where(DBMessage.user_id == client_id, DBMessage.topic_id == 119)
            )
        ).scalars().all()
        assert len(old_msgs) >= 2
        nav_count_after_first_start = len(
            (
                await session.execute(
                    select(DBMessage.id).where(DBMessage.user_id == client_id, DBMessage.role == SYSTEM_EVENT_ROLE)
                )
            ).scalars().all()
        )

    # 4. Repeated plain `/start` when ALREADY in main dialogue -> strict no-op on dialogue_id & system_events!
    await tg_send_text(client_id, "/start")
    async with sessions() as session:
        u_repeat = await session.get(User, client_id)
        assert u_repeat.current_topic_id is None
        assert u_repeat.current_dialogue_id == d_after_start  # Unchanged even in reset mode!
        nav_count_after_repeat = len(
            (
                await session.execute(
                    select(DBMessage.id).where(DBMessage.user_id == client_id, DBMessage.role == SYSTEM_EVENT_ROLE)
                )
            ).scalars().all()
        )
        assert nav_count_after_repeat == nav_count_after_first_start

    # 5. Next real user message uses Main system prompt, AND using `[SWITCH_TOPIC: 119]` from Topic Editor works!
    llm.queue("Главный промпт снова активен и переводит обратно в 119.\n[SWITCH_TOPIC: 119]")
    await tg_send_text(client_id, "Проверка основного промпта после /start")
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
    async with sessions() as session:
        assert (await session.get(User, client_id)).current_topic_id == 119

    # 6. Deferred `/start` across profile collection when setting is ON
    new_uid = 7105
    async with sessions() as session:
        gcfg = await session.get(BotGeneralConfig, 1)
        gcfg.profile_collect_name = True
        session.add(User(id=new_uid, first_name="New", name=None, current_topic_id=119, accepted_disclaimer=True))
        await session.commit()

    onboarding_calls = await tg_send_text(new_uid, "/start")
    assert any("обращаться" in t for t in _tg_visible_texts(onboarding_calls))
    finish_onb_calls = await tg_send_text(new_uid, "Мария")
    assert any("Добро пожаловать на стартовый экран!" in t for t in _tg_visible_texts(finish_onb_calls))
    async with sessions() as session:
        u_new = await session.get(User, new_uid)
        assert u_new.name == "Мария"
        assert u_new.current_topic_id is None
        gcfg = await session.get(BotGeneralConfig, 1)
        gcfg.profile_collect_name = False
        await session.commit()

    # 7. Toggle setting OFF via real Admin button -> plain `/start` keeps user in Topic 119!
    await tg_click(admin_id, anchor, "admin_general_settings", first_name="Admin")
    off_calls = await tg_click(admin_id, anchor, "admin_general_toggle_reset_topic_on_start", first_name="Admin")
    off_screen = next(c for c in reversed(off_calls) if isinstance(c, EditMessageText))
    assert "Возврат в основной диалог по /start: <b>ВЫКЛ</b>" in (off_screen.text or "")

    await tg_send_text(client_id, "/start")
    async with sessions() as session:
        assert (await session.get(User, client_id)).current_topic_id == 119
    llm.queue("Остаёмся в теме 119 при выключенной настройке.")
    await tg_send_text(client_id, "Проверка после выключения настройки")
    assert "TOPIC_119_SYSTEM_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_max_admin_general_settings_start_reset_and_topic_editor_parity(runtime_env, monkeypatch):
    """Full MAX Admin + `/start` & `bot_started` parity journey."""
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    max_send_text = runtime_env["max_send_text"]
    max_click = runtime_env["max_click"]

    admin_raw = 9200
    user_raw = 8200
    admin_max_uid = MAX_ID_OFFSET + admin_raw
    user_max_uid = MAX_ID_OFFSET + user_raw

    async with sessions() as session:
        session.add_all([
            User(id=admin_max_uid, first_name="MaxAdmin", name="MaxAdmin", is_admin=True, accepted_disclaimer=True),
            User(id=user_max_uid, first_name="MaxClient", name="MaxClient", is_admin=False, accepted_disclaimer=True),
            Topic(id=55, name="MAX Тема 55", system_prompt="MAX_TOPIC_55_PROMPT", is_active=True, show_in_list=True),
        ])
        await session.commit()

    # 1. MAX Admin -> General Settings -> toggle ON -> reopen & verify; check MAX Topic Editor card
    root_calls = await max_send_text(admin_raw, "/admin")
    assert any("админ-панель MAX" in t for t in _max_visible_texts(root_calls))

    gen_calls = await max_click(admin_raw, "admin_general_settings")
    assert any("Возврат в основной диалог по /start: <b>ВЫКЛ</b>" in t for t in _max_visible_texts(gen_calls))
    assert any(b.get("payload") == "admin_general_toggle_reset_topic_on_start" for b in _max_buttons(gen_calls))

    toggled_calls = await max_click(admin_raw, "admin_general_toggle_reset_topic_on_start")
    assert any("Возврат в основной диалог по /start: <b>ВКЛ</b>" in t for t in _max_visible_texts(toggled_calls))

    topic_ed_calls = await max_click(admin_raw, "admin_edit_topic_55")
    ed_texts = "\n".join(_max_visible_texts(topic_ed_calls))
    assert "<b>ID темы:</b> <code>55</code>" in ed_texts
    assert "<code>[SWITCH_TOPIC: 55]</code>" in ed_texts
    assert "<code>[SWITCH_TOPIC: MAIN]</code>" in ed_texts

    topic_pr_calls = await max_click(admin_raw, "admin_topic_prompt_55")
    pr_texts = "\n".join(_max_visible_texts(topic_pr_calls))
    assert "[SWITCH_TOPIC: 55]" in pr_texts
    assert "[SWITCH_TOPIC: MAIN]" in pr_texts

    # 2. MAX user enters Topic 55 via `/start topic_55`, then exits via `bot_started` (no payload) with 0 AI calls
    await max_send_text(user_raw, "/start topic_55")
    async with sessions() as session:
        assert (await session.get(User, user_max_uid)).current_topic_id == 55

    llm.requests.clear()
    started_calls = await max_send_text(user_raw, "", update_type="bot_started")
    assert llm.requests == []
    assert any("Добро пожаловать на стартовый экран!" in t for t in _max_visible_texts(started_calls))
    async with sessions() as session:
        u = await session.get(User, user_max_uid)
        assert u.current_topic_id is None
        d_main = u.current_dialogue_id

    # Repeated `/start` when already in main is idempotent
    await max_send_text(user_raw, "/start")
    async with sessions() as session:
        assert (await session.get(User, user_max_uid)).current_dialogue_id == d_main

    # Next message uses Main system prompt
    llm.queue("Ответ основного промпта MAX.")
    await max_send_text(user_raw, "Привет после /start")
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])


@pytest.mark.asyncio
async def test_photo_vision_isolated_operations_multibot_and_language_picker_start(runtime_env, monkeypatch):
    """Covers:
    1) Photo/Vision `SWITCH_TOPIC` execution in Telegram (`handle_photo_message`) and MAX (`run_ai_dialogue_with_image`),
       plus conflict rejection when Vision output mixes `GEN_IMG` + `[SWITCH_TOPIC: ...]`.
    2) Isolated AI operations (`followups.process_due_followups`, test interpretation) NEVER switch `user.current_topic_id`
       and NEVER leak `[SWITCH_TOPIC: ...]` to visible output.
    3) Deferred `/start` through initial Telegram language picker (`language_selection_enabled=True`)
       honors `reset_topic_on_start=True` with 0 AI calls once language is chosen.
    4) Atomic DB rollback when commit fails inside `_commit_telegram_turn_and_prepare_switch`.
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    dp: Dispatcher = runtime_env["dp"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    tg_send_text = runtime_env["tg_send_text"]
    tg_click = runtime_env["tg_click"]
    max_client: MaxApiClient = runtime_env["max_client"]
    max_captured: list[dict[str, Any]] = runtime_env["max_captured"]

    uid = 7300
    max_raw = 8300
    max_uid = MAX_ID_OFFSET + max_raw
    png = source_png()
    tg_session.file_contents["photo_vision_1"] = png
    tg_session.file_contents["photo_vision_2"] = png

    async with sessions() as session:
        session.add_all([
            User(id=uid, first_name="VisTG", name="VisTG", gender="female", accepted_disclaimer=True),
            User(id=max_uid, first_name="VisMAX", name="VisMAX", gender="female", accepted_disclaimer=True),
            Topic(
                id=88,
                name="Арт-терапия",
                system_prompt="ART_TOPIC_88_PROMPT_MARKER",
                start_message="Добро пожаловать в Арт-терапию!",
                is_active=True,
                auto_start_dialogue=False,
            ),
            Topic(
                id=89,
                name="Символдрама",
                system_prompt="SYMBOL_TOPIC_89_PROMPT_MARKER",
                start_message="Добро пожаловать в Символдраму!",
                is_active=True,
                auto_start_dialogue=False,
            ),
            FollowupCampaign(
                id=1,
                name="Пинг",
                is_active=True,
                all_topics=True,
                include_main_dialogue=True,
                quiet_start_minute=0,
                quiet_end_minute=0,
            ),
            FollowupStep(
                id=1,
                campaign_id=1,
                sort_order=1,
                delay_minutes=1,
                message_type="ai",
                ai_instruction="Напиши короткое напоминание",
            ),
        ])
        await session.commit()

    # 1a. Telegram photo vision turn switches Main -> Topic 88
    llm.queue("На рисунке видна тревога, переходим в арт-терапию.\n[SWITCH_TOPIC: 88]")
    photo_msg = Message(
        message_id=7301,
        date=datetime.now(timezone.utc),
        chat=Chat(id=uid, type=ChatType.PRIVATE),
        from_user=TgUser(id=uid, is_bot=False, first_name="VisTG"),
        photo=[PhotoSize(file_id="photo_vision_1", file_unique_id="pvu_1", width=64, height=64, file_size=len(png))],
        caption="Посмотри на мой рисунок",
    ).as_(bot)
    before_p = len(tg_session.calls)
    await dp.feed_update(bot, Update(update_id=7301, message=photo_msg))
    await _drain_all_telegram_tasks()
    await handlers._message_cleanup_tracker.wait_all()
    p_texts = _tg_visible_texts(tg_session.calls[before_p:])
    assert any("На рисунке видна тревога" in t for t in p_texts)
    assert any("Добро пожаловать в Арт-терапию!" in t for t in p_texts)
    assert not any("SWITCH_TOPIC" in t for t in p_texts)
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 88

    # 1b. Telegram photo vision conflict (`GEN_IMG` + `[SWITCH_TOPIC: MAIN]`) -> neither runs!
    llm.queue("Конфликт в фото-ответе.\nGEN_IMG: [tree]\n[SWITCH_TOPIC: MAIN]")
    photo_msg_2 = Message(
        message_id=7302,
        date=datetime.now(timezone.utc),
        chat=Chat(id=uid, type=ChatType.PRIVATE),
        from_user=TgUser(id=uid, is_bot=False, first_name="VisTG"),
        photo=[PhotoSize(file_id="photo_vision_2", file_unique_id="pvu_2", width=64, height=64, file_size=len(png))],
        caption="Ещё фото",
    ).as_(bot)
    await dp.feed_update(bot, Update(update_id=7302, message=photo_msg_2))
    await _drain_all_telegram_tasks()
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 88

    # 1c. MAX vision turn switches Main -> Topic 89
    llm.queue("MAX анализ изображения завершён.\n[SWITCH_TOPIC: 89]")
    before_mp = len(max_captured)
    await max_common.run_ai_dialogue_with_image(
        max_client,
        max_raw,
        max_uid,
        png,
        "Разбери фото в MAX",
    )
    await max_common._message_cleanup_tracker.wait_all()
    mp_texts = _max_visible_texts(max_captured[before_mp:])
    assert any("MAX анализ изображения завершён." in t for t in mp_texts)
    assert any("Добро пожаловать в Символдраму!" in t for t in mp_texts)
    assert not any("SWITCH_TOPIC" in t for t in mp_texts)
    async with sessions() as session:
        assert (await session.get(User, max_uid)).current_topic_id == 89

    # 2. Isolated followup AI generation emitting `[SWITCH_TOPIC: MAIN]` MUST NOT switch user's topic or leak directive!
    async def _fake_isolated_followup(*_a, **_kw):
        return "Напоминаю о себе!\n[SWITCH_TOPIC: MAIN]"

    monkeypatch.setattr(followups, "generate_followup_message", _fake_isolated_followup) if hasattr(followups, "generate_followup_message") else None
    llm.queue("Напоминаю о себе!\n[SWITCH_TOPIC: MAIN]")
    async with sessions() as session:
        u_cur = await session.get(User, uid)
        cur_d = u_cur.current_dialogue_id
    await followups.record_user_activity(
        uid,
        dialogue_id=cur_d,
        topic_id=88,
        activity_at=datetime.utcnow() - timedelta(minutes=10),
    )

    before_fu = len(tg_session.calls)
    await followups.process_due_followups(bot)
    fu_texts = _tg_visible_texts(tg_session.calls[before_fu:])
    assert any("Напоминаю о себе!" in t for t in fu_texts)
    assert not any("SWITCH_TOPIC" in t for t in fu_texts)
    async with sessions() as session:
        assert (await session.get(User, uid)).current_topic_id == 88  # Unchanged by isolated followup!

    # 3. Deferred `/start` via initial language picker when `reset_topic_on_start=True`
    lang_uid = 7310
    async with sessions() as session:
        gcfg = await session.get(BotGeneralConfig, 1)
        gcfg.reset_topic_on_start = True
        gcfg.multilingual_authoring_enabled = True
        gcfg.telegram_language_selection_enabled = True
        gcfg.telegram_enabled_languages = '["ru", "en"]'
        from database import TelegramStartIntent
        session.add_all([
            User(
                id=lang_uid,
                first_name="LangUser",
                name="LangUser",
                gender="male",
                current_topic_id=88,
                telegram_language_code=None,
                accepted_disclaimer=True,
            ),
            TelegramStartIntent(
                user_id=lang_uid,
                new_user_eligible=True,
                status="awaiting_language",
            ),
        ])
        await session.commit()

    llm.requests.clear()
    picker_calls = await tg_send_text(lang_uid, "/start")
    picker_msg = next(c for c in reversed(picker_calls) if isinstance(c, SendMessage) and c.reply_markup)
    ru_btn = next(b for b in _tg_buttons([picker_msg]) if (b.callback_data or "").endswith(":ru") or "ru" in (b.callback_data or ""))
    picker_anchor = Message(
        message_id=picker_msg.message_id if hasattr(picker_msg, "message_id") else 7399,
        date=datetime.now(timezone.utc),
        chat=Chat(id=lang_uid, type=ChatType.PRIVATE),
        text=picker_msg.text,
        reply_markup=picker_msg.reply_markup,
    ).as_(bot)
    after_lang_calls = await tg_click(lang_uid, picker_anchor, ru_btn.callback_data, first_name="LangUser")
    assert llm.requests == []  # Still 0 unrequested AI calls!
    assert any("Добро пожаловать на стартовый экран!" in t for t in _tg_visible_texts(after_lang_calls))
    async with sessions() as session:
        assert (await session.get(User, lang_uid)).current_topic_id is None
        gcfg = await session.get(BotGeneralConfig, 1)
        gcfg.multilingual_authoring_enabled = False
        gcfg.telegram_language_selection_enabled = False
        await session.commit()

    # 4. Atomic DB rollback when SQL commit fails inside `_commit_telegram_turn_and_prepare_switch`
    # AND inside `_drive_telegram_pending_navigation`: NEITHER assistant message NOR partial topic switch may persist!
    from database import PendingTopicNavigation
    from system_events import capture_ai_turn_scope_snapshot
    async with sessions() as session:
        snap = await capture_ai_turn_scope_snapshot(session, user_id=lang_uid)
        msgs_before_fail = len(
            (
                await session.execute(
                    select(DBMessage.id).where(DBMessage.user_id == lang_uid, DBMessage.role == "assistant")
                )
            ).scalars().all()
        )
        navs_before_fail = len(
            (
                await session.execute(
                    select(PendingTopicNavigation.id).where(PendingTopicNavigation.user_id == lang_uid)
                )
            ).scalars().all()
        )

    orig_create_intent = handlers.create_navigation_intent_in_session

    async def _boom_after_intent(*args, **kwargs):
        await orig_create_intent(*args, **kwargs)
        raise RuntimeError("Simulated mid-transaction crash after intent insert")

    monkeypatch.setattr(handlers, "create_navigation_intent_in_session", _boom_after_intent)
    with pytest.raises(RuntimeError, match="Simulated mid-transaction crash"):
        await handlers._commit_telegram_turn_and_prepare_switch(
            user_id=lang_uid,
            turn_snapshot=snap,
            pending_user_message=None,
            assistant_content="Сообщение до сбоя коммита",
            assistant_ai_context="Сообщение до сбоя коммита",
            drawn_cards_info=None,
            directive=TopicSwitchDirective("topic", 88, "[SWITCH_TOPIC: 88]"),
            auto_nav_chain=AutoNavigationChain.from_user_turn(None),
        )
    monkeypatch.setattr(handlers, "create_navigation_intent_in_session", orig_create_intent)

    async with sessions() as session:
        assert (await session.get(User, lang_uid)).current_topic_id is None
        msgs_after_fail = len(
            (
                await session.execute(
                    select(DBMessage.id).where(DBMessage.user_id == lang_uid, DBMessage.role == "assistant")
                )
            ).scalars().all()
        )
        navs_after_fail = len(
            (
                await session.execute(
                    select(PendingTopicNavigation.id).where(PendingTopicNavigation.user_id == lang_uid)
                )
            ).scalars().all()
        )
        assert msgs_after_fail == msgs_before_fail
        assert navs_after_fail == navs_before_fail

    # 5. Distinct bot configuration (Journey 12): custom main prompt + custom topic ID 909 + global memory
    async with sessions() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.system_prompt = "INSTANCE_B_CUSTOM_MAIN_PROMPT"
        cfg.memory_mode = MEMORY_MODE_GLOBAL
        session.add(
            Topic(
                id=909,
                name="Инстанс Б — Тема 909",
                system_prompt="INSTANCE_B_TOPIC_909_PROMPT",
                start_message="Старт 909",
                is_active=True,
            )
        )
        await session.commit()

    llm.requests.clear()
    llm.queue("Переход в кастомном боте Б.\n[SWITCH_TOPIC: 909]", "Ответ темы 909 инстанса Б.")
    await tg_send_text(lang_uid, "Старт в боте Б")
    assert "INSTANCE_B_CUSTOM_MAIN_PROMPT" in _system_prompt_of(llm.requests[-1])
    await tg_send_text(lang_uid, "Продолжаем в 909")
    assert "INSTANCE_B_TOPIC_909_PROMPT" in _system_prompt_of(llm.requests[-1])


# ==============================================================================
# 5. PR #113 FINAL ACCEPTANCE HARDENING TESTS:
#    - Fail-closed ABA protection (0 events vs DB errors, TG & MAX)
#    - 6-point persistent navigation fault-injection & fresh-runtime startup recovery
#    - 3-stage certificate continuation SWITCH_TOPIC crash recovery (TG & MAX)
#    - Deterministic barrier concurrency & stale entry fencing (SQLite + PostgreSQL)
#    - Exhaustive visible-button A -> Я -> A Admin UI journeys (TG & MAX)
# ==============================================================================


class SimulatedProcessCrash(BaseException):
    """Simulates instantaneous worker death (SIGKILL / crash) without triggering runtime except Exception handlers."""


def _boot_fresh_telegram_dispatcher() -> Dispatcher:
    """Create a brand-new Dispatcher with empty MemoryStorage() to simulate a cold process restart."""
    routers = [
        handlers.router,
        automation_admin.router,
        admin_content_authoring.router,
        event_admin_telegram.router,
    ]
    for r in routers:
        r._parent_router = None
    fresh_dp = Dispatcher(storage=MemoryStorage())
    for r in routers:
        fresh_dp.include_router(r)
    return fresh_dp


@pytest.mark.asyncio
async def test_fail_closed_aba_contract_zero_events_errors_epochs_tg_and_max(runtime_env, monkeypatch):
    """Section 1 proof across Telegram & MAX:
    1) Absence of prior system_events returns integer 0 (distinct from error) and allows valid SWITCH_TOPIC.
    2) Snapshot capture DB failure blocks SWITCH_TOPIC fail-closed (no state change, no leaked directive).
    3) Snapshot re-check DB failure blocks SWITCH_TOPIC fail-closed (no state change).
    4) Direct unit invariants: None snapshot -> False, broken mock session -> ScopeVerificationError (never None/True).
    5) Navigation epoch change & ABA (A -> B -> A) in both `topic` and `global` modes, across manual switch & restart.
    """
    import system_events as se
    from database import PendingTopicNavigation

    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    tg_send_text = runtime_env["tg_send_text"]
    max_send_text = runtime_env["max_send_text"]
    bot: Bot = runtime_env["bot"]
    max_client: MaxApiClient = runtime_env["max_client"]

    tg_uid = 9401
    max_raw = 8401
    max_uid = MAX_ID_OFFSET + max_raw

    async with sessions() as session:
        session.add_all([
            User(id=tg_uid, first_name="AbaTG", name="AbaTG", gender="male", accepted_disclaimer=True),
            User(id=max_uid, first_name="AbaMAX", name="AbaMAX", gender="male", accepted_disclaimer=True),
            Topic(id=401, name="Тема 401", system_prompt="PROMPT_401_MARKER", is_active=True, auto_start_dialogue=False),
            Topic(id=402, name="Тема 402", system_prompt="PROMPT_402_MARKER", is_active=True, auto_start_dialogue=False),
        ])
        await session.commit()

    # --- 1. Direct contract invariants: 0 prior system_events vs broken/mocked DB ---
    async with sessions() as session:
        epoch_tg = await se.get_latest_user_system_event_id(session, tg_uid)
        epoch_max = await se.get_latest_user_system_event_id(session, max_uid)
        assert epoch_tg == 0 and isinstance(epoch_tg, int)
        assert epoch_max == 0 and isinstance(epoch_max, int)
        snap0 = await se.capture_ai_turn_scope_snapshot(session, user_id=tg_uid)
        assert snap0 == se.AITurnScopeSnapshot(dialogue_id=1, topic_id=None, last_system_event_id=0)
        assert await se.is_ai_turn_scope_current(session, tg_uid, snap0) is True
        assert await se.is_ai_turn_scope_current(session, tg_uid, None) is False

    with pytest.raises(se.ScopeVerificationError):
        se.AITurnScopeSnapshot(dialogue_id=1, topic_id=None, last_system_event_id=None)  # type: ignore[arg-type]

    broken_session = SimpleNamespace(scalar=AsyncMock(return_value=None), get=AsyncMock(return_value=SimpleNamespace(id=tg_uid, current_dialogue_id=1, current_topic_id=None)))
    with pytest.raises(se.ScopeVerificationError):
        await se.get_latest_user_system_event_id(broken_session, tg_uid)
    assert await se.is_ai_turn_scope_current(broken_session, tg_uid, snap0) is False

    exploding_session = SimpleNamespace(
        scalar=AsyncMock(side_effect=RuntimeError("DB connection lost")),
        get=AsyncMock(return_value=SimpleNamespace(id=tg_uid, current_dialogue_id=1, current_topic_id=None)),
    )
    assert await se.try_capture_ai_turn_scope_snapshot(exploding_session, user_id=tg_uid) is None
    assert await se.is_ai_turn_scope_current(exploding_session, tg_uid, snap0) is False

    # --- 2. Snapshot CAPTURE error blocks SWITCH_TOPIC fail-closed in Telegram & MAX ---
    orig_get_latest = se.get_latest_user_system_event_id

    async def _fail_capture_always(_session, _uid):
        raise se.ScopeVerificationError("Simulated DB failure on snapshot capture")

    monkeypatch.setattr(se, "get_latest_user_system_event_id", _fail_capture_always)
    monkeypatch.setattr(handlers, "get_latest_user_system_event_id", _fail_capture_always)

    llm.queue("Попытка перехода при сбое захвата snapshot TG.\n[SWITCH_TOPIC: 401]")
    tg_cap_err_calls = await tg_send_text(tg_uid, "Проверка сбоя snapshot capture TG")
    assert not any("SWITCH_TOPIC" in t for t in _tg_visible_texts(tg_cap_err_calls))
    assert not any("SWITCH_TOPIC" in (b.text or "") for b in _tg_buttons(tg_cap_err_calls))

    llm.queue("Попытка перехода при сбое захвата snapshot MAX.\n[SWITCH_TOPIC: 401]")
    max_cap_err_calls = await max_send_text(max_raw, "Проверка сбоя snapshot capture MAX")
    assert not any("SWITCH_TOPIC" in t for t in _max_visible_texts(max_cap_err_calls))

    monkeypatch.setattr(se, "get_latest_user_system_event_id", orig_get_latest)
    monkeypatch.setattr(handlers, "get_latest_user_system_event_id", orig_get_latest)

    async with sessions() as session:
        assert (await session.get(User, tg_uid)).current_topic_id is None
        assert (await session.get(User, max_uid)).current_topic_id is None
        nav_rows = (await session.scalars(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id.in_([tg_uid, max_uid])))).all()
        assert nav_rows == []

    # --- 3. Valid switch with 0 prior system_events succeeds in Telegram & MAX ---
    llm.queue("Переход при 0 системных событий TG.\n[SWITCH_TOPIC: 401]")
    await tg_send_text(tg_uid, "Переведи в 401")
    llm.queue("Переход при 0 системных событий MAX.\n[SWITCH_TOPIC: 401]")
    await max_send_text(max_raw, "Переведи в 401")
    async with sessions() as session:
        assert (await session.get(User, tg_uid)).current_topic_id == 401
        assert (await session.get(User, max_uid)).current_topic_id == 401
        assert await se.get_latest_user_system_event_id(session, tg_uid) > 0
        assert await se.get_latest_user_system_event_id(session, max_uid) > 0

    # --- 4. Snapshot RE-CHECK error (capture succeeds, verification raises) blocks SWITCH_TOPIC fail-closed ---
    call_counts: dict[int, int] = {}

    async def _fail_on_recheck(session, uid: int) -> int:
        cnt = call_counts.get(uid, 0) + 1
        call_counts[uid] = cnt
        if cnt == 1:
            return await orig_get_latest(session, uid)
        raise se.ScopeVerificationError("Simulated DB failure on snapshot recheck")

    monkeypatch.setattr(se, "get_latest_user_system_event_id", _fail_on_recheck)
    monkeypatch.setattr(handlers, "get_latest_user_system_event_id", _fail_on_recheck)

    llm.queue("Попытка перехода при сбое повторной проверки TG.\n[SWITCH_TOPIC: 402]")
    await tg_send_text(tg_uid, "Проверка сбоя recheck TG")
    llm.queue("Попытка перехода при сбое повторной проверки MAX.\n[SWITCH_TOPIC: 402]")
    await max_send_text(max_raw, "Проверка сбоя recheck MAX")

    monkeypatch.setattr(se, "get_latest_user_system_event_id", orig_get_latest)
    monkeypatch.setattr(handlers, "get_latest_user_system_event_id", orig_get_latest)

    async with sessions() as session:
        assert (await session.get(User, tg_uid)).current_topic_id == 401
        assert (await session.get(User, max_uid)).current_topic_id == 401

    # --- 5. ABA (401 -> 402 -> 401) in `topic` AND `global` modes + manual switch + restart ---
    for mode in (MEMORY_MODE_TOPIC, MEMORY_MODE_GLOBAL):
        async with sessions() as session:
            cfg = await session.get(AIConfig, 1)
            cfg.memory_mode = mode
            await session.commit()

        # Telegram ABA: capture snapshot in 401, manually switch 401 -> 402 -> 401, simulate restart, try stale commit
        async with sessions() as session:
            tg_snap_before = await se.capture_ai_turn_scope_snapshot(session, user_id=tg_uid)
            max_snap_before = await se.capture_ai_turn_scope_snapshot(session, user_id=max_uid)

        res_402 = await handlers._perform_telegram_topic_switch(tg_uid, 402)
        await handlers._complete_telegram_topic_entry(tg_uid, tg_uid, res_402, bot, None)
        res_401 = await handlers._perform_telegram_topic_switch(tg_uid, 401)
        await handlers._complete_telegram_topic_entry(tg_uid, tg_uid, res_401, bot, None)

        await max_topics.select_topic(max_client, max_raw, max_uid, 402)
        await max_topics.select_topic(max_client, max_raw, max_uid, 401)

        _reset_global_runtime_state()  # simulate restart wiping in-memory state

        # Verify `(dialogue_id, topic_id)` returned to exact original pair in topic/global modes,
        # YET navigation epoch (`last_system_event_id`) advanced and blocks stale SWITCH_TOPIC!
        async with sessions() as session:
            u_tg_now = await session.get(User, tg_uid)
            u_max_now = await session.get(User, max_uid)
            assert (u_tg_now.current_dialogue_id, u_tg_now.current_topic_id) == (
                tg_snap_before.dialogue_id,
                tg_snap_before.topic_id,
            )
            assert (u_max_now.current_dialogue_id, u_max_now.current_topic_id) == (
                max_snap_before.dialogue_id,
                max_snap_before.topic_id,
            )
            assert await se.get_latest_user_system_event_id(session, tg_uid) > tg_snap_before.last_system_event_id
            assert await se.get_latest_user_system_event_id(session, max_uid) > max_snap_before.last_system_event_id

        tg_stale = await handlers._commit_telegram_turn_and_prepare_switch(
            user_id=tg_uid,
            turn_snapshot=tg_snap_before,
            pending_user_message=None,
            assistant_content="Устаревший ответ после ABA",
            assistant_ai_context="Устаревший ответ после ABA",
            drawn_cards_info=None,
            directive=TopicSwitchDirective("topic", 402, "[SWITCH_TOPIC: 402]"),
            auto_nav_chain=AutoNavigationChain.from_user_turn(401),
        )
        assert tg_stale.scope_current is False

        max_stale = await max_common._commit_max_ai_turn_and_prepare_switch(
            user_id=max_uid,
            turn_snapshot=max_snap_before,
            assistant_text="Устаревший MAX ответ после ABA",
            directive=TopicSwitchDirective("topic", 402, "[SWITCH_TOPIC: 402]"),
            auto_nav_chain=AutoNavigationChain.from_user_turn(401),
            chat_id=max_raw,
        )
        assert max_stale.scope_current is False

        async with sessions() as session:
            assert (await session.get(User, tg_uid)).current_topic_id == 401
            assert (await session.get(User, max_uid)).current_topic_id == 401


@pytest.mark.asyncio
async def test_persistent_navigation_fault_injection_and_startup_recovery_all_6_points_tg_and_max(
    runtime_env,
    monkeypatch,
):
    """Section 2 proof — fault injection at all 6 critical points + real startup recovery on fresh runtime:
    1) After saving switch intent (`intent_saved`), before topic commit (+ stale manual-switch supersession test).
    2) After committing new topic (`switched`), before welcome (+ stale manual-switch supersession test).
    3) After welcome (`welcome_sent`), before staging auto-start (proves welcome is NOT duplicated on recovery).
    4) After staging auto-start (`kickoff_queued`), before AI request.
    5) After receiving AI response, before completing operation:
       5a) pre-send crash (`kickoff_send_started_at IS NULL`) -> recovers and delivers kickoff without new user msg;
       5b) post-send-started crash (`kickoff_send_started_at IS NOT NULL`) -> reconciled to `uncertain` (no blind duplicate send);
       5c) multi-hop chain crash preserving `AutoNavigationChain` & cycle detection (`A -> B -> A` suppressed!).
    6) While awaiting mandatory profile onboarding / disclaimer gate (`awaiting_gate`) across wiped TG `MemoryStorage()`
       and fresh `Dispatcher` / `MaxBotApplication` runtime (both pre-prompt and post-prompt!).
    """
    import topic_navigation_recovery as tnr
    from database import PendingTopicNavigation

    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    tg_send_text = runtime_env["tg_send_text"]
    max_client: MaxApiClient = runtime_env["max_client"]
    max_captured: list[dict[str, Any]] = runtime_env["max_captured"]
    max_send_text = runtime_env["max_send_text"]

    async with sessions() as session:
        for idx in range(1, 10):
            tid = 500 + idx
            session.add(
                Topic(
                    id=tid,
                    name=f"АвтоТема {tid}",
                    system_prompt=f"AUTO_TOPIC_{tid}_SYSTEM_PROMPT",
                    start_message=f"ПРИВЕТСТВИЕ_ТЕМЫ_{tid}",
                    is_active=True,
                    auto_start_dialogue=True,
                )
            )
        await session.commit()

    async def _recover_tg_on_fresh_runtime() -> tuple[Dispatcher, list[TelegramMethod[Any]]]:
        _reset_global_runtime_state()
        fresh_dp = _boot_fresh_telegram_dispatcher()
        before = len(tg_session.calls)
        await handlers.process_pending_telegram_certificate_continuations(
            bot,
            dispatcher=fresh_dp,
            grace_seconds=0.0,
            startup=True,
        )
        await _drain_all_telegram_tasks()
        await handlers._message_cleanup_tracker.wait_all()
        return fresh_dp, tg_session.calls[before:]

    async def _recover_max_on_fresh_runtime() -> tuple[MaxBotApplication, list[dict[str, Any]]]:
        _reset_global_runtime_state()
        fresh_max_app = MaxBotApplication(client=max_client)
        before = len(max_captured)
        await fresh_max_app.process_pending_certificate_continuations(grace_seconds=0.0, startup=True)
        await _drain_all_max_tasks(fresh_max_app)
        await max_common._message_cleanup_tracker.wait_all()
        return fresh_max_app, max_captured[before:]

    # =========================================================================
    # POINT 1: Crash after `intent_saved`, before committing new topic (TG & MAX)
    # =========================================================================
    uid_p1 = 9501
    max_raw_p1 = 8501
    max_uid_p1 = MAX_ID_OFFSET + max_raw_p1
    async with sessions() as session:
        session.add_all([
            User(id=uid_p1, first_name="P1TG", name="P1TG", gender="male", accepted_disclaimer=True),
            User(id=max_uid_p1, first_name="P1MAX", name="P1MAX", gender="male", accepted_disclaimer=True),
        ])
        await session.commit()

    orig_apply = tnr.apply_navigation_intent_switch

    async def _crash_before_apply(*args, **kwargs):
        raise SimulatedProcessCrash("Crash at Point 1: after intent_saved")

    monkeypatch.setattr(handlers, "apply_navigation_intent_switch", _crash_before_apply)
    monkeypatch.setattr(max_common, "apply_navigation_intent_switch", _crash_before_apply)

    llm.queue("Перевожу в 501 (TG P1).\n[SWITCH_TOPIC: 501]")
    await tg_send_text(uid_p1, "Старт P1 TG")
    llm.queue("Перевожу в 501 (MAX P1).\n[SWITCH_TOPIC: 501]")
    await max_send_text(max_raw_p1, "Старт P1 MAX")

    async with sessions() as session:
        assert (await session.get(User, uid_p1)).current_topic_id is None
        assert (await session.get(User, max_uid_p1)).current_topic_id is None
        tg_nav = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == uid_p1))
        max_nav = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == max_uid_p1))
        assert tg_nav.status == tnr.NAV_STATUS_INTENT_SAVED
        assert max_nav.status == tnr.NAV_STATUS_INTENT_SAVED

    monkeypatch.setattr(handlers, "apply_navigation_intent_switch", orig_apply)
    monkeypatch.setattr(max_common, "apply_navigation_intent_switch", orig_apply)

    # Fresh startup recovery completes switch + welcome + auto-start WITHOUT any new user message!
    llm.requests.clear()
    llm.queue("Автостарт темы 501 после восстановления P1 TG!")
    _, tg_rec_p1 = await _recover_tg_on_fresh_runtime()
    assert any("ПРИВЕТСТВИЕ_ТЕМЫ_501" in t for t in _tg_visible_texts(tg_rec_p1))
    assert any("Автостарт темы 501 после восстановления P1 TG!" in t for t in _tg_visible_texts(tg_rec_p1))
    assert "AUTO_TOPIC_501_SYSTEM_PROMPT" in _system_prompt_of(llm.requests[-1])

    llm.requests.clear()
    llm.queue("Автостарт темы 501 после восстановления P1 MAX!")
    _, max_rec_p1 = await _recover_max_on_fresh_runtime()
    assert any("ПРИВЕТСТВИЕ_ТЕМЫ_501" in t for t in _max_visible_texts(max_rec_p1))
    assert any("Автостарт темы 501 после восстановления P1 MAX!" in t for t in _max_visible_texts(max_rec_p1))
    assert "AUTO_TOPIC_501_SYSTEM_PROMPT" in _system_prompt_of(llm.requests[-1])

    async with sessions() as session:
        assert (await session.get(User, uid_p1)).current_topic_id == 501
        assert (await session.get(User, max_uid_p1)).current_topic_id == 501
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == uid_p1))).status == tnr.NAV_STATUS_COMPLETED
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == max_uid_p1))).status == tnr.NAV_STATUS_COMPLETED

    # =========================================================================
    # POINT 2: Crash after committing new topic (`switched`), before welcome
    #          + Stale manual-switch supersession check
    # =========================================================================
    uid_p2 = 9502
    uid_p2_stale = 9522
    max_raw_p2 = 8502
    max_uid_p2 = MAX_ID_OFFSET + max_raw_p2
    async with sessions() as session:
        session.add_all([
            User(id=uid_p2, first_name="P2TG", name="P2TG", gender="male", accepted_disclaimer=True),
            User(id=uid_p2_stale, first_name="P2Stale", name="P2Stale", gender="male", accepted_disclaimer=True),
            User(id=max_uid_p2, first_name="P2MAX", name="P2MAX", gender="male", accepted_disclaimer=True),
        ])
        await session.commit()

    async def _crash_after_apply(*args, **kwargs):
        await orig_apply(*args, **kwargs)
        raise SimulatedProcessCrash("Crash at Point 2: after topic switch commit, before welcome")

    monkeypatch.setattr(handlers, "apply_navigation_intent_switch", _crash_after_apply)
    monkeypatch.setattr(max_common, "apply_navigation_intent_switch", _crash_after_apply)

    llm.queue("Переход в 502 (TG).\n[SWITCH_TOPIC: 502]")
    await tg_send_text(uid_p2, "Старт P2 TG")
    llm.queue("Переход в 502 (TG stale).\n[SWITCH_TOPIC: 502]")
    await tg_send_text(uid_p2_stale, "Старт P2 stale")
    llm.queue("Переход в 502 (MAX).\n[SWITCH_TOPIC: 502]")
    await max_send_text(max_raw_p2, "Старт P2 MAX")

    monkeypatch.setattr(handlers, "apply_navigation_intent_switch", orig_apply)
    monkeypatch.setattr(max_common, "apply_navigation_intent_switch", orig_apply)

    async with sessions() as session:
        assert (await session.get(User, uid_p2)).current_topic_id == 502
        assert (await session.get(User, max_uid_p2)).current_topic_id == 502
        nav_p2 = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == uid_p2))
        assert nav_p2.status == tnr.NAV_STATUS_SWITCHED and nav_p2.welcome_send_started_at is None

    # User `uid_p2_stale` manually switches to Topic 509 (auto_start=False) BEFORE startup recovery runs!
    async with sessions() as session:
        t509 = await session.get(Topic, 509)
        t509.auto_start_dialogue = False
        await session.commit()
    manual_res = await handlers._perform_telegram_topic_switch(uid_p2_stale, 509)
    await handlers._complete_telegram_topic_entry(uid_p2_stale, uid_p2_stale, manual_res, bot, None)

    # Startup recovery recovers `uid_p2` (1 LLM call for 502) and does NOT recover superseded `uid_p2_stale`!
    llm.requests.clear()
    llm.queue("Автостарт темы 502 после P2 TG!")
    _, tg_rec_p2 = await _recover_tg_on_fresh_runtime()
    assert len(llm.requests) == 1
    assert "AUTO_TOPIC_502_SYSTEM_PROMPT" in _system_prompt_of(llm.requests[0])
    assert any("ПРИВЕТСТВИЕ_ТЕМЫ_502" in t for t in _tg_visible_texts(tg_rec_p2))

    llm.requests.clear()
    llm.queue("Автостарт темы 502 после P2 MAX!")
    _, max_rec_p2 = await _recover_max_on_fresh_runtime()
    assert len(llm.requests) == 1
    assert any("ПРИВЕТСТВИЕ_ТЕМЫ_502" in t for t in _max_visible_texts(max_rec_p2))

    async with sessions() as session:
        assert (await session.get(User, uid_p2_stale)).current_topic_id == 509
        stale_nav = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == uid_p2_stale))
        assert stale_nav.status == tnr.NAV_STATUS_SUPERSEDED

    # =========================================================================
    # POINT 3: Crash after welcome (`welcome_sent`), before staging auto-start
    # =========================================================================
    uid_p3 = 9503
    max_raw_p3 = 8503
    max_uid_p3 = MAX_ID_OFFSET + max_raw_p3
    async with sessions() as session:
        session.add_all([
            User(id=uid_p3, first_name="P3TG", name="P3TG", gender="female", accepted_disclaimer=True),
            User(id=max_uid_p3, first_name="P3MAX", name="P3MAX", gender="female", accepted_disclaimer=True),
        ])
        await session.commit()

    orig_complete_welcome = tnr.complete_navigation_welcome_send

    async def _crash_after_welcome(*args, **kwargs):
        await orig_complete_welcome(*args, **kwargs)
        raise SimulatedProcessCrash("Crash at Point 3: after welcome_sent, before staging kickoff")

    monkeypatch.setattr(handlers, "complete_navigation_welcome_send", _crash_after_welcome)
    monkeypatch.setattr(max_common, "complete_navigation_welcome_send", _crash_after_welcome)

    llm.queue("Переход в 503 (TG).\n[SWITCH_TOPIC: 503]")
    tg_pre_p3 = await tg_send_text(uid_p3, "Старт P3 TG")
    assert sum("ПРИВЕТСТВИЕ_ТЕМЫ_503" in t for t in _tg_visible_texts(tg_pre_p3)) == 1

    llm.queue("Переход в 503 (MAX).\n[SWITCH_TOPIC: 503]")
    max_pre_p3 = await max_send_text(max_raw_p3, "Старт P3 MAX")
    assert sum("ПРИВЕТСТВИЕ_ТЕМЫ_503" in t for t in _max_visible_texts(max_pre_p3)) == 1

    monkeypatch.setattr(handlers, "complete_navigation_welcome_send", orig_complete_welcome)
    monkeypatch.setattr(max_common, "complete_navigation_welcome_send", orig_complete_welcome)

    # Recovery must NOT re-send welcome, and MUST execute auto-start kickoff!
    llm.queue("Автостарт 503 TG без дубля приветствия!")
    _, tg_rec_p3 = await _recover_tg_on_fresh_runtime()
    assert sum("ПРИВЕТСТВИЕ_ТЕМЫ_503" in t for t in _tg_visible_texts(tg_rec_p3)) == 0
    assert any("Автостарт 503 TG без дубля приветствия!" in t for t in _tg_visible_texts(tg_rec_p3))

    llm.queue("Автостарт 503 MAX без дубля приветствия!")
    _, max_rec_p3 = await _recover_max_on_fresh_runtime()
    assert sum("ПРИВЕТСТВИЕ_ТЕМЫ_503" in t for t in _max_visible_texts(max_rec_p3)) == 0
    assert any("Автостарт 503 MAX без дубля приветствия!" in t for t in _max_visible_texts(max_rec_p3))

    # =========================================================================
    # POINT 4: Crash after staging auto-start (`kickoff_queued`), before AI call
    # =========================================================================
    uid_p4 = 9504
    max_raw_p4 = 8504
    max_uid_p4 = MAX_ID_OFFSET + max_raw_p4
    async with sessions() as session:
        session.add_all([
            User(id=uid_p4, first_name="P4TG", name="P4TG", gender="male", accepted_disclaimer=True),
            User(id=max_uid_p4, first_name="P4MAX", name="P4MAX", gender="male", accepted_disclaimer=True),
        ])
        await session.commit()

    orig_stage_kickoff = tnr.stage_navigation_kickoff_queued

    async def _crash_after_stage(*args, **kwargs):
        await orig_stage_kickoff(*args, **kwargs)
        raise SimulatedProcessCrash("Crash at Point 4: after kickoff_queued, before AI call")

    monkeypatch.setattr(handlers, "stage_navigation_kickoff_queued", _crash_after_stage)
    monkeypatch.setattr(max_common, "stage_navigation_kickoff_queued", _crash_after_stage)

    llm.requests.clear()
    llm.queue("Переход в 504 TG.\n[SWITCH_TOPIC: 504]")
    await tg_send_text(uid_p4, "Старт P4 TG")
    assert len(llm.requests) == 1  # kickoff AI NOT called yet!

    llm.queue("Переход в 504 MAX.\n[SWITCH_TOPIC: 504]")
    await max_send_text(max_raw_p4, "Старт P4 MAX")
    assert len(llm.requests) == 2

    monkeypatch.setattr(handlers, "stage_navigation_kickoff_queued", orig_stage_kickoff)
    monkeypatch.setattr(max_common, "stage_navigation_kickoff_queued", orig_stage_kickoff)

    async with sessions() as session:
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == uid_p4))).status == tnr.NAV_STATUS_KICKOFF_QUEUED
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == max_uid_p4))).status == tnr.NAV_STATUS_KICKOFF_QUEUED

    llm.queue("Автостарт 504 TG после P4!")
    _, tg_rec_p4 = await _recover_tg_on_fresh_runtime()
    assert any("Автостарт 504 TG после P4!" in t for t in _tg_visible_texts(tg_rec_p4))

    llm.queue("Автостарт 504 MAX после P4!")
    _, max_rec_p4 = await _recover_max_on_fresh_runtime()
    assert any("Автостарт 504 MAX после P4!" in t for t in _max_visible_texts(max_rec_p4))

    # =========================================================================
    # POINT 5: Crash after receiving AI response, before completing operation
    #          5a) Pre-send crash -> recovers & delivers once
    #          5b) Post-send-started crash -> reconciled fail-closed to `uncertain` (0 blind retries!)
    #          5c) Multi-hop chain recovery preserving `AutoNavigationChain` & cycle guard (`507 -> 508 -> 507`)
    # =========================================================================
    uid_p5a, uid_p5b, uid_p5c = 9505, 9515, 9525
    max_raw_p5a, max_raw_p5b = 8505, 8515
    max_uid_p5a, max_uid_p5b = MAX_ID_OFFSET + max_raw_p5a, MAX_ID_OFFSET + max_raw_p5b
    async with sessions() as session:
        session.add_all([
            User(id=uid_p5a, first_name="P5aTG", name="P5aTG", gender="male", accepted_disclaimer=True),
            User(id=uid_p5b, first_name="P5bTG", name="P5bTG", gender="male", accepted_disclaimer=True),
            User(id=uid_p5c, first_name="P5cTG", name="P5cTG", gender="male", accepted_disclaimer=True),
            User(id=max_uid_p5a, first_name="P5aMAX", name="P5aMAX", gender="male", accepted_disclaimer=True),
            User(id=max_uid_p5b, first_name="P5bMAX", name="P5bMAX", gender="male", accepted_disclaimer=True),
        ])
        await session.commit()

    # --- 5a: Crash after AI response received, BEFORE `mark_navigation_kickoff_send_started` ---
    orig_mark_send = tnr.mark_navigation_kickoff_send_started

    async def _crash_before_send_gate(*args, **kwargs):
        raise SimulatedProcessCrash("Crash at Point 5a: after AI response, before external send")

    monkeypatch.setattr(handlers, "mark_navigation_kickoff_send_started", _crash_before_send_gate)
    monkeypatch.setattr(max_common, "mark_navigation_kickoff_send_started", _crash_before_send_gate)

    llm.queue("Переход в 505 TG.\n[SWITCH_TOPIC: 505]", "Потерянный до отправки ответ 505 TG")
    await tg_send_text(uid_p5a, "Старт P5a TG")
    llm.queue("Переход в 505 MAX.\n[SWITCH_TOPIC: 505]", "Потерянный до отправки ответ 505 MAX")
    await max_send_text(max_raw_p5a, "Старт P5a MAX")

    monkeypatch.setattr(handlers, "mark_navigation_kickoff_send_started", orig_mark_send)
    monkeypatch.setattr(max_common, "mark_navigation_kickoff_send_started", orig_mark_send)

    async with sessions() as session:
        n5a_tg = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == uid_p5a))
        n5a_mx = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == max_uid_p5a))
        assert n5a_tg.status == tnr.NAV_STATUS_KICKOFF_RUNNING and n5a_tg.kickoff_send_started_at is None
        assert n5a_mx.status == tnr.NAV_STATUS_KICKOFF_RUNNING and n5a_mx.kickoff_send_started_at is None

    llm.queue("Восстановленный ответ 505 TG!")
    _, tg_rec_5a = await _recover_tg_on_fresh_runtime()
    assert any("Восстановленный ответ 505 TG!" in t for t in _tg_visible_texts(tg_rec_5a))

    llm.queue("Восстановленный ответ 505 MAX!")
    _, max_rec_5a = await _recover_max_on_fresh_runtime()
    assert any("Восстановленный ответ 505 MAX!" in t for t in _max_visible_texts(max_rec_5a))

    # --- 5b: Crash AFTER external send started (`kickoff_send_started_at IS NOT NULL`), before finalize ---
    orig_finalize_kickoff = tnr.finalize_navigation_kickoff_completed

    async def _crash_before_finalize(*args, **kwargs):
        raise SimulatedProcessCrash("Crash at Point 5b: after external send, before finalize")

    monkeypatch.setattr(handlers, "finalize_navigation_kickoff_completed", _crash_before_finalize)
    monkeypatch.setattr(max_common, "finalize_navigation_kickoff_completed", _crash_before_finalize)

    llm.queue("Переход в 506 TG.\n[SWITCH_TOPIC: 506]", "Уже доставленный ответ 506 TG!")
    tg_5b_initial = await tg_send_text(uid_p5b, "Старт P5b TG")
    assert any("Уже доставленный ответ 506 TG!" in t for t in _tg_visible_texts(tg_5b_initial))

    llm.queue("Переход в 506 MAX.\n[SWITCH_TOPIC: 506]", "Уже доставленный ответ 506 MAX!")
    max_5b_initial = await max_send_text(max_raw_p5b, "Старт P5b MAX")
    assert any("Уже доставленный ответ 506 MAX!" in t for t in _max_visible_texts(max_5b_initial))

    monkeypatch.setattr(handlers, "finalize_navigation_kickoff_completed", orig_finalize_kickoff)
    monkeypatch.setattr(max_common, "finalize_navigation_kickoff_completed", orig_finalize_kickoff)

    # Startup recovery MUST reconcile to `uncertain` with ZERO blind duplicate AI calls or duplicate sends!
    llm.requests.clear()
    _, tg_rec_5b = await _recover_tg_on_fresh_runtime()
    _, max_rec_5b = await _recover_max_on_fresh_runtime()
    assert llm.requests == []
    assert _tg_visible_texts(tg_rec_5b) == []
    assert _max_visible_texts(max_rec_5b) == []
    async with sessions() as session:
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == uid_p5b))).status == tnr.NAV_STATUS_UNCERTAIN
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == max_uid_p5b))).status == tnr.NAV_STATUS_UNCERTAIN

    # --- 5c: Multi-hop chain (`Main -> 507 -> 508 -> [SWITCH_TOPIC: 507]`) crashing in 508 preserves cycle guard! ---
    crash_on_508 = True

    async def _crash_when_508_switched(*args, **kwargs):
        nonlocal crash_on_508
        snap, extra = await orig_apply(*args, **kwargs)
        if crash_on_508 and snap is not None and snap.target_topic_id == 508:
            crash_on_508 = False
            raise SimulatedProcessCrash("Crash inside hop 2 (Topic 508) before welcome")
        return snap, extra

    monkeypatch.setattr(handlers, "apply_navigation_intent_switch", _crash_when_508_switched)
    llm.queue(
        "Диспетчер -> 507.\n[SWITCH_TOPIC: 507]",
        "Автостарт 507 -> 508.\n[SWITCH_TOPIC: 508]",
    )
    await tg_send_text(uid_p5c, "Цепочка с крашем во втором переходе")
    monkeypatch.setattr(handlers, "apply_navigation_intent_switch", orig_apply)

    # Now recover on fresh runtime: 508 kickoff tries to cycle back `[SWITCH_TOPIC: 507]` -> suppressed by persisted chain!
    llm.requests.clear()
    llm.queue("Автостарт 508 пытается зациклиться обратно в 507!\n[SWITCH_TOPIC: 507]")
    _, tg_rec_5c = await _recover_tg_on_fresh_runtime()
    assert len(llm.requests) == 1  # Back-edge 508 -> 507 suppressed immediately!
    assert any("ПРИВЕТСТВИЕ_ТЕМЫ_508" in t for t in _tg_visible_texts(tg_rec_5c))
    async with sessions() as session:
        assert (await session.get(User, uid_p5c)).current_topic_id == 508

    # =========================================================================
    # POINT 6: Crash while awaiting mandatory disclaimer / profile onboarding gate
    #          across wiped Telegram `MemoryStorage()` & fresh `MaxBotApplication`
    # =========================================================================
    uid_p6_pre = 9506
    uid_p6_post = 9516
    max_raw_p6 = 8506
    max_uid_p6 = MAX_ID_OFFSET + max_raw_p6
    async with sessions() as session:
        session.add_all([
            User(id=uid_p6_pre, first_name="P6Pre", name="P6Pre", gender="female", accepted_disclaimer=False),
            User(id=uid_p6_post, first_name="P6Post", name=None, gender="female", accepted_disclaimer=False),
            User(id=max_uid_p6, first_name="P6Max", name="P6Max", gender="female", accepted_disclaimer=False),
        ])
        await session.commit()

    async def _enable_gates_during_llm(_body):
        async with sessions() as s_gate:
            disc_row = await s_gate.get(Content, "disclaimer")
            disc_row.is_visible = True
            disc_row.text_content = "ОБЯЗАТЕЛЬНЫЙ ДИСКЛЕЙМЕР ТЕСТА"
            gcfg_row = await s_gate.get(BotGeneralConfig, 1)
            gcfg_row.profile_collect_name = True
            u_pre = await s_gate.get(User, uid_p6_pre)
            u_pre.accepted_disclaimer = False
            await s_gate.commit()
        return "Переход в 501 с дисклеймером.\n[SWITCH_TOPIC: 501]"

    async def _disable_gates_then_reenable_502(_body):
        async with sessions() as s_gate:
            disc_row = await s_gate.get(Content, "disclaimer")
            disc_row.is_visible = True
            disc_row.text_content = "ОБЯЗАТЕЛЬНЫЙ ДИСКЛЕЙМЕР ТЕСТА"
            gcfg_row = await s_gate.get(BotGeneralConfig, 1)
            gcfg_row.profile_collect_name = True
            u_post = await s_gate.get(User, uid_p6_post)
            u_post.name = None
            u_post.accepted_disclaimer = False
            await s_gate.commit()
        return "Переход в 502 с онбордингом и дисклеймером.\n[SWITCH_TOPIC: 502]"

    # 6a: Crash AFTER `enter_navigation_gate`, BEFORE sending disclaimer prompt (`gate_prompt_sent_at IS NULL`)
    orig_enter_gate = tnr.enter_navigation_gate

    async def _crash_after_gate_enter(*args, **kwargs):
        res = await orig_enter_gate(*args, **kwargs)
        if kwargs.get("user_id") == uid_p6_pre:
            raise SimulatedProcessCrash("Crash at Point 6a: before gate prompt sent")
        return res

    monkeypatch.setattr(handlers, "enter_navigation_gate", _crash_after_gate_enter)
    llm.queue(_enable_gates_during_llm)
    await tg_send_text(uid_p6_pre, "Старт P6a")
    monkeypatch.setattr(handlers, "enter_navigation_gate", orig_enter_gate)

    # Temporarily lower main-turn gates so `uid_p6_post` and `max_uid_p6` dispatch `[SWITCH_TOPIC]` and hit the topic-entry gates!
    async with sessions() as session:
        (await session.get(Content, "disclaimer")).is_visible = False
        (await session.get(BotGeneralConfig, 1)).profile_collect_name = False
        await session.commit()

    # 6b: `uid_p6_post` switches to 502, receives topic-entry profile name prompt (stored in MemoryStorage), then process restarts!
    llm.queue(_disable_gates_then_reenable_502)
    onb_calls = await tg_send_text(uid_p6_post, "Старт P6b")
    assert any("обращаться" in t for t in _tg_visible_texts(onb_calls))

    async with sessions() as session:
        (await session.get(Content, "disclaimer")).is_visible = False
        (await session.get(BotGeneralConfig, 1)).profile_collect_name = False
        await session.commit()

    async def _enable_disclaimer_for_max(_body):
        async with sessions() as s_gate:
            disc_row = await s_gate.get(Content, "disclaimer")
            disc_row.is_visible = True
            disc_row.text_content = "ОБЯЗАТЕЛЬНЫЙ ДИСКЛЕЙМЕР ТЕСТА"
            u_mx_gate = await s_gate.get(User, max_uid_p6)
            u_mx_gate.accepted_disclaimer = False
            await s_gate.commit()
        return "MAX переход в 501 с дисклеймером.\n[SWITCH_TOPIC: 501]"

    llm.queue(_enable_disclaimer_for_max)
    max_disc_calls = await max_send_text(max_raw_p6, "Старт P6 MAX")
    assert any("ОБЯЗАТЕЛЬНЫЙ ДИСКЛЕЙМЕР ТЕСТА" in t for t in _max_visible_texts(max_disc_calls))

    async with sessions() as session:
        (await session.get(BotGeneralConfig, 1)).profile_collect_name = True
        await session.commit()

    # Cold restart: new Dispatcher(storage=MemoryStorage()) & new MaxBotApplication!
    fresh_dp, tg_rec_p6 = await _recover_tg_on_fresh_runtime()
    fresh_max_app, max_rec_p6 = await _recover_max_on_fresh_runtime()

    # `uid_p6_pre` (unprompted gate) now receives the disclaimer prompt once; `uid_p6_post` (already prompted) is NOT re-prompted!
    assert sum("ОБЯЗАТЕЛЬНЫЙ ДИСКЛЕЙМЕР ТЕСТА" in t for t in _tg_visible_texts(tg_rec_p6)) == 1
    assert sum("обращаться" in t for t in _tg_visible_texts(tg_rec_p6)) == 0
    assert _max_visible_texts(max_rec_p6) == []

    # Now users complete the gates on the BRAND-NEW runtimes -> auto-start executes cleanly!
    # 1) `uid_p6_pre` clicks `disclaimer_accepted` on `fresh_dp`
    disc_msg = next(c for c in reversed(tg_rec_p6) if isinstance(c, SendMessage) and "ДИСКЛЕЙМЕР" in (c.text or ""))
    disc_anchor = Message(
        message_id=9901,
        date=datetime.now(timezone.utc),
        chat=Chat(id=uid_p6_pre, type=ChatType.PRIVATE),
        text=disc_msg.text,
        reply_markup=disc_msg.reply_markup,
    ).as_(bot)
    llm.queue("Автостарт 501 после принятия дисклеймера на новом Dispatcher!")
    before_acc = len(tg_session.calls)
    await fresh_dp.feed_update(
        bot,
        Update(
            update_id=9902,
            callback_query=CallbackQuery(
                id="cb-p6-pre",
                from_user=TgUser(id=uid_p6_pre, is_bot=False, first_name="P6Pre"),
                chat_instance="ci-p6-pre",
                message=disc_anchor,
                data="disclaimer_accepted",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    assert any("Автостарт 501 после принятия дисклеймера на новом Dispatcher!" in t for t in _tg_visible_texts(tg_session.calls[before_acc:]))

    # 2) `uid_p6_post` sends name on `fresh_dp` -> receives disclaimer (no welcome yet while disclaimer unaccepted!)
    #    -> SECOND cold restart (`fresh_dp_2`) wipes `MemoryStorage()` AGAIN -> accepts disclaimer -> welcome + auto-start 502!
    before_name = len(tg_session.calls)
    await fresh_dp.feed_update(
        bot,
        Update(
            update_id=9903,
            message=Message(
                message_id=9903,
                date=datetime.now(timezone.utc),
                chat=Chat(id=uid_p6_post, type=ChatType.PRIVATE),
                from_user=TgUser(id=uid_p6_post, is_bot=False, first_name="P6Post"),
                text="Елена",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    post_name_calls = tg_session.calls[before_name:]
    assert not any("ПРИВЕТСТВИЕ_ТЕМЫ_502" in t for t in _tg_visible_texts(post_name_calls))
    assert any("ОБЯЗАТЕЛЬНЫЙ ДИСКЛЕЙМЕР ТЕСТА" in t for t in _tg_visible_texts(post_name_calls))

    fresh_dp_2, tg_rec_p6_second = await _recover_tg_on_fresh_runtime()
    assert _tg_visible_texts(tg_rec_p6_second) == []

    llm.queue("Автостарт 502 после онбординга + дисклеймера через рестарт!")
    before_disc2 = len(tg_session.calls)
    await fresh_dp_2.feed_update(
        bot,
        Update(
            update_id=9904,
            callback_query=CallbackQuery(
                id="cb-p6-post",
                from_user=TgUser(id=uid_p6_post, is_bot=False, first_name="P6Post"),
                chat_instance="ci-p6-post",
                message=Message(
                    message_id=9904,
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=uid_p6_post, type=ChatType.PRIVATE),
                    text="ОБЯЗАТЕЛЬНЫЙ ДИСКЛЕЙМЕР ТЕСТА",
                ).as_(bot),
                data="disclaimer_accepted",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    post_disc2_texts = _tg_visible_texts(tg_session.calls[before_disc2:])
    assert any("ПРИВЕТСТВИЕ_ТЕМЫ_502" in t for t in post_disc2_texts)
    assert any("Автостарт 502 после онбординга + дисклеймера через рестарт!" in t for t in post_disc2_texts)

    # 3) MAX `max_uid_p6` accepts disclaimer on `fresh_max_app` -> auto-start 501!
    llm.queue("MAX Автостарт 501 после принятия дисклеймера на новом MaxBotApplication!")
    before_mx_acc = len(max_captured)
    await fresh_max_app.handle_update({
        "update_type": "message_callback",
        "update_id": "max-p6-disc-accept",
        "callback": {
            "callback_id": "max-cb-p6",
            "payload": "disclaimer_accepted",
            "sender": {"user_id": max_raw_p6, "name": "P6Max"},
        },
        "message": {"mid": "m-p6", "recipient": {"chat_id": max_raw_p6}, "body": {}},
    })
    await _drain_all_max_tasks(fresh_max_app)
    assert any("MAX Автостарт 501 после принятия дисклеймера на новом MaxBotApplication!" in t for t in _max_visible_texts(max_captured[before_mx_acc:]))

    async with sessions() as session:
        gcfg = await session.get(BotGeneralConfig, 1)
        gcfg.profile_collect_name = False
        disc = await session.get(Content, "disclaimer")
        disc.is_visible = False
        await session.commit()


@pytest.mark.asyncio
async def test_certificate_continuation_switch_topic_crash_recovery_all_stages_tg_and_max(
    runtime_env,
    monkeypatch,
):
    """Section 3 proof — zero loss of SWITCH_TOPIC in certificate continuations across crashes at every stage (TG & MAX):
    - Stage 1 crash: during continuation before send gate -> recovery runs continuation + switch (0 duplicate certs).
    - Stage 2 crash: immediately after atomic `(CONT_COMPLETED + PendingTopicNavigation(intent_saved))` commit,
      before `apply_navigation_intent_switch` -> recovery executes saved switch + welcome + auto-start with
      ZERO duplicate certs and ZERO duplicate continuation AI calls!
    - Stage 3 crash: after topic switch commit (`switched`), before target topic welcome/auto-start ->
      recovery finishes welcome + auto-start with ZERO duplicate certs, ZERO duplicate continuation AI calls,
      and ZERO duplicate topic switches!
    """
    import topic_navigation_recovery as tnr
    from database import PendingTopicNavigation

    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    max_client: MaxApiClient = runtime_env["max_client"]
    max_captured: list[dict[str, Any]] = runtime_env["max_captured"]

    async with sessions() as session:
        session.add_all([
            Topic(id=610, name="Выпуск Сертификата", system_prompt="CERT_SOURCE_610_PROMPT", is_active=True, auto_start_dialogue=False),
            Topic(id=620, name="Следующий Модуль 620", system_prompt="NEXT_MODULE_620_PROMPT", start_message="ДОБРО ПОЖАЛОВАТЬ В 620!", is_active=True, auto_start_dialogue=True),
        ])
        await session.commit()

    async def _seed_sent_receipt(uid: int, *, platform: str, chat_id: int, suffix: str) -> int:
        async with sessions() as session:
            session.add(
                User(
                    id=uid,
                    first_name=f"Cert{suffix}",
                    name=f"Cert{suffix}",
                    gender="female",
                    accepted_disclaimer=True,
                    current_dialogue_id=1,
                    current_topic_id=610,
                )
            )
            rec = CertificateIssuanceReceipt(
                user_id=uid,
                topic_id=610,
                dialogue_id=1,
                issuance_key=f"cert-key-{suffix}",
                status=cfs.STATUS_CERT_SENT,
                chat_id=chat_id,
                certificate_message_id=f"cert-msg-{suffix}",
                event_status=cfs.EVENT_PENDING,
                continuation_status=cfs.CONT_PENDING,
                issued_snapshot_json=json.dumps({
                    "template_name": "diploma.png",
                    "values": {"recipient": f"User {suffix}"},
                    "field_labels": {"recipient": "Получатель"},
                }),
            )
            session.add(rec)
            await session.commit()
            return int(rec.id)

    orig_apply = tnr.apply_navigation_intent_switch
    orig_mark_cont_send = cfs.mark_continuation_send_started

    for stage in ("stage1_pre_cont_send", "stage2_after_cont_completed_before_switch", "stage3_after_switch_before_entry"):
        tg_uid = 9600 + {"stage1_pre_cont_send": 1, "stage2_after_cont_completed_before_switch": 2, "stage3_after_switch_before_entry": 3}[stage]
        max_raw = 8600 + {"stage1_pre_cont_send": 1, "stage2_after_cont_completed_before_switch": 2, "stage3_after_switch_before_entry": 3}[stage]
        max_uid = MAX_ID_OFFSET + max_raw

        tg_rec_id = await _seed_sent_receipt(tg_uid, platform="telegram", chat_id=tg_uid, suffix=f"tg-{stage}")
        mx_rec_id = await _seed_sent_receipt(max_uid, platform="max", chat_id=max_raw, suffix=f"mx-{stage}")

        docs_before_tg = len(tg_session.sent_documents)

        if stage == "stage1_pre_cont_send":
            async def _crash_cont_gate(*args, **kwargs):
                raise SimulatedProcessCrash("Crash Stage 1: before continuation send gate")

            monkeypatch.setattr(handlers, "mark_continuation_send_started", _crash_cont_gate)
            monkeypatch.setattr(max_common, "mark_continuation_send_started", _crash_cont_gate)
        elif stage == "stage2_after_cont_completed_before_switch":
            async def _crash_before_switch(*args, **kwargs):
                raise SimulatedProcessCrash("Crash Stage 2: right after CONT_COMPLETED + intent_saved")

            monkeypatch.setattr(handlers, "apply_navigation_intent_switch", _crash_before_switch)
            monkeypatch.setattr(max_common, "apply_navigation_intent_switch", _crash_before_switch)
        else:
            async def _crash_after_switch(*args, **kwargs):
                await orig_apply(*args, **kwargs)
                raise SimulatedProcessCrash("Crash Stage 3: right after topic switch commit, before welcome")

            monkeypatch.setattr(handlers, "apply_navigation_intent_switch", _crash_after_switch)
            monkeypatch.setattr(max_common, "apply_navigation_intent_switch", _crash_after_switch)

        # Trigger initial recovery run that hits the injected crash!
        llm.requests.clear()
        llm.queue("Поздравляю с дипломом TG!\n[SWITCH_TOPIC: 620]")
        with pytest.raises(SimulatedProcessCrash):
            await handlers.record_issuance_event_and_data(sessions, tg_rec_id, user_id=tg_uid)
            await handlers._run_telegram_certificate_continuation(bot, tg_uid, tg_rec_id)

        llm.queue("Поздравляю с дипломом MAX!\n[SWITCH_TOPIC: 620]")
        with pytest.raises(SimulatedProcessCrash):
            await cfs.record_issuance_event_and_data(sessions, mx_rec_id, user_id=max_uid)
            await max_common._run_max_certificate_continuation(max_client, max_raw, max_uid, mx_rec_id)

        # Restore production functions
        monkeypatch.setattr(handlers, "mark_continuation_send_started", orig_mark_cont_send)
        monkeypatch.setattr(max_common, "mark_continuation_send_started", orig_mark_cont_send)
        monkeypatch.setattr(handlers, "apply_navigation_intent_switch", orig_apply)
        monkeypatch.setattr(max_common, "apply_navigation_intent_switch", orig_apply)

        # Verify atomic invariant at Stage 2 before recovery: receipt IS `CONT_COMPLETED` AND intent IS `intent_saved`!
        if stage == "stage2_after_cont_completed_before_switch":
            async with sessions() as session:
                r_tg = await session.get(CertificateIssuanceReceipt, tg_rec_id)
                r_mx = await session.get(CertificateIssuanceReceipt, mx_rec_id)
                assert r_tg.continuation_status == cfs.CONT_COMPLETED
                assert r_mx.continuation_status == cfs.CONT_COMPLETED
                n_tg = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == tg_uid))
                n_mx = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == max_uid))
                assert n_tg is not None and n_tg.status == tnr.NAV_STATUS_INTENT_SAVED
                assert n_mx is not None and n_mx.status == tnr.NAV_STATUS_INTENT_SAVED
                assert (await session.get(User, tg_uid)).current_topic_id == 610
                assert (await session.get(User, max_uid)).current_topic_id == 610

        # Now run startup recovery on fresh runtime!
        _reset_global_runtime_state()
        fresh_dp = _boot_fresh_telegram_dispatcher()
        llm.requests.clear()
        if stage == "stage1_pre_cont_send":
            # Continuation itself had not sent yet -> 1 continuation LLM call + 1 target auto-start LLM call
            llm.queue("Поздравляю с дипломом TG (после рестарта)!\n[SWITCH_TOPIC: 620]", "Автостарт модуля 620 TG!")
            expected_llm_calls = 2
        else:
            # Continuation ALREADY completed! MUST make ZERO continuation LLM calls — ONLY 1 target auto-start call!
            llm.queue("Автостарт модуля 620 TG!")
            expected_llm_calls = 1

        before_tg = len(tg_session.calls)
        await handlers.process_pending_telegram_certificate_continuations(
            bot,
            dispatcher=fresh_dp,
            grace_seconds=0.0,
            startup=True,
        )
        await _drain_all_telegram_tasks()
        assert len(llm.requests) == expected_llm_calls, f"Unexpected LLM calls in TG {stage}: {len(llm.requests)}"
        assert "NEXT_MODULE_620_PROMPT" in _system_prompt_of(llm.requests[-1])
        assert len(tg_session.sent_documents) == docs_before_tg  # ZERO duplicate certificates!
        tg_texts = _tg_visible_texts(tg_session.calls[before_tg:])
        assert sum("ДОБРО ПОЖАЛОВАТЬ В 620!" in t for t in tg_texts) == 1
        assert any("Автостарт модуля 620 TG!" in t for t in tg_texts)

        # MAX fresh runtime recovery
        _reset_global_runtime_state()
        fresh_max_app = MaxBotApplication(client=max_client)
        llm.requests.clear()
        if stage == "stage1_pre_cont_send":
            llm.queue("Поздравляю с дипломом MAX (после рестарта)!\n[SWITCH_TOPIC: 620]", "Автостарт модуля 620 MAX!")
        else:
            llm.queue("Автостарт модуля 620 MAX!")

        before_mx = len(max_captured)
        await fresh_max_app.process_pending_certificate_continuations(grace_seconds=0.0, startup=True)
        await _drain_all_max_tasks(fresh_max_app)
        assert len(llm.requests) == expected_llm_calls, f"Unexpected LLM calls in MAX {stage}: {len(llm.requests)}"
        assert "NEXT_MODULE_620_PROMPT" in _system_prompt_of(llm.requests[-1])
        assert not any(c["path"] == "/uploads" for c in max_captured[before_mx:])  # ZERO duplicate MAX cert uploads!
        mx_texts = _max_visible_texts(max_captured[before_mx:])
        assert sum("ДОБРО ПОЖАЛОВАТЬ В 620!" in t for t in mx_texts) == 1
        assert any("Автостарт модуля 620 MAX!" in t for t in mx_texts)

        async with sessions() as session:
            assert (await session.get(User, tg_uid)).current_topic_id == 620
            assert (await session.get(User, max_uid)).current_topic_id == 620
            nav_events_tg = (
                await session.scalars(
                    select(DBMessage).where(
                        DBMessage.user_id == tg_uid,
                        DBMessage.role == SYSTEM_EVENT_ROLE,
                        DBMessage.topic_id == 620,
                    )
                )
            ).all()
            nav_events_mx = (
                await session.scalars(
                    select(DBMessage).where(
                        DBMessage.user_id == max_uid,
                        DBMessage.role == SYSTEM_EVENT_ROLE,
                        DBMessage.topic_id == 620,
                    )
                )
            ).all()
            assert len(nav_events_tg) == 1  # ZERO duplicate topic switches!
            assert len(nav_events_mx) == 1


@pytest.mark.asyncio
async def test_concurrent_switch_serialization_and_stale_entry_fencing_sqlite(runtime_env, monkeypatch):
    """Section 4 proof on SQLite (deterministic asyncio.Event barriers, zero sleep):
    Part A: Concurrent race between AI `_commit_max_ai_turn_and_prepare_switch` / `_commit_telegram_turn_and_prepare_switch`
            and manual `select_topic` -> serialized by `run_user_transaction`; stale AI switch aborts fail-closed!
    Part B: Concurrent race between switch commit and entry completion (`_complete_telegram_topic_entry`,
            `_drive_telegram_pending_navigation`, `complete_max_topic_entry`, `_drive_max_pending_navigation`) ->
            stale entry NEVER sends old welcome, NEVER touches FSM/`MaxState`, NEVER requests profile/disclaimer,
            NEVER launches AI in old topic, and NEVER affects subsequent user dialogue!
    """
    from system_events import capture_ai_turn_scope_snapshot

    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    dp: Dispatcher = runtime_env["dp"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    tg_send_text = runtime_env["tg_send_text"]
    max_app: MaxBotApplication = runtime_env["max_app"]
    max_client: MaxApiClient = runtime_env["max_client"]
    max_captured: list[dict[str, Any]] = runtime_env["max_captured"]
    max_send_text = runtime_env["max_send_text"]

    tg_uid = 9701
    max_raw = 8701
    max_uid = MAX_ID_OFFSET + max_raw

    async with sessions() as session:
        disc = await session.get(Content, "disclaimer")
        disc.is_visible = True
        disc.text_content = "ДИСКЛЕЙМЕР КОНКУРЕНТНОГО ТЕСТА"
        gcfg = await session.get(BotGeneralConfig, 1)
        gcfg.profile_collect_name = True
        session.add_all([
            User(id=tg_uid, first_name="RaceTG", name=None, gender="male", accepted_disclaimer=False),
            User(id=max_uid, first_name="RaceMAX", name=None, gender="male", accepted_disclaimer=False),
            Topic(id=701, name="Старая АвтоТема 701", system_prompt="OLD_701_PROMPT", start_message="СТАРОЕ_ПРИВЕТСТВИЕ_701", is_active=True, auto_start_dialogue=True),
            Topic(id=702, name="Актуальная Тема 702", system_prompt="ACTIVE_702_PROMPT", start_message="АКТУАЛЬНОЕ_ПРИВЕТСТВИЕ_702", is_active=True, auto_start_dialogue=False),
        ])
        await session.commit()

    # --- Part A: Barrier inside manual `run_user_transaction` while AI turn tries to commit switch ---
    async with sessions() as session:
        tg_snap = await capture_ai_turn_scope_snapshot(session, user_id=tg_uid)
        mx_snap = await capture_ai_turn_scope_snapshot(session, user_id=max_uid)

    manual_in_tx = asyncio.Event()
    release_manual_tx = asyncio.Event()
    orig_max_switch_in_session = max_topics.perform_max_topic_switch_in_session

    async def _gated_max_switch_in_session(session, user, topic_id):
        res = await orig_max_switch_in_session(session, user, topic_id)
        if topic_id == 702:
            manual_in_tx.set()
            await release_manual_tx.wait()
        return res

    monkeypatch.setattr(max_topics, "perform_max_topic_switch_in_session", _gated_max_switch_in_session)

    manual_task = asyncio.create_task(max_topics.select_topic(max_client, max_raw, max_uid, 702, states=max_app.states))
    await manual_in_tx.wait()

    # Launch concurrent AI commit while manual transaction holds `run_user_transaction` lock!
    ai_commit_task = asyncio.create_task(
        max_common._commit_max_ai_turn_and_prepare_switch(
            user_id=max_uid,
            turn_snapshot=mx_snap,
            assistant_text="Попытка устаревшего перехода в 701",
            directive=TopicSwitchDirective("topic", 701, "[SWITCH_TOPIC: 701]"),
            auto_nav_chain=AutoNavigationChain.from_user_turn(None),
            chat_id=max_raw,
        )
    )
    release_manual_tx.set()
    _, ai_commit_outcome = await asyncio.gather(manual_task, ai_commit_task)
    monkeypatch.setattr(max_topics, "perform_max_topic_switch_in_session", orig_max_switch_in_session)

    assert ai_commit_outcome.scope_current is False
    async with sessions() as session:
        assert (await session.get(User, max_uid)).current_topic_id == 702

    # Barrier inside Telegram manual `run_user_transaction` while AI turn tries to commit switch
    tg_manual_in_tx = asyncio.Event()
    tg_release_manual_tx = asyncio.Event()
    orig_tg_switch_in_session = handlers._perform_telegram_topic_switch_in_session

    async def _gated_tg_switch_in_session(session, user, uid, topic_id, **kw):
        res = await orig_tg_switch_in_session(session, user, uid, topic_id, **kw)
        if uid == tg_uid and topic_id == 702:
            tg_manual_in_tx.set()
            await tg_release_manual_tx.wait()
        return res

    monkeypatch.setattr(handlers, "_perform_telegram_topic_switch_in_session", _gated_tg_switch_in_session)
    tg_manual_task = asyncio.create_task(handlers._perform_telegram_topic_switch(tg_uid, 702))
    await tg_manual_in_tx.wait()
    tg_ai_commit_task = asyncio.create_task(
        handlers._commit_telegram_turn_and_prepare_switch(
            user_id=tg_uid,
            turn_snapshot=tg_snap,
            pending_user_message=None,
            assistant_content="Попытка устаревшего перехода TG в 701",
            assistant_ai_context=None,
            drawn_cards_info=None,
            directive=TopicSwitchDirective("topic", 701, "[SWITCH_TOPIC: 701]"),
            auto_nav_chain=AutoNavigationChain.from_user_turn(None),
            chat_id=tg_uid,
        )
    )
    tg_release_manual_tx.set()
    _, tg_ai_commit_outcome = await asyncio.gather(tg_manual_task, tg_ai_commit_task)
    monkeypatch.setattr(handlers, "_perform_telegram_topic_switch_in_session", orig_tg_switch_in_session)

    assert tg_ai_commit_outcome.scope_current is False
    async with sessions() as session:
        assert (await session.get(User, tg_uid)).current_topic_id == 702

    # --- Part B: Race between switch commit to 701 (auto_start=True, missing name & disclaimer!) and entry completion ---
    # 1) Telegram: commit switch to 701, then BEFORE `_complete_telegram_topic_entry` runs, user switches to 702!
    stale_tg_switch = await handlers._perform_telegram_topic_switch(tg_uid, 701)
    assert stale_tg_switch.status == "switched"

    # Now user sets name/disclaimer=True only AFTER we test that stale 701 entry does NOT prompt or overwrite FSM!
    tg_fsm = dp.fsm.get_context(bot=bot, chat_id=tg_uid, user_id=tg_uid)
    await tg_fsm.set_state("custom:keep_me")
    await tg_fsm.update_data(sentinel="untouched_tg")

    fresh_tg_switch = await handlers._perform_telegram_topic_switch(tg_uid, 702)
    assert fresh_tg_switch.status == "switched"

    # Complete fresh 702 first (wait: profile_collect_name=True would prompt on 702 if name is None, so turn off profile_collect_name for 702, then turn it ON to prove stale 701 STILL does nothing!)
    async with sessions() as session:
        (await session.get(BotGeneralConfig, 1)).profile_collect_name = False
        await session.commit()
    await handlers._complete_telegram_topic_entry(tg_uid, tg_uid, fresh_tg_switch, bot, tg_fsm)
    await tg_fsm.set_state("custom:keep_me")
    await tg_fsm.update_data(sentinel="untouched_tg")

    # Turn `profile_collect_name=True` back ON and execute STALE 701 entry completion!
    async with sessions() as session:
        (await session.get(BotGeneralConfig, 1)).profile_collect_name = True
        await session.commit()

    before_stale_tg = len(tg_session.calls)
    llm.requests.clear()
    await handlers._complete_telegram_topic_entry(tg_uid, tg_uid, stale_tg_switch, bot, tg_fsm)
    await _drain_all_telegram_tasks()

    assert tg_session.calls[before_stale_tg:] == [], "Stale Telegram entry must emit ZERO API calls!"
    assert await tg_fsm.get_state() == "custom:keep_me"
    assert (await tg_fsm.get_data()).get("sentinel") == "untouched_tg"
    assert llm.requests == []

    # 2) MAX: commit switch to 701, then switch to 702, set custom MaxState, then run stale `complete_max_topic_entry`!
    async with sessions() as session:
        u_mx = await session.get(User, max_uid)
        stale_mx_switch = await max_topics.perform_max_topic_switch_in_session(session, u_mx, 701)
        await session.commit()
    assert stale_mx_switch.status == "switched"

    await max_topics.select_topic(max_client, max_raw, max_uid, 702, states=max_app.states)
    await max_app.states.set(max_uid, max_raw, "custom_max_state", {"sentinel": "untouched_max"})

    before_stale_mx = len(max_captured)
    llm.requests.clear()
    await max_topics.complete_max_topic_entry(max_client, max_raw, max_uid, stale_mx_switch, states=max_app.states)
    await _drain_all_max_tasks(max_app)

    assert max_captured[before_stale_mx:] == [], "Stale MAX entry must emit ZERO API calls!"
    mx_state_now = await max_app.states.get(max_uid)
    assert mx_state_now is not None and mx_state_now.state == "custom_max_state"
    assert mx_state_now.data.get("sentinel") == "untouched_max"
    assert llm.requests == []

    # Complete user profile/disclaimer and verify next real dialogue turn uses ACTIVE_702_PROMPT in both TG & MAX!
    await tg_fsm.clear()
    await max_app.states.clear(max_uid)
    async with sessions() as session:
        (await session.get(BotGeneralConfig, 1)).profile_collect_name = False
        (await session.get(Content, "disclaimer")).is_visible = False
        for uid_x in (tg_uid, max_uid):
            ux = await session.get(User, uid_x)
            ux.name = "ReadyUser"
            ux.accepted_disclaimer = True
        await session.commit()

    llm.queue("Ответ в актуальной теме 702 TG.")
    await tg_send_text(tg_uid, "Проверка диалога TG")
    assert "ACTIVE_702_PROMPT" in _system_prompt_of(llm.requests[-1])

    llm.queue("Ответ в актуальной теме 702 MAX.")
    await max_send_text(max_raw, "Проверка диалога MAX")
    assert "ACTIVE_702_PROMPT" in _system_prompt_of(llm.requests[-1])


@pytest.mark.postgres_integration
@pytest.mark.asyncio
async def test_concurrent_switch_serialization_and_fencing_real_postgresql(monkeypatch):
    """Section 4 proof on REAL PostgreSQL (`SELECT ... FOR UPDATE` under `READ COMMITTED`, deterministic barriers):
    1) Proves row-level `FOR UPDATE` serialization between snapshot check & switch commit in MAX and Telegram:
       when a manual switch holds the user transaction on PostgreSQL, a concurrent AI switch commit blocks on
       `FOR UPDATE`, observes the newly committed `system_event` epoch once unblocked, and aborts fail-closed!
    2) Proves stale durable `PendingTopicNavigation` entry completion after a concurrent switch on PostgreSQL
       marks the navigation `superseded` and emits zero stale welcomes, zero FSM/`MaxState` writes, and zero AI calls!
    """
    from sqlalchemy import text as sql_text
    from sqlalchemy.ext.asyncio import AsyncSession
    import topic_navigation_recovery as tnr
    from database import PendingTopicNavigation
    from system_events import capture_ai_turn_scope_snapshot

    pg_url = os.environ.get("POSTGRES_TEST_DATABASE_URL") or "postgresql+asyncpg://localhost/test_tgpsychobot_switch_topic"
    try:
        engine = create_async_engine(pg_url, echo=False)
        async with engine.begin() as conn:
            curr_db = (await conn.execute(sql_text("SELECT current_database()"))).scalar()
            if not curr_db or not curr_db.startswith("test_"):
                await engine.dispose()
                pytest.skip(f"SAFETY ABORT: PostgreSQL database {curr_db} does not start with 'test_'")
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(StorageBase.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)
            await conn.run_sync(StorageBase.metadata.create_all)
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database not available ({pg_url}): {exc}")

    _reset_global_runtime_state()
    pg_sessions = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    for mod in list(sys.modules.values()):
        if mod is not None and hasattr(mod, "async_session_maker"):
            monkeypatch.setattr(mod, "async_session_maker", pg_sessions)

    tg_uid = 9751
    max_raw = 8751
    max_uid = MAX_ID_OFFSET + max_raw

    try:
        async with pg_sessions() as session:
            session.add_all([
                AIConfig(id=1, provider="OpenRouter", memory_mode=MEMORY_MODE_TOPIC),
                BotGeneralConfig(id=1, profile_collect_name=False, profile_collect_gender=False, profile_collect_age=False),
                SubscriptionConfig(id=1, subscriptions_enabled=False, topics_enabled=True),
                User(id=tg_uid, first_name="PgTG", name="PgTG", gender="male", accepted_disclaimer=True),
                User(id=max_uid, first_name="PgMAX", name="PgMAX", gender="male", accepted_disclaimer=True),
                Topic(id=751, name="PG Тема 751", system_prompt="PG_751", start_message="PG_WELCOME_751", is_active=True, auto_start_dialogue=True),
                Topic(id=752, name="PG Тема 752", system_prompt="PG_752", start_message="PG_WELCOME_752", is_active=True, auto_start_dialogue=False),
            ])
            await session.commit()

        async with pg_sessions() as session:
            mx_snap = await capture_ai_turn_scope_snapshot(session, user_id=max_uid)
            tg_snap = await capture_ai_turn_scope_snapshot(session, user_id=tg_uid)
            assert mx_snap.last_system_event_id == 0
            assert tg_snap.last_system_event_id == 0

        # --- 1. Real PostgreSQL FOR UPDATE barrier race on MAX ---
        max_captured: list[dict[str, Any]] = []

        async def _pg_max_req(method: str, path: str, *, params=None, json_data=None, expected_status=200):
            max_captured.append({"method": method, "path": path, "body": json_data or {}})
            return {"message": {"body": {"mid": f"pg-mid-{len(max_captured)}"}}}

        pg_max_client = MaxApiClient(token="pg-max-token", base_url="http://max.pg.local")
        pg_max_client._request = _pg_max_req

        tx1_locked = asyncio.Event()
        tx2_attempted = asyncio.Event()
        release_tx1 = asyncio.Event()
        orig_mx_in_sess = max_topics.perform_max_topic_switch_in_session

        async def _locked_manual_switch(session, user, topic_id):
            res = await orig_mx_in_sess(session, user, topic_id)
            if topic_id == 752:
                tx1_locked.set()
                await tx2_attempted.wait()
                await release_tx1.wait()
            return res

        monkeypatch.setattr(max_topics, "perform_max_topic_switch_in_session", _locked_manual_switch)

        t_manual = asyncio.create_task(max_topics.select_topic(pg_max_client, max_raw, max_uid, 752))
        await tx1_locked.wait()

        # Simulate a separate OS worker process (no shared in-memory `_user_tx_locks`) hitting PostgreSQL concurrently
        import event_service

        event_service._user_tx_locks.pop(max_uid, None)

        # Start concurrent AI commit on separate PostgreSQL connection; signal once scheduled
        async def _run_concurrent_ai_commit():
            tx2_attempted.set()
            return await max_common._commit_max_ai_turn_and_prepare_switch(
                user_id=max_uid,
                turn_snapshot=mx_snap,
                assistant_text="Конкурентный переход PG",
                directive=TopicSwitchDirective("topic", 751, "[SWITCH_TOPIC: 751]"),
                auto_nav_chain=AutoNavigationChain.from_user_turn(None),
                chat_id=max_raw,
            )

        t_ai = asyncio.create_task(_run_concurrent_ai_commit())
        await tx2_attempted.wait()
        # Deterministically observe PostgreSQL row-level Lock wait (`SELECT ... FOR UPDATE`) before releasing tx1
        pg_lock_observed = False
        for _ in range(200):
            async with pg_sessions() as obs_session:
                waiting_cnt = (
                    await obs_session.execute(
                        sql_text(
                            "SELECT count(*) FROM pg_stat_activity "
                            "WHERE datname = current_database() AND wait_event_type = 'Lock'"
                        )
                    )
                ).scalar() or 0
            if int(waiting_cnt) >= 1:
                pg_lock_observed = True
                break
            await asyncio.sleep(0)
        assert pg_lock_observed is True
        release_tx1.set()
        _, ai_res = await asyncio.gather(t_manual, t_ai)
        monkeypatch.setattr(max_topics, "perform_max_topic_switch_in_session", orig_mx_in_sess)

        assert ai_res.scope_current is False
        async with pg_sessions() as session:
            assert (await session.get(User, max_uid)).current_topic_id == 752

        # --- 2. Real PostgreSQL stale durable entry completion race on Telegram ---
        tg_commit = await handlers._commit_telegram_turn_and_prepare_switch(
            user_id=tg_uid,
            turn_snapshot=tg_snap,
            pending_user_message=("Привет PG", None),
            assistant_content="Перевожу в 751",
            assistant_ai_context="Перевожу в 751",
            drawn_cards_info=None,
            directive=TopicSwitchDirective("topic", 751, "[SWITCH_TOPIC: 751]"),
            auto_nav_chain=AutoNavigationChain.from_user_turn(None),
        )
        assert tg_commit.pending_navigation is not None

        # Apply Phase 1 (`intent_saved -> switched` to 751), then pause before Phase 2 welcome while manual switch to 752 commits!
        switched_751 = asyncio.Event()
        release_stale_751 = asyncio.Event()
        orig_verify = tnr.verify_navigation_entry_current

        async def _barrier_verify(*args, **kwargs):
            switched_751.set()
            await release_stale_751.wait()
            return await orig_verify(*args, **kwargs)

        monkeypatch.setattr(handlers, "verify_navigation_entry_current", _barrier_verify)
        pg_tg_sess = ValidatingTelegramSession()
        pg_bot = Bot(token="123456:TEST_BOT_TOKEN", session=pg_tg_sess)

        drive_task = asyncio.create_task(
            handlers._drive_telegram_pending_navigation(tg_commit.pending_navigation, pg_bot, in_ai_turn=True)
        )
        await switched_751.wait()

        # Manual switch to 752 commits on PostgreSQL while 751 entry is paused!
        manual_pg_res = await handlers._perform_telegram_topic_switch(tg_uid, 752)
        assert manual_pg_res.status == "switched"
        await handlers._complete_telegram_topic_entry(tg_uid, tg_uid, manual_pg_res, pg_bot, None)
        calls_after_752 = len(pg_tg_sess.calls)

        release_stale_751.set()
        await drive_task
        monkeypatch.setattr(handlers, "verify_navigation_entry_current", orig_verify)

        # Zero calls emitted by stale 751 completion, and DB row marked `superseded`!
        assert pg_tg_sess.calls[calls_after_752:] == []
        async with pg_sessions() as session:
            assert (await session.get(User, tg_uid)).current_topic_id == 752
            pg_nav = await session.get(PendingTopicNavigation, tg_commit.pending_navigation.id)
            assert pg_nav.status == tnr.NAV_STATUS_SUPERSEDED
        await pg_bot.session.close()
    finally:
        _reset_global_runtime_state()
        await engine.dispose()


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_exhaustive_visible_button_admin_ui_journeys_tg_and_max(runtime_env):
    """Section 5 proof — 100% visible-button coverage on affected Telegram & MAX screens:
    - Uses ONLY dynamically rendered keyboards from real screen responses (zero pre-hardcoded callback jumps).
    - Asserts exact visible button inventories so adding any unhandled button or breaking a parent contract fails CI.
    - Exercises ON/OFF toggle, reopen, exact immediate parent `Back`, Topic Editor, Topic Prompt Editor
      (both direct edit & via prompt card in MAX!), `Save`, `Cancel`, pagination, plain `/start` under ON & OFF,
      special deep links, and subsequent real AI payload system prompt verification.
    """
    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    dp: Dispatcher = runtime_env["dp"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    tg_send_text = runtime_env["tg_send_text"]
    tg_click = runtime_env["tg_click"]
    max_app: MaxBotApplication = runtime_env["max_app"]
    max_send_text = runtime_env["max_send_text"]
    max_click = runtime_env["max_click"]

    tg_admin = 9801
    tg_user = 7801
    max_admin_raw = 8801
    max_user_raw = 6801
    max_admin_uid = MAX_ID_OFFSET + max_admin_raw
    max_user_uid = MAX_ID_OFFSET + max_user_raw

    from database import KnowledgeBase
    from aiogram.types import Document

    async with sessions() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.memory_mode = MEMORY_MODE_RESET
        gcfg_init = await session.get(BotGeneralConfig, 1)
        gcfg_init.telegram_enabled_languages = json.dumps(["ru"])
        session.add_all([
            User(id=tg_admin, first_name="TgAdm", name="TgAdm", is_admin=True, accepted_disclaimer=True),
            User(id=tg_user, first_name="TgUsr", name="TgUsr", gender="male", accepted_disclaimer=True),
            User(id=max_admin_uid, first_name="MxAdm", name="MxAdm", is_admin=True, accepted_disclaimer=True),
            User(id=max_user_uid, first_name="MxUsr", name="MxUsr", gender="male", accepted_disclaimer=True),
            DBTestConfig(id=1, is_enabled=True),
            DBTestQuestion(id=1, text="Вопрос UI теста?", category="base", sort_order=1),
            EventScenario(
                id=9,
                code="ui_event_live",
                event_type="webinar",
                title="UI Вебинар",
                starts_at=datetime.utcnow() + timedelta(days=3),
                duration_minutes=45,
                link="https://example.test/ui",
                is_active=True,
            ),
        ])
        for kb_i in range(1, 13):
            session.add(
                KnowledgeBase(
                    id=900 + kb_i,
                    filename=f"ui_kb_{kb_i:02d}.txt",
                    indexed_content=f"KB_{kb_i}",
                    use_in_general_mode=False,
                )
            )
        # Seed `2 * PAGE_SIZE + 1` topics (31 topics -> 3 pages: 15 + 15 + 1) to test 3-page pagination boundaries & last-page clamp!
        total_topics = 2 * handlers.PAGE_SIZE + 1
        for idx in range(total_topics):
            tid = 801 + idx
            session.add(
                Topic(
                    id=tid,
                    name=f"UI Тема {tid}",
                    sort_order=idx,
                    system_prompt=f"ORIG_UI_PROMPT_{tid}",
                    start_message=f"Приветствие UI {tid}",
                    is_active=True,
                    show_in_list=True,
                )
            )
        await session.commit()
    target_tid = 801 + handlers.PAGE_SIZE  # Guaranteed on Page 2 (`Стр. 2/3` -> `Стр. 2/2`)!
    page3_sole_tid = 801 + 2 * handlers.PAGE_SIZE  # Sole topic on Page 3 (`Стр. 3/3`)!

    def _tg_screen(calls: list[TelegramMethod[Any]]):
        return next(c for c in reversed(calls) if isinstance(c, (EditMessageText, SendMessage)) and getattr(c, "reply_markup", None))

    def _tg_anchor(screen_call, chat_id: int) -> Message:
        return Message(
            message_id=getattr(screen_call, "message_id", None) or 501,
            date=datetime.now(timezone.utc),
            chat=Chat(id=chat_id, type=ChatType.PRIVATE),
            text=screen_call.text or "",
            reply_markup=screen_call.reply_markup,
        ).as_(bot)

    def _tg_btn_by_text(screen_call, needle: str) -> InlineKeyboardButton:
        matches = [b for b in _tg_buttons([screen_call]) if needle in (b.text or "")]
        assert matches, f"Button containing {needle!r} not found in {[b.text for b in _tg_buttons([screen_call])]}"
        return matches[0]

    def _max_last_msg(calls: list[dict[str, Any]]) -> dict[str, Any]:
        msgs = [c for c in calls if c["path"] == "/messages"]
        assert msgs, f"No MAX /messages in {calls}"
        return msgs[-1]["body"]

    def _max_btns_of(msg_body: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for att in msg_body.get("attachments") or []:
            if isinstance(att, dict) and att.get("type") == "inline_keyboard":
                for row in att.get("payload", {}).get("buttons", []):
                    out.extend(row)
        return out

    def _max_btn_by_text(msg_body: dict[str, Any], needle: str) -> dict[str, Any]:
        btns = _max_btns_of(msg_body)
        matches = [b for b in btns if needle in (b.get("text") or "")]
        assert matches, f"MAX button containing {needle!r} not found in {[b.get('text') for b in btns]}"
        return matches[0]

    # =========================================================================
    # PART 1: TELEGRAM EXHAUSTIVE VISIBLE-BUTTON JOURNEY
    # =========================================================================
    adm_root = _tg_screen(await tg_send_text(tg_admin, "/admin", is_admin=True, first_name="TgAdm"))
    anchor = _tg_anchor(adm_root, tg_admin)

    # 1. Open General Settings via rendered button on Admin Panel
    gen_open_btn = _tg_btn_by_text(adm_root, "Общие настройки")
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, gen_open_btn.callback_data, first_name="TgAdm"))

    # Assert exact full set of visible buttons on Telegram General Settings!
    expected_tg_general_cbs = {
        "admin_general_toggle_profile_name",
        "admin_general_toggle_profile_gender",
        "admin_general_toggle_profile_age",
        "admin_general_toggle_language_selection",
        "admin_general_toggle_ai_processing_message",
        "admin_general_toggle_addressing_style",
        "admin_general_toggle_reset_topic_on_start",
        "admin_system_messages",
        "admin_main_collections_page_0",
        "admin_language_settings",
        "admin_panel",
    }
    actual_tg_general_cbs = {b.callback_data for b in _tg_buttons([gen_scr])}
    assert actual_tg_general_cbs == expected_tg_general_cbs

    # Exercise every visible button on General Settings (toggling & returning from sub-screens via real Back buttons!)
    for toggle_needle in ("Имя:", "Пол:", "Возраст:", "Обращение:", "Сообщение во время ожидания ответа:"):
        b1 = _tg_btn_by_text(gen_scr, toggle_needle)
        gen_scr = _tg_screen(await tg_click(tg_admin, anchor, b1.callback_data, first_name="TgAdm"))
        # Toggle back to original state
        b2 = _tg_btn_by_text(gen_scr, toggle_needle)
        gen_scr = _tg_screen(await tg_click(tg_admin, anchor, b2.callback_data, first_name="TgAdm"))

    # Clicking `Язык:` when multilingual is OFF returns alert, then stays on General Settings!
    lang_toggle_alert_calls = await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "Язык:").callback_data, first_name="TgAdm")
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in lang_toggle_alert_calls)

    # Subscreen: Системные сообщения -> Back to Общие настройки
    sys_msg_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "Системные сообщения").callback_data, first_name="TgAdm"))
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(sys_msg_scr, "Назад").callback_data, first_name="TgAdm"))
    assert {b.callback_data for b in _tg_buttons([gen_scr])} == expected_tg_general_cbs

    # Subscreen: Медиаколлекции основного диалога -> Back to Общие настройки
    coll_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "Медиаколлекции").callback_data, first_name="TgAdm"))
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(coll_scr, "Назад").callback_data, first_name="TgAdm"))
    assert {b.callback_data for b in _tg_buttons([gen_scr])} == expected_tg_general_cbs

    # Subscreen: Языки -> enable multilingual -> Back -> toggle `Язык:` ON & OFF (verifying DB!) -> disable multilingual -> Back
    lang_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "Языки").callback_data, first_name="TgAdm"))
    lang_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(lang_scr, "Мультиязычность").callback_data, first_name="TgAdm"))
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(lang_scr, "⬅️ Назад").callback_data, first_name="TgAdm"))
    assert {b.callback_data for b in _tg_buttons([gen_scr])} == expected_tg_general_cbs
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "Язык:").callback_data, first_name="TgAdm"))
    async with sessions() as session:
        assert bool((await session.get(BotGeneralConfig, 1)).telegram_language_selection_enabled) is True
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "Язык:").callback_data, first_name="TgAdm"))
    async with sessions() as session:
        assert bool((await session.get(BotGeneralConfig, 1)).telegram_language_selection_enabled) is False
    lang_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "Языки").callback_data, first_name="TgAdm"))
    lang_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(lang_scr, "Мультиязычность").callback_data, first_name="TgAdm"))
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(lang_scr, "⬅️ Назад").callback_data, first_name="TgAdm"))
    assert {b.callback_data for b in _tg_buttons([gen_scr])} == expected_tg_general_cbs

    # Toggle `Возврат в основной диалог по /start` ON -> Back to Admin Panel -> Reopen General Settings -> Confirm ВКЛ
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "Возврат в основной диалог").callback_data, first_name="TgAdm"))
    assert "Возврат в основной диалог по /start: ✅ ВКЛ" in [b.text for b in _tg_buttons([gen_scr])]
    adm_root = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "В админ-панель").callback_data, first_name="TgAdm"))
    gen_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(adm_root, "Общие настройки").callback_data, first_name="TgAdm"))
    assert "Возврат в основной диалог по /start: <b>ВКЛ</b>" in (gen_scr.text or "")
    adm_root = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(gen_scr, "В админ-панель").callback_data, first_name="TgAdm"))

    # 2. Telegram 3-page Topics List pagination boundaries (`1/3 -> 2/3 -> 3/3`), destructive delete clamping `3/3 -> 2/2`,
    #    Topic Editor, Prompt Download bytes, `.txt` upload, `🗑️ Сбросить промпт` DB + runtime fallback AI prompt proof!
    topics_p1 = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(adm_root, "Темы").callback_data, first_name="TgAdm"))
    assert "Стр. 1/3" in (topics_p1.text or "")
    assert not any("⬅️ Назад" == (b.text or "") for b in _tg_buttons([topics_p1]))
    assert any("Далее ➡️" == (b.text or "") for b in _tg_buttons([topics_p1]))

    topics_p2 = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(topics_p1, "Далее ➡️").callback_data, first_name="TgAdm"))
    assert "Стр. 2/3" in (topics_p2.text or "")
    assert any("⬅️ Назад" == (b.text or "") for b in _tg_buttons([topics_p2]))
    assert any("Далее ➡️" == (b.text or "") for b in _tg_buttons([topics_p2]))

    topics_p3 = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(topics_p2, "Далее ➡️").callback_data, first_name="TgAdm"))
    assert "Стр. 3/3" in (topics_p3.text or "")
    assert any("⬅️ Назад" == (b.text or "") for b in _tg_buttons([topics_p3]))
    assert not any("Далее ➡️" == (b.text or "") for b in _tg_buttons([topics_p3]))

    # Open sole topic on Page 3 -> destructive delete -> clamps cleanly to `Стр. 2/2`!
    ed_p3 = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(topics_p3, f"UI Тема {page3_sole_tid}").callback_data, first_name="TgAdm"))
    del_confirm_p3 = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(ed_p3, "🗑️ Удалить тему").callback_data, first_name="TgAdm"))
    topics_p2 = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(del_confirm_p3, "✅ Да, удалить тему").callback_data, first_name="TgAdm"))
    assert "Стр. 2/2" in (topics_p2.text or "")
    async with sessions() as session:
        assert await session.get(Topic, page3_sole_tid) is None

    topics_p1_back = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(topics_p2, "⬅️ Назад").callback_data, first_name="TgAdm"))
    assert "Стр. 1/2" in (topics_p1_back.text or "")
    topics_p2 = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(topics_p1_back, "Далее ➡️").callback_data, first_name="TgAdm"))

    ed_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(topics_p2, f"UI Тема {target_tid}").callback_data, first_name="TgAdm"))
    assert f"<b>ID темы:</b> <code>{target_tid}</code>" in (ed_scr.text or "")
    assert f"<code>[SWITCH_TOPIC: {target_tid}]</code>" in (ed_scr.text or "")
    assert "<code>[SWITCH_TOPIC: MAIN]</code>" in (ed_scr.text or "")

    # Assert exact visible button labels on Telegram Topic Editor!
    expected_tg_topic_editor_labels = {
        "✏️ Название",
        "⚪️ Сделать неактивной",
        "🔓 Только для админов: ВЫКЛ",
        "✅ Показать в меню",
        "❌ Убрать из списка",
        "⏸️ Начинать диалог сразу: ВЫКЛ",
        "📝 Системный промпт",
        "🎲 Случайные фразы",
        "💬 Приветственное сообщение",
        "🔘 Название кнопки действия",
        "📩 Текст кнопки действия",
        "🗑️ Удалить кнопку действия",
        "📎 Привязать файлы БЗ",
        "🎨 Привязать коллекции",
        "⚡ Обработчики событий",
        "💬 Догоняющие сообщения",
        "📊 Статистика этапов",
        "🗑️ Удалить тему",
        "⬅️ К списку тем",
    }
    assert {b.text for b in _tg_buttons([ed_scr])} == expected_tg_topic_editor_labels

    # Open Topic Prompt Editor -> assert exact visible buttons -> Cancel (`⬅️ Назад`) -> FSM cleared!
    pr_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(ed_scr, "Системный промпт").callback_data, first_name="TgAdm"))
    assert {b.text for b in _tg_buttons([pr_scr])} == {"📥 Скачать промпт", "🗑️ Сбросить промпт", "⬅️ Назад"}

    ed_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(pr_scr, "⬅️ Назад").callback_data, first_name="TgAdm"))
    assert f"<b>ID темы:</b> <code>{target_tid}</code>" in (ed_scr.text or "")
    tg_admin_fsm = dp.fsm.get_context(bot=bot, chat_id=tg_admin, user_id=tg_admin)
    assert await tg_admin_fsm.get_state() is None

    # Re-enter Topic Prompt Editor -> verify `📥 Скачать промпт` SendDocument bytes -> upload `.txt` Document -> verify DB!
    pr_scr = _tg_screen(await tg_click(tg_admin, anchor, _tg_btn_by_text(ed_scr, "Системный промпт").callback_data, first_name="TgAdm"))
    dl_calls = await tg_click(tg_admin, anchor, _tg_btn_by_text(pr_scr, "Скачать промпт").callback_data, first_name="TgAdm")
    sent_doc = next(c for c in dl_calls if isinstance(c, SendDocument))
    assert sent_doc.document.data.decode("utf-8") == f"ORIG_UI_PROMPT_{target_tid}"
    assert f"topic_{target_tid}_" in (sent_doc.document.filename or "")

    tg_session.file_contents["prompt_upload_doc_1"] = f"UPLOADED_DOC_PROMPT_{target_tid}".encode("utf-8")
    before_doc_up = len(tg_session.calls)
    await dp.feed_update(
        bot,
        Update(
            update_id=9851,
            message=Message(
                message_id=9851,
                date=datetime.now(timezone.utc),
                chat=Chat(id=tg_admin, type=ChatType.PRIVATE),
                from_user=TgUser(id=tg_admin, is_bot=False, first_name="TgAdm"),
                document=Document(file_id="prompt_upload_doc_1", file_unique_id="pud_1", file_name="prompt.txt"),
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    ed_after_doc = _tg_screen(tg_session.calls[before_doc_up:])
    anchor_after_doc = _tg_anchor(ed_after_doc, tg_admin)
    dl_dir = Path("downloaded_files")
    if dl_dir.exists():
        for f in dl_dir.iterdir():
            f.unlink()
        dl_dir.rmdir()
    async with sessions() as session:
        assert (await session.get(Topic, target_tid)).system_prompt == f"UPLOADED_DOC_PROMPT_{target_tid}"

    # Re-enter Topic Prompt Editor -> click `🗑️ Сбросить промпт` -> prove DB=None, FSM=None, download alerts, and AI uses fallback general prompt!
    pr_scr = _tg_screen(await tg_click(tg_admin, anchor_after_doc, _tg_btn_by_text(ed_after_doc, "Системный промпт").callback_data, first_name="TgAdm"))
    reset_calls = await tg_click(tg_admin, anchor_after_doc, _tg_btn_by_text(pr_scr, "🗑️ Сбросить промпт").callback_data, first_name="TgAdm")
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert and "сброшен" in (c.text or "").lower() for c in reset_calls)
    assert await tg_admin_fsm.get_state() is None
    ed_after_reset = _tg_screen(reset_calls)
    assert _tg_btn_by_text(ed_after_reset, "К списку тем").callback_data == "admin_topics_page_1"
    async with sessions() as session:
        t_reset = await session.get(Topic, target_tid)
        assert t_reset.system_prompt is None and t_reset.system_prompt_updated_at is None

    # Clicking `📥 Скачать промпт` when prompt is None returns alert without SendDocument!
    pr_scr_empty = _tg_screen(await tg_click(tg_admin, anchor_after_doc, _tg_btn_by_text(ed_after_reset, "Системный промпт").callback_data, first_name="TgAdm"))
    empty_dl_calls = await tg_click(tg_admin, anchor_after_doc, _tg_btn_by_text(pr_scr_empty, "Скачать промпт").callback_data, first_name="TgAdm")
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert and "нет собственного промпта" in (c.text or "") for c in empty_dl_calls)
    assert not any(isinstance(c, SendDocument) for c in empty_dl_calls)

    # Real user enters topic while prompt is reset (`None`) -> real AI request falls back to `AIConfig.system_prompt`!
    await tg_send_text(tg_user, f"/start topic_{target_tid}")
    llm.requests.clear()
    llm.queue("Ответ по общему промпту после сброса промпта темы!")
    await tg_send_text(tg_user, "Вопрос в тему со сброшенным промптом")
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
    assert f"UPLOADED_DOC_PROMPT_{target_tid}" not in _system_prompt_of(llm.requests[-1])

    # Now save new custom prompt text in Topic Prompt Editor -> preserves Page 2 (`Стр. 2/2`) -> return to Admin Panel!
    save_calls = await tg_send_text(tg_admin, f"SAVED_TG_UI_PROMPT_{target_tid} с возвратом [SWITCH_TOPIC: MAIN]", is_admin=True, first_name="TgAdm")
    ed_after_save = _tg_screen(save_calls)
    anchor_after_save = _tg_anchor(ed_after_save, tg_admin)
    assert f"<b>ID темы:</b> <code>{target_tid}</code>" in (ed_after_save.text or "")

    list_p2_again = _tg_screen(await tg_click(tg_admin, anchor_after_save, _tg_btn_by_text(ed_after_save, "К списку тем").callback_data, first_name="TgAdm"))
    assert "Стр. 2/2" in (list_p2_again.text or "")
    adm_root = _tg_screen(await tg_click(tg_admin, anchor_after_save, _tg_btn_by_text(list_p2_again, "В админ-панель").callback_data, first_name="TgAdm"))
    assert "Добро пожаловать в админ-панель" in (adm_root.text or "")

    # =========================================================================
    # PART 2: MAX EXHAUSTIVE VISIBLE-BUTTON JOURNEY (ZERO HARDCODED JUMPS!)
    # =========================================================================
    mx_adm_root = _max_last_msg(await max_send_text(max_admin_raw, "/admin"))
    mx_gen_btn = _max_btn_by_text(mx_adm_root, "Общие настройки")
    mx_gen = _max_last_msg(await max_click(max_admin_raw, mx_gen_btn["payload"]))

    # Assert exact visible button set on MAX General Settings!
    expected_mx_general_payloads = {
        "admin_general_toggle_addressing_style",
        "admin_general_toggle_reset_topic_on_start",
        "admin_system_messages",
        "admin_panel",
    }
    assert {b.get("payload") for b in _max_btns_of(mx_gen)} == expected_mx_general_payloads
    assert "Возврат в основной диалог по /start: <b>ВКЛ</b>" in (mx_gen.get("text") or "")

    # Click every visible button on MAX General Settings:
    # 1) Toggle addressing style twice
    mx_gen = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_gen, "Обращение:")["payload"]))
    mx_gen = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_gen, "Обращение:")["payload"]))
    # 2) Open Системные сообщения -> click rendered Back -> returns to General Settings
    mx_sys = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_gen, "Системные сообщения")["payload"]))
    mx_gen = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_sys, "Общие настройки")["payload"]))
    assert {b.get("payload") for b in _max_btns_of(mx_gen)} == expected_mx_general_payloads
    # 3) Toggle `/start` reset OFF -> reopen -> toggle back ON -> Back to Admin Panel!
    mx_gen = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_gen, "Возврат в основной диалог")["payload"]))
    assert "Возврат в основной диалог по /start: <b>ВЫКЛ</b>" in (mx_gen.get("text") or "")
    mx_adm_root = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_gen, "Назад")["payload"]))
    assert "админ-панель MAX" in (mx_adm_root.get("text") or "")
    mx_gen = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_adm_root, "Общие настройки")["payload"]))
    assert "Возврат в основной диалог по /start: <b>ВЫКЛ</b>" in (mx_gen.get("text") or "")
    mx_gen = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_gen, "Возврат в основной диалог")["payload"]))
    assert "Возврат в основной диалог по /start: <b>ВКЛ</b>" in (mx_gen.get("text") or "")
    mx_adm_root = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_gen, "Назад")["payload"]))

    # 4) MAX Admin Panel -> Topics List (execute ALL list buttons!) -> Topic Editor (execute ALL 14 buttons!) -> Prompt Card (execute ALL 3 buttons!)
    mx_topics_list = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_adm_root, "Темы")["payload"]))

    # Execute MAX Topics List controls: toggle enabled, toggle position, rename button (Cancel + Save), create topic (Cancel + Save -> Delete)!
    mx_topics_list = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "Темы диалогов:")["payload"]))
    async with sessions() as session:
        assert bool((await session.get(SubscriptionConfig, 1)).topics_enabled) is False
    mx_topics_list = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "Темы диалогов:")["payload"]))
    async with sessions() as session:
        assert bool((await session.get(SubscriptionConfig, 1)).topics_enabled) is True

    mx_topics_list = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "Кнопка тем:")["payload"]))
    async with sessions() as session:
        assert bool((await session.get(SubscriptionConfig, 1)).topics_btn_on_top) is True
    mx_topics_list = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "Кнопка тем:")["payload"]))
    async with sessions() as session:
        assert bool((await session.get(SubscriptionConfig, 1)).topics_btn_on_top) is False

    mx_btn_name_in = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "Название:")["payload"]))
    mx_topics_list = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_btn_name_in, "⬅️ Отмена")["payload"]))
    assert await max_app.states.get(max_admin_uid) is None
    await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "Название:")["payload"])
    mx_topics_list = _max_last_msg(await max_send_text(max_admin_raw, "Темы MAX"))
    async with sessions() as session:
        assert (await session.get(SubscriptionConfig, 1)).topics_btn_name == "Темы MAX"

    mx_create_in = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "➕ Создать тему")["payload"]))
    mx_topics_list = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_create_in, "⬅️ Отмена")["payload"]))
    assert await max_app.states.get(max_admin_uid) is None
    await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "➕ Создать тему")["payload"])
    mx_temp_ed = _max_last_msg(await max_send_text(max_admin_raw, "MAX Временная Тема"))
    async with sessions() as session:
        temp_topic = await session.scalar(select(Topic).where(Topic.name == "MAX Временная Тема"))
        assert temp_topic is not None
        temp_tid = temp_topic.id
    # Destructive action on MAX Topic Editor: `🗑️ Удалить тему` deletes from DB and returns to Topics List!
    mx_topics_list = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_temp_ed, "🗑️ Удалить тему")["payload"]))
    async with sessions() as session:
        assert await session.get(Topic, temp_tid) is None

    mx_ed = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, f"UI Тема {target_tid}")["payload"]))
    assert f"<b>ID темы:</b> <code>{target_tid}</code>" in (mx_ed.get("text") or "")
    assert f"<code>[SWITCH_TOPIC: {target_tid}]</code>" in (mx_ed.get("text") or "")
    assert "<code>[SWITCH_TOPIC: MAIN]</code>" in (mx_ed.get("text") or "")

    expected_mx_editor_texts = {
        "✏️ Название",
        "🔗 Открыть тему",
        "📝 Системный промпт",
        "✏️ Изменить системный промпт",
        "💬 Приветственное сообщение",
        "⚪️ Сделать неактивной",
        "🔓 Только для админов: ВЫКЛ",
        "✅ Показать в меню",
        "❌ Убрать из списка",
        "⏸️ Начинать диалог сразу: ВЫКЛ",
        "📚 База знаний темы",
        "🖼️ Медиатека",
        "🗑️ Удалить тему",
        "⬅️ К темам",
    }
    assert {b.get("text") for b in _max_btns_of(mx_ed)} == expected_mx_editor_texts
    mx_link_btn = _max_btn_by_text(mx_ed, "🔗 Открыть тему")
    assert mx_link_btn.get("type") == "link" and mx_link_btn.get("url") == f"https://max.ru/psychobot_max?start=topic_{target_tid}"

    executed_mx_editor_payloads: set[str] = {f"admin_topic_delete_{target_tid}"}  # Destructive delete verified above on `temp_tid`

    async def _press_mx_ed(needle: str) -> dict[str, Any]:
        btn = _max_btn_by_text(mx_ed, needle)
        executed_mx_editor_payloads.add(btn["payload"])
        return _max_last_msg(await max_click(max_admin_raw, btn["payload"]))

    # Name: Cancel + Save
    mx_name_in = await _press_mx_ed("✏️ Название")
    mx_ed = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_name_in, "⬅️ Отмена")["payload"]))
    assert await max_app.states.get(max_admin_uid) is None
    await _press_mx_ed("✏️ Название")
    mx_ed = _max_last_msg(await max_send_text(max_admin_raw, f"UI Тема {target_tid} MAX"))
    async with sessions() as session:
        assert (await session.get(Topic, target_tid)).name == f"UI Тема {target_tid} MAX"

    # Intro: Cancel + Save
    mx_intro_in = await _press_mx_ed("💬 Приветственное сообщение")
    mx_ed = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_intro_in, "⬅️ Отмена")["payload"]))
    assert await max_app.states.get(max_admin_uid) is None
    await _press_mx_ed("💬 Приветственное сообщение")
    mx_ed = _max_last_msg(await max_send_text(max_admin_raw, f"Приветствие MAX {target_tid}"))
    async with sessions() as session:
        assert (await session.get(Topic, target_tid)).start_message == f"Приветствие MAX {target_tid}"

    # All 5 toggles on MAX Topic Editor (mutate DB & toggle back to active/accessible state!)
    for toggle_needle, attr_name, flipped_val in (
        ("Сделать неактивной", "is_active", False),
        ("Только для админов:", "admin_only", True),
        ("Показать в меню", "show_in_main_menu", True),
        ("Убрать из списка", "show_in_list", False),
        ("Начинать диалог сразу:", "auto_start_dialogue", True),
    ):
        mx_ed = await _press_mx_ed(toggle_needle)
        async with sessions() as session:
            assert bool(getattr(await session.get(Topic, target_tid), attr_name)) is flipped_val
    for restore_needle in ("Сделать активной", "Только для админов:", "Убрать из меню", "Показать в списке", "Начинать диалог сразу:"):
        mx_ed = await _press_mx_ed(restore_needle)

    # KB assignment subscreen with pagination (`1/2 -> ➡️ 2/2 -> ⬅️ 1/2`), toggle KB file ON & OFF (verifying DB!), Back to Topic Editor!
    from sqlalchemy.orm import selectinload as _sil

    mx_kb_p1 = await _press_mx_ed("📚 База знаний темы")
    mx_kb_p2 = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_kb_p1, "➡️")["payload"]))
    mx_kb_p1 = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_kb_p2, "⬅️")["payload"]))
    mx_kb_p1 = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_kb_p1, "ui_kb_01.txt")["payload"]))
    async with sessions() as session:
        t_kb_on = await session.get(Topic, target_tid, options=[_sil(Topic.knowledge_base_files)])
        assert [kb_item.filename for kb_item in t_kb_on.knowledge_base_files] == ["ui_kb_01.txt"]
    mx_kb_p1 = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_kb_p1, "ui_kb_01.txt")["payload"]))
    async with sessions() as session:
        t_kb_off = await session.get(Topic, target_tid, options=[_sil(Topic.knowledge_base_files)])
        assert t_kb_off.knowledge_base_files == []
    mx_ed = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_kb_p1, "К теме")["payload"]))

    # Media library subscreen -> Back to Topic Editor!
    mx_media = await _press_mx_ed("🖼️ Медиатека")
    mx_ed = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_media, "К теме")["payload"]))

    # Flow A: Topic Editor -> `✏️ Изменить системный промпт` -> `⬅️ Отмена` returns directly to Topic Editor!
    mx_pr_in_a = await _press_mx_ed("✏️ Изменить системный промпт")
    assert [b.get("text") for b in _max_btns_of(mx_pr_in_a)] == ["⬅️ Отмена"]
    mx_ed = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_pr_in_a, "⬅️ Отмена")["payload"]))

    # Flow A Save: Topic Editor -> `✏️ Изменить системный промпт` -> send text -> returns to Topic Editor!
    await _press_mx_ed("✏️ Изменить системный промпт")
    mx_ed = _max_last_msg(await max_send_text(max_admin_raw, f"MAX_EDITOR_SAVED_PROMPT_{target_tid}"))

    # Flow B: Topic Editor -> `📝 Системный промпт` -> assert exact 3 buttons -> `✏️ Изменить` -> `⬅️ Отмена` returns to Prompt Card!
    mx_pr_card = await _press_mx_ed("📝 Системный промпт")
    assert {b.get("text") for b in _max_btns_of(mx_pr_card)} == {"✏️ Изменить", "📥 Скачать", "⬅️ Назад"}
    assert f"MAX_EDITOR_SAVED_PROMPT_{target_tid}" in (mx_pr_card.get("text") or "")

    mx_pr_in_b = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_pr_card, "✏️ Изменить")["payload"]))
    mx_pr_card = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_pr_in_b, "⬅️ Отмена")["payload"]))
    assert {b.get("text") for b in _max_btns_of(mx_pr_card)} == {"✏️ Изменить", "📥 Скачать", "⬅️ Назад"}

    # Flow B Save: Prompt Card -> `✏️ Изменить` -> send text -> returns to Prompt Card -> `📥 Скачать` (verify bytes!) -> `⬅️ Назад` -> `⬅️ К темам` -> `⬅️ В админ-панель`!
    await max_click(max_admin_raw, _max_btn_by_text(mx_pr_card, "✏️ Изменить")["payload"])
    mx_pr_card = _max_last_msg(await max_send_text(max_admin_raw, f"FINAL_SHARED_UI_PROMPT_{target_tid}"))
    assert {b.get("text") for b in _max_btns_of(mx_pr_card)} == {"✏️ Изменить", "📥 Скачать", "⬅️ Назад"}
    assert f"FINAL_SHARED_UI_PROMPT_{target_tid}" in (mx_pr_card.get("text") or "")

    dl_mx_calls = await max_click(max_admin_raw, _max_btn_by_text(mx_pr_card, "📥 Скачать")["payload"])
    assert any(f"topic_{target_tid}_system_prompt.txt" in str(c.get("body")) for c in dl_mx_calls)

    mx_ed = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_pr_card, "⬅️ Назад")["payload"]))
    mx_topics_list = await _press_mx_ed("⬅️ К темам")
    expected_all_mx_ed_cb_payloads = {b["payload"] for b in _max_btns_of(mx_ed) if b.get("type") == "callback"}
    assert executed_mx_editor_payloads == expected_all_mx_ed_cb_payloads, (
        f"Unexecuted MAX Topic Editor buttons: {expected_all_mx_ed_cb_payloads - executed_mx_editor_payloads}"
    )
    mx_adm_root = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_topics_list, "⬅️ В админ-панель")["payload"]))
    assert "админ-панель MAX" in (mx_adm_root.get("text") or "")

    # =========================================================================
    # PART 3: RUNTIME `/start` (ON vs OFF), DEEP LINKS, & AI SYSTEM PROMPT PROOF
    # =========================================================================
    # Enter target topic via `/start topic_<id>` in TG & MAX and verify saved prompt is sent to AI!
    await tg_send_text(tg_user, f"/start topic_{target_tid}")
    await max_send_text(max_user_raw, f"/start topic_{target_tid}")

    llm.requests.clear()
    llm.queue("Ответ в обновлённой теме TG.")
    await tg_send_text(tg_user, "Проверка нового промпта TG")
    assert f"FINAL_SHARED_UI_PROMPT_{target_tid}" in _system_prompt_of(llm.requests[-1])

    llm.queue("Ответ в обновлённой теме MAX.")
    await max_send_text(max_user_raw, "Проверка нового промпта MAX")
    assert f"FINAL_SHARED_UI_PROMPT_{target_tid}" in _system_prompt_of(llm.requests[-1])

    # Deep links in MAX & TG while setting is ON keep priority and do NOT reset topic to main!
    await max_send_text(max_user_raw, "/start about_me")
    await max_send_text(max_user_raw, "/start ui_event_live")
    await tg_send_text(tg_user, "/start sub")
    async with sessions() as session:
        assert (await session.get(User, tg_user)).current_topic_id == target_tid
        assert (await session.get(User, max_user_uid)).current_topic_id == target_tid

    # Plain `/start` while ON returns both TG & MAX users to main with 0 AI calls, and next AI payload uses MAIN prompt!
    llm.requests.clear()
    await tg_send_text(tg_user, "/start")
    await max_send_text(max_user_raw, "/start")
    assert llm.requests == []

    llm.queue("Основной промпт TG после /start.")
    await tg_send_text(tg_user, "Кто сейчас отвечает TG?")
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    llm.queue("Основной промпт MAX после /start.")
    await max_send_text(max_user_raw, "Кто сейчас отвечает MAX?")
    assert "MAIN_DISPATCHER_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    # Re-enter topic, toggle OFF via rendered MAX General Settings button, verify plain `/start` preserves topic in both TG & MAX!
    await tg_send_text(tg_user, f"/start topic_{target_tid}")
    await max_send_text(max_user_raw, f"/start topic_{target_tid}")

    mx_gen = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_adm_root, "Общие настройки")["payload"]))
    mx_gen = _max_last_msg(await max_click(max_admin_raw, _max_btn_by_text(mx_gen, "Возврат в основной диалог")["payload"]))
    assert "Возврат в основной диалог по /start: <b>ВЫКЛ</b>" in (mx_gen.get("text") or "")

    await tg_send_text(tg_user, "/start")
    await max_send_text(max_user_raw, "/start")
    llm.queue("Остаёмся в теме TG при ВЫКЛ.")
    await tg_send_text(tg_user, "Проверка ВЫКЛ TG")
    assert f"FINAL_SHARED_UI_PROMPT_{target_tid}" in _system_prompt_of(llm.requests[-1])
    llm.queue("Остаёмся в теме MAX при ВЫКЛ.")
    await max_send_text(max_user_raw, "Проверка ВЫКЛ MAX")
    assert f"FINAL_SHARED_UI_PROMPT_{target_tid}" in _system_prompt_of(llm.requests[-1])


@pytest.mark.asyncio
async def test_mass_awaiting_gate_recovery_0_1_20_21_100_mixed_cold_restart_tg_and_max(runtime_env):
    """Final Pre-Acceptance Item 1 proof:
    - Verifies 0, 1, 20, 21, and 100 waiting `awaiting_gate` users under default `limit=20` (no arbitrary huge limit).
    - Mixes 100 Telegram `awaiting_gate` users (across `profile:name`, `profile:age`, `profile:gender`, `disclaimer`),
      25 MAX `awaiting_gate` users (including wiped `MaxState` recovery + persistent `StateStore`),
      22 non-gate unfinished navigations (`intent_saved`, `switched`, `welcome_sent`, `kickoff_queued` > 20!),
      and 6 superseded `awaiting_gate` users.
    - Cold restart with fresh `MemoryStorage()` / `Dispatcher` & fresh `MaxBotApplication`:
      * Rehydrates 100/100 Telegram waiting users and 25/25 MAX waiting users;
      * Does NOT rehydrate any of the 6 superseded users (marks them `superseded` and clears stale `MaxState`);
      * Recovers all 22 non-gate unfinished operations past `limit=20`;
      * Emits ZERO duplicate prompts and ZERO duplicate welcomes for already-prompted gate users;
      * Real post-restart user responses for `name` (#21), `age` (#46), `gender` (#71), and `disclaimer` (#100)
        complete the original navigation and execute the target topic's system prompt!
    """
    import topic_navigation_recovery as tnr
    from database import PendingTopicNavigation
    from handlers import UserStates
    from result_history import record_topic_welcome_shown
    from system_events import record_navigation_system_event

    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    max_client: MaxApiClient = runtime_env["max_client"]
    max_captured: list[dict[str, Any]] = runtime_env["max_captured"]

    async with sessions() as session:
        disc = await session.get(Content, "disclaimer")
        disc.is_visible = True
        disc.text_content = "МАССОВЫЙ ДИСКЛЕЙМЕР ТЕСТА"
        gcfg = await session.get(BotGeneralConfig, 1)
        gcfg.profile_collect_name = True
        gcfg.profile_collect_gender = True
        gcfg.profile_collect_age = True
        session.add_all([
            Topic(
                id=911,
                name="Массовая АвтоТема 911",
                system_prompt="MASS_TOPIC_911_PROMPT_MARKER",
                start_message="ПРИВЕТСТВИЕ_МАССОВОЙ_911",
                is_active=True,
                auto_start_dialogue=True,
            ),
            Topic(
                id=912,
                name="Ручная Тема 912",
                system_prompt="MANUAL_TOPIC_912_PROMPT",
                start_message="ПРИВЕТСТВИЕ_912",
                is_active=True,
                auto_start_dialogue=False,
            ),
        ])
        await session.commit()

    async def _seed_prompted_tg_gate_batch(base_uid: int, count: int) -> list[tuple[int, str]]:
        created: list[tuple[int, str]] = []
        gate_cycle = ("profile:name", "profile:age", "profile:gender", "disclaimer")
        now = datetime.utcnow()
        async with sessions() as session:
            for idx in range(count):
                uid = base_uid + idx
                g_kind = gate_cycle[idx % 4]
                u = User(
                    id=uid,
                    first_name=f"U{uid}",
                    name=(None if g_kind == "profile:name" else f"Name{uid}"),
                    gender=(None if g_kind == "profile:gender" else "female"),
                    age=(None if g_kind == "profile:age" else "30"),
                    accepted_disclaimer=(g_kind != "disclaimer"),
                    current_dialogue_id=2,
                    current_topic_id=911,
                )
                session.add(u)
                await session.flush()
                nav_ev = await record_navigation_system_event(
                    session,
                    user_id=uid,
                    dialogue_id=2,
                    topic_id=911,
                    text='[СИСТЕМНОЕ СООБЩЕНИЕ: Пользователь выбрал тему "Массовая АвтоТема 911"]',
                )
                welcome_needed = g_kind != "disclaimer"
                if not welcome_needed:
                    await record_topic_welcome_shown(session, uid, 2, 911)
                nav_row = PendingTopicNavigation(
                    user_id=uid,
                    platform="telegram",
                    chat_id=uid,
                    origin="ai_turn",
                    target_kind="topic",
                    target_topic_id=911,
                    source_dialogue_id=1,
                    source_topic_id=None,
                    source_system_event_id=0,
                    target_dialogue_id=2,
                    navigation_message_id=nav_ev.id,
                    synthetic_prompt="[СИСТЕМНОЕ СООБЩЕНИЕ: Пользователь вошел в тему]",
                    memory_mode="topic",
                    restored=False,
                    welcome_needed=welcome_needed,
                    kickoff_needed=True,
                    kickoff_kind="first_entry",
                    auto_nav_chain_json=tnr.serialize_auto_nav_chain(AutoNavigationChain.from_user_turn(None)),
                    status=tnr.NAV_STATUS_AWAITING_GATE,
                    gate_kind=g_kind,
                    gate_prompt_send_started_at=now,
                    gate_prompt_sent_at=now,
                    welcome_send_started_at=(None if welcome_needed else now),
                )
                session.add(nav_row)
                created.append((uid, g_kind))
            await session.commit()
        return created

    expected_state_map = {
        "profile:name": UserStates.awaiting_name.state,
        "profile:age": UserStates.awaiting_age.state,
        "profile:gender": UserStates.awaiting_gender.state,
        "disclaimer": UserStates.awaiting_disclaimer_acceptance.state,
    }

    # --- 1. Exact boundary counts: 0, 1, 20, 21 waiting users with default `limit=20` ---
    for step_idx, count in enumerate((0, 1, 20, 21)):
        async with sessions() as session:
            await session.execute(PendingTopicNavigation.__table__.delete())
            await session.commit()
        seeded = await _seed_prompted_tg_gate_batch(20_000 + step_idx * 500, count)
        _reset_global_runtime_state()
        fresh_dp = _boot_fresh_telegram_dispatcher()
        before_calls = len(tg_session.calls)
        await handlers.process_pending_telegram_certificate_continuations(
            bot,
            dispatcher=fresh_dp,
            grace_seconds=0.0,
            limit=20,  # Explicit default limit=20!
            startup=True,
        )
        assert _tg_visible_texts(tg_session.calls[before_calls:]) == []
        for uid, g_kind in seeded:
            ctx = fresh_dp.fsm.get_context(bot=bot, chat_id=uid, user_id=uid)
            assert await ctx.get_state() == expected_state_map[g_kind], f"Failed at count={count}, uid={uid}, gate={g_kind}"

    # --- 2. 100 TG gate users + 25 MAX gate users + 22 active non-gate operations + 6 superseded gate users ---
    async with sessions() as session:
        await session.execute(PendingTopicNavigation.__table__.delete())
        await session.commit()

    # Interleave active non-gate rows BEFORE, BETWEEN, and AFTER the 100 gate rows!
    seeded_100_tg: list[tuple[int, str]] = []
    seeded_100_tg.extend(await _seed_prompted_tg_gate_batch(30_000, 15))

    # Seed 22 active `kickoff_queued` rows (> 20!) so non-gate recovery ALSO crosses `limit=20`!
    active_due_uids: list[int] = []
    now = datetime.utcnow()
    async with sessions() as session:
        for d_idx in range(22):
            duid = 40_000 + d_idx
            active_due_uids.append(duid)
            session.add(
                User(
                    id=duid,
                    first_name=f"Due{duid}",
                    name=f"Due{duid}",
                    gender="male",
                    age="35",
                    accepted_disclaimer=True,
                    current_dialogue_id=2,
                    current_topic_id=911,
                )
            )
            await session.flush()
            d_ev = await record_navigation_system_event(
                session,
                user_id=duid,
                dialogue_id=2,
                topic_id=911,
                text="[СИСТЕМНОЕ СООБЩЕНИЕ: Вход]",
            )
            await record_topic_welcome_shown(session, duid, 2, 911)
            session.add(
                PendingTopicNavigation(
                    user_id=duid,
                    platform="telegram",
                    chat_id=duid,
                    origin="ai_turn",
                    target_kind="topic",
                    target_topic_id=911,
                    source_dialogue_id=1,
                    source_topic_id=None,
                    source_system_event_id=0,
                    target_dialogue_id=2,
                    navigation_message_id=d_ev.id,
                    synthetic_prompt="[СИСТЕМНОЕ СООБЩЕНИЕ: Автостарт]",
                    memory_mode="topic",
                    restored=False,
                    welcome_needed=False,
                    kickoff_needed=True,
                    kickoff_kind="first_entry",
                    auto_nav_chain_json=tnr.serialize_auto_nav_chain(AutoNavigationChain.from_user_turn(None)),
                    status=tnr.NAV_STATUS_KICKOFF_QUEUED,
                    welcome_send_started_at=now,
                )
            )
        await session.commit()

    # Seed 6 superseded gate rows (user already moved to Topic 912 after gate row was created!)
    superseded_tg_uids: list[int] = []
    superseded_mx_uids: list[int] = []
    temp_sup_tg = await _seed_prompted_tg_gate_batch(50_000, 4)
    async with sessions() as session:
        for sup_uid, _ in temp_sup_tg:
            superseded_tg_uids.append(sup_uid)
            u_sup = await session.get(User, sup_uid)
            u_sup.current_topic_id = 912
            await record_navigation_system_event(
                session,
                user_id=sup_uid,
                dialogue_id=2,
                topic_id=912,
                text="[СИСТЕМНОЕ СООБЩЕНИЕ: Ручной уход в 912]",
            )
        await session.commit()

    # Remaining 85 TG gate rows -> total 100 valid TG gate rows!
    seeded_100_tg.extend(await _seed_prompted_tg_gate_batch(30_015, 85))
    assert len(seeded_100_tg) == 100

    # Seed 25 MAX `awaiting_gate` users (> 20!) + 2 superseded MAX `awaiting_gate` users!
    seeded_25_mx: list[tuple[int, int, str]] = []
    pending_mx_states_to_seed: list[tuple[int, int, str, dict[str, Any]]] = []
    mx_state_store = MaxBotApplication(client=max_client).states
    async with sessions() as session:
        for m_idx in range(27):
            m_raw = 60_000 + m_idx
            m_uid = MAX_ID_OFFSET + m_raw
            is_sup = m_idx >= 25
            m_gate = ("profile:name", "profile:gender", "disclaimer")[m_idx % 3]
            session.add(
                User(
                    id=m_uid,
                    first_name=f"Mx{m_raw}",
                    name=(None if m_gate == "profile:name" else f"MxName{m_raw}"),
                    gender=(None if m_gate == "profile:gender" else "male"),
                    accepted_disclaimer=(m_gate != "disclaimer"),
                    current_dialogue_id=2,
                    current_topic_id=(912 if is_sup else 911),
                )
            )
            await session.flush()
            m_ev = await record_navigation_system_event(
                session,
                user_id=m_uid,
                dialogue_id=2,
                topic_id=911,
                text="[СИСТЕМНОЕ СООБЩЕНИЕ: MAX вход 911]",
            )
            m_welcome_needed = m_gate != "disclaimer"
            if not m_welcome_needed:
                await record_topic_welcome_shown(session, m_uid, 2, 911)
            m_nav = PendingTopicNavigation(
                user_id=m_uid,
                platform="max",
                chat_id=m_raw,
                origin="ai_turn",
                target_kind="topic",
                target_topic_id=911,
                source_dialogue_id=1,
                source_topic_id=None,
                source_system_event_id=0,
                target_dialogue_id=2,
                navigation_message_id=m_ev.id,
                synthetic_prompt="[СИСТЕМНОЕ СООБЩЕНИЕ: MAX Автостарт]",
                memory_mode="topic",
                restored=False,
                welcome_needed=m_welcome_needed,
                kickoff_needed=True,
                kickoff_kind="first_entry",
                auto_nav_chain_json=tnr.serialize_auto_nav_chain(AutoNavigationChain.from_user_turn(None)),
                status=tnr.NAV_STATUS_AWAITING_GATE,
                gate_kind=m_gate,
                gate_prompt_send_started_at=now,
                gate_prompt_sent_at=now,
                welcome_send_started_at=(None if m_welcome_needed else now),
            )
            session.add(m_nav)
            await session.flush()
            if is_sup:
                await record_navigation_system_event(
                    session,
                    user_id=m_uid,
                    dialogue_id=2,
                    topic_id=912,
                    text="[СИСТЕМНОЕ СООБЩЕНИЕ: MAX уход в 912]",
                )
                superseded_mx_uids.append(m_uid)
                # Pre-populate a stale MaxState pointing to `m_nav.id` to prove startup cleans it up!
                pending_mx_states_to_seed.append(
                    (m_uid, m_raw, "awaiting_disclaimer_acceptance", {"pending_navigation_id": m_nav.id})
                )
            else:
                seeded_25_mx.append((m_raw, m_uid, m_gate))
                # Persist StateStore for half, leave half missing to prove both StateStore persistence AND startup rehydration!
                if m_idx % 2 == 0:
                    st_n = "awaiting_name" if m_gate == "profile:name" else ("awaiting_gender" if m_gate == "profile:gender" else "awaiting_disclaimer_acceptance")
                    pending_mx_states_to_seed.append(
                        (m_uid, m_raw, st_n, {"pending_navigation_id": m_nav.id, "is_onboarding": m_gate != "disclaimer"})
                    )
        await session.commit()
    for st_uid, st_raw, st_name, st_payload in pending_mx_states_to_seed:
        await mx_state_store.set(st_uid, st_raw, st_name, st_payload)

    # Queue 22 LLM responses for the 22 active `kickoff_queued` users!
    llm.requests.clear()
    for d_idx in range(22):
        llm.queue(f"Восстановленный автостарт #{d_idx}")

    # COLD RESTART with fresh `MemoryStorage()` & fresh `MaxBotApplication` using default `limit=20`!
    _reset_global_runtime_state()
    fresh_dp = _boot_fresh_telegram_dispatcher()
    fresh_max_app = MaxBotApplication(client=max_client)

    before_tg_rec = len(tg_session.calls)
    before_mx_rec = len(max_captured)
    await handlers.process_pending_telegram_certificate_continuations(
        bot,
        dispatcher=fresh_dp,
        grace_seconds=0.0,
        limit=20,
        startup=True,
    )
    await _drain_all_telegram_tasks()
    await fresh_max_app.process_pending_certificate_continuations(
        grace_seconds=0.0,
        limit=20,
        startup=True,
    )
    await _drain_all_max_tasks(fresh_max_app)

    # All 22 active non-gate operations recovered (1 LLM call each, 0 extra calls for the 100+25 gate users!)
    assert len(llm.requests) == 22
    # Zero duplicate prompts or welcomes sent to any of the 100 TG or 25 MAX gate users!
    tg_rec_calls = [
        c for c in tg_session.calls[before_tg_rec:]
        if isinstance(c, SendMessage) and int(c.chat_id) not in set(active_due_uids)
    ]
    assert tg_rec_calls == []
    assert _max_visible_texts(max_captured[before_mx_rec:]) == []

    # Verify ALL 100 TG waiting users have their exact FSM restored in the fresh MemoryStorage!
    for uid, g_kind in seeded_100_tg:
        ctx = fresh_dp.fsm.get_context(bot=bot, chat_id=uid, user_id=uid)
        assert await ctx.get_state() == expected_state_map[g_kind], f"100-user batch missed uid={uid} gate={g_kind}"

    # Verify ALL 25 MAX waiting users have their exact persistent StateStore state!
    expected_mx_state_map = {
        "profile:name": "awaiting_name",
        "profile:gender": "awaiting_gender",
        "disclaimer": "awaiting_disclaimer_acceptance",
    }
    for _m_raw, m_uid, m_gate in seeded_25_mx:
        st_snap = await fresh_max_app.states.get(m_uid)
        assert st_snap is not None and st_snap.state == expected_mx_state_map[m_gate]

    # Verify ALL 6 superseded users (4 TG + 2 MAX) were marked `superseded` and have NO gate FSM!
    for sup_uid in superseded_tg_uids:
        ctx = fresh_dp.fsm.get_context(bot=bot, chat_id=sup_uid, user_id=sup_uid)
        assert await ctx.get_state() is None
    for sup_mx_uid in superseded_mx_uids:
        assert await fresh_max_app.states.get(sup_mx_uid) is None
    async with sessions() as session:
        for sup_uid in superseded_tg_uids + superseded_mx_uids:
            nav_sup = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == sup_uid))
            assert nav_sup.status == tnr.NAV_STATUS_SUPERSEDED

    # --- 3. Real user responses AFTER cold restart for users past index 20 across ALL 4 gate kinds (TG & MAX)! ---
    # Pick indices >= 20 from `seeded_100_tg`:
    uid_name_21 = next(u for idx, (u, gk) in enumerate(seeded_100_tg) if idx >= 20 and gk == "profile:name")
    uid_age_46 = next(u for idx, (u, gk) in enumerate(seeded_100_tg) if idx >= 45 and gk == "profile:age")
    uid_gender_71 = next(u for idx, (u, gk) in enumerate(seeded_100_tg) if idx >= 70 and gk == "profile:gender")
    uid_disc_100 = next(u for idx, (u, gk) in enumerate(reversed(seeded_100_tg)) if gk == "disclaimer")

    # (a) User past #20 responds to `name` -> welcome sent once + auto-start uses MASS_TOPIC_911_PROMPT_MARKER!
    llm.requests.clear()
    llm.queue("Автостарт 911 после имени (#21+)!")
    b_n = len(tg_session.calls)
    await fresh_dp.feed_update(
        bot,
        Update(
            update_id=12001,
            message=Message(
                message_id=12001,
                date=datetime.now(timezone.utc),
                chat=Chat(id=uid_name_21, type=ChatType.PRIVATE),
                from_user=TgUser(id=uid_name_21, is_bot=False, first_name="N21"),
                text="Мария",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    t_n = _tg_visible_texts(tg_session.calls[b_n:])
    assert sum("ПРИВЕТСТВИЕ_МАССОВОЙ_911" in t for t in t_n) == 1
    assert any("Автостарт 911 после имени (#21+)!" in t for t in t_n)
    assert len(llm.requests) == 1 and "MASS_TOPIC_911_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    # (b) User past #45 responds to `age` -> welcome sent once + auto-start uses MASS_TOPIC_911_PROMPT_MARKER!
    llm.requests.clear()
    llm.queue("Автостарт 911 после возраста (#46+)!")
    b_a = len(tg_session.calls)
    await fresh_dp.feed_update(
        bot,
        Update(
            update_id=12002,
            message=Message(
                message_id=12002,
                date=datetime.now(timezone.utc),
                chat=Chat(id=uid_age_46, type=ChatType.PRIVATE),
                from_user=TgUser(id=uid_age_46, is_bot=False, first_name="A46"),
                text="29",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    t_a = _tg_visible_texts(tg_session.calls[b_a:])
    assert sum("ПРИВЕТСТВИЕ_МАССОВОЙ_911" in t for t in t_a) == 1
    assert any("Автостарт 911 после возраста (#46+)!" in t for t in t_a)
    assert len(llm.requests) == 1 and "MASS_TOPIC_911_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    # (c) User past #70 clicks `gender_female` -> welcome sent once + auto-start uses MASS_TOPIC_911_PROMPT_MARKER!
    llm.requests.clear()
    llm.queue("Автостарт 911 после пола (#71+)!")
    b_g = len(tg_session.calls)
    await fresh_dp.feed_update(
        bot,
        Update(
            update_id=12003,
            callback_query=CallbackQuery(
                id="cb-mass-g71",
                from_user=TgUser(id=uid_gender_71, is_bot=False, first_name="G71"),
                chat_instance="ci-g71",
                message=Message(
                    message_id=12003,
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=uid_gender_71, type=ChatType.PRIVATE),
                    text="Укажите ваш пол:",
                ).as_(bot),
                data="gender_female",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    t_g = _tg_visible_texts(tg_session.calls[b_g:])
    assert sum("ПРИВЕТСТВИЕ_МАССОВОЙ_911" in t for t in t_g) == 1
    assert any("Автостарт 911 после пола (#71+)!" in t for t in t_g)
    assert len(llm.requests) == 1 and "MASS_TOPIC_911_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    # (d) User #100 (`disclaimer`, `welcome_needed=False`) clicks `disclaimer_accepted` -> ZERO duplicate welcomes + 1 auto-start!
    llm.requests.clear()
    llm.queue("Автостарт 911 после дисклеймера (#100)!")
    b_d = len(tg_session.calls)
    await fresh_dp.feed_update(
        bot,
        Update(
            update_id=12004,
            callback_query=CallbackQuery(
                id="cb-mass-d100",
                from_user=TgUser(id=uid_disc_100, is_bot=False, first_name="D100"),
                chat_instance="ci-d100",
                message=Message(
                    message_id=12004,
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=uid_disc_100, type=ChatType.PRIVATE),
                    text="МАССОВЫЙ ДИСКЛЕЙМЕР ТЕСТА",
                ).as_(bot),
                data="disclaimer_accepted",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    t_d = _tg_visible_texts(tg_session.calls[b_d:])
    assert sum("ПРИВЕТСТВИЕ_МАССОВОЙ_911" in t for t in t_d) == 0  # Welcome was already shown before gate!
    assert any("Автостарт 911 после дисклеймера (#100)!" in t for t in t_d)
    assert len(llm.requests) == 1 and "MASS_TOPIC_911_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    # (e) MAX users past index 20 (`profile:name` -> `gender_male` and `disclaimer_accepted` with `welcome_needed=False`)!
    mx_raw_name_21, mx_uid_name_21, _ = next(it for idx, it in enumerate(seeded_25_mx) if idx >= 20 and it[2] == "profile:name")
    mx_raw_disc_23, mx_uid_disc_23, _ = next(it for idx, it in enumerate(seeded_25_mx) if idx >= 20 and it[2] == "disclaimer")

    llm.requests.clear()
    llm.queue("MAX Автостарт 911 после имени и пола (#21+)!")
    b_mx_n = len(max_captured)
    await fresh_max_app.handle_update({
        "update_type": "message_created",
        "update_id": "mx-mass-name-21",
        "message": {
            "sender": {"user_id": mx_raw_name_21, "name": "Mx21"},
            "recipient": {"chat_id": mx_raw_name_21},
            "body": {"mid": "m-mn21", "text": "Максим"},
        },
    })
    await fresh_max_app.handle_update({
        "update_type": "message_callback",
        "update_id": "mx-mass-gender-21",
        "callback": {
            "callback_id": "cb-mx-g21",
            "payload": "gender_male",
            "sender": {"user_id": mx_raw_name_21, "name": "Mx21"},
        },
        "message": {"mid": "m-mg21", "recipient": {"chat_id": mx_raw_name_21}, "body": {}},
    })
    await _drain_all_max_tasks(fresh_max_app)
    mx_t_n = _max_visible_texts(max_captured[b_mx_n:])
    assert sum("ПРИВЕТСТВИЕ_МАССОВОЙ_911" in t for t in mx_t_n) == 1
    assert any("MAX Автостарт 911 после имени и пола (#21+)!" in t for t in mx_t_n)
    assert len(llm.requests) == 1 and "MASS_TOPIC_911_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])

    llm.requests.clear()
    llm.queue("MAX Автостарт 911 после дисклеймера (#23+)!")
    b_mx_d = len(max_captured)
    await fresh_max_app.handle_update({
        "update_type": "message_callback",
        "update_id": "mx-mass-disc-23",
        "callback": {
            "callback_id": "cb-mx-d23",
            "payload": "disclaimer_accepted",
            "sender": {"user_id": mx_raw_disc_23, "name": "Mx23"},
        },
        "message": {"mid": "m-md23", "recipient": {"chat_id": mx_raw_disc_23}, "body": {}},
    })
    await _drain_all_max_tasks(fresh_max_app)
    mx_t_d = _max_visible_texts(max_captured[b_mx_d:])
    assert sum("ПРИВЕТСТВИЕ_МАССОВОЙ_911" in t for t in mx_t_d) == 0
    assert any("MAX Автостарт 911 после дисклеймера (#23+)!" in t for t in mx_t_d)
    assert len(llm.requests) == 1 and "MASS_TOPIC_911_PROMPT_MARKER" in _system_prompt_of(llm.requests[-1])
    async with sessions() as session:
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == mx_uid_name_21))).status == tnr.NAV_STATUS_COMPLETED
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == mx_uid_disc_23))).status == tnr.NAV_STATUS_COMPLETED


@pytest.mark.asyncio
async def test_post_fence_pre_send_race_preserves_active_fsm_and_gate_prompt_crash_before_mark_sent(
    runtime_env,
    monkeypatch,
):
    """Final Pre-Acceptance Item 3 proof (deterministic asyncio.Event barriers, zero sleep):
    1) Race IMMEDIATELY AFTER `enter_navigation_gate()` succeeds, BEFORE FSM/`MaxState` mutation and outbound HTTP send:
       manual switch + new active FSM state MUST NOT be overwritten by the stale transition, and 0 stale prompts sent.
    2) Race IMMEDIATELY AFTER `begin_navigation_welcome_send()` succeeds, BEFORE outbound HTTP send (preventable pre-send race)
       vs failure AFTER outbound HTTP send has started (technically inevitable ambiguity -> reconciled to `uncertain` with 0 blind retries).
    3) Crash AFTER delivering onboarding/disclaimer prompt over HTTP, BEFORE `mark_navigation_gate_prompt_sent()`:
       cold restart sends ZERO duplicate prompts, rehydrates FSM/`MaxState`, and user's answer completes navigation + target AI kickoff!
    """
    import topic_navigation_recovery as tnr
    from database import PendingTopicNavigation

    sessions = runtime_env["sessions"]
    llm: FakeOpenRouterTransport = runtime_env["llm"]
    dp: Dispatcher = runtime_env["dp"]
    bot: Bot = runtime_env["bot"]
    tg_session: ValidatingTelegramSession = runtime_env["tg_session"]
    tg_send_text = runtime_env["tg_send_text"]
    max_app: MaxBotApplication = runtime_env["max_app"]
    max_client: MaxApiClient = runtime_env["max_client"]
    max_captured: list[dict[str, Any]] = runtime_env["max_captured"]
    max_send_text = runtime_env["max_send_text"]

    tg_gate_race_uid = 9901
    mx_gate_race_raw = 8901
    mx_gate_race_uid = MAX_ID_OFFSET + mx_gate_race_raw

    tg_wel_race_uid = 9902
    mx_wel_race_raw = 8902
    mx_wel_race_uid = MAX_ID_OFFSET + mx_wel_race_raw

    tg_ambig_uid = 9903
    tg_crash_gate_uid = 9904
    mx_crash_gate_raw = 8904
    mx_crash_gate_uid = MAX_ID_OFFSET + mx_crash_gate_raw
    tg_crash_onb_uid = 9905

    async with sessions() as session:
        disc = await session.get(Content, "disclaimer")
        disc.is_visible = False
        disc.text_content = "ДИСКЛЕЙМЕР ITEM 3"
        gcfg = await session.get(BotGeneralConfig, 1)
        gcfg.profile_collect_name = False
        session.add_all([
            User(id=tg_gate_race_uid, first_name="G1", name=None, gender="female", accepted_disclaimer=False),
            User(id=mx_gate_race_uid, first_name="G1M", name=None, gender="female", accepted_disclaimer=False),
            User(id=tg_wel_race_uid, first_name="W1", name="W1", gender="male", accepted_disclaimer=True),
            User(id=mx_wel_race_uid, first_name="W1M", name="W1M", gender="male", accepted_disclaimer=True),
            User(id=tg_ambig_uid, first_name="Amb", name="Amb", gender="male", accepted_disclaimer=True),
            User(id=tg_crash_gate_uid, first_name="CG", name="CG", gender="female", accepted_disclaimer=True),
            User(id=mx_crash_gate_uid, first_name="CGM", name="CGM", gender="female", accepted_disclaimer=True),
            User(id=tg_crash_onb_uid, first_name="CO", name="CO", gender="female", accepted_disclaimer=True),
            Topic(id=931, name="Старая АвтоТема 931", system_prompt="OLD_931_PROMPT", start_message="СТАРОЕ_ПРИВЕТСТВИЕ_931", is_active=True, auto_start_dialogue=True),
            Topic(id=932, name="Актуальная Тема 932", system_prompt="FRESH_932_PROMPT", start_message="АКТУАЛЬНОЕ_ПРИВЕТСТВИЕ_932", is_active=True, auto_start_dialogue=False),
        ])
        await session.commit()

    # =========================================================================
    # 1. Race IMMEDIATELY AFTER `enter_navigation_gate()` succeeds (TG & MAX)
    # =========================================================================
    tg_commit_g = await handlers._commit_telegram_turn_and_prepare_switch(
        user_id=tg_gate_race_uid,
        turn_snapshot=AITurnScopeSnapshot(dialogue_id=1, topic_id=None, last_system_event_id=0),
        pending_user_message=("Старт", "Старт"),
        assistant_content="Переход в 931",
        assistant_ai_context="Переход в 931",
        drawn_cards_info=None,
        directive=TopicSwitchDirective("topic", 931, "[SWITCH_TOPIC: 931]"),
        auto_nav_chain=AutoNavigationChain.from_user_turn(None),
        chat_id=tg_gate_race_uid,
    )
    mx_commit_g = await max_common._commit_max_ai_turn_and_prepare_switch(
        user_id=mx_gate_race_uid,
        turn_snapshot=AITurnScopeSnapshot(dialogue_id=1, topic_id=None, last_system_event_id=0),
        assistant_text="Переход в 931 MAX",
        directive=TopicSwitchDirective("topic", 931, "[SWITCH_TOPIC: 931]"),
        auto_nav_chain=AutoNavigationChain.from_user_turn(None),
        chat_id=mx_gate_race_raw,
    )
    async with sessions() as session:
        (await session.get(BotGeneralConfig, 1)).profile_collect_name = True
        await session.commit()

    orig_enter_gate = tnr.enter_navigation_gate
    tg_after_enter = asyncio.Event()
    tg_release_enter = asyncio.Event()
    mx_after_enter = asyncio.Event()
    mx_release_enter = asyncio.Event()

    async def _barrier_after_enter_tg(*args, **kwargs):
        gated = await orig_enter_gate(*args, **kwargs)
        if kwargs.get("user_id") == tg_gate_race_uid and gated is not None:
            tg_after_enter.set()
            await tg_release_enter.wait()
        return gated

    async def _barrier_after_enter_mx(*args, **kwargs):
        gated = await orig_enter_gate(*args, **kwargs)
        if kwargs.get("user_id") == mx_gate_race_uid and gated is not None:
            mx_after_enter.set()
            await mx_release_enter.wait()
        return gated

    monkeypatch.setattr(handlers, "enter_navigation_gate", _barrier_after_enter_tg)
    monkeypatch.setattr(max_common, "enter_navigation_gate", _barrier_after_enter_mx)

    tg_fsm_g = dp.fsm.get_context(bot=bot, chat_id=tg_gate_race_uid, user_id=tg_gate_race_uid)
    t_drive_tg_g = asyncio.create_task(
        handlers._drive_telegram_pending_navigation(tg_commit_g.pending_navigation, bot, state=tg_fsm_g, in_ai_turn=True)
    )
    t_drive_mx_g = asyncio.create_task(
        max_common._drive_max_pending_navigation(mx_commit_g.pending_navigation, max_client, states=max_app.states)
    )
    await tg_after_enter.wait()
    await mx_after_enter.wait()

    # Right AFTER `enter_navigation_gate()` succeeded, users manually switch to 932 and enter active FSM states!
    await handlers._perform_telegram_topic_switch(tg_gate_race_uid, 932)
    await tg_fsm_g.set_state("custom:keep_active_tg_932")
    await tg_fsm_g.update_data(active_draft="must_not_be_overwritten_tg")

    await max_topics.select_topic(max_client, mx_gate_race_raw, mx_gate_race_uid, 932, states=max_app.states)
    await max_app.states.set(mx_gate_race_uid, mx_gate_race_raw, "custom_active_max_932", {"active_draft": "must_not_be_overwritten_mx"})

    tg_calls_before_rel_g = len(tg_session.calls)
    mx_calls_before_rel_g = len(max_captured)
    tg_release_enter.set()
    mx_release_enter.set()
    await asyncio.gather(t_drive_tg_g, t_drive_mx_g)
    monkeypatch.setattr(handlers, "enter_navigation_gate", orig_enter_gate)
    monkeypatch.setattr(max_common, "enter_navigation_gate", orig_enter_gate)

    # Active FSM & MaxState MUST be 100% intact, ZERO stale prompts sent, and `gate_prompt_send_started_at IS NULL`!
    assert await tg_fsm_g.get_state() == "custom:keep_active_tg_932"
    assert (await tg_fsm_g.get_data()) == {"active_draft": "must_not_be_overwritten_tg"}
    mx_st_after_g = await max_app.states.get(mx_gate_race_uid)
    assert mx_st_after_g is not None and mx_st_after_g.state == "custom_active_max_932"
    assert mx_st_after_g.data == {"active_draft": "must_not_be_overwritten_mx"}
    assert tg_session.calls[tg_calls_before_rel_g:] == []
    assert max_captured[mx_calls_before_rel_g:] == []
    async with sessions() as session:
        (await session.get(BotGeneralConfig, 1)).profile_collect_name = False
        r_tg_g = await session.get(PendingTopicNavigation, tg_commit_g.pending_navigation.id)
        r_mx_g = await session.get(PendingTopicNavigation, mx_commit_g.pending_navigation.id)
        assert r_tg_g.status == tnr.NAV_STATUS_SUPERSEDED and r_tg_g.gate_prompt_send_started_at is None
        assert r_mx_g.status == tnr.NAV_STATUS_SUPERSEDED and r_mx_g.gate_prompt_send_started_at is None
        await session.commit()

    # =========================================================================
    # 2. Race IMMEDIATELY AFTER `begin_navigation_welcome_send()` succeeds (preventable pre-HTTP)
    #    vs mid-flight HTTP drop AFTER `bot.send_message` started (inevitable external ambiguity)
    # =========================================================================
    tg_commit_w = await handlers._commit_telegram_turn_and_prepare_switch(
        user_id=tg_wel_race_uid,
        turn_snapshot=AITurnScopeSnapshot(dialogue_id=1, topic_id=None, last_system_event_id=0),
        pending_user_message=("Старт W", "Старт W"),
        assistant_content="Переход в 931 W",
        assistant_ai_context="Переход в 931 W",
        drawn_cards_info=None,
        directive=TopicSwitchDirective("topic", 931, "[SWITCH_TOPIC: 931]"),
        auto_nav_chain=AutoNavigationChain.from_user_turn(None),
        chat_id=tg_wel_race_uid,
    )
    mx_commit_w = await max_common._commit_max_ai_turn_and_prepare_switch(
        user_id=mx_wel_race_uid,
        turn_snapshot=AITurnScopeSnapshot(dialogue_id=1, topic_id=None, last_system_event_id=0),
        assistant_text="Переход в 931 MAX W",
        directive=TopicSwitchDirective("topic", 931, "[SWITCH_TOPIC: 931]"),
        auto_nav_chain=AutoNavigationChain.from_user_turn(None),
        chat_id=mx_wel_race_raw,
    )

    orig_begin_welcome = tnr.begin_navigation_welcome_send
    tg_after_wel = asyncio.Event()
    tg_rel_wel = asyncio.Event()
    mx_after_wel = asyncio.Event()
    mx_rel_wel = asyncio.Event()

    async def _barrier_after_welcome_tg(*args, **kwargs):
        fenced = await orig_begin_welcome(*args, **kwargs)
        if kwargs.get("user_id") == tg_wel_race_uid and fenced is not None:
            tg_after_wel.set()
            await tg_rel_wel.wait()
        return fenced

    async def _barrier_after_welcome_mx(*args, **kwargs):
        fenced = await orig_begin_welcome(*args, **kwargs)
        if kwargs.get("user_id") == mx_wel_race_uid and fenced is not None:
            mx_after_wel.set()
            await mx_rel_wel.wait()
        return fenced

    monkeypatch.setattr(handlers, "begin_navigation_welcome_send", _barrier_after_welcome_tg)
    monkeypatch.setattr(max_common, "begin_navigation_welcome_send", _barrier_after_welcome_mx)

    tg_fsm_w = dp.fsm.get_context(bot=bot, chat_id=tg_wel_race_uid, user_id=tg_wel_race_uid)
    t_drive_tg_w = asyncio.create_task(
        handlers._drive_telegram_pending_navigation(tg_commit_w.pending_navigation, bot, state=tg_fsm_w, in_ai_turn=True)
    )
    t_drive_mx_w = asyncio.create_task(
        max_common._drive_max_pending_navigation(mx_commit_w.pending_navigation, max_client, states=max_app.states)
    )
    await tg_after_wel.wait()
    await mx_after_wel.wait()

    # Preventable race before outbound HTTP call is invoked: users manually switch to 932!
    await handlers._perform_telegram_topic_switch(tg_wel_race_uid, 932)
    await tg_fsm_w.set_state("custom:keep_after_welcome_fence_tg")
    await max_topics.select_topic(max_client, mx_wel_race_raw, mx_wel_race_uid, 932, states=max_app.states)
    await max_app.states.set(mx_wel_race_uid, mx_wel_race_raw, "custom_keep_after_welcome_fence_mx", {"ok": True})

    llm.requests.clear()
    tg_calls_before_rel_w = len(tg_session.calls)
    mx_calls_before_rel_w = len(max_captured)
    tg_rel_wel.set()
    mx_rel_wel.set()
    await asyncio.gather(t_drive_tg_w, t_drive_mx_w)
    monkeypatch.setattr(handlers, "begin_navigation_welcome_send", orig_begin_welcome)
    monkeypatch.setattr(max_common, "begin_navigation_welcome_send", orig_begin_welcome)

    # ZERO stale welcomes, ZERO kickoff AI calls, active FSM untouched, and `welcome_send_started_at` cleared to `None`!
    assert tg_session.calls[tg_calls_before_rel_w:] == []
    assert max_captured[mx_calls_before_rel_w:] == []
    assert llm.requests == []
    assert await tg_fsm_w.get_state() == "custom:keep_after_welcome_fence_tg"
    assert (await max_app.states.get(mx_wel_race_uid)).state == "custom_keep_after_welcome_fence_mx"
    async with sessions() as session:
        r_tg_w = await session.get(PendingTopicNavigation, tg_commit_w.pending_navigation.id)
        r_mx_w = await session.get(PendingTopicNavigation, mx_commit_w.pending_navigation.id)
        assert r_tg_w.status == tnr.NAV_STATUS_SUPERSEDED and r_tg_w.welcome_send_started_at is None
        assert r_mx_w.status == tnr.NAV_STATUS_SUPERSEDED and r_mx_w.welcome_send_started_at is None

    # Contrast with already-started HTTP send failure (Topic 932 has `auto_start=False`):
    tg_session.fail_next_send_matching = "АКТУАЛЬНОЕ_ПРИВЕТСТВИЕ_932"
    llm.queue("Переход в 932 с обрывом сети во время HTTP.\n[SWITCH_TOPIC: 932]")
    await tg_send_text(tg_ambig_uid, "Проверка обрыва уже начатого HTTP")
    async with sessions() as session:
        r_amb = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == tg_ambig_uid))
        assert r_amb.welcome_send_started_at is not None
        assert r_amb.status == tnr.NAV_STATUS_UNCERTAIN

    # =========================================================================
    # 3. Crash AFTER delivering onboarding/disclaimer prompt over HTTP,
    #    BEFORE `mark_navigation_gate_prompt_sent()` (TG & MAX)
    # =========================================================================
    orig_mark_gate_sent = tnr.mark_navigation_gate_prompt_sent

    async def _crash_before_mark_gate_sent(*args, **kwargs):
        raise SimulatedProcessCrash("Crash after prompt HTTP delivery, before mark_navigation_gate_prompt_sent")

    monkeypatch.setattr(handlers, "mark_navigation_gate_prompt_sent", _crash_before_mark_gate_sent)
    monkeypatch.setattr(max_common, "mark_navigation_gate_prompt_sent", _crash_before_mark_gate_sent)

    async def _enable_disc_for_crash_tg(_body):
        async with sessions() as s_c:
            (await s_c.get(Content, "disclaimer")).is_visible = True
            (await s_c.get(User, tg_crash_gate_uid)).accepted_disclaimer = False
            await s_c.commit()
        await refresh_translation_cache(sessions)
        return "Переход в 931 с крашем до mark_navigation_gate_prompt_sent.\n[SWITCH_TOPIC: 931]"

    async def _enable_disc_for_crash_mx(_body):
        async with sessions() as s_c:
            (await s_c.get(Content, "disclaimer")).is_visible = True
            (await s_c.get(User, mx_crash_gate_uid)).accepted_disclaimer = False
            await s_c.commit()
        await refresh_translation_cache(sessions)
        return "Переход в 931 с крашем до mark_navigation_gate_prompt_sent.\n[SWITCH_TOPIC: 931]"

    async def _enable_onb_for_crash_tg(_body):
        async with sessions() as s_c:
            (await s_c.get(Content, "disclaimer")).is_visible = False
            (await s_c.get(BotGeneralConfig, 1)).profile_collect_name = True
            (await s_c.get(User, tg_crash_onb_uid)).name = None
            await s_c.commit()
        await refresh_translation_cache(sessions)
        return "Переход в 931 с крашем onboarding до mark_sent.\n[SWITCH_TOPIC: 931]"

    llm.queue(_enable_disc_for_crash_tg)
    tg_pre_crash_calls = await tg_send_text(tg_crash_gate_uid, "Старт краша до mark_sent TG")
    assert sum("ДИСКЛЕЙМЕР ITEM 3" in t for t in _tg_visible_texts(tg_pre_crash_calls)) == 1

    async with sessions() as session:
        (await session.get(Content, "disclaimer")).is_visible = False
        await session.commit()
    await refresh_translation_cache(sessions)

    llm.queue(_enable_disc_for_crash_mx)
    mx_pre_crash_calls = await max_send_text(mx_crash_gate_raw, "Старт краша до mark_sent MAX")
    assert sum("ДИСКЛЕЙМЕР ITEM 3" in t for t in _max_visible_texts(mx_pre_crash_calls)) == 1

    llm.queue(_enable_onb_for_crash_tg)
    tg_onb_pre_crash_calls = await tg_send_text(tg_crash_onb_uid, "Старт краша onboarding до mark_sent TG")
    assert sum("обращаться" in t for t in _tg_visible_texts(tg_onb_pre_crash_calls)) == 1

    async with sessions() as session:
        (await session.get(Content, "disclaimer")).is_visible = True
        await session.commit()
    await refresh_translation_cache(sessions)

    monkeypatch.setattr(handlers, "mark_navigation_gate_prompt_sent", orig_mark_gate_sent)
    monkeypatch.setattr(max_common, "mark_navigation_gate_prompt_sent", orig_mark_gate_sent)

    # Verify DB state right at crash: `gate_prompt_send_started_at IS NOT NULL`, `gate_prompt_sent_at IS NULL`, `claim_token IS NOT NULL`!
    async with sessions() as session:
        nav_tg_c = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == tg_crash_gate_uid))
        nav_mx_c = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == mx_crash_gate_uid))
        nav_onb_c = await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == tg_crash_onb_uid))
        assert nav_tg_c.status == tnr.NAV_STATUS_AWAITING_GATE
        assert nav_tg_c.gate_prompt_send_started_at is not None and nav_tg_c.gate_prompt_sent_at is None and nav_tg_c.claim_token is not None
        assert nav_mx_c.status == tnr.NAV_STATUS_AWAITING_GATE
        assert nav_mx_c.gate_prompt_send_started_at is not None and nav_mx_c.gate_prompt_sent_at is None and nav_mx_c.claim_token is not None
        assert nav_onb_c.status == tnr.NAV_STATUS_AWAITING_GATE and nav_onb_c.gate_kind == "profile:name"
        assert nav_onb_c.gate_prompt_send_started_at is not None and nav_onb_c.gate_prompt_sent_at is None and nav_onb_c.claim_token is not None

    # Cold restart on fresh MemoryStorage() & fresh MaxBotApplication: ZERO duplicate disclaimer prompts re-sent!
    _reset_global_runtime_state()
    fresh_dp_c = _boot_fresh_telegram_dispatcher()
    fresh_max_c = MaxBotApplication(client=max_client)
    b_tg_c = len(tg_session.calls)
    b_mx_c = len(max_captured)
    await handlers.process_pending_telegram_certificate_continuations(bot, dispatcher=fresh_dp_c, grace_seconds=0.0, startup=True)
    await _drain_all_telegram_tasks()
    await fresh_max_c.process_pending_certificate_continuations(grace_seconds=0.0, startup=True)
    await _drain_all_max_tasks(fresh_max_c)

    assert _tg_visible_texts(tg_session.calls[b_tg_c:]) == []
    assert _max_visible_texts(max_captured[b_mx_c:]) == []

    # Users click `disclaimer_accepted` on the already-delivered prompt -> navigation completes & runs 931 auto-start!
    llm.requests.clear()
    llm.queue("TG Автостарт 931 после краша до mark_sent!")
    b_acc_tg = len(tg_session.calls)
    await fresh_dp_c.feed_update(
        bot,
        Update(
            update_id=13001,
            callback_query=CallbackQuery(
                id="cb-crash-mark-tg",
                from_user=TgUser(id=tg_crash_gate_uid, is_bot=False, first_name="CG"),
                chat_instance="ci-cg",
                message=Message(
                    message_id=13001,
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=tg_crash_gate_uid, type=ChatType.PRIVATE),
                    text="ДИСКЛЕЙМЕР ITEM 3",
                ).as_(bot),
                data="disclaimer_accepted",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    assert any("TG Автостарт 931 после краша до mark_sent!" in t for t in _tg_visible_texts(tg_session.calls[b_acc_tg:]))
    assert "OLD_931_PROMPT" in _system_prompt_of(llm.requests[-1])

    llm.requests.clear()
    llm.queue("MAX Автостарт 931 после краша до mark_sent!")
    b_acc_mx = len(max_captured)
    await fresh_max_c.handle_update({
        "update_type": "message_callback",
        "update_id": "mx-crash-mark-acc",
        "callback": {
            "callback_id": "cb-crash-mark-mx",
            "payload": "disclaimer_accepted",
            "sender": {"user_id": mx_crash_gate_raw, "name": "CGM"},
        },
        "message": {"mid": "m-cgm", "recipient": {"chat_id": mx_crash_gate_raw}, "body": {}},
    })
    await _drain_all_max_tasks(fresh_max_c)
    assert any("MAX Автостарт 931 после краша до mark_sent!" in t for t in _max_visible_texts(max_captured[b_acc_mx:]))
    assert "OLD_931_PROMPT" in _system_prompt_of(llm.requests[-1])

    # Onboarding `profile:name` user replies with name after cold restart -> welcome + 931 auto-start!
    llm.requests.clear()
    llm.queue("TG Автостарт 931 после onboarding краша до mark_sent!")
    b_onb_tg = len(tg_session.calls)
    await fresh_dp_c.feed_update(
        bot,
        Update(
            update_id=13002,
            message=Message(
                message_id=13002,
                date=datetime.now(timezone.utc),
                chat=Chat(id=tg_crash_onb_uid, type=ChatType.PRIVATE),
                from_user=TgUser(id=tg_crash_onb_uid, is_bot=False, first_name="CO"),
                text="ИмяПослеКраша",
            ).as_(bot),
        ),
    )
    await _drain_all_telegram_tasks()
    onb_texts = _tg_visible_texts(tg_session.calls[b_onb_tg:])
    assert any("СТАРОЕ_ПРИВЕТСТВИЕ_931" in t for t in onb_texts)
    assert any("TG Автостарт 931 после onboarding краша до mark_sent!" in t for t in onb_texts)
    assert "OLD_931_PROMPT" in _system_prompt_of(llm.requests[-1])

    async with sessions() as session:
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == tg_crash_gate_uid))).status == tnr.NAV_STATUS_COMPLETED
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == mx_crash_gate_uid))).status == tnr.NAV_STATUS_COMPLETED
        assert (await session.scalar(select(PendingTopicNavigation).where(PendingTopicNavigation.user_id == tg_crash_onb_uid))).status == tnr.NAV_STATUS_COMPLETED
