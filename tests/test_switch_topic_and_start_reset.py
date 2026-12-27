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

    # 4. Atomic DB rollback when SQL commit fails inside `_commit_telegram_turn_and_prepare_switch`:
    # NEITHER assistant message NOR topic switch may be partially persisted!
    from system_events import capture_ai_turn_scope_snapshot
    async with sessions() as session:
        snap = await capture_ai_turn_scope_snapshot(session, lang_uid)
        msgs_before_fail = len(
            (
                await session.execute(
                    select(DBMessage.id).where(DBMessage.user_id == lang_uid, DBMessage.role == "assistant")
                )
            ).scalars().all()
        )

    orig_perform_in_session = handlers._perform_telegram_topic_switch_in_session

    async def _boom_after_switch(*args, **kwargs):
        await orig_perform_in_session(*args, **kwargs)
        raise RuntimeError("Simulated mid-transaction crash after topic mutation")

    monkeypatch.setattr(handlers, "_perform_telegram_topic_switch_in_session", _boom_after_switch)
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
    monkeypatch.setattr(handlers, "_perform_telegram_topic_switch_in_session", orig_perform_in_session)

    async with sessions() as session:
        assert (await session.get(User, lang_uid)).current_topic_id is None
        msgs_after_fail = len(
            (
                await session.execute(
                    select(DBMessage.id).where(DBMessage.user_id == lang_uid, DBMessage.role == "assistant")
                )
            ).scalars().all()
        )
        assert msgs_after_fail == msgs_before_fail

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
