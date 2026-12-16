"""Real Dispatcher + SQLite E2E journeys for unified Telegram topic editor, pagination, and 2nd-level languages."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from html.parser import HTMLParser
import io
import json
import os
from typing import Any

os.environ.setdefault("BOT_TOKEN", "123456:TEST_BOT_TOKEN")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

import pytest
import pytest_asyncio
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.dispatcher.event.bases import UNHANDLED
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramBadRequest
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageText,
    GetFile,
    GetMe,
    SendDocument,
    SendMessage,
    TelegramMethod,
)
from aiogram.types import CallbackQuery, Chat, Document, File, InlineKeyboardButton, Message, Update, User as TgUser
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import admin_content_authoring
import automation_admin
from content_authoring import read_content_value, save_content_value
import database
from database import (
    AutomationCondition,
    AutomationHandler,
    AutomationStepTransition,
    Base,
    BotGeneralConfig,
    FollowupCampaign,
    KnowledgeBase,
    MediaCollection,
    RandomMessage,
    SubscriptionConfig,
    Topic,
    User,
    event_handler_topic_association,
    followup_campaign_topic_association,
)
import handlers
import keyboards
from topic_navigation import (
    append_topic_page,
    split_topic_page,
    topic_edit_callback,
    topic_languages_callback,
    topic_list_callback,
)

ADMIN_ID = 11
CHAT_ID = 11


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
    rows = markup.inline_keyboard
    total = 0
    for row in rows:
        assert 1 <= len(row) <= 8, f"Row must have 1..8 buttons, got {len(row)}: {[b.text for b in row]}"
        for btn in row:
            total += 1
            assert btn.text and btn.text.strip(), f"Empty button text in {btn!r}"
            if btn.callback_data is not None:
                encoded = btn.callback_data.encode("utf-8")
                assert 1 <= len(encoded) <= 64, f"Invalid callback_data length ({len(encoded)}): {btn.callback_data!r}"
    assert total <= 100, f"InlineKeyboardMarkup exceeds 100 buttons: {total}"
    raw_json = markup.model_dump_json(exclude_none=True)
    assert len(raw_json.encode("utf-8")) <= 10_240, f"reply_markup JSON exceeds 10 KB: {len(raw_json.encode('utf-8'))}"
    return raw_json


class _ValidatingTelegramSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[TelegramMethod[Any]] = []
        self._msg_seq = 100
        self._last_rendered: dict[tuple[int, int], tuple[str, str]] = {}
        self._answered_query_ids: set[str] = set()
        self.file_contents: dict[str, bytes] = {}

    async def close(self) -> None:
        return None

    async def make_request(self, bot: Bot, method: TelegramMethod[Any], timeout: int | None = None) -> Any:
        markup = getattr(method, "reply_markup", None)
        markup_json = ""
        if markup is not None and getattr(markup, "inline_keyboard", None) is not None:
            markup_json = _assert_inline_keyboard_limits(markup)
        if isinstance(method, (EditMessageText, SendMessage)) and method.text is not None:
            assert _utf16_len(method.text) <= 4096, f"Message exceeds 4096 UTF-16 units: {_utf16_len(method.text)}"
            parse_mode = getattr(method, "parse_mode", None)
            if parse_mode in (None, "HTML", "html") or str(parse_mode).endswith("DEFAULT"):
                _assert_valid_telegram_html(method.text)
        if isinstance(method, SendDocument) and method.caption is not None:
            assert _utf16_len(method.caption) <= 1024, f"Caption exceeds 1024 UTF-16 units: {_utf16_len(method.caption)}"
        if isinstance(method, AnswerCallbackQuery) and method.text is not None:
            assert len(method.text) <= 200, f"Callback answer exceeds 200 chars: {len(method.text)}"

        self.calls.append(method)
        now = datetime.now(timezone.utc)
        if isinstance(method, GetMe):
            return TgUser(id=999, is_bot=True, first_name="SAM", username="someonelikeyouai05_bot")
        if isinstance(method, GetFile):
            return File(file_id=method.file_id, file_unique_id=f"u-{method.file_id}", file_path=f"files/{method.file_id}.txt")
        if isinstance(method, AnswerCallbackQuery):
            assert method.callback_query_id not in self._answered_query_ids, (
                f"Duplicate AnswerCallbackQuery for {method.callback_query_id}: {method.text!r}"
            )
            self._answered_query_ids.add(method.callback_query_id)
            return True
        if isinstance(method, DeleteMessage):
            return True
        if isinstance(method, EditMessageText):
            key = (int(method.chat_id or CHAT_ID), int(method.message_id or 1))
            rendered = (method.text or "", markup_json)
            if self._last_rendered.get(key) == rendered:
                raise TelegramBadRequest(method=method, message="Bad Request: message is not modified")
            self._last_rendered[key] = rendered
            return Message(
                message_id=method.message_id or 1,
                date=now,
                chat=Chat(id=int(method.chat_id or CHAT_ID), type=ChatType.PRIVATE),
                text=method.text or "",
                reply_markup=method.reply_markup,
            ).as_(bot)
        if isinstance(method, SendMessage):
            self._msg_seq += 1
            self._last_rendered[(int(method.chat_id), self._msg_seq)] = (method.text or "", markup_json)
            return Message(
                message_id=self._msg_seq,
                date=now,
                chat=Chat(id=int(method.chat_id), type=ChatType.PRIVATE),
                text=method.text or "",
                reply_markup=method.reply_markup,
            ).as_(bot)
        if isinstance(method, SendDocument):
            self._msg_seq += 1
            return Message(
                message_id=self._msg_seq,
                date=now,
                chat=Chat(id=int(method.chat_id), type=ChatType.PRIVATE),
                document=Document(file_id="doc-1", file_unique_id="u-1", file_name=getattr(method.document, "filename", "file")),
                caption=method.caption,
                reply_markup=method.reply_markup,
            ).as_(bot)
        return True

    async def stream_content(self, url: str, headers: dict[str, Any] | None = None, timeout: int = 30, chunk_size: int = 65536, raise_for_status: bool = True):
        for key, payload in self.file_contents.items():
            if key in url:
                yield payload
                return
        yield b""


def _buttons(markup) -> list[InlineKeyboardButton]:
    if markup is None:
        return []
    return [btn for row in markup.inline_keyboard for btn in row]


def _last_screen(calls: list[TelegramMethod[Any]]) -> EditMessageText | SendMessage:
    for call in reversed(calls):
        if isinstance(call, (EditMessageText, SendMessage)) and call.reply_markup is not None:
            return call
    raise AssertionError(f"No screen with reply_markup in calls: {[type(c).__name__ for c in calls]}")


def _assert_canonical_topic_editor(screen: EditMessageText | SendMessage, *, topic_id: int, expected_page: int, multilingual: bool) -> None:
    text = screen.text or ""
    assert "Редактирование темы:" in text, f"Expected canonical editor, got:\n{text}"
    assert f"ID темы:</b> <code>{topic_id}</code>" in text
    assert "Статус:" in text
    assert "Видимость:" in text
    assert "Отображение:" in text
    assert "Системный промпт:" in text
    assert "Приветствие:" in text
    assert "Кнопка действия:" in text
    assert "Файлов БЗ (RAG):" in text
    assert "Медиа-файлов:" in text
    assert "Коллекции:" in text
    assert "🌐 Языки темы" not in text

    btns = _buttons(screen.reply_markup)
    back_buttons = [b for b in btns if "К списку" in b.text]
    assert len(back_buttons) == 1, f"Expected exactly 1 back button, got: {[(b.text, b.callback_data) for b in back_buttons]}"
    assert back_buttons[0].text == "⬅️ К списку тем"
    assert back_buttons[0].callback_data == f"admin_topics_page_{expected_page}"

    callbacks = {b.callback_data for b in btns}
    lang_cb = topic_languages_callback(topic_id, "ru", expected_page)
    if multilingual:
        assert lang_cb in callbacks, f"Missing languages button {lang_cb} in {sorted(callbacks)}"
    else:
        assert not any((cb or "").startswith("ca:view:topic:") for cb in callbacks), f"Unexpected languages button when multilingual OFF: {callbacks}"
        assert not any("язык" in b.text.lower() for b in btns)


@pytest_asyncio.fixture
async def topic_env(monkeypatch):
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = sessionmaker(engine, class_=database.AsyncSession, expire_on_commit=False)

    async with factory() as session:
        session.add(User(id=ADMIN_ID, first_name="Admin", is_admin=True))
        session.add(SubscriptionConfig(id=1, topics_enabled=True, topics_btn_on_top=False, topics_btn_name="Темы"))
        session.add(
            BotGeneralConfig(
                id=1,
                multilingual_authoring_enabled=False,
                telegram_enabled_languages=json.dumps(["ru", "en", "pt"]),
                translations_revision=1,
            )
        )
        for idx in range(20):
            session.add(
                Topic(
                    id=100 + idx,
                    name=f"Тема {idx:02d}",
                    sort_order=idx,
                    is_active=True,
                    show_in_main_menu=False,
                    show_in_list=True,
                    system_prompt="Исходный промпт" if idx == 17 else None,
                )
            )
        for kb_idx in range(1, 18):
            session.add(KnowledgeBase(id=kb_idx, filename=f"tcm_guide_{kb_idx:02d}.txt", indexed_content="content"))
        for col_idx in range(1, 13):
            name = "Атлас <точек> & зон" if col_idx == 1 else f"Коллекция {col_idx:02d}"
            session.add(MediaCollection(id=col_idx, name=name))
        handler = AutomationHandler(id=50, name="Заявка ТКМ", is_active=False, include_main_dialogue=False)
        session.add(handler)
        campaign = FollowupCampaign(id=60, name="Дожим ТКМ", is_active=False, include_main_dialogue=False)
        session.add(campaign)
        session.add(RandomMessage(id=70, topic_id=117, content="Фраза 1"))
        session.add(
            AutomationStepTransition(
                id=80,
                user_id=ADMIN_ID,
                topic_id=117,
                previous_step="start",
                current_step="diagnosis",
                dialogue_id=1,
            )
        )
        await session.flush()
        await session.execute(event_handler_topic_association.insert().values(handler_id=50, topic_id=117))
        await session.execute(followup_campaign_topic_association.insert().values(campaign_id=60, topic_id=117))
        await session.commit()

    for mod in (database, handlers, admin_content_authoring, automation_admin, keyboards):
        monkeypatch.setattr(mod, "async_session_maker", factory, raising=False)
    monkeypatch.setattr(handlers, "OWNER_IDS", [ADMIN_ID])
    monkeypatch.setattr(handlers, "delete_message_after_delay", lambda *a, **kw: asyncio.sleep(0))

    real_sleep = asyncio.sleep

    async def _fast_sleep(_delay: float = 0) -> None:
        await real_sleep(0)

    monkeypatch.setattr(handlers.asyncio, "sleep", _fast_sleep)

    tg_session = _ValidatingTelegramSession()
    bot = Bot(token="123456:TEST_BOT_TOKEN", session=tg_session)

    orig_parents = (
        admin_content_authoring.router._parent_router,
        automation_admin.router._parent_router,
        handlers.router._parent_router,
    )
    admin_content_authoring.router._parent_router = None
    automation_admin.router._parent_router = None
    handlers.router._parent_router = None

    dp = Dispatcher(storage=MemoryStorage())
    # Exact production router registration order from main.py
    dp.include_router(admin_content_authoring.router)
    dp.include_router(automation_admin.router)
    dp.include_router(handlers.router)

    seq = 0
    tg_user = TgUser(id=ADMIN_ID, is_bot=False, first_name="Admin")
    current_message = Message(
        message_id=1,
        date=datetime.now(timezone.utc),
        chat=Chat(id=CHAT_ID, type=ChatType.PRIVATE),
        from_user=tg_user,
        text="root",
    )
    last_markup = None

    async def click_raw(data: str) -> list[TelegramMethod[Any]]:
        nonlocal seq, current_message, last_markup
        seq += 1
        before = len(tg_session.calls)
        cb = CallbackQuery(
            id=f"cb-{seq}",
            from_user=tg_user,
            chat_instance="ci",
            message=current_message,
            data=data,
        )
        result = await dp.feed_update(bot, Update(update_id=seq, callback_query=cb))
        assert result is not UNHANDLED, f"Callback {data!r} was NOT handled by any router!"
        new_calls = tg_session.calls[before:]
        for call in reversed(new_calls):
            if isinstance(call, EditMessageText) and call.reply_markup is not None:
                last_markup = call.reply_markup
                break
            if isinstance(call, SendMessage) and call.reply_markup is not None:
                last_markup = call.reply_markup
                current_message = current_message.model_copy(update={"message_id": tg_session._msg_seq})
                break
        return new_calls

    async def press(label_or_cb: str, *, by_callback: bool = False) -> list[TelegramMethod[Any]]:
        btns = _buttons(last_markup)
        if by_callback:
            match = next((b for b in btns if b.callback_data == label_or_cb), None)
            assert match is not None, f"Callback {label_or_cb!r} not visible in {[(b.text, b.callback_data) for b in btns]}"
        else:
            match = next((b for b in btns if label_or_cb in b.text), None)
            assert match is not None, f"Button containing {label_or_cb!r} not visible in {[(b.text, b.callback_data) for b in btns]}"
        return await click_raw(match.callback_data)

    async def send_text(text: str) -> list[TelegramMethod[Any]]:
        nonlocal seq, last_markup, current_message
        seq += 1
        before = len(tg_session.calls)
        msg = Message(
            message_id=500 + seq,
            date=datetime.now(timezone.utc),
            chat=Chat(id=CHAT_ID, type=ChatType.PRIVATE),
            from_user=tg_user,
            text=text,
        )
        await dp.feed_update(bot, Update(update_id=seq, message=msg))
        new_calls = tg_session.calls[before:]
        for call in reversed(new_calls):
            if isinstance(call, EditMessageText) and call.reply_markup is not None:
                last_markup = call.reply_markup
                current_message = current_message.model_copy(update={"message_id": call.message_id or current_message.message_id})
                break
            if isinstance(call, SendMessage) and call.reply_markup is not None:
                last_markup = call.reply_markup
                break
        return new_calls

    async def send_document(file_id: str, file_name: str, payload: bytes) -> list[TelegramMethod[Any]]:
        nonlocal seq, last_markup, current_message
        tg_session.file_contents[file_id] = payload
        seq += 1
        before = len(tg_session.calls)
        msg = Message(
            message_id=500 + seq,
            date=datetime.now(timezone.utc),
            chat=Chat(id=CHAT_ID, type=ChatType.PRIVATE),
            from_user=tg_user,
            document=Document(file_id=file_id, file_unique_id=f"u-{file_id}", file_name=file_name),
        )
        await dp.feed_update(bot, Update(update_id=seq, message=msg))
        new_calls = tg_session.calls[before:]
        for call in reversed(new_calls):
            if isinstance(call, EditMessageText) and call.reply_markup is not None:
                last_markup = call.reply_markup
                break
            if isinstance(call, SendMessage) and call.reply_markup is not None:
                last_markup = call.reply_markup
                current_message = current_message.model_copy(update={"message_id": tg_session._msg_seq})
                break
        return new_calls

    def visible_callbacks() -> list[str]:
        return [b.callback_data for b in _buttons(last_markup) if b.callback_data is not None]

    yield {
        "factory": factory,
        "session": tg_session,
        "dp": dp,
        "bot": bot,
        "click_raw": click_raw,
        "press": press,
        "send_text": send_text,
        "send_document": send_document,
        "visible_callbacks": visible_callbacks,
    }

    (
        admin_content_authoring.router._parent_router,
        automation_admin.router._parent_router,
        handlers.router._parent_router,
    ) = orig_parents
    await dp.storage.close()
    await bot.session.close()
    await engine.dispose()


def test_topic_navigation_helpers_contract():
    assert append_topic_page("edit_topic_18", 0) == "edit_topic_18"
    assert append_topic_page("edit_topic_18", -3) == "edit_topic_18"
    assert append_topic_page("edit_topic_18", 2) == "edit_topic_18_p_2"
    assert split_topic_page("edit_topic_18") == ("edit_topic_18", 0)
    assert split_topic_page("edit_topic_18_p_2") == ("edit_topic_18", 2)
    assert split_topic_page("topic_automation_handler_unlink_18_50_p_7") == ("topic_automation_handler_unlink_18_50", 7)
    assert topic_list_callback(3) == "admin_topics_page_3"
    assert topic_edit_callback(18, 0) == "edit_topic_18"
    assert topic_edit_callback(18, 2) == "edit_topic_18_p_2"
    assert topic_languages_callback(18, "en", 2) == "ca:view:topic:18:en:2"


@pytest.mark.ui_journey
@pytest.mark.asyncio
@pytest.mark.parametrize("multilingual", [False, True])
async def test_topic_editor_is_unified_and_preserves_page_across_every_button(topic_env, multilingual: bool):
    factory = topic_env["factory"]
    click_raw = topic_env["click_raw"]
    press = topic_env["press"]
    send_text = topic_env["send_text"]

    async with factory() as db:
        cfg = await db.get(BotGeneralConfig, 1)
        cfg.multilingual_authoring_enabled = multilingual
        await db.commit()

    # Page 0 -> Page 1 -> Open Topic 117 ("Тема 17", on page 1)
    calls = await click_raw("admin_topics_page_0")
    assert "Стр. 1/2" in (_last_screen(calls).text or "")

    calls = await press("Далее ➡️")
    page1 = _last_screen(calls)
    assert "Стр. 2/2" in (page1.text or "")

    # Topic list-level actions preserve page 1 (including move up/down, back to page 0, and creating a topic)
    calls = await press("move_topic_up_117_1", by_callback=True)
    assert "Стр. 2/2" in (_last_screen(calls).text or "")
    calls = await press("move_topic_down_117_1", by_callback=True)
    assert "Стр. 2/2" in (_last_screen(calls).text or "")
    calls = await press("Темы диалогов:")
    assert "Стр. 2/2" in (_last_screen(calls).text or "")
    calls = await press("Кнопка тем:")
    assert "Стр. 2/2" in (_last_screen(calls).text or "")
    calls = await press("➕ Создать новую тему")
    assert "Введите название для новой темы" in (_last_screen(calls).text or "")
    calls = await press("Назад")
    assert "Стр. 2/2" in (_last_screen(calls).text or "")
    calls = await press("⬅️ Назад")
    assert "Стр. 1/2" in (_last_screen(calls).text or "")
    calls = await press("Далее ➡️")
    assert "Стр. 2/2" in (_last_screen(calls).text or "")

    # Open Topic 117 from page 1 -> MUST always be canonical full editor with single back button to page 1
    visible_callbacks = topic_env["visible_callbacks"]
    calls = await press("Тема 17")
    card_screen = _last_screen(calls)
    _assert_canonical_topic_editor(card_screen, topic_id=117, expected_page=1, multilingual=multilingual)
    expected_card_callbacks = set(visible_callbacks())
    assert len(expected_card_callbacks) == (20 if multilingual else 19)
    pressed_card_callbacks: set[str] = set()

    async def press_card(label_or_cb: str, *, by_callback: bool = False) -> list[TelegramMethod[Any]]:
        if by_callback:
            pressed_card_callbacks.add(label_or_cb)
        else:
            # resolve before pressing so we record the exact callback_data from the card
            screen = _last_screen(topic_env["session"].calls)
            match = next(b for b in _buttons(screen.reply_markup) if label_or_cb in b.text)
            pressed_card_callbacks.add(match.callback_data)
        return await press(label_or_cb, by_callback=by_callback)

    # All 5 toggles preserve page 1
    for cb in (
        "toggle_topic_activity_117_p_1",
        "toggle_topic_admin_only_117_p_1",
        "toggle_topic_display_menu_117_p_1",
        "toggle_topic_display_list_117_p_1",
        "toggle_topic_auto_start_117_p_1",
    ):
        calls = await press_card(cb, by_callback=True)
        _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # Name: cancel -> save (must NOT jump to resource_card even when multilingual=True!)
    calls = await press_card("✏️ Название")
    assert "Введите новое название" in (_last_screen(calls).text or "")
    calls = await press("Назад")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    calls = await press("✏️ Название")
    async with factory() as db:
        rev_before = (await db.get(BotGeneralConfig, 1)).translations_revision
    calls = await send_text("Тема 17 <Инь & Ян>")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)
    assert "Тема 17 &lt;Инь &amp; Ян&gt;" in (_last_screen(calls).text or "")
    async with factory() as db:
        assert (await db.get(BotGeneralConfig, 1)).translations_revision == rev_before + 1

    # Intro & action button fields: cancel + save + clear
    for label, value in (
        ("💬 Приветственное сообщение", "Привет!"),
        ("🔘 Название кнопки действия", "Старт"),
        ("📩 Текст кнопки действия", "Начать разбор"),
    ):
        await press_card(label)
        calls = await press("Назад")
        _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)
        await press_card(label)
        calls = await send_text(value)
        _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    calls = await press_card("🗑️ Удалить кнопку действия")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # Prompt: open -> download -> cancel -> open -> save -> open -> reset
    await press_card("📝 Системный промпт")
    calls = await press("📥 Скачать промпт")
    assert any(isinstance(c, SendDocument) for c in calls)
    calls = await press("⬅️ Назад")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    await press_card("📝 Системный промпт")
    calls = await send_text("Новый промпт")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    await press_card("📝 Системный промпт")
    calls = await press("🗑️ Сбросить промпт")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # Random phrases: open -> upload cancel -> upload .txt -> clear twice (idempotent!) -> back
    send_document = topic_env["send_document"]
    await press_card("🎲 Случайные фразы")
    await press("📥 Загрузить файл")
    await press("⬅️ Отмена")
    await press("📥 Загрузить файл")
    await send_document("phrases-doc-1", "phrases.txt", "Новая фраза\n".encode("utf-8"))
    await press("🗑️ Очистить все фразы")
    await press("🗑️ Очистить все фразы")
    calls = await press("⬅️ Назад к теме")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # KB files: paginate page 0 -> 1 -> toggle -> noop -> back to page 0 -> back to topic (still page 1!)
    await press_card("📎 Привязать файлы БЗ")
    await press("➡️")
    await press("tcm_guide_16.txt")
    await press("noop", by_callback=True)
    await press("⬅️")
    await press("tcm_guide_01.txt")
    calls = await press("⬅️ Назад к теме")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # Collections (with HTML chars in name!): paginate page 0 -> 1 -> toggle -> noop -> back to topic
    await press_card("🎨 Привязать коллекции")
    await press("➡️")
    await press("Коллекция 11")
    await press("noop", by_callback=True)
    await press("⬅️")
    await press("Атлас <точек> & зон")
    calls = await press("⬅️ Назад к теме")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # Automation handlers: open -> open existing handler -> back -> unlink -> add & create -> back -> back
    await press_card("⚡ Обработчики событий")
    await press("Заявка ТКМ")
    await press("⬅️ Назад")
    await press("✖️ Отвязать")
    await press("➕ Новый обработчик")
    await press("⬅️ Назад")
    await press("➕ Новый обработчик")
    await send_text("Новый обработчик ТКМ")
    await press("⬅️ Назад")
    calls = await press("⬅️ Назад")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # Followup campaigns: open -> open existing -> back -> unlink -> add cancel -> add & create -> back -> back
    await press_card("💬 Догоняющие сообщения")
    await press("Дожим ТКМ")
    await press("⬅️ Назад")
    await press("✖️ Отвязать")
    await press("➕ Новая цепочка")
    await press("⬅️ Назад")
    await press("➕ Новая цепочка")
    await send_text("Новая цепочка ТКМ")
    await press("⬅️ Назад")
    calls = await press("⬅️ Назад")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # Stage stats: open -> stage users -> back to stats -> back to topic
    await press_card("📊 Статистика этапов")
    await press("diagnosis")
    await press("⬅️ Назад")
    calls = await press("⬅️ Назад")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    if multilingual:
        await press_card("🌐 Редактировать языки")
        calls = await press("⬅️ Назад к теме")
        _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=True)

    # Delete cancel -> back to topic (still page 1)
    await press_card("🗑️ Удалить тему")
    calls = await press("❌ Отмена")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=multilingual)

    # Finally press ⬅️ К списку тем -> lands back on page 1, and prove 100% of card buttons were exercised!
    calls = await press_card("⬅️ К списку тем")
    assert "Стр. 2/2" in (_last_screen(calls).text or "")
    assert pressed_card_callbacks == expected_card_callbacks, f"Unpressed card buttons: {expected_card_callbacks - pressed_card_callbacks}"

    # When multilingual=False, rename topics button on page 1 -> cancel & save return to page 1; create topic & return to admin_panel
    if not multilingual:
        await press("Название кнопки тем:")
        calls = await press("Назад")
        assert "Стр. 2/2" in (_last_screen(calls).text or "")
        await press("Название кнопки тем:")
        calls = await send_text("Все темы")
        assert "Стр. 2/2" in (_last_screen(calls).text or "")
        await press("➕ Создать новую тему")
        calls = await send_text("Новая тема <20> & 1")
        assert "Стр. 1/2" in (_last_screen(calls).text or "")
        assert any("Новая тема <20> & 1" in b.text for b in _buttons(_last_screen(calls).reply_markup))
    else:
        calls = await press("Название кнопки тем:")
        assert _last_screen(calls).reply_markup is not None
        await press("English")
        await press("Изменить:")
        await press("Отмена")
        calls = await press("⬅️ К списку тем")
        assert "Стр. 2/2" in (_last_screen(calls).text or "")

    calls = await press("⬅️ В админ-панель")
    assert "админ-панель" in (_last_screen(calls).text or "").lower()


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_topic_languages_second_level_and_stale_redirects(topic_env):
    factory = topic_env["factory"]
    click_raw = topic_env["click_raw"]
    press = topic_env["press"]
    send_text = topic_env["send_text"]

    async with factory() as db:
        cfg = await db.get(BotGeneralConfig, 1)
        cfg.multilingual_authoring_enabled = True
        await db.commit()

    await click_raw("admin_topics_page_0")
    await press("Далее ➡️")
    calls = await press("Тема 17")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=True)

    # Enter 2nd-level languages screen
    calls = await press("🌐 Редактировать языки")
    lang_screen = _last_screen(calls)
    assert "🌐 Языки темы #117" in (lang_screen.text or "")
    assert "Тема 17" in (lang_screen.text or "")
    lang_cbs = [b.callback_data for b in _buttons(lang_screen.reply_markup)]
    # No duplicate main topic editor buttons on languages screen
    for forbidden_prefix in ("toggle_topic_", "edit_topic_prompt_", "delete_topic_", "admin_topics_page_", "ca:list:"):
        assert not any((cb or "").startswith(forbidden_prefix) for cb in lang_cbs), f"Leaked button {forbidden_prefix} in {lang_cbs}"
    assert "edit_topic_117_p_1" in lang_cbs

    # Switch to English -> cancel edit -> stays on English tab (page 1)
    calls = await press("English")
    assert "English" in (_last_screen(calls).text or "")
    assert "Перевод не задан" in (_last_screen(calls).text or "")
    await press("Изменить: Название")
    calls = await press("Отмена")
    en_screen = _last_screen(calls)
    assert "English" in (en_screen.text or "")
    assert "edit_topic_117_p_1" in {b.callback_data for b in _buttons(en_screen.reply_markup)}

    # Edit English name -> RU unchanged, EN saved -> click return button -> lands on EN tab (page 1)
    await press("Изменить: Название")
    calls = await send_text("Topic 17 EN")
    saved_screen = _last_screen(calls)
    assert "Сохранено" in (saved_screen.text or "")
    assert any(b.callback_data == "ca:view:topic:117:en:1" for b in _buttons(saved_screen.reply_markup))

    async with factory() as db:
        topic = await db.get(Topic, 117)
        assert topic.name == "Тема 17"
        assert (await read_content_value(db, "topic", topic, "name", "en")).text == "Topic 17 EN"

    calls = await press("ca:view:topic:117:en:1", by_callback=True)
    assert "Topic 17 EN" in (_last_screen(calls).text or "")

    # Edit remaining 3 localized fields (Описание, Стартовое сообщение, Кнопка старта) & switch Português/Русский
    for field_label, val in (
        ("Изменить: Описание", "Desc EN"),
        ("Изменить: Стартовое сообщение", "Welcome <b>EN</b>"),
        ("Изменить: Кнопка старта", "Start EN"),
    ):
        await press(field_label)
        await press("Отмена")
        await press(field_label)
        await send_text(val)
        await press("⬅️ К языкам темы")
    calls = await press("Português")
    assert "Português" in (_last_screen(calls).text or "")
    await press("Русский")
    # Clicking already-active locale tab twice must not crash with "message is not modified"
    await press("Русский")

    # Trigger needs_review on EN name (by changing RU name) -> confirm via ca:confirm stays on EN page 1
    await press("English")
    async with factory() as db:
        t = await db.get(Topic, 117)
        t.name = "Тема 17 Новая RU"
        await db.commit()
    await press("Изменить: Название")
    calls = await press("Подтвердить перевод")
    assert "English" in (_last_screen(calls).text or "")
    assert "edit_topic_117_p_1" in {b.callback_data for b in _buttons(_last_screen(calls).reply_markup)}

    calls = await press("⬅️ Назад к теме")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=True)
    calls = await press("⬅️ К списку тем")
    assert "Стр. 2/2" in (_last_screen(calls).text or "")

    # Turn OFF multilingual mid-edit -> ca:confirm and text submit do NOT mutate EN translation
    await click_raw("admin_topics_page_1")
    await press("Тема 17 Новая RU")
    await press("🌐 Редактировать языки")
    await press("English")
    async with factory() as db:
        t = await db.get(Topic, 117)
        t.name = "Тема 17 RU v3"
        await db.commit()
    await press("Изменить: Название")
    async with factory() as db:
        cfg = await db.get(BotGeneralConfig, 1)
        cfg.multilingual_authoring_enabled = False
        await db.commit()
    calls = await press("Подтвердить перевод")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=False)
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in calls)
    async with factory() as db:
        t = await db.get(Topic, 117)
        val = await read_content_value(db, "topic", t, "name", "en")
        assert val.text == "Topic 17 EN"
        assert val.needs_review is True

    # Re-enable, open edit, turn OFF mid-edit, submit text -> rejected without saving, offers "Открыть тему"
    async with factory() as db:
        cfg = await db.get(BotGeneralConfig, 1)
        cfg.multilingual_authoring_enabled = True
        await db.commit()
    await click_raw("ca:edit:topic:117:en:0:1")
    async with factory() as db:
        cfg = await db.get(BotGeneralConfig, 1)
        cfg.multilingual_authoring_enabled = False
        await db.commit()
    calls = await send_text("Should Not Save EN")
    assert any(isinstance(c, SendMessage) and "не сохранены" in (c.text or "") for c in calls)
    async with factory() as db:
        t = await db.get(Topic, 117)
        assert (await read_content_value(db, "topic", t, "name", "en")).text == "Topic 17 EN"

    # Turn OFF multilingual -> stale ca:view/locale/edit redirect cleanly to canonical editor on page 1
    for stale_cb in ("ca:view:topic:117:en:1", "ca:locale:topic:117:en:1", "ca:edit:topic:117:en:0:1"):
        calls = await click_raw(stale_cb)
        _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=False)
        assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in calls)

    # Legacy ca:list:topic:1 delegates to canonical topic list on page 1
    calls = await click_raw("ca:list:topic:1")
    list_screen = _last_screen(calls)
    assert "Управление темами диалогов (Стр. 2/2)" in (list_screen.text or "")

    # Legacy ca:new:topic cancel returns to canonical topic list; submit opens canonical topic editor
    async with factory() as db:
        cfg = await db.get(BotGeneralConfig, 1)
        cfg.multilingual_authoring_enabled = True
        await db.commit()
    await click_raw("ca:new:topic")
    calls = await press("Отмена")
    assert "Управление темами диалогов" in (_last_screen(calls).text or "")
    await click_raw("ca:new:topic")
    calls = await send_text("Новая тема через CA")
    saved = _last_screen(calls)
    open_btn = next(b for b in _buttons(saved.reply_markup) if b.callback_data and b.callback_data.startswith("edit_topic_"))
    new_tid = int(open_btn.callback_data.rsplit("_", 1)[-1])
    calls = await click_raw(open_btn.callback_data)
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=new_tid, expected_page=0, multilingual=True)


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_delete_topic_on_page_1_preserves_or_clamps_page(topic_env):
    factory = topic_env["factory"]
    click_raw = topic_env["click_raw"]
    press = topic_env["press"]

    # Delete 4 of 5 items on page 1 directly so only 2 remain (115, 116)
    async with factory() as db:
        for tid in (117, 118, 119):
            obj = await db.get(Topic, tid)
            if obj is not None:
                await db.delete(obj)
        await db.commit()

    await click_raw("admin_topics_page_1")
    await press("Тема 16")
    await press("🗑️ Удалить тему")
    calls = await press("✅ Да, удалить тему")
    assert "Стр. 2/2" in (_last_screen(calls).text or "")

    # Now delete the last remaining topic on page 1 -> clamps cleanly to page 0 (Стр. 1/1)
    await press("Тема 15")
    await press("🗑️ Удалить тему")
    calls = await press("✅ Да, удалить тему")
    assert "Стр. 1/1" in (_last_screen(calls).text or "")
    async with factory() as db:
        remaining = (await db.execute(select(Topic))).scalars().all()
        assert len(remaining) == 15


def test_worst_case_topic_keyboards_fit_telegram_limits():
    cfg = SubscriptionConfig(id=1, topics_enabled=True, topics_btn_on_top=True, topics_btn_name="Очень длинное название кнопки " * 5)
    topics = [
        Topic(id=2_147_483_600 + i, name=f"Тема 🌿 {'Длинная' * 20} #{i}", is_active=(i % 2 == 0), admin_only=(i % 3 == 0))
        for i in range(15)
    ]
    list_markup = keyboards.topics_admin_list_keyboard(topics, page=999, total_pages=1000, config=cfg)
    _assert_inline_keyboard_limits(list_markup)

    edit_markup = keyboards.edit_topic_keyboard(2_147_483_647, True, True, True, True, True, page=9999, show_languages=True)
    _assert_inline_keyboard_limits(edit_markup)
    assert len(_buttons(edit_markup)) == 20
    assert all(len(row) == 1 for row in edit_markup.inline_keyboard)

    kb_files = [KnowledgeBase(id=2_147_483_600 + i, filename=f"guide_{i}_" + "x" * 40) for i in range(15)]
    _assert_inline_keyboard_limits(keyboards.assign_kb_to_topic_keyboard(2_147_483_647, kb_files, {2_147_483_600}, 99, 100, topic_page=9999))

    colls = [{"id": 2_147_483_600 + i, "name": f"Коллекция {i} (99)"} for i in range(10)]
    _assert_inline_keyboard_limits(keyboards.assign_collections_to_topic_keyboard(2_147_483_647, colls, {2_147_483_600}, 99, 100, topic_page=9999))


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_automation_condition_edit_stage_pagination_and_deleted_topic_recovery(topic_env):
    factory = topic_env["factory"]
    click_raw = topic_env["click_raw"]
    press = topic_env["press"]
    send_text = topic_env["send_text"]

    async with factory() as db:
        db.add(AutomationCondition(id=501, handler_id=50, condition_type="event", expected_value="old_event", sort_order=0))
        # 10 distinct steps (page size 8 -> 2 pages) and 12 users on step "step_00" (page size 10 -> 2 pages)
        for u_idx in range(1, 13):
            uid = 900 + u_idx
            db.add(User(id=uid, first_name=f"U{u_idx}"))
            db.add(
                AutomationStepTransition(
                    user_id=uid,
                    topic_id=117,
                    previous_step="start",
                    current_step="step_00",
                    dialogue_id=1,
                )
            )
        for s_idx in range(1, 10):
            db.add(
                AutomationStepTransition(
                    user_id=901,
                    topic_id=117,
                    previous_step=f"step_{s_idx - 1:02d}",
                    current_step=f"step_{s_idx:02d}",
                    dialogue_id=1,
                )
            )
        await db.commit()

    # Open topic 117 from page 1 -> stage stats paginate -> open step_00 users -> paginate -> back to topic (still page 1!)
    await click_raw("edit_topic_117_p_1")
    await press("📊 Статистика этапов")
    calls = await press("➡️")
    assert any(b.callback_data == "topic_automation_stats_page_117_0_p_1" for b in _buttons(_last_screen(calls).reply_markup))
    await press("⬅️")
    await press("step_00")
    calls = await press("➡️")
    assert any((b.callback_data or "").endswith("_t_p_1") for b in _buttons(_last_screen(calls).reply_markup))
    await press("⬅️")
    await press("⬅️ Назад")
    calls = await press("⬅️ Назад")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=False)

    # Edit an automation condition on handler 50 from topic 117 page 1 -> Back preserves topic 117 & page 1
    await press("⚡ Обработчики событий")
    await press("Заявка ТКМ")
    await click_raw("automation_condition_edit_50_501")
    calls = await send_text("new_event")
    handler_screen = _last_screen(calls)
    assert any(b.callback_data == "topic_automation_handlers_117_p_1" for b in _buttons(handler_screen.reply_markup))
    await press("topic_automation_handlers_117_p_1", by_callback=True)
    calls = await press("⬅️ Назад")
    _assert_canonical_topic_editor(_last_screen(calls), topic_id=117, expected_page=1, multilingual=False)

    # Deleted topic / deleted KB file recover cleanly with a Back button (no AttributeError or duplicate-click crash)
    missing_id = 999_999
    for cb in (
        f"edit_topic_prompt_{missing_id}_p_1",
        f"topic_random_phrases_{missing_id}_p_1",
        f"topic_random_phrases_{missing_id}_p_1",
        f"assign_kb_topic_{missing_id}_page_0_p_1",
        f"confirm_delete_topic_{missing_id}_p_1",
    ):
        calls = await click_raw(cb)
        screen = _last_screen(calls)
        assert any(b.callback_data == "admin_topics_page_1" for b in _buttons(screen.reply_markup)), (
            f"Missing back button to page 1 for {cb}: {screen.reply_markup}"
        )
    calls_back = await press("⬅️ К списку тем")
    assert "Стр. 2/2" in (_last_screen(calls_back).text or "")
    calls_missing_kb = await click_raw("kb_topic_add_117_999999_0_p_1")
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in calls_missing_kb)

