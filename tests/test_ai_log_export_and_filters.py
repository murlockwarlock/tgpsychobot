"""Real Dispatcher + SQLite E2E journeys for AI log export reliability, MSK custom dates, and checkbox selection."""

from __future__ import annotations

import base64
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
from typing import Any
import zipfile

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
    GetMe,
    SendDocument,
    SendMessage,
    TelegramMethod,
)
from aiogram.types import (
    BufferedInputFile,
    FSInputFile,
    CallbackQuery,
    Chat,
    Document,
    InlineKeyboardButton,
    Message,
    Update,
    User as TgUser,
)
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ai_log_export import (
    export_ai_logs_to_zip,
    build_telegram_manifest_entry,
    build_ai_log_detail_callback,
    build_ai_logs_date_prompt_callback,
    build_ai_logs_export_callback,
    build_ai_logs_export_next_callback,
    build_ai_logs_export_selected_callback,
    build_ai_logs_list_callback,
    build_ai_logs_select_enter_callback,
    build_ai_logs_select_exit_callback,
    build_ai_logs_toggle_callback,
    decode_period_token,
    encode_period_token,
    msk_date_range_to_utc_bounds,
    parse_ai_logs_compact_callback,
    parse_msk_date_range,
)
import database
from database import AIConfig, AILog, Base, User
import handlers
import keyboards
from max_messenger_bot.models import MAX_ID_OFFSET

ADMIN_ID = 100
INTRUDER_ID = 200
USER_A = 101
USER_B = 102
CHAT_ID = 100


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


def _assert_inline_keyboard_limits(markup) -> str:
    total = 0
    for row in markup.inline_keyboard:
        assert 1 <= len(row) <= 8, f"Row must have 1..8 buttons, got {len(row)}: {[b.text for b in row]}"
        for btn in row:
            total += 1
            assert btn.text and btn.text.strip(), f"Empty button text in {btn!r}"
            if btn.callback_data is not None:
                encoded = btn.callback_data.encode("utf-8")
                assert 1 <= len(encoded) <= 64, f"Callback exceeds 64 bytes ({len(encoded)}): {btn.callback_data!r}"
    assert total <= 100, f"InlineKeyboardMarkup exceeds 100 buttons: {total}"
    raw_json = markup.model_dump_json(exclude_none=True)
    assert len(raw_json.encode("utf-8")) <= 10_240, f"reply_markup JSON exceeds 10 KB: {len(raw_json.encode('utf-8'))}"
    return raw_json


class _ValidatingDocSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[TelegramMethod[Any]] = []
        self.fail_next_send_document: Exception | None = None
        self._msg_seq = 100
        self._last_rendered: dict[tuple[int, int], tuple[str, str]] = {}
        self._answered_query_ids: set[str] = set()

    async def close(self) -> None:
        return None

    async def make_request(self, bot: Bot, method: TelegramMethod[Any], timeout: int | None = None) -> Any:
        markup = getattr(method, "reply_markup", None)
        markup_json = ""
        if markup is not None and getattr(markup, "inline_keyboard", None) is not None:
            markup_json = _assert_inline_keyboard_limits(markup)
        if isinstance(method, (EditMessageText, SendMessage)) and method.text is not None:
            assert _utf16_len(method.text) <= 4096
            parse_mode = getattr(method, "parse_mode", None)
            if parse_mode in (None, "HTML", "html") or str(parse_mode).endswith("DEFAULT"):
                parser = _StrictTelegramHTMLParser()
                parser.feed(method.text)
                parser.close()
                assert not parser.stack, f"Unclosed HTML tags: {parser.stack}\n{method.text}"
        if isinstance(method, SendDocument) and method.caption is not None:
            assert _utf16_len(method.caption) <= 1024
        if isinstance(method, AnswerCallbackQuery) and method.text is not None:
            assert len(method.text) <= 200

        self.calls.append(method)
        now = datetime.now(timezone.utc)
        if isinstance(method, SendDocument) and self.fail_next_send_document is not None:
            exc = self.fail_next_send_document
            self.fail_next_send_document = None
            raise exc
        if isinstance(method, GetMe):
            return TgUser(id=999, is_bot=True, first_name="SAM", username="sam_bot")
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
            if isinstance(method.document, FSInputFile):
                doc_path = Path(method.document.path)
                assert doc_path.exists(), f"FSInputFile missing at send time: {doc_path}"
                method = method.model_copy(
                    update={"document": BufferedInputFile(doc_path.read_bytes(), filename=method.document.filename or doc_path.name)}
                )
                self.calls[-1] = method
            else:
                assert isinstance(method.document, BufferedInputFile)
            return Message(
                message_id=self._msg_seq,
                date=now,
                chat=Chat(id=int(method.chat_id), type=ChatType.PRIVATE),
                document=Document(file_id="doc-1", file_unique_id="u-1", file_name=method.document.filename),
                caption=method.caption,
                reply_markup=method.reply_markup,
            ).as_(bot)
        return True

    async def stream_content(self, url: str, headers: dict[str, Any] | None = None, timeout: int = 30, chunk_size: int = 65536, raise_for_status: bool = True):
        if False:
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


def _read_zip_ids(doc_call: SendDocument) -> tuple[list[int], list[dict[str, Any]], set[str]]:
    with zipfile.ZipFile(io.BytesIO(doc_call.document.data), "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        return [int(item["id"]) for item in manifest], manifest, set(zf.namelist())


def test_msk_date_range_parsing_and_utc_bounds():
    assert parse_msk_date_range("15.12.2026") == (date(2026, 12, 15), date(2026, 12, 15))
    assert parse_msk_date_range(" 10.12.2026 - 15.12.2026 ") == (date(2026, 12, 10), date(2026, 12, 15))
    assert parse_msk_date_range("10.12.2026-15.12.2026") == (date(2026, 12, 10), date(2026, 12, 15))
    start_utc, end_utc = msk_date_range_to_utc_bounds(date(2026, 12, 15), date(2026, 12, 15))
    assert start_utc == datetime(2026, 12, 14, 21, 0, 0)
    assert end_utc == datetime(2026, 12, 15, 21, 0, 0)

    for bad in (
        "",
        "15-12-2026",
        "2026-12-15",
        "31.02.2026",
        "16.12.2026 - 15.12.2026",
        "15.12.26",
        "abc",
        "01.01.0001",
        "31.12.9999",
        "01.01.0999",
    ):
        with pytest.raises(ValueError):
            parse_msk_date_range(bad)

    for bad_date in (date(1, 1, 1), date(999, 1, 1), date(9999, 12, 31)):
        with pytest.raises(ValueError):
            msk_date_range_to_utc_bounds(bad_date, bad_date)
        with pytest.raises(ValueError):
            encode_period_token("custom", bad_date, bad_date)

    tok = encode_period_token("custom", date(2026, 12, 10), date(2026, 12, 15))
    assert tok == "20261210.20261215"
    assert decode_period_token(tok) == ("custom", date(2026, 12, 10), date(2026, 12, 15))
    for bad_tok in ("20261216.20261215", "00010101.00010101", "99991231.99991231"):
        with pytest.raises(ValueError):
            decode_period_token(bad_tok)


def test_compact_callbacks_roundtrip_and_fit_64_bytes_for_huge_ids():
    huge_uid = 9_223_372_036_854_775_807
    huge_log_id = 2_147_483_647
    d_from, d_to = date(2026, 12, 1), date(2026, 12, 31)
    generated = [
        build_ai_logs_list_callback(page=999, filter_user_id=huge_uid, period="custom", date_from=d_from, date_to=d_to, request_type="followup", status="success", selecting=True),
        build_ai_logs_list_callback(page=999, filter_user_id=huge_uid, period="today", request_type="followup", status="success"),
        build_ai_log_detail_callback(huge_log_id, page=999, filter_user_id=huge_uid, period="custom", date_from=d_from, date_to=d_to, request_type="followup", status="success"),
        build_ai_logs_export_callback(filter_user_id=huge_uid, period="custom", date_from=d_from, date_to=d_to, request_type="followup", status="success"),
        build_ai_logs_export_next_callback(huge_log_id, filter_user_id=huge_uid, period="custom", date_from=d_from, date_to=d_to, request_type="followup", status="success"),
        build_ai_logs_export_selected_callback(filter_user_id=huge_uid, before_id=huge_log_id),
        build_ai_logs_select_enter_callback(page=999, filter_user_id=huge_uid, period="custom", date_from=d_from, date_to=d_to, request_type="followup", status="success"),
        build_ai_logs_select_exit_callback(page=999, filter_user_id=huge_uid, period="custom", date_from=d_from, date_to=d_to, request_type="followup", status="success"),
        build_ai_logs_toggle_callback(huge_log_id, page=999, filter_user_id=huge_uid, period="custom", date_from=d_from, date_to=d_to, request_type="followup", status="success"),
        build_ai_logs_date_prompt_callback(page=999, filter_user_id=huge_uid, period="custom", date_from=d_from, date_to=d_to, request_type="followup", status="success", selecting=True),
    ]
    for cb in generated:
        assert len(cb.encode("utf-8")) <= 64, f"Too long ({len(cb)}): {cb}"
        if cb.startswith("ail:"):
            parsed = parse_ai_logs_compact_callback(cb)
            assert parsed.filter_user_id == huge_uid

    for malformed in ("ail:", "ail:unknown", "ail:l:0:-1:all:aa:0", "ail:l:0:0:bad:aa:0", "ail:l:0:0:all:zz:0", "ail:l:0:0:all:aa:9"):
        with pytest.raises(ValueError):
            parse_ai_logs_compact_callback(malformed)


@pytest_asyncio.fixture
async def logs_env(monkeypatch, tmp_path):
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = sessionmaker(engine, class_=database.AsyncSession, expire_on_commit=False)

    async with factory() as session:
        session.add_all([
            User(id=ADMIN_ID, first_name="Admin", is_admin=True),
            User(id=INTRUDER_ID, first_name="Intruder", is_admin=False),
            User(id=USER_A, first_name="Alice"),
            User(id=USER_B, first_name="Bob"),
        ])
        await session.commit()

    monkeypatch.setattr(database, "async_session_maker", factory)
    monkeypatch.setattr(handlers, "async_session_maker", factory)
    monkeypatch.setattr(keyboards, "async_session_maker", factory)
    monkeypatch.setattr(handlers, "OWNER_IDS", [ADMIN_ID])
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_TMP_DIR", str(tmp_path))
    handlers._ACTIVE_AI_LOG_EXPORTS.clear()

    tg_session = _ValidatingDocSession()
    bot = Bot(token="123456:TEST_BOT_TOKEN", session=tg_session)
    orig_parent = handlers.router._parent_router
    handlers.router._parent_router = None
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(handlers.router)

    seq = 0
    current_message = Message(
        message_id=1,
        date=datetime.now(timezone.utc),
        chat=Chat(id=CHAT_ID, type=ChatType.PRIVATE),
        from_user=TgUser(id=ADMIN_ID, is_bot=False, first_name="Admin"),
        text="root",
    )
    last_markup = None

    async def click_raw(data: str, *, user_id: int = ADMIN_ID) -> list[TelegramMethod[Any]]:
        nonlocal seq, last_markup
        seq += 1
        before = len(tg_session.calls)
        msg = current_message if user_id == ADMIN_ID else current_message.model_copy(
            update={"chat": Chat(id=user_id, type=ChatType.PRIVATE), "from_user": TgUser(id=user_id, is_bot=False, first_name="U")}
        )
        cb = CallbackQuery(
            id=f"cb-{seq}",
            from_user=TgUser(id=user_id, is_bot=False, first_name="U"),
            chat_instance="ci",
            message=msg,
            data=data,
        )
        result = await dp.feed_update(bot, Update(update_id=seq, callback_query=cb))
        if user_id == ADMIN_ID:
            assert result is not UNHANDLED, f"Callback {data!r} was NOT handled by any router!"
        new_calls = tg_session.calls[before:]
        if user_id == ADMIN_ID:
            for call in reversed(new_calls):
                if isinstance(call, (EditMessageText, SendMessage)) and call.reply_markup is not None:
                    last_markup = call.reply_markup
                    break
        return new_calls

    async def press(label_or_cb: str, *, by_callback: bool = False) -> list[TelegramMethod[Any]]:
        btns = _buttons(last_markup)
        if by_callback:
            match = next((b for b in btns if b.callback_data == label_or_cb), None)
            assert match is not None, f"Callback {label_or_cb!r} missing from {[(b.text, b.callback_data) for b in btns]}"
        else:
            match = next((b for b in btns if label_or_cb in b.text), None)
            assert match is not None, f"Button {label_or_cb!r} missing from {[(b.text, b.callback_data) for b in btns]}"
        return await click_raw(match.callback_data)

    async def send_text(text: str | None, *, user_id: int = ADMIN_ID) -> list[TelegramMethod[Any]]:
        nonlocal seq, last_markup
        seq += 1
        before = len(tg_session.calls)
        msg = Message(
            message_id=500 + seq,
            date=datetime.now(timezone.utc),
            chat=Chat(id=user_id, type=ChatType.PRIVATE),
            from_user=TgUser(id=user_id, is_bot=False, first_name="U"),
            text=text,
        )
        await dp.feed_update(bot, Update(update_id=seq, message=msg))
        new_calls = tg_session.calls[before:]
        if user_id == ADMIN_ID:
            for call in reversed(new_calls):
                if isinstance(call, (EditMessageText, SendMessage)) and call.reply_markup is not None:
                    last_markup = call.reply_markup
                    break
        return new_calls

    def visible_callbacks() -> list[str]:
        return [b.callback_data for b in _buttons(last_markup) if b.callback_data is not None]

    yield {
        "factory": factory,
        "session": tg_session,
        "dp": dp,
        "bot": bot,
        "tmp_path": tmp_path,
        "click_raw": click_raw,
        "press": press,
        "send_text": send_text,
        "visible_callbacks": visible_callbacks,
    }

    handlers.router._parent_router = orig_parent
    handlers._ACTIVE_AI_LOG_EXPORTS.clear()
    await dp.storage.close()
    await bot.session.close()
    await engine.dispose()


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_custom_msk_date_range_navigation_detail_back_and_export(logs_env):
    factory = logs_env["factory"]
    click_raw = logs_env["click_raw"]
    press = logs_env["press"]
    send_text = logs_env["send_text"]
    tmp_path = logs_env["tmp_path"]
    dp = logs_env["dp"]
    bot = logs_env["bot"]

    # MSK = UTC+3: 15.12.2026 MSK is [2026-12-14 21:00:00 UTC, 2026-12-15 21:00:00 UTC)
    async with factory() as db:
        db.add_all([
            AILog(id=1, user_id=USER_A, provider="DeepSeek", model="m1", raw_response="before", created_at=datetime(2026, 12, 14, 20, 59, 59, 999999), request_type="chat", status="error"),
            AILog(id=2, user_id=USER_A, provider="DeepSeek", model="m2", raw_response="start", created_at=datetime(2026, 12, 14, 21, 0, 0), request_type="chat", status="error"),
            AILog(id=3, user_id=USER_A, provider="OpenRouter", model="m3", raw_response="end", created_at=datetime(2026, 12, 15, 20, 59, 59, 999999), request_type="chat", status="error"),
            AILog(id=4, user_id=USER_A, provider="DeepSeek", model="m4", raw_response="after", created_at=datetime(2026, 12, 15, 21, 0, 0), request_type="chat", status="error"),
            AILog(id=5, user_id=USER_A, provider="DeepSeek", model="m5", raw_response="followup", created_at=datetime(2026, 12, 15, 10, 0, 0), request_type="followup", status="error"),
        ])
        await db.commit()

    # Open filtered list for USER_A: 7d + chat + error
    calls = await click_raw(f"admin_user_ai_logs_{USER_A}_0_7d_chat_error")
    assert "7 дней" in (_last_screen(calls).text or "")

    # Open date prompt -> cancel returns to exact same filter and clears FSM
    calls = await press("📅 Даты")
    assert "Фильтр логов по датам (МСК)" in (_last_screen(calls).text or "")
    fsm = dp.fsm.get_context(bot=bot, chat_id=CHAT_ID, user_id=ADMIN_ID)
    assert await fsm.get_state() == handlers.AdminStates.ai_logs_date_range

    calls = await press("⬅️ Назад к логам")
    back_screen = _last_screen(calls)
    assert "7 дней" in (back_screen.text or "")
    assert "обычные запросы" in (back_screen.text or "")
    assert "с ошибками" in (back_screen.text or "")
    assert await fsm.get_state() is None

    # Open date prompt -> reject invalid inputs without exiting FSM
    await press("📅 Даты")
    for bad in ("31.02.2026", "16.12.2026 - 15.12.2026", "01.01.0001", "31.12.9999", "не дата", None):
        calls = await send_text(bad)
        assert any(isinstance(c, SendMessage) for c in calls)
        assert await fsm.get_state() == handlers.AdminStates.ai_logs_date_range

    # Non-admin (even if demoted while sitting in ai_logs_date_range state) cannot act on ail:* or date input
    intruder_fsm = dp.fsm.get_context(bot=bot, chat_id=INTRUDER_ID, user_id=INTRUDER_ID)
    await intruder_fsm.set_state(handlers.AdminStates.ai_logs_date_range)
    assert await click_raw("ail:dc", user_id=INTRUDER_ID) == []
    assert await send_text("15.12.2026", user_id=INTRUDER_ID) == []
    assert await fsm.get_state() == handlers.AdminStates.ai_logs_date_range

    # Valid single date -> exact 2 logs (ids 3 and 2; excludes 1, 4, and followup 5)
    calls = await send_text("15.12.2026")
    filtered = _last_screen(calls)
    assert await fsm.get_state() is None
    assert "15.12.2026 (МСК)" in (filtered.text or "")
    assert "Всего вызовов: <b>2</b>" in (filtered.text or "")

    # Open detail -> Back returns to exact custom date & chat/error/user filter
    await press("m3")
    calls = await press("⬅️ Назад к логам")
    returned = _last_screen(calls)
    assert "15.12.2026 (МСК)" in (returned.text or "")
    assert "обычные запросы" in (returned.text or "")
    assert "с ошибками" in (returned.text or "")
    assert "Всего вызовов: <b>2</b>" in (returned.text or "")

    # Export filtered custom date package -> exact ids [3, 2], zero leaked temp files
    calls = await press("📦 Скачать пакет логов")
    doc_call = next(c for c in calls if isinstance(c, SendDocument))
    ids, _, _ = _read_zip_ids(doc_call)
    assert ids == [3, 2]
    assert "15.12.2026 (МСК)" in (doc_call.caption or "")
    assert list(tmp_path.iterdir()) == []

    # Empty custom date range still shows active filter summary and alerts on export
    await press("✅ 15.12.26")
    calls = await send_text("01.01.2025")
    empty = _last_screen(calls)
    assert "пусты" in (empty.text or "")
    assert "01.01.2025 (МСК)" in (empty.text or "")
    calls_empty_exp = await press("📦 Скачать пакет логов")
    assert not any(isinstance(c, SendDocument) for c in calls_empty_exp)
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in calls_empty_exp)

    # Reset dates -> returns to "всё время" keeping USER_A + chat + error
    await press("✅ 01.01.25")
    calls = await press("🔄 Сбросить даты")
    reset_screen = _last_screen(calls)
    assert "всё время" in (reset_screen.text or "")
    assert "Всего вызовов: <b>4</b>" in (reset_screen.text or "")


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_checkbox_selection_across_pages_and_user_isolation(logs_env):
    factory = logs_env["factory"]
    click_raw = logs_env["click_raw"]
    press = logs_env["press"]
    dp = logs_env["dp"]
    bot = logs_env["bot"]

    base_ts = datetime(2026, 12, 16, 10, 0, 0)
    async with factory() as db:
        for i in range(1, 11):
            db.add(
                AILog(
                    id=i,
                    user_id=USER_A if i <= 9 else USER_B,
                    provider="DeepSeek",
                    model=f"model-{i:02d}",
                    raw_response=f"resp-{i}",
                    created_at=base_ts + timedelta(minutes=i),
                )
            )
        await db.commit()

    # Open global list (10 logs -> 2 pages: page 0 has 10..3, page 1 has 2..1)
    await click_raw("admin_ai_logs_0_all")
    calls = await press("☑️ Выбрать")
    assert "Выбрано: <b>0</b>" in (_last_screen(calls).text or "")

    # Exporting 0 selected shows alert, no SendDocument
    calls = await press("📦 Скачать выбранные (0)")
    assert not any(isinstance(c, SendDocument) for c in calls)
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in calls)

    # Select 2 logs on page 0 (10 and 8)
    await press("model-10")
    calls = await press("model-08")
    assert "Выбрано: <b>2</b>" in (_last_screen(calls).text or "")

    # Navigate to page 1 -> select all on page (adds 2 and 1 -> total 4) -> unselect all on page (-> total 2) -> pick 1 (-> total 3)
    await press("Вперёд ➡️")
    calls = await press("☑️ Выбрать стр.")
    assert "Выбрано: <b>4</b>" in (_last_screen(calls).text or "")
    calls = await press("☐ Снять стр.")
    assert "Выбрано: <b>2</b>" in (_last_screen(calls).text or "")
    calls = await press("model-01")
    assert "Выбрано: <b>3</b>" in (_last_screen(calls).text or "")

    # Open date prompt while inside selection mode -> cancel & apply preserve selection mode and checked IDs!
    await press("📅 Даты")
    calls = await press("⬅️ Назад к логам")
    restored = _last_screen(calls)
    assert "Стр. 2/2" in (restored.text or "")
    assert "Выбрано: <b>3</b>" in (restored.text or "")
    assert "📦 Скачать выбранные (3)" in {b.text for b in _buttons(restored.reply_markup)}

    # Export selected with chunk limit 2 -> [10, 8] then continuation button -> [1]
    prev_limit = handlers.TELEGRAM_AI_LOG_EXPORT_LIMIT
    handlers.TELEGRAM_AI_LOG_EXPORT_LIMIT = 2
    try:
        calls = await press("📦 Скачать выбранные (3)")
        doc_s1 = next(c for c in calls if isinstance(c, SendDocument))
        assert _read_zip_ids(doc_s1)[0] == [10, 8]
        next_sel_cb = _buttons(doc_s1.reply_markup)[0].callback_data
        calls = await click_raw(next_sel_cb)
        doc_s2 = next(c for c in calls if isinstance(c, SendDocument))
        assert _read_zip_ids(doc_s2)[0] == [1]
        assert doc_s2.reply_markup is None
    finally:
        handlers.TELEGRAM_AI_LOG_EXPORT_LIMIT = prev_limit

    # Clear -> Cancel selection returns to page 1 (not page 0!) in normal mode
    calls = await press("🗑 Очистить")
    assert "Выбрано: <b>0</b>" in (_last_screen(calls).text or "")
    calls = await press("✖️ Отмена выбора")
    normal_p1 = _last_screen(calls)
    assert "Стр. 2/2" in (normal_p1.text or "")
    assert "☑️ Выбрать" in {b.text for b in _buttons(normal_p1.reply_markup)}

    # User-scoped selection cannot export another user's log ID (USER_B's log 10)
    await click_raw(f"admin_user_ai_logs_{USER_A}_0_all")
    await press("☑️ Выбрать")
    fsm = dp.fsm.get_context(bot=bot, chat_id=CHAT_ID, user_id=ADMIN_ID)
    await fsm.update_data(ai_log_select_scope=USER_A, ai_log_selected_ids=[9, 10])
    calls = await press("📦 Скачать выбранные")
    doc_call = next(c for c in calls if isinstance(c, SendDocument))
    ids, _, _ = _read_zip_ids(doc_call)
    assert ids == [9]


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_export_continuation_chunks_byte_caps_error_handling_and_auth(logs_env, monkeypatch):
    factory = logs_env["factory"]
    tg_session = logs_env["session"]
    tmp_path = logs_env["tmp_path"]
    click_raw = logs_env["click_raw"]

    base_ts = datetime(2026, 12, 16, 10, 0, 0)
    async with factory() as db:
        for i in range(1, 8):
            db.add(
                AILog(
                    id=i,
                    user_id=USER_A,
                    provider="DeepSeek",
                    model="deepseek-v4-flash",
                    raw_response=f"row-{i}",
                    created_at=base_ts + timedelta(minutes=i),
                )
            )
        await db.commit()

    # Cap at 3 logs per ZIP -> 3 chunks: [7, 6, 5], [4, 3, 2], [1]
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_LIMIT", 3)

    calls1 = await click_raw("export_ai_logs_0_all_all_all")
    # callback.answer must fire before SendDocument
    ans_idx = next(idx for idx, c in enumerate(calls1) if isinstance(c, AnswerCallbackQuery))
    doc_idx = next(idx for idx, c in enumerate(calls1) if isinstance(c, SendDocument))
    assert ans_idx < doc_idx

    doc1 = calls1[doc_idx]
    ids1, _, _ = _read_zip_ids(doc1)
    assert ids1 == [7, 6, 5]
    assert "3 из 7" in (doc1.caption or "")
    next_btns1 = _buttons(doc1.reply_markup)
    assert len(next_btns1) == 1 and "осталось 4" in next_btns1[0].text

    calls2 = await click_raw(next_btns1[0].callback_data)
    doc2 = next(c for c in calls2 if isinstance(c, SendDocument))
    ids2, _, _ = _read_zip_ids(doc2)
    assert ids2 == [4, 3, 2]
    next_btns2 = _buttons(doc2.reply_markup)
    assert len(next_btns2) == 1 and "осталось 1" in next_btns2[0].text

    calls3 = await click_raw(next_btns2[0].callback_data)
    doc3 = next(c for c in calls3 if isinstance(c, SendDocument))
    ids3, _, _ = _read_zip_ids(doc3)
    assert ids3 == [1]
    assert doc3.reply_markup is None
    assert ids1 + ids2 + ids3 == [7, 6, 5, 4, 3, 2, 1]
    assert list(tmp_path.iterdir()) == []

    # Deleted cursor row -> clean alert, no crash
    async with factory() as db:
        row5 = await db.get(AILog, 5)
        await db.delete(row5)
        await db.commit()
    calls_deleted = await click_raw(next_btns1[0].callback_data)
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert and "опорная запись" in (c.text or "") for c in calls_deleted)

    # First entry exceeding compressed byte limit -> user-facing message, no empty ZIP, no leaked temp file
    incompressible = base64.b64encode(os.urandom(8192)).decode("ascii")
    async with factory() as db:
        db.add(
            AILog(
                id=99,
                user_id=USER_B,
                provider="DeepSeek",
                model="big",
                raw_response=incompressible,
                created_at=base_ts + timedelta(hours=5),
            )
        )
        await db.commit()
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_COMPRESSED_BYTES", 2000)
    calls_big = await click_raw(f"export_ai_logs_{USER_B}_all_all_all")
    assert not any(isinstance(c, SendDocument) for c in calls_big)
    assert any(isinstance(c, SendMessage) and "превышает лимит" in (c.text or "") for c in calls_big)
    assert list(tmp_path.iterdir()) == []

    # Telegram upload failure -> catches error, informs user, releases lock
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_COMPRESSED_BYTES", 45 * 1024 * 1024)
    tg_session.fail_next_send_document = RuntimeError("Request Entity Too Large")
    calls_err = await click_raw(f"export_ai_logs_{USER_B}_all_all_all")
    assert any(isinstance(c, SendMessage) and "Не удалось сформировать или отправить архив" in (c.text or "") for c in calls_err)
    assert handlers._ACTIVE_AI_LOG_EXPORTS == set()
    # Retry works immediately once failure clears
    calls_ok = await click_raw(f"export_ai_logs_{USER_B}_all_all_all")
    assert any(isinstance(c, SendDocument) for c in calls_ok)
    assert list(tmp_path.iterdir()) == []

    # Compressed cap stops between entries (2 incompressible rows, cap allows only 1) -> continuation fetches 2nd
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_LIMIT", 500)
    async with factory() as db:
        for lid in (201, 202, 203):
            db.add(
                AILog(
                    id=lid,
                    user_id=USER_B,
                    provider="DeepSeek",
                    model="rand",
                    raw_response=base64.b64encode(os.urandom(3000)).decode("ascii"),
                    created_at=base_ts + timedelta(hours=6, minutes=lid - 200),
                )
            )
        await db.commit()
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_COMPRESSED_BYTES", 5200)
    calls_c1 = await click_raw(f"export_ai_logs_{USER_B}_all_all_all")
    doc_c1 = next(c for c in calls_c1 if isinstance(c, SendDocument))
    assert len(doc_c1.document.data) <= 5200
    assert _read_zip_ids(doc_c1)[0] == [203]
    next_c_cb = _buttons(doc_c1.reply_markup)[0].callback_data
    calls_c2 = await click_raw(next_c_cb)
    doc_c2 = next(c for c in calls_c2 if isinstance(c, SendDocument))
    assert len(doc_c2.document.data) <= 5200
    assert _read_zip_ids(doc_c2)[0] == [202]
    assert list(tmp_path.iterdir()) == []

    # Concurrent export lock prevents double-click stampede
    handlers._ACTIVE_AI_LOG_EXPORTS.add((CHAT_ID, ADMIN_ID))
    try:
        calls_busy = await click_raw("export_ai_logs_0_all_all_all")
        assert not any(isinstance(c, SendDocument) for c in calls_busy)
        assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in calls_busy)
    finally:
        handlers._ACTIVE_AI_LOG_EXPORTS.discard((CHAT_ID, ADMIN_ID))

    # Malformed callbacks & stale continuation after restart return alerts cleanly
    for malformed in (
        "export_ai_logs_abc_all_all_all",
        "export_ai_logs_0_bad_all_all",
        "export_ai_logs_0_all_all_all_extra",
        "ail:bad",
        "admin_ai_logs_bad",
        "admin_ai_logs_0_all_all_all_extra",
        f"admin_user_ai_logs_{USER_A}_0_all_all_all_extra",
        "ail:xs:0:10",
    ):
        calls_bad = await click_raw(malformed)
        assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in calls_bad)

    # Intruder blocked from all new compact callbacks
    for forbidden in (
        "ail:l:0:0:all:aa:0",
        "ail:sm:0:0:all:aa",
        "ail:t:1:0:0:all:aa",
        "ail:xs:0:0",
        "ail:x:0:20261215.20261215:aa",
        next_btns1[0].callback_data,
        "export_ai_logs_0_all_all_all",
    ):
        assert await click_raw(forbidden, user_id=INTRUDER_ID) == []


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_ai_logs_every_visible_button_and_edge_cases(logs_env, monkeypatch):
    factory = logs_env["factory"]
    click_raw = logs_env["click_raw"]
    press = logs_env["press"]
    send_text = logs_env["send_text"]
    visible_callbacks = logs_env["visible_callbacks"]
    tmp_path = logs_env["tmp_path"]
    dp = logs_env["dp"]
    bot = logs_env["bot"]

    # 10 logs inside cross-year range 28.12.2025 - 03.01.2026 (MSK), plus 1 outside
    async with factory() as db:
        db.add(AIConfig(id=1, provider="Deepseek"))
        for i in range(1, 11):
            db.add(
                AILog(
                    id=500 + i,
                    user_id=USER_A,
                    provider="DeepSeek",
                    model=f"cy-{i:02d}",
                    raw_response="ok " * 50,
                    request_type="followup" if i % 3 == 0 else "chat",
                    status="error" if i % 4 == 0 else "success",
                    created_at=datetime(2025, 12, 28, 12, 0, 0) + timedelta(hours=12 * i),
                )
            )
        db.add(
            AILog(
                id=599,
                user_id=USER_A,
                provider="DeepSeek",
                model="outside",
                raw_response="out",
                created_at=datetime(2025, 12, 20, 10, 0, 0),
            )
        )
        await db.commit()

    await click_raw("admin_ai_logs_0_all")
    await press("📅 Даты")
    calls = await send_text("28.12.2025 - 03.01.2026")
    cy_screen = _last_screen(calls)
    assert "28.12.2025 – 03.01.2026 (МСК)" in (cy_screen.text or "")
    assert "Всего вызовов: <b>10</b>" in (cy_screen.text or "")
    assert any(b.text == "✅ 28.12.25–03.01.26" for b in _buttons(cy_screen.reply_markup))

    # Every non-log control button on the normal custom-date paginated list must be exercised
    normal_controls = {cb for cb in visible_callbacks() if not cb.startswith(("ail:v:", "admin_ai_log_"))}
    pressed_normal: set[str] = set()

    async def hit_normal(label: str) -> list[TelegramMethod[Any]]:
        screen = _last_screen(logs_env["session"].calls)
        btn = next(b for b in _buttons(screen.reply_markup) if label in b.text)
        if btn.callback_data in normal_controls:
            pressed_normal.add(btn.callback_data)
        return await press(btn.callback_data, by_callback=True)

    # Pagination buttons (all 5 including noop / "1/2")
    await press("noop", by_callback=True)
    pressed_normal.add("noop")
    await hit_normal("Вперёд ➡️")
    assert "Стр. 2/2" in (_last_screen(logs_env["session"].calls).text or "")
    # Detail from page 2 of cross-year range -> download .txt -> back returns to page 2 + range
    await press("cy-01")
    txt_calls = await press("📄 Скачать .txt файл лога")
    assert any(isinstance(c, SendDocument) for c in txt_calls)
    back_calls = await press("⬅️ Назад к логам")
    assert "Стр. 2/2" in (_last_screen(back_calls).text or "")
    assert "28.12.2025 – 03.01.2026 (МСК)" in (_last_screen(back_calls).text or "")

    await press("⏮ В начало")
    assert "Стр. 1/2" in (_last_screen(logs_env["session"].calls).text or "")
    pressed_normal.add("ail:l:0:0:20251228.20260103:aa:0")
    await hit_normal("В конец ⏭")
    assert "Стр. 2/2" in (_last_screen(logs_env["session"].calls).text or "")
    await press("⬅️ Назад")
    assert "Стр. 1/2" in (_last_screen(logs_env["session"].calls).text or "")
    pressed_normal.add("ail:l:0:1:20251228.20260103:aa:0")

    # Type & status buttons keep custom range active; click exact "Все типы" / "Все статусы"
    for label in ("Обычные", "Догоняющие", "Все типы", "Успех", "Ошибки", "Все статусы"):
        c = await hit_normal(label)
        assert "28.12.2025 – 03.01.2026 (МСК)" in (_last_screen(c).text or "")

    # Record date & export buttons on the custom-date screen
    await hit_normal("✅ 28.12.25–03.01.26")
    await press("⬅️ Назад к логам")
    exp_calls = await hit_normal("📦 Скачать пакет логов")
    assert len(_read_zip_ids(next(c for c in exp_calls if isinstance(c, SendDocument)))[0]) == 10

    # Selection mode: verify every visible control button works, toggle on/off, cap, apply/reset dates
    await hit_normal("☑️ Выбрать")
    monkeypatch.setattr(handlers, "MAX_SELECTED_LOG_IDS", 3)
    await press("cy-10")
    await press("cy-10")  # toggle OFF
    assert "Выбрано: <b>0</b>" in (_last_screen(logs_env["session"].calls).text or "")
    await press("cy-10")
    await press("cy-09")
    await press("cy-08")
    over_calls = await press("cy-07")
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in over_calls)
    assert "Выбрано: <b>3</b>" in (_last_screen(logs_env["session"].calls).text or "")

    # Capture and exercise every non-log control button in selection mode (with 3 selected)
    selection_controls = {cb for cb in visible_callbacks() if not cb.startswith("ail:t:")}
    pressed_selection: set[str] = set()
    for cb in sorted(selection_controls):
        if cb in {"noop", "admin_ai_settings"}:
            pressed_selection.add(cb)
            continue
        if cb.startswith("ail:d:"):
            await press(cb, by_callback=True)
            await press("⬅️ Назад к логам")
            pressed_selection.add(cb)
        elif cb.startswith(("ail:sx:", "ail:sc:", "ail:sp:")):
            continue
        elif cb.startswith("ail:xs:"):
            c_xs = await press(cb, by_callback=True)
            assert any(isinstance(c, SendDocument) for c in c_xs)
            pressed_selection.add(cb)
        else:
            await click_raw(cb)
            pressed_selection.add(cb)
    # Restore exact selection screen to exercise sp, sc, sx
    await click_raw("ail:l:0:0:20251228.20260103:aa:1")
    sp_cb = next(cb for cb in selection_controls if cb.startswith("ail:sp:"))
    sp_calls = await press(sp_cb, by_callback=True)
    assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert for c in sp_calls)
    pressed_selection.add(sp_cb)

    # Apply new date filter & reset while remaining in selection mode (checked IDs preserved!)
    await press("✅ 28.12.25–03.01.26")
    c_sel_date = await send_text("29.12.2025 - 30.12.2025")
    assert "Выбрано: <b>3</b>" in (_last_screen(c_sel_date).text or "")
    await press("✅ 29.12–30.12")
    c_sel_reset = await press("🔄 Сбросить даты")
    assert "Выбрано: <b>3</b>" in (_last_screen(c_sel_reset).text or "")
    # Return to custom-date selection screen and clear -> exit
    await click_raw("ail:l:0:0:20251228.20260103:aa:1")
    sc_cb = next(cb for cb in selection_controls if cb.startswith("ail:sc:"))
    await press(sc_cb, by_callback=True)
    pressed_selection.add(sc_cb)
    assert "Выбрано: <b>0</b>" in (_last_screen(logs_env["session"].calls).text or "")
    sx_cb = next(cb for cb in selection_controls if cb.startswith("ail:sx:"))
    await press(sx_cb, by_callback=True)
    pressed_selection.add(sx_cb)
    assert pressed_selection == selection_controls, f"Unpressed selection controls: {selection_controls - pressed_selection}"

    # Preset period buttons + duplicate-click idempotency ("message is not modified")
    for label, preset_cb in (
        ("Сегодня", "admin_ai_logs_0_today"),
        ("Сегодня", "admin_ai_logs_0_today"),
        ("7 дней", "admin_ai_logs_0_7d"),
        ("30 дней", "admin_ai_logs_0_30d"),
        ("Все", "admin_ai_logs_0_all"),
    ):
        await press(label)
        pressed_normal.add(preset_cb)
    # Bottom Back -> admin_ai_settings (and verify 100% of normal_controls were pressed!)
    back_ai = await press("admin_ai_settings", by_callback=True)
    pressed_normal.add("admin_ai_settings")
    assert "Настройки ИИ" in (_last_screen(back_ai).text or "")
    assert pressed_normal == normal_controls, f"Unpressed AI log controls: {normal_controls - pressed_normal}"

    # Bottom Back from user-scoped list -> view_client_{USER_A}
    await click_raw(f"admin_user_ai_logs_{USER_A}_0_all")
    back_client = await press(f"view_client_{USER_A}", by_callback=True)
    assert str(USER_A) in (_last_screen(back_client).text or "")

    # Deleted log detail via ail:v -> exactly 1 alert, no duplicate AnswerCallbackQuery
    del_calls = await click_raw("ail:v:999999:0:0:20251228.20260103:aa")
    answers = [c for c in del_calls if isinstance(c, AnswerCallbackQuery)]
    assert len(answers) == 1 and answers[0].show_alert is True

    # Stale preset / navigation / export clicks while in ai_logs_date_range clear FSM cleanly
    fsm = dp.fsm.get_context(bot=bot, chat_id=CHAT_ID, user_id=ADMIN_ID)
    for escape_cb in ("admin_ai_logs_0_all", "admin_ai_settings", f"view_client_{USER_A}", "export_ai_logs_0_all_all_all"):
        await click_raw("admin_ai_logs_0_all")
        await press("📅 Даты")
        assert await fsm.get_state() == handlers.AdminStates.ai_logs_date_range
        await click_raw(escape_cb)
        assert await fsm.get_state() is None

    # Post-restart stateless Back / Reset on user-scoped custom-date prompt preserve USER_A + filters
    await click_raw(f"ail:l:{USER_A}:1:20251228.20260103:aa:0")
    await press("✅ 28.12.25–03.01.26")
    await fsm.clear()
    back_after_restart = _last_screen(await press("⬅️ Назад к логам"))
    assert str(USER_A) in (back_after_restart.text or "")
    assert "Стр. 2/2" in (back_after_restart.text or "")
    assert "28.12.2025 – 03.01.2026 (МСК)" in (back_after_restart.text or "")
    await press("✅ 28.12.25–03.01.26")
    await fsm.clear()
    reset_after_restart = _last_screen(await press("🔄 Сбросить даты"))
    assert str(USER_A) in (reset_after_restart.text or "")
    assert "всё время" in (reset_after_restart.text or "")

    # Legacy ail:dc / ail:dr without FSM context still recover cleanly
    await fsm.clear()
    assert "всё время" in (_last_screen(await click_raw("ail:dc")).text or "")
    assert "всё время" in (_last_screen(await click_raw("ail:dr")).text or "")

    # Inaccessible/missing message on ail:d does not leave dangling FSM state
    bad_cb = CallbackQuery(
        id="cb-no-msg",
        from_user=TgUser(id=ADMIN_ID, is_bot=False, first_name="Admin"),
        chat_instance="ci",
        message=None,
        data="ail:d:0:0:all:aa:0",
    )
    await dp.feed_update(bot, Update(update_id=99_999, callback_query=bad_cb))
    assert await fsm.get_state() is None

    # Uncompressed byte cap stops before exceeding cap (separate from compressed cap)
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_LIMIT", 500)
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_UNCOMPRESSED_BYTES", 3500)
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_COMPRESSED_BYTES", 45 * 1024 * 1024)
    unc_calls = await click_raw("export_ai_logs_0_all_all_all")
    unc_doc = next(c for c in unc_calls if isinstance(c, SendDocument))
    with zipfile.ZipFile(io.BytesIO(unc_doc.document.data), "r") as zf:
        assert sum(info.file_size for info in zf.infolist()) <= 3500
    assert "по объёму" in (unc_doc.caption or "")
    assert list(tmp_path.iterdir()) == []

    # Concurrent deletion between COUNT and fetch yields has_more=False (no phantom continuation)
    from sqlalchemy import select
    res = await export_ai_logs_to_zip(
        factory,
        select(AILog).where(AILog.id == 599),
        total_count=5,
        manifest_builder=lambda row, fn: build_telegram_manifest_entry(row, fn, display_user_id=row.user_id, platform_label="Telegram"),
        max_logs=500,
        tmp_dir=tmp_path,
    )
    assert res.included_count == 1
    assert res.truncated_reason is None
    assert res.total_count == 1
    if res.zip_path is not None:
        res.zip_path.unlink(missing_ok=True)
    assert list(tmp_path.iterdir()) == []


def test_worst_case_ai_logs_keyboard_fits_telegram_limits():
    max_uid = MAX_ID_OFFSET + 100_018_792_559
    logs = [
        AILog(
            id=2_147_483_600 + i,
            user_id=max_uid,
            provider="VeryLongProviderName" * 5,
            model="very/long-model-name-with-reasoning-" * 6,
            request_type="followup",
            status="error",
            attempt_role="fallback",
            latency_ms=123_456,
            created_at=datetime(2026, 1, 2, 18, 45, 0),
        )
        for i in range(8)
    ]
    markup = keyboards.admin_ai_logs_keyboard(
        logs,
        page=999,
        total_pages=1000,
        filter_user_id=max_uid,
        period="custom",
        date_from=date(2025, 12, 28),
        date_to=date(2026, 1, 3),
        request_type="followup",
        status="success",
        selecting=True,
        selected_ids=set(range(1, 501)),
    )
    _assert_inline_keyboard_limits(markup)
    date_btn = next(b for b in _buttons(markup) if "28.12.25" in b.text)
    assert date_btn.text == "✅ 28.12.25–03.01.26"
    assert len(date_btn.text) <= 20


@pytest.mark.asyncio
async def test_export_nulls_last_postgres_ordering_and_incompressible_deflate_bound(logs_env):
    from sqlalchemy import null, select
    from sqlalchemy.dialects import postgresql
    from ai_log_export import _BoundedZipWriter, _PreparedEntry

    factory = logs_env["factory"]
    tmp_path = logs_env["tmp_path"]

    # Confirm PostgreSQL dialect emits NULLS LAST (matching keyset cursor semantics)
    pg_sql = str(
        select(AILog.id)
        .order_by(AILog.created_at.desc().nulls_last(), AILog.id.desc())
        .compile(dialect=postgresql.dialect())
    )
    assert "DESC NULLS LAST" in pg_sql

    # Multi-batch export with mixed NULL and non-NULL created_at rows (batch_size=2)
    async with factory() as db:
        db.add_all([
            AILog(id=701, user_id=USER_A, provider="DeepSeek", model="m", raw_response="a", created_at=datetime(2026, 1, 1, 10, 0)),
            AILog(id=702, user_id=USER_A, provider="DeepSeek", model="m", raw_response="b", created_at=datetime(2026, 1, 1, 12, 0)),
            AILog(id=703, user_id=USER_A, provider="DeepSeek", model="m", raw_response="c", created_at=null()),
            AILog(id=704, user_id=USER_A, provider="DeepSeek", model="m", raw_response="d", created_at=null()),
            AILog(id=705, user_id=USER_A, provider="DeepSeek", model="m", raw_response="e", created_at=datetime(2026, 1, 1, 11, 0)),
        ])
        await db.commit()
    async with factory() as db:
        assert (await db.get(AILog, 703)).created_at is None
        assert (await db.get(AILog, 704)).created_at is None

    res = await export_ai_logs_to_zip(
        factory,
        select(AILog).where(AILog.id >= 701),
        total_count=5,
        manifest_builder=lambda row, fn: build_telegram_manifest_entry(row, fn, display_user_id=row.user_id, platform_label="Telegram"),
        batch_size=2,
        tmp_dir=tmp_path,
    )
    assert res.included_ids == (702, 705, 701, 704, 703)
    assert res.truncated_reason is None
    if res.zip_path is not None:
        res.zip_path.unlink(missing_ok=True)
    assert list(tmp_path.iterdir()) == []

    # Incompressible bytes right on the compressed cap boundary: writer must never exceed max_compressed_bytes
    rng_bytes = os.urandom(20_000)
    for cap in (20_250, 20_300, 20_350, 20_400, 20_500):
        zpath = tmp_path / f"cap_{cap}.zip"
        writer = _BoundedZipWriter(zpath, max_logs=10, max_uncompressed_bytes=100_000, max_compressed_bytes=cap)
        writer.append_batch([
            _PreparedEntry(
                log_id=1,
                created_at=datetime(2026, 1, 1, 0, 0),
                filename="ai_log_1_p.txt",
                content_bytes=rng_bytes,
                manifest_entry={"id": 1},
            )
        ])
        out = writer.finalize(total_count=1)
        if out.zip_path is not None:
            assert out.compressed_size <= cap, f"ZIP {out.compressed_size} exceeded cap {cap}"
            out.zip_path.unlink(missing_ok=True)
    assert list(tmp_path.iterdir()) == []

