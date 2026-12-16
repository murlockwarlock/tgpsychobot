"""End-to-end verification for MAX fallback controls, MAX AI logs parity, official limits, and telemetry."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import zipfile

from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.enums import ChatType
from aiogram.fsm.context import FSMContext
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import AnswerCallbackQuery, EditMessageText, SendDocument, SendMessage
from aiogram.types import BufferedInputFile, CallbackQuery, Chat, Document, FSInputFile, Message as TgMessage, Update, User as TgUser
import anthropic
import httpx
import pytest
import pytest_asyncio
from sqlalchemy import null, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

os.environ.setdefault("BOT_TOKEN", "123456:TEST_BOT_TOKEN")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

import ai_integration
import handlers
from ai_log_context import extract_usage_token_counts
from ai_log_export import (
    DEFAULT_EXPORT_LOGS_LIMIT,
    MAX_EXPORT_COMPRESSED_BYTES,
    MAX_EXPORT_UNCOMPRESSED_BYTES,
    TELEGRAM_EXPORT_COMPRESSED_BYTES,
    TELEGRAM_EXPORT_UNCOMPRESSED_BYTES,
    ai_log_period_start,
    export_ai_logs_to_zip,
    parse_ai_logs_compact_callback,
)
from ai_model_settings import (
    REASONING_AUTO,
    REASONING_HIGH,
    REASONING_MAX,
    REASONING_NONE,
    ResolvedModelSettings,
    resolve_reported_output_budget,
    validate_model_setting,
    wire_max_output_tokens,
)
from database import AIConfig, AILog, AIModelSettings, Base, RandomMessage, Topic, User
from kie_chat import build_kie_chat_request
from max_messenger_bot import ai as max_ai
from max_messenger_bot import app as max_app_module
from max_messenger_bot.api import MaxApiClient, MaxApiError
from max_messenger_bot.app import MaxBotApplication
from max_messenger_bot.formatting import MAX_TRANSPORT_TEXT_LEN
from max_messenger_bot.identity import MAX_ID_OFFSET
from max_messenger_bot.services import admin as max_admin
from max_messenger_bot.services import admin_ai as max_admin_ai
from max_messenger_bot.services import admin_ai_logs as max_admin_ai_logs
from max_messenger_bot.services import admin_clients as max_admin_clients
from max_messenger_bot.storage import StorageBase
from provider_adapters import (
    build_safe_deepseek_response_payload,
    extract_gemini_candidate_text,
    redact_gemini_thought_parts,
)
from provider_models import (
    CLAUDE_CHAT_MAX_TOKENS,
    CLAUDE_NONSTREAMING_MAX_TOKENS,
    DEEPSEEK_CHAT_MAX_TOKENS,
    GEMINI_CHAT_MAX_TOKENS,
    OPENAI_CHAT_MAX_TOKENS,
    PROVIDER_CLAUDE,
    PROVIDER_DEEPSEEK,
    PROVIDER_GEMINI,
    PROVIDER_KIE,
    PROVIDER_OPENAI,
    PROVIDER_OPENROUTER,
    PROVIDER_PERPLEXITY,
    build_telegram_model_callback_data,
    get_chat_output_token_limit,
    get_provider_vision_max_tokens,
)

MAX_INLINE_ROWS = 30
MAX_INLINE_COLS = 7
MAX_INLINE_BUTTONS = 210


async def _async_true(*_args, **_kwargs) -> bool:
    return True


async def _async_false(*_args, **_kwargs) -> bool:
    return False


def _buttons(message: dict) -> list[dict]:
    return [
        btn
        for att in (message.get("attachments") or [])
        if att.get("type") == "inline_keyboard"
        for row in att.get("payload", {}).get("buttons", [])
        for btn in row
        if isinstance(btn, dict) and btn.get("type") == "callback"
    ]


def _assert_max_keyboard_contract(body: dict) -> None:
    text = body.get("text")
    if text is not None:
        assert len(text) <= MAX_TRANSPORT_TEXT_LEN
    for att in body.get("attachments") or []:
        if att.get("type") != "inline_keyboard":
            continue
        rows = att.get("payload", {}).get("buttons", [])
        assert len(rows) <= MAX_INLINE_ROWS, f"Too many MAX keyboard rows: {len(rows)}"
        total = 0
        for row in rows:
            assert 1 <= len(row) <= MAX_INLINE_COLS, f"Invalid MAX row width: {len(row)}"
            for btn in row:
                assert isinstance(btn.get("text"), str) and btn["text"]
                assert isinstance(btn.get("payload"), str) and btn["payload"]
                total += 1
        assert total <= MAX_INLINE_BUTTONS, f"Too many MAX keyboard buttons: {total}"


@pytest_asyncio.fixture
async def parity_db():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(StorageBase.metadata.create_all)
    async with sessions() as session:
        session.add(
            AIConfig(
                id=1,
                provider=PROVIDER_DEEPSEEK,
                deepseek_model="deepseek-flash",
                deepseek_api_key="sk-ds-test",
                openrouter_api_key="sk-or-test",
                claude_api_key="sk-ant-test",
                allow_fallback=False,
                fallback_provider=None,
                fallback_model=None,
                max_output_tokens=4096,
                primary_timeout=180,
                fallback_timeout=300,
            )
        )
        session.add(User(id=101, name="Client A", first_name="A"))
        session.add(User(id=202, name="Client B", first_name="B"))
        await session.commit()
    yield sessions
    await engine.dispose()


def _make_max_harness(sessions, monkeypatch, *, admin_id: int = 777):
    monkeypatch.setattr(max_admin_ai, "async_session_maker", sessions)
    monkeypatch.setattr(max_admin_ai_logs, "async_session_maker", sessions)
    monkeypatch.setattr(max_admin, "async_session_maker", sessions)
    monkeypatch.setattr(max_admin_clients, "async_session_maker", sessions)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", sessions)
    monkeypatch.setattr(max_app_module.common, "ensure_user", _async_true)
    monkeypatch.setattr(max_app_module.common, "is_admin", _async_true)

    calls: list[dict] = []
    uploaded_zips: list[bytes] = []
    answered_callbacks: dict[str, list[dict]] = {}
    upload_hook = {"fn": None}

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        if path == "/messages" and json_data:
            _assert_max_keyboard_contract(json_data)
        if path == "/answers":
            cb_id = (params or {}).get("callback_id", "")
            answered_callbacks.setdefault(cb_id, []).append(json_data or {})
        calls.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(calls))}}}
        return {}

    async def fake_upload(media_type: str, file_path: str | Path) -> dict:
        if upload_hook["fn"] is not None:
            await upload_hook["fn"](media_type, file_path)
        uploaded_zips.append(Path(file_path).read_bytes())
        return {"token": f"tok_{len(uploaded_zips)}"}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    client.upload_file = fake_upload
    app = MaxBotApplication(client=client)
    counter = {"id": 0}

    async def press(payload: str, from_msg: dict | None = None, *, user_id: int = admin_id, chat_id: int = admin_id) -> dict | None:
        if from_msg is not None:
            visible = {b["payload"] for b in _buttons(from_msg)}
            assert payload in visible, f"Button {payload!r} not visible in {sorted(visible)}"
        counter["id"] += 1
        cb_id = f"cb_{counter['id']}"
        before = len([c for c in calls if c["path"] == "/messages"])
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": counter["id"],
            "callback": {
                "callback_id": cb_id,
                "payload": payload,
                "user": {"user_id": user_id, "name": "Admin"},
                "sender": {"user_id": user_id, "name": "Admin"},
            },
            "message": {"recipient": {"chat_id": chat_id}, "body": {"mid": f"m_{counter['id']}", "text": ""}},
        })
        assert len(answered_callbacks.get(cb_id, [])) <= 1, f"Duplicate answer_callback for {cb_id} ({payload})"
        msgs = [c["body"] for c in calls if c["path"] == "/messages"]
        return msgs[-1] if len(msgs) > before else None

    async def send_text(text: str, *, user_id: int = admin_id, chat_id: int = admin_id) -> dict | None:
        counter["id"] += 1
        before = len([c for c in calls if c["path"] == "/messages"])
        await app.handle_update({
            "update_type": "message_created",
            "update_id": counter["id"],
            "message": {
                "body": {"mid": f"t_{counter['id']}", "text": text},
                "recipient": {"chat_id": chat_id},
                "sender": {"user_id": user_id, "name": "Admin"},
            },
        })
        msgs = [c["body"] for c in calls if c["path"] == "/messages"]
        return msgs[-1] if len(msgs) > before else None

    return SimpleNamespace(
        app=app,
        calls=calls,
        uploaded_zips=uploaded_zips,
        answered_callbacks=answered_callbacks,
        upload_hook=upload_hook,
        press=press,
        send_text=send_text,
    )


@pytest.mark.asyncio
async def test_max_fallback_max_tokens_and_reasoning_e2e(parity_db, monkeypatch):
    h = _make_max_harness(parity_db, monkeypatch)
    admin_id = 777
    admin_state_id = MAX_ID_OFFSET + admin_id

    # Seed an independent chat setting for the same model to verify channel isolation.
    async with parity_db() as s:
        s.add(
            AIModelSettings(
                provider=PROVIDER_OPENROUTER,
                model="deepseek/deepseek-v4-flash",
                channel="chat",
                max_output_tokens=64000,
                reasoning_effort=REASONING_HIGH,
            )
        )
        await s.commit()

    # Without fallback provider/model selected, Max tokens / Reasoning buttons are hidden.
    fb = await h.press("admin_ai_text_fallback")
    assert "admin_ai_fb_max_tokens" not in {b["payload"] for b in _buttons(fb)}
    assert "admin_ai_fb_reasoning" not in {b["payload"] for b in _buttons(fb)}

    # Pick OpenRouter -> deepseek/deepseek-v4-flash via real buttons.
    prov_picker = await h.press("admin_ai_fallback_provider", fb)
    model_picker = await h.press("admin_ai_set_fallback_provider_OpenRouter", prov_picker)
    fb = await h.press("admin_ai_save_fallback_OpenRouter_deepseek/deepseek-v4-flash", model_picker)
    assert "Max tokens: <b>64000</b> (макс. 943718)" in fb["text"]
    assert "Reasoning: <b>High</b>" in fb["text"]
    assert {"admin_ai_fb_max_tokens", "admin_ai_fb_reasoning"} <= {b["payload"] for b in _buttons(fb)}

    # Invalid inputs keep state and keep cancel button.
    prompt = await h.press("admin_ai_fb_max_tokens", fb)
    assert "943718" in prompt["text"]
    assert "admin_ai_cancel_fb_max_tokens" in {b["payload"] for b in _buttons(prompt)}
    err_non_int = await h.send_text("abc")
    assert "admin_ai_cancel_fb_max_tokens" in {b["payload"] for b in _buttons(err_non_int)}
    err_too_big = await h.send_text("999999")
    assert "943718" in err_too_big["text"]
    assert await h.app.states.get(admin_state_id) is not None

    # Cancel returns to fallback screen and clears state.
    fb = await h.press("admin_ai_cancel_fb_max_tokens", err_too_big)
    assert "Резерв текста" in fb["text"]
    assert await h.app.states.get(admin_state_id) is None

    # Save fallback max_output_tokens=32000; chat row must remain 64000.
    prompt = await h.press("admin_ai_fb_max_tokens", fb)
    fb = await h.send_text("32000")
    assert "Max tokens: <b>32000</b>" in fb["text"]
    assert await h.app.states.get(admin_state_id) is None
    async with parity_db() as s:
        chat_row = await s.scalar(select(AIModelSettings).where(AIModelSettings.channel == "chat"))
        fb_row = await s.scalar(select(AIModelSettings).where(AIModelSettings.channel == "fallback"))
        assert chat_row.max_output_tokens == 64000
        assert fb_row.max_output_tokens == 32000

    # Reset fallback max_output_tokens to Auto.
    await h.press("admin_ai_fb_max_tokens", fb)
    fb = await h.send_text("Авто")
    assert "Max tokens: <b>Авто</b>" in fb["text"]

    # Stale-model guard on max_tokens.
    await h.press("admin_ai_fb_max_tokens", fb)
    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.fallback_model = "openai/gpt-5.6-terra"
        await s.commit()
    fb = await h.send_text("50000")
    all_texts = " ".join(c["body"].get("text", "") for c in h.calls if c["path"] == "/messages")
    assert "Резервная модель изменилась" in all_texts
    assert await h.app.states.get(admin_state_id) is None
    assert "admin_ai_fb_reasoning" not in {b["payload"] for b in _buttons(fb)}
    assert "макс. 128000" in fb["text"]

    # Switch to Deepseek -> deepseek-flash; test reasoning picker + Back + Save + stale guard.
    prov_picker = await h.press("admin_ai_fallback_provider", fb)
    model_picker = await h.press("admin_ai_set_fallback_provider_Deepseek", prov_picker)
    fb = await h.press("admin_ai_save_fallback_Deepseek_deepseek-flash", model_picker)
    assert "макс. 393216" in fb["text"]
    r_picker = await h.press("admin_ai_fb_reasoning", fb)
    r_buttons = _buttons(r_picker)
    assert {b["text"] for b in r_buttons} == {"Авто", "Выкл", "Low", "High", "Max", "⬅️ Назад"}
    high_payload = next(b["payload"] for b in r_buttons if b["text"] == "High")
    max_payload = next(b["payload"] for b in r_buttons if b["text"] == "Max")

    fb = await h.press("admin_ai_text_fallback", r_picker)
    assert "Резерв текста" in fb["text"]
    r_picker = await h.press("admin_ai_fb_reasoning", fb)
    fb = await h.press(max_payload, r_picker)
    assert "Reasoning: <b>Max</b>" in fb["text"]

    # Mutate fallback model, then click stale High button from deepseek-flash -> rejected.
    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.fallback_model = "deepseek-v4-pro"
        await s.commit()
    fb = await h.press(high_payload)
    assert "Резерв текста" in fb["text"]
    async with parity_db() as s:
        pro_row = await s.scalar(
            select(AIModelSettings).where(
                AIModelSettings.provider == PROVIDER_DEEPSEEK,
                AIModelSettings.model == "deepseek-v4-pro",
                AIModelSettings.channel == "fallback",
            )
        )
        assert pro_row is None

    # Malformed / unknown reasoning token callbacks answer cleanly without crashing.
    await h.press("admin_ai_fb_reasoning_save_r_" + "0" * 32)
    await h.press("admin_ai_fb_reasoning_save_invalid")

    # Chat model max_tokens cancel button returns to provider card and clears state.
    chat_prompt = await h.press("admin_ai_model_max_tokens_Deepseek")
    assert "admin_ai_cancel_model_max_tokens_Deepseek" in {b["payload"] for b in _buttons(chat_prompt)}
    prov_card = await h.press("admin_ai_cancel_model_max_tokens_Deepseek", chat_prompt)
    assert "Deepseek" in prov_card["text"]
    assert await h.app.states.get(admin_state_id) is None

    # Non-admin cannot submit admin_ai_model_max_tokens even if state was pre-populated.
    await h.app.states.set(
        MAX_ID_OFFSET + 9999,
        9999,
        "admin_ai_model_max_tokens",
        {"provider": PROVIDER_DEEPSEEK, "model": "deepseek-v4-pro", "channel": "fallback"},
    )
    monkeypatch.setattr(max_app_module.common, "is_admin", _async_false)
    denied = await h.send_text("12345", user_id=9999, chat_id=9999)
    assert "Недостаточно прав" in denied["text"]
    assert await h.app.states.get(MAX_ID_OFFSET + 9999) is None
    assert await h.press("admin_ai_fb_max_tokens", user_id=9999, chat_id=9999) is None


@pytest.mark.asyncio
async def test_max_ai_logs_dates_selection_and_continuation_e2e(parity_db, monkeypatch):
    h = _make_max_harness(parity_db, monkeypatch)
    admin_id = 777
    admin_state_id = MAX_ID_OFFSET + admin_id

    async with parity_db() as s:
        # Dec 10 23:59 MSK = Dec 10 20:59 UTC
        s.add(AILog(id=1, user_id=101, provider="Deepseek", model="deepseek-flash", raw_response="dec10", created_at=datetime(2026, 12, 10, 20, 59)))
        # Dec 11 00:00 MSK = Dec 10 21:00 UTC
        s.add(AILog(id=2, user_id=101, provider="Deepseek", model="deepseek-flash", raw_response="dec11a", created_at=datetime(2026, 12, 10, 21, 0)))
        s.add(AILog(id=3, user_id=202, provider="OpenRouter", model="openai/gpt-5.6-terra", raw_response="dec11b", created_at=datetime(2026, 12, 11, 10, 0)))
        for idx in range(4, 12):
            s.add(AILog(
                id=idx,
                user_id=101,
                provider="Deepseek",
                model="deepseek-flash",
                raw_response=f"row_{idx}",
                created_at=datetime(2026, 12, 12, 0, 0) + timedelta(minutes=idx),
            ))
        # NULL created_at row must sort LAST via NULLS LAST.
        s.add(AILog(id=12, user_id=101, provider="Deepseek", model="deepseek-flash", raw_response="null_ts", created_at=null()))
        await s.commit()

    # Open page 0 and verify page 1 ends with id=12 (NULLS LAST).
    page0 = await h.press("admin_ai_logs_0_all_all_all")
    page0_log_btns = [b for b in _buttons(page0) if b["payload"].startswith("admin_ai_log_")]
    assert len(page0_log_btns) == 8
    page1 = await h.press("admin_ai_logs_1_all_all_all", page0)
    page1_log_btns = [b for b in _buttons(page1) if b["payload"].startswith("admin_ai_log_")]
    assert page1_log_btns[-1]["payload"].startswith("admin_ai_log_12_")

    # Custom MSK date filter (invalid -> valid).
    date_btn = next(b["payload"] for b in _buttons(page0) if b["text"] == "📅 Даты")
    assert await h.press(date_btn, page0) is not None
    assert await h.app.states.get(admin_state_id) is not None
    bad_date = await h.send_text("31.02.2026")
    assert any(b["text"] == "⬅️ Назад к логам" for b in _buttons(bad_date))
    filtered = await h.send_text("11.12.2026")
    assert "11.12.2026 (МСК)" in filtered["text"]
    assert "Всего вызовов: <b>2</b>" in filtered["text"]
    filtered_log_btns = [b for b in _buttons(filtered) if b["payload"].startswith("ail:v:")]
    assert {int(b["payload"].split(":")[2]) for b in filtered_log_btns} == {2, 3}
    assert await h.app.states.get(admin_state_id) is None

    # Open detail from custom date list -> Back returns to exact custom date list.
    detail = await h.press(filtered_log_btns[0]["payload"], filtered)
    back_cb = next(b["payload"] for b in _buttons(detail) if b["text"] == "⬅️ Назад к логам")
    back_list = await h.press(back_cb, detail)
    assert "11.12.2026 (МСК)" in back_list["text"]

    # Stateless reset works even after StateStore is completely cleared.
    custom_date_btn = next(b["payload"] for b in _buttons(back_list) if b["text"].startswith("✅ 11.12.26"))
    prompt2 = await h.press(custom_date_btn, back_list)
    reset_cb = next(b["payload"] for b in _buttons(prompt2) if b["text"] == "🔄 Сбросить даты")
    await h.app.states.clear(admin_state_id)
    reset_list = await h.press(reset_cb, prompt2)
    assert "всё время" in reset_list["text"]
    assert "Всего вызовов: <b>12</b>" in reset_list["text"]

    # Empty custom date range still shows filter summary.
    d_btn = next(b["payload"] for b in _buttons(reset_list) if b["text"] == "📅 Даты")
    await h.press(d_btn, reset_list)
    empty = await h.send_text("01.01.2025")
    assert "пусты" in empty["text"]
    assert "01.01.2025 (МСК)" in empty["text"]

    # Selection mode across pages + date filter preserves selection.
    all_list = await h.press("admin_ai_logs_0_all_all_all")
    sel_enter = next(b["payload"] for b in _buttons(all_list) if b["text"] == "☑️ Выбрать")
    sel_p0 = await h.press(sel_enter, all_list)
    toggle_first = next(b["payload"] for b in _buttons(sel_p0) if b["payload"].startswith("ail:t:"))
    first_id = int(toggle_first.split(":")[2])
    sel_p0 = await h.press(toggle_first, sel_p0)
    assert "Выбрано: <b>1</b>" in sel_p0["text"]
    next_page_cb = next(b["payload"] for b in _buttons(sel_p0) if b["text"] == "▶️")
    sel_p1 = await h.press(next_page_cb, sel_p0)
    toggle_second = next(b["payload"] for b in _buttons(sel_p1) if b["payload"].startswith("ail:t:"))
    second_id = int(toggle_second.split(":")[2])
    sel_p1 = await h.press(toggle_second, sel_p1)
    assert "Выбрано: <b>2</b>" in sel_p1["text"]

    # Date filter inside selection mode keeps the 2 selected IDs.
    sel_date_cb = next(b["payload"] for b in _buttons(sel_p1) if b["text"] == "📅 Даты")
    await h.press(sel_date_cb, sel_p1)
    sel_filtered = await h.send_text("11.12.2026")
    assert "Выбрано: <b>2</b>" in sel_filtered["text"]

    # Export selected 2 logs.
    exp_sel_cb = next(b["payload"] for b in _buttons(sel_filtered) if "Скачать выбранные (2)" in b["text"])
    await h.press(exp_sel_cb, sel_filtered)
    assert len(h.uploaded_zips) == 1
    with zipfile.ZipFile(Path(os.devnull).parent / "x" if False else __import__("io").BytesIO(h.uploaded_zips[-1])) as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert {item["id"] for item in manifest} == {first_id, second_id}

    # Select page (id=2, id=3; note id=3 was already second_id on page 1 -> 3 total), unselect page -> 1 total, clear, exit.
    sp_cb = next(b["payload"] for b in _buttons(sel_filtered) if b["text"] == "☑️ Выбрать стр.")
    sel_filtered = await h.press(sp_cb, sel_filtered)
    assert "Выбрано: <b>3</b>" in sel_filtered["text"]
    unsp_cb = next(b["payload"] for b in _buttons(sel_filtered) if b["text"] == "☐ Снять стр.")
    sel_filtered = await h.press(unsp_cb, sel_filtered)
    assert "Выбрано: <b>1</b>" in sel_filtered["text"]
    clear_cb = next(b["payload"] for b in _buttons(sel_filtered) if b["text"] == "🗑 Очистить")
    sel_filtered = await h.press(clear_cb, sel_filtered)
    assert "Выбрано: <b>0</b>" in sel_filtered["text"]
    exit_cb = next(b["payload"] for b in _buttons(sel_filtered) if b["text"] == "✖️ Отмена выбора")
    exited = await h.press(exit_cb, sel_filtered)
    assert "☑️ Выбрать" in {b["text"] for b in _buttons(exited)}
    assert await h.app.states.get(admin_state_id) is None

    # User-scope isolation: selection on user 101 must not leak to user 202.
    u101 = await h.press("admin_user_ai_logs_101_0_all_all_all")
    u101_sel = await h.press(next(b["payload"] for b in _buttons(u101) if b["text"] == "☑️ Выбрать"), u101)
    u101_sel = await h.press(next(b["payload"] for b in _buttons(u101_sel) if b["payload"].startswith("ail:t:")), u101_sel)
    assert "Выбрано: <b>1</b>" in u101_sel["text"]
    uploads_before = len(h.uploaded_zips)
    await h.press("ail:xs:202:0")
    assert len(h.uploaded_zips) == uploads_before

    # Continuation export with MAX_EXPORT_LOGS_LIMIT=5 covers all 12 logs without duplicates.
    monkeypatch.setattr(max_admin_ai_logs, "MAX_EXPORT_LOGS_LIMIT", 5)
    collected_ids: list[int] = []
    msg = await h.press("export_ai_logs_0_all_all_all")
    while True:
        with zipfile.ZipFile(__import__("io").BytesIO(h.uploaded_zips[-1])) as zf:
            collected_ids.extend(item["id"] for item in json.loads(zf.read("manifest.json").decode("utf-8")))
        next_btns = [b for b in _buttons(msg) if b["payload"].startswith("ail:xp:")]
        if not next_btns:
            break
        msg = await h.press(next_btns[0]["payload"], msg)
    assert len(collected_ids) == 12
    assert set(collected_ids) == set(range(1, 13))
    assert collected_ids[-1] == 12

    # Deleted cursor returns friendly message without upload.
    uploads_before = len(h.uploaded_zips)
    deleted_msg = await h.press("ail:xp:999999:0:all:aa")
    assert "опорная запись удалена" in deleted_msg["text"]
    assert len(h.uploaded_zips) == uploads_before

    # Concurrent export lock rejects overlapping export for same (chat_id, user_id).
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocking_upload(_media_type, _path):
        started.set()
        await release.wait()

    h.upload_hook["fn"] = blocking_upload
    task1 = asyncio.create_task(h.press("export_ai_logs_0_all_all_all"))
    await started.wait()
    busy_msg = await h.press("export_ai_logs_0_all_all_all")
    assert "уже формируется" in busy_msg["text"]
    release.set()
    await task1
    h.upload_hook["fn"] = None

    # Malformed compact callback answers safely.
    await h.press("ail:bogus:123")

    # Navigation away clears pending date prompt state.
    await h.press("ail:d:0:0:all:aa:0")
    assert (await h.app.states.get(admin_state_id)).state == max_admin_ai_logs.AI_LOGS_DATE_RANGE_STATE
    await h.press("admin_ai_settings")
    assert await h.app.states.get(admin_state_id) is None

    await h.press("ail:d:0:0:all:aa:0")
    await h.press("view_client_101")
    assert await h.app.states.get(admin_state_id) is None

    # Non-admin blocked from ail:* and from pre-populated date-range state.
    await h.app.states.set(MAX_ID_OFFSET + 8888, 8888, max_admin_ai_logs.AI_LOGS_DATE_RANGE_STATE, {})
    monkeypatch.setattr(max_app_module.common, "is_admin", _async_false)
    assert await h.press("ail:l:0:0:all:aa:0", user_id=8888, chat_id=8888) is None
    denied = await h.send_text("11.12.2026", user_id=8888, chat_id=8888)
    assert "Недостаточно прав" in denied["text"]
    assert await h.app.states.get(MAX_ID_OFFSET + 8888) is None


def test_official_provider_and_export_limits():
    assert OPENAI_CHAT_MAX_TOKENS == 128000
    assert CLAUDE_CHAT_MAX_TOKENS == 128000
    assert CLAUDE_NONSTREAMING_MAX_TOKENS == 21333
    assert GEMINI_CHAT_MAX_TOKENS == 65536
    assert DEEPSEEK_CHAT_MAX_TOKENS == 393216

    assert get_chat_output_token_limit(PROVIDER_OPENAI, "gpt-5.6-terra") == 128000
    assert get_chat_output_token_limit(PROVIDER_CLAUDE, "claude-sonnet-5") == 128000
    assert get_chat_output_token_limit(PROVIDER_CLAUDE, "claude-opus-5") == 128000
    assert get_chat_output_token_limit(PROVIDER_CLAUDE, "claude-haiku-4-5-20251001") == 64000
    assert get_chat_output_token_limit(PROVIDER_GEMINI, "gemini-3.7-flash") == 65536
    assert get_chat_output_token_limit(PROVIDER_DEEPSEEK, "deepseek-flash", REASONING_NONE) == 393216
    assert validate_model_setting(PROVIDER_DEEPSEEK, "deepseek-flash", "max_output_tokens", 393216, reasoning_effort=REASONING_NONE) == 393216
    assert get_chat_output_token_limit(PROVIDER_PERPLEXITY, "fast") == 128000
    assert get_chat_output_token_limit(PROVIDER_PERPLEXITY, "low") == 128000
    assert get_chat_output_token_limit(PROVIDER_PERPLEXITY, "anthropic/claude-sonnet-4-6") == 128000
    assert get_chat_output_token_limit(PROVIDER_PERPLEXITY, "anthropic/claude-haiku-4-5") == 64000
    assert get_chat_output_token_limit(PROVIDER_KIE, "gemini-3-flash") == 65536
    assert get_chat_output_token_limit(PROVIDER_KIE, "claude-haiku-4-5") == 64000
    assert get_chat_output_token_limit(PROVIDER_KIE, "gpt-5-6-luna") == 128000
    assert get_chat_output_token_limit(PROVIDER_KIE, "grok-4-3") == 1000000

    assert get_provider_vision_max_tokens(PROVIDER_CLAUDE, "claude-haiku-4-5-20251001") == 64000
    assert get_provider_vision_max_tokens(PROVIDER_CLAUDE, "claude-sonnet-5") == 128000
    assert get_provider_vision_max_tokens(PROVIDER_OPENAI, "gpt-5.6-terra") == 128000
    assert get_provider_vision_max_tokens(PROVIDER_GEMINI, "gemini-3.7-flash") == 65536
    assert get_provider_vision_max_tokens(PROVIDER_DEEPSEEK, "deepseek-flash") == 393216
    assert get_provider_vision_max_tokens(PROVIDER_KIE, "gemini-2.5-flash") == 65536

    for prov, mod, expected_auto in (
        (PROVIDER_OPENAI, "gpt-5.6-terra", None),
        (PROVIDER_GEMINI, "gemini-3.7-flash", None),
        (PROVIDER_DEEPSEEK, "deepseek-flash", None),
        (PROVIDER_PERPLEXITY, "anthropic/claude-sonnet-4-6", None),
        (PROVIDER_KIE, "gemini-3-flash", None),
        (PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", None),
        (PROVIDER_CLAUDE, "claude-sonnet-5", 128000),
        (PROVIDER_CLAUDE, "claude-haiku-4-5-20251001", 64000),
    ):
        resolved = ResolvedModelSettings(prov, mod, "chat", None, None, REASONING_AUTO, "default")
        assert wire_max_output_tokens(resolved) == expected_auto

    # KIE Responses omits max_output_tokens when None and forwards it when set.
    req_auto = build_kie_chat_request("k", "https://api.kie.ai", "gpt-5-6-luna", [], "sys")
    assert "max_output_tokens" not in req_auto.payload
    req_set = build_kie_chat_request("k", "https://api.kie.ai", "gpt-5-6-luna", [], "sys", max_output_tokens=32000)
    assert req_set.payload["max_output_tokens"] == 32000

    # Export limits match official Telegram (50 MiB) and MAX (4 GiB) upload docs.
    assert DEFAULT_EXPORT_LOGS_LIMIT == 500
    assert TELEGRAM_EXPORT_COMPRESSED_BYTES == 50 * 1024 * 1024
    assert MAX_EXPORT_COMPRESSED_BYTES == 4 * 1024 * 1024 * 1024
    assert TELEGRAM_EXPORT_UNCOMPRESSED_BYTES == 512 * 1024 * 1024
    assert MAX_EXPORT_UNCOMPRESSED_BYTES == 512 * 1024 * 1024


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ("telegram", "max"))
async def test_real_anthropic_sdk_streams_above_threshold_and_extracts_usage(monkeypatch, surface):
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if body.get("stream"):
            sse = (
                'event: message_start\n'
                'data: {"type":"message_start","message":{"id":"msg_s1","type":"message","role":"assistant","content":[],"model":"'
                + body["model"]
                + '","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1200,"cache_creation_input_tokens":50,"cache_read_input_tokens":800,"output_tokens":1}}}\n\n'
                'event: content_block_start\n'
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":"sig"}}\n\n'
                'event: content_block_delta\n'
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"SECRET_THOUGHT"}}\n\n'
                'event: content_block_stop\n'
                'data: {"type":"content_block_stop","index":0}\n\n'
                'event: content_block_start\n'
                'data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n'
                'event: content_block_delta\n'
                'data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Visible reply"}}\n\n'
                'event: content_block_stop\n'
                'data: {"type":"content_block_stop","index":1}\n\n'
                'event: message_delta\n'
                'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":420}}\n\n'
                'event: message_stop\n'
                'data: {"type":"message_stop"}\n\n'
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "msg_c1",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": "Short reply"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens":100, "output_tokens":12},
            },
        )

    real_cls = anthropic.AsyncAnthropic

    class TransportAnthropic(real_cls):
        def __init__(self, *args, **kwargs):
            kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            super().__init__(*args, **kwargs)

    target_mod = ai_integration if surface == "telegram" else max_ai
    monkeypatch.setattr(target_mod.anthropic, "AsyncAnthropic", TransportAnthropic)

    async def invoke(model: str, max_tokens: int | None):
        capture: dict = {}
        if surface == "telegram":
            text = await ai_integration._call_claude_api(
                "sk-ant-test", model, [], "", "sys", request_capture=capture, max_output_tokens=max_tokens
            )
        else:
            text = await max_ai._call_claude(
                "sk-ant-test", model, [], "sys", None, request_capture=capture, max_output_tokens=max_tokens
            )
        return text, capture

    # 1. Sonnet 5 Auto -> 128000, streamed, skips thinking, merges usage.
    text, capture = await invoke("claude-sonnet-5", None)
    assert text == "Visible reply"
    assert "SECRET_THOUGHT" not in text
    assert seen_bodies[-1]["max_tokens"] == 128000
    assert seen_bodies[-1]["stream"] is True
    assert capture["payload"]["stream"] is True
    assert capture["finish_reason"] == "end_turn"
    assert extract_usage_token_counts(capture["usage"]) == {
        "prompt_tokens": 1200,
        "cached_tokens": 800,
        "completion_tokens": 420,
        "reasoning_tokens": None,
    }

    # 2. Haiku 4.5 Auto -> 64000 (not 128000!), streamed.
    _, _ = await invoke("claude-haiku-4-5-20251001", None)
    assert seen_bodies[-1]["max_tokens"] == 64000
    assert seen_bodies[-1]["stream"] is True

    # 3. Explicit 4096 <= 21333 -> non-streaming.
    short_text, short_cap = await invoke("claude-sonnet-5", 4096)
    assert short_text == "Short reply"
    assert seen_bodies[-1]["max_tokens"] == 4096
    assert not seen_bodies[-1].get("stream")
    assert "stream" not in short_cap["payload"]


@pytest.mark.asyncio
async def test_budget_exhausted_alert_reports_resolved_scoped_max_tokens(parity_db, monkeypatch):
    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.provider = PROVIDER_DEEPSEEK
        cfg.deepseek_model = "deepseek-v4-pro"
        cfg.max_output_tokens = 4096  # stale legacy value that must NOT be reported
        s.add(
            AIModelSettings(
                provider=PROVIDER_DEEPSEEK,
                model="deepseek-v4-pro",
                channel="chat",
                max_output_tokens=120000,
                reasoning_effort=REASONING_MAX,
            )
        )
        await s.commit()

    exhausted_resp = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="", reasoning_content="x" * 200))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=120000, completion_tokens_details=SimpleNamespace(reasoning_tokens=120000)),
    )

    async def fake_ds_create(*_args, **_kwargs):
        return exhausted_resp

    # Telegram
    tg_alert = AsyncMock(return_value=True)
    monkeypatch.setattr(ai_integration, "async_session_maker", parity_db)
    monkeypatch.setattr(ai_integration, "send_output_budget_exhausted_alert", tg_alert)
    monkeypatch.setattr(ai_integration, "send_terminal_ai_failure_alert", AsyncMock(return_value=True))
    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=fake_ds_create):
        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.get_ai_response(101, "hi", "User", "unknown")
    assert tg_alert.await_args.kwargs["max_tokens"] == 120000

    # MAX
    max_alert = AsyncMock(return_value=True)
    monkeypatch.setattr(max_ai, "async_session_maker", parity_db)
    monkeypatch.setattr(max_ai, "send_output_budget_exhausted_alert", max_alert)
    monkeypatch.setattr(max_ai, "send_terminal_ai_failure_alert", AsyncMock(return_value=True))
    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=fake_ds_create):
        with pytest.raises(max_ai.AIServiceError):
            await max_ai.get_ai_response(101, "hi")
    assert max_alert.await_args.kwargs["max_tokens"] == 120000


@pytest.mark.asyncio
async def test_kie_multimodal_captures_usage_and_omits_default_max_tokens(monkeypatch):
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "code": 200,
                "data": {
                    "choices": [{"finish_reason": "stop", "message": {"content": "transcribed"}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                },
            },
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_client(transport=httpx.MockTransport(handler)),
    )

    tg_cap: dict = {}
    assert await ai_integration._call_kie_multimodal("k", "https://api.kie.ai", "gemini-3-flash", "sys", [], request_capture=tg_cap) == "transcribed"
    assert "max_tokens" not in seen[-1]
    assert tg_cap["http_status"] == 200
    assert tg_cap["finish_reason"] == "stop"
    assert extract_usage_token_counts(tg_cap["usage"])["completion_tokens"] == 10

    max_cap: dict = {}
    assert await max_ai._call_kie_multimodal("k", "https://api.kie.ai", "gemini-3-flash", "sys", [], request_capture=max_cap) == "transcribed"
    assert "max_tokens" not in seen[-1]
    assert max_cap["http_status"] == 200
    assert max_cap["finish_reason"] == "stop"
    assert extract_usage_token_counts(max_cap["usage"])["completion_tokens"] == 10


class _RecordingTgSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[object, object]] = []
        self.fs_paths_seen: list[Path] = []
        self._seq = 500

    async def close(self) -> None:
        return None

    async def make_request(self, bot, method, timeout=None):
        if isinstance(method, SendDocument) and isinstance(method.document, FSInputFile):
            doc_path = Path(method.document.path)
            assert doc_path.exists(), f"FSInputFile missing at send time: {doc_path}"
            self.fs_paths_seen.append(doc_path)
            method = method.model_copy(
                update={"document": BufferedInputFile(doc_path.read_bytes(), filename=method.document.filename or doc_path.name)}
            )
        self.calls.append((method, timeout))
        if isinstance(method, AnswerCallbackQuery):
            return True
        self._seq += 1
        chat_id = int(getattr(method, "chat_id", 1))
        return TgMessage(
            message_id=self._seq,
            date=datetime.now(timezone.utc),
            chat=Chat(id=chat_id, type=ChatType.PRIVATE),
            from_user=TgUser(id=999, is_bot=True, first_name="Bot"),
            text=getattr(method, "text", None) or getattr(method, "caption", None) or "",
        )

    async def stream_content(self, url, headers=None, timeout=30, chunk_size=65536, raise_for_status=True):
        if False:
            yield b""


@pytest.mark.asyncio
async def test_gemini_thought_parts_skipped_across_all_six_paths_and_redacted(monkeypatch):
    assert extract_gemini_candidate_text([]) == (False, "")
    assert extract_gemini_candidate_text([{"content": {"parts": []}}]) == (False, "")
    assert extract_gemini_candidate_text([
        {"content": {"parts": [{"thought": True, "text": "SECRET_THOUGHT"}, {"text": "Part A"}, {"text": " Part B"}]}}
    ]) == (True, "Part A Part B")
    assert "SECRET_THOUGHT" not in json.dumps(
        redact_gemini_thought_parts({"candidates": [{"content": {"parts": [{"thought": True, "text": "SECRET_THOUGHT"}, {"text": "ok"}]}}]})
    )

    visible_payload = {
        "candidates": [{
            "finishReason": "STOP",
            "content": {
                "parts": [
                    {"thought": True, "text": "SECRET_GEMINI_THOUGHT"},
                    {"text": "Hello"},
                    {"text": " world"},
                ]
            },
        }],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "thoughtsTokenCount": 20},
    }
    exhausted_payload = {
        "candidates": [{
            "finishReason": "MAX_TOKENS",
            "content": {
                "parts": [{"thought": True, "text": "SECRET_GEMINI_THOUGHT"}],
            },
        }],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 0, "thoughtsTokenCount": 100},
    }

    current_payload = {"data": visible_payload}
    real_client = httpx.AsyncClient

    def _patched_client(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=current_payload["data"])),
            **{k: v for k, v in kwargs.items() if k in {"timeout", "trust_env"}},
        )

    monkeypatch.setattr(httpx, "AsyncClient", _patched_client)

    # All 6 direct Gemini paths skip thought: true and join visible parts.
    tg_hist = [SimpleNamespace(role="user", content="hi")]
    max_hist = [{"role": "user", "content": "hi"}]
    assert await ai_integration._call_gemini_api("k", "gemini-2.5-flash", tg_hist, "", "sys") == "Hello world"
    assert await max_ai._call_gemini("k", "gemini-2.5-flash", max_hist, "sys", None) == "Hello world"
    tg_vis_cap: dict = {}
    assert await ai_integration._call_gemini_vision("k", "gemini-2.5-flash", b"\x89PNG", "desc", request_capture=tg_vis_cap) == "Hello world"
    assert "SECRET_GEMINI_THOUGHT" not in (tg_vis_cap.get("provider_response_payload") or "")
    max_vis_cap: dict = {}
    assert await max_ai._analyze_gemini("k", "gemini-2.5-flash", b"\x89PNG", "sys", "desc", 0.5, request_capture=max_vis_cap) == "Hello world"
    assert "SECRET_GEMINI_THOUGHT" not in (max_vis_cap.get("provider_response_payload") or "")
    assert await ai_integration._call_gemini_transcribe("k", "", b"OggS", "a.ogg") == "Hello world"
    assert await max_ai._transcribe_gemini("k", "", b"OggS", "a.ogg") == "Hello world"

    # MAX_TOKENS with only thought part -> output_budget_exhausted + finish_reason + usage + no thought leak.
    current_payload["data"] = exhausted_payload
    for call_fn, exc_cls in (
        (lambda cap: ai_integration._call_gemini_api("k", "gemini-2.5-flash", tg_hist, "", "sys", request_capture=cap), ai_integration.AIResponseError),
        (lambda cap: max_ai._call_gemini("k", "gemini-2.5-flash", max_hist, "sys", None, request_capture=cap), max_ai.AIResponseError),
    ):
        cap: dict = {}
        with pytest.raises(exc_cls) as exc_info:
            await call_fn(cap)
        assert exc_info.value.classification == "output_budget_exhausted"
        assert exc_info.value.finish_reason == "MAX_TOKENS"
        assert exc_info.value.usage is not None
        assert "SECRET_GEMINI_THOUGHT" not in (getattr(exc_info.value, "provider_response_payload", "") or "")
        assert "SECRET_GEMINI_THOUGHT" not in (cap.get("provider_response_payload") or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ("telegram", "max"))
async def test_openai_claude_kie_truncated_empty_classified_as_output_budget_exhausted(monkeypatch, surface):
    target_mod = ai_integration if surface == "telegram" else max_ai
    exc_cls = target_mod.AIResponseError

    # 1. OpenAI finish_reason=length with empty content.
    oai_resp = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content=""))],
        usage=SimpleNamespace(prompt_tokens=40, completion_tokens=500, total_tokens=540),
    )
    with patch("openai.resources.chat.completions.AsyncCompletions.create", new=AsyncMock(return_value=oai_resp)):
        with pytest.raises(exc_cls) as exc_info:
            if surface == "telegram":
                await ai_integration._call_openai_api("sk-oai", "gpt-5.6-terra", [], "", "sys")
            else:
                await max_ai._call_openai("sk-oai", "gpt-5.6-terra", [], None)
        assert exc_info.value.classification == "output_budget_exhausted"
        assert exc_info.value.http_status == 200
        assert exc_info.value.finish_reason == "length"
        assert exc_info.value.usage is not None

    # 2. Claude stop_reason=max_tokens with only thinking block (empty visible text).
    claude_msg = SimpleNamespace(
        id="msg_trunc",
        stop_reason="max_tokens",
        content=[SimpleNamespace(type="thinking", thinking="HIDDEN_CLAUDE")],
        usage=SimpleNamespace(input_tokens=30, output_tokens=400),
    )
    monkeypatch.setattr(target_mod, "send_anthropic_message", AsyncMock(return_value=claude_msg))
    with pytest.raises(exc_cls) as exc_info:
        if surface == "telegram":
            await ai_integration._call_claude_api("sk-ant", "claude-sonnet-5", [], "", "sys")
        else:
            await max_ai._call_claude("sk-ant", "claude-sonnet-5", [], "sys", None)
    assert exc_info.value.classification == "output_budget_exhausted"
    assert exc_info.value.http_status == 200
    assert exc_info.value.finish_reason == "max_tokens"
    assert exc_info.value.usage is not None

    # 3. KIE chat (SSE and JSON) truncated with empty visible text.
    kie_sse = (
        'data: {"choices":[{"index":0,"delta":{"reasoning_content":"HIDDEN_KIE"},"finish_reason":"length"}],'
        '"usage":{"prompt_tokens":20,"completion_tokens":300,"total_tokens":320}}\n\n'
        "data: [DONE]\n\n"
    )
    kie_json = {
        "choices": [{"index": 0, "message": {"content": ""}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 300, "total_tokens": 320},
    }
    real_client = httpx.AsyncClient
    for resp_factory in (
        lambda: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=kie_sse.encode("utf-8")),
        lambda: httpx.Response(200, json=kie_json),
    ):
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda *args, _rf=resp_factory, **kwargs: real_client(
                transport=httpx.MockTransport(lambda req: _rf())
            ),
        )
        with pytest.raises(exc_cls) as exc_info:
            if surface == "telegram":
                await ai_integration._call_kie_chat("sk-kie", "https://api.kie.ai", "gemini-3-flash", [], "", "sys")
            else:
                await max_ai._call_kie_text_chat("sk-kie", "https://api.kie.ai", "gemini-3-flash", [], "sys", None)
        assert exc_info.value.classification == "output_budget_exhausted"
        assert exc_info.value.http_status == 200
        assert exc_info.value.finish_reason == "length"
        assert exc_info.value.usage is not None


@pytest.mark.asyncio
async def test_deepseek_error_payload_and_ailog_never_leak_reasoning_content(parity_db, monkeypatch):
    secret = "SUPER_SECRET_DEEPSEEK_COT_987654"
    exhausted_resp = SimpleNamespace(
        id="chatcmpl-ds-1",
        model="deepseek-v4-flash",
        choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="", reasoning_content=secret))],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=34, completion_tokens_details=SimpleNamespace(reasoning_tokens=34)),
    )
    serialized = json.loads(
        build_safe_deepseek_response_payload(exhausted_resp, finish_reason="length", usage={"prompt_tokens": 12, "completion_tokens": 34})
    )
    assert serialized["id"] == "chatcmpl-ds-1"
    assert serialized["choices"] == [{"finish_reason": "length"}]
    assert serialized["usage"]["completion_tokens"] == 34
    assert secret not in json.dumps(serialized)

    async def fake_ds_create(*_args, **_kwargs):
        return exhausted_resp

    # Direct calls + full get_ai_response persistence on both Telegram and MAX.
    monkeypatch.setattr(ai_integration, "async_session_maker", parity_db)
    monkeypatch.setattr(ai_integration, "send_output_budget_exhausted_alert", AsyncMock(return_value=True))
    monkeypatch.setattr(ai_integration, "send_terminal_ai_failure_alert", AsyncMock(return_value=True))
    monkeypatch.setattr(max_ai, "async_session_maker", parity_db)
    monkeypatch.setattr(max_ai, "send_output_budget_exhausted_alert", AsyncMock(return_value=True))
    monkeypatch.setattr(max_ai, "send_terminal_ai_failure_alert", AsyncMock(return_value=True))

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=fake_ds_create):
        with pytest.raises(ai_integration.AIResponseError) as tg_err:
            await ai_integration._call_deepseek_api("sk-ds", "deepseek-flash", [], "", "sys")
        assert secret not in (tg_err.value.provider_response_payload or "")
        assert '"finish_reason": "length"' in (tg_err.value.provider_response_payload or "")

        with pytest.raises(max_ai.AIResponseError) as max_err:
            await max_ai._call_deepseek("sk-ds", "deepseek-flash", [], None)
        assert secret not in (max_err.value.provider_response_payload or "")
        assert '"finish_reason": "length"' in (max_err.value.provider_response_payload or "")

        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.get_ai_response(101, "hi", "User", "unknown")
        with pytest.raises(max_ai.AIServiceError):
            await max_ai.get_ai_response(101, "hi")

    async with parity_db() as s:
        logs = (await s.scalars(select(AILog))).all()
    assert len(logs) >= 2
    for row in logs:
        assert secret not in (row.provider_response_payload or "")
        assert secret not in (row.error_message or "")
        assert secret not in (row.raw_response or "")
        parsed = json.loads(row.provider_response_payload)
        assert parsed["choices"] == [{"finish_reason": "length"}]
        assert parsed["usage"]["prompt_tokens"] == 12


@pytest.mark.asyncio
async def test_telegram_get_ai_response_direct_closes_session_passes_timeout_proxy_and_handles_timeout(parity_db, monkeypatch):
    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.provider = PROVIDER_DEEPSEEK
        cfg.deepseek_model = "deepseek-flash"
        cfg.deepseek_api_key = "sk-ds"
        cfg.openai_model = "gpt-5.6-terra"
        cfg.openai_api_key = "sk-oai"
        cfg.primary_timeout = 245
        cfg.use_proxy = False
        await s.commit()

    session_state = {"open": False}

    class _TrackedSessionCtx:
        def __init__(self) -> None:
            self._inner = parity_db()

        async def __aenter__(self):
            session_state["open"] = True
            return await self._inner.__aenter__()

        async def __aexit__(self, exc_type, exc, tb):
            try:
                return await self._inner.__aexit__(exc_type, exc, tb)
            finally:
                session_state["open"] = False

    monkeypatch.setattr(handlers, "async_session_maker", lambda: _TrackedSessionCtx())

    ds_seen: dict = {}

    async def fake_ds(*args, **kwargs):
        ds_seen["session_open"] = session_state["open"]
        ds_seen["timeout"] = kwargs.get("timeout")
        ds_seen["use_proxy"] = kwargs.get("use_proxy")
        return "ds ok"

    monkeypatch.setattr(handlers, "_call_deepseek_api", fake_ds)
    assert await handlers.get_ai_response_direct(101, "sys", "hello") == "ds ok"
    assert ds_seen == {"session_open": False, "timeout": 245.0, "use_proxy": False}

    # OpenAI receives timeout=245.0 and session is closed.
    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.provider = PROVIDER_OPENAI
        await s.commit()

    oai_seen: dict = {}

    async def fake_oai(*args, **kwargs):
        oai_seen["session_open"] = session_state["open"]
        oai_seen["timeout"] = kwargs.get("timeout")
        return "oai ok"

    monkeypatch.setattr(handlers, "_call_openai_api", fake_oai)
    assert await handlers.get_ai_response_direct(101, "sys", "hello") == "oai ok"
    assert oai_seen == {"session_open": False, "timeout": 245.0}

    # Timeout raises AIServiceError with classification="timeout".
    async def slow_oai(*args, **kwargs):
        await asyncio.sleep(5)
        return "late"

    monkeypatch.setattr(handlers, "_call_openai_api", slow_oai)
    monkeypatch.setattr(handlers, "resolve_primary_timeout", lambda _cfg: 0.05)
    with pytest.raises(handlers.AIServiceError) as exc_info:
        await handlers.get_ai_response_direct(101, "sys", "hello")
    assert getattr(exc_info.value, "classification", None) == "timeout"


@pytest.mark.asyncio
async def test_telegram_ai_log_file_auto_zip_limits_none_message_and_timeout(parity_db, monkeypatch, tmp_path):
    async with parity_db() as s:
        s.add(
            AILog(
                id=50,
                user_id=101,
                provider="Deepseek",
                model="deepseek-flash",
                raw_response="A" * 10000,
                created_at=datetime(2026, 12, 15, 10, 0),
            )
        )
        await s.commit()

    monkeypatch.setattr(handlers, "async_session_maker", parity_db)
    monkeypatch.setattr(handlers, "is_admin", _async_true)
    monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_TMP_DIR", tmp_path)
    session = _RecordingTgSession()
    bot = Bot("123456:TEST_BOT_TOKEN", session=session)
    try:
        admin_user = TgUser(id=777, is_bot=False, first_name="Admin")
        msg = TgMessage(
            message_id=10,
            date=datetime.now(timezone.utc),
            chat=Chat(id=777, type=ChatType.PRIVATE),
            from_user=TgUser(id=999, is_bot=True, first_name="Bot"),
            text="log detail",
        ).as_(bot)
        cb = CallbackQuery(id="cb1", from_user=admin_user, chat_instance="ci", data="admin_ai_log_file_50", message=msg).as_(bot)

        # 1. Above limit -> auto-zips single .txt via FSInputFile, passes request_timeout=300, cleans up temp ZIP.
        monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_COMPRESSED_BYTES", 2048)
        await handlers.send_ai_log_file(cb, 50)
        doc_calls = [(m, t) for m, t in session.calls if isinstance(m, SendDocument)]
        assert len(doc_calls) == 1
        doc_method, doc_timeout = doc_calls[0]
        assert doc_timeout == 300
        assert doc_method.document.filename == "ai_log_50_Deepseek_deepseek-flash.txt.zip"
        assert "ZIP" in (doc_method.caption or "")
        with zipfile.ZipFile(io.BytesIO(doc_method.document.data)) as zf:
            assert "ai_log_50_Deepseek_deepseek-flash.txt" in zf.namelist()
            assert "A" * 10000 in zf.read("ai_log_50_Deepseek_deepseek-flash.txt").decode("utf-8")
        assert session.fs_paths_seen and not session.fs_paths_seen[-1].exists()

        # 2. Even compressed ZIP still exceeds limit -> friendly message, no SendDocument, callback already answered.
        session.calls.clear()
        monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_COMPRESSED_BYTES", 50)
        await handlers.send_ai_log_file(cb, 50)
        assert not any(isinstance(m, SendDocument) for m, _ in session.calls)
        sent_msgs = [m for m, _ in session.calls if isinstance(m, SendMessage)]
        assert any("50 МБ" in (m.text or "") for m in sent_msgs)

        # 3. callback.message is None -> friendly alert without crashing.
        session.calls.clear()
        cb_none = CallbackQuery(id="cb2", from_user=admin_user, chat_instance="ci", data="admin_ai_log_file_50", message=None).as_(bot)
        await handlers.send_ai_log_file(cb_none, 50)
        alerts = [m for m, _ in session.calls if isinstance(m, AnswerCallbackQuery)]
        assert any(a.show_alert for a in alerts)

        # 4. _run_ai_logs_export streams via FSInputFile, forwards request_timeout=300, and unlinks temp ZIP.
        session.calls.clear()
        session.fs_paths_seen.clear()
        monkeypatch.setattr(handlers, "TELEGRAM_AI_LOG_EXPORT_COMPRESSED_BYTES", 50 * 1024 * 1024)
        await handlers._run_ai_logs_export(cb, period="all")
        exp_docs = [(m, t) for m, t in session.calls if isinstance(m, SendDocument)]
        assert len(exp_docs) == 1
        assert exp_docs[0][1] == 300
        assert len(session.fs_paths_seen) == 1
        assert not session.fs_paths_seen[0].exists()
    finally:
        await bot.session.close()


@pytest.mark.asyncio
async def test_max_upload_timeout_single_log_limit_and_admin_state_guards(parity_db, monkeypatch, tmp_path):
    # 1. MaxApiClient.upload_file passes ClientTimeout(total=None, connect=30, sock_connect=30, sock_read=300).
    sample = tmp_path / "log.zip"
    sample.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    recorded_timeout: dict = {}

    class _FakeResp:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

        async def text(self):
            return json.dumps({"token": "tok_ok"})

    class _FakeHttpSession:
        closed = False

        def post(self, url, *, data=None, timeout=None):
            recorded_timeout["url"] = url
            recorded_timeout["timeout"] = timeout
            return _FakeResp()

    raw_client = MaxApiClient(token="t", base_url="http://max.test")
    raw_client._session = _FakeHttpSession()
    monkeypatch.setattr(raw_client, "create_upload", AsyncMock(return_value={"url": "http://upload.test/1"}))
    res = await raw_client.upload_file("file", sample)
    assert res["token"] == "tok_ok"
    assert (
        recorded_timeout["timeout"].connect == 30
        and recorded_timeout["timeout"].sock_connect == 30
        and recorded_timeout["timeout"].sock_read == 300
        and 300.0 <= recorded_timeout["timeout"].total <= 301.0
    )

    # 2. MAX download_ai_log_file rejects log exceeding MAX_EXPORT_COMPRESSED_BYTES without uploading.
    h = _make_max_harness(parity_db, monkeypatch)
    async with parity_db() as s:
        s.add(AILog(id=60, user_id=101, provider="Deepseek", model="deepseek-flash", raw_response="Z" * 2000, created_at=datetime(2026, 12, 15, 11, 0)))
        s.add(AIModelSettings(provider=PROVIDER_DEEPSEEK, model="deepseek-flash", channel="chat", reasoning_effort=REASONING_NONE))
        await s.commit()
    monkeypatch.setattr(max_admin_ai_logs, "MAX_EXPORT_COMPRESSED_BYTES", 128)
    err_msg = await h.press("admin_ai_log_file_60")
    assert err_msg is not None and "превышает" in err_msg["text"].lower()
    assert len(h.uploaded_zips) == 0

    # 3. MAX admin_ai_model_temperature shows cancel button and cancels cleanly; dangling max_tokens state cleared on fallback.
    admin_state_id = MAX_ID_OFFSET + 777
    temp_prompt = await h.press("admin_ai_model_temperature_Deepseek")
    assert "admin_ai_cancel_model_temperature_Deepseek" in {b["payload"] for b in _buttons(temp_prompt)}
    assert (await h.app.states.get(admin_state_id)).state == "admin_ai_model_temperature"
    back_card = await h.press("admin_ai_cancel_model_temperature_Deepseek", temp_prompt)
    assert "Deepseek" in back_card["text"]
    assert await h.app.states.get(admin_state_id) is None

    await h.press("admin_ai_model_max_tokens_Deepseek")
    assert (await h.app.states.get(admin_state_id)).state == "admin_ai_model_max_tokens"
    await h.press("admin_ai_text_fallback")
    assert await h.app.states.get(admin_state_id) is None

    # 4. Non-admin cannot submit admin_ai_set_fallback_timeout even with pre-populated state.
    await h.app.states.set(MAX_ID_OFFSET + 5555, 5555, "admin_ai_set_fallback_timeout", {"field": "fallback_timeout"})
    monkeypatch.setattr(max_app_module.common, "is_admin", _async_false)
    denied = await h.send_text("999", user_id=5555, chat_id=5555)
    assert "Недостаточно прав" in denied["text"]
    assert await h.app.states.get(MAX_ID_OFFSET + 5555) is None
    async with parity_db() as s:
        assert (await s.get(AIConfig, 1)).fallback_timeout == 300


@pytest.mark.asyncio
async def test_telegram_fallback_admin_guards_html_escape_and_stale_state_cleanup(parity_db, monkeypatch):
    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.allow_fallback = False
        cfg.fallback_provider = PROVIDER_DEEPSEEK
        cfg.fallback_model = "deepseek-flash"
        await s.commit()

    monkeypatch.setattr(handlers, "async_session_maker", parity_db)
    session = _RecordingTgSession()
    bot = Bot("123456:TEST_BOT_TOKEN", session=session)
    storage = MemoryStorage()
    handlers.router._parent_router = None
    dp = Dispatcher(storage=storage)
    dp.include_router(handlers.router)

    try:
        seq = {"u": 0}

        async def feed_cb(data: str, *, uid: int):
            seq["u"] += 1
            session.calls.clear()
            msg = TgMessage(
                message_id=20,
                date=datetime.now(timezone.utc),
                chat=Chat(id=uid, type=ChatType.PRIVATE),
                from_user=TgUser(id=999, is_bot=True, first_name="Bot"),
                text="menu",
            )
            upd = Update(
                update_id=seq["u"],
                callback_query=CallbackQuery(
                    id=f"c_{seq['u']}",
                    from_user=TgUser(id=uid, is_bot=False, first_name="U"),
                    chat_instance="ci",
                    data=data,
                    message=msg,
                ),
            )
            await dp.feed_update(bot, upd)
            return list(session.calls)

        # Non-admin rejected across all guarded callbacks and pre-populated FSM states.
        monkeypatch.setattr(handlers, "is_admin", _async_false)
        for cb_data in (
            "fb_model_setting_max_tokens",
            "fb_model_setting_reasoning",
            "fb_reasoning_Deepseek_high",
            "fb_set_timeout",
            "main_chat_set_timeout",
            "set_ai_timeout",
            "admin_ai_text_fallback",
            "admin_ai_fallback_toggle",
            "admin_ai_fallback_provider",
            "admin_ai_fallback_set_provider_OpenAI",
        ):
            calls = await feed_cb(cb_data, uid=4444)
            assert not any(isinstance(m, (EditMessageText, SendMessage)) for m, _ in calls), f"Non-admin leaked UI on {cb_data}"
            alerts = [m for m, _ in calls if isinstance(m, AnswerCallbackQuery)]
            assert any(a.show_alert and "прав" in (a.text or "").lower() for a in alerts), f"Missing alert on {cb_data}"

        non_admin_state = FSMContext(storage=storage, key=StorageKey(bot_id=bot.id, chat_id=4444, user_id=4444))
        for st_val in (handlers.AdminStates.set_model_max_tokens, handlers.AdminStates.set_ai_timeout):
            await non_admin_state.set_state(st_val)
            seq["u"] += 1
            session.calls.clear()
            await dp.feed_update(
                bot,
                Update(
                    update_id=seq["u"],
                    message=TgMessage(
                        message_id=seq["u"],
                        date=datetime.now(timezone.utc),
                        chat=Chat(id=4444, type=ChatType.PRIVATE),
                        from_user=TgUser(id=4444, is_bot=False, first_name="U"),
                        text="12345",
                    ),
                ),
            )
            assert await non_admin_state.get_state() is None
            assert not any(isinstance(m, SendMessage) for m, _ in session.calls)

        async with parity_db() as s:
            cfg = await s.get(AIConfig, 1)
            assert cfg.allow_fallback is False
            assert cfg.fallback_provider == PROVIDER_DEEPSEEK
            assert cfg.fallback_timeout == 300

        # Admin: stale set_model_max_tokens / set_ai_timeout cleared on open_text_fallback & fb_model_setting_reasoning.
        monkeypatch.setattr(handlers, "is_admin", _async_true)
        admin_state = FSMContext(storage=storage, key=StorageKey(bot_id=bot.id, chat_id=777, user_id=777))
        await admin_state.set_state(handlers.AdminStates.set_model_max_tokens)
        await feed_cb("admin_ai_text_fallback", uid=777)
        assert await admin_state.get_state() is None

        await admin_state.set_state(handlers.AdminStates.set_ai_timeout)
        await feed_cb("fb_model_setting_reasoning", uid=777)
        assert await admin_state.get_state() is None

        # HTML escaping on fallback provider/model strings.
        async with parity_db() as s:
            cfg = await s.get(AIConfig, 1)
            cfg.fallback_provider = "OpenRouter"
            cfg.fallback_model = "vendor/<bad>&model"
            await s.commit()
        rendered_text, _ = await handlers._text_fallback_render_data()
        assert "vendor/&lt;bad&gt;&amp;model" in rendered_text
        assert "<bad>" not in rendered_text
    finally:
        handlers.router._parent_router = None
        await dp.storage.close()
        await bot.session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ("telegram", "max"))
async def test_anthropic_sse_midstream_error_empty_partial_and_boundary(monkeypatch, surface):
    import error_reporting

    class _ChunkStream(httpx.AsyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def __aiter__(self):
            for chunk in self._chunks:
                yield chunk

    mode = {"kind": "midstream_err"}
    seen_stream_flags: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_stream_flags.append(bool(body.get("stream")))
        if not body.get("stream"):
            return httpx.Response(
                200,
                json={
                    "id": "msg_ok",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [{"type": "text", "text": "nonstream"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )
        if mode["kind"] == "midstream_err":
            chunks = [
                b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","content":[],"model":"claude-sonnet-5","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}\n\n',
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"SECRET_SSE_THINKING"}}\n\n',
                b'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}\n\n',
            ]
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream(chunks))
        if mode["kind"] == "buffered_err":
            raw = (
                b'event: message_start\ndata: {"type":"message_start","message":{"id":"m2","type":"message","role":"assistant","content":[],"model":"claude-sonnet-5","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}\n\n'
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"SECRET_SSE_THINKING"}}\n\n'
                b'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"Boom"}}\n\n'
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=raw)
        if mode["kind"] == "empty":
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream([]))
        if mode["kind"] == "partial":
            chunks = [
                b'event: message_start\ndata: {"type":"message_start","message":{"id":"m3","type":"message","role":"assistant","content":[],"model":"claude-sonnet-5","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}\n\n',
                b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"half"}}\n\n',
            ]
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream(chunks))
        raw_ok = (
            b'event: message_start\ndata: {"type":"message_start","message":{"id":"m4","type":"message","role":"assistant","content":[],"model":"claude-sonnet-5","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
            b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
            b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"streamed"}}\n\n'
            b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
            b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}\n\n'
            b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream([raw_ok]))

    real_cls = anthropic.AsyncAnthropic

    class _StreamAnthropic(real_cls):
        def __init__(self, *args, **kwargs):
            kwargs["http_client"] = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            super().__init__(*args, **kwargs)

    target_mod = ai_integration if surface == "telegram" else max_ai
    monkeypatch.setattr(target_mod.anthropic, "AsyncAnthropic", _StreamAnthropic)

    async def call_claude(max_tokens: int):
        if surface == "telegram":
            return await ai_integration._call_claude_api("sk-ant", "claude-sonnet-5", [], "", "sys", max_output_tokens=max_tokens)
        return await max_ai._call_claude("sk-ant", "claude-sonnet-5", [], "sys", None, max_output_tokens=max_tokens)

    # Exact 21333 / 21334 boundary.
    mode["kind"] = "ok"
    assert await call_claude(21333) == "nonstream"
    assert await call_claude(21334) == "streamed"
    assert seen_stream_flags == [False, True]

    # Mid-stream unread error must NOT raise httpx.ResponseNotRead and must not leak thinking_delta.
    for kind in ("midstream_err", "buffered_err"):
        mode["kind"] = kind
        with pytest.raises(Exception) as exc_info:
            await call_claude(21334)
        assert not isinstance(exc_info.value, httpx.ResponseNotRead)
        meta = error_reporting.extract_error_metadata(exc_info.value, provider="Claude")
        assert "SECRET_SSE_THINKING" not in (meta.get("provider_response_payload") or "")

    # Empty and partial SSE streams map to empty_response (NOT application_internal).
    for kind in ("empty", "partial"):
        mode["kind"] = kind
        with pytest.raises(Exception) as exc_info:
            await call_claude(21334)
        meta = error_reporting.extract_error_metadata(exc_info.value, provider="Claude")
        assert meta["error_classification"] == "empty_response"


@pytest.mark.asyncio
async def test_budget_alert_finish_reason_auto_label_and_kie_vision_redaction(parity_db, monkeypatch):
    # 1. Auto mode for optional provider returns None (not 1_000_000 / 393_216).
    assert resolve_reported_output_budget({}, PROVIDER_KIE, "grok-4-3") is None
    assert resolve_reported_output_budget({}, PROVIDER_DEEPSEEK, "deepseek-flash") is None
    assert resolve_reported_output_budget({}, PROVIDER_CLAUDE, "claude-sonnet-5") == 128000

    # 2. Primary Claude truncation forwards finish_reason="max_tokens" (not "length").
    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.provider = PROVIDER_CLAUDE
        cfg.claude_model = "claude-sonnet-5"
        await s.commit()

    claude_trunc = SimpleNamespace(
        id="msg_t",
        type="message",
        stop_reason="max_tokens",
        content=[SimpleNamespace(type="thinking", thinking="HIDDEN")],
        usage=SimpleNamespace(input_tokens=10, output_tokens=100),
    )
    tg_alert = AsyncMock(return_value=True)
    monkeypatch.setattr(ai_integration, "async_session_maker", parity_db)
    monkeypatch.setattr(ai_integration, "send_anthropic_message", AsyncMock(return_value=claude_trunc))
    monkeypatch.setattr(ai_integration, "send_output_budget_exhausted_alert", tg_alert)
    monkeypatch.setattr(ai_integration, "send_terminal_ai_failure_alert", AsyncMock(return_value=True))
    with pytest.raises(ai_integration.AIServiceError):
        await ai_integration.get_ai_response(101, "hi", "User", "unknown")
    assert tg_alert.await_args.kwargs["finish_reason"] == "max_tokens"

    max_alert = AsyncMock(return_value=True)
    monkeypatch.setattr(max_ai, "async_session_maker", parity_db)
    monkeypatch.setattr(max_ai, "send_anthropic_message", AsyncMock(return_value=claude_trunc))
    monkeypatch.setattr(max_ai, "send_output_budget_exhausted_alert", max_alert)
    monkeypatch.setattr(max_ai, "send_terminal_ai_failure_alert", AsyncMock(return_value=True))
    with pytest.raises(max_ai.AIServiceError):
        await max_ai.get_ai_response(101, "hi")
    assert max_alert.await_args.kwargs["finish_reason"] == "max_tokens"

    # 3. KIE Vision redacts reasoning_content / thought in provider_response_payload.
    secret = "SECRET_KIE_VISION_REASONING"
    kie_vis_payload = {
        "id": "kv-1",
        "model": "gemini-3-flash",
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "content": [
                    {"type": "text", "thought": True, "text": secret},
                    {"type": "text", "text": "Visible vision answer"},
                ],
                "reasoning_content": secret,
            },
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=kie_vis_payload))),
    )
    tg_cap: dict = {}
    assert await ai_integration._call_kie_vision_inference("k", "https://api.kie.ai", "gemini-3-flash", "https://img/1.png", "desc", request_capture=tg_cap) == "Visible vision answer"
    assert secret not in (tg_cap.get("provider_response_payload") or "")

    max_cap: dict = {}
    assert await max_ai._call_kie_vision_inference("k", "https://api.kie.ai", "gemini-3-flash", "https://img/1.png", "sys", "desc", request_capture=max_cap) == "Visible vision answer"
    assert secret not in (max_cap.get("provider_response_payload") or "")


@pytest.mark.asyncio
async def test_audit_export_thread_offload_bounds_and_max_hardening(parity_db, monkeypatch, tmp_path):
    # 1. Aware now_utc normalized to naive UTC; strict compact callback parsing.
    aware_plus3 = datetime(2026, 12, 16, 1, 30, tzinfo=timezone(timedelta(hours=3)))
    period_start = ai_log_period_start("today", now_utc=aware_plus3)
    assert period_start == datetime(2026, 12, 15, 21, 0) and period_start.tzinfo is None
    for bad_cb in ("ail:l:0:-1:all:aa:0", "ail:l:0:+1:all:aa:0", "ail:v:1:0:" + "9" * 60 + ":all:aa"):
        with pytest.raises(ValueError):
            parse_ai_logs_compact_callback(bad_cb)

    # 2. export_ai_logs_to_zip runs content_builder off the event loop thread.
    async with parity_db() as s:
        s.add(AILog(id=201, user_id=101, provider="Deepseek", model="deepseek-flash", raw_response="row1", created_at=datetime(2026, 12, 15, 10, 0)))
        s.add(AILog(id=202, user_id=101, provider="Deepseek", model="deepseek-flash", raw_response="row2", created_at=datetime(2026, 12, 15, 10, 1)))
        await s.commit()
    main_tid = threading.get_ident()
    builder_tids: set[int] = set()

    def tracking_content(row):
        builder_tids.add(threading.get_ident())
        return f"log {row.id}: {row.raw_response}"

    res = await export_ai_logs_to_zip(
        parity_db,
        select(AILog),
        total_count=2,
        manifest_builder=lambda r, fn: {"id": r.id, "file": fn},
        content_builder=tracking_content,
        tmp_dir=tmp_path,
    )
    assert res.zip_path is not None and res.included_count == 2
    assert main_tid not in builder_tids
    res.zip_path.unlink(missing_ok=True)

    # 3. MaxApiClient.upload_file wraps asyncio.TimeoutError as MaxApiError.
    sample = tmp_path / "t.txt"
    sample.write_bytes(b"hello")

    class _TimeoutSession:
        closed = False

        def post(self, *args, **kwargs):
            raise asyncio.TimeoutError("stalled body")

    raw_client = MaxApiClient(token="t", base_url="http://max.test")
    raw_client._session = _TimeoutSession()
    monkeypatch.setattr(raw_client, "create_upload", AsyncMock(return_value={"url": "http://u.test"}))
    with pytest.raises(MaxApiError):
        await raw_client.upload_file("file", sample)

    # 4. MAX: legacy deepseek-chat fallback reasoning saves; retired model doesn't crash; stale reasoning blocks temperature.
    h = _make_max_harness(parity_db, monkeypatch)
    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.fallback_provider = PROVIDER_DEEPSEEK
        cfg.fallback_model = "deepseek-chat"
        s.add(AIModelSettings(provider=PROVIDER_DEEPSEEK, model="deepseek-flash", channel="chat", reasoning_effort=REASONING_NONE))
        await s.commit()
    r_picker = await h.press("admin_ai_fb_reasoning")
    high_btn = next(b["payload"] for b in _buttons(r_picker) if b["text"] == "High")
    fb_after = await h.press(high_btn, r_picker)
    assert "Reasoning: <b>High</b>" in fb_after["text"]

    async with parity_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.fallback_model = "deepseek-r1-retired-unknown"
        await s.commit()
    retired_msg = await h.press("admin_ai_fb_reasoning")
    assert retired_msg is not None and "недоступ" in retired_msg["text"].lower()

    # Temperature opened when reasoning=none, then flipped to high -> save rejected.
    await h.press("admin_ai_model_temperature_Deepseek")
    async with parity_db() as s:
        row = await s.scalar(select(AIModelSettings).where(AIModelSettings.provider == PROVIDER_DEEPSEEK, AIModelSettings.channel == "chat"))
        row.reasoning_effort = REASONING_HIGH
        await s.commit()
    await h.send_text("0.7")
    assert "Reasoning" in " ".join(c["body"].get("text", "") for c in h.calls[-3:] if c["path"] == "/messages")
    assert await h.app.states.get(MAX_ID_OFFSET + 777) is None

    # 5. Concurrent checkbox toggles preserve both IDs (no RMW lost update).
    await h.press("ail:se:0:0:all:aa")
    await asyncio.gather(
        h.press("ail:t:201:0:0:all:aa"),
        h.press("ail:t:202:0:0:all:aa"),
    )
    snap = await h.app.states.get(MAX_ID_OFFSET + 777)
    assert set(snap.data.get("selected_ids") or []) == {201, 202}

    # 6. Non-admin blocked from admin_panel and admin_ai_set_kie_threshold.
    monkeypatch.setattr(max_app_module.common, "is_admin", _async_false)
    await h.app.states.set(MAX_ID_OFFSET + 6666, 6666, "admin_ai_set_kie_threshold", {})
    assert await h.press("admin_panel", user_id=6666, chat_id=6666) is None
    assert await h.app.states.get(MAX_ID_OFFSET + 6666) is None
    # Re-set state directly to test demoted admin sending text without first pressing a button.
    await h.app.states.set(MAX_ID_OFFSET + 6666, 6666, "admin_ai_set_kie_threshold", {})
    denied_kie = await h.send_text("0", user_id=6666, chat_id=6666)
    assert "Недостаточно прав" in denied_kie["text"]
    assert await h.app.states.get(MAX_ID_OFFSET + 6666) is None


@pytest.mark.asyncio
async def test_telegram_topic_auth_regression_deleted_topic_phrases_and_dateless_custom(parity_db, monkeypatch):
    import admin_content_authoring
    import automation_admin

    async with parity_db() as s:
        s.add(Topic(id=1, name="A < B & C", is_active=True, system_prompt="sys prompt"))
        s.add(AILog(id=301, user_id=101, provider="Deepseek", model="deepseek-flash", raw_response="ok", created_at=datetime(2026, 12, 15, 10, 0)))
        await s.commit()

    monkeypatch.setattr(handlers, "async_session_maker", parity_db)
    monkeypatch.setattr(admin_content_authoring, "async_session_maker", parity_db)
    session = _RecordingTgSession()
    bot = Bot("123456:TEST_BOT_TOKEN", session=session)
    storage = MemoryStorage()
    admin_content_authoring.router._parent_router = None
    handlers.router._parent_router = None
    dp = Dispatcher(storage=storage)
    dp.include_router(admin_content_authoring.router)
    dp.include_router(handlers.router)
    try:
        seq = {"u": 0}

        async def feed_cb(data: str, *, uid: int):
            seq["u"] += 1
            session.calls.clear()
            msg = TgMessage(
                message_id=30,
                date=datetime.now(timezone.utc),
                chat=Chat(id=uid, type=ChatType.PRIVATE),
                from_user=TgUser(id=999, is_bot=True, first_name="Bot"),
                text="menu",
            )
            await dp.feed_update(
                bot,
                Update(
                    update_id=seq["u"],
                    callback_query=CallbackQuery(
                        id=f"c_{seq['u']}",
                        from_user=TgUser(id=uid, is_bot=False, first_name="U"),
                        chat_instance="ci",
                        data=data,
                        message=msg,
                    ),
                ),
            )
            return list(session.calls)

        # Non-admin blocked on all 5 regressed topic routes + cancel_handler + compact model callback + adjacent routes.
        monkeypatch.setattr(handlers, "is_admin", _async_false)
        compact_cb = build_telegram_model_callback_data(PROVIDER_OPENAI, "fallback", "gpt-5.6-terra")
        for cb_data in (
            "admin_topics_page_0",
            "edit_topic_1",
            "edit_topic_name_1",
            "edit_topic_intro_1",
            "edit_topic_btn_text_1",
            "toggle_topic_activity_1",
            "delete_topic_1",
            "confirm_delete_topic_1",
            "cancel_state_admin_ai_text_fallback",
            "cancel_state_edit_topic_1",
            compact_cb,
            "admin_ai_fallback_model",
            "model_setting_max_tokens",
            "admin_ai_main_chat",
            "view_client_101",
            "admin_ai_settings",
            "admin_ai_log_file_301",
        ):
            calls = await feed_cb(cb_data, uid=4567)
            assert not any(isinstance(m, (EditMessageText, SendMessage, SendDocument)) for m, _ in calls), f"Non-admin leaked on {cb_data}"

        # Demoted admin in set_topic_name / set_topic_intro_msg / ai_logs_date_range gets state cleared.
        st = FSMContext(storage=storage, key=StorageKey(bot_id=bot.id, chat_id=4567, user_id=4567))
        for st_val in (handlers.AdminStates.set_topic_name, handlers.AdminStates.set_topic_intro_msg, handlers.AdminStates.ai_logs_date_range):
            await st.set_state(st_val)
            seq["u"] += 1
            await dp.feed_update(
                bot,
                Update(
                    update_id=seq["u"],
                    message=TgMessage(
                        message_id=seq["u"],
                        date=datetime.now(timezone.utc),
                        chat=Chat(id=4567, type=ChatType.PRIVATE),
                        from_user=TgUser(id=4567, is_bot=False, first_name="U"),
                        text="hacked",
                    ),
                ),
            )
            assert await st.get_state() is None

        async with parity_db() as s:
            assert (await s.get(Topic, 1)).name == "A < B & C"

        # Admin: dateless "custom" and bogus period do not raise ValueError.
        monkeypatch.setattr(handlers, "is_admin", _async_true)
        for cb_data in ("admin_ai_log_301_0_0_custom", "admin_ai_log_301_0_0_bogus"):
            calls = await feed_cb(cb_data, uid=777)
            assert any(isinstance(m, EditMessageText) for m, _ in calls)

        # Admin: download_topic_prompt escapes HTML in topic name.
        calls = await feed_cb("download_topic_prompt_1", uid=777)
        docs = [m for m, _ in calls if isinstance(m, SendDocument)]
        assert len(docs) == 1 and "A &lt; B &amp; C" in (docs[0].caption or "")

        # Admin: process_topic_phrases_file on deleted topic inserts 0 orphan rows.
        admin_st = FSMContext(storage=storage, key=StorageKey(bot_id=bot.id, chat_id=777, user_id=777))
        await admin_st.set_state(handlers.TopicPhrasesState.waiting_for_file)
        await admin_st.update_data(topic_id=99999)
        monkeypatch.setattr(bot, "get_file", AsyncMock(return_value=SimpleNamespace(file_path="p.txt")))
        monkeypatch.setattr(bot, "download_file", AsyncMock(return_value=io.BytesIO(b"phrase 1\nphrase 2\n")))
        session.calls.clear()
        seq["u"] += 1
        await dp.feed_update(
            bot,
            Update(
                update_id=seq["u"],
                message=TgMessage(
                    message_id=seq["u"],
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=777, type=ChatType.PRIVATE),
                    from_user=TgUser(id=777, is_bot=False, first_name="A"),
                    document=Document(file_id="f1", file_unique_id="fu1", file_name="phrases.txt"),
                ),
            ),
        )
        async with parity_db() as s:
            assert (await s.scalars(select(RandomMessage))).all() == []
        assert await admin_st.get_state() is None

        # _reset_navigation_context omits *_page when 0 and preserves when > 0.
        await admin_st.update_data(followup_return_topic_id=7)
        await automation_admin._reset_navigation_context(admin_st, "followup_return_topic_id", 7)
        assert await admin_st.get_data() == {"followup_return_topic_id": 7}
        await automation_admin._reset_navigation_context(admin_st, "followup_return_topic_id", 7, topic_page=2)
        assert await admin_st.get_data() == {"followup_return_topic_id": 7, "followup_return_topic_id_page": 2}
    finally:
        admin_content_authoring.router._parent_router = None
        handlers.router._parent_router = None
        await dp.storage.close()
        await bot.session.close()
