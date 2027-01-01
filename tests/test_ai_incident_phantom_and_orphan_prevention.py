"""End-to-end regression & architectural invariant tests preventing phantom and orphaned AI incidents.

Proves across real Telegram & MAX runtime pipelines, real Admin UI handlers, SQLite, and PostgreSQL:
1. Terminal AI errors flowing through `ai_integration` / `max_messenger_bot.ai` -> `handlers._report_ai_failure`
   -> `error_reporting.notify_admins_about_error` never create duplicate `UNKNOWN` or stage-named
   (`process_buffered_messages`, `voice_transcription_balance`, etc.) incidents.
2. Account-scoped failures (`insufficient_balance_quota`, `auth`, `permission`, `forbidden_geo`) on primary +
   fallback models sharing the exact same `(origin_instance_id, provider, credential_scope, operation)` resolve
   together when the primary model recovers, emitting a single deduplicated recovery alert per admin and zero
   subsequent 6-hour reminders, while strictly preserving isolation across operations, providers, keys, and
   model-specific errors (`invalid_model_or_resource`, `output_budget_exhausted`).
3. Non-AI external gateway errors (e.g. YooKassa HTTP 401 on `create_payment`) are never hijacked into
   `ai_provider_incidents` and are delivered directly to admins.
4. Hard domain gate refuses to persist `active` incidents for unknown providers or non-canonical operations,
   and `check_incident_repeat_reminders` self-heals any pre-existing legacy invalid active rows (`superseded` +
   outbox `cancelled`, 0 reminders sent).
5. Telegram Dispatcher and MAX `admin_ai` provider/model/fallback/capability/key/URL mutations immediately
   supersede deactivated active incidents and cancel pending reminders without false recovery alerts.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
import uuid

from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.enums import ChatType
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageText,
    SendMessage,
    TelegramMethod,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    Message,
    Update,
    User as TgUser,
)
import httpx
import openai
import pytest
import pytest_asyncio
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool, StaticPool

import ai_incident_manager
from ai_incident_manager import (
    DEFAULT_REPEAT_ALERT_SECONDS,
    check_incident_repeat_reminders,
    get_provider_account_fingerprint,
    process_ai_incident_notifications,
    reconcile_incidents_for_ai_config,
    record_ai_operation_success,
    record_ai_provider_failure,
)
import ai_integration
import database
from database import (
    AIConfig,
    AIIncidentNotificationModel,
    AIProviderIncidentModel,
    Base,
    BotGeneralConfig,
    SubscriptionConfig,
    User,
)
import error_reporting
import handlers
from max_messenger_bot import ai as max_ai
from max_messenger_bot.api import MaxApiClient
from max_messenger_bot.services import admin_ai as max_admin_ai
from max_messenger_bot.services import common as max_common
import max_messenger_bot.storage as max_storage
from provider_failures import ProviderFailure


SOMEONELIKEYOU02_INSTANCE_ID = "tg_someonelikeyouai02_bot_legacy"
SOMEONELIKEYOU02_BOT_ID = 8222691172
SOMEONELIKEYOU02_TOKEN = f"{SOMEONELIKEYOU02_BOT_ID}:AAFtest_someonelikeyou02_token"
SOMEONELIKEYOU02_ADMINS = {272982544, 806750628}

TELEGRAM_ALLOWED_TAGS = frozenset({"b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "pre", "a"})


class _HTMLTagBalanceValidator(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        assert tag in TELEGRAM_ALLOWED_TAGS, f"Unsupported Telegram HTML tag <{tag}>"
        self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.stack, f"Unexpected closing tag </{tag}>"
        opened = self.stack.pop()
        assert opened == tag, f"Mismatched HTML tag: expected </{opened}>, got </{tag}>"


def _validate_html(text_html: str) -> None:
    assert isinstance(text_html, str) and text_html.strip()
    assert len(text_html) <= 4096
    parser = _HTMLTagBalanceValidator()
    parser.feed(text_html)
    assert not parser.stack, f"Unclosed HTML tags: {parser.stack}"


class ValidatingBotSession(BaseSession):
    """Pydantic-validating aiogram session recording all outgoing Telegram API calls."""

    def __init__(self, *, bot_id: int = SOMEONELIKEYOU02_BOT_ID, username: str = "someonelikeyouai02_bot") -> None:
        super().__init__()
        self.bot_id = bot_id
        self.username = username
        self.calls: list[TelegramMethod[Any]] = []
        self.sent_messages: list[SendMessage] = []
        self._next_mid = 500

    async def close(self) -> None:
        return None

    async def make_request(self, bot: Bot, method: TelegramMethod[Any], timeout: int | None = None) -> Any:
        self.calls.append(method)
        if isinstance(method, AnswerCallbackQuery):
            return True
        if isinstance(method, DeleteMessage):
            return True
        if isinstance(method, SendMessage):
            if method.parse_mode == "HTML":
                _validate_html(method.text)
            self.sent_messages.append(method)
            self._next_mid += 1
            return Message(
                message_id=self._next_mid,
                date=datetime.now(timezone.utc),
                chat=Chat(id=int(method.chat_id), type=ChatType.PRIVATE),
                text=method.text,
                reply_markup=method.reply_markup,
                from_user=TgUser(id=self.bot_id, is_bot=True, first_name=self.username, username=self.username),
            ).as_(bot)
        if isinstance(method, EditMessageText):
            if method.parse_mode == "HTML" and method.text:
                _validate_html(method.text)
            return Message(
                message_id=int(method.message_id or 1),
                date=datetime.now(timezone.utc),
                chat=Chat(id=int(method.chat_id or 1), type=ChatType.PRIVATE),
                text=method.text or "",
                reply_markup=method.reply_markup,
            ).as_(bot)
        if method.__class__.__name__ == "GetMe":
            return TgUser(id=self.bot_id, is_bot=True, first_name=self.username, username=self.username)
        return True

    async def stream_content(self, *args: Any, **kwargs: Any):
        raise NotImplementedError


def _make_deepseek_402_error(*, for_max: bool = False) -> Exception:
    req = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    body = {"error": {"message": "Insufficient Balance"}}
    resp = httpx.Response(402, request=req, json=body)
    sdk_err = openai.APIStatusError("Error code: 402 - Insufficient Balance", response=resp, body=body)
    normalizer = max_ai._normalize_provider_exception if for_max else ai_integration._normalize_provider_exception
    err = normalizer(
        sdk_err,
        provider="Deepseek",
        operation="chat",
        prefix="Ошибка при обращении к Deepseek API",
    )
    err.__cause__ = sdk_err
    return err


def _make_http_status_error(status_code: int, url: str, payload: dict[str, Any]) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", url)
    resp = httpx.Response(status_code, request=req, json=payload)
    return httpx.HTTPStatusError(f"HTTP {status_code}", request=req, response=resp)


@pytest_asyncio.fixture
async def incident_db(monkeypatch):
    handlers.single_flight.clear()
    handlers.reset_telegram_ai_runtime_shutdown()
    max_common.reopen_message_cleanups()
    error_reporting._terminal_failure_cooldown.reset_all()
    error_reporting._output_budget_cooldown.reset_all()
    error_reporting._insufficient_balance_cooldown.reset_all()

    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(max_storage.StorageBase.metadata.create_all)

    sf = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    import max_messenger_bot.app as max_app_mod
    import max_messenger_bot.legacy as max_legacy_mod

    for mod in (
        database,
        handlers,
        ai_integration,
        error_reporting,
        ai_incident_manager,
        max_ai,
        max_common,
        max_admin_ai,
        max_storage,
        max_app_mod,
        max_legacy_mod,
    ):
        if hasattr(mod, "async_session_maker"):
            monkeypatch.setattr(mod, "async_session_maker", sf)

    monkeypatch.setenv("BOT_INSTANCE_ID", SOMEONELIKEYOU02_INSTANCE_ID)
    monkeypatch.setenv("BOT_TOKEN", SOMEONELIKEYOU02_TOKEN)

    async with sf() as session:
        session.add(
            AIConfig(
                id=1,
                provider="Deepseek",
                deepseek_model="deepseek-v4-flash",
                deepseek_api_key="sk-ds-prod-like-secret-01",
                allow_fallback=True,
                fallback_provider="Deepseek",
                fallback_model="deepseek-flash",
                system_prompt="Ты внимательный психолог.",
            )
        )
        session.add(BotGeneralConfig(id=1))
        session.add(SubscriptionConfig(id=1, subscriptions_enabled=False))
        session.add(
            User(
                id=700001,
                username="client_user",
                first_name="Client",
                name="Client User",
                current_dialogue_id=1,
            )
        )
        await session.commit()

    yield sf, engine
    await engine.dispose()
    handlers.single_flight.clear()


@pytest.mark.asyncio
async def test_reproduction_someonelikeyouai02_buffered_402_no_phantom_and_shared_key_recovery(
    incident_db,
    monkeypatch,
):
    """Exact E2E reproduction of @someonelikeyouai02_bot (test02_db) incident id=2, id=3, id=4:
    - Primary `deepseek-v4-flash` and fallback `deepseek-flash` share the same DeepSeek API key and both return HTTP 402.
    - `ai_integration.generate_response` raises terminal `AIServiceError` into `handlers._report_ai_failure`
      (`stage='process_buffered_messages'`), which calls `error_reporting.notify_admins_about_error`.
    - Asserts ZERO `UNKNOWN` and ZERO `process_buffered_messages` incidents are created — strictly the 2 canonical
      `DEEPSEEK` `chat` incidents (`deepseek-v4-flash` and `deepseek-flash`).
    - When balance is topped up and primary `deepseek-v4-flash` succeeds with HTTP 200 (fallback does not run),
      BOTH active `insufficient_balance_quota` incidents on that shared key & operation are resolved immediately,
      pending alerts are cancelled, only 1 deduplicated recovery notice per admin is sent, and 0 reminders fire after 8h.
    """
    sf, _ = incident_db
    tg_session = ValidatingBotSession()
    bot = Bot(SOMEONELIKEYOU02_TOKEN, session=tg_session)
    ds_secret = "sk-ds-prod-like-secret-01"
    expected_fp = get_provider_account_fingerprint(ds_secret)

    # Step 1: Both primary (deepseek-v4-flash) and fallback (deepseek-flash) fail with HTTP 402
    monkeypatch.setattr(ai_integration, "_call_deepseek_api", AsyncMock(side_effect=lambda *a, **kw: (_ for _ in ()).throw(_make_deepseek_402_error())))

    with pytest.raises(ai_integration.AIServiceError) as exc_info:
        await ai_integration.generate_response(700001, "Мне тревожно", bot=bot)

    # Feed through real handlers._report_ai_failure(stage="process_buffered_messages") -> notify_admins_about_error
    await handlers._report_ai_failure(
        bot,
        title="Сбой AI-ответа на буферизованные сообщения",
        user=SimpleNamespace(id=700001, username="client_user", full_name="Client User"),
        provider="Deepseek",
        model="deepseek-v4-flash",
        stage="process_buffered_messages",
        exception=exc_info.value,
        extra={"buffered_messages": 1},
    )
    await process_ai_incident_notifications(bot, session_maker=sf)

    async with sf() as session:
        incidents = (
            await session.execute(select(AIProviderIncidentModel).order_by(AIProviderIncidentModel.id))
        ).scalars().all()

    assert all(inc.provider != "UNKNOWN" for inc in incidents), [
        (inc.provider, inc.operation, inc.model_scope, inc.status) for inc in incidents
    ]
    assert all(inc.operation == "chat" for inc in incidents)
    assert all(inc.credential_scope == expected_fp for inc in incidents)
    active_models = {inc.model_scope for inc in incidents if inc.status == "active"}
    assert active_models == {"deepseek-v4-flash", "deepseek-flash"}
    assert len(incidents) == 2

    for sent in tg_session.sent_messages:
        assert ds_secret not in sent.text
        assert "UNKNOWN" not in sent.text
        assert "process_buffered_messages" not in sent.text

    # Step 2: Balance topped up — primary deepseek-v4-flash succeeds on next user message; fallback never runs
    tg_session.sent_messages.clear()

    async def _healthy_deepseek(api_key, model, *args, **kwargs):
        assert model == "deepseek-v4-flash", "Fallback must not run when primary succeeds"
        req_cap = kwargs.get("request_capture")
        if isinstance(req_cap, dict):
            req_cap["http_status"] = 200
            req_cap["finish_reason"] = "stop"
        return "Здравствуйте! Я рядом, давайте спокойно разберёмся."

    monkeypatch.setattr(ai_integration, "_call_deepseek_api", AsyncMock(side_effect=_healthy_deepseek))
    reply = await ai_integration.generate_response(700001, "Я пополнил баланс, продолжаем", bot=bot)
    assert "Здравствуйте!" in reply

    await process_ai_incident_notifications(bot, session_maker=sf)

    async with sf() as session:
        incidents_after = (
            await session.execute(select(AIProviderIncidentModel).order_by(AIProviderIncidentModel.id))
        ).scalars().all()
        assert len(incidents_after) == 2
        for inc in incidents_after:
            assert inc.status == "resolved", f"Incident {inc.model_scope} remained {inc.status}"
            assert inc.resolved_at is not None

        resolved_notifs = (
            await session.execute(
                select(AIIncidentNotificationModel).where(AIIncidentNotificationModel.event_type == "resolved")
            )
        ).scalars().all()
        # Deduplicated: 1 recovery notice per admin (2 admins for someonelikeyouai02_bot), not 2x2=4!
        assert len(resolved_notifs) == len(SOMEONELIKEYOU02_ADMINS)
        assert {n.recipient_id for n in resolved_notifs} == SOMEONELIKEYOU02_ADMINS
        for n in resolved_notifs:
            assert "AI-провайдер восстановил работу" in n.message_text
            assert ds_secret not in n.message_text

        # Step 3: Even 8 hours later, repeat reminder sweep emits ZERO reminders
        for inc in incidents_after:
            inc.last_alerted_at = datetime.utcnow() - timedelta(hours=8)
        await session.commit()

    tg_session.sent_messages.clear()
    reminders = await check_incident_repeat_reminders(
        bot=bot,
        repeat_seconds=DEFAULT_REPEAT_ALERT_SECONDS,
        session_maker=sf,
    )
    assert reminders == 0
    delivered_after = await process_ai_incident_notifications(bot, session_maker=sf)
    assert delivered_after == 0
    assert tg_session.sent_messages == []


@pytest.mark.asyncio
async def test_max_runtime_shared_key_402_recovery_and_no_phantom_incidents(incident_db, monkeypatch):
    """MAX `max_messenger_bot.ai.get_ai_response` parity: dual 402 on shared DeepSeek key -> primary 200 resolves both."""
    sf, _ = incident_db
    monkeypatch.setattr(
        max_ai,
        "_call_deepseek",
        AsyncMock(side_effect=lambda *a, **kw: (_ for _ in ()).throw(_make_deepseek_402_error(for_max=True))),
    )

    with pytest.raises(max_ai.AIServiceError) as exc_info:
        await max_ai.get_ai_response(700001, "Привет из MAX")
    assert getattr(exc_info.value, "ai_incident_recorded", False) is True

    async with sf() as session:
        incidents = (await session.execute(select(AIProviderIncidentModel))).scalars().all()
        assert len(incidents) == 2
        assert {inc.model_scope for inc in incidents if inc.status == "active"} == {
            "deepseek-v4-flash",
            "deepseek-flash",
        }

    async def _max_healthy_deepseek(*args, **kwargs):
        cap = kwargs.get("request_capture")
        if isinstance(cap, dict):
            cap["http_status"] = 200
            cap["finish_reason"] = "stop"
        return "Ответ MAX после пополнения баланса"

    monkeypatch.setattr(max_ai, "_call_deepseek", AsyncMock(side_effect=_max_healthy_deepseek))
    text_out = await max_ai.get_ai_response(700001, "Проверка восстановления MAX")
    assert "Ответ MAX" in text_out

    async with sf() as session:
        incidents_after = (await session.execute(select(AIProviderIncidentModel))).scalars().all()
        assert len(incidents_after) == 2
        assert all(inc.status == "resolved" for inc in incidents_after)


@pytest.mark.asyncio
async def test_handler_stages_and_non_ai_payment_gateway_isolation(incident_db, monkeypatch):
    """Verifies:
    1. Wrapped AI errors with `ai_incident_recorded=True` or `provider_attempts` passed to `_report_ai_failure` /
       `notify_admins_about_error` across `voice_transcription`, `photo_handler`, `generate_image`, `edit_image`
       never open duplicate or stage-named incidents.
    2. Direct AI handler operator errors with valid provider + stage (`voice_transcription_balance`) normalize
       to canonical `operation='transcription'` (never `operation='voice_transcription_balance'`).
    3. Non-AI external payment gateway HTTP 401 (`provider='YooKassa'`, `stage='create_payment'`) is NOT hijacked
       into `ai_provider_incidents` (0 rows) and IS delivered directly to admins via `bot.send_message`.
    """
    sf, _ = incident_db
    tg_session = ValidatingBotSession()
    bot = Bot(SOMEONELIKEYOU02_TOKEN, session=tg_session)
    monkeypatch.setattr(error_reporting, "get_all_admin_ids", AsyncMock(return_value=[272982544]))

    # 1. Pre-recorded AI wrapper exceptions across handler stages create 0 new incident rows
    for stage_name in ("voice_transcription", "photo_handler", "generate_image", "edit_image"):
        wrapped = ai_integration.AIServiceError(f"Terminal failure in {stage_name}")
        wrapped.ai_incident_recorded = True
        wrapped.__cause__ = _make_deepseek_402_error()
        await handlers._report_ai_failure(
            bot,
            title=f"Ошибка этапа {stage_name}",
            user=SimpleNamespace(id=700001, username="client_user", full_name="Client User"),
            provider=None,
            model=None,
            stage=stage_name,
            exception=wrapped,
        )

    async with sf() as session:
        rows = (await session.execute(select(AIProviderIncidentModel))).scalars().all()
        assert rows == []

    # 2. Direct AI handler error with handler stage name normalizes to canonical operation="transcription"
    direct_stt_402 = _make_http_status_error(
        402,
        "https://api.deepgram.com/v1/listen",
        {"err_code": "INSUFFICIENT_CREDITS", "err_msg": "Out of credits"},
    )
    await error_reporting.notify_admins_about_error(
        bot,
        title="Недостаточно средств Deepgram",
        provider="Deepgram",
        model="nova-3",
        stage="voice_transcription_balance",
        exception=direct_stt_402,
        include_traceback=False,
    )
    async with sf() as session:
        rows = (await session.execute(select(AIProviderIncidentModel))).scalars().all()
        assert len(rows) == 1
        assert rows[0].provider == "DEEPGRAM"
        assert rows[0].operation == "transcription"
        assert rows[0].model_scope == "nova-3"
        assert rows[0].status == "active"

    # 3. Non-AI YooKassa HTTP 401 on stage="create_payment" -> 0 new AI incidents, direct admin alert sent!
    tg_session.sent_messages.clear()
    yookassa_401 = _make_http_status_error(
        401,
        "https://api.yookassa.ru/v3/payments",
        {"type": "error", "code": "invalid_credentials", "description": "Invalid shopId or secret key"},
    )
    await error_reporting.notify_admins_about_error(
        bot,
        title="Сбой создания платежа YooKassa",
        provider="YooKassa",
        stage="create_payment",
        exception=yookassa_401,
        include_traceback=False,
    )
    async with sf() as session:
        rows_after_payment = (await session.execute(select(AIProviderIncidentModel))).scalars().all()
        assert len(rows_after_payment) == 1  # Still only the 1 Deepgram row!
    assert len(tg_session.sent_messages) == 1
    assert "Сбой создания платежа YooKassa" in tg_session.sent_messages[0].text
    assert "create_payment" in tg_session.sent_messages[0].text


@pytest.mark.asyncio
async def test_account_scoped_recovery_preserves_strict_model_operation_provider_and_key_isolation(incident_db):
    """Account-scoped recovery resolves sibling models ONLY for account-wide failures on the exact same
    (origin_instance_id, provider, credential_scope != 'unconfigured', operation).
    Model-specific failures, other operations, other providers, other keys, and 'unconfigured' stay isolated.
    """
    sf, _ = incident_db
    fp_key1 = get_provider_account_fingerprint("sk-ds-key-1")
    fp_key2 = get_provider_account_fingerprint("sk-ds-key-2")
    fp_or = get_provider_account_fingerprint("sk-or-key-1")

    def _err(prov: str, op: str, cls: str, http_code: int) -> Exception:
        e = RuntimeError(f"{prov} {op} {cls}")
        e.failure = ProviderFailure(
            provider=prov,
            operation=op,
            classification=cls,
            detail_code=cls,
            http_status=http_code,
            operator_action_required=True,
            classification_source="provider_structured",
        )
        return e

    # Same key1 + Deepseek + chat:
    inc_chat_prim_402 = await record_ai_provider_failure(
        None, "Deepseek", _err("Deepseek", "chat", "insufficient_balance_quota", 402),
        "chat", model="deepseek-v4-flash", credential_scope=fp_key1, session_maker=sf,
    )
    inc_chat_fb_402 = await record_ai_provider_failure(
        None, "Deepseek", _err("Deepseek", "chat", "insufficient_balance_quota", 402),
        "chat", model="deepseek-flash", credential_scope=fp_key1, session_maker=sf,
    )
    # Model-specific 404 on same key1 + Deepseek + chat -> MUST NOT be resolved by deepseek-v4-flash succeeding!
    inc_chat_404 = await record_ai_provider_failure(
        None, "Deepseek", _err("Deepseek", "chat", "invalid_model_or_resource", 404),
        "chat", model="deepseek-removed-model", credential_scope=fp_key1, session_maker=sf,
    )
    # Different operation (`vision`) on same key1 + Deepseek -> MUST NOT be resolved by `chat` succeeding!
    inc_vision_402 = await record_ai_provider_failure(
        None, "Deepseek", _err("Deepseek", "vision", "insufficient_balance_quota", 402),
        "vision", model="deepseek-v4-flash", credential_scope=fp_key1, session_maker=sf,
    )
    # Different key (`fp_key2`) on Deepseek + chat -> MUST NOT be resolved by `fp_key1` succeeding!
    inc_other_key_402 = await record_ai_provider_failure(
        None, "Deepseek", _err("Deepseek", "chat", "insufficient_balance_quota", 402),
        "chat", model="deepseek-flash", credential_scope=fp_key2, session_maker=sf,
    )
    # Unconfigured credential_scope on Deepseek + chat -> MUST NOT cross-resolve across different models!
    inc_unconf_401 = await record_ai_provider_failure(
        None, "Deepseek", _err("Deepseek", "chat", "auth", 401),
        "chat", model="deepseek-flash", credential_scope="unconfigured", session_maker=sf,
    )
    # Different provider (`OpenRouter`) on chat -> MUST NOT be resolved!
    inc_or_402 = await record_ai_provider_failure(
        None, "OpenRouter", _err("OpenRouter", "chat", "insufficient_balance_quota", 402),
        "chat", model="google/gemini-2.5-flash", credential_scope=fp_or, session_maker=sf,
    )

    resolved = await record_ai_operation_success(
        None,
        "Deepseek",
        fp_key1,
        "chat",
        model="deepseek-v4-flash",
        session_maker=sf,
    )
    assert resolved is True

    async with sf() as session:
        by_id = {
            row.id: row
            for row in (await session.execute(select(AIProviderIncidentModel))).scalars().all()
        }

    assert by_id[inc_chat_prim_402.id].status == "resolved"
    assert by_id[inc_chat_fb_402.id].status == "resolved"
    assert by_id[inc_chat_404.id].status == "active"
    assert by_id[inc_vision_402.id].status == "active"
    assert by_id[inc_other_key_402.id].status == "active"
    assert by_id[inc_unconf_401.id].status == "active"
    assert by_id[inc_or_402.id].status == "active"


@pytest.mark.asyncio
async def test_hard_domain_gate_and_legacy_zombie_self_healing_in_repeat_reminders(incident_db):
    """Proves:
    1. Direct calls to `record_ai_provider_failure` with unknown/non-AI provider or non-canonical operation
       fail closed (`return None`, 0 DB rows).
    2. `send_terminal_ai_failure_alert` without provider creates strictly `status='transient'` (even for 402),
       never `status='active'`, so it never enters the repeat-reminder loop.
    3. Legacy `status='active'` rows with `provider='UNKNOWN'` or `operation='process_buffered_messages'`
       already present in DB are automatically superseded and their pending outbox rows cancelled on the first
       `check_incident_repeat_reminders` sweep (0 zombie reminders sent), while valid active incidents still fire.
    """
    sf, _ = incident_db
    tg_session = ValidatingBotSession()
    bot = Bot(SOMEONELIKEYOU02_TOKEN, session=tg_session)
    err_402 = _make_deepseek_402_error()
    unattributed_402 = _make_http_status_error(
        402,
        "https://unknown-gateway.example/v1/call",
        {"error": {"message": "Payment required"}},
    )

    # 1. Hard domain gate rejects unattributed/unknown providers, payment gateways, and non-AI operations
    for bad_prov, bad_op, sample_err in (
        ("UNKNOWN", "chat", unattributed_402),
        ("unknown", "process_buffered_messages", unattributed_402),
        ("", "chat", unattributed_402),
        ("None", "chat", unattributed_402),
        ("YooKassa", "chat", err_402),
        ("Robokassa", "chat", unattributed_402),
        ("Deepseek", "create_payment", err_402),
        ("Deepseek", "webhook_signature", err_402),
    ):
        res = await record_ai_provider_failure(
            None,
            bad_prov,
            sample_err,
            bad_op,
            session_maker=sf,
        )
        assert res is None, f"Expected None for ({bad_prov!r}, {bad_op!r})"

    async with sf() as session:
        assert (await session.execute(select(AIProviderIncidentModel))).scalars().all() == []

    # 2. One-off terminal alert without provider uses transient carrier only (never status='active')
    sent_term = await error_reporting.send_terminal_ai_failure_alert(
        bot=bot,
        exception=unattributed_402,
        title="Терминальный сбой без провайдера",
        session_maker=sf,
    )
    assert sent_term is True
    async with sf() as session:
        carrier_rows = (await session.execute(select(AIProviderIncidentModel))).scalars().all()
        assert len(carrier_rows) == 1
        assert carrier_rows[0].status == "transient"

    # 3. Seed 2 legacy active zombie rows + pending outbox notifications, plus 1 valid active DeepSeek incident
    eight_hours_ago = datetime.utcnow() - timedelta(hours=8)
    valid_inc = await record_ai_provider_failure(
        None,
        "Deepseek",
        err_402,
        "chat",
        model="deepseek-v4-flash",
        credential_scope=get_provider_account_fingerprint("sk-ds-prod-like-secret-01"),
        enqueue_notification=False,
        session_maker=sf,
    )
    assert valid_inc is not None and valid_inc.status == "active"

    async with sf() as session:
        valid_db = await session.get(AIProviderIncidentModel, valid_inc.id)
        valid_db.last_alerted_at = eight_hours_ago

        zombie_unknown = AIProviderIncidentModel(
            origin_instance_id=SOMEONELIKEYOU02_INSTANCE_ID,
            companion_instance_id=SOMEONELIKEYOU02_INSTANCE_ID,
            provider="UNKNOWN",
            credential_scope="unconfigured",
            operation="process_buffered_messages",
            model_scope="*",
            incident_type="insufficient_balance_quota",
            detail_code="insufficient_balance_quota",
            evidence_tier="CONFIRMED_STRUCTURED",
            http_status=402,
            classification_source="http_status_fallback",
            status="active",
            occurrence_count=6,
            reminder_cycle=28,
            first_seen_at=eight_hours_ago,
            last_seen_at=eight_hours_ago,
            last_alerted_at=eight_hours_ago,
        )
        zombie_bad_op = AIProviderIncidentModel(
            origin_instance_id=SOMEONELIKEYOU02_INSTANCE_ID,
            companion_instance_id=SOMEONELIKEYOU02_INSTANCE_ID,
            provider="DEEPSEEK",
            credential_scope="unconfigured",
            operation="legacy_custom_stage",
            model_scope="*",
            incident_type="auth",
            detail_code="auth",
            evidence_tier="CONFIRMED_STRUCTURED",
            http_status=401,
            classification_source="http_status_fallback",
            status="active",
            occurrence_count=2,
            reminder_cycle=4,
            first_seen_at=eight_hours_ago,
            last_seen_at=eight_hours_ago,
            last_alerted_at=eight_hours_ago,
        )
        session.add_all([zombie_unknown, zombie_bad_op])
        await session.flush()
        zombie_unknown_id = zombie_unknown.id
        zombie_bad_op_id = zombie_bad_op.id

        session.add(
            AIIncidentNotificationModel(
                incident_id=zombie_unknown_id,
                event_type="repeat_reminder",
                cycle_index=28,
                recipient_id=272982544,
                authorized_instance_id=SOMEONELIKEYOU02_INSTANCE_ID,
                message_text="Stuck UNKNOWN reminder",
                status="pending",
                attempts=0,
                max_attempts=6,
                next_retry_at=eight_hours_ago,
            )
        )
        await session.commit()

    tg_session.sent_messages.clear()
    reminders_created = await check_incident_repeat_reminders(
        bot=bot,
        repeat_seconds=DEFAULT_REPEAT_ALERT_SECONDS,
        session_maker=sf,
    )
    # Only the 1 valid DeepSeek incident creates reminders (1 per admin = 2); both zombies create 0!
    assert reminders_created == len(SOMEONELIKEYOU02_ADMINS)
    await process_ai_incident_notifications(bot, session_maker=sf)

    async with sf() as session:
        z1 = await session.get(AIProviderIncidentModel, zombie_unknown_id)
        z2 = await session.get(AIProviderIncidentModel, zombie_bad_op_id)
        v1 = await session.get(AIProviderIncidentModel, valid_inc.id)
        assert z1.status == "superseded"
        assert z1.detail_code == "superseded_invalid_scope"
        assert z1.resolved_at is not None
        assert z1.reminder_cycle == 28  # Did NOT advance!

        assert z2.status == "superseded"
        assert z2.detail_code == "superseded_invalid_scope"
        assert z2.resolved_at is not None
        assert z2.reminder_cycle == 4

        assert v1.status == "active"
        assert v1.reminder_cycle == 1

        z_notifs = (
            await session.execute(
                select(AIIncidentNotificationModel).where(
                    AIIncidentNotificationModel.incident_id.in_([zombie_unknown_id, zombie_bad_op_id])
                )
            )
        ).scalars().all()
        assert len(z_notifs) == 1
        assert z_notifs[0].status == "cancelled"
        assert z_notifs[0].last_error == "superseded_invalid_scope"

    assert len(tg_session.sent_messages) == len(SOMEONELIKEYOU02_ADMINS)
    for sent in tg_session.sent_messages:
        assert "DEEPSEEK" in sent.text and "deepseek-v4-flash" in sent.text
        assert "UNKNOWN" not in sent.text


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_telegram_and_max_admin_ui_reconfiguration_and_key_clear_supersede_orphaned_incidents(
    incident_db,
    monkeypatch,
):
    """Full Admin UI journey across real Telegram Dispatcher & real MAX `admin_ai` handlers:
    Switching primary chat provider, changing away from a broken model, disabling fallback, disabling
    image generation, turning off transcription, or rotating API key / `kie_base_url` immediately supersedes
    ONLY the deactivated scope's active incidents and cancels pending notifications without false recovery alerts.
    """
    sf, _ = incident_db
    tg_session = ValidatingBotSession()
    bot = Bot(SOMEONELIKEYOU02_TOKEN, session=tg_session)
    storage = MemoryStorage()
    handlers.router._parent_router = None
    dp = Dispatcher(storage=storage)
    dp.include_router(handlers.router)
    monkeypatch.setattr(handlers, "send_temp_notification", AsyncMock())
    monkeypatch.setattr(handlers, "delete_message_after_delay", AsyncMock())
    admin_uid = 272982544
    monkeypatch.setattr(handlers, "is_admin", AsyncMock(side_effect=lambda uid: uid == admin_uid))

    def _op_err(prov: str, op: str, cls: str = "insufficient_balance_quota", code: int = 402) -> Exception:
        e = RuntimeError(f"{prov} {op} {cls}")
        e.failure = ProviderFailure(
            provider=prov,
            operation=op,
            classification=cls,
            detail_code=cls,
            http_status=code,
            operator_action_required=True,
            classification_source="provider_structured",
        )
        return e

    try:
        # Configure initial multi-channel state for Telegram Admin UI journey
        async with sf() as session:
            cfg = await session.get(AIConfig, 1)
            cfg.provider = "OpenRouter"
            cfg.openrouter_model = "google/gemini-2.5-flash"
            cfg.openrouter_api_key = "sk-or-initial-key"
            cfg.deepseek_model = "deepseek-v4-pro"
            cfg.deepseek_api_key = "sk-ds-initial-key"
            cfg.allow_fallback = True
            cfg.fallback_provider = "OpenAI"
            cfg.fallback_model = "gpt-5.6-luna"
            cfg.openai_api_key = "sk-oai-initial-key"
            cfg.allow_image_generation = True
            cfg.image_generation_provider = "KIE"
            cfg.image_generation_model = "seedream/4.5-text-to-image"
            cfg.kie_api_key = "kie-initial-key"
            cfg.kie_base_url = "https://api.kie.ai"
            cfg.transcription_provider = "Deepgram"
            cfg.deepgram_model = "nova-3"
            cfg.deepgram_api_key = "dg-initial-key"
            cfg.vision_provider = "Gemini"
            cfg.vision_model = "gemini-3.7-flash"
            cfg.gemini_api_key = "gem-initial-key"
            await session.commit()

        inc_or_chat = await record_ai_provider_failure(
            None, "OpenRouter", _op_err("OpenRouter", "chat"), "chat",
            model="google/gemini-2.5-flash",
            credential_scope=get_provider_account_fingerprint("sk-or-initial-key"),
            session_maker=sf,
        )
        inc_ds_broken_model = await record_ai_provider_failure(
            None, "Deepseek", _op_err("Deepseek", "chat", "invalid_model_or_resource", 404), "chat",
            model="deepseek-v4-pro",
            credential_scope=get_provider_account_fingerprint("sk-ds-initial-key"),
            session_maker=sf,
        )
        inc_fb_oai = await record_ai_provider_failure(
            None, "OpenAI", _op_err("OpenAI", "chat"), "chat",
            model="gpt-5.6-luna",
            credential_scope=get_provider_account_fingerprint("sk-oai-initial-key"),
            session_maker=sf,
        )
        inc_img_kie = await record_ai_provider_failure(
            None, "KIE", _op_err("KIE", "image_generation"), "image_generation",
            model="seedream/4.5-text-to-image",
            credential_scope=get_provider_account_fingerprint("kie-initial-key", "https://api.kie.ai"),
            session_maker=sf,
        )
        inc_stt_dg = await record_ai_provider_failure(
            None, "Deepgram", _op_err("Deepgram", "transcription"), "transcription",
            model="nova-3",
            credential_scope=get_provider_account_fingerprint("dg-initial-key"),
            session_maker=sf,
        )
        # Vision Gemini remains configured & untouched throughout Telegram Admin UI mutations
        inc_vis_gem = await record_ai_provider_failure(
            None, "Gemini", _op_err("Gemini", "vision"), "vision",
            model="gemini-3.7-flash",
            credential_scope=get_provider_account_fingerprint("gem-initial-key"),
            session_maker=sf,
        )

        upd_seq = 0

        async def _tg_press(data: str, mid: int = 42) -> None:
            nonlocal upd_seq
            upd_seq += 1
            await dp.feed_update(
                bot,
                Update(
                    update_id=upd_seq,
                    callback_query=CallbackQuery(
                        id=f"cb_inc_{upd_seq}",
                        from_user=TgUser(id=admin_uid, is_bot=False, first_name="Admin"),
                        chat_instance="ci_inc",
                        message=Message(
                            message_id=mid,
                            date=datetime.now(timezone.utc),
                            chat=Chat(id=admin_uid, type=ChatType.PRIVATE),
                            text="Настройки ИИ",
                        ),
                        data=data,
                    ),
                ),
            )

        async def _tg_send_text(text_val: str) -> None:
            nonlocal upd_seq
            upd_seq += 1
            await dp.feed_update(
                bot,
                Update(
                    update_id=upd_seq,
                    message=Message(
                        message_id=1000 + upd_seq,
                        date=datetime.now(timezone.utc),
                        chat=Chat(id=admin_uid, type=ChatType.PRIVATE),
                        from_user=TgUser(id=admin_uid, is_bot=False, first_name="Admin"),
                        text=text_val,
                    ),
                ),
            )

        # 1) Switch primary chat provider OpenRouter -> Deepseek via real Telegram callback
        await _tg_press("admin_ai_main_chat_set_provider_Deepseek")
        async with sf() as s:
            assert (await s.get(AIProviderIncidentModel, inc_or_chat.id)).status == "superseded"
            assert (await s.get(AIProviderIncidentModel, inc_ds_broken_model.id)).status == "active"
            assert (await s.get(AIProviderIncidentModel, inc_vis_gem.id)).status == "active"

        # 2) Switch Deepseek model away from broken `deepseek-v4-pro` -> `deepseek-v4-flash`
        await _tg_press("set_model_Deepseek_deepseek-v4-flash")
        async with sf() as s:
            ds_inc = await s.get(AIProviderIncidentModel, inc_ds_broken_model.id)
            assert ds_inc.status == "superseded"
            assert ds_inc.detail_code == "superseded_by_config_change"

        # 3) Toggle text fallback OFF -> OpenAI fallback incident superseded
        await _tg_press("admin_ai_fallback_toggle")
        async with sf() as s:
            assert (await s.get(AIProviderIncidentModel, inc_fb_oai.id)).status == "superseded"

        # 4) Toggle image generation OFF -> KIE image_generation incident superseded
        await _tg_press("admin_ai_image_generation_toggle")
        async with sf() as s:
            assert (await s.get(AIProviderIncidentModel, inc_img_kie.id)).status == "superseded"

        # 5) Disable audio transcription -> Deepgram transcription incident superseded
        await _tg_press("admin_choose_capability_transcription_None")
        async with sf() as s:
            assert (await s.get(AIProviderIncidentModel, inc_stt_dg.id)).status == "superseded"
            # Still-configured Gemini vision incident MUST remain active!
            assert (await s.get(AIProviderIncidentModel, inc_vis_gem.id)).status == "active"

        # 6) Rotate Gemini API key via real Telegram FSM `set_key_Gemini` + text input -> Gemini incident superseded
        await _tg_press("set_key_Gemini")
        key_state = await storage.get_state(StorageKey(bot_id=bot.id, chat_id=admin_uid, user_id=admin_uid))
        assert key_state == handlers.AdminStates.set_api_key.state
        await _tg_send_text("gem-rotated-fresh-key")
        async with sf() as s:
            gem_inc = await s.get(AIProviderIncidentModel, inc_vis_gem.id)
            assert gem_inc.status == "superseded"
            assert gem_inc.resolved_at is not None
            gem_notifs = (
                await s.execute(
                    select(AIIncidentNotificationModel).where(
                        AIIncidentNotificationModel.incident_id == inc_vis_gem.id
                    )
                )
            ).scalars().all()
            assert gem_notifs and all(
                n.status == "cancelled" and n.last_error == "superseded_by_key_rotation" for n in gem_notifs
            )
            # Zero false 'resolved' notifications anywhere!
            resolved_rows = (
                await s.execute(
                    select(AIIncidentNotificationModel).where(AIIncidentNotificationModel.event_type == "resolved")
                )
            ).scalars().all()
            assert resolved_rows == []
            pending_rows = (
                await s.execute(
                    select(AIIncidentNotificationModel).where(
                        AIIncidentNotificationModel.status.in_(["pending", "processing"])
                    )
                )
            ).scalars().all()
            assert pending_rows == []

        # ------------------------------------------------------------------
        # Part B: MAX `admin_ai` parity (provider switch, fallback toggle, kie_base_url rotation)
        # ------------------------------------------------------------------
        max_client = AsyncMock(spec=MaxApiClient)
        max_states = max_storage.StateStore()

        async with sf() as s:
            cfg = await s.get(AIConfig, 1)
            cfg.provider = "OpenRouter"
            cfg.openrouter_model = "google/gemini-2.5-flash"
            cfg.allow_fallback = True
            cfg.fallback_provider = "Deepseek"
            cfg.fallback_model = "deepseek-flash"
            cfg.allow_image_edit = True
            cfg.image_edit_provider = "KIE"
            cfg.image_edit_model = "seedream/4.5-edit"
            cfg.kie_api_key = "kie-max-key"
            cfg.kie_base_url = "https://api.kie.ai"
            await s.commit()

        max_inc_or = await record_ai_provider_failure(
            None, "OpenRouter", _op_err("OpenRouter", "chat"), "chat",
            model="google/gemini-2.5-flash",
            credential_scope=get_provider_account_fingerprint("sk-or-initial-key"),
            session_maker=sf,
        )
        max_inc_fb = await record_ai_provider_failure(
            None, "Deepseek", _op_err("Deepseek", "chat"), "chat",
            model="deepseek-flash",
            credential_scope=get_provider_account_fingerprint("sk-ds-initial-key"),
            session_maker=sf,
        )
        max_inc_kie_url = await record_ai_provider_failure(
            None, "KIE", _op_err("KIE", "image_edit"), "image_edit",
            model="seedream/4.5-edit",
            credential_scope=get_provider_account_fingerprint("kie-max-key", "https://api.kie.ai"),
            session_maker=sf,
        )

        # MAX switch primary chat provider OpenRouter -> Deepseek (note: Deepseek fallback model is deepseek-flash,
        # main chat model is deepseek-v4-flash -> OpenRouter incident is immediately superseded!)
        await max_admin_ai.set_main_chat_provider(max_client, chat_id=10, provider="Deepseek")
        async with sf() as s:
            assert (await s.get(AIProviderIncidentModel, max_inc_or.id)).status == "superseded"
            assert (await s.get(AIProviderIncidentModel, max_inc_fb.id)).status == "active"

        # MAX toggle text fallback OFF -> Deepseek `deepseek-flash` fallback incident superseded!
        await max_admin_ai.toggle_fallback(max_client, chat_id=10)
        async with sf() as s:
            assert (await s.get(AIProviderIncidentModel, max_inc_fb.id)).status == "superseded"
            assert (await s.get(AIProviderIncidentModel, max_inc_kie_url.id)).status == "active"

        # MAX rotate `kie_base_url` -> KIE incident scoped to old base URL superseded!
        await max_admin_ai.start_set_kie_field(max_client, max_states, chat_id=10, user_id=admin_uid, field="kie_base_url")
        await max_admin_ai.save_key(max_client, max_states, chat_id=10, user_id=admin_uid, text="https://alt.kie.ai")
        async with sf() as s:
            kie_after = await s.get(AIProviderIncidentModel, max_inc_kie_url.id)
            assert kie_after.status == "superseded"
            assert kie_after.resolved_at is not None
            kie_notifs = (
                await s.execute(
                    select(AIIncidentNotificationModel).where(
                        AIIncidentNotificationModel.incident_id == max_inc_kie_url.id
                    )
                )
            ).scalars().all()
            assert kie_notifs and all(
                n.status == "cancelled" and n.last_error == "superseded_by_key_rotation" for n in kie_notifs
            )
    finally:
        handlers.router._parent_router = None


@pytest.mark.postgres_integration
@pytest.mark.asyncio
async def test_postgres_phantom_prevention_shared_key_recovery_and_self_healing(monkeypatch):
    """Real PostgreSQL verification of shared-key multi-model 402 recovery, legacy zombie self-healing,
    and AIConfig reconciliation under real PostgreSQL transactional semantics.
    """
    pg_url = os.environ.get("POSTGRES_TEST_DATABASE_URL")
    if not pg_url:
        pytest.skip("POSTGRES_TEST_DATABASE_URL is not configured")

    schema_name = f"test_inc_fix_{uuid.uuid4().hex[:10]}"
    admin_engine = create_async_engine(pg_url, poolclass=NullPool)
    async with admin_engine.begin() as conn:
        await conn.execute(text(f'CREATE SCHEMA "{schema_name}"'))

    pg_engine = create_async_engine(
        pg_url,
        poolclass=NullPool,
        connect_args={"server_settings": {"search_path": schema_name}},
    )
    try:
        async with pg_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        pg_sf = async_sessionmaker(pg_engine, expire_on_commit=False, class_=AsyncSession)
        monkeypatch.setenv("BOT_INSTANCE_ID", SOMEONELIKEYOU02_INSTANCE_ID)
        monkeypatch.setenv("BOT_TOKEN", SOMEONELIKEYOU02_TOKEN)
        monkeypatch.setattr(ai_incident_manager, "async_session_maker", pg_sf)

        ds_key = "sk-pg-deepseek-shared"
        ds_fp = get_provider_account_fingerprint(ds_key)
        or_key = "sk-pg-openrouter-old"
        or_fp = get_provider_account_fingerprint(or_key)
        eight_hours_ago = datetime.utcnow() - timedelta(hours=8)

        async with pg_sf() as s:
            s.add(
                AIConfig(
                    id=1,
                    provider="OpenRouter",
                    openrouter_model="google/gemini-2.5-flash",
                    openrouter_api_key=or_key,
                    deepseek_model="deepseek-v4-flash",
                    deepseek_api_key=ds_key,
                    allow_fallback=True,
                    fallback_provider="Deepseek",
                    fallback_model="deepseek-flash",
                )
            )
            s.add(
                AIProviderIncidentModel(
                    origin_instance_id=SOMEONELIKEYOU02_INSTANCE_ID,
                    companion_instance_id=SOMEONELIKEYOU02_INSTANCE_ID,
                    provider="UNKNOWN",
                    credential_scope="unconfigured",
                    operation="process_buffered_messages",
                    model_scope="*",
                    incident_type="insufficient_balance_quota",
                    detail_code="insufficient_balance_quota",
                    evidence_tier="CONFIRMED_STRUCTURED",
                    http_status=402,
                    classification_source="http_status_fallback",
                    status="active",
                    occurrence_count=6,
                    reminder_cycle=31,
                    first_seen_at=eight_hours_ago,
                    last_seen_at=eight_hours_ago,
                    last_alerted_at=eight_hours_ago,
                )
            )
            await s.commit()

        err_402 = _make_deepseek_402_error()
        err_or_401 = _make_http_status_error(
            401,
            "https://openrouter.ai/api/v1/chat/completions",
            {"error": {"message": "No auth credentials found", "code": 401}},
        )
        inc_ds_prim = await record_ai_provider_failure(
            None, "Deepseek", err_402, "chat", model="deepseek-v4-flash", credential_scope=ds_fp, session_maker=pg_sf
        )
        inc_ds_fb = await record_ai_provider_failure(
            None, "Deepseek", err_402, "chat", model="deepseek-flash", credential_scope=ds_fp, session_maker=pg_sf
        )
        inc_or = await record_ai_provider_failure(
            None, "OpenRouter", err_or_401, "chat", model="google/gemini-2.5-flash", credential_scope=or_fp, session_maker=pg_sf
        )
        assert inc_ds_prim is not None and inc_ds_fb is not None and inc_or is not None
        assert inc_or.status == "active"

        # 1. Self-heal legacy UNKNOWN row on PostgreSQL repeat reminder sweep
        rem_count = await check_incident_repeat_reminders(
            repeat_seconds=DEFAULT_REPEAT_ALERT_SECONDS,
            session_maker=pg_sf,
        )
        assert rem_count == 0

        async with pg_sf() as s:
            unknown_row = (
                await s.execute(
                    select(AIProviderIncidentModel).where(AIProviderIncidentModel.provider == "UNKNOWN")
                )
            ).scalar_one()
            assert unknown_row.status == "superseded"
            assert unknown_row.detail_code == "superseded_invalid_scope"

            # 2. Switch primary chat provider from OpenRouter -> Deepseek and reconcile on PostgreSQL
            cfg = await s.get(AIConfig, 1)
            cfg.provider = "Deepseek"
            await s.commit()

        sup_count = await reconcile_incidents_for_ai_config(session_maker=pg_sf)
        assert sup_count == 1

        # 3. Primary Deepseek `deepseek-v4-flash` succeeds -> resolves BOTH `deepseek-v4-flash` and `deepseek-flash`
        ok = await record_ai_operation_success(
            None, "Deepseek", ds_fp, "chat", model="deepseek-v4-flash", session_maker=pg_sf
        )
        assert ok is True

        async with pg_sf() as s:
            rows = {r.id: r for r in (await s.execute(select(AIProviderIncidentModel))).scalars().all()}
            assert rows[inc_or.id].status == "superseded"
            assert rows[inc_ds_prim.id].status == "resolved"
            assert rows[inc_ds_fb.id].status == "resolved"
            active_left = [r for r in rows.values() if r.status == "active"]
            assert active_left == []
    finally:
        await pg_engine.dispose()
        async with admin_engine.begin() as conn:
            await conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema_name}" CASCADE'))
        await admin_engine.dispose()
