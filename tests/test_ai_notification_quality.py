"""End-to-end quality verification for all administrative AI notifications.

Validates through real formatting, real DB outbox, authentic config/bot_instances.json
registry, and aiogram SendMessage HTML validation:
- Canonical bot identity (zero 'tgpsychobot', 'PsychoBot', 'MaxBot', zero guessing,
  MAX incidents always identify the source MAX bot rather than the Telegram companion).
- Plain-Russian clarity of cause using existing canonical classifications and
  _ERROR_CLASS_DESCRIPTIONS (no parallel classifier).
- Factual accuracy of consequences (never claims 'пользователь получил ответ' when
  only AI request completion is confirmed).
- Concrete admin guidance (intervention vs no-action clarity).
- Routing preservation (system diagnostics -> Autobus, instance AI events -> instance/companion).
- Valid Telegram HTML, <= 4096 chars, zero PII/secret leakage, preserved cooldown anti-spam.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from html.parser import HTMLParser
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import SendMessage, TelegramMethod
from aiogram.types import Chat, Message, User as AiogramUser
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import ai_incident_manager
import error_reporting
import notification_routing
from database import (
    AIConfig,
    AIIncidentNotificationModel,
    AIProviderIncidentModel,
    Base,
)
from provider_failures import CANONICAL_CLASSES, OPERATOR_CLASSES, ProviderFailure
from provider_models import DeepSeekDiagnostics


TELEGRAM_ALLOWED_TAGS = frozenset({"b", "strong", "i", "em", "u", "ins", "s", "strike", "del", "code", "pre", "a"})
FORBIDDEN_PLACEHOLDERS = ("tgpsychobot", "psychobot", "maxbot")
FORBIDDEN_OVERCLAIMS = (
    "пользователь получил ответ",
    "сообщение доставлено пользователю",
    "в штатном режиме",
    "сейчас завершаются ошибкой",
    "продолжают завершаться ошибкой",
)

VERAVEDA_TG_TOKEN = "8224473896:AAFtest_veraveda_quality_suite_token"
VERAVEDA_TG_ADMINS = {979514796, 272982544, 806750628}
AUTOBUS_TG_TOKEN = "8346799080:AAFtest_autobus_quality_suite_token"
YOURSELF_TG_TOKEN = "8481853696:AAFtest_yourself_way_quality_suite_token"


class TelegramHTMLValidator(HTMLParser):
    """Strict validator for Telegram HTML parse_mode subset and balanced tags."""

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


def assert_valid_telegram_message(method: SendMessage) -> None:
    assert isinstance(method, SendMessage)
    assert method.parse_mode == "HTML"
    assert isinstance(method.text, str) and len(method.text.strip()) > 0
    assert len(method.text) <= 4096, f"Message exceeds Telegram 4096 char limit: {len(method.text)}"

    validator = TelegramHTMLValidator()
    validator.feed(method.text)
    assert not validator.stack, f"Unclosed HTML tags: {validator.stack}"

    lowered = method.text.lower()
    for bad in FORBIDDEN_PLACEHOLDERS:
        assert bad not in lowered, f"Forbidden placeholder {bad!r} appeared in: {method.text}"
    for overclaim in FORBIDDEN_OVERCLAIMS:
        assert overclaim not in lowered, f"Unsupported delivery overclaim {overclaim!r} in: {method.text}"


class ValidatingTelegramSession(BaseSession):
    """Captures and validates every SendMessage and serves authentic GetMe replies."""

    def __init__(self, *, bot_id: int, username: str) -> None:
        super().__init__()
        self.bot_id = bot_id
        self.username = username
        self.sent_messages: list[SendMessage] = []

    async def make_request(self, bot: Bot, method: TelegramMethod, timeout: int | None = None) -> Any:
        if isinstance(method, SendMessage):
            assert_valid_telegram_message(method)
            self.sent_messages.append(method)
            return Message(
                message_id=len(self.sent_messages),
                date=datetime.utcnow(),
                chat=Chat(id=method.chat_id, type="private"),
                text=method.text,
                from_user=AiogramUser(id=self.bot_id, is_bot=True, first_name=self.username, username=self.username),
            )
        if method.__class__.__name__ == "GetMe":
            return AiogramUser(id=self.bot_id, is_bot=True, first_name=self.username, username=self.username)
        return None

    async def stream_content(self, *args: Any, **kwargs: Any):
        raise NotImplementedError

    async def close(self) -> None:
        pass


@pytest_asyncio.fixture
async def quality_db_session_maker():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    sm = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with sm() as session:
        session.add(
            AIConfig(
                id=1,
                provider="Deepseek",
                deepseek_model="deepseek-v4-flash",
                deepseek_api_key="sk-test-deepseek-secret-key-99999",
                openrouter_api_key="sk-or-test-openrouter-secret-99999",
                kie_api_key="kie-test-secret-99999",
                openai_api_key="sk-test-openai-secret-99999",
                fallback_provider="OpenRouter",
                fallback_model="deepseek/deepseek-v4.1-flash",
                allow_fallback=True,
            )
        )
        await session.commit()

    yield sm
    await engine.dispose()


def _configure_env(monkeypatch, *, bot_instance_id: str, bot_token: str | None = None, companion_token: str | None = None):
    notification_routing.clear_bot_identity_cache()
    notification_routing.clear_registry_cache()
    for key in ("BOT_INSTANCE_ID", "BOT_TOKEN", "COMPANION_TELEGRAM_BOT_TOKEN", "BOT_NAME", "BOT_USERNAME", "MAX_BOT_NAME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("BOT_INSTANCE_ID", bot_instance_id)
    if bot_token is not None:
        monkeypatch.setenv("BOT_TOKEN", bot_token)
    if companion_token is not None:
        monkeypatch.setenv("COMPANION_TELEGRAM_BOT_TOKEN", companion_token)


def test_every_canonical_classification_has_description_and_guidance():
    """Single canonical classification system: all 24 classes have Russian description + admin guidance."""
    assert set(CANONICAL_CLASSES) == set(error_reporting._ERROR_CLASS_DESCRIPTIONS.keys())
    for cls in sorted(CANONICAL_CLASSES):
        desc = error_reporting.describe_error_classification(cls)
        assert desc == error_reporting._ERROR_CLASS_DESCRIPTIONS[cls]
        assert desc.strip()

        term_guidance = error_reporting.describe_admin_action(cls, fallback_succeeded=False)
        fb_guidance = error_reporting.describe_admin_action(cls, fallback_succeeded=True)
        assert term_guidance.strip()
        assert fb_guidance.strip()

        if cls in OPERATOR_CLASSES:
            assert "Требуется вмешательство" in term_guidance, f"{cls} terminal guidance must require intervention"
            assert "Требуется вмешательство" in fb_guidance, f"{cls} fallback guidance must require intervention"


def test_identity_resolution_never_guesses_and_never_substitutes_companion(monkeypatch):
    """Canonical identity refuses env-var guessing, strips placeholders, and protects MAX identity."""
    notification_routing.clear_registry_cache()

    # 1. Missing BOT_INSTANCE_ID + polluted legacy env vars -> must NOT guess
    for key in ("BOT_INSTANCE_ID", "BOT_TOKEN", "COMPANION_TELEGRAM_BOT_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("BOT_NAME", "fake_bot_name")
    monkeypatch.setenv("BOT_USERNAME", "fake_bot_username")
    monkeypatch.setenv("MAX_BOT_NAME", "fake_max_bot")
    b_name, plat = error_reporting.resolve_notification_bot_identity()
    assert b_name == "не определён"
    assert plat == ""

    # 2. Placeholders are stripped when canonical instance is known
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    for placeholder in ("tgpsychobot", "PsychoBot", "MaxBot", "@tgpsychobot"):
        b_name, plat = error_reporting.resolve_notification_bot_identity(bot_name=placeholder)
        assert b_name == "@veraveda777_bot"
        assert plat == "Telegram"

    # 3. MAX instance MUST keep source MAX bot identity even if companion name is accidentally passed
    _configure_env(
        monkeypatch,
        bot_instance_id="max_se13639182_bot_legacy",
        companion_token=VERAVEDA_TG_TOKEN,
    )
    b_name, plat = error_reporting.resolve_notification_bot_identity(bot_name="veraveda777_bot")
    assert b_name == "se13639182_bot"
    assert plat == "MAX"

    b_name2, plat2 = error_reporting.resolve_notification_bot_identity(bot_name="@veraveda777_bot", platform="telegram")
    assert b_name2 == "se13639182_bot"
    assert plat2 == "MAX"


@pytest.mark.asyncio
async def test_real_incident_6427_6428_deepseek_empty_response_telegram(quality_db_session_maker, monkeypatch):
    """Reproduces production incident #6427/#6428 on @veraveda777_bot end-to-end via outbox & SendMessage."""
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)

    err = error_reporting.AIServiceError if hasattr(error_reporting, "AIServiceError") else Exception
    from ai_integration import AIResponseError

    primary_err = AIResponseError("Deepseek вернул пустой content")
    primary_err.http_status = 200
    primary_err.finish_reason = "stop"
    primary_err.classification = "empty_response"
    primary_err.diagnostics = DeepSeekDiagnostics(
        provider="Deepseek",
        model="deepseek-v4-flash",
        platform="telegram",
        finish_reason="stop",
        visible_content_present=False,
        visible_content_length=0,
        reasoning_content_present=True,
        reasoning_content_length=3557,
        output_budget_exhausted=False,
    )

    session = ValidatingTelegramSession(bot_id=8224473896, username="veraveda777_bot")
    bot = Bot(token=VERAVEDA_TG_TOKEN, session=session)

    ok = await error_reporting.send_ai_fallback_used_alert(
        bot=bot,
        platform="telegram",
        user_id=987654321,
        username="real_patient_name",
        full_name="Иван Пациент",
        request_type="chat",
        primary_provider="Deepseek",
        primary_model="deepseek-v4-flash",
        fallback_provider="OpenRouter",
        fallback_model="deepseek/deepseek-v4.1-flash",
        primary_error=primary_err,
        ai_log_ids=[6427, 6428],
        session_maker=quality_db_session_maker,
    )
    assert ok is True
    assert {m.chat_id for m in session.sent_messages} == VERAVEDA_TG_ADMINS

    text = session.sent_messages[0].text
    assert "@veraveda777_bot" in text
    assert "(Telegram)" in text
    assert "Текстовый диалог" in text
    assert "провайдер вернул пустой ответ" in text
    assert "внутренние рассуждения" in text
    assert "Deepseek / deepseek-v4-flash ❌" in text
    assert "OpenRouter / deepseek/deepseek-v4.1-flash ✅" in text
    assert "Ответ от резервного AI-провайдера получен успешно." in text
    assert "Срочных действий не требуется" in text
    assert "AIResponseError" in text
    assert "empty_response" in text
    assert "#6427, #6428" in text
    # Zero PII / secret leakage
    for secret_or_pii in ("987654321", "real_patient_name", "Иван Пациент", "sk-test-deepseek"):
        assert secret_or_pii not in text

    # Anti-spam cooldown: immediate duplicate is suppressed
    session.sent_messages.clear()
    ok_dup = await error_reporting.send_ai_fallback_used_alert(
        bot=bot,
        platform="telegram",
        user_id=987654321,
        request_type="chat",
        primary_provider="Deepseek",
        primary_model="deepseek-v4-flash",
        fallback_provider="OpenRouter",
        fallback_model="deepseek/deepseek-v4.1-flash",
        primary_error=primary_err,
        ai_log_ids=[6429, 6430],
        session_maker=quality_db_session_maker,
    )
    assert ok_dup is False
    assert len(session.sent_messages) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_instance_id,expected_bot_label,expected_platform,expected_header_tag",
    [
        ("tg_veraveda777_bot_legacy", "@veraveda777_bot", "Telegram", "[Telegram]"),
        ("max_se13639182_bot_legacy", "se13639182_bot", "MAX", "[MAX]"),
    ],
)
async def test_all_ai_notification_types_end_to_end_telegram_and_max(
    quality_db_session_maker,
    monkeypatch,
    source_instance_id: str,
    expected_bot_label: str,
    expected_platform: str,
    expected_header_tag: str,
):
    """Exercises every supported AI notification type via real outbox & Telegram SendMessage for Telegram and MAX."""
    is_max = expected_platform == "MAX"
    source_platform_arg = "max" if is_max else "telegram"

    def _activate_source():
        if is_max:
            _configure_env(monkeypatch, bot_instance_id=source_instance_id, companion_token=VERAVEDA_TG_TOKEN)
        else:
            _configure_env(monkeypatch, bot_instance_id=source_instance_id, bot_token=VERAVEDA_TG_TOKEN)

    async def _drain_via_companion() -> list[SendMessage]:
        _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
        tg_session = ValidatingTelegramSession(bot_id=8224473896, username="veraveda777_bot")
        tg_bot = Bot(token=VERAVEDA_TG_TOKEN, session=tg_session)
        delivered = await ai_incident_manager.process_ai_incident_notifications(
            tg_bot,
            session_maker=quality_db_session_maker,
        )
        assert delivered == len(VERAVEDA_TG_ADMINS)
        assert {m.chat_id for m in tg_session.sent_messages} == VERAVEDA_TG_ADMINS
        return tg_session.sent_messages

    def _assert_bot_identity(text: str) -> None:
        assert expected_header_tag in text
        assert f"<code>{expected_bot_label}</code> ({expected_platform})" in text
        if is_max:
            assert "veraveda777_bot" not in text, f"MAX notification must NOT show Telegram companion name: {text}"

    # 1. Fallback used (retryable: timeout, chat)
    _activate_source()
    ok = await error_reporting.send_ai_fallback_used_alert(
        bot=None,
        platform=source_platform_arg,
        user_id=100026905347 if is_max else 555001,
        request_type="chat",
        primary_provider="Deepseek",
        primary_model="deepseek-v4-flash",
        fallback_provider="OpenRouter",
        fallback_model="deepseek/deepseek-v4.1-flash",
        primary_error=TimeoutError("ReadTimeout after 60s sk-leak-check-11111"),
        ai_log_ids=[101, 102],
        session_maker=quality_db_session_maker,
    )
    assert ok is True
    msgs = await _drain_via_companion()
    txt = msgs[0].text
    _assert_bot_identity(txt)
    assert "Текстовый диалог" in txt
    assert "провайдер не ответил вовремя" in txt
    assert "Ответ от резервного AI-провайдера получен успешно." in txt
    assert "Срочных действий не требуется" in txt
    assert "sk-leak-check-11111" not in txt
    assert "#101, #102" in txt

    # 2. Fallback used (operator error: auth on vision)
    _activate_source()
    auth_failure = ProviderFailure(
        provider="OpenAI",
        operation="vision",
        classification="auth",
        detail_code="invalid_api_key",
        http_status=401,
        operator_action_required=True,
    )
    ok = await error_reporting.send_ai_fallback_used_alert(
        bot=None,
        platform=source_platform_arg,
        request_type="vision",
        primary_provider="OpenAI",
        primary_model="gpt-5.6-terra",
        fallback_provider="Gemini",
        fallback_model="gemini-3.7-flash",
        primary_error=auth_failure,
        ai_log_ids=[201, 202],
        session_maker=quality_db_session_maker,
    )
    assert ok is True
    msgs = await _drain_via_companion()
    txt = msgs[0].text
    _assert_bot_identity(txt)
    assert "Анализ изображения" in txt
    assert "провайдер отклонил api-ключ или учетные данные" in txt.lower()
    assert "основной провайдер остаётся неисправным" in txt
    assert "Требуется вмешательство оператора" in txt

    # 3. Terminal failure (both providers failed: rate_limit)
    _activate_source()
    ok = await error_reporting.send_terminal_ai_failure_alert(
        bot=None,
        platform=source_platform_arg,
        user_id=100026905347 if is_max else 555002,
        request_type="chat",
        primary_provider="Deepseek",
        primary_model="deepseek-v4-flash",
        fallback_provider="OpenRouter",
        fallback_model="deepseek/deepseek-v4.1-flash",
        classification="rate_limit",
        error_type="RateLimitError",
        ai_log_ids=[301, 302],
        session_maker=quality_db_session_maker,
    )
    assert ok is True
    msgs = await _drain_via_companion()
    txt = msgs[0].text
    _assert_bot_identity(txt)
    assert "Текстовый диалог" in txt
    assert "провайдер ограничил частоту запросов" in txt
    assert "AI-запрос завершился сбоем на обоих провайдерах" in txt
    assert "RateLimitError" in txt
    assert "#301, #302" in txt

    # 4. Output budget exhausted (vision, 0 visible chars, reasoning present)
    _activate_source()
    ok = await error_reporting.send_output_budget_exhausted_alert(
        bot=None,
        platform=source_platform_arg,
        request_type="vision",
        provider="Deepseek",
        model="deepseek-v4-pro",
        finish_reason="length",
        visible_content_length=0,
        reasoning_content_length=32000,
        max_tokens=65536,
        ai_log_id=401,
        session_maker=quality_db_session_maker,
    )
    assert ok is True
    msgs = await _drain_via_companion()
    txt = msgs[0].text
    _assert_bot_identity(txt)
    assert "исчерпал output budget" in txt
    assert "Анализ изображения" in txt
    assert "внутренние рассуждения" in txt
    assert "65536" in txt
    assert "AI Log: #401" in txt

    # 5. Active operator incident opened -> repeat reminder (run by Telegram companion!) -> resolved
    _activate_source()
    quota_err = RuntimeError("402 Payment Required")
    quota_err.failure = ProviderFailure(
        provider="KIE",
        operation="image_generation",
        classification="insufficient_balance_quota",
        detail_code="credits_exhausted",
        http_status=402,
        operator_action_required=True,
        classification_source="provider_structured",
    )
    inc = await ai_incident_manager.record_ai_provider_failure(
        origin_instance_id=None,
        provider="KIE",
        error=quota_err,
        operation="image_generation",
        model="seedream-v4",
        credential_scope="kie_scope_quality_1",
        session_maker=quality_db_session_maker,
    )
    assert inc is not None and inc.status == "active"
    msgs = await _drain_via_companion()
    txt_opened = msgs[0].text
    _assert_bot_identity(txt_opened)
    assert "Сбой AI-провайдера" in txt_opened
    assert "Генерация изображения" in txt_opened
    assert "Недостаточно баланса, кредитов или квоты провайдера" in txt_opened
    assert "Требуется вмешательство оператора" in txt_opened

    # Age incident by 7 hours and trigger repeat reminder FROM Telegram companion bot!
    async with quality_db_session_maker() as db_sess:
        db_inc = await db_sess.get(AIProviderIncidentModel, inc.id)
        db_inc.last_alerted_at = datetime.utcnow() - timedelta(hours=7)
        await db_sess.commit()

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    rem_count = await ai_incident_manager.check_incident_repeat_reminders(
        repeat_seconds=6 * 3600,
        session_maker=quality_db_session_maker,
    )
    assert rem_count == len(VERAVEDA_TG_ADMINS)
    msgs = await _drain_via_companion()
    txt_rem = msgs[0].text
    _assert_bot_identity(txt_rem)  # CRITICAL: MAX reminder must still display se13639182_bot (MAX)!
    assert "Напоминание: Сбой AI-провайдера сохраняется" in txt_rem
    assert "Генерация изображения" in txt_rem
    assert "пополните баланс" in txt_rem.lower()

    # Operational recovery
    _activate_source()
    recovered = await ai_incident_manager.record_ai_operation_success(
        origin_instance_id=None,
        provider="KIE",
        credential_scope="kie_scope_quality_1",
        operation="image_generation",
        model="seedream-v4",
        session_maker=quality_db_session_maker,
    )
    assert recovered is True
    msgs = await _drain_via_companion()
    txt_res = msgs[0].text
    _assert_bot_identity(txt_res)
    assert "AI-провайдер восстановил работу" in txt_res
    assert "Генерация изображения" in txt_res
    assert "Срочное вмешательство администратора не требуется" in txt_res
    assert "не гарантирует стабильность" in txt_res

    # 6. Low credit warning: opened -> repeat reminder (run by companion) -> resolved
    _activate_source()
    warned = await ai_incident_manager.record_low_credit_warning(
        provider="KIE",
        remaining_credits=1.25,
        threshold=5.00,
        api_key="kie-low-credit-key-quality",
        session_maker=quality_db_session_maker,
    )
    assert warned is True
    msgs = await _drain_via_companion()
    txt_lc_open = msgs[0].text
    _assert_bot_identity(txt_lc_open)
    assert "Предупреждение KIE: низкий баланс" in txt_lc_open
    assert "1.25" in txt_lc_open and "5.00" in txt_lc_open
    assert "пополните баланс" in txt_lc_open.lower()

    async with quality_db_session_maker() as db_sess:
        lc_inc = (
            await db_sess.execute(
                select(AIProviderIncidentModel).where(
                    AIProviderIncidentModel.incident_type == "low_credit_warning",
                    AIProviderIncidentModel.status == "active",
                )
            )
        ).scalar_one()
        lc_inc.last_alerted_at = datetime.utcnow() - timedelta(hours=7)
        await db_sess.commit()

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    lc_rem_count = await ai_incident_manager.check_incident_repeat_reminders(
        repeat_seconds=6 * 3600,
        session_maker=quality_db_session_maker,
    )
    assert lc_rem_count == len(VERAVEDA_TG_ADMINS)
    msgs = await _drain_via_companion()
    txt_lc_rem = msgs[0].text
    _assert_bot_identity(txt_lc_rem)
    assert "Напоминание: низкий баланс KIE" in txt_lc_rem
    assert "Баланс остается ниже порога предупреждения" in txt_lc_rem
    assert "1.25" in txt_lc_rem and "5.00" in txt_lc_rem

    # Resolve low credit warning from companion bot (even for MAX-only warning, MAX identity is preserved!)
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    lc_resolved = await ai_incident_manager.resolve_low_credit_warning(
        provider="KIE",
        remaining_credits=25.00,
        threshold=5.00,
        api_key="kie-low-credit-key-quality",
        session_maker=quality_db_session_maker,
    )
    assert lc_resolved is True
    msgs = await _drain_via_companion()
    txt_lc_res = msgs[0].text
    _assert_bot_identity(txt_lc_res)
    assert "Баланс KIE пополнен" in txt_lc_res
    assert "25.00" in txt_lc_res
    assert "Вмешательство администратора не требуется." in txt_lc_res


    # 7. Active operator incident with fallback_succeeded=True via record_ai_provider_failure
    _activate_source()
    auth_fb_err = RuntimeError("401 Unauthorized")
    auth_fb_err.failure = ProviderFailure(
        provider="OpenAI",
        operation="chat",
        classification="auth",
        detail_code="invalid_api_key",
        http_status=401,
        operator_action_required=True,
        classification_source="provider_structured",
    )
    inc_fb = await ai_incident_manager.record_ai_provider_failure(
        origin_instance_id=None,
        provider="OpenAI",
        error=auth_fb_err,
        operation="chat",
        model="gpt-5.6-terra",
        fallback_provider="Deepseek",
        fallback_model="deepseek-v4-flash",
        fallback_succeeded=True,
        credential_scope="openai_scope_quality_fb",
        session_maker=quality_db_session_maker,
    )
    assert inc_fb is not None and inc_fb.status == "active"
    msgs = await _drain_via_companion()
    txt_inc_fb = msgs[0].text
    _assert_bot_identity(txt_inc_fb)
    assert "Основной AI-провайдер дал сбой — использован резервный" in txt_inc_fb
    assert "Текстовый диалог" in txt_inc_fb
    assert "Ответ от резервного AI-провайдера получен успешно, но основной провайдер остаётся неисправным." in txt_inc_fb
    assert "Требуется вмешательство оператора" in txt_inc_fb

    # 8. Terminal failure with fallback misconfiguration + vision attempts list + anti-spam cooldown check
    _activate_source()
    ok_cfg = await error_reporting.send_terminal_ai_failure_alert(
        bot=None,
        platform=source_platform_arg,
        request_type="vision",
        primary_provider="KIE",
        primary_model="gemini-3-flash",
        fallback_provider="OpenAI",
        fallback_model="gpt-5.6-terra",
        classification="configuration",
        error_type="AIServiceError",
        attempts=[
            {"provider": "KIE", "model": "gemini-3-flash", "status": "error", "classification": "timeout"},
            {"provider": "OpenAI", "model": "gpt-5.6-terra", "status": "error", "classification": "configuration"},
        ],
        ai_log_ids=[501, 502],
        session_maker=quality_db_session_maker,
    )
    assert ok_cfg is True
    msgs = await _drain_via_companion()
    txt_cfg = msgs[0].text
    _assert_bot_identity(txt_cfg)
    assert "Анализ изображения" in txt_cfg
    assert "резервный провайдер настроен некорректно" in txt_cfg
    assert "Попытки:" in txt_cfg
    assert "провайдер не ответил вовремя" in txt_cfg
    assert "ошибка конфигурации приложения или провайдера" in txt_cfg

    # Anti-spam: immediate repeat terminal alert for same incident is suppressed by 30m cooldown
    _activate_source()
    ok_cfg_dup = await error_reporting.send_terminal_ai_failure_alert(
        bot=None,
        platform=source_platform_arg,
        request_type="vision",
        primary_provider="KIE",
        primary_model="gemini-3-flash",
        fallback_provider="OpenAI",
        fallback_model="gpt-5.6-terra",
        classification="configuration",
        error_type="AIServiceError",
        ai_log_ids=[503, 504],
        session_maker=quality_db_session_maker,
    )
    assert ok_cfg_dup is False

    # 9. Output budget exhausted with partial visible content (> 0) + cooldown check
    _activate_source()
    ok_part = await error_reporting.send_output_budget_exhausted_alert(
        bot=None,
        platform=source_platform_arg,
        request_type="chat",
        provider="Deepseek",
        model="deepseek-v4-flash",
        finish_reason="length",
        visible_content_length=420,
        reasoning_content_length=12000,
        max_tokens=65536,
        ai_log_id=601,
        session_maker=quality_db_session_maker,
    )
    assert ok_part is True
    msgs = await _drain_via_companion()
    txt_part = msgs[0].text
    _assert_bot_identity(txt_part)
    assert "оборвала ответ" in txt_part
    assert "420" in txt_part

    _activate_source()
    ok_part_dup = await error_reporting.send_output_budget_exhausted_alert(
        bot=None,
        platform=source_platform_arg,
        request_type="chat",
        provider="Deepseek",
        model="deepseek-v4-flash",
        finish_reason="length",
        visible_content_length=420,
        reasoning_content_length=12000,
        max_tokens=65536,
        ai_log_id=602,
        session_maker=quality_db_session_maker,
    )
    assert ok_part_dup is False


@pytest.mark.asyncio
async def test_all_24_canonical_classifications_render_valid_html_via_real_outbox(
    quality_db_session_maker,
    monkeypatch,
):
    """Every single canonical classification produces valid, admin-clear terminal & fallback notifications."""
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    session = ValidatingTelegramSession(bot_id=8224473896, username="veraveda777_bot")
    bot = Bot(token=VERAVEDA_TG_TOKEN, session=session)

    for idx, cls in enumerate(sorted(CANONICAL_CLASSES), start=1):
        expected_desc = error_reporting.describe_error_classification(cls).lower()

        # Terminal failure for each classification (distinct model per class avoids cooldown collision)
        session.sent_messages.clear()
        ok_term = await error_reporting.send_terminal_ai_failure_alert(
            bot=bot,
            platform="telegram",
            request_type="chat",
            primary_provider="Deepseek",
            primary_model=f"model-term-{idx}",
            classification=cls,
            error_type="AIServiceError",
            ai_log_ids=[1000 + idx],
            session_maker=quality_db_session_maker,
        )
        assert ok_term is True, f"Terminal alert failed to enqueue for {cls}"
        term_text = session.sent_messages[0].text
        assert "@veraveda777_bot" in term_text
        assert "<b>Операция:</b> Текстовый диалог" in term_text
        assert "<b>Что произошло:</b>" in term_text
        assert "<b>Последствия:</b>" in term_text
        assert "<b>Что делать:</b>" in term_text
        if cls != "unknown":
            assert expected_desc in term_text.lower(), f"Missing plain description for {cls} in: {term_text}"

        # Fallback alert for each classification
        session.sent_messages.clear()
        pf = ProviderFailure(provider="Deepseek", operation="chat", classification=cls, detail_code=cls)
        ok_fb = await error_reporting.send_ai_fallback_used_alert(
            bot=bot,
            platform="telegram",
            request_type="chat",
            primary_provider="Deepseek",
            primary_model=f"model-fb-{idx}",
            fallback_provider="OpenRouter",
            fallback_model="deepseek/deepseek-v4.1-flash",
            primary_error=pf,
            ai_log_ids=[2000 + idx, 3000 + idx],
            session_maker=quality_db_session_maker,
        )
        assert ok_fb is True, f"Fallback alert failed to enqueue for {cls}"
        fb_text = session.sent_messages[0].text
        assert "@veraveda777_bot" in fb_text
        assert "Ответ от резервного AI-провайдера получен успешно" in fb_text
        if cls != "unknown":
            assert expected_desc in fb_text.lower(), f"Missing plain description for {cls} in: {fb_text}"


@pytest.mark.asyncio
async def test_shared_account_low_credit_resolution_names_both_telegram_and_max_bots(
    quality_db_session_maker,
    monkeypatch,
):
    """When both paired Telegram + MAX bots had active low-credit warnings, single resolved alert lists both."""
    shared_key = "shared-kie-key-yourself-way"

    # 1. MAX bot opens warning
    _configure_env(monkeypatch, bot_instance_id="max_id519010411655_bot_new", companion_token=YOURSELF_TG_TOKEN)
    assert await ai_incident_manager.record_low_credit_warning(
        provider="KIE",
        remaining_credits=1.0,
        threshold=2.0,
        api_key=shared_key,
        session_maker=quality_db_session_maker,
    )

    # 2. Telegram bot opens warning
    _configure_env(monkeypatch, bot_instance_id="tg_yourself_way_bot_new", bot_token=YOURSELF_TG_TOKEN)
    assert await ai_incident_manager.record_low_credit_warning(
        provider="KIE",
        remaining_credits=1.0,
        threshold=2.0,
        api_key=shared_key,
        session_maker=quality_db_session_maker,
    )

    # Drain opened alerts first
    tg_session = ValidatingTelegramSession(bot_id=8481853696, username="yourself_way_bot")
    tg_bot = Bot(token=YOURSELF_TG_TOKEN, session=tg_session)
    await ai_incident_manager.process_ai_incident_notifications(tg_bot, session_maker=quality_db_session_maker)
    tg_session.sent_messages.clear()

    # 3. Replenishment resolves both with ONE alert per admin naming both bots
    assert await ai_incident_manager.resolve_low_credit_warning(
        provider="KIE",
        remaining_credits=15.0,
        threshold=2.0,
        api_key=shared_key,
        session_maker=quality_db_session_maker,
    )
    delivered = await ai_incident_manager.process_ai_incident_notifications(tg_bot, session_maker=quality_db_session_maker)
    expected_admins = set(notification_routing.get_instance_by_id("tg_yourself_way_bot_new")["telegram_owner_ids"])
    assert delivered == len(expected_admins)
    assert {m.chat_id for m in tg_session.sent_messages} == expected_admins

    text = tg_session.sent_messages[0].text
    assert "@yourself_way_bot" in text
    assert "id519010411655_bot" in text
    assert "Баланс KIE пополнен" in text
    assert "15.00" in text


@pytest.mark.asyncio
async def test_routing_preservation_system_to_autobus_and_instance_to_own_admins(monkeypatch):
    """System diagnostics route to Autobus; instance AI errors route strictly to instance/companion."""
    # System diagnostic -> Autobus
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    monkeypatch.setenv("TELEGRAM_AUTOBUSBUSBOT_TOKEN", AUTOBUS_TG_TOKEN)

    sys_route = notification_routing.resolve_notification_route(notification_routing.EventCategory.SYSTEM_DIAGNOSTIC)
    assert sys_route is not None
    assert sys_route.target_instance == "tg_autobusbusbot_new"
    assert sys_route.target_username == "autobusbusbot"
    assert sys_route.target_platform_id == 8346799080

    # Telegram instance AI error -> own bot (@veraveda777_bot)
    tg_ai_route = notification_routing.resolve_notification_route(notification_routing.EventCategory.AI_ERROR)
    assert tg_ai_route is not None
    assert tg_ai_route.target_instance == "tg_veraveda777_bot_legacy"
    assert tg_ai_route.target_username == "veraveda777_bot"
    assert tg_ai_route.target_platform_id == 8224473896

    # MAX instance AI error -> companion Telegram bot (@veraveda777_bot), NEVER Autobus
    _configure_env(monkeypatch, bot_instance_id="max_se13639182_bot_legacy", companion_token=VERAVEDA_TG_TOKEN)
    max_ai_route = notification_routing.resolve_notification_route(notification_routing.EventCategory.AI_ERROR)
    assert max_ai_route is not None
    assert max_ai_route.source_instance == "max_se13639182_bot_legacy"
    assert max_ai_route.source_username == "se13639182_bot"
    assert max_ai_route.target_instance == "tg_veraveda777_bot_legacy"
    assert max_ai_route.target_username == "veraveda777_bot"
    assert max_ai_route.target_platform_id == 8224473896
    assert max_ai_route.target_instance != "tg_autobusbusbot_new"


@pytest.mark.asyncio
async def test_notify_admins_about_error_ai_path_includes_canonical_bot_and_guidance(monkeypatch):
    """Direct notify_admins_about_error AI path includes canonical bot, plain cause, outcome, and guidance."""
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    session = ValidatingTelegramSession(bot_id=8224473896, username="veraveda777_bot")
    bot = Bot(token=VERAVEDA_TG_TOKEN, session=session)

    monkeypatch.setattr(error_reporting, "get_all_admin_ids", AsyncMock(return_value=[272982544]))
    await error_reporting.notify_admins_about_error(
        bot,
        title="Сбой транскрибации",
        provider="Deepgram",
        model="nova-3",
        stage="voice_transcription",
        exception=TimeoutError("Deepgram read timeout"),
        include_traceback=False,
    )
    assert len(session.sent_messages) == 1
    txt = session.sent_messages[0].text
    assert "@veraveda777_bot" in txt
    assert "Распознавание речи (транскрибация)" in txt
    assert "Провайдер не ответил вовремя" in txt
    assert "AI-запрос завершился ошибкой" in txt
    assert "Что делать:" in txt


# ==============================================================================
# Provider-Specific End-to-End Fidelity Tests (Real Adapters -> ProviderFailure
# -> Incident Manager / Error Reporting -> Outbox -> Telegram SendMessage)
# ==============================================================================


class _FakeSDKHTTPError(Exception):
    """Mimics OpenAI/Anthropic SDK APIStatusError carrying real httpx.Response + JSON body."""

    def __init__(self, status_code: int, body: dict[str, Any], headers: dict[str, str] | None = None):
        err = body.get("error") if isinstance(body.get("error"), dict) else {}
        super().__init__(str(err.get("message") or f"HTTP {status_code}"))
        self.status_code = status_code
        self.body = body
        self.response = httpx.Response(status_code, json=body, headers=headers or {})


def _make_veraveda_bot() -> tuple[Bot, ValidatingTelegramSession]:
    tg_session = ValidatingTelegramSession(bot_id=8224473896, username="veraveda777_bot")
    return Bot(token=VERAVEDA_TG_TOKEN, session=tg_session), tg_session


async def _drain_outbox_veraveda(monkeypatch, sm) -> list[SendMessage]:
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    bot, tg_session = _make_veraveda_bot()
    delivered = await ai_incident_manager.process_ai_incident_notifications(bot, session_maker=sm)
    assert delivered == len(VERAVEDA_TG_ADMINS)
    assert {m.chat_id for m in tg_session.sent_messages} == VERAVEDA_TG_ADMINS
    return tg_session.sent_messages


@pytest.mark.asyncio
async def test_openai_real_adapter_same_http_different_semantics_e2e(quality_db_session_maker, monkeypatch):
    """OpenAI real runtime: 429 rate_limit vs credit_balance_exhausted vs spend_limit; 401 invalid_key vs ip; 400 size."""
    import ai_integration as ai_mod
    from types import SimpleNamespace

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)

    async def _invoke_openai_chat(exc: Exception) -> Exception:
        class _Completions:
            async def create(self, **kwargs):
                raise exc

        class _Client:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=_Completions())

            async def close(self):
                pass

        monkeypatch.setattr(ai_mod, "AsyncOpenAI", _Client)
        with pytest.raises((ai_mod.AIServiceError, ai_mod.InsufficientBalanceError, ai_mod.AIResponseError)) as raised:
            await ai_mod._call_openai_api("sk-openai-secret-1", "gpt-5.6-terra", [], "hello", "sys")
        return raised.value

    # 1. HTTP 429 rate_limit_error + Retry-After: 4 -> transient, NO balance top-up advice
    err_rl = await _invoke_openai_chat(
        _FakeSDKHTTPError(
            429,
            {"error": {"type": "rate_limit_error", "code": "rate_limit_error", "message": "RPM exceeded"}},
            headers={"Retry-After": "4"},
        )
    )
    assert err_rl.failure.classification == "rate_limit"
    assert err_rl.failure.operator_action_required is False
    assert err_rl.failure.retry_after_seconds == 4.0

    inc_rl = await ai_incident_manager.record_ai_provider_failure(
        None, "OpenAI", err_rl, "chat", model="gpt-5.6-terra", credential_scope="oai_s1", session_maker=quality_db_session_maker
    )
    assert inc_rl is not None and inc_rl.status == "transient"

    bot, tg_session = _make_veraveda_bot()
    ok = await error_reporting.send_ai_fallback_used_alert(
        bot=bot,
        platform="telegram",
        request_type="chat",
        primary_provider="OpenAI",
        primary_model="gpt-5.6-terra",
        fallback_provider="Deepseek",
        fallback_model="deepseek-v4-flash",
        primary_error=err_rl,
        incident_id=inc_rl.id,
        ai_log_ids=[7101, 7102],
        session_maker=quality_db_session_maker,
    )
    assert ok is True
    txt_rl = tg_session.sent_messages[0].text
    assert "~4 сек." in txt_rl
    assert "пополнение баланса не требуется" in txt_rl.lower()
    assert "пополните баланс" not in txt_rl.lower()
    assert "Требуется вмешательство оператора" not in txt_rl

    # 2. HTTP 429 credit_balance_exhausted -> active operator incident, balance top-up required
    err_bal = await _invoke_openai_chat(
        _FakeSDKHTTPError(
            429,
            {"error": {"type": "insufficient_quota", "code": "credit_balance_exhausted", "message": "Credits empty sk-openai-secret-1"}},
        )
    )
    assert err_bal.failure.classification == "insufficient_balance_quota"
    assert err_bal.failure.detail_code == "credit_balance_exhausted"
    assert err_bal.failure.operator_action_required is True
    inc_bal = await ai_incident_manager.record_ai_provider_failure(
        None, "OpenAI", err_bal, "chat", model="gpt-5.6-terra-bal", credential_scope="oai_s2", session_maker=quality_db_session_maker
    )
    assert inc_bal is not None and inc_bal.status == "active"
    txt_bal = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "Недостаточно средств или кредитов на балансе провайдера" in txt_bal
    assert "пополните баланс" in txt_bal.lower()
    assert "sk-openai-secret-1" not in txt_bal

    # 3. HTTP 429 organization_spend_limit_exceeded -> active incident explaining spend limit (distinct from credits)
    err_spend = await _invoke_openai_chat(
        _FakeSDKHTTPError(
            429,
            {"error": {"type": "insufficient_quota", "code": "organization_spend_limit_exceeded", "message": "Monthly budget cap reached"}},
        )
    )
    assert err_spend.failure.detail_code == "organization_spend_limit_exceeded"
    inc_spend = await ai_incident_manager.record_ai_provider_failure(
        None, "OpenAI", err_spend, "chat", model="gpt-5.6-terra-spend", credential_scope="oai_s3", session_maker=quality_db_session_maker
    )
    assert inc_spend is not None and inc_spend.status == "active"
    txt_spend = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "Превышен лимит расходов (spend / usage limit)" in txt_spend
    assert "spend limit" in txt_spend.lower()
    assert "пополните баланс" not in txt_spend.lower()

    # 4. HTTP 401 invalid_api_key vs HTTP 401 ip_not_authorized
    err_key = await _invoke_openai_chat(
        _FakeSDKHTTPError(401, {"error": {"code": "invalid_api_key", "message": "Incorrect API key"}})
    )
    inc_key = await ai_incident_manager.record_ai_provider_failure(
        None, "OpenAI", err_key, "chat", model="gpt-5.6-terra-key", credential_scope="oai_s4", session_maker=quality_db_session_maker
    )
    assert inc_key.status == "active"
    txt_key = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "отклонил API-ключ" in txt_key
    assert "обновите API-ключ" in txt_key

    err_ip = await _invoke_openai_chat(
        _FakeSDKHTTPError(401, {"error": {"code": "ip_not_authorized", "message": "IP not authorized"}})
    )
    assert err_ip.failure.classification == "forbidden_geo"
    inc_ip = await ai_incident_manager.record_ai_provider_failure(
        None, "OpenAI", err_ip, "chat", model="gpt-5.6-terra-ip", credential_scope="oai_s5", session_maker=quality_db_session_maker
    )
    assert inc_ip.status == "active"
    txt_ip = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "IP не авторизован" in txt_ip
    assert "прокси" in txt_ip.lower()

    # 5. HTTP 400 size_incompatible via generate_openai_image
    class _ImgSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, model, key):
            return SimpleNamespace(openai_api_key="sk-openai-img-secret")

    class _Images:
        async def generate(self, **kwargs):
            raise _FakeSDKHTTPError(400, {"error": {"code": "invalid_request", "message": "image size 1024x1536 is unsupported"}})

    class _ImgClient:
        def __init__(self, **kwargs):
            self.images = _Images()

    monkeypatch.setattr(ai_mod, "async_session_maker", lambda: _ImgSession())
    monkeypatch.setattr(ai_mod, "AsyncOpenAI", _ImgClient)
    with pytest.raises(ai_mod.AIServiceError) as raised_img:
        await ai_mod.generate_openai_image("forest scene")
    assert raised_img.value.failure.detail_code == "size_incompatible"

    bot2, tg_session2 = _make_veraveda_bot()
    ok_img = await error_reporting.send_terminal_ai_failure_alert(
        bot=bot2,
        platform="telegram",
        request_type="image_generation",
        primary_provider="OpenAI",
        primary_model="gpt-image-1",
        exception=raised_img.value,
        ai_log_ids=[7110],
        session_maker=quality_db_session_maker,
    )
    assert ok_img is True
    txt_img = tg_session2.sent_messages[0].text
    assert "размер или разрешение изображения" in txt_img
    assert "«Логи запросов ИИ»" in txt_img
    assert "пополните баланс" not in txt_img.lower()


@pytest.mark.asyncio
async def test_claude_real_adapter_spend_limit_billing_rate_limit_overload_e2e(quality_db_session_maker, monkeypatch):
    """Claude real runtime: 429 spend_limit vs 402 billing_error vs 429 rate_limit_error vs 529 overloaded_error vs 403 permission."""
    import ai_integration as ai_mod
    from types import SimpleNamespace

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)

    async def _invoke_claude(exc: Exception) -> Exception:
        class _Messages:
            async def create(self, **kwargs):
                raise exc

        class _Client:
            def __init__(self, **kwargs):
                self.messages = _Messages()

            async def close(self):
                pass

        monkeypatch.setattr(ai_mod.anthropic, "AsyncAnthropic", _Client)
        with pytest.raises((ai_mod.AIServiceError, ai_mod.InsufficientBalanceError, ai_mod.AIResponseError)) as raised:
            await ai_mod._call_claude_api("sk-ant-secret-1", "claude-sonnet-5", [], "hello", "sys")
        return raised.value

    # 1. HTTP 429 spend limit -> operator incident, explains spend limit
    err_spend = await _invoke_claude(
        _FakeSDKHTTPError(
            429,
            {"error": {"type": "rate_limit_error", "message": "You have reached your organization's usage tier's monthly spend limit"}},
        )
    )
    assert err_spend.failure.classification == "insufficient_balance_quota"
    assert err_spend.failure.detail_code == "spend_limit"
    assert err_spend.failure.operator_action_required is True
    inc_spend = await ai_incident_manager.record_ai_provider_failure(
        None, "Claude", err_spend, "chat", model="claude-sonnet-5-spend", credential_scope="cl_s1", session_maker=quality_db_session_maker
    )
    assert inc_spend.status == "active"
    txt_spend = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "Превышен лимит расходов" in txt_spend
    assert "spend limit" in txt_spend.lower()

    # 2. HTTP 402 billing_error -> operator incident, recommends balance top-up
    err_bill = await _invoke_claude(
        _FakeSDKHTTPError(402, {"error": {"type": "billing_error", "message": "Your credit balance is too low"}})
    )
    assert err_bill.failure.detail_code == "billing_error"
    inc_bill = await ai_incident_manager.record_ai_provider_failure(
        None, "Claude", err_bill, "chat", model="claude-sonnet-5-bill", credential_scope="cl_s2", session_maker=quality_db_session_maker
    )
    assert inc_bill.status == "active"
    txt_bill = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "Недостаточно средств или кредитов на балансе провайдера" in txt_bill
    assert "пополните баланс" in txt_bill.lower()

    # 3. HTTP 429 genuine rate_limit_error + Retry-After -> transient, NO balance top-up
    err_rl = await _invoke_claude(
        _FakeSDKHTTPError(
            429,
            {"error": {"type": "rate_limit_error", "message": "Per-minute token rate limit exceeded"}},
            headers={"Retry-After": "12"},
        )
    )
    assert err_rl.failure.classification == "rate_limit"
    assert err_rl.failure.operator_action_required is False
    bot, tg_session = _make_veraveda_bot()
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=bot,
        platform="telegram",
        request_type="chat",
        primary_provider="Claude",
        primary_model="claude-sonnet-5-rl",
        fallback_provider="OpenAI",
        fallback_model="gpt-5.6-terra",
        primary_error=err_rl,
        ai_log_ids=[7201, 7202],
        session_maker=quality_db_session_maker,
    )
    txt_rl = tg_session.sent_messages[0].text
    assert "~12 сек." in txt_rl
    assert "пополнение баланса не требуется" in txt_rl.lower()
    assert "Требуется вмешательство оператора" not in txt_rl

    # 4. HTTP 529 overloaded_error -> transient overload
    err_ov = await _invoke_claude(
        _FakeSDKHTTPError(529, {"error": {"type": "overloaded_error", "message": "Overloaded"}})
    )
    assert err_ov.failure.classification == "provider_overloaded"
    bot2, tg_session2 = _make_veraveda_bot()
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=bot2,
        platform="telegram",
        request_type="chat",
        primary_provider="Claude",
        primary_model="claude-sonnet-5-ov",
        fallback_provider="OpenAI",
        fallback_model="gpt-5.6-terra",
        primary_error=err_ov,
        ai_log_ids=[7203, 7204],
        session_maker=quality_db_session_maker,
    )
    txt_ov = tg_session2.sent_messages[0].text
    assert "HTTP 529" in txt_ov
    assert "Срочных действий не требуется" in txt_ov

    # 5. HTTP 403 permission_error -> distinguishes insufficient permissions from invalid key
    err_perm = await _invoke_claude(
        _FakeSDKHTTPError(403, {"error": {"type": "permission_error", "message": "Key lacks access to model"}})
    )
    assert err_perm.failure.classification == "permission"
    inc_perm = await ai_incident_manager.record_ai_provider_failure(
        None, "Claude", err_perm, "chat", model="claude-sonnet-5-perm", credential_scope="cl_s5", session_maker=quality_db_session_maker
    )
    assert inc_perm.status == "active"
    txt_perm = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "недостаточно прав" in txt_perm.lower()
    assert "scopes/роли" in txt_perm


@pytest.mark.asyncio
async def test_gemini_real_adapter_quotas_content_blocks_and_finish_reasons_e2e(quality_db_session_maker, monkeypatch):
    """Gemini real runtime (Telegram + MAX): PerMinute rate_limit vs daily quota vs SAFETY block vs MAX_TOKENS vs NO_IMAGE."""
    import ai_integration as ai_mod
    from max_messenger_bot import ai as max_ai
    from ai_request_context import AIRequestLayout

    # 1. Telegram: 429 RESOURCE_EXHAUSTED PerMinute + retryDelay -> transient rate_limit
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    rpm_payload = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "Quota exceeded for requests per minute",
            "details": [
                {"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel"}]},
                {"retryDelay": "15s"},
            ],
        }
    }
    monkeypatch.setattr(
        ai_mod,
        "_build_async_transport_from_env",
        lambda *_a, **_kw: httpx.MockTransport(lambda req: httpx.Response(429, json=rpm_payload)),
    )
    with pytest.raises(ai_mod.AIServiceError) as r_rpm:
        await ai_mod._call_gemini_api("gem-key", "gemini-3.7-flash", [], "", "sys", request_layout=AIRequestLayout(current_user_content="hi"))
    assert r_rpm.value.failure.classification == "rate_limit"
    assert r_rpm.value.failure.retry_after_seconds == 15.0
    assert r_rpm.value.failure.operator_action_required is False

    bot, tg_session = _make_veraveda_bot()
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=bot,
        platform="telegram",
        request_type="chat",
        primary_provider="Gemini",
        primary_model="gemini-3.7-flash-rpm",
        fallback_provider="OpenAI",
        fallback_model="gpt-5.6-terra",
        primary_error=r_rpm.value,
        ai_log_ids=[7301, 7302],
        session_maker=quality_db_session_maker,
    )
    txt_rpm = tg_session.sent_messages[0].text
    assert "~15 сек." in txt_rpm
    assert "пополнение баланса не требуется" in txt_rpm.lower()

    # 2. MAX: 429 RESOURCE_EXHAUSTED daily quota -> active operator incident naming se13639182_bot (MAX)
    _configure_env(monkeypatch, bot_instance_id="max_se13639182_bot_legacy", companion_token=VERAVEDA_TG_TOKEN)
    daily_payload = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "Daily quota exceeded",
            "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}]}],
        }
    }
    monkeypatch.setattr(
        max_ai,
        "_build_gemini_proxy_transport",
        lambda: httpx.MockTransport(lambda req: httpx.Response(429, json=daily_payload)),
    )
    with pytest.raises((max_ai.AIServiceError, max_ai.AIResponseError)) as r_day:
        await max_ai._call_gemini("gem-key", "gemini-3.7-flash", [{"role": "user", "content": "hi"}], "sys", 0.7)
    assert r_day.value.failure.classification == "insufficient_balance_quota"
    assert r_day.value.failure.detail_code == "quota_exceeded"
    assert r_day.value.failure.operator_action_required is True

    inc_day = await ai_incident_manager.record_ai_provider_failure(
        None, "Gemini", r_day.value, "chat", model="gemini-3.7-flash-day", credential_scope="gem_s2", session_maker=quality_db_session_maker
    )
    assert inc_day is not None and inc_day.status == "active"
    txt_day = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "<code>se13639182_bot</code> (MAX)" in txt_day
    assert "veraveda777_bot" not in txt_day
    assert "Исчерпана квота API провайдера" in txt_day
    assert "дневной или проектный лимит" in txt_day

    # 3. Telegram: HTTP 200 SAFETY block -> content_policy (NOT account outage)
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    monkeypatch.setattr(
        ai_mod,
        "_build_async_transport_from_env",
        lambda *_a, **_kw: httpx.MockTransport(lambda req: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})),
    )
    with pytest.raises(ai_mod.AIServiceError) as r_safety:
        await ai_mod._call_gemini_api("gem-key", "gemini-3.7-flash", [], "", "sys", request_layout=AIRequestLayout(current_user_content="hi"))
    assert r_safety.value.failure.classification == "content_policy"
    assert r_safety.value.failure.detail_code == "safety"

    bot2, tg_session2 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot2,
        platform="telegram",
        request_type="chat",
        primary_provider="Gemini",
        primary_model="gemini-3.7-flash-safety",
        exception=r_safety.value,
        ai_log_ids=[7303],
        session_maker=quality_db_session_maker,
    )
    txt_safety = tg_session2.sent_messages[0].text
    assert "фильтр безопасности контента" in txt_safety.lower()
    assert "не поломка аккаунта или ключа" in txt_safety.lower()
    assert "Требуется вмешательство оператора" not in txt_safety

    # 4. Telegram: HTTP 200 MAX_TOKENS -> output_budget_exhausted WITHOUT fabricated reasoning
    monkeypatch.setattr(
        ai_mod,
        "_build_async_transport_from_env",
        lambda *_a, **_kw: httpx.MockTransport(lambda req: httpx.Response(200, json={"candidates": [{"finishReason": "MAX_TOKENS"}]})),
    )
    with pytest.raises(ai_mod.AIResponseError) as r_max:
        await ai_mod._call_gemini_api("gem-key", "gemini-3.7-flash", [], "", "sys", request_layout=AIRequestLayout(current_user_content="hi"))
    assert r_max.value.failure.classification == "output_budget_exhausted"

    bot3, tg_session3 = _make_veraveda_bot()
    assert await error_reporting.send_output_budget_exhausted_alert(
        bot=bot3,
        platform="telegram",
        request_type="chat",
        provider="Gemini",
        model="gemini-3.7-flash-max",
        finish_reason="max_tokens",
        visible_content_length=0,
        reasoning_content_length=0,
        max_tokens=8192,
        ai_log_id=7304,
        exception=r_max.value,
        session_maker=quality_db_session_maker,
    )
    txt_max = tg_session3.sent_messages[0].text
    assert "исчерпала лимит токенов вывода (8192)" in txt_max
    assert "рассужден" not in txt_max.lower()
    assert "«Логи запросов ИИ»" in txt_max

    # 5. Telegram: HTTP 200 NO_IMAGE finishReason -> provider_rejection with no_image explanation
    with pytest.raises(ai_mod.AIServiceError) as r_noimg:
        ai_mod._raise_gemini_payload_failure(
            {"candidates": [{"finishReason": "NO_IMAGE"}]},
            status=200,
            operation="image_generation",
            prefix="Gemini Image",
        )
    assert r_noimg.value.failure.classification == "provider_rejection"
    assert r_noimg.value.failure.detail_code == "no_image"
    bot4, tg_session4 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot4,
        platform="telegram",
        request_type="image_generation",
        primary_provider="Gemini",
        primary_model="gemini-3-pro-image",
        exception=r_noimg.value,
        ai_log_ids=[7305],
        session_maker=quality_db_session_maker,
    )
    txt_noimg = tg_session4.sent_messages[0].text
    assert "не сформировала изображение" in txt_noimg
    assert "«Логи запросов ИИ»" in txt_noimg


@pytest.mark.asyncio
async def test_deepseek_real_adapter_reasoning_vs_no_reasoning_and_budget_e2e(quality_db_session_maker, monkeypatch):
    """DeepSeek real runtime: never claim reasoning without diagnostics; recover telemetry when diagnostics exist."""
    import ai_integration as ai_mod
    from types import SimpleNamespace

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)

    async def _invoke_deepseek(completion: Any = None, exc: Exception | None = None) -> Exception:
        class _Completions:
            async def create(self, **kwargs):
                if exc is not None:
                    raise exc
                return completion

        class _Client:
            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=_Completions())

            async def close(self):
                pass

        monkeypatch.setattr(ai_mod, "AsyncOpenAI", _Client)
        with pytest.raises((ai_mod.AIResponseError, ai_mod.AIServiceError, ai_mod.InsufficientBalanceError)) as raised:
            await ai_mod._call_deepseek_api("sk-ds-secret", "deepseek-v4-flash", [], "hello", "sys", use_proxy=False)
        return raised.value

    # 1. Empty content WITH reasoning_content -> mentions reasoning, NEVER leaks raw reasoning text
    msg_with_reas = SimpleNamespace(content="", reasoning_content="SECRET_CHAIN_OF_THOUGHT_88888")
    comp_with_reas = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=msg_with_reas)])
    err_with_reas = await _invoke_deepseek(completion=comp_with_reas)
    assert err_with_reas.classification == "empty_response"
    assert err_with_reas.diagnostics.reasoning_content_present is True

    bot1, s1 = _make_veraveda_bot()
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=bot1,
        platform="telegram",
        request_type="chat",
        primary_provider="Deepseek",
        primary_model="deepseek-v4-flash-reas",
        fallback_provider="OpenRouter",
        fallback_model="deepseek/deepseek-v4.1-flash",
        primary_error=err_with_reas,
        ai_log_ids=[7401, 7402],
        session_maker=quality_db_session_maker,
    )
    txt_with_reas = s1.sent_messages[0].text
    assert "внутренние рассуждения" in txt_with_reas
    assert "настройки рассуждений" in txt_with_reas
    assert "«Логи запросов ИИ»" in txt_with_reas
    assert "SECRET_CHAIN_OF_THOUGHT_88888" not in txt_with_reas

    # 2. NEGATIVE: Empty content WITHOUT reasoning_content -> MUST NOT mention reasoning!
    msg_no_reas = SimpleNamespace(content="", reasoning_content=None)
    comp_no_reas = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=msg_no_reas)])
    err_no_reas = await _invoke_deepseek(completion=comp_no_reas)
    assert err_no_reas.classification == "empty_response"
    assert err_no_reas.diagnostics.reasoning_content_present is False

    bot2, s2 = _make_veraveda_bot()
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=bot2,
        platform="telegram",
        request_type="chat",
        primary_provider="Deepseek",
        primary_model="deepseek-v4-flash-noreas",
        fallback_provider="OpenRouter",
        fallback_model="deepseek/deepseek-v4.1-flash",
        primary_error=err_no_reas,
        ai_log_ids=[7403, 7404],
        session_maker=quality_db_session_maker,
    )
    txt_no_reas = s2.sent_messages[0].text
    assert "провайдер вернул пустой ответ" in txt_no_reas
    assert "рассужден" not in txt_no_reas.lower()
    assert "«Логи запросов ИИ»" in txt_no_reas

    # 3. Output budget exhausted WITH reasoning -> even if caller passes 0 default, exception.diagnostics recovers true count!
    msg_bud_reas = SimpleNamespace(content="", reasoning_content="x" * 16384)
    comp_bud_reas = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=msg_bud_reas)])
    err_bud_reas = await _invoke_deepseek(completion=comp_bud_reas)
    assert err_bud_reas.classification == "output_budget_exhausted"

    bot3, s3 = _make_veraveda_bot()
    assert await error_reporting.send_output_budget_exhausted_alert(
        bot=bot3,
        platform="telegram",
        request_type="chat",
        provider="Deepseek",
        model="deepseek-v4-pro-bud1",
        finish_reason="length",
        visible_content_length=0,
        reasoning_content_length=0,  # Intentionally 0 to verify recovery from exception.diagnostics
        max_tokens=65536,
        ai_log_id=7405,
        exception=err_bud_reas,
        session_maker=quality_db_session_maker,
    )
    txt_bud_reas = s3.sent_messages[0].text
    assert "16384 симв." in txt_bud_reas
    assert "внутренние рассуждения" in txt_bud_reas

    # 4. NEGATIVE: Output budget exhausted WITHOUT reasoning (partial visible text only) -> NO mention of reasoning!
    bot4, s4 = _make_veraveda_bot()
    assert await error_reporting.send_output_budget_exhausted_alert(
        bot=bot4,
        platform="telegram",
        request_type="chat",
        provider="Deepseek",
        model="deepseek-v4-pro-bud2",
        finish_reason="length",
        visible_content_length=512,
        reasoning_content_length=0,
        max_tokens=8192,
        ai_log_id=7406,
        session_maker=quality_db_session_maker,
    )
    txt_bud_noreas = s4.sent_messages[0].text
    assert "оборвала ответ (видимый текст: 512 симв.)." in txt_bud_noreas
    assert "рассужден" not in txt_bud_noreas.lower()

    # 5. DeepSeek HTTP 402 vs HTTP 503
    err_402 = await _invoke_deepseek(exc=_FakeSDKHTTPError(402, {"error": {"message": "Insufficient Balance"}}))
    inc_402 = await ai_incident_manager.record_ai_provider_failure(
        None, "Deepseek", err_402, "chat", model="deepseek-v4-flash-402", credential_scope="ds_s1", session_maker=quality_db_session_maker
    )
    assert inc_402.status == "active"
    txt_402 = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "пополните баланс" in txt_402.lower()

    err_503 = await _invoke_deepseek(exc=_FakeSDKHTTPError(503, {"error": {"message": "Server overloaded"}}))
    assert err_503.failure.classification == "provider_overloaded"
    inc_503 = await ai_incident_manager.record_ai_provider_failure(
        None, "Deepseek", err_503, "chat", model="deepseek-v4-flash-503", credential_scope="ds_s2", session_maker=quality_db_session_maker
    )
    assert inc_503.status == "transient"


@pytest.mark.asyncio
async def test_openrouter_real_adapter_embedded_200_and_402_regular_vs_in_flight_budget_e2e(
    quality_db_session_maker,
    monkeypatch,
):
    """OpenRouter real adapter: HTTP 200 embedded errors; HTTP 402 regular vs temporary openrouter_in_flight_budget."""
    import ai_integration as ai_mod
    import provider_adapters
    from ai_request_context import AIRequestLayout

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    monkeypatch.setattr(provider_adapters.asyncio, "sleep", AsyncMock())

    async def _call_or_wrapped(status_code: int, payload: dict[str, Any], headers: dict[str, str] | None = None):
        transport = httpx.MockTransport(lambda req: httpx.Response(status_code, json=payload, headers=headers or {}))
        with pytest.raises(provider_adapters.ProviderAdapterError) as raised:
            await provider_adapters.call_openrouter(
                "sk-or-secret-test",
                AIRequestLayout(current_user_content="hello"),
                "deepseek/deepseek-v4.1-flash",
                transport=transport,
            )
        return ai_mod._wrap_provider_adapter_error(raised.value)

    # 1. HTTP 200 embedded error (provider_overloaded, numeric code 503)
    err_emb = await _call_or_wrapped(
        200,
        {"error": {"code": 503, "message": "upstream overloaded SECRET_OR_EMB", "metadata": {"error_type": "provider_overloaded"}}},
    )
    assert err_emb.failure.classification == "provider_overloaded"
    assert err_emb.failure.http_status == 200
    assert err_emb.failure.provider_error_code == "503"
    bot1, s1 = _make_veraveda_bot()
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=bot1,
        platform="telegram",
        request_type="chat",
        primary_provider="OpenRouter",
        primary_model="deepseek/deepseek-v4.1-flash-emb",
        fallback_provider="Deepseek",
        fallback_model="deepseek-v4-flash",
        primary_error=err_emb,
        ai_log_ids=[7501, 7502],
        session_maker=quality_db_session_maker,
    )
    txt_emb = s1.sent_messages[0].text
    assert "HTTP: <code>200</code>" in txt_emb
    assert "Код провайдера: <code>503</code>" in txt_emb
    assert "Срочных действий не требуется" in txt_emb
    assert "SECRET_OR_EMB" not in txt_emb

    # 2. HTTP 402 regular payment_required -> operator_action_required=True, recommends balance top-up
    err_402_reg = await _call_or_wrapped(
        402,
        {"error": {"code": 402, "message": "Insufficient credits", "metadata": {"error_type": "payment_required"}}},
    )
    assert err_402_reg.failure.classification == "insufficient_balance_quota"
    assert err_402_reg.failure.operator_action_required is True
    assert err_402_reg.failure.retryable is False
    inc_reg = await ai_incident_manager.record_ai_provider_failure(
        None, "OpenRouter", err_402_reg, "chat", model="or-402-reg", credential_scope="or_s1", session_maker=quality_db_session_maker
    )
    assert inc_reg.status == "active"
    txt_reg_inc = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "Требуется вмешательство оператора: пополните баланс" in txt_reg_inc

    # 3. CRITICAL CONTRAST: HTTP 402 temporary openrouter_in_flight_budget + Retry-After: 7
    # Same canonical classification ("insufficient_balance_quota"), OPPOSITE operator_action_required (False)!
    err_402_inf = await _call_or_wrapped(
        402,
        {
            "error": {
                "code": 402,
                "message": "In-flight budget exceeded",
                "metadata": {"error_type": "payment_required", "limit_source": "openrouter_in_flight_budget"},
            }
        },
        headers={"Retry-After": "7"},
    )
    assert err_402_inf.failure.classification == "insufficient_balance_quota"
    assert err_402_inf.failure.detail_code == "openrouter_in_flight_budget"
    assert err_402_inf.failure.operator_action_required is False
    assert err_402_inf.failure.retryable is True
    assert err_402_inf.failure.transient is True
    assert err_402_inf.failure.retry_after_seconds == 7.0

    # Must record as transient, NOT active operator outage!
    inc_inf = await ai_incident_manager.record_ai_provider_failure(
        None, "OpenRouter", err_402_inf, "chat", model="or-402-inf", credential_scope="or_s2", session_maker=quality_db_session_maker
    )
    assert inc_inf is not None and inc_inf.status == "transient"

    bot2, s2 = _make_veraveda_bot()
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=bot2,
        platform="telegram",
        request_type="chat",
        primary_provider="OpenRouter",
        primary_model="or-402-inf",
        fallback_provider="Deepseek",
        fallback_model="deepseek-v4-flash",
        primary_error=err_402_inf,
        incident_id=inc_inf.id,
        ai_log_ids=[7503, 7504],
        session_maker=quality_db_session_maker,
    )
    txt_inf_fb = s2.sent_messages[0].text
    assert "одновременные выполняющиеся запросы" in txt_inf_fb
    assert "~7 сек." in txt_inf_fb
    assert "Срочного пополнения баланса не требуется" in txt_inf_fb
    assert "пополните баланс" not in txt_inf_fb.lower()
    assert "Требуется вмешательство оператора" not in txt_inf_fb
    assert "основной провайдер остаётся неисправным" not in txt_inf_fb

    bot3, s3 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot3,
        platform="telegram",
        request_type="chat",
        primary_provider="OpenRouter",
        primary_model="or-402-inf-term",
        exception=err_402_inf,
        ai_log_ids=[7505],
        session_maker=quality_db_session_maker,
    )
    txt_inf_term = s3.sent_messages[0].text
    assert "Срочного пополнения баланса не требуется" in txt_inf_term
    assert "пополните баланс" not in txt_inf_term.lower()
    assert "Требуется вмешательство оператора" not in txt_inf_term

    # 4. HTTP 403 WAF/Cloudflare security_policy -> provider_rejection, NOT invalid API key
    err_waf = await _call_or_wrapped(403, {"error": {"message": "Request blocked by Cloudflare security policy"}})
    assert err_waf.failure.classification == "provider_rejection"
    assert err_waf.failure.detail_code == "security_policy"
    bot4, s4 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot4,
        platform="telegram",
        request_type="chat",
        primary_provider="OpenRouter",
        primary_model="or-waf",
        exception=err_waf,
        ai_log_ids=[7506],
        session_maker=quality_db_session_maker,
    )
    txt_waf = s4.sent_messages[0].text
    assert "WAF / Cloudflare" in txt_waf
    assert "обновите API-ключ" not in txt_waf

    # 5. Ambiguous HTTP 200 embedded unmapped error -> does NOT invent cause, zero raw leak
    err_unm = await _call_or_wrapped(
        200,
        {"error": {"message": "Mystery provider string SECRET_UNMAPPED_999", "metadata": {"error_type": "unmapped"}}},
    )
    assert err_unm.failure.classification == "unknown"
    assert err_unm.failure.detail_code == "unmapped"
    bot5, s5 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot5,
        platform="telegram",
        request_type="chat",
        primary_provider="OpenRouter",
        primary_model="or-unmapped",
        exception=err_unm,
        ai_log_ids=[7507],
        session_maker=quality_db_session_maker,
    )
    txt_unm = s5.sent_messages[0].text
    assert "не подтверждена структурированным кодом" in txt_unm.lower()
    assert "«Логи запросов ИИ»" in txt_unm
    assert "SECRET_UNMAPPED_999" not in txt_unm


@pytest.mark.asyncio
async def test_kie_real_adapter_http200_codes_and_async_stages_e2e(quality_db_session_maker, monkeypatch):
    """KIE real runtime: HTTP 200 body 402/401/422, async createTask/recordInfo/upload stages, access_policy vs auth."""
    import ai_integration as ai_mod

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    real_client = httpx.AsyncClient

    def _patch_kie_transport(handler):
        def _factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return real_client(*args, **kwargs)

        monkeypatch.setattr(ai_mod.httpx, "AsyncClient", _factory)

    # 1. createTask HTTP 200 body code=402 -> active operator incident showing KIE createTask stage + HTTP 200 + code 402
    _patch_kie_transport(lambda req: httpx.Response(200, json={"code": 402, "msg": "Insufficient credits"}))
    with pytest.raises(ai_mod.InsufficientBalanceError) as r_402:
        await ai_mod._call_kie_image_generation("kie-key", "https://kie.example", "bytedance/seedream-v4-text-to-image", "forest")
    assert r_402.value.failure.http_status == 200
    assert r_402.value.failure.provider_error_code == "402"
    inc_402 = await ai_incident_manager.record_ai_provider_failure(
        None, "KIE", r_402.value, "image_generation", model="seedream-v4-402", credential_scope="kie_s1", session_maker=quality_db_session_maker
    )
    assert inc_402.status == "active"
    txt_402 = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "этап создания асинхронной задачи KIE" in txt_402
    assert "HTTP: <code>200</code>" in txt_402
    assert "Код: <code>402</code>" in txt_402
    assert "пополните баланс" in txt_402.lower()

    # 2. recordInfo polling HTTP 200 state=fail, failCode=500 -> transient terminal alert showing polling stage, ZERO raw leak
    def _poll_fail_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/jobs/createTask"):
            return httpx.Response(200, json={"data": {"taskId": "task-secret-id-777"}})
        return httpx.Response(
            200,
            json={"code": 200, "data": {"taskId": "task-secret-id-777", "state": "fail", "failCode": "500", "failMsg": "SECRET_KIE_FAIL"}},
        )

    _patch_kie_transport(_poll_fail_handler)
    with pytest.raises(ai_mod.AIServiceError) as r_poll:
        await ai_mod._call_kie_image_generation("kie-key", "https://kie.example", "bytedance/seedream-v4-text-to-image", "forest")
    assert r_poll.value.failure.classification == "provider_5xx"
    assert r_poll.value.failure.http_status == 200
    assert r_poll.value.failure.provider_error_code == "500"

    bot1, s1 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot1,
        platform="telegram",
        request_type="image_generation",
        primary_provider="KIE",
        primary_model="seedream-v4-poll",
        exception=r_poll.value,
        ai_log_ids=[7601],
        session_maker=quality_db_session_maker,
    )
    txt_poll = s1.sent_messages[0].text
    assert "Сбой ИИ при генерации изображения" in txt_poll
    assert "этап выполнения асинхронной задачи KIE" in txt_poll
    assert "HTTP: <code>200</code>" in txt_poll
    assert "Код провайдера: <code>500</code>" in txt_poll
    assert "SECRET_KIE_FAIL" not in txt_poll
    assert "task-secret-id-777" not in txt_poll

    # 3. upload HTTP 200 code=401 access_policy (IP allowlist) vs invalid API key
    _patch_kie_transport(lambda req: httpx.Response(200, json={"code": 401, "msg": "IP allowlist access permissions denied"}))
    with pytest.raises(ai_mod.AIServiceError) as r_ip:
        await ai_mod._upload_file_to_kie("kie-key", "https://upload.kie.example", b"audio", "voice.ogg", "voice")
    assert r_ip.value.failure.classification == "permission"
    assert r_ip.value.failure.detail_code == "access_policy"
    inc_ip = await ai_incident_manager.record_ai_provider_failure(
        None, "KIE", r_ip.value, "transcription", model="elevenlabs/stt-ip", credential_scope="kie_s2", session_maker=quality_db_session_maker
    )
    assert inc_ip.status == "active"
    txt_ip = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "этап загрузки файла в KIE" in txt_ip
    assert "IP allowlist" in txt_ip

    _patch_kie_transport(lambda req: httpx.Response(200, json={"code": 401, "msg": "Invalid API key"}))
    with pytest.raises(ai_mod.AIServiceError) as r_auth:
        await ai_mod._upload_file_to_kie("kie-key", "https://upload.kie.example", b"audio", "voice.ogg", "voice")
    assert r_auth.value.failure.classification == "auth"
    inc_auth = await ai_incident_manager.record_ai_provider_failure(
        None, "KIE", r_auth.value, "transcription", model="elevenlabs/stt-auth", credential_scope="kie_s3", session_maker=quality_db_session_maker
    )
    assert inc_auth.status == "active"
    txt_auth = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "этап загрузки файла в KIE" in txt_auth
    assert "обновите API-ключ" in txt_auth


@pytest.mark.asyncio
async def test_perplexity_real_adapter_429_credits_vs_rate_limit_and_statuses_e2e(quality_db_session_maker, monkeypatch):
    """Perplexity real adapter: HTTP 429 credits exhausted vs temporary rate_limit; HTTP 200 incomplete/queued; HTTP 400 config."""
    import ai_integration as ai_mod
    import provider_adapters
    from ai_request_context import AIRequestLayout

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    monkeypatch.setattr(provider_adapters.asyncio, "sleep", AsyncMock())

    async def _call_pplx_wrapped(status_code: int, payload: dict[str, Any], headers: dict[str, str] | None = None):
        route = provider_adapters.ProviderNetworkRoute(proxy_url=None, proxy_source="direct", is_proxied=False)
        transport = httpx.MockTransport(lambda req: httpx.Response(status_code, json=payload, headers=headers or {}))
        monkeypatch.setattr(
            provider_adapters,
            "build_provider_http_client",
            lambda provider, **kw: (httpx.AsyncClient(transport=transport, timeout=kw.get("timeout", 30.0)), route),
        )
        with pytest.raises(provider_adapters.ProviderAdapterError) as raised:
            await provider_adapters.call_perplexity(
                "pplx-secret-key",
                AIRequestLayout(current_user_content="hello"),
                preset="fast",
                max_attempts=1,
            )
        return ai_mod._wrap_provider_adapter_error(raised.value)

    # 1. CRITICAL SAME-HTTP 429 CONTRAST: credits exhausted -> operator balance incident!
    err_cred = await _call_pplx_wrapped(429, {"error": {"message": "You have exhausted your credits for this billing cycle"}})
    assert err_cred.failure.classification == "insufficient_balance_quota"
    assert err_cred.failure.detail_code == "billing_or_credit_exhaustion"
    assert err_cred.failure.operator_action_required is True
    inc_cred = await ai_incident_manager.record_ai_provider_failure(
        None, "Perplexity", err_cred, "chat", model="fast-search-cred", credential_scope="pplx_s1", session_maker=quality_db_session_maker
    )
    assert inc_cred.status == "active"
    txt_cred = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "HTTP 429 по причине исчерпания баланса" in txt_cred
    assert "Требуется вмешательство оператора: пополните баланс" in txt_cred

    # 2. CRITICAL SAME-HTTP 429 CONTRAST: genuine temporary rate limit -> transient, NO balance top-up!
    err_rl = await _call_pplx_wrapped(
        429,
        {"error": {"type": "rate_limit_error", "message": "Too many requests per minute"}},
        headers={"Retry-After": "9"},
    )
    assert err_rl.failure.classification == "rate_limit"
    assert err_rl.failure.operator_action_required is False
    assert err_rl.failure.retry_after_seconds == 9.0
    inc_rl = await ai_incident_manager.record_ai_provider_failure(
        None, "Perplexity", err_rl, "chat", model="fast-search-rl", credential_scope="pplx_s2", session_maker=quality_db_session_maker
    )
    assert inc_rl.status == "transient"

    bot1, s1 = _make_veraveda_bot()
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=bot1,
        platform="telegram",
        request_type="chat",
        primary_provider="Perplexity",
        primary_model="fast-search-rl",
        fallback_provider="OpenAI",
        fallback_model="gpt-5.6-terra",
        primary_error=err_rl,
        incident_id=inc_rl.id,
        ai_log_ids=[7701, 7702],
        session_maker=quality_db_session_maker,
    )
    txt_rl = s1.sent_messages[0].text
    assert "~9 сек." in txt_rl
    assert "пополнение баланса не требуется" in txt_rl.lower()
    assert "пополните баланс" not in txt_rl.lower()
    assert "Требуется вмешательство оператора" not in txt_rl

    # 3. HTTP 200 status=queued -> non-retryable invalid_response with accurate explanation
    err_q = await _call_pplx_wrapped(200, {"status": "queued"})
    assert err_q.failure.classification == "invalid_response"
    assert err_q.failure.retryable is False
    bot2, s2 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot2,
        platform="telegram",
        request_type="chat",
        primary_provider="Perplexity",
        primary_model="fast-search-queued",
        exception=err_q,
        ai_log_ids=[7703],
        session_maker=quality_db_session_maker,
    )
    txt_q = s2.sent_messages[0].text
    assert "незавершённый промежуточный статус" in txt_q
    assert "не повторялся автоматически" in txt_q

    # 4. HTTP 400 invalid model -> configuration active operator incident
    err_cfg = await _call_pplx_wrapped(400, {"error": {"message": "Unknown model openai/bad-model"}})
    assert err_cfg.failure.classification == "configuration"
    assert err_cfg.failure.detail_code == "invalid_model_or_parameter"
    inc_cfg = await ai_incident_manager.record_ai_provider_failure(
        None, "Perplexity", err_cfg, "chat", model="openai/bad-model", credential_scope="pplx_s3", session_maker=quality_db_session_maker
    )
    assert inc_cfg.status == "active"
    txt_cfg = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "неподдерживаемая модель или несовместимый параметр" in txt_cfg
    assert "Требуется вмешательство оператора" in txt_cfg

    # 5. HTTP 200 status=incomplete (max_output_tokens) & status=cancelled
    err_inc = await _call_pplx_wrapped(200, {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}})
    assert err_inc.failure.classification == "output_budget_exhausted"
    assert err_inc.failure.retryable is False
    bot3, s3 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot3,
        platform="telegram",
        request_type="chat",
        primary_provider="Perplexity",
        primary_model="fast-inc",
        exception=err_inc,
        ai_log_ids=[7704],
        session_maker=quality_db_session_maker,
    )
    txt_inc = s3.sent_messages[0].text
    assert "лимит токенов вывода" in txt_inc.lower()
    assert "рассужден" not in txt_inc.lower()

    err_canc = await _call_pplx_wrapped(200, {"status": "cancelled"})
    assert err_canc.failure.classification == "cancelled"
    assert err_canc.failure.retryable is False
    bot4, s4 = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot4,
        platform="telegram",
        request_type="chat",
        primary_provider="Perplexity",
        primary_model="fast-canc",
        exception=err_canc,
        ai_log_ids=[7705],
        session_maker=quality_db_session_maker,
    )
    txt_canc = s4.sent_messages[0].text
    assert "запрос отменён" in txt_canc.lower()
    assert "Срочных действий не требуется" in txt_canc or "срочных действий не требуется" in txt_canc.lower()


@pytest.mark.asyncio
async def test_unconfirmed_inferred_and_notify_admins_non_operator_402_guards(monkeypatch):
    """Unconfirmed/inferred failures never claim confirmed operator outage; notify_admins honors operator_action_required=False."""
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)

    # 1. INFERRED_MESSAGE operator-class text must NOT claim confirmed operator intervention
    inferred_text = ai_incident_manager._format_incident_message_text(
        provider="OpenAI",
        operation="chat",
        model_scope="gpt-5.6-terra",
        incident_type="insufficient_balance_quota",
        detail_code="inferred_insufficient_balance_quota",
        evidence_tier="INFERRED_MESSAGE",
        event_type="opened",
        origin_instance_id="tg_veraveda777_bot_legacy",
    )
    assert "Требуется вмешательство оператора" not in inferred_text
    assert "без структурированного подтверждения API" in inferred_text
    assert "«Логи запросов ИИ»" in inferred_text

    # 2. notify_admins_about_error with OpenRouter HTTP 402 in-flight budget does NOT suppress as operator class
    #    and does NOT recommend balance top-up
    in_flight_pf = ProviderFailure(
        provider="OpenRouter",
        operation="chat",
        classification="insufficient_balance_quota",
        detail_code="openrouter_in_flight_budget",
        http_status=402,
        retryable=True,
        transient=True,
        operator_action_required=False,
        retry_after_seconds=6.0,
        classification_source="provider_structured",
    )
    in_flight_exc = RuntimeError("OpenRouter 402 in-flight budget")
    in_flight_exc.failure = in_flight_pf

    bot, tg_session = _make_veraveda_bot()
    monkeypatch.setattr(error_reporting, "get_all_admin_ids", AsyncMock(return_value=[272982544]))
    await error_reporting.notify_admins_about_error(
        bot,
        title="Временное ограничение OpenRouter",
        provider="OpenRouter",
        model="deepseek/deepseek-v4.1-flash",
        stage="chat",
        exception=in_flight_exc,
        include_traceback=False,
    )
    assert len(tg_session.sent_messages) == 1
    txt = tg_session.sent_messages[0].text
    assert "одновременные выполняющиеся запросы" in txt
    assert "~6 сек." in txt
    assert "Срочного пополнения баланса не требуется" in txt
    assert "пополните баланс" not in txt.lower()


@pytest.mark.asyncio
async def test_deepgram_real_adapter_auth_vs_permission_payment_unprocessable_e2e(quality_db_session_maker, monkeypatch):
    """Deepgram real adapter: 401 INVALID_AUTH vs 401 INSUFFICIENT_PERMISSIONS vs 402 payment vs 422 audio error."""
    import ai_integration as ai_mod
    import provider_adapters

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    monkeypatch.setattr(provider_adapters.asyncio, "sleep", AsyncMock())

    async def _call_dg_wrapped(status_code: int, payload: dict[str, Any]):
        route = provider_adapters.ProviderNetworkRoute(proxy_url=None, proxy_source="direct", is_proxied=False)
        transport = httpx.MockTransport(lambda req: httpx.Response(status_code, json=payload))
        monkeypatch.setattr(
            provider_adapters,
            "build_provider_http_client",
            lambda provider, **kw: (httpx.AsyncClient(transport=transport, timeout=kw.get("timeout", 30.0)), route),
        )
        with pytest.raises(provider_adapters.ProviderAdapterError) as raised:
            await provider_adapters.call_deepgram("dg-secret-key", b"OggS-audio-bytes", "voice.ogg", model="nova-3")
        return ai_mod._wrap_provider_adapter_error(raised.value)

    # 1. CRITICAL SAME-HTTP 401 CONTRAST: INVALID_AUTH -> auth (invalid/revoked key)
    err_auth = await _call_dg_wrapped(401, {"err_code": "INVALID_AUTH", "err_msg": "Invalid credentials", "request_id": "dg-1"})
    assert err_auth.failure.classification == "auth"
    assert err_auth.failure.detail_code == "invalid_auth"
    inc_auth = await ai_incident_manager.record_ai_provider_failure(
        None, "Deepgram", err_auth, "transcription", model="nova-3-auth", credential_scope="dg_s1", session_maker=quality_db_session_maker
    )
    assert inc_auth.status == "active"
    txt_auth = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "Распознавание речи (транскрибация)" in txt_auth
    assert "отклонил API-ключ" in txt_auth
    assert "проверьте и обновите API-ключ" in txt_auth

    # 2. CRITICAL SAME-HTTP 401 CONTRAST: INSUFFICIENT_PERMISSIONS -> permission (valid key, missing scopes/roles!)
    err_perm = await _call_dg_wrapped(401, {"err_code": "INSUFFICIENT_PERMISSIONS", "err_msg": "Missing member scope", "request_id": "dg-2"})
    assert err_perm.failure.classification == "permission"
    assert err_perm.failure.detail_code == "insufficient_permissions"
    inc_perm = await ai_incident_manager.record_ai_provider_failure(
        None, "Deepgram", err_perm, "transcription", model="nova-3-perm", credential_scope="dg_s2", session_maker=quality_db_session_maker
    )
    assert inc_perm.status == "active"
    txt_perm = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "API-ключ принят, но у него недостаточно прав" in txt_perm
    assert "scopes/роли" in txt_perm

    # 3. HTTP 402 ASR_PAYMENT_REQUIRED -> Deepgram balance exhaustion
    err_pay = await _call_dg_wrapped(402, {"err_code": "ASR_PAYMENT_REQUIRED", "err_msg": "Insufficient funds"})
    assert err_pay.failure.classification == "insufficient_balance_quota"
    assert err_pay.failure.detail_code == "asr_payment_required"
    inc_pay = await ai_incident_manager.record_ai_provider_failure(
        None, "Deepgram", err_pay, "transcription", model="nova-3-pay", credential_scope="dg_s3", session_maker=quality_db_session_maker
    )
    assert inc_pay.status == "active"
    txt_pay = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "Недостаточно средств на аккаунте Deepgram" in txt_pay
    assert "пополните баланс" in txt_pay.lower()

    # 4. HTTP 422 ASR_UNPROCESSABLE_ENTITY -> audio format error, NOT key/balance outage
    err_422 = await _call_dg_wrapped(422, {"err_code": "ASR_UNPROCESSABLE_ENTITY", "err_msg": "Corrupt audio data"})
    assert err_422.failure.classification == "invalid_request"
    assert err_422.failure.detail_code == "asr_unprocessable_entity"
    assert err_422.failure.operator_action_required is False
    inc_422 = await ai_incident_manager.record_ai_provider_failure(
        None, "Deepgram", err_422, "transcription", model="nova-3-422", credential_scope="dg_s4", session_maker=quality_db_session_maker
    )
    assert inc_422.status == "transient"

    bot, tg_session = _make_veraveda_bot()
    assert await error_reporting.send_terminal_ai_failure_alert(
        bot=bot,
        platform="telegram",
        request_type="transcription",
        primary_provider="Deepgram",
        primary_model="nova-3-422",
        exception=err_422,
        incident_id=inc_422.id,
        ai_log_ids=[7801],
        session_maker=quality_db_session_maker,
    )
    txt_422 = tg_session.sent_messages[0].text
    assert "Сбой ИИ при распознавании речи" in txt_422
    assert "аудиофайл" in txt_422.lower()
    assert "Ключ и баланс Deepgram здесь не при чём" in txt_422
    assert "Требуется вмешательство оператора" not in txt_422


@pytest.mark.asyncio
async def test_incident_persistence_reminder_and_recovery_preserve_provider_detail_on_max(
    quality_db_session_maker,
    monkeypatch,
):
    """DB persistence -> 6h repeat reminder -> operational recovery preserve detail_code, HTTP status, MAX identity, honest scope."""
    # Open 3 distinct MAX incidents with provider-specific detail codes
    _configure_env(monkeypatch, bot_instance_id="max_se13639182_bot_legacy", companion_token=VERAVEDA_TG_TOKEN)

    cases = [
        (
            "Claude",
            "chat",
            "claude-sonnet-5",
            "cl_persist_1",
            ProviderFailure(
                provider="Claude",
                operation="chat",
                classification="insufficient_balance_quota",
                detail_code="spend_limit",
                http_status=429,
                operator_action_required=True,
                classification_source="message_fallback",
            ),
            "лимит расходов",
        ),
        (
            "Deepgram",
            "transcription",
            "nova-3",
            "dg_persist_1",
            ProviderFailure(
                provider="Deepgram",
                operation="transcription",
                classification="permission",
                detail_code="insufficient_permissions",
                http_status=401,
                operator_action_required=True,
                classification_source="provider_structured",
            ),
            "недостаточно прав",
        ),
        (
            "Perplexity",
            "chat",
            "fast-search",
            "pplx_persist_1",
            ProviderFailure(
                provider="Perplexity",
                operation="chat",
                classification="insufficient_balance_quota",
                detail_code="billing_or_credit_exhaustion",
                http_status=429,
                operator_action_required=True,
                classification_source="message_fallback",
            ),
            "HTTP 429 по причине исчерпания баланса",
        ),
    ]

    opened_ids = []
    for prov, op, mod, scope, pf, _marker in cases:
        err = RuntimeError("wrapped provider error")
        err.failure = pf
        inc = await ai_incident_manager.record_ai_provider_failure(
            None, prov, err, op, model=mod, credential_scope=scope, session_maker=quality_db_session_maker
        )
        assert inc is not None and inc.status == "active"
        # Record 2 more occurrences to test occurrence_count preservation in reminder
        await ai_incident_manager.record_ai_provider_failure(
            None, prov, err, op, model=mod, credential_scope=scope, session_maker=quality_db_session_maker
        )
        await ai_incident_manager.record_ai_provider_failure(
            None, prov, err, op, model=mod, credential_scope=scope, session_maker=quality_db_session_maker
        )
        opened_ids.append(inc.id)

    # Drain opened alerts via companion Telegram bot
    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    bot_open, s_open = _make_veraveda_bot()
    delivered_open = await ai_incident_manager.process_ai_incident_notifications(bot_open, session_maker=quality_db_session_maker)
    assert delivered_open == len(cases) * len(VERAVEDA_TG_ADMINS)

    # Age all 3 incidents by 7h and trigger 6h repeat reminders FROM Telegram companion bot
    async with quality_db_session_maker() as sess:
        for inc_id in opened_ids:
            row = await sess.get(AIProviderIncidentModel, inc_id)
            assert row.occurrence_count == 3
            row.last_alerted_at = datetime.utcnow() - timedelta(hours=7)
        await sess.commit()

    rem_enqueued = await ai_incident_manager.check_incident_repeat_reminders(
        repeat_seconds=6 * 3600,
        session_maker=quality_db_session_maker,
    )
    assert rem_enqueued == len(cases) * len(VERAVEDA_TG_ADMINS)

    bot_rem, s_rem = _make_veraveda_bot()
    delivered_rem = await ai_incident_manager.process_ai_incident_notifications(bot_rem, session_maker=quality_db_session_maker)
    assert delivered_rem == len(cases) * len(VERAVEDA_TG_ADMINS)

    # Group reminders by provider and verify zero detail loss + MAX identity + honest occurrence count
    rem_texts = [m.text for m in s_rem.sent_messages if m.chat_id == 272982544]
    assert len(rem_texts) == len(cases)
    for prov, _op, _mod, _scope, pf, expected_marker in cases:
        matched = [t for t in rem_texts if f"<code>{prov.upper()}</code>" in t]
        assert len(matched) == 1
        txt = matched[0]
        assert "<code>se13639182_bot</code> (MAX)" in txt
        assert "veraveda777_bot" not in txt
        assert expected_marker.lower() in txt.lower()
        assert "зафиксировано сбоев: 3" in txt
        assert f"HTTP: <code>{pf.http_status}</code>" in txt
        assert "Цикл: <code>1</code>" in txt

    # Operational recovery for Claude -> honest non-overclaiming recovery alert
    _configure_env(monkeypatch, bot_instance_id="max_se13639182_bot_legacy", companion_token=VERAVEDA_TG_TOKEN)
    assert await ai_incident_manager.record_ai_operation_success(
        None, "Claude", "cl_persist_1", "chat", model="claude-sonnet-5", session_maker=quality_db_session_maker
    )
    txt_rec = (await _drain_outbox_veraveda(monkeypatch, quality_db_session_maker))[0].text
    assert "<code>se13639182_bot</code> (MAX)" in txt_rec
    assert "veraveda777_bot" not in txt_rec
    assert "превышен лимит расходов" in txt_rec.lower()
    assert "не гарантирует стабильность по другим операциям и моделям" in txt_rec
    assert "в штатном режиме" not in txt_rec


@pytest_asyncio.fixture
async def pg_quality_session_maker():
    """Disposable PostgreSQL session maker for real PostgreSQL notification quality verification."""
    import os
    from sqlalchemy import text as sql_text

    pg_url = os.environ.get("POSTGRES_TEST_DATABASE_URL") or "postgresql+asyncpg://localhost/test_tgpsychobot_ai_incidents"
    try:
        engine = create_async_engine(pg_url, echo=False)
        async with engine.begin() as conn:
            curr_db = (await conn.execute(sql_text("SELECT current_database()"))).scalar()
            if not curr_db or not curr_db.startswith("test_"):
                await engine.dispose()
                pytest.skip(f"SAFETY ABORT: PostgreSQL database {curr_db} does not start with 'test_'")
            await conn.run_sync(Base.metadata.drop_all)
            await conn.run_sync(Base.metadata.create_all)
    except Exception as exc:
        pytest.skip(f"PostgreSQL test database not available ({pg_url}): {exc}")

    sm = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with sm() as session:
        session.add(
            AIConfig(
                id=1,
                provider="OpenRouter",
                openrouter_api_key="sk-or-pg-secret-key",
                perplexity_api_key="pplx-pg-secret-key",
                allow_fallback=True,
                fallback_provider="Deepseek",
                fallback_model="deepseek-v4-flash",
                deepseek_api_key="sk-ds-pg-secret-key",
            )
        )
        await session.commit()

    yield sm
    await engine.dispose()


@pytest.mark.postgres_integration
@pytest.mark.asyncio
async def test_real_postgresql_ai_notification_provider_semantics_and_outbox(pg_quality_session_maker, monkeypatch):
    """Real PostgreSQL: OpenRouter 402 in-flight budget vs Perplexity 429 credits exhausted + MAX reminder & recovery."""
    import provider_adapters
    import ai_integration as ai_mod
    from ai_request_context import AIRequestLayout

    monkeypatch.setattr(provider_adapters.asyncio, "sleep", AsyncMock())

    # 1. MAX bot hits OpenRouter HTTP 402 openrouter_in_flight_budget + Retry-After: 5 -> transient, NO balance top-up
    _configure_env(monkeypatch, bot_instance_id="max_se13639182_bot_legacy", companion_token=VERAVEDA_TG_TOKEN)
    or_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            402,
            headers={"Retry-After": "5"},
            json={
                "error": {
                    "code": 402,
                    "message": "In-flight budget exceeded",
                    "metadata": {"error_type": "payment_required", "limit_source": "openrouter_in_flight_budget"},
                }
            },
        )
    )
    with pytest.raises(provider_adapters.ProviderAdapterError) as r_or:
        await provider_adapters.call_openrouter(
            "sk-or-pg-secret-key",
            AIRequestLayout(current_user_content="hello"),
            "deepseek/deepseek-v4.1-flash",
            transport=or_transport,
        )
    wrapped_or = ai_mod._wrap_provider_adapter_error(r_or.value)
    assert await error_reporting.send_ai_fallback_used_alert(
        bot=None,
        platform="max",
        request_type="chat",
        primary_provider="OpenRouter",
        primary_model="deepseek/deepseek-v4.1-flash",
        fallback_provider="Deepseek",
        fallback_model="deepseek-v4-flash",
        primary_error=wrapped_or,
        ai_log_ids=[9001, 9002],
        session_maker=pg_quality_session_maker,
    )
    txt_or = (await _drain_outbox_veraveda(monkeypatch, pg_quality_session_maker))[0].text
    assert "<code>se13639182_bot</code> (MAX)" in txt_or
    assert "veraveda777_bot" not in txt_or
    assert "Срочного пополнения баланса не требуется" in txt_or
    assert "~5 сек." in txt_or

    # 2. MAX bot hits Perplexity HTTP 429 credits exhausted -> active PG incident -> 6h reminder -> recovery
    _configure_env(monkeypatch, bot_instance_id="max_se13639182_bot_legacy", companion_token=VERAVEDA_TG_TOKEN)
    pplx_err = RuntimeError("Perplexity 429 credits exhausted")
    pplx_err.failure = ProviderFailure(
        provider="Perplexity",
        operation="chat",
        classification="insufficient_balance_quota",
        detail_code="billing_or_credit_exhaustion",
        http_status=429,
        operator_action_required=True,
        classification_source="message_fallback",
    )
    inc = await ai_incident_manager.record_ai_provider_failure(
        None,
        "Perplexity",
        pplx_err,
        "chat",
        model="fast-search",
        credential_scope="pplx_pg_scope",
        session_maker=pg_quality_session_maker,
    )
    assert inc is not None and inc.status == "active"
    txt_open = (await _drain_outbox_veraveda(monkeypatch, pg_quality_session_maker))[0].text
    assert "<code>se13639182_bot</code> (MAX)" in txt_open
    assert "HTTP 429 по причине исчерпания баланса" in txt_open
    assert "Требуется вмешательство оператора: пополните баланс" in txt_open

    async with pg_quality_session_maker() as sess:
        db_inc = await sess.get(AIProviderIncidentModel, inc.id)
        db_inc.last_alerted_at = datetime.utcnow() - timedelta(hours=7)
        await sess.commit()

    _configure_env(monkeypatch, bot_instance_id="tg_veraveda777_bot_legacy", bot_token=VERAVEDA_TG_TOKEN)
    assert await ai_incident_manager.check_incident_repeat_reminders(
        repeat_seconds=6 * 3600,
        session_maker=pg_quality_session_maker,
    ) == len(VERAVEDA_TG_ADMINS)
    txt_rem = (await _drain_outbox_veraveda(monkeypatch, pg_quality_session_maker))[0].text
    assert "<code>se13639182_bot</code> (MAX)" in txt_rem
    assert "HTTP 429 по причине исчерпания баланса" in txt_rem
    assert "HTTP: <code>429</code>" in txt_rem

    _configure_env(monkeypatch, bot_instance_id="max_se13639182_bot_legacy", companion_token=VERAVEDA_TG_TOKEN)
    assert await ai_incident_manager.record_ai_operation_success(
        None, "Perplexity", "pplx_pg_scope", "chat", model="fast-search", session_maker=pg_quality_session_maker
    )
    txt_rec = (await _drain_outbox_veraveda(monkeypatch, pg_quality_session_maker))[0].text
    assert "<code>se13639182_bot</code> (MAX)" in txt_rec
    assert "не гарантирует стабильность по другим операциям и моделям" in txt_rec
