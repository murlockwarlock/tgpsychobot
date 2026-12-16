import asyncio
from datetime import datetime, timezone
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ.setdefault("BOT_TOKEN", "123456:TEST_BOT_TOKEN")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

import httpx
import pytest
import pytest_asyncio
from aiogram import Bot, Dispatcher
from aiogram.enums import ChatType
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import AnswerCallbackQuery, EditMessageText, SendMessage
from aiogram.types import Chat, Message, Update, User as TgUser
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import ai_integration
import database
import handlers
import provider_adapters
from ai_model_settings import (
    REASONING_AUTO,
    REASONING_HIGH,
    REASONING_LOW,
    REASONING_MAX,
    REASONING_NONE,
    get_generation_capabilities,
    get_or_create_model_settings,
    resolve_fallback_timeout,
    resolve_model_settings,
    resolve_primary_timeout,
    validate_model_setting,
    wire_max_output_tokens,
    wire_reasoning_effort,
)
from ai_retry_policy import is_fallback_auto_retryable, is_truncated_finish_reason
from automation_engine import get_conversation_automation_state
from database import (
    AIConfig,
    AILog,
    AIModelSettings,
    AutomationEvent,
    Base,
    BotGeneralConfig,
    Message as DBMessage,
    SubscriptionConfig,
    User,
)
from max_messenger_bot import ai as max_ai
from max_messenger_bot.api import MaxApiClient
from max_messenger_bot.app import MaxBotApplication
from max_messenger_bot.services import admin_ai as max_admin_ai
from max_messenger_bot.storage import StorageBase
from provider_models import (
    PROVIDER_CLAUDE,
    PROVIDER_DEEPSEEK,
    PROVIDER_GEMINI,
    PROVIDER_KIE,
    PROVIDER_OPENAI,
    PROVIDER_OPENROUTER,
    PROVIDER_PERPLEXITY,
    build_reasoning_callback_token,
    get_chat_output_token_limit,
)
from tests.test_admin_ux_hardening import (
    ValidatingTelegramSession,
    _ai_callback_buttons,
    _feed_callback,
)


def _seed_all_keys(cfg: AIConfig) -> None:
    cfg.openai_api_key = "sk-openai-test"
    cfg.claude_api_key = "sk-claude-test"
    cfg.gemini_api_key = "gem-test-key"
    cfg.deepseek_api_key = "sk-ds-test"
    cfg.kie_api_key = "kie-test-key"
    cfg.openrouter_api_key = "sk-or-test"
    cfg.perplexity_api_key = "pplx-test-key"
    cfg.use_proxy = False


@pytest_asyncio.fixture
async def runtime_db(monkeypatch):
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(StorageBase.metadata.create_all)

    async with sessions() as session:
        cfg = AIConfig(
            id=1,
            provider=PROVIDER_DEEPSEEK,
            deepseek_model="deepseek-v4-pro",
            openai_model="gpt-5.6-terra",
            claude_model="claude-sonnet-5",
            gemini_model="gemini-3.7-flash",
            kie_model="gemini-3-flash",
            openrouter_model="deepseek/deepseek-v4-flash",
            perplexity_model="low",
            allow_fallback=False,
            primary_timeout=60,
            fallback_timeout=60,
        )
        _seed_all_keys(cfg)
        session.add(cfg)
        session.add(SubscriptionConfig(id=1, subscriptions_enabled=False))
        session.add(BotGeneralConfig(id=1, profile_collect_name=False, profile_collect_gender=False, profile_collect_age=False))
        session.add(User(
            id=101,
            username="admin_tg",
            first_name="Admin",
            name="Admin",
            gender="male",
            age="30",
            is_admin=True,
            accepted_disclaimer=True,
            current_dialogue_id=1,
        ))
        await session.commit()

    for target in (database, handlers, ai_integration, max_ai, max_admin_ai):
        monkeypatch.setattr(target, "async_session_maker", sessions)
    monkeypatch.setattr("max_messenger_bot.legacy.async_session_maker", sessions)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", sessions)
    monkeypatch.setattr("max_messenger_bot.services.common.async_session_maker", sessions)
    monkeypatch.setattr("max_messenger_bot.app.async_session_maker", sessions)
    monkeypatch.setattr(ai_integration, "send_ai_fallback_used_alert", AsyncMock())
    monkeypatch.setattr(ai_integration, "send_terminal_ai_failure_alert", AsyncMock())
    monkeypatch.setattr(max_ai, "send_ai_fallback_used_alert", AsyncMock())
    monkeypatch.setattr(max_ai, "send_terminal_ai_failure_alert", AsyncMock())
    monkeypatch.setattr("ai_incident_manager.record_ai_provider_failure", AsyncMock(return_value=None))
    monkeypatch.setattr("ai_incident_manager.record_ai_operation_success", AsyncMock(return_value=None))
    real_sleep = asyncio.sleep

    async def _fast_sleep(delay, *args, **kwargs):
        await real_sleep(min(max(float(delay), 0.0), 0.005))

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)
    provider_adapters.set_perplexity_jitter_provider(lambda lo, hi: 0.0)
    yield sessions
    provider_adapters.set_perplexity_jitter_provider(None)
    await engine.dispose()


async def _run_chat(platform: str, prompt: str, *, response_capture: dict | None = None) -> str:
    if platform == "telegram":
        return await ai_integration.generate_response(101, prompt, response_capture=response_capture)
    return await max_ai.get_ai_response(101, prompt)


async def _fetch_logs(sessions, platform: str) -> list[AILog]:
    async with sessions() as session:
        return list((
            await session.scalars(
                select(AILog).where(AILog.platform == platform).order_by(AILog.attempt_no.asc(), AILog.id.asc())
            )
        ).all())


@pytest.mark.asyncio
async def test_init_db_migrates_primary_timeout_preserving_fallback_timeout(tmp_path, monkeypatch):
    db_file = tmp_path / "legacy_timeout.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with sessions() as session:
        session.add(AIConfig(id=1, provider=PROVIDER_DEEPSEEK, fallback_timeout=135, primary_timeout=60))
        # Existing lower (16384) and valid (64000) OpenRouter overrides must NOT be altered on init_db
        session.add(AIModelSettings(
            provider=PROVIDER_OPENROUTER,
            model="deepseek/deepseek-v4-pro",
            channel="fallback",
            max_output_tokens=16384,
        ))
        session.add(AIModelSettings(
            provider=PROVIDER_OPENROUTER,
            model="deepseek/deepseek-v4-pro",
            channel="chat",
            max_output_tokens=64000,
        ))
        await session.commit()

    async with engine.begin() as conn:
        await conn.execute(text("ALTER TABLE ai_config DROP COLUMN primary_timeout"))

    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    await database.init_db()

    async with sessions() as session:
        cfg = await session.get(AIConfig, 1)
        assert cfg.fallback_timeout == 135
        assert cfg.primary_timeout == 135
        saved_fb = await session.scalar(select(AIModelSettings).where(
            AIModelSettings.provider == PROVIDER_OPENROUTER,
            AIModelSettings.model == "deepseek/deepseek-v4-pro",
            AIModelSettings.channel == "fallback",
        ))
        assert saved_fb.max_output_tokens == 16384
        saved_chat = await session.scalar(select(AIModelSettings).where(
            AIModelSettings.provider == PROVIDER_OPENROUTER,
            AIModelSettings.model == "deepseek/deepseek-v4-pro",
            AIModelSettings.channel == "chat",
        ))
        assert saved_chat.max_output_tokens == 64000
        cfg.primary_timeout = 180
        cfg.fallback_timeout = 600
        await session.commit()

    # Re-running init_db must NOT overwrite customized values
    await database.init_db()
    async with sessions() as session:
        cfg = await session.get(AIConfig, 1)
        assert cfg.primary_timeout == 180
        assert cfg.fallback_timeout == 600

    await engine.dispose()


def test_timeout_resolvers_and_retry_policy_helpers():
    assert resolve_primary_timeout(None) == 60.0
    assert resolve_fallback_timeout(None) == 60.0
    assert resolve_primary_timeout(SimpleNamespace(primary_timeout=180, fallback_timeout=600)) == 180.0
    assert resolve_fallback_timeout(SimpleNamespace(primary_timeout=180, fallback_timeout=600)) == 600.0
    assert resolve_primary_timeout(SimpleNamespace(primary_timeout=None, fallback_timeout=140)) == 140.0
    assert resolve_primary_timeout(SimpleNamespace(primary_timeout=object(), fallback_timeout=95)) == 95.0
    assert resolve_primary_timeout(SimpleNamespace(primary_timeout=-5, fallback_timeout=75)) == 75.0
    assert resolve_fallback_timeout(SimpleNamespace(fallback_timeout=0)) == 60.0

    for reason in ("length", "LENGTH", "max_tokens", "MAX_TOKENS", "max_output_tokens"):
        assert is_truncated_finish_reason(reason) is True
    for reason in (None, "", "stop", "end_turn", "STOP", "completed", "content_filter", "SAFETY", "tool_calls"):
        assert is_truncated_finish_reason(reason) is False

    assert is_fallback_auto_retryable(asyncio.CancelledError()) is False
    for retryable_cls in ("timeout", "provider_5xx", "rate_limit", "empty_response", "output_budget_exhausted", "network_connection"):
        err = ai_integration.AIServiceError("err")
        err.classification = retryable_cls
        assert is_fallback_auto_retryable(err) is True, retryable_cls
    for non_retryable_cls in (
        "auth",
        "insufficient_balance_quota",
        "configuration",
        "content_policy",
        "cancelled",
        "permission",
        "forbidden_geo",
        "invalid_model_or_resource",
        "invalid_request",
        "context_limit",
        "provider_rejection",
        "application_internal",
    ):
        err = ai_integration.AIServiceError("err")
        err.classification = non_retryable_cls
        assert is_fallback_auto_retryable(err) is False, non_retryable_cls


@pytest.mark.asyncio
async def test_fallback_model_settings_channel_isolation_and_limits(runtime_db):
    assert get_generation_capabilities(PROVIDER_DEEPSEEK, "deepseek-v4-pro", "fallback").reasoning_effort == (
        REASONING_AUTO, REASONING_NONE, REASONING_LOW, REASONING_HIGH, REASONING_MAX,
    )
    assert get_generation_capabilities(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "fallback").reasoning_effort == (
        REASONING_AUTO, REASONING_NONE, REASONING_HIGH, REASONING_MAX,
    )
    assert get_generation_capabilities(PROVIDER_OPENROUTER, "~deepseek/deepseek-flash-latest", "fallback").reasoning_effort == (
        REASONING_AUTO, REASONING_NONE, REASONING_LOW, REASONING_HIGH, REASONING_MAX,
    )
    assert get_generation_capabilities(PROVIDER_OPENROUTER, "~deepseek/deepseek-pro-latest", "fallback").reasoning_effort == (
        REASONING_AUTO, REASONING_NONE, REASONING_LOW, REASONING_HIGH, REASONING_MAX,
    )
    for prov, mod in (
        (PROVIDER_OPENAI, "gpt-5.6-terra"),
        (PROVIDER_CLAUDE, "claude-sonnet-5"),
        (PROVIDER_GEMINI, "gemini-3.7-flash"),
        (PROVIDER_KIE, "gemini-3-flash"),
        (PROVIDER_PERPLEXITY, "low"),
        (PROVIDER_OPENROUTER, "openai/gpt-5.6-terra"),
    ):
        assert get_generation_capabilities(prov, mod, "fallback").reasoning_effort == ()

    # Canonical limits: OpenRouter uses verified routable endpoint max (not weakest-endpoint floor)
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-pro") == 393216
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash") == 943718
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "deepseek/deepseek-v4.1-flash") == 943718
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "~deepseek/deepseek-flash-latest") == 943718
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "~deepseek/deepseek-pro-latest") == 943718
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "qwen/qwen3-vl-235b-a22b-instruct") == 32768
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "qwen/qwen3.8-27b") == 900000
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "moonshotai/kimi-k2.6") == 235929
    assert get_chat_output_token_limit(PROVIDER_OPENROUTER, "openai/gpt-5.6-terra") == 128000
    assert get_chat_output_token_limit(PROVIDER_OPENAI, "gpt-5.6-terra") == 128000
    assert get_chat_output_token_limit(PROVIDER_CLAUDE, "claude-sonnet-5") == 128000
    assert get_chat_output_token_limit(PROVIDER_CLAUDE, "claude-haiku-4-5-20251001") == 64000
    assert get_chat_output_token_limit(PROVIDER_GEMINI, "gemini-3.7-flash") == 65536
    assert get_chat_output_token_limit(PROVIDER_DEEPSEEK, "deepseek-v4-pro", REASONING_HIGH) == 393216
    assert get_chat_output_token_limit(PROVIDER_PERPLEXITY, "low") == 128000
    assert get_chat_output_token_limit(PROVIDER_PERPLEXITY, "medium") == 128000

    assert validate_model_setting(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "max_output_tokens", 64000, channel="fallback") == 64000
    assert validate_model_setting(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-pro", "max_output_tokens", 64000, channel="fallback") == 64000
    assert validate_model_setting(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-pro", "max_output_tokens", 393216, channel="fallback") == 393216
    assert validate_model_setting(PROVIDER_OPENROUTER, "qwen/qwen3-vl-235b-a22b-instruct", "max_output_tokens", 32000, channel="fallback") == 32000
    assert validate_model_setting(PROVIDER_OPENROUTER, "moonshotai/kimi-k2.6", "max_output_tokens", 235929, channel="fallback") == 235929
    with pytest.raises(ValueError):
        validate_model_setting(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "max_output_tokens", 943719, channel="fallback")
    with pytest.raises(ValueError):
        validate_model_setting(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-pro", "max_output_tokens", 393217, channel="fallback")
    with pytest.raises(ValueError):
        validate_model_setting(PROVIDER_OPENROUTER, "qwen/qwen3-vl-235b-a22b-instruct", "max_output_tokens", 32769, channel="fallback")
    assert validate_model_setting(PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "max_output_tokens", "Авто", channel="fallback") is None

    async with runtime_db() as session:
        # 1. No prior chat row: editing fallback does NOT mutate primary (same provider+model)
        fb_row = await get_or_create_model_settings(session, PROVIDER_DEEPSEEK, "deepseek-v4-pro", "fallback")
        fb_row.max_output_tokens = 32000
        fb_row.reasoning_effort = REASONING_HIGH
        await session.commit()

        chat_res = await resolve_model_settings(session, PROVIDER_DEEPSEEK, "deepseek-v4-pro", "chat")
        fb_res = await resolve_model_settings(session, PROVIDER_DEEPSEEK, "deepseek-v4-pro", "fallback")
        assert chat_res.max_output_tokens is None and chat_res.reasoning_effort == REASONING_AUTO
        assert fb_res.max_output_tokens == 32000 and fb_res.reasoning_effort == REASONING_HIGH

        # 2. Editing primary afterwards keeps fallback row untouched
        chat_row = await get_or_create_model_settings(session, PROVIDER_DEEPSEEK, "deepseek-v4-pro", "chat")
        chat_row.max_output_tokens = 4096
        chat_row.reasoning_effort = REASONING_LOW
        await session.commit()

        assert (await resolve_model_settings(session, PROVIDER_DEEPSEEK, "deepseek-v4-pro", "fallback")).max_output_tokens == 32000
        assert (await resolve_model_settings(session, PROVIDER_DEEPSEEK, "deepseek-v4-pro", "chat")).max_output_tokens == 4096

        # 3. Existing chat row with NO fallback row yet: fallback inherits baseline without changing running bot,
        #    and first edit forks an independent fallback row
        or_chat = await get_or_create_model_settings(session, PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "chat")
        or_chat.max_output_tokens = 12000
        or_chat.reasoning_effort = REASONING_HIGH
        await session.commit()

        inherited = await resolve_model_settings(session, PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "fallback")
        assert inherited.source == "chat_fallback"
        assert inherited.max_output_tokens == 12000 and inherited.reasoning_effort == REASONING_HIGH

        or_fb = await get_or_create_model_settings(session, PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "fallback")
        or_fb.max_output_tokens = 32000
        or_fb.reasoning_effort = REASONING_MAX
        await session.commit()

        assert (await resolve_model_settings(session, PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "chat")).max_output_tokens == 12000
        assert (await resolve_model_settings(session, PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "fallback")).max_output_tokens == 32000

        # 4. Explicit Auto (None) on fallback does NOT fall back to chat row
        or_fb.max_output_tokens = None
        await session.commit()
        or_fb_auto = await resolve_model_settings(session, PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", "fallback")
        assert or_fb_auto.source == "model"
        assert or_fb_auto.max_output_tokens is None
        assert wire_max_output_tokens(or_fb_auto) is None
        assert wire_reasoning_effort(or_fb_auto) == REASONING_MAX


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
@pytest.mark.parametrize(
    ("fb_provider", "fb_model", "fb_tokens", "fb_reasoning"),
    [
        (PROVIDER_OPENAI, "gpt-5.6-terra", 12345, None),
        (PROVIDER_CLAUDE, "claude-sonnet-5", 11111, None),
        (PROVIDER_GEMINI, "gemini-3.7-flash", 10240, None),
        (PROVIDER_DEEPSEEK, "deepseek-v4-pro", 32000, REASONING_HIGH),
        (PROVIDER_KIE, "gemini-3-flash", 3500, None),
        (PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash", 64000, REASONING_MAX),
        (PROVIDER_OPENROUTER, "deepseek/deepseek-v4-pro", 64000, REASONING_HIGH),
        (PROVIDER_OPENROUTER, "deepseek/deepseek-v4-pro", 64000, None),
        (PROVIDER_OPENROUTER, "~deepseek/deepseek-flash-latest", 64000, REASONING_MAX),
        (PROVIDER_OPENROUTER, "~deepseek/deepseek-pro-latest", 64000, None),
        (PROVIDER_PERPLEXITY, "medium", 48000, None),
    ],
)
async def test_all_chat_providers_receive_separate_timeouts_and_settings(
    runtime_db, monkeypatch, platform, fb_provider, fb_model, fb_tokens, fb_reasoning
):
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = PROVIDER_DEEPSEEK
        cfg.deepseek_model = "deepseek-v4-pro"
        cfg.allow_fallback = True
        cfg.fallback_provider = fb_provider
        cfg.fallback_model = fb_model
        cfg.primary_timeout = 180
        cfg.fallback_timeout = 720
        primary_row = await get_or_create_model_settings(session, PROVIDER_DEEPSEEK, "deepseek-v4-pro", "chat")
        primary_row.max_output_tokens = 4000
        primary_row.reasoning_effort = REASONING_LOW
        fb_row = await get_or_create_model_settings(session, fb_provider, fb_model, "fallback")
        fb_row.max_output_tokens = fb_tokens
        if fb_reasoning is not None:
            fb_row.reasoning_effort = fb_reasoning
        await session.commit()

    recorded_openai_inits: list[dict] = []
    recorded_anthropic_inits: list[dict] = []
    recorded_httpx_inits: list[dict] = []
    recorded_openai_payloads: list[dict] = []
    recorded_claude_payloads: list[dict] = []
    recorded_http_posts: list[tuple[str, dict]] = []
    openai_call_idx = 0

    real_async_openai = ai_integration.AsyncOpenAI
    real_async_anthropic = ai_integration.anthropic.AsyncAnthropic
    real_async_client = httpx.AsyncClient

    class SpyAsyncOpenAI(real_async_openai):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded_openai_inits.append({"timeout": self.timeout, "kwargs": dict(kwargs)})

    class SpyAsyncAnthropic(real_async_anthropic):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded_anthropic_inits.append({"timeout": self.timeout, "kwargs": dict(kwargs)})

    class SpyAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            recorded_httpx_inits.append({"timeout": self.timeout, "kwargs": dict(kwargs)})

    async def fake_openai_create(self, **kwargs):
        nonlocal openai_call_idx
        openai_call_idx += 1
        recorded_openai_payloads.append(dict(kwargs))
        if openai_call_idx == 1:
            raise ai_integration.AIServiceError("primary down")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK fallback"), finish_reason="stop")],
            usage={"prompt_tokens": 10, "completion_tokens": 5},
        )

    async def fake_claude_create(self, **kwargs):
        recorded_claude_payloads.append(dict(kwargs))
        return SimpleNamespace(
            content=[SimpleNamespace(text="OK claude")],
            stop_reason="end_turn",
            usage={"input_tokens": 10, "output_tokens": 5},
        )

    async def fake_httpx_post(self, url, *args, **kwargs):
        payload = kwargs.get("json") or {}
        recorded_http_posts.append((str(url), payload))
        if fb_provider == PROVIDER_GEMINI:
            return httpx.Response(200, json={
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "OK gemini"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
            })
        if fb_provider == PROVIDER_OPENROUTER:
            return httpx.Response(200, json={
                "choices": [{"finish_reason": "stop", "message": {"content": "OK openrouter"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            })
        if fb_provider == PROVIDER_PERPLEXITY:
            return httpx.Response(200, json={
                "id": "resp-1",
                "status": "completed",
                "output": [{"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "OK perplexity"}]}],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            })
        if fb_provider == PROVIDER_KIE:
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "OK kie"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            })
        raise AssertionError(fb_provider)

    monkeypatch.setattr(ai_integration, "AsyncOpenAI", SpyAsyncOpenAI)
    monkeypatch.setattr(max_ai, "AsyncOpenAI", SpyAsyncOpenAI)
    monkeypatch.setattr(ai_integration.anthropic, "AsyncAnthropic", SpyAsyncAnthropic)
    monkeypatch.setattr(max_ai.anthropic, "AsyncAnthropic", SpyAsyncAnthropic)
    monkeypatch.setattr(httpx, "AsyncClient", SpyAsyncClient)
    monkeypatch.setattr("openai.resources.chat.completions.AsyncCompletions.create", fake_openai_create)
    from tests.anthropic_stream_helpers import make_stream_callable
    monkeypatch.setattr("anthropic.resources.messages.AsyncMessages.create", fake_claude_create)
    monkeypatch.setattr("anthropic.resources.messages.AsyncMessages.stream", make_stream_callable(fake_claude_create))
    monkeypatch.setattr(real_async_client, "post", fake_httpx_post)

    wait_for_timeouts: list[float] = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(coro, timeout=None, *args, **kwargs):
        wait_for_timeouts.append(float(timeout))
        return await real_wait_for(coro, timeout=timeout, *args, **kwargs)

    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)

    reply = await _run_chat(platform, "test")
    assert reply.startswith("OK ")
    assert wait_for_timeouts[:2] == [180.0, 720.0]

    # Primary DeepSeek got its own 180s timeout, max_tokens=4000, reasoning_effort=low
    assert recorded_openai_payloads[0]["max_tokens"] == 4000
    assert recorded_openai_payloads[0]["reasoning_effort"] == "low"
    primary_client_timeout = recorded_openai_inits[0]["timeout"]
    assert (primary_client_timeout.read if hasattr(primary_client_timeout, "read") else float(primary_client_timeout)) == 180.0

    # Fallback got 720s timeout (not capped at 60/120/180/600) and its own settings
    if fb_provider == PROVIDER_OPENAI:
        assert float(recorded_openai_inits[1]["timeout"]) == 720.0
        assert recorded_openai_payloads[1]["max_completion_tokens"] == 12345
    elif fb_provider == PROVIDER_DEEPSEEK:
        fb_t = recorded_openai_inits[1]["timeout"]
        assert (fb_t.read if hasattr(fb_t, "read") else float(fb_t)) == 720.0
        assert recorded_openai_payloads[1]["max_tokens"] == 32000
        assert recorded_openai_payloads[1]["reasoning_effort"] == "high"
    elif fb_provider == PROVIDER_CLAUDE:
        assert float(recorded_anthropic_inits[0]["timeout"]) == 720.0
        assert recorded_claude_payloads[0]["max_tokens"] == 11111
    elif fb_provider == PROVIDER_GEMINI:
        assert recorded_httpx_inits[-1]["timeout"].read == 720.0
        assert recorded_http_posts[0][1]["generationConfig"]["maxOutputTokens"] == 10240
    elif fb_provider == PROVIDER_KIE:
        assert recorded_httpx_inits[-1]["timeout"].read == 720.0
        kie_payload = recorded_http_posts[0][1]
        assert kie_payload.get("max_tokens") == 3500 or kie_payload.get("max_output_tokens") == 3500 or kie_payload.get("generationConfig", {}).get("maxOutputTokens") == 3500
    elif fb_provider == PROVIDER_OPENROUTER:
        assert 715.0 <= recorded_httpx_inits[-1]["timeout"].read <= 720.0
        assert recorded_http_posts[0][1]["model"] == fb_model
        assert recorded_http_posts[0][1]["max_tokens"] == fb_tokens
        if fb_reasoning is None:
            assert "reasoning" not in recorded_http_posts[0][1]
            assert "provider" not in recorded_http_posts[0][1]
        else:
            expected_effort = "xhigh" if (fb_reasoning == REASONING_MAX and fb_model in ("deepseek/deepseek-v4-flash", "deepseek/deepseek-v4-pro")) else fb_reasoning
            assert recorded_http_posts[0][1]["reasoning"]["effort"] == expected_effort
    elif fb_provider == PROVIDER_PERPLEXITY:
        assert 715.0 <= recorded_httpx_inits[-1]["timeout"].read <= 720.0
        assert recorded_http_posts[0][1]["max_output_tokens"] == 48000


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_fallback_retry_truncated_no_intermediate_data_and_exhaustion(runtime_db, monkeypatch, platform):
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = PROVIDER_DEEPSEEK
        cfg.allow_fallback = True
        cfg.fallback_provider = PROVIDER_OPENAI
        cfg.fallback_model = "gpt-5.6-terra"
        await session.commit()

    clock = [100.0]
    monkeypatch.setattr(ai_integration.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(max_ai.time, "monotonic", lambda: clock[0])

    # A. Attempt 1 truncated with DATA -> Attempt 2 succeeds with DATA -> only Attempt 2 delivered & saved
    oai_calls = 0

    async def create_seq(**kwargs):
        nonlocal oai_calls
        if kwargs.get("model") == "deepseek-v4-pro":
            clock[0] += 1.0
            err = ai_integration.AIServiceError("primary down")
            err.classification = "provider_5xx"
            raise err
        oai_calls += 1
        if oai_calls == 1:
            clock[0] += 2.0
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content=(
                        "Обрезанный черновик\n"
                        '<DATA>{"current_step":"BAD_STEP","event":"BAD_EVENT","ws":{"partial":true}}</DATA>'
                    )),
                    finish_reason="length",
                )],
                usage={"prompt_tokens": 100, "completion_tokens": 50},
            )
        clock[0] += 3.0
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=(
                    "Финальный полный ответ\n"
                    '<DATA>{"current_step":"GOOD_STEP","event":"GOOD_EVENT","ws":{"ok":true}}</DATA>'
                )),
                finish_reason="stop",
            )],
            usage={"prompt_tokens": 100, "completion_tokens": 80},
        )

    capture: dict = {}
    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=create_seq):
        reply = await _run_chat(platform, "calculate", response_capture=capture)

    assert reply == "Финальный полный ответ"
    assert oai_calls == 2
    if platform == "telegram":
        assert "BAD_STEP" not in capture["raw_response"]
        assert capture["visible_text"] == "Финальный полный ответ"

    async with runtime_db() as session:
        state = await get_conversation_automation_state(session, user_id=101, dialogue_id=1, topic_id=None)
        assert state.current_step == "GOOD_STEP"
        assert json.loads(state.metadata_json) == {"ws": {"ok": True}}
        events = list((await session.scalars(select(AutomationEvent).where(AutomationEvent.user_id == 101))).all())
        assert [e.name for e in events] == ["GOOD_EVENT"]

    logs = await _fetch_logs(runtime_db, platform)
    assert len(logs) == 3
    assert [(l.attempt_no, l.attempt_role, l.status, l.error_classification, l.finish_reason, l.latency_ms, l.completion_tokens) for l in logs] == [
        (1, "primary", "error", "provider_5xx", None, 1000, None),
        (2, "fallback", "error", "output_budget_exhausted", "length", 2000, 50),
        (3, "fallback", "success", None, "stop", 3000, 80),
    ]
    assert json.loads(logs[1].diagnostics_json)["will_retry"] is True
    assert json.loads(logs[2].diagnostics_json)["fallback_attempt"] == 2
    assert logs[0].request_group_id == logs[1].request_group_id == logs[2].request_group_id

    # B. Both fallback attempts truncated -> terminal failure, NO new DATA persisted
    async with runtime_db() as session:
        await session.execute(text("DELETE FROM ai_logs"))
        await session.commit()

    oai_calls = 0

    async def create_both_truncated(**kwargs):
        nonlocal oai_calls
        if kwargs.get("model") == "deepseek-v4-pro":
            raise ai_integration.AIServiceError("primary down")
        oai_calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='Часть\n<DATA>{"current_step":"SHOULD_NOT_SAVE","event":"EV_BAD"}</DATA>'),
                finish_reason="length",
            )],
            usage={"prompt_tokens": 100, "completion_tokens": 50},
        )

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=create_both_truncated):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)) as exc_info:
            await _run_chat(platform, "calculate 2")

    assert oai_calls == 2
    assert exc_info.value.classification == "output_budget_exhausted"
    async with runtime_db() as session:
        state = await get_conversation_automation_state(session, user_id=101, dialogue_id=1, topic_id=None)
        assert state.current_step == "GOOD_STEP"
        events = list((await session.scalars(select(AutomationEvent).where(AutomationEvent.user_id == 101))).all())
        assert [e.name for e in events] == ["GOOD_EVENT"]
    logs_b = await _fetch_logs(runtime_db, platform)
    assert len(logs_b) == 3
    assert [l.status for l in logs_b] == ["error", "error", "error"]
    assert exc_info.value.ai_log_ids == [l.id for l in logs_b]


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
@pytest.mark.parametrize("non_retryable_cls", ("auth", "insufficient_balance_quota", "configuration", "content_policy", "cancelled"))
async def test_fallback_does_not_retry_non_retryable_errors(runtime_db, monkeypatch, platform, non_retryable_cls):
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = PROVIDER_GEMINI
        cfg.allow_fallback = True
        cfg.fallback_provider = PROVIDER_OPENAI
        cfg.fallback_model = "gpt-5.6-terra"
        await session.commit()

    fb_calls = 0

    async def fail_primary(*args, **kwargs):
        raise ai_integration.AIServiceError("primary timeout")

    async def fail_fb(*args, **kwargs):
        nonlocal fb_calls
        fb_calls += 1
        err = ai_integration.AIServiceError(f"fatal {non_retryable_cls}")
        err.classification = non_retryable_cls
        raise err

    monkeypatch.setattr(ai_integration, "_call_gemini_api", fail_primary)
    monkeypatch.setattr(ai_integration, "_call_openai_api", fail_fb)
    monkeypatch.setattr(max_ai, "_call_gemini", fail_primary)
    monkeypatch.setattr(max_ai, "_call_openai", fail_fb)

    with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
        await _run_chat(platform, "hi")

    assert fb_calls == 1
    assert len(await _fetch_logs(runtime_db, platform)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
@pytest.mark.parametrize("provider", (PROVIDER_CLAUDE, PROVIDER_GEMINI, PROVIDER_PERPLEXITY))
async def test_fallback_retries_native_truncation_and_empty_responses(runtime_db, monkeypatch, platform, provider):
    model = {
        PROVIDER_CLAUDE: "claude-sonnet-5",
        PROVIDER_GEMINI: "gemini-3.7-flash",
        PROVIDER_PERPLEXITY: "fast",
    }[provider]
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = PROVIDER_DEEPSEEK
        cfg.allow_fallback = True
        cfg.fallback_provider = provider
        cfg.fallback_model = model
        await session.commit()

    async def ds_fail(**kwargs):
        raise ai_integration.AIServiceError("primary fail")

    fb_calls = 0

    async def claude_seq(**kwargs):
        nonlocal fb_calls
        fb_calls += 1
        if fb_calls == 1:
            return SimpleNamespace(content=[], stop_reason="max_tokens", usage={"input_tokens": 50, "output_tokens": 50})
        return SimpleNamespace(content=[SimpleNamespace(text="Claude OK")], stop_reason="end_turn", usage={"input_tokens": 50, "output_tokens": 20})

    async def http_seq(self, url, *args, **kwargs):
        nonlocal fb_calls
        fb_calls += 1
        if provider == PROVIDER_GEMINI:
            if fb_calls == 1:
                return httpx.Response(200, json={
                    "candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "partial"}]}}],
                    "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 50},
                })
            return httpx.Response(200, json={
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Gemini OK"}]}}],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20},
            })
        if fb_calls == 1:
            return httpx.Response(200, json={
                "id": "r1",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 50, "output_tokens": 50},
            })
        return httpx.Response(200, json={
            "id": "r2",
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Perplexity OK"}]}],
            "usage": {"input_tokens": 50, "output_tokens": 20},
        })

    from tests.anthropic_stream_helpers import patch_anthropic_messages
    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_fail), \
         patch_anthropic_messages(side_effect=claude_seq), \
         patch.object(httpx.AsyncClient, "post", http_seq):
        reply = await _run_chat(platform, "native trunc")

    assert reply.endswith("OK")
    assert fb_calls == 2
    logs = await _fetch_logs(runtime_db, platform)
    assert len(logs) == 3
    assert logs[1].status == "error" and logs[1].finish_reason in ("max_tokens", "MAX_TOKENS", "max_output_tokens")
    assert logs[2].status == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
@pytest.mark.parametrize("fb_provider,fb_model", [
    (PROVIDER_OPENROUTER, "deepseek/deepseek-v4-flash"),
    (PROVIDER_PERPLEXITY, "fast"),
])
async def test_fallback_transport_retries_never_multiply_past_two_attempts(runtime_db, platform, fb_provider, fb_model):
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = PROVIDER_DEEPSEEK
        cfg.allow_fallback = True
        cfg.fallback_provider = fb_provider
        cfg.fallback_model = fb_model
        await session.commit()

    http_calls = 0

    async def always_503(self, url, *args, **kwargs):
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(503, json={"error": {"message": "overloaded"}})

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ai_integration.AIServiceError("p fail")), \
         patch.object(httpx.AsyncClient, "post", always_503):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
            await _run_chat(platform, "bounded")

    assert http_calls == 2
    assert len(await _fetch_logs(runtime_db, platform)) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_fallback_retry_empty_timeout_ratelimit_and_openrouter_length(runtime_db, monkeypatch, platform):
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = PROVIDER_DEEPSEEK
        cfg.allow_fallback = True
        cfg.fallback_provider = PROVIDER_OPENROUTER
        cfg.fallback_model = "deepseek/deepseek-v4-flash"
        await session.commit()

    # 1. OpenRouter 503 on HTTP 1 -> finish_reason='length' on HTTP 2 -> stops at 2 HTTP calls total
    calls = 0

    async def or_503_then_len(self, url, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "length", "message": {"content": "cut"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        })

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ai_integration.AIServiceError("p")), \
         patch.object(httpx.AsyncClient, "post", or_503_then_len):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
            await _run_chat(platform, "503 then len")
    assert calls == 2

    # 2. OpenRouter empty content on call 1 -> success on call 2
    async with runtime_db() as session:
        await session.execute(text("DELETE FROM ai_logs"))
        await session.commit()
    calls = 0

    async def or_empty_then_ok(self, url, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": ""}}]})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "Recovered"}}]})

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ai_integration.AIServiceError("p")), \
         patch.object(httpx.AsyncClient, "post", or_empty_then_ok):
        assert await _run_chat(platform, "empty then ok") == "Recovered"
    assert calls == 2
    assert len(await _fetch_logs(runtime_db, platform)) == 3

    # 3. OpenRouter timeout on call 1 -> success on call 2, with single fallback-used alert
    async with runtime_db() as session:
        await session.execute(text("DELETE FROM ai_logs"))
        await session.commit()
    calls = 0

    async def or_timeout_then_ok(self, url, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "AfterTimeout"}}]})

    fb_alert = ai_integration.send_ai_fallback_used_alert if platform == "telegram" else max_ai.send_ai_fallback_used_alert
    fb_alert.reset_mock()
    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ai_integration.AIServiceError("p")), \
         patch.object(httpx.AsyncClient, "post", or_timeout_then_ok):
        assert await _run_chat(platform, "timeout then ok") == "AfterTimeout"
    assert calls == 2
    assert fb_alert.await_count == 1
    assert len(fb_alert.await_args.kwargs["ai_log_ids"]) == 3


@pytest.mark.asyncio
async def test_fallback_disabled_and_cancelled_error_not_retried(runtime_db, monkeypatch):
    # Fallback disabled
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.allow_fallback = False
        cfg.fallback_provider = PROVIDER_OPENAI
        cfg.fallback_model = "gpt-5.6-terra"
        await session.commit()

    fb_mock = AsyncMock(return_value="should not run")
    monkeypatch.setattr(ai_integration, "_call_deepseek_api", AsyncMock(side_effect=ai_integration.AIServiceError("p fail")))
    monkeypatch.setattr(ai_integration, "_call_openai_api", fb_mock)
    with pytest.raises(ai_integration.AIServiceError):
        await ai_integration.generate_response(101, "disabled")
    assert fb_mock.call_count == 0
    assert len(await _fetch_logs(runtime_db, "telegram")) == 1

    # CancelledError inside fallback propagates without retry
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.allow_fallback = True
        await session.commit()

    cancel_calls = 0

    async def fb_cancel(*args, **kwargs):
        nonlocal cancel_calls
        cancel_calls += 1
        raise asyncio.CancelledError()

    monkeypatch.setattr(ai_integration, "_call_openai_api", fb_cancel)
    with pytest.raises(asyncio.CancelledError):
        await ai_integration.generate_response(101, "cancel")
    assert cancel_calls == 1


@pytest.mark.asyncio
async def test_telegram_dispatcher_no_double_history_data_or_delivery_on_fallback_retry(runtime_db, monkeypatch):
    async with runtime_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = PROVIDER_GEMINI
        cfg.allow_fallback = True
        cfg.fallback_provider = PROVIDER_OPENAI
        cfg.fallback_model = "gpt-5.6-terra"
        await session.commit()

    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=ai_integration.AIServiceError("p down")))
    fb_calls = 0

    async def fb_openai(api_key, model, history, ctx, sys_prompt, temp, *, request_capture=None, **kwargs):
        nonlocal fb_calls
        fb_calls += 1
        if fb_calls == 1:
            if request_capture is not None:
                request_capture["finish_reason"] = "length"
                request_capture["usage"] = {"prompt_tokens": 10, "completion_tokens": 20}
            return 'Обрыв\n<DATA>{"current_step":"TRUNC","event":"EV_TRUNC"}</DATA>'
        if request_capture is not None:
            request_capture["finish_reason"] = "stop"
            request_capture["usage"] = {"prompt_tokens": 10, "completion_tokens": 30}
        return 'Готовый ответ\n<DATA>{"current_step":"FINAL","event":"EV_FINAL"}</DATA>'

    monkeypatch.setattr(ai_integration, "_call_openai_api", fb_openai)

    session = ValidatingTelegramSession()
    bot = Bot("123456:TEST_BOT_TOKEN", session=session)
    handlers.router._parent_router = None
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(handlers.router)

    update = Update(
        update_id=1,
        message=Message(
            message_id=10,
            date=datetime.now(timezone.utc),
            chat=Chat(id=101, type=ChatType.PRIVATE),
            from_user=TgUser(id=101, is_bot=False, first_name="Admin"),
            text="Привет, посчитай",
        ).as_(bot),
    )
    await dp.feed_update(bot, update)
    if 101 in handlers.user_processing_tasks:
        await handlers.user_processing_tasks[101]

    sent_texts = [c.text or "" for c in session.calls if isinstance(c, SendMessage)]
    assert any("Готовый ответ" in t for t in sent_texts)
    assert not any("Обрыв" in t for t in sent_texts)
    assert sum(1 for t in sent_texts if "Готовый ответ" in t) == 1

    async with runtime_db() as s:
        history = list((await s.scalars(select(DBMessage).where(DBMessage.user_id == 101).order_by(DBMessage.id.asc()))).all())
        assert [m.role for m in history] == ["user", "assistant"]
        assert history[1].content == "Готовый ответ"
        events = list((await s.scalars(select(AutomationEvent).where(AutomationEvent.user_id == 101))).all())
        assert [e.name for e in events] == ["EV_FINAL"]


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_telegram_admin_primary_fallback_settings_full_dispatcher_journey(runtime_db, monkeypatch):
    session = ValidatingTelegramSession()
    bot = Bot("123456:TEST_BOT_TOKEN", session=session)
    handlers.router._parent_router = None
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(handlers.router)

    admin_user = TgUser(id=101, is_bot=False, first_name="Admin")
    chat = Chat(id=101, type=ChatType.PRIVATE)
    screen_msg = Message(message_id=50, date=datetime.now(timezone.utc), chat=chat, from_user=admin_user, text="init").as_(bot)
    current_text = ""
    current_markup = None
    update_id = 0

    def _sync_screen():
        nonlocal current_text, current_markup
        edits = [c for c in session.calls if isinstance(c, EditMessageText) and c.message_id == 50]
        assert edits, session.calls
        current_text = edits[-1].text or ""
        current_markup = edits[-1].reply_markup
        return edits[-1]

    async def press(cb_data: str, *, allow_hidden: bool = False):
        nonlocal update_id
        if not allow_hidden:
            visible = {b.callback_data for b in _ai_callback_buttons(current_markup)}
            assert cb_data in visible, (cb_data, sorted(visible))
        session.calls.clear()
        update_id += 1
        cb_msg = screen_msg.model_copy(update={"text": current_text, "reply_markup": current_markup}).as_(bot)
        await _feed_callback(dp, bot, cb_msg, cb_data, update_id)
        answers = [c for c in session.calls if isinstance(c, AnswerCallbackQuery)]
        return _sync_screen(), answers

    async def send_text(value: str):
        nonlocal update_id
        session.calls.clear()
        update_id += 1
        upd = Update(
            update_id=update_id,
            message=Message(
                message_id=100 + update_id,
                date=datetime.now(timezone.utc),
                chat=chat,
                from_user=admin_user,
                text=value,
            ).as_(bot),
        )
        await dp.feed_update(bot, upd)
        sends = [c for c in session.calls if isinstance(c, SendMessage)]
        edits = [c for c in session.calls if isinstance(c, EditMessageText) and c.message_id == 50]
        if edits:
            _sync_screen()
        return sends, edits

    # 1. Open Основной чат -> check timeout -> invalid -> cancel -> save 180 -> reopen
    await press("admin_ai_keys", allow_hidden=True)
    main_chat, _ = await press("admin_ai_main_chat")
    assert "Таймаут: <b>60 сек.</b>" in main_chat.text
    prompt, _ = await press("main_chat_set_timeout")
    assert "Таймаут основной модели" in prompt.text
    sends, edits = await send_text("abc")
    assert "целое число" in sends[-1].text.lower() and not edits
    sends, edits = await send_text("4")
    assert "не меньше 5" in sends[-1].text.lower() and not edits
    main_chat, _ = await press("cancel_state_admin_ai_main_chat")
    assert "Таймаут: <b>60 сек.</b>" in main_chat.text

    await press("main_chat_set_timeout")
    sends, edits = await send_text("180")
    assert "180 сек." in sends[-1].text
    assert "Таймаут: <b>180 сек.</b>" in current_text
    await press("admin_ai_keys")
    main_chat, _ = await press("admin_ai_main_chat")
    assert "Таймаут: <b>180 сек.</b>" in main_chat.text

    # 2. Общие настройки shows both timeouts and NO ambiguous set_ai_timeout button
    await press("admin_ai_keys")
    common, _ = await press("admin_ai_common")
    assert "Таймаут (основной): <b>180 сек.</b>" in common.text
    assert "Таймаут (резерв): <b>60 сек.</b>" in common.text
    assert "set_ai_timeout" not in {b.callback_data for b in _ai_callback_buttons(common.reply_markup)}
    _, answers = await press("set_ai_timeout", allow_hidden=True)
    assert answers and answers[-1].show_alert is True

    # 3. Резерв текста: OpenAI hides Reasoning; OpenRouter deepseek-v4-flash shows Max tokens & Reasoning
    await press("admin_ai_keys")
    fb, _ = await press("admin_ai_text_fallback")
    assert "Таймаут: <b>60 сек.</b>" in fb.text
    fb_cbs = {b.callback_data for b in _ai_callback_buttons(fb.reply_markup)}
    assert "fb_set_timeout" in fb_cbs
    assert "fb_model_setting_max_tokens" not in fb_cbs

    await press("admin_ai_fallback_provider")
    fb, _ = await press("admin_ai_fallback_set_provider_OpenAI")
    fb_cbs = {b.callback_data for b in _ai_callback_buttons(fb.reply_markup)}
    assert "fb_model_setting_max_tokens" in fb_cbs
    assert "fb_model_setting_reasoning" not in fb_cbs

    await press("admin_ai_fallback_provider")
    await press("admin_ai_fallback_set_provider_OpenRouter")
    await press("admin_ai_fallback_model")
    from provider_models import build_telegram_model_callback_data
    v4_flash_cb = build_telegram_model_callback_data(PROVIDER_OPENROUTER, "fallback", "deepseek/deepseek-v4-flash")
    fb, _ = await press(v4_flash_cb)
    assert "макс. 943718" in fb.text
    assert "fb_model_setting_reasoning" in {b.callback_data for b in _ai_callback_buttons(fb.reply_markup)}

    # Fallback timeout: invalid -> cancel -> save 480
    await press("fb_set_timeout")
    sends, edits = await send_text("2")
    assert "не меньше 5" in sends[-1].text.lower() and not edits
    fb, _ = await press("cancel_state_admin_ai_text_fallback")
    assert "Таймаут: <b>60 сек.</b>" in fb.text
    await press("fb_set_timeout")
    await send_text("480")
    assert "Таймаут: <b>480 сек.</b>" in current_text

    # Fallback max_tokens: above limit -> cancel -> save 64000 -> verify reopen
    await press("fb_model_setting_max_tokens")
    sends, edits = await send_text("1000000")
    assert "943718" in sends[-1].text and not edits
    fb, _ = await press("cancel_state_admin_ai_text_fallback")
    assert "Max tokens: <b>Авто</b>" in fb.text
    await press("fb_model_setting_max_tokens")
    await send_text("64000")
    assert "Max tokens: <b>64000</b>" in current_text

    # Fallback reasoning: back -> select Max -> verify reopen -> stale token rejected after model change
    r_screen, _ = await press("fb_model_setting_reasoning")
    max_cb = next(b.callback_data for b in _ai_callback_buttons(r_screen.reply_markup) if b.text == "Max")
    assert max_cb.startswith("fb_reasoning_r_") and len(max_cb.encode("utf-8")) <= 64
    await press("admin_ai_text_fallback")
    await press("fb_model_setting_reasoning")
    fb, _ = await press(max_cb)
    assert "Reasoning: <b>Max</b>" in fb.text

    # Reset max_tokens back to Авто
    await press("fb_model_setting_max_tokens")
    await send_text("Авто")
    assert "Max tokens: <b>Авто</b>" in current_text

    # Switch fallback model to deepseek-v4-pro -> verify 393216 limit, save 64000 & old token rejected safely
    await press("admin_ai_fallback_model")
    v4_pro_cb = build_telegram_model_callback_data(PROVIDER_OPENROUTER, "fallback", "deepseek/deepseek-v4-pro")
    fb_pro, _ = await press(v4_pro_cb)
    assert "макс. 393216" in fb_pro.text
    await press("fb_model_setting_max_tokens")
    await send_text("64000")
    assert "Max tokens: <b>64000</b>" in current_text
    stale_token = f"fb_reasoning_{build_reasoning_callback_token(PROVIDER_OPENROUTER, 'deepseek/deepseek-v4-flash', 'high')}"
    session.calls.clear()
    update_id += 1
    await _feed_callback(dp, bot, screen_msg.model_copy(update={"text": current_text, "reply_markup": current_markup}).as_(bot), stale_token, update_id)
    stale_answers = [c for c in session.calls if isinstance(c, AnswerCallbackQuery)]
    assert stale_answers and stale_answers[-1].show_alert is True

    # 4. Same (provider, model) isolation: Deepseek/deepseek-v4-pro on both primary and fallback
    async with runtime_db() as s:
        p_row = await get_or_create_model_settings(s, PROVIDER_DEEPSEEK, "deepseek-v4-pro", "chat")
        p_row.max_output_tokens = 4000
        p_row.reasoning_effort = REASONING_LOW
        await s.commit()

    await press("admin_ai_fallback_provider")
    await press("admin_ai_fallback_set_provider_Deepseek")
    await press("admin_ai_fallback_model")
    await press(build_telegram_model_callback_data(PROVIDER_DEEPSEEK, "fallback", "deepseek-v4-pro"))
    await press("fb_model_setting_max_tokens")
    await send_text("32000")
    await press("fb_model_setting_reasoning")
    fb, _ = await press("fb_reasoning_Deepseek_high")
    assert "Max tokens: <b>32000</b>" in fb.text
    assert "Reasoning: <b>High</b>" in fb.text

    # Enable fallback and reopen to confirm persistence
    await press("admin_ai_fallback_toggle")
    await press("admin_ai_keys")
    fb, _ = await press("admin_ai_text_fallback")
    assert "Статус: <b>Включён</b>" in fb.text
    assert "Таймаут: <b>480 сек.</b>" in fb.text
    assert "Max tokens: <b>32000</b>" in fb.text
    assert "Reasoning: <b>High</b>" in fb.text

    # Primary model card MUST remain unchanged (4000 / Low / 180s)
    await press("admin_ai_keys")
    main_chat, _ = await press("admin_ai_main_chat")
    assert "Таймаут: <b>180 сек.</b>" in main_chat.text
    card, _ = await press("view_models_Deepseek")
    assert "Max tokens: <b>4000</b>" in card.text
    assert "Reasoning: <b>Low</b>" in card.text

    # 5. End-to-end runtime verification uses the UI-saved values
    captured_payloads: list[dict] = []
    captured_timeouts: list[float] = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(coro, timeout=None, *args, **kwargs):
        captured_timeouts.append(float(timeout))
        return await real_wait_for(coro, timeout=timeout, *args, **kwargs)

    async def ds_create(**kwargs):
        captured_payloads.append(dict(kwargs))
        if len(captured_payloads) == 1:
            raise ai_integration.AIServiceError("primary down")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Runtime OK"), finish_reason="stop")],
            usage={"prompt_tokens": 12, "completion_tokens": 6},
        )

    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)
    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_create):
        assert await ai_integration.generate_response(101, "go") == "Runtime OK"

    assert captured_timeouts == [180.0, 480.0]
    assert captured_payloads[0]["max_tokens"] == 4000 and captured_payloads[0]["reasoning_effort"] == "low"
    assert captured_payloads[1]["max_tokens"] == 32000 and captured_payloads[1]["reasoning_effort"] == "high"


@pytest.mark.asyncio
async def test_max_admin_common_main_and_fallback_show_split_timeouts(runtime_db):
    async with runtime_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.primary_timeout = 150
        cfg.fallback_timeout = 540
        cfg.fallback_provider = PROVIDER_OPENROUTER
        cfg.fallback_model = "deepseek/deepseek-v4-flash"
        await s.commit()

    sent: list[dict] = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        sent.append({"path": path, "body": json_data or {}})
        return {"message": {"body": {"mid": f"m{len(sent)}"}}}

    client = MaxApiClient(token="t", base_url="https://max.test")
    client._request = fake_request

    await max_admin_ai.show_common(client, 101)
    common_msg = sent[-1]["body"]
    assert "Таймаут (основной): <b>150 сек.</b>" in common_msg["text"]
    assert "Таймаут (резерв): <b>540 сек.</b>" in common_msg["text"]
    payloads = [btn["payload"] for row in common_msg["attachments"][0]["payload"]["buttons"] for btn in row]
    assert "admin_ai_set_timeout" not in payloads

    await max_admin_ai.show_main_chat(client, 101)
    assert "Таймаут: <b>150 сек.</b>" in sent[-1]["body"]["text"]

    await max_admin_ai.show_fallback_screen(client, 101)
    assert "Таймаут: <b>540 сек.</b>" in sent[-1]["body"]["text"]


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_max_admin_primary_and_fallback_timeout_edit_full_journey(runtime_db, monkeypatch):
    from max_messenger_bot import app as max_app_module
    from max_messenger_bot.app import MaxBotApplication

    async def _true_async(*args, **kwargs):
        return True

    async with runtime_db() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.provider = PROVIDER_DEEPSEEK
        cfg.deepseek_model = "deepseek-v4-pro"
        cfg.allow_fallback = True
        cfg.fallback_provider = PROVIDER_OPENROUTER
        cfg.fallback_model = "deepseek/deepseek-v4-pro"
        cfg.primary_timeout = 60
        cfg.fallback_timeout = 60
        await s.commit()

    monkeypatch.setattr(max_app_module.common, "is_admin", _true_async)
    monkeypatch.setattr(max_app_module.common, "ensure_user", _true_async)

    sent: list[dict] = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        sent.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": f"m{len(sent)}"}}}
        return {}

    client = MaxApiClient(token="t", base_url="https://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 0
    admin_id = 1001
    chat_id = 1001

    def _buttons(body: dict) -> list[dict]:
        return [
            btn
            for att in (body.get("attachments") or [])
            if att.get("type") == "inline_keyboard"
            for row in att.get("payload", {}).get("buttons", [])
            for btn in row
        ]

    def _last_message() -> dict:
        msgs = [c["body"] for c in sent if c["path"] == "/messages"]
        assert msgs, sent
        return msgs[-1]

    async def press(payload: str, current_body: dict | None = None) -> dict:
        nonlocal update_id
        if current_body is not None:
            visible = {b["payload"] for b in _buttons(current_body)}
            assert payload in visible, (payload, sorted(visible))
        sent.clear()
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb_{update_id}",
                "payload": payload,
                "user": {"user_id": admin_id, "name": "Admin"},
                "sender": {"user_id": admin_id, "name": "Admin"},
            },
            "message": {
                "recipient": {"chat_id": chat_id},
                "body": {"mid": f"msg_{update_id}", "text": ""},
            },
        })
        return _last_message()

    async def send_text(value: str) -> dict:
        nonlocal update_id
        sent.clear()
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": value},
                "recipient": {"chat_id": chat_id},
                "sender": {"user_id": admin_id, "name": "Admin"},
            },
        })
        return _last_message()

    # 1. Open Основной чат -> start timeout edit -> invalid inputs -> cancel -> verify cleared state
    keys = await press("admin_ai_keys")
    main_chat = await press("admin_ai_main_chat", keys)
    assert "Таймаут: <b>60 сек.</b>" in main_chat["text"]
    prompt = await press("admin_ai_set_primary_timeout", main_chat)
    assert "основной модели" in prompt["text"]
    assert "Telegram" not in prompt["text"]

    err_msg = await send_text("abc")
    assert "не меньше 5" in err_msg["text"]
    err_msg = await send_text("4")
    assert "не меньше 5" in err_msg["text"]
    main_chat = await press("admin_ai_cancel_primary_timeout", err_msg)
    assert "Основной чат" in main_chat["text"]
    assert "Таймаут: <b>60 сек.</b>" in main_chat["text"]
    assert await app.states.get(admin_id) is None

    # 2. Save primary_timeout=180 -> returns to Основной чат -> Back -> reopen confirms persistence
    prompt = await press("admin_ai_set_primary_timeout", main_chat)
    main_chat = await send_text("180")
    assert "Основной чат" in main_chat["text"]
    assert "Таймаут: <b>180 сек.</b>" in main_chat["text"]
    assert await app.states.get(admin_id) is None
    keys = await press("admin_ai_keys", main_chat)
    main_chat = await press("admin_ai_main_chat", keys)
    assert "Таймаут: <b>180 сек.</b>" in main_chat["text"]

    # 3. Open Резерв текста -> invalid -> cancel -> save 540 -> returns to Резерв текста -> Back -> reopen
    keys = await press("admin_ai_keys", main_chat)
    fb_screen = await press("admin_ai_text_fallback", keys)
    assert "Таймаут: <b>60 сек.</b>" in fb_screen["text"]
    fb_prompt = await press("admin_ai_set_fallback_timeout", fb_screen)
    assert "резервной модели" in fb_prompt["text"]
    fb_err = await send_text("2")
    assert "не меньше 5" in fb_err["text"]
    fb_screen = await press("admin_ai_cancel_fallback_timeout", fb_err)
    assert "Резерв текста" in fb_screen["text"]
    assert "Таймаут: <b>60 сек.</b>" in fb_screen["text"]
    assert await app.states.get(admin_id) is None

    await press("admin_ai_set_fallback_timeout", fb_screen)
    fb_screen = await send_text("540")
    assert "Резерв текста" in fb_screen["text"]
    assert "Таймаут: <b>540 сек.</b>" in fb_screen["text"]
    keys = await press("admin_ai_keys", fb_screen)
    fb_screen = await press("admin_ai_text_fallback", keys)
    assert "Таймаут: <b>540 сек.</b>" in fb_screen["text"]

    # 4. Общие настройки shows both, has no ambiguous button; legacy callback does NOT point to Telegram
    keys = await press("admin_ai_keys", fb_screen)
    common_screen = await press("admin_ai_common", keys)
    assert "Таймаут (основной): <b>180 сек.</b>" in common_screen["text"]
    assert "Таймаут (резерв): <b>540 сек.</b>" in common_screen["text"]
    assert "admin_ai_set_timeout" not in {b["payload"] for b in _buttons(common_screen)}

    common_after_legacy = await press("admin_ai_set_timeout")
    all_texts = " ".join(c["body"].get("text", "") for c in sent if c["path"] == "/messages")
    assert "Telegram" not in all_texts and "телеграм" not in all_texts.lower()
    assert "Общие настройки" in common_after_legacy["text"]

    # 5. Non-admin cannot mutate timeouts
    async def _false_async(*args, **kwargs):
        return False

    monkeypatch.setattr(max_app_module.common, "is_admin", _false_async)
    update_id += 1
    await app.handle_update({
        "update_type": "message_callback",
        "update_id": update_id,
        "callback": {
            "callback_id": f"cb_{update_id}",
            "payload": "admin_ai_set_primary_timeout",
            "user": {"user_id": 9999, "name": "User"},
            "sender": {"user_id": 9999, "name": "User"},
        },
        "message": {"recipient": {"chat_id": 9999}, "body": {"mid": "m_na", "text": ""}},
    })
    assert await app.states.get(9999) is None

    async with runtime_db() as s:
        cfg = await s.get(AIConfig, 1)
        assert cfg.primary_timeout == 180
        assert cfg.fallback_timeout == 540

    # 6. Runtime verification in MAX uses the UI-saved 180.0s / 540.0s timeouts on wait_for and clients
    wait_for_timeouts: list[float] = []
    real_wait_for = asyncio.wait_for

    async def spy_wait_for(coro, timeout=None, *args, **kwargs):
        wait_for_timeouts.append(float(timeout))
        return await real_wait_for(coro, timeout=timeout, *args, **kwargs)

    real_async_openai = max_ai.AsyncOpenAI
    real_async_client = httpx.AsyncClient
    openai_timeouts: list[float] = []
    httpx_timeouts: list[float] = []

    class SpyOpenAI(real_async_openai):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            openai_timeouts.append(self.timeout.read if hasattr(self.timeout, "read") else float(self.timeout))

    class SpyHttpx(real_async_client):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            httpx_timeouts.append(self.timeout.read if hasattr(self.timeout, "read") else float(self.timeout))

    async def ds_fail(self, **kwargs):
        raise max_ai.AIServiceError("primary down")

    async def or_ok(self, url, *args, **kwargs):
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "MAX OK"}}]})

    monkeypatch.setattr(asyncio, "wait_for", spy_wait_for)
    monkeypatch.setattr(max_ai, "AsyncOpenAI", SpyOpenAI)
    monkeypatch.setattr(httpx, "AsyncClient", SpyHttpx)
    with patch("openai.resources.chat.completions.AsyncCompletions.create", ds_fail), \
         patch.object(real_async_client, "post", or_ok):
        assert await max_ai.get_ai_response(101, "check max timeouts") == "MAX OK"

    assert wait_for_timeouts[:2] == [180.0, 540.0]
    assert openai_timeouts[0] == 180.0
    assert 535.0 <= httpx_timeouts[-1] <= 540.0
