from __future__ import annotations

import asyncio
import io
import json
import os
import zipfile
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

os.environ.setdefault("BOT_TOKEN", "123456:TEST_BOT_TOKEN")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

import httpx
import pytest
import pytest_asyncio
from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.enums import ChatType
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import AnswerCallbackQuery, EditMessageText, SendDocument, SendMessage
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    Chat,
    Document,
    Message,
    Update,
    User as TgUser,
)
from openai import RateLimitError
from openai.types.chat import ChatCompletion
from openai.types.completion_usage import CompletionUsage
from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import ai_integration
import database
import handlers
import max_messenger_bot.ai as max_ai
import max_messenger_bot.services.admin_ai_logs as max_admin_ai_logs
import provider_adapters
from ai_log_context import (
    ai_log_usage_manifest_fields,
    build_ai_attempt_txt_file,
    extract_provider_usage,
    extract_usage_token_counts,
    parse_ai_log_usage,
    record_ai_attempt_log,
    sanitize_provider_usage,
)
from database import AIConfig, AILog, Base, BotGeneralConfig, SubscriptionConfig, Topic, User
from max_messenger_bot.app import MaxBotApplication
from max_messenger_bot.models import IncomingCallback, MAX_ID_OFFSET, Sender
from max_messenger_bot.storage import StorageBase
from vision_reliability import VisionExecutionContext

DEEPSEEK_SECRET = "sk-deepseek-live-secret-99998888"
OPENROUTER_SECRET = "sk-or-v1-live-secret-77776666"
HIDDEN_REASONING = "INTERNAL_CHAIN_OF_THOUGHT_MUST_NOT_LEAK"


def _make_deepseek_completion(
    *,
    content: str | None = "Ответ DeepSeek",
    finish_reason: str | None = "stop",
    usage: dict | None = None,
    model: str = "deepseek-v4-flash",
    reasoning_content: str | None = None,
) -> ChatCompletion:
    message: dict = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    payload: dict = {
        "id": "chatcmpl-ds-1",
        "object": "chat.completion",
        "created": 1734200000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
    }
    if usage is not None:
        payload["usage"] = usage
    return ChatCompletion.model_validate(payload)


def _realistic_deepseek_usage() -> dict:
    return {
        "prompt_tokens": 4200,
        "completion_tokens": 1150,
        "total_tokens": 5350,
        "prompt_tokens_details": {"cached_tokens": 3072},
        "prompt_cache_hit_tokens": 3072,
        "prompt_cache_miss_tokens": 1128,
        "completion_tokens_details": {"reasoning_tokens": 820},
    }


def _realistic_openrouter_usage(*, with_hidden_and_secret: bool = False) -> dict:
    usage: dict = {
        "prompt_tokens": 5100,
        "completion_tokens": 900,
        "total_tokens": 6000,
        "cost": 0.00245,
        "is_byok": False,
        "prompt_tokens_details": {
            "cached_tokens": 2048,
            "cache_write_tokens": 0,
            "audio_tokens": 0,
        },
        "completion_tokens_details": {
            "reasoning_tokens": 610,
            "image_tokens": 0,
        },
        "cost_details": {
            "upstream_inference_cost": 0.0024,
            "upstream_inference_prompt_cost": 0.0009,
            "upstream_inference_completions_cost": 0.0015,
        },
    }
    if with_hidden_and_secret:
        usage["reasoning"] = HIDDEN_REASONING
        usage["reasoning_details"] = {"text": HIDDEN_REASONING}
        usage["thinking"] = HIDDEN_REASONING
        usage["api_key"] = OPENROUTER_SECRET
        usage["debug_note"] = f"Bearer {OPENROUTER_SECRET}"
    return usage


class ValidatingTelegramDocSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[object] = []

    async def close(self) -> None:
        return None

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if isinstance(method, SendDocument):
            assert isinstance(method.document, BufferedInputFile)
            SendDocument.model_validate({
                "chat_id": method.chat_id,
                "document": method.document,
                "caption": method.caption,
                "parse_mode": method.parse_mode,
            })
            return Message(
                message_id=len(self.calls),
                date=datetime.now(timezone.utc),
                chat=Chat(id=method.chat_id, type=ChatType.PRIVATE),
                document=Document(
                    file_id=f"doc-{len(self.calls)}",
                    file_unique_id=f"uniq-{len(self.calls)}",
                    file_name=method.document.filename,
                ),
                caption=method.caption,
            ).as_(bot)
        type(method).model_validate(method.model_dump())
        if isinstance(method, SendMessage):
            return Message(
                message_id=len(self.calls),
                date=datetime.now(timezone.utc),
                chat=Chat(id=method.chat_id, type=ChatType.PRIVATE),
                text=method.text or "",
                reply_markup=method.reply_markup,
            ).as_(bot)
        if isinstance(method, EditMessageText):
            return Message(
                message_id=method.message_id or 10,
                date=datetime.now(timezone.utc),
                chat=Chat(id=method.chat_id or 999, type=ChatType.PRIVATE),
                text=method.text or "",
                reply_markup=method.reply_markup,
            ).as_(bot)
        if isinstance(method, AnswerCallbackQuery):
            return True
        return True

    async def stream_content(self, *args, **kwargs):
        if False:
            yield b""


@pytest_asyncio.fixture
async def telemetry_db(monkeypatch):
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(StorageBase.metadata.create_all)

    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)
    monkeypatch.setattr(ai_integration, "async_session_maker", sessions)
    monkeypatch.setattr(max_ai, "async_session_maker", sessions)
    monkeypatch.setattr(handlers, "async_session_maker", sessions)
    monkeypatch.setattr(max_admin_ai_logs, "async_session_maker", sessions)
    monkeypatch.delenv("OPENROUTER_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("DEEPSEEK_PROXY", raising=False)
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)

    async with sessions() as session:
        session.add_all([
            Topic(id=1, name="Two-Limbs", is_active=True, system_prompt="Системный промпт темы."),
            User(
                id=101,
                first_name="Alice",
                username="alice_tg",
                name="Алиса",
                current_dialogue_id=1,
                current_topic_id=1,
                metadata_json="{}",
            ),
            User(
                id=102,
                first_name="Bob",
                username="bob_tg",
                name="Боб",
                current_dialogue_id=1,
                metadata_json="{}",
            ),
            User(
                id=MAX_ID_OFFSET + 505,
                first_name="MaxClient",
                username="max_client",
                name="МаксКлиент",
                current_dialogue_id=1,
                current_topic_id=1,
                metadata_json="{}",
            ),
            User(id=900, first_name="Admin", username="admin_tg", name="Админ", is_admin=True),
            User(id=901, first_name="Guest", username="guest_tg", name="Гость", is_admin=False),
            AIConfig(
                id=1,
                provider="DeepSeek",
                deepseek_api_key=DEEPSEEK_SECRET,
                deepseek_model="deepseek-v4-flash",
                openrouter_api_key=OPENROUTER_SECRET,
                openrouter_model="deepseek/deepseek-v4-flash",
                allow_fallback=False,
                fallback_provider="OpenRouter",
                fallback_model="deepseek/deepseek-v4-flash",
                fallback_timeout=60,
                system_prompt="Базовый промпт.",
                shared_prompt_block="",
                use_proxy=False,
            ),
            SubscriptionConfig(id=1, subscriptions_enabled=False),
            BotGeneralConfig(id=1, profile_collect_name=False, profile_collect_gender=False, profile_collect_age=False),
        ])
        await session.commit()

    yield sessions
    await engine.dispose()


def _assert_no_secrets_or_hidden(*values: str | None) -> None:
    for val in values:
        if not val:
            continue
        assert DEEPSEEK_SECRET not in val
        assert OPENROUTER_SECRET not in val
        assert HIDDEN_REASONING not in val


def _assert_html_balanced(text_val: str) -> None:
    assert text_val.count("<b>") == text_val.count("</b>")
    assert text_val.count("<code>") == text_val.count("</code>")
    assert "<script>" not in text_val


def _button_callbacks(markup) -> list[str]:
    if not markup:
        return []
    return [btn.callback_data for row in markup.inline_keyboard for btn in row if btn.callback_data]


def test_usage_extraction_preserves_provider_formats_and_zero_vs_missing():
    ds_usage_obj = CompletionUsage.model_validate(_realistic_deepseek_usage())
    sanitized_ds = sanitize_provider_usage(ds_usage_obj)
    assert sanitized_ds is not None
    assert sanitized_ds["prompt_cache_hit_tokens"] == 3072
    assert sanitized_ds["prompt_cache_miss_tokens"] == 1128
    assert sanitized_ds["prompt_tokens_details"] == {"cached_tokens": 3072}
    assert sanitized_ds["completion_tokens_details"] == {"reasoning_tokens": 820}
    assert "accepted_prediction_tokens" not in sanitized_ds["completion_tokens_details"]
    assert extract_usage_token_counts(sanitized_ds) == {
        "prompt_tokens": 4200,
        "cached_tokens": 3072,
        "completion_tokens": 1150,
        "reasoning_tokens": 820,
    }

    # DeepSeek fallback to prompt_cache_hit_tokens when prompt_tokens_details is absent
    ds_hit_only = sanitize_provider_usage({
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "prompt_cache_hit_tokens": 512,
        "prompt_cache_miss_tokens": 488,
    })
    assert extract_usage_token_counts(ds_hit_only) == {
        "prompt_tokens": 1000,
        "cached_tokens": 512,
        "completion_tokens": 200,
        "reasoning_tokens": None,
    }

    # OpenRouter full usage with cost_details + scrubbing of hidden reasoning traces and secrets
    or_sanitized = sanitize_provider_usage(_realistic_openrouter_usage(with_hidden_and_secret=True))
    assert or_sanitized is not None
    assert or_sanitized["cost"] == 0.00245
    assert or_sanitized["is_byok"] is False
    assert or_sanitized["cost_details"]["upstream_inference_cost"] == 0.0024
    assert "reasoning" not in or_sanitized
    assert "reasoning_details" not in or_sanitized
    assert "thinking" not in or_sanitized
    assert or_sanitized["api_key"] == "[REDACTED]"
    assert OPENROUTER_SECRET not in json.dumps(or_sanitized)
    assert HIDDEN_REASONING not in json.dumps(or_sanitized)
    assert extract_usage_token_counts(or_sanitized) == {
        "prompt_tokens": 5100,
        "cached_tokens": 2048,
        "completion_tokens": 900,
        "reasoning_tokens": 610,
    }

    # Explicit zeros are preserved as 0 (not None)
    zeros = sanitize_provider_usage({
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    })
    assert extract_usage_token_counts(zeros) == {
        "prompt_tokens": 0,
        "cached_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
    }

    # Explicit null preserved in usage_json, extracted as None
    explicit_null = CompletionUsage.model_validate({
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "total_tokens": 30,
        "prompt_tokens_details": {"cached_tokens": None},
    })
    sanitized_null = sanitize_provider_usage(explicit_null)
    assert sanitized_null == {
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "total_tokens": 30,
        "prompt_tokens_details": {"cached_tokens": None},
    }
    assert extract_usage_token_counts(sanitized_null)["cached_tokens"] is None

    # Partial, empty, None, and booleans never become 0
    assert extract_usage_token_counts(sanitize_provider_usage({"prompt_tokens": 100})) == {
        "prompt_tokens": 100,
        "cached_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
    }
    assert extract_usage_token_counts(sanitize_provider_usage({"total_tokens": 50})) == {
        "prompt_tokens": None,
        "cached_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
    }
    assert sanitize_provider_usage({}) is None
    assert sanitize_provider_usage(None) is None
    assert extract_usage_token_counts(None) == {
        "prompt_tokens": None,
        "cached_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
    }
    assert extract_usage_token_counts({"prompt_tokens": True, "completion_tokens": False}) == {
        "prompt_tokens": None,
        "cached_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
    }

    # extract_provider_usage handles mapping, SDK object, SimpleNamespace partial usage, and None
    assert extract_provider_usage({"usage": {"prompt_tokens": 7}}) == {"prompt_tokens": 7}
    assert extract_provider_usage(SimpleNamespace(usage=SimpleNamespace(prompt_tokens=15, prompt_cache_hit_tokens=5))) == {
        "prompt_tokens": 15,
        "prompt_cache_hit_tokens": 5,
    }
    assert extract_provider_usage(SimpleNamespace(usage=None)) is None
    assert extract_provider_usage(None) is None


@pytest.mark.asyncio
async def test_init_db_adds_usage_columns_and_preserves_legacy_ai_logs(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy-ai-logs-usage.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)
    monkeypatch.setattr(handlers, "async_session_maker", sessions)

    new_cols = ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "usage_json")
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
            for col in new_cols:
                await conn.execute(text(f"ALTER TABLE ai_logs DROP COLUMN {col}"))
            await conn.execute(
                text(
                    "INSERT INTO ai_logs (id, user_id, request_type, provider, model, raw_response, latency_ms, created_at, status, attempt_no, attempt_role) "
                    "VALUES (55, NULL, 'chat', 'DeepSeek', 'deepseek-v4-flash', 'legacy reply', 950, '2026-09-01 10:00:00', 'success', 1, 'primary')"
                )
            )

        await database.init_db()

        async with engine.connect() as conn:
            cols = await conn.run_sync(lambda sc: {c["name"]: c for c in inspect(sc).get_columns("ai_logs")})
        for col in new_cols:
            assert col in cols
            assert cols[col]["nullable"] is True

        async with sessions() as session:
            legacy = await session.get(AILog, 55)
        assert legacy is not None
        assert legacy.raw_response == "legacy reply"
        assert legacy.prompt_tokens is None
        assert legacy.cached_tokens is None
        assert legacy.completion_tokens is None
        assert legacy.reasoning_tokens is None
        assert legacy.usage_json is None
        assert parse_ai_log_usage(legacy) is None
        assert ai_log_usage_manifest_fields(legacy) == {
            "finish_reason": None,
            "prompt_tokens": None,
            "cached_tokens": None,
            "completion_tokens": None,
            "reasoning_tokens": None,
            "usage": None,
        }

        txt = build_ai_attempt_txt_file(legacy)
        assert "Finish Reason: не зафиксирован" in txt
        assert "Usage: не зафиксировано" in txt

        event = SimpleNamespace(answer=AsyncMock())
        await handlers.show_ai_log_detail(event, 55)
        tg_text = event.answer.await_args.args[0]
        assert "Finish reason:</b> <code>не зафиксирован</code>" in tg_text
        assert "Токены:</b> <code>не зафиксировано</code>" in tg_text

        max_text = max_admin_ai_logs._format_bounded_detail_text(legacy, None)
        assert "Finish reason:</b> <code>не зафиксирован</code>" in max_text
        assert "Токены:</b> <code>не зафиксировано</code>" in max_text
    finally:
        await engine.dispose()


async def _run_chat(platform: str, prompt: str) -> str:
    if platform == "telegram":
        return await ai_integration.generate_response(101, prompt)
    return await max_ai.get_ai_response(MAX_ID_OFFSET + 505, prompt)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_deepseek_direct_success_persists_full_usage_and_finish_reason(telemetry_db, monkeypatch, platform):
    clock = [100.0]

    async def fake_create(**kwargs):
        clock[0] += 1.75
        return _make_deepseek_completion(
            content="Глубокий ответ DeepSeek",
            finish_reason="stop",
            usage=_realistic_deepseek_usage(),
            reasoning_content=HIDDEN_REASONING,
        )

    monkeypatch.setattr(ai_integration.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(max_ai.time, "monotonic", lambda: clock[0])

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=fake_create):
        reply = await _run_chat(platform, "Рассчитай Two-Limbs")

    assert reply == "Глубокий ответ DeepSeek"
    async with telemetry_db() as session:
        logs = (await session.scalars(select(AILog).where(AILog.platform == platform).order_by(AILog.id.asc()))).all()
    assert len(logs) == 1
    row = logs[0]
    assert row.status == "success"
    assert row.attempt_no == 1
    assert row.attempt_role == "primary"
    assert row.provider == "DeepSeek"
    assert row.model == "deepseek-v4-flash"
    assert row.http_status == 200
    assert row.finish_reason == "stop"
    assert row.latency_ms == 1750
    assert row.prompt_tokens == 4200
    assert row.cached_tokens == 3072
    assert row.completion_tokens == 1150
    assert row.reasoning_tokens == 820
    assert json.loads(row.usage_json) == _realistic_deepseek_usage()
    _assert_no_secrets_or_hidden(row.request_payload, row.usage_json, row.diagnostics_json, row.raw_response, row.clean_text)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_openrouter_direct_success_persists_full_usage_and_scrubs_traces(telemetry_db, monkeypatch, platform):
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "OpenRouter"
        cfg.openrouter_model = "deepseek/deepseek-v4-flash"
        await session.commit()

    clock = [200.0]

    async def fake_post(self, url, *args, **kwargs):
        clock[0] += 3.25
        return httpx.Response(
            200,
            headers={"x-request-id": "or-req-77"},
            json={
                "id": "gen-77",
                "model": "deepseek/deepseek-v4-flash",
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "content": "Ответ OpenRouter",
                        "reasoning": HIDDEN_REASONING,
                        "reasoning_details": [{"text": HIDDEN_REASONING}],
                    },
                }],
                "usage": _realistic_openrouter_usage(with_hidden_and_secret=True),
            },
        )

    monkeypatch.setattr(ai_integration.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(max_ai.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(provider_adapters.time, "monotonic", lambda: clock[0])

    with patch.object(httpx.AsyncClient, "post", fake_post):
        reply = await _run_chat(platform, "Проверка OpenRouter")

    assert reply == "Ответ OpenRouter"
    async with telemetry_db() as session:
        logs = (await session.scalars(select(AILog).where(AILog.platform == platform).order_by(AILog.id.asc()))).all()
    assert len(logs) == 1
    row = logs[0]
    assert row.status == "success"
    assert row.provider == "OpenRouter"
    assert row.model == "deepseek/deepseek-v4-flash"
    assert row.http_status == 200
    assert row.finish_reason == "stop"
    assert row.latency_ms == 3250
    assert row.prompt_tokens == 5100
    assert row.cached_tokens == 2048
    assert row.completion_tokens == 900
    assert row.reasoning_tokens == 610
    parsed_usage = json.loads(row.usage_json)
    assert parsed_usage["cost"] == 0.00245
    assert parsed_usage["cost_details"]["upstream_inference_completions_cost"] == 0.0015
    assert "reasoning" not in parsed_usage
    assert "reasoning_details" not in parsed_usage
    assert parsed_usage["api_key"] == "[REDACTED]"
    _assert_no_secrets_or_hidden(
        row.request_payload,
        row.usage_json,
        row.diagnostics_json,
        row.provider_response_payload,
        row.raw_response,
        row.clean_text,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_finish_reason_length_partial_and_empty_for_both_providers(telemetry_db, platform):
    # A. DeepSeek length with partial visible content -> success, finish_reason='length'
    async def ds_partial(**kwargs):
        return _make_deepseek_completion(
            content="Частичный ответ",
            finish_reason="length",
            usage=_realistic_deepseek_usage(),
        )

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_partial):
        assert await _run_chat(platform, "ds partial") == "Частичный ответ"

    # B. DeepSeek length with empty visible content -> error output_budget_exhausted, usage preserved
    async def ds_empty_len(**kwargs):
        return _make_deepseek_completion(
            content="",
            finish_reason="length",
            usage={
                "prompt_tokens": 3000,
                "completion_tokens": 8192,
                "total_tokens": 11192,
                "completion_tokens_details": {"reasoning_tokens": 8192},
            },
        )

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_empty_len):
        with pytest.raises(Exception):
            await _run_chat(platform, "ds empty len")

    # C. OpenRouter length with partial visible content -> success
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "OpenRouter"
        await session.commit()

    async def or_partial(self, url, *args, **kwargs):
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": "OR partial"}}],
                "usage": {"prompt_tokens": 1100, "completion_tokens": 4096, "completion_tokens_details": {"reasoning_tokens": 3000}},
            },
        )

    with patch.object(httpx.AsyncClient, "post", or_partial):
        assert await _run_chat(platform, "or partial") == "OR partial"

    # D. OpenRouter length with empty visible content -> error output_budget_exhausted
    async def or_empty_len(self, url, *args, **kwargs):
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "length", "message": {"content": None, "reasoning": HIDDEN_REASONING}}],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 4096,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": 4096},
                    "reasoning": HIDDEN_REASONING,
                },
            },
        )

    with patch.object(httpx.AsyncClient, "post", or_empty_len):
        with pytest.raises(Exception):
            await _run_chat(platform, "or empty len")

    async with telemetry_db() as session:
        logs = (await session.scalars(select(AILog).where(AILog.platform == platform).order_by(AILog.id.asc()))).all()
    assert len(logs) == 4
    r_ds_ok, r_ds_err, r_or_ok, r_or_err = logs

    assert (r_ds_ok.status, r_ds_ok.finish_reason, r_ds_ok.reasoning_tokens) == ("success", "length", 820)
    assert (r_ds_err.status, r_ds_err.error_classification, r_ds_err.finish_reason, r_ds_err.http_status, r_ds_err.reasoning_tokens, r_ds_err.cached_tokens) == (
        "error", "output_budget_exhausted", "length", 200, 8192, None,
    )
    assert (r_or_ok.status, r_or_ok.finish_reason, r_or_ok.completion_tokens, r_or_ok.reasoning_tokens) == (
        "success", "length", 4096, 3000,
    )
    assert (r_or_err.status, r_or_err.error_classification, r_or_err.finish_reason, r_or_err.http_status, r_or_err.cached_tokens, r_or_err.reasoning_tokens) == (
        "error", "output_budget_exhausted", "length", 200, 0, 4096,
    )
    _assert_no_secrets_or_hidden(r_or_err.usage_json, r_or_err.diagnostics_json, r_or_err.provider_response_payload)


@pytest.mark.asyncio
async def test_empty_responses_preserve_usage_and_finish_reason(telemetry_db):
    async def ds_empty(**kwargs):
        return _make_deepseek_completion(
            content="   ",
            finish_reason="stop",
            usage={"prompt_tokens": 300, "completion_tokens": 1, "total_tokens": 301},
        )

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_empty):
        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.generate_response(101, "ds empty")

    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "OpenRouter"
        await session.commit()

    async def or_no_choices(self, url, *args, **kwargs):
        return httpx.Response(200, json={"choices": [], "usage": {"prompt_tokens": 250, "completion_tokens": 0, "total_tokens": 250}})

    with patch.object(httpx.AsyncClient, "post", or_no_choices):
        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.generate_response(101, "or no choices")

    async def or_empty_text(self, url, *args, **kwargs):
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "", "reasoning": HIDDEN_REASONING}}],
                "usage": {"prompt_tokens": 260, "completion_tokens": 0},
            },
        )

    with patch.object(httpx.AsyncClient, "post", or_empty_text):
        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.generate_response(101, "or empty text")

    async with telemetry_db() as session:
        r1, r2, r3 = (await session.scalars(select(AILog).order_by(AILog.id.asc()))).all()
    assert (r1.error_classification, r1.finish_reason, r1.prompt_tokens, r1.completion_tokens, r1.cached_tokens, r1.reasoning_tokens) == (
        "empty_response", "stop", 300, 1, None, None,
    )
    assert (r2.error_classification, r2.http_status, r2.finish_reason, r2.prompt_tokens, r2.completion_tokens, r2.cached_tokens) == (
        "empty_response", 200, None, 250, 0, None,
    )
    assert (r3.error_classification, r3.http_status, r3.finish_reason, r3.prompt_tokens, r3.completion_tokens, r3.reasoning_tokens) == (
        "empty_response", 200, "stop", 260, 0, None,
    )
    _assert_no_secrets_or_hidden(r3.usage_json, r3.provider_response_payload, r3.diagnostics_json)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_primary_deepseek_fallback_openrouter_and_internal_retries_record_separate_attempts(
    telemetry_db, monkeypatch, platform
):
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "DeepSeek"
        cfg.allow_fallback = True
        cfg.fallback_provider = "OpenRouter"
        cfg.fallback_model = "deepseek/deepseek-v4-flash"
        await session.commit()

    clock = [500.0]
    or_calls = 0

    async def ds_fail(**kwargs):
        clock[0] += 12.5
        return _make_deepseek_completion(
            content="",
            finish_reason="length",
            usage={
                "prompt_tokens": 4000,
                "completion_tokens": 8000,
                "total_tokens": 12000,
                "prompt_cache_hit_tokens": 2000,
                "completion_tokens_details": {"reasoning_tokens": 8000},
            },
        )

    async def or_retry_then_ok(self, url, *args, **kwargs):
        nonlocal or_calls
        or_calls += 1
        if or_calls == 1:
            clock[0] += 0.75
            return httpx.Response(
                503,
                json={"error": {"code": 503, "message": "upstream overloaded"}, "usage": {"prompt_tokens": 100}},
            )
        clock[0] += 2.25
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "Резервный ответ после повтора"}}],
                "usage": _realistic_openrouter_usage(),
            },
        )

    async def fake_sleep(delay):
        clock[0] += float(delay)

    monkeypatch.setattr(ai_integration.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(max_ai.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(provider_adapters.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(provider_adapters.asyncio, "sleep", fake_sleep)

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_fail), \
         patch.object(httpx.AsyncClient, "post", or_retry_then_ok):
        reply = await _run_chat(platform, "Сложный расчёт")

    assert reply == "Резервный ответ после повтора"
    assert or_calls == 2

    async with telemetry_db() as session:
        logs = (await session.scalars(select(AILog).where(AILog.platform == platform).order_by(AILog.attempt_no.asc()))).all()
    assert len(logs) == 3
    a1, a2, a3 = logs
    assert a1.request_group_id == a2.request_group_id == a3.request_group_id

    # Attempt 1: DeepSeek primary error
    assert (a1.attempt_no, a1.attempt_role, a1.status, a1.provider, a1.model, a1.latency_ms, a1.finish_reason) == (
        1, "primary", "error", "DeepSeek", "deepseek-v4-flash", 12500, "length",
    )
    assert (a1.prompt_tokens, a1.cached_tokens, a1.completion_tokens, a1.reasoning_tokens) == (4000, 2000, 8000, 8000)

    # Attempt 2: OpenRouter fallback HTTP attempt 1 (503 -> retried)
    assert (a2.attempt_no, a2.attempt_role, a2.status, a2.provider, a2.model, a2.http_status, a2.latency_ms) == (
        2, "fallback", "error", "OpenRouter", "deepseek/deepseek-v4-flash", 503, 750,
    )
    assert (a2.prompt_tokens, a2.completion_tokens) == (100, None)
    a2_diag = json.loads(a2.diagnostics_json)
    assert a2_diag["will_retry"] is True
    assert a2_diag["http_attempt"] == 1
    assert "_retry_attempts" not in (a2.request_payload or "")

    # Attempt 3: OpenRouter fallback HTTP attempt 2 (200 success, independent latency 2250ms, NOT summed!)
    assert (a3.attempt_no, a3.attempt_role, a3.status, a3.provider, a3.model, a3.http_status, a3.latency_ms, a3.finish_reason) == (
        3, "fallback", "success", "OpenRouter", "deepseek/deepseek-v4-flash", 200, 2250, "stop",
    )
    assert (a3.prompt_tokens, a3.cached_tokens, a3.completion_tokens, a3.reasoning_tokens) == (5100, 2048, 900, 610)
    a3_diag = json.loads(a3.diagnostics_json)
    assert a3_diag["http_attempt"] == 2
    assert "_retry_attempts" not in (a3.request_payload or "")


@pytest.mark.asyncio
async def test_timeout_and_network_errors_and_wait_for_cancel_preserve_attempts_and_null_usage(telemetry_db, monkeypatch):
    # 1. DeepSeek timeout
    clock = [1000.0]

    async def ds_timeout(**kwargs):
        clock[0] += 2.0
        raise asyncio.TimeoutError("ds timed out")

    monkeypatch.setattr(ai_integration.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(provider_adapters.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(provider_adapters.asyncio, "sleep", AsyncMock())

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_timeout):
        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.generate_response(101, "timeout test")

    # 2. DeepSeek HTTP 429
    async def ds_429(**kwargs):
        clock[0] += 0.25
        req = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
        resp = httpx.Response(429, request=req, json={"error": {"message": "rate limit reached", "type": "rate_limit_error"}})
        raise RateLimitError("rate limit reached", response=resp, body={"error": {"message": "rate limit reached"}})

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_429):
        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.generate_response(101, "429 test")

    # 3. OpenRouter timeout -> network error retry (2 rows, both in ai_log_ids)
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "OpenRouter"
        cfg.allow_fallback = False
        await session.commit()

    calls = 0

    async def or_timeout_then_net(self, url, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            clock[0] += 0.75
            raise httpx.ReadTimeout("read timeout")
        clock[0] += 0.5
        raise httpx.ConnectError("connection reset")

    with patch.object(httpx.AsyncClient, "post", or_timeout_then_net):
        with pytest.raises(ai_integration.AIServiceError) as raised_or:
            await ai_integration.generate_response(101, "or net err")

    # 4. OpenRouter HTTP 200 embedded choice error with usage & finish_reason='error'
    async def or_choice_error(self, url, *args, **kwargs):
        clock[0] += 0.5
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "error", "error": {"metadata": {"error_type": "provider_overloaded"}}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 12},
            },
        )

    with patch.object(httpx.AsyncClient, "post", or_choice_error):
        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.generate_response(101, "or choice error")

    # 5. OpenRouter attempt 1 503 (600ms) -> attempt 2 cancelled by wait_for timeout (900ms)
    cancel_calls = 0

    async def or_503_then_hang(self, url, *args, **kwargs):
        nonlocal cancel_calls
        cancel_calls += 1
        if cancel_calls == 1:
            clock[0] += 0.5
            return httpx.Response(503, json={"error": {"message": "busy"}})
        clock[0] += 0.75
        raise asyncio.TimeoutError("outer timeout")

    with patch.object(httpx.AsyncClient, "post", or_503_then_hang):
        with pytest.raises(ai_integration.AIServiceError):
            await ai_integration.generate_response(101, "or cancel mid retry")

    async with telemetry_db() as session:
        all_logs = (await session.scalars(select(AILog).order_by(AILog.id.asc()))).all()
    assert len(all_logs) == 8
    r_ds_to, r_ds_429, r_or_to, r_or_net, r_or_ce1, r_or_ce2, r_or_c1, r_or_c2 = all_logs

    assert (r_ds_to.error_classification, r_ds_to.latency_ms, r_ds_to.finish_reason, r_ds_to.prompt_tokens, r_ds_to.usage_json) == (
        "timeout", 2000, None, None, None,
    )
    assert (r_ds_429.error_classification, r_ds_429.http_status, r_ds_429.latency_ms, r_ds_429.usage_json) == (
        "rate_limit", 429, 250, None,
    )
    assert (r_or_to.attempt_no, r_or_to.error_classification, r_or_to.latency_ms, r_or_to.usage_json) == (
        1, "timeout", 750, None,
    )
    assert (r_or_net.attempt_no, r_or_net.error_classification, r_or_net.latency_ms, r_or_net.usage_json) == (
        2, "network_connection", 500, None,
    )
    assert raised_or.value.ai_log_ids == [r_or_to.id, r_or_net.id]
    assert (r_or_ce1.error_classification, r_or_ce1.finish_reason, r_or_ce1.prompt_tokens, r_or_ce1.completion_tokens) == (
        "provider_overloaded", "error", 900, 12,
    )
    assert (r_or_ce2.error_classification, r_or_ce2.finish_reason, r_or_ce2.prompt_tokens, r_or_ce2.completion_tokens) == (
        "provider_overloaded", "error", 900, 12,
    )
    assert (r_or_c1.attempt_no, r_or_c1.http_status, r_or_c1.latency_ms) == (1, 503, 500)
    assert (r_or_c2.attempt_no, r_or_c2.error_classification, r_or_c2.latency_ms, r_or_c2.usage_json) == (
        2, "timeout", 750, None,
    )


@pytest.mark.asyncio
async def test_missing_usage_in_success_responses_stays_null_and_openrouter_falls_back_to_deepseek(
    telemetry_db, monkeypatch
):
    # OpenRouter primary succeeds with NO usage key -> all 4 token columns & usage_json are None (not 0)
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "OpenRouter"
        cfg.allow_fallback = True
        cfg.fallback_provider = "DeepSeek"
        cfg.fallback_model = "deepseek-v4-flash"
        await session.commit()

    clock = [2000.0]

    async def or_no_usage(self, url, *args, **kwargs):
        clock[0] += 1.25
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "ok no usage"}}]})

    monkeypatch.setattr(ai_integration.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(provider_adapters.time, "monotonic", lambda: clock[0])

    with patch.object(httpx.AsyncClient, "post", or_no_usage):
        assert await ai_integration.generate_response(101, "no usage") == "ok no usage"

    # OpenRouter primary fails (HTTP 401, non-retryable, 0.25s) -> DeepSeek fallback succeeds with NO usage (1.5s)
    async def or_401(self, url, *args, **kwargs):
        clock[0] += 0.25
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    async def ds_no_usage(**kwargs):
        clock[0] += 1.5
        return _make_deepseek_completion(content="ds ok no usage", finish_reason="stop", usage=None)

    with patch.object(httpx.AsyncClient, "post", or_401), \
         patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_no_usage):
        assert await ai_integration.generate_response(101, "or fail ds ok") == "ds ok no usage"

    async with telemetry_db() as session:
        r_or_ok, r_or_err, r_ds_fb = (await session.scalars(select(AILog).order_by(AILog.id.asc()))).all()

    assert (r_or_ok.provider, r_or_ok.finish_reason, r_or_ok.latency_ms, r_or_ok.prompt_tokens, r_or_ok.cached_tokens, r_or_ok.completion_tokens, r_or_ok.reasoning_tokens, r_or_ok.usage_json) == (
        "OpenRouter", "stop", 1250, None, None, None, None, None,
    )
    assert r_or_err.request_group_id == r_ds_fb.request_group_id
    assert (r_or_err.attempt_no, r_or_err.attempt_role, r_or_err.provider, r_or_err.http_status, r_or_err.latency_ms, r_or_err.usage_json) == (
        1, "primary", "OpenRouter", 401, 250, None,
    )
    assert (r_ds_fb.attempt_no, r_ds_fb.attempt_role, r_ds_fb.provider, r_ds_fb.model, r_ds_fb.finish_reason, r_ds_fb.latency_ms, r_ds_fb.prompt_tokens, r_ds_fb.usage_json) == (
        2, "fallback", "DeepSeek", "deepseek-v4-flash", "stop", 1500, None, None,
    )


@pytest.mark.asyncio
async def test_deepseek_and_openrouter_vision_persist_usage_and_finish_reason(telemetry_db):
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.vision_provider = "Deepseek"
        cfg.vision_model = "deepseek-flash"
        cfg.allow_vision_fallback = False
        await session.commit()

    async def fake_ds_vision(**kwargs):
        return _make_deepseek_completion(
            content="На фото пейзаж",
            model="deepseek-flash",
            finish_reason="stop",
            usage={"prompt_tokens": 1500, "completion_tokens": 80, "total_tokens": 1580, "prompt_cache_hit_tokens": 500},
        )

    tg_ctx = VisionExecutionContext(user_id=101, dialogue_id=1, topic_id=1, platform="telegram", bot=None)
    max_ctx = VisionExecutionContext(user_id=MAX_ID_OFFSET + 505, dialogue_id=1, topic_id=1, platform="max", bot=None)
    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=fake_ds_vision):
        assert await ai_integration.analyze_image_content(b"\xff\xd8\xff\xe0img", "Опиши", execution_context=tg_ctx) == "На фото пейзаж"
        assert await max_ai.analyze_image(MAX_ID_OFFSET + 505, b"\xff\xd8\xff\xe0img", "Опиши", execution_context=max_ctx) == "На фото пейзаж"

    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.vision_provider = "OpenRouter"
        cfg.vision_model = "deepseek/deepseek-v4.1-flash"
        await session.commit()

    async def fake_or_vision(self, url, *args, **kwargs):
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "OR vision ok"}}],
                "usage": {"prompt_tokens": 1800, "completion_tokens": 120, "prompt_tokens_details": {"cached_tokens": 600}},
            },
        )

    with patch.object(httpx.AsyncClient, "post", fake_or_vision):
        assert await ai_integration.analyze_image_content(b"\xff\xd8\xff\xe0img", "Опиши", execution_context=tg_ctx) == "OR vision ok"

    async with telemetry_db() as session:
        v_logs = (await session.scalars(select(AILog).where(AILog.request_type == "vision").order_by(AILog.id.asc()))).all()
    assert len(v_logs) == 3
    assert [(l.platform, l.finish_reason, l.prompt_tokens, l.cached_tokens, l.completion_tokens) for l in v_logs] == [
        ("telegram", "stop", 1500, 500, 80),
        ("max", "stop", 1500, 500, 80),
        ("telegram", "stop", 1800, 600, 120),
    ]


@pytest.mark.ui_journey
@pytest.mark.asyncio
async def test_telegram_ai_log_admin_e2e_journey_and_period_export(telemetry_db):
    now = datetime.utcnow()
    today_start = handlers._ai_log_period_start("today")
    today_ts = today_start + timedelta(minutes=15) if (now - today_start) > timedelta(minutes=20) else now - timedelta(seconds=10)

    async with telemetry_db() as session:
        id_ds_today = await record_ai_attempt_log(
            session,
            user_id=101,
            platform="telegram",
            topic_id=1,
            topic_name="Two-Limbs",
            request_type="chat",
            provider="DeepSeek",
            model="deepseek-v4-flash",
            request_capture={"provider": "Deepseek", "endpoint": f"https://api.deepseek.com/chat/completions?key={DEEPSEEK_SECRET}", "payload": {"model": "deepseek-v4-flash"}},
            raw_response="Ответ DeepSeek сегодня",
            clean_text="Ответ DeepSeek сегодня",
            latency_ms=84210,
            status="success",
            request_group_id="grp-today",
            attempt_no=1,
            attempt_role="primary",
            http_status=200,
            finish_reason="stop",
            usage=_realistic_deepseek_usage(),
        )
        id_or_err_today = await record_ai_attempt_log(
            session,
            user_id=101,
            platform="telegram",
            topic_id=1,
            topic_name="Two-Limbs",
            request_type="chat",
            provider="OpenRouter",
            model="deepseek/deepseek-v4-flash",
            request_capture={"provider": "OpenRouter", "payload": {"model": "deepseek/deepseek-v4-flash", "api_key": OPENROUTER_SECRET}},
            raw_response="",
            latency_ms=41300,
            status="error",
            request_group_id="grp-today",
            attempt_no=2,
            attempt_role="fallback",
            error_type="AIServiceError",
            error_message=f"OpenRouter исчерпал бюджет ({OPENROUTER_SECRET})",
            error_classification="output_budget_exhausted",
            http_status=200,
            finish_reason="length",
            usage={
                "prompt_tokens": 5000,
                "completion_tokens": 900,
                "cost": 0.0019,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 900},
                "reasoning": HIDDEN_REASONING,
            },
        )
        id_followup_today = await record_ai_attempt_log(
            session,
            user_id=102,
            platform="telegram",
            request_type="followup",
            provider="DeepSeek",
            model="deepseek-v4-flash",
            raw_response="Догоняющее",
            latency_ms=0,
            status="success",
            finish_reason="stop",
            usage={"prompt_tokens": 200, "completion_tokens": 40},
        )
        id_ds_5d = await record_ai_attempt_log(
            session,
            user_id=101,
            platform="telegram",
            request_type="chat",
            provider="DeepSeek",
            model="deepseek-v4-flash",
            raw_response="5 дней назад",
            latency_ms=1500,
            status="success",
            finish_reason="stop",
            usage={"prompt_tokens": 300, "completion_tokens": 50},
        )
        id_or_15d = await record_ai_attempt_log(
            session,
            user_id=101,
            platform="telegram",
            request_type="chat",
            provider="OpenRouter",
            model="deepseek/deepseek-v4-flash",
            raw_response="15 дней назад",
            latency_ms=2500,
            status="success",
            finish_reason="stop",
            usage={"prompt_tokens": 400, "completion_tokens": 60},
        )
        legacy = AILog(
            user_id=101,
            platform="telegram",
            request_type="chat",
            provider="DeepSeek",
            model="deepseek-chat",
            raw_response="40 дней назад (legacy)",
            latency_ms=3500,
            status="success",
            created_at=now - timedelta(days=40),
        )
        session.add(legacy)
        await session.flush()
        id_legacy_40d = legacy.id

        (await session.get(AILog, id_ds_today)).created_at = today_ts
        (await session.get(AILog, id_or_err_today)).created_at = today_ts + timedelta(seconds=1)
        (await session.get(AILog, id_followup_today)).created_at = today_ts + timedelta(seconds=2)
        (await session.get(AILog, id_ds_5d)).created_at = now - timedelta(days=5)
        (await session.get(AILog, id_or_15d)).created_at = now - timedelta(days=15)
        await session.commit()

    tg_session = ValidatingTelegramDocSession()
    bot = Bot(token="123456:TEST_BOT_TOKEN", session=tg_session)
    orig_parent = handlers.router._parent_router
    handlers.router._parent_router = None
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(handlers.router)

    update_seq = 0
    current_msg = Message(
        message_id=10,
        date=datetime.now(timezone.utc),
        chat=Chat(id=900, type=ChatType.PRIVATE),
        text="root",
    )

    async def click(data: str) -> list[object]:
        nonlocal update_seq, current_msg
        update_seq += 1
        before = len(tg_session.calls)
        cb = CallbackQuery(
            id=f"cb-{update_seq}",
            from_user=TgUser(id=900, is_bot=False, first_name="Admin"),
            chat_instance="ci-admin",
            message=current_msg,
            data=data,
        )
        await dp.feed_update(bot, Update(update_id=update_seq, callback_query=cb))
        new_calls = tg_session.calls[before:]
        for call in new_calls:
            if isinstance(call, EditMessageText):
                current_msg = Message(
                    message_id=10,
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=900, type=ChatType.PRIVATE),
                    text=call.text,
                    reply_markup=call.reply_markup,
                )
        return new_calls

    try:
        # A: open admin_ai_settings
        calls = await click("admin_ai_settings")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "admin_ai_logs_0_all" in _button_callbacks(edit.reply_markup)

        # Open all logs (6 total)
        calls = await click("admin_ai_logs_0_all")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "Всего вызовов: <b>6</b>" in edit.text
        assert "admin_ai_logs_0_today" in _button_callbacks(edit.reply_markup)
        assert "admin_ai_logs_0_7d" in _button_callbacks(edit.reply_markup)

        # Filter to today (3 total)
        calls = await click("admin_ai_logs_0_today")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "Период: <b>сегодня</b>" in edit.text
        assert "Всего вызовов: <b>3</b>" in edit.text
        assert "export_ai_logs_0_today_all_all" in _button_callbacks(edit.reply_markup)

        # Open DeepSeek detail
        ds_cb = next(cb for cb in _button_callbacks(edit.reply_markup) if cb.startswith(f"admin_ai_log_{id_ds_today}_"))
        calls = await click(ds_cb)
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert len(edit.text) <= 3900
        _assert_html_balanced(edit.text)
        assert "84.21 сек" in edit.text
        assert "Finish reason:</b> <code>stop</code>" in edit.text
        assert "prompt: 4200 | cached: 3072 | completion: 1150 | reasoning: 820" in edit.text
        assert "prompt_cache_hit_tokens" in edit.text
        _assert_no_secrets_or_hidden(edit.text)

        # Download single .txt for DeepSeek
        calls = await click(f"admin_ai_log_file_{id_ds_today}")
        doc_call = next(c for c in calls if isinstance(c, SendDocument))
        assert doc_call.document.filename == f"ai_log_{id_ds_today}_DeepSeek_deepseek-v4-flash.txt"
        ds_txt = doc_call.document.data.decode("utf-8")
        assert "Latency: 84210 ms (84.21 сек)" in ds_txt
        assert "Finish Reason: stop" in ds_txt
        assert "Prompt Tokens: 4200" in ds_txt
        assert "Cached Tokens: 3072" in ds_txt
        assert "Completion Tokens: 1150" in ds_txt
        assert "Reasoning Tokens: 820" in ds_txt
        assert '"prompt_cache_miss_tokens": 1128' in ds_txt
        _assert_no_secrets_or_hidden(ds_txt)

        # Back to filtered list (preserves today)
        calls = await click("admin_ai_logs_0_today")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "Период: <b>сегодня</b>" in edit.text

        # Filter to errors -> OpenRouter error detail
        calls = await click("admin_ai_logs_0_today_all_error")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "Всего вызовов: <b>1</b>" in edit.text
        or_cb = next(cb for cb in _button_callbacks(edit.reply_markup) if cb.startswith(f"admin_ai_log_{id_or_err_today}_"))
        calls = await click(or_cb)
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert len(edit.text) <= 3900
        _assert_html_balanced(edit.text)
        assert "Finish reason:</b> <code>length</code>" in edit.text
        assert "prompt: 5000 | cached: 0 | completion: 900 | reasoning: 900" in edit.text
        assert "output_budget_exhausted" in edit.text
        _assert_no_secrets_or_hidden(edit.text)

        # Download single .txt for OpenRouter (slash sanitized)
        calls = await click(f"admin_ai_log_file_{id_or_err_today}")
        doc_call = next(c for c in calls if isinstance(c, SendDocument))
        assert "/" not in doc_call.document.filename
        assert doc_call.document.filename == f"ai_log_{id_or_err_today}_OpenRouter_deepseek_deepseek-v4-flash.txt"
        or_txt = doc_call.document.data.decode("utf-8")
        assert "Cached Tokens: 0" in or_txt
        assert "Reasoning Tokens: 900" in or_txt
        _assert_no_secrets_or_hidden(or_txt)

        # Switch to 7 days and download ZIP export (must contain 4 logs only)
        await click("admin_ai_logs_0_7d")
        calls = await click("export_ai_logs_0_7d_all_all")
        zip_call = next(c for c in calls if isinstance(c, SendDocument))
        assert "7 дней" in (zip_call.caption or "")
        with zipfile.ZipFile(io.BytesIO(zip_call.document.data), "r") as zf:
            manifest_7d = json.loads(zf.read("manifest.json").decode("utf-8"))
            names_7d = set(zf.namelist())
            assert {m["id"] for m in manifest_7d} == {id_ds_today, id_or_err_today, id_followup_today, id_ds_5d}
            ds_entry = next(m for m in manifest_7d if m["id"] == id_ds_today)
            assert ds_entry["finish_reason"] == "stop"
            assert ds_entry["prompt_tokens"] == 4200
            assert ds_entry["cached_tokens"] == 3072
            assert ds_entry["completion_tokens"] == 1150
            assert ds_entry["reasoning_tokens"] == 820
            assert ds_entry["usage"] == _realistic_deepseek_usage()
            or_entry = next(m for m in manifest_7d if m["id"] == id_or_err_today)
            assert or_entry["finish_reason"] == "length"
            assert or_entry["cached_tokens"] == 0
            assert or_entry["reasoning_tokens"] == 900
            assert or_entry["usage"]["cost"] == 0.0019
            fu_entry = next(m for m in manifest_7d if m["id"] == id_followup_today)
            assert fu_entry["latency_ms"] == 0
            assert fu_entry["cached_tokens"] is None
            assert fu_entry["reasoning_tokens"] is None
            for member in names_7d:
                _assert_no_secrets_or_hidden(zf.read(member).decode("utf-8"))

        # Export filtered by user 101 + today + chat + error (1 log)
        calls = await click("export_ai_logs_101_today_chat_error")
        zip_call = next(c for c in calls if isinstance(c, SendDocument))
        with zipfile.ZipFile(io.BytesIO(zip_call.document.data), "r") as zf:
            manifest_filtered = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert [m["id"] for m in manifest_filtered] == [id_or_err_today]

        # Open 0ms latency row (shows 0.00 сек, not 'не измерялось') and legacy row (no fabricated zeros)
        calls = await click(f"admin_ai_log_{id_followup_today}_0_0_all_all_all")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "0.00 сек" in edit.text
        assert "prompt: 200 | cached: — | completion: 40 | reasoning: —" in edit.text

        calls = await click(f"admin_ai_log_{id_legacy_40d}_0_0_all_all_all")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "Finish reason:</b> <code>не зафиксирован</code>" in edit.text
        assert "Токены:</b> <code>не зафиксировано</code>" in edit.text

        # Export all includes legacy row with null fields
        calls = await click("export_ai_logs_0_all_all_all")
        zip_call = next(c for c in calls if isinstance(c, SendDocument))
        with zipfile.ZipFile(io.BytesIO(zip_call.document.data), "r") as zf:
            manifest_all = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert len(manifest_all) == 6
            leg_entry = next(m for m in manifest_all if m["id"] == id_legacy_40d)
            assert leg_entry["finish_reason"] is None
            assert leg_entry["prompt_tokens"] is None
            assert leg_entry["cached_tokens"] is None
            assert leg_entry["completion_tokens"] is None
            assert leg_entry["reasoning_tokens"] is None
            assert leg_entry["usage"] is None

        # Back to A: list -> admin_ai_settings
        calls = await click("admin_ai_logs_0_all")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "admin_ai_settings" in _button_callbacks(edit.reply_markup)
        calls = await click("admin_ai_settings")
        edit = next(c for c in calls if isinstance(c, EditMessageText))
        assert "admin_ai_logs_0_all" in _button_callbacks(edit.reply_markup)
    finally:
        handlers.router._parent_router = orig_parent
        await bot.session.close()


@pytest.mark.asyncio
async def test_max_ai_log_admin_export_and_hostile_html_bound(telemetry_db):
    now = datetime.utcnow()
    hostile = "<script>alert('x' & \"y\")</script>" * 3000
    async with telemetry_db() as session:
        session.add_all([
            AILog(
                id=301,
                user_id=MAX_ID_OFFSET + 505,
                platform="max",
                request_type="chat",
                provider="OpenRouter",
                model="deepseek/deepseek-v4-flash",
                raw_response="ok",
                latency_ms=0,
                status="success",
                finish_reason="stop",
                prompt_tokens=5100,
                cached_tokens=2048,
                completion_tokens=900,
                reasoning_tokens=610,
                usage_json=json.dumps(_realistic_openrouter_usage(with_hidden_and_secret=True)),
                created_at=now - timedelta(hours=1),
            ),
            AILog(
                id=302,
                user_id=101,
                platform="telegram",
                request_type="chat",
                provider="DeepSeek",
                model="deepseek-v4-flash",
                raw_response="old",
                latency_ms=1000,
                status="success",
                created_at=now - timedelta(days=20),
            ),
            AILog(
                id=303,
                user_id=MAX_ID_OFFSET + 505,
                platform="max",
                request_type="chat",
                provider=hostile,
                model=hostile,
                raw_response=hostile,
                clean_text=hostile,
                request_payload=hostile,
                status="error",
                error_type=hostile,
                error_message=hostile,
                error_classification=hostile,
                finish_reason=hostile,
                usage_json=json.dumps({"note": hostile}),
                diagnostics_json=json.dumps({"err": hostile}),
                created_at=now - timedelta(days=40),
            ),
        ])
        await session.commit()

    captured_zip_bytes: list[bytes] = []

    async def fake_upload(media_type, path):
        with open(path, "rb") as fh:
            captured_zip_bytes.append(fh.read())
        return {"token": "tok-1"}

    client = SimpleNamespace(
        send_message=AsyncMock(return_value={"message_id": "1"}),
        send_text_file=AsyncMock(return_value={"message_id": "2"}),
        send_media_attachment=AsyncMock(return_value={"message_id": "3"}),
        upload_file=AsyncMock(side_effect=fake_upload),
        answer_callback=AsyncMock(return_value={"result": "ok"}),
    )
    app = MaxBotApplication.__new__(MaxBotApplication)
    app.client = client
    app.states = SimpleNamespace(get=AsyncMock(return_value=None), clear=AsyncMock())

    with patch("max_messenger_bot.services.common.is_admin", AsyncMock(return_value=True)):
        for idx, payload in enumerate((
            "admin_ai_log_301_0_0_7d_all_all",
            "export_ai_logs_0_7d_all_all",
            "admin_ai_log_303_0_0_all_all_all",
        )):
            await app.handle_callback(
                IncomingCallback(
                    raw={},
                    callback_id=f"max-cb-{idx}",
                    payload=payload,
                    sender=Sender(user_id=777, username="adm", first_name="A", last_name=None),
                    chat_id=5000,
                    message_id="m1",
                )
            )

    detail_ok = client.send_message.await_args_list[0].kwargs["text"]
    assert "0.00 сек" in detail_ok
    assert "prompt: 5100 | cached: 2048 | completion: 900 | reasoning: 610" in detail_ok
    _assert_no_secrets_or_hidden(detail_ok)

    assert len(captured_zip_bytes) == 1
    with zipfile.ZipFile(io.BytesIO(captured_zip_bytes[0]), "r") as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert len(manifest) == 1
        assert manifest[0]["id"] == 301
        assert manifest[0]["platform"] == "max"
        assert manifest[0]["max_id"] == 505
        assert manifest[0]["finish_reason"] == "stop"
        assert manifest[0]["prompt_tokens"] == 5100
        assert manifest[0]["usage"]["cost"] == 0.00245
        for name in zf.namelist():
            _assert_no_secrets_or_hidden(zf.read(name).decode("utf-8"))

    detail_hostile = client.send_message.await_args_list[1].kwargs["text"]
    assert len(detail_hostile) <= max_admin_ai_logs.MAX_AI_LOG_DETAIL_TEXT_LIMIT
    _assert_html_balanced(detail_hostile)


@pytest.mark.asyncio
async def test_instance_isolation_and_admin_access_control(monkeypatch):
    eng_a = create_async_engine("sqlite+aiosqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    eng_b = create_async_engine("sqlite+aiosqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    sess_a = async_sessionmaker(eng_a, expire_on_commit=False)
    sess_b = async_sessionmaker(eng_b, expire_on_commit=False)
    for eng in (eng_a, eng_b):
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    monkeypatch.setattr(handlers, "OWNER_IDS", set())

    async with sess_a() as sa:
        sa.add_all([User(id=100, is_admin=True), User(id=200, is_admin=False), User(id=300, is_admin=False)])
        await sa.flush()
        id_a = await record_ai_attempt_log(
            sa, user_id=300, platform="telegram", provider="DeepSeek", model="deepseek-v4-flash",
            raw_response="INSTANCE_A_ONLY", latency_ms=100, finish_reason="stop", usage={"prompt_tokens": 111},
        )
    async with sess_b() as sb:
        sb.add_all([User(id=100, is_admin=False), User(id=200, is_admin=True), User(id=300, is_admin=False)])
        await sb.flush()
        id_b = await record_ai_attempt_log(
            sb, user_id=300, platform="telegram", provider="OpenRouter", model="deepseek/deepseek-v4-flash",
            raw_response="INSTANCE_B_ONLY", latency_ms=200, finish_reason="stop", usage={"prompt_tokens": 222},
        )

    tg_session = ValidatingTelegramDocSession()
    bot = Bot(token="123456:TEST_BOT_TOKEN", session=tg_session)
    orig_parent = handlers.router._parent_router
    handlers.router._parent_router = None
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(handlers.router)

    seq = 0

    async def send_cb(user_id: int, data: str) -> list[object]:
        nonlocal seq
        seq += 1
        before = len(tg_session.calls)
        cb = CallbackQuery(
            id=f"iso-{seq}",
            from_user=TgUser(id=user_id, is_bot=False, first_name="U"),
            chat_instance="ci",
            message=Message(message_id=1, date=datetime.now(timezone.utc), chat=Chat(id=user_id, type=ChatType.PRIVATE), text="x"),
            data=data,
        )
        await dp.feed_update(bot, Update(update_id=seq, callback_query=cb))
        return tg_session.calls[before:]

    try:
        # Active instance = A
        monkeypatch.setattr(handlers, "async_session_maker", sess_a)
        for unauthorized in (200, 300):
            seq += 1
            before = len(tg_session.calls)
            await dp.feed_update(
                bot,
                Update(
                    update_id=seq,
                    message=Message(
                        message_id=seq,
                        date=datetime.now(timezone.utc),
                        chat=Chat(id=unauthorized, type=ChatType.PRIVATE),
                        from_user=TgUser(id=unauthorized, is_bot=False, first_name="U"),
                        text="/ai_log",
                    ),
                ),
            )
            assert tg_session.calls[before:] == []
            for cb_data in (
                "admin_ai_logs_0_all",
                "admin_user_ai_logs_300_0_all",
                f"admin_ai_log_{id_a}_0_0_all_all_all",
                f"admin_ai_log_file_{id_a}",
                "export_ai_logs_0_all_all_all",
            ):
                assert await send_cb(unauthorized, cb_data) == []

        # Admin A exports only Instance A data
        calls_a = await send_cb(100, "export_ai_logs_0_all_all_all")
        doc_a = next(c for c in calls_a if isinstance(c, SendDocument))
        with zipfile.ZipFile(io.BytesIO(doc_a.document.data), "r") as zf:
            m_a = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert [e["prompt_tokens"] for e in m_a] == [111]
            blob_a = "".join(zf.read(n).decode("utf-8") for n in zf.namelist())
            assert "INSTANCE_A_ONLY" in blob_a
            assert "INSTANCE_B_ONLY" not in blob_a

        # Active instance = B; Admin A is denied, Admin B sees only B
        monkeypatch.setattr(handlers, "async_session_maker", sess_b)
        assert await send_cb(100, "export_ai_logs_0_all_all_all") == []
        calls_b = await send_cb(200, "export_ai_logs_0_all_all_all")
        doc_b = next(c for c in calls_b if isinstance(c, SendDocument))
        with zipfile.ZipFile(io.BytesIO(doc_b.document.data), "r") as zf:
            m_b = json.loads(zf.read("manifest.json").decode("utf-8"))
            assert len(m_b) == 1 and m_b[0]["id"] == id_b and m_b[0]["prompt_tokens"] == 222
            blob_b = "".join(zf.read(n).decode("utf-8") for n in zf.namelist())
            assert "INSTANCE_B_ONLY" in blob_b
            assert "INSTANCE_A_ONLY" not in blob_b
    finally:
        handlers.router._parent_router = orig_parent
        await bot.session.close()
        await eng_a.dispose()
        await eng_b.dispose()
