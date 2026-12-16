from __future__ import annotations

import asyncio
import io
import json
import os
import zipfile
import time as _stdlib_time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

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
from pathlib import Path
from aiogram.types import (
    BufferedInputFile,
    FSInputFile,
    CallbackQuery,
    Chat,
    Document,
    Message,
    Update,
    User as TgUser,
)
from anthropic.types import Message as AnthropicMessage, TextBlock as AnthropicTextBlock, Usage as AnthropicUsage
from openai import APITimeoutError, RateLimitError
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
    build_retry_backoff_abort_diagnostics,
    extract_attempt_response_metadata,
    extract_provider_finish_reason,
    extract_provider_usage,
    extract_usage_token_counts,
    is_waiting_for_retry_backoff,
    parse_ai_log_usage,
    record_ai_attempt_log,
    resolve_final_attempt_latency_ms,
    sanitize_provider_usage,
)
from ai_request_context import AIRequestLayout
from database import AIConfig, AILog, Base, BotGeneralConfig, SubscriptionConfig, Topic, User
from provider_models import ALL_PROVIDERS, PROVIDER_DEEPGRAM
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
            if isinstance(method.document, FSInputFile):
                doc_path = Path(method.document.path)
                assert doc_path.exists(), f"FSInputFile missing at send time: {doc_path}"
                method = method.model_copy(
                    update={"document": BufferedInputFile(doc_path.read_bytes(), filename=method.document.filename or doc_path.name)}
                )
            else:
                assert isinstance(method.document, BufferedInputFile)
            self.calls[-1] = method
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


# ---------------------------------------------------------------------------
# Retry-backoff timeout cancellation (OpenRouter, Perplexity, TG & MAX, chat & vision)
# ---------------------------------------------------------------------------

def _install_fake_monotonic(monkeypatch, initial: float = 1000.0) -> list[float]:
    """Patch module-level ``time`` references without touching stdlib ``time.monotonic``
    so real ``asyncio.wait_for`` / ``asyncio.timeout`` timers keep firing normally."""
    clock = [initial]
    fake_time = SimpleNamespace(
        monotonic=lambda: clock[0],
        time=_stdlib_time.time,
        sleep=_stdlib_time.sleep,
        perf_counter=_stdlib_time.perf_counter,
        strftime=_stdlib_time.strftime,
        gmtime=_stdlib_time.gmtime,
        localtime=_stdlib_time.localtime,
    )
    monkeypatch.setattr(ai_integration, "time", fake_time)
    monkeypatch.setattr(max_ai, "time", fake_time)
    monkeypatch.setattr(provider_adapters, "time", fake_time)
    return clock


def _make_claude_message(
    *,
    text_val: str = "Ответ Claude",
    stop_reason: str | None = "end_turn",
    model: str = "claude-sonnet-5",
    usage_kwargs: dict | None = None,
) -> AnthropicMessage:
    usage = AnthropicUsage(**(usage_kwargs or {"input_tokens": 1200, "output_tokens": 340}))
    return AnthropicMessage(
        id="msg_claude_1",
        type="message",
        role="assistant",
        model=model,
        content=[AnthropicTextBlock(type="text", text=text_val)] if text_val else [],
        stop_reason=stop_reason,
        stop_sequence=None,
        usage=usage,
    )


def _configure_all_provider_keys(cfg: AIConfig) -> None:
    cfg.openai_api_key = "sk-openai-test-secret-11112222"
    cfg.openai_model = "gpt-5.6-terra"
    cfg.deepseek_api_key = DEEPSEEK_SECRET
    cfg.deepseek_model = "deepseek-v4-flash"
    cfg.openrouter_api_key = OPENROUTER_SECRET
    cfg.openrouter_model = "x-ai/grok-4.7"
    cfg.claude_api_key = "sk-ant-test-secret-33334444"
    cfg.claude_model = "claude-sonnet-5"
    cfg.gemini_api_key = "AIzaSyTestGeminiSecretKey1234567890"
    cfg.gemini_model = "gemini-3.7-flash"
    cfg.kie_api_key = "kie-test-secret-55556666"
    cfg.kie_base_url = "https://api.kie.example"
    cfg.kie_upload_base_url = "https://upload.kie.example"
    cfg.kie_model = "gemini-3-flash"
    cfg.perplexity_api_key = "pplx-test-secret-77778888"
    cfg.perplexity_model = "fast"


@pytest.mark.asyncio
async def test_post_json_clears_capture_and_marks_backoff_during_sleep_and_remaining_zero(monkeypatch):
    clock = _install_fake_monotonic(monkeypatch, 100.0)
    capture: dict = {}
    calls = 0
    sleep_cancelled = False

    async def fake_post(self, url, *args, **kwargs):
        nonlocal calls
        calls += 1
        clock[0] += 0.5
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "error", "error": {"code": 503, "message": "overloaded"}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 12, "total_tokens": 912},
            },
        )

    async def hang_sleep(delay):
        nonlocal sleep_cancelled
        clock[0] += 1.25
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sleep_cancelled = True
            raise

    monkeypatch.delenv("OPENROUTER_PROXY", raising=False)
    with patch.object(httpx.AsyncClient, "post", fake_post), patch.object(asyncio, "sleep", hang_sleep):
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(
                provider_adapters.call_openrouter(
                    OPENROUTER_SECRET,
                    AIRequestLayout(current_user_content="hi"),
                    "deepseek/deepseek-v4-flash",
                    timeout=5.0,
                    request_capture=capture,
                ),
                timeout=0.04,
            )

    assert calls == 1
    assert sleep_cancelled is True
    assert is_waiting_for_retry_backoff(capture) is True
    assert "http_status" not in capture
    assert "finish_reason" not in capture
    assert "usage" not in capture
    assert resolve_final_attempt_latency_ms(capture, 1750, finished_at_monotonic=clock[0]) is None
    assert extract_attempt_response_metadata(capture) == {
        "finish_reason": None,
        "http_status": None,
        "usage": None,
    }
    abort_diag = build_retry_backoff_abort_diagnostics(
        capture,
        total_latency_ms=1750,
        finished_at_monotonic=clock[0],
        error_classification="timeout",
        error_type="TimeoutError",
        error_message="timed out",
    )
    assert abort_diag is not None
    assert abort_diag["will_retry"] is False
    assert abort_diag["retry_not_started"] is True
    assert abort_diag["retry_aborted_during_backoff"] is True
    assert abort_diag["retry_backoff_wait_ms"] == 1250
    assert abort_diag["overall_latency_ms"] == 1750
    assert abort_diag["overall_error_classification"] == "timeout"

    # Also verify remaining <= 0 after httpx.TimeoutException sleep(0) stays in retry-not-started state
    capture2: dict = {}
    calls2 = 0

    async def timeout_post(self, url, *args, **kwargs):
        nonlocal calls2
        calls2 += 1
        clock[0] += 10.0
        raise httpx.ReadTimeout("read timeout")

    with patch.object(httpx.AsyncClient, "post", timeout_post), patch.object(asyncio, "sleep", AsyncMock()):
        with pytest.raises(provider_adapters.ProviderAdapterError):
            await provider_adapters.call_openrouter(
                OPENROUTER_SECRET,
                AIRequestLayout(current_user_content="hi"),
                "deepseek/deepseek-v4-flash",
                timeout=5.0,
                request_capture=capture2,
            )
    assert calls2 == 1
    assert is_waiting_for_retry_backoff(capture2) is True
    assert resolve_final_attempt_latency_ms(capture2, 10000, finished_at_monotonic=clock[0]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_timeout_during_retry_backoff_no_fictitious_attempt_and_preserves_fallback(
    telemetry_db, monkeypatch, platform
):
    clock = _install_fake_monotonic(monkeypatch, 2000.0)
    real_wait_for = asyncio.wait_for
    short_timeout_next = [False]
    sleep_mode = ["block"]
    sleep_cancelled = [False]

    async def wrapped_wait_for(coro, timeout=None, *args, **kwargs):
        eff = 0.04 if short_timeout_next[0] else timeout
        short_timeout_next[0] = False
        return await real_wait_for(coro, timeout=eff, *args, **kwargs)

    async def controlled_sleep(delay):
        if sleep_mode[0] == "block":
            clock[0] += 1.25
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                sleep_cancelled[0] = True
                raise
        elif sleep_mode[0] == "advance":
            clock[0] += 0.5
        return None

    async def _clear_logs():
        async with telemetry_db() as session:
            await session.execute(text("DELETE FROM ai_logs"))
            await session.commit()

    async def _fetch_logs():
        async with telemetry_db() as session:
            return (await session.scalars(select(AILog).where(AILog.platform == platform).order_by(AILog.id.asc()))).all()

    monkeypatch.setattr(asyncio, "wait_for", wrapped_wait_for)
    monkeypatch.setattr(asyncio, "sleep", controlled_sleep)
    provider_adapters.set_perplexity_jitter_provider(lambda lo, hi: 0.0)

    try:
        # 1. OpenRouter primary, no fallback: attempt 1 HTTP 200 embedded 503 + usage, wait_for times out in backoff
        async with telemetry_db() as session:
            cfg = await session.get(AIConfig, 1)
            _configure_all_provider_keys(cfg)
            cfg.provider = "OpenRouter"
            cfg.openrouter_model = "deepseek/deepseek-v4-flash"
            cfg.allow_fallback = False
            await session.commit()

        http_calls = [0]

        async def or_embedded_503(self, url, *args, **kwargs):
            http_calls[0] += 1
            clock[0] += 0.5
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "error", "error": {"code": 503, "message": "overloaded"}}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 12, "total_tokens": 912},
                },
            )

        short_timeout_next[0] = True
        sleep_mode[0] = "block"
        sleep_cancelled[0] = False
        with patch.object(httpx.AsyncClient, "post", or_embedded_503):
            with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)) as exc_info:
                await _run_chat(platform, "backoff timeout primary")

        assert http_calls[0] == 1
        assert sleep_cancelled[0] is True
        assert getattr(exc_info.value, "classification", None) == "timeout"
        logs = await _fetch_logs()
        assert len(logs) == 1, f"Expected 1 real attempt, got {len(logs)}"
        r1 = logs[0]
        assert (r1.attempt_no, r1.attempt_role, r1.status, r1.latency_ms, r1.http_status, r1.finish_reason) == (
            1, "primary", "error", 500, 200, "error",
        )
        assert (r1.prompt_tokens, r1.completion_tokens, r1.cached_tokens, r1.reasoning_tokens) == (900, 12, None, None)
        diag = json.loads(r1.diagnostics_json)
        assert diag["will_retry"] is False
        assert diag["retry_scheduled"] is True
        assert diag["retry_not_started"] is True
        assert diag["retry_aborted_during_backoff"] is True
        assert diag["retry_backoff_wait_ms"] == 1250
        assert diag["overall_latency_ms"] == 1750
        assert diag["overall_error_classification"] == "timeout"
        assert exc_info.value.ai_log_ids == [r1.id]
        assert exc_info.value.ai_log_id == r1.id
        txt = build_ai_attempt_txt_file(r1)
        assert "Latency: 500 ms" in txt
        assert "Prompt Tokens: 900" in txt
        assert "retry_aborted_during_backoff" in txt

        # 2. OpenRouter primary with DeepSeek fallback enabled: backoff timeout triggers fallback with attempt_no=2
        await _clear_logs()
        async with telemetry_db() as session:
            cfg = await session.get(AIConfig, 1)
            cfg.allow_fallback = True
            cfg.fallback_provider = "DeepSeek"
            cfg.fallback_model = "deepseek-v4-flash"
            await session.commit()

        async def or_429(self, url, *args, **kwargs):
            clock[0] += 0.25
            return httpx.Response(
                429,
                json={
                    "error": {"message": "rate limited"},
                    "usage": {"prompt_tokens": 300, "completion_tokens": 0, "total_tokens": 300},
                },
            )

        async def ds_ok(**kwargs):
            clock[0] += 0.75
            return _make_deepseek_completion(content="Fallback OK", finish_reason="stop", usage=_realistic_deepseek_usage())

        short_timeout_next[0] = True
        with patch.object(httpx.AsyncClient, "post", or_429), \
             patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_ok):
            reply = await _run_chat(platform, "backoff timeout triggers fallback")

        assert reply == "Fallback OK"
        logs = await _fetch_logs()
        assert len(logs) == 2
        p_row, f_row = logs
        assert (p_row.attempt_no, p_row.attempt_role, p_row.http_status, p_row.latency_ms, p_row.prompt_tokens, p_row.completion_tokens) == (
            1, "primary", 429, 250, 300, 0,
        )
        assert json.loads(p_row.diagnostics_json)["retry_not_started"] is True
        assert (f_row.attempt_no, f_row.attempt_role, f_row.status, f_row.provider, f_row.latency_ms, f_row.prompt_tokens) == (
            2, "fallback", "success", "DeepSeek", 750, 4200,
        )

        # 3. DeepSeek primary fails -> OpenRouter fallback times out in backoff (no fictitious row)
        #    then performs the single automatic fallback retry (retries=0) -> 3 real rows total
        await _clear_logs()
        async with telemetry_db() as session:
            cfg = await session.get(AIConfig, 1)
            cfg.provider = "DeepSeek"
            cfg.fallback_provider = "OpenRouter"
            cfg.fallback_model = "deepseek/deepseek-v4-flash"
            cfg.allow_fallback = True
            await session.commit()

        async def ds_fail(**kwargs):
            clock[0] += 0.25
            short_timeout_next[0] = True
            raise RuntimeError("ds boom")

        http_calls[0] = 0
        with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=ds_fail), \
             patch.object(httpx.AsyncClient, "post", or_embedded_503):
            with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)) as fb_exc:
                await _run_chat(platform, "fallback backoff timeout")

        assert http_calls[0] == 2
        logs = await _fetch_logs()
        assert len(logs) == 3
        assert [(l.attempt_no, l.attempt_role, l.latency_ms, l.prompt_tokens) for l in logs] == [
            (1, "primary", 250, None),
            (2, "fallback", 500, 900),
            (3, "fallback", 500, 900),
        ]
        assert json.loads(logs[1].diagnostics_json)["retry_aborted_during_backoff"] is True
        assert json.loads(logs[2].diagnostics_json)["fallback_attempt"] == 2
        assert fb_exc.value.ai_log_ids == [logs[0].id, logs[1].id, logs[2].id]
        assert fb_exc.value.ai_log_id == logs[2].id

        # 4. Perplexity backoff timeout (1 row) AND Perplexity retry with real 2nd attempt (2 rows, independent latencies)
        await _clear_logs()
        async with telemetry_db() as session:
            cfg = await session.get(AIConfig, 1)
            cfg.provider = "Perplexity"
            cfg.perplexity_model = "fast"
            cfg.allow_fallback = False
            await session.commit()

        pplx_calls = [0]

        async def pplx_429_then_ok(self, url, *args, **kwargs):
            pplx_calls[0] += 1
            if pplx_calls[0] == 1:
                clock[0] += 0.5
                return httpx.Response(
                    429,
                    headers={"retry-after": "0.5"},
                    json={
                        "error": {"type": "rate_limit", "message": "slow down"},
                        "usage": {"input_tokens": 200, "output_tokens": 0},
                    },
                )
            clock[0] += 0.25
            return httpx.Response(
                200,
                json={
                    "id": "resp-pplx-ok",
                    "status": "completed",
                    "output_text": "Perplexity OK",
                    "usage": {"input_tokens": 310, "output_tokens": 45},
                },
            )

        short_timeout_next[0] = True
        sleep_mode[0] = "block"
        with patch.object(httpx.AsyncClient, "post", pplx_429_then_ok):
            with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
                await _run_chat(platform, "pplx backoff cancel")
        logs = await _fetch_logs()
        assert pplx_calls[0] == 1 and len(logs) == 1
        assert (logs[0].http_status, logs[0].latency_ms, logs[0].prompt_tokens) == (429, 500, 200)
        assert json.loads(logs[0].diagnostics_json)["retry_aborted_during_backoff"] is True

        await _clear_logs()
        pplx_calls[0] = 0
        sleep_mode[0] = "advance"
        short_timeout_next[0] = False
        with patch.object(httpx.AsyncClient, "post", pplx_429_then_ok):
            assert await _run_chat(platform, "pplx retry ok") == "Perplexity OK"
        logs = await _fetch_logs()
        assert pplx_calls[0] == 2 and len(logs) == 2
        assert [(l.attempt_no, l.status, l.latency_ms, l.prompt_tokens, l.completion_tokens, l.finish_reason) for l in logs] == [
            (1, "error", 500, 200, 0, None),
            (2, "success", 250, 310, 45, "completed"),
        ]

        # 5. Contrast: real 2nd HTTP attempt starts and is cancelled mid-flight -> 2 rows, attempt 2 has NULL usage
        await _clear_logs()
        async with telemetry_db() as session:
            cfg = await session.get(AIConfig, 1)
            cfg.provider = "OpenRouter"
            cfg.openrouter_model = "deepseek/deepseek-v4-flash"
            cfg.allow_fallback = False
            await session.commit()

        started_calls = [0]

        async def or_503_then_hang_in_post(self, url, *args, **kwargs):
            started_calls[0] += 1
            if started_calls[0] == 1:
                clock[0] += 0.5
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"finish_reason": "error", "error": {"code": 503, "message": "busy"}}],
                        "usage": {"prompt_tokens": 900, "completion_tokens": 12},
                    },
                )
            clock[0] += 0.75
            await asyncio.Event().wait()

        sleep_mode[0] = "advance"
        short_timeout_next[0] = True
        with patch.object(httpx.AsyncClient, "post", or_503_then_hang_in_post):
            with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
                await _run_chat(platform, "real second attempt cancel")
        logs = await _fetch_logs()
        assert started_calls[0] == 2 and len(logs) == 2
        assert (logs[0].attempt_no, logs[0].latency_ms, logs[0].prompt_tokens) == (1, 500, 900)
        assert (logs[1].attempt_no, logs[1].latency_ms, logs[1].http_status, logs[1].finish_reason, logs[1].usage_json) == (
            2, 750, None, None, None,
        )
        assert json.loads(logs[1].diagnostics_json)["http_attempt"] == 2
    finally:
        provider_adapters.set_perplexity_jitter_provider(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_vision_timeout_during_retry_backoff_skips_fictitious_row(telemetry_db, monkeypatch, platform):
    clock = _install_fake_monotonic(monkeypatch, 3000.0)
    orig_tg_run = ai_integration.run_coro_with_timeout
    orig_max_run = max_ai.run_coro_with_timeout
    calls = [0]

    async def short_tg(coro, timeout_seconds=None, **kwargs):
        return await orig_tg_run(coro, 0.04)

    async def short_max(coro, timeout_seconds=None, **kwargs):
        return await orig_max_run(coro, timeout_sec=0.04)

    async def fake_post(self, url, *args, **kwargs):
        calls[0] += 1
        clock[0] += 0.5
        return httpx.Response(
            503,
            json={"error": {"message": "busy"}, "usage": {"prompt_tokens": 410, "completion_tokens": 5}},
        )

    async def hang_sleep(delay):
        clock[0] += 1.0
        await asyncio.Event().wait()

    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        _configure_all_provider_keys(cfg)
        cfg.vision_provider = "OpenRouter"
        cfg.vision_model = "deepseek/deepseek-v4.1-flash"
        cfg.allow_vision_fallback = False
        await session.commit()

    monkeypatch.setattr(ai_integration, "run_coro_with_timeout", short_tg)
    monkeypatch.setattr(max_ai, "run_coro_with_timeout", short_max)
    monkeypatch.setattr(asyncio, "sleep", hang_sleep)

    uid = 101 if platform == "telegram" else MAX_ID_OFFSET + 505
    ctx = VisionExecutionContext(user_id=uid, dialogue_id=1, topic_id=1, platform=platform, bot=None)
    with patch.object(httpx.AsyncClient, "post", fake_post):
        if platform == "telegram":
            with pytest.raises(ai_integration.AIServiceError):
                await ai_integration.analyze_image_content(b"\xff\xd8\xff\xe0img", "Опиши", execution_context=ctx)
        else:
            with pytest.raises(max_ai.AIServiceError):
                await max_ai.analyze_image(uid, b"\xff\xd8\xff\xe0img", "Опиши", execution_context=ctx)

    async with telemetry_db() as session:
        v_logs = (await session.scalars(select(AILog).where(AILog.request_type == "vision").order_by(AILog.id.asc()))).all()
    assert calls[0] == 1 and len(v_logs) == 1
    assert (v_logs[0].attempt_no, v_logs[0].http_status, v_logs[0].latency_ms, v_logs[0].prompt_tokens) == (1, 503, 500, 410)
    assert json.loads(v_logs[0].diagnostics_json)["retry_aborted_during_backoff"] is True


# ---------------------------------------------------------------------------
# All supported providers normalization, chat, vision, errors, fallback, & legacy xAI
# ---------------------------------------------------------------------------

def test_provider_registry_and_native_usage_normalization_matrix():
    assert ALL_PROVIDERS == ("Gemini", "Claude", "OpenAI", "Deepseek", "KIE", "OpenRouter", "Perplexity")
    assert "xAI" not in ALL_PROVIDERS and PROVIDER_DEEPGRAM not in ALL_PROVIDERS

    # Claude: input_tokens / output_tokens / cache_read_input_tokens; cache_creation stays in usage_json only
    claude_msg = _make_claude_message(
        stop_reason="end_turn",
        usage_kwargs={
            "input_tokens": 1000,
            "output_tokens": 250,
            "cache_read_input_tokens": 600,
            "cache_creation_input_tokens": 150,
        },
    )
    claude_usage = extract_provider_usage(claude_msg)
    assert claude_usage["cache_creation_input_tokens"] == 150
    assert extract_provider_finish_reason(claude_msg) == "end_turn"
    assert extract_usage_token_counts(claude_usage) == {
        "prompt_tokens": 1000,
        "cached_tokens": 600,
        "completion_tokens": 250,
        "reasoning_tokens": None,
    }

    # Gemini camelCase & snake_case, thoughts-only MAX_TOKENS, promptFeedback.blockReason
    gem_resp = {
        "candidates": [{"finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 700,
            "cachedContentTokenCount": 0,
            "candidatesTokenCount": 140,
            "thoughtsTokenCount": 320,
            "totalTokenCount": 1160,
        },
    }
    assert extract_provider_finish_reason(gem_resp) == "STOP"
    assert extract_usage_token_counts(extract_provider_usage(gem_resp)) == {
        "prompt_tokens": 700,
        "cached_tokens": 0,
        "completion_tokens": 140,
        "reasoning_tokens": 320,
    }
    gem_thoughts_only = {
        "candidates": [{"finishReason": "MAX_TOKENS"}],
        "usage_metadata": {"prompt_token_count": 500, "thoughts_token_count": 512},
    }
    assert extract_usage_token_counts(extract_provider_usage(gem_thoughts_only)) == {
        "prompt_tokens": 500,
        "cached_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": 512,
    }
    assert extract_provider_finish_reason({"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}}) == "SAFETY"

    # Responses API / Perplexity
    resp_api = {
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "usage": {
            "input_tokens": 450,
            "output_tokens": 80,
            "input_tokens_details": {"cached_tokens": 100},
            "output_tokens_details": {"reasoning_tokens": 60},
        },
    }
    assert extract_provider_finish_reason(resp_api) == "max_output_tokens"
    assert extract_usage_token_counts(extract_provider_usage(resp_api)) == {
        "prompt_tokens": 450,
        "cached_tokens": 100,
        "completion_tokens": 80,
        "reasoning_tokens": 60,
    }
    assert extract_provider_finish_reason({"status": "completed"}) == "completed"
    # Non-Responses generic status must not be mistaken for finish_reason
    assert extract_provider_finish_reason({"status": "ok"}) is None

    # Bare MagicMock safety: never emits '<MagicMock ...>' or fake usage
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock()]
    assert extract_provider_finish_reason(mock_resp) is None
    assert extract_provider_usage(mock_resp) is None


ALL_PROVIDER_CHAT_CASES = [
    pytest.param(
        "OpenAI", "gpt-5.6-terra", "openai_sdk",
        {"prompt_tokens": 800, "completion_tokens": 120, "total_tokens": 920,
         "prompt_tokens_details": {"cached_tokens": 256}, "completion_tokens_details": {"reasoning_tokens": 48}},
        "stop", (800, 256, 120, 48), "total_tokens", "followup",
        id="openai-chat-followup",
    ),
    pytest.param(
        "Deepseek", "deepseek-v4-flash", "openai_sdk",
        _realistic_deepseek_usage(),
        "stop", (4200, 3072, 1150, 820), "prompt_cache_hit_tokens", "chat",
        id="deepseek-chat",
    ),
    pytest.param(
        "OpenRouter", "x-ai/grok-4.7", "openrouter_http",
        _realistic_openrouter_usage(),
        "stop", (5100, 2048, 900, 610), "cost", "chat",
        id="openrouter-grok-chat",
    ),
    pytest.param(
        "Claude", "claude-sonnet-5", "claude_sdk",
        {"input_tokens": 1500, "output_tokens": 400, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 200},
        "end_turn", (1500, 1000, 400, None), "cache_creation_input_tokens", "chat",
        id="claude-chat",
    ),
    pytest.param(
        "Gemini", "gemini-3.7-flash", "gemini_http",
        {"promptTokenCount": 950, "candidatesTokenCount": 210, "cachedContentTokenCount": 300, "thoughtsTokenCount": 180, "totalTokenCount": 1340},
        "STOP", (950, 300, 210, 180), "totalTokenCount", "chat",
        id="gemini-chat",
    ),
    pytest.param(
        "KIE", "gemini-3-flash", "kie_openai_json",
        {"prompt_tokens": 600, "completion_tokens": 90, "prompt_tokens_details": {"cached_tokens": 128}, "completion_tokens_details": {"reasoning_tokens": 0}},
        "stop", (600, 128, 90, 0), "prompt_tokens", "chat",
        id="kie-openai-chat",
    ),
    pytest.param(
        "KIE", "claude-haiku-4-5", "kie_anthropic_wrapped",
        {"input_tokens": 720, "output_tokens": 150, "cache_read_input_tokens": 360},
        "end_turn", (720, 360, 150, None), "cache_read_input_tokens", "chat",
        id="kie-anthropic-wrapped",
    ),
    pytest.param(
        "KIE", "gpt-5-6-luna", "kie_responses_json",
        {"input_tokens": 1100, "output_tokens": 260, "input_tokens_details": {"cached_tokens": 400}, "output_tokens_details": {"reasoning_tokens": 95}},
        "completed", (1100, 400, 260, 95), "input_tokens", "chat",
        id="kie-responses-json",
    ),
    pytest.param(
        "KIE", "grok-4-3", "kie_responses_sse",
        {"input_tokens": 1300, "output_tokens": 310, "input_tokens_details": {"cached_tokens": 500}, "output_tokens_details": {"reasoning_tokens": 140}},
        "completed", (1300, 500, 310, 140), "output_tokens_details", "chat",
        id="kie-grok-responses-sse",
    ),
    pytest.param(
        "KIE", "gemini-3-7-flash", "kie_gemini_sse",
        {"promptTokenCount": 880, "candidatesTokenCount": 190, "cachedContentTokenCount": 220, "thoughtsTokenCount": 110},
        "STOP", (880, 220, 190, 110), "thoughtsTokenCount", "chat",
        id="kie-gemini-sse",
    ),
    pytest.param(
        "Perplexity", "fast", "perplexity_http",
        {"input_tokens": 540, "output_tokens": 175, "input_tokens_details": {"cached_tokens": 64},
         "output_tokens_details": {"reasoning_tokens": 30}, "citation_tokens": 90, "num_search_queries": 2,
         "cost": {"total_cost": 0.0042}, "reasoning": HIDDEN_REASONING, "api_key": "pplx-test-secret-77778888"},
        "completed", (540, 64, 175, 30), "citation_tokens", "chat",
        id="perplexity-chat",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
@pytest.mark.parametrize(
    "provider,model,kind,usage_payload,expected_finish,expected_counts,expected_key,req_type",
    ALL_PROVIDER_CHAT_CASES,
)
async def test_all_supported_providers_chat_persist_and_export_usage(
    telemetry_db, monkeypatch, platform, provider, model, kind, usage_payload, expected_finish, expected_counts, expected_key, req_type
):
    clock = _install_fake_monotonic(monkeypatch, 500.0)
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        _configure_all_provider_keys(cfg)
        cfg.provider = provider
        cfg.allow_fallback = False
        if provider == "KIE":
            cfg.kie_model = model
        elif provider == "OpenRouter":
            cfg.openrouter_model = model
        elif provider == "Perplexity":
            cfg.perplexity_model = model
        await session.commit()

    async def fake_openai_create(**kwargs):
        clock[0] += 0.5
        return _make_deepseek_completion(content=f"OK {provider}", model=model, finish_reason=expected_finish, usage=usage_payload)

    async def fake_claude_create(**kwargs):
        clock[0] += 0.5
        return _make_claude_message(text_val="OK Claude", stop_reason=expected_finish, model=model, usage_kwargs=usage_payload)

    async def fake_http_post(self, url, *args, **kwargs):
        clock[0] += 0.5
        if kind == "openrouter_http":
            return httpx.Response(200, json={"choices": [{"finish_reason": expected_finish, "message": {"content": "OK OR"}}], "usage": usage_payload})
        if kind == "gemini_http":
            return httpx.Response(200, json={"candidates": [{"finishReason": expected_finish, "content": {"parts": [{"text": "OK Gem"}]}}], "usageMetadata": usage_payload})
        if kind == "kie_openai_json":
            return httpx.Response(200, json={"choices": [{"finish_reason": expected_finish, "message": {"content": "OK KIE OAI"}}], "usage": usage_payload})
        if kind == "kie_anthropic_wrapped":
            return httpx.Response(200, json={"code": 200, "msg": "success", "data": {"content": [{"type": "text", "text": "OK KIE Claude"}], "stop_reason": expected_finish, "usage": usage_payload}})
        if kind == "kie_responses_json":
            return httpx.Response(200, json={"status": "completed", "output_text": "OK KIE Resp", "usage": usage_payload})
        if kind == "kie_responses_sse":
            sse = (
                'data: {"type":"response.output_text.delta","delta":"OK KIE Grok"}\n\n'
                f'data: {json.dumps({"type": "response.completed", "response": {"status": "completed", "usage": usage_payload}})}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        if kind == "kie_gemini_sse":
            sse = (
                'data: {"candidates":[{"content":{"parts":[{"text":"OK KIE Gem"}]}}]}\n\n'
                f'data: {json.dumps({"candidates": [{"finishReason": "STOP"}], "usageMetadata": usage_payload})}\n\n'
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        if kind == "perplexity_http":
            return httpx.Response(200, json={"id": "resp-p1", "status": "completed", "output_text": "OK PPLX", "usage": usage_payload})
        raise AssertionError(f"Unhandled kind: {kind}")

    from tests.anthropic_stream_helpers import patch_anthropic_messages
    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=fake_openai_create), \
         patch_anthropic_messages(side_effect=fake_claude_create), \
         patch.object(httpx.AsyncClient, "post", fake_http_post):
        if platform == "telegram":
            res = await ai_integration.get_ai_response(101, "test prompt", "Алиса", "female", request_type=req_type)
            reply = res[0] if isinstance(res, tuple) else res
        else:
            reply = await max_ai.get_ai_response(MAX_ID_OFFSET + 505, "test prompt", request_type=req_type)

    assert reply and reply.startswith("OK")
    async with telemetry_db() as session:
        logs = (await session.scalars(select(AILog).where(AILog.platform == platform).order_by(AILog.id.asc()))).all()
    assert len(logs) == 1
    row = logs[0]
    assert (row.status, row.attempt_no, row.attempt_role, row.request_type, row.http_status, row.finish_reason, row.latency_ms) == (
        "success", 1, "primary", req_type, 200, expected_finish, 500,
    )
    assert row.provider.lower() == provider.lower()
    assert row.model == model
    assert (row.prompt_tokens, row.cached_tokens, row.completion_tokens, row.reasoning_tokens) == expected_counts
    parsed = parse_ai_log_usage(row)
    assert parsed is not None and expected_key in parsed
    assert "reasoning" not in parsed
    if "api_key" in parsed:
        assert parsed["api_key"] == "[REDACTED]"
    _assert_no_secrets_or_hidden(row.usage_json, row.request_payload, row.diagnostics_json)
    assert "pplx-test-secret-77778888" not in (row.usage_json or "")
    manifest = ai_log_usage_manifest_fields(row)
    assert manifest["finish_reason"] == expected_finish
    assert manifest["prompt_tokens"] == expected_counts[0]
    txt = build_ai_attempt_txt_file(row)
    assert f"Finish Reason: {expected_finish}" in txt
    assert f"Prompt Tokens: {expected_counts[0]}" in txt


def test_all_registry_providers_are_covered_by_parametrized_matrix():
    covered = {param.values[0] for param in ALL_PROVIDER_CHAT_CASES}
    assert set(ALL_PROVIDERS) == covered


@pytest.mark.asyncio
async def test_legacy_telegram_xai_adapter_path_captures_usage(telemetry_db):
    capture: dict = {}
    usage = {
        "prompt_tokens": 320,
        "completion_tokens": 64,
        "total_tokens": 384,
        "prompt_tokens_details": {"cached_tokens": 64},
        "completion_tokens_details": {"reasoning_tokens": 16},
    }

    async def fake_create(**kwargs):
        return _make_deepseek_completion(content="OK xAI", model="gpt-5.6-terra", finish_reason="stop", usage=usage)

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=fake_create):
        text_out = await ai_integration._call_openai_api(
            "sk-xai-legacy-key-123456",
            "gpt-5.6-terra",
            [],
            "",
            "sys",
            request_capture=capture,
            request_layout=AIRequestLayout(stable_system_prompt="sys", current_user_content="hi"),
        )
    assert text_out == "OK xAI"
    assert capture["http_status"] == 200
    assert capture["finish_reason"] == "stop"
    assert extract_usage_token_counts(capture["usage"]) == {
        "prompt_tokens": 320,
        "cached_tokens": 64,
        "completion_tokens": 64,
        "reasoning_tokens": 16,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_all_providers_errors_partial_usage_timeouts_and_fallback(telemetry_db, monkeypatch, platform):
    clock = _install_fake_monotonic(monkeypatch, 4000.0)

    async def _reset_logs():
        async with telemetry_db() as session:
            await session.execute(text("DELETE FROM ai_logs"))
            await session.commit()

    async def _rows():
        async with telemetry_db() as session:
            return (await session.scalars(select(AILog).where(AILog.platform == platform).order_by(AILog.id.asc()))).all()

    # 1. Gemini HTTP 429 (no usage) -> Claude fallback with stop_reason='max_tokens' & partial usage (no cache)
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        _configure_all_provider_keys(cfg)
        cfg.provider = "Gemini"
        cfg.allow_fallback = True
        cfg.fallback_provider = "Claude"
        cfg.fallback_model = "claude-sonnet-5"
        await session.commit()

    async def gem_429(self, url, *args, **kwargs):
        clock[0] += 0.25
        return httpx.Response(429, json={"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})

    async def claude_partial(**kwargs):
        clock[0] += 0.75
        return _make_claude_message(
            text_val="Обрезано",
            stop_reason="max_tokens",
            usage_kwargs={"input_tokens": 400, "output_tokens": 100},
        )

    from tests.anthropic_stream_helpers import patch_anthropic_messages
    with patch.object(httpx.AsyncClient, "post", gem_429), \
         patch_anthropic_messages(side_effect=claude_partial):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
            await _run_chat(platform, "gem fail claude ok")

    r_gem, r_cl1, r_cl2 = await _rows()
    assert (r_gem.attempt_no, r_gem.attempt_role, r_gem.http_status, r_gem.latency_ms, r_gem.usage_json) == (
        1, "primary", 429, 250, None,
    )
    assert (r_cl1.attempt_no, r_cl1.attempt_role, r_cl1.status, r_cl1.error_classification, r_cl1.finish_reason, r_cl1.latency_ms, r_cl1.prompt_tokens, r_cl1.cached_tokens, r_cl1.completion_tokens, r_cl1.reasoning_tokens) == (
        2, "fallback", "error", "output_budget_exhausted", "max_tokens", 750, 400, None, 100, None,
    )
    assert (r_cl2.attempt_no, r_cl2.attempt_role, r_cl2.status, r_cl2.error_classification, r_cl2.finish_reason, r_cl2.latency_ms, r_cl2.prompt_tokens, r_cl2.cached_tokens, r_cl2.completion_tokens, r_cl2.reasoning_tokens) == (
        3, "fallback", "error", "output_budget_exhausted", "max_tokens", 750, 400, None, 100, None,
    )
    assert "cache_read_input_tokens" not in json.loads(r_cl1.usage_json)

    # 2. Gemini SAFETY block (empty candidates) preserves promptFeedback.blockReason & usageMetadata
    await _reset_logs()
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "Gemini"
        cfg.allow_fallback = False
        await session.commit()

    async def gem_safety(self, url, *args, **kwargs):
        return httpx.Response(200, json={
            "candidates": [],
            "promptFeedback": {"blockReason": "SAFETY"},
            "usageMetadata": {"promptTokenCount": 180, "thoughtsTokenCount": 50},
        })

    with patch.object(httpx.AsyncClient, "post", gem_safety):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
            await _run_chat(platform, "gem safety")
    r = (await _rows())[0]
    assert (r.http_status, r.finish_reason, r.prompt_tokens, r.completion_tokens, r.reasoning_tokens) == (
        200, "SAFETY", 180, None, 50,
    )

    # 3. OpenAI empty choices with usage -> saved; OpenAI APITimeoutError -> timeout, NULL usage
    await _reset_logs()
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "OpenAI"
        cfg.allow_fallback = False
        await session.commit()

    async def oai_empty(**kwargs):
        return SimpleNamespace(
            choices=[],
            usage=CompletionUsage(prompt_tokens=210, completion_tokens=0, total_tokens=210),
        )

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=oai_empty):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError, IndexError)):
            await _run_chat(platform, "oai empty")
    r = (await _rows())[0]
    assert (r.status, r.http_status, r.prompt_tokens, r.completion_tokens, r.cached_tokens) == ("error", 200, 210, 0, None)
    assert "accepted_prediction_tokens" not in json.loads(r.usage_json)

    await _reset_logs()

    async def oai_timeout(**kwargs):
        raise APITimeoutError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))

    with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=oai_timeout):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError, APITimeoutError)):
            await _run_chat(platform, "oai timeout")
    r = (await _rows())[0]
    assert (r.status, r.error_classification, r.usage_json, r.finish_reason) == ("error", "timeout", None, None)

    # 4. Perplexity incomplete (max_output_tokens) preserves usage & finish_reason
    await _reset_logs()
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "Perplexity"
        cfg.perplexity_model = "fast"
        await session.commit()

    async def pplx_incomplete(self, url, *args, **kwargs):
        return httpx.Response(200, json={
            "id": "resp-inc",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "usage": {"input_tokens": 500, "output_tokens": 4096},
        })

    with patch.object(httpx.AsyncClient, "post", pplx_incomplete):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
            await _run_chat(platform, "pplx inc")
    r = (await _rows())[0]
    assert (r.http_status, r.error_classification, r.finish_reason, r.prompt_tokens, r.completion_tokens) == (
        200, "output_budget_exhausted", "max_output_tokens", 500, 4096,
    )

    # 5. KIE grok-4-3 SSE incomplete with empty text preserves finish_reason & usage
    await _reset_logs()
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "KIE"
        cfg.kie_model = "grok-4-3"
        await session.commit()

    async def kie_sse_inc(self, url, *args, **kwargs):
        sse = (
            'data: {"type":"response.incomplete","response":{"status":"incomplete",'
            '"incomplete_details":{"reason":"max_output_tokens"},'
            '"usage":{"input_tokens":222,"output_tokens":333}}}\n\n'
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    with patch.object(httpx.AsyncClient, "post", kie_sse_inc):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
            await _run_chat(platform, "kie sse inc")
    r = (await _rows())[0]
    assert (r.http_status, r.finish_reason, r.prompt_tokens, r.completion_tokens) == (200, "max_output_tokens", 222, 333)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ("telegram", "max"))
async def test_all_vision_providers_and_gemini_error_parity(telemetry_db, platform):
    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        _configure_all_provider_keys(cfg)
        await session.commit()

    uid = 101 if platform == "telegram" else MAX_ID_OFFSET + 505
    ctx = VisionExecutionContext(user_id=uid, dialogue_id=1, topic_id=1, platform=platform, bot=None)

    async def _run_vision():
        if platform == "telegram":
            return await ai_integration.analyze_image_content(b"\xff\xd8\xff\xe0img", "Опиши", execution_context=ctx)
        return await max_ai.analyze_image(uid, b"\xff\xd8\xff\xe0img", "Опиши", execution_context=ctx)

    # OpenAI, Claude, Gemini, KIE vision success
    async def fake_oai(**kwargs):
        return _make_deepseek_completion(
            content="OAI vis",
            model="gpt-5.6-terra",
            usage={"prompt_tokens": 400, "completion_tokens": 50, "total_tokens": 450, "prompt_tokens_details": {"cached_tokens": 100}},
        )

    async def fake_claude(**kwargs):
        return _make_claude_message(
            text_val="CL vis",
            stop_reason="end_turn",
            usage_kwargs={"input_tokens": 500, "output_tokens": 60, "cache_read_input_tokens": 200},
        )

    async def fake_http(self, url, *args, **kwargs):
        if "file-stream-upload" in str(url):
            return httpx.Response(200, json={"code": 200, "data": {"downloadUrl": "https://cdn.kie.example/i.jpg"}})
        if "generativelanguage" in str(url):
            return httpx.Response(200, json={
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "GEM vis"}]}}],
                "usageMetadata": {"promptTokenCount": 600, "candidatesTokenCount": 70, "thoughtsTokenCount": 80},
            })
        return httpx.Response(200, json={
            "code": 200,
            "data": {
                "choices": [{"finish_reason": "stop", "message": {"content": "KIE vis"}}],
                "usage": {"prompt_tokens": 700, "completion_tokens": 80},
            },
        })

    for prov, mod in (("OpenAI", "gpt-5.6-terra"), ("Claude", "claude-sonnet-5"), ("Gemini", "gemini-3.7-flash"), ("KIE", "gemini-2.5-flash")):
        async with telemetry_db() as session:
            cfg = await session.get(AIConfig, 1)
            cfg.vision_provider = prov
            cfg.vision_model = mod
            cfg.allow_vision_fallback = False
            await session.commit()
        from tests.anthropic_stream_helpers import patch_anthropic_messages
        with patch("openai.resources.chat.completions.AsyncCompletions.create", side_effect=fake_oai), \
             patch_anthropic_messages(side_effect=fake_claude), \
             patch.object(httpx.AsyncClient, "post", fake_http):
            assert await _run_vision()

    # Gemini vision SAFETY error preserves usageMetadata & finishReason on BOTH TG and MAX (rejection does not fallback)
    async def fake_gem_err(self, url, *args, **kwargs):
        return httpx.Response(200, json={
            "candidates": [{"finishReason": "SAFETY"}],
            "usageMetadata": {"promptTokenCount": 333, "thoughtsTokenCount": 44},
        })

    async with telemetry_db() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.vision_provider = "Gemini"
        cfg.vision_model = "gemini-3.7-flash"
        cfg.allow_vision_fallback = True
        cfg.vision_fallback_provider = "Claude"
        cfg.vision_fallback_model = "claude-sonnet-5"
        await session.commit()

    with patch.object(httpx.AsyncClient, "post", fake_gem_err):
        with pytest.raises((ai_integration.AIServiceError, max_ai.AIServiceError)):
            await _run_vision()

    # Gemini vision MAX_TOKENS/503 error triggers Claude vision fallback
    async def fake_gem_503(self, url, *args, **kwargs):
        return httpx.Response(503, json={"error": {"code": 503, "message": "unavailable"}})

    from tests.anthropic_stream_helpers import patch_anthropic_messages
    with patch.object(httpx.AsyncClient, "post", fake_gem_503), \
         patch_anthropic_messages(side_effect=fake_claude):
        assert await _run_vision() == "CL vis"

    async with telemetry_db() as session:
        v_logs = (await session.scalars(select(AILog).where(AILog.request_type == "vision", AILog.platform == platform).order_by(AILog.id.asc()))).all()
    assert len(v_logs) == 7
    assert [(l.provider, l.status, l.attempt_role, l.finish_reason, l.prompt_tokens, l.cached_tokens, l.completion_tokens, l.reasoning_tokens) for l in v_logs] == [
        ("OpenAI", "success", "primary", "stop", 400, 100, 50, None),
        ("Claude", "success", "primary", "end_turn", 500, 200, 60, None),
        ("Gemini", "success", "primary", "STOP", 600, None, 70, 80),
        ("KIE", "success", "primary", "stop", 700, None, 80, None),
        ("Gemini", "error", "primary", "SAFETY", 333, None, None, 44),
        ("Gemini", "error", "primary", None, None, None, None, None),
        ("Claude", "success", "fallback", "end_turn", 500, 200, 60, None),
    ]
    assert "accepted_prediction_tokens" not in json.loads(v_logs[0].usage_json)
