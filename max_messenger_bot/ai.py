from __future__ import annotations

import asyncio
import base64
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import tempfile
import time
from datetime import datetime
from typing import Any
import uuid

import anthropic
import httpx
import google.generativeai as genai  # noqa: F401
from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.orm import selectinload
import gemini_image
import kie_image_inputs

from prompt_blocks import MAX_CAPABILITIES, format_media_edit_sources
from media_scope import load_available_media
from ai_integration import _build_ai_attempt
from ai_log_context import (
    apply_ai_log_context,
    build_retry_backoff_abort_diagnostics,
    capture_provider_response_metadata,
    extract_attempt_response_metadata,
    extract_provider_finish_reason,
    extract_provider_usage,
    is_waiting_for_retry_backoff,
    merge_http_attempt_diagnostics,
    record_ai_attempt_log,
    record_retry_attempt_logs,
    resolve_final_attempt_latency_ms,
)
from ai_request_builder import (
    ActivityTracker,
    build_conversational_request_layout,
    build_isolated_request_layout,
    get_user_ai_activity_gaps,
)
from .legacy import AIConfig, KnowledgeBase, Message as DBMessage, Topic, User, async_session_maker
from .legacy import AILog
from .logging_utils import configure_logging, get_ai_logger
from automation_engine import apply_service_data_blocks, build_runtime_automation_context, persist_service_data_blocks
from user_metadata import extract_service_data_details, service_data_diagnostics
from memory_mode import MEMORY_MODE_TOPIC, build_history_scope, get_memory_mode, normalize_memory_mode
from result_history import ai_history_role_filter, select_ai_history_messages
from error_reporting import (
    classify_ai_error,
    classify_external_error,
    exception_summary,
    extract_error_metadata,
    root_cause_exception,
    send_ai_fallback_used_alert,
    send_output_budget_exhausted_alert,
    send_terminal_ai_failure_alert,
)
from vector_store import search_relevant_chunks
from translation_service import resolve_user_effective_locale
from provider_models import (
    ALL_TRANSCRIPTION_PROVIDERS,
    DEEPGRAM_DEFAULT_MODEL,
    DEFAULT_KIE_TRANSCRIPTION_MODEL,
    DEFAULT_OPENAI_TRANSCRIPTION_MODEL,
    PROVIDER_CLAUDE,
    PROVIDER_DEEPSEEK,
    PROVIDER_GEMINI,
    PROVIDER_KIE,
    PROVIDER_OPENAI,
    PROVIDER_OPENROUTER,
    PROVIDER_PERPLEXITY,
    PROVIDER_DEEPGRAM,
    ModelUnavailableError,
    ensure_model_available,
    get_chat_output_token_limit,
    get_default_model,
    get_capability_providers,
    get_provider_vision_max_tokens,
    get_selectable_models,
    inspect_deepseek_response,
    is_retired_model,
    normalize_deepseek_model,
    should_omit_claude_sampling,
    validate_model_selection,
)
from provider_adapters import (
    ProviderAdapterError,
    anthropic_capture_payload,
    build_openrouter_vision_layout,
    build_safe_deepseek_response_payload,
    build_safe_openai_compat_response_payload,
    call_deepgram,
    call_openrouter,
    call_perplexity,
    close_async_client,
    extract_anthropic_message_text,
    extract_gemini_candidate_text,
    normalize_provider_error_classification,
    redact_gemini_thought_parts,
    send_anthropic_message,
)
from vision_reliability import (
    VisionDeadlineTracker,
    VisionExecutionContext,
    attach_error_metadata,
    build_vision_httpx_timeout,
    order_kie_vision_candidates,
    resolve_effective_vision_fallback,
    run_coro_with_timeout,
    sanitize_vision_request_payload,
    sanitize_vision_text,
    should_retry_kie_vision_model,
    should_retry_kie_vision_upload,
    should_use_vision_provider_fallback,
)
from ai_request_context import (
    AIRequestLayout,
    _capture_ai_request,
    build_anthropic_system,
    build_gemini_contents,
    build_gemini_system_parts,
    build_openai_chat_messages,
    extract_effective_provider_and_model,
    neutralize_stable_prompt,
    normalize_request_messages,
)
from ai_model_settings import (
    resolve_fallback_timeout,
    resolve_model_settings,
    resolve_primary_timeout,
    resolve_reported_output_budget,
    wire_max_output_tokens,
    wire_reasoning_effort,
    wire_temperature,
)
from ai_retry_policy import (
    MAX_FALLBACK_AUTO_RETRY_ATTEMPTS,
    is_fallback_auto_retryable,
    is_truncated_finish_reason,
)
from kie_chat import (
    build_kie_chat_request,
    extract_kie_chat_response_metadata,
    extract_kie_chat_response_text,
    extract_kie_chat_text,
    kie_error_classification,
    is_kie_error_payload,
    is_kie_insufficient_balance,
)

configure_logging()
log = get_ai_logger("service")


class AIServiceError(RuntimeError):
    pass


class AIResponseError(AIServiceError):
    """Provider returned an invalid or empty text response."""
    pass


class InsufficientBalanceError(AIServiceError):
    pass


def _wrap_provider_adapter_error(exc: ProviderAdapterError) -> AIServiceError:
    from provider_failures import attach_failure
    if getattr(exc, "failure", None) is not None:
        classification = exc.failure.classification
    else:
        classification = normalize_provider_error_classification(getattr(exc, "classification", "provider"))
    if classification == "insufficient_balance_quota":
        error_type: type[AIServiceError] = InsufficientBalanceError
    elif classification in {"empty_response", "invalid_response", "malformed_response", "output_budget_exhausted"}:
        error_type = AIResponseError
    else:
        error_type = AIServiceError
    error = error_type(str(exc))
    if getattr(exc, "failure", None) is not None:
        attach_failure(error, exc.failure)
    error.classification = classification
    error.http_status = getattr(exc, "http_status", None)
    if getattr(exc, "provider_response_payload", None) is not None:
        error.provider_response_payload = exc.provider_response_payload
    if getattr(exc, "provider_error_message", None) is not None:
        error.provider_error_message = exc.provider_error_message
    if getattr(exc, "request_id", None) is not None:
        error.request_id = exc.request_id
    if getattr(exc, "proxy_used", None) is not None:
        error.proxy_used = exc.proxy_used
    if getattr(exc, "proxy_source", None) is not None:
        error.proxy_source = exc.proxy_source
    if getattr(exc, "finish_reason", None) is not None:
        error.finish_reason = exc.finish_reason
    if getattr(exc, "usage", None) is not None:
        error.usage = exc.usage
    return error


def _normalize_provider_exception(exception: Exception, *, provider: str, operation: str, prefix: str) -> Exception:
    from provider_failures import attach_failure, normalize_exception

    failure = normalize_exception(exception, provider, operation)
    error_type = AIResponseError if failure.classification in {
        "empty_response", "invalid_response", "output_budget_exhausted",
    } else AIServiceError
    if failure.classification == "insufficient_balance_quota":
        error_type = InsufficientBalanceError
    error = error_type(f"{prefix}: {failure.provider_error_message or exception_summary(exception)}")
    attach_failure(error, failure)
    error.provider = provider
    error.operation = operation
    return error


def _raise_gemini_payload_failure(
    payload: Any,
    *,
    status: int,
    operation: str,
    prefix: str,
    request_capture: dict | None = None,
    headers: Any = None,
) -> None:
    from provider_failures import attach_failure, parse_provider_failure, safe_message

    failure = parse_provider_failure("Gemini", operation, status, payload, headers or {})
    if failure is None:
        return
    safe_payload = redact_gemini_thought_parts(payload)
    if request_capture is not None:
        request_capture.update(failure.diagnostics())
        try:
            request_capture["provider_response_payload"] = safe_message(
                json.dumps(safe_payload, ensure_ascii=False, default=str),
                4000,
            )
        except Exception:
            pass
    error_type = AIResponseError if failure.classification in {
        "empty_response", "invalid_response", "output_budget_exhausted",
    } else AIServiceError
    error = error_type(f"{prefix}: {failure.provider_error_message or failure.detail_code}")
    attach_failure(error, failure)
    if isinstance(payload, dict):
        if getattr(error, "finish_reason", None) is None:
            parsed_finish = extract_provider_finish_reason(payload)
            if parsed_finish is not None:
                error.finish_reason = parsed_finish
        if getattr(error, "usage", None) is None:
            parsed_usage = extract_provider_usage(payload)
            if parsed_usage is not None:
                error.usage = parsed_usage
    try:
        error.provider_response_payload = safe_message(
            json.dumps(safe_payload, ensure_ascii=False, default=str),
            4000,
        )
    except Exception:
        pass
    raise error


def _validate_text_response(response_text: object, *, provider: str) -> str:
    if not isinstance(response_text, str) or not response_text.strip():
        err = AIResponseError(f"{provider} returned an empty or invalid text response")
        err.provider_response_payload = str(response_text) if response_text else None
        err.classification = "empty_response"
        raise err
    return response_text



def _resolve_temperature(config, default: float = 0.7) -> float:
    value = getattr(config, "temperature", None) if config is not None else None
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _resolve_log_model(ai_config: AIConfig, provider: str | None) -> str:
    provider_key = (provider or "").strip().lower()
    model_field = "claude_model" if provider_key in {"claude", "anthropic"} else f"{provider_key}_model"
    model = getattr(ai_config, model_field, None)
    if not model:
        try:
            model = get_default_model(provider_key, channel="chat")
        except Exception:
            model = None
    if provider_key == "deepseek" and model:
        model = normalize_deepseek_model(str(model))
    return str(model or "—")


def _extract_effective_provider_and_model(
    request_capture: dict | None,
    default_provider: str,
    default_model: str,
) -> tuple[str, str]:
    return extract_effective_provider_and_model(
        request_capture,
        default_provider=default_provider,
        default_model=default_model,
        channel="chat",
    )


_CURRENT_AI_CONTEXT = object()


def _build_max_history_scope(
    user: User,
    memory_mode: str,
    topic_id: int | None | object = _CURRENT_AI_CONTEXT,
    dialogue_id: int | None = None,
):
    active_topic_id = user.current_topic_id if topic_id is _CURRENT_AI_CONTEXT else topic_id
    active_dialogue_id = dialogue_id or user.current_dialogue_id
    if memory_mode == MEMORY_MODE_TOPIC and active_topic_id is None:
        return (
            (DBMessage.user_id == user.id)
            & (DBMessage.dialogue_id == (active_dialogue_id or 1))
            & (DBMessage.topic_id.is_(None))
        )
    return build_history_scope(
        DBMessage,
        user.id,
        active_dialogue_id,
        active_topic_id,
        memory_mode,
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_configured_system_prompt(ai_config: AIConfig, topic_prompt_text: str | None) -> str:
    system_prompt_text = topic_prompt_text

    if not system_prompt_text:
        if getattr(ai_config, "prompt_mode", "text") == "file" and getattr(ai_config, "prompt_filename", None):
            try:
                file_path = PROJECT_ROOT / "system_prompts" / ai_config.prompt_filename
                with open(file_path, "r", encoding="utf-8") as f:
                    system_prompt_text = f.read()
            except Exception:
                system_prompt_text = ai_config.system_prompt
        else:
            system_prompt_text = ai_config.system_prompt

    return system_prompt_text or ""


def _build_user_system_prompt(user: User, ai_config: AIConfig, topic: Topic | None | object = _CURRENT_AI_CONTEXT) -> str:
    active_topic = user.current_topic if topic is _CURRENT_AI_CONTEXT else topic
    system_prompt = _load_configured_system_prompt(
        ai_config,
        active_topic.system_prompt if active_topic and active_topic.system_prompt else None,
    )
    if not system_prompt:
        system_prompt = "Ты полезный ИИ-помощник."
    return neutralize_stable_prompt(system_prompt)


def _build_client_runtime_context(user: User) -> str:
    user_name = getattr(user, "name", None) or getattr(user, "first_name", None) or "Не указано"
    user_gender = getattr(user, "gender", None) or "Не указан"
    lines = ["ДАННЫЕ КЛИЕНТА:", f"ИМЯ: {user_name}", f"ПОЛ: {user_gender}"]
    if getattr(user, "age", None):
        lines.append(f"ВОЗРАСТ: {user.age}")
    return "\n".join(lines)


def _legacy_layout(
    messages: list[dict] | None,
    system_prompt: str | None = "",
) -> AIRequestLayout:
    normalized = normalize_request_messages(messages)
    current_content = None
    if normalized and normalized[-1].role == "user":
        current_content = normalized[-1].content
        normalized = normalized[:-1]
    return AIRequestLayout(
        stable_system_prompt=neutralize_stable_prompt(system_prompt),
        history=normalized,
        current_user_content=current_content,
    )


async def _call_openai(
    api_key: str,
    model: str,
    messages: list[dict] | None,
    temperature: float | None,
    *,
    request_layout: AIRequestLayout | None = None,
    request_capture: dict | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_completion_tokens: int | None = None,
    timeout: float = 60.0,
) -> str:
    target_model = model or "gpt-5.6-terra"
    ensure_model_available(PROVIDER_OPENAI, target_model)
    base_url = os.getenv("BASE_URL_OPENAI", "https://api.openai.com/v1")
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
    try:
        payload: dict = {
            "model": target_model,
            "messages": build_openai_chat_messages(request_layout or _legacy_layout(messages)),
        }
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens
        if temperature is not None and not target_model.startswith("gpt-5.6"):
            payload["temperature"] = temperature
        _capture_ai_request(
            request_capture,
            provider="OpenAI",
            endpoint=f"{base_url.rstrip('/')}/chat/completions",
            payload=payload,
        )
        if activity_tracker is not None:
            try:
                await activity_tracker.mark_outbound_attempt_once()
            except Exception as act_err:
                log.warning("Failed to mark activity before outbound call: %s", act_err)
        response = await client.chat.completions.create(**payload)
        meta = capture_provider_response_metadata(request_capture, response, http_status=200)
        if response is None:
            err = AIResponseError("OpenAI вернул пустой ответ")
            err.classification = "empty_response"
            raise err
        choices = getattr(response, "choices", None)
        if not choices:
            err = AIResponseError("OpenAI вернул ответ без choices")
            err.classification = "empty_response"
            raise err
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None) or ""
        if (not isinstance(content, str) or not content.strip()) and is_truncated_finish_reason(meta["finish_reason"]):
            err = AIResponseError(f"OpenAI исчерпал лимит токенов вывода (finish_reason={meta['finish_reason']})")
            err.classification = "output_budget_exhausted"
            err.http_status = 200
            err.finish_reason = meta["finish_reason"]
            if meta["usage"] is not None:
                err.usage = meta["usage"]
            raise err
        return content if isinstance(content, str) else ""
    finally:
        await close_async_client(client)


async def _call_deepseek(
    api_key: str,
    model: str,
    messages: list[dict] | None,
    temperature: float | None,
    *,
    request_layout: AIRequestLayout | None = None,
    request_capture: dict | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
    thinking_enabled: bool | None = None,
    reasoning_effort: str | None = None,
    timeout: float = 60.0,
) -> str:
    normalized_model = normalize_deepseek_model(model)
    ensure_model_available(PROVIDER_DEEPSEEK, normalized_model)
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
    payload = {
        "model": normalized_model,
        "messages": build_openai_chat_messages(request_layout or _legacy_layout(messages)),
    }
    if max_output_tokens is not None:
        payload["max_tokens"] = max_output_tokens
    if temperature is not None:
        payload["temperature"] = temperature
    if reasoning_effort == "none":
        payload["extra_body"] = {"thinking": {"type": "disabled"}}
    elif reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
        payload["extra_body"] = {"thinking": {"type": "enabled"}}
    elif thinking_enabled is True:
        payload["extra_body"] = {"thinking": {"type": "enabled"}}
    elif thinking_enabled is False:
        payload["extra_body"] = {"thinking": {"type": "disabled"}}
    _capture_ai_request(
        request_capture,
        provider="Deepseek",
        endpoint=f"{base_url.rstrip('/')}/chat/completions",
        payload=payload,
    )
    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            log.warning("Failed to mark activity before outbound call: %s", act_err)
    try:
        response = await client.chat.completions.create(
            **payload,
        )
    finally:
        await close_async_client(client)
    visible_content, diagnostics = inspect_deepseek_response(
        response,
        model=normalized_model,
        platform="max",
    )
    usage = extract_provider_usage(response)
    if request_capture is not None:
        request_capture["http_status"] = 200
        request_capture["finish_reason"] = diagnostics.finish_reason
        if usage is not None:
            request_capture["usage"] = usage
    if diagnostics.output_budget_exhausted:
        log.warning(
            "DeepSeek output budget exhausted: provider=%s model=%s platform=%s finish_reason=%s "
            "visible_content_present=%s visible_content_length=%s "
            "reasoning_content_present=%s reasoning_content_length=%s "
            "output_budget_exhausted=%s",
            diagnostics.provider,
            diagnostics.model,
            diagnostics.platform,
            diagnostics.finish_reason,
            diagnostics.visible_content_present,
            diagnostics.visible_content_length,
            diagnostics.reasoning_content_present,
            diagnostics.reasoning_content_length,
            diagnostics.output_budget_exhausted,
        )
    if visible_content is not None:
        return visible_content

    safe_payload_str = build_safe_deepseek_response_payload(
        response,
        finish_reason=diagnostics.finish_reason,
        usage=usage,
    )
    if diagnostics.output_budget_exhausted:
        err = AIResponseError(
            f"Deepseek returned empty content (output budget exhausted: finish_reason={diagnostics.finish_reason}, reasoning_len={diagnostics.reasoning_content_length})"
        )
        err.http_status = 200
        err.finish_reason = diagnostics.finish_reason
        err.diagnostics = diagnostics
        err.provider_response_payload = safe_payload_str
        err.classification = "output_budget_exhausted"
        if usage is not None:
            err.usage = usage
        raise err

    err = AIResponseError("Deepseek returned an empty or invalid text response")
    err.http_status = 200
    err.finish_reason = diagnostics.finish_reason
    err.diagnostics = diagnostics
    err.provider_response_payload = safe_payload_str
    err.classification = "empty_response"
    if usage is not None:
        err.usage = usage
    raise err



async def _call_claude(
    api_key: str,
    model: str,
    messages: list[dict] | None,
    system_prompt: str,
    temperature: float | None,
    *,
    request_layout: AIRequestLayout | None = None,
    request_capture: dict | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
    timeout: float = 60.0,
) -> str:
    target_model = model or "claude-sonnet-5"
    ensure_model_available(PROVIDER_CLAUDE, target_model)
    layout = request_layout or _legacy_layout(messages, system_prompt)
    anthropic_messages = [
        {"role": message.role, "content": message.content}
        for message in layout.history
    ]
    if layout.current_user_content is not None:
        anthropic_messages.append({"role": "user", "content": layout.current_user_content})
    client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=0)
    try:
        payload: dict = {
            "model": target_model,
            "max_tokens": max_output_tokens or get_chat_output_token_limit(PROVIDER_CLAUDE, target_model),
            "system": build_anthropic_system(layout),
            "messages": anthropic_messages,
        }
        if temperature is not None and not should_omit_claude_sampling(target_model):
            payload["temperature"] = temperature
        _capture_ai_request(
            request_capture,
            provider="Claude",
            endpoint="https://api.anthropic.com/v1/messages",
            payload=anthropic_capture_payload(payload),
        )
        if activity_tracker is not None:
            try:
                await activity_tracker.mark_outbound_attempt_once()
            except Exception as act_err:
                log.warning("Failed to mark activity before outbound call: %s", act_err)
        try:
            response = await send_anthropic_message(client, payload)
        except ProviderAdapterError as exc:
            raise _wrap_provider_adapter_error(exc) from None
        meta = capture_provider_response_metadata(request_capture, response, http_status=200)
        text = extract_anthropic_message_text(response)
        if not text.strip() and is_truncated_finish_reason(meta["finish_reason"]):
            err = AIResponseError(f"Claude исчерпал лимит токенов вывода (finish_reason={meta['finish_reason']})")
            err.classification = "output_budget_exhausted"
            err.http_status = 200
            err.finish_reason = meta["finish_reason"]
            if meta["usage"] is not None:
                err.usage = meta["usage"]
            raise err
        return text
    finally:
        await close_async_client(client)


def _build_gemini_proxy_transport():
    """Build an httpx AsyncHTTPTransport using the GEMINI_PROXY env variable, if set."""
    raw_proxy = os.getenv("GEMINI_PROXY")
    if not raw_proxy:
        return None
    proxy = raw_proxy.strip().strip('"').strip("'")
    if not proxy:
        return None
    return httpx.AsyncHTTPTransport(proxy=proxy)


async def _call_gemini(
    api_key: str,
    model: str,
    messages: list[dict] | None,
    system_prompt: str,
    temperature: float | None,
    *,
    request_layout: AIRequestLayout | None = None,
    request_capture: dict | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
    timeout: float = 60.0,
) -> str:
    import httpx

    target_model = model or "gemini-3.7-flash"
    ensure_model_available(PROVIDER_GEMINI, target_model)
    layout = request_layout or _legacy_layout(messages, system_prompt)
    generation_config: dict = {}
    if max_output_tokens is not None:
        generation_config["maxOutputTokens"] = max_output_tokens
    if temperature is not None and not (target_model.startswith("gemini-3.7") or target_model.startswith("gemini-3.6")):
        generation_config["temperature"] = temperature

    payload = {
        "contents": build_gemini_contents(layout),
        "systemInstruction": {
            "parts": build_gemini_system_parts(layout) or [{"text": ""}],
        },
        "generationConfig": generation_config,
    }
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
    url = f"{endpoint}?key={api_key}"
    _capture_ai_request(
        request_capture,
        provider="Gemini",
        endpoint=endpoint,
        payload=payload,
    )
    transport = _build_gemini_proxy_transport()
    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            log.warning("Failed to mark activity before outbound call: %s", act_err)
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            response = await client.post(url, json=payload, headers={"Content-Type": "application/json"})
            data = _kie_payload_from_response(response)
        response_status = getattr(response, "status_code", 200)
        if not isinstance(response_status, int):
            try:
                response_status = int(response_status)
            except (TypeError, ValueError):
                response_status = 200
        meta = capture_provider_response_metadata(
            request_capture,
            data if isinstance(data, dict) else None,
            http_status=response_status,
        )
        _raise_gemini_payload_failure(
            data,
            status=response_status,
            operation="chat",
            prefix="Ошибка при обращении к Gemini",
            request_capture=request_capture,
            headers=getattr(response, "headers", None),
        )
        if not 200 <= response_status < 300:
            response.raise_for_status()
        candidates = data.get("candidates") or []
        if not candidates:
            _raise_gemini_payload_failure(
                {"error": {"code": "empty_response", "message": "Gemini returned no candidates"}},
                status=response_status,
                operation="chat",
                prefix="Ошибка при обращении к Gemini",
                request_capture=request_capture,
                headers=getattr(response, "headers", None),
            )
        has_parts, text = extract_gemini_candidate_text(candidates)
        if not text.strip() and is_truncated_finish_reason(meta["finish_reason"]):
            err = AIResponseError(
                f"Gemini исчерпал лимит токенов вывода (finish_reason={meta['finish_reason']})"
            )
            err.classification = "output_budget_exhausted"
            err.http_status = response_status
            err.finish_reason = meta["finish_reason"]
            if meta["usage"] is not None:
                err.usage = meta["usage"]
            raise err
        if not has_parts:
            _raise_gemini_payload_failure(
                {"error": {"code": "invalid_response", "message": "Gemini candidate had no text"}},
                status=response_status,
                operation="chat",
                prefix="Ошибка при обращении к Gemini",
                request_capture=request_capture,
                headers=getattr(response, "headers", None),
            )
        if not text.strip():
            _raise_gemini_payload_failure(
                {"error": {"code": "empty_response", "message": "Gemini candidate text was empty"}},
                status=response_status,
                operation="chat",
                prefix="Ошибка при обращении к Gemini",
                request_capture=request_capture,
                headers=getattr(response, "headers", None),
            )
        return text
    except (AIServiceError, InsufficientBalanceError):
        raise
    except Exception as exc:
        raise _normalize_provider_exception(
            exc,
            provider=PROVIDER_GEMINI,
            operation="chat",
            prefix="Ошибка при обращении к Gemini",
        ) from exc


# ---------------------------------------------------------------------------
# KIE helpers
# ---------------------------------------------------------------------------

def _get_kie_base_url(config) -> str:
    return (getattr(config, "kie_base_url", None) or "https://api.kie.ai").rstrip("/")


def _get_kie_upload_base_url(config) -> str:
    return (getattr(config, "kie_upload_base_url", None) or "https://kieai.redpandaai.co").rstrip("/")


def _kie_model_base_url(base_url: str, model: str) -> str:
    return f"{base_url.rstrip('/')}/{model}/v1"


def _guess_filename(file_bytes: bytes, fallback_stem: str, fallback_ext: str) -> str:
    header = file_bytes[:16]
    ext = fallback_ext.lower().lstrip(".")
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        ext = "png"
    elif header.startswith(b"\xff\xd8\xff"):
        ext = "jpg"
    elif header.startswith(b"GIF8"):
        ext = "gif"
    elif header.startswith(b"RIFF") and file_bytes[8:12] == b"WEBP":
        ext = "webp"
    elif header.startswith(b"RIFF") and file_bytes[8:12] == b"WAVE":
        ext = "wav"
    elif header.startswith(b"OggS"):
        ext = "ogg"
    elif header.startswith(b"ID3") or header[:2] == b"\xff\xfb":
        ext = "mp3"
    elif header.startswith(b"%PDF"):
        ext = "pdf"
    return f"{fallback_stem}_{uuid.uuid4().hex[:12]}.{ext}"


def _guess_image_media_type(file_bytes: bytes) -> str:
    header = file_bytes[:16]
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if header.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if header.startswith(b"GIF8"):
        return "image/gif"
    if header.startswith(b"RIFF") and file_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _extract_kie_chat_text(payload: dict) -> str:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text" and not item.get("thought")
            ]
            return "\n".join(p for p in parts if p).strip()
    return ""


def _validate_kie_json_response(status_code: int, payload: dict, *, context: str) -> dict:
    from provider_failures import attach_failure, parse_provider_failure
    failure = parse_provider_failure("KIE", context, status_code, payload)
    if failure is not None:
        error_type = InsufficientBalanceError if failure.classification == "insufficient_balance_quota" else AIServiceError
        error = attach_failure(error_type(f"{context}: {failure.provider_error_message or failure.detail_code}"), failure)
        error.provider = "KIE"
        error.provider_code = payload.get("code") if isinstance(payload, dict) else None
        error.provider_message = payload.get("msg") or payload.get("message") or failure.provider_error_message
        error.provider_response_payload = json.dumps(payload, ensure_ascii=False, default=str)[:4000]
        diagnostics = dict(failure.diagnostics())
        diagnostics.update({
            "provider_code": error.provider_code,
            "provider_message": error.provider_message,
        })
        error.diagnostics = diagnostics
        raise error
    if not isinstance(payload, dict):
        error = AIResponseError("KIE вернул некорректный JSON")
        error.classification = "invalid_response"
        raise error
    return payload.get("data") if isinstance(payload.get("data"), dict) else payload


def _kie_payload_from_response(response: Any) -> dict:
    try:
        payload = response.json()
    except (TypeError, ValueError, json.JSONDecodeError):
        payload = {}
    if isinstance(payload, dict) and payload:
        return payload
    return {"message": str(getattr(response, "text", "") or "")[:4000]}


def _find_first_string_value(data, candidate_keys: tuple) -> str | None:
    if isinstance(data, dict):
        for key, value in data.items():
            if key in candidate_keys and isinstance(value, str) and value.strip():
                return value.strip()
            found = _find_first_string_value(value, candidate_keys)
            if found:
                return found
    elif isinstance(data, list):
        for item in data:
            found = _find_first_string_value(item, candidate_keys)
            if found:
                return found
    return None


def _extract_kie_task_result(task_payload: dict) -> dict:
    response_payload = task_payload.get("response")
    if isinstance(response_payload, dict) and response_payload:
        return response_payload
    result_json = task_payload.get("resultJson")
    if isinstance(result_json, str) and result_json:
        try:
            return json.loads(result_json)
        except json.JSONDecodeError as exc:
            raise AIServiceError(f"Cannot decode KIE resultJson: {exc}: {result_json}") from exc
    if isinstance(result_json, dict):
        return result_json
    return {}


def _attach_kie_task_failure(exception: Exception, task_id: str, operation: str = "image_generation") -> Exception:
    from provider_failures import attach_failure, normalize_exception

    failure = getattr(exception, "failure", None)
    if failure is None:
        if isinstance(exception, AIResponseError) and not getattr(exception, "classification", None):
            exception.classification = "invalid_response"
        failure = normalize_exception(exception, "KIE", operation)
        attach_failure(exception, failure)
    exception.task_id = task_id
    diagnostics = dict(getattr(exception, "diagnostics", {}) or {})
    diagnostics["task_id"] = task_id
    exception.diagnostics = diagnostics
    return exception


async def _upload_file_to_kie(
    api_key: str,
    upload_base_url: str,
    file_bytes: bytes,
    filename: str,
    upload_path: str,
    *,
    timeout: float | None = None,
    activity_tracker: ActivityTracker | None = None,
) -> str:
    url = f"{upload_base_url}/api/file-stream-upload"
    files = {"file": (filename, file_bytes, mimetypes.guess_type(filename)[0] or "application/octet-stream")}
    form_data = {"uploadPath": upload_path, "fileName": filename}
    headers = {"Authorization": f"Bearer {api_key}"}
    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            log.warning("Failed to mark activity before KIE upload: %s", act_err)
    client_timeout = build_vision_httpx_timeout(timeout) if timeout is not None else 120.0
    try:
        async with httpx.AsyncClient(timeout=client_timeout, trust_env=False) as client:
            response = await client.post(url, headers=headers, data=form_data, files=files)
        payload = _kie_payload_from_response(response)
        if response.status_code >= 400:
            _validate_kie_json_response(
                response.status_code,
                payload,
                context="KIE upload failed",
            )

        data_payload = _validate_kie_json_response(response.status_code, payload, context="KIE upload failed")
        file_url = data_payload.get("downloadUrl") or data_payload.get("fileUrl")
        if not file_url:
            err = AIResponseError("KIE upload returned no file URL")
            err.classification = "invalid_response"
            raise err
        return file_url
    except (AIServiceError, InsufficientBalanceError):
        raise
    except Exception as e:
        log.error("KIE upload error: %s", e)
        raise AIServiceError(f"Ошибка загрузки файла в KIE: {exception_summary(e)}") from e


async def _call_kie_vision_inference(
    api_key: str,
    base_url: str,
    model: str,
    file_url: str,
    system_prompt: str,
    prompt: str,
    temperature: float = 0.7,
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    timeout: float = 25.0,
    request_capture: dict | None = None,
) -> str:
    target_model = (model or "").strip()
    ensure_model_available(PROVIDER_KIE, target_model, channel="vision")
    layout = request_layout or AIRequestLayout(
        stable_system_prompt=neutralize_stable_prompt(system_prompt),
        history=normalize_request_messages(()),
    )
    layout = layout.with_current_user_content([
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": file_url}},
    ])
    payload = {
        "model": target_model,
        "messages": build_openai_chat_messages(layout),
        "max_tokens": get_provider_vision_max_tokens(PROVIDER_KIE, target_model),
        "temperature": temperature,
        "stream": False,
    }
    endpoint = f"{_kie_model_base_url(base_url, target_model)}/chat/completions"
    _capture_ai_request(request_capture, provider="KIE", endpoint=endpoint, payload=payload)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            log.warning("Failed to mark activity before outbound call: %s", act_err)
    httpx_timeout = build_vision_httpx_timeout(timeout)
    async with httpx.AsyncClient(timeout=httpx_timeout, trust_env=False) as client:
        response = await client.post(
            endpoint,
            headers=headers,
            json=payload,
        )

    resp_json = _kie_payload_from_response(response)
    if isinstance(resp_json, dict):
        raw_meta = extract_kie_chat_response_metadata(response, "openai_chat", stream=False, payload=resp_json)
        capture_provider_response_metadata(request_capture, http_status=response.status_code, **raw_meta)

    response_payload = _validate_kie_json_response(
        response.status_code, resp_json,
        context="Ошибка обращения к KIE multimodal API",
    )

    choices = response_payload.get("choices") if isinstance(response_payload, dict) else []
    finish_reason = extract_provider_finish_reason(response_payload)
    usage_data = extract_provider_usage(response_payload)
    provider_code_val = resp_json.get("code") if isinstance(resp_json, dict) else None

    text = _extract_kie_chat_text(response_payload) if isinstance(response_payload, dict) else ""
    safe_resp_payload = None
    try:
        safe_resp_payload = (
            build_safe_openai_compat_response_payload(
                response_payload,
                finish_reason=finish_reason,
                usage=usage_data,
                visible_text=text,
            )
            if isinstance(response_payload, dict)
            else None
        )
    except Exception:
        safe_resp_payload = None

    if request_capture is not None:
        request_capture["http_status"] = response.status_code
        request_capture["finish_reason"] = finish_reason
        if usage_data is not None:
            request_capture["usage"] = usage_data
        if provider_code_val is not None:
            request_capture["provider_code"] = provider_code_val
        if safe_resp_payload is not None:
            request_capture["provider_response_payload"] = safe_resp_payload

    diag_meta = {"usage": usage_data, "provider_code": provider_code_val} if (usage_data or provider_code_val) else None

    if not choices or not isinstance(choices, list):
        raise attach_error_metadata(
            AIResponseError("KIE multimodal request returned empty choices"),
            classification="empty_response",
            http_status=response.status_code,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    if finish_reason in {"content_filter", "safety"}:
        raise attach_error_metadata(
            AIServiceError("KIE vision response rejected by safety filter"),
            classification="provider_rejection",
            finish_reason=finish_reason,
            http_status=response.status_code,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    if is_truncated_finish_reason(finish_reason):
        raise attach_error_metadata(
            AIResponseError("KIE vision response exceeded token budget"),
            classification="output_budget_exhausted",
            finish_reason=finish_reason,
            http_status=response.status_code,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
            usage=usage_data,
        )

    if not text or not text.strip():
        raise attach_error_metadata(
            AIResponseError("KIE multimodal request returned empty content"),
            classification="empty_response",
            finish_reason=finish_reason,
            http_status=response.status_code,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )
    return text


async def _create_kie_task(api_key: str, base_url: str, model: str, input_payload: dict) -> str:
    url = f"{base_url}/api/v1/jobs/createTask"
    payload = {"model": model, "input": input_payload}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
            response = await client.post(url, headers=headers, json=payload)
        data = _kie_payload_from_response(response)
        data_payload = _validate_kie_json_response(response.status_code, data, context="KIE task creation failed")
        task_id = data_payload.get("taskId")
        if not task_id:
            err = AIResponseError("KIE task creation returned no taskId")
            err.classification = "invalid_response"
            raise err
        return task_id
    except (AIServiceError, InsufficientBalanceError) as exc:
        exc.provider = "KIE"
        exc.model = model
        raise
    except Exception as e:
        log.warning("KIE create task error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка создания задачи KIE: {exception_summary(e)}") from e


async def _poll_kie_task(api_key: str, base_url: str, task_id: str, *, timeout_sec: int = 180) -> dict:
    url = f"{base_url}/api/v1/jobs/recordInfo"
    headers = {"Authorization": f"Bearer {api_key}"}
    delay = 2.0
    deadline = asyncio.get_running_loop().time() + timeout_sec
    async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                err = AIServiceError(f"KIE task timed out: task_id={task_id}")
                err.classification = "timeout"
                raise err
            try:
                response = await client.get(
                    url,
                    headers=headers,
                    params={"taskId": task_id},
                    timeout=min(60.0, remaining),
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                now = asyncio.get_running_loop().time()
                if now >= deadline:
                    raise _normalize_provider_exception(
                        exc,
                        provider=PROVIDER_KIE,
                        operation="kie_poll",
                        prefix=f"KIE task polling failed: task_id={task_id}",
                    ) from exc
                log.warning("Transient KIE poll error task_id=%s: %s", task_id, exception_summary(exc))
                await asyncio.sleep(min(delay, max(0.0, deadline - now)))
                delay = min(delay * 1.5, 8.0)
                continue
            payload = _validate_kie_json_response(
                response.status_code, _kie_payload_from_response(response),
                context=f"KIE task polling failed: task_id={task_id}",
            )
            state = (payload.get("state") or payload.get("status") or "").lower()
            success_flag = payload.get("successFlag")
            if state in {"success", "succeed", "succeeded"} or success_flag == 1:
                return payload
            if state in {"fail", "failed", "error"}:
                fail_msg = payload.get("failMsg") or payload.get("errorMessage") or "unknown task failure"
                raise AIServiceError(f"KIE task failed: task_id={task_id} message={fail_msg}")
            now = asyncio.get_running_loop().time()
            if now >= deadline:
                err = AIServiceError(f"KIE task timed out: task_id={task_id} state={state}")
                err.classification = "timeout"
                raise err
            await asyncio.sleep(min(delay, max(0.0, deadline - now)))
            delay = min(delay * 1.5, 8.0)


async def _get_kie_download_url(api_key: str, base_url: str, url: str) -> str:
    endpoint = f"{base_url}/api/v1/common/download-url"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
            response = await client.post(endpoint, headers=headers, json={"url": url})
        if response.status_code != 200:
            return url
        data = response.json()
        return data.get("data") or url
    except Exception:
        return url


async def _download_binary_file(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
        response = await client.get(url)
    if response.status_code != 200:
        from provider_failures import attach_failure, parse_provider_failure

        try:
            payload = response.json()
        except (TypeError, ValueError):
            payload = {"error": {"message": response.text[:4000]}}
        failure = parse_provider_failure(
            "KIE",
            "image_download",
            response.status_code,
            payload,
            getattr(response, "headers", None) or {},
        )
        error = AIServiceError(f"Result download failed: status={response.status_code}")
        if failure is not None:
            attach_failure(error, failure)
        raise error
    return response.content


async def _call_kie_multimodal(
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_content: list,
    temperature: float = 0.7,
    channel: str = "chat",
    *,
    request_layout: AIRequestLayout | None = None,
    request_capture: dict | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
) -> str:
    target_model = (model or "").strip()
    ensure_model_available(PROVIDER_KIE, target_model, channel=channel)
    try:
        layout = request_layout or AIRequestLayout(
            stable_system_prompt=neutralize_stable_prompt(system_prompt),
            history=normalize_request_messages(()),
            current_user_content=user_content,
        )
        layout = layout.with_current_user_content(user_content)
        payload: dict = {
            "model": target_model,
            "messages": build_openai_chat_messages(layout),
            "temperature": temperature,
            "stream": False,
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = max_output_tokens
        endpoint = f"{_kie_model_base_url(base_url, target_model)}/chat/completions"
        _capture_ai_request(request_capture, provider="KIE", endpoint=endpoint, payload=payload)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        if activity_tracker is not None:
            try:
                await activity_tracker.mark_outbound_attempt_once()
            except Exception as act_err:
                log.warning("Failed to mark activity before outbound call: %s", act_err)
        async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
            response = await client.post(
                endpoint,
                headers=headers,
                json=payload,
            )
        raw_payload = _kie_payload_from_response(response)
        captured_meta: dict = {}
        if isinstance(raw_payload, dict):
            raw_meta = extract_kie_chat_response_metadata(response, "openai_chat", stream=False, payload=raw_payload)
            captured_meta = capture_provider_response_metadata(request_capture, http_status=response.status_code, **raw_meta)
        response_payload = _validate_kie_json_response(
            response.status_code, raw_payload,
            context="Ошибка обращения к KIE multimodal API",
        )
        text = _extract_kie_chat_text(response_payload)
        if not text:
            mm_finish = captured_meta.get("finish_reason")
            if is_truncated_finish_reason(mm_finish):
                err = AIResponseError(f"KIE multimodal исчерпал лимит токенов вывода (finish_reason={mm_finish})")
                err.classification = "output_budget_exhausted"
                err.http_status = response.status_code
                err.finish_reason = mm_finish
                if captured_meta.get("usage") is not None:
                    err.usage = captured_meta["usage"]
                raise err
            raise AIResponseError("KIE multimodal request returned empty content")
        return text
    except (InsufficientBalanceError, AIServiceError):
        raise
    except Exception as e:
        log.warning("KIE multimodal error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка обращения к KIE multimodal API: {exception_summary(e)}") from e


def _select_image_generation_shape(prompt: str) -> tuple[str, str]:
    return kie_image_inputs.generation_shape(prompt)


def _build_kie_image_generation_input(model: str, prompt: str) -> dict:
    try:
        return kie_image_inputs.generation_input(model, prompt)
    except ValueError as exc:
        raise AIServiceError(str(exc)) from exc


def _prepare_kie_image_edit(model: str, prompt: str, source_url: str, image_bytes: bytes) -> kie_image_inputs.EditRequest:
    try:
        return kie_image_inputs.prepare_edit(model, prompt, source_url, image_bytes)
    except kie_image_inputs.ImageGeometryError:
        raise
    except (ValueError, OSError) as exc:
        raise AIServiceError("Не удалось подготовить исходное изображение для редактирования.") from exc


def _is_kie_transient_failure(error: Exception) -> bool:
    if not isinstance(error, Exception) or isinstance(error, InsufficientBalanceError):
        return False
    from ai_retry_policy import is_retryable_ai_error
    from provider_failures import normalize_exception

    if getattr(error, "failure", None) is not None or getattr(error, "classification", None):
        return is_retryable_ai_error(error, provider=PROVIDER_KIE)
    failure = normalize_exception(error, PROVIDER_KIE, "transcription")
    return bool(failure.network_attempted and failure.retryable)


async def _prepare_kie_transcription_audio(file_bytes: bytes, filename: str) -> tuple[bytes, str]:
    from audio_transcription import convert_ogg_to_wav_16k_mono

    try:
        return await convert_ogg_to_wav_16k_mono(file_bytes, filename)
    except RuntimeError as exc:
        raise AIServiceError(str(exc)) from exc


async def _retry_kie_transcription_step(step: str, operation, attempts: int = 3):
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except InsufficientBalanceError:
            raise
        except AIServiceError as exc:
            if attempt >= attempts or not _is_kie_transient_failure(exc):
                raise
            log.warning(
                "Retrying MAX KIE transcription step=%s attempt=%s/%s error=%s",
                step,
                attempt + 1,
                attempts,
                exception_summary(exc),
            )
            await asyncio.sleep(attempt)


async def _transcribe_kie(api_key: str, base_url: str, upload_base_url: str, model: str, file_bytes: bytes, filename: str) -> str:
    from audio_transcription import KIE_TRANSCRIPTION_POLL_TIMEOUT_SEC

    try:
        ensure_model_available(PROVIDER_KIE, model, channel="transcription")
        if model != DEFAULT_KIE_TRANSCRIPTION_MODEL:
            err = AIServiceError(f"Модель транскрибации KIE '{model}' не поддерживается.")
            err.classification = "invalid_model_or_resource"
            raise err
        upload_bytes, upload_filename = await _prepare_kie_transcription_audio(file_bytes, filename)
        file_url = await _retry_kie_transcription_step(
            "upload",
            lambda: _upload_file_to_kie(api_key, upload_base_url, upload_bytes, upload_filename, "audio"),
        )
        task_id = await _retry_kie_transcription_step(
            "create_task",
            lambda: _create_kie_task(api_key, base_url, model, {
                "audio_url": file_url,
                "language_code": "ru",
                "tag_audio_events": False,
                "diarize": False,
            }),
        )
        try:
            task_payload = await _poll_kie_task(
                api_key,
                base_url,
                task_id,
                timeout_sec=KIE_TRANSCRIPTION_POLL_TIMEOUT_SEC,
            )
            result = _extract_kie_task_result(task_payload)
            transcription = _find_first_string_value(result, ("text", "transcript", "transcription", "content", "result"))
            if not isinstance(transcription, str) or not transcription.strip():
                empty_err = AIResponseError(f"KIE STT returned no transcription text: task_id={task_id}")
                empty_err.classification = "empty_response"
                raise _attach_kie_task_failure(empty_err, task_id, "transcription")
            return transcription.strip()
        except Exception as task_exc:
            raise _attach_kie_task_failure(task_exc, task_id, "transcription")
    except (InsufficientBalanceError, AIServiceError):
        raise
    except ModelUnavailableError as exc:
        err = AIServiceError(str(exc))
        err.classification = "invalid_model_or_resource"
        raise err from exc
    except Exception as e:
        log.warning("KIE transcription error: %s", exception_summary(e))
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_KIE,
            operation="transcription",
            prefix="Ошибка при транскрибации (KIE API)",
        ) from e


async def _analyze_kie(api_key: str, base_url: str, upload_base_url: str, model: str, image_bytes: bytes, system_prompt: str, prompt: str, temperature: float = 0.7, history: list = None, shared_instructions: tuple[str, ...] = (), request_layout: AIRequestLayout | None = None, *, activity_tracker: ActivityTracker | None = None, timeout: float = 25.0) -> str:
    ensure_model_available(PROVIDER_KIE, model, channel="vision")
    try:
        file_url = await _upload_file_to_kie(
            api_key, upload_base_url, image_bytes,
            _guess_filename(image_bytes, "vision_input", "jpg"), "images",
            timeout=timeout,
            activity_tracker=activity_tracker,
        )
        layout = request_layout or AIRequestLayout(
            stable_system_prompt=system_prompt,
            shared_instructions=shared_instructions,
            history=normalize_request_messages(history),
        )
        return await _call_kie_vision_inference(
            api_key, base_url, model,
            file_url,
            system_prompt,
            prompt,
            temperature=temperature,
            request_layout=layout,
            activity_tracker=activity_tracker,
            timeout=timeout,
        )
    except (InsufficientBalanceError, AIServiceError):
        raise
    except Exception as e:
        log.warning("KIE vision error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка анализа изображения (KIE): {exception_summary(e)}") from e


async def _generate_kie(api_key: str, base_url: str, model: str, prompt: str) -> bytes:
    ensure_model_available(PROVIDER_KIE, model, channel="image_gen")
    image_input = _build_kie_image_generation_input(model, prompt)
    task_id = await _create_kie_task(api_key, base_url, model, image_input)
    try:
        task_payload = await _poll_kie_task(api_key, base_url, task_id)
        result = _extract_kie_task_result(task_payload)
        result_urls = result.get("resultUrls") or result.get("result_urls") or []
        if not result_urls:
            raise AIServiceError(f"KIE image generation returned no result URLs: task_id={task_id}")
        download_url = await _get_kie_download_url(api_key, base_url, result_urls[0])
        image_result = await _download_binary_file(download_url)
        try:
            return kie_image_inputs.validate_generation_result(image_result, image_input)
        except (ValueError, OSError) as exc:
            raise AIServiceError("Сервис вернул изображение неверного формата или пропорций.") from exc
    except Exception as exc:
        raise _attach_kie_task_failure(exc, task_id) from exc


async def _edit_kie(api_key: str, base_url: str, upload_base_url: str, model: str, prompt: str, image_bytes: bytes) -> bytes:
    ensure_model_available(PROVIDER_KIE, model, channel="image_edit")
    edit_request = _prepare_kie_image_edit(model, prompt, "", image_bytes)
    image_input = edit_request.payload
    source_url = await _upload_file_to_kie(
        api_key, upload_base_url, image_bytes,
        _guess_filename(image_bytes, "image_edit_source", "jpg"), "images",
    )
    task_id = await _create_kie_task(api_key, base_url, model, {**image_input, "image_urls": [source_url]})
    try:
        task_payload = await _poll_kie_task(api_key, base_url, task_id)
        result = _extract_kie_task_result(task_payload)
        result_urls = result.get("resultUrls") or result.get("result_urls") or []
        if not result_urls:
            raise AIServiceError(f"KIE image edit returned no result URLs: task_id={task_id}")
        download_url = await _get_kie_download_url(api_key, base_url, result_urls[0])
        image_result = await _download_binary_file(download_url)
        try:
            return kie_image_inputs.validate_result(image_result, geometry=edit_request.geometry)
        except kie_image_inputs.ImageGeometryError:
            raise
        except (ValueError, OSError) as exc:
            raise AIServiceError("Сервис вернул изображение неверного формата или пропорций.") from exc
    except Exception as exc:
        raise _attach_kie_task_failure(exc, task_id, "image_edit") from exc


async def _call_kie_text_chat(
    api_key: str,
    base_url: str,
    model: str,
    messages: list[dict] | None,
    system_prompt: str,
    temperature: float,
    *,
    request_layout: AIRequestLayout | None = None,
    request_capture: dict | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
    timeout: float = 120.0,
) -> str:
    """Call KIE text chat using the model's documented protocol."""
    ensure_model_available(PROVIDER_KIE, model, channel="chat")
    layout = request_layout or _legacy_layout(messages, system_prompt)
    request = build_kie_chat_request(
        api_key,
        base_url,
        model,
        request_layout=layout,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    _capture_ai_request(
        request_capture,
        provider="KIE",
        endpoint=request.endpoint,
        payload=request.payload,
    )
    try:
        if activity_tracker is not None:
            try:
                await activity_tracker.mark_outbound_attempt_once()
            except Exception as act_err:
                log.warning("Failed to mark activity before outbound call: %s", act_err)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.post(
                request.endpoint,
                headers=request.headers,
                json=request.payload,
            )
        if response.status_code != 200:
            error_payload = _kie_payload_from_response(response)
            err_meta = extract_kie_chat_response_metadata(response, request.protocol, stream=False, payload=error_payload)
            capture_provider_response_metadata(request_capture, http_status=response.status_code, **err_meta)
            _validate_kie_json_response(
                response.status_code,
                error_payload,
                context="Ошибка при обращении к KIE Chat API",
            )

        captured_kie_meta: dict[str, Any] = {}
        if request.stream:
            try:
                response_payload = response.json()
            except (TypeError, ValueError, json.JSONDecodeError):
                response_payload = None
            if is_kie_error_payload(response_payload):
                err_meta = extract_kie_chat_response_metadata(
                    response, request.protocol, stream=False, payload=response_payload
                )
                capture_provider_response_metadata(request_capture, http_status=response.status_code, **err_meta)
                _validate_kie_json_response(
                    response.status_code,
                    response_payload,
                    context="Ошибка при обращении к KIE Chat API",
                )
            text = extract_kie_chat_response_text(response, request.protocol, stream=True)
            kie_meta = extract_kie_chat_response_metadata(
                response, request.protocol, stream=True, payload=response_payload
            )
            captured_kie_meta = capture_provider_response_metadata(
                request_capture, http_status=response.status_code, **kie_meta
            )
        else:
            try:
                raw_json = response.json()
            except (TypeError, ValueError, json.JSONDecodeError):
                text = extract_kie_chat_response_text(response, request.protocol, stream=True)
                kie_meta = extract_kie_chat_response_metadata(response, request.protocol, stream=True)
                captured_kie_meta = capture_provider_response_metadata(
                    request_capture, http_status=response.status_code, **kie_meta
                )
            else:
                kie_meta = extract_kie_chat_response_metadata(
                    response, request.protocol, stream=False, payload=raw_json
                )
                captured_kie_meta = capture_provider_response_metadata(
                    request_capture, http_status=response.status_code, **kie_meta
                )
                response_payload = _validate_kie_json_response(
                    response.status_code,
                    raw_json,
                    context="Ошибка при обращении к KIE Chat API",
                )
                text = extract_kie_chat_text(response_payload, request.protocol)
        if not text:
            err: AIServiceError = AIResponseError("KIE chat returned empty content")
            kie_finish = captured_kie_meta.get("finish_reason")
            if is_truncated_finish_reason(kie_finish):
                err = AIResponseError(f"KIE исчерпал лимит токенов вывода (finish_reason={kie_finish})")
                err.classification = "output_budget_exhausted"
                err.http_status = response.status_code
                err.finish_reason = kie_finish
                if captured_kie_meta.get("usage") is not None:
                    err.usage = captured_kie_meta["usage"]
            raise err
        return text
    except (AIServiceError, InsufficientBalanceError) as exc:
        exc.provider = "KIE"
        exc.model = model
        raise
    except Exception as e:
        log.warning("KIE chat error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка при обращении к KIE Chat API: {exception_summary(e)}") from e


def _resolve_provider(ai_config: AIConfig) -> tuple[str, float]:
    provider = (ai_config.provider or "").strip().lower()
    temperature = _resolve_temperature(ai_config)
    return provider, temperature


async def _dispatch_provider(
    ai_config: AIConfig,
    request_layout: AIRequestLayout | str,
    messages: list[dict] | None = None,
    *,
    request_capture: dict | None = None,
    activity_tracker: ActivityTracker | None = None,
) -> str:
    provider, _ = _resolve_provider(ai_config)
    layout = (
        request_layout
        if isinstance(request_layout, AIRequestLayout)
        else _legacy_layout(messages, request_layout)
    )

    timeout = resolve_primary_timeout(ai_config)
    configured_model = {
        "openai": getattr(ai_config, "openai_model", None),
        "claude": getattr(ai_config, "claude_model", None),
        "anthropic": getattr(ai_config, "claude_model", None),
        "gemini": getattr(ai_config, "gemini_model", None),
        "deepseek": getattr(ai_config, "deepseek_model", None),
        "kie": getattr(ai_config, "kie_model", None),
        "openrouter": getattr(ai_config, "openrouter_model", None),
        "perplexity": getattr(ai_config, "perplexity_model", None),
    }.get(provider)
    selected_model = configured_model
    if not selected_model and provider in {PROVIDER_OPENROUTER.lower(), PROVIDER_PERPLEXITY.lower()}:
        selected_model = get_default_model(provider, channel="chat")
    settings_provider = {
        "anthropic": PROVIDER_CLAUDE,
        "claude": PROVIDER_CLAUDE,
        "openai": PROVIDER_OPENAI,
        "xai": PROVIDER_OPENAI,
        "gemini": PROVIDER_GEMINI,
        "deepseek": PROVIDER_DEEPSEEK,
        "kie": PROVIDER_KIE,
        "openrouter": PROVIDER_OPENROUTER,
        "perplexity": PROVIDER_PERPLEXITY,
    }.get(provider, ai_config.provider)
    async with async_session_maker() as settings_session:
        model_settings = await resolve_model_settings(
            settings_session,
            settings_provider,
            selected_model,
            "chat",
            config=ai_config,
        )
    output_tokens = wire_max_output_tokens(model_settings)
    temperature = wire_temperature(model_settings)
    reasoning_effort = wire_reasoning_effort(model_settings)

    async def _invoke():
        if provider == "openai":
            if not ai_config.openai_api_key:
                raise AIServiceError("OpenAI API key не задан")
            return await _call_openai(
                ai_config.openai_api_key,
                selected_model or ai_config.openai_model,
                [],
                temperature,
                request_layout=layout,
                request_capture=request_capture,
                activity_tracker=activity_tracker,
                max_completion_tokens=output_tokens,
                timeout=timeout,
            )
        elif provider in {"claude", "anthropic"}:
            claude_key = getattr(ai_config, "claude_api_key", None) or getattr(ai_config, "anthropic_api_key", None)
            if not claude_key:
                raise AIServiceError("Claude API key не задан")
            return await _call_claude(
                claude_key,
                selected_model or ai_config.claude_model,
                [],
                layout.stable_system_prompt,
                temperature,
                request_layout=layout,
                request_capture=request_capture,
                activity_tracker=activity_tracker,
                max_output_tokens=output_tokens,
                timeout=timeout,
            )
        elif provider == "gemini":
            if not ai_config.gemini_api_key:
                raise AIServiceError("Gemini API key не задан")
            return await _call_gemini(
                ai_config.gemini_api_key,
                selected_model or ai_config.gemini_model,
                [],
                layout.stable_system_prompt,
                temperature,
                request_layout=layout,
                request_capture=request_capture,
                activity_tracker=activity_tracker,
                max_output_tokens=output_tokens,
                timeout=timeout,
            )
        elif provider == "deepseek":
            if not ai_config.deepseek_api_key:
                raise AIServiceError("DeepSeek API key не задан")
            return await _call_deepseek(
                ai_config.deepseek_api_key,
                selected_model or ai_config.deepseek_model,
                [],
                temperature,
                request_layout=layout,
                request_capture=request_capture,
                activity_tracker=activity_tracker,
                max_output_tokens=output_tokens,
                reasoning_effort=reasoning_effort,
                timeout=timeout,
            )
        elif provider == "kie":
            if not ai_config.kie_api_key:
                raise AIServiceError("KIE API key не задан")
            base_url = _get_kie_base_url(ai_config)
            return await _call_kie_text_chat(
                ai_config.kie_api_key,
                base_url,
                selected_model or ai_config.kie_model or "gemini-3-flash",
                [],
                layout.stable_system_prompt,
                temperature,
                request_layout=layout,
                request_capture=request_capture,
                activity_tracker=activity_tracker,
                max_output_tokens=output_tokens,
                timeout=timeout,
            )
        elif provider == "openrouter":
            if not getattr(ai_config, "openrouter_api_key", None):
                raise AIServiceError("OpenRouter API key не задан")
            try:
                return await call_openrouter(
                    ai_config.openrouter_api_key,
                    layout,
                    selected_model,
                    temperature=temperature,
                    max_output_tokens=output_tokens,
                    reasoning_effort=reasoning_effort,
                    timeout=timeout,
                    request_capture=request_capture,
                    activity_tracker=activity_tracker,
                )
            except ProviderAdapterError as exc:
                raise _wrap_provider_adapter_error(exc) from exc
        elif provider == "perplexity":
            if not getattr(ai_config, "perplexity_api_key", None):
                raise AIServiceError("Perplexity API key не задан")
            try:
                return await call_perplexity(
                    ai_config.perplexity_api_key,
                    layout,
                    selected_model,
                    temperature=temperature,
                    max_output_tokens=output_tokens,
                    timeout=timeout,
                    request_capture=request_capture,
                    activity_tracker=activity_tracker,
                )
            except ProviderAdapterError as exc:
                raise _wrap_provider_adapter_error(exc) from exc
        else:
            raise AIServiceError(f"Неподдерживаемый провайдер ИИ: {ai_config.provider}")

    try:
        result = await asyncio.wait_for(_invoke(), timeout=timeout)
    except asyncio.CancelledError:
        raise
    except (asyncio.TimeoutError, TimeoutError) as timeout_exc:
        err = AIServiceError(f"AI provider {provider} timed out after {timeout}s")
        err.classification = "timeout"
        raise err from timeout_exc
    finally:
        if isinstance(request_capture, dict):
            request_capture["_resolved_max_output_tokens"] = output_tokens
            request_capture["_resolved_reasoning_effort"] = model_settings.reasoning_effort
    return _validate_text_response(result, provider=provider)


def _looks_like_prompt_kb_entry(filename: str | None, indexed_content: str | None) -> bool:
    normalized_name = (filename or "").strip().lower()
    prompt_name_markers = (
        "prompt",
        "промпт",
        "system_prompt",
        "system-prompt",
        "system prompt",
    )
    if any(marker in normalized_name for marker in prompt_name_markers):
        return True

    normalized_head = (indexed_content or "")[:2000].strip().lower()
    if not normalized_head:
        return False

    if "system prompt" in normalized_head or "системный промпт" in normalized_head:
        return True
    return False


async def get_ai_response(
    user_id: int,
    user_prompt: str,
    *,
    topic_id_override: int | None | object = _CURRENT_AI_CONTEXT,
    dialogue_id_override: int | None = None,
    exclude_message_id: int | None = None,
    track_user_activity: bool = True,
    activity_tracker: ActivityTracker | None = None,
    minutes_since_last_visit: int | None = None,
    minutes_since_last_message: int | None = None,
    request_type: str = "chat",
    response_capture: dict | None = None,
    defer_side_effects: bool = False,
) -> str:
    async with async_session_maker() as session:
        user = await session.scalar(
            select(User)
            .options(
                selectinload(User.current_topic).selectinload(Topic.knowledge_base_files),
                selectinload(User.subscription),
            )
            .where(User.id == user_id)
        )
        if not user:
            raise AIServiceError("Пользователь не найден")

        active_topic_id = user.current_topic_id if topic_id_override is _CURRENT_AI_CONTEXT else topic_id_override
        active_dialogue_id = dialogue_id_override or user.current_dialogue_id
        if active_topic_id == user.current_topic_id:
            active_topic = user.current_topic
        elif active_topic_id is not None:
            active_topic = await session.scalar(
                select(Topic)
                .options(selectinload(Topic.knowledge_base_files))
                .where(Topic.id == active_topic_id)
            )
        else:
            active_topic = None

        ai_config = await session.get(AIConfig, 1)
        if not ai_config:
            raise AIServiceError("AIConfig не найден")

        actual_provider = str(ai_config.provider or "—")
        actual_model = _resolve_log_model(ai_config, actual_provider)

        stable_system_prompt = _build_user_system_prompt(user, ai_config, active_topic)
        _, editable_media = await load_available_media(session, active_topic_id)
        edit_sources = format_media_edit_sources(editable_media, capabilities=MAX_CAPABILITIES, allow_image_edit=bool(getattr(ai_config, 'allow_image_edit', False)))

        relevant_chunks = []
        if active_topic:
            doc_ids = [f.id for f in active_topic.knowledge_base_files]
            if doc_ids:
                relevant_chunks = await search_relevant_chunks(user_prompt, n_results=3, document_ids=doc_ids)
        else:
            gen_files_res = await session.execute(
                select(KnowledgeBase.id, KnowledgeBase.filename, KnowledgeBase.indexed_content).where(
                    KnowledgeBase.use_in_general_mode == True
                )
            )
            gen_doc_ids = [
                doc_id
                for doc_id, filename, indexed_content in gen_files_res.all()
                if not _looks_like_prompt_kb_entry(filename, indexed_content)
            ]
            if gen_doc_ids:
                relevant_chunks = await search_relevant_chunks(user_prompt, n_results=3, document_ids=gen_doc_ids)

        context = "\n\n".join(relevant_chunks)

        request_time = activity_tracker.request_time if activity_tracker is not None else datetime.utcnow()
        if minutes_since_last_visit is None or minutes_since_last_message is None:
            gap_visit, gap_msg = await get_user_ai_activity_gaps(
                session,
                user_id=user.id,
                topic_id=active_topic_id,
                now=request_time,
            )
            if minutes_since_last_visit is None:
                minutes_since_last_visit = gap_visit
            if minutes_since_last_message is None:
                minutes_since_last_message = gap_msg

        if activity_tracker is None:
            activity_tracker = ActivityTracker(
                async_session_maker,
                user_id=user.id,
                topic_id=active_topic_id,
                request_time=request_time,
                track_user_activity=track_user_activity,
            )

        request_layout = await build_conversational_request_layout(
            session,
            user=user,
            ai_config=ai_config,
            dialogue_id=active_dialogue_id,
            topic_id=active_topic_id,
            current_user_content=user_prompt,
            exclude_message_id=exclude_message_id,
            stable_system_prompt=stable_system_prompt,
            minutes_since_last_visit=minutes_since_last_visit,
            minutes_since_last_message=minutes_since_last_message,
            knowledge_context=context,
            service_capabilities=MAX_CAPABILITIES,
            media_edit_sources=edit_sources,
            preferred_response_locale=await resolve_user_effective_locale(session, user, platform="max"),
            bot_scope="max",
        )
        temperature = _resolve_temperature(ai_config)
        request_group_id = uuid.uuid4().hex[:12]
        primary_capture: dict = {}
        fallback_capture: dict = {}
        primary_start = time.monotonic()
        primary_started_at = datetime.utcnow()
        primary_succeeded = False
        primary_log_id = None
        primary_log_ids: list[int] = []
        fb_log_id = None
        next_attempt_no = 1
        retry_extra_diag = {"user_message_id": exclude_message_id} if exclude_message_id is not None else None

        try:
            result = await _dispatch_provider(
                ai_config,
                request_layout,
                request_capture=primary_capture,
                activity_tracker=activity_tracker,
            )
            primary_end = time.monotonic()
            primary_latency = int((primary_end - primary_start) * 1000)
            actual_provider, actual_model = _extract_effective_provider_and_model(
                primary_capture,
                default_provider=actual_provider,
                default_model=actual_model,
            )
            extraction = extract_service_data_details(result)
            visible_text = extraction.visible_text
            service_blocks = extraction.blocks
            invalid_data_blocks = extraction.invalid_count
            if invalid_data_blocks:
                log.warning("AI returned %s invalid DATA block(s) for user %s", invalid_data_blocks, user_id)

            _, next_attempt_no = await record_retry_attempt_logs(
                session,
                request_capture=primary_capture,
                attempt_no_start=next_attempt_no,
                attempt_role="primary",
                user_id=user_id,
                platform="max",
                dialogue_id=active_dialogue_id,
                topic_id=active_topic_id,
                topic_name=active_topic.name if active_topic else None,
                request_type=request_type or "chat",
                provider=actual_provider,
                model=actual_model,
                prompt_summary=user_prompt if user_prompt else None,
                request_group_id=request_group_id,
                extra_diagnostics=retry_extra_diag,
            )
            primary_retry_count = len(primary_capture.get("_retry_attempts") or ())
            primary_latency = resolve_final_attempt_latency_ms(
                primary_capture,
                primary_latency,
                finished_at_monotonic=primary_end,
            )
            primary_meta = extract_attempt_response_metadata(primary_capture)
            primary_diag_ok = merge_http_attempt_diagnostics(
                service_data_diagnostics(extraction),
                http_attempt=(primary_retry_count + 1) if primary_retry_count else None,
            )
            primary_log_id = await record_ai_attempt_log(
                session,
                user_id=user_id,
                platform="max",
                dialogue_id=active_dialogue_id,
                topic_id=active_topic_id,
                topic_name=active_topic.name if active_topic else None,
                request_type=request_type or "chat",
                provider=actual_provider,
                model=actual_model,
                prompt_summary=user_prompt if user_prompt else None,
                request_capture=primary_capture,
                raw_response=result,
                clean_text=visible_text,
                latency_ms=primary_latency,
                status="success",
                request_group_id=request_group_id,
                attempt_no=next_attempt_no,
                attempt_role="primary",
                http_status=primary_meta["http_status"],
                finish_reason=primary_meta["finish_reason"],
                usage=primary_meta["usage"],
                diagnostics=primary_diag_ok,
            )
            next_attempt_no += 1
            primary_succeeded = True
            log.info("AI response generated user_id=%s provider=%s topic_id=%s", user_id, actual_provider, active_topic_id)
            try:
                from ai_incident_manager import (
                    get_provider_account_fingerprint,
                    get_provider_api_key,
                    record_ai_operation_success,
                )
                prim_api_k = get_provider_api_key(ai_config, actual_provider)
                b_url = _get_kie_base_url(ai_config) if actual_provider.upper() == "KIE" else None
                await record_ai_operation_success(
                    None,
                    actual_provider,
                    get_provider_account_fingerprint(prim_api_k, b_url),
                    "chat",
                    actual_model,
                    attempt_started_at=primary_started_at,
                )
            except Exception as rec_err:
                log.warning("Failed to record MAX AI operation success: %s", rec_err)
        except (AIServiceError, Exception) as primary_err:
            primary_end = time.monotonic()
            primary_latency = int((primary_end - primary_start) * 1000)
            primary_prov, primary_mod = _extract_effective_provider_and_model(
                primary_capture,
                default_provider=actual_provider,
                default_model=actual_model,
            )
            err_meta = extract_error_metadata(primary_err, provider=primary_prov)
            raw_diag = err_meta.get("diagnostics")
            if isinstance(raw_diag, dict):
                primary_diag = dict(raw_diag)
            elif hasattr(raw_diag, "__dict__"):
                primary_diag = {k: v for k, v in raw_diag.__dict__.items() if not k.startswith("_")}
            else:
                primary_diag = {}
            if exclude_message_id is not None:
                primary_diag["user_message_id"] = exclude_message_id
            primary_waiting_for_retry = is_waiting_for_retry_backoff(primary_capture)
            primary_abort_diag = (
                build_retry_backoff_abort_diagnostics(
                    primary_capture,
                    total_latency_ms=primary_latency,
                    finished_at_monotonic=primary_end,
                    error_meta=err_meta,
                )
                if primary_waiting_for_retry
                else None
            )
            prior_primary_ids, next_attempt_no = await record_retry_attempt_logs(
                session,
                request_capture=primary_capture,
                attempt_no_start=next_attempt_no,
                attempt_role="primary",
                user_id=user_id,
                platform="max",
                dialogue_id=active_dialogue_id,
                topic_id=active_topic_id,
                topic_name=active_topic.name if active_topic else None,
                request_type=request_type or "chat",
                provider=primary_prov,
                model=primary_mod,
                prompt_summary=user_prompt if user_prompt else None,
                request_group_id=request_group_id,
                extra_diagnostics=retry_extra_diag,
                last_attempt_diagnostics=primary_abort_diag,
            )
            if primary_waiting_for_retry:
                primary_log_id = prior_primary_ids[-1] if prior_primary_ids else None
                primary_log_ids = list(prior_primary_ids)
            else:
                primary_retry_count = len(primary_capture.get("_retry_attempts") or ())
                primary_latency = resolve_final_attempt_latency_ms(
                    primary_capture,
                    primary_latency,
                    finished_at_monotonic=primary_end,
                )
                primary_meta = extract_attempt_response_metadata(
                    primary_capture,
                    error=primary_err,
                    error_meta=err_meta,
                )
                if primary_retry_count:
                    primary_diag["http_attempt"] = primary_retry_count + 1
                primary_log_id = await record_ai_attempt_log(
                    session,
                    user_id=user_id,
                    platform="max",
                    dialogue_id=active_dialogue_id,
                    topic_id=active_topic_id,
                    topic_name=active_topic.name if active_topic else None,
                    request_type=request_type or "chat",
                    provider=primary_prov,
                    model=primary_mod,
                    prompt_summary=user_prompt if user_prompt else None,
                    request_capture=primary_capture,
                    raw_response="",
                    latency_ms=primary_latency,
                    status="error",
                    request_group_id=request_group_id,
                    attempt_no=next_attempt_no,
                    attempt_role="primary",
                    error_type=err_meta["error_type"],
                    error_message=err_meta["error_message"],
                    error_classification=err_meta["error_classification"],
                    http_status=primary_meta["http_status"],
                    finish_reason=primary_meta["finish_reason"],
                    usage=primary_meta["usage"],
                    diagnostics=primary_diag if primary_diag else None,
                    provider_response_payload=err_meta["provider_response_payload"],
                )
                next_attempt_no += 1
                primary_log_ids = [i for i in (*prior_primary_ids, primary_log_id) if i is not None]

            from ai_incident_manager import get_provider_account_fingerprint, get_provider_api_key
            prim_api_k = get_provider_api_key(ai_config, primary_prov)
            prim_b_url = _get_kie_base_url(ai_config) if primary_prov.upper() == "KIE" else None
            prim_cred_scope = get_provider_account_fingerprint(prim_api_k, prim_b_url)

            # Check output budget exhausted alert on primary
            diag = err_meta["diagnostics"]
            diag_exhausted = (
                bool(diag.get("output_budget_exhausted"))
                if isinstance(diag, dict)
                else bool(getattr(diag, "output_budget_exhausted", False))
            ) if diag else False
            if (
                getattr(primary_err, "classification", None) == "output_budget_exhausted"
                or err_meta["error_classification"] == "output_budget_exhausted"
                or diag_exhausted
            ):
                diag_finish = (
                    diag.get("finish_reason")
                    if isinstance(diag, dict)
                    else getattr(diag, "finish_reason", None)
                ) if diag else None
                resolved_finish = (
                    err_meta.get("finish_reason")
                    or primary_capture.get("finish_reason")
                    or getattr(primary_err, "finish_reason", None)
                    or diag_finish
                    or "length"
                )
                diag_vis_len = (
                    diag.get("visible_content_length", 0)
                    if isinstance(diag, dict)
                    else getattr(diag, "visible_content_length", 0)
                ) if diag else 0
                diag_reas_len = (
                    diag.get("reasoning_content_length", 0)
                    if isinstance(diag, dict)
                    else getattr(diag, "reasoning_content_length", 0)
                ) if diag else 0
                await send_output_budget_exhausted_alert(
                    bot=None,
                    platform="max",
                    user_id=user_id,
                    provider=primary_prov,
                    model=primary_mod,
                    finish_reason=resolved_finish,
                    visible_content_length=diag_vis_len or 0,
                    reasoning_content_length=diag_reas_len or 0,
                    max_tokens=resolve_reported_output_budget(
                        primary_capture,
                        primary_prov,
                        primary_mod,
                    ),
                    ai_log_id=primary_log_id,
                    credential_scope=prim_cred_scope,
                    attempt_started_at=primary_started_at,
                    exception=primary_err,
                    session_maker=async_session_maker,
                )

            # Try fallback provider if configured
            fb_provider = getattr(ai_config, "fallback_provider", None)
            if isinstance(fb_provider, str):
                fb_provider = fb_provider.strip() or None
            fb_model = getattr(ai_config, "fallback_model", None)
            if isinstance(fb_model, str):
                fb_model = fb_model.strip() or None
            allow_fallback = bool(getattr(ai_config, "allow_fallback", False))
            fallback_succeeded = False

            inc_primary = None
            if not allow_fallback or not fb_provider or not fb_model:
                try:
                    from ai_incident_manager import record_ai_provider_failure
                    inc_primary = await record_ai_provider_failure(
                        None,
                        primary_prov,
                        primary_err,
                        "chat",
                        model=primary_mod,
                        fallback_provider=fb_provider if allow_fallback else None,
                        fallback_model=fb_model if allow_fallback else None,
                        fallback_succeeded=False,
                        credential_scope=prim_cred_scope,
                        attempt_started_at=primary_started_at,
                    )
                except Exception as rec_err:
                    log.warning("Failed to record MAX AI provider failure: %s", rec_err)

            if allow_fallback and (not fb_provider or not fb_model):
                real_reason = "Fallback AI provider configuration is incomplete: provider and model are required"
                fb_prov = str(fb_provider or "unconfigured")
                fb_mod = str(fb_model or "unconfigured")
                log.error(
                    "Fallback is enabled but configuration is incomplete for user %s: provider=%s model=%s",
                    user_id, fb_provider, fb_model,
                )
                fb_diag = {}
                if exclude_message_id is not None:
                    fb_diag["user_message_id"] = exclude_message_id
                fb_diag.update({
                    "classification": "configuration",
                    "detail_code": "fallback_configuration_incomplete",
                    "retryable": False,
                    "network_attempted": False,
                    "transient": False,
                    "classification_source": "application_validation",
                })
                fb_log_id = await record_ai_attempt_log(
                    session,
                    user_id=user_id,
                    platform="max",
                    dialogue_id=active_dialogue_id,
                    topic_id=active_topic_id,
                    topic_name=active_topic.name if active_topic else None,
                    request_type=request_type or "chat",
                    provider=fb_prov,
                    model=fb_mod,
                    prompt_summary=user_prompt if user_prompt else None,
                    request_capture=None,
                    raw_response="",
                    latency_ms=0,
                    status="error",
                    request_group_id=request_group_id,
                    attempt_no=next_attempt_no,
                    attempt_role="fallback",
                    error_type="AIServiceError",
                    error_message=real_reason,
                    error_classification="configuration",
                    http_status=None,
                    finish_reason=None,
                    diagnostics=fb_diag if fb_diag else None,
                    provider_response_payload=None,
                )
                next_attempt_no += 1
                fallback_config_error = AIServiceError(real_reason)
                fallback_config_error.classification = "configuration"
                fallback_config_error.detail_code = "fallback_configuration_incomplete"
                terminal_attempts = (
                    _build_ai_attempt(primary_prov, primary_mod, primary_err, attempt_role="primary"),
                    _build_ai_attempt(
                        fb_provider,
                        fb_model,
                        fallback_config_error,
                        status="CONFIGURATION_ERROR",
                        classification="configuration",
                        attempt_role="fallback",
                    ),
                )
                ai_log_ids = [i for i in (*primary_log_ids, fb_log_id) if i is not None]
                await send_terminal_ai_failure_alert(
                    bot=None,
                    platform="max",
                    user_id=user_id,
                    primary_provider=primary_prov,
                    primary_model=primary_mod,
                    fallback_provider=fb_provider,
                    fallback_model=fb_model,
                    exception=primary_err,
                    primary_error=primary_err,
                    fallback_error=fallback_config_error,
                    provider_attempts=terminal_attempts,
                    classification="configuration",
                    ai_log_ids=ai_log_ids if ai_log_ids else None,
                    incident_id=getattr(inc_primary, "id", None),
                    credential_scope=prim_cred_scope,
                    attempt_started_at=primary_started_at,
                    session_maker=async_session_maker,
                )
                service_err = AIServiceError(
                    "Основной AI-провайдер не сработал, резервный провайдер не настроен"
                )
                service_err.ai_outcome = "PRIMARY_FAILED + FALLBACK_CONFIGURATION_ERROR"
                service_err.provider_attempts = (
                    _build_ai_attempt(primary_prov, primary_mod, primary_err),
                    _build_ai_attempt(
                        fb_provider,
                        fb_model,
                        fallback_config_error,
                        status="CONFIGURATION_ERROR",
                        classification="configuration",
                    ),
                )
                service_err.classification = "configuration"
                service_err.ai_log_ids = ai_log_ids
                service_err.ai_log_id = fb_log_id or primary_log_id
                service_err.request_group_id = request_group_id
                service_err.ai_incident_recorded = True
                raise service_err from primary_err

            elif allow_fallback and fb_provider and fb_model:
                fb_key = fb_provider.strip().lower()
                if fb_key in {"claude", "anthropic"}:
                    fb_api_key = getattr(ai_config, "claude_api_key", None) or getattr(ai_config, "anthropic_api_key", None)
                else:
                    fb_api_key = getattr(ai_config, f"{fb_key}_api_key", None)
                if isinstance(fb_api_key, str):
                    fb_api_key = fb_api_key.strip() or None

                if not fb_api_key:
                    try:
                        from ai_incident_manager import record_ai_provider_failure
                        inc_primary = await record_ai_provider_failure(
                            None,
                            primary_prov,
                            primary_err,
                            "chat",
                            model=primary_mod,
                            fallback_provider=fb_provider,
                            fallback_model=fb_model,
                            fallback_succeeded=False,
                            credential_scope=prim_cred_scope,
                            attempt_started_at=primary_started_at,
                        )
                    except Exception as rec_err:
                        log.warning("Failed to record MAX AI provider failure: %s", rec_err)

                    real_reason = f"API key for fallback AI provider '{fb_provider}' is not configured"
                    fb_prov = str(fb_provider)
                    fb_mod = str(fb_model)
                    log.error("Fallback provider '%s' has no API key configured for user %s", fb_provider, user_id)
                    fb_diag = {}
                    if exclude_message_id is not None:
                        fb_diag["user_message_id"] = exclude_message_id
                    fb_diag.update({
                        "classification": "configuration",
                        "detail_code": "fallback_api_key_missing",
                        "retryable": False,
                        "network_attempted": False,
                        "transient": False,
                        "classification_source": "application_validation",
                    })
                    fb_log_id = await record_ai_attempt_log(
                        session,
                        user_id=user_id,
                        platform="max",
                        dialogue_id=active_dialogue_id,
                        topic_id=active_topic_id,
                        topic_name=active_topic.name if active_topic else None,
                        request_type=request_type or "chat",
                        provider=fb_prov,
                        model=fb_mod,
                        prompt_summary=user_prompt if user_prompt else None,
                        request_capture=None,
                        raw_response="",
                        latency_ms=0,
                        status="error",
                        request_group_id=request_group_id,
                        attempt_no=next_attempt_no,
                        attempt_role="fallback",
                        error_type="AIServiceError",
                        error_message=real_reason,
                        error_classification="configuration",
                        http_status=None,
                        finish_reason=None,
                        diagnostics=fb_diag if fb_diag else None,
                        provider_response_payload=None,
                    )
                    next_attempt_no += 1
                    fallback_config_error = AIServiceError(real_reason)
                    fallback_config_error.classification = "configuration"
                    fallback_config_error.detail_code = "fallback_api_key_missing"
                    terminal_attempts = (
                        _build_ai_attempt(primary_prov, primary_mod, primary_err, attempt_role="primary"),
                        _build_ai_attempt(
                            fb_provider,
                            fb_model,
                            fallback_config_error,
                            status="CONFIGURATION_ERROR",
                            classification="configuration",
                            attempt_role="fallback",
                        ),
                    )
                    ai_log_ids = [i for i in (*primary_log_ids, fb_log_id) if i is not None]
                    await send_terminal_ai_failure_alert(
                        bot=None,
                        platform="max",
                        user_id=user_id,
                        primary_provider=primary_prov,
                        primary_model=primary_mod,
                        fallback_provider=fb_provider,
                        fallback_model=fb_model,
                        exception=primary_err,
                        primary_error=primary_err,
                        fallback_error=fallback_config_error,
                        provider_attempts=terminal_attempts,
                        classification="configuration",
                        ai_log_ids=ai_log_ids if ai_log_ids else None,
                        incident_id=getattr(inc_primary, "id", None),
                        credential_scope=prim_cred_scope,
                        attempt_started_at=primary_started_at,
                        session_maker=async_session_maker,
                    )
                    service_err = AIServiceError(
                        "Основной AI-провайдер не сработал, резервный провайдер не настроен"
                    )
                    service_err.ai_outcome = "PRIMARY_FAILED + FALLBACK_CONFIGURATION_ERROR"
                    service_err.provider_attempts = (
                        _build_ai_attempt(primary_prov, primary_mod, primary_err),
                        _build_ai_attempt(
                            fb_provider,
                            fb_model,
                            fallback_config_error,
                            status="CONFIGURATION_ERROR",
                            classification="configuration",
                        ),
                    )
                    service_err.classification = "configuration"
                    service_err.ai_log_ids = ai_log_ids
                    service_err.ai_log_id = fb_log_id or primary_log_id
                    service_err.request_group_id = request_group_id
                    service_err.ai_incident_recorded = True
                    raise service_err from primary_err

                log.warning("Primary provider '%s' failed (%s), falling back to '%s'", ai_config.provider, primary_err, fb_provider)
                fb_timeout = resolve_fallback_timeout(ai_config)

                async def _invoke_fb(attempt_capture: dict, *, max_transport_attempts: int | None = None):
                    fb_settings_provider = {
                        "openai": PROVIDER_OPENAI,
                        "claude": PROVIDER_CLAUDE,
                        "anthropic": PROVIDER_CLAUDE,
                        "gemini": PROVIDER_GEMINI,
                        "deepseek": PROVIDER_DEEPSEEK,
                        "kie": PROVIDER_KIE,
                        "openrouter": PROVIDER_OPENROUTER,
                        "perplexity": PROVIDER_PERPLEXITY,
                    }.get(fb_key, fb_provider)
                    async with async_session_maker() as settings_session:
                        fb_model_settings = await resolve_model_settings(
                            settings_session,
                            fb_settings_provider,
                            fb_model,
                            "fallback",
                            config=ai_config,
                        )
                    fb_tokens = wire_max_output_tokens(fb_model_settings)
                    fb_temperature = wire_temperature(fb_model_settings)
                    fb_reasoning_effort = wire_reasoning_effort(fb_model_settings)

                    async def _dispatch_fb():
                        if fb_key == "openai":
                            return await _call_openai(
                                fb_api_key, fb_model, [], fb_temperature,
                                request_layout=request_layout,
                                request_capture=attempt_capture,
                                activity_tracker=activity_tracker,
                                max_completion_tokens=fb_tokens,
                                timeout=fb_timeout,
                            )
                        elif fb_key in {"claude", "anthropic"}:
                            return await _call_claude(
                                fb_api_key, fb_model, [], stable_system_prompt, fb_temperature,
                                request_layout=request_layout,
                                request_capture=attempt_capture,
                                activity_tracker=activity_tracker,
                                max_output_tokens=fb_tokens,
                                timeout=fb_timeout,
                            )
                        elif fb_key == "gemini":
                            return await _call_gemini(
                                fb_api_key, fb_model, [], stable_system_prompt, fb_temperature,
                                request_layout=request_layout,
                                request_capture=attempt_capture,
                                activity_tracker=activity_tracker,
                                max_output_tokens=fb_tokens,
                                timeout=fb_timeout,
                            )
                        elif fb_key == "deepseek":
                            return await _call_deepseek(
                                fb_api_key, fb_model, [], fb_temperature,
                                request_layout=request_layout,
                                request_capture=attempt_capture,
                                activity_tracker=activity_tracker,
                                max_output_tokens=fb_tokens,
                                reasoning_effort=fb_reasoning_effort,
                                timeout=fb_timeout,
                            )
                        elif fb_key == "kie":
                            return await _call_kie_text_chat(
                                fb_api_key, _get_kie_base_url(ai_config), fb_model, [],
                                stable_system_prompt, fb_temperature,
                                request_layout=request_layout,
                                request_capture=attempt_capture,
                                activity_tracker=activity_tracker,
                                max_output_tokens=fb_tokens,
                                timeout=fb_timeout,
                            )
                        elif fb_key == "openrouter":
                            try:
                                or_kwargs: dict = {
                                    "temperature": fb_temperature,
                                    "max_output_tokens": fb_tokens,
                                    "reasoning_effort": fb_reasoning_effort,
                                    "timeout": fb_timeout,
                                    "request_capture": attempt_capture,
                                    "activity_tracker": activity_tracker,
                                }
                                if max_transport_attempts is not None and max_transport_attempts != 2:
                                    or_kwargs["retries"] = max(0, max_transport_attempts - 1)
                                return await call_openrouter(
                                    fb_api_key,
                                    request_layout,
                                    fb_model,
                                    **or_kwargs,
                                )
                            except ProviderAdapterError as exc:
                                raise _wrap_provider_adapter_error(exc) from exc
                        elif fb_key == "perplexity":
                            try:
                                ppx_kwargs: dict = {
                                    "temperature": fb_temperature,
                                    "max_output_tokens": fb_tokens,
                                    "timeout": fb_timeout,
                                    "request_capture": attempt_capture,
                                    "activity_tracker": activity_tracker,
                                }
                                if max_transport_attempts is not None and max_transport_attempts != 2:
                                    ppx_kwargs["max_attempts"] = max(1, max_transport_attempts)
                                return await call_perplexity(
                                    fb_api_key,
                                    request_layout,
                                    fb_model,
                                    **ppx_kwargs,
                                )
                            except ProviderAdapterError as exc:
                                raise _wrap_provider_adapter_error(exc) from exc
                        else:
                            raise AIServiceError(f"Неизвестный фолбэк провайдер: {fb_provider}")

                    try:
                        return await _dispatch_fb()
                    finally:
                        if isinstance(attempt_capture, dict):
                            attempt_capture["_resolved_max_output_tokens"] = fb_tokens
                            attempt_capture["_resolved_reasoning_effort"] = fb_model_settings.reasoning_effort

                all_fb_log_ids: list[int] = []
                fb_terminal_attempts: list = []
                fb_attempts_used = 0
                fb_outer_attempt = 0
                last_fb_err: Exception | None = None
                last_fb_err_meta: dict | None = None
                last_fb_log_id: int | None = None
                fb_prov = str(fb_provider)
                fb_mod = str(fb_model)
                fb_started_at = datetime.utcnow()

                while fb_attempts_used < MAX_FALLBACK_AUTO_RETRY_ATTEMPTS:
                    fb_outer_attempt += 1
                    remaining_fb_attempts = MAX_FALLBACK_AUTO_RETRY_ATTEMPTS - fb_attempts_used
                    fallback_capture = {}
                    fb_start = time.monotonic()
                    fb_started_at = datetime.utcnow()
                    try:
                        try:
                            candidate_result = await asyncio.wait_for(
                                _invoke_fb(fallback_capture, max_transport_attempts=remaining_fb_attempts),
                                timeout=fb_timeout,
                            )
                        except asyncio.CancelledError:
                            raise
                        except (asyncio.TimeoutError, TimeoutError) as timeout_exc:
                            err = AIServiceError(f"Fallback AI provider {fb_provider} timed out after {fb_timeout}s")
                            err.classification = "timeout"
                            raise err from timeout_exc

                        candidate_result = _validate_text_response(candidate_result, provider=fb_key)
                        fb_end = time.monotonic()
                        fb_latency = int((fb_end - fb_start) * 1000)
                        fb_prov, fb_mod = _extract_effective_provider_and_model(
                            fallback_capture,
                            default_provider=str(fb_provider),
                            default_model=str(fb_model),
                        )
                        prior_fb_ids, next_attempt_no = await record_retry_attempt_logs(
                            session,
                            request_capture=fallback_capture,
                            attempt_no_start=next_attempt_no,
                            attempt_role="fallback",
                            user_id=user_id,
                            platform="max",
                            dialogue_id=active_dialogue_id,
                            topic_id=active_topic_id,
                            topic_name=active_topic.name if active_topic else None,
                            request_type=request_type or "chat",
                            provider=fb_prov,
                            model=fb_mod,
                            prompt_summary=user_prompt if user_prompt else None,
                            request_group_id=request_group_id,
                            extra_diagnostics=retry_extra_diag,
                        )
                        all_fb_log_ids.extend(i for i in prior_fb_ids if i is not None)
                        fb_retry_count = len(fallback_capture.get("_retry_attempts") or ())
                        fb_attempts_used += fb_retry_count + 1
                        fb_latency = resolve_final_attempt_latency_ms(
                            fallback_capture,
                            fb_latency,
                            finished_at_monotonic=fb_end,
                        )
                        fb_meta = extract_attempt_response_metadata(fallback_capture)
                        if is_truncated_finish_reason(fb_meta["finish_reason"]):
                            will_retry_fb = fb_attempts_used < MAX_FALLBACK_AUTO_RETRY_ATTEMPTS
                            trunc_err = AIResponseError(
                                f"Fallback AI provider {fb_prov} returned truncated response "
                                f"(finish_reason={fb_meta['finish_reason']})"
                            )
                            trunc_err.classification = "output_budget_exhausted"
                            trunc_err.finish_reason = fb_meta["finish_reason"]
                            trunc_err.http_status = fb_meta["http_status"]
                            if fb_meta["usage"] is not None:
                                trunc_err.usage = fb_meta["usage"]
                            trunc_diag: dict = {
                                "classification": "output_budget_exhausted",
                                "finish_reason": fb_meta["finish_reason"],
                                "output_budget_exhausted": True,
                                "truncated_response": True,
                                "fallback_attempt": fb_outer_attempt,
                                "will_retry": will_retry_fb,
                            }
                            if will_retry_fb:
                                trunc_diag["retry_reason"] = "output_budget_exhausted"
                            if fb_retry_count:
                                trunc_diag["http_attempt"] = fb_retry_count + 1
                            if exclude_message_id is not None:
                                trunc_diag["user_message_id"] = exclude_message_id
                            fb_log_id = await record_ai_attempt_log(
                                session,
                                user_id=user_id,
                                platform="max",
                                dialogue_id=active_dialogue_id,
                                topic_id=active_topic_id,
                                topic_name=active_topic.name if active_topic else None,
                                request_type=request_type or "chat",
                                provider=fb_prov,
                                model=fb_mod,
                                prompt_summary=user_prompt if user_prompt else None,
                                request_capture=fallback_capture,
                                raw_response=candidate_result,
                                latency_ms=fb_latency,
                                status="error",
                                request_group_id=request_group_id,
                                attempt_no=next_attempt_no,
                                attempt_role="fallback",
                                error_type=type(trunc_err).__name__,
                                error_message=str(trunc_err),
                                error_classification="output_budget_exhausted",
                                http_status=fb_meta["http_status"],
                                finish_reason=fb_meta["finish_reason"],
                                usage=fb_meta["usage"],
                                diagnostics=trunc_diag,
                            )
                            next_attempt_no += 1
                            if fb_log_id is not None:
                                all_fb_log_ids.append(fb_log_id)
                            last_fb_log_id = fb_log_id
                            last_fb_err = trunc_err
                            last_fb_err_meta = extract_error_metadata(trunc_err, provider=fb_prov)
                            last_fb_err_meta["error_classification"] = "output_budget_exhausted"
                            fb_terminal_attempts.append(
                                _build_ai_attempt(
                                    fb_prov,
                                    fb_mod,
                                    trunc_err,
                                    include_context=False,
                                    attempt_role="fallback",
                                )
                            )
                            if will_retry_fb:
                                log.warning(
                                    "Fallback provider '%s' truncated response (finish_reason=%s) on attempt %s; retrying once",
                                    fb_prov,
                                    fb_meta["finish_reason"],
                                    fb_outer_attempt,
                                )
                                continue
                            break

                        result = candidate_result
                        actual_provider, actual_model = fb_prov, fb_mod
                        extraction = extract_service_data_details(result)
                        visible_text = extraction.visible_text
                        service_blocks = extraction.blocks
                        invalid_data_blocks = extraction.invalid_count
                        if invalid_data_blocks:
                            log.warning("AI returned %s invalid DATA block(s) for user %s", invalid_data_blocks, user_id)

                        fb_diag_ok = merge_http_attempt_diagnostics(
                            service_data_diagnostics(extraction),
                            http_attempt=(fb_retry_count + 1) if fb_retry_count else None,
                        )
                        if fb_outer_attempt > 1:
                            if isinstance(fb_diag_ok, dict):
                                fb_diag_ok = dict(fb_diag_ok)
                            elif fb_diag_ok is None:
                                fb_diag_ok = {}
                            else:
                                fb_diag_ok = {"details": fb_diag_ok}
                            fb_diag_ok["fallback_attempt"] = fb_outer_attempt
                        fb_log_id = await record_ai_attempt_log(
                            session,
                            user_id=user_id,
                            platform="max",
                            dialogue_id=active_dialogue_id,
                            topic_id=active_topic_id,
                            topic_name=active_topic.name if active_topic else None,
                            request_type=request_type or "chat",
                            provider=actual_provider,
                            model=actual_model,
                            prompt_summary=user_prompt if user_prompt else None,
                            request_capture=fallback_capture,
                            raw_response=result,
                            clean_text=visible_text,
                            latency_ms=fb_latency,
                            status="success",
                            request_group_id=request_group_id,
                            attempt_no=next_attempt_no,
                            attempt_role="fallback",
                            http_status=fb_meta["http_status"],
                            finish_reason=fb_meta["finish_reason"],
                            usage=fb_meta["usage"],
                            diagnostics=fb_diag_ok,
                        )
                        next_attempt_no += 1
                        if fb_log_id is not None:
                            all_fb_log_ids.append(fb_log_id)
                        fallback_succeeded = True
                        break
                    except Exception as fb_err:
                        fb_end = time.monotonic()
                        fb_latency = int((fb_end - fb_start) * 1000)
                        fb_prov, fb_mod = _extract_effective_provider_and_model(
                            fallback_capture,
                            default_provider=str(fb_provider),
                            default_model=str(fb_model),
                        )
                        fb_err_meta = extract_error_metadata(fb_err, provider=fb_prov)
                        raw_fb_diag = fb_err_meta.get("diagnostics")
                        if isinstance(raw_fb_diag, dict):
                            fb_diag = dict(raw_fb_diag)
                        elif hasattr(raw_fb_diag, "__dict__"):
                            fb_diag = {k: v for k, v in raw_fb_diag.__dict__.items() if not k.startswith("_")}
                        else:
                            fb_diag = {}
                        if exclude_message_id is not None:
                            fb_diag["user_message_id"] = exclude_message_id
                        fb_waiting_for_retry = is_waiting_for_retry_backoff(fallback_capture)
                        fb_abort_diag = (
                            build_retry_backoff_abort_diagnostics(
                                fallback_capture,
                                total_latency_ms=fb_latency,
                                finished_at_monotonic=fb_end,
                                error_meta=fb_err_meta,
                            )
                            if fb_waiting_for_retry
                            else None
                        )
                        prior_fb_ids, next_attempt_no = await record_retry_attempt_logs(
                            session,
                            request_capture=fallback_capture,
                            attempt_no_start=next_attempt_no,
                            attempt_role="fallback",
                            user_id=user_id,
                            platform="max",
                            dialogue_id=active_dialogue_id,
                            topic_id=active_topic_id,
                            topic_name=active_topic.name if active_topic else None,
                            request_type=request_type or "chat",
                            provider=fb_prov,
                            model=fb_mod,
                            prompt_summary=user_prompt if user_prompt else None,
                            request_group_id=request_group_id,
                            extra_diagnostics=retry_extra_diag,
                            last_attempt_diagnostics=fb_abort_diag,
                        )
                        all_fb_log_ids.extend(i for i in prior_fb_ids if i is not None)
                        fb_retry_count = len(fallback_capture.get("_retry_attempts") or ())
                        if fb_waiting_for_retry:
                            fb_attempts_used += max(1, fb_retry_count)
                            fb_log_id = prior_fb_ids[-1] if prior_fb_ids else None
                            will_retry_fb = (
                                fb_attempts_used < MAX_FALLBACK_AUTO_RETRY_ATTEMPTS
                                and is_fallback_auto_retryable(fb_err, provider=fb_prov)
                            )
                        else:
                            fb_attempts_used += fb_retry_count + 1
                            fb_latency = resolve_final_attempt_latency_ms(
                                fallback_capture,
                                fb_latency,
                                finished_at_monotonic=fb_end,
                            )
                            fb_meta = extract_attempt_response_metadata(
                                fallback_capture,
                                error=fb_err,
                                error_meta=fb_err_meta,
                            )
                            will_retry_fb = (
                                fb_attempts_used < MAX_FALLBACK_AUTO_RETRY_ATTEMPTS
                                and is_fallback_auto_retryable(
                                    fb_err,
                                    provider=fb_prov,
                                    finish_reason=fb_meta["finish_reason"],
                                )
                            )
                            if fb_retry_count:
                                fb_diag["http_attempt"] = fb_retry_count + 1
                            if will_retry_fb or fb_outer_attempt > 1:
                                fb_diag["fallback_attempt"] = fb_outer_attempt
                                if will_retry_fb:
                                    fb_diag["will_retry"] = True
                                    fb_diag["retry_reason"] = fb_err_meta["error_classification"]
                            fb_log_id = await record_ai_attempt_log(
                                session,
                                user_id=user_id,
                                platform="max",
                                dialogue_id=active_dialogue_id,
                                topic_id=active_topic_id,
                                topic_name=active_topic.name if active_topic else None,
                                request_type=request_type or "chat",
                                provider=fb_prov,
                                model=fb_mod,
                                prompt_summary=user_prompt if user_prompt else None,
                                request_capture=fallback_capture,
                                raw_response="",
                                latency_ms=fb_latency,
                                status="error",
                                request_group_id=request_group_id,
                                attempt_no=next_attempt_no,
                                attempt_role="fallback",
                                error_type=fb_err_meta["error_type"],
                                error_message=fb_err_meta["error_message"],
                                error_classification=fb_err_meta["error_classification"],
                                http_status=fb_meta["http_status"],
                                finish_reason=fb_meta["finish_reason"],
                                usage=fb_meta["usage"],
                                diagnostics=fb_diag if fb_diag else None,
                                provider_response_payload=fb_err_meta["provider_response_payload"],
                            )
                            next_attempt_no += 1
                            if fb_log_id is not None:
                                all_fb_log_ids.append(fb_log_id)
                        last_fb_log_id = fb_log_id
                        last_fb_err = fb_err
                        last_fb_err_meta = fb_err_meta
                        fb_terminal_attempts.append(
                            _build_ai_attempt(
                                fb_prov,
                                fb_mod,
                                fb_err,
                                include_context=False,
                                attempt_role="fallback",
                            )
                        )
                        if will_retry_fb:
                            log.warning(
                                "Fallback provider '%s' failed (%s) on attempt %s; retrying once",
                                fb_prov,
                                fb_err_meta["error_classification"],
                                fb_outer_attempt,
                            )
                            continue
                        break

                if fallback_succeeded:
                    log.info("Fallback response generated user_id=%s provider=%s", user_id, actual_provider)
                    rec_incident = None
                    try:
                        from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success, record_ai_provider_failure
                        rec_incident = await record_ai_provider_failure(
                            None,
                            primary_prov,
                            primary_err,
                            "chat",
                            model=primary_mod,
                            fallback_provider=actual_provider,
                            fallback_model=actual_model,
                            fallback_succeeded=True,
                            credential_scope=prim_cred_scope,
                            attempt_started_at=primary_started_at,
                        )
                        fb_b_url = _get_kie_base_url(ai_config) if actual_provider.upper() == "KIE" else None
                        await record_ai_operation_success(
                            None,
                            actual_provider,
                            get_provider_account_fingerprint(fb_api_key, fb_b_url),
                            "chat",
                            actual_model,
                            attempt_started_at=fb_started_at,
                        )
                    except Exception as rec_err:
                        log.error("[AI Incident Manager] Failed to record MAX AI fallback success: %s", rec_err, exc_info=True)

                    try:
                        await send_ai_fallback_used_alert(
                            bot=None,
                            platform="max",
                            user_id=user_id,
                            request_type="chat",
                            primary_provider=primary_prov,
                            primary_model=primary_mod,
                            fallback_provider=actual_provider,
                            fallback_model=actual_model,
                            primary_error=primary_err,
                            incident_id=rec_incident.id if rec_incident else None,
                            credential_scope=prim_cred_scope,
                            attempt_started_at=primary_started_at,
                            ai_log_ids=[i for i in (*primary_log_ids, *all_fb_log_ids) if i is not None] or None,
                            session_maker=async_session_maker,
                        )
                    except Exception as alert_err:
                        log.error("[AI Incident Manager] Failed to send MAX AI fallback alert: %s", alert_err, exc_info=True)
                else:
                    fb_err = last_fb_err or AIServiceError(f"Fallback AI provider {fb_provider} failed")
                    fb_err_meta = last_fb_err_meta or extract_error_metadata(fb_err, provider=fb_prov)
                    fb_log_id = last_fb_log_id
                    inc_primary = None
                    inc_fb = None
                    try:
                        from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
                        fb_b_url = _get_kie_base_url(ai_config) if fb_prov.upper() == "KIE" else None
                        fb_cred_scope = get_provider_account_fingerprint(fb_api_key, fb_b_url)
                        inc_primary = await record_ai_provider_failure(
                            None,
                            primary_prov,
                            primary_err,
                            "chat",
                            model=primary_mod,
                            fallback_provider=fb_prov,
                            fallback_model=fb_mod,
                            fallback_succeeded=False,
                            credential_scope=prim_cred_scope,
                            enqueue_notification=False,
                            attempt_started_at=primary_started_at,
                        )
                        inc_fb = await record_ai_provider_failure(
                            None,
                            fb_prov,
                            fb_err,
                            "chat",
                            model=fb_mod,
                            fallback_succeeded=False,
                            credential_scope=fb_cred_scope,
                            enqueue_notification=False,
                            attempt_started_at=fb_started_at,
                        )
                    except Exception as rec_err:
                        log.warning("Failed to record MAX AI fallback failure: %s", rec_err)
                    log.error("Fallback provider '%s' also failed: %s", fb_provider, fb_err)
                    ai_log_ids = [i for i in (*primary_log_ids, *all_fb_log_ids) if i is not None]
                    terminal_attempts = (
                        _build_ai_attempt(primary_prov, primary_mod, primary_err, attempt_role="primary"),
                        *fb_terminal_attempts,
                    )
                    await send_terminal_ai_failure_alert(
                        bot=None,
                        platform="max",
                        user_id=user_id,
                        primary_provider=primary_prov,
                        primary_model=primary_mod,
                        fallback_provider=fb_prov,
                        fallback_model=fb_mod,
                        exception=fb_err,
                        primary_error=primary_err,
                        fallback_error=fb_err,
                        provider_attempts=terminal_attempts,
                        classification=fb_err_meta["error_classification"],
                        ai_log_ids=ai_log_ids if ai_log_ids else None,
                        incident_id=getattr(inc_fb or inc_primary, "id", None),
                        credential_scope=fb_cred_scope,
                        attempt_started_at=fb_started_at,
                        session_maker=async_session_maker,
                    )
                    service_err = AIServiceError(
                        f"Основной провайдер ({ai_config.provider}) и резервный ({fb_provider}) недоступны"
                    )
                    service_err.provider_attempts = terminal_attempts
                    service_err.ai_log_ids = ai_log_ids
                    service_err.ai_log_id = fb_log_id or primary_log_id
                    service_err.request_group_id = request_group_id
                    service_err.classification = getattr(fb_err, "classification", fb_err_meta["error_classification"])
                    service_err.ai_incident_recorded = True
                    raise service_err from fb_err

            if not fallback_succeeded:
                ai_log_ids = [i for i in (*primary_log_ids, fb_log_id) if i is not None]
                await send_terminal_ai_failure_alert(
                    bot=None,
                    platform="max",
                    user_id=user_id,
                    primary_provider=primary_prov,
                    primary_model=primary_mod,
                    fallback_provider=None,
                    fallback_model=None,
                    exception=primary_err,
                    primary_error=primary_err,
                    provider_attempts=(_build_ai_attempt(primary_prov, primary_mod, primary_err, attempt_role="primary"),),
                    classification=err_meta["error_classification"],
                    ai_log_ids=ai_log_ids if ai_log_ids else None,
                    incident_id=getattr(inc_primary, "id", None),
                    credential_scope=prim_cred_scope,
                    attempt_started_at=primary_started_at,
                    session_maker=async_session_maker,
                )
                if isinstance(primary_err, AIServiceError):
                    log.exception("AI request failed user_id=%s provider=%s topic_id=%s", user_id, ai_config.provider, user.current_topic_id)
                    primary_err.ai_log_ids = ai_log_ids
                    primary_err.ai_log_id = primary_log_id
                    primary_err.request_group_id = request_group_id
                    primary_err.ai_incident_recorded = True
                    raise
                log.exception("Unexpected AI request failure user_id=%s provider=%s topic_id=%s", user_id, ai_config.provider, user.current_topic_id)
                service_err = AIServiceError(f"Ошибка при обращении к AI-провайдеру: {primary_err}")
                service_err.ai_log_ids = ai_log_ids
                service_err.ai_log_id = primary_log_id
                service_err.request_group_id = request_group_id
                service_err.ai_incident_recorded = True
                raise service_err from primary_err

        has_media_template = bool(re.search(r'\bRENDER_IMG_MEDIA\b', visible_text, re.I))
        defer_all = bool(defer_side_effects and response_capture is not None)
        if (has_media_template or defer_all) and response_capture is not None:
            response_capture["deferred_service_blocks"] = service_blocks
            if defer_all:
                response_capture["deferred_service_scope"] = (active_dialogue_id, active_topic_id)

        # If response_capture is None, or there is no media template/deferral: persist immediately
        if service_blocks and not defer_all and (not has_media_template or response_capture is None):
            try:
                await persist_service_data_blocks(
                    async_session_maker,
                    user_id=user.id,
                    dialogue_id=active_dialogue_id,
                    topic_id=active_topic_id,
                    blocks=service_blocks,
                    apply_fn=apply_service_data_blocks,
                )
            except Exception as exc:
                log.exception("Could not save shared AI service data for user %s: %s", user_id, exc)
                raise AIServiceError(f"Ошибка сохранения метаданных диалога: {exc}") from exc

        return visible_text


async def get_ai_response_direct(
    user_id: int,
    system_prompt: str,
    user_prompt: str,
    *,
    dialogue_id: int | None = None,
    topic_id: int | None = None,
    track_user_activity: bool = False,
    activity_tracker: ActivityTracker | None = None,
    minutes_since_last_visit: int | None = None,
    minutes_since_last_message: int | None = None,
) -> str:
    request_time = activity_tracker.request_time if activity_tracker is not None else datetime.utcnow()

    async with async_session_maker() as session:
        user = await session.get(User, user_id)
        if not user:
            raise AIServiceError("Пользователь не найден")
        ai_config = await session.get(AIConfig, 1)
        if not ai_config:
            raise AIServiceError("AIConfig не найден")
        active_dialogue_id = dialogue_id or user.current_dialogue_id or 1
        active_topic_id = topic_id if topic_id is not None else user.current_topic_id

        if minutes_since_last_visit is None or minutes_since_last_message is None:
            gap_visit, gap_msg = await get_user_ai_activity_gaps(
                session,
                user_id=user.id,
                topic_id=active_topic_id,
                now=request_time,
            )
            if minutes_since_last_visit is None:
                minutes_since_last_visit = gap_visit
            if minutes_since_last_message is None:
                minutes_since_last_message = gap_msg

        request_layout = await build_isolated_request_layout(
            session,
            user=user,
            ai_config=ai_config,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            dialogue_id=active_dialogue_id,
            topic_id=active_topic_id,
            minutes_since_last_visit=minutes_since_last_visit,
            minutes_since_last_message=minutes_since_last_message,
            service_capabilities=MAX_CAPABILITIES,
            bot_scope="max",
        )

    # Session closed BEFORE external provider call
    if activity_tracker is None and track_user_activity:
        activity_tracker = ActivityTracker(
            async_session_maker,
            user_id=user_id,
            topic_id=active_topic_id,
            request_time=request_time,
            track_user_activity=True,
        )

    try:
        result = await _dispatch_provider(ai_config, request_layout, activity_tracker=activity_tracker)
        log.info("AI direct response generated user_id=%s provider=%s", user_id, ai_config.provider)
    except AIServiceError:
        log.exception("AI direct request failed user_id=%s provider=%s", user_id, ai_config.provider)
        raise
    except Exception as exc:
        log.exception("Unexpected AI direct request failure user_id=%s provider=%s", user_id, ai_config.provider)
        raise AIServiceError(f"Ошибка при прямом обращении к AI-провайдеру: {exc}") from exc

    extraction = extract_service_data_details(result)
    visible_text = extraction.visible_text
    service_blocks = extraction.blocks
    invalid_data_blocks = extraction.invalid_count
    if invalid_data_blocks:
        log.warning("Direct AI returned %s invalid DATA block(s) for user %s", invalid_data_blocks, user_id)
    if service_blocks:
        try:
            await persist_service_data_blocks(
                async_session_maker,
                user_id=user_id,
                dialogue_id=active_dialogue_id,
                topic_id=active_topic_id,
                blocks=service_blocks,
                apply_fn=apply_service_data_blocks,
            )
        except Exception as exc:
            log.exception("Could not save direct AI service data for user %s: %s", user_id, exc)
            raise AIServiceError(f"Ошибка сохранения метаданных диалога: {exc}") from exc
    return visible_text


# ---------------------------------------------------------------------------
# Voice Transcription
# ---------------------------------------------------------------------------

async def _transcribe_openai(
    api_key: str,
    file_bytes: bytes,
    filename: str,
    *,
    model: str = DEFAULT_OPENAI_TRANSCRIPTION_MODEL,
    timeout: float = 600.0,
) -> str:
    from audio_transcription import (
        TranscriptionUserError,
        resolve_openai_upload_filename,
        validate_audio_limits,
    )

    client = None
    try:
        validate_audio_limits(provider=PROVIDER_OPENAI, file_size_bytes=len(file_bytes))
        upload_filename = resolve_openai_upload_filename(filename)
        target_model = (model or "").strip() or DEFAULT_OPENAI_TRANSCRIPTION_MODEL
        ensure_model_available(PROVIDER_OPENAI, target_model, channel="transcription")
        client = AsyncOpenAI(
            api_key=api_key,
            base_url=os.getenv("BASE_URL_OPENAI", "https://api.openai.com/v1"),
            timeout=timeout,
            max_retries=0,
        )
        transcription = await client.audio.transcriptions.create(
            model=target_model,
            file=(upload_filename, file_bytes),
        )
        text = getattr(transcription, "text", None)
        if not isinstance(text, str) or not text.strip():
            err = AIResponseError("OpenAI вернул пустую транскрипцию.")
            err.classification = "empty_response"
            raise err
        return text.strip()
    except (AIServiceError, InsufficientBalanceError, TranscriptionUserError):
        raise
    except ModelUnavailableError as exc:
        err = AIServiceError(str(exc))
        err.classification = "invalid_model_or_resource"
        raise err from exc
    except Exception as exc:
        log.error("MAX OpenAI transcription error: %s", exception_summary(exc))
        raise _normalize_provider_exception(
            exc,
            provider=PROVIDER_OPENAI,
            operation="transcription",
            prefix="Ошибка при транскрибации (OpenAI API)",
        ) from exc
    finally:
        if client is not None:
            await close_async_client(client)


async def _transcribe_gemini(
    api_key: str,
    model: str,
    file_bytes: bytes,
    filename: str,
    *,
    request_capture: dict | None = None,
    timeout: float = 600.0,
) -> str:
    from audio_transcription import (
        GeminiFilesApiError,
        TranscriptionUserError,
        call_gemini_generate_transcription,
    )

    target_model = (model or "").strip() or get_default_model(PROVIDER_GEMINI, channel="transcription")
    try:
        ensure_model_available(PROVIDER_GEMINI, target_model, channel="transcription")
        status_code, data, resp_headers = await call_gemini_generate_transcription(
            api_key=api_key,
            model=target_model,
            file_bytes=file_bytes,
            filename=filename,
            transport=_build_gemini_proxy_transport(),
            timeout=timeout,
            request_capture=request_capture,
        )
    except GeminiFilesApiError as exc:
        log.error("MAX Gemini transcription REST error: status=%s stage=%s", exc.status_code, exc.stage)
        _raise_gemini_payload_failure(
            exc.body if isinstance(exc.body, dict) and exc.body else {"error": {"message": exc.message}},
            status=exc.status_code or 500,
            operation="transcription",
            prefix="Ошибка при транскрибации (Gemini API)",
            headers=exc.headers,
        )
        raise AIServiceError(f"Ошибка при транскрибации (Gemini API): {exc.message}") from exc
    except (AIServiceError, InsufficientBalanceError, AIResponseError, TranscriptionUserError):
        raise
    except ModelUnavailableError as exc:
        err = AIServiceError(str(exc))
        err.classification = "invalid_model_or_resource"
        raise err from exc
    except Exception as exc:
        raise _normalize_provider_exception(
            exc,
            provider=PROVIDER_GEMINI,
            operation="transcription",
            prefix="Ошибка при транскрибации (Gemini API)",
        ) from exc

    _raise_gemini_payload_failure(
        data,
        status=status_code,
        operation="transcription",
        prefix="Ошибка при транскрибации (Gemini API)",
        headers=resp_headers,
    )
    candidates = data.get("candidates", [])
    if not candidates:
        _raise_gemini_payload_failure(
            {"error": {"code": "empty_response", "message": "Gemini transcription returned no candidates"}},
            status=status_code,
            operation="transcription",
            prefix="Ошибка при транскрибации (Gemini API)",
            headers=resp_headers,
        )
    has_parts, text = extract_gemini_candidate_text(candidates)
    if not has_parts:
        _raise_gemini_payload_failure(
            {"error": {"code": "invalid_response", "message": "Gemini transcription candidate had no text"}},
            status=status_code,
            operation="transcription",
            prefix="Ошибка при транскрибации (Gemini API)",
            headers=resp_headers,
        )
    if not text.strip():
        _raise_gemini_payload_failure(
            {"error": {"code": "empty_response", "message": "Gemini transcription text was empty"}},
            status=status_code,
            operation="transcription",
            prefix="Ошибка при транскрибации (Gemini API)",
            headers=resp_headers,
        )
    return text.strip()


async def transcribe_audio(
    file_bytes: bytes,
    filename: str = "audio.ogg",
    *,
    user_id: int | None = None,
    duration_sec: float | None = None,
) -> str:
    """Transcribe audio bytes using the explicitly configured provider (and optional explicit fallback)."""
    import uuid
    from ai_incident_manager import (
        get_provider_account_fingerprint,
        record_ai_operation_success,
        record_ai_provider_failure,
    )
    from audio_transcription import (
        OPENAI_TRANSCRIPTION_TIMEOUT_SEC,
        TranscriptionUserError,
        get_transcription_api_key,
        normalize_transcription_provider,
        record_transcription_ai_log,
        resolve_audio_mime_type,
        resolve_configured_transcription_model,
        resolve_openai_upload_filename,
        resolve_transcription_fallback,
        validate_audio_limits,
    )

    async with async_session_maker() as session:
        config = await session.get(AIConfig, 1)
    if not config:
        raise AIServiceError("AIConfig не найден")

    provider = normalize_transcription_provider(getattr(config, "transcription_provider", None))
    if provider is None:
        raise TranscriptionUserError(
            "disabled",
            "Извините, но распознавание голосовых сообщений в данный момент отключено администратором.",
        )
    if provider not in ALL_TRANSCRIPTION_PROVIDERS:
        raise AIServiceError(f"Неизвестный провайдер транскрибации: {provider}")

    model = resolve_configured_transcription_model(config, provider) or ""
    validate_audio_limits(
        provider=provider,
        file_size_bytes=len(file_bytes),
        duration_sec=duration_sec,
    )
    if provider == PROVIDER_OPENAI:
        resolve_openai_upload_filename(filename)
    elif provider in {PROVIDER_GEMINI, PROVIDER_DEEPGRAM}:
        resolve_audio_mime_type(provider, filename)

    api_key = get_transcription_api_key(config, provider)
    if not api_key:
        raise AIServiceError(f"API ключ {provider} для транскрибации не задан")

    request_group_id = uuid.uuid4().hex
    try:
        ensure_model_available(provider, model, channel="transcription")
    except ModelUnavailableError as exc:
        err = AIServiceError(str(exc))
        err.classification = "invalid_model_or_resource"
        err.provider = provider
        err.operation = "transcription"
        err.provider_attempts = (_build_ai_attempt(provider, model, err, attempt_role="primary"),)
        await record_transcription_ai_log(
            async_session_maker,
            platform="max",
            user_id=user_id,
            provider=provider,
            model=model,
            filename=filename,
            byte_size=len(file_bytes),
            duration_sec=duration_sec,
            latency_ms=0,
            status="error",
            error=err,
            request_group_id=request_group_id,
            attempt_no=1,
            attempt_role="primary",
        )
        raise err from exc

    kie_base_url = _get_kie_base_url(config)
    kie_upload_base_url = _get_kie_upload_base_url(config)

    def _scope_for(target_provider: str, target_key: str) -> str:
        if target_provider == PROVIDER_KIE:
            return get_provider_account_fingerprint(target_key, kie_base_url)
        return get_provider_account_fingerprint(target_key)

    async def _invoke_provider(target_provider: str, target_model: str, target_key: str, capture: dict[str, Any]) -> str:
        if target_provider == PROVIDER_GEMINI:
            raw_text = await _transcribe_gemini(
                target_key,
                target_model,
                file_bytes,
                filename,
                request_capture=capture,
            )
        elif target_provider == PROVIDER_KIE:
            raw_text = await _transcribe_kie(
                target_key,
                kie_base_url,
                kie_upload_base_url,
                target_model,
                file_bytes,
                filename,
            )
        elif target_provider == PROVIDER_DEEPGRAM:
            try:
                raw_text = await call_deepgram(
                    target_key,
                    file_bytes,
                    filename,
                    model=target_model,
                    request_capture=capture,
                )
            except ProviderAdapterError as exc:
                raise _wrap_provider_adapter_error(exc) from exc
        elif target_provider == PROVIDER_OPENAI:
            raw_text = await _transcribe_openai(
                target_key,
                file_bytes,
                filename,
                model=target_model,
                timeout=OPENAI_TRANSCRIPTION_TIMEOUT_SEC,
            )
        else:
            raise AIServiceError(f"Неизвестный провайдер транскрибации: {target_provider}")
        if not isinstance(raw_text, str) or not raw_text.strip():
            empty_err = AIResponseError(f"{target_provider} вернул пустую транскрипцию.")
            empty_err.classification = "empty_response"
            raise empty_err
        return raw_text.strip()

    credential_scope = _scope_for(provider, api_key)
    request_capture: dict[str, Any] = {}
    attempt_started_at = datetime.utcnow()
    started_mono = time.monotonic()

    try:
        cleaned_text = await _invoke_provider(provider, model, api_key, request_capture)
    except TranscriptionUserError:
        raise
    except Exception as err:
        latency_ms = int((time.monotonic() - started_mono) * 1000)
        primary_attempt = _build_ai_attempt(provider, model, err, attempt_role="primary")
        fb_target, fb_skip_reason = resolve_transcription_fallback(
            config,
            primary_provider=provider,
            file_size_bytes=len(file_bytes),
            duration_sec=duration_sec,
            filename=filename,
        )
        if fb_target is None:
            if fb_skip_reason:
                log.info(
                    "Skipping MAX transcription fallback | primary=%s | reason=%s",
                    provider,
                    fb_skip_reason,
                )
                request_capture["fallback_skipped_reason"] = fb_skip_reason
                diag = dict(getattr(err, "diagnostics", {}) or {})
                diag["fallback_skipped_reason"] = fb_skip_reason
                err.diagnostics = diag
            if not getattr(err, "provider_attempts", None):
                err.provider_attempts = (primary_attempt,)
            try:
                await record_ai_provider_failure(
                    None,
                    provider,
                    err,
                    "transcription",
                    model=model,
                    credential_scope=credential_scope,
                    attempt_started_at=attempt_started_at,
                )
            except Exception as inc_exc:
                log.warning("Failed to record MAX %s transcription failure: %s", provider, inc_exc)
            await record_transcription_ai_log(
                async_session_maker,
                platform="max",
                user_id=user_id,
                provider=provider,
                model=model,
                filename=filename,
                byte_size=len(file_bytes),
                duration_sec=duration_sec,
                latency_ms=latency_ms,
                status="error",
                error=err,
                extra_capture=request_capture,
                request_group_id=request_group_id,
                attempt_no=1,
                attempt_role="primary",
            )
            raise

        log.info(
            "MAX transcription primary failed; invoking explicit fallback | primary=%s/%s | fallback=%s/%s",
            provider,
            model,
            fb_target.provider,
            fb_target.model,
        )
        await record_transcription_ai_log(
            async_session_maker,
            platform="max",
            user_id=user_id,
            provider=provider,
            model=model,
            filename=filename,
            byte_size=len(file_bytes),
            duration_sec=duration_sec,
            latency_ms=latency_ms,
            status="error",
            error=err,
            extra_capture=request_capture,
            request_group_id=request_group_id,
            attempt_no=1,
            attempt_role="primary",
        )
        fb_scope = _scope_for(fb_target.provider, fb_target.api_key)
        fb_capture: dict[str, Any] = {}
        fb_started_at = datetime.utcnow()
        fb_mono = time.monotonic()
        try:
            fb_text = await _invoke_provider(fb_target.provider, fb_target.model, fb_target.api_key, fb_capture)
        except Exception as fb_err:
            fb_latency_ms = int((time.monotonic() - fb_mono) * 1000)
            fb_attempt = _build_ai_attempt(
                fb_target.provider,
                fb_target.model,
                fb_err,
                include_context=False,
                attempt_role="fallback",
            )
            fb_err.provider_attempts = (primary_attempt, fb_attempt)
            try:
                await record_ai_provider_failure(
                    None,
                    provider,
                    err,
                    "transcription",
                    model=model,
                    fallback_provider=fb_target.provider,
                    fallback_model=fb_target.model,
                    fallback_succeeded=False,
                    credential_scope=credential_scope,
                    attempt_started_at=attempt_started_at,
                )
                await record_ai_provider_failure(
                    None,
                    fb_target.provider,
                    fb_err,
                    "transcription",
                    model=fb_target.model,
                    credential_scope=fb_scope,
                    attempt_started_at=fb_started_at,
                )
            except Exception as inc_exc:
                log.warning("Failed to record MAX transcription fallback failures: %s", inc_exc)
            await record_transcription_ai_log(
                async_session_maker,
                platform="max",
                user_id=user_id,
                provider=fb_target.provider,
                model=fb_target.model,
                filename=filename,
                byte_size=len(file_bytes),
                duration_sec=duration_sec,
                latency_ms=fb_latency_ms,
                status="error",
                error=fb_err,
                extra_capture=fb_capture,
                request_group_id=request_group_id,
                attempt_no=2,
                attempt_role="fallback",
            )
            raise fb_err from err

        fb_latency_ms = int((time.monotonic() - fb_mono) * 1000)
        try:
            await record_ai_provider_failure(
                None,
                provider,
                err,
                "transcription",
                model=model,
                fallback_provider=fb_target.provider,
                fallback_model=fb_target.model,
                fallback_succeeded=True,
                credential_scope=credential_scope,
                attempt_started_at=attempt_started_at,
            )
            await record_ai_operation_success(
                None,
                fb_target.provider,
                fb_scope,
                "transcription",
                fb_target.model,
                attempt_started_at=fb_started_at,
            )
        except Exception as inc_exc:
            log.warning("Failed to record MAX transcription fallback success: %s", inc_exc)
        await record_transcription_ai_log(
            async_session_maker,
            platform="max",
            user_id=user_id,
            provider=fb_target.provider,
            model=fb_target.model,
            filename=filename,
            byte_size=len(file_bytes),
            duration_sec=duration_sec,
            latency_ms=fb_latency_ms,
            status="success",
            transcript_text=fb_text,
            extra_capture=fb_capture,
            request_group_id=request_group_id,
            attempt_no=2,
            attempt_role="fallback",
        )
        return fb_text

    latency_ms = int((time.monotonic() - started_mono) * 1000)
    try:
        await record_ai_operation_success(
            None,
            provider,
            credential_scope,
            "transcription",
            model,
            attempt_started_at=attempt_started_at,
        )
    except Exception as inc_exc:
        log.warning("Failed to record MAX %s transcription success: %s", provider, inc_exc)
    await record_transcription_ai_log(
        async_session_maker,
        platform="max",
        user_id=user_id,
        provider=provider,
        model=model,
        filename=filename,
        byte_size=len(file_bytes),
        duration_sec=duration_sec,
        latency_ms=latency_ms,
        status="success",
        transcript_text=cleaned_text,
        extra_capture=request_capture,
        request_group_id=request_group_id,
        attempt_no=1,
        attempt_role="primary",
    )
    return cleaned_text


# ---------------------------------------------------------------------------
# Image Analysis (Vision)
# ---------------------------------------------------------------------------

async def _analyze_deepseek(
    api_key: str,
    model: str,
    image_bytes: bytes,
    system_prompt: str,
    prompt: str,
    history: list = None,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    timeout: float = 25.0,
    request_capture: dict | None = None,
) -> str:
    target_model = model or "deepseek-flash"
    ensure_model_available(PROVIDER_DEEPSEEK, target_model, channel="vision")
    image_data = base64.b64encode(image_bytes).decode("ascii")
    media_type = _guess_image_media_type(image_bytes)
    layout = (request_layout or AIRequestLayout(
        stable_system_prompt=system_prompt,
        history=normalize_request_messages(history),
    )).with_current_user_content([
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_data}", "detail": "high"}},
    ])
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0, timeout=timeout)
    payload = {
        "model": target_model,
        "messages": build_openai_chat_messages(layout),
        "max_tokens": get_provider_vision_max_tokens(PROVIDER_DEEPSEEK, target_model),
    }
    _capture_ai_request(request_capture, provider=PROVIDER_DEEPSEEK, endpoint=f"{base_url.rstrip('/')}/chat/completions", payload=payload)
    if activity_tracker is not None:
        await activity_tracker.mark_outbound_attempt_once()
    response = await client.chat.completions.create(**payload)
    choices = getattr(response, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None) if choice else None
    content = getattr(message, "content", None) if message else None
    finish_reason = getattr(choice, "finish_reason", None) if choice else None
    usage = extract_provider_usage(response)
    if request_capture is not None:
        request_capture["http_status"] = 200
        request_capture["finish_reason"] = finish_reason
        if usage is not None:
            request_capture["usage"] = usage
    if is_truncated_finish_reason(finish_reason):
        err = AIResponseError("DeepSeek Vision output budget exhausted")
        err.classification = "output_budget_exhausted"
        err.http_status = 200
        err.finish_reason = finish_reason
        if usage is not None:
            err.usage = usage
        raise err
    if not isinstance(content, str) or not content.strip():
        err = AIResponseError("DeepSeek Vision returned empty content")
        err.classification = "empty_response"
        err.http_status = 200
        err.finish_reason = finish_reason
        if usage is not None:
            err.usage = usage
        raise err
    return content.strip()


async def _analyze_gemini(
    api_key: str,
    model: str,
    image_bytes: bytes,
    system_prompt: str,
    prompt: str,
    temperature: float,
    history: list = None,
    shared_instructions: tuple[str, ...] = (),
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    timeout: float = 25.0,
    request_capture: dict | None = None,
) -> str:
    b64_data = base64.b64encode(image_bytes).decode()
    target_model = model or "gemini-3.7-flash"
    ensure_model_available(PROVIDER_GEMINI, target_model, channel="vision")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent?key={api_key}"
    
    layout = request_layout or AIRequestLayout(
        stable_system_prompt=system_prompt,
        shared_instructions=shared_instructions,
        history=normalize_request_messages(history),
    )
    layout = layout.with_current_user_content([
        {"text": prompt},
        {"inline_data": {"mime_type": "image/jpeg", "data": b64_data}},
    ])
    contents = build_gemini_contents(layout)
    generation_config: dict = {"maxOutputTokens": get_provider_vision_max_tokens(PROVIDER_GEMINI, target_model)}
    if not (target_model.startswith("gemini-3.7") or target_model.startswith("gemini-3.6")):
        generation_config["temperature"] = temperature

    payload = {
        "contents": contents,
        "systemInstruction": {
            "parts": build_gemini_system_parts(layout) or [{"text": ""}],
        },
        "generationConfig": generation_config,
    }
    _capture_ai_request(request_capture, provider="Gemini", endpoint=url, payload=payload)
    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            log.warning("Failed to mark activity before outbound call: %s", act_err)
    httpx_timeout = build_vision_httpx_timeout(timeout)
    try:
        async with httpx.AsyncClient(timeout=httpx_timeout, transport=_build_gemini_proxy_transport()) as http:
            resp = await http.post(url, json=payload, headers={"Content-Type": "application/json"})
            data = resp.json()
    except (AIServiceError, InsufficientBalanceError, AIResponseError):
        raise
    except Exception as exc:
        raise _normalize_provider_exception(
            exc,
            provider=PROVIDER_GEMINI,
            operation="vision",
            prefix="Ошибка анализа изображения (Gemini)",
        ) from exc

    candidates = data.get("candidates", []) if isinstance(data, dict) else []
    finish_reason = extract_provider_finish_reason(data)
    usage_meta = extract_provider_usage(data)

    safe_resp_payload = None
    try:
        import json
        safe_resp_payload = json.dumps(redact_gemini_thought_parts(data), ensure_ascii=False)
    except Exception:
        safe_resp_payload = None

    if request_capture is not None:
        request_capture["http_status"] = resp.status_code
        request_capture["finish_reason"] = finish_reason
        if usage_meta:
            request_capture["usage"] = usage_meta
        if safe_resp_payload is not None:
            request_capture["provider_response_payload"] = safe_resp_payload

    _raise_gemini_payload_failure(
        data,
        status=resp.status_code,
        operation="vision",
        prefix="Ошибка анализа изображения (Gemini)",
        request_capture=request_capture,
        headers=getattr(resp, "headers", None),
    )
    if not 200 <= resp.status_code < 300:
        resp.raise_for_status()

    diag_meta = {"usage": usage_meta} if usage_meta else None

    if not candidates:
        _raise_gemini_payload_failure(
            {"error": {"code": "empty_response", "message": "Gemini vision returned no candidates"}},
            status=resp.status_code,
            operation="vision",
            prefix="Ошибка анализа изображения (Gemini)",
            request_capture=request_capture,
            headers=getattr(resp, "headers", None),
        )
        raise attach_error_metadata(
            AIResponseError("Gemini vision returned empty candidates"),
            classification="empty_response",
            http_status=resp.status_code,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    has_parts, text = extract_gemini_candidate_text(candidates)
    if not text.strip() and is_truncated_finish_reason(finish_reason):
        raise attach_error_metadata(
            AIResponseError(f"Gemini vision output budget exhausted (finish_reason={finish_reason})"),
            classification="output_budget_exhausted",
            finish_reason=finish_reason,
            http_status=resp.status_code,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
            usage=usage_meta,
        )
    if not has_parts or not text:
        _raise_gemini_payload_failure(
            {"error": {"code": "empty_response", "message": "Gemini vision returned empty text"}},
            status=resp.status_code,
            operation="vision",
            prefix="Ошибка анализа изображения (Gemini)",
            request_capture=request_capture,
            headers=getattr(resp, "headers", None),
        )
    if "Ошибка: Не удалось получить текст из ответа Gemini Vision." in text:
        raise attach_error_metadata(
            AIResponseError("Gemini vision returned internal fallback text"),
            classification="empty_response",
            finish_reason=finish_reason,
            http_status=resp.status_code,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )
    if not text.strip():
        raise attach_error_metadata(
            AIResponseError("Gemini vision returned whitespace text"),
            classification="empty_response",
            finish_reason=finish_reason,
            http_status=resp.status_code,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )
    return text


async def _analyze_openai(
    api_key: str,
    model: str,
    image_bytes: bytes,
    system_prompt: str,
    prompt: str,
    temperature: float,
    history: list = None,
    shared_instructions: tuple[str, ...] = (),
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    timeout: float = 25.0,
    request_capture: dict | None = None,
) -> str:
    target_model = model or "gpt-5.6-terra"
    ensure_model_available(PROVIDER_OPENAI, target_model, channel="vision")
    b64_data = base64.b64encode(image_bytes).decode()
    base_url = os.getenv("BASE_URL_OPENAI", "https://api.openai.com/v1")
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        max_retries=0,
        timeout=timeout,
    )
    layout = request_layout or AIRequestLayout(
        stable_system_prompt=system_prompt,
        shared_instructions=shared_instructions,
        history=normalize_request_messages(history),
    )
    layout = layout.with_current_user_content([
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_data}"}},
    ])
    payload: dict = {
        "model": target_model,
        "messages": build_openai_chat_messages(layout),
        "max_completion_tokens": get_provider_vision_max_tokens(PROVIDER_OPENAI, target_model),
    }
    if not target_model.startswith("gpt-5.6"):
        payload["temperature"] = temperature
    _capture_ai_request(request_capture, provider="OpenAI", endpoint=f"{base_url.rstrip('/')}/chat/completions", payload=payload)
    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            log.warning("Failed to mark activity before outbound call: %s", act_err)
    response = await client.chat.completions.create(**payload)

    choices = getattr(response, "choices", None)
    choice = choices[0] if choices else None
    finish_reason = getattr(choice, "finish_reason", None) if choice else None
    msg = getattr(choice, "message", None) if choice else None
    refusal = getattr(msg, "refusal", None) if msg else None
    content = (getattr(msg, "content", "") or "") if msg else ""

    usage_dict = extract_provider_usage(response)

    safe_resp_payload = None
    try:
        import json
        safe_resp = {
            "id": getattr(response, "id", None),
            "model": getattr(response, "model", None),
            "choices": [{"finish_reason": finish_reason, "message": {"content": content}}],
            "usage": usage_dict,
        }
        safe_resp_payload = json.dumps(safe_resp, ensure_ascii=False)
    except Exception:
        safe_resp_payload = None

    if request_capture is not None:
        request_capture["http_status"] = 200
        request_capture["finish_reason"] = finish_reason
        if usage_dict is not None:
            request_capture["usage"] = usage_dict
        if safe_resp_payload is not None:
            request_capture["provider_response_payload"] = safe_resp_payload

    diag_meta = {"usage": usage_dict} if usage_dict else None

    if not choices:
        raise attach_error_metadata(
            AIResponseError("OpenAI vision returned empty choices"),
            classification="empty_response",
            http_status=200,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    has_refusal = isinstance(refusal, str) and bool(refusal.strip())
    is_content_filter = (finish_reason == "content_filter")
    if has_refusal or is_content_filter:
        rejection_detail = refusal if has_refusal else finish_reason
        raise attach_error_metadata(
            AIServiceError(f"OpenAI vision response blocked: {rejection_detail}"),
            classification="provider_rejection",
            finish_reason="content_filter" if is_content_filter else "refusal",
            http_status=200,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    if finish_reason == "length":
        raise attach_error_metadata(
            AIResponseError("OpenAI vision response exceeded token budget"),
            classification="output_budget_exhausted",
            finish_reason="length",
            http_status=200,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    if not content or not content.strip():
        raise attach_error_metadata(
            AIResponseError("OpenAI vision returned empty or whitespace text"),
            classification="empty_response",
            finish_reason=str(finish_reason) if finish_reason else None,
            http_status=200,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )
    return content


async def _analyze_claude(
    api_key: str,
    model: str,
    image_bytes: bytes,
    system_prompt: str,
    prompt: str,
    temperature: float,
    history: list = None,
    shared_instructions: tuple[str, ...] = (),
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    timeout: float = 25.0,
    request_capture: dict | None = None,
) -> str:
    target_model = model or "claude-sonnet-5"
    ensure_model_available(PROVIDER_CLAUDE, target_model, channel="vision")
    b64_data = base64.b64encode(image_bytes).decode()
    client = anthropic.AsyncAnthropic(
        api_key=api_key,
        max_retries=0,
        timeout=timeout,
    )
    layout = request_layout or AIRequestLayout(
        stable_system_prompt=system_prompt,
        shared_instructions=shared_instructions,
        history=normalize_request_messages(history),
    )
    layout = layout.with_current_user_content([
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64_data}},
        {"type": "text", "text": prompt},
    ])
    claude_messages = [
        {"role": message.role, "content": message.content}
        for message in layout.history
    ]
    claude_messages.append({"role": "user", "content": layout.current_user_content})
    payload: dict = {
        "model": target_model,
        "max_tokens": get_provider_vision_max_tokens(PROVIDER_CLAUDE, target_model),
        "system": build_anthropic_system(layout),
        "messages": claude_messages,
    }
    if not should_omit_claude_sampling(target_model):
        payload["temperature"] = temperature
    _capture_ai_request(
        request_capture,
        provider="Claude",
        endpoint="https://api.anthropic.com/v1/messages",
        payload=anthropic_capture_payload(payload),
    )
    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            log.warning("Failed to mark activity before outbound call: %s", act_err)
    try:
        response = await send_anthropic_message(client, payload)
    except ProviderAdapterError as exc:
        raise _wrap_provider_adapter_error(exc) from None
    finally:
        await close_async_client(client)

    stop_reason = extract_provider_finish_reason(response)
    usage_dict = extract_provider_usage(response)

    content = extract_anthropic_message_text(response).strip()

    safe_resp_payload = None
    try:
        import json
        safe_resp = {
            "id": getattr(response, "id", None),
            "model": getattr(response, "model", None),
            "stop_reason": stop_reason,
            "usage": usage_dict,
            "content": [{"type": "text", "text": content}] if content else [],
        }
        safe_resp_payload = json.dumps(safe_resp, ensure_ascii=False)
    except Exception:
        safe_resp_payload = None

    if request_capture is not None:
        request_capture["http_status"] = 200
        request_capture["finish_reason"] = stop_reason
        if usage_dict is not None:
            request_capture["usage"] = usage_dict
        if safe_resp_payload is not None:
            request_capture["provider_response_payload"] = safe_resp_payload

    diag_meta = {"usage": usage_dict} if usage_dict else None

    if stop_reason in {"refusal", "safety"}:
        raise attach_error_metadata(
            AIServiceError("Claude vision request refused by model"),
            classification="provider_rejection",
            finish_reason=stop_reason,
            http_status=200,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    if stop_reason == "max_tokens":
        raise attach_error_metadata(
            AIResponseError("Claude vision response exceeded token budget"),
            classification="output_budget_exhausted",
            finish_reason="max_tokens",
            http_status=200,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    if not response or not getattr(response, "content", None):
        raise attach_error_metadata(
            AIResponseError("Claude vision returned empty content"),
            classification="empty_response",
            finish_reason=str(stop_reason) if stop_reason else None,
            http_status=200,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )

    if not content or not content.strip():
        raise attach_error_metadata(
            AIResponseError("Claude vision returned empty or whitespace text"),
            classification="empty_response",
            finish_reason=str(stop_reason) if stop_reason else None,
            http_status=200,
            diagnostics=diag_meta,
            provider_response_payload=safe_resp_payload,
        )
    return content


async def analyze_image(
    user_id: int,
    image_bytes: bytes,
    prompt: str,
    *,
    activity_tracker: ActivityTracker | None = None,
    exclude_message_id: int | None = None,
    execution_context: VisionExecutionContext | None = None,
    response_capture: dict | None = None,
) -> str:
    """Analyze image with the configured vision provider."""
    async with async_session_maker() as session:
        user = await session.scalar(
            select(User)
            .options(selectinload(User.current_topic))
            .where(User.id == user_id)
        )
        if not user:
            raise AIServiceError("Пользователь не найден")
        config = await session.get(AIConfig, 1)
        if not config:
            raise AIServiceError("AIConfig не найден")

        if not getattr(config, "vision_provider", None) or config.vision_provider == "None":
            raise AIServiceError("Обработка изображений отключена администратором")

        primary_provider = (config.vision_provider or "Gemini").strip()
        if primary_provider not in get_capability_providers("vision"):
            err = AIServiceError(f"Неподдерживаемый провайдер для vision: {primary_provider}")
            err.classification = "configuration"
            raise err

        configured_model = getattr(config, "vision_model", None)
        if primary_provider == PROVIDER_DEEPSEEK and configured_model not in get_selectable_models(PROVIDER_DEEPSEEK, channel="vision"):
            err = AIServiceError(f"Недопустимая модель vision {configured_model} для {primary_provider}")
            err.classification = "configuration"
            raise err
        elif configured_model and is_retired_model(configured_model):
            primary_model = get_default_model(primary_provider, channel="vision")
        else:
            primary_model = configured_model or get_default_model(primary_provider, channel="vision")

        try:
            ensure_model_available(primary_provider, primary_model, channel="vision")
        except Exception as exc:
            err = AIServiceError(f"Недопустимая модель vision {configured_model} для {primary_provider}: {exc}")
            err.classification = "configuration"
            raise err from exc

        primary_api_key = None
        if primary_provider == PROVIDER_OPENAI:
            primary_api_key = config.openai_api_key or os.getenv('OPENAI_API_KEY')
        elif primary_provider == PROVIDER_CLAUDE:
            primary_api_key = config.claude_api_key
        elif primary_provider == PROVIDER_GEMINI:
            primary_api_key = config.gemini_api_key
        elif primary_provider == PROVIDER_DEEPSEEK:
            primary_api_key = config.deepseek_api_key
        elif primary_provider == PROVIDER_KIE:
            primary_api_key = getattr(config, "kie_api_key", None)
        elif primary_provider == PROVIDER_OPENROUTER:
            primary_api_key = getattr(config, "openrouter_api_key", None)

        if not primary_api_key:
            err = AIServiceError(f"API ключ для {primary_provider} (Vision) не установлен.")
            err.classification = "configuration"
            raise err

        active_dialogue_id = user.current_dialogue_id
        active_topic_id = user.current_topic_id

        request_time = activity_tracker.request_time if activity_tracker is not None else datetime.utcnow()
        gap_visit, gap_msg = await get_user_ai_activity_gaps(
            session,
            user_id=user.id,
            topic_id=active_topic_id,
            now=request_time,
        )

        if activity_tracker is None:
            activity_tracker = ActivityTracker(
                async_session_maker,
                user_id=user.id,
                topic_id=active_topic_id,
                request_time=request_time,
                track_user_activity=True,
            )

        photo_instructions = (
            "\n\nИНСТРУКЦИЯ ПО АНАЛИЗУ ФОТО:\n"
            "1. Если пользователь просит ИЗМЕНИТЬ это фото или 'сделать так же', добавь в конце: EDIT_IMG: <prompt on english>.\n"
            "2. Если нужно создать НОВОЕ фото с нуля, добавь в конце: GEN_IMG: <prompt on english>.\n"
            "3. ВАЖНО: Диалог уже начат. НЕ здоровайся, не представляйся и не используй вежливые вступления. Сразу переходи к сути разбора изображения."
        )

        stable_system_prompt = _build_user_system_prompt(user, config, user.current_topic)
        _, editable_media = await load_available_media(session, active_topic_id)
        edit_sources = format_media_edit_sources(editable_media, capabilities=MAX_CAPABILITIES, allow_image_edit=bool(getattr(config, 'allow_image_edit', False)))

        request_layout = await build_conversational_request_layout(
            session,
            user=user,
            ai_config=config,
            dialogue_id=active_dialogue_id,
            topic_id=active_topic_id,
            exclude_message_id=exclude_message_id,
            stable_system_prompt=stable_system_prompt,
            minutes_since_last_visit=gap_visit,
            minutes_since_last_message=gap_msg,
            service_capabilities=MAX_CAPABILITIES,
            modality_instructions=(photo_instructions,),
            media_edit_sources=edit_sources,
            preferred_response_locale=await resolve_user_effective_locale(session, user, platform="max"),
            bot_scope="max",
        )

    if execution_context is not None:
        execution_context = VisionExecutionContext(
            user_id=user.id,
            chat_id=execution_context.chat_id,
            dialogue_id=active_dialogue_id,
            topic_id=active_topic_id,
            topic_name=getattr(user.current_topic, "name", None) if user.current_topic else None,
            platform="max",
            bot_name=execution_context.bot_name,
            bot=execution_context.bot,
            full_name=getattr(user, "name", None) or getattr(user, "first_name", None),
            username=getattr(user, "username", None),
        )

    deadline_tracker = VisionDeadlineTracker(total_deadline_sec=85.0)
    primary_provider = (config.vision_provider or "Gemini").strip()
    primary_model = config.vision_model or get_default_model(primary_provider, channel="vision")
    temperature = _resolve_temperature(config)

    allow_fallback = bool(getattr(config, "allow_vision_fallback", False))
    fallback_provider = getattr(config, "vision_fallback_provider", None)
    fallback_model = getattr(config, "vision_fallback_model", None)
    eff_allow_fallback, fb_provider, fb_model = resolve_effective_vision_fallback(
        primary_provider,
        allow_fallback,
        fallback_provider,
        fallback_model,
    )
    if fb_provider == PROVIDER_DEEPSEEK and fb_model not in get_selectable_models(PROVIDER_DEEPSEEK, channel="vision"):
        eff_allow_fallback = False
        fb_provider = None
        fb_model = None

    attempts: list[dict] = []
    last_exception: Exception | None = None
    raw_result: str | None = None
    recovered_by_model_retry: bool = False
    recovered_by_provider_fallback: bool = False
    output_budget_exhausted_occurred: bool = False

    def _classify_vision_error(exc: Exception | None) -> str:
        if exc is None:
            return "unknown"
        res = classify_external_error(exc)
        return str(res[0]) if isinstance(res, (tuple, list)) else str(res)

    attempt_counter = 0
    request_group_id = str(uuid.uuid4())

    def _record_attempt_summary(
        provider: str,
        model: str,
        success: bool,
        error: str | None = None,
        classification: str | None = None,
        stage: str | None = None,
        attempt_role: str | None = None,
        fallback_kind: str | None = None,
        exc: Exception | None = None,
    ) -> None:
        status = "success" if success else "error"
        if attempt_role is None:
            if stage == "provider_fallback":
                attempt_role = "fallback"
                fallback_kind = fallback_kind or "provider"
            elif stage in ("inference_retry", "kie_alternate_model"):
                attempt_role = "fallback"
                fallback_kind = fallback_kind or "model"
            else:
                attempt_role = "primary"
        att_diag: dict[str, Any] | None = None
        att_retryable: bool | None = None
        att_network_attempted: bool | None = None
        att_exc_class: str | None = None
        if exc is not None:
            from provider_failures import normalize_exception
            att_failure = normalize_exception(exc, provider or "", "vision")
            att_diag = dict(att_failure.diagnostics())
            err_diag_obj = getattr(exc, "diagnostics", None)
            if err_diag_obj is not None:
                for dk in ("reasoning_content_present", "visible_content_length", "reasoning_content_length"):
                    dv = err_diag_obj.get(dk) if isinstance(err_diag_obj, dict) else getattr(err_diag_obj, dk, None)
                    if dv is not None and dk not in att_diag:
                        att_diag[dk] = dv
            att_retryable = att_failure.retryable
            att_network_attempted = att_failure.network_attempted
            att_exc_class = type(root_cause_exception(exc) or exc).__name__
        attempts.append({
            "provider": provider,
            "model": model,
            "status": status,
            "classification": classification,
            "error": sanitize_vision_text(error) if error else None,
            "attempt_no": len(attempts) + 1,
            "attempt_role": attempt_role,
            "fallback_kind": fallback_kind,
            "stage": stage,
            "success": success,
            "retryable": att_retryable,
            "network_attempted": att_network_attempted,
            "diagnostics": att_diag,
            "exception_class": att_exc_class,
        })

    async def _record_attempt_log(
        provider: str,
        model: str,
        success: bool,
        error_msg: str | None,
        classification: Any | None,
        duration_ms: int,
        http_status: int | None,
        request_payload: dict | None,
        raw_response: str | None,
        diagnostics: dict | None = None,
        *,
        finish_reason: str | None = None,
        provider_response_payload: str | None = None,
    ):
        nonlocal attempt_counter
        if execution_context is None:
            return
        attempt_counter += 1

        if finish_reason is None and isinstance(request_payload, dict):
            finish_reason = request_payload.get("finish_reason")
        if http_status is None and isinstance(request_payload, dict):
            http_status = request_payload.get("http_status")
        if provider_response_payload is None and isinstance(request_payload, dict):
            provider_response_payload = request_payload.get("provider_response_payload")

        if diagnostics is None:
            diagnostics = {}
        if isinstance(diagnostics, dict) and isinstance(request_payload, dict):
            for k in ("usage", "finish_reason", "provider_code"):
                if k in request_payload and k not in diagnostics:
                    diagnostics[k] = request_payload[k]

        sanitized_payload = sanitize_vision_request_payload(request_payload)
        sanitized_response = sanitize_vision_text(raw_response)
        sanitized_error = sanitize_vision_text(error_msg)
        sanitized_diag = sanitize_vision_request_payload(diagnostics) if diagnostics else None
        sanitized_resp_payload = sanitize_vision_text(provider_response_payload) if provider_response_payload else None

        eff_cls = (
            str(classification[0])
            if isinstance(classification, (tuple, list))
            else (str(classification) if classification else None)
        )
        stage = diagnostics.get("stage") if isinstance(diagnostics, dict) else None
        if stage == "provider_fallback":
            role = "fallback"
            if isinstance(diagnostics, dict) and "fallback_kind" not in diagnostics:
                diagnostics["fallback_kind"] = "provider"
        elif stage in ("inference_retry", "kie_alternate_model"):
            role = "fallback"
            if isinstance(diagnostics, dict) and "fallback_kind" not in diagnostics:
                diagnostics["fallback_kind"] = "model"
        else:
            role = "primary"

        status = "success" if success else "error"
        clean_text = raw_response if success else None
        if finish_reason is None and isinstance(diagnostics, dict):
            finish_reason = diagnostics.get("finish_reason")

        retry_count = len(request_payload.get("_retry_attempts") or ()) if isinstance(request_payload, dict) else 0
        final_duration_ms = duration_ms
        if retry_count:
            now_mono = time.monotonic()
            waiting_for_retry = (not success) and is_waiting_for_retry_backoff(request_payload)
            abort_diag = (
                build_retry_backoff_abort_diagnostics(
                    request_payload,
                    total_latency_ms=duration_ms,
                    finished_at_monotonic=now_mono,
                    error_classification=eff_cls,
                    error_message=sanitized_error,
                )
                if waiting_for_retry
                else None
            )
            async with async_session_maker() as audit_session:
                _, next_no = await record_retry_attempt_logs(
                    audit_session,
                    request_capture=request_payload,
                    attempt_no_start=attempt_counter,
                    attempt_role=role,
                    user_id=execution_context.user_id,
                    platform=execution_context.platform,
                    dialogue_id=execution_context.dialogue_id,
                    topic_id=execution_context.topic_id,
                    topic_name=execution_context.topic_name,
                    request_type="vision",
                    provider=provider,
                    model=model,
                    prompt_summary=prompt[:100] if prompt else None,
                    request_group_id=request_group_id,
                    sanitize_capture_fn=sanitize_vision_request_payload,
                    last_attempt_diagnostics=abort_diag,
                )
            if waiting_for_retry:
                attempt_counter = max(0, next_no - 1)
                return
            attempt_counter = next_no
            final_duration_ms = resolve_final_attempt_latency_ms(
                request_payload,
                duration_ms,
                finished_at_monotonic=now_mono,
            )
            sanitized_diag = merge_http_attempt_diagnostics(sanitized_diag, http_attempt=retry_count + 1)

        eff_usage = extract_attempt_response_metadata(request_payload)["usage"]
        async with async_session_maker() as audit_session:
            await record_ai_attempt_log(
                audit_session,
                user_id=execution_context.user_id,
                dialogue_id=execution_context.dialogue_id,
                topic_id=execution_context.topic_id,
                topic_name=execution_context.topic_name,
                platform=execution_context.platform,
                request_type="vision",
                provider=provider,
                model=model,
                prompt_summary=prompt[:100] if prompt else None,
                request_capture=sanitized_payload,
                raw_response=sanitized_response,
                clean_text=clean_text,
                latency_ms=final_duration_ms,
                status=status,
                request_group_id=request_group_id,
                attempt_no=attempt_counter,
                attempt_role=role,
                error_message=sanitized_error,
                error_classification=eff_cls,
                http_status=http_status,
                finish_reason=finish_reason,
                usage=eff_usage,
                diagnostics=sanitized_diag,
                provider_response_payload=sanitized_resp_payload,
            )

    async def _execute_provider_call(
        call_provider: str,
        call_model: str,
        stage_budget: float,
        *,
        file_url: str | None = None,
        request_capture: dict | None = None,
    ) -> str:
        prov = call_provider.strip()
        if prov == PROVIDER_GEMINI:
            api_key = config.gemini_api_key
            if not api_key:
                raise AIServiceError("API ключ Gemini для vision не задан")
            return await _analyze_gemini(
                api_key,
                call_model,
                image_bytes,
                request_layout.stable_system_prompt,
                prompt,
                temperature,
                history=list(request_layout.history),
                request_layout=request_layout,
                activity_tracker=activity_tracker,
                timeout=stage_budget,
                request_capture=request_capture,
            )
        elif prov in {PROVIDER_CLAUDE, "Anthropic"}:
            api_key = config.claude_api_key
            if not api_key:
                raise AIServiceError("API ключ Claude для vision не задан")
            return await _analyze_claude(
                api_key,
                call_model,
                image_bytes,
                request_layout.stable_system_prompt,
                prompt,
                temperature,
                history=list(request_layout.history),
                request_layout=request_layout,
                activity_tracker=activity_tracker,
                timeout=stage_budget,
                request_capture=request_capture,
            )
        elif prov == PROVIDER_DEEPSEEK:
            api_key = config.deepseek_api_key
            if not api_key:
                raise AIServiceError("API ключ DeepSeek для vision не задан")
            return await _analyze_deepseek(
                api_key,
                call_model,
                image_bytes,
                request_layout.stable_system_prompt,
                prompt,
                history=list(request_layout.history),
                request_layout=request_layout,
                activity_tracker=activity_tracker,
                timeout=stage_budget,
                request_capture=request_capture,
            )
        elif prov == PROVIDER_KIE:
            api_key = getattr(config, "kie_api_key", None)
            if not api_key:
                raise AIServiceError("API ключ KIE для vision не задан")
            if not file_url:
                raise AIServiceError("KIE vision requires uploaded file URL")
            return await _call_kie_vision_inference(
                api_key,
                _get_kie_base_url(config),
                call_model,
                file_url,
                request_layout.stable_system_prompt,
                prompt,
                temperature,
                request_layout=request_layout,
                activity_tracker=activity_tracker,
                timeout=stage_budget,
                request_capture=request_capture,
            )
        elif prov == PROVIDER_OPENAI:
            api_key = config.openai_api_key or os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise AIServiceError("API ключ OpenAI для vision не задан")
            return await _analyze_openai(
                api_key,
                call_model,
                image_bytes,
                request_layout.stable_system_prompt,
                prompt,
                temperature,
                history=list(request_layout.history),
                request_layout=request_layout,
                activity_tracker=activity_tracker,
                timeout=stage_budget,
                request_capture=request_capture,
            )
        elif prov == PROVIDER_OPENROUTER:
            api_key = getattr(config, "openrouter_api_key", None)
            if not api_key:
                raise AIServiceError("API ключ OpenRouter для vision не задан")
            vision_layout = build_openrouter_vision_layout(
                request_layout,
                image_bytes,
                mime_type=_guess_image_media_type(image_bytes),
                user_instruction=prompt,
            )
            try:
                return await call_openrouter(
                    api_key,
                    vision_layout,
                    call_model,
                    temperature=temperature,
                    max_output_tokens=get_provider_vision_max_tokens(PROVIDER_OPENROUTER, call_model),
                    timeout=stage_budget,
                    operation="vision",
                    request_capture=request_capture,
                    activity_tracker=activity_tracker,
                )
            except ProviderAdapterError as exc:
                raise _wrap_provider_adapter_error(exc) from exc
        else:
            err = AIServiceError(f"Неподдерживаемый провайдер для vision: {prov}")
            err.classification = "configuration"
            raise err

    # --- PRIMARY ATTEMPT(S) ---
    prim_started_at = datetime.utcnow()
    if primary_provider == PROVIDER_KIE:
        kie_api_key = getattr(config, "kie_api_key", None)
        if not kie_api_key:
            raise AIServiceError("API ключ KIE для vision не задан")
        candidates = order_kie_vision_candidates(
            primary_model,
            selectable_models=get_selectable_models(PROVIDER_KIE, "vision"),
        )
        upload_base_url = _get_kie_upload_base_url(config)
        upload_stage_cap = 20.0
        upload_start = time.monotonic()
        file_url: str | None = None
        upload_err: Exception | None = None

        for upload_attempt_idx in range(2):
            rem_upload = upload_stage_cap - (time.monotonic() - upload_start)
            if rem_upload < 3.0 or deadline_tracker.remaining_time() <= 5.0:
                break
            up_budget = deadline_tracker.stage_budget(max_stage_budget=rem_upload, reserve_sec=5.0, min_required=3.0)
            if up_budget < 3.0:
                break
            t0 = time.monotonic()
            try:
                file_url = await run_coro_with_timeout(
                    _upload_file_to_kie(
                        kie_api_key,
                        upload_base_url,
                        image_bytes,
                        _guess_filename(image_bytes, "vision_input", "jpg"),
                        "images",
                        timeout=up_budget,
                        activity_tracker=activity_tracker,
                    ),
                    timeout_sec=up_budget,
                )
                upload_err = None
                break
            except Exception as exc:
                t_spent = int((time.monotonic() - t0) * 1000)
                classification = _classify_vision_error(exc)
                attach_error_metadata(exc, classification=classification, stage="kie_upload")
                upload_err = exc
                if upload_attempt_idx == 0 and should_retry_kie_vision_upload(classification):
                    log.warning("KIE upload transient failure (%s), retrying upload once...", exc)
                    continue
                break

        if file_url is None:
            up_cls = _classify_vision_error(upload_err) if upload_err else "timeout"
            meta = extract_error_metadata(upload_err) if upload_err else {}
            _record_attempt_summary(
                PROVIDER_KIE,
                candidates[0] if candidates else primary_model,
                False,
                error=str(upload_err or "KIE upload timeout"),
                classification=up_cls,
                stage="kie_upload",
                exc=upload_err,
            )
            await _record_attempt_log(
                PROVIDER_KIE,
                candidates[0] if candidates else primary_model,
                False,
                str(upload_err or "KIE upload timeout"),
                up_cls,
                int((time.monotonic() - upload_start) * 1000),
                meta.get("http_status"),
                None,
                None,
                {"stage": "kie_upload", "inference_http_started": False},
                finish_reason=meta.get("finish_reason"),
                provider_response_payload=meta.get("provider_response_payload"),
            )
            last_exception = upload_err or AIServiceError("Не удалось загрузить изображение в KIE")
        else:
            # Inference on Candidate 1
            cand1 = candidates[0]
            stage_budget = deadline_tracker.stage_budget(max_stage_budget=25.0, reserve_sec=5.0, min_required=3.0)
            t0 = time.monotonic()
            cand1_capture = {}
            cand1_diag = {"stage": "inference"}
            try:
                raw_result = await run_coro_with_timeout(
                    _execute_provider_call(PROVIDER_KIE, cand1, stage_budget, file_url=file_url, request_capture=cand1_capture),
                    timeout_sec=stage_budget,
                )
                dur = int((time.monotonic() - t0) * 1000)
                _record_attempt_summary(PROVIDER_KIE, cand1, True, stage="inference")
                for k in ("usage", "finish_reason", "provider_code"):
                    if k in cand1_capture:
                        cand1_diag[k] = cand1_capture[k]
                await _record_attempt_log(
                    PROVIDER_KIE,
                    cand1,
                    True,
                    None,
                    None,
                    dur,
                    cand1_capture.get("http_status") or 200,
                    cand1_capture,
                    raw_result,
                    cand1_diag,
                    finish_reason=cand1_capture.get("finish_reason"),
                    provider_response_payload=cand1_capture.get("provider_response_payload"),
                )
            except Exception as exc:
                dur = int((time.monotonic() - t0) * 1000)
                classification = _classify_vision_error(exc)
                if classification == "output_budget_exhausted":
                    output_budget_exhausted_occurred = True
                attach_error_metadata(exc, classification=classification, stage="inference")
                meta = extract_error_metadata(exc)
                _record_attempt_summary(
                    PROVIDER_KIE,
                    cand1,
                    False,
                    error=str(exc),
                    classification=classification,
                    stage="inference",
                    exc=exc,
                )
                for k in ("usage", "finish_reason", "provider_code"):
                    if k in cand1_capture:
                        cand1_diag[k] = cand1_capture[k]
                    elif k in meta:
                        cand1_diag[k] = meta[k]
                await _record_attempt_log(
                    PROVIDER_KIE,
                    cand1,
                    False,
                    str(exc),
                    classification,
                    dur,
                    meta.get("http_status") or cand1_capture.get("http_status"),
                    cand1_capture,
                    None,
                    cand1_diag,
                    finish_reason=meta.get("finish_reason") or cand1_capture.get("finish_reason"),
                    provider_response_payload=meta.get("provider_response_payload") or cand1_capture.get("provider_response_payload"),
                )
                last_exception = exc

                # Same-KIE candidate 2 retry
                if len(candidates) > 1 and should_retry_kie_vision_model(classification):
                    cand2 = candidates[1]
                    if deadline_tracker.remaining_time() > 5.0:
                        cand2_budget = deadline_tracker.stage_budget(max_stage_budget=20.0, reserve_sec=5.0, min_required=3.0)
                        if cand2_budget >= 3.0:
                            log.info("Retrying KIE vision with alternate model %s (reusing file_url)", cand2)
                            t2_start = time.monotonic()
                            cand2_capture = {}
                            cand2_diag = {"stage": "inference_retry", "fallback_kind": "model"}
                            try:
                                raw_result = await run_coro_with_timeout(
                                    _execute_provider_call(PROVIDER_KIE, cand2, cand2_budget, file_url=file_url, request_capture=cand2_capture),
                                    timeout_sec=cand2_budget,
                                )
                                dur2 = int((time.monotonic() - t2_start) * 1000)
                                recovered_by_model_retry = True
                                _record_attempt_summary(PROVIDER_KIE, cand2, True, stage="inference_retry", fallback_kind="model")
                                for k in ("usage", "finish_reason", "provider_code"):
                                    if k in cand2_capture:
                                        cand2_diag[k] = cand2_capture[k]
                                await _record_attempt_log(
                                    PROVIDER_KIE,
                                    cand2,
                                    True,
                                    None,
                                    None,
                                    dur2,
                                    cand2_capture.get("http_status") or 200,
                                    cand2_capture,
                                    raw_result,
                                    cand2_diag,
                                    finish_reason=cand2_capture.get("finish_reason"),
                                    provider_response_payload=cand2_capture.get("provider_response_payload"),
                                )
                            except Exception as exc2:
                                dur2 = int((time.monotonic() - t2_start) * 1000)
                                cls2 = _classify_vision_error(exc2)
                                if cls2 == "output_budget_exhausted":
                                    output_budget_exhausted_occurred = True
                                attach_error_metadata(exc2, classification=cls2, stage="inference_retry")
                                meta2 = extract_error_metadata(exc2)
                                _record_attempt_summary(
                                    PROVIDER_KIE,
                                    cand2,
                                    False,
                                    error=str(exc2),
                                    classification=cls2,
                                    stage="inference_retry",
                                    fallback_kind="model",
                                    attempt_role="fallback",
                                    exc=exc2,
                                )
                                for k in ("usage", "finish_reason", "provider_code"):
                                    if k in cand2_capture:
                                        cand2_diag[k] = cand2_capture[k]
                                    elif k in meta2:
                                        cand2_diag[k] = meta2[k]
                                await _record_attempt_log(
                                    PROVIDER_KIE,
                                    cand2,
                                    False,
                                    str(exc2),
                                    cls2,
                                    dur2,
                                    meta2.get("http_status") or cand2_capture.get("http_status"),
                                    cand2_capture,
                                    None,
                                    cand2_diag,
                                    finish_reason=meta2.get("finish_reason") or cand2_capture.get("finish_reason"),
                                    provider_response_payload=meta2.get("provider_response_payload") or cand2_capture.get("provider_response_payload"),
                                )
                                last_exception = exc2

    else:
        # Direct provider (OpenAI, Claude, Gemini)
        stage_budget = deadline_tracker.stage_budget(max_stage_budget=25.0, reserve_sec=5.0, min_required=3.0)
        t0 = time.monotonic()
        prim_capture = {}
        prim_diag = {"stage": "inference"}
        try:
            raw_result = await run_coro_with_timeout(
                _execute_provider_call(primary_provider, primary_model, stage_budget, request_capture=prim_capture),
                timeout_sec=stage_budget,
            )
            dur = int((time.monotonic() - t0) * 1000)
            _record_attempt_summary(primary_provider, primary_model, True, stage="inference")
            for k in ("usage", "finish_reason", "provider_code"):
                if k in prim_capture:
                    prim_diag[k] = prim_capture[k]
            await _record_attempt_log(
                primary_provider,
                primary_model,
                True,
                None,
                None,
                dur,
                prim_capture.get("http_status") or 200,
                prim_capture,
                raw_result,
                prim_diag,
                finish_reason=prim_capture.get("finish_reason"),
                provider_response_payload=prim_capture.get("provider_response_payload"),
            )
        except Exception as exc:
            dur = int((time.monotonic() - t0) * 1000)
            classification = _classify_vision_error(exc)
            if classification == "output_budget_exhausted":
                output_budget_exhausted_occurred = True
            attach_error_metadata(exc, classification=classification, stage="inference")
            meta = extract_error_metadata(exc)
            _record_attempt_summary(
                primary_provider,
                primary_model,
                False,
                error=str(exc),
                classification=classification,
                stage="inference",
                exc=exc,
            )
            for k in ("usage", "finish_reason", "provider_code"):
                if k in prim_capture:
                    prim_diag[k] = prim_capture[k]
                elif k in meta:
                    prim_diag[k] = meta[k]
            await _record_attempt_log(
                primary_provider,
                primary_model,
                False,
                str(exc),
                classification,
                dur,
                meta.get("http_status") or prim_capture.get("http_status"),
                prim_capture,
                None,
                prim_diag,
                finish_reason=meta.get("finish_reason") or prim_capture.get("finish_reason"),
                provider_response_payload=meta.get("provider_response_payload") or prim_capture.get("provider_response_payload"),
            )
            last_exception = exc

    # --- PROVIDER FALLBACK STAGE ---
    if raw_result is not None and not recovered_by_provider_fallback:
        try:
            from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success
            b_url = _get_kie_base_url(config) if primary_provider == "KIE" else None
            p_k = getattr(config, f"{primary_provider.lower()}_api_key", None)
            if primary_provider.lower() in ("claude", "anthropic"):
                p_k = getattr(config, "claude_api_key", None)
            await record_ai_operation_success(
                None,
                primary_provider,
                get_provider_account_fingerprint(p_k, b_url),
                "vision",
                primary_model,
                attempt_started_at=prim_started_at,
            )
        except Exception as rec_err:
            log.warning("Failed to record MAX vision primary success: %s", rec_err)

    fallback_attempted = False
    fb_eligible = False
    fb_budget = 0.0
    if raw_result is None and eff_allow_fallback and fb_provider and fb_model and last_exception is not None:
        is_diff = str(fb_provider).strip().lower() != str(primary_provider).strip().lower()
        is_supported = str(fb_provider).strip() in get_capability_providers("vision_fallback")
        is_valid_model = bool(fb_model)
        try:
            if is_valid_model and is_supported:
                validate_model_selection(fb_provider, fb_model, channel="vision_fallback")
            else:
                is_valid_model = False
        except Exception:
            is_valid_model = False

        has_key = False
        if fb_provider == PROVIDER_KIE:
            has_key = bool(getattr(config, "kie_api_key", None))
        elif fb_provider == PROVIDER_GEMINI:
            has_key = bool(getattr(config, "gemini_api_key", None))
        elif fb_provider in (PROVIDER_CLAUDE, "Anthropic"):
            has_key = bool(getattr(config, "claude_api_key", None))
        elif fb_provider == PROVIDER_OPENAI:
            has_key = bool(getattr(config, "openai_api_key", None) or os.getenv("OPENAI_API_KEY"))
        elif fb_provider == PROVIDER_OPENROUTER:
            has_key = bool(getattr(config, "openrouter_api_key", None))
        elif fb_provider == PROVIDER_DEEPSEEK:
            has_key = bool(getattr(config, "deepseek_api_key", None))

        last_cls = _classify_vision_error(last_exception)
        primary_tokens = get_provider_vision_max_tokens(primary_provider, primary_model)
        fallback_tokens = get_provider_vision_max_tokens(fb_provider, fb_model) if is_supported else 0

        if is_diff and is_supported and is_valid_model and has_key and should_use_vision_provider_fallback(last_cls, primary_tokens, fallback_tokens):
            fb_budget = deadline_tracker.stage_budget(max_stage_budget=15.0, reserve_sec=5.0, min_required=3.0)
            if fb_budget >= 3.0:
                fb_eligible = True

    inc_prim = None
    inc_fb = None
    fb_cred_scope = None
    fb_started_at = None
    from ai_incident_manager import get_provider_account_fingerprint, get_provider_api_key
    prim_api_k = get_provider_api_key(config, primary_provider)
    prim_b_url = _get_kie_base_url(config) if primary_provider.upper() == "KIE" else None
    prim_cred_scope = get_provider_account_fingerprint(prim_api_k, prim_b_url)

    if not fb_eligible and last_exception is not None:
        try:
            from ai_incident_manager import record_ai_provider_failure
            inc_prim = await record_ai_provider_failure(
                None,
                primary_provider,
                last_exception,
                "vision",
                model=primary_model,
                fallback_provider=fb_provider if eff_allow_fallback else None,
                fallback_model=fb_model if eff_allow_fallback else None,
                fallback_succeeded=False,
                credential_scope=prim_cred_scope,
                attempt_started_at=prim_started_at,
            )
        except Exception as rec_err:
            log.warning("Failed to record MAX vision primary failure: %s", rec_err)

    primary_exception = last_exception
    fb_exception: Exception | None = None
    if fb_eligible:
        fallback_attempted = True
        log.info("Attempting vision provider fallback to %s/%s with budget %.1fs", fb_provider, fb_model, fb_budget)
        t_fb = time.monotonic()
        fb_started_at = datetime.utcnow()
        fb_stage_cap = 15.0
        fb_capture = {}
        fb_diag = {"stage": "provider_fallback", "fallback_kind": "provider"}
        try:
            if fb_provider == PROVIDER_KIE:
                fb_file_url = None
                fb_upload_err = None
                for fb_up_attempt in range(2):
                    elapsed = time.monotonic() - t_fb
                    rem_stage = fb_stage_cap - elapsed
                    if rem_stage < 3.0 or deadline_tracker.remaining_time() <= 5.0:
                        if fb_upload_err is not None:
                            raise fb_upload_err
                        raise AIServiceError("Недостаточно времени для загрузки в KIE (fallback)")
                    fb_upload_budget = deadline_tracker.stage_budget(max_stage_budget=rem_stage, reserve_sec=5.0, min_required=3.0)
                    if fb_upload_budget < 3.0:
                        if fb_upload_err is not None:
                            raise fb_upload_err
                        raise AIServiceError("Недостаточно времени для загрузки в KIE (fallback)")
                    try:
                        fb_file_url = await run_coro_with_timeout(
                            _upload_file_to_kie(
                                getattr(config, "kie_api_key", None),
                                _get_kie_upload_base_url(config),
                                image_bytes,
                                _guess_filename(image_bytes, "vision_fb", "jpg"),
                                "images",
                                timeout=fb_upload_budget,
                                activity_tracker=activity_tracker,
                            ),
                            timeout_sec=fb_upload_budget,
                        )
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as up_exc:
                        fb_upload_err = up_exc
                        if fb_up_attempt == 0:
                            up_cls = _classify_vision_error(up_exc)
                            if should_retry_kie_vision_upload(up_cls):
                                rem_after_err = fb_stage_cap - (time.monotonic() - t_fb)
                                rem_tracker = deadline_tracker.stage_budget(max_stage_budget=rem_after_err, reserve_sec=5.0, min_required=3.0)
                                if rem_after_err >= 3.0 and rem_tracker >= 3.0:
                                    log.info("Retrying KIE provider fallback upload after transient error: %s", up_exc)
                                    continue
                        raise up_exc

                if not fb_file_url:
                    if fb_upload_err:
                        raise fb_upload_err
                    raise AIServiceError("Не удалось получить URL файла KIE для fallback")

                fb_spent_after_up = time.monotonic() - t_fb
                fb_inf_rem = fb_stage_cap - fb_spent_after_up
                if fb_inf_rem < 3.0:
                    raise AIServiceError("Недостаточно времени для инференса KIE (fallback)")
                fb_inf_budget = deadline_tracker.stage_budget(max_stage_budget=fb_inf_rem, reserve_sec=5.0, min_required=3.0)
                if fb_inf_budget < 3.0:
                    raise AIServiceError("Недостаточно времени для инференса KIE (fallback)")
                raw_result = await run_coro_with_timeout(
                    _execute_provider_call(
                        fb_provider,
                        fb_model,
                        fb_inf_budget,
                        file_url=fb_file_url,
                        request_capture=fb_capture,
                    ),
                    timeout_sec=fb_inf_budget,
                )
            else:
                raw_result = await run_coro_with_timeout(
                    _execute_provider_call(fb_provider, fb_model, fb_budget, request_capture=fb_capture),
                    timeout_sec=fb_budget,
                )

            dur_fb = int((time.monotonic() - t_fb) * 1000)
            recovered_by_provider_fallback = True
            _record_attempt_summary(fb_provider, fb_model, True, stage="provider_fallback", fallback_kind="provider")
            for k in ("usage", "finish_reason", "provider_code"):
                if k in fb_capture:
                    fb_diag[k] = fb_capture[k]
            await _record_attempt_log(
                fb_provider,
                fb_model,
                True,
                None,
                None,
                dur_fb,
                fb_capture.get("http_status") or 200,
                fb_capture,
                raw_result,
                fb_diag,
                finish_reason=fb_capture.get("finish_reason"),
                provider_response_payload=fb_capture.get("provider_response_payload"),
            )

            rec_v_incident = None
            try:
                from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success, record_ai_provider_failure
                rec_v_incident = await record_ai_provider_failure(
                    None,
                    primary_provider,
                    last_exception,
                    "vision",
                    model=primary_model,
                    fallback_provider=fb_provider,
                    fallback_model=fb_model,
                    fallback_succeeded=True,
                    credential_scope=prim_cred_scope,
                    attempt_started_at=prim_started_at,
                )
                fb_k = getattr(config, f"{fb_provider.lower()}_api_key", None)
                if fb_provider.lower() in ("claude", "anthropic"):
                    fb_k = getattr(config, "claude_api_key", None)
                fb_b_url = _get_kie_base_url(config) if fb_provider == "KIE" else None
                await record_ai_operation_success(
                    None,
                    fb_provider,
                    get_provider_account_fingerprint(fb_k, fb_b_url),
                    "vision",
                    fb_model,
                    attempt_started_at=fb_started_at,
                )
            except Exception as rec_err:
                log.error("[AI Incident Manager] Failed to record MAX vision fallback success: %s", rec_err, exc_info=True)

            try:
                await send_ai_fallback_used_alert(
                    bot=execution_context.bot if execution_context else None,
                    platform=getattr(execution_context, "platform", "max") or "max",
                    user_id=getattr(execution_context, "user_id", None),
                    chat_id=getattr(execution_context, "chat_id", None),
                    bot_name=getattr(execution_context, "bot_name", None),
                    primary_provider=primary_provider,
                    primary_model=primary_model,
                    fallback_provider=fb_provider,
                    fallback_model=fb_model,
                    primary_error=last_exception,
                    incident_id=rec_v_incident.id if rec_v_incident else None,
                    credential_scope=prim_cred_scope,
                    attempt_started_at=prim_started_at,
                    request_type="vision",
                    session_maker=async_session_maker,
                )
            except Exception as alert_err:
                log.error("[AI Incident Manager] Failed to send MAX vision fallback alert: %s", alert_err, exc_info=True)

        except Exception as fb_exc:
            dur_fb = int((time.monotonic() - t_fb) * 1000)
            fb_cls = _classify_vision_error(fb_exc)
            fb_exception = fb_exc
            if fb_cls == "output_budget_exhausted":
                output_budget_exhausted_occurred = True
            attach_error_metadata(fb_exc, classification=fb_cls, stage="provider_fallback")
            fb_meta = extract_error_metadata(fb_exc)
            _record_attempt_summary(
                fb_provider,
                fb_model,
                False,
                error=str(fb_exc),
                classification=fb_cls,
                stage="provider_fallback",
                fallback_kind="provider",
                exc=fb_exc,
            )
            for k in ("usage", "finish_reason", "provider_code"):
                if k in fb_capture:
                    fb_diag[k] = fb_capture[k]
                elif k in fb_meta:
                    fb_diag[k] = fb_meta[k]
            await _record_attempt_log(
                fb_provider,
                fb_model,
                False,
                str(fb_exc),
                fb_cls,
                dur_fb,
                fb_meta.get("http_status") or fb_capture.get("http_status"),
                fb_capture,
                None,
                fb_diag,
                finish_reason=fb_meta.get("finish_reason") or fb_capture.get("finish_reason"),
                provider_response_payload=fb_meta.get("provider_response_payload") or fb_capture.get("provider_response_payload"),
            )
            try:
                from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
                fb_k = getattr(config, f"{fb_provider.lower()}_api_key", None)
                if fb_provider.lower() in ("claude", "anthropic"):
                    fb_k = getattr(config, "claude_api_key", None)
                fb_b_url = _get_kie_base_url(config) if fb_provider == "KIE" else None
                fb_cred_scope = get_provider_account_fingerprint(fb_k, fb_b_url)
                inc_prim = await record_ai_provider_failure(
                    None,
                    primary_provider,
                    last_exception,
                    "vision",
                    model=primary_model,
                    fallback_provider=fb_provider,
                    fallback_model=fb_model,
                    fallback_succeeded=False,
                    credential_scope=prim_cred_scope,
                    enqueue_notification=False,
                    attempt_started_at=prim_started_at,
                )
                inc_fb = await record_ai_provider_failure(
                    None,
                    fb_provider,
                    fb_exc,
                    "vision",
                    model=fb_model,
                    fallback_succeeded=False,
                    credential_scope=fb_cred_scope,
                    enqueue_notification=False,
                    attempt_started_at=fb_started_at,
                )
            except Exception as rec_err:
                log.warning("Failed to record MAX vision fallback failure: %s", rec_err)
            last_exception = fb_exc

    # --- OUTCOME HANDLING ---
    if raw_result is None:
        last_cls = _classify_vision_error(last_exception) if last_exception else "unknown"
        if execution_context is not None and last_exception is not None:
            try:
                if last_cls == "output_budget_exhausted" and not fallback_attempted:
                    await send_output_budget_exhausted_alert(
                        bot=execution_context.bot,
                        user=execution_context,
                        dialogue_id=execution_context.dialogue_id,
                        topic_id=execution_context.topic_id,
                        topic_name=execution_context.topic_name,
                        provider=primary_provider,
                        model=primary_model,
                        details=str(last_exception),
                        exception=last_exception,
                        request_type="vision",
                        finish_reason=getattr(last_exception, "finish_reason", None) or "length",
                        max_tokens=get_provider_vision_max_tokens(primary_provider, primary_model),
                        attempts=attempts,
                        platform=execution_context.platform,
                        incident_id=getattr(inc_fb or inc_prim, "id", None),
                        credential_scope=prim_cred_scope,
                        attempt_started_at=prim_started_at,
                        session_maker=async_session_maker,
                    )
                else:
                    vis_cred_scope = fb_cred_scope if inc_fb else prim_cred_scope
                    vis_attempt_started = fb_started_at if inc_fb else prim_started_at
                    await send_terminal_ai_failure_alert(
                        bot=execution_context.bot,
                        user=execution_context,
                        dialogue_id=execution_context.dialogue_id,
                        topic_id=execution_context.topic_id,
                        topic_name=execution_context.topic_name,
                        primary_provider=primary_provider,
                        primary_model=primary_model,
                        fallback_provider=fb_provider if fallback_attempted else None,
                        fallback_model=fb_model if fallback_attempted else None,
                        stage="vision_orchestrator",
                        classification=last_cls,
                        details=str(last_exception),
                        exception=last_exception,
                        primary_error=primary_exception,
                        fallback_error=fb_exception if fallback_attempted else None,
                        request_type="vision",
                        attempts=attempts,
                        platform=execution_context.platform,
                        incident_id=getattr(inc_fb or inc_prim, "id", None),
                        credential_scope=vis_cred_scope,
                        attempt_started_at=vis_attempt_started,
                        session_maker=async_session_maker,
                    )
                last_exception.admin_alert_handled = True
            except Exception as alert_err:
                log.warning("Failed to send terminal vision alert: %s", alert_err)

        if isinstance(last_exception, AIServiceError):
            final_exc = last_exception
        elif last_exception is not None:
            final_exc = AIServiceError(f"Анализ изображения не удался: {last_exception}")
            final_exc.__cause__ = last_exception
        else:
            final_exc = AIServiceError("Анализ изображения не удался")

        attach_error_metadata(final_exc, classification=last_cls, stage="vision_orchestrator")
        final_exc.ai_incident_recorded = True
        if execution_context is not None:
            final_exc.admin_alert_handled = True
        raise final_exc

    extraction = extract_service_data_details(raw_result)
    visible_text = extraction.visible_text
    service_blocks = extraction.blocks
    invalid_data_blocks = extraction.invalid_count
    if invalid_data_blocks:
        log.warning("Vision AI returned %s invalid DATA block(s) for user %s", invalid_data_blocks, user_id)
    has_media_template = bool(re.search(r'\bRENDER_IMG_MEDIA\b', visible_text, re.I))
    if has_media_template and response_capture is not None:
        response_capture["deferred_service_blocks"] = service_blocks
    if service_blocks and (not has_media_template or response_capture is None):
        try:
            await persist_service_data_blocks(
                async_session_maker,
                user_id=user_id,
                dialogue_id=active_dialogue_id,
                topic_id=active_topic_id,
                blocks=service_blocks,
            )
        except Exception as exc:
            log.exception("Could not save vision service data for user %s: %s", user_id, exc)
            raise AIServiceError(f"Ошибка сохранения метаданных анализа изображения: {exc}") from exc
    return visible_text


# ---------------------------------------------------------------------------
# Image Generation
# ---------------------------------------------------------------------------

async def _generate_gemini(api_key: str, model: str, prompt: str) -> bytes:
    target_model = (model or "").strip()
    ensure_model_available(PROVIDER_GEMINI, target_model, channel="image_gen")
    try:
        return await gemini_image.generate_image(api_key, target_model, prompt)
    except gemini_image.GeminiImageError as exc:
        raise _normalize_provider_exception(
            exc,
            provider=PROVIDER_GEMINI,
            operation="image_generation",
            prefix="Ошибка генерации изображения (Gemini)",
        ) from exc


async def _generate_openai(api_key: str, prompt: str) -> bytes:
    import httpx

    model = get_default_model(PROVIDER_OPENAI, channel="image_gen")
    ensure_model_available(PROVIDER_OPENAI, model, channel="image_gen")
    client = AsyncOpenAI(api_key=api_key, base_url=os.getenv("BASE_URL_OPENAI", "https://api.openai.com/v1"), max_retries=0)
    response = await client.images.generate(model=model, prompt=prompt, n=1, size="1024x1024")
    if not response.data:
        raise AIServiceError("OpenAI image generation returned no data")
    img_data = response.data[0]
    if img_data.b64_json:
        return base64.b64decode(img_data.b64_json)
    if img_data.url:
        async with httpx.AsyncClient(timeout=60.0) as http:
            resp = await http.get(img_data.url)
            resp.raise_for_status()
            return resp.content
    raise AIServiceError("OpenAI image generation returned no image data")


async def generate_image(prompt: str) -> bytes:
    """Generate image from text prompt using configured provider."""
    async with async_session_maker() as session:
        config = await session.get(AIConfig, 1)
    if not config:
        raise AIServiceError("AIConfig не найден")

    provider = getattr(config, "image_generation_provider", None) or config.vision_provider or "OpenAI"
    provider_key = provider.strip().lower()

    res = None
    gen_provider = provider
    gen_model = getattr(config, "image_generation_model", None)
    gen_api_key = None
    gen_base_url = None
    gen_started_at = datetime.utcnow()
    try:
        if provider_key == "gemini":
            api_key = config.gemini_api_key
            if not api_key:
                raise AIServiceError("API ключ Gemini для генерации не задан")
            model = getattr(config, "image_generation_model", None) or get_default_model(PROVIDER_GEMINI, channel="image_gen")
            gen_api_key = api_key
            gen_model = model
            res = await _generate_gemini(api_key, model, prompt)
        elif provider_key == "kie":
            api_key = getattr(config, "kie_api_key", None)
            if not api_key:
                raise AIServiceError("API ключ KIE для генерации не задан")
            model = getattr(config, "image_generation_model", None) or get_default_model(PROVIDER_KIE, channel="image_gen")
            ensure_model_available(PROVIDER_KIE, model, channel="image_gen")
            gen_api_key = api_key
            gen_model = model
            gen_base_url = _get_kie_base_url(config)
            res = await _generate_kie(api_key, gen_base_url, model, prompt)
        else:
            # Default: OpenAI
            api_key = config.openai_api_key
            if not api_key:
                raise AIServiceError("API ключ OpenAI для генерации не задан")
            gen_api_key = api_key
            res = await _generate_openai(api_key, prompt)
    except Exception as exc:
        try:
            from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
            await record_ai_provider_failure(
                None,
                provider,
                exc,
                "image_generation",
                model=gen_model,
                credential_scope=get_provider_account_fingerprint(gen_api_key, gen_base_url),
                attempt_started_at=gen_started_at,
            )
        except Exception as inc_exc:
            log.warning("Failed to record MAX image generation failure: %s", inc_exc)
        raise exc

    try:
        from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success
        await record_ai_operation_success(
            None,
            gen_provider,
            get_provider_account_fingerprint(gen_api_key, gen_base_url),
            "image_generation",
            gen_model,
            attempt_started_at=gen_started_at,
        )
    except Exception as obs_exc:
        log.warning("Failed to record MAX image generation success: %s", obs_exc)

    return res


# ---------------------------------------------------------------------------
# Image Editing
# ---------------------------------------------------------------------------

async def _edit_gemini(api_key: str, model: str, prompt: str, image_bytes: bytes) -> bytes:
    target_model = (model or "").strip()
    ensure_model_available(PROVIDER_GEMINI, target_model, channel="image_edit")
    try:
        return await gemini_image.edit_image(api_key, target_model, prompt, image_bytes)
    except gemini_image.GeminiImageError as exc:
        raise _normalize_provider_exception(
            exc,
            provider=PROVIDER_GEMINI,
            operation="image_edit",
            prefix="Ошибка редактирования изображения (Gemini)",
        ) from exc


async def edit_image(prompt: str, image_bytes: bytes) -> bytes:
    """Edit image using the configured provider."""
    async with async_session_maker() as session:
        config = await session.get(AIConfig, 1)
    if not config:
        raise AIServiceError("AIConfig не найден")

    provider = getattr(config, "image_edit_provider", None) or config.vision_provider or "KIE"
    provider_key = provider.strip().lower()

    res = None
    edit_provider = provider
    edit_model = getattr(config, "image_edit_model", None)
    edit_api_key = None
    edit_base_url = None
    edit_started_at = datetime.utcnow()
    try:
        if provider_key == "gemini":
            api_key = config.gemini_api_key
            if not api_key:
                raise AIServiceError("API ключ Gemini для редактирования не задан")
            model = getattr(config, "image_edit_model", None) or get_default_model(PROVIDER_GEMINI, channel="image_edit")
            edit_api_key = api_key
            edit_model = model
            res = await _edit_gemini(api_key, model, prompt, image_bytes)
        elif provider_key == "kie":
            api_key = getattr(config, "kie_api_key", None)
            if not api_key:
                raise AIServiceError("API ключ KIE для редактирования не задан")
            model = getattr(config, "image_edit_model", None) or get_default_model(PROVIDER_KIE, channel="image_edit")
            ensure_model_available(PROVIDER_KIE, model, channel="image_edit")
            edit_api_key = api_key
            edit_model = model
            edit_base_url = _get_kie_base_url(config)
            res = await _edit_kie(api_key, edit_base_url, _get_kie_upload_base_url(config), model, prompt, image_bytes)
        else:
            raise AIServiceError(f"Редактирование изображений не поддерживается для провайдера: {provider}")
    except Exception as exc:
        try:
            from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
            await record_ai_provider_failure(
                None,
                provider,
                exc,
                "image_edit",
                model=edit_model,
                credential_scope=get_provider_account_fingerprint(edit_api_key, edit_base_url),
                attempt_started_at=edit_started_at,
            )
        except Exception as inc_exc:
            log.warning("Failed to record MAX image edit failure: %s", inc_exc)
        raise exc

    try:
        from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success
        await record_ai_operation_success(
            None,
            edit_provider,
            get_provider_account_fingerprint(edit_api_key, edit_base_url),
            "image_edit",
            edit_model,
            attempt_started_at=edit_started_at,
        )
    except Exception as obs_exc:
        log.warning("Failed to record MAX image edit success: %s", obs_exc)

    return res
