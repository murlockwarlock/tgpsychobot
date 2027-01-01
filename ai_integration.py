import logging
import google.generativeai as genai
import anthropic
import os
import io
import mimetypes
import base64
import asyncio
import json
import uuid
import html
import httpx
import re
from typing import Any, Iterable
from types import SimpleNamespace
from sqlalchemy import select
from sqlalchemy.orm import selectinload
from openai import AsyncOpenAI, AuthenticationError, RateLimitError, BadRequestError
import gemini_image
import kie_image_inputs
from media_templates import format_template_sources

import time
from datetime import datetime

from database import (async_session_maker, AIConfig, Message as DBMessage, User, Topic,
                     UserSubscription, KnowledgeBase, SubscriptionConfig, AILog)
from ai_request_builder import (
    ActivityTracker,
    build_conversational_request_layout,
    build_isolated_request_layout,
    get_user_ai_activity_gaps,
)
from media_scope import load_available_media
from memory_mode import get_memory_mode, is_global_memory_mode
from prompt_blocks import (
    DEFAULT_SERVICE_PROMPT_TEMPLATE,
    DEFAULT_SHORT_RESPONSE_INSTRUCTION,
    TELEGRAM_CAPABILITIES,
    build_media_instruction_block,
    format_available_media_text,
    render_prompt_block,
)
from automation_engine import apply_service_data_blocks, build_runtime_automation_context, persist_service_data_blocks
from system_messages import addressing_style_instruction, resolve_addressing_style
from result_history import (
    TEST_RESULT_ROLE,
    ai_history_role_filter,
    select_ai_history_messages,
)
from error_reporting import (
    classify_external_error,
    exception_summary,
    extract_error_metadata,
    notify_admins_about_error,
    root_cause_exception,
    send_ai_fallback_used_alert,
    send_output_budget_exhausted_alert,
    send_terminal_ai_failure_alert,
)
from ai_log_context import (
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
from vector_store import search_relevant_chunks
from user_metadata import extract_service_data, extract_service_data_details, service_data_diagnostics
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
from vision_reliability import (
    VisionExecutionContext,
    VisionDeadlineTracker,
    run_coro_with_timeout,
    build_vision_httpx_timeout,
    attach_error_metadata,
    sanitize_vision_request_payload,
    sanitize_vision_text,
    should_retry_kie_vision_upload,
    should_retry_kie_vision_model,
    should_use_vision_provider_fallback,
    resolve_effective_vision_fallback,
    order_kie_vision_candidates,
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
from subscription_context import active_subscription_flag
from translation_service import resolve_user_effective_locale
from ai_request_context import (
    AIRequestLayout,
    AIRequestMessage,
    _capture_ai_request,
    build_anthropic_system,
    build_gemini_contents,
    build_gemini_system_parts,
    build_openai_chat_messages,
    extract_effective_provider_and_model,
    neutralize_stable_prompt,
    normalize_request_messages,
)
from ai_log_context import apply_ai_log_context

class InsufficientBalanceError(Exception):
    pass


class AIServiceError(Exception):
    """Transient AI provider error (network, 5xx, etc.) — show friendly message to user."""
    pass


class AIResponseError(AIServiceError):
    """Provider returned an invalid or empty payload."""
    pass


def _provider_http_failure(provider: str, operation: str, status: int, payload: Any, raw_text: str = "", headers: Any = None) -> AIServiceError:
    from provider_failures import attach_failure, parse_provider_failure, safe_message
    failure = parse_provider_failure(provider, operation, status, payload, headers or {})
    message = failure.provider_error_message if failure else safe_message(raw_text) or f"HTTP {status}"
    error = attach_failure(AIServiceError(f"{provider} API error: {message}"), failure) if failure else AIServiceError(f"{provider} API error: {message}")
    error.http_status = status
    if raw_text:
        error.provider_response_payload = safe_message(raw_text, 4000)
    return error


def _gemini_payload_failure(
    payload: Any,
    *,
    status: int,
    operation: str,
    request_capture: dict | None = None,
    headers: Any = None,
) -> Any:
    from provider_failures import parse_provider_failure, safe_message

    failure = parse_provider_failure("Gemini", operation, status, payload, headers or {})
    if failure is None:
        return None
    if request_capture is not None:
        request_capture.update(failure.diagnostics())
        try:
            request_capture["provider_response_payload"] = safe_message(
                json.dumps(redact_gemini_thought_parts(payload), ensure_ascii=False, default=str),
                4000,
            )
        except Exception:
            pass
    return failure


def _raise_gemini_payload_failure(
    payload: Any,
    *,
    status: int,
    operation: str,
    prefix: str,
    request_capture: dict | None = None,
    headers: Any = None,
) -> None:
    from provider_failures import attach_failure

    failure = _gemini_payload_failure(
        payload,
        status=status,
        operation=operation,
        request_capture=request_capture,
        headers=headers,
    )
    if failure is None:
        return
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
        from provider_failures import safe_message
        error.provider_response_payload = safe_message(
            json.dumps(redact_gemini_thought_parts(payload), ensure_ascii=False, default=str),
            4000,
        )
    except Exception:
        pass
    raise error


def _normalize_provider_exception(exception: Exception, *, provider: str, operation: str, prefix: str) -> Exception:
    from provider_failures import attach_failure, normalize_exception

    failure = normalize_exception(exception, provider, operation)
    message = failure.provider_error_message or exception_summary(exception)
    error_type = AIResponseError if failure.classification in {
        "empty_response", "invalid_response", "output_budget_exhausted",
    } else AIServiceError
    if failure.classification == "insufficient_balance_quota":
        error_type = InsufficientBalanceError
    error = error_type(f"{prefix}: {message}")
    attach_failure(error, failure)
    error.provider = provider
    error.operation = operation
    return error


def _wrap_provider_adapter_error(exc: ProviderAdapterError) -> AIServiceError:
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
        from provider_failures import attach_failure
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


def _validate_text_response(response_text: object, *, provider: str) -> str:
    if not isinstance(response_text, str) or not response_text.strip():
        err = AIResponseError(f"{provider} returned an empty or invalid text response")
        err.provider_response_payload = str(response_text) if response_text else None
        err.classification = "empty_response"
        raise err
    return response_text



_CURRENT_AI_CONTEXT = object()


_MISSING_CURRENT_CONTENT = object()


def _clean_request_history(history: Iterable[Any] | None) -> tuple[AIRequestMessage, ...]:
    """Normalize history while preserving the existing service-data cleanup."""
    cleaned: list[AIRequestMessage] = []
    for message in normalize_request_messages(history):
        content = message.content
        if message.role == "assistant" and isinstance(content, str) and content:
            content, _, _ = extract_service_data(content)
        if content not in (None, "", []):
            cleaned.append(AIRequestMessage(role=message.role, content=content))
    return tuple(cleaned)


def _legacy_request_layout(
    *,
    history: Iterable[Any] | None,
    system_prompt: str | None,
    context: str | None = "",
    runtime_context: str | None = "",
    current_user_content: Any = _MISSING_CURRENT_CONTENT,
) -> AIRequestLayout:
    """Adapt the pre-layout call signature without joining semantic blocks."""
    cleaned_history = _clean_request_history(history)
    current_content = current_user_content
    if current_content is _MISSING_CURRENT_CONTENT:
        if cleaned_history and cleaned_history[-1].role == "user":
            current_content = cleaned_history[-1].content
            cleaned_history = cleaned_history[:-1]
        else:
            current_content = None

    request_blocks = ()
    if context and context.strip():
        request_blocks = (f"РЕЛЕВАНТНЫЕ ДАННЫЕ ИЗ БАЗЫ ЗНАНИЙ:\n{context.strip()}",)
    return AIRequestLayout(
        stable_system_prompt=neutralize_stable_prompt(system_prompt),
        runtime_context=(runtime_context,) if runtime_context and runtime_context.strip() else (),
        request_context=request_blocks,
        history=cleaned_history,
        current_user_content=current_content,
    )


def _coerce_request_layout(
    request_layout: AIRequestLayout | None,
    *,
    history: Iterable[Any] | None,
    system_prompt: str | None,
    context: str | None = "",
    runtime_context: str | None = "",
    current_user_content: Any = _MISSING_CURRENT_CONTENT,
) -> AIRequestLayout:
    if request_layout is None:
        return _legacy_request_layout(
            history=history,
            system_prompt=system_prompt,
            context=context,
            runtime_context=runtime_context,
            current_user_content=current_user_content,
        )
    return AIRequestLayout(
        stable_system_prompt=request_layout.stable_system_prompt,
        shared_instructions=request_layout.shared_instructions,
        runtime_context=request_layout.runtime_context,
        scenario_context=request_layout.scenario_context,
        request_context=request_layout.request_context,
        history=_clean_request_history(request_layout.history),
        current_user_content=request_layout.current_user_content,
    )


def _extract_vision_user_prompt(
    user_prompt: str | None = None,
    request_layout: AIRequestLayout | None = None,
    prompt: str | None = None,
) -> str:
    if user_prompt and user_prompt.strip():
        return user_prompt.strip()
    if request_layout is not None and request_layout.current_user_content:
        content = request_layout.current_user_content
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, (list, tuple)):
            for item in content:
                if isinstance(item, dict):
                    text_val = item.get("text")
                    if text_val and str(text_val).strip():
                        return str(text_val).strip()
                elif isinstance(item, str) and item.strip():
                    return item.strip()
    if prompt and prompt.strip():
        if request_layout is None or prompt.strip() != (request_layout.stable_system_prompt or "").strip():
            return prompt.strip()
    return "Опиши это изображение подробно."


def _build_async_transport_from_env(env_var_name: str, use_proxy: bool = True):
    if not use_proxy:
        return None
    import httpx

    raw_proxy = os.getenv(env_var_name)
    if not raw_proxy:
        return None

    proxy = raw_proxy.strip().strip('"').strip("'")
    if not proxy:
        return None

    return httpx.AsyncHTTPTransport(proxy=proxy)


def _normalize_provider_name(provider: str | None) -> str:
    return provider.strip().lower() if provider else ""


def _normalize_config_value(value: str | None) -> str | None:
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def _resolve_temperature(config: Any, default: float = 0.7) -> float:
    if config is None:
        return default
    val = getattr(config, "temperature", None)
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


async def _notify_ai_fallback_used(
    bot,
    *,
    user: User | None,
    primary_provider: str,
    primary_model: str | None,
    fallback_provider: str,
    fallback_model: str | None,
    error: Exception,
) -> None:
    if bot is None:
        return

    try:
        classification, classified_error = classify_external_error(error, provider=primary_provider)
        await notify_admins_about_error(
            bot,
            title="Основной AI-провайдер не сработал — использован резервный",
            user_id=None,
            username=None,
            full_name=None,
            provider=primary_provider,
            model=primary_model,
            stage="ai_provider_fallback",
            details=classified_error,
            provider_attempts=(
                _build_ai_attempt(
                    primary_provider,
                    primary_model,
                    error,
                    classification=classification,
                ),
                {
                    "provider": fallback_provider,
                    "model": fallback_model,
                    "status": "SUCCESS",
                    "classification": None,
                    "result": "Ответ получен",
                },
            ),
            extra={
                "fallback_provider": fallback_provider,
                "fallback_model": fallback_model,
                "fallback_status": "SUCCESS",
            },
            exception=error,
            include_traceback=False,
            level=logging.WARNING,
        )
    except Exception as notify_error:
        logging.error("Failed to send AI fallback admin notification: %s", notify_error)


def _get_kie_base_url(ai_config: AIConfig) -> str:
    return (getattr(ai_config, "kie_base_url", None) or "https://api.kie.ai").rstrip("/")


def _get_kie_upload_base_url(ai_config: AIConfig) -> str:
    return (getattr(ai_config, "kie_upload_base_url", None) or "https://kieai.redpandaai.co").rstrip("/")


def _nonempty_provider_reason(value: object, fallback: str) -> str:
    reason = str(value).strip() if value is not None else ""
    return reason or fallback


def _build_ai_attempt(
    provider: str | None,
    model: str | None,
    error: Exception | None = None,
    *,
    status: str = "FAILED",
    classification: str | None = None,
    include_context: bool = True,
    attempt_role: str | None = None,
) -> dict[str, Any]:
    if error is None:
        item: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "status": status,
            "classification": classification,
            "error": "Ответ получен" if status == "SUCCESS" else "Неизвестная ошибка",
        }
        if attempt_role:
            item["attempt_role"] = attempt_role
        return item
    error_classification, _ = classify_external_error(
        error,
        provider=provider,
        include_context=include_context,
    )
    root = root_cause_exception(error, include_context=include_context) or error
    from provider_failures import normalize_exception
    failure = normalize_exception(error, provider or "")
    diag_dict = dict(failure.diagnostics())
    err_diag = getattr(error, "diagnostics", None)
    if err_diag is not None:
        for key in ("reasoning_content_present", "visible_content_length", "reasoning_content_length"):
            val = err_diag.get(key) if isinstance(err_diag, dict) else getattr(err_diag, key, None)
            if val is not None and key not in diag_dict:
                diag_dict[key] = val
    explicit_detail = getattr(error, "detail_code", None)
    if explicit_detail and isinstance(explicit_detail, str):
        diag_dict["detail_code"] = explicit_detail
    eff_classification = classification or (
        failure.classification if failure.classification != "unknown" else error_classification
    )
    eff_retryable = failure.retryable
    eff_network_attempted = failure.network_attempted
    if status in ("CONFIGURATION_ERROR", "NOT_CALLED", "SKIPPED") or eff_classification == "configuration":
        diag_dict["classification"] = "configuration"
        diag_dict["network_attempted"] = False
        diag_dict["retryable"] = False
        diag_dict["transient"] = False
        diag_dict["operator_action_required"] = True
        eff_retryable = False
        eff_network_attempted = False
    item = {
        "provider": provider,
        "model": model,
        "status": status,
        "classification": eff_classification,
        "retryable": eff_retryable,
        "network_attempted": eff_network_attempted,
        "diagnostics": diag_dict,
        "exception_class": type(root).__name__,
        "error": exception_summary(error, include_context=include_context),
    }
    if attempt_role:
        item["attempt_role"] = attempt_role
    return item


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

    unique_id = uuid.uuid4().hex[:12]
    return f"{fallback_stem}_{unique_id}.{ext}"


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
            text_parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and not item.get("thought"):
                    text_parts.append(item.get("text", ""))
            return "\n".join(part for part in text_parts if part).strip()
    return ""


def _extract_openai_chat_text(
    response,
    *,
    provider: str,
    finish_reason: str | None = None,
    usage: Any = None,
) -> str:
    if response is None:
        raise AIResponseError(f"{provider} вернул пустой ответ")

    choices = getattr(response, "choices", None)
    if not choices:
        raise AIResponseError(f"{provider} вернул ответ без choices")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        if is_truncated_finish_reason(finish_reason):
            err = AIResponseError(f"{provider} исчерпал лимит токенов вывода (finish_reason={finish_reason})")
            err.classification = "output_budget_exhausted"
            err.http_status = 200
            err.finish_reason = finish_reason
            if usage is not None:
                err.usage = usage
            raise err
        raise AIResponseError(f"{provider} вернул пустой content")

    return content


def _is_kie_transient_failure(error: Exception) -> bool:
    if not isinstance(error, Exception) or isinstance(error, InsufficientBalanceError):
        return False
    from ai_retry_policy import is_retryable_ai_error
    from provider_failures import normalize_exception

    if getattr(error, "failure", None) is not None or getattr(error, "classification", None):
        return is_retryable_ai_error(error, provider=PROVIDER_KIE)
    failure = normalize_exception(error, PROVIDER_KIE, "transcription")
    return bool(failure.network_attempted and failure.retryable)


async def _prepare_kie_transcription_audio(
    file_bytes: bytes,
    filename: str,
) -> tuple[bytes, str]:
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
            logging.warning(
                "Retrying KIE transcription step=%s attempt=%s/%s error=%s",
                step,
                attempt + 1,
                attempts,
                exc,
            )
            await asyncio.sleep(attempt)


def _validate_kie_json_response(status_code: int, payload: dict, *, context: str) -> dict:
    import json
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
    raw_text = getattr(response, "text", "") or ""
    return {"message": str(raw_text)[:4000]}


def _extract_text_from_openai_message(message) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))
        return "\n".join(part for part in text_parts if part).strip()
    return ""


def _find_first_string_value(data, candidate_keys: tuple[str, ...]) -> str | None:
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


def _load_configured_system_prompt(ai_config: AIConfig, topic_prompt_text: str | None) -> str:
    system_prompt_text = topic_prompt_text

    if not system_prompt_text:
        if ai_config.prompt_mode == 'file' and ai_config.prompt_filename:
            try:
                script_dir = os.path.dirname(os.path.abspath(__file__))
                file_path = os.path.join(script_dir, "system_prompts", ai_config.prompt_filename)
                with open(file_path, 'r', encoding='utf-8') as f:
                    system_prompt_text = f.read()
            except Exception:
                system_prompt_text = ai_config.system_prompt
        else:
            system_prompt_text = ai_config.system_prompt

    return system_prompt_text or ""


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

    return (
        "{user_name}" in normalized_head
        and ("роль" in normalized_head or "ты ведёшь диалог как" in normalized_head)
    )


async def _build_request_context_blocks(
    session,
    *,
    user: User,
    dialogue_id: int,
    topic_id: int | None,
    subscription_config: SubscriptionConfig | None = None,
    load_subscription_config: bool = True,
    include_subscription_status: bool = True,
    test_context: str = "",
    short_response_instruction: str = "",
    knowledge_context: str = "",
    global_memory_context: str = "",
    scenario_context: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Build the dynamic, scenario, and request-specific semantic blocks."""
    user_name = user.name or user.first_name or "Не указано"
    user_gender = user.gender or "Не указан"
    client_lines = ["ДАННЫЕ КЛИЕНТА:", f"ИМЯ: {user_name}", f"ПОЛ: {user_gender}"]
    if user.age:
        client_lines.append(f"ВОЗРАСТ: {user.age}")
    if subscription_config is None and load_subscription_config:
        subscription_config = await session.get(SubscriptionConfig, 1)
    if include_subscription_status:
        subscription_flag = active_subscription_flag(subscription_config, user.subscription)
        if subscription_flag:
            client_lines.append(subscription_flag)

    if scenario_context is None:
        scenario_context = await build_runtime_automation_context(
            session,
            user_id=user.id,
            dialogue_id=dialogue_id,
            topic_id=topic_id,
        )

    runtime_parts = ["\n".join(client_lines)]
    if short_response_instruction and short_response_instruction.strip():
        runtime_parts.append(short_response_instruction.strip())

    request_parts = [
        addressing_style_instruction(
            await resolve_addressing_style(session, "telegram"),
        )
    ]
    if test_context and test_context.strip():
        request_parts.append(test_context.strip())
    if knowledge_context and knowledge_context.strip():
        request_parts.append("РЕЛЕВАНТНЫЕ ДАННЫЕ ИЗ БАЗЫ ЗНАНИЙ:\n" + knowledge_context.strip())
    if global_memory_context and global_memory_context.strip():
        request_parts.append(global_memory_context.strip())

    scenario_parts = ()
    if scenario_context and scenario_context.strip():
        scenario_parts = (scenario_context.strip(),)
    return tuple(runtime_parts), scenario_parts, tuple(request_parts)


async def build_ai_request_layout(
    session,
    *,
    user: User,
    dialogue_id: int,
    topic_id: int | None,
    stable_system_prompt: str,
    shared_instructions: Iterable[str] = (),
    history: Iterable[Any] | None = None,
    current_user_content: Any = None,
    subscription_config: SubscriptionConfig | None = None,
    load_subscription_config: bool = True,
    include_subscription_status: bool = True,
    test_context: str = "",
    short_response_instruction: str = "",
    knowledge_context: str = "",
    global_memory_context: str = "",
    scenario_context: str | None = None,
) -> AIRequestLayout:
    """Build the canonical request layout for a conversational request."""
    runtime_parts, scenario_parts, request_parts = await _build_request_context_blocks(
        session,
        user=user,
        dialogue_id=dialogue_id,
        topic_id=topic_id,
        subscription_config=subscription_config,
        load_subscription_config=load_subscription_config,
        include_subscription_status=include_subscription_status,
        test_context=test_context,
        short_response_instruction=short_response_instruction,
        knowledge_context=knowledge_context,
        global_memory_context=global_memory_context,
        scenario_context=scenario_context,
    )
    return AIRequestLayout(
        stable_system_prompt=neutralize_stable_prompt(stable_system_prompt),
        shared_instructions=tuple(shared_instructions),
        runtime_context=runtime_parts,
        scenario_context=scenario_parts,
        request_context=request_parts,
        history=_clean_request_history(history),
        current_user_content=current_user_content,
    )


async def build_runtime_context(
    session,
    *,
    user: User,
    dialogue_id: int,
    topic_id: int | None,
    subscription_config: SubscriptionConfig | None = None,
    test_context: str = "",
    available_media_text: str = "",
    short_response_instruction: str = "",
    knowledge_context: str = "",
    global_memory_context: str = "",
) -> str:
    """Backward-compatible text view of the dynamic request blocks.

    New provider calls use :func:`build_ai_request_layout`; this helper stays
    for existing callers that need a display/log string.
    """
    runtime_parts, scenario_parts, request_parts = await _build_request_context_blocks(
        session,
        user=user,
        dialogue_id=dialogue_id,
        topic_id=topic_id,
        subscription_config=subscription_config,
        test_context=test_context,
        short_response_instruction=short_response_instruction,
        knowledge_context=knowledge_context,
        global_memory_context=global_memory_context,
    )
    return "\n\n".join((*runtime_parts, *scenario_parts, *request_parts))


async def generate_response(
    user_id: int,
    user_prompt: str,
    bot=None,
    *,
    response_capture: dict | None = None,
    topic_id_override: int | None | object = _CURRENT_AI_CONTEXT,
    dialogue_id_override: int | None = None,
    exclude_message_id: int | None = None,
    track_user_activity: bool = True,
    activity_tracker: ActivityTracker | None = None,
    minutes_since_last_visit: int | None = None,
    minutes_since_last_message: int | None = None,
    preferred_response_locale: str | None = None,
    defer_side_effects: bool = False,
) -> str:
    async with async_session_maker() as session:
        user = await session.get(User, user_id)
        if not user:
            return "Ошибка: Пользователь не найден."

        user_name = user.name if user.name else "Незнакомец"
        user_gender = user.gender if user.gender else "unknown"

    return await get_ai_response(
        user_id,
        user_prompt,
        user_name,
        user_gender,
        bot=bot,
        response_capture=response_capture,
        topic_id_override=topic_id_override,
        dialogue_id_override=dialogue_id_override,
        exclude_message_id=exclude_message_id,
        track_user_activity=track_user_activity,
        activity_tracker=activity_tracker,
        minutes_since_last_visit=minutes_since_last_visit,
        minutes_since_last_message=minutes_since_last_message,
        preferred_response_locale=preferred_response_locale,
        defer_side_effects=defer_side_effects,
    )


async def _call_gemini_api(
    api_key: str,
    model: str,
    history: list,
    context: str,
    system_prompt: str,
    temperature: float | None = None,
    timeout: float = 60.0,
    request_capture: dict | None = None,
    runtime_context: str = "",
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
) -> str:
    import httpx
    try:
        if not api_key:
            raise AIServiceError("API key for Gemini is not configured.")
        target_model = model if model else "gemini-3.7-flash"
        ensure_model_available(PROVIDER_GEMINI, target_model)

        transport = _build_async_transport_from_env("GEMINI_PROXY")
        layout = _coerce_request_layout(
            request_layout,
            history=history,
            system_prompt=system_prompt,
            context=context,
            runtime_context=runtime_context,
        )
        contents = build_gemini_contents(layout)
        if not contents or contents[-1]['role'] != 'user':
            raise AIResponseError("Gemini request history must end with a user message")

        generation_config: dict[str, Any] = {}
        if max_output_tokens is not None:
            generation_config["maxOutputTokens"] = max_output_tokens
        if temperature is not None and not (target_model.startswith("gemini-3.7") or target_model.startswith("gemini-3.6")):
            generation_config["temperature"] = temperature

        payload = {
            "contents": contents,
            "systemInstruction": {
                "parts": build_gemini_system_parts(layout) or [{"text": ""}],
            },
            "generationConfig": generation_config,
        }
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
        url = f"{endpoint}?key={api_key}"
        _capture_ai_request(request_capture, provider="Gemini", endpoint=endpoint, payload=payload)
        if activity_tracker is not None:
            try:
                await activity_tracker.mark_outbound_attempt_once()
            except Exception as act_err:
                logging.warning("Failed to mark activity before outbound call: %s", act_err)
        async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=timeout) as client:
            response = await client.post(url, json=payload, headers={'Content-Type': 'application/json'})
            response_status = getattr(response, "status_code", 200)
            if not isinstance(response_status, int):
                try:
                    response_status = int(response_status)
                except (TypeError, ValueError):
                    response_status = 200
            if response_status != 200:
                try:
                    error_data = response.json()
                except (TypeError, ValueError):
                    error_data = {}
                capture_provider_response_metadata(
                    request_capture,
                    error_data if isinstance(error_data, dict) else None,
                    http_status=response_status,
                )
                error_payload = error_data.get('error', {}) if isinstance(error_data, dict) else {}
                error_msg = _nonempty_provider_reason(
                    error_payload.get('message') if isinstance(error_payload, dict) else None,
                    _nonempty_provider_reason(
                        getattr(response, 'text', None),
                        f"HTTP {response_status} без описания",
                    ),
                )
                raise _provider_http_failure("Gemini", "chat", response_status, error_data, error_msg, getattr(response, "headers", None))
            data = response.json()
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
            candidates = data.get('candidates', [])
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
            return _validate_text_response(text, provider="Gemini")
    except (AIServiceError, InsufficientBalanceError):
        raise
    except Exception as e:
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_GEMINI,
            operation="chat",
            prefix="Ошибка при обращении к Gemini",
        ) from e


async def _call_kie_chat(
    api_key: str,
    base_url: str,
    model: str,
    history: list,
    context: str,
    system_prompt: str,
    temperature: float | None = None,
    request_capture: dict | None = None,
    runtime_context: str = "",
    *,
    timeout: float = 120.0,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
) -> str:
    target_model = (model or "").strip()
    ensure_model_available(PROVIDER_KIE, target_model, channel="chat")
    if not api_key:
        raise AIServiceError("API key for KIE is not configured.")
    try:
        layout = _coerce_request_layout(
            request_layout,
            history=history,
            system_prompt=system_prompt,
            context=context,
            runtime_context=runtime_context,
        )

        request = build_kie_chat_request(
            api_key,
            base_url,
            target_model,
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
        if activity_tracker is not None:
            try:
                await activity_tracker.mark_outbound_attempt_once()
            except Exception as act_err:
                logging.warning("Failed to mark activity before outbound call: %s", act_err)
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.post(
                request.endpoint,
                headers=request.headers,
                json=request.payload,
            )
        if response.status_code != 200:
            try:
                error_payload = response.json()
            except (TypeError, ValueError):
                error_payload = {"message": getattr(response, "text", "")}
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
            except (TypeError, ValueError):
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
            err = AIResponseError("KIE chat returned empty content")
            kie_finish = captured_kie_meta.get("finish_reason")
            if is_truncated_finish_reason(kie_finish):
                err = AIResponseError(f"KIE исчерпал лимит токенов вывода (finish_reason={kie_finish})")
                err.classification = "output_budget_exhausted"
                err.http_status = response.status_code
                err.finish_reason = kie_finish
                if captured_kie_meta.get("usage") is not None:
                    err.usage = captured_kie_meta["usage"]
            raise err
        return _validate_text_response(text, provider="KIE")
    except (InsufficientBalanceError, AIServiceError) as exc:
        exc.provider = "KIE"
        exc.model = target_model
        raise
    except Exception as e:
        logging.warning("KIE chat error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка при обращении к KIE Chat API: {exception_summary(e)}") from e


async def _upload_file_to_kie(
    api_key: str,
    upload_base_url: str,
    file_bytes: bytes,
    filename: str,
    upload_path: str,
    *,
    timeout: float | httpx.Timeout = 120.0,
    activity_tracker: ActivityTracker | None = None,
) -> str:
    url = f"{upload_base_url}/api/file-stream-upload"
    files = {"file": (filename, file_bytes, mimetypes.guess_type(filename)[0] or "application/octet-stream")}
    data = {"uploadPath": upload_path, "fileName": filename}
    headers = {"Authorization": f"Bearer {api_key}"}

    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            logging.warning("Failed to mark activity before outbound KIE upload: %s", act_err)

    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.post(url, headers=headers, data=data, files=files)
        payload = _kie_payload_from_response(response)
        if response.status_code >= 400:
            _validate_kie_json_response(
                response.status_code,
                payload,
                context="Ошибка загрузки файла в KIE",
            )

        data_payload = _validate_kie_json_response(
            response.status_code,
            payload,
            context="KIE upload failed",
        )
        file_url = data_payload.get("downloadUrl") or data_payload.get("fileUrl")
        if not file_url:
            raise AIResponseError(f"KIE upload returned no file URL: {payload}")
        return file_url
    except (AIServiceError, AIResponseError, InsufficientBalanceError):
        raise
    except Exception as e:
        logging.warning("KIE upload error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка загрузки файла в KIE: {exception_summary(e)}") from e



async def _call_kie_multimodal(
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str,
    user_content: list,
    temperature: float = 0.7,
    history: list | None = None,
    request_capture: dict | None = None,
    channel: str = "chat",
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
) -> str:
    target_model = (model or "").strip()
    ensure_model_available(PROVIDER_KIE, target_model, channel=channel)
    try:
        layout = _coerce_request_layout(
            request_layout,
            history=history,
            system_prompt=system_prompt,
            current_user_content=user_content,
        ).with_current_user_content(user_content)
        payload: dict[str, Any] = {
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
                logging.warning("Failed to mark activity before outbound KIE multimodal call: %s", act_err)
        async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
            response = await client.post(
                endpoint,
                headers=headers,
                json=payload,
            )
        raw_payload = _kie_payload_from_response(response)
        captured_meta: dict[str, Any] = {}
        if isinstance(raw_payload, dict):
            raw_meta = extract_kie_chat_response_metadata(response, "openai_chat", stream=False, payload=raw_payload)
            captured_meta = capture_provider_response_metadata(request_capture, http_status=response.status_code, **raw_meta)
        response_payload = _validate_kie_json_response(
            response.status_code,
            raw_payload,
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
        logging.warning("KIE multimodal error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка обращения к KIE multimodal API: {exception_summary(e)}") from e


async def _create_kie_task(api_key: str, base_url: str, model: str, input_payload: dict) -> str:
    url = f"{base_url}/api/v1/jobs/createTask"
    payload = {"model": model, "input": input_payload}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
            response = await client.post(url, headers=headers, json=payload)
        data = _kie_payload_from_response(response)
        data_payload = _validate_kie_json_response(
            response.status_code,
            data,
            context="KIE task creation failed",
        )
        task_id = data_payload.get("taskId")
        if not task_id:
            raise AIResponseError(f"KIE task creation returned no taskId: {data}")
        return task_id
    except (InsufficientBalanceError, AIServiceError, AIResponseError):
        raise
    except Exception as e:
        logging.warning("KIE create task error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка создания задачи KIE: {exception_summary(e)}") from e


def _extract_kie_task_result(task_payload: dict) -> dict:
    response_payload = task_payload.get("response")
    if isinstance(response_payload, dict) and response_payload:
        return response_payload
    result_json = task_payload.get("resultJson")
    if isinstance(result_json, str) and result_json:
        try:
            return json.loads(result_json)
        except json.JSONDecodeError as exc:
            raise AIResponseError(f"Cannot decode KIE resultJson: {exception_summary(exc)}") from exc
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
                logging.warning("Transient KIE poll error task_id=%s: %s", task_id, exception_summary(exc))
                await asyncio.sleep(min(delay, max(0.0, deadline - now)))
                delay = min(delay * 1.5, 8.0)
                continue
            payload = _validate_kie_json_response(
                response.status_code,
                _kie_payload_from_response(response),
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


async def _download_binary_file(url: str) -> bytes:
    import httpx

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


async def _get_kie_download_url(api_key: str, base_url: str, url: str) -> str:
    import httpx

    endpoint = f"{base_url}/api/v1/common/download-url"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"url": url}

    try:
        async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
            response = await client.post(endpoint, headers=headers, json=payload)
        if response.status_code != 200:
            return url
        data = response.json()
        return data.get("data") or url
    except Exception:
        return url


async def get_kie_remaining_credits(api_key: str, base_url: str) -> float:
    endpoint = f"{base_url}/api/v1/chat/credit"
    headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        for attempt in range(1, 4):
            try:
                response = await client.get(endpoint, headers=headers)
                if response.status_code != 200:
                    _validate_kie_json_response(
                        response.status_code,
                        _kie_payload_from_response(response),
                        context="KIE credits check failed",
                    )

                payload = _kie_payload_from_response(response)
                data = payload.get("data")
                if isinstance(data, (int, float, str)):
                    return float(data)
                if data is None:
                    raise AIResponseError(f"KIE credits response has no data field: {payload}")
                for key in ("remainingCredits", "remaining_credits", "credits", "balance", "creditBalance"):
                    value = data.get(key)
                    if value is not None:
                        return float(value)
                raise AIResponseError(f"KIE credits response has no remaining credits field: {payload}")
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt >= 3:
                    logging.warning("KIE credits check transport error: %s", exception_summary(exc))
                    raise AIServiceError(
                        f"Ошибка проверки остатка кредитов KIE: {exception_summary(exc)} после 3 попыток"
                    ) from exc
                logging.warning(
                    "Retrying KIE credits check attempt=%s/3 error=%s",
                    attempt + 1,
                    exception_summary(exc),
                )
                await asyncio.sleep(attempt)
            except (AIServiceError, AIResponseError):
                raise
            except Exception as exc:
                logging.warning("KIE credits check error: %s", exception_summary(exc))
                raise AIServiceError(
                    f"Ошибка проверки остатка кредитов KIE: {exception_summary(exc)}"
                ) from exc


async def _call_claude_api(
    api_key: str,
    model: str,
    history: list,
    context: str,
    system_prompt: str,
    temperature: float | None = None,
    timeout: float = 60.0,
    request_capture: dict | None = None,
    runtime_context: str = "",
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
):
    client = None
    try:
        if not api_key:
            raise AIServiceError("API key for Claude is not configured.")
        target_model = model if model else "claude-sonnet-5"
        ensure_model_available(PROVIDER_CLAUDE, target_model)
        client = anthropic.AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=0)

        layout = _coerce_request_layout(
            request_layout,
            history=history,
            system_prompt=system_prompt,
            context=context,
            runtime_context=runtime_context,
        )
        claude_history = [
            {"role": message.role, "content": message.content}
            for message in layout.history
        ]
        if layout.current_user_content is not None:
            claude_history.append({"role": "user", "content": layout.current_user_content})

        payload: dict[str, Any] = {
            "model": target_model,
            "max_tokens": max_output_tokens or get_chat_output_token_limit(PROVIDER_CLAUDE, target_model),
            "system": build_anthropic_system(layout),
            "messages": claude_history,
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
                logging.warning("Failed to mark activity before outbound call: %s", act_err)
        message = await send_anthropic_message(client, payload)
        meta = capture_provider_response_metadata(request_capture, message, http_status=200)
        text = extract_anthropic_message_text(message)
        if not text.strip() and is_truncated_finish_reason(meta["finish_reason"]):
            err = AIResponseError(f"Claude исчерпал лимит токенов вывода (finish_reason={meta['finish_reason']})")
            err.classification = "output_budget_exhausted"
            err.http_status = 200
            err.finish_reason = meta["finish_reason"]
            if meta["usage"] is not None:
                err.usage = meta["usage"]
            raise err
        return text
    except (AIServiceError, InsufficientBalanceError):
        raise
    except ProviderAdapterError as e:
        raise _wrap_provider_adapter_error(e) from None
    except Exception as e:
        logging.error(f"Claude API error: {e}")
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_CLAUDE,
            operation="chat",
            prefix="Ошибка при обращении к Claude API",
        ) from e
    finally:
        await close_async_client(client)


async def _call_claude_vision(
    api_key: str,
    model: str,
    image_bytes: bytes,
    prompt: str,
    history: list = None,
    temperature: float = 0.7,
    request_context: str = "",
    request_capture: dict | None = None,
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    effective_user_prompt: str | None = None,
    stage_budget: float = 25.0,
) -> str:
    client = None
    try:
        target_model = model if model else "claude-sonnet-5"
        ensure_model_available(PROVIDER_CLAUDE, target_model, channel="vision")
        max_tokens = get_provider_vision_max_tokens(PROVIDER_CLAUDE, target_model)
        client = anthropic.AsyncAnthropic(api_key=api_key, timeout=stage_budget, max_retries=0)
        user_instruction = effective_user_prompt or _extract_vision_user_prompt(
            request_layout=request_layout,
            prompt=prompt,
        )
        layout = _coerce_request_layout(
            request_layout,
            history=history,
            system_prompt=prompt,
            runtime_context=request_context,
            current_user_content=None,
        )
        vision_content = [
            {"type": "text", "text": user_instruction},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": _guess_image_media_type(image_bytes),
                    "data": base64.b64encode(image_bytes).decode("utf-8"),
                },
            },
        ]
        layout = layout.with_current_user_content(vision_content)
        claude_history = [
            {"role": message.role, "content": message.content}
            for message in layout.history
        ]
        claude_history.append({"role": "user", "content": vision_content})
        payload: dict[str, Any] = {
            "model": target_model,
            "max_tokens": max_tokens,
            "system": build_anthropic_system(layout),
            "messages": claude_history,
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
                logging.warning("Failed to mark activity before outbound Claude vision call: %s", act_err)
        message = await send_anthropic_message(client, payload)

        stop_reason = extract_provider_finish_reason(message)
        usage_dict = extract_provider_usage(message)

        result = extract_anthropic_message_text(message).strip()

        safe_resp_payload = None
        try:
            import json
            safe_resp = {
                "id": getattr(message, "id", None),
                "model": getattr(message, "model", None),
                "stop_reason": stop_reason,
                "usage": usage_dict,
                "content": [{"type": "text", "text": result}] if result else [],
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

        if stop_reason in {"refusal", "safety"}:
            raise attach_error_metadata(
                AIServiceError(f"Claude Vision rejection: {stop_reason}"),
                classification="provider_rejection",
                finish_reason=stop_reason,
                http_status=200,
                diagnostics={"usage": usage_dict} if usage_dict else None,
                provider_response_payload=safe_resp_payload,
            )

        if stop_reason == "max_tokens":
            raise attach_error_metadata(
                AIResponseError("Claude Vision output budget exhausted"),
                classification="output_budget_exhausted",
                finish_reason="max_tokens",
                http_status=200,
                diagnostics={"usage": usage_dict} if usage_dict else None,
                provider_response_payload=safe_resp_payload,
            )

        if not result:
            raise attach_error_metadata(
                AIResponseError("Claude vision returned empty content"),
                classification="empty_response",
                finish_reason=stop_reason,
                http_status=200,
                diagnostics={"usage": usage_dict} if usage_dict else None,
                provider_response_payload=safe_resp_payload,
            )

        return result
    except (AIServiceError, AIResponseError):
        raise
    except ProviderAdapterError as e:
        raise _wrap_provider_adapter_error(e) from None
    except Exception as e:
        logging.error("Claude vision error", exc_info=e)
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_CLAUDE,
            operation="vision",
            prefix="Ошибка анализа изображения (Claude)",
        ) from e
    finally:
        await close_async_client(client)



async def _call_deepseek_api(
    api_key: str,
    model: str,
    history: list,
    context: str,
    system_prompt: str,
    temperature: float | None = None,
    use_proxy: bool = True,
    timeout: float = 60.0,
    request_capture: dict | None = None,
    runtime_context: str = "",
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_output_tokens: int | None = None,
    thinking_enabled: bool | None = None,
    reasoning_effort: str | None = None,
):
    client = None
    try:
        if not api_key:
            raise AIServiceError("API key for DeepSeek is not configured.")
        normalized_model = normalize_deepseek_model(model)
        ensure_model_available(PROVIDER_DEEPSEEK, normalized_model)

        if use_proxy:
            base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
            transport = _build_async_transport_from_env("DEEPSEEK_PROXY", use_proxy=True)
        else:
            base_url = "https://api.deepseek.com"
            transport = None
        import httpx
        timeout_sec = timeout
        http_client = httpx.AsyncClient(transport=transport, trust_env=False, timeout=timeout_sec)

        client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=http_client, max_retries=0)

        layout = _coerce_request_layout(
            request_layout,
            history=history,
            system_prompt=system_prompt,
            context=context,
            runtime_context=runtime_context,
        )

        payload = {
            "model": normalized_model,
            "messages": build_openai_chat_messages(layout),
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
                logging.warning("Failed to mark activity before outbound call: %s", act_err)
        chat_completion = await client.chat.completions.create(
            **payload,
        )
        visible_content, diagnostics = inspect_deepseek_response(
            chat_completion,
            model=normalized_model,
            platform="telegram",
        )
        usage = extract_provider_usage(chat_completion)
        if request_capture is not None:
            request_capture["http_status"] = 200
            request_capture["finish_reason"] = diagnostics.finish_reason
            if usage is not None:
                request_capture["usage"] = usage
        if diagnostics.output_budget_exhausted:
            logging.warning(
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
            chat_completion,
            finish_reason=diagnostics.finish_reason,
            usage=usage,
        )
        if diagnostics.output_budget_exhausted:
            err = AIResponseError(
                f"Deepseek вернул пустой content (output budget exhausted: finish_reason={diagnostics.finish_reason}, reasoning_len={diagnostics.reasoning_content_length})"
            )
            err.http_status = 200
            err.finish_reason = diagnostics.finish_reason
            err.diagnostics = diagnostics
            err.provider_response_payload = safe_payload_str
            err.classification = "output_budget_exhausted"
            if usage is not None:
                err.usage = usage
            raise err

        err = AIResponseError("Deepseek вернул пустой content")
        err.http_status = 200
        err.finish_reason = diagnostics.finish_reason
        err.diagnostics = diagnostics
        err.provider_response_payload = safe_payload_str
        err.classification = "empty_response"
        if usage is not None:
            err.usage = usage
        raise err
    except (AIServiceError, InsufficientBalanceError):
        raise
    except Exception as e:
        logging.error(f"Deepseek API error: {e}")
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_DEEPSEEK,
            operation="chat",
            prefix="Ошибка при обращении к Deepseek API",
        ) from e
    finally:
        if client is not None:
            await client.close()




async def _call_openai_transcribe(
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
    except Exception as e:
        logging.error(f"OpenAI API transcription error: {exception_summary(e)}")
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_OPENAI,
            operation="transcription",
            prefix="Ошибка при транскрибации (OpenAI API)",
        ) from e
    finally:
        if client is not None:
            await close_async_client(client)


async def transcribe_voice_message(
    file_bytes: bytes,
    filename: str,
    *,
    user_id: int | None = None,
    duration_sec: float | None = None,
) -> str:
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
        ai_config = await session.get(AIConfig, 1)
    if not ai_config:
        raise AIServiceError("Конфигурация ИИ не найдена.")

    provider = normalize_transcription_provider(getattr(ai_config, "transcription_provider", None))
    if provider is None:
        raise TranscriptionUserError(
            "disabled",
            "Извините, но распознавание голосовых сообщений в данный момент отключено администратором.",
        )
    if provider not in ALL_TRANSCRIPTION_PROVIDERS:
        raise AIServiceError(f"Неизвестный провайдер транскрибации: {provider}")

    model = resolve_configured_transcription_model(ai_config, provider) or ""
    validate_audio_limits(
        provider=provider,
        file_size_bytes=len(file_bytes),
        duration_sec=duration_sec,
    )
    if provider == PROVIDER_OPENAI:
        resolve_openai_upload_filename(filename)
    elif provider in {PROVIDER_GEMINI, PROVIDER_DEEPGRAM}:
        resolve_audio_mime_type(provider, filename)

    api_key = get_transcription_api_key(ai_config, provider)
    if not api_key:
        raise AIServiceError(f"API ключ для {provider} (для транскрибации) не установлен администратором.")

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
            platform="telegram",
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

    kie_base_url = _get_kie_base_url(ai_config)
    kie_upload_base_url = _get_kie_upload_base_url(ai_config)

    def _scope_for(target_provider: str, target_key: str) -> str:
        if target_provider == PROVIDER_KIE:
            return get_provider_account_fingerprint(target_key, kie_base_url)
        return get_provider_account_fingerprint(target_key)

    async def _invoke_provider(target_provider: str, target_model: str, target_key: str, capture: dict[str, Any]) -> str:
        if target_provider == PROVIDER_OPENAI:
            raw_text = await _call_openai_transcribe(
                target_key,
                file_bytes,
                filename,
                model=target_model,
                timeout=OPENAI_TRANSCRIPTION_TIMEOUT_SEC,
            )
        elif target_provider == PROVIDER_GEMINI:
            raw_text = await _call_gemini_transcribe(
                target_key,
                target_model,
                file_bytes,
                filename,
                request_capture=capture,
            )
        elif target_provider == PROVIDER_KIE:
            raw_text = await _call_kie_transcribe(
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
            ai_config,
            primary_provider=provider,
            file_size_bytes=len(file_bytes),
            duration_sec=duration_sec,
            filename=filename,
        )
        if fb_target is None:
            if fb_skip_reason:
                logging.info(
                    "Skipping transcription fallback | primary=%s | reason=%s",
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
                logging.warning("Failed to record %s transcription failure: %s", provider, inc_exc)
            await record_transcription_ai_log(
                async_session_maker,
                platform="telegram",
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

        logging.info(
            "Transcription primary failed; invoking explicit fallback | primary=%s/%s | fallback=%s/%s",
            provider,
            model,
            fb_target.provider,
            fb_target.model,
        )
        await record_transcription_ai_log(
            async_session_maker,
            platform="telegram",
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
                logging.warning("Failed to record transcription fallback failures: %s", inc_exc)
            await record_transcription_ai_log(
                async_session_maker,
                platform="telegram",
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
            logging.warning("Failed to record transcription fallback success: %s", inc_exc)
        await record_transcription_ai_log(
            async_session_maker,
            platform="telegram",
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
        logging.warning("Failed to record %s transcription success: %s", provider, inc_exc)
    await record_transcription_ai_log(
        async_session_maker,
        platform="telegram",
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


async def _call_openai_api(
    api_key: str,
    model: str,
    history: list,
    context: str,
    system_prompt: str,
    temperature: float | None = None,
    timeout: float = 60.0,
    request_capture: dict | None = None,
    runtime_context: str = "",
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    max_completion_tokens: int | None = None,
):
    client = None
    try:
        if not api_key:
            raise AIServiceError("API key for OpenAI is not configured.")
        target_model = model if model else "gpt-5.6-terra"
        ensure_model_available(PROVIDER_OPENAI, target_model)
        client = AsyncOpenAI(api_key=api_key, timeout=timeout, max_retries=0)

        layout = _coerce_request_layout(
            request_layout,
            history=history,
            system_prompt=system_prompt,
            context=context,
            runtime_context=runtime_context,
        )

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": build_openai_chat_messages(layout),
        }
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens
        if temperature is not None and not target_model.startswith("gpt-5.6"):
            payload["temperature"] = temperature

        _capture_ai_request(
            request_capture,
            provider="OpenAI",
            endpoint="https://api.openai.com/v1/chat/completions",
            payload=payload,
        )
        if activity_tracker is not None:
            try:
                await activity_tracker.mark_outbound_attempt_once()
            except Exception as act_err:
                logging.warning("Failed to mark activity before outbound call: %s", act_err)
        chat_completion = await client.chat.completions.create(
            **payload,
        )
        meta = capture_provider_response_metadata(request_capture, chat_completion, http_status=200)
        return _extract_openai_chat_text(
            chat_completion,
            provider="OpenAI",
            finish_reason=meta["finish_reason"],
            usage=meta["usage"],
        )
    except (AIServiceError, InsufficientBalanceError):
        raise
    except Exception as e:
        logging.error(f"OpenAI API error: {e}")
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_OPENAI,
            operation="chat",
            prefix="Ошибка при обращении к OpenAI API",
        ) from e
    finally:
        await close_async_client(client)


async def get_ai_response(
    user_id: int,
    user_prompt: str,
    user_name: str,
    user_gender: str,
    bot=None,
    *,
    topic_id_override: int | None | object = _CURRENT_AI_CONTEXT,
    dialogue_id_override: int | None = None,
    include_test_context: bool = True,
    persist_service_data: bool = True,
    request_type: str = "chat",
    response_capture: dict | None = None,
    exclude_message_id: int | None = None,
    track_user_activity: bool = True,
    activity_tracker: ActivityTracker | None = None,
    minutes_since_last_visit: int | None = None,
    minutes_since_last_message: int | None = None,
    preferred_response_locale: str | None = None,
    defer_side_effects: bool = False,
) -> str:
    async with async_session_maker() as session:
        user_result = await session.execute(
            select(User).options(
                selectinload(User.current_topic).selectinload(Topic.knowledge_base_files),
                selectinload(User.subscription),
            ).where(
                User.id == user_id)
        )
        user = user_result.scalar_one_or_none()

        if not user:
            return "❌ Ошибка: Пользователь не найден."

        active_topic_id = (
            user.current_topic_id
            if topic_id_override is _CURRENT_AI_CONTEXT
            else topic_id_override
        )
        if active_topic_id == 0:
            active_topic_id = None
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
            return "❌ Ошибка: Конфигурация ИИ не найдена."

        _, media_files = await load_available_media(session, active_topic_id)
        available_media_text, media_instruction_block = format_available_media_text(media_files, active_topic_id, allow_image_edit=bool(getattr(ai_config, 'allow_image_edit', False)))

        provider = ai_config.provider
        provider_key = provider.strip().lower() if provider else ""

        api_key = _normalize_config_value(getattr(ai_config, f"{provider_key}_api_key", None))
        if provider_key in ['anthropic', 'claude'] and not api_key:
            api_key = _normalize_config_value(ai_config.claude_api_key)

        primary_config_error = None
        if not api_key:
            primary_config_error = AIServiceError(
                f"API key for primary AI provider '{provider}' is not configured"
            )

        model = _normalize_config_value(getattr(ai_config, f"{provider_key}_model", None))
        if provider_key in ['anthropic', 'claude'] and not model:
            model = _normalize_config_value(ai_config.claude_model)
        if not model and provider_key in {PROVIDER_OPENROUTER.lower(), PROVIDER_PERPLEXITY.lower()}:
            try:
                model = get_default_model(provider_key, channel="chat")
            except ModelUnavailableError:
                model = None

        system_prompt_text = _load_configured_system_prompt(
            ai_config,
            active_topic.system_prompt if active_topic else None
        )

        subscription_config = await session.get(SubscriptionConfig, 1)

        # Only configured/topic prompt text belongs in the stable cache prefix.
        formatted_body = neutralize_stable_prompt(system_prompt_text)

        shared_prompt_block = (getattr(ai_config, 'shared_prompt_block', "") or "").strip()
        short_response_instruction = ""
        if getattr(user, 'response_length', 'normal') == 'short':
            short_response_instruction = DEFAULT_SHORT_RESPONSE_INSTRUCTION

        relevant_chunks = []
        if active_topic:
            doc_ids = [f.id for f in active_topic.knowledge_base_files]
            if doc_ids:
                relevant_chunks = await search_relevant_chunks(user_prompt, n_results=3, document_ids=doc_ids)
        else:
            # Exclude prompt templates from general KB so they do not override the active system prompt.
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

        request_time = (
            activity_tracker.request_time
            if activity_tracker is not None
            else datetime.utcnow()
        )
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
            stable_system_prompt=formatted_body,
            minutes_since_last_visit=minutes_since_last_visit,
            minutes_since_last_message=minutes_since_last_message,
            test_context="",
            short_response_instruction=short_response_instruction,
            knowledge_context=context,
            available_media_text=available_media_text,
            media_instruction_block=media_instruction_block,
            media_edit_sources=format_template_sources(media_files),
            subscription_config=subscription_config,
            memory_mode=get_memory_mode(ai_config),
            service_capabilities=TELEGRAM_CAPABILITIES,
            preferred_response_locale=(
                preferred_response_locale
                if preferred_response_locale is not None
                else await resolve_user_effective_locale(
                    session,
                    user,
                    platform="max" if user.id >= 100_000_000_000 else "telegram",
                )
            ),
        )

        request_group_id = uuid.uuid4().hex[:12]
        primary_capture: dict = {}

        async def _dispatch_call(
            p_key,
            p_api_key,
            p_model,
            capture_dict: dict,
            *,
            settings_channel: str = "chat",
            timeout_override: float | None = None,
            max_transport_attempts: int | None = None,
        ):
            use_proxy = getattr(ai_config, 'use_proxy', True)
            timeout = float(timeout_override) if timeout_override is not None else resolve_primary_timeout(ai_config)
            normalized_provider = {
                "openai": PROVIDER_OPENAI,
                "anthropic": PROVIDER_CLAUDE,
                "claude": PROVIDER_CLAUDE,
                "gemini": PROVIDER_GEMINI,
                "kie": PROVIDER_KIE,
                "deepseek": PROVIDER_DEEPSEEK,
                "openrouter": PROVIDER_OPENROUTER,
                "perplexity": PROVIDER_PERPLEXITY,
                "xai": "xAI",
            }.get(str(p_key).lower(), p_key)
            settings_provider = PROVIDER_OPENAI if str(p_key).lower() == "xai" else normalized_provider
            model_settings = await resolve_model_settings(
                session,
                settings_provider,
                p_model,
                settings_channel,
                config=ai_config,
            )
            output_tokens = wire_max_output_tokens(model_settings)
            request_temperature = wire_temperature(model_settings)
            reasoning_effort = wire_reasoning_effort(model_settings)

            if not str(p_model).startswith(("primary-", "fallback-", "mock-", "test-", "dummy-", "gpt-5.6-turbo")) and not str(p_model).endswith(("-telegram", "-max")):
                try:
                    if p_key == 'openai':
                        ensure_model_available(PROVIDER_OPENAI, p_model)
                    elif p_key in ['anthropic', 'claude']:
                        ensure_model_available(PROVIDER_CLAUDE, p_model)
                    elif p_key == 'gemini':
                        ensure_model_available(PROVIDER_GEMINI, p_model)
                    elif p_key == 'kie':
                        ensure_model_available(PROVIDER_KIE, p_model, channel="chat")
                    elif p_key == 'deepseek':
                        ensure_model_available(PROVIDER_DEEPSEEK, p_model)
                    elif p_key == 'openrouter':
                        ensure_model_available(PROVIDER_OPENROUTER, p_model)
                    elif p_key == 'perplexity':
                        ensure_model_available(PROVIDER_PERPLEXITY, p_model)
                    elif p_key == 'xai':
                        ensure_model_available(PROVIDER_OPENAI, p_model)
                    else:
                        raise AIServiceError(f"Неизвестный провайдер ИИ: '{p_key}'")
                except (AIServiceError, Exception) as e:
                    raise AIServiceError(f"Ошибка проверки модели ИИ: {e}") from e
            elif p_key not in {'openai', 'anthropic', 'claude', 'gemini', 'kie', 'deepseek', 'openrouter', 'perplexity', 'xai'}:
                raise AIServiceError(f"Неизвестный провайдер ИИ: '{p_key}'")


            async def _invoke():
                if p_key == 'openai':
                    return await _call_openai_api(
                        p_api_key,
                        p_model,
                        list(request_layout.history),
                        "",
                        formatted_body,
                        request_temperature,
                        timeout=timeout,
                        request_capture=capture_dict,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        max_completion_tokens=output_tokens,
                    )
                elif p_key in ['anthropic', 'claude']:
                    return await _call_claude_api(p_api_key, p_model, list(request_layout.history), "", formatted_body, request_temperature, timeout=timeout, request_capture=capture_dict, request_layout=request_layout, activity_tracker=activity_tracker, max_output_tokens=output_tokens)
                elif p_key == 'gemini':
                    return await _call_gemini_api(p_api_key, p_model, list(request_layout.history), "", formatted_body, request_temperature, timeout=timeout, request_capture=capture_dict, request_layout=request_layout, activity_tracker=activity_tracker, max_output_tokens=output_tokens)
                elif p_key == 'kie':
                    return await _call_kie_chat(p_api_key, _get_kie_base_url(ai_config), p_model, list(request_layout.history), "", formatted_body, request_temperature, timeout=timeout, request_capture=capture_dict, request_layout=request_layout, activity_tracker=activity_tracker, max_output_tokens=output_tokens)
                elif p_key == 'deepseek':
                    return await _call_deepseek_api(p_api_key, p_model, list(request_layout.history), "", formatted_body, request_temperature, use_proxy=use_proxy, timeout=timeout, request_capture=capture_dict, request_layout=request_layout, activity_tracker=activity_tracker, max_output_tokens=output_tokens, reasoning_effort=reasoning_effort)
                elif p_key == 'openrouter':
                    try:
                        or_kwargs: dict[str, Any] = {
                            "temperature": request_temperature,
                            "max_output_tokens": output_tokens,
                            "reasoning_effort": reasoning_effort,
                            "timeout": timeout,
                            "request_capture": capture_dict,
                            "activity_tracker": activity_tracker,
                        }
                        if max_transport_attempts is not None and max_transport_attempts != 2:
                            or_kwargs["retries"] = max(0, max_transport_attempts - 1)
                        return await call_openrouter(
                            p_api_key,
                            request_layout,
                            p_model,
                            **or_kwargs,
                        )
                    except ProviderAdapterError as exc:
                        raise _wrap_provider_adapter_error(exc) from exc
                elif p_key == 'perplexity':
                    try:
                        ppx_kwargs: dict[str, Any] = {
                            "temperature": request_temperature,
                            "max_output_tokens": output_tokens,
                            "timeout": timeout,
                            "request_capture": capture_dict,
                            "activity_tracker": activity_tracker,
                        }
                        if max_transport_attempts is not None and max_transport_attempts != 2:
                            ppx_kwargs["max_attempts"] = max(1, max_transport_attempts)
                        return await call_perplexity(
                            p_api_key,
                            request_layout,
                            p_model,
                            **ppx_kwargs,
                        )
                    except ProviderAdapterError as exc:
                        raise _wrap_provider_adapter_error(exc) from exc
                elif p_key == 'xai':
                    return await _call_openai_api(
                        p_api_key,
                        p_model,
                        list(request_layout.history),
                        "",
                        formatted_body,
                        request_temperature,
                        timeout=timeout,
                        request_capture=capture_dict,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        max_completion_tokens=output_tokens,
                    )
                else:
                    raise AIServiceError(f"Неизвестный провайдер ИИ: '{p_key}'")

            try:
                response_text = await asyncio.wait_for(_invoke(), timeout=timeout)
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, TimeoutError) as timeout_exc:
                err = AIServiceError(f"AI provider {p_key} timed out after {timeout}s")
                err.classification = "timeout"
                raise err from timeout_exc
            finally:
                if isinstance(capture_dict, dict):
                    capture_dict["_resolved_max_output_tokens"] = output_tokens
                    capture_dict["_resolved_reasoning_effort"] = model_settings.reasoning_effort

            return _validate_text_response(response_text, provider=p_key)

        successful_log_id: int | None = None
        actual_provider = provider
        actual_model = model
        latency_ms = 0
        next_attempt_no = 1

        primary_start = time.monotonic()
        primary_started_at = datetime.utcnow()
        primary_succeeded = False
        try:
            if primary_config_error is not None:
                raise primary_config_error
            response_text = await _dispatch_call(
                provider_key,
                api_key,
                model,
                primary_capture,
                settings_channel="chat",
                timeout_override=resolve_primary_timeout(ai_config),
            )
            primary_end = time.monotonic()
            primary_latency = int((primary_end - primary_start) * 1000)
            primary_prov, primary_mod = extract_effective_provider_and_model(
                primary_capture,
                default_provider=provider,
                default_model=model,
            )
            extraction = extract_service_data_details(response_text)
            visible_text = extraction.visible_text
            service_blocks = extraction.blocks
            invalid_data_blocks = extraction.invalid_count
            if response_capture is not None:
                response_capture.clear()
                response_capture.update({
                    "raw_response": response_text,
                    "visible_text": visible_text,
                })
            if invalid_data_blocks:
                logging.warning("AI returned %s invalid DATA block(s) for user %s", invalid_data_blocks, user_id)

            _, next_attempt_no = await record_retry_attempt_logs(
                session,
                request_capture=primary_capture,
                attempt_no_start=next_attempt_no,
                attempt_role="primary",
                user_id=user_id,
                platform="telegram",
                dialogue_id=active_dialogue_id,
                topic_id=active_topic_id,
                topic_name=active_topic.name if active_topic else None,
                request_type=request_type or "chat",
                provider=primary_prov,
                model=primary_mod,
                prompt_summary=user_prompt if user_prompt else None,
                request_group_id=request_group_id,
            )
            primary_retry_count = len(primary_capture.get("_retry_attempts") or ())
            primary_latency = resolve_final_attempt_latency_ms(
                primary_capture,
                primary_latency,
                finished_at_monotonic=primary_end,
            )
            primary_meta = extract_attempt_response_metadata(primary_capture)
            primary_diag = merge_http_attempt_diagnostics(
                service_data_diagnostics(extraction),
                http_attempt=(primary_retry_count + 1) if primary_retry_count else None,
            )
            primary_log_id = await record_ai_attempt_log(
                session,
                user_id=user_id,
                platform="telegram",
                dialogue_id=active_dialogue_id,
                topic_id=active_topic_id,
                topic_name=active_topic.name if active_topic else None,
                request_type=request_type or "chat",
                provider=primary_prov,
                model=primary_mod,
                prompt_summary=user_prompt if user_prompt else None,
                request_capture=primary_capture,
                raw_response=response_text,
                clean_text=visible_text,
                latency_ms=primary_latency,
                status="success",
                request_group_id=request_group_id,
                attempt_no=next_attempt_no,
                attempt_role="primary",
                http_status=primary_meta["http_status"],
                finish_reason=primary_meta["finish_reason"],
                usage=primary_meta["usage"],
                diagnostics=primary_diag,
            )
            next_attempt_no += 1
            primary_succeeded = True
            successful_log_id = primary_log_id
            actual_provider = primary_prov
            actual_model = primary_mod
            latency_ms = primary_latency
            try:
                from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success
                b_url = _get_kie_base_url(ai_config) if primary_prov == "KIE" else None
                await record_ai_operation_success(
                    None,
                    primary_prov,
                    get_provider_account_fingerprint(api_key, b_url),
                    "chat",
                    primary_mod,
                    attempt_started_at=primary_started_at,
                )
            except Exception as rec_err:
                logging.warning("Failed to record AI operation success: %s", rec_err)
        except (AIServiceError, Exception) as primary_err:
            primary_end = time.monotonic()
            primary_latency = int((primary_end - primary_start) * 1000)
            primary_prov, primary_mod = extract_effective_provider_and_model(
                primary_capture,
                default_provider=provider,
                default_model=model,
            )
            err_meta = extract_error_metadata(primary_err, provider=primary_prov)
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
                platform="telegram",
                dialogue_id=active_dialogue_id,
                topic_id=active_topic_id,
                topic_name=active_topic.name if active_topic else None,
                request_type=request_type or "chat",
                provider=primary_prov,
                model=primary_mod,
                prompt_summary=user_prompt if user_prompt else None,
                request_group_id=request_group_id,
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
                primary_diag = merge_http_attempt_diagnostics(
                    err_meta["diagnostics"],
                    http_attempt=(primary_retry_count + 1) if primary_retry_count else None,
                )
                primary_log_id = await record_ai_attempt_log(
                    session,
                    user_id=user_id,
                    platform="telegram",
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
                    diagnostics=primary_diag,
                    provider_response_payload=err_meta["provider_response_payload"],
                )
                next_attempt_no += 1
                primary_log_ids = [i for i in (*prior_primary_ids, primary_log_id) if i is not None]

            from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
            prim_b_url = _get_kie_base_url(ai_config) if primary_prov == "KIE" else None
            prim_cred_scope = get_provider_account_fingerprint(api_key, prim_b_url)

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
                    bot=bot,
                    platform="telegram",
                    user_id=user_id,
                    user=user,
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

            allow_fallback = getattr(ai_config, 'allow_fallback', False)
            fb_provider = getattr(ai_config, 'fallback_provider', None)
            fb_model = getattr(ai_config, 'fallback_model', None)
            if not allow_fallback or not fb_provider or not fb_model:
                inc_primary = None
                try:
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
                        session_maker=async_session_maker,
                    )
                except Exception as rec_err:
                    logging.warning("Failed to record AI provider failure: %s", rec_err)
                if allow_fallback:
                    fallback_config_error = AIServiceError(
                        "Fallback AI provider configuration is incomplete: provider and model are required"
                    )
                    fallback_config_error.classification = "configuration"
                    fallback_config_error.detail_code = "fallback_configuration_incomplete"
                    fb_meta = extract_error_metadata(fallback_config_error, provider=fb_provider or "")
                    fb_log_id = await record_ai_attempt_log(
                        session,
                        user_id=user_id,
                        platform="telegram",
                        dialogue_id=active_dialogue_id,
                        topic_id=active_topic_id,
                        topic_name=active_topic.name if active_topic else None,
                        request_type=request_type or "chat",
                        provider=fb_provider or "unconfigured",
                        model=fb_model or "unconfigured",
                        prompt_summary=user_prompt if user_prompt else None,
                        request_capture=None,
                        raw_response="",
                        latency_ms=0,
                        status="error",
                        request_group_id=request_group_id,
                        attempt_no=next_attempt_no,
                        attempt_role="fallback",
                        error_type=fb_meta["error_type"],
                        error_message=fb_meta["error_message"],
                        error_classification=fb_meta["error_classification"],
                        http_status=fb_meta["http_status"],
                        diagnostics=fb_meta["diagnostics"],
                        provider_response_payload=fb_meta["provider_response_payload"],
                    )
                    next_attempt_no += 1
                    all_log_ids = [i for i in (*primary_log_ids, fb_log_id) if i is not None] or None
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
                    await send_terminal_ai_failure_alert(
                        bot=bot,
                        platform="telegram",
                        user_id=user_id,
                        primary_provider=primary_prov,
                        primary_model=primary_mod,
                        fallback_provider=fb_provider,
                        fallback_model=fb_model,
                        exception=primary_err,
                        primary_error=primary_err,
                        fallback_error=fallback_config_error,
                        provider_attempts=terminal_attempts,
                        classification=err_meta["error_classification"],
                        ai_log_ids=all_log_ids,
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
                    service_err.ai_log_ids = all_log_ids
                    service_err.ai_log_id = fb_log_id or primary_log_id
                    service_err.request_group_id = request_group_id
                    service_err.ai_incident_recorded = True
                    raise service_err from primary_err
                await send_terminal_ai_failure_alert(
                    bot=bot,
                    platform="telegram",
                    user_id=user_id,
                    primary_provider=primary_prov,
                    primary_model=primary_mod,
                    exception=primary_err,
                    primary_error=primary_err,
                    provider_attempts=(_build_ai_attempt(primary_prov, primary_mod, primary_err, attempt_role="primary"),),
                    classification=err_meta["error_classification"],
                    ai_log_ids=primary_log_ids or None,
                    incident_id=getattr(inc_primary, "id", None),
                    credential_scope=prim_cred_scope,
                    attempt_started_at=primary_started_at,
                    session_maker=async_session_maker,
                )
                if isinstance(primary_err, AIServiceError):
                    primary_err.ai_log_ids = primary_log_ids or None
                    primary_err.ai_log_id = primary_log_id
                    primary_err.request_group_id = request_group_id
                    primary_err.ai_incident_recorded = True
                    raise
                err = AIServiceError(f"Ошибка при обращении к AI-провайдеру: {primary_err}")
                err.ai_log_ids = primary_log_ids or None
                err.ai_log_id = primary_log_id
                err.request_group_id = request_group_id
                err.ai_incident_recorded = True
                raise err from primary_err

            fb_key = fb_provider.strip().lower()
            fb_api_key = _normalize_config_value(getattr(ai_config, f"{fb_key}_api_key", None))
            if fb_key in ['anthropic', 'claude'] and not fb_api_key:
                fb_api_key = _normalize_config_value(ai_config.claude_api_key)
            if not fb_api_key:
                inc_primary = None
                prim_cred_scope = None
                try:
                    from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
                    prim_cred_scope = get_provider_account_fingerprint(api_key, _get_kie_base_url(ai_config) if primary_prov == "KIE" else None)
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
                        session_maker=async_session_maker,
                    )
                except Exception as rec_err:
                    logging.warning("Failed to record AI provider failure: %s", rec_err)

                fallback_config_error = AIServiceError(
                    f"API key for fallback AI provider '{fb_provider}' is not configured"
                )
                fallback_config_error.classification = "configuration"
                fallback_config_error.detail_code = "fallback_api_key_missing"
                fb_meta = extract_error_metadata(fallback_config_error, provider=fb_provider)
                fb_log_id = await record_ai_attempt_log(
                    session,
                    user_id=user_id,
                    platform="telegram",
                    dialogue_id=active_dialogue_id,
                    topic_id=active_topic_id,
                    topic_name=active_topic.name if active_topic else None,
                    request_type=request_type or "chat",
                    provider=fb_provider,
                    model=fb_model,
                    prompt_summary=user_prompt if user_prompt else None,
                    request_capture=None,
                    raw_response="",
                    latency_ms=0,
                    status="error",
                    request_group_id=request_group_id,
                    attempt_no=next_attempt_no,
                    attempt_role="fallback",
                    error_type=fb_meta["error_type"],
                    error_message=fb_meta["error_message"],
                    error_classification=fb_meta["error_classification"],
                    http_status=fb_meta["http_status"],
                    diagnostics=fb_meta["diagnostics"],
                    provider_response_payload=fb_meta["provider_response_payload"],
                )
                next_attempt_no += 1
                all_log_ids = [i for i in (*primary_log_ids, fb_log_id) if i is not None] or None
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
                await send_terminal_ai_failure_alert(
                    bot=bot,
                    platform="telegram",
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
                    ai_log_ids=all_log_ids,
                    incident_id=getattr(inc_primary, "id", None),
                    credential_scope=prim_cred_scope,
                    attempt_started_at=primary_started_at,
                    session_maker=async_session_maker,
                )
                logging.error(
                    "Fallback provider '%s' has no API key configured",
                    fb_provider,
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
                service_err.ai_log_ids = all_log_ids
                service_err.ai_log_id = fb_log_id or primary_log_id
                service_err.request_group_id = request_group_id
                service_err.ai_incident_recorded = True
                raise service_err from primary_err

            logging.warning(
                f"Primary provider '{primary_prov}' failed ({primary_err}), "
                f"falling back to '{fb_provider}' / '{fb_model}'"
            )
            fb_timeout = resolve_fallback_timeout(ai_config)
            all_fb_log_ids: list[int] = []
            fb_terminal_attempts: list[Any] = []
            fb_attempts_used = 0
            fb_outer_attempt = 0
            fallback_succeeded = False
            last_fb_err: Exception | None = None
            last_fb_err_meta: dict[str, Any] | None = None
            last_fb_log_id: int | None = None
            fb_prov = fb_provider
            fb_mod = fb_model
            fallback_started_at = datetime.utcnow()

            while fb_attempts_used < MAX_FALLBACK_AUTO_RETRY_ATTEMPTS:
                fb_outer_attempt += 1
                remaining_fb_attempts = MAX_FALLBACK_AUTO_RETRY_ATTEMPTS - fb_attempts_used
                fallback_capture: dict = {}
                fallback_start = time.monotonic()
                fallback_started_at = datetime.utcnow()
                try:
                    candidate_text = await _dispatch_call(
                        fb_key,
                        fb_api_key,
                        fb_model,
                        fallback_capture,
                        settings_channel="fallback",
                        timeout_override=fb_timeout,
                        max_transport_attempts=remaining_fb_attempts,
                    )
                    fallback_end = time.monotonic()
                    fallback_latency = int((fallback_end - fallback_start) * 1000)
                    fb_prov, fb_mod = extract_effective_provider_and_model(
                        fallback_capture,
                        default_provider=fb_provider,
                        default_model=fb_model,
                    )
                    prior_fb_ids, next_attempt_no = await record_retry_attempt_logs(
                        session,
                        request_capture=fallback_capture,
                        attempt_no_start=next_attempt_no,
                        attempt_role="fallback",
                        user_id=user_id,
                        platform="telegram",
                        dialogue_id=active_dialogue_id,
                        topic_id=active_topic_id,
                        topic_name=active_topic.name if active_topic else None,
                        request_type=request_type or "chat",
                        provider=fb_prov,
                        model=fb_mod,
                        prompt_summary=user_prompt if user_prompt else None,
                        request_group_id=request_group_id,
                    )
                    all_fb_log_ids.extend(i for i in prior_fb_ids if i is not None)
                    fb_retry_count = len(fallback_capture.get("_retry_attempts") or ())
                    fb_attempts_used += fb_retry_count + 1
                    fallback_latency = resolve_final_attempt_latency_ms(
                        fallback_capture,
                        fallback_latency,
                        finished_at_monotonic=fallback_end,
                    )
                    fb_meta = extract_attempt_response_metadata(fallback_capture)
                    if is_truncated_finish_reason(fb_meta["finish_reason"]):
                        will_retry_fb = fb_attempts_used < MAX_FALLBACK_AUTO_RETRY_ATTEMPTS
                        trunc_err = AIResponseError(
                            f"Fallback provider {fb_prov} returned truncated response "
                            f"(finish_reason={fb_meta['finish_reason']})"
                        )
                        trunc_err.classification = "output_budget_exhausted"
                        trunc_err.finish_reason = fb_meta["finish_reason"]
                        trunc_err.http_status = fb_meta["http_status"]
                        if fb_meta["usage"] is not None:
                            trunc_err.usage = fb_meta["usage"]
                        trunc_diag: dict[str, Any] = {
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
                        fb_log_id = await record_ai_attempt_log(
                            session,
                            user_id=user_id,
                            platform="telegram",
                            dialogue_id=active_dialogue_id,
                            topic_id=active_topic_id,
                            topic_name=active_topic.name if active_topic else None,
                            request_type=request_type or "chat",
                            provider=fb_prov,
                            model=fb_mod,
                            prompt_summary=user_prompt if user_prompt else None,
                            request_capture=fallback_capture,
                            raw_response=candidate_text,
                            latency_ms=fallback_latency,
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
                            logging.warning(
                                "Fallback provider '%s' truncated response (finish_reason=%s) on attempt %s; retrying once",
                                fb_prov,
                                fb_meta["finish_reason"],
                                fb_outer_attempt,
                            )
                            continue
                        break

                    response_text = candidate_text
                    extraction = extract_service_data_details(response_text)
                    visible_text = extraction.visible_text
                    service_blocks = extraction.blocks
                    invalid_data_blocks = extraction.invalid_count
                    if response_capture is not None:
                        response_capture.clear()
                        response_capture.update({
                            "raw_response": response_text,
                            "visible_text": visible_text,
                        })
                    if invalid_data_blocks:
                        logging.warning("AI returned %s invalid DATA block(s) for user %s", invalid_data_blocks, user_id)

                    fb_diag = merge_http_attempt_diagnostics(
                        service_data_diagnostics(extraction),
                        http_attempt=(fb_retry_count + 1) if fb_retry_count else None,
                    )
                    if fb_outer_attempt > 1:
                        if isinstance(fb_diag, dict):
                            fb_diag = dict(fb_diag)
                        elif fb_diag is None:
                            fb_diag = {}
                        else:
                            fb_diag = {"details": fb_diag}
                        fb_diag["fallback_attempt"] = fb_outer_attempt
                    fb_log_id = await record_ai_attempt_log(
                        session,
                        user_id=user_id,
                        platform="telegram",
                        dialogue_id=active_dialogue_id,
                        topic_id=active_topic_id,
                        topic_name=active_topic.name if active_topic else None,
                        request_type=request_type or "chat",
                        provider=fb_prov,
                        model=fb_mod,
                        prompt_summary=user_prompt if user_prompt else None,
                        request_capture=fallback_capture,
                        raw_response=response_text,
                        clean_text=visible_text,
                        latency_ms=fallback_latency,
                        status="success",
                        request_group_id=request_group_id,
                        attempt_no=next_attempt_no,
                        attempt_role="fallback",
                        http_status=fb_meta["http_status"],
                        finish_reason=fb_meta["finish_reason"],
                        usage=fb_meta["usage"],
                        diagnostics=fb_diag,
                    )
                    next_attempt_no += 1
                    if fb_log_id is not None:
                        all_fb_log_ids.append(fb_log_id)
                    successful_log_id = fb_log_id
                    actual_provider = fb_prov
                    actual_model = fb_mod
                    latency_ms = fallback_latency
                    fallback_succeeded = True
                    break
                except Exception as fb_err:
                    fallback_end = time.monotonic()
                    fallback_latency = int((fallback_end - fallback_start) * 1000)
                    fb_prov, fb_mod = extract_effective_provider_and_model(
                        fallback_capture,
                        default_provider=fb_provider,
                        default_model=fb_model,
                    )
                    fb_err_meta = extract_error_metadata(fb_err, provider=fb_prov)
                    fb_waiting_for_retry = is_waiting_for_retry_backoff(fallback_capture)
                    fb_abort_diag = (
                        build_retry_backoff_abort_diagnostics(
                            fallback_capture,
                            total_latency_ms=fallback_latency,
                            finished_at_monotonic=fallback_end,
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
                        platform="telegram",
                        dialogue_id=active_dialogue_id,
                        topic_id=active_topic_id,
                        topic_name=active_topic.name if active_topic else None,
                        request_type=request_type or "chat",
                        provider=fb_prov,
                        model=fb_mod,
                        prompt_summary=user_prompt if user_prompt else None,
                        request_group_id=request_group_id,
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
                        fallback_latency = resolve_final_attempt_latency_ms(
                            fallback_capture,
                            fallback_latency,
                            finished_at_monotonic=fallback_end,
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
                        fb_diag = merge_http_attempt_diagnostics(
                            fb_err_meta["diagnostics"],
                            http_attempt=(fb_retry_count + 1) if fb_retry_count else None,
                        )
                        if will_retry_fb or fb_outer_attempt > 1:
                            if isinstance(fb_diag, dict):
                                fb_diag = dict(fb_diag)
                            elif hasattr(fb_diag, "__dict__"):
                                fb_diag = {k: v for k, v in fb_diag.__dict__.items() if not k.startswith("_")}
                            elif fb_diag is None:
                                fb_diag = {}
                            else:
                                fb_diag = {"repr": str(fb_diag)}
                            fb_diag["fallback_attempt"] = fb_outer_attempt
                            if will_retry_fb:
                                fb_diag["will_retry"] = True
                                fb_diag["retry_reason"] = fb_err_meta["error_classification"]
                        fb_log_id = await record_ai_attempt_log(
                            session,
                            user_id=user_id,
                            platform="telegram",
                            dialogue_id=active_dialogue_id,
                            topic_id=active_topic_id,
                            topic_name=active_topic.name if active_topic else None,
                            request_type=request_type or "chat",
                            provider=fb_prov,
                            model=fb_mod,
                            prompt_summary=user_prompt if user_prompt else None,
                            request_capture=fallback_capture,
                            raw_response="",
                            latency_ms=fallback_latency,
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
                            diagnostics=fb_diag,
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
                        logging.warning(
                            "Fallback provider '%s' failed (%s) on attempt %s; retrying once",
                            fb_prov,
                            fb_err_meta["error_classification"],
                            fb_outer_attempt,
                        )
                        continue
                    break

            if fallback_succeeded:
                rec_incident = None
                try:
                    from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success, record_ai_provider_failure
                    prim_cred_scope = get_provider_account_fingerprint(api_key, _get_kie_base_url(ai_config) if primary_prov == "KIE" else None)
                    rec_incident = await record_ai_provider_failure(
                        None,
                        primary_prov,
                        primary_err,
                        "chat",
                        model=primary_mod,
                        fallback_provider=fb_prov,
                        fallback_model=fb_mod,
                        fallback_succeeded=True,
                        credential_scope=prim_cred_scope,
                        attempt_started_at=primary_started_at,
                        session_maker=async_session_maker,
                    )
                    fb_b_url = _get_kie_base_url(ai_config) if fb_prov == "KIE" else None
                    await record_ai_operation_success(
                        None,
                        fb_prov,
                        get_provider_account_fingerprint(fb_api_key, fb_b_url),
                        "chat",
                        fb_mod,
                        attempt_started_at=fallback_started_at,
                    )
                except Exception as rec_err:
                    logging.error("[AI Incident Manager] Failed to record AI fallback success/failure: %s", rec_err, exc_info=True)

                try:
                    await send_ai_fallback_used_alert(
                        bot=bot,
                        platform="telegram",
                        user=user,
                        user_id=user_id,
                        request_type="chat",
                        primary_provider=primary_prov,
                        primary_model=primary_mod,
                        fallback_provider=fb_prov,
                        fallback_model=fb_mod,
                        primary_error=primary_err,
                        incident_id=rec_incident.id if rec_incident else None,
                        credential_scope=prim_cred_scope,
                        attempt_started_at=primary_started_at,
                        ai_log_ids=[i for i in (*primary_log_ids, *all_fb_log_ids) if i is not None] or None,
                        session_maker=async_session_maker,
                    )
                except Exception as alert_err:
                    logging.error("[AI Incident Manager] Failed to send AI fallback alert: %s", alert_err, exc_info=True)
            else:
                fb_err = last_fb_err or AIServiceError(f"Fallback provider {fb_provider} failed")
                fb_err_meta = last_fb_err_meta or extract_error_metadata(fb_err, provider=fb_prov)
                fb_log_id = last_fb_log_id
                inc_primary = None
                inc_fb = None
                try:
                    from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
                    prim_cred_scope = get_provider_account_fingerprint(api_key, _get_kie_base_url(ai_config) if primary_prov == "KIE" else None)
                    fb_b_url = _get_kie_base_url(ai_config) if fb_prov == "KIE" else None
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
                        attempt_started_at=fallback_started_at,
                    )
                except Exception as rec_err:
                    logging.warning("Failed to record AI fallback failure: %s", rec_err)

                ai_log_ids = [i for i in (*primary_log_ids, *all_fb_log_ids) if i is not None]
                terminal_attempts = (
                    _build_ai_attempt(primary_prov, primary_mod, primary_err, attempt_role="primary"),
                    *fb_terminal_attempts,
                )
                await send_terminal_ai_failure_alert(
                    bot=bot,
                    platform="telegram",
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
                    attempt_started_at=fallback_started_at,
                    session_maker=async_session_maker,
                )

                logging.error(f"Fallback provider '{fb_prov}' also failed: {fb_err}")
                fallback_classification, _ = classify_external_error(
                    fb_err,
                    provider=fb_prov,
                    include_context=False,
                )
                service_err = AIServiceError(
                    f"Основной провайдер ({primary_prov}) и резервный ({fb_prov}) недоступны"
                )
                service_err.provider_attempts = terminal_attempts
                service_err.ai_outcome = (
                    "PRIMARY_FAILED + FALLBACK_CONFIGURATION_ERROR"
                    if fallback_classification == "configuration"
                    else "BOTH_FAILED"
                )
                service_err.classification = getattr(fb_err, "classification", fallback_classification)
                service_err.ai_log_ids = ai_log_ids
                service_err.ai_log_id = fb_log_id or primary_log_id
                service_err.request_group_id = request_group_id
                service_err.ai_incident_recorded = True
                raise service_err from fb_err

        automation_result = None
        has_media_template = bool(re.search(r'\bRENDER_IMG_MEDIA\b', visible_text, re.I))
        defer_all = bool(defer_side_effects and response_capture is not None)
        if (has_media_template or defer_all) and response_capture is not None:
            response_capture["deferred_service_blocks"] = service_blocks
            if defer_all:
                response_capture["deferred_service_scope"] = (active_dialogue_id, active_topic_id)

        # If response_capture is None, or there is no media template/deferral, persist immediately
        should_persist_immediately = service_blocks and persist_service_data and not defer_all and (
            not has_media_template or response_capture is None
        )
        if should_persist_immediately:
            try:
                automation_result = await persist_service_data_blocks(
                    async_session_maker,
                    user_id=user.id,
                    dialogue_id=active_dialogue_id,
                    topic_id=active_topic_id,
                    blocks=service_blocks,
                    apply_fn=apply_service_data_blocks,
                )
            except Exception as commit_err:
                logging.error("Failed to commit service data for user %s: %s", user_id, commit_err)
                raise AIServiceError(f"Ошибка сохранения служебных данных ИИ: {commit_err}") from commit_err


        if bot is not None and automation_result is not None and automation_result.event_names:
            from automation_events import process_pending_events
            try:
                await process_pending_events(bot, user_id=user.id)
            except Exception:
                logging.exception("Immediate automation event processing failed for user %s", user.id)

        if bot is not None and getattr(user, "ai_debug_enabled", False):
            log_ref = f"#{successful_log_id}" if successful_log_id else ""
            debug_msg = (
                f"🐛 <b>[AI DEBUG LOG]</b> {log_ref}\n"
                f"🤖 <b>Провайдер:</b> {html.escape(actual_provider)} | <b>Модель:</b> {html.escape(actual_model)}\n"
                f"⏱ <b>Время ответа:</b> {latency_ms / 1000:.2f} сек\n"
                f"👤 <b>Пользователь:</b> ID {user_id}\n\n"
                f"📥 <b>Сырой ответ модели:</b>\n"
                f"<code>{html.escape(response_text[:3500])}</code>"
            )
            if defer_all:
                response_capture["deferred_ai_debug_message"] = debug_msg
            else:
                try:
                    await bot.send_message(chat_id=user_id, text=debug_msg, parse_mode="HTML")
                except Exception as exc:
                    logging.warning("Could not send live AI debug message to user %s: %s", user_id, exc)

        return visible_text


async def _call_gemini_transcribe(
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

    try:
        transport = _build_async_transport_from_env("GEMINI_PROXY")
        target_model = (model or "").strip() or get_default_model(PROVIDER_GEMINI, channel="transcription")
        ensure_model_available(PROVIDER_GEMINI, target_model, channel="transcription")

        status_code, data, resp_headers = await call_gemini_generate_transcription(
            api_key=api_key,
            model=target_model,
            file_bytes=file_bytes,
            filename=filename,
            transport=transport,
            timeout=timeout,
            request_capture=request_capture,
        )
        _raise_gemini_payload_failure(
            data,
            status=status_code,
            operation="transcription",
            prefix="Ошибка при транскрибации (Gemini API)",
            headers=resp_headers,
        )
        try:
            candidates = data.get("candidates", [])
            if not candidates:
                _raise_gemini_payload_failure(
                    {"error": {"code": "empty_response", "message": "Gemini returned no transcription candidates"}},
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
        except (KeyError, IndexError) as e:
            logging.error("Gemini transcribe parsing error: %s", exception_summary(e))
            error = AIResponseError("Gemini returned an invalid transcription response")
            error.classification = "invalid_response"
            raise error from e

    except GeminiFilesApiError as exc:
        logging.error("Gemini Transcribe REST Error: status=%s stage=%s", exc.status_code, exc.stage)
        _raise_gemini_payload_failure(
            exc.body if isinstance(exc.body, dict) and exc.body else {"error": {"message": exc.message}},
            status=exc.status_code or 500,
            operation="transcription",
            prefix="Ошибка при транскрибации (Gemini API)",
            headers=exc.headers,
        )
        raise _provider_http_failure(
            "Gemini",
            "transcription",
            exc.status_code or 500,
            exc.body if isinstance(exc.body, dict) else {},
            exc.message,
            exc.headers,
        ) from exc
    except (AIServiceError, InsufficientBalanceError, TranscriptionUserError):
        raise
    except ModelUnavailableError as exc:
        err = AIServiceError(str(exc))
        err.classification = "invalid_model_or_resource"
        raise err from exc
    except Exception as e:
        logging.error("Gemini API transcription error: %s", exception_summary(e))
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_GEMINI,
            operation="transcription",
            prefix="Ошибка при транскрибации (Gemini API)",
        ) from e


async def _call_kie_transcribe(api_key: str, base_url: str, upload_base_url: str, model: str, file_bytes: bytes, filename: str) -> str:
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
            lambda: _upload_file_to_kie(
                api_key,
                upload_base_url,
                upload_bytes,
                upload_filename,
                "audio",
            ),
        )
        task_id = await _retry_kie_transcription_step(
            "create_task",
            lambda: _create_kie_task(
                api_key,
                base_url,
                model,
                {
                    "audio_url": file_url,
                    "language_code": "ru",
                    "tag_audio_events": False,
                    "diarize": False,
                },
            ),
        )
        try:
            task_payload = await _poll_kie_task(
                api_key,
                base_url,
                task_id,
                timeout_sec=KIE_TRANSCRIPTION_POLL_TIMEOUT_SEC,
            )
            result = _extract_kie_task_result(task_payload)
            transcription = _find_first_string_value(
                result,
                ("text", "transcript", "transcription", "content", "result"),
            )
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
        logging.warning("KIE transcription error: %s", exception_summary(e))
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_KIE,
            operation="transcription",
            prefix="Ошибка при транскрибации (KIE API)",
        ) from e


async def _call_gemini_image_generation(api_key: str, model: str, prompt: str) -> bytes:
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


async def edit_image_gemini_v3(api_key: str, model: str, prompt: str, image_bytes: bytes) -> bytes:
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


async def _call_kie_image_generation(api_key: str, base_url: str, model: str, prompt: str) -> bytes:
    ensure_model_available(PROVIDER_KIE, model, channel="image_gen")
    image_input = _build_kie_image_generation_input(model, prompt)
    task_id = await _create_kie_task(
        api_key,
        base_url,
        model,
        image_input,
    )
    try:
        task_payload = await _poll_kie_task(api_key, base_url, task_id)
        result = _extract_kie_task_result(task_payload)
        result_urls = result.get("resultUrls") or result.get("result_urls") or []
        if not result_urls:
            raise AIResponseError(f"KIE image generation returned no result URLs: task_id={task_id} payload={task_payload}")
        download_url = await _get_kie_download_url(api_key, base_url, result_urls[0])
        image_result = await _download_binary_file(download_url)
        try:
            return kie_image_inputs.validate_generation_result(image_result, image_input)
        except (ValueError, OSError) as exc:
            raise AIServiceError("Сервис вернул изображение неверного формата или пропорций.") from exc
    except Exception as exc:
        raise _attach_kie_task_failure(exc, task_id) from exc


async def _call_kie_image_edit(api_key: str, base_url: str, upload_base_url: str, model: str, prompt: str, image_bytes: bytes) -> bytes:
    ensure_model_available(PROVIDER_KIE, model, channel="image_edit")
    edit_request = _prepare_kie_image_edit(model, prompt, "", image_bytes)
    image_input = edit_request.payload
    source_url = await _upload_file_to_kie(
        api_key,
        upload_base_url,
        image_bytes,
        _guess_filename(image_bytes, "image_edit_source", "jpg"),
        "images",
    )
    task_id = await _create_kie_task(
        api_key,
        base_url,
        model,
        {**image_input, "image_urls": [source_url]},
    )
    try:
        task_payload = await _poll_kie_task(api_key, base_url, task_id)
        result = _extract_kie_task_result(task_payload)
        result_urls = result.get("resultUrls") or result.get("result_urls") or []
        if not result_urls:
            raise AIResponseError(f"KIE image edit returned no result URLs: task_id={task_id} payload={task_payload}")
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


async def generate_image(prompt: str) -> any:
    async with async_session_maker() as session:
        config = await session.get(AIConfig, 1)
        if not config:
            raise AIServiceError("Конфигурация ИИ не найдена.")

        configured_provider = getattr(config, "image_generation_provider", None)
        if configured_provider is None:
            provider = config.vision_provider or PROVIDER_OPENAI
        elif not isinstance(configured_provider, str) or not configured_provider.strip():
            raise AIServiceError("Некорректно задан провайдер генерации изображений.")
        else:
            provider = configured_provider
        provider_key = _normalize_provider_name(provider)
        if provider_key not in {"gemini", "kie", "openai"}:
            raise AIServiceError(f"Генерация изображений не поддерживается для провайдера: {provider}")
        model = getattr(config, "image_generation_model", None) or get_default_model(provider, channel="image_gen")

    res = None
    gen_provider = provider
    gen_model = model
    gen_api_key = None
    gen_base_url = None
    gen_started_at = datetime.utcnow()
    try:
        if provider_key == 'gemini':
            ensure_model_available(PROVIDER_GEMINI, model, channel="image_gen")
            api_key = config.gemini_api_key
            if not api_key:
                raise AIServiceError("API ключ Gemini для генерации не установлен.")
            gen_api_key = api_key
            res = await _call_gemini_image_generation(api_key, model, prompt)
        elif provider_key == 'kie':
            api_key = getattr(config, "kie_api_key", None)
            if not api_key:
                raise AIServiceError("API ключ KIE для генерации не установлен.")
            target_model = model or get_default_model(PROVIDER_KIE, channel="image_gen")
            ensure_model_available(PROVIDER_KIE, target_model, channel="image_gen")
            gen_api_key = api_key
            gen_model = target_model
            gen_base_url = _get_kie_base_url(config)
            res = await _call_kie_image_generation(api_key, gen_base_url, target_model, prompt)
        elif provider_key == 'openai':
            gen_api_key = config.openai_api_key or os.getenv('OPENAI_API_KEY')
            res = await generate_openai_image(prompt)
        else:
            raise AIServiceError(f"Генерация изображений не поддерживается для провайдера: {provider}")
    except Exception as gen_err:
        try:
            from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
            await record_ai_provider_failure(
                None,
                provider,
                gen_err,
                "image_generation",
                model=model,
                credential_scope=get_provider_account_fingerprint(gen_api_key, gen_base_url),
                attempt_started_at=gen_started_at,
            )
        except Exception as inc_exc:
            logging.warning("Failed to record image generation failure: %s", inc_exc)
        raise gen_err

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
        logging.warning("Failed to record image generation success: %s", obs_exc)

    return res


async def edit_image(prompt: str, image_bytes: bytes) -> bytes:
    async with async_session_maker() as session:
        config = await session.get(AIConfig, 1)
        if not config:
            raise AIServiceError("Конфигурация ИИ не найдена.")

        provider = getattr(config, "image_edit_provider", None) or config.vision_provider or PROVIDER_KIE
        provider_key = _normalize_provider_name(provider)
        model = getattr(config, "image_edit_model", None) or get_default_model(provider, channel="image_edit")

    res = None
    edit_provider = provider
    edit_model = model
    edit_api_key = None
    edit_base_url = None
    edit_started_at = datetime.utcnow()
    try:
        if provider_key == "gemini":
            ensure_model_available(PROVIDER_GEMINI, model, channel="image_edit")
            api_key = config.gemini_api_key
            if not api_key:
                raise AIServiceError("API ключ Gemini для редактирования не установлен.")
            edit_api_key = api_key
            res = await edit_image_gemini_v3(api_key, model, prompt, image_bytes)
        elif provider_key == "kie":
            api_key = getattr(config, "kie_api_key", None)
            if not api_key:
                raise AIServiceError("API ключ KIE для редактирования не установлен.")
            target_model = model or get_default_model(PROVIDER_KIE, channel="image_edit")
            ensure_model_available(PROVIDER_KIE, target_model, channel="image_edit")
            edit_api_key = api_key
            edit_model = target_model
            edit_base_url = _get_kie_base_url(config)
            res = await _call_kie_image_edit(
                api_key,
                edit_base_url,
                _get_kie_upload_base_url(config),
                target_model,
                prompt,
                image_bytes,
            )
        else:
            raise AIServiceError(f"Редактирование изображений не поддерживается для провайдера: {provider}")
    except Exception as edit_err:
        try:
            from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
            await record_ai_provider_failure(
                None,
                provider,
                edit_err,
                "image_edit",
                model=model,
                credential_scope=get_provider_account_fingerprint(edit_api_key, edit_base_url),
                attempt_started_at=edit_started_at,
            )
        except Exception as inc_exc:
            logging.warning("Failed to record image edit failure: %s", inc_exc)
        raise edit_err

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
        logging.warning("Failed to record image edit success: %s", obs_exc)

    return res


async def generate_openai_image(prompt: str) -> str:
    async with async_session_maker() as session:
        config = await session.get(AIConfig, 1)
        api_key = config.openai_api_key if config and hasattr(config, 'openai_api_key') else None

    if not api_key:
        api_key = os.getenv('OPENAI_API_KEY')

    if not api_key:
        raise AIServiceError("API ключ OpenAI не установлен.")

    base_url = os.getenv("BASE_URL_OPENAI", "https://api.openai.com/v1")
    timeout = 60.0
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)

    try:
        model = get_default_model(PROVIDER_OPENAI, channel="image_gen")
        ensure_model_available(PROVIDER_OPENAI, model, channel="image_gen")
        _, preferred_size = _select_image_generation_shape(prompt)

        logging.info(f"Generating image via {model} with prompt: {prompt}")
        requested_sizes = [preferred_size]
        if preferred_size != "1024x1024":
            requested_sizes.append("1024x1024")

        response = None
        for size_index, size in enumerate(requested_sizes):
            try:
                response = await client.images.generate(
                    model=model,
                    prompt=prompt,
                    n=1,
                    size=size
                )
                logging.info("OpenAI image generation completed with size=%s", size)
                break
            except Exception as exc:
                logging.warning("OpenAI image generation failed with size=%s: %s", size, exc)
                from provider_failures import is_openai_image_size_incompatibility, normalize_exception
                failure = normalize_exception(exc, PROVIDER_OPENAI, "image_generation")
                if (
                    size_index + 1 < len(requested_sizes)
                    and is_openai_image_size_incompatibility(failure)
                ):
                    logging.info("Retrying OpenAI image generation with compatible size after size incompatibility")
                    continue
                raise _normalize_provider_exception(
                    exc,
                    provider=PROVIDER_OPENAI,
                    operation="image_generation",
                    prefix="Ошибка генерации изображения",
                ) from exc

        if response is None:
            raise AIResponseError("OpenAI image generation returned no response")

        if not response.data:
            raise AIServiceError("API не вернул данных (empty data).")

        img_data = response.data[0]

        if img_data.url:
            return img_data.url
        elif img_data.b64_json:
            return base64.b64decode(img_data.b64_json)
        else:
            raise AIServiceError("API не вернул ни URL, ни B64.")

    except (AIServiceError, InsufficientBalanceError):
        raise
    except Exception as e:
        logging.error(f"OpenAI Image Error ({model}): {e}")
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_OPENAI,
            operation="image_generation",
            prefix="Ошибка генерации изображения",
        ) from e


async def _call_openai_vision(
    api_key: str,
    model: str,
    image_bytes: bytes,
    prompt: str,
    history: list = None,
    temperature: float = 0.7,
    request_context: str = "",
    request_capture: dict | None = None,
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    effective_user_prompt: str | None = None,
    stage_budget: float = 25.0,
) -> str:
    target_v_model = model or "gpt-5.6-terra"
    ensure_model_available(PROVIDER_OPENAI, target_v_model, channel="vision")
    max_tokens = get_provider_vision_max_tokens(PROVIDER_OPENAI, target_v_model)

    b64_img = base64.b64encode(image_bytes).decode('utf-8')
    user_text = effective_user_prompt or _extract_vision_user_prompt(
        request_layout=request_layout,
        prompt=prompt,
    )
    layout = _coerce_request_layout(
        request_layout,
        history=history,
        system_prompt=prompt,
        runtime_context=request_context,
        current_user_content=None,
    ).with_current_user_content([
        {"type": "text", "text": user_text},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}", "detail": "high"}},
    ])

    base_url = os.getenv("BASE_URL_OPENAI", "https://api.openai.com/v1")
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=stage_budget, max_retries=0)

    try:
        payload = {
            "model": target_v_model,
            "messages": build_openai_chat_messages(layout),
            "max_completion_tokens": max_tokens,
        }
        if not target_v_model.startswith("gpt-5.6"):
            payload["temperature"] = temperature

        _capture_ai_request(request_capture, provider="OpenAI", endpoint=f"{base_url.rstrip('/')}/chat/completions", payload=payload)
        if activity_tracker is not None:
            try:
                await activity_tracker.mark_outbound_attempt_once()
            except Exception as act_err:
                logging.warning("Failed to mark activity before outbound OpenAI vision call: %s", act_err)
        response = await client.chat.completions.create(**payload)

        choices = getattr(response, "choices", None)
        first_choice = choices[0] if choices else None
        finish_reason = getattr(first_choice, "finish_reason", None) if first_choice else None
        msg = getattr(first_choice, "message", None) if first_choice else None
        refusal = getattr(msg, "refusal", None) if msg else None
        content = getattr(msg, "content", None) if msg else None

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

        if not choices:
            raise attach_error_metadata(
                AIResponseError("OpenAI Vision вернул ответ без choices"),
                classification="empty_response",
                http_status=200,
                diagnostics={"usage": usage_dict} if usage_dict else None,
                provider_response_payload=safe_resp_payload,
            )

        has_refusal = isinstance(refusal, str) and bool(refusal.strip())
        is_content_filter = (finish_reason == "content_filter") or (
            isinstance(finish_reason, str) and finish_reason.lower() == "content_filter"
        )
        if has_refusal or is_content_filter:
            rejection_detail = refusal if has_refusal else finish_reason
            raise attach_error_metadata(
                AIServiceError(f"OpenAI Vision rejection: {rejection_detail}"),
                classification="provider_rejection",
                finish_reason="content_filter" if is_content_filter else "refusal",
                http_status=200,
                diagnostics={"usage": usage_dict} if usage_dict else None,
                provider_response_payload=safe_resp_payload,
            )

        is_length = (finish_reason == "length") or (
            isinstance(finish_reason, str) and finish_reason.lower() == "length"
        )
        if is_length:
            raise attach_error_metadata(
                AIResponseError("OpenAI Vision output budget exhausted"),
                classification="output_budget_exhausted",
                finish_reason="length",
                http_status=200,
                diagnostics={"usage": usage_dict} if usage_dict else None,
                provider_response_payload=safe_resp_payload,
            )

        if not isinstance(content, str) or not content.strip():
            raise attach_error_metadata(
                AIResponseError("OpenAI Vision вернул пустой content"),
                classification="empty_response",
                finish_reason=str(finish_reason) if isinstance(finish_reason, str) else None,
                http_status=200,
                diagnostics={"usage": usage_dict} if usage_dict else None,
                provider_response_payload=safe_resp_payload,
            )

        return content.strip()
    except (AIServiceError, AIResponseError):
        raise
    except Exception as e:
        logging.error(f"OpenAI Vision Error: {e}")
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_OPENAI,
            operation="vision",
            prefix="Ошибка анализа изображения (OpenAI)",
        ) from e


async def _call_deepseek_vision(
    api_key: str,
    model: str,
    image_bytes: bytes,
    prompt: str,
    history: list = None,
    request_capture: dict | None = None,
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    stage_budget: float = 25.0,
) -> str:
    target_model = model or "deepseek-flash"
    ensure_model_available(PROVIDER_DEEPSEEK, target_model, channel="vision")
    b64_image = base64.b64encode(image_bytes).decode("ascii")
    media_type = _guess_image_media_type(image_bytes)
    user_text = _extract_vision_user_prompt(request_layout=request_layout, prompt=prompt)
    layout = _coerce_request_layout(
        request_layout,
        history=history,
        system_prompt=prompt,
        current_user_content=None,
    ).with_current_user_content([
        {"type": "text", "text": user_text},
        {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64_image}", "detail": "high"}},
    ])
    base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip()
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=stage_budget, max_retries=0)
    payload = {
        "model": target_model,
        "messages": build_openai_chat_messages(layout),
        "max_tokens": get_provider_vision_max_tokens(PROVIDER_DEEPSEEK, target_model),
    }
    _capture_ai_request(
        request_capture,
        provider=PROVIDER_DEEPSEEK,
        endpoint=f"{base_url.rstrip('/')}/chat/completions",
        payload=payload,
    )
    if activity_tracker is not None:
        await activity_tracker.mark_outbound_attempt_once()
    try:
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
        if finish_reason == "length":
            error = AIResponseError("DeepSeek Vision output budget exhausted")
            error.classification = "output_budget_exhausted"
            error.http_status = 200
            error.finish_reason = finish_reason
            if usage is not None:
                error.usage = usage
            raise error
        if not isinstance(content, str) or not content.strip():
            error = AIResponseError("DeepSeek Vision returned empty content")
            error.classification = "empty_response"
            error.http_status = 200
            error.finish_reason = finish_reason
            if usage is not None:
                error.usage = usage
            raise error
        return content.strip()
    except (AIServiceError, AIResponseError):
        raise
    except Exception as exc:
        raise _normalize_provider_exception(
            exc,
            provider=PROVIDER_DEEPSEEK,
            operation="vision",
            prefix="Ошибка анализа изображения (DeepSeek)",
        ) from exc


async def _call_gemini_vision(
    api_key: str,
    model: str,
    image_bytes: bytes,
    prompt: str,
    history: list = None,
    temperature: float = 0.7,
    request_context: str = "",
    request_capture: dict | None = None,
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    effective_user_prompt: str | None = None,
    stage_budget: float = 25.0,
) -> str:
    raw_proxy = os.getenv("GEMINI_PROXY")
    transport = None
    if raw_proxy:
        gemini_proxy = raw_proxy.strip().strip('"').strip("'")
        transport = httpx.AsyncHTTPTransport(proxy=gemini_proxy)

    b64_data = base64.b64encode(image_bytes).decode('utf-8')
    target_model = model if model else "gemini-3.7-flash"
    ensure_model_available(PROVIDER_GEMINI, target_model, channel="vision")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent?key={api_key}"

    user_instruction = effective_user_prompt or _extract_vision_user_prompt(
        request_layout=request_layout,
        prompt=prompt,
    )
    layout = _coerce_request_layout(
        request_layout,
        history=history,
        system_prompt=prompt,
        runtime_context=request_context,
        current_user_content=None,
    ).with_current_user_content([
        {"text": user_instruction},
        {"inline_data": {"mime_type": "image/jpeg", "data": b64_data}},
    ])

    max_tokens = get_provider_vision_max_tokens(PROVIDER_GEMINI, target_model)
    generation_config: dict[str, Any] = {
        "maxOutputTokens": max_tokens,
    }
    if not (target_model.startswith("gemini-3.7") or target_model.startswith("gemini-3.6")):
        generation_config["temperature"] = temperature

    payload = {
        "contents": build_gemini_contents(layout),
        "systemInstruction": {
            "parts": build_gemini_system_parts(layout) or [{"text": ""}],
        },
        "generationConfig": generation_config,
    }
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent"
    _capture_ai_request(request_capture, provider="Gemini", endpoint=endpoint, payload=payload)

    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            logging.warning("Failed to mark activity before outbound Gemini vision call: %s", act_err)

    timeout = build_vision_httpx_timeout(stage_budget)
    try:
        async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=timeout) as client:
            response = await client.post(url, json=payload, headers={'Content-Type': 'application/json'})

        if response.status_code == 200:
            data = response.json()
            candidates = data.get('candidates') or []
            finish_reason = extract_provider_finish_reason(data)
            usage_meta = extract_provider_usage(data)

            safe_resp_payload = None
            try:
                import json
                safe_resp_payload = json.dumps(redact_gemini_thought_parts(data), ensure_ascii=False)
            except Exception:
                safe_resp_payload = None

            if request_capture is not None:
                request_capture["http_status"] = 200
                request_capture["finish_reason"] = finish_reason
                if usage_meta:
                    request_capture["usage"] = usage_meta
                if safe_resp_payload is not None:
                    request_capture["provider_response_payload"] = safe_resp_payload

            _raise_gemini_payload_failure(
                data,
                status=response.status_code,
                operation="vision",
                prefix="Ошибка анализа изображения (Gemini)",
                request_capture=request_capture,
                headers=getattr(response, "headers", None),
            )

            if not candidates:
                _raise_gemini_payload_failure(
                    {"error": {"code": "empty_response", "message": "Gemini Vision returned no candidates"}},
                    status=response.status_code,
                    operation="vision",
                    prefix="Ошибка анализа изображения (Gemini)",
                    request_capture=request_capture,
                    headers=getattr(response, "headers", None),
                )

            _, raw_text = extract_gemini_candidate_text(candidates)
            text = raw_text.strip()
            if not text and is_truncated_finish_reason(finish_reason):
                raise attach_error_metadata(
                    AIResponseError(f"Gemini Vision output budget exhausted (finish_reason={finish_reason})"),
                    classification="output_budget_exhausted",
                    http_status=response.status_code,
                    finish_reason=finish_reason,
                    diagnostics={"usage": usage_meta} if usage_meta else None,
                    provider_response_payload=safe_resp_payload,
                    usage=usage_meta,
                )
            if not text:
                _raise_gemini_payload_failure(
                    {"error": {"code": "empty_response", "message": "Gemini Vision returned empty content"}},
                    status=response.status_code,
                    operation="vision",
                    prefix="Ошибка анализа изображения (Gemini)",
                    request_capture=request_capture,
                    headers=getattr(response, "headers", None),
                )

            return text

        error_detail = response.text
        logging.error(f"Gemini Vision API Error ({response.status_code}): {error_detail}")
        try:
            error_data = response.json()
        except (TypeError, ValueError):
            error_data = {}
        capture_provider_response_metadata(
            request_capture,
            error_data if isinstance(error_data, dict) else None,
            http_status=response.status_code,
        )
        raise _provider_http_failure("Gemini", "vision", response.status_code, error_data, error_detail, getattr(response, "headers", None))
    except (AIServiceError, InsufficientBalanceError, AIResponseError):
        raise
    except Exception as e:
        logging.error(f"Ошибка вызова Gemini Vision: {e}")
        raise _normalize_provider_exception(
            e,
            provider=PROVIDER_GEMINI,
            operation="vision",
            prefix="Ошибка анализа изображения (Gemini)",
        ) from e


async def _call_kie_vision_inference(
    api_key: str,
    base_url: str,
    model: str,
    file_url: str,
    prompt: str,
    history: list = None,
    temperature: float = 0.7,
    request_context: str = "",
    request_capture: dict | None = None,
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    effective_user_prompt: str | None = None,
    stage_budget: float = 25.0,
) -> str:
    ensure_model_available(PROVIDER_KIE, model, channel="vision")
    user_instruction = effective_user_prompt or _extract_vision_user_prompt(
        request_layout=request_layout,
        prompt=prompt,
    )
    user_content = [
        {"type": "text", "text": user_instruction},
        {"type": "image_url", "image_url": {"url": file_url}},
    ]
    layout = _coerce_request_layout(
        request_layout,
        history=history,
        system_prompt=prompt,
        runtime_context=request_context,
        current_user_content=user_content,
    ).with_current_user_content(user_content)

    payload = {
        "model": model,
        "messages": build_openai_chat_messages(layout),
        "max_tokens": get_provider_vision_max_tokens(PROVIDER_KIE, model),
        "temperature": temperature,
        "stream": False,
    }
    endpoint = f"{_kie_model_base_url(base_url, model)}/chat/completions"
    _capture_ai_request(request_capture, provider="KIE", endpoint=endpoint, payload=payload)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    if activity_tracker is not None:
        try:
            await activity_tracker.mark_outbound_attempt_once()
        except Exception as act_err:
            logging.warning("Failed to mark activity before outbound KIE vision inference: %s", act_err)

    timeout = build_vision_httpx_timeout(stage_budget)
    try:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.post(endpoint, headers=headers, json=payload)

        raw_payload = _kie_payload_from_response(response)
        if isinstance(raw_payload, dict):
            raw_meta = extract_kie_chat_response_metadata(response, "openai_chat", stream=False, payload=raw_payload)
            capture_provider_response_metadata(request_capture, http_status=response.status_code, **raw_meta)

        response_payload = _validate_kie_json_response(
            response.status_code,
            raw_payload,
            context="Ошибка обращения к KIE multimodal API",
        )

        choices = response_payload.get("choices") if isinstance(response_payload, dict) else None
        first_choice = choices[0] if (choices and isinstance(choices, list)) else None
        finish_reason = extract_provider_finish_reason(response_payload)
        usage_data = extract_provider_usage(response_payload)
        provider_code_val = raw_payload.get("code") if isinstance(raw_payload, dict) else None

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
            request_capture["http_status"] = 200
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
                http_status=200,
                diagnostics=diag_meta,
                provider_response_payload=safe_resp_payload,
            )

        if finish_reason == "content_filter":
            raise attach_error_metadata(
                AIServiceError("KIE Vision content filter rejection"),
                classification="provider_rejection",
                finish_reason=finish_reason,
                http_status=200,
                diagnostics=diag_meta,
                provider_response_payload=safe_resp_payload,
            )

        if is_truncated_finish_reason(finish_reason):
            raise attach_error_metadata(
                AIResponseError("KIE Vision output budget exhausted"),
                classification="output_budget_exhausted",
                finish_reason=finish_reason,
                http_status=200,
                diagnostics=diag_meta,
                provider_response_payload=safe_resp_payload,
                usage=usage_data,
            )

        if not text:
            raise attach_error_metadata(
                AIResponseError("KIE multimodal request returned empty content"),
                classification="empty_response",
                finish_reason=finish_reason,
                http_status=200,
                diagnostics=diag_meta,
                provider_response_payload=safe_resp_payload,
            )

        return text
    except (InsufficientBalanceError, AIServiceError, AIResponseError):
        raise
    except Exception as e:
        logging.warning("KIE vision inference error: %s", exception_summary(e))
        raise AIServiceError(f"Ошибка обращения к KIE multimodal API: {exception_summary(e)}") from e


async def _call_kie_vision(
    api_key: str,
    base_url: str,
    upload_base_url: str,
    model: str,
    image_bytes: bytes,
    prompt: str,
    history: list = None,
    temperature: float = 0.7,
    request_context: str = "",
    request_capture: dict | None = None,
    *,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    effective_user_prompt: str | None = None,
    stage_budget: float = 25.0,
) -> str:
    file_url = await _upload_file_to_kie(
        api_key,
        upload_base_url,
        image_bytes,
        _guess_filename(image_bytes, "vision_input", "jpg"),
        "images",
        timeout=build_vision_httpx_timeout(min(stage_budget, 20.0)),
        activity_tracker=activity_tracker,
    )
    return await _call_kie_vision_inference(
        api_key,
        base_url,
        model,
        file_url,
        prompt,
        history=history,
        temperature=temperature,
        request_context=request_context,
        request_capture=request_capture,
        request_layout=request_layout,
        activity_tracker=activity_tracker,
        effective_user_prompt=effective_user_prompt,
        stage_budget=stage_budget,
    )


async def analyze_image_content(
    image_bytes: bytes,
    prompt: str = "",
    history: list = None,
    *,
    user_prompt: str | None = None,
    request_context: str = "",
    request_capture: dict | None = None,
    request_layout: AIRequestLayout | None = None,
    activity_tracker: ActivityTracker | None = None,
    execution_context: VisionExecutionContext | None = None,
) -> str:
    effective_user_prompt = _extract_vision_user_prompt(
        user_prompt=user_prompt,
        request_layout=request_layout,
        prompt=prompt,
    )

    tracker = VisionDeadlineTracker(total_deadline_seconds=85.0)
    min_useful_budget = 3.0

    async with async_session_maker() as session:
        config = await session.get(AIConfig, 1)
        if not config:
            raise AIServiceError("Конфигурация ИИ не найдена.")

        primary_provider = getattr(config, "vision_provider", None) or "OpenAI"
        primary_model = getattr(config, "vision_model", None)
        allow_fallback = getattr(config, "allow_vision_fallback", False)
        fallback_provider = getattr(config, "vision_fallback_provider", None)
        fallback_model = getattr(config, "vision_fallback_model", None)
        temperature = _resolve_temperature(config)

        if primary_provider == "None":
            raise AIServiceError("Обработка изображений отключена администратором.")

    eff_allow_fallback, eff_fallback_provider, eff_fallback_model = resolve_effective_vision_fallback(
        primary_provider, allow_fallback, fallback_provider, fallback_model
    )

    # Pre-flight API key check for primary before any outbound HTTP
    if primary_provider not in get_capability_providers("vision"):
        err = AIServiceError(f"Неподдерживаемый провайдер для vision: {primary_provider}")
        err.classification = "configuration"
        raise err

    if primary_provider == PROVIDER_DEEPSEEK and primary_model not in get_selectable_models(PROVIDER_DEEPSEEK, channel="vision"):
        err = AIServiceError(f"Недопустимая модель vision {primary_model} для {primary_provider}")
        err.classification = "configuration"
        raise err
    primary_target_model = primary_model or get_default_model(primary_provider, channel="vision")
    try:
        ensure_model_available(primary_provider, primary_target_model, channel="vision")
    except Exception as exc:
        err = AIServiceError(f"Недопустимая модель vision {primary_target_model} для {primary_provider}: {exc}")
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

    # Pre-flight check fallback configuration validity
    if eff_allow_fallback and eff_fallback_provider:
        fb_key_valid = True
        if eff_fallback_provider == "OpenAI" and not (config.openai_api_key or os.getenv('OPENAI_API_KEY')):
            fb_key_valid = False
        elif eff_fallback_provider == "Claude" and not config.claude_api_key:
            fb_key_valid = False
        elif eff_fallback_provider == "Gemini" and not config.gemini_api_key:
            fb_key_valid = False
        elif eff_fallback_provider == PROVIDER_DEEPSEEK and not config.deepseek_api_key:
            fb_key_valid = False
        elif eff_fallback_provider == "KIE" and not getattr(config, "kie_api_key", None):
            fb_key_valid = False
        elif eff_fallback_provider == PROVIDER_OPENROUTER and not getattr(config, "openrouter_api_key", None):
            fb_key_valid = False
        if not fb_key_valid:
            eff_allow_fallback = False

    if eff_fallback_provider == PROVIDER_DEEPSEEK and eff_fallback_model not in get_selectable_models(PROVIDER_DEEPSEEK, channel="vision"):
        eff_allow_fallback = False

    request_group_id = f"vision-{uuid.uuid4().hex[:12]}"
    attempt_no = 0
    provider_attempts_summary = []
    vision_log_ids: list[int] = []

    async def _audit_attempt(
        p_name: str,
        m_name: str,
        role: str,
        status: str,
        latency_ms: int,
        attempt_capture: dict | None,
        raw_resp: str | None,
        clean_txt: str | None,
        err: Exception | None = None,
        classification: str | None = None,
        http_status: int | None = None,
        finish_reason: str | None = None,
        diagnostics: Any = None,
        provider_resp_payload: str | None = None,
    ):
        nonlocal attempt_no
        attempt_no += 1
        finish_reason = finish_reason or getattr(err, "finish_reason", None) or (attempt_capture.get("finish_reason") if attempt_capture else None)
        http_status = http_status or getattr(err, "http_status", None) or (attempt_capture.get("http_status") if attempt_capture else None)
        provider_resp_payload = provider_resp_payload or getattr(err, "provider_response_payload", None) or (attempt_capture.get("provider_response_payload") if attempt_capture else None)
        if diagnostics is None:
            err_diag = getattr(err, "diagnostics", None)
            if err_diag:
                diagnostics = err_diag
            elif attempt_capture:
                diag_dict = {k: v for k, v in attempt_capture.items() if k in ("usage", "finish_reason", "provider_code", "stage", "fallback_kind")}
                if diag_dict:
                    diagnostics = diag_dict
        elif isinstance(diagnostics, dict) and attempt_capture:
            for k in ("usage", "finish_reason", "provider_code"):
                if k in attempt_capture and k not in diagnostics:
                    diagnostics[k] = attempt_capture[k]

        fb_kind = getattr(diagnostics, "fallback_kind", None) if hasattr(diagnostics, "fallback_kind") else (diagnostics.get("fallback_kind") if isinstance(diagnostics, dict) else None)
        stg = getattr(diagnostics, "stage", None) if hasattr(diagnostics, "stage") else (diagnostics.get("stage") if isinstance(diagnostics, dict) else None)

        att_diag: dict[str, Any] | None = None
        att_retryable: bool | None = None
        att_network_attempted: bool | None = None
        att_exc_class: str | None = None
        if err is not None:
            from provider_failures import normalize_exception
            att_failure = normalize_exception(err, p_name or "", "vision")
            att_diag = dict(att_failure.diagnostics())
            err_diag_obj = getattr(err, "diagnostics", None)
            if err_diag_obj is not None:
                for dk in ("reasoning_content_present", "visible_content_length", "reasoning_content_length"):
                    dv = err_diag_obj.get(dk) if isinstance(err_diag_obj, dict) else getattr(err_diag_obj, dk, None)
                    if dv is not None and dk not in att_diag:
                        att_diag[dk] = dv
            att_retryable = att_failure.retryable
            att_network_attempted = att_failure.network_attempted
            att_exc_class = type(root_cause_exception(err) or err).__name__

        provider_attempts_summary.append({
            "provider": p_name,
            "model": m_name,
            "status": status,
            "classification": classification,
            "error": sanitize_vision_text(str(err)) if err else None,
            "attempt_no": attempt_no,
            "attempt_role": role,
            "fallback_kind": fb_kind,
            "stage": stg,
            "attempt": attempt_no,
            "role": role,
            "retryable": att_retryable,
            "network_attempted": att_network_attempted,
            "diagnostics": att_diag,
            "exception_class": att_exc_class,
        })
        if execution_context is None:
            return

        sanitized_capture = sanitize_vision_request_payload(attempt_capture)
        sanitized_raw = sanitize_vision_text(raw_resp) if raw_resp else None
        sanitized_clean = sanitize_vision_text(clean_txt) if clean_txt else None
        sanitized_err_msg = sanitize_vision_text(str(err)) if err else None
        sanitized_resp_payload = sanitize_vision_text(provider_resp_payload) if provider_resp_payload else None
        sanitized_diag = sanitize_vision_request_payload(diagnostics) if diagnostics else None
        eff_classification = (
            str(classification[0])
            if isinstance(classification, (tuple, list))
            else (str(classification) if classification else None)
        )
        eff_finish_reason = str(finish_reason) if isinstance(finish_reason, str) else None

        retry_count = len(attempt_capture.get("_retry_attempts") or ()) if isinstance(attempt_capture, dict) else 0
        final_latency_ms = latency_ms
        if retry_count:
            now_mono = time.monotonic()
            waiting_for_retry = status == "error" and is_waiting_for_retry_backoff(attempt_capture)
            abort_diag = (
                build_retry_backoff_abort_diagnostics(
                    attempt_capture,
                    total_latency_ms=latency_ms,
                    finished_at_monotonic=now_mono,
                    error_type=type(err).__name__ if err else None,
                    error_classification=eff_classification,
                    error_message=sanitized_err_msg,
                )
                if waiting_for_retry
                else None
            )
            async with async_session_maker() as audit_session:
                prior_ids, next_no = await record_retry_attempt_logs(
                    audit_session,
                    request_capture=attempt_capture,
                    attempt_no_start=attempt_no,
                    attempt_role=role,
                    user_id=execution_context.user_id,
                    platform=execution_context.platform,
                    dialogue_id=execution_context.dialogue_id,
                    topic_id=execution_context.topic_id,
                    topic_name=execution_context.topic_name,
                    request_type="vision",
                    provider=p_name,
                    model=m_name,
                    prompt_summary=effective_user_prompt or prompt[:100],
                    request_group_id=request_group_id,
                    sanitize_capture_fn=sanitize_vision_request_payload,
                    last_attempt_diagnostics=abort_diag,
                )
                vision_log_ids.extend(i for i in prior_ids if i is not None)
            if waiting_for_retry:
                attempt_no = max(0, next_no - 1)
                return
            attempt_no = next_no
            final_latency_ms = resolve_final_attempt_latency_ms(
                attempt_capture,
                latency_ms,
                finished_at_monotonic=now_mono,
            )
            sanitized_diag = merge_http_attempt_diagnostics(sanitized_diag, http_attempt=retry_count + 1)

        eff_usage = extract_attempt_response_metadata(attempt_capture, error=err)["usage"]
        async with async_session_maker() as audit_session:
            rec_log_id = await record_ai_attempt_log(
                audit_session,
                user_id=execution_context.user_id,
                platform=execution_context.platform,
                dialogue_id=execution_context.dialogue_id,
                topic_id=execution_context.topic_id,
                topic_name=execution_context.topic_name,
                request_type="vision",
                provider=p_name,
                model=m_name,
                prompt_summary=effective_user_prompt or prompt[:100],
                request_capture=sanitized_capture,
                raw_response=sanitized_raw,
                clean_text=sanitized_clean,
                latency_ms=final_latency_ms,
                status=status,
                request_group_id=request_group_id,
                attempt_no=attempt_no,
                attempt_role=role,
                error_type=type(err).__name__ if err else None,
                error_message=sanitized_err_msg,
                error_classification=eff_classification,
                http_status=http_status,
                finish_reason=eff_finish_reason,
                usage=eff_usage,
                diagnostics=sanitized_diag,
                provider_response_payload=sanitized_resp_payload,
            )
            if rec_log_id is not None:
                vision_log_ids.append(rec_log_id)

    last_error: Exception | None = None
    last_classification: str | None = None
    last_failed_provider: str = primary_provider
    last_failed_model: str = primary_target_model
    last_failed_budget: int = get_provider_vision_max_tokens(primary_provider, primary_target_model)
    success_result: str | None = None
    prim_started_at = datetime.utcnow()

    if primary_provider == "KIE":
        uploaded_file_url = None
        upload_budget = tracker.stage_budget("kie_upload", aggregate_cap=20.0)
        if upload_budget < min_useful_budget:
            raise AIServiceError("Таймаут до начала загрузки изображения в KIE.")

        upload_start = time.monotonic()
        upload_stage_cap = 20.0
        upload_err = None
        upload_capture = {}
        for upload_attempt in range(2):
            rem_upload = upload_stage_cap - (time.monotonic() - upload_start)
            if rem_upload < min_useful_budget:
                break
            cur_upload_budget = tracker.stage_budget("kie_upload", aggregate_cap=rem_upload, min_required=min_useful_budget)
            if cur_upload_budget < min_useful_budget:
                break
            try:
                uploaded_file_url = await run_coro_with_timeout(
                    _upload_file_to_kie(
                        primary_api_key,
                        _get_kie_upload_base_url(config),
                        image_bytes,
                        _guess_filename(image_bytes, "vision_input", "jpg"),
                        "images",
                        timeout=build_vision_httpx_timeout(cur_upload_budget),
                        activity_tracker=activity_tracker,
                    ),
                    cur_upload_budget,
                )
                upload_err = None
                break
            except Exception as u_exc:
                upload_err = u_exc
                u_cls, _ = classify_external_error(u_exc)
                if upload_attempt == 0 and should_retry_kie_vision_upload(u_cls):
                    continue
                break

        upload_latency = int((time.monotonic() - upload_start) * 1000)
        if not uploaded_file_url:
            last_error = upload_err or AIServiceError("Ошибка загрузки файла в KIE")
            last_classification, _ = classify_external_error(last_error)
            last_failed_provider = "KIE"
            last_failed_model = primary_target_model
            upload_diag = SimpleNamespace(stage="kie_upload", inference_http_started=False)
            await _audit_attempt(
                "KIE",
                primary_target_model,
                "primary",
                "error",
                upload_latency,
                upload_capture,
                None,
                None,
                err=last_error,
                classification=last_classification,
                http_status=getattr(last_error, "http_status", None),
                diagnostics=upload_diag,
                provider_resp_payload=getattr(last_error, "provider_response_payload", None),
            )
        else:
            kie_candidates = order_kie_vision_candidates(
                primary_target_model,
                selectable_models=get_selectable_models(PROVIDER_KIE, "vision"),
            )
            for idx, cand_model in enumerate(kie_candidates):
                ensure_model_available(PROVIDER_KIE, cand_model, channel="vision")
                stage_name = "primary_inference" if idx == 0 else "kie_alternate_model"
                stage_cap = 25.0 if idx == 0 else 20.0
                cand_budget = tracker.stage_budget(stage_name, aggregate_cap=stage_cap, min_required=min_useful_budget)
                if cand_budget < min_useful_budget:
                    break

                cand_start = time.monotonic()
                cand_capture = {}
                cand_diag = {"stage": stage_name}
                if idx > 0:
                    cand_diag["fallback_kind"] = "model"
                try:
                    res = await run_coro_with_timeout(
                        _call_kie_vision_inference(
                            primary_api_key,
                            _get_kie_base_url(config),
                            cand_model,
                            uploaded_file_url,
                            prompt,
                            history=history,
                            temperature=temperature,
                            request_context=request_context,
                            request_capture=cand_capture,
                            request_layout=request_layout,
                            activity_tracker=activity_tracker,
                            effective_user_prompt=effective_user_prompt,
                            stage_budget=cand_budget,
                        ),
                        cand_budget,
                    )
                    cand_latency = int((time.monotonic() - cand_start) * 1000)
                    if request_capture is not None:
                        request_capture.update(cand_capture)
                    extraction = extract_service_data_details(res)
                    clean_res = extraction.visible_text
                    await _audit_attempt(
                        "KIE",
                        cand_model,
                        "primary" if idx == 0 else "fallback",
                        "success",
                        cand_latency,
                        cand_capture,
                        res,
                        clean_res,
                        diagnostics={**cand_diag, **service_data_diagnostics(extraction)},
                    )
                    success_result = res
                    break
                except Exception as cand_exc:
                    cand_latency = int((time.monotonic() - cand_start) * 1000)
                    cand_cls, _ = classify_external_error(cand_exc)
                    last_error = cand_exc
                    last_classification = cand_cls
                    last_failed_provider = "KIE"
                    last_failed_model = cand_model
                    await _audit_attempt(
                        "KIE",
                        cand_model,
                        "primary" if idx == 0 else "fallback",
                        "error",
                        cand_latency,
                        cand_capture,
                        None,
                        None,
                        err=cand_exc,
                        classification=cand_cls,
                        http_status=getattr(cand_exc, "http_status", None),
                        finish_reason=getattr(cand_exc, "finish_reason", None),
                        diagnostics=cand_diag,
                        provider_resp_payload=getattr(cand_exc, "provider_response_payload", None),
                    )
                    if idx == 0 and should_retry_kie_vision_model(cand_cls):
                        continue
                    break
    else:
        prim_start = time.monotonic()
        prim_budget = tracker.stage_budget("primary_inference", aggregate_cap=25.0)
        if prim_budget < min_useful_budget:
            raise AIServiceError("Таймаут до начала обращения к Vision провайдеру.")
        prim_capture = {}
        try:
            if primary_provider == "Gemini":
                res = await run_coro_with_timeout(
                    _call_gemini_vision(
                        primary_api_key,
                        primary_target_model,
                        image_bytes,
                        prompt,
                        history=history,
                        temperature=temperature,
                        request_context=request_context,
                        request_capture=prim_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        effective_user_prompt=effective_user_prompt,
                        stage_budget=prim_budget,
                    ),
                    prim_budget,
                )
            elif primary_provider == "Claude":
                res = await run_coro_with_timeout(
                    _call_claude_vision(
                        primary_api_key,
                        primary_target_model,
                        image_bytes,
                        prompt,
                        history=history,
                        temperature=temperature,
                        request_context=request_context,
                        request_capture=prim_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        effective_user_prompt=effective_user_prompt,
                        stage_budget=prim_budget,
                    ),
                    prim_budget,
                )
            elif primary_provider == PROVIDER_DEEPSEEK:
                res = await run_coro_with_timeout(
                    _call_deepseek_vision(
                        primary_api_key,
                        primary_target_model,
                        image_bytes,
                        prompt,
                        history=history,
                        request_capture=prim_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        stage_budget=prim_budget,
                    ),
                    prim_budget,
                )
            elif primary_provider == PROVIDER_OPENROUTER:
                base_layout = _coerce_request_layout(
                    request_layout,
                    history=history,
                    system_prompt=prompt,
                    runtime_context=request_context,
                )
                vision_layout = build_openrouter_vision_layout(
                    base_layout,
                    image_bytes,
                    mime_type=_guess_image_media_type(image_bytes),
                    user_instruction=effective_user_prompt,
                )
                try:
                    res = await run_coro_with_timeout(
                        call_openrouter(
                            primary_api_key,
                            vision_layout,
                            primary_target_model,
                            temperature=temperature,
                            max_output_tokens=get_provider_vision_max_tokens(PROVIDER_OPENROUTER, primary_target_model),
                            reasoning_effort=None,
                            timeout=prim_budget,
                            operation="vision",
                            request_capture=prim_capture,
                            activity_tracker=activity_tracker,
                        ),
                        prim_budget,
                    )
                except ProviderAdapterError as exc:
                    raise _wrap_provider_adapter_error(exc) from exc
            else:
                res = await run_coro_with_timeout(
                    _call_openai_vision(
                        primary_api_key,
                        primary_target_model,
                        image_bytes,
                        prompt,
                        history=history,
                        temperature=temperature,
                        request_context=request_context,
                        request_capture=prim_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        effective_user_prompt=effective_user_prompt,
                        stage_budget=prim_budget,
                    ),
                    prim_budget,
                )
            prim_latency = int((time.monotonic() - prim_start) * 1000)
            if request_capture is not None:
                request_capture.update(prim_capture)
            extraction = extract_service_data_details(res)
            clean_res = extraction.visible_text
            await _audit_attempt(
                primary_provider,
                primary_target_model,
                "primary",
                "success",
                prim_latency,
                prim_capture,
                res,
                clean_res,
                diagnostics=service_data_diagnostics(extraction),
            )
            success_result = res
            try:
                from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success
                b_url = _get_kie_base_url(config) if primary_provider == "KIE" else None
                await record_ai_operation_success(
                    None,
                    primary_provider,
                    get_provider_account_fingerprint(primary_api_key, b_url),
                    "vision",
                    primary_target_model,
                    attempt_started_at=prim_started_at,
                )
            except Exception as rec_err:
                logging.warning("Failed to record vision primary success: %s", rec_err)
        except Exception as prim_exc:
            prim_latency = int((time.monotonic() - prim_start) * 1000)
            prim_cls, _ = classify_external_error(prim_exc, provider=primary_provider)
            last_error = prim_exc
            last_classification = prim_cls
            last_failed_provider = primary_provider
            last_failed_model = primary_target_model
            await _audit_attempt(
                primary_provider,
                primary_target_model,
                "primary",
                "error",
                prim_latency,
                prim_capture,
                None,
                None,
                err=prim_exc,
                classification=prim_cls,
                http_status=getattr(prim_exc, "http_status", None),
                finish_reason=getattr(prim_exc, "finish_reason", None),
                provider_resp_payload=getattr(prim_exc, "provider_response_payload", None),
            )

    if success_result is not None:
        return success_result

    # Check provider fallback eligibility with strict pre-flight validation
    fallback_attempted = False
    fb_eligible = False
    fb_stage_budget = 0.0
    if eff_allow_fallback and bool(eff_fallback_provider):
        is_diff_provider = str(eff_fallback_provider).strip().lower() != str(primary_provider).strip().lower()
        is_supported_provider = str(eff_fallback_provider).strip() in get_capability_providers("vision_fallback")
        is_valid_model = bool(eff_fallback_model)
        try:
            if is_valid_model and is_supported_provider:
                validate_model_selection(eff_fallback_provider, eff_fallback_model, channel="vision_fallback")
            else:
                is_valid_model = False
        except Exception:
            is_valid_model = False

        has_api_key = False
        if eff_fallback_provider == PROVIDER_KIE:
            has_api_key = bool(getattr(config, "kie_api_key", None))
        elif eff_fallback_provider == PROVIDER_GEMINI:
            has_api_key = bool(getattr(config, "gemini_api_key", None))
        elif eff_fallback_provider == PROVIDER_CLAUDE:
            has_api_key = bool(getattr(config, "claude_api_key", None))
        elif eff_fallback_provider == PROVIDER_DEEPSEEK:
            has_api_key = bool(getattr(config, "deepseek_api_key", None))
        elif eff_fallback_provider == PROVIDER_OPENAI:
            has_api_key = bool(getattr(config, "openai_api_key", None) or os.getenv("OPENAI_API_KEY"))
        elif eff_fallback_provider == PROVIDER_OPENROUTER:
            has_api_key = bool(getattr(config, "openrouter_api_key", None))

        fb_budget_val = get_provider_vision_max_tokens(eff_fallback_provider, eff_fallback_model) if is_supported_provider else 0
        should_fb = should_use_vision_provider_fallback(
            last_classification or "unknown",
            failed_budget=last_failed_budget,
            fallback_budget=fb_budget_val,
        )

        if is_diff_provider and is_supported_provider and is_valid_model and has_api_key and should_fb:
            fb_stage_budget = tracker.stage_budget("provider_fallback", aggregate_cap=15.0, min_required=min_useful_budget)
            if fb_stage_budget >= min_useful_budget:
                fb_eligible = True

    from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
    prim_b_url = _get_kie_base_url(config) if primary_provider == "KIE" else None
    prim_cred_scope = get_provider_account_fingerprint(primary_api_key, prim_b_url)
    fb_cred_scope = None
    fb_started_at = None
    inc_prim = None
    inc_fb = None
    if not fb_eligible and last_error is not None:
        try:
            inc_prim = await record_ai_provider_failure(
                None,
                primary_provider,
                last_error,
                "vision",
                model=primary_target_model,
                fallback_provider=eff_fallback_provider if eff_allow_fallback else None,
                fallback_model=eff_fallback_model if eff_allow_fallback else None,
                fallback_succeeded=False,
                credential_scope=prim_cred_scope,
                attempt_started_at=prim_started_at,
            )
        except Exception as rec_err:
            logging.warning("Failed to record vision primary failure: %s", rec_err)

    primary_error_saved = last_error
    fb_error_saved: Exception | None = None
    if fb_eligible:
        fallback_attempted = True
        fb_start = time.monotonic()
        fb_started_at = datetime.utcnow()
        fb_stage_cap = 15.0
        fb_capture = {}
        try:
            if eff_fallback_provider == "KIE":
                fb_file_url = None
                fb_upload_err = None
                for fb_up_attempt in range(2):
                    elapsed = time.monotonic() - fb_start
                    rem_stage = fb_stage_cap - elapsed
                    if rem_stage < min_useful_budget:
                        if fb_upload_err is not None:
                            raise fb_upload_err
                        raise AIServiceError("Недостаточно времени для загрузки в KIE (fallback)")
                    fb_upload_budget = tracker.stage_budget("provider_fallback_upload", aggregate_cap=rem_stage, min_required=min_useful_budget)
                    if fb_upload_budget < min_useful_budget:
                        if fb_upload_err is not None:
                            raise fb_upload_err
                        raise AIServiceError("Недостаточно времени для загрузки в KIE (fallback)")
                    try:
                        fb_file_url = await run_coro_with_timeout(
                            _upload_file_to_kie(
                                getattr(config, "kie_api_key", None),
                                _get_kie_upload_base_url(config),
                                image_bytes,
                                _guess_filename(image_bytes, "vision_input", "jpg"),
                                "images",
                                timeout=build_vision_httpx_timeout(fb_upload_budget),
                                activity_tracker=activity_tracker,
                            ),
                            fb_upload_budget,
                        )
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as up_exc:
                        fb_upload_err = up_exc
                        if fb_up_attempt == 0:
                            up_cls, _ = classify_external_error(up_exc, provider=PROVIDER_KIE)
                            if should_retry_kie_vision_upload(up_cls):
                                rem_after_err = fb_stage_cap - (time.monotonic() - fb_start)
                                rem_tracker = tracker.stage_budget("provider_fallback_upload", aggregate_cap=rem_after_err, min_required=min_useful_budget)
                                if rem_after_err >= min_useful_budget and rem_tracker >= min_useful_budget:
                                    logging.info("Retrying KIE provider fallback upload after transient error: %s", up_exc)
                                    continue
                        raise up_exc

                if not fb_file_url:
                    if fb_upload_err:
                        raise fb_upload_err
                    raise AIServiceError("Не удалось получить URL файла KIE для fallback")

                fb_spent_after_up = time.monotonic() - fb_start
                fb_inf_rem = fb_stage_cap - fb_spent_after_up
                if fb_inf_rem < min_useful_budget:
                    raise AIServiceError("Недостаточно времени для инференса KIE (fallback)")
                fb_inf_budget = tracker.stage_budget("provider_fallback_inference", aggregate_cap=fb_inf_rem, min_required=min_useful_budget)
                if fb_inf_budget < min_useful_budget:
                    raise AIServiceError("Недостаточно времени для инференса KIE (fallback)")
                fb_res = await run_coro_with_timeout(
                    _call_kie_vision_inference(
                        getattr(config, "kie_api_key", None),
                        _get_kie_base_url(config),
                        eff_fallback_model or "gemini-3-flash",
                        fb_file_url,
                        prompt,
                        history=history,
                        temperature=temperature,
                        request_context=request_context,
                        request_capture=fb_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        effective_user_prompt=effective_user_prompt,
                        stage_budget=fb_inf_budget,
                    ),
                    fb_inf_budget,
                )
            elif eff_fallback_provider == "Gemini":
                fb_res = await run_coro_with_timeout(
                    _call_gemini_vision(
                        config.gemini_api_key,
                        eff_fallback_model or "gemini-3.7-flash",
                        image_bytes,
                        prompt,
                        history=history,
                        temperature=temperature,
                        request_context=request_context,
                        request_capture=fb_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        effective_user_prompt=effective_user_prompt,
                        stage_budget=fb_stage_budget,
                    ),
                    fb_stage_budget,
                )
            elif eff_fallback_provider == "Claude":
                fb_res = await run_coro_with_timeout(
                    _call_claude_vision(
                        config.claude_api_key,
                        eff_fallback_model or "claude-sonnet-5",
                        image_bytes,
                        prompt,
                        history=history,
                        temperature=temperature,
                        request_context=request_context,
                        request_capture=fb_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        effective_user_prompt=effective_user_prompt,
                        stage_budget=fb_stage_budget,
                    ),
                    fb_stage_budget,
                )
            elif eff_fallback_provider == PROVIDER_DEEPSEEK:
                fb_res = await run_coro_with_timeout(
                    _call_deepseek_vision(
                        getattr(config, "deepseek_api_key", None),
                        eff_fallback_model or "deepseek-flash",
                        image_bytes,
                        prompt,
                        history=history,
                        request_capture=fb_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        stage_budget=fb_stage_budget,
                    ),
                    fb_stage_budget,
                )
            elif eff_fallback_provider == PROVIDER_OPENROUTER:
                base_layout = _coerce_request_layout(
                    request_layout,
                    history=history,
                    system_prompt=prompt,
                    runtime_context=request_context,
                )
                vision_layout = build_openrouter_vision_layout(
                    base_layout,
                    image_bytes,
                    mime_type=_guess_image_media_type(image_bytes),
                    user_instruction=effective_user_prompt,
                )
                try:
                    fb_res = await run_coro_with_timeout(
                        call_openrouter(
                            getattr(config, "openrouter_api_key", None),
                            vision_layout,
                            eff_fallback_model,
                            temperature=temperature,
                            max_output_tokens=get_provider_vision_max_tokens(PROVIDER_OPENROUTER, eff_fallback_model),
                            reasoning_effort=None,
                            timeout=fb_stage_budget,
                            operation="vision",
                            request_capture=fb_capture,
                            activity_tracker=activity_tracker,
                        ),
                        fb_stage_budget,
                    )
                except ProviderAdapterError as exc:
                    raise _wrap_provider_adapter_error(exc) from exc
            else:
                fb_res = await run_coro_with_timeout(
                    _call_openai_vision(
                        config.openai_api_key or os.getenv("OPENAI_API_KEY"),
                        eff_fallback_model or "gpt-5.6-terra",
                        image_bytes,
                        prompt,
                        history=history,
                        temperature=temperature,
                        request_context=request_context,
                        request_capture=fb_capture,
                        request_layout=request_layout,
                        activity_tracker=activity_tracker,
                        effective_user_prompt=effective_user_prompt,
                        stage_budget=fb_stage_budget,
                    ),
                    fb_stage_budget,
                )

            fb_latency = int((time.monotonic() - fb_start) * 1000)
            if request_capture is not None:
                request_capture.update(fb_capture)
            extraction = extract_service_data_details(fb_res)
            clean_fb_res = extraction.visible_text
            fb_diag = {
                "stage": "provider_fallback",
                "fallback_kind": "provider",
                **service_data_diagnostics(extraction),
            }
            await _audit_attempt(
                eff_fallback_provider,
                eff_fallback_model or "",
                "fallback",
                "success",
                fb_latency,
                fb_capture,
                fb_res,
                clean_fb_res,
                diagnostics=fb_diag,
            )

            rec_v_incident = None
            try:
                from ai_incident_manager import get_provider_account_fingerprint, record_ai_operation_success, record_ai_provider_failure
                prim_b_url = _get_kie_base_url(config) if primary_provider == "KIE" else None
                prim_cred_scope = get_provider_account_fingerprint(primary_api_key, prim_b_url)
                rec_v_incident = await record_ai_provider_failure(
                    None,
                    primary_provider,
                    last_error,
                    "vision",
                    model=primary_target_model,
                    fallback_provider=eff_fallback_provider,
                    fallback_model=eff_fallback_model,
                    fallback_succeeded=True,
                    credential_scope=prim_cred_scope,
                    attempt_started_at=prim_started_at,
                )
                fb_k = getattr(config, f"{eff_fallback_provider.lower()}_api_key", None)
                if eff_fallback_provider.lower() in ("claude", "anthropic"):
                    fb_k = getattr(config, "claude_api_key", None)
                fb_b_url = _get_kie_base_url(config) if eff_fallback_provider == "KIE" else None
                await record_ai_operation_success(
                    None,
                    eff_fallback_provider,
                    get_provider_account_fingerprint(fb_k, fb_b_url),
                    "vision",
                    eff_fallback_model,
                    attempt_started_at=fb_started_at,
                )
            except Exception as rec_err:
                logging.error("[AI Incident Manager] Failed to record vision fallback success: %s", rec_err, exc_info=True)

            if execution_context is not None and execution_context.bot is not None:
                try:
                    await send_ai_fallback_used_alert(
                        bot=execution_context.bot,
                        platform=execution_context.platform,
                        user_id=execution_context.user_id,
                        chat_id=execution_context.chat_id,
                        bot_name=execution_context.bot_name,
                        primary_provider=primary_provider,
                        primary_model=primary_target_model,
                        fallback_provider=eff_fallback_provider,
                        fallback_model=eff_fallback_model or "",
                        primary_error=last_error,
                        incident_id=rec_v_incident.id if rec_v_incident else None,
                        credential_scope=prim_cred_scope,
                        attempt_started_at=prim_started_at,
                        ai_log_ids=vision_log_ids or None,
                        request_type="vision",
                        session_maker=async_session_maker,
                    )
                except Exception as alert_err:
                    logging.error("[AI Incident Manager] Failed to send vision fallback alert: %s", alert_err, exc_info=True)

            return fb_res
        except Exception as fb_exc:
            fb_latency = int((time.monotonic() - fb_start) * 1000)
            fb_cls, _ = classify_external_error(fb_exc, provider=eff_fallback_provider)
            fb_error_saved = fb_exc
            last_error = fb_exc
            last_classification = fb_cls
            last_failed_provider = eff_fallback_provider
            last_failed_model = eff_fallback_model or ""
            fb_diag = {"stage": "provider_fallback", "fallback_kind": "provider"}
            await _audit_attempt(
                eff_fallback_provider,
                eff_fallback_model or "",
                "fallback",
                "error",
                fb_latency,
                fb_capture,
                None,
                None,
                err=fb_exc,
                classification=fb_cls,
                http_status=getattr(fb_exc, "http_status", None),
                finish_reason=getattr(fb_exc, "finish_reason", None),
                diagnostics=fb_diag,
                provider_resp_payload=getattr(fb_exc, "provider_response_payload", None),
            )
            try:
                from ai_incident_manager import get_provider_account_fingerprint, record_ai_provider_failure
                prim_b_url = _get_kie_base_url(config) if primary_provider == "KIE" else None
                prim_cred_scope = get_provider_account_fingerprint(primary_api_key, prim_b_url)
                fb_k = getattr(config, f"{eff_fallback_provider.lower()}_api_key", None)
                if eff_fallback_provider.lower() in ("claude", "anthropic"):
                    fb_k = getattr(config, "claude_api_key", None)
                fb_b_url = _get_kie_base_url(config) if eff_fallback_provider == "KIE" else None
                fb_cred_scope = get_provider_account_fingerprint(fb_k, fb_b_url)
                inc_prim = await record_ai_provider_failure(
                    None,
                    primary_provider,
                    primary_error_saved or fb_exc,
                    "vision",
                    model=primary_target_model,
                    fallback_provider=eff_fallback_provider,
                    fallback_model=eff_fallback_model,
                    fallback_succeeded=False,
                    credential_scope=prim_cred_scope,
                    enqueue_notification=False,
                    attempt_started_at=prim_started_at,
                )
                inc_fb = await record_ai_provider_failure(
                    None,
                    eff_fallback_provider,
                    fb_exc,
                    "vision",
                    model=eff_fallback_model,
                    fallback_succeeded=False,
                    credential_scope=fb_cred_scope,
                    enqueue_notification=False,
                    attempt_started_at=fb_started_at,
                )
            except Exception as rec_err:
                logging.warning("Failed to record vision fallback failure: %s", rec_err)

    if isinstance(last_error, AIServiceError):
        final_exc = last_error
    else:
        final_exc = AIServiceError(f"Не удалось выполнить анализ изображения: {last_error or 'Unknown error'}")
        if last_error is not None:
            final_exc.__cause__ = last_error
    attach_error_metadata(
        final_exc,
        classification=last_classification,
        provider=last_failed_provider,
        model=last_failed_model,
    )
    final_exc.ai_incident_recorded = True

    if execution_context is not None and execution_context.bot is not None:
        try:
            if last_classification == "output_budget_exhausted" and not fallback_attempted:
                await send_output_budget_exhausted_alert(
                    bot=execution_context.bot,
                    provider=last_failed_provider,
                    model=last_failed_model,
                    user_id=execution_context.user_id,
                    chat_id=execution_context.chat_id,
                    username=execution_context.username,
                    full_name=execution_context.full_name,
                    platform=execution_context.platform,
                    request_type="vision",
                    finish_reason=getattr(last_error, "finish_reason", None) or "length",
                    max_tokens=last_failed_budget,
                    incident_id=inc_prim.id if inc_prim else None,
                    credential_scope=prim_cred_scope,
                    attempt_started_at=prim_started_at,
                    exception=last_error,
                    session_maker=async_session_maker,
                )
            else:
                vis_cred_scope = fb_cred_scope if inc_fb else prim_cred_scope
                vis_attempt_started = fb_started_at if inc_fb else prim_started_at
                await send_terminal_ai_failure_alert(
                    bot=execution_context.bot,
                    platform=execution_context.platform,
                    user_id=execution_context.user_id,
                    chat_id=execution_context.chat_id,
                    username=execution_context.username,
                    full_name=execution_context.full_name,
                    primary_provider=primary_provider,
                    primary_model=primary_target_model,
                    fallback_provider=eff_fallback_provider if fallback_attempted else None,
                    fallback_model=eff_fallback_model if fallback_attempted else None,
                    stage="vision_orchestrator",
                    classification=last_classification or "provider_failure",
                    error_message=sanitize_vision_text(str(final_exc)),
                    exception=final_exc,
                    primary_error=primary_error_saved,
                    fallback_error=fb_error_saved if fallback_attempted else None,
                    request_type="vision",
                    attempts=provider_attempts_summary,
                    incident_id=getattr(inc_fb or inc_prim, "id", None),
                    credential_scope=vis_cred_scope,
                    attempt_started_at=vis_attempt_started,
                    session_maker=async_session_maker,
                )
            final_exc.admin_alert_handled = True
        except Exception as alert_err:
            logging.warning("Failed to send vision terminal alert: %s", alert_err)

    raise final_exc
