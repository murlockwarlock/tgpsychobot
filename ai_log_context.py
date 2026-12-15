from __future__ import annotations

import html
import json
import logging
import math
import os
import re
import sys
from collections.abc import Callable, Mapping, Set as AbstractSet
from enum import Enum
from typing import Any


AI_PLATFORM_TELEGRAM = "telegram"
AI_PLATFORM_MAX = "max"
AI_CONTEXT_LEGACY = "legacy"
AI_CONTEXT_MAIN = "main"
AI_CONTEXT_TOPIC = "topic"

_FORBIDDEN_USAGE_TRACE_KEYS = frozenset({
    "reasoning",
    "reasoning_content",
    "reasoning_details",
    "thinking",
    "thinking_content",
})


def apply_ai_log_context(
    log: Any,
    *,
    platform: str,
    topic_id: int | None,
    topic_name: str | None,
) -> None:
    normalized_topic_id = topic_id if topic_id not in (None, 0) else None
    log.platform = platform
    log.context_kind = AI_CONTEXT_TOPIC if normalized_topic_id is not None else AI_CONTEXT_MAIN
    log.topic_id = normalized_topic_id
    log.topic_name_snapshot = topic_name if normalized_topic_id is not None else None


def ai_log_context_label(log: Any) -> str:
    context_kind = getattr(log, "context_kind", None)
    if context_kind == AI_CONTEXT_MAIN:
        return "Основной диалог"
    if context_kind == AI_CONTEXT_TOPIC:
        topic_name = (getattr(log, "topic_name_snapshot", None) or "").strip()
        if topic_name:
            return f"Тема диалога — «{topic_name}»"
        topic_id = getattr(log, "topic_id", None)
        if topic_id is not None:
            return f"Тема диалога — ID {topic_id}"
    return "не зафиксирован"


def _unwrap_usage_object(value: Any, _depth: int = 0) -> Any:
    """Convert provider SDK usage objects/dicts into plain JSON-compatible primitives."""
    if _depth > 16 or value is None:
        return None
    if isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _unwrap_usage_object(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_unwrap_usage_object(item, _depth + 1) for item in value]

    if hasattr(value, "model_dump") and callable(value.model_dump):
        dumped: Any = None
        try:
            dumped = value.model_dump(exclude_unset=True)
            if isinstance(dumped, Mapping) and not dumped:
                dumped_non_none = value.model_dump(exclude_none=True)
                if isinstance(dumped_non_none, Mapping) and dumped_non_none:
                    dumped = dumped_non_none
        except TypeError:
            try:
                dumped = value.model_dump()
            except Exception:
                dumped = None
        except Exception:
            dumped = None
        if isinstance(dumped, Mapping):
            return {str(k): _unwrap_usage_object(v, _depth + 1) for k, v in dumped.items()}

    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            dumped = value.to_dict()
        except Exception:
            dumped = None
        if isinstance(dumped, Mapping):
            return {str(k): _unwrap_usage_object(v, _depth + 1) for k, v in dumped.items()}

    if type(value).__module__ == "unittest.mock":
        return None

    if hasattr(value, "__dict__"):
        combined: dict[str, Any] = {}
        for k, v in vars(value).items():
            key = str(k)
            if key.startswith("_") or key in {"model_extra", "__pydantic_extra__"}:
                continue
            if callable(v) or type(v).__module__ == "unittest.mock":
                continue
            combined[key] = _unwrap_usage_object(v, _depth + 1)
        for extra_attr in ("model_extra", "__pydantic_extra__"):
            extra = getattr(value, extra_attr, None)
            if isinstance(extra, Mapping):
                for k, v in extra.items():
                    key = str(k)
                    if key not in combined:
                        combined[key] = _unwrap_usage_object(v, _depth + 1)
        return combined

    return None


def _clean_usage_node(
    value: Any,
    *,
    sanitize_secrets: Callable[[str], str],
    sensitive_keys: AbstractSet[str],
) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            key = str(raw_key)
            if key.casefold() in _FORBIDDEN_USAGE_TRACE_KEYS:
                continue
            if key.lower().replace("-", "_") in sensitive_keys:
                cleaned[key] = "[REDACTED]"
                continue
            if isinstance(raw_val, dict):
                nested = _clean_usage_node(
                    raw_val,
                    sanitize_secrets=sanitize_secrets,
                    sensitive_keys=sensitive_keys,
                )
                if nested:
                    cleaned[key] = nested
            elif isinstance(raw_val, list):
                cleaned[key] = _clean_usage_node(
                    raw_val,
                    sanitize_secrets=sanitize_secrets,
                    sensitive_keys=sensitive_keys,
                )
            elif isinstance(raw_val, str):
                cleaned[key] = sanitize_secrets(raw_val)
            elif isinstance(raw_val, (int, float, bool)) or raw_val is None:
                cleaned[key] = raw_val
        return cleaned or None
    if isinstance(value, list):
        items: list[Any] = []
        for item in value:
            if isinstance(item, dict):
                nested = _clean_usage_node(
                    item,
                    sanitize_secrets=sanitize_secrets,
                    sensitive_keys=sensitive_keys,
                )
                if nested is not None:
                    items.append(nested)
            elif isinstance(item, list):
                items.append(
                    _clean_usage_node(
                        item,
                        sanitize_secrets=sanitize_secrets,
                        sensitive_keys=sensitive_keys,
                    )
                )
            elif isinstance(item, str):
                items.append(sanitize_secrets(item))
            elif isinstance(item, (int, float, bool)) or item is None:
                items.append(item)
        return items
    return value


def _sanitize_secret_text(text: str) -> str:
    if not text:
        return ""
    if "error_reporting" in sys.modules:
        return sys.modules["error_reporting"].sanitize_secret_values(text)
    if os.environ.get("DATABASE_URL"):
        try:
            from error_reporting import sanitize_secret_values
            return sanitize_secret_values(text)
        except Exception:
            pass
    result = str(text)
    result = re.sub(r"([?&]key=)[^&\s'\"]+", r"\1[REDACTED]", result, flags=re.IGNORECASE)
    result = re.sub(r"(Bearer\s+)[A-Za-z0-9_\-\.]{8,}", r"\1[REDACTED]", result, flags=re.IGNORECASE)
    result = re.sub(r"(sk-[A-Za-z0-9_\-]{8,})", "sk-[REDACTED]", result, flags=re.IGNORECASE)
    result = re.sub(r"(AIza[0-9A-Za-z-_]{20,})", "AIza[REDACTED]", result, flags=re.IGNORECASE)
    result = re.sub(r"(api[_-]?key[\"'\s:=]+)[A-Za-z0-9_\-]{8,}", r"\1[REDACTED]", result, flags=re.IGNORECASE)
    result = re.sub(
        r"((?:password|passwd|secret|signature(?:value)?|token|access_token|client_secret|"
        r"merchant_password|merchant_pass[12]|pass[12]|authorization|shop_id)\s*[:=]\s*[\"']?)[^\"'\s,}&]+",
        r"\1[REDACTED]",
        result,
        flags=re.IGNORECASE,
    )
    return result


def sanitize_provider_usage(usage: Any) -> dict[str, Any] | None:
    """Preserve provider usage payload while stripping hidden reasoning traces and secrets."""
    if usage is None:
        return None
    unwrapped = _unwrap_usage_object(usage)
    if not isinstance(unwrapped, dict) or not unwrapped:
        return None
    from ai_request_context import _SENSITIVE_KEY_NAMES

    cleaned = _clean_usage_node(
        unwrapped,
        sanitize_secrets=_sanitize_secret_text,
        sensitive_keys=_SENSITIVE_KEY_NAMES,
    )
    return cleaned if isinstance(cleaned, dict) and cleaned else None


_USAGE_CONTAINER_KEYS = ("usage", "usageMetadata", "usage_metadata")
_RESPONSES_TERMINAL_STATUSES = frozenset({
    "completed",
    "incomplete",
    "failed",
    "cancelled",
    "queued",
    "in_progress",
})
_REQUEST_PAYLOAD_RESPONSE_KEYS = frozenset({"http_status", "finish_reason", "usage"})


def _get_field(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _as_nonempty_str(value: Any) -> str | None:
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _first_exact_int(*values: Any) -> int | None:
    for value in values:
        parsed = _as_exact_int(value)
        if parsed is not None:
            return parsed
    return None


def _finite_nonneg_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def extract_provider_usage(response: Any) -> dict[str, Any] | None:
    """Extract and sanitize usage/usageMetadata from a provider response object or mapping."""
    if response is None:
        return None
    for key in _USAGE_CONTAINER_KEYS:
        raw_usage = _get_field(response, key)
        if raw_usage is not None:
            cleaned = sanitize_provider_usage(raw_usage)
            if cleaned is not None:
                return cleaned
    if not isinstance(response, Mapping):
        for extra_attr in ("model_extra", "__pydantic_extra__"):
            extra = getattr(response, extra_attr, None)
            if isinstance(extra, Mapping):
                for key in _USAGE_CONTAINER_KEYS:
                    if key in extra and extra.get(key) is not None:
                        cleaned = sanitize_provider_usage(extra.get(key))
                        if cleaned is not None:
                            return cleaned
    return None


def extract_provider_finish_reason(response: Any) -> str | None:
    """Extract a provider's finish_reason or native equivalent without fabricating values."""
    if response is None:
        return None

    choices = _get_field(response, "choices")
    if isinstance(choices, (list, tuple)) and choices:
        reason = _as_nonempty_str(_get_field(choices[0], "finish_reason"))
        if reason is not None:
            return reason

    stop_reason = _as_nonempty_str(_get_field(response, "stop_reason"))
    if stop_reason is not None:
        return stop_reason

    candidates = _get_field(response, "candidates")
    if isinstance(candidates, (list, tuple)) and candidates:
        cand = candidates[0]
        reason = _as_nonempty_str(_get_field(cand, "finishReason")) or _as_nonempty_str(
            _get_field(cand, "finish_reason")
        )
        if reason is not None:
            return reason

    prompt_feedback = _get_field(response, "promptFeedback")
    if prompt_feedback is None:
        prompt_feedback = _get_field(response, "prompt_feedback")
    if prompt_feedback is not None:
        block_reason = _as_nonempty_str(_get_field(prompt_feedback, "blockReason")) or _as_nonempty_str(
            _get_field(prompt_feedback, "block_reason")
        )
        if block_reason is not None:
            return block_reason

    status = _as_nonempty_str(_get_field(response, "status"))
    if status is not None:
        normalized_status = status.lower()
        if normalized_status == "incomplete":
            incomplete_details = _get_field(response, "incomplete_details")
            inc_reason = _as_nonempty_str(_get_field(incomplete_details, "reason"))
            if inc_reason is not None:
                return inc_reason
            return "incomplete"
        if normalized_status in _RESPONSES_TERMINAL_STATUSES:
            return normalized_status

    return None


def capture_provider_response_metadata(
    request_capture: dict[str, Any] | None,
    response: Any = None,
    *,
    http_status: int | None = None,
    finish_reason: Any = None,
    usage: Any = None,
) -> dict[str, Any]:
    """Normalize and record http_status, finish_reason, and usage onto request_capture."""
    resolved_finish = _as_nonempty_str(finish_reason)
    if resolved_finish is None and response is not None:
        resolved_finish = extract_provider_finish_reason(response)

    resolved_usage = sanitize_provider_usage(usage) if usage is not None else None
    if resolved_usage is None and response is not None:
        resolved_usage = extract_provider_usage(response)

    if isinstance(request_capture, dict):
        if http_status is not None:
            request_capture["http_status"] = http_status
        if resolved_finish is not None:
            request_capture["finish_reason"] = resolved_finish
        if resolved_usage is not None:
            request_capture["usage"] = resolved_usage

    return {
        "http_status": http_status,
        "finish_reason": resolved_finish,
        "usage": resolved_usage,
    }


def _as_exact_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def extract_usage_token_counts(usage: Mapping[str, Any] | None) -> dict[str, int | None]:
    """Extract canonical token counters from a provider usage dict without fabricating zeros."""
    if not isinstance(usage, Mapping):
        return {
            "prompt_tokens": None,
            "cached_tokens": None,
            "completion_tokens": None,
            "reasoning_tokens": None,
        }
    prompt_details = usage.get("prompt_tokens_details")
    input_details = usage.get("input_tokens_details")
    completion_details = usage.get("completion_tokens_details")
    output_details = usage.get("output_tokens_details")

    prompt_tokens = _first_exact_int(
        usage.get("prompt_tokens"),
        usage.get("input_tokens"),
        usage.get("promptTokenCount"),
        usage.get("prompt_token_count"),
    )
    cached_tokens = _first_exact_int(
        prompt_details.get("cached_tokens") if isinstance(prompt_details, Mapping) else None,
        input_details.get("cached_tokens") if isinstance(input_details, Mapping) else None,
        usage.get("prompt_cache_hit_tokens"),
        usage.get("cache_read_input_tokens"),
        usage.get("cachedContentTokenCount"),
        usage.get("cached_content_token_count"),
        usage.get("cached_tokens"),
    )
    completion_tokens = _first_exact_int(
        usage.get("completion_tokens"),
        usage.get("output_tokens"),
        usage.get("candidatesTokenCount"),
        usage.get("candidates_token_count"),
    )
    reasoning_tokens = _first_exact_int(
        completion_details.get("reasoning_tokens") if isinstance(completion_details, Mapping) else None,
        output_details.get("reasoning_tokens") if isinstance(output_details, Mapping) else None,
        usage.get("reasoning_tokens"),
        usage.get("thoughtsTokenCount"),
        usage.get("thoughts_token_count"),
    )
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def is_waiting_for_retry_backoff(request_capture: Mapping[str, Any] | None) -> bool:
    """Return True when paused between a recorded retry attempt and the next HTTP attempt."""
    if not isinstance(request_capture, Mapping):
        return False
    if not request_capture.get("_retry_wait_pending"):
        return False
    retry_records = request_capture.get("_retry_attempts")
    if not isinstance(retry_records, list) or not retry_records:
        return False
    if request_capture.get("_current_attempt_started_at") is not None:
        return False
    if request_capture.get("_final_attempt_latency_ms") is not None:
        return False
    return True


def _sum_retry_latencies_ms(retry_records: list[Any]) -> int:
    return sum(
        int(rec["latency_ms"])
        for rec in retry_records
        if isinstance(rec, Mapping)
        and isinstance(rec.get("latency_ms"), (int, float))
        and not isinstance(rec.get("latency_ms"), bool)
    )


def build_retry_backoff_abort_diagnostics(
    request_capture: Mapping[str, Any] | None,
    *,
    total_latency_ms: int | None = None,
    finished_at_monotonic: float | None = None,
    error_meta: Mapping[str, Any] | None = None,
    error_type: str | None = None,
    error_classification: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any] | None:
    """Build diagnostics explaining that a scheduled retry never started due to abort/timeout."""
    if not is_waiting_for_retry_backoff(request_capture):
        return None
    assert isinstance(request_capture, Mapping)
    retry_records = request_capture.get("_retry_attempts") or []

    backoff_wait_ms: int | None = None
    wait_started_at = _finite_nonneg_number(request_capture.get("_retry_wait_started_at"))
    finished_at = _finite_nonneg_number(finished_at_monotonic)
    if wait_started_at is not None and finished_at is not None:
        backoff_wait_ms = max(0, int((finished_at - wait_started_at) * 1000))
    elif total_latency_ms is not None:
        backoff_wait_ms = max(0, int(total_latency_ms) - _sum_retry_latencies_ms(retry_records))

    planned_delay_ms = _as_exact_int(request_capture.get("_retry_wait_delay_ms"))
    eff_type = error_type or (error_meta.get("error_type") if isinstance(error_meta, Mapping) else None)
    eff_cls = error_classification or (
        error_meta.get("error_classification") if isinstance(error_meta, Mapping) else None
    )
    eff_msg = error_message or (error_meta.get("error_message") if isinstance(error_meta, Mapping) else None)

    diag: dict[str, Any] = {
        "will_retry": False,
        "retry_scheduled": True,
        "retry_not_started": True,
        "retry_aborted_during_backoff": True,
    }
    if backoff_wait_ms is not None:
        diag["retry_backoff_wait_ms"] = backoff_wait_ms
    if planned_delay_ms is not None:
        diag["retry_planned_delay_ms"] = planned_delay_ms
    if total_latency_ms is not None:
        diag["overall_latency_ms"] = max(0, int(total_latency_ms))
    if eff_type is not None:
        diag["overall_error_type"] = str(eff_type)
    if eff_cls is not None:
        diag["overall_error_classification"] = str(eff_cls)
    if eff_msg:
        diag["overall_error_message"] = _sanitize_secret_text(str(eff_msg))
    return diag


def extract_attempt_response_metadata(
    request_capture: Mapping[str, Any] | None,
    *,
    error: Exception | None = None,
    error_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve finish_reason, http_status, and usage from error metadata and request_capture."""
    allow_capture = isinstance(request_capture, Mapping) and not is_waiting_for_retry_backoff(request_capture)

    finish_reason = error_meta.get("finish_reason") if isinstance(error_meta, Mapping) else None
    if finish_reason is None and error is not None:
        finish_reason = _as_nonempty_str(getattr(error, "finish_reason", None))
    if finish_reason is None and error is not None:
        body = getattr(error, "body", None)
        if body is None and getattr(error, "__cause__", None) is not None:
            body = getattr(error.__cause__, "body", None)
        if isinstance(body, Mapping):
            finish_reason = extract_provider_finish_reason(body)
    if finish_reason is None and allow_capture:
        assert isinstance(request_capture, Mapping)
        finish_reason = _as_nonempty_str(request_capture.get("finish_reason"))

    http_status = error_meta.get("http_status") if isinstance(error_meta, Mapping) else None
    if http_status is None and error is not None:
        http_status = _first_exact_int(getattr(error, "http_status", None), getattr(error, "status_code", None))
    if http_status is None and allow_capture:
        assert isinstance(request_capture, Mapping)
        http_status = _as_exact_int(request_capture.get("http_status"))

    usage = getattr(error, "usage", None) if error is not None else None
    if usage is None and error is not None:
        body = getattr(error, "body", None)
        if body is None and getattr(error, "__cause__", None) is not None:
            body = getattr(error.__cause__, "body", None)
        if isinstance(body, Mapping):
            usage = extract_provider_usage(body)
    if usage is None and allow_capture:
        assert isinstance(request_capture, Mapping)
        usage = request_capture.get("usage")
    if usage is None and isinstance(error_meta, Mapping):
        diag = error_meta.get("diagnostics")
        if isinstance(diag, Mapping):
            usage = diag.get("usage")

    return {
        "finish_reason": finish_reason,
        "http_status": http_status,
        "usage": sanitize_provider_usage(usage),
    }


def resolve_final_attempt_latency_ms(
    request_capture: Mapping[str, Any] | None,
    total_latency_ms: int | None,
    *,
    finished_at_monotonic: float | None = None,
) -> int | None:
    """Return the duration of the final attempt alone when internal retries occurred.

    Returns ``None`` if execution stopped while waiting in retry backoff before
    the next HTTP attempt started, so wait time is never misreported as attempt latency.
    """
    if not isinstance(request_capture, Mapping):
        return total_latency_ms
    retry_records = request_capture.get("_retry_attempts")
    if not isinstance(retry_records, list) or not retry_records:
        return total_latency_ms
    if is_waiting_for_retry_backoff(request_capture):
        return None

    final_ms = _finite_nonneg_number(request_capture.get("_final_attempt_latency_ms"))
    if final_ms is not None:
        return max(0, int(final_ms))

    started_at = _finite_nonneg_number(request_capture.get("_current_attempt_started_at"))
    finished_at = _finite_nonneg_number(finished_at_monotonic)
    if started_at is not None and finished_at is not None:
        return max(0, int((finished_at - started_at) * 1000))

    if total_latency_ms is None:
        return None
    return max(0, int(total_latency_ms) - _sum_retry_latencies_ms(retry_records))


def merge_http_attempt_diagnostics(diagnostics: Any, *, http_attempt: int | None) -> Any:
    """Annotate diagnostics with the 1-based HTTP attempt index when retries occurred."""
    if http_attempt is None or http_attempt <= 1:
        return diagnostics
    if diagnostics is None:
        return {"http_attempt": http_attempt}
    if isinstance(diagnostics, Mapping):
        merged = dict(diagnostics)
        merged["http_attempt"] = http_attempt
        return merged
    if hasattr(diagnostics, "__dict__"):
        merged = {k: v for k, v in vars(diagnostics).items() if not str(k).startswith("_")}
        merged["http_attempt"] = http_attempt
        return merged
    return {"repr": str(diagnostics), "http_attempt": http_attempt}


async def record_retry_attempt_logs(
    session: Any,
    *,
    request_capture: Mapping[str, Any] | None,
    attempt_no_start: int,
    attempt_role: str,
    user_id: int | None,
    platform: str,
    dialogue_id: int | None = None,
    topic_id: int | None = None,
    topic_name: str | None = None,
    request_type: str = "chat",
    provider: str,
    model: str,
    prompt_summary: str | None = None,
    request_group_id: str | None = None,
    sanitize_capture_fn: Callable[[Any], Any] | None = None,
    extra_diagnostics: Mapping[str, Any] | None = None,
    last_attempt_diagnostics: Mapping[str, Any] | None = None,
) -> tuple[list[int], int]:
    """Persist intermediate failed HTTP retry attempts captured by a provider adapter."""
    if not isinstance(request_capture, Mapping):
        return [], attempt_no_start
    retry_records = request_capture.get("_retry_attempts")
    if not isinstance(retry_records, list) or not retry_records:
        return [], attempt_no_start

    valid_records = [rec for rec in retry_records if isinstance(rec, Mapping)]
    if not valid_records:
        return [], attempt_no_start

    recorded_ids: list[int] = []
    attempt_no = attempt_no_start
    last_idx = len(valid_records) - 1
    for idx, rec in enumerate(valid_records):
        rec_capture = rec.get("request_capture")
        if sanitize_capture_fn is not None and rec_capture is not None:
            rec_capture = sanitize_capture_fn(rec_capture)
        rec_diag = rec.get("diagnostics")
        if isinstance(rec_diag, Mapping):
            rec_diag = dict(rec_diag)
        elif rec_diag is None and (extra_diagnostics or (last_attempt_diagnostics and idx == last_idx)):
            rec_diag = {}
        if isinstance(rec_diag, dict) and extra_diagnostics:
            for k, v in extra_diagnostics.items():
                rec_diag.setdefault(k, v)
        if isinstance(rec_diag, dict) and last_attempt_diagnostics and idx == last_idx:
            rec_diag.update(last_attempt_diagnostics)
        log_id = await record_ai_attempt_log(
            session,
            user_id=user_id,
            platform=platform,
            dialogue_id=dialogue_id,
            topic_id=topic_id,
            topic_name=topic_name,
            request_type=request_type,
            provider=provider,
            model=model,
            prompt_summary=prompt_summary,
            request_capture=rec_capture,
            raw_response="",
            clean_text=None,
            latency_ms=rec.get("latency_ms"),
            status="error",
            request_group_id=request_group_id,
            attempt_no=attempt_no,
            attempt_role=attempt_role,
            error_type=rec.get("error_type"),
            error_message=rec.get("error_message"),
            error_classification=rec.get("error_classification"),
            http_status=rec.get("http_status"),
            finish_reason=rec.get("finish_reason"),
            usage=rec.get("usage"),
            diagnostics=rec_diag,
            provider_response_payload=rec.get("provider_response_payload"),
        )
        if log_id is not None:
            recorded_ids.append(log_id)
        attempt_no += 1
    return recorded_ids, attempt_no


async def record_ai_attempt_log(
    session: Any,
    *,
    user_id: int | None,
    platform: str,
    dialogue_id: int | None = None,
    topic_id: int | None = None,
    topic_name: str | None = None,
    request_type: str = "chat",
    provider: str,
    model: str,
    prompt_summary: str | None = None,
    request_capture: dict | None = None,
    raw_response: str | None = None,
    clean_text: str | None = None,
    latency_ms: int | None = None,
    status: str = "success",  # "success" | "error"
    request_group_id: str | None = None,
    attempt_no: int = 1,
    attempt_role: str = "primary",  # "primary" | "fallback"
    error_type: str | None = None,
    error_message: str | None = None,
    error_classification: str | None = None,
    http_status: int | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
    diagnostics: Any = None,
    provider_response_payload: str | None = None,
) -> int | None:
    """Safely record an individual AI provider attempt (success or error) in AILog.

    This function is strictly best-effort: failure to persist will log an error
    and rollback without raising or breaking the conversational flow.
    """
    from database import AILog
    from error_reporting import sanitize_secret_values

    log = logging.getLogger("ai_log")

    payload_str: str | None = None
    if request_capture:
        public_capture = (
            {
                k: v
                for k, v in request_capture.items()
                if not str(k).startswith("_") and str(k) not in _REQUEST_PAYLOAD_RESPONSE_KEYS
            }
            if isinstance(request_capture, Mapping)
            else request_capture
        )
        if public_capture:
            try:
                raw_capture_json = json.dumps(public_capture, ensure_ascii=False, indent=2, default=str)
                payload_str = sanitize_secret_values(raw_capture_json)
            except Exception:
                payload_str = sanitize_secret_values(str(public_capture))

    resp_str: str | None = None
    if provider_response_payload is not None:
        resp_str = sanitize_secret_values(str(provider_response_payload))

    err_msg_str: str | None = None
    if error_message is not None:
        err_msg_str = sanitize_secret_values(str(error_message))

    diag_str: str | None = None
    if diagnostics is not None:
        try:
            if hasattr(diagnostics, "__dict__"):
                diag_data = {k: v for k, v in diagnostics.__dict__.items() if not k.startswith("_")}
            elif isinstance(diagnostics, dict):
                diag_data = diagnostics
            else:
                diag_data = {"repr": str(diagnostics)}
            diag_str = sanitize_secret_values(json.dumps(diag_data, ensure_ascii=False, default=str))
        except Exception:
            diag_str = sanitize_secret_values(str(diagnostics))

    if isinstance(error_classification, (tuple, list)):
        error_classification = str(error_classification[0]) if error_classification else None
    elif error_classification is not None and not isinstance(error_classification, str):
        error_classification = str(error_classification)

    if finish_reason is not None:
        if not isinstance(finish_reason, str):
            finish_reason = str(finish_reason)
        finish_reason = sanitize_secret_values(finish_reason)

    raw_usage = usage
    if raw_usage is None and isinstance(request_capture, Mapping) and not is_waiting_for_retry_backoff(request_capture):
        raw_usage = request_capture.get("usage")
    if raw_usage is None and isinstance(diagnostics, Mapping):
        raw_usage = diagnostics.get("usage")
    elif raw_usage is None and hasattr(diagnostics, "__dict__"):
        raw_usage = getattr(diagnostics, "usage", None)
    clean_usage = sanitize_provider_usage(raw_usage)
    token_counts = extract_usage_token_counts(clean_usage)
    usage_str: str | None = None
    if clean_usage is not None:
        usage_str = sanitize_secret_values(json.dumps(clean_usage, ensure_ascii=False, default=str))

    req_type_norm = (request_type or "chat").strip().lower()
    if req_type_norm == "vision":
        from vision_reliability import sanitize_vision_text
        if payload_str:
            payload_str = sanitize_vision_text(payload_str)
        if resp_str:
            resp_str = sanitize_vision_text(resp_str)
        if err_msg_str:
            err_msg_str = sanitize_vision_text(err_msg_str)
        if diag_str:
            diag_str = sanitize_vision_text(diag_str)
        if usage_str:
            usage_str = sanitize_vision_text(usage_str)
        if raw_response:
            raw_response = sanitize_vision_text(raw_response)
        if clean_text:
            clean_text = sanitize_vision_text(clean_text)

    ai_log = AILog(
        user_id=user_id,
        request_type=(request_type or "chat").strip().lower(),
        provider=provider,
        model=model,
        prompt_summary=prompt_summary if prompt_summary else None,
        request_payload=payload_str,
        raw_response=raw_response or "",
        clean_text=clean_text,
        latency_ms=latency_ms,
        status=status,
        request_group_id=request_group_id,
        attempt_no=attempt_no,
        attempt_role=attempt_role,
        dialogue_id=dialogue_id,
        error_type=error_type,
        error_message=err_msg_str,
        error_classification=error_classification,
        http_status=http_status,
        finish_reason=finish_reason,
        prompt_tokens=token_counts["prompt_tokens"],
        cached_tokens=token_counts["cached_tokens"],
        completion_tokens=token_counts["completion_tokens"],
        reasoning_tokens=token_counts["reasoning_tokens"],
        usage_json=usage_str,
        diagnostics_json=diag_str,
        provider_response_payload=resp_str,
    )
    apply_ai_log_context(
        ai_log,
        platform=platform,
        topic_id=topic_id,
        topic_name=topic_name,
    )

    try:
        session.add(ai_log)
        await session.commit()
        return ai_log.id
    except Exception as exc:
        try:
            if hasattr(session, "rollback"):
                await session.rollback()
        except Exception:
            pass
        log.error("Failed to persist AI attempt log (best-effort): %s", exc, exc_info=True)
        return None


def parse_ai_log_usage(log_entry: Any) -> dict[str, Any] | None:
    """Safely parse and sanitize ``AILog.usage_json`` for display and export."""
    raw = getattr(log_entry, "usage_json", None)
    if not raw or not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    return sanitize_provider_usage(parsed)


def ai_log_usage_manifest_fields(log_entry: Any) -> dict[str, Any]:
    """Return canonical finish_reason and usage fields for ZIP export manifest entries."""
    raw_finish = getattr(log_entry, "finish_reason", None)
    finish_reason = _sanitize_secret_text(str(raw_finish)) if raw_finish is not None else None
    return {
        "finish_reason": finish_reason,
        "prompt_tokens": getattr(log_entry, "prompt_tokens", None),
        "cached_tokens": getattr(log_entry, "cached_tokens", None),
        "completion_tokens": getattr(log_entry, "completion_tokens", None),
        "reasoning_tokens": getattr(log_entry, "reasoning_tokens", None),
        "usage": parse_ai_log_usage(log_entry),
    }


def _safe_truncate_escaped(raw_text: str, max_escaped_len: int, truncation_suffix: str = "...") -> str:
    escaped_full = html.escape(raw_text)
    if len(escaped_full) <= max_escaped_len:
        return escaped_full
    budget = max(0, max_escaped_len - len(truncation_suffix))
    if budget == 0:
        return truncation_suffix[:max_escaped_len]
    low = 0
    high = min(len(raw_text), budget)
    best_k = 0
    while low <= high:
        mid = (low + high) // 2
        if len(html.escape(raw_text[:mid])) <= budget:
            best_k = mid
            low = mid + 1
        else:
            high = mid - 1
    return html.escape(raw_text[:best_k]) + truncation_suffix


def format_ai_log_usage_html_lines(log_entry: Any, *, max_usage_preview: int = 300) -> str:
    """Render bounded, HTML-escaped finish_reason and usage lines for admin detail views."""
    fields = ai_log_usage_manifest_fields(log_entry)
    raw_finish = fields["finish_reason"]
    finish_str = (
        _safe_truncate_escaped(raw_finish, 60, "…")
        if raw_finish is not None and raw_finish.strip()
        else "не зафиксирован"
    )
    p_tok = fields["prompt_tokens"]
    c_tok = fields["cached_tokens"]
    comp_tok = fields["completion_tokens"]
    r_tok = fields["reasoning_tokens"]
    usage_dict = fields["usage"]

    if all(v is None for v in (p_tok, c_tok, comp_tok, r_tok)) and usage_dict is None:
        tokens_line = "📊 <b>Токены:</b> <code>не зафиксировано</code>"
    else:
        def _fmt(val: Any) -> str:
            return str(val) if val is not None else "—"

        tokens_line = (
            "📊 <b>Токены:</b> "
            f"<code>prompt: {_fmt(p_tok)} | cached: {_fmt(c_tok)} | "
            f"completion: {_fmt(comp_tok)} | reasoning: {_fmt(r_tok)}</code>"
        )

    lines = [
        f"🏁 <b>Finish reason:</b> <code>{finish_str}</code>",
        tokens_line,
    ]
    if usage_dict is not None:
        usage_compact = json.dumps(usage_dict, ensure_ascii=False)
        usage_preview = _safe_truncate_escaped(usage_compact, max_usage_preview, "...")
        lines.append(f"📦 <b>Usage:</b> <code>{usage_preview}</code>")
    return "\n".join(lines) + "\n"


def build_ai_attempt_txt_file(log_entry: Any) -> str:
    """Format full, downloadable raw diagnostic log file matching Section 10 specification."""
    status = (getattr(log_entry, "status", None) or "success").upper()
    req_group = getattr(log_entry, "request_group_id", None) or "не зафиксирован"
    attempt = getattr(log_entry, "attempt_no", None) or 1
    role = (getattr(log_entry, "attempt_role", None) or "primary").upper()

    created_at = getattr(log_entry, "created_at", None)
    ts_str = str(created_at) if created_at else "не зафиксирован"

    platform = getattr(log_entry, "platform", None) or "не зафиксирована"
    user_id = getattr(log_entry, "user_id", None)

    try:
        from max_messenger_bot.identity import is_max_user_id, raw_max_user_id
        if platform.lower() == "max" and user_id is not None and is_max_user_id(user_id):
            disp_user_id = str(raw_max_user_id(user_id))
        else:
            disp_user_id = str(user_id) if user_id is not None else "не указан"
    except Exception:
        disp_user_id = str(user_id) if user_id is not None else "не указан"

    dialogue_id = getattr(log_entry, "dialogue_id", None) or "не зафиксирован"
    topic_str = ai_log_context_label(log_entry)

    provider = getattr(log_entry, "provider", None) or "не указан"
    model = getattr(log_entry, "model", None) or "не указан"
    lat = getattr(log_entry, "latency_ms", None)
    lat_str = f"{lat} ms ({lat / 1000:.2f} сек)" if lat is not None else "не измерялось"

    http_status = getattr(log_entry, "http_status", None)
    http_str = str(http_status) if http_status is not None else "не зафиксирован"

    error_type = getattr(log_entry, "error_type", None) or "не зафиксировано"
    error_cls = getattr(log_entry, "error_classification", None) or "не зафиксировано"
    error_msg = getattr(log_entry, "error_message", None) or "не зафиксировано"
    diagnostics = getattr(log_entry, "diagnostics_json", None) or "не зафиксировано"
    usage_fields = ai_log_usage_manifest_fields(log_entry)
    finish_reason = usage_fields["finish_reason"] or "не зафиксирован"

    def _fmt_tok(val: Any) -> str:
        return str(val) if val is not None else "не зафиксировано"

    prompt_tokens_str = _fmt_tok(usage_fields["prompt_tokens"])
    cached_tokens_str = _fmt_tok(usage_fields["cached_tokens"])
    completion_tokens_str = _fmt_tok(usage_fields["completion_tokens"])
    reasoning_tokens_str = _fmt_tok(usage_fields["reasoning_tokens"])
    usage_dict = usage_fields["usage"]
    if (
        usage_dict is None
        and usage_fields["prompt_tokens"] is None
        and usage_fields["cached_tokens"] is None
        and usage_fields["completion_tokens"] is None
        and usage_fields["reasoning_tokens"] is None
    ):
        usage_block = "Usage: не зафиксировано\n"
    else:
        usage_str = json.dumps(usage_dict, ensure_ascii=False) if usage_dict is not None else "не зафиксировано"
        usage_block = (
            f"Prompt Tokens: {prompt_tokens_str}\n"
            f"Cached Tokens: {cached_tokens_str}\n"
            f"Completion Tokens: {completion_tokens_str}\n"
            f"Reasoning Tokens: {reasoning_tokens_str}\n"
            f"Usage JSON: {usage_str}\n"
        )

    request_payload = getattr(log_entry, "request_payload", None) or "<none>"
    raw_provider_resp = (
        getattr(log_entry, "provider_response_payload", None)
        or getattr(log_entry, "raw_response", None)
        or "<none>"
    )

    if status == "ERROR":
        app_error = f"{error_type}: {error_msg}"
        clean_text = getattr(log_entry, "clean_text", None) or "не зафиксирован"
    else:
        app_error = "не зафиксировано"
        clean_text = getattr(log_entry, "clean_text", None) or getattr(log_entry, "raw_response", None) or "не зафиксирован"

    req_payload_content = (
        request_payload
        if (request_payload and request_payload.strip() and request_payload != "<none>")
        else "не зафиксирован"
    )

    return (
        f"========================================\n"
        f"AI LOG RECORD #{getattr(log_entry, 'id', 0)}\n"
        f"========================================\n\n"
        f"Status: {status}\n"
        f"Request Group: {req_group}\n"
        f"Attempt: {attempt} ({role})\n"
        f"Platform: {platform}\n"
        f"User ID: {disp_user_id}\n"
        f"Timestamp: {ts_str}\n"
        f"Dialogue: {dialogue_id}\n"
        f"Topic: {topic_str}\n\n"
        f"Provider: {provider}\n"
        f"Model: {model}\n"
        f"Latency: {lat_str}\n\n"
        f"HTTP Status: {http_str}\n"
        f"Error Type: {error_type}\n"
        f"Error Classification: {error_cls}\n"
        f"Error Message: {error_msg}\n"
        f"Diagnostics: {diagnostics}\n"
        f"Finish Reason: {finish_reason}\n"
        f"{usage_block}\n"
        f"========================================\n"
        f"📤 [1] FULL REQUEST PAYLOAD:\n"
        f"----------------------------------------\n"
        f"{req_payload_content}\n\n"
        f"========================================\n"
        f"🤖 [2] RAW RESPONSE FROM LLM:\n"
        f"----------------------------------------\n"
        f"{raw_provider_resp}\n\n"
        f"========================================\n"
        f"🚨 [3] APPLICATION ERROR:\n"
        f"----------------------------------------\n"
        f"{app_error}\n\n"
        f"========================================\n"
        f"💬 [3] CLEAN TEXT SENT TO USER:\n"
        f"----------------------------------------\n"
        f"{clean_text}\n"
    )
