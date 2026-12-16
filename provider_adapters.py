from __future__ import annotations

import asyncio
import base64
import copy
import json
import logging
import math
import mimetypes
import os
import random
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable
from urllib.parse import urlencode, urlsplit, urlunsplit

import httpx

from ai_request_context import AIRequestLayout, _capture_ai_request, build_openai_chat_messages
from ai_retry_policy import is_truncated_finish_reason
from provider_models import (
    CLAUDE_NONSTREAMING_MAX_TOKENS,
    DEEPGRAM_DEFAULT_MODEL,
    DEEPGRAM_TRANSCRIPTION_MODELS,
    OPENROUTER_MODEL_SPECS,
    openrouter_endpoint_is_active,
    openrouter_endpoint_supports_contract,
    openrouter_reasoning_payload,
    openrouter_request_contracts,
    openrouter_required_parameters,
    PERPLEXITY_MODES,
    PERPLEXITY_STATIC_DIRECT_MODELS,
    is_perplexity_preset,
)


log = logging.getLogger(__name__)


def _parse_anthropic_max_tokens(payload: Mapping[str, Any]) -> int:
    raw = payload.get("max_tokens")
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def anthropic_capture_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the wire-accurate Anthropic request payload for logging (includes stream=True when streamed)."""
    if _parse_anthropic_max_tokens(payload) > CLAUDE_NONSTREAMING_MAX_TOKENS:
        return {**payload, "stream": True}
    return payload


def _safe_anthropic_error_payload(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        err_obj = body.get("error") if isinstance(body.get("error"), Mapping) else body
        safe_env: dict[str, Any] = {}
        for key in ("type", "message", "code"):
            if err_obj.get(key) is not None:
                safe_env[key] = err_obj[key]
        if body.get("request_id") is not None:
            safe_env["request_id"] = body["request_id"]
        envelope: dict[str, Any] = {"type": "error"}
        if safe_env:
            envelope["error"] = safe_env
        return json.dumps(envelope, ensure_ascii=False, default=str)
    msg = str(body if body is not None else exc)[:500]
    return json.dumps({"type": "error", "error": {"message": msg}}, ensure_ascii=False)


async def send_anthropic_message(client: Any, payload: dict[str, Any]) -> Any:
    """Send an Anthropic Messages request, using SSE streaming above the documented 21,333-token non-streaming limit."""
    if _parse_anthropic_max_tokens(payload) > CLAUDE_NONSTREAMING_MAX_TOKENS:
        stream_payload = {k: v for k, v in payload.items() if k != "stream"}
        try:
            async with client.messages.stream(**stream_payload) as stream:
                message = await stream.get_final_message()
        except AssertionError:
            raise ProviderAdapterError(
                "Anthropic SSE stream ended before receiving a message",
                status=200,
                category="empty_response",
            ) from None
        except Exception as exc:
            if type(exc).__name__ == "APIStatusError" or (hasattr(exc, "body") and hasattr(exc, "response")):
                try:
                    exc.provider_response_payload = _safe_anthropic_error_payload(exc)
                except Exception:
                    pass
            raise
        if getattr(message, "type", None) == "message" and getattr(message, "stop_reason", None) is None:
            raise ProviderAdapterError(
                "Anthropic SSE stream closed before message completion (missing stop_reason)",
                status=200,
                category="empty_response",
            )
        return message
    return await client.messages.create(**payload)


async def close_async_client(client: Any) -> None:
    """Close an async SDK client without failing on minimal synchronous test stubs."""
    if client is None:
        return
    close_fn = getattr(client, "close", None)
    if callable(close_fn):
        result = close_fn()
        if asyncio.iscoroutine(result):
            await result


def extract_anthropic_message_text(message: Any) -> str:
    """Extract visible text blocks from an Anthropic Message, skipping non-text blocks such as thinking/tool_use."""
    blocks = getattr(message, "content", None)
    if not blocks:
        return ""
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, Mapping):
            block_type = block.get("type")
            text = block.get("text")
        else:
            block_type = getattr(block, "type", None)
            text = getattr(block, "text", None)
        if isinstance(block_type, str) and block_type != "text":
            continue
        if isinstance(text, str) and text:
            parts.append(text)
    return "\n".join(parts)


def extract_gemini_candidate_text(candidates: Any) -> tuple[bool, str]:
    """Extract visible text from the first Gemini candidate, skipping documented `thought: true` parts.

    Returns `(has_parts, visible_text)` so callers can distinguish malformed payloads from empty text.
    """
    if not isinstance(candidates, list) or not candidates:
        return False, ""
    first = candidates[0]
    if not isinstance(first, Mapping):
        return False, ""
    content = first.get("content")
    if not isinstance(content, Mapping):
        return False, ""
    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        return False, ""
    visible = "".join(
        part["text"]
        for part in parts
        if isinstance(part, Mapping) and isinstance(part.get("text"), str) and not part.get("thought")
    )
    return True, visible


def redact_gemini_thought_parts(payload: Any) -> Any:
    """Return a copy of a Gemini payload with documented `thought: true` part text removed."""
    if not isinstance(payload, Mapping):
        return payload
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return payload
    cleaned_candidates = []
    changed = False
    for cand in candidates:
        if not isinstance(cand, Mapping):
            cleaned_candidates.append(cand)
            continue
        content = cand.get("content")
        parts = content.get("parts") if isinstance(content, Mapping) else None
        if not isinstance(parts, list) or not any(isinstance(p, Mapping) and p.get("thought") for p in parts):
            cleaned_candidates.append(cand)
            continue
        changed = True
        new_cand = dict(cand)
        new_content = dict(content)
        new_content["parts"] = [
            {k: v for k, v in p.items() if k != "text"}
            if isinstance(p, Mapping) and p.get("thought")
            else p
            for p in parts
        ]
        new_cand["content"] = new_content
        cleaned_candidates.append(new_cand)
    if not changed:
        return payload
    cleaned = dict(payload)
    cleaned["candidates"] = cleaned_candidates
    return cleaned


def build_safe_openai_compat_response_payload(
    response: Any,
    *,
    finish_reason: str | None,
    usage: Any,
    visible_text: str | None = None,
) -> str:
    """Serialize allowlisted OpenAI-compatible metadata without leaking hidden reasoning/thought fields."""
    resp_id = response.get("id") if isinstance(response, Mapping) else getattr(response, "id", None)
    resp_model = response.get("model") if isinstance(response, Mapping) else getattr(response, "model", None)
    choice: dict[str, Any] = {}
    if finish_reason is not None:
        choice["finish_reason"] = finish_reason
    if isinstance(visible_text, str) and visible_text:
        choice["message"] = {"content": visible_text}
    payload: dict[str, Any] = {
        "id": resp_id if isinstance(resp_id, str) else None,
        "model": resp_model if isinstance(resp_model, str) else None,
        "choices": [choice] if choice else [],
        "usage": usage,
    }
    return json.dumps(payload, ensure_ascii=False, default=str)


def build_safe_deepseek_response_payload(
    response: Any,
    *,
    finish_reason: str | None,
    usage: Any,
) -> str:
    """Serialize DeepSeek failure metadata without leaking hidden `reasoning_content`."""
    return build_safe_openai_compat_response_payload(
        response,
        finish_reason=finish_reason,
        usage=usage,
    )


@dataclass(frozen=True)
class ProviderNetworkRoute:
    proxy_url: str | None
    proxy_source: str
    is_proxied: bool


def redact_proxy_url(url: str | None) -> str | None:
    if not url:
        return None
    try:
        parts = urlsplit(url)
        if parts.username or parts.password:
            hostname = parts.hostname or ""
            port = f":{parts.port}" if parts.port else ""
            netloc = f"***:***@{hostname}{port}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
        return url
    except Exception:
        return "<redacted_proxy_url>"


def resolve_provider_network_route(provider: str) -> ProviderNetworkRoute:
    norm = provider.strip().lower()
    if norm in ("openrouter", "open_router"):
        for var_name in ("OPENROUTER_PROXY", "HTTPS_PROXY", "HTTP_PROXY"):
            raw = os.getenv(var_name)
            if raw and raw.strip():
                clean = raw.strip().strip('"').strip("'")
                if clean:
                    return ProviderNetworkRoute(proxy_url=clean, proxy_source=var_name, is_proxied=True)
        return ProviderNetworkRoute(proxy_url=None, proxy_source="direct", is_proxied=False)

    if norm == "perplexity":
        val = os.getenv("PERPLEXITY_PROXY")
        if val and val.strip():
            clean = val.strip().strip('"').strip("'")
            if clean:
                return ProviderNetworkRoute(proxy_url=clean, proxy_source="PERPLEXITY_PROXY", is_proxied=True)
        return ProviderNetworkRoute(proxy_url=None, proxy_source="direct", is_proxied=False)

    if norm == "deepgram":
        val = os.getenv("DEEPGRAM_PROXY")
        if val and val.strip():
            clean = val.strip().strip('"').strip("'")
            if clean:
                return ProviderNetworkRoute(proxy_url=clean, proxy_source="DEEPGRAM_PROXY", is_proxied=True)
        return ProviderNetworkRoute(proxy_url=None, proxy_source="direct", is_proxied=False)

    return ProviderNetworkRoute(proxy_url=None, proxy_source="direct", is_proxied=False)


def build_provider_http_client(
    provider: str,
    *,
    timeout: float,
    route: ProviderNetworkRoute | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[httpx.AsyncClient, ProviderNetworkRoute]:
    effective_route = route or resolve_provider_network_route(provider)
    if transport is not None:
        client = httpx.AsyncClient(transport=transport, timeout=timeout, trust_env=False)
        return client, effective_route
    if effective_route.is_proxied and effective_route.proxy_url:
        eff_transport = httpx.AsyncHTTPTransport(proxy=effective_route.proxy_url)
        client = httpx.AsyncClient(transport=eff_transport, timeout=timeout, trust_env=False)
        return client, effective_route
    client = httpx.AsyncClient(timeout=timeout, trust_env=False)
    return client, effective_route


class ProviderAdapterError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        category: str = "provider",
        provider_error_message: str | None = None,
        request_id: str | None = None,
        proxy_used: bool | None = None,
        proxy_source: str | None = None,
        failure=None,
        finish_reason: str | None = None,
        provider_response_payload: str | None = None,
        usage: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.http_status = status
        self.classification = category
        self.category = category
        self.provider_error_message = provider_error_message
        self.request_id = request_id
        self.proxy_used = proxy_used
        self.proxy_source = proxy_source
        self.finish_reason = finish_reason
        self.provider_response_payload = provider_response_payload
        self.usage = usage
        if failure is not None:
            from provider_failures import attach_failure
            attach_failure(self, failure)
            self.classification = category
            self.normalized_classification = failure.classification


_ADAPTER_CLASSIFICATION_MAP = {
    "auth": "auth",
    "quota": "insufficient_balance_quota",
    "insufficient_balance_quota": "insufficient_balance_quota",
    "rate_limit": "rate_limit",
    "timeout": "timeout",
    "server_error": "provider_5xx",
    "provider_5xx": "provider_5xx",
    "network": "network_connection",
    "network_connection": "network_connection",
    "invalid_request": "provider_rejection",
    "provider_rejection": "provider_rejection",
    "invalid_model": "configuration",
    "configuration": "configuration",
    "malformed_response": "invalid_response",
    "invalid_response": "invalid_response",
    "empty_response": "empty_response",
    "output_budget_exhausted": "output_budget_exhausted",
    "provider": "unknown",
    "unknown": "unknown",
}


def normalize_provider_error_classification(category: str | None) -> str:
    from provider_failures import canonical_classification
    legacy = str(category or "provider").strip().lower()
    if legacy == "invalid_model":
        return "configuration"
    return canonical_classification(legacy)


async def _mark_activity(activity_tracker: Any | None) -> None:
    if activity_tracker is None:
        return
    try:
        await activity_tracker.mark_outbound_attempt_once()
    except Exception as exc:
        log.warning("Failed to mark activity before provider request: %s", exc)


@dataclass(frozen=True)
class ProviderCitation:
    title: str
    url: str


def _capture_payload(payload: dict[str, Any]) -> dict[str, Any]:
    captured = copy.deepcopy(payload)
    for message in captured.get("messages", []):
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("image_url"), dict):
                item["image_url"]["url"] = "<redacted_media_url>"
    return captured


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict)
            and item.get("type") not in {"reasoning", "reasoning_text", "reasoning_details", "thinking", "redacted_thinking"}
            and not item.get("thought")
            and not {"reasoning", "reasoning_details", "thinking"}.intersection(item)
            and isinstance(item.get("text"), str)
        ]
        return "\n".join(part for part in parts if part).strip()
    return ""


def _openrouter_usage_summary(usage: Any) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    from ai_log_context import sanitize_provider_usage
    return sanitize_provider_usage(usage)


def build_openrouter_payload(
    layout: AIRequestLayout,
    model: str,
    *,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    spec = OPENROUTER_MODEL_SPECS.get(model)
    if spec is None or not spec.text:
        raise ProviderAdapterError("Недоступная модель OpenRouter", category="invalid_model")
    mode = str(reasoning_effort or "auto").strip().lower()
    reasoning_spec = spec.reasoning
    effective_temperature = temperature
    if (
        mode != "auto"
        and reasoning_spec is not None
        and not reasoning_spec.temperature_supported_with_reasoning
    ):
        effective_temperature = None
    payload: dict[str, Any] = {
        "model": model,
        "messages": build_openai_chat_messages(layout),
    }
    if max_output_tokens is not None:
        payload["max_tokens"] = max_output_tokens
    if effective_temperature is not None:
        payload["temperature"] = effective_temperature
    reasoning_payload = openrouter_reasoning_payload(model, mode)
    if reasoning_payload is not None:
        payload["reasoning"] = reasoning_payload
        contract = openrouter_required_parameters(
            model,
            mode,
            temperature_present=effective_temperature is not None,
            vision=any(
                isinstance(item, dict) and item.get("role") == "user" and isinstance(item.get("content"), list)
                and any(isinstance(part, dict) and part.get("type") == "image_url" for part in item["content"])
                for item in payload["messages"]
            ),
            max_output_tokens_present=max_output_tokens is not None,
        )
        if contract.requires_parameter_routing:
            payload["provider"] = {"require_parameters": True}
    return payload


def build_openrouter_vision_layout(
    layout: AIRequestLayout,
    image_bytes: bytes,
    *,
    mime_type: str = "image/jpeg",
    user_instruction: str = "",
) -> AIRequestLayout:
    if not image_bytes:
        raise ProviderAdapterError("Пустой файл изображения", category="invalid_request")
    if len(image_bytes) > 20 * 1024 * 1024:
        raise ProviderAdapterError("Изображение превышает лимит 20 МБ", category="invalid_request")
    encoded = base64.b64encode(image_bytes).decode("ascii")
    content = [
        {"type": "text", "text": user_instruction or "Проанализируй изображение."},
        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded}"}},
    ]
    return layout.with_current_user_content(content)


def build_perplexity_payload(
    layout: AIRequestLayout,
    preset_or_model: str | None = None,
    *,
    preset: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    target = preset_or_model or preset or model or ""
    is_preset = is_perplexity_preset(target) or is_perplexity_preset(preset)
    effective_preset = preset if preset is not None else (target if is_preset else None)
    effective_model = model if model is not None else (target if not is_preset else None)

    if not is_preset and (not effective_model or "/" not in effective_model):
        raise ProviderAdapterError(f"Недопустимая модель или режим Perplexity: '{target}'", category="invalid_model")

    # In Perplexity Agent API:
    # - Preset defines model/tool/search execution profile.
    # - Product instructions provide behavioral/clinical system instructions for psychobot,
    #   ensuring strict compliance with persona guardrails.
    # - Direct models specify the underlying LLM, and we explicitly attach the web_search tool
    #   to guarantee web grounding and citations per product design.
    instruction_blocks = layout.ordered_instruction_blocks
    instructions = "\n\n".join(block for block in instruction_blocks if block)
    if instructions:
        instructions += "\n\nИспользуй web_search для актуальных фактов и добавляй inline citations [n] к утверждениям, основанным на найденных источниках."

    # Multi-turn conversation handling:
    # Perplexity Agent API expects structured message items with 'role' and 'content'
    # when history is present, rather than flattening dialogue into a single string.
    if layout.history:
        structured_input: list[dict[str, Any]] = []
        for message in layout.history:
            content = message.content if isinstance(message.content, str) else json.dumps(message.content, ensure_ascii=False)
            structured_input.append({
                "role": message.role,
                "content": content,
            })
        if layout.current_user_content is not None:
            content = layout.current_user_content if isinstance(layout.current_user_content, str) else json.dumps(layout.current_user_content, ensure_ascii=False)
            structured_input.append({
                "role": "user",
                "content": content,
            })
        input_value: Any = structured_input
    else:
        if layout.current_user_content is not None:
            input_value = layout.current_user_content if isinstance(layout.current_user_content, str) else json.dumps(layout.current_user_content, ensure_ascii=False)
        else:
            input_value = ""

    payload: dict[str, Any] = {
        "input": input_value,
    }
    if effective_preset is not None:
        payload["preset"] = effective_preset
    if effective_model is not None:
        payload["model"] = effective_model
    if instructions:
        payload["instructions"] = instructions

    # Direct models: Explicitly enable web search tool and force tool_choice to ground the LLM with search citations.
    # Presets: Omit tools and tool_choice so that Perplexity manages its preset search & tool profile.
    if effective_model is not None and not is_preset:
        payload["tools"] = [{"type": "web_search"}]
        payload["tool_choice"] = {"type": "web_search"}

    # Perplexity Agent API (/v1/agent): max_output_tokens is optional for all models
    # (including anthropic/*); omitting it lets each generation reach up to 128,000
    # tokens capped by the underlying model's native maximum.
    if max_output_tokens is not None:
        payload["max_output_tokens"] = max_output_tokens

    if temperature is not None and not is_preset:
        payload["temperature"] = float(temperature)

    return payload


def _is_balance_quota_evidence(msg: str, err_type: str = "", code: Any = None) -> bool:
    if code in {402, "insufficient_quota", "insufficient_credits", "insufficient_balance"}:
        return True
    combined = f"{msg} {err_type}".lower()
    balance_markers = (
        "insufficient_quota",
        "insufficient_credits",
        "insufficient_balance",
        "insufficient credits",
        "insufficient balance",
        "out of credits",
        "credit balance",
        "credits exhausted",
        "exhausted your credits",
        "balance too low",
        "quota exceeded",
        "quota exhausted",
        "spend limit",
        "payment required",
        "billing",
    )
    if any(marker in combined for marker in balance_markers):
        return True
    if "credit" in combined or "balance" in combined or "quota" in combined:
        return True
    return False


def _classify_perplexity_error_dict(err: dict[str, Any]) -> str:
    code = err.get("code")
    msg = str(err.get("message") or "").lower()
    err_type = str(err.get("type") or "").lower()

    if _is_balance_quota_evidence(msg, err_type, code):
        return "insufficient_balance_quota"
    if code == 401 or "auth" in err_type or "invalid_api_key" in msg:
        return "auth"
    if code == 403:
        if any(k in msg or k in err_type for k in ("tier", "permission", "access", "unauthorized", "account")):
            return "auth"
        return "provider_rejection"
    if code == 429 or "rate_limit" in err_type or "rate limit" in msg:
        return "rate_limit"
    if code in {400, 404} or err_type in {"invalid_request_error", "validation_error"}:
        if "model" in msg and any(k in msg for k in ("not found", "unknown", "invalid model", "does not exist")):
            return "configuration"
        if "max_output_tokens" in msg or "max_tokens" in msg:
            return "configuration"
        if any(k in msg for k in ("content", "policy", "safety", "harmful", "moderation", "rejection", "rejected")):
            return "provider_rejection"
        if code == 404:
            return "configuration"
        return "provider_rejection"
    if (isinstance(code, int) and code >= 500) or "internal" in err_type or "server" in err_type or "backend" in msg:
        return "provider_5xx"
    return "provider_rejection"


def _classify_perplexity_http_error(status: int, data: dict[str, Any], raw_text: str) -> str:
    err = data.get("error") if isinstance(data.get("error"), dict) else {}
    msg = (str(err.get("message") or "") + " " + raw_text).lower()
    err_type = str(err.get("type") or "").lower()
    code = err.get("code") or status

    if status == 402 or _is_balance_quota_evidence(msg, err_type, code):
        return "insufficient_balance_quota"
    if status == 401 or "invalid_api_key" in msg or "auth" in err_type:
        return "auth"
    if status == 403:
        if any(k in msg or k in err_type for k in ("permission", "tier", "access", "unauthorized", "forbidden", "account")):
            return "auth"
        return "provider_rejection"
    if status == 429 or "rate_limit" in err_type:
        return "rate_limit"
    if status == 400:
        if "model" in msg and any(k in msg for k in ("not found", "unknown", "invalid model", "does not exist")):
            return "configuration"
        if "max_output_tokens" in msg or "max_tokens" in msg:
            return "configuration"
        if any(k in msg for k in ("content", "policy", "safety", "harmful", "moderation", "rejection", "rejected")):
            return "provider_rejection"
        return "provider_rejection"
    if status == 404:
        return "configuration"
    if status >= 500:
        return "provider_5xx"
    return "provider"


def _populate_perplexity_diagnostics(
    request_capture: dict[str, Any] | None,
    *,
    status_code: int | None = None,
    headers: Any = None,
    data: dict[str, Any] | None = None,
    error_dict: dict[str, Any] | None = None,
    retry_after: float | str | None = None,
    attempt_count: int | None = None,
    duration_ms: float | None = None,
    classification: str | None = None,
    is_retryable: bool | None = None,
    will_retry: bool | None = None,
) -> None:
    if request_capture is None:
        return
    if status_code is not None:
        request_capture["http_status"] = status_code
    if attempt_count is not None:
        request_capture["attempt_count"] = attempt_count
    if duration_ms is not None:
        request_capture["duration_ms"] = duration_ms
    if classification is not None:
        request_capture["classification"] = classification
    if is_retryable is not None:
        request_capture["is_retryable"] = is_retryable
    if will_retry is not None:
        request_capture["will_retry"] = will_retry
    if headers is not None:
        header_req_id = getattr(headers, "get", lambda k: None)("x-request-id")
        if header_req_id:
            request_capture["x_request_id"] = header_req_id
        if retry_after is None:
            retry_after_hdr = getattr(headers, "get", lambda k: None)("retry-after")
            if retry_after_hdr:
                retry_after = retry_after_hdr
    if retry_after is not None:
        request_capture["retry_after"] = retry_after

    payload = data or {}
    if payload.get("id"):
        request_capture["response_id"] = payload["id"]
    if payload.get("status"):
        request_capture["response_status"] = payload["status"]
    if payload.get("model"):
        request_capture["response_model"] = payload["model"]
    if payload.get("service_tier"):
        request_capture["service_tier"] = payload["service_tier"]
    from ai_log_context import extract_provider_finish_reason, extract_provider_usage

    clean_usage = extract_provider_usage(payload)
    if clean_usage is not None:
        request_capture["usage"] = clean_usage
    finish_reason = extract_provider_finish_reason(payload)
    if finish_reason is not None:
        request_capture["finish_reason"] = finish_reason
    if payload.get("cost") is not None:
        request_capture["cost"] = payload["cost"]
    incomplete_details = payload.get("incomplete_details")
    if isinstance(incomplete_details, dict) and incomplete_details.get("reason"):
        request_capture["incomplete_reason"] = str(incomplete_details["reason"])

    err = error_dict or (payload.get("error") if isinstance(payload.get("error"), dict) else None)
    if isinstance(err, dict):
        if err.get("type"):
            request_capture["provider_error_type"] = err["type"]
        if err.get("code") is not None:
            request_capture["provider_error_code"] = err["code"]
        if err.get("message"):
            request_capture["provider_error_message"] = err["message"]


def _perplexity_error(message: str, category: str, payload: dict[str, Any], *, status: int = 200) -> ProviderAdapterError:
    from ai_log_context import extract_provider_finish_reason, extract_provider_usage
    from provider_failures import parse_provider_failure
    failure = parse_provider_failure("Perplexity", "agent", status, payload)
    finish_reason = extract_provider_finish_reason(payload)
    usage = extract_provider_usage(payload)
    return ProviderAdapterError(
        message,
        status=status,
        category=category,
        failure=failure,
        finish_reason=finish_reason,
        usage=usage,
    )


def _extract_perplexity_text(payload: dict[str, Any], request_capture: dict[str, Any] | None = None) -> str:
    status = payload.get("status")
    if not status or not isinstance(status, str):
        _populate_perplexity_diagnostics(
            request_capture,
            status_code=200,
            data=payload,
            classification="invalid_response",
            is_retryable=False,
            will_retry=False,
        )
        raise _perplexity_error("Отсутствует обязательный статус ответа Perplexity", "invalid_response", payload)

    normalized_status = status.strip().lower()
    if normalized_status == "failed":
        err = payload.get("error") if isinstance(payload.get("error"), dict) else {}
        msg = err.get("message") or "Запрос к Perplexity завершился ошибкой"
        cat = _classify_perplexity_error_dict(err)
        _populate_perplexity_diagnostics(
            request_capture,
            status_code=200,
            data=payload,
            error_dict=err,
            classification=cat,
            is_retryable=False,
            will_retry=False,
        )
        raise _perplexity_error(f"Perplexity статус failed: {msg}", cat, payload)
    if normalized_status == "incomplete":
        incomplete_details = payload.get("incomplete_details") if isinstance(payload.get("incomplete_details"), dict) else {}
        reason = incomplete_details.get("reason")
        if reason == "max_output_tokens":
            cat = "output_budget_exhausted"
            err_msg = "Perplexity исчерпал лимит токенов вывода (incomplete: max_output_tokens)"
        else:
            cat = "invalid_response"
            err_msg = f"Perplexity вернул неполный ответ (incomplete: {reason or 'unknown'})"
        _populate_perplexity_diagnostics(
            request_capture,
            status_code=200,
            data=payload,
            classification=cat,
            is_retryable=False,
            will_retry=False,
        )
        if request_capture is not None and reason:
            request_capture["incomplete_reason"] = str(reason)
        raise _perplexity_error(err_msg, cat, payload)
    if normalized_status == "cancelled":
        _populate_perplexity_diagnostics(
            request_capture,
            status_code=200,
            data=payload,
            classification="provider_rejection",
            is_retryable=False,
            will_retry=False,
        )
        raise _perplexity_error("Запрос к Perplexity был отменён (cancelled)", "provider_rejection", payload)
    if normalized_status in {"queued", "in_progress"}:
        _populate_perplexity_diagnostics(
            request_capture,
            status_code=200,
            data=payload,
            classification="invalid_response",
            is_retryable=False,
            will_retry=False,
        )
        raise _perplexity_error(f"Неожиданный промежуточный статус Perplexity: {normalized_status}", "invalid_response", payload)
    if normalized_status != "completed":
        _populate_perplexity_diagnostics(
            request_capture,
            status_code=200,
            data=payload,
            classification="invalid_response",
            is_retryable=False,
            will_retry=False,
        )
        raise _perplexity_error(f"Неизвестный статус ответа Perplexity: {normalized_status}", "invalid_response", payload)

    if payload.get("error"):
        err = payload["error"]
        msg = err.get("message") if isinstance(err, dict) else str(err)
        cat = _classify_perplexity_error_dict(err if isinstance(err, dict) else {})
        _populate_perplexity_diagnostics(
            request_capture,
            status_code=200,
            data=payload,
            error_dict=err if isinstance(err, dict) else None,
            classification=cat,
            is_retryable=False,
            will_retry=False,
        )
        raise _perplexity_error(f"Ошибка Perplexity в ответе: {msg}", cat, payload)

    output = payload.get("output")
    if isinstance(output, list):
        for item in reversed(output):
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            item_role = item.get("role")
            item_status = item.get("status")
            if item_type == "message" and item_role == "assistant" and item_status == "completed":
                content = item.get("content")
                if isinstance(content, str) and content.strip():
                    _populate_perplexity_diagnostics(
                        request_capture,
                        status_code=200,
                        data=payload,
                        classification="success",
                        is_retryable=False,
                        will_retry=False,
                    )
                    return content.strip()
                if isinstance(content, list):
                    parts: list[str] = []
                    for part in content:
                        if (
                            isinstance(part, dict)
                            and part.get("type") not in {"reasoning", "reasoning_text", "reasoning_details", "thinking", "redacted_thinking"}
                            and not part.get("thought")
                            and not {"reasoning", "reasoning_details", "thinking"}.intersection(part)
                            and isinstance(part.get("text"), str)
                        ):
                            parts.append(part["text"])
                        elif isinstance(part, str):
                            parts.append(part)
                    if parts:
                        text_val = "\n".join(parts).strip()
                        if text_val:
                            _populate_perplexity_diagnostics(
                                request_capture,
                                status_code=200,
                                data=payload,
                                classification="success",
                                is_retryable=False,
                                will_retry=False,
                            )
                            return text_val
                text_val = item.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    _populate_perplexity_diagnostics(
                        request_capture,
                        status_code=200,
                        data=payload,
                        classification="success",
                        is_retryable=False,
                        will_retry=False,
                    )
                    return text_val.strip()

    direct = payload.get("output_text")
    if isinstance(direct, str) and direct.strip():
        _populate_perplexity_diagnostics(
            request_capture,
            status_code=200,
            data=payload,
            classification="success",
            is_retryable=False,
            will_retry=False,
        )
        return direct.strip()
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message") or {}
        content = message.get("content") if isinstance(message, dict) else None
        text = _extract_message_text(content)
        if text:
            _populate_perplexity_diagnostics(
                request_capture,
                status_code=200,
                data=payload,
                classification="success",
                is_retryable=False,
                will_retry=False,
            )
            return text
    _populate_perplexity_diagnostics(
        request_capture,
        status_code=200,
        data=payload,
        classification="empty_response",
        is_retryable=False,
        will_retry=False,
    )
    from ai_log_context import extract_provider_finish_reason, extract_provider_usage
    raise ProviderAdapterError(
        "Perplexity вернул пустой ответ",
        status=200,
        category="empty_response",
        finish_reason=extract_provider_finish_reason(payload),
        usage=extract_provider_usage(payload),
    )


def _is_http_url(raw_url: Any) -> bool:
    """Check if the provided raw_url is a valid HTTP or HTTPS URL."""
    value = str(raw_url or "").strip()
    if not value:
        return False
    try:
        parsed = urlsplit(value)
    except Exception:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _normalize_citation_url(raw_url: str) -> tuple[str, str]:
    """Conservative URL normalization helper for citation identity.
    Normalizes scheme (lower), hostname (lower), strips default ports (:80, :443),
    and strips trailing slash for non-root paths (e.g. /guide/ -> /guide).
    Returns (dedup_key, display_url).
    """
    raw_url = str(raw_url or "").strip()
    try:
        parsed = urlsplit(raw_url)
    except Exception:
        return raw_url, raw_url

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()

    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]

    path = parsed.path
    if path and path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    dedup_key = urlunsplit((scheme, netloc, path, parsed.query, parsed.fragment))
    display_url = dedup_key
    return dedup_key, display_url


def format_perplexity_response(payload: dict[str, Any], request_capture: dict[str, Any] | None = None) -> str:
    text = _extract_perplexity_text(payload, request_capture=request_capture)
    output = payload.get("output")
    if not isinstance(output, list):
        output = []

    # Citation source extraction hierarchy:
    # 1. Canonical Agent API source: output[] items with type == "search_results"
    canonical_results: list[dict[str, Any]] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "search_results":
            results = item.get("results")
            if isinstance(results, list):
                for res in results:
                    if isinstance(res, dict) and _is_http_url(res.get("url")):
                        canonical_results.append(res)
            content_items = item.get("content")
            if isinstance(content_items, list):
                for res in content_items:
                    if isinstance(res, dict) and _is_http_url(res.get("url")):
                        canonical_results.append(res)

    raw_results: list[dict[str, Any]] = []
    if canonical_results:
        raw_results = canonical_results
    else:
        # 2. Legacy compatibility fallback: output[] items with type == "tool_call"
        # Isolated for backward compatibility only when canonical search_results are absent.
        legacy_tool_results: list[dict[str, Any]] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "tool_call" and item.get("tool_name") in {"web_search", "search_results", None}:
                results = item.get("results")
                if isinstance(results, list):
                    for res in results:
                        if isinstance(res, dict) and _is_http_url(res.get("url")):
                            legacy_tool_results.append(res)
                content_items = item.get("content")
                if isinstance(content_items, list):
                    for res in content_items:
                        if isinstance(res, dict) and _is_http_url(res.get("url")):
                            legacy_tool_results.append(res)

        if legacy_tool_results:
            raw_results = legacy_tool_results
        else:
            # 3. Legacy compatibility fallback: top-level citations list
            # Isolated for backward compatibility only when canonical search_results are absent.
            citations_list = payload.get("citations")
            if isinstance(citations_list, list):
                for c in citations_list:
                    if isinstance(c, str) and _is_http_url(c):
                        raw_results.append({"url": c, "title": c})

    if not raw_results:
        return text

    url_to_display_id: dict[str, str] = {}
    alias_to_display_id: dict[str, str] = {}
    unique_citations: list[dict[str, str]] = []

    for idx, res in enumerate(raw_results, start=1):
        raw_url = str(res.get("url") or "").strip()
        norm_key, display_url = _normalize_citation_url(raw_url)
        title = str(res.get("title") or "").strip() or display_url

        if norm_key not in url_to_display_id:
            display_id = str(len(unique_citations) + 1)
            url_to_display_id[norm_key] = display_id
            unique_citations.append({"id": display_id, "title": title, "url": display_url})
        else:
            display_id = url_to_display_id[norm_key]

        upstream_id = str(res.get("id") or "").strip()
        if upstream_id:
            alias_to_display_id[upstream_id] = display_id
            if upstream_id.startswith("web:"):
                num = upstream_id.split(":", 1)[1]
                alias_to_display_id[f"web:{num}"] = display_id
                alias_to_display_id[num] = display_id

        # Also register web:idx and positional idx aliases in case assistant output references them
        alias_to_display_id[f"web:{idx}"] = display_id
        if str(idx) not in alias_to_display_id:
            alias_to_display_id[str(idx)] = display_id

    if not unique_citations:
        return text

    def _replace_marker(m: re.Match) -> str:
        key = m.group(1)
        # If the inline marker is already a sequential 1-based digit corresponding
        # to an existing unique citation (e.g. [1], [2]), preserve it as-is.
        if key.isdigit():
            val = int(key)
            if 1 <= val <= len(unique_citations):
                return f"[{val}]"
        # Otherwise, resolve through known aliases (e.g. upstream provider IDs, web:N)
        canonical = alias_to_display_id.get(key)
        if canonical:
            return f"[{canonical}]"
        return m.group(0)

    formatted_text = re.sub(r"\[([a-zA-Z0-9_\-:]+)\]", _replace_marker, text)

    footer_lines = [
        f"[{c['id']}] {c['title']} — {c['url']}"
        for c in unique_citations
    ]
    return f"{formatted_text}\n\nИсточники:\n" + "\n".join(footer_lines)


def _retryable_status(status: int) -> bool:
    return status in {408, 425, 429} or status >= 500


def _extract_provider_error_message(data: Any, raw_text: str | None = None, max_len: int = 500) -> str:
    err_msg = ""
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, str):
            err_msg = err.strip()
        elif isinstance(err, dict):
            msg = err.get("message") or err.get("detail")
            if msg:
                err_msg = str(msg).strip()
        if not err_msg:
            msg = data.get("message") or data.get("detail")
            if msg:
                err_msg = str(msg).strip()
    if not err_msg and raw_text:
        cleaned = " ".join(str(raw_text).split())
        if cleaned:
            err_msg = cleaned[:max_len].strip()
    if len(err_msg) > max_len:
        err_msg = err_msg[:max_len].rstrip() + "..."
    return err_msg


def _classify_provider_http_error(
    provider: str,
    status: int,
    data: Any = None,
    raw_text: str = "",
) -> str:
    err_text = ""
    err_type = ""
    code = status
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, str):
            err_text = err
        elif isinstance(err, dict):
            err_text = str(err.get("message") or "")
            err_type = str(err.get("type") or "")
            code = err.get("code") or status
        if not err_text:
            err_text = str(data.get("message") or data.get("detail") or "")
    combined = f"{err_text} {raw_text}".lower()
    err_type_lower = err_type.lower()

    if status == 402 or _is_balance_quota_evidence(combined, err_type_lower, code):
        return "quota"
    if status == 401 or "invalid_api_key" in combined or "unauthorized" in err_type_lower:
        return "auth"
    if status == 403:
        if any(k in combined for k in ("security policy", "cloudflare", "waf", "access denied", "blocked")):
            return "provider_rejection"
        if any(k in combined or k in err_type_lower for k in ("invalid_api_key", "unauthorized", "api_key", "authentication")):
            return "auth"
        if any(k in combined or k in err_type_lower for k in ("permission", "tier", "forbidden", "account")):
            return "auth"
        return "provider_rejection"
    if status == 429 or "rate_limit" in err_type_lower:
        if "quota" in combined or "credit" in combined:
            return "quota"
        return "rate_limit"
    if status in {408, 425}:
        return "timeout"
    if status == 400:
        if "model" in combined and any(k in combined for k in ("not found", "unknown", "invalid model", "does not exist")):
            return "invalid_model"
        if "max_output_tokens" in combined or "max_tokens" in combined:
            return "invalid_model"
        return "invalid_request"
    if status == 404:
        return "invalid_model"
    if status >= 500:
        return "server_error"
    return "provider"


def _status_category(status: int, data: Any = None, raw_text: str = "") -> str:
    return _classify_provider_http_error("generic", status, data, raw_text)


async def _post_json(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    provider: str,
    operation: str = "chat",
    request_capture: dict | None,
    activity_tracker: Any | None = None,
    retries: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    await _mark_activity(activity_tracker)
    route = resolve_provider_network_route(provider)
    if request_capture is not None:
        _capture_ai_request(request_capture, provider=provider, endpoint=url, payload=_capture_payload(payload))
        request_capture["proxy_used"] = route.is_proxied
        request_capture["proxy_source"] = route.proxy_source
        if route.is_proxied and route.proxy_url:
            request_capture["proxy_url"] = redact_proxy_url(route.proxy_url)

    base_capture: dict[str, Any] | None = dict(request_capture) if request_capture is not None else None
    retry_attempts: list[dict[str, Any]] = []

    def _reset_attempt_capture(
        *,
        waiting_for_retry: bool = False,
        wait_started_at: float | None = None,
        delay: float | None = None,
    ) -> None:
        if request_capture is None or base_capture is None:
            return
        request_capture.clear()
        request_capture.update(base_capture)
        if retry_attempts:
            request_capture["_retry_attempts"] = list(retry_attempts)
        if waiting_for_retry:
            request_capture["_retry_wait_pending"] = True
            if wait_started_at is not None:
                request_capture["_retry_wait_started_at"] = wait_started_at
            if delay is not None:
                request_capture["_retry_wait_delay_ms"] = max(0, int(delay * 1000))

    def _begin_attempt_timing(started_at: float) -> None:
        if request_capture is not None:
            request_capture.pop("_retry_wait_pending", None)
            request_capture.pop("_retry_wait_started_at", None)
            request_capture.pop("_retry_wait_delay_ms", None)
            request_capture.pop("_final_attempt_latency_ms", None)
            request_capture["_current_attempt_started_at"] = started_at

    def _finish_attempt_timing(latency_ms: int) -> None:
        if request_capture is not None:
            request_capture.pop("_current_attempt_started_at", None)
            request_capture.pop("_retry_wait_pending", None)
            request_capture.pop("_retry_wait_started_at", None)
            request_capture.pop("_retry_wait_delay_ms", None)
            request_capture["_final_attempt_latency_ms"] = latency_ms

    def _snapshot_public_capture() -> dict[str, Any] | None:
        if request_capture is None:
            return None
        return {k: v for k, v in request_capture.items() if not str(k).startswith("_")}

    last_error: Exception | None = None
    deadline = time.monotonic() + max(float(timeout), 0.1)
    for attempt in range(retries + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if request_capture is not None:
                request_capture["classification"] = "timeout"
            if not retry_attempts:
                _finish_attempt_timing(0)
            raise ProviderAdapterError(
                f"Таймаут обращения к {provider}",
                category="timeout",
                proxy_used=route.is_proxied,
                proxy_source=route.proxy_source,
            ) from last_error
        if attempt > 0:
            _reset_attempt_capture()
        attempt_start = time.monotonic()
        _begin_attempt_timing(attempt_start)
        try:
            client, _ = build_provider_http_client(
                provider,
                timeout=remaining,
                route=route,
                transport=transport,
            )
            async with client:
                response = await client.post(url, headers=headers, json=payload)
            attempt_end = time.monotonic()
            attempt_latency_ms = max(0, int((attempt_end - attempt_start) * 1000))

            raw_text = response.text if hasattr(response, "text") else ""
            try:
                data = response.json()
            except (TypeError, ValueError):
                data = {}

            error_msg = _extract_provider_error_message(data, raw_text)
            category = _classify_provider_http_error(provider, response.status_code, data, raw_text)
            resp_headers = getattr(response, "headers", None) or {}
            req_id = resp_headers.get("x-request-id") or resp_headers.get("cf-ray")

            from provider_failures import parse_provider_failure
            failure = parse_provider_failure(provider, operation, response.status_code, data, resp_headers)
            if failure is not None:
                resp_usage = _openrouter_usage_summary(data.get("usage")) if isinstance(data, dict) else None
                resp_choices = data.get("choices") if isinstance(data, dict) else None
                resp_finish_reason = (
                    resp_choices[0].get("finish_reason")
                    if isinstance(resp_choices, list) and resp_choices and isinstance(resp_choices[0], dict)
                    else None
                )
                safe_resp_payload = (
                    json.dumps({"finish_reason": resp_finish_reason, "usage": resp_usage}, ensure_ascii=False)
                    if (resp_finish_reason is not None or resp_usage is not None)
                    else None
                )
                error_msg = failure.provider_error_message
                if error_msg:
                    err_text = f"{provider} API вернул HTTP {response.status_code}: {error_msg}"
                else:
                    err_text = f"{provider} API вернул HTTP {response.status_code}"
                error = ProviderAdapterError(
                    err_text,
                    status=response.status_code,
                    category=category,
                    provider_error_message=error_msg or None,
                    request_id=req_id,
                    proxy_used=route.is_proxied,
                    proxy_source=route.proxy_source,
                    failure=failure,
                    finish_reason=resp_finish_reason,
                    provider_response_payload=safe_resp_payload,
                    usage=resp_usage,
                )
                if request_capture is not None:
                    request_capture.update(failure.diagnostics())
                    request_capture["http_status"] = response.status_code
                    request_capture["classification"] = failure.classification
                    if error_msg:
                        request_capture["provider_error_message"] = error_msg
                    if req_id:
                        request_capture["request_id"] = req_id
                    if resp_finish_reason is not None:
                        request_capture["finish_reason"] = resp_finish_reason
                    if resp_usage is not None:
                        request_capture["usage"] = resp_usage
                    if safe_resp_payload is not None:
                        request_capture["provider_response_payload"] = safe_resp_payload
                delay = failure.retry_after_seconds if failure.retry_after_seconds is not None else 0.5 * (2 ** attempt)
                if failure.retryable and attempt < retries and delay <= 5.0:
                    now = time.monotonic()
                    if now + delay < deadline:
                        retry_attempts.append({
                            "latency_ms": attempt_latency_ms,
                            "http_status": response.status_code,
                            "error_type": type(error).__name__,
                            "error_message": str(error),
                            "error_classification": failure.classification,
                            "finish_reason": resp_finish_reason,
                            "usage": resp_usage,
                            "diagnostics": {**failure.diagnostics(), "http_attempt": attempt + 1, "will_retry": True},
                            "provider_response_payload": safe_resp_payload,
                            "request_capture": _snapshot_public_capture(),
                        })
                        _reset_attempt_capture(waiting_for_retry=True, wait_started_at=now, delay=delay)
                        await asyncio.sleep(delay)
                        continue
                _finish_attempt_timing(attempt_latency_ms)
                raise error

            if not isinstance(data, dict):
                _finish_attempt_timing(attempt_latency_ms)
                raise ProviderAdapterError(
                    f"{provider} вернул некорректный JSON",
                    status=response.status_code,
                    category="malformed_response",
                    proxy_used=route.is_proxied,
                    proxy_source=route.proxy_source,
                )
            if request_capture is not None:
                request_capture["http_status"] = response.status_code
                request_capture["classification"] = "success"
                if req_id:
                    request_capture["request_id"] = req_id
            _finish_attempt_timing(attempt_latency_ms)
            return data
        except ProviderAdapterError:
            raise
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            attempt_end = time.monotonic()
            attempt_latency_ms = max(0, int((attempt_end - attempt_start) * 1000))
            last_error = exc
            is_proxy_err = isinstance(exc, getattr(httpx, "ProxyError", ()))
            # If explicit proxy was configured and proxy failed, fail closed immediately
            if route.is_proxied and is_proxy_err:
                cat = "network"
                if request_capture is not None:
                    request_capture["classification"] = normalize_provider_error_classification(cat)
                    request_capture["provider_error_message"] = str(exc)
                _finish_attempt_timing(attempt_latency_ms)
                raise ProviderAdapterError(
                    f"Ошибка прокси {provider}: {exc}",
                    category=cat,
                    provider_error_message=str(exc),
                    proxy_used=route.is_proxied,
                    proxy_source=route.proxy_source,
                ) from exc

            if attempt < retries:
                cat = "timeout" if isinstance(exc, httpx.TimeoutException) else "network"
                norm_cls = normalize_provider_error_classification(cat)
                msg = f"Таймаут обращения к {provider}" if isinstance(exc, httpx.TimeoutException) else f"Ошибка сети {provider}"
                if request_capture is not None:
                    request_capture["classification"] = norm_cls
                    request_capture["provider_error_message"] = str(exc)
                retry_attempts.append({
                    "latency_ms": attempt_latency_ms,
                    "http_status": None,
                    "error_type": type(exc).__name__,
                    "error_message": f"{msg}: {exc}" if str(exc) else msg,
                    "error_classification": norm_cls,
                    "finish_reason": None,
                    "usage": None,
                    "diagnostics": {
                        "classification": norm_cls,
                        "http_attempt": attempt + 1,
                        "will_retry": True,
                        "retryable": True,
                        "network_attempted": True,
                    },
                    "provider_response_payload": None,
                    "request_capture": _snapshot_public_capture(),
                })
                _reset_attempt_capture(waiting_for_retry=True, wait_started_at=attempt_end, delay=0.0)
                await asyncio.sleep(0)
                continue
            cat = "timeout" if isinstance(exc, httpx.TimeoutException) else "network"
            msg = f"Таймаут обращения к {provider}" if isinstance(exc, httpx.TimeoutException) else f"Ошибка сети {provider}"
            if request_capture is not None:
                request_capture["classification"] = normalize_provider_error_classification(cat)
                request_capture["provider_error_message"] = str(exc)
            _finish_attempt_timing(attempt_latency_ms)
            raise ProviderAdapterError(
                msg,
                category=cat,
                provider_error_message=str(exc),
                proxy_used=route.is_proxied,
                proxy_source=route.proxy_source,
            ) from exc
        except (OSError, TypeError, ValueError) as exc:
            attempt_latency_ms = max(0, int((time.monotonic() - attempt_start) * 1000))
            if request_capture is not None:
                request_capture["classification"] = "provider"
                request_capture["provider_error_message"] = str(exc)
            _finish_attempt_timing(attempt_latency_ms)
            raise ProviderAdapterError(
                f"Ошибка ответа {provider}",
                category="provider",
                provider_error_message=str(exc),
                proxy_used=route.is_proxied,
                proxy_source=route.proxy_source,
            ) from exc
    raise ProviderAdapterError(
        f"Ошибка обращения к {provider}",
        category="provider",
        proxy_used=route.is_proxied,
        proxy_source=route.proxy_source,
    ) from last_error


async def call_openrouter(
    api_key: str,
    layout: AIRequestLayout,
    model: str,
    *,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    reasoning_effort: str | None = None,
    timeout: float = 60.0,
    operation: str = "chat",
    request_capture: dict | None = None,
    activity_tracker: Any | None = None,
    retries: int = 1,
    transport: httpx.AsyncBaseTransport | None = None,
) -> str:
    if not api_key:
        raise ProviderAdapterError("API ключ OpenRouter не задан", category="auth")
    payload = build_openrouter_payload(
        layout,
        model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
    )
    data = await _post_json(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload=payload,
        timeout=timeout,
        provider="OpenRouter",
        operation=operation,
        request_capture=request_capture,
        activity_tracker=activity_tracker,
        retries=retries,
        transport=transport,
    )
    usage = _openrouter_usage_summary(data.get("usage"))
    if request_capture is not None and usage is not None:
        request_capture["usage"] = usage
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        safe_response = json.dumps({"finish_reason": None, "usage": usage}, ensure_ascii=False)
        if request_capture is not None:
            request_capture["finish_reason"] = None
            request_capture["classification"] = "empty_response"
            request_capture["provider_response_payload"] = safe_response
        raise ProviderAdapterError(
            "OpenRouter вернул пустой ответ",
            status=200,
            category="empty_response",
            finish_reason=None,
            provider_response_payload=safe_response,
            usage=usage,
        )
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    finish_reason = choices[0].get("finish_reason") if isinstance(choices[0], dict) else None
    if request_capture is not None:
        request_capture["finish_reason"] = finish_reason
    text = _extract_message_text(content)
    if not text:
        safe_response = json.dumps(
            {"finish_reason": finish_reason, "usage": usage},
            ensure_ascii=False,
        )
        if is_truncated_finish_reason(finish_reason):
            if request_capture is not None:
                request_capture["classification"] = "output_budget_exhausted"
                request_capture["provider_response_payload"] = safe_response
            raise ProviderAdapterError(
                "OpenRouter исчерпал бюджет output tokens",
                status=200,
                category="output_budget_exhausted",
                finish_reason=finish_reason,
                provider_response_payload=safe_response,
                usage=usage,
            )
        if request_capture is not None:
            request_capture["classification"] = "empty_response"
            request_capture["provider_response_payload"] = safe_response
        raise ProviderAdapterError(
            "OpenRouter вернул пустой текст",
            status=200,
            category="empty_response",
            finish_reason=finish_reason,
            provider_response_payload=safe_response,
            usage=usage,
        )
    return text


_perplexity_jitter_provider: Callable[[float, float], float] = random.uniform


def _get_perplexity_jitter(min_val: float, max_val: float) -> float:
    return _perplexity_jitter_provider(min_val, max_val)


def set_perplexity_jitter_provider(provider: Callable[[float, float], float] | None = None) -> None:
    global _perplexity_jitter_provider
    _perplexity_jitter_provider = provider if provider is not None else random.uniform


async def _post_perplexity_json(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    request_capture: dict | None,
    activity_tracker: Any | None = None,
    max_attempts: int = 2,
) -> dict[str, Any]:
    await _mark_activity(activity_tracker)
    if request_capture is not None:
        _capture_ai_request(
            request_capture,
            provider="Perplexity",
            endpoint=url,
            payload=_capture_payload(payload),
        )
    base_capture: dict[str, Any] | None = dict(request_capture) if request_capture is not None else None
    retry_attempts: list[dict[str, Any]] = []

    def _snapshot_public_capture() -> dict[str, Any] | None:
        if request_capture is None:
            return None
        return {k: v for k, v in request_capture.items() if not str(k).startswith("_")}

    def _reset_attempt_capture(
        *,
        waiting_for_retry: bool = False,
        wait_started_at: float | None = None,
        delay: float | None = None,
        backoff_status: dict[str, Any] | None = None,
    ) -> None:
        if request_capture is None or base_capture is None:
            return
        request_capture.clear()
        request_capture.update(base_capture)
        if retry_attempts:
            request_capture["_retry_attempts"] = list(retry_attempts)
        if waiting_for_retry:
            request_capture["_retry_wait_pending"] = True
            if wait_started_at is not None:
                request_capture["_retry_wait_started_at"] = wait_started_at
            if delay is not None:
                request_capture["_retry_wait_delay_ms"] = max(0, int(delay * 1000))
            if backoff_status:
                request_capture.update(backoff_status)

    def _finish_attempt_timing(latency_ms: int) -> None:
        if request_capture is not None:
            request_capture.pop("_current_attempt_started_at", None)
            request_capture.pop("_retry_wait_pending", None)
            request_capture.pop("_retry_wait_started_at", None)
            request_capture.pop("_retry_wait_delay_ms", None)
            request_capture["_final_attempt_latency_ms"] = latency_ms

    last_error: Exception | None = None
    start_time = time.monotonic()
    deadline = start_time + max(float(timeout), 0.1)
    for attempt in range(max_attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            duration_ms = round((time.monotonic() - start_time) * 1000, 2)
            if request_capture is not None:
                _populate_perplexity_diagnostics(
                    request_capture,
                    attempt_count=attempt,
                    duration_ms=duration_ms,
                    classification="timeout",
                    is_retryable=False,
                    will_retry=False,
                )
            if not retry_attempts:
                _finish_attempt_timing(0)
            raise ProviderAdapterError("Таймаут обращения к Perplexity", category="timeout") from last_error
        if attempt > 0:
            _reset_attempt_capture()
        attempt_start = time.monotonic()
        if request_capture is not None:
            request_capture.pop("_retry_wait_pending", None)
            request_capture.pop("_retry_wait_started_at", None)
            request_capture.pop("_retry_wait_delay_ms", None)
            request_capture.pop("_final_attempt_latency_ms", None)
            request_capture["_current_attempt_started_at"] = attempt_start
        try:
            route = resolve_provider_network_route("Perplexity")
            if request_capture is not None and "proxy_used" not in request_capture:
                request_capture["proxy_used"] = route.is_proxied
                request_capture["proxy_source"] = route.proxy_source
                if route.is_proxied and route.proxy_url:
                    request_capture["proxy_url"] = redact_proxy_url(route.proxy_url)
                if base_capture is not None and "proxy_used" not in base_capture:
                    base_capture["proxy_used"] = request_capture["proxy_used"]
                    base_capture["proxy_source"] = request_capture["proxy_source"]
                    if "proxy_url" in request_capture:
                        base_capture["proxy_url"] = request_capture["proxy_url"]
            client, _ = build_provider_http_client("Perplexity", timeout=remaining, route=route)
            async with client:
                response = await client.post(url, headers=headers, json=payload)
            attempt_end = time.monotonic()
            attempt_latency_ms = max(0, int((attempt_end - attempt_start) * 1000))
            try:
                data = response.json()
            except (TypeError, ValueError):
                data = {}
            raw_text = response.text if hasattr(response, "text") else ""
            duration_ms = round((attempt_end - start_time) * 1000, 2)

            if response.status_code >= 400:
                from ai_log_context import extract_provider_finish_reason, extract_provider_usage
                from provider_failures import parse_provider_failure
                category = _classify_perplexity_http_error(response.status_code, data, raw_text)
                failure = parse_provider_failure("Perplexity", "agent", response.status_code, data, response.headers)
                effective_category = failure.classification if failure else category
                data_dict = data if isinstance(data, dict) else {}
                resp_usage = extract_provider_usage(data_dict)
                resp_finish_reason = extract_provider_finish_reason(data_dict)
                err_msg = data_dict.get("error", {}).get("message") if isinstance(data_dict.get("error"), dict) else ""
                if not err_msg:
                    err_msg = raw_text[:200]
                error = ProviderAdapterError(
                    f"Perplexity API вернул HTTP {response.status_code}: {err_msg}",
                    status=response.status_code,
                    category=category,
                    request_id=failure.request_id if failure else None,
                    failure=failure,
                    finish_reason=resp_finish_reason,
                    usage=resp_usage,
                )
                is_retryable = failure.retryable if failure else False
                attempts_remain = (attempt + 1) < max_attempts
                delay = 0.0
                will_retry = False
                wait_started_at = attempt_end
                if is_retryable and attempts_remain:
                    delay = failure.retry_after_seconds if failure and failure.retry_after_seconds is not None else (
                        0.5 * (2 ** attempt) + _get_perplexity_jitter(0.0, 0.25)
                    )
                    wait_started_at = time.monotonic()
                    if wait_started_at + delay <= deadline:
                        will_retry = True

                _populate_perplexity_diagnostics(
                    request_capture,
                    status_code=response.status_code,
                    headers=response.headers,
                    data=data_dict,
                    attempt_count=attempt + 1,
                    duration_ms=duration_ms,
                    classification=effective_category,
                    is_retryable=is_retryable,
                    will_retry=will_retry,
                )

                if will_retry:
                    retry_diag = (
                        {**failure.diagnostics(), "http_attempt": attempt + 1, "will_retry": True}
                        if failure is not None
                        else {"classification": effective_category, "http_attempt": attempt + 1, "will_retry": True}
                    )
                    retry_attempts.append({
                        "latency_ms": attempt_latency_ms,
                        "http_status": response.status_code,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "error_classification": effective_category,
                        "finish_reason": resp_finish_reason,
                        "usage": resp_usage,
                        "diagnostics": retry_diag,
                        "provider_response_payload": None,
                        "request_capture": _snapshot_public_capture(),
                    })
                    _reset_attempt_capture(
                        waiting_for_retry=True,
                        wait_started_at=wait_started_at,
                        delay=delay,
                        backoff_status={
                            "attempt_count": attempt + 1,
                            "classification": effective_category,
                            "is_retryable": is_retryable,
                            "will_retry": True,
                        },
                    )
                    await asyncio.sleep(delay)
                    continue
                _finish_attempt_timing(attempt_latency_ms)
                raise error

            if not isinstance(data, dict):
                _populate_perplexity_diagnostics(
                    request_capture,
                    status_code=response.status_code,
                    headers=response.headers,
                    attempt_count=attempt + 1,
                    duration_ms=duration_ms,
                    classification="invalid_response",
                    is_retryable=False,
                    will_retry=False,
                )
                _finish_attempt_timing(attempt_latency_ms)
                raise ProviderAdapterError("Perplexity вернул некорректный JSON", status=response.status_code, category="invalid_response")

            _populate_perplexity_diagnostics(
                request_capture,
                status_code=response.status_code,
                headers=response.headers,
                data=data,
                attempt_count=attempt + 1,
                duration_ms=duration_ms,
                classification="success",
                is_retryable=False,
                will_retry=False,
            )
            _finish_attempt_timing(attempt_latency_ms)
            return data
        except ProviderAdapterError:
            raise
        except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
            # SAFE pre-dispatch failure: request was not transmitted
            last_error = exc
            attempt_end = time.monotonic()
            attempt_latency_ms = max(0, int((attempt_end - attempt_start) * 1000))
            duration_ms = round((attempt_end - start_time) * 1000, 2)
            category = "timeout" if isinstance(exc, httpx.ConnectTimeout) else "network_connection"
            is_retryable = True
            attempts_remain = (attempt + 1) < max_attempts
            delay = 0.0
            will_retry = False
            wait_started_at = attempt_end
            if attempts_remain:
                delay = 0.5 * (2 ** attempt) + _get_perplexity_jitter(0.0, 0.25)
                wait_started_at = time.monotonic()
                if wait_started_at + delay <= deadline:
                    will_retry = True

            if request_capture is not None:
                _populate_perplexity_diagnostics(
                    request_capture,
                    attempt_count=attempt + 1,
                    duration_ms=duration_ms,
                    classification=category,
                    is_retryable=is_retryable,
                    will_retry=will_retry,
                )
            if will_retry:
                retry_attempts.append({
                    "latency_ms": attempt_latency_ms,
                    "http_status": None,
                    "error_type": type(exc).__name__,
                    "error_message": f"Ошибка подключения к Perplexity: {exc}",
                    "error_classification": category,
                    "finish_reason": None,
                    "usage": None,
                    "diagnostics": {
                        "classification": category,
                        "http_attempt": attempt + 1,
                        "will_retry": True,
                        "retryable": True,
                    },
                    "provider_response_payload": None,
                    "request_capture": _snapshot_public_capture(),
                })
                _reset_attempt_capture(
                    waiting_for_retry=True,
                    wait_started_at=wait_started_at,
                    delay=delay,
                    backoff_status={
                        "attempt_count": attempt + 1,
                        "classification": category,
                        "is_retryable": is_retryable,
                        "will_retry": True,
                    },
                )
                await asyncio.sleep(delay)
                continue
            _finish_attempt_timing(attempt_latency_ms)
            raise ProviderAdapterError(f"Ошибка подключения к Perplexity: {exc}", category=category) from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            # UNCERTAIN post-dispatch timeout: do NOT automatically resend paid generation!
            attempt_end = time.monotonic()
            attempt_latency_ms = max(0, int((attempt_end - attempt_start) * 1000))
            duration_ms = round((attempt_end - start_time) * 1000, 2)
            if request_capture is not None:
                _populate_perplexity_diagnostics(
                    request_capture,
                    attempt_count=attempt + 1,
                    duration_ms=duration_ms,
                    classification="timeout",
                    is_retryable=False,
                    will_retry=False,
                )
            _finish_attempt_timing(attempt_latency_ms)
            raise ProviderAdapterError("Таймаут ожидания ответа Perplexity", category="timeout") from exc
        except httpx.NetworkError as exc:
            # UNCERTAIN post-dispatch network error: do NOT automatically resend paid generation!
            attempt_end = time.monotonic()
            attempt_latency_ms = max(0, int((attempt_end - attempt_start) * 1000))
            duration_ms = round((attempt_end - start_time) * 1000, 2)
            if request_capture is not None:
                _populate_perplexity_diagnostics(
                    request_capture,
                    attempt_count=attempt + 1,
                    duration_ms=duration_ms,
                    classification="network_connection",
                    is_retryable=False,
                    will_retry=False,
                )
            _finish_attempt_timing(attempt_latency_ms)
            raise ProviderAdapterError("Ошибка сети Perplexity", category="network_connection") from exc
        except Exception as exc:
            attempt_end = time.monotonic()
            attempt_latency_ms = max(0, int((attempt_end - attempt_start) * 1000))
            duration_ms = round((attempt_end - start_time) * 1000, 2)
            if request_capture is not None:
                _populate_perplexity_diagnostics(
                    request_capture,
                    attempt_count=attempt + 1,
                    duration_ms=duration_ms,
                    classification="provider",
                    is_retryable=False,
                    will_retry=False,
                )
            _finish_attempt_timing(attempt_latency_ms)
            raise ProviderAdapterError(f"Ошибка обращения к Perplexity: {exc}", category="provider") from exc
    raise ProviderAdapterError("Ошибка обращения к Perplexity", category="provider") from last_error


async def call_perplexity(
    api_key: str,
    layout: AIRequestLayout,
    preset_or_model: str | None = None,
    *,
    preset: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    timeout: float = 90.0,
    request_capture: dict | None = None,
    activity_tracker: Any | None = None,
    max_attempts: int = 2,
) -> str:
    if not api_key:
        raise ProviderAdapterError("API ключ Perplexity не задан", category="auth")
    payload = build_perplexity_payload(
        layout,
        preset_or_model=preset_or_model,
        preset=preset,
        model=model,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )
    data = await _post_perplexity_json(
        "https://api.perplexity.ai/v1/agent",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        payload=payload,
        timeout=timeout,
        request_capture=request_capture,
        activity_tracker=activity_tracker,
        max_attempts=max_attempts,
    )
    return format_perplexity_response(data, request_capture=request_capture)


async def call_deepgram(
    api_key: str,
    file_bytes: bytes,
    filename: str,
    *,
    model: str = DEEPGRAM_DEFAULT_MODEL,
    timeout: float = 600.0,
    request_capture: dict | None = None,
    activity_tracker: Any | None = None,
) -> str:
    from audio_transcription import (
        DEEPGRAM_MAX_FILE_BYTES,
        UnsupportedAudioFormatError,
        resolve_audio_mime_type,
    )

    if not api_key:
        raise ProviderAdapterError("API ключ Deepgram не задан", category="auth")
    if not file_bytes:
        raise ProviderAdapterError("Пустой аудиофайл", category="invalid_request")
    if len(file_bytes) > DEEPGRAM_MAX_FILE_BYTES:
        raise ProviderAdapterError("Размер аудиофайла превышает лимит Deepgram (2 ГБ)", category="invalid_request")
    if model not in DEEPGRAM_TRANSCRIPTION_MODELS:
        raise ProviderAdapterError("Недопустимая модель Deepgram", category="invalid_model")
    try:
        mime_type = resolve_audio_mime_type("Deepgram", filename)
    except UnsupportedAudioFormatError as exc:
        raise ProviderAdapterError(str(exc), category="invalid_request") from exc
    params = {"model": model, "smart_format": "true"}
    if model == "nova-2":
        params["detect_language"] = "true"
    else:
        params["language"] = "multi"
    endpoint = "https://api.deepgram.com/v1/listen?" + urlencode(params)
    if request_capture is not None:
        payload = {"model": model, "smart_format": True}
        if model == "nova-2":
            payload["detect_language"] = True
        else:
            payload["language"] = "multi"
        _capture_ai_request(
            request_capture,
            provider="Deepgram",
            endpoint=endpoint,
            payload=payload,
        )
    last_error: Exception | None = None
    await _mark_activity(activity_tracker)
    deadline = time.monotonic() + max(float(timeout), 0.1)
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ProviderAdapterError("Таймаут обращения к Deepgram", category="timeout") from last_error
        route = resolve_provider_network_route("Deepgram")
        if request_capture is not None and "proxy_used" not in request_capture:
            request_capture["proxy_used"] = route.is_proxied
            request_capture["proxy_source"] = route.proxy_source
            if route.is_proxied and route.proxy_url:
                request_capture["proxy_url"] = redact_proxy_url(route.proxy_url)
        try:
            client, _ = build_provider_http_client("Deepgram", timeout=remaining, route=route)
            async with client:
                response = await client.post(
                    endpoint,
                    headers={"Authorization": f"Token {api_key}", "Content-Type": mime_type},
                    content=file_bytes,
                )
            from provider_failures import parse_provider_failure
            json_parse_error: Exception | None = None
            try:
                data = response.json()
            except (ValueError, TypeError) as exc:
                data = {}
                json_parse_error = exc
            failure = parse_provider_failure("Deepgram", "transcription", response.status_code, data, getattr(response, "headers", None) or {})
            if failure is not None:
                legacy_category = "server_error" if failure.classification == "provider_5xx" else failure.classification
                error = ProviderAdapterError(f"Deepgram: {failure.provider_error_message or failure.detail_code}", category=legacy_category, failure=failure)
                if request_capture is not None:
                    request_capture.update(failure.diagnostics())
                delay = failure.retry_after_seconds if failure.retry_after_seconds is not None else 0.5
                if failure.retryable and attempt == 0 and delay <= 5.0 and time.monotonic() + delay < deadline:
                    await asyncio.sleep(delay)
                    continue
                raise error
            if json_parse_error is not None or not isinstance(data, dict):
                raise ProviderAdapterError("Deepgram вернул некорректный ответ", status=response.status_code, category="malformed_response") from json_parse_error
            results = data.get("results")
            channels = results.get("channels") if isinstance(results, dict) else None
            first_channel = channels[0] if isinstance(channels, list) and channels else None
            alternatives = first_channel.get("alternatives") if isinstance(first_channel, dict) else None
            first_alt = alternatives[0] if isinstance(alternatives, list) and alternatives else None
            transcript = first_alt.get("transcript", "") if isinstance(first_alt, dict) else ""
            if not isinstance(transcript, str) or not transcript.strip():
                raise ProviderAdapterError("Deepgram вернул пустую транскрипцию", status=response.status_code, category="empty_response")
            if request_capture is not None:
                request_capture["http_status"] = response.status_code
            return transcript.strip()
        except ProviderAdapterError:
            raise
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_error = exc
            if attempt == 0:
                await asyncio.sleep(0)
                continue
            if isinstance(exc, httpx.TimeoutException):
                raise ProviderAdapterError("Таймаут обращения к Deepgram", category="timeout") from exc
            raise ProviderAdapterError("Ошибка сети Deepgram", category="network") from exc
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            raise ProviderAdapterError("Deepgram вернул некорректный ответ", category="malformed_response") from exc
    raise ProviderAdapterError("Ошибка обращения к Deepgram", category="provider") from last_error


async def verify_openrouter_catalog(
    timeout: float = 20.0,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    request_capture: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from provider_failures import normalize_exception, parse_provider_failure, safe_message

    try:
        client, _ = build_provider_http_client("OpenRouter", timeout=timeout, transport=transport)
        async with client:
            response = await client.get("https://openrouter.ai/api/v1/models")
            try:
                payload = response.json()
            except (TypeError, ValueError):
                payload = {}
            failure = parse_provider_failure(
                "OpenRouter",
                "catalog",
                response.status_code,
                payload,
                getattr(response, "headers", None) or {},
            )
            if failure is None and response.status_code == 200 and (
                not isinstance(payload, dict) or not isinstance(payload.get("data"), list)
            ):
                failure = parse_provider_failure(
                    "OpenRouter",
                    "catalog",
                    response.status_code,
                    {"error": {"code": "invalid_response", "message": "catalog response is not an object"}},
                    getattr(response, "headers", None) or {},
                )
            if failure is not None:
                if request_capture is not None:
                    request_capture.update(failure.diagnostics())
                raise ProviderAdapterError(
                    f"OpenRouter catalog unavailable: {failure.provider_error_message or failure.detail_code}",
                    status=response.status_code,
                    category=failure.classification,
                    provider_error_message=failure.provider_error_message or safe_message(payload),
                    request_id=failure.request_id,
                    failure=failure,
                )

            live = {
                str(item.get("id")): item
                for item in payload.get("data", [])
                if isinstance(item, dict) and item.get("id")
            }
            def _extract_endpoints_list(body: Any) -> list[dict[str, Any]]:
                if not isinstance(body, dict):
                    return []
                data_obj = body.get("data")
                if isinstance(data_obj, dict):
                    raw_eps = data_obj.get("endpoints") or []
                elif isinstance(data_obj, list):
                    raw_eps = data_obj
                else:
                    raw_eps = body.get("endpoints") or []
                return [ep for ep in raw_eps if isinstance(ep, dict)]

            async def _fetch_endpoints_for(slug: str) -> dict[str, Any]:
                endpoint_url = f"https://openrouter.ai/api/v1/models/{slug}/endpoints"
                try:
                    endpoint_response = await client.get(endpoint_url)
                    try:
                        endpoint_body = endpoint_response.json()
                    except (TypeError, ValueError):
                        endpoint_body = {}
                    return {"status": endpoint_response.status_code, "body": endpoint_body}
                except Exception as exc:
                    return {"status": None, "body": {}, "error": str(exc)}

            endpoint_payloads: dict[str, dict[str, Any]] = {}
            for model_id in OPENROUTER_MODEL_SPECS:
                live_item = live.get(model_id)
                if live_item is None:
                    continue
                fetched = await _fetch_endpoints_for(model_id)
                alias_target = live_item.get("alias_target")
                alias_slug = (
                    str(alias_target.get("slug")).strip()
                    if isinstance(alias_target, dict) and alias_target.get("slug")
                    else None
                )
                if not _extract_endpoints_list(fetched.get("body")) and alias_slug and alias_slug != model_id:
                    fetched = await _fetch_endpoints_for(alias_slug)
                    fetched["alias_target_slug"] = alias_slug
                endpoint_payloads[model_id] = fetched
    except ProviderAdapterError:
        raise
    except Exception as exc:
        failure = normalize_exception(exc, "OpenRouter", "catalog")
        if request_capture is not None:
            request_capture.update(failure.diagnostics())
        raise ProviderAdapterError(
            f"OpenRouter catalog request failed: {failure.provider_error_message or failure.detail_code}",
            status=failure.http_status,
            category=failure.classification,
            provider_error_message=failure.provider_error_message,
            request_id=failure.request_id,
            failure=failure,
        ) from exc

    result: dict[str, Any] = {}
    for model_id, spec in OPENROUTER_MODEL_SPECS.items():
        item = live.get(model_id)
        if item is None:
            result[model_id] = {"exists": False}
            continue
        architecture = item.get("architecture") or {}
        modalities = set(architecture.get("input_modalities") or [])
        live_context = item.get("context_length")
        live_top_provider_output = (item.get("top_provider") or {}).get("max_completion_tokens")
        live_status = str(item.get("status") or "active")
        expiration_date = item.get("expiration_date")
        supported_parameters = tuple(sorted(str(value) for value in item.get("supported_parameters") or ()))
        live_reasoning = item.get("reasoning") if isinstance(item.get("reasoning"), dict) else None
        live_reasoning_present = live_reasoning is not None or "reasoning" in supported_parameters
        live_supported_efforts_present = live_reasoning is not None and "supported_efforts" in live_reasoning
        live_reasoning_supports_max_tokens_present = live_reasoning is not None and "supports_max_tokens" in live_reasoning
        live_reasoning_supports_max_tokens = (
            live_reasoning.get("supports_max_tokens")
            if live_reasoning_supports_max_tokens_present
            else None
        )
        mismatches: list[str] = []
        if spec.text != ("text" in modalities):
            mismatches.append("text")
        if ("image" in modalities) != spec.vision:
            mismatches.append("vision")
        if ("audio" in modalities) != spec.audio_input:
            mismatches.append("audio_input")
        if live_context != spec.context_limit:
            mismatches.append("context_limit")
        if live_status.lower() in {"deprecated", "decommissioned", "disabled"}:
            mismatches.append("status")
        if expiration_date:
            try:
                if date.fromisoformat(str(expiration_date)) <= date.today():
                    mismatches.append("expiration_date")
            except ValueError:
                mismatches.append("expiration_date")

        endpoint_info = endpoint_payloads.get(model_id) or {}
        endpoint_body = endpoint_info.get("body") if isinstance(endpoint_info.get("body"), dict) else {}
        alias_target_slug = endpoint_info.get("alias_target_slug")
        if not alias_target_slug and isinstance(item.get("alias_target"), dict) and item["alias_target"].get("slug"):
            alias_target_slug = str(item["alias_target"]["slug"]).strip()
        endpoints = _extract_endpoints_list(endpoint_body)
        active_endpoints = [endpoint for endpoint in endpoints if openrouter_endpoint_is_active(endpoint)]
        contracts = openrouter_request_contracts(model_id)
        contract_max_limits: dict[str, list[int]] = {}
        contract_counts: dict[str, int] = {}
        contract_requirements: dict[str, list[list[str]]] = {}
        contract_missing_limits: dict[str, bool] = {}
        all_contract_maxes: list[int] = []
        all_known_limits: list[int] = []
        incomplete_contracts = []

        def endpoint_completion_limit(endpoint: dict[str, Any]) -> int | None:
            value = endpoint.get("max_completion_tokens")
            if isinstance(value, bool):
                return None
            if isinstance(value, int):
                return value if value > 0 else None
            if isinstance(value, float) and math.isfinite(value) and value.is_integer() and value > 0:
                return int(value)
            return None

        # Per OpenRouter provider selection docs, setting max_tokens routes
        # only to providers supporting a response of that length. Therefore a
        # contract's routable ceiling is the maximum (not minimum) among its
        # active compatible endpoints.
        for contract in contracts:
            compatible = [
                endpoint
                for endpoint in active_endpoints
                if openrouter_endpoint_supports_contract(endpoint, contract)
            ]
            limits = [
                limit
                for endpoint in compatible
                if (limit := endpoint_completion_limit(endpoint)) is not None
            ]
            contract_key = contract.reasoning_mode
            contract_max_limits.setdefault(contract_key, [])
            contract_counts[contract_key] = max(contract_counts.get(contract_key, 0), len(compatible))
            requirements = contract_requirements.setdefault(contract_key, [])
            if list(contract.required_parameters) not in requirements:
                requirements.append(list(contract.required_parameters))
            if limits:
                contract_ceiling = max(limits)
                contract_max_limits[contract_key].append(contract_ceiling)
                all_contract_maxes.append(contract_ceiling)
                all_known_limits.extend(limits)
            else:
                contract_missing_limits[contract_key] = True
                incomplete_contracts.append(contract)
        endpoint_max_by_mode = {
            mode: None if contract_missing_limits.get(mode) or not limits else min(limits)
            for mode, limits in contract_max_limits.items()
        }
        endpoint_max_limit = min(all_contract_maxes) if not incomplete_contracts and all_contract_maxes else None
        endpoint_min_limit = min(all_known_limits) if all_known_limits else None
        if endpoint_max_limit is None:
            mismatches.append("endpoint_max_output_limit")
        elif spec.output_limit > endpoint_max_limit:
            mismatches.append("configured_output_limit")
        for mode, mode_limit in endpoint_max_by_mode.items():
            if mode_limit is None or spec.output_limit > mode_limit:
                mismatch = f"endpoint_max_output_limit:{mode}"
                if mismatch not in mismatches:
                    mismatches.append(mismatch)

        static_reasoning = spec.reasoning
        if static_reasoning and not live_reasoning_present:
            mismatches.append("reasoning/support")
        elif static_reasoning and live_reasoning is None:
            mismatches.append("reasoning/metadata")
        elif static_reasoning and live_reasoning_present:
            live_efforts = live_reasoning.get("supported_efforts") if live_reasoning else None
            if static_reasoning.supported_efforts_present != live_supported_efforts_present:
                mismatches.append("reasoning/supported_efforts")
            elif static_reasoning.supported_efforts_present and set(static_reasoning.supported_efforts or ()) != set(live_efforts or ()):
                mismatches.append("reasoning/supported_efforts")
            for field_name in ("mandatory", "default_enabled", "default_effort"):
                expected = getattr(static_reasoning, field_name)
                observed = live_reasoning.get(field_name) if live_reasoning else None
                if expected is not None and observed != expected:
                    mismatches.append(f"reasoning/{field_name}")
            if static_reasoning.supports_max_tokens_present != live_reasoning_supports_max_tokens_present:
                mismatches.append("reasoning/supports_max_tokens")
            elif static_reasoning.supports_max_tokens_present and static_reasoning.supports_max_tokens != live_reasoning_supports_max_tokens:
                mismatches.append("reasoning/supports_max_tokens")
            live_can_disable = not bool(live_reasoning.get("mandatory")) if live_reasoning else False
            if static_reasoning.can_disable != live_can_disable:
                mismatches.append("reasoning/can_disable")
        if spec.temperature != ("temperature" in supported_parameters):
            mismatches.append("temperature")
        result[model_id] = {
            "exists": True,
            "request_model_id": model_id,
            "canonical_slug": item.get("canonical_slug"),
            "alias_target_slug": alias_target_slug,
            "text": "text" in modalities,
            "vision": "image" in modalities,
            "audio_input": "audio" in modalities,
            "input_modalities": sorted(modalities),
            "context_limit": live_context,
            "top_provider_output_limit": live_top_provider_output,
            "observed_top_provider_output_limit": live_top_provider_output,
            "output_limit": spec.output_limit,
            "configured_output_limit": spec.output_limit,
            "endpoint_max_output_limit": endpoint_max_limit,
            "endpoint_max_output_limits_by_mode": endpoint_max_by_mode,
            "endpoint_min_output_limit": endpoint_min_limit,
            "active_endpoint_count": len(active_endpoints),
            "compatible_endpoint_counts_by_mode": contract_counts,
            "request_parameters_by_mode": contract_requirements,
            "supported_parameters": list(supported_parameters),
            "reasoning": live_reasoning,
            "reasoning_present": live_reasoning_present,
            "supported_efforts_present": live_supported_efforts_present,
            "supported_efforts": live_reasoning.get("supported_efforts") if live_supported_efforts_present else None,
            "mandatory": live_reasoning.get("mandatory") if live_reasoning else None,
            "default_enabled": live_reasoning.get("default_enabled") if live_reasoning else None,
            "default_effort": live_reasoning.get("default_effort") if live_reasoning else None,
            "outer_max_tokens_supported": "max_tokens" in supported_parameters,
            "reasoning_supports_max_tokens_present": live_reasoning_supports_max_tokens_present,
            "reasoning_supports_max_tokens": live_reasoning_supports_max_tokens,
            "can_disable": not bool(live_reasoning.get("mandatory")) if live_reasoning else False,
            "temperature_supported": "temperature" in supported_parameters,
            "status": live_status,
            "expiration_date": expiration_date,
            "matches_static": not mismatches,
            "mismatches": mismatches,
        }
    return result


async def check_openrouter_key(
    api_key: str,
    timeout: float = 15.0,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Inspect OpenRouter key details via GET https://openrouter.ai/api/v1/key.

    Contract notice:
    - Official OpenRouter endpoint is GET /api/v1/key (not /api/v1/auth/key).
    - 'limit' being None indicates that NO limit is configured for this specific API key.
      It does NOT imply that the underlying account has credits or sufficient balance!
    - Full account balance check requires /api/v1/credits with a management key.
    - True operational recovery for OpenRouter cannot be determined by limit=null alone;
      it is confirmed exclusively by a successful operational call (e.g., HTTP 200 on chat/vision).
    """
    if not api_key or not str(api_key).strip():
        raise ValueError("api_key is required")

    from provider_failures import parse_provider_failure

    client, _ = build_provider_http_client("OpenRouter", timeout=timeout, transport=transport)
    headers = {
        "Authorization": f"Bearer {str(api_key).strip()}",
        "Content-Type": "application/json",
    }
    async with client:
        response = await client.get("https://openrouter.ai/api/v1/key", headers=headers)
        try:
            payload = response.json()
        except (TypeError, ValueError):
            payload = {}

        failure = parse_provider_failure(
            "OpenRouter",
            "key_check",
            response.status_code,
            payload,
            getattr(response, "headers", None) or {},
        )
        if failure is not None:
            raise ProviderAdapterError(f"OpenRouter key check failed: {failure.detail_code}", failure=failure)

        data = payload.get("data") if isinstance(payload, dict) and isinstance(payload.get("data"), dict) else {}
        limit = data.get("limit")
        usage = data.get("usage")
        is_free_tier = data.get("is_free_tier", False)
        rate_limit = data.get("rate_limit")

        limit_val = float(limit) if limit is not None else None
        usage_val = float(usage) if usage is not None else None
        limit_remaining = (limit_val - usage_val) if (limit_val is not None and usage_val is not None) else None

        return {
            "key_limit": limit_val,
            "has_key_limit": limit_val is not None,
            "key_usage": usage_val,
            "key_limit_remaining": limit_remaining,
            "is_free_tier": bool(is_free_tier),
            "rate_limit": rate_limit,
            "raw_data": data,
        }

