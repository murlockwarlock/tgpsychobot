import html
import json
import logging
import os
import re
import traceback
from datetime import datetime, timedelta
from typing import Any, Sequence

from aiogram import Bot

from alert_cooldown import KeyedAlertCooldown
from database import get_all_admin_ids, async_session_maker, AIConfig


# Patterns for scrubbing secrets from error strings, URLs, and headers
_SECRET_PATTERNS = [
    (re.compile(r"([?&]key=)[^&\s'\"]+", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9_\-\.]{8,}", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(sk-[A-Za-z0-9_\-]{8,})", re.IGNORECASE), r"sk-[REDACTED]"),
    (re.compile(r"(AIza[0-9A-Za-z-_]{20,})", re.IGNORECASE), r"AIza[REDACTED]"),
    (re.compile(r"(api[_-]?key[\"'\s:=]+)[A-Za-z0-9_\-]{8,}", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(
            r"((?:password|passwd|secret|signature(?:value)?|token|access_token|client_secret|"
            r"merchant_password|merchant_pass[12]|pass[12]|authorization|shop_id)\s*[:=]\s*[\"']?)[^\"'\s,}&]+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
]

_SENSITIVE_EXTRA_KEY = re.compile(
    r"(?:password|passwd|secret|signature|token|api[_-]?key|authorization|credential)",
    re.IGNORECASE,
)


def sanitize_secret_values(text: str) -> str:
    """Scrub known secret tokens, query params, and API keys from diagnostic strings."""
    if not text:
        return ""
    result = str(text)
    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def _user_ref(user_id: int | None, username: str | None = None, full_name: str | None = None) -> str:
    if user_id is None:
        return "неизвестно"
    link = f"<a href='tg://user?id={user_id}'>перейти в профиль</a>"
    if username:
        return f"@{html.escape(username)} ({link})"
    name = html.escape(full_name) if full_name else str(user_id)
    return f"{name} ({link})"


def _shorten(value: str, limit: int = 1400) -> str:
    if len(value) <= limit:
        return value
    return f"{value[:limit]} ... [truncated]"


def exception_chain(exception: Exception | None, *, include_context: bool = True) -> list[Exception]:
    """Return a finite outer-to-inner exception chain."""
    if not isinstance(exception, BaseException):
        return []
    chain: list[Exception] = []
    seen: set[int] = set()
    current = exception
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = getattr(current, "__cause__", None)
        if current is None and include_context:
            current = getattr(chain[-1], "__context__", None)
    return chain


def root_cause_exception(
    exception: Exception | None,
    *,
    include_context: bool = True,
) -> Exception | None:
    """Choose the deepest meaningful exception without following cycles."""
    chain = exception_chain(exception, include_context=include_context)
    if not chain:
        return None
    meaningful = [item for item in chain if str(item).strip()]
    return meaningful[-1] if meaningful else chain[-1]


def exception_summary(exception: Exception, *, include_context: bool = True) -> str:
    root = root_cause_exception(exception, include_context=include_context) or exception
    message = str(root).strip()
    return message or type(root).__name__


_ERROR_CLASS_DESCRIPTIONS = {
    "permission": "Нет разрешения на ресурс провайдера",
    "proxy_error": "Ошибка соединения через прокси",
    "provider_overloaded": "Провайдер временно перегружен",
    "provider_unavailable": "Провайдер временно недоступен",
    "invalid_request": "Некорректные параметры запроса",
    "invalid_model_or_resource": "Модель или ресурс недоступны",
    "context_limit": "Превышен допустимый размер запроса",
    "content_policy": "Запрос отклонён правилами обработки содержимого",
    "cancelled": "Запрос отменён",
    "network_ssl": "Ошибка SSL/TLS при обращении к провайдеру",
    "network_connection": "Ошибка сетевого соединения с провайдером",
    "timeout": "Провайдер не ответил вовремя",
    "auth": "Провайдер отклонил учетные данные или авторизацию",
    "forbidden_geo": "Провайдер запретил доступ или ограничил его по региону",
    "rate_limit": "Провайдер ограничил частоту запросов",
    "insufficient_balance_quota": "Недостаточно баланса, кредитов или квоты провайдера",
    "output_budget_exhausted": "Исчерпан лимит токенов вывода (output budget exhausted)",
    "provider_rejection": "Провайдер отклонил запрос или платеж",
    "provider_5xx": "Внутренняя ошибка или перегрузка сервиса провайдера",
    "empty_response": "Провайдер вернул пустой ответ",
    "invalid_response": "Провайдер вернул пустой или некорректный ответ",
    "configuration": "Ошибка конфигурации приложения или провайдера",
    "application_internal": "Внутренняя ошибка приложения",
    "unknown": "Неизвестная ошибка",
}

_GENERIC_PLACEHOLDER_BOT_NAMES: frozenset[str] = frozenset({
    "tgpsychobot",
    "psychobot",
    "maxbot",
})

_OPERATION_LABELS: dict[str, str] = {
    "chat": "Текстовый диалог",
    "vision": "Анализ изображения",
    "vision_orchestrator": "Анализ изображения",
    "transcription": "Распознавание речи (транскрибация)",
    "voice_transcription": "Распознавание речи (транскрибация)",
    "voice_transcription_balance": "Распознавание речи (транскрибация)",
    "voice_handler_unexpected": "Обработка голосового сообщения",
    "image_generation": "Генерация изображения",
    "image_edit": "Редактирование изображения",
    "edit_image": "Редактирование изображения",
    "account": "Баланс и аккаунт AI-провайдера",
    "check_credit_balance": "Проверка баланса AI-провайдера",
    "followup": "Автоматическое продолжение диалога",
    "ai_provider_fallback": "Текстовый диалог (переключение на резерв)",
    "process_buffered_messages": "Текстовый диалог",
    "process_buffered_messages_unexpected": "Текстовый диалог",
    "process_user_prompt": "Текстовый диалог",
    "process_user_prompt_balance": "Текстовый диалог",
    "process_user_prompt_unexpected": "Текстовый диалог",
    "card_interpretation": "Интерпретация карт",
    "buffered_card_interpretation": "Интерпретация карт",
    "message_card_interpretation": "Интерпретация карт",
}

_AI_PROVIDER_NAMES: frozenset[str] = frozenset({
    "deepseek",
    "openai",
    "openrouter",
    "gemini",
    "claude",
    "anthropic",
    "kie",
    "perplexity",
    "deepgram",
    "groq",
})

_ERROR_CLASS_ADMIN_GUIDANCE: dict[str, str] = {
    "auth": "Требуется вмешательство оператора: проверьте и обновите API-ключ провайдера в настройках ИИ бота.",
    "permission": "Требуется вмешательство оператора: проверьте права доступа (scopes/роли) API-ключа и разрешения аккаунта у провайдера.",
    "forbidden_geo": "Требуется вмешательство оператора: проверьте регион доступа, разрешённые IP и настройки прокси для этого провайдера.",
    "insufficient_balance_quota": "Требуется вмешательство оператора: пополните баланс, проверьте кредиты или лимиты расходов (spend limit / квоту) в кабинете провайдера.",
    "invalid_model_or_resource": "Требуется вмешательство оператора: выбранная модель недоступна или отключена — выберите актуальную модель в настройках ИИ бота.",
    "configuration": "Требуется вмешательство оператора: проверьте настройки ИИ бота — выбранного провайдера, модель, API-ключ и параметры запроса.",
    "timeout": "Если случай единичный — срочных действий не требуется. Если повторяется — проверьте доступность провайдера, прокси и настройте резервный провайдер.",
    "network_connection": "Если случай единичный — срочных действий не требуется. Если повторяется — проверьте сетевую доступность провайдера и прокси или переключите провайдера в настройках ИИ.",
    "network_ssl": "Если случай единичный — срочных действий не требуется. Если повторяется — проверьте SSL/TLS-соединение и прокси до провайдера.",
    "proxy_error": "Требуется проверка: проверьте работоспособность и параметры прокси-сервера для этого провайдера.",
    "rate_limit": "Провайдер временно ограничил частоту запросов (пополнение баланса не требуется). Если случай единичный — повторите запрос чуть позже; если повторяется — проверьте лимиты частоты (RPM/TPM) или подключите резервный провайдер.",
    "provider_overloaded": "Провайдер временно перегружен; обычно проходит само. При длительной проблеме переключите основного провайдера в настройках ИИ.",
    "provider_unavailable": "Сервис провайдера временно недоступен. При затяжном сбое проверьте статус провайдера или переключите провайдера в настройках ИИ.",
    "provider_5xx": "Внутренний сбой на стороне провайдера; обычно временный. Если повторяется — проверьте статус сервиса или переключите провайдера в настройках ИИ.",
    "empty_response": "Если случай единичный — срочных действий не требуется. Если повторяется — откройте «Логи запросов ИИ» в админке бота и проверьте выбранную модель.",
    "invalid_response": "Если случай единичный — срочных действий не требуется. Если повторяется — откройте «Логи запросов ИИ» и проверьте совместимость выбранной модели в настройках ИИ.",
    "output_budget_exhausted": "Если случай единичный — срочных действий не требуется. Если повторяется — откройте «Логи запросов ИИ», проверьте лимит max_tokens или выберите другую модель в настройках ИИ бота.",
    "context_limit": "Запрос превысил допустимый размер контекста модели. Если повторяется — сократите системный промпт или глубину истории диалога.",
    "content_policy": "Если случай единичный — срочных действий не требуется (сработал фильтр контента провайдера, это не поломка аккаунта или ключа). При частых срабатываниях проверьте системный промпт.",
    "provider_rejection": "Откройте «Логи запросов ИИ» и проверьте параметры запроса и выбранную модель в настройках ИИ бота.",
    "invalid_request": "Проверьте выбранную модель и параметры ИИ (температуру, лимиты, формат запроса) в настройках бота и разделе «Логи запросов ИИ».",
    "cancelled": "Если случай единичный — срочных действий не требуется. Если повторяется — проверьте раздел «Логи запросов ИИ», таймауты и стабильность соединения.",
    "application_internal": "Требуется проверка разработчиком: произошла внутренняя ошибка обработки. Откройте «Логи запросов ИИ» и логи сервера.",
    "unknown": "Срочных действий не требуется при единичном случае. Для точной диагностики откройте «Логи запросов ИИ» в админке бота; при повторении проверьте состояние провайдера или обратитесь к разработчику.",
}

_FALLBACK_CLASS_ADMIN_GUIDANCE: dict[str, str] = {
    "auth": "Требуется вмешательство оператора: основной провайдер остаётся неисправным — проверьте и обновите его API-ключ в настройках ИИ бота.",
    "permission": "Требуется вмешательство оператора: основной провайдер остаётся недоступным — проверьте права доступа (scopes/роли) его API-ключа и аккаунта.",
    "forbidden_geo": "Требуется вмешательство оператора: доступ к основному провайдеру ограничен по IP или региону — проверьте прокси или смените основного провайдера.",
    "insufficient_balance_quota": "Требуется вмешательство оператора: пополните баланс или проверьте лимиты/квоту основного провайдера, иначе запросы будут постоянно уходить на резерв.",
    "invalid_model_or_resource": "Требуется вмешательство оператора: модель основного провайдера недоступна — выберите актуальную модель в настройках ИИ бота.",
    "configuration": "Требуется вмешательство оператора: проверьте настройки основного провайдера, модель, параметры и API-ключ в настройках ИИ бота.",
    "timeout": "Срочных действий не требуется, если это разовый случай. Если повторяется — проверьте доступность основного провайдера и работу прокси.",
    "network_connection": "Срочных действий не требуется при единичном сбое. Если повторяется — проверьте сетевую доступность и прокси для основного провайдера.",
    "network_ssl": "Срочных действий не требуется при единичном сбое. Если повторяется — проверьте SSL/TLS-соединение и прокси до основного провайдера.",
    "proxy_error": "Срочных действий не требуется при единичном сбое. Если повторяется — проверьте работу прокси-сервера для основного провайдера.",
    "rate_limit": "Срочных действий не требуется при разовом всплеске нагрузки (пополнение баланса не требуется). Если повторяется — проверьте тарифные лимиты частоты (RPM/TPM) основного провайдера.",
    "provider_overloaded": "Срочных действий не требуется — перегрузка на стороне основного провайдера обычно временная. Если затянется — проверьте его статус.",
    "provider_unavailable": "Срочных действий не требуется при кратковременном сбое. Если повторяется — проверьте статус основного провайдера.",
    "provider_5xx": "Срочных действий не требуется — сбой на стороне серверов основного провайдера обычно временный. При повторении проверьте его статус.",
    "empty_response": "Срочных действий не требуется, если это разовый случай. Если повторяется — откройте «Логи запросов ИИ» в админке бота и проверьте выбранную модель основного провайдера.",
    "invalid_response": "Срочных действий не требуется при единичном сбое. Если повторяется — откройте «Логи запросов ИИ» и проверьте выбранную модель основного провайдера.",
    "output_budget_exhausted": "Если случай единичный — срочных действий не требуется. Если повторяется — откройте «Логи запросов ИИ», проверьте лимит max_tokens или модель основного провайдера в настройках ИИ.",
    "context_limit": "Срочных действий не требуется при единичном случае. Если повторяется — проверьте длину промпта и историю диалога.",
    "content_policy": "Срочных действий не требуется — сработал фильтр контента основного провайдера (это не поломка аккаунта или ключа). При частых срабатываниях проверьте промпт.",
    "provider_rejection": "Срочных действий не требуется при единичном случае. Если повторяется — откройте «Логи запросов ИИ» и проверьте настройки основного провайдера.",
    "invalid_request": "Если повторяется — откройте «Логи запросов ИИ» и проверьте параметры запроса и модель основного провайдера в настройках ИИ.",
    "cancelled": "Срочных действий не требуется при единичном сбое. Если повторяется — проверьте «Логи запросов ИИ», таймауты и стабильность сети.",
    "application_internal": "Рекомендуется проверить «Логи запросов ИИ» и логи сервера — возможна внутренняя ошибка обработки основного провайдера.",
    "unknown": "Срочных действий не требуется, если это единичный случай. Для точной диагностики откройте «Логи запросов ИИ» в админке бота.",
}

_NON_OPERATOR_DETAIL_CODES: frozenset[str] = frozenset({
    "openrouter_in_flight_budget",
})

_SPEND_LIMIT_DETAIL_CODES: frozenset[str] = frozenset({
    "spend_limit",
    "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded",
    "organization_usage_limit_exceeded",
    "billing_or_spend_limit",
})

_QUOTA_DETAIL_CODES: frozenset[str] = frozenset({
    "quota_exceeded",
    "insufficient_quota",
})

_CREDIT_BALANCE_DETAIL_CODES: frozenset[str] = frozenset({
    "credit_balance_exhausted",
    "payment_required",
    "billing_error",
    "billing_or_credit_exhaustion",
    "asr_payment_required",
    "insufficient_balance",
    "402",
})

_IMAGE_INPUT_DETAIL_CODES: frozenset[str] = frozenset({
    "invalid_image",
    "image_too_large",
    "image_too_small",
    "unsupported_image_format",
    "image_not_found",
    "image_download_failed",
})

_PERPLEXITY_PENDING_DETAIL_CODES: frozenset[str] = frozenset({
    "queued",
    "in_progress",
})

_SAFE_EXTRA_DETAIL_CODES: frozenset[str] = frozenset({
    "queued",
    "in_progress",
    "incomplete",
    "internal_server_error",
    "fallback_api_key_missing",
    "fallback_configuration_incomplete",
    "length",
})

_NOT_CALLED_DETAIL_CODES: frozenset[str] = frozenset({
    "fallback_api_key_missing",
    "fallback_configuration_incomplete",
})

_SAFE_OPERATION_TOKENS: frozenset[str] = frozenset({
    "chat",
    "vision",
    "transcription",
    "image_generation",
    "image_edit",
    "edit_image",
    "followup",
    "account",
    "check_credit_balance",
})

_SAFE_CLASSIFICATION_SOURCES: frozenset[str] = frozenset({
    "provider_structured",
    "http_status_fallback",
    "transport",
    "sdk_typed_exception",
    "message_fallback",
    "unverified",
})


def _extract_provider_failure(err_target: Any, *, include_context: bool = False) -> Any | None:
    """Extract an existing typed ProviderFailure from an object or explicit __cause__ chain without crossing __context__."""
    from provider_failures import ProviderFailure

    if isinstance(err_target, ProviderFailure):
        return err_target
    if isinstance(err_target, BaseException):
        for item in exception_chain(err_target, include_context=include_context):
            if isinstance(item, ProviderFailure):
                return item
            attached = getattr(item, "failure", None)
            if isinstance(attached, ProviderFailure):
                return attached
    return None


def _format_retry_after_seconds(value: float | int | None) -> str | None:
    """Format retry_after_seconds safely as a concise Russian-friendly number string."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not (num > 0) or num == float("inf") or num != num:
        return None
    if num >= 10 or abs(num - round(num)) < 0.05:
        return str(int(round(num)))
    return f"{num:.1f}"


def _extract_kie_stage_hint(
    provider: str | None,
    *,
    failure: Any = None,
    operation: str | None = None,
) -> str:
    """Return a strict allowlisted Russian sub-stage label for KIE async/multistage operations."""
    eff_provider = str(provider or (getattr(failure, "provider", None) if failure is not None else "") or "").strip().lower()
    if eff_provider != "kie":
        return ""
    raw_op = str(
        (getattr(failure, "operation", None) if failure is not None else "")
        or operation
        or ""
    ).strip().lower()
    if not raw_op:
        return ""
    if "upload" in raw_op or "загрузки файла" in raw_op:
        return "этап загрузки файла в KIE"
    if "task creation" in raw_op or "createtask" in raw_op or "создания задачи" in raw_op:
        return "этап создания асинхронной задачи KIE"
    if "polling" in raw_op or "recordinfo" in raw_op or "task failed" in raw_op:
        return "этап выполнения асинхронной задачи KIE"
    if "image_download" in raw_op or "download" in raw_op:
        return "этап скачивания результата из KIE"
    if "multimodal" in raw_op:
        return "этап KIE Multimodal API"
    if "chat api" in raw_op:
        return "этап KIE Chat API"
    return ""


def _resolve_failure_flags(
    classification: str | None,
    *,
    failure: Any = None,
    detail_code: str | None = None,
    operator_action_required: bool | None = None,
    retryable: bool | None = None,
    transient: bool | None = None,
    retry_after_seconds: float | None = None,
    evidence_tier: str | None = None,
    classification_source: str | None = None,
) -> tuple[bool, bool, bool, float | None]:
    """
    Resolve (is_operator_action, is_retryable, is_transient, retry_after_sec)
    strictly honoring individual ProviderFailure flags instead of inferring solely from classification.
    """
    from provider_failures import OPERATOR_CLASSES, RETRYABLE_CLASSES, canonical_classification

    raw_cls = str(classification or (getattr(failure, "classification", None) if failure is not None else "") or "").strip().lower()
    canon = canonical_classification(raw_cls) if raw_cls not in ("", "fallback_recovery", "provider_failure", "low_credit_warning") else "unknown"
    eff_detail = str(detail_code or (getattr(failure, "detail_code", None) if failure is not None else "") or "").strip().lower()
    eff_retry_after = retry_after_seconds
    if eff_retry_after is None and failure is not None:
        eff_retry_after = getattr(failure, "retry_after_seconds", None)

    if failure is not None:
        f_op = getattr(failure, "operator_action_required", None)
        f_retry = getattr(failure, "retryable", None)
        f_trans = getattr(failure, "transient", None)
        eff_op = bool(f_op) if operator_action_required is None else bool(operator_action_required)
        eff_retry = bool(f_retry) if retryable is None else bool(retryable)
        eff_trans = bool(f_trans) if transient is None else bool(transient)
        if eff_detail in _NON_OPERATOR_DETAIL_CODES and operator_action_required is None:
            eff_op = False
        return eff_op, eff_retry, eff_trans, eff_retry_after

    if eff_detail in _NON_OPERATOR_DETAIL_CODES:
        return (
            False if operator_action_required is None else bool(operator_action_required),
            True if retryable is None else bool(retryable),
            True if transient is None else bool(transient),
            eff_retry_after,
        )

    is_inferred = (
        str(evidence_tier or "").strip().upper() == "INFERRED_MESSAGE"
        or eff_detail.startswith("inferred_")
        or (str(classification_source or "").strip().lower() == "message_fallback" and not eff_detail)
    )
    if is_inferred:
        eff_op = False if operator_action_required is None else bool(operator_action_required)
    else:
        eff_op = (canon in OPERATOR_CLASSES) if operator_action_required is None else bool(operator_action_required)
    eff_retry = (canon in RETRYABLE_CLASSES) if retryable is None else bool(retryable)
    eff_trans = eff_retry if transient is None else bool(transient)
    return eff_op, eff_retry, eff_trans, eff_retry_after


def _sanitize_optional_tech_code(code: Any) -> str | None:
    """Return an allowlisted technical code safe for display, or None if untrusted/empty."""
    from provider_failures import CANONICAL_CLASSES, KNOWN_EXCEPTION_NAMES, KNOWN_TECHNICAL_CODES

    if code is None:
        return None
    s = str(code).strip()
    if not s:
        return None
    s_lower = s.lower()
    if s in KNOWN_EXCEPTION_NAMES or s_lower in KNOWN_TECHNICAL_CODES or s_lower in CANONICAL_CLASSES or s_lower in _SAFE_EXTRA_DETAIL_CODES:
        return s[:64]
    if s.isdigit() and len(s) == 3 and 400 <= int(s) <= 599:
        return s
    return None


def _format_safe_technical_meta(
    *,
    failure: Any = None,
    detail_code: str | None = None,
    http_status: int | None = None,
    retry_after_seconds: float | None = None,
    classification: str | None = None,
    err_type_str: str | None = None,
) -> str:
    """Build concise, strictly allowlisted technical metadata tags (zero raw text / PII)."""
    parts: list[str] = []
    eff_http = http_status if http_status is not None else (getattr(failure, "http_status", None) if failure is not None else None)
    if isinstance(eff_http, int) and 100 <= eff_http <= 599:
        parts.append(f"HTTP: <code>{eff_http}</code>")

    raw_pcode = getattr(failure, "provider_error_code", None) if failure is not None else None
    safe_pcode = _sanitize_optional_tech_code(raw_pcode)
    cls_norm = str(classification or "").strip().lower()
    err_norm = str(err_type_str or "").strip().lower()
    if safe_pcode and safe_pcode != str(eff_http or "") and safe_pcode.lower() not in {cls_norm, err_norm}:
        parts.append(f"Код провайдера: <code>{html.escape(safe_pcode)}</code>")

    raw_detail = detail_code or (getattr(failure, "detail_code", None) if failure is not None else None)
    safe_detail = _sanitize_optional_tech_code(raw_detail)
    if (
        safe_detail
        and safe_detail != str(eff_http or "")
        and safe_detail.lower() not in {cls_norm, err_norm, (safe_pcode or "").lower(), "unspecified"}
    ):
        parts.append(f"Деталь: <code>{html.escape(safe_detail)}</code>")

    eff_ra = retry_after_seconds if retry_after_seconds is not None else (getattr(failure, "retry_after_seconds", None) if failure is not None else None)
    ra_str = _format_retry_after_seconds(eff_ra)
    if ra_str is not None:
        parts.append(f"Retry-After: <code>{html.escape(ra_str)} сек</code>")

    return " | ".join(parts)


def _sanitize_safe_operation_token(value: Any, *, default: str = "chat") -> str:
    """Strictly allowlist operation and KIE sub-stage identifiers without permitting raw text or PII."""
    safe_default = str(default or "chat").strip().lower()
    if safe_default not in _SAFE_OPERATION_TOKENS:
        safe_default = "chat"
    raw = str(value or "").strip().lower()
    if not raw:
        return safe_default
    if "upload" in raw or "загрузки файла" in raw:
        return "kie_upload"
    if "task creation" in raw or "createtask" in raw or "создания задачи" in raw:
        return "kie_task_creation"
    if "polling" in raw or "recordinfo" in raw or "task failed" in raw:
        return "kie_polling"
    if "image_download" in raw or "download" in raw:
        return "kie_image_download"
    if "multimodal" in raw:
        return "kie_multimodal"
    if "chat api" in raw:
        return "kie_chat_api"
    if raw in _SAFE_OPERATION_TOKENS:
        return raw
    return safe_default


def _has_confirmed_reasoning_in_diagnostics(diag: Any) -> bool:
    """Return True strictly when a diagnostics dict confirms reasoning_content without visible text."""
    if not isinstance(diag, dict):
        return False
    reas_present = bool(diag.get("reasoning_content_present"))
    reas_len = diag.get("reasoning_content_length")
    vis_len = diag.get("visible_content_length")
    has_reas = reas_present or (isinstance(reas_len, int) and not isinstance(reas_len, bool) and reas_len > 0)
    return bool(has_reas and (vis_len == 0 or vis_len is None))


def _reconstruct_safe_failure_from_diagnostics(
    diag: Any,
    *,
    default_provider: str = "",
    default_operation: str = "chat",
    stage_hint: Any = None,
) -> Any | None:
    """Reconstruct a strictly allowlisted ProviderFailure from attempt diagnostics (zero raw text / PII)."""
    if not isinstance(diag, dict) or not diag:
        return None
    from provider_failures import ProviderFailure, canonical_classification

    raw_prov = diag.get("provider") or default_provider
    safe_prov = re.sub(r"[^A-Za-z0-9_\-\.]", "", str(raw_prov or ""))[:32]
    safe_op = _sanitize_safe_operation_token(diag.get("operation"), default=default_operation)
    if safe_op == _sanitize_safe_operation_token(None, default=default_operation) and stage_hint:
        stage_op = _sanitize_safe_operation_token(stage_hint, default=default_operation)
        if stage_op != safe_op:
            safe_op = stage_op

    raw_cls = diag.get("classification")
    canon_cls = canonical_classification(raw_cls) if raw_cls else "unknown"
    safe_detail = _sanitize_optional_tech_code(diag.get("detail_code")) or "unspecified"
    safe_pcode = _sanitize_optional_tech_code(diag.get("provider_error_code"))
    safe_ptype = _sanitize_optional_tech_code(diag.get("provider_error_type"))

    raw_http = diag.get("http_status")
    safe_http = raw_http if (isinstance(raw_http, int) and not isinstance(raw_http, bool) and 100 <= raw_http <= 599) else None
    raw_ra = diag.get("retry_after_seconds")
    safe_ra = float(raw_ra) if _format_retry_after_seconds(raw_ra) is not None else None

    safe_retryable = diag.get("retryable") if isinstance(diag.get("retryable"), bool) else None
    safe_transient = diag.get("transient") if isinstance(diag.get("transient"), bool) else None
    safe_net = diag.get("network_attempted") if isinstance(diag.get("network_attempted"), bool) else None
    safe_op_req = diag.get("operator_action_required") if isinstance(diag.get("operator_action_required"), bool) else None

    raw_src = str(diag.get("classification_source") or "").strip().lower()
    safe_src = raw_src if raw_src in _SAFE_CLASSIFICATION_SOURCES else "unverified"

    if (
        canon_cls == "unknown"
        and safe_http is None
        and safe_detail == "unspecified"
        and safe_pcode is None
        and safe_op_req is None
        and safe_ra is None
    ):
        return None

    return ProviderFailure(
        provider=safe_prov,
        operation=safe_op,
        classification=canon_cls,
        detail_code=safe_detail,
        provider_error_code=safe_pcode,
        provider_error_type=safe_ptype,
        provider_error_message="",
        http_status=safe_http,
        request_id=None,
        retryable=safe_retryable,
        retry_after_seconds=safe_ra,
        network_attempted=safe_net,
        transient=safe_transient,
        operator_action_required=safe_op_req,
        classification_source=safe_src,
        provider_metadata={},
    )


def _format_attempt_inline_tags(
    *,
    classification: str | None,
    failure: Any = None,
    detail_code: str | None = None,
    is_not_called: bool = False,
) -> str:
    """Format concise, strictly allowlisted inline HTML tags for a single provider attempt."""
    from provider_failures import CANONICAL_CLASSES, canonical_classification

    parts: list[str] = []
    if is_not_called:
        parts.append("<code>not_called</code>")
        safe_detail = _sanitize_optional_tech_code(detail_code or (getattr(failure, "detail_code", None) if failure is not None else None))
        if safe_detail and safe_detail.lower() not in {"unspecified", "configuration", "aiserviceerror"}:
            parts.append(f"деталь: <code>{html.escape(safe_detail)}</code>")
        else:
            parts.append("<code>configuration</code>")
        return f" ({', '.join(parts)})"

    canon = canonical_classification(classification) if classification else "unknown"
    cls_norm = ""
    if canon in CANONICAL_CLASSES and canon != "unknown":
        cls_norm = canon
        parts.append(f"<code>{html.escape(canon)}</code>")

    eff_http = getattr(failure, "http_status", None) if failure is not None else None
    if isinstance(eff_http, int) and not isinstance(eff_http, bool) and 100 <= eff_http <= 599:
        parts.append(f"HTTP <code>{eff_http}</code>")

    safe_pcode = _sanitize_optional_tech_code(getattr(failure, "provider_error_code", None) if failure is not None else None)
    if safe_pcode and safe_pcode != str(eff_http or "") and safe_pcode.lower() != cls_norm:
        parts.append(f"код: <code>{html.escape(safe_pcode)}</code>")

    raw_detail = detail_code or (getattr(failure, "detail_code", None) if failure is not None else None)
    safe_detail = _sanitize_optional_tech_code(raw_detail)
    if (
        safe_detail
        and safe_detail != str(eff_http or "")
        and safe_detail.lower() not in {cls_norm, (safe_pcode or "").lower(), "unspecified"}
    ):
        parts.append(f"деталь: <code>{html.escape(safe_detail)}</code>")

    ra_str = _format_retry_after_seconds(getattr(failure, "retry_after_seconds", None) if failure is not None else None)
    if ra_str is not None:
        parts.append(f"Retry-After: <code>{html.escape(ra_str)} сек</code>")

    return f" ({', '.join(parts)})" if parts else ""


def _format_attempt_tech_summary(
    *,
    classification: str | None,
    failure: Any = None,
    detail_code: str | None = None,
    is_not_called: bool = False,
) -> str:
    """Format strictly allowlisted technical summary line for a single attempt in Технические детали."""
    from provider_failures import CANONICAL_CLASSES, canonical_classification

    if is_not_called:
        safe_detail = _sanitize_optional_tech_code(detail_code or (getattr(failure, "detail_code", None) if failure is not None else None))
        if safe_detail and safe_detail.lower() not in {"unspecified", "configuration", "aiserviceerror"}:
            return f"<code>not_called</code> | Деталь: <code>{html.escape(safe_detail)}</code>"
        return "<code>not_called</code> | <code>configuration</code>"

    canon = canonical_classification(classification) if classification else "unknown"
    cls_str = canon if (canon in CANONICAL_CLASSES and canon != "unknown") else "provider_failure"
    meta = _format_safe_technical_meta(
        failure=failure,
        detail_code=detail_code,
        classification=cls_str,
    )
    if meta:
        return f"<code>{html.escape(cls_str)}</code> | {meta}"
    return f"<code>{html.escape(cls_str)}</code>"


def _extract_attempt_info(
    att: dict[str, Any] | None,
    *,
    provider: str | None = None,
    model: str | None = None,
    exc: Any = None,
    default_operation: str = "chat",
    explicit_classification: str | None = None,
    has_executed_fallback: bool = False,
    per_provider: bool = False,
) -> dict[str, Any]:
    """Resolve safe, ProviderFailure-backed plain-Russian reason, action, and tech metadata for one attempt."""
    from provider_failures import CANONICAL_CLASSES, ProviderFailure, canonical_classification, normalize_exception

    att_dict = att if isinstance(att, dict) else None
    raw_p = (att_dict.get("provider") if att_dict else None) or provider
    raw_m = (att_dict.get("model") if att_dict else None) or model
    p = re.sub(r"[^A-Za-z0-9_\-\.]", "", str(raw_p or ""))[:32]
    m = re.sub(r"[^A-Za-z0-9_\-\./:]", "", str(raw_m or ""))[:64]

    st = str((att_dict.get("status") if att_dict else None) or "FAILED").strip().upper()
    is_success = st in ("SUCCESS", "TRUE", "1")
    role = str(((att_dict.get("attempt_role") or att_dict.get("role")) if att_dict else None) or "").strip().lower()
    fallback_kind = str((att_dict.get("fallback_kind") if att_dict else None) or "").strip().lower()
    att_diag = att_dict.get("diagnostics") if (att_dict and isinstance(att_dict.get("diagnostics"), dict)) else None
    stage_hint = att_dict.get("stage") if att_dict else None

    failure: ProviderFailure | None = None
    if exc is not None:
        failure = _extract_provider_failure(exc)
    if failure is None and att_dict is not None and isinstance(att_dict.get("failure"), ProviderFailure):
        failure = att_dict["failure"]
    if failure is None and att_diag is not None:
        failure = _reconstruct_safe_failure_from_diagnostics(
            att_diag,
            default_provider=p,
            default_operation=default_operation,
            stage_hint=stage_hint,
        )
    if failure is None and isinstance(exc, Exception):
        norm_f = normalize_exception(exc, provider=p or "", operation=default_operation)
        failure = norm_f

    explicit_detail = _sanitize_optional_tech_code(getattr(exc, "detail_code", None)) if exc is not None else None
    if explicit_detail is None and att_diag is not None:
        explicit_detail = _sanitize_optional_tech_code(att_diag.get("detail_code"))
    if explicit_detail is None and failure is not None:
        explicit_detail = _sanitize_optional_tech_code(failure.detail_code)

    # Canonical classification precedence: structured failure -> attempt dict -> explicit -> exception attr
    canon_cls = "unknown"
    for cand in (
        getattr(failure, "classification", None) if failure is not None else None,
        att_dict.get("classification") if att_dict else None,
        explicit_classification,
        getattr(exc, "classification", None) if exc is not None else None,
    ):
        if cand:
            c = canonical_classification(cand)
            if c in CANONICAL_CLASSES and c != "unknown":
                canon_cls = c
                break

    net_attempted = (
        att_dict.get("network_attempted")
        if (att_dict is not None and isinstance(att_dict.get("network_attempted"), bool))
        else (getattr(failure, "network_attempted", None) if failure is not None else None)
    )
    is_config_not_called = (
        canon_cls == "configuration"
        and (failure is None or failure.http_status is None)
        and net_attempted is not True
        and (explicit_detail or "").lower() not in {"failed_precondition", "not_found", "invalid_model_or_parameter"}
    )
    is_not_called = (not is_success) and (
        st in ("CONFIGURATION_ERROR", "NOT_CALLED", "SKIPPED")
        or ((explicit_detail or "").lower() in _NOT_CALLED_DETAIL_CODES)
        or is_config_not_called
    )

    if is_success:
        reason_desc = "Запрос выполнен успешно"
        admin_action = ""
        inline_tags = ""
        tech_summary = "<code>success</code>"
        reasoning_confirmed = False
    elif is_not_called:
        det_low = (explicit_detail or "").lower()
        if det_low == "fallback_api_key_missing":
            reason_desc = "не вызывался: не задан API-ключ резервного провайдера"
            admin_action = (
                "Требуется вмешательство оператора: добавьте API-ключ для резервного провайдера "
                "в настройках ИИ бота или выберите другого резервного провайдера."
            )
        elif det_low == "fallback_configuration_incomplete":
            reason_desc = "не вызывался: в настройках ИИ не указаны провайдер и/или модель резерва"
            admin_action = (
                "Требуется вмешательство оператора: укажите резервного провайдера и модель "
                "в настройках ИИ бота или отключите резервный режим."
            )
        else:
            reason_desc = "не вызывался: ошибка конфигурации приложения или провайдера"
            admin_action = (
                "Требуется вмешательство оператора: проверьте настройки резервного провайдера "
                "(провайдер, модель и API-ключ) в настройках ИИ бота."
            )
        inline_tags = _format_attempt_inline_tags(
            classification="configuration",
            failure=failure,
            detail_code=explicit_detail,
            is_not_called=True,
        )
        tech_summary = _format_attempt_tech_summary(
            classification="configuration",
            failure=failure,
            detail_code=explicit_detail,
            is_not_called=True,
        )
        reasoning_confirmed = False
    else:
        eff_failure = (
            failure
            if (
                failure is not None
                and (
                    failure.classification_source != "message_fallback"
                    or failure.http_status is not None
                    or failure.classification == canon_cls
                )
            )
            else None
        )
        reasoning_confirmed = canon_cls in ("empty_response", "output_budget_exhausted") and (
            _has_confirmed_reasoning_without_visible_text(exc)
            or _has_confirmed_reasoning_in_diagnostics(att_diag)
        )
        eff_cls_for_desc = canon_cls if canon_cls != "unknown" else "provider_failure"
        reason_desc = describe_error_classification(
            eff_cls_for_desc,
            failure=eff_failure,
            detail_code=explicit_detail,
            provider=p or None,
        )
        if reasoning_confirmed and canon_cls == "empty_response":
            reason_desc = (
                f"{reason_desc} "
                "(по диагностике ответа модель сформировала внутренние рассуждения, но не вернула видимый текст)"
            )
        admin_action = describe_admin_action(
            eff_cls_for_desc,
            failure=eff_failure,
            detail_code=explicit_detail,
            fallback_succeeded=False,
            has_fallback_configured=has_executed_fallback,
            provider=p or None,
            reasoning_confirmed=reasoning_confirmed,
            per_provider=per_provider,
        )
        inline_tags = _format_attempt_inline_tags(
            classification=canon_cls,
            failure=eff_failure,
            detail_code=explicit_detail,
            is_not_called=False,
        )
        tech_summary = _format_attempt_tech_summary(
            classification=canon_cls,
            failure=eff_failure,
            detail_code=explicit_detail,
            is_not_called=False,
        )

    return {
        "provider": p,
        "has_provider": bool(p),
        "model": m,
        "has_model": bool(m),
        "status": st,
        "role": role,
        "fallback_kind": fallback_kind,
        "is_success": is_success,
        "is_not_called": is_not_called,
        "classification": canon_cls,
        "detail_code": explicit_detail,
        "http_status": getattr(failure, "http_status", None) if failure is not None else None,
        "failure": failure,
        "reason_desc": reason_desc,
        "admin_action": admin_action,
        "inline_tags": inline_tags,
        "tech_summary": tech_summary,
        "reasoning_confirmed": reasoning_confirmed,
    }


def _format_operation_title_suffix(operation: str | None) -> str:
    """Return a natural Russian prepositional phrase for alert titles matching request_type."""
    key = str(operation or "").strip().lower()
    return {
        "chat": "в текстовом диалоге",
        "vision": "при анализе изображения",
        "vision_orchestrator": "при анализе изображения",
        "transcription": "при распознавании речи",
        "voice_transcription": "при распознавании речи",
        "image_generation": "при генерации изображения",
        "image_edit": "при редактировании изображения",
        "edit_image": "при редактировании изображения",
        "followup": "при автоматическом продолжении диалога",
    }.get(key, "в текстовом диалоге")


def format_operation_label(operation: str | None) -> str:
    """Return a plain-Russian label for an AI operation or handler stage."""
    key = str(operation or "").strip().lower()
    if not key:
        return "Операция ИИ"
    return _OPERATION_LABELS.get(key, f"Операция ИИ ({key})")


def describe_error_classification(
    classification: str | None,
    *,
    failure: Any = None,
    detail_code: str | None = None,
    provider: str | None = None,
    http_status: int | None = None,
    evidence_tier: str | None = None,
    classification_source: str | None = None,
    retry_after_seconds: float | None = None,
) -> str:
    """Return a plain-Russian explanation honoring canonical classification AND ProviderFailure specifics."""
    from provider_failures import canonical_classification

    raw = str(classification or (getattr(failure, "classification", None) if failure is not None else "") or "").strip().lower()
    eff_detail = str(detail_code or (getattr(failure, "detail_code", None) if failure is not None else "") or "").strip().lower()
    eff_provider = str(provider or (getattr(failure, "provider", None) if failure is not None else "") or "").strip().lower()
    eff_http = http_status if http_status is not None else (getattr(failure, "http_status", None) if failure is not None else None)
    eff_ra = retry_after_seconds if retry_after_seconds is not None else (getattr(failure, "retry_after_seconds", None) if failure is not None else None)
    ra_str = _format_retry_after_seconds(eff_ra)
    kie_stage = _extract_kie_stage_hint(eff_provider, failure=failure)

    if raw == "low_credit_warning":
        return "Низкий баланс кредитов провайдера"
    if raw in ("fallback_recovery", "provider_failure", ""):
        base = "Сбой при обращении к AI-провайдеру (точная причина не подтверждена структурированным кодом)"
        return f"{base} ({kie_stage})" if kie_stage else base

    canon = canonical_classification(raw)
    if (
        (canon == "unknown" and (eff_detail or failure is not None or str(evidence_tier or "").strip().upper() == "INFERRED_MESSAGE"))
        or eff_detail == "unmapped"
    ):
        base = "Причина сбоя не подтверждена структурированным кодом провайдера"
        return f"{base} ({kie_stage})" if kie_stage else base

    is_op, is_retry, _, _ = _resolve_failure_flags(
        canon,
        failure=failure,
        detail_code=eff_detail,
        retry_after_seconds=eff_ra,
        evidence_tier=evidence_tier,
        classification_source=classification_source,
    )

    desc: str | None = None

    if canon == "insufficient_balance_quota":
        if eff_detail == "openrouter_in_flight_budget" or (not is_op and is_retry):
            if ra_str is not None:
                desc = (
                    f"Временное ограничение OpenRouter на одновременные выполняющиеся запросы "
                    f"(повтор рекомендован через ~{ra_str} сек.)"
                )
            else:
                desc = "Временное ограничение OpenRouter на одновременные выполняющиеся запросы"
        elif eff_detail in _SPEND_LIMIT_DETAIL_CODES:
            desc = "Превышен лимит расходов (spend / usage limit) аккаунта или проекта у провайдера"
        elif eff_detail in _QUOTA_DETAIL_CODES:
            desc = "Исчерпана квота API провайдера (дневная, месячная или проектная)"
        elif eff_detail == "billing_or_credit_exhaustion":
            desc = "Исчерпаны кредиты аккаунта провайдера (HTTP 429 по причине исчерпания баланса, а не временного лимита частоты)"
        elif eff_detail == "asr_payment_required":
            desc = "Недостаточно средств на аккаунте Deepgram для распознавания речи"
        elif eff_detail in _CREDIT_BALANCE_DETAIL_CODES:
            desc = "Недостаточно средств или кредитов на балансе провайдера"
    elif canon == "rate_limit":
        if ra_str is not None:
            desc = f"Провайдер временно ограничил частоту запросов (повтор рекомендован через ~{ra_str} сек.)"
    elif canon == "auth":
        if eff_detail in {"invalid_api_key", "authentication_error", "invalid_auth", "unauthenticated", "authentication", "401"}:
            desc = "Провайдер отклонил API-ключ или учетные данные (ключ недействителен, отозван или указан неверно)"
    elif canon == "permission":
        if eff_detail == "access_policy":
            desc = "Доступ отклонён политикой безопасности провайдера (ограничение по IP-адресу или правам доступа ключа)"
        elif eff_detail in {"insufficient_permissions", "permission_denied", "permission_error"}:
            desc = "API-ключ принят, но у него недостаточно прав (ролей или разрешений) для этой операции"
    elif canon == "forbidden_geo":
        if eff_detail in {"ip_not_authorized", "access_policy"}:
            desc = "Провайдер отклонил запрос с текущего IP-адреса (IP не авторизован)"
        elif eff_detail in {"unsupported_country_region_territory", "unsupported_region"}:
            desc = "Провайдер ограничил доступ по региону или стране"
    elif canon == "content_policy":
        if eff_detail in {"safety", "image_safety"}:
            desc = "Сработал фильтр безопасности контента провайдера"
        elif eff_detail in {"prohibited_content", "image_prohibited_content", "blocklist", "content_policy_violation", "content_blocked"}:
            desc = "Запрос или результат заблокирован политикой допустимого контента провайдера"
        elif eff_detail in {"recitation", "image_recitation"}:
            desc = "Провайдер остановил генерацию из-за фильтра цитирования / авторского контента"
        elif eff_detail == "spii":
            desc = "Провайдер заблокировал генерацию из-за обнаружения чувствительных персональных данных (SPII)"
        elif eff_detail == "refusal":
            desc = "Модель отказалась выполнять запрос по правилам безопасности"
    elif canon == "provider_rejection":
        if eff_detail == "security_policy":
            desc = "Запрос заблокирован защитой периметра или правилами безопасности провайдера (WAF / Cloudflare)"
        elif eff_detail == "no_image":
            desc = "Модель завершила генерацию, но не сформировала изображение"
        elif eff_detail in {"malformed_function_call", "malformed_tool_call", "unexpected_tool_call", "too_many_tool_calls"}:
            desc = "Модель сформировала некорректный вызов инструмента и прервала ответ"
    elif canon == "invalid_request":
        if eff_detail == "size_incompatible":
            desc = "Модель не поддерживает запрошенный размер или разрешение изображения"
        elif eff_detail == "asr_unprocessable_entity":
            desc = "Провайдер не смог обработать аудиофайл (повреждённый файл или неподдерживаемый формат аудио)"
        elif eff_detail in _IMAGE_INPUT_DETAIL_CODES:
            desc = "Провайдер не смог обработать изображение (неподдерживаемый формат, размер или ошибка загрузки)"
    elif canon == "configuration":
        if eff_detail == "invalid_model_or_parameter":
            desc = "Выбрана неподдерживаемая модель или несовместимый параметр запроса"
        elif eff_detail == "not_found":
            desc = "Выбранная модель или endpoint провайдера не найдены"
        elif eff_detail == "failed_precondition":
            desc = "Не выполнено обязательное условие провайдера для этого запроса (например, ограничение тарифа или региона)"
    elif canon == "invalid_response":
        if eff_detail in _PERPLEXITY_PENDING_DETAIL_CODES:
            desc = "Провайдер вернул незавершённый промежуточный статус ответа вместо готового результата"
    elif canon == "provider_overloaded":
        if eff_http == 529 or eff_detail == "overloaded_error":
            desc = "Серверы провайдера временно перегружены (HTTP 529 / overload)"

    if desc is None:
        desc = _ERROR_CLASS_DESCRIPTIONS.get(canon, _ERROR_CLASS_DESCRIPTIONS["unknown"])

    if kie_stage:
        desc = f"{desc} ({kie_stage})"
    return desc


def describe_admin_action(
    classification: str | None,
    *,
    failure: Any = None,
    detail_code: str | None = None,
    operator_action_required: bool | None = None,
    retryable: bool | None = None,
    transient: bool | None = None,
    retry_after_seconds: float | None = None,
    fallback_succeeded: bool = False,
    has_fallback_configured: bool = False,
    provider: str | None = None,
    evidence_tier: str | None = None,
    classification_source: str | None = None,
    reasoning_confirmed: bool = False,
    per_provider: bool = False,
) -> str:
    """Return clear, factual admin guidance honoring canonical class AND per-failure ProviderFailure flags."""
    from provider_failures import OPERATOR_CLASSES, canonical_classification

    raw = str(classification or (getattr(failure, "classification", None) if failure is not None else "") or "").strip().lower()
    canon = canonical_classification(raw) if raw not in ("", "fallback_recovery", "provider_failure") else "unknown"
    eff_detail = str(detail_code or (getattr(failure, "detail_code", None) if failure is not None else "") or "").strip().lower()
    is_op, is_retry, _, eff_ra = _resolve_failure_flags(
        canon,
        failure=failure,
        detail_code=eff_detail,
        operator_action_required=operator_action_required,
        retryable=retryable,
        transient=transient,
        retry_after_seconds=retry_after_seconds,
        evidence_tier=evidence_tier,
        classification_source=classification_source,
    )
    ra_str = _format_retry_after_seconds(eff_ra)

    # 1. Temporary OpenRouter in-flight request budget (HTTP 402 with retryable=True, operator_action_required=False)
    if canon == "insufficient_balance_quota" and (eff_detail == "openrouter_in_flight_budget" or (not is_op and is_retry)):
        wait_hint = f" (можно повторить через ~{ra_str} сек.)" if ra_str is not None else ""
        if fallback_succeeded:
            return (
                f"Срочного пополнения баланса не требуется — это временное ограничение на параллельные запросы{wait_hint}. "
                "Если повторяется часто, проверьте лимит ключа OpenRouter или снизьте параллельную нагрузку."
            )
        return (
            f"Срочного пополнения баланса не требуется — это временное ограничение на параллельные запросы{wait_hint}. "
            "Если случай единичный — повторите запрос чуть позже; если повторяется часто — проверьте лимит ключа OpenRouter или снизьте параллельную нагрузку."
        )

    # 2. Unconfirmed / inferred operator class (operator_action_required explicitly False)
    if canon in OPERATOR_CLASSES and not is_op:
        return (
            "Причина определена без структурированного подтверждения API — срочное вмешательство не подтверждено. "
            "Откройте «Логи запросов ИИ» в админке бота для проверки фактического ответа провайдера."
        )

    # 3. Granular operator guidance for insufficient_balance_quota
    if canon == "insufficient_balance_quota":
        if eff_detail in _SPEND_LIMIT_DETAIL_CODES:
            if fallback_succeeded:
                return (
                    "Требуется вмешательство оператора: проверьте и при необходимости увеличьте лимит расходов "
                    "(spend limit / usage cap) основного провайдера в его кабинете или дождитесь обновления расчётного периода, "
                    "иначе запросы будут уходить на резерв."
                )
            return (
                "Требуется вмешательство оператора: проверьте и при необходимости увеличьте лимит расходов "
                "(spend limit / usage cap) в кабинете провайдера или дождитесь обновления расчётного периода."
            )
        if eff_detail in _QUOTA_DETAIL_CODES:
            if fallback_succeeded:
                return (
                    "Требуется вмешательство оператора: проверьте квоты и тарифный план основного провайдера в его кабинете "
                    "(возможно, исчерпан дневной или проектный лимит), иначе запросы будут уходить на резерв."
                )
            return (
                "Требуется вмешательство оператора: проверьте квоты и тарифный план в кабинете провайдера "
                "(возможно, исчерпан дневной или проектный лимит либо требуется привязка оплаты)."
            )
        if eff_detail in _CREDIT_BALANCE_DETAIL_CODES:
            if fallback_succeeded:
                return (
                    "Требуется вмешательство оператора: пополните баланс (кредиты) основного провайдера в его кабинете, "
                    "иначе запросы будут постоянно уходить на резерв."
                )
            return "Требуется вмешательство оператора: пополните баланс (кредиты) в кабинете провайдера."

    # 4. Granular permission vs access policy guidance
    if canon == "permission":
        if eff_detail == "access_policy":
            if fallback_succeeded:
                return (
                    "Требуется вмешательство оператора: проверьте список разрешённых IP-адресов (IP allowlist) "
                    "и права доступа ключа основного провайдера в его кабинете."
                )
            return (
                "Требуется вмешательство оператора: проверьте список разрешённых IP-адресов (IP allowlist) "
                "и права доступа ключа в кабинете провайдера."
            )
        if fallback_succeeded:
            return (
                "Требуется вмешательство оператора: проверьте права доступа (scopes/роли) API-ключа основного провайдера "
                "и разрешения аккаунта — простая замена на ключ с теми же правами не поможет."
            )
        return (
            "Требуется вмешательство оператора: проверьте права доступа (scopes/роли) API-ключа и разрешения аккаунта у провайдера — "
            "простая замена на ключ с теми же правами не поможет."
        )

    # 5. DeepSeek / reasoning-aware guidance ONLY when diagnostics confirmed reasoning
    if canon == "empty_response" and reasoning_confirmed:
        if fallback_succeeded:
            return (
                "Срочных действий не требуется, если это разовый случай. Если повторяется — откройте «Логи запросов ИИ» "
                "в админке бота и проверьте выбранную модель и настройки рассуждений основного провайдера."
            )
        return (
            "Если случай единичный — срочных действий не требуется. Если повторяется — откройте «Логи запросов ИИ» "
            "в админке бота и проверьте выбранную модель и настройки рассуждений."
        )
    if canon == "output_budget_exhausted" and reasoning_confirmed:
        if fallback_succeeded:
            return (
                "Если случай единичный — срочных действий не требуется. Если повторяется — откройте «Логи запросов ИИ», "
                "проверьте лимит max_tokens, настройки рассуждений или модель основного провайдера в настройках ИИ."
            )
        return (
            "Если случай единичный — срочных действий не требуется. Если повторяется — откройте «Логи запросов ИИ», "
            "проверьте лимит max_tokens, настройки рассуждений или выберите другую модель в настройках ИИ бота."
        )

    # 6. Provider-specific non-operator detail guidance
    if canon == "invalid_request":
        if eff_detail == "asr_unprocessable_entity":
            return (
                "Ключ и баланс Deepgram здесь не при чём: проблема в конкретном аудиофайле. "
                "Если ошибка повторяется для всех голосовых — откройте «Логи запросов ИИ» и проверьте формат аудио."
            )
        if eff_detail == "size_incompatible":
            return (
                "Проверьте совместимость параметров размера изображения с выбранной моделью в настройках ИИ "
                "и разделе «Логи запросов ИИ»."
            )
        if eff_detail in _IMAGE_INPUT_DETAIL_CODES:
            return (
                "Если случай единичный — проблема в конкретном изображении. При повторении откройте «Логи запросов ИИ» "
                "и проверьте ограничения выбранной vision-модели."
            )
    if canon == "provider_rejection":
        if eff_detail == "security_policy":
            return (
                "Если случай единичный — срочных действий не требуется. Если повторяется — проверьте прокси/IP-адрес сервера "
                "и откройте «Логи запросов ИИ»."
            )
        if eff_detail == "no_image":
            return (
                "Если случай единичный — срочных действий не требуется. При повторении проверьте промпт генерации "
                "и выбранную модель в разделе «Логи запросов ИИ»."
            )
    if canon == "invalid_response" and eff_detail in _PERPLEXITY_PENDING_DETAIL_CODES:
        return (
            "Запрос не был завершён провайдером и не повторялся автоматически. Если случай единичный — срочных действий не требуется; "
            "при повторении проверьте «Логи запросов ИИ» и статус провайдера."
        )

    # 7. Rate limit, timeout & overload with fallback / per-provider awareness
    if not fallback_succeeded and per_provider:
        if canon == "timeout":
            return (
                "Если случай единичный — срочных действий не требуется. "
                "Если повторяется — проверьте доступность этого провайдера и работу прокси."
            )
        if canon == "rate_limit":
            return (
                "Провайдер временно ограничил частоту запросов (пополнение баланса не требуется). "
                "Если случай единичный — повторите запрос чуть позже; если повторяется — проверьте лимиты частоты (RPM/TPM) "
                "этого провайдера."
            )
        if canon == "provider_overloaded":
            return (
                "Провайдер временно перегружен; обычно проходит само. "
                "При длительной проблеме переключите провайдера в настройках ИИ."
            )
    if not fallback_succeeded and has_fallback_configured:
        if canon == "timeout":
            return (
                "Если случай единичный — срочных действий не требуется. "
                "Если повторяется — проверьте доступность основного и резервного провайдеров и работу прокси."
            )
        if canon == "rate_limit":
            return (
                "Провайдер временно ограничил частоту запросов (пополнение баланса не требуется). "
                "Если случай единичный — повторите запрос чуть позже; если повторяется — проверьте лимиты частоты (RPM/TPM) "
                "основного и резервного провайдеров."
            )

    table = _FALLBACK_CLASS_ADMIN_GUIDANCE if fallback_succeeded else _ERROR_CLASS_ADMIN_GUIDANCE
    return table.get(canon, table["unknown"])


def _lowercase_first(text: str) -> str:
    if not text:
        return text
    if len(text) >= 2 and text[0].isupper() and text[1].isupper():
        return text
    return text[0].lower() + text[1:]


def _resolve_registry_instance(
    *,
    origin_instance_id: str | None = None,
    source_instance: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve canonical bot instance metadata strictly from notification_routing / incident context without guessing."""
    import notification_routing as nr

    try:
        import ai_incident_manager as aim
    except Exception:
        aim = None

    inst: dict[str, Any] | None = source_instance if isinstance(source_instance, dict) else None
    if inst is None and origin_instance_id:
        if aim is not None:
            try:
                inst = aim.get_instance_by_pm2_name(origin_instance_id)
            except Exception:
                inst = None
        if inst is None:
            inst = nr.get_instance_by_id(origin_instance_id)
    if inst is None:
        if aim is not None:
            try:
                inst = aim.detect_current_instance()
            except Exception:
                inst = None
        else:
            inst = nr.detect_current_instance()

    if not isinstance(inst, dict):
        return None

    if not inst.get("username"):
        lookup_id = inst.get("bot_instance_id") or inst.get("pm2_name")
        if lookup_id:
            canonical = nr.get_instance_by_id(str(lookup_id))
            if isinstance(canonical, dict):
                merged = dict(canonical)
                merged.update({k: v for k, v in inst.items() if v is not None})
                return merged
    return inst


def _is_companion_name_for_max(inst: dict[str, Any], candidate: str) -> bool:
    """Return True if candidate matches the Telegram companion of a MAX instance."""
    if str(inst.get("platform") or "").lower() != "max":
        return False
    comp_id = inst.get("companion_instance") or inst.get("companion_pm2_name")
    if not comp_id:
        return False
    norm_cand = candidate.strip().lstrip("@").lower()
    if not norm_cand:
        return False
    if norm_cand == str(comp_id).strip().lower():
        return True
    try:
        import notification_routing as nr
        comp = nr.get_instance_by_id(str(comp_id))
        if isinstance(comp, dict):
            comp_names = {
                str(comp.get("username") or "").strip().lstrip("@").lower(),
                str(comp.get("pm2_name") or "").strip().lower(),
                str(comp.get("bot_instance_id") or "").strip().lower(),
            }
            comp_names.discard("")
            if norm_cand in comp_names:
                return True
    except Exception:
        pass
    return False


def resolve_notification_bot_identity(
    *,
    origin_instance_id: str | None = None,
    source_instance: dict[str, Any] | None = None,
    platform: str | None = None,
    bot_name: str | None = None,
) -> tuple[str, str]:
    """
    Resolve canonical (bot_display_name, platform_label) for admin notifications.

    Guarantees:
    - Never uses fictitious fallback names (tgpsychobot, PsychoBot, MaxBot).
    - Never guesses identity from legacy env vars (BOT_NAME, BOT_USERNAME, MAX_BOT_NAME).
    - For MAX instances, strictly displays the source MAX bot identity, never the Telegram companion.
    """
    inst = _resolve_registry_instance(
        origin_instance_id=origin_instance_id,
        source_instance=source_instance,
    )

    inst_platform = str(inst.get("platform") or "").strip().lower() if inst else ""
    if inst_platform == "max":
        platform_norm = "MAX"
    elif inst_platform == "telegram":
        platform_norm = "Telegram"
    elif platform and str(platform).strip():
        platform_norm = "MAX" if str(platform).strip().lower() == "max" else "Telegram"
    else:
        platform_norm = ""

    canonical_name = ""
    if inst:
        raw_user = str(inst.get("username") or "").strip().lstrip("@")
        if raw_user:
            canonical_name = f"@{raw_user}" if platform_norm == "Telegram" else raw_user
        else:
            canonical_name = str(inst.get("bot_instance_id") or inst.get("pm2_name") or "").strip()

    explicit_name = ""
    if bot_name and str(bot_name).strip():
        cleaned = sanitize_secret_values(str(bot_name).strip())
        if cleaned.lstrip("@").lower() not in _GENERIC_PLACEHOLDER_BOT_NAMES:
            if not (inst and _is_companion_name_for_max(inst, cleaned)):
                explicit_name = cleaned

    if canonical_name and explicit_name:
        norm_canon = canonical_name.lstrip("@").lower()
        norm_expl = explicit_name.lstrip("@").lower()
        inst_ids = {
            str(inst.get("pm2_name") or "").strip().lower(),
            str(inst.get("bot_instance_id") or "").strip().lower(),
        } if inst else set()
        if norm_expl == norm_canon or norm_expl in inst_ids:
            bot_display = canonical_name
        else:
            bot_display = f"{canonical_name} ({explicit_name})"
    elif canonical_name:
        bot_display = canonical_name
    elif explicit_name:
        bot_display = explicit_name
    else:
        bot_display = "не определён"

    return bot_display, platform_norm


def format_bot_identity_line(bot_display: str, platform_norm: str) -> str:
    """Format canonical bot + platform identity safely as HTML."""
    escaped_bot = html.escape(bot_display)
    if platform_norm:
        return f"<code>{escaped_bot}</code> ({html.escape(platform_norm)})"
    return f"<code>{escaped_bot}</code>"


def format_affected_bots_line(
    instance_ids: Sequence[str] | None,
    *,
    fallback_bot_display: str,
    fallback_platform: str,
) -> str:
    """Format one or more canonical bot identities for shared-account alerts without duplicates."""
    parts: list[str] = []
    seen: set[tuple[str, str]] = set()
    for inst_id in instance_ids or ():
        if not inst_id:
            continue
        b_disp, plat = resolve_notification_bot_identity(origin_instance_id=str(inst_id))
        if b_disp == "не определён":
            continue
        key = (b_disp.lower(), plat.lower())
        if key in seen:
            continue
        seen.add(key)
        parts.append(format_bot_identity_line(b_disp, plat))
    if parts:
        return ", ".join(parts)
    return format_bot_identity_line(fallback_bot_display, fallback_platform)


def _has_confirmed_reasoning_without_visible_text(err_target: Any) -> bool:
    """Return True strictly when verified diagnostics confirm reasoning_content was produced without visible text."""
    if err_target is None:
        return False
    diag = getattr(err_target, "diagnostics", None)
    if diag is None:
        return False
    if isinstance(diag, dict):
        reas_present = bool(diag.get("reasoning_content_present"))
        reas_len = diag.get("reasoning_content_length")
        vis_len = diag.get("visible_content_length")
    else:
        reas_present = bool(getattr(diag, "reasoning_content_present", False))
        reas_len = getattr(diag, "reasoning_content_length", None)
        vis_len = getattr(diag, "visible_content_length", None)
    has_reas = reas_present or (isinstance(reas_len, int) and reas_len > 0)
    return bool(has_reas and (vis_len == 0 or vis_len is None))


def _extract_empty_content_reasoning_hint(err_target: Any) -> str:
    """Extract strictly boolean/length telemetry hint when reasoning succeeded but visible content was empty."""
    if _has_confirmed_reasoning_without_visible_text(err_target):
        return " (по диагностике ответа модель сформировала внутренние рассуждения, но не вернула видимый текст)"
    return ""


async def _lookup_incident_origin_instance_id(
    incident_id: int | None,
    session_maker: Any = None,
) -> str | None:
    """Best-effort lookup of origin_instance_id from an existing AIProviderIncidentModel row."""
    if incident_id is None:
        return None
    try:
        from database import AIProviderIncidentModel

        sm = session_maker or async_session_maker
        async with sm() as session:
            inc = await session.get(AIProviderIncidentModel, incident_id)
            if inc is not None and inc.origin_instance_id:
                return str(inc.origin_instance_id)
    except Exception:
        return None
    return None


def _extract_transport_http_status(exception: Exception, *, include_context: bool = True) -> int | None:
    for item in exception_chain(exception, include_context=include_context):
        resp = getattr(item, "response", None)
        if resp is not None:
            sc = getattr(resp, "status_code", None)
            if isinstance(sc, int) and 100 <= sc <= 599:
                return sc
        for attr in ("http_status", "status_code", "status"):
            val = getattr(item, attr, None)
            if isinstance(val, int) and 100 <= val <= 599:
                return val
    return None


def _extract_provider_code(exception: Exception, *, include_context: bool = True) -> int | str | None:
    for item in exception_chain(exception, include_context=include_context):
        code = getattr(item, "provider_code", None)
        if code is not None:
            return code
        content = getattr(item, "content", None)
        if isinstance(content, dict):
            c = content.get("code") or content.get("provider_code")
            if c is not None:
                return c
    return None


def _exception_status_codes(exception: Exception, *, include_context: bool = True) -> set[int]:
    codes: set[int] = set()
    for item in exception_chain(exception, include_context=include_context):
        candidates = [getattr(item, "status_code", None), getattr(item, "status", None), getattr(item, "http_status", None)]
        response = getattr(item, "response", None)
        if response is not None:
            candidates.extend([getattr(response, "status_code", None), getattr(response, "status", None)])
        for candidate in candidates:
            try:
                if isinstance(candidate, int) and 100 <= candidate <= 599:
                    codes.add(candidate)
                elif isinstance(candidate, str) and candidate.isdigit() and 100 <= int(candidate) <= 599:
                    codes.add(int(candidate))
            except (TypeError, ValueError):
                continue
    return codes


def classify_external_error(
    exception: Exception | None,
    provider: str | None = None,
    *,
    include_context: bool = True,
) -> tuple[str, str]:
    """Classify an external-call failure using the complete exception chain with deterministic precedence."""
    if exception is None:
        return "unknown", _ERROR_CLASS_DESCRIPTIONS["unknown"]

    from provider_failures import normalize_exception
    failure = normalize_exception(exception, provider or "")
    if failure.classification_source != "message_fallback" or failure.classification == "application_internal":
        return failure.classification, _ERROR_CLASS_DESCRIPTIONS[failure.classification]

    chain = exception_chain(exception, include_context=include_context)
    type_text = " ".join(type(item).__name__ for item in chain).lower()
    error_text = " ".join(str(item) for item in chain).lower()
    combined = f"{type_text} {error_text}"
    transport_status = _extract_transport_http_status(exception, include_context=include_context)
    status_codes = _exception_status_codes(exception, include_context=include_context)
    if transport_status is not None:
        status_codes.add(transport_status)

    # 1. Transport Timeout Wrapping (Highest Precedence)
    # Incident invariant: ReadTimeout -> SSLWantReadError MUST classify as "timeout", not "network_ssl".
    if (
        any(marker in combined for marker in ("timeouterror", "readtimeout", "connecttimeout", "apitimeouterror"))
        or any(type(item).__name__.lower() in ("timeouterror", "readtimeout", "connecttimeout", "apitimeouterror") for item in chain)
        or "timeout" in combined
        or "timed out" in combined
    ):
        code = "timeout"
        return code, _ERROR_CLASS_DESCRIPTIONS[code]

    # 2. Authoritative Explicit Classification Attribute
    for item in [exception] + chain:
        explicit_cls = getattr(item, "classification", None)
        if explicit_cls and explicit_cls in _ERROR_CLASS_DESCRIPTIONS:
            code = explicit_cls
            return code, _ERROR_CLASS_DESCRIPTIONS[code]

    # 3. Transport HTTP Status (Non-2xx is authoritative over body provider_code)
    # Conflict rule: HTTP 503 + provider_code 402 -> provider_5xx (transport status wins)
    if transport_status is not None and transport_status != 200:
        if 500 <= transport_status < 600:
            code = "provider_5xx"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif transport_status == 429:
            code = "rate_limit"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif transport_status == 401:
            code = "auth"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif transport_status == 403:
            if any(m in combined for m in ("api key", "unauthorized", "invalid key", "authentication")):
                code = "auth"
            else:
                code = "forbidden_geo"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif transport_status == 402:
            code = "insufficient_balance_quota"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif transport_status in {400, 409, 422}:
            code = "provider_rejection"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]

    # 4. Body Provider Code (authoritative when transport HTTP is 200 or absent)
    # Conflict rule: HTTP 200 + provider_code 402 -> insufficient_balance_quota
    provider_code = _extract_provider_code(exception, include_context=include_context)
    if provider_code is not None:
        p_code_str = str(provider_code).strip()
        if p_code_str == "401":
            code = "auth"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif p_code_str == "402":
            code = "insufficient_balance_quota"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif p_code_str == "403":
            code = "forbidden_geo"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif p_code_str == "429":
            code = "rate_limit"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif p_code_str in {"400", "409", "422"}:
            code = "provider_rejection"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]
        elif p_code_str in {"500", "502", "503", "504"}:
            code = "provider_5xx"
            return code, _ERROR_CLASS_DESCRIPTIONS[code]

    # 5. Standalone SSL & Connection Exceptions
    if any(marker in combined for marker in (
        "sslerror",
        "ssl:",
        "tls",
        "certificate verify failed",
        "unexpected_eof",
        "wrong version number",
        "sslwantreaderror",
        "sslwantwriteerror",
    )):
        code = "network_ssl"
    elif any(marker in combined for marker in (
        "connecterror",
        "connectionerror",
        "connection refused",
        "connection reset",
        "readerror",
        "remoteprotocolerror",
        "remotedisconnected",
        "network error",
        "networkerror",
    )):
        code = "network_connection"

    # 6. Generic Type / Keyword Heuristics
    elif (
        status_codes & {401}
        or any(marker in combined for marker in (
            "unauthorized",
            "authenticationerror",
            "invalid api key",
            "invalid_api_key",
            "invalid credentials",
            "authentication failed",
        ))
    ):
        code = "auth"
    elif (
        status_codes & {403}
        or any(marker in combined for marker in (
            "forbidden",
            "user location is not supported",
            "location not supported",
            "geo-block",
            "geoblock",
            "country, region, or territory",
        ))
    ):
        code = "forbidden_geo"
    elif (
        status_codes & {429}
        or any(marker in combined for marker in ("ratelimiterror", "rate limit", "too many requests"))
    ):
        code = "rate_limit"
    elif (
        status_codes & {402}
        or any(marker in combined for marker in (
            "insufficientbalance",
            "insufficient balance",
            "insufficient credits",
            "credit balance",
            "quota",
            "purchase credits",
            "billing",
            "balance exhausted",
        ))
    ):
        code = "insufficient_balance_quota"
    elif (
        status_codes & {400, 409, 422}
        or "badrequesterror" in type_text
        or any(marker in combined for marker in (
            "payment_method_not_found",
            "provider rejected",
            "rejected by provider",
            "declined",
            "decline",
            "invalid parameter",
        ))
    ):
        code = "provider_rejection"
    elif (
        any(500 <= status < 600 for status in status_codes)
        or any(marker in combined for marker in (
            "internalservererror",
            "service unavailable",
            "server error",
            "server exception",
            "overloaded",
        ))
    ):
        code = "provider_5xx"
    elif any(marker in combined for marker in ("output budget exhausted", "output_budget_exhausted")):
        code = "output_budget_exhausted"
    elif any(marker in combined for marker in (
        "empty response",
        "empty content",
        "empty data",
        "no response data",
        "returned no ",
    )):
        code = "empty_response"
    elif (
        any(marker in type_text for marker in ("airesponseerror", "jsondecodeerror", "invalidresponse"))
        or any(marker in combined for marker in (
            "invalid response",
            "no file url",
            "no taskid",
            "cannot decode",
        ))
    ):
        code = "invalid_response"
    elif any(marker in combined for marker in (
        "api key",
        "api ключ",
        "not configured",
        "не настро",
        "configuration",
        "конфигурац",
        "unsupported provider",
        "unsupported model",
        "unknown provider",
        "неизвестный провайдер",
        "неподдерживаемый провайдер",
        "model unavailable",
        "modelunavailableerror",
        "модель недоступна",
        "missing config",
    )):
        code = "configuration"
    elif any(type(item).__name__ in {"AttributeError", "KeyError", "TypeError", "AssertionError"} for item in chain):
        code = "application_internal"
    else:
        code = "unknown"

    return code, _ERROR_CLASS_DESCRIPTIONS[code]


def classify_ai_error(exception: Exception | None, provider: str | None = None) -> tuple[str, str]:
    """
    Classify low-level provider exceptions into standardized error codes
    and concise, human-readable Russian descriptions.
    """
    if exception is None:
        return "unknown", "Неизвестная ошибка"

    exc_type = type(exception).__name__
    text = " ".join(str(item) for item in exception_chain(exception)).lower()

    if "отключена провайдером" in text or "modelunavailableerror" in exc_type.lower():
        return "retired_model_unsupported", "Модель отключена провайдером и не поддерживается"

    from provider_failures import normalize_exception
    failure = normalize_exception(exception, provider or "")
    generic_code, generic_description = classify_external_error(exception, provider=provider)
    canonical_code = failure.classification if failure.classification != "unknown" else generic_code
    legacy_code = {
        "auth": "auth_invalid_key",
        "forbidden_geo": "geo_blocked" if any(marker in text for marker in ("location", "country", "region", "territory")) else "auth_forbidden",
        "permission": "auth_forbidden",
        "rate_limit": "rate_limited",
        "insufficient_balance_quota": "insufficient_balance",
        "timeout": "timeout",
        "network_ssl": "network_ssl",
        "provider_5xx": "provider_5xx",
        "provider_overloaded": "provider_5xx",
        "provider_unavailable": "provider_5xx",
        "proxy_error": "network_error",
        "network_connection": "network_error",
        "empty_response": "empty_response",
        "invalid_response": "invalid_response",
        "configuration": "missing_config",
        "invalid_request": "provider_rejection",
        "context_limit": "provider_rejection",
        "content_policy": "provider_rejection",
        "provider_rejection": "provider_rejection",
    }.get(canonical_code, "general_error")
    if legacy_code != "general_error":
        legacy_descriptions = {
            "auth_invalid_key": "Неверный или неактивный API-ключ (401 Unauthorized)",
            "auth_forbidden": "Доступ запрещен провайдером (403 Forbidden)",
            "geo_blocked": "Блокировка доступа по региону (Geo-Block / 403 Forbidden)",
            "insufficient_balance": "Недостаточно средств, кредитов или квоты на балансе (402)",
            "rate_limited": "Превышен лимит запросов к API (429 Rate Limit)",
            "timeout": "Превышено время ожидания ответа от API (Timeout)",
            "provider_5xx": "Внутренняя ошибка или перегрузка сервиса провайдера (5xx)",
            "network_error": "Ошибка сетевого соединения с API",
            "empty_response": "Провайдер вернул пустой ответ",
            "invalid_response": "Провайдер вернул пустой или некорректный ответ",
            "missing_config": "API-ключ или конфигурация провайдера не настроены",
        }
        return legacy_code, legacy_descriptions.get(legacy_code, _ERROR_CLASS_DESCRIPTIONS.get(canonical_code, generic_description))
    clean_summary = exception_summary(exception)
    return "general_error", clean_summary


def _safe_extra_text(extra: dict[str, Any]) -> str:
    safe_items = []
    for key, value in extra.items():
        key_text = str(key)
        safe_value = "[REDACTED]" if _SENSITIVE_EXTRA_KEY.search(key_text) else sanitize_secret_values(str(value))
        safe_items.append(f"{key_text}={safe_value}")
    return "\n".join(safe_items)


async def notify_admins_about_error(
    bot: Bot,
    *,
    title: str,
    user_id: int | None = None,
    username: str | None = None,
    full_name: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    stage: str | None = None,
    details: str | None = None,
    extra: dict[str, Any] | None = None,
    provider_attempts: Sequence[dict[str, str | None]] | None = None,
    exception: Exception | None = None,
    classification_override: str | None = None,
    classification: str | None = None,
    classification_source: str | None = None,
    include_traceback: bool = True,
    logger: logging.Logger | None = None,
    level: int = logging.ERROR,
) -> None:
    log = logger or logging.getLogger(__name__)
    root_exception = root_cause_exception(exception)
    classification = classification_override or classification
    classification_description = None
    root_summary = None
    outcome = getattr(exception, "ai_outcome", None) if exception is not None else None
    if exception is not None:
        detected_classification, detected_description = classify_external_error(exception, provider=provider)
        if classification is None:
            classification = detected_classification
            classification_description = detected_description
        else:
            classification_description = _ERROR_CLASS_DESCRIPTIONS.get(
                classification,
                detected_description,
            )
        root_summary = sanitize_secret_values(exception_summary(root_exception or exception))
    elif classification:
        classification_description = describe_error_classification(classification)

    if isinstance(exception, BaseException) and include_traceback:
        raw_trace = "".join(traceback.format_exception(type(exception), exception, exception.__traceback__))
    else:
        raw_trace = ""
    trace = sanitize_secret_values(raw_trace)

    effective_details = details.strip() if details and details.strip() else None
    if exception is not None and effective_details:
        outer_summary = str(exception).strip()
        if effective_details in {outer_summary, root_summary}:
            effective_details = None
    if effective_details:
        effective_details = sanitize_secret_values(effective_details)

    log_lines = [title]
    if provider:
        log_lines.append(f"provider={provider}")
    if model:
        log_lines.append(f"model={model}")
    if stage:
        log_lines.append(f"stage={stage}")
    if classification:
        log_lines.append(f"classification={classification}")
    if root_exception is not None:
        log_lines.append(f"exception_class={type(root_exception).__name__}")
    if root_summary:
        log_lines.append(f"root_cause={root_summary}")
    if outcome:
        log_lines.append(f"outcome={sanitize_secret_values(str(outcome))}")
    if effective_details:
        log_lines.append(f"details={effective_details}")
    if provider_attempts:
        attempts_log = "; ".join(
            f"{attempt.get('provider') or 'unknown'}"
            f"[{attempt.get('status') or 'FAILED'}]"
            f"/{attempt.get('classification') or 'unknown'}="
            f"{sanitize_secret_values(attempt.get('error') or 'unknown error')}"
            for attempt in provider_attempts
        )
        log_lines.append(f"attempts={attempts_log}")
    if extra:
        log_lines.append(f"extra={_safe_extra_text(extra)}")

    from provider_failures import OPERATOR_CLASSES, RETRYABLE_CLASSES, ProviderFailure
    from sqlalchemy.exc import SQLAlchemyError

    err_target = root_exception or exception
    err_type_name = type(err_target).__name__ if err_target is not None else ""
    is_infra_or_db_error = (
        isinstance(
            err_target,
            (
                SQLAlchemyError,
                ConnectionError,
                OSError,
                TypeError,
                KeyError,
                AttributeError,
                NameError,
                UnboundLocalError,
                IndexError,
                ZeroDivisionError,
                AssertionError,
            ),
        )
        or any(
            k in err_type_name
            for k in (
                "OperationalError",
                "DatabaseError",
                "ProgrammingError",
                "IntegrityError",
                "InterfaceError",
                "InternalError",
                "DataError",
            )
        )
    )
    is_internal_class = classification in {"application_internal", "unknown", None}

    prov_failure = None
    for cand in (exception, root_exception):
        if isinstance(cand, ProviderFailure):
            prov_failure = cand
            break
        cand_f = getattr(cand, "failure", None)
        if isinstance(cand_f, ProviderFailure):
            prov_failure = cand_f
            break

    # Security: classification_source CANNOT be elevated to trusted by an arbitrary caller argument.
    # The genuine classification_source is strictly read from the verified ProviderFailure object.
    genuine_source = getattr(prov_failure, "classification_source", None) if prov_failure else None
    if genuine_source in (
        "provider_structured",
        "http_status_fallback",
        "transport",
        "sdk_typed_exception",
    ):
        effective_classification_source = "unverified" if classification_source == "unverified" else genuine_source
    else:
        effective_classification_source = genuine_source or "unverified"

    has_verified_provider_failure = (
        prov_failure is not None
        and effective_classification_source in (
            "provider_structured",
            "http_status_fallback",
            "transport",
            "sdk_typed_exception",
        )
    )

    # Strict typed contract: handled AI notice ONLY for confirmed provider failures (retryable / operator quota)
    # Explicit classification alone passed by caller NEVER proves normal provider failure.
    is_handled_ai = (
        not is_infra_or_db_error
        and not is_internal_class
        and has_verified_provider_failure
        and (prov_failure.classification in (OPERATOR_CLASSES | RETRYABLE_CLASSES))
    )

    if is_handled_ai:
        ai_notice_lines = [
            f"Handled AI notice: {title}",
            f"stage={stage}",
        ]
        if provider:
            ai_notice_lines.append(f"provider={provider}")
        if classification:
            ai_notice_lines.append(f"failure_type={classification}")
        log.warning(" | ".join(ai_notice_lines))
    elif exception is not None and include_traceback:
        log.log(level, " | ".join(log_lines), exc_info=exception)
    else:
        log.log(level, " | ".join(log_lines))

    message_lines = [f"⚠️ <b>{html.escape(title)}</b>"]
    bot_display, bot_platform = resolve_notification_bot_identity()
    if bot_display != "не определён":
        message_lines.append(f"Бот: {format_bot_identity_line(bot_display, bot_platform)}")
    is_ai_context = bool(
        (stage and stage.strip().lower() in _OPERATION_LABELS)
        or (provider and provider.strip().lower() in _AI_PROVIDER_NAMES)
        or provider_attempts
    )
    if is_ai_context:
        if stage and stage.strip().lower() in _OPERATION_LABELS:
            message_lines.append(f"Операция: {html.escape(format_operation_label(stage))}")
        is_fallback_ok = bool(
            stage == "ai_provider_fallback"
            or (
                provider_attempts
                and any(str(att.get("status", "")).lower() == "success" for att in provider_attempts)
            )
        )
        multi_failed_infos = []
        if provider_attempts and not is_fallback_ok and len(provider_attempts) >= 2:
            for att in provider_attempts:
                if isinstance(att, dict):
                    info = _extract_attempt_info(
                        att,
                        default_operation=_sanitize_safe_operation_token(stage, default="chat"),
                        per_provider=True,
                    )
                    if not info["is_success"]:
                        multi_failed_infos.append(info)
        if len(multi_failed_infos) >= 2 and any(
            info["classification"] != "unknown" or info["is_not_called"] for info in multi_failed_infos
        ):
            has_not_called = any(info["is_not_called"] for info in multi_failed_infos[1:])
            if has_not_called:
                message_lines.append(
                    "Что произошло: Основной AI-провайдер не сработал, а резервный провайдер настроен некорректно и не был вызван."
                )
                message_lines.append(
                    "Последствия: AI-запрос завершился ошибкой (резервный запрос не отправлялся) и не был выполнен."
                )
            else:
                message_lines.append("Что произошло: Не сработали основной и резервный AI-провайдеры.")
                message_lines.append("Последствия: AI-запрос завершился ошибкой на обоих провайдерах и не был выполнен.")
            action_bullets: list[str] = []
            for idx_info, info in enumerate(multi_failed_infos):
                role_label = "Основной" if idx_info == 0 else "Резервный"
                prov_label = f"{role_label} ({info['provider']})" if info["has_provider"] else role_label
                mark = "⚙️" if info["is_not_called"] else "❌"
                mod_disp = info["model"] or "—"
                prov_disp = f"{info['provider']} / {mod_disp}" if info["has_provider"] else "не настроен"
                message_lines.append(
                    f"<b>{role_label}:</b> {html.escape(prov_disp)} {mark} — "
                    f"{html.escape(_lowercase_first(info['reason_desc']))}{info['inline_tags']}"
                )
                if info["admin_action"]:
                    action_bullets.append(
                        f"• <b>{html.escape(prov_label)}:</b> {html.escape(info['admin_action'])}"
                    )
            if action_bullets:
                message_lines.append("Что делать:\n" + "\n".join(action_bullets))
        else:
            ai_reason_desc = (
                describe_error_classification(
                    classification,
                    failure=prov_failure,
                    provider=provider,
                )
                if (classification or prov_failure is not None)
                else classification_description
            )
            if ai_reason_desc:
                message_lines.append(f"Что произошло: {html.escape(ai_reason_desc)}.")
            if is_fallback_ok:
                message_lines.append("Последствия: Ответ от резервного AI-провайдера получен успешно.")
            else:
                message_lines.append("Последствия: AI-запрос завершился ошибкой и не был выполнен.")
            if classification or prov_failure is not None:
                message_lines.append(
                    f"Что делать: {html.escape(describe_admin_action(classification, failure=prov_failure, fallback_succeeded=is_fallback_ok, provider=provider))}"
                )
    if user_id is not None:
        message_lines.append(f"Пользователь: {_user_ref(user_id, username, full_name)}")
    if provider and not provider_attempts:
        message_lines.append(f"Провайдер: <code>{html.escape(provider)}</code>")
    if model and not provider_attempts:
        message_lines.append(f"Модель: <code>{html.escape(model)}</code>")
    if stage:
        message_lines.append(f"Этап: <code>{html.escape(stage)}</code>")
    if classification:
        message_lines.append(f"Классификация: <code>{html.escape(classification)}</code>")
    if root_exception is not None:
        message_lines.append(f"Исключение: <code>{html.escape(type(root_exception).__name__)}</code>")
    if root_summary:
        message_lines.append(f"Корневая причина: <code>{html.escape(_shorten(root_summary, 1800))}</code>")
    if outcome:
        message_lines.append(f"Результат: <code>{html.escape(_shorten(str(outcome), 300))}</code>")
    if classification_description and not effective_details and not is_ai_context:
        message_lines.append(f"Описание: <code>{html.escape(classification_description)}</code>")
    if effective_details:
        message_lines.append(f"Ошибка: <code>{html.escape(_shorten(effective_details, 1800))}</code>")
    if provider_attempts:
        message_lines.append("Попытки провайдеров:")
        for index, attempt in enumerate(provider_attempts, start=1):
            attempt_provider = html.escape(attempt.get("provider") or "неизвестно")
            attempt_model = attempt.get("model")
            model_suffix = f" (<code>{html.escape(attempt_model)}</code>)" if attempt_model else ""
            attempt_status = html.escape(attempt.get("status") or "FAILED")
            attempt_classification = attempt.get("classification")
            classification_suffix = (
                f" · классификация: <code>{html.escape(attempt_classification)}</code>"
                if attempt_classification
                else ""
            )
            attempt_exception_class = attempt.get("exception_class")
            exception_suffix = (
                f" · класс: <code>{html.escape(attempt_exception_class)}</code>"
                if attempt_exception_class
                else ""
            )
            succeeded = str(attempt.get("status", "")).lower() == "success"
            raw_err = (attempt.get("result") or "Ответ получен") if succeeded else (attempt.get("error") or "неизвестная ошибка")
            result_label = "Результат" if succeeded else "Ошибка"
            attempt_error = html.escape(_shorten(sanitize_secret_values(raw_err), 900))
            message_lines.append(
                f"{index}. <b>{attempt_provider}</b>{model_suffix} · статус: <code>{attempt_status}</code>"
                f"{classification_suffix}{exception_suffix}\n"
                f"{result_label}: <code>{attempt_error}</code>"
            )
    if extra:
        safe_extra = _shorten(_safe_extra_text(extra), 1200)
        message_lines.append(f"Контекст: <code>{html.escape(safe_extra)}</code>")
    if trace and trace.strip() and trace.strip() != "NoneType: None":
        message_lines.append(f"Traceback: <code>{html.escape(_shorten(trace, 1800))}</code>")

    if any(getattr(cand, "admin_alert_handled", False) for cand in (exception, root_exception) if cand is not None):
        return

    is_operator_redirect = (
        bool(prov_failure.operator_action_required)
        if prov_failure is not None
        else (
            classification in OPERATOR_CLASSES
            or (root_exception is not None and type(root_exception).__name__ == "InsufficientBalanceError")
        )
    )
    if is_operator_redirect:
        from ai_incident_manager import (
            normalize_incident_operation,
            normalize_incident_provider,
            process_ai_incident_notifications,
            record_ai_provider_failure,
        )

        incident_already_recorded = bool(provider_attempts) or any(
            getattr(cand, "ai_incident_recorded", False)
            for cand in (exception, root_exception)
            if cand is not None
        )
        eff_provider = normalize_incident_provider(
            provider,
            fallback_from_error=prov_failure or exception or root_exception,
        )
        eff_operation = normalize_incident_operation(stage) or normalize_incident_operation(
            getattr(prov_failure, "operation", None)
        )
        is_ai_operator_redirect = bool(
            is_ai_context
            or incident_already_recorded
            or stage in ("ai_provider_fallback", "check_credit_balance")
            or (eff_provider is not None and eff_operation is not None)
        )
        if is_ai_operator_redirect:
            if stage not in ("ai_provider_fallback", "check_credit_balance"):
                if not incident_already_recorded:
                    if eff_provider is not None and eff_operation is not None:
                        try:
                            await record_ai_provider_failure(
                                origin_instance_id=None,
                                provider=eff_provider,
                                error=exception or root_exception or Exception(details or title),
                                operation=eff_operation,
                                model=model,
                            )
                        except Exception as rec_exc:
                            log.warning("Could not record AI provider failure in incident manager: %s", rec_exc)
                    else:
                        log.debug(
                            "Skipping persistent AI incident redirect for unresolved AI scope provider=%r stage=%r",
                            provider,
                            stage,
                        )
                if isinstance(bot, Bot):
                    try:
                        await process_ai_incident_notifications(bot)
                    except Exception as flush_exc:
                        log.debug("Best-effort AI incident outbox flush skipped: %s", flush_exc)
            return

    admin_text = "\n".join(message_lines)
    admin_ids = await get_all_admin_ids()
    for admin_id in admin_ids:
        try:
            await bot.send_message(admin_id, admin_text, parse_mode="HTML")
        except Exception as send_exc:
            log.error("Failed to deliver admin error notification admin_id=%s error=%s", admin_id, send_exc)


_terminal_failure_cooldown = KeyedAlertCooldown(timedelta(minutes=30))
_output_budget_cooldown = KeyedAlertCooldown(timedelta(minutes=30))
_insufficient_balance_cooldown = KeyedAlertCooldown(timedelta(hours=6))


def reset_insufficient_balance_cooldown(provider: str | None = None) -> None:
    """Reset insufficient balance alert cooldown in error_reporting."""
    if provider:
        norm = provider.strip()
        _insufficient_balance_cooldown.reset(f"balance:{norm}")
        _insufficient_balance_cooldown.reset(f"balance:{norm.upper()}")
        _insufficient_balance_cooldown.reset(f"balance:{norm.lower()}")
    else:
        _insufficient_balance_cooldown.reset_all()


def extract_error_metadata(
    exception: Exception | None,
    provider: str | None = None,
) -> dict[str, Any]:
    """Extract structured failure diagnostics and provider metadata without fragile regexes."""
    if exception is None:
        return {
            "error_type": None,
            "error_message": None,
            "error_classification": None,
            "http_status": None,
            "finish_reason": None,
            "diagnostics": None,
            "provider_response_payload": None,
            "provider_code": None,
            "provider_message": None,
        }

    chain = exception_chain(exception, include_context=True)
    root = root_cause_exception(exception) or exception
    error_type = type(root).__name__ if root is not None else type(exception).__name__
    raw_msg = str(exception).strip() or str(root).strip()
    error_message = sanitize_secret_values(raw_msg)

    http_status = getattr(exception, "http_status", None)
    if http_status is None:
        http_status = _extract_transport_http_status(exception)

    finish_reason = getattr(exception, "finish_reason", None)
    diagnostics = getattr(exception, "diagnostics", None)
    provider_response_payload = getattr(exception, "provider_response_payload", None)
    provider_code = getattr(exception, "provider_code", None)
    provider_message = getattr(exception, "provider_message", None)

    for item in chain:
        if finish_reason is None and hasattr(item, "finish_reason"):
            finish_reason = getattr(item, "finish_reason")
        if diagnostics is None and hasattr(item, "diagnostics"):
            diagnostics = getattr(item, "diagnostics")
        if provider_response_payload is None and hasattr(item, "provider_response_payload"):
            provider_response_payload = getattr(item, "provider_response_payload")
        if provider_code is None and hasattr(item, "provider_code"):
            provider_code = getattr(item, "provider_code")
        if provider_message is None and hasattr(item, "provider_message"):
            provider_message = getattr(item, "provider_message")
        if provider_response_payload is None and hasattr(item, "response"):
            resp = getattr(item, "response")
            if resp is not None:
                resp_headers = getattr(resp, "headers", None)
                content_type = str(
                    resp_headers.get("content-type", "")
                    if resp_headers is not None and hasattr(resp_headers, "get")
                    else ""
                ).lower()
                if "text/event-stream" not in content_type:
                    try:
                        if hasattr(resp, "text"):
                            provider_response_payload = getattr(resp, "text")
                    except Exception:
                        pass
                if provider_response_payload is None:
                    body = getattr(item, "body", None)
                    if body is not None:
                        try:
                            provider_response_payload = json.dumps(body, ensure_ascii=False, default=str)
                        except Exception:
                            provider_response_payload = str(body)

    from provider_failures import normalize_exception, safe_message
    failure = normalize_exception(exception, provider or "")
    classification = failure.classification
    previous = diagnostics if isinstance(diagnostics, dict) else vars(diagnostics) if hasattr(diagnostics, "__dict__") else {}
    diagnostics = {**previous, **failure.diagnostics()}
    provider_code = failure.provider_error_code or provider_code
    provider_message = failure.provider_error_message or safe_message(provider_message)
    if provider_response_payload is None:
        provider_response_payload = None
    error_message = safe_message(error_message)

    return {
        "error_type": error_type,
        "error_message": error_message,
        "error_classification": classification,
        "http_status": http_status,
        "finish_reason": finish_reason,
        "diagnostics": diagnostics,
        "provider_response_payload": provider_response_payload,
        "provider_code": provider_code,
        "provider_message": provider_message,
    }


async def _dispatch_admin_alert_text(bot: Bot | None, text: str) -> bool:
    """Best-effort alert delivery to configured administrators using isolated routing."""
    try:
        if bot is not None:
            admin_ids = await get_all_admin_ids()
            if not admin_ids:
                return False
            delivered = False
            for admin_id in admin_ids:
                if isinstance(admin_id, int) and 0 < admin_id < 100_000_000_000:
                    try:
                        await bot.send_message(admin_id, text, parse_mode="HTML")
                        delivered = True
                    except Exception as exc:
                        logging.getLogger(__name__).error("Failed to send admin alert to %s: %s", admin_id, exc)
            return delivered

        # Bot is None (e.g. running inside MAX bot process or background worker)
        from notification_routing import send_admin_notification, EventCategory
        return await send_admin_notification(text, category=EventCategory.AI_ERROR)
    except Exception as exc:
        logging.getLogger(__name__).error("Admin alert delivery failed: %s", exc)
        return False


async def send_terminal_ai_failure_alert(
    bot: Bot | None = None,
    *,
    platform: str = "telegram",
    user_id: int | None = None,
    user: Any | None = None,
    chat_id: int | None = None,
    bot_name: str | None = None,
    origin_instance_id: str | None = None,
    request_type: str = "chat",
    primary_provider: str | None = None,
    primary_model: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    title: str | None = None,
    stage: str | None = None,
    details: str | None = None,
    fallback_provider: str | None = None,
    fallback_model: str | None = None,
    exception: Exception | None = None,
    primary_error: Exception | Any | None = None,
    fallback_error: Exception | Any | None = None,
    classification: str | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    ai_log_ids: Sequence[int | str] | None = None,
    provider_attempts: Sequence[dict[str, Any]] | None = None,
    attempts: Sequence[dict[str, Any]] | None = None,
    dialogue_id: int | None = None,
    topic_id: int | None = None,
    topic_name: str | None = None,
    username: str | None = None,
    full_name: str | None = None,
    incident_id: int | None = None,
    credential_scope: str | None = None,
    attempt_started_at: datetime | None = None,
    session_maker: Any = None,
) -> bool:
    """Send realtime terminal AI failure alert to Telegram admins with 30m cooldown."""
    if user is not None:
        user_id = getattr(user, "user_id", None) or getattr(user, "id", None) or user_id
        chat_id = getattr(user, "chat_id", None) or chat_id
        username = getattr(user, "username", None) or username
        full_name = getattr(user, "full_name", None) or getattr(user, "name", None) or full_name
        platform = getattr(user, "platform", platform) or platform
        dialogue_id = getattr(user, "dialogue_id", None) or dialogue_id
        topic_id = getattr(user, "topic_id", None) or topic_id
        topic_name = getattr(user, "topic_name", None) or topic_name

    provider_attempts = provider_attempts or attempts
    first_att_provider = None
    first_att_model = None
    if provider_attempts:
        for _cand_att in provider_attempts:
            if isinstance(_cand_att, dict) and _cand_att.get("provider"):
                first_att_provider = str(_cand_att.get("provider")).strip() or None
                first_att_model = str(_cand_att.get("model") or "").strip() or None
                break
    primary_provider = primary_provider or provider or first_att_provider or "unknown"
    primary_model = primary_model or model or first_att_model or "—"
    error_message = error_message or details

    from provider_failures import (
        CANONICAL_CLASSES,
        KNOWN_EXCEPTION_NAMES,
        KNOWN_TECHNICAL_CODES,
        canonical_classification,
        normalize_exception,
    )

    attached_failure = _extract_provider_failure(exception)
    prov_failure = attached_failure
    canon_cls = canonical_classification(classification) if classification else None
    if (not canon_cls or canon_cls == "unknown") and attached_failure is not None:
        canon_cls = canonical_classification(attached_failure.classification)
    if (not canon_cls or canon_cls == "unknown") and exception is not None:
        exc_explicit = getattr(exception, "classification", None)
        if exc_explicit:
            canon_cls = canonical_classification(exc_explicit)
        if not canon_cls or canon_cls == "unknown":
            norm_failure = normalize_exception(
                exception,
                provider=primary_provider or "",
                operation=request_type or "chat",
            )
            if prov_failure is None:
                prov_failure = norm_failure
            canon_cls = canonical_classification(norm_failure.classification)
        if not canon_cls or canon_cls == "unknown":
            det_cls, _ = classify_external_error(exception, provider=primary_provider)
            canon_cls = canonical_classification(det_cls)
    elif prov_failure is None and exception is not None:
        prov_failure = normalize_exception(
            exception,
            provider=primary_provider or "",
            operation=request_type or "chat",
        )

    if canon_cls and canon_cls in CANONICAL_CLASSES and canon_cls != "unknown":
        cls_str = canon_cls
    else:
        cls_str = "provider_failure"

    if error_type and (
        error_type.lower() in KNOWN_TECHNICAL_CODES
        or error_type in KNOWN_EXCEPTION_NAMES
        or error_type in _ERROR_CLASS_DESCRIPTIONS
    ):
        err_type_str = error_type
    elif exception is not None:
        t_name = type(exception).__name__
        err_type_str = (
            t_name
            if (
                t_name in KNOWN_EXCEPTION_NAMES
                or t_name.lower() in KNOWN_TECHNICAL_CODES
                or t_name in _ERROR_CLASS_DESCRIPTIONS
            )
            else "AIServiceError"
        )
    else:
        err_type_str = "AIServiceError"

    # Durable DB-backed outbox delivery: resolve incident & canonical origin identity FIRST
    # so the notification always identifies the actual source bot instance without guessing.
    try:
        from ai_incident_manager import (
            enqueue_terminal_ai_failure_notification,
            process_ai_incident_notifications,
            record_ai_provider_failure,
        )
        target_incident_id = incident_id
        resolved_origin_id = origin_instance_id
        if target_incident_id is None:
            err_for_inc = primary_error or exception or Exception(err_type_str)
            target_inc = await record_ai_provider_failure(
                origin_instance_id=origin_instance_id,
                provider=primary_provider or provider or "unknown",
                error=err_for_inc,
                operation=request_type or "chat",
                model=primary_model or model,
                credential_scope=credential_scope,
                attempt_started_at=attempt_started_at,
                enqueue_notification=False,
                session_maker=session_maker,
                allow_transient_carrier=True,
            )
            if target_inc:
                if target_inc.status == "superseded":
                    logging.getLogger(__name__).info(
                        "[AI Terminal Alert] Stale failure belongs to superseded generation. Suppressing terminal alert."
                    )
                    return False
                target_incident_id = target_inc.id
                resolved_origin_id = resolved_origin_id or target_inc.origin_instance_id
        elif not resolved_origin_id:
            resolved_origin_id = await _lookup_incident_origin_instance_id(
                target_incident_id,
                session_maker=session_maker,
            )

        if target_incident_id is None:
            logging.getLogger(__name__).error(
                "[AI Terminal Alert] Could not create or resolve incident for terminal alert. Delivery not guaranteed."
            )
            return False

        b_name, platform_norm = resolve_notification_bot_identity(
            origin_instance_id=resolved_origin_id,
            platform=platform,
            bot_name=bot_name,
        )
        header_prefix = f"[{platform_norm}] " if platform_norm else ""

        if title:
            t_str = sanitize_secret_values(str(title).strip())
            t_str = re.sub(r"(?i)\b(patient|user|client|customer|token|secret)[_-]?\w+\b", "[REDACTED]", t_str)
            # Extract inner content if already wrapped in canonical bold header
            match_header = re.match(r"^🚨\s*<b>(?:\[.*?\])?\s*(.*?)\s*</b>$", t_str, flags=re.DOTALL)
            inner_title = match_header.group(1) if match_header else t_str
            alert_title = f"🚨 <b>{header_prefix}{html.escape(inner_title)}</b>\n\n"
        else:
            title_suffix = _format_operation_title_suffix(request_type)
            alert_title = f"🚨 <b>{header_prefix}Сбой ИИ {html.escape(title_suffix)}</b>\n\n"

        raw_req_op = _sanitize_safe_operation_token(request_type, default="chat")
        valid_attempts = [att for att in (provider_attempts or ()) if isinstance(att, dict)]

        # Identify primary and fallback-provider attempt dicts without confusing same-provider model retries
        primary_att_dict: dict[str, Any] | None = None
        fallback_att_dict: dict[str, Any] | None = None
        primary_att_idx: int | None = None
        fallback_att_idx: int | None = None
        for idx_att, att in enumerate(valid_attempts):
            r_role = str(att.get("attempt_role") or att.get("role") or "").strip().lower()
            r_kind = str(att.get("fallback_kind") or "").strip().lower()
            if r_kind == "provider" or (r_role == "fallback" and r_kind != "model"):
                fallback_att_dict = att
                fallback_att_idx = idx_att
            elif r_role == "primary" and primary_att_dict is None:
                primary_att_dict = att
                primary_att_idx = idx_att

        if primary_att_dict is None and valid_attempts:
            primary_att_dict = valid_attempts[0]
            primary_att_idx = 0

        if fallback_att_dict is None and len(valid_attempts) >= 2:
            if fallback_provider:
                norm_fb_prov = str(fallback_provider).strip().lower()
                for idx_att in range(len(valid_attempts) - 1, 0, -1):
                    att = valid_attempts[idx_att]
                    r_kind = str(att.get("fallback_kind") or "").strip().lower()
                    if r_kind == "model":
                        continue
                    att_p = str(att.get("provider") or "").strip().lower()
                    if att_p == norm_fb_prov or idx_att == len(valid_attempts) - 1:
                        fallback_att_dict = att
                        fallback_att_idx = idx_att
                        break
            else:
                last_att = valid_attempts[-1]
                last_st = str(last_att.get("status") or "").strip().upper()
                last_kind = str(last_att.get("fallback_kind") or "").strip().lower()
                if last_kind != "model" and last_st in ("CONFIGURATION_ERROR", "NOT_CALLED", "SKIPPED"):
                    fallback_att_dict = last_att
                    fallback_att_idx = len(valid_attempts) - 1

        has_fallback_context = bool(
            fallback_provider
            or fallback_error is not None
            or fallback_att_dict is not None
        )
        has_rich_per_provider_context = bool(
            primary_error is not None
            or fallback_error is not None
            or (primary_att_dict is not None and fallback_att_dict is not None)
        )

        # Resolve per-provider failure details from ProviderFailure + attempt diagnostics (no parallel classifier)
        if has_fallback_context and has_rich_per_provider_context:
            primary_exc_obj = primary_error if primary_error is not None else (
                exception if (fallback_error is None and fallback_att_dict is not None and str(fallback_att_dict.get("status") or "").upper() in ("CONFIGURATION_ERROR", "NOT_CALLED", "SKIPPED")) else None
            )
            fallback_exc_obj = fallback_error if fallback_error is not None else (
                exception if (primary_error is not None and primary_error is not exception) else None
            )
            fallback_info = _extract_attempt_info(
                fallback_att_dict,
                provider=fallback_provider,
                model=fallback_model,
                exc=fallback_exc_obj,
                default_operation=raw_req_op,
                explicit_classification=classification if (fallback_exc_obj is None and fallback_att_dict is None) else None,
                has_executed_fallback=True,
                per_provider=True,
            )
            primary_info = _extract_attempt_info(
                primary_att_dict,
                provider=primary_provider,
                model=primary_model,
                exc=primary_exc_obj,
                default_operation=raw_req_op,
                explicit_classification=None,
                has_executed_fallback=not fallback_info["is_not_called"],
                per_provider=True,
            )
            if fallback_info["is_not_called"]:
                # Mode 2: Primary executed & failed; fallback enabled/configured but NOT called due to config error
                what_happened = (
                    "Основной AI-провайдер не сработал, а резервный провайдер настроен некорректно и не был вызван."
                )
                consequence = (
                    "AI-запрос завершился сбоем (выполнялся только запрос к основному провайдеру; "
                    "резервный запрос не отправлялся), ответ от ИИ по этому запросу не получен."
                )
                prim_disp = f"{primary_info['provider'] or primary_provider} / {primary_info['model'] or primary_model}"
                primary_line = (
                    f"<b>Основной:</b> {html.escape(prim_disp)} ❌ — "
                    f"{html.escape(_lowercase_first(primary_info['reason_desc']))}{primary_info['inline_tags']}\n"
                )
                if fallback_info["has_provider"] and fallback_info["has_model"]:
                    fb_disp = f"{fallback_info['provider']} / {fallback_info['model']}"
                elif fallback_info["has_provider"]:
                    fb_disp = f"{fallback_info['provider']} / не указана"
                elif fallback_info["has_model"]:
                    fb_disp = f"не указан / {fallback_info['model']}"
                else:
                    fb_disp = "не настроен"
                fb_lines = (
                    f"<b>Резервный:</b> {html.escape(fb_disp)} ⚙️ — "
                    f"{html.escape(fallback_info['reason_desc'])}{fallback_info['inline_tags']}\n"
                )
                prim_action_label = f"Основной ({primary_info['provider'] or primary_provider})"
                fb_action_label = f"Резервный ({fallback_info['provider']})" if fallback_info["has_provider"] else "Резервный"
                admin_action_html = (
                    f"\n• <b>{html.escape(prim_action_label)}:</b> {html.escape(primary_info['admin_action'])}\n"
                    f"• <b>{html.escape(fb_action_label)}:</b> {html.escape(fallback_info['admin_action'])}"
                )
                tech_detail_lines = [
                    f"Основной сбой: {primary_info['tech_summary']}",
                    f"Резервный: {fallback_info['tech_summary']}",
                ]
                eff_cls_display = (
                    primary_info["classification"]
                    if primary_info["classification"] != "unknown"
                    else cls_str
                )
            else:
                # Mode 1: Both primary & fallback executed and failed
                prim_http = primary_info["http_status"]
                fb_http = fallback_info["http_status"]
                causes_differ = (
                    primary_info["classification"] != fallback_info["classification"]
                    or (
                        primary_info["detail_code"]
                        and fallback_info["detail_code"]
                        and primary_info["detail_code"].lower() != fallback_info["detail_code"].lower()
                    )
                    or primary_info["reason_desc"] != fallback_info["reason_desc"]
                )
                if prim_http is not None and fb_http is not None and prim_http == fb_http and causes_differ:
                    what_happened = (
                        f"Не сработали основной и резервный AI-провайдеры "
                        f"(оба вернули HTTP {prim_http}, но причины сбоя разные)."
                    )
                elif causes_differ:
                    what_happened = (
                        "Не сработали основной и резервный AI-провайдеры (причины сбоя у них разные)."
                    )
                else:
                    what_happened = "Не сработали основной и резервный AI-провайдеры."
                consequence = "AI-запрос завершился сбоем на обоих провайдерах, ответ от ИИ по этому запросу не получен."
                prim_disp = f"{primary_info['provider'] or primary_provider} / {primary_info['model'] or primary_model}"
                fb_disp = f"{fallback_info['provider'] or fallback_provider or 'Unknown'} / {fallback_info['model'] or fallback_model or '—'}"
                primary_line = (
                    f"<b>Основной:</b> {html.escape(prim_disp)} ❌ — "
                    f"{html.escape(_lowercase_first(primary_info['reason_desc']))}{primary_info['inline_tags']}\n"
                )
                fb_lines = (
                    f"<b>Резервный:</b> {html.escape(fb_disp)} ❌ — "
                    f"{html.escape(_lowercase_first(fallback_info['reason_desc']))}{fallback_info['inline_tags']}\n"
                )
                prim_action_label = f"Основной ({primary_info['provider'] or primary_provider})"
                fb_action_label = f"Резервный ({fallback_info['provider'] or fallback_provider or 'резерв'})"
                admin_action_html = (
                    f"\n• <b>{html.escape(prim_action_label)}:</b> {html.escape(primary_info['admin_action'])}\n"
                    f"• <b>{html.escape(fb_action_label)}:</b> {html.escape(fallback_info['admin_action'])}"
                )
                tech_detail_lines = [
                    f"Основной сбой: {primary_info['tech_summary']}",
                    f"Резервный сбой: {fallback_info['tech_summary']}",
                ]
                eff_cls_display = cls_str

            # Show full attempts breakdown only when there are additional intermediate attempts (e.g. model retries)
            extra_attempts_needed = len(valid_attempts) > 2
            attempts_block = ""
            if extra_attempts_needed:
                lines = []
                for att in valid_attempts:
                    info = _extract_attempt_info(att, default_operation=raw_req_op, per_provider=True)
                    mark = "✅" if info["is_success"] else ("⚙️" if info["is_not_called"] else "❌")
                    p_disp = info["provider"] or "не указан"
                    m_disp = info["model"] or "—"
                    if info["is_success"]:
                        cls_info = ""
                    elif info["is_not_called"]:
                        cls_info = f" — {html.escape(info['reason_desc'])}{info['inline_tags']}"
                    elif info["classification"] != "unknown" or info["inline_tags"]:
                        cls_info = f" — {html.escape(_lowercase_first(info['reason_desc']))}{info['inline_tags']}"
                    else:
                        cls_info = ""
                    lines.append(f"• {html.escape(p_disp)} / {html.escape(m_disp)} {mark}{cls_info}")
                if lines:
                    attempts_block = "<b>Попытки:</b>\n" + "\n".join(lines) + "\n"
        elif has_fallback_context:
            # Mode 4: Legacy direct caller passed fallback_provider without per-attempt/per-error details
            eff_failure = attached_failure or (
                prov_failure
                if (
                    prov_failure is not None
                    and (
                        prov_failure.classification_source != "message_fallback"
                        or prov_failure.http_status is not None
                        or prov_failure.classification == cls_str
                    )
                )
                else None
            )
            reasoning_confirmed = cls_str == "empty_response" and _has_confirmed_reasoning_without_visible_text(exception)
            reason_desc = describe_error_classification(
                cls_str,
                failure=eff_failure,
                provider=primary_provider,
            )
            reasoning_hint = _extract_empty_content_reasoning_hint(exception) if reasoning_confirmed else ""
            reason_lower = _lowercase_first(reason_desc)
            primary_line = f"<b>Основной:</b> {html.escape(primary_provider)} / {html.escape(primary_model)} ❌\n"
            if cls_str == "configuration":
                what_happened = (
                    f"Основной AI-провайдер не сработал, а резервный провайдер настроен некорректно и не был вызван — {reason_lower}."
                )
                consequence = (
                    "AI-запрос завершился сбоем (выполнялся только запрос к основному провайдеру; "
                    "резервный запрос не отправлялся), ответ от ИИ по этому запросу не получен."
                )
                fb_lines = (
                    f"<b>Резервный:</b> {html.escape(fallback_provider or 'не настроен')} / "
                    f"{html.escape(fallback_model or '—')} ⚙️ — не вызывался: {html.escape(reason_lower)}\n"
                )
            else:
                what_happened = (
                    f"Не сработали основной и резервный AI-провайдеры — {reason_lower}{reasoning_hint}."
                )
                consequence = "AI-запрос завершился сбоем на обоих провайдерах, ответ от ИИ по этому запросу не получен."
                fb_lines = (
                    f"<b>Резервный:</b> {html.escape(fallback_provider or 'Unknown')} / "
                    f"{html.escape(fallback_model or '—')} ❌\n"
                )
            admin_action = describe_admin_action(
                cls_str,
                failure=eff_failure,
                fallback_succeeded=False,
                has_fallback_configured=bool(fallback_provider and cls_str != "configuration"),
                provider=primary_provider,
                reasoning_confirmed=reasoning_confirmed,
            )
            admin_action_html = f" {html.escape(admin_action)}"
            tech_meta = _format_safe_technical_meta(
                failure=eff_failure,
                classification=cls_str,
                err_type_str=err_type_str,
            )
            tech_detail_lines = [tech_meta] if tech_meta else []
            eff_cls_display = cls_str
            attempts_block = ""
        else:
            # Mode 3: Single provider only (fallback disabled, not configured, or not called)
            single_exc = primary_error if primary_error is not None else exception
            primary_info = _extract_attempt_info(
                primary_att_dict,
                provider=primary_provider,
                model=primary_model,
                exc=single_exc,
                default_operation=raw_req_op,
                explicit_classification=cls_str if cls_str != "provider_failure" else None,
                has_executed_fallback=False,
                per_provider=False,
            )
            reason_lower = _lowercase_first(primary_info["reason_desc"])
            what_happened = f"AI-провайдер не смог выполнить запрос — {reason_lower}."
            consequence = (
                "AI-запрос завершился сбоем (резервный провайдер не вызывался), "
                "ответ от ИИ по этому запросу не получен."
            )
            primary_line = f"<b>Основной:</b> {html.escape(primary_provider)} / {html.escape(primary_model)} ❌\n"
            fb_lines = ""
            admin_action_html = f" {html.escape(primary_info['admin_action'])}"
            eff_cls_display = (
                primary_info["classification"]
                if primary_info["classification"] != "unknown"
                else cls_str
            )
            tech_meta = _format_safe_technical_meta(
                failure=primary_info["failure"],
                detail_code=primary_info["detail_code"],
                classification=eff_cls_display,
                err_type_str=err_type_str,
            )
            tech_detail_lines = [tech_meta] if tech_meta else []
            attempts_block = ""
            if len(valid_attempts) >= 2:
                lines = []
                for att in valid_attempts:
                    info = _extract_attempt_info(att, default_operation=raw_req_op, per_provider=True)
                    mark = "✅" if info["is_success"] else ("⚙️" if info["is_not_called"] else "❌")
                    p_disp = info["provider"] or "не указан"
                    m_disp = info["model"] or "—"
                    if info["is_success"]:
                        cls_info = ""
                    elif info["is_not_called"]:
                        cls_info = f" — {html.escape(info['reason_desc'])}{info['inline_tags']}"
                    elif info["classification"] != "unknown" or info["inline_tags"]:
                        cls_info = f" — {html.escape(_lowercase_first(info['reason_desc']))}{info['inline_tags']}"
                    else:
                        cls_info = ""
                    lines.append(f"• {html.escape(p_disp)} / {html.escape(m_disp)} {mark}{cls_info}")
                if lines:
                    attempts_block = "<b>Попытки:</b>\n" + "\n".join(lines) + "\n"

        operation_label = format_operation_label(request_type)

        ai_log_line = "AI Log: не удалось сохранить"
        if ai_log_ids:
            safe_logs = [f"#{i}" for i in ai_log_ids if str(i).isdigit()]
            if safe_logs:
                label = "AI Log:" if len(safe_logs) == 1 else "AI Log IDs:"
                ai_log_line = f"{label} {', '.join(safe_logs)}"

        tech_platform = platform_norm or "не определена"
        extra_tech_block = ("\n".join(tech_detail_lines) + "\n") if tech_detail_lines else ""

        # Strictly typed diagnostic snapshot: ZERO PII (no user ID, chat ID, or raw exception/input strings)
        text = (
            f"{alert_title}"
            f"<b>Бот:</b> {format_bot_identity_line(b_name, platform_norm)}\n"
            f"<b>Операция:</b> {html.escape(operation_label)}\n"
            f"<b>Что произошло:</b> {html.escape(what_happened)}\n"
            f"{primary_line}"
            f"{fb_lines}"
            f"{attempts_block}"
            f"<b>Последствия:</b> {html.escape(consequence)}\n"
            f"<b>Что делать:</b>{admin_action_html}\n\n"
            f"<i>Технические детали:</i>\n"
            f"Платформа: <code>{html.escape(tech_platform)}</code> | Канал: <code>{html.escape(request_type)}</code>\n"
            f"{extra_tech_block}"
            f"Ошибка: <code>{html.escape(err_type_str)}</code>\n"
            f"Классификация: <code>{html.escape(eff_cls_display)}</code>\n"
            f"{ai_log_line}"
        )
        text = sanitize_secret_values(text)

        enqueued = await enqueue_terminal_ai_failure_notification(
            incident_id=target_incident_id,
            origin_instance_id=resolved_origin_id,
            text=text,
            cooldown_seconds=1800,
            session_maker=session_maker,
        )
        if not enqueued:
            # Suppressed by persistent DB cooldown (or invalid recipient configuration)
            return False

        # When running in Telegram bot process, trigger immediate outbox processing turn
        if bot is not None:
            await process_ai_incident_notifications(bot, session_maker=session_maker)
        return True

    except Exception as outbox_err:
        logging.getLogger(__name__).error(
            "[AI Terminal Alert] Terminal failure outbox delivery failed: %s. Delivery not guaranteed.",
            outbox_err,
            exc_info=True,
        )
        return False


async def send_output_budget_exhausted_alert(
    bot: Bot | None = None,
    *,
    platform: str = "telegram",
    user_id: int | None = None,
    user: Any | None = None,
    chat_id: int | None = None,
    bot_name: str | None = None,
    origin_instance_id: str | None = None,
    request_type: str = "chat",
    provider: str = "Deepseek",
    model: str = "",
    finish_reason: str = "length",
    visible_content_length: int = 0,
    reasoning_content_length: int = 0,
    max_tokens: int | str | None = None,
    ai_log_id: int | str | None = None,
    details: str | None = None,
    exception: Exception | None = None,
    attempts: Sequence[dict[str, Any]] | None = None,
    provider_attempts: Sequence[dict[str, Any]] | None = None,
    dialogue_id: int | None = None,
    topic_id: int | None = None,
    topic_name: str | None = None,
    username: str | None = None,
    full_name: str | None = None,
    incident_id: int | None = None,
    credential_scope: str | None = None,
    attempt_started_at: datetime | None = None,
    session_maker: Any = None,
) -> bool:
    """Send alert when AI provider exhausts output budget on tokens (30m cooldown)."""
    if user is not None:
        user_id = getattr(user, "user_id", None) or getattr(user, "id", None) or user_id
        chat_id = getattr(user, "chat_id", None) or chat_id
        username = getattr(user, "username", None) or username
        full_name = getattr(user, "full_name", None) or getattr(user, "name", None) or full_name
        platform = getattr(user, "platform", platform) or platform

    clean_provider = re.sub(r"[^A-Za-z0-9_\-\.]", "", str(provider or "Deepseek"))[:32] or "Deepseek"
    clean_model = re.sub(r"[^A-Za-z0-9_\-\./:]", "", str(model or "—"))[:64] or "—"
    raw_req_type = str(request_type or "chat").strip().lower()
    req_type_clean = (
        raw_req_type
        if raw_req_type in {"chat", "vision", "transcription", "image_generation", "image_edit", "edit_image", "followup"}
        else "chat"
    )

    safe_finish = str(finish_reason or "length").strip().lower()
    if safe_finish not in {"length", "max_tokens", "max_output_tokens", "token_limit", "context_length", "model_context_limit"}:
        safe_finish = "length"

    safe_vis_len = int(visible_content_length) if str(visible_content_length).isdigit() else 0
    safe_reas_len = int(reasoning_content_length) if str(reasoning_content_length).isdigit() else 0
    reasoning_present = False
    exc_diag = getattr(exception, "diagnostics", None) if exception is not None else None
    if exc_diag is not None:
        if isinstance(exc_diag, dict):
            diag_vis = exc_diag.get("visible_content_length")
            diag_reas = exc_diag.get("reasoning_content_length")
            diag_reas_present = bool(exc_diag.get("reasoning_content_present"))
            diag_finish = exc_diag.get("finish_reason")
        else:
            diag_vis = getattr(exc_diag, "visible_content_length", None)
            diag_reas = getattr(exc_diag, "reasoning_content_length", None)
            diag_reas_present = bool(getattr(exc_diag, "reasoning_content_present", False))
            diag_finish = getattr(exc_diag, "finish_reason", None)
        if safe_vis_len == 0 and isinstance(diag_vis, int) and diag_vis > 0:
            safe_vis_len = diag_vis
        if safe_reas_len == 0 and isinstance(diag_reas, int) and diag_reas > 0:
            safe_reas_len = diag_reas
        reasoning_present = diag_reas_present or safe_reas_len > 0
        if safe_finish == "length" and isinstance(diag_finish, str):
            cand_finish = diag_finish.strip().lower()
            if cand_finish in {"length", "max_tokens", "token_limit", "context_length", "model_context_limit", "max_output_tokens"}:
                safe_finish = cand_finish
    else:
        reasoning_present = safe_reas_len > 0

    if safe_finish == "length" and exception is not None:
        exc_finish = getattr(exception, "finish_reason", None)
        if isinstance(exc_finish, str):
            cand_exc_finish = exc_finish.strip().lower()
            if cand_exc_finish in {"length", "max_tokens", "token_limit", "context_length", "model_context_limit", "max_output_tokens"}:
                safe_finish = cand_exc_finish

    if max_tokens is None or str(max_tokens).strip().lower() in {"", "auto", "none"}:
        safe_max_tokens: int | str = "Auto (лимит провайдера)"
    elif str(max_tokens).isdigit():
        safe_max_tokens = int(max_tokens)
    else:
        safe_max_tokens = "Auto (лимит провайдера)"

    ai_log_str = f"#{ai_log_id}" if ai_log_id is not None and str(ai_log_id).isdigit() else "не зафиксирован"

    try:
        from ai_incident_manager import (
            enqueue_ai_notification_event,
            process_ai_incident_notifications,
            record_ai_provider_failure,
        )
        target_incident_id = incident_id
        resolved_origin_id = origin_instance_id
        if target_incident_id is None:
            err_for_inc = exception if isinstance(exception, Exception) else Exception("AI output budget exhausted (max_tokens)")
            target_inc = await record_ai_provider_failure(
                origin_instance_id=origin_instance_id,
                provider=clean_provider,
                error=err_for_inc,
                operation=req_type_clean,
                model=clean_model,
                credential_scope=credential_scope,
                attempt_started_at=attempt_started_at,
                enqueue_notification=False,
                session_maker=session_maker,
                allow_transient_carrier=True,
            )
            if target_inc:
                if target_inc.status == "superseded":
                    logging.getLogger(__name__).info("[AI Alert] Stale output budget failure on superseded key. Suppressing.")
                    return False
                target_incident_id = target_inc.id
                resolved_origin_id = resolved_origin_id or target_inc.origin_instance_id
        elif not resolved_origin_id:
            resolved_origin_id = await _lookup_incident_origin_instance_id(
                target_incident_id,
                session_maker=session_maker,
            )

        if target_incident_id is None:
            return False

        b_name, platform_norm = resolve_notification_bot_identity(
            origin_instance_id=resolved_origin_id,
            platform=platform,
            bot_name=bot_name,
        )
        header_prefix = f"[{platform_norm}] " if platform_norm else ""
        operation_label = format_operation_label(req_type_clean)
        tech_platform = platform_norm or "не определена"

        if safe_vis_len == 0 and safe_reas_len > 0:
            what_happened = (
                f"Модель потратила весь лимит токенов вывода ({safe_max_tokens}) на внутренние рассуждения "
                f"({safe_reas_len} симв.) и не сформировала видимый ответ."
            )
        elif safe_vis_len == 0 and reasoning_present:
            what_happened = (
                f"Модель потратила весь лимит токенов вывода ({safe_max_tokens}) на внутренние рассуждения "
                f"и не сформировала видимый ответ."
            )
        elif safe_vis_len == 0:
            what_happened = (
                f"Модель исчерпала лимит токенов вывода ({safe_max_tokens}) и не сформировала видимый ответ."
            )
        elif safe_reas_len > 0:
            what_happened = (
                f"Модель исчерпала лимит токенов вывода ({safe_max_tokens}) и оборвала ответ "
                f"(видимый текст: {safe_vis_len} симв., внутренние рассуждения: {safe_reas_len} симв.)."
            )
        else:
            what_happened = (
                f"Модель исчерпала лимит токенов вывода ({safe_max_tokens}) и оборвала ответ "
                f"(видимый текст: {safe_vis_len} симв.)."
            )

        consequence = (
            "Запрос к этому провайдеру не дал завершённого ответа. "
            "Если настроен резервный провайдер, бот попробует выполнить запрос через него; иначе запрос завершится сбоем."
        )
        admin_action = describe_admin_action(
            "output_budget_exhausted",
            fallback_succeeded=False,
            provider=clean_provider,
            reasoning_confirmed=reasoning_present,
        )
        counts_line = (
            f"Видимый текст: <code>{safe_vis_len}</code> | Рассуждения: <code>{safe_reas_len}</code> | max_tokens: <code>{safe_max_tokens}</code>"
            if reasoning_present
            else f"Видимый текст: <code>{safe_vis_len}</code> | max_tokens: <code>{safe_max_tokens}</code>"
        )

        title_line = (
            f"⚠️ <b>{header_prefix}{html.escape(clean_provider)} исчерпал лимит ответа "
            f"(исчерпал output budget)</b>\n\n"
        )
        text = (
            f"{title_line}"
            f"<b>Бот:</b> {format_bot_identity_line(b_name, platform_norm)}\n"
            f"<b>Операция:</b> {html.escape(operation_label)}\n"
            f"<b>Что произошло:</b> {html.escape(what_happened)}\n"
            f"<b>Провайдер и модель:</b> {html.escape(clean_provider)} / {html.escape(clean_model)} ❌\n"
            f"<b>Последствия:</b> {html.escape(consequence)}\n"
            f"<b>Что делать:</b> {html.escape(admin_action)}\n\n"
            f"<i>Технические детали:</i>\n"
            f"Платформа: <code>{html.escape(tech_platform)}</code> | Канал: <code>{html.escape(req_type_clean)}</code>\n"
            f"Причина: <code>{html.escape(safe_finish)}</code> | Классификация: <code>output_budget_exhausted</code>\n"
            f"{counts_line}\n"
            f"AI Log: {ai_log_str}"
        )
        text = sanitize_secret_values(text)

        enqueued = await enqueue_ai_notification_event(
            incident_id=target_incident_id,
            origin_instance_id=resolved_origin_id,
            event_type="output_budget_exhausted",
            text=text,
            cooldown_seconds=1800,
            session_maker=session_maker,
        )
        if not enqueued:
            return False

        if bot is not None:
            await process_ai_incident_notifications(bot, session_maker=session_maker)
        return True
    except Exception as exc:
        logging.getLogger(__name__).error("[AI Alert] Output budget alert failed: %s", exc, exc_info=True)
        return False


async def send_ai_fallback_used_alert(
    bot: Bot | None = None,
    *,
    platform: str = "telegram",
    user_id: int | None = None,
    user: Any | None = None,
    chat_id: int | None = None,
    bot_name: str | None = None,
    origin_instance_id: str | None = None,
    request_type: str = "chat",
    primary_provider: str | None = None,
    primary_model: str | None = None,
    failed_provider: str | None = None,
    failed_model: str | None = None,
    fallback_provider: str = "",
    fallback_model: str | None = None,
    primary_error: str | Exception | None = None,
    reason: str | Exception | None = None,
    failure_reason: str | Exception | None = None,
    ai_log_ids: Sequence[int | str] | None = None,
    provider_attempts: Sequence[dict[str, Any]] | None = None,
    attempts: Sequence[dict[str, Any]] | None = None,
    dialogue_id: int | None = None,
    topic_id: int | None = None,
    topic_name: str | None = None,
    username: str | None = None,
    full_name: str | None = None,
    incident_id: int | None = None,
    credential_scope: str | None = None,
    attempt_started_at: datetime | None = None,
    session_maker: Any = None,
) -> bool:
    """Send realtime notification via durable outbox that reserve AI provider was used successfully."""
    from provider_failures import (
        CANONICAL_CLASSES,
        KNOWN_EXCEPTION_NAMES,
        KNOWN_TECHNICAL_CODES,
        OPERATOR_CLASSES,
        ProviderFailure,
        canonical_classification,
        normalize_exception,
    )

    clean_primary_prov = re.sub(r"[^A-Za-z0-9_\-\.]", "", str(primary_provider or failed_provider or "Unknown"))[:32] or "Unknown"
    clean_primary_mod = re.sub(r"[^A-Za-z0-9_\-\./:]", "", str(primary_model or failed_model or "—"))[:64] or "—"
    clean_fallback_prov = re.sub(r"[^A-Za-z0-9_\-\.]", "", str(fallback_provider or "Unknown"))[:32] or "Unknown"
    clean_fallback_mod = re.sub(r"[^A-Za-z0-9_\-\./:]", "", str(fallback_model or "—"))[:64] or "—"
    raw_req_type = str(request_type or "chat").strip().lower()
    req_type_clean = (
        raw_req_type
        if raw_req_type in {"chat", "vision", "transcription", "image_generation", "image_edit", "edit_image", "followup"}
        else "chat"
    )

    err_target = primary_error or reason or failure_reason
    err_type_str = "ProviderFailure"
    cls_candidate = None
    prov_failure = _extract_provider_failure(err_target)
    explicit_detail_code: str | None = None

    if isinstance(err_target, ProviderFailure):
        cls_candidate = err_target.classification
        code = err_target.detail_code or err_target.provider_error_type or ""
        code_norm = code.strip().lower()
        if (
            code.strip() in KNOWN_EXCEPTION_NAMES
            or code_norm in KNOWN_TECHNICAL_CODES
            or code_norm in _ERROR_CLASS_DESCRIPTIONS
        ):
            err_type_str = code.strip()
        elif err_target.classification in CANONICAL_CLASSES and err_target.classification != "unknown":
            err_type_str = err_target.classification
        else:
            err_type_str = "ProviderFailure"
    elif isinstance(err_target, Exception):
        t_name = type(err_target).__name__
        if (
            t_name in KNOWN_EXCEPTION_NAMES
            or t_name.lower() in KNOWN_TECHNICAL_CODES
            or t_name in _ERROR_CLASS_DESCRIPTIONS
        ):
            err_type_str = t_name
        else:
            err_type_str = "ProviderFailure"
        if prov_failure is not None:
            cls_candidate = prov_failure.classification
        else:
            cls_candidate = getattr(err_target, "classification", None)
            norm_failure = normalize_exception(
                err_target,
                provider=clean_primary_prov,
                operation=req_type_clean,
            )
            if not cls_candidate and norm_failure.classification in CANONICAL_CLASSES and norm_failure.classification != "unknown":
                cls_candidate = norm_failure.classification
            if norm_failure.classification_source != "message_fallback" or norm_failure.http_status is not None:
                prov_failure = norm_failure
    elif isinstance(err_target, str):
        # Strictly accept only verified canonical technical codes; NEVER use regex or accept arbitrary free text
        s_code = err_target.strip()
        s_norm = s_code.lower()
        if (
            s_code in KNOWN_EXCEPTION_NAMES
            or s_norm in KNOWN_TECHNICAL_CODES
            or s_norm in _ERROR_CLASS_DESCRIPTIONS
        ):
            err_type_str = s_code
            cls_candidate = s_norm
            explicit_detail_code = s_norm
        else:
            err_type_str = "ProviderFailure"
            cls_candidate = None
    else:
        err_type_str = "ProviderFailure"

    canon_cls = canonical_classification(cls_candidate) if cls_candidate else None
    if canon_cls and canon_cls in CANONICAL_CLASSES and canon_cls != "unknown":
        cls_str = canon_cls
    else:
        cls_str = "fallback_recovery"

    try:
        from ai_incident_manager import (
            enqueue_ai_notification_event,
            process_ai_incident_notifications,
            record_ai_provider_failure,
        )
        target_incident_id = incident_id
        resolved_origin_id = origin_instance_id
        if target_incident_id is None:
            err_for_inc = (
                err_target
                if isinstance(err_target, (Exception, ProviderFailure))
                else Exception("Primary provider failed; fallback used")
            )
            target_inc = await record_ai_provider_failure(
                origin_instance_id=origin_instance_id,
                provider=clean_primary_prov,
                error=err_for_inc,
                operation=req_type_clean,
                model=clean_primary_mod,
                fallback_provider=clean_fallback_prov,
                fallback_model=clean_fallback_mod,
                fallback_succeeded=True,
                credential_scope=credential_scope,
                attempt_started_at=attempt_started_at,
                enqueue_notification=False,
                session_maker=session_maker,
                allow_transient_carrier=True,
            )
            if target_inc:
                if target_inc.status == "superseded":
                    logging.getLogger(__name__).info("[AI Alert] Stale fallback used on superseded key. Suppressing.")
                    return False
                target_incident_id = target_inc.id
                resolved_origin_id = resolved_origin_id or target_inc.origin_instance_id
        elif not resolved_origin_id:
            resolved_origin_id = await _lookup_incident_origin_instance_id(
                target_incident_id,
                session_maker=session_maker,
            )

        if target_incident_id is None:
            return False

        b_name, platform_norm = resolve_notification_bot_identity(
            origin_instance_id=resolved_origin_id,
            platform=platform,
            bot_name=bot_name,
        )
        header_prefix = f"[{platform_norm}] " if platform_norm else ""
        title_type = _format_operation_title_suffix(req_type_clean)
        operation_label = format_operation_label(req_type_clean)
        tech_platform = platform_norm or "не определена"

        reasoning_confirmed = cls_str == "empty_response" and _has_confirmed_reasoning_without_visible_text(err_target)
        reason_desc = describe_error_classification(
            cls_str,
            failure=prov_failure,
            detail_code=explicit_detail_code,
            provider=clean_primary_prov,
        )
        reasoning_hint = _extract_empty_content_reasoning_hint(err_target) if reasoning_confirmed else ""
        what_happened = (
            f"Основной AI-провайдер не сработал — {_lowercase_first(reason_desc)}{reasoning_hint}. "
            f"Бот автоматически переключился на резервный провайдер."
        )
        is_operator_action, _, _, _ = _resolve_failure_flags(
            cls_str,
            failure=prov_failure,
            detail_code=explicit_detail_code,
        )
        if is_operator_action:
            consequence = (
                "Ответ от резервного AI-провайдера получен успешно, но основной провайдер остаётся неисправным."
            )
        else:
            consequence = "Ответ от резервного AI-провайдера получен успешно."

        admin_action = describe_admin_action(
            cls_str,
            failure=prov_failure,
            detail_code=explicit_detail_code,
            fallback_succeeded=True,
            provider=clean_primary_prov,
            reasoning_confirmed=reasoning_confirmed,
        )

        eff_attempts = provider_attempts or attempts
        attempts_block = ""
        if eff_attempts:
            lines = []
            for att in eff_attempts:
                if not isinstance(att, dict):
                    continue
                info = _extract_attempt_info(att, default_operation=req_type_clean, per_provider=True)
                mark = "✅" if info["is_success"] else ("⚙️" if info["is_not_called"] else "❌")
                p_disp = info["provider"] or "Unknown"
                m_disp = info["model"] or "—"
                if info["is_success"]:
                    cls_info = ""
                elif info["is_not_called"]:
                    cls_info = f" — {html.escape(info['reason_desc'])}{info['inline_tags']}"
                elif info["classification"] != "unknown" or info["inline_tags"]:
                    cls_info = f" — {html.escape(_lowercase_first(info['reason_desc']))}{info['inline_tags']}"
                else:
                    cls_info = ""
                lines.append(f"• {html.escape(p_disp)} / {html.escape(m_disp)} {mark}{cls_info}")
            if lines:
                attempts_block = "<b>Попытки:</b>\n" + "\n".join(lines) + "\n"

        tech_meta = _format_safe_technical_meta(
            failure=prov_failure,
            detail_code=explicit_detail_code,
            classification=cls_str,
            err_type_str=err_type_str,
        )
        tech_meta_line = f"\n{tech_meta}" if tech_meta else ""

        ai_log_line = ""
        if ai_log_ids:
            safe_logs = [f"#{i}" for i in ai_log_ids if str(i).isdigit()]
            if safe_logs:
                label = "AI Log:" if len(safe_logs) == 1 else "AI Log IDs:"
                ai_log_line = f"\n{label} {', '.join(safe_logs)}"

        text = (
            f"ℹ️ <b>{header_prefix}Использован резервный AI-провайдер {title_type}</b>\n\n"
            f"<b>Бот:</b> {format_bot_identity_line(b_name, platform_norm)}\n"
            f"<b>Операция:</b> {html.escape(operation_label)}\n"
            f"<b>Что произошло:</b> {html.escape(what_happened)}\n"
            f"<b>Основной:</b> {html.escape(clean_primary_prov)} / {html.escape(clean_primary_mod)} ❌\n"
            f"<b>Резервный:</b> {html.escape(clean_fallback_prov)} / {html.escape(clean_fallback_mod)} ✅\n"
            f"{attempts_block}"
            f"<b>Последствия:</b> {html.escape(consequence)}\n"
            f"<b>Что делать:</b> {html.escape(admin_action)}\n\n"
            f"<i>Технические детали:</i>\n"
            f"Платформа: <code>{html.escape(tech_platform)}</code> | Канал: <code>{html.escape(req_type_clean)}</code>\n"
            f"Тип сбоя: <code>{html.escape(err_type_str)}</code>\n"
            f"Классификация: <code>{html.escape(cls_str)}</code>"
            f"{tech_meta_line}"
            f"{ai_log_line}"
        )
        text = sanitize_secret_values(text)

        enqueued = await enqueue_ai_notification_event(
            incident_id=target_incident_id,
            origin_instance_id=resolved_origin_id,
            event_type="fallback_used",
            text=text,
            cooldown_seconds=1800,
            session_maker=session_maker,
        )
        if not enqueued:
            return False

        if bot is not None:
            await process_ai_incident_notifications(bot, session_maker=session_maker)
        return True
    except Exception as exc:
        logging.getLogger(__name__).error("[AI Alert] Fallback alert failed: %s", exc, exc_info=True)
        return False

