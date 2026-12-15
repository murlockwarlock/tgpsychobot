from __future__ import annotations

import asyncio
from collections import OrderedDict
from typing import Any

from error_reporting import classify_external_error
from provider_failures import canonical_classification, evaluate_request_group_retryability

RETRYABLE_ERROR_CLASSIFICATIONS = frozenset({
    "timeout",
    "network_ssl",
    "network_connection",
    "proxy_error",
    "provider_5xx",
    "provider_overloaded",
    "provider_unavailable",
    "rate_limit",
    "empty_response",
    "invalid_response",
})

NON_RETRYABLE_ERROR_CLASSIFICATIONS = frozenset({
    "configuration",
    "auth",
    "permission",
    "forbidden_geo",
    "insufficient_balance_quota",
    "invalid_model_or_resource",
    "invalid_request",
    "context_limit",
    "content_policy",
    "cancelled",
    "provider_rejection",
    "output_budget_exhausted",
    "application_internal",
})

MAX_FALLBACK_AUTO_RETRY_ATTEMPTS = 2
TRUNCATED_FINISH_REASONS = frozenset({
    "length",
    "max_tokens",
    "max_output_tokens",
})

_MAX_RETRY_TOKEN_CLAIMS = 4096
_claimed_retry_tokens: OrderedDict[tuple[str, Any], None] = OrderedDict()


def is_retryable_classification(classification: str | None) -> bool:
    if not classification:
        return False
    norm = classification.strip().lower()
    return norm in RETRYABLE_ERROR_CLASSIFICATIONS and norm not in NON_RETRYABLE_ERROR_CLASSIFICATIONS


def is_retryable_ai_error(exception: Exception | None, provider: str | None = None) -> bool:
    if exception is None:
        return False
    attempts = getattr(exception, "provider_attempts", None)
    if attempts:
        return evaluate_request_group_retryability(attempts)
    effective_provider = provider or getattr(exception, "provider", None)
    failure = getattr(exception, "failure", None)
    if failure is not None:
        return failure.network_attempted and failure.retryable
    explicit = getattr(exception, "classification", None)
    if explicit and isinstance(explicit, str):
        return is_retryable_classification(explicit)
    code, _ = classify_external_error(exception, provider=effective_provider)
    return is_retryable_classification(code)


def is_truncated_finish_reason(finish_reason: Any) -> bool:
    if not isinstance(finish_reason, str):
        return False
    return finish_reason.strip().lower() in TRUNCATED_FINISH_REASONS


def is_fallback_auto_retryable(
    exception: BaseException | None,
    *,
    provider: str | None = None,
    finish_reason: Any = None,
) -> bool:
    """Return True when a fallback text attempt may be automatically retried once."""
    if isinstance(exception, asyncio.CancelledError):
        return False
    if exception is None:
        return is_truncated_finish_reason(finish_reason)

    failure = getattr(exception, "failure", None)
    if failure is not None:
        if not failure.network_attempted:
            return False
        classification = canonical_classification(failure.classification)
        if classification == "output_budget_exhausted":
            return True
        if classification in NON_RETRYABLE_ERROR_CLASSIFICATIONS:
            return False
        if is_retryable_classification(classification):
            return True
        return bool(failure.retryable)

    explicit = getattr(exception, "classification", None)
    if isinstance(explicit, str) and explicit.strip():
        classification = canonical_classification(explicit)
    else:
        effective_provider = provider or getattr(exception, "provider", None)
        code, _ = classify_external_error(exception, provider=effective_provider)
        classification = canonical_classification(code)

    if classification == "output_budget_exhausted":
        return True
    if classification in NON_RETRYABLE_ERROR_CLASSIFICATIONS:
        return False
    if is_retryable_classification(classification):
        return True
    eff_finish = finish_reason if finish_reason is not None else getattr(exception, "finish_reason", None)
    return is_truncated_finish_reason(eff_finish)


def claim_retry_token(platform: str, token: Any) -> bool:
    key = (platform, str(token))
    if key in _claimed_retry_tokens:
        return False
    _claimed_retry_tokens[key] = None
    _claimed_retry_tokens.move_to_end(key)
    while len(_claimed_retry_tokens) > _MAX_RETRY_TOKEN_CLAIMS:
        _claimed_retry_tokens.popitem(last=False)
    return True


def unclaim_retry_token(platform: str, token: Any) -> None:
    _claimed_retry_tokens.pop((platform, str(token)), None)


def is_retry_token_claimed(platform: str, token: Any) -> bool:
    return (platform, str(token)) in _claimed_retry_tokens


def clear_retry_claims() -> None:
    _claimed_retry_tokens.clear()


SCOPE_UNSET = object()


async def validate_terminal_failure_retry_eligibility(
    session: Any,
    platform: str,
    user_id: int,
    failed_log_id: int,
    *,
    expected_dialogue_id: int | None | object = SCOPE_UNSET,
    expected_topic_id: int | None | object = SCOPE_UNSET,
) -> tuple[bool, str, Any | None]:
    """Validate that the referenced AILog represents a genuine, unfulfilled, retryable terminal failure."""
    from database import AILog
    from sqlalchemy import select

    failed_log = await session.get(AILog, failed_log_id)
    if not failed_log:
        return False, "log_not_found", None

    if failed_log.user_id != user_id:
        return False, "user_mismatch", None

    log_platform = (failed_log.platform or "").strip().lower()
    norm_platform = (platform or "").strip().lower()
    if norm_platform == "telegram" and log_platform not in {"telegram", ""}:
        return False, "platform_mismatch", None
    if norm_platform == "max" and log_platform != "max":
        return False, "platform_mismatch", None

    if failed_log.request_type != "chat":
        return False, "invalid_request_type", None

    if failed_log.status != "error":
        return False, "status_not_error", None

    prompt = (failed_log.prompt_summary or "").strip()
    if not prompt:
        return False, "empty_prompt", None

    if expected_dialogue_id is not SCOPE_UNSET and failed_log.dialogue_id != expected_dialogue_id:
        return False, "stale_dialogue", None

    if expected_topic_id is not SCOPE_UNSET and failed_log.topic_id != expected_topic_id:
        return False, "stale_topic", None

    # Determine effective terminal failure outcome across the entire request group
    terminal_row = failed_log
    group_rows = [failed_log]
    if failed_log.request_group_id:
        stmt = (
            select(AILog)
            .where(AILog.request_group_id == failed_log.request_group_id)
            .order_by(AILog.attempt_no.desc(), AILog.id.desc())
        )
        group_rows = (await session.scalars(stmt)).all()
        if any(r.status == "success" for r in group_rows):
            return False, "group_already_succeeded", None
        if group_rows:
            terminal_row = group_rows[0]

    # Effective terminal classification must be retryable
    term_classification = terminal_row.error_classification
    if not evaluate_request_group_retryability(group_rows):
        return False, f"non_retryable_classification:{term_classification}", terminal_row

    # Check if a later chat turn with the exact same prompt already succeeded in this dialogue/topic
    stmt_later = select(AILog.id).where(
        AILog.user_id == user_id,
        AILog.dialogue_id == failed_log.dialogue_id,
        AILog.topic_id == failed_log.topic_id,
        AILog.request_type == "chat",
        AILog.status == "success",
        AILog.prompt_summary == failed_log.prompt_summary,
        AILog.id > failed_log.id,
    ).limit(1)
    later_success = (await session.scalar(stmt_later)) is not None
    if later_success:
        return False, "already_fulfilled", terminal_row

    return True, "ok", terminal_row
