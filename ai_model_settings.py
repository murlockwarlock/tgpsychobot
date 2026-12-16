from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import OperationalError

logger = logging.getLogger(__name__)

from database import AIConfig, AIModelSettings
from provider_models import (
    ALL_PROVIDERS,
    PROVIDER_CLAUDE,
    PROVIDER_DEEPSEEK,
    PROVIDER_GEMINI,
    PROVIDER_KIE,
    PROVIDER_OPENAI,
    PROVIDER_OPENROUTER,
    PROVIDER_PERPLEXITY,
    canonical_provider_name,
    get_chat_output_token_limit,
    get_default_model,
    get_openrouter_model_spec,
    is_perplexity_preset,
    normalize_deepseek_model,
    should_omit_claude_sampling,
)


REASONING_AUTO = "auto"
REASONING_NONE = "none"
REASONING_ENABLED = "enabled"
REASONING_LOW = "low"
REASONING_MEDIUM = "medium"
REASONING_HIGH = "high"
REASONING_MAX = "max"
REASONING_VALUES = (REASONING_AUTO, REASONING_NONE, REASONING_LOW, REASONING_HIGH, REASONING_MAX)
TEXT_GENERATION_CHANNELS = frozenset({"chat", "fallback"})
DEFAULT_AI_TIMEOUT_SECONDS = 60
MIN_AI_TIMEOUT_SECONDS = 5


def _coerce_positive_timeout(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(parsed) or parsed <= 0:
        return None
    return parsed


def resolve_primary_timeout(config: Any | None) -> float:
    if config is None:
        return float(DEFAULT_AI_TIMEOUT_SECONDS)
    primary = _coerce_positive_timeout(getattr(config, "primary_timeout", None))
    if primary is not None:
        return primary
    legacy = _coerce_positive_timeout(getattr(config, "fallback_timeout", None))
    return legacy if legacy is not None else float(DEFAULT_AI_TIMEOUT_SECONDS)


def resolve_fallback_timeout(config: Any | None) -> float:
    if config is None:
        return float(DEFAULT_AI_TIMEOUT_SECONDS)
    fallback = _coerce_positive_timeout(getattr(config, "fallback_timeout", None))
    return fallback if fallback is not None else float(DEFAULT_AI_TIMEOUT_SECONDS)


def format_timeout_seconds(value: float | int) -> str:
    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:g}"


@dataclass(frozen=True)
class GenerationCapabilities:
    max_output_tokens: bool
    max_output_tokens_required: bool
    output_limit: int | None
    temperature: bool
    reasoning_effort: tuple[str, ...]
    temperature_ignored_for_reasoning: bool = False


@dataclass(frozen=True)
class ResolvedModelSettings:
    provider: str
    model: str
    channel: str
    max_output_tokens: int | None
    temperature: float | None
    reasoning_effort: str
    source: str


def normalize_model_scope(provider: str | None, model: str | None, channel: str = "chat") -> tuple[str, str, str]:
    normalized_provider = canonical_provider_name(provider) or str(provider or "").strip()
    normalized_model = str(model or "").strip()
    if normalized_provider == PROVIDER_DEEPSEEK:
        normalized_model = normalize_deepseek_model(normalized_model)
    if not normalized_model:
        try:
            normalized_model = get_default_model(normalized_provider, channel=channel)
        except Exception:
            normalized_model = ""
    return normalized_provider, normalized_model, (channel or "chat").strip().lower()


def get_generation_capabilities(
    provider: str | None,
    model: str | None,
    channel: str = "chat",
) -> GenerationCapabilities:
    normalized_provider, normalized_model, normalized_channel = normalize_model_scope(provider, model, channel)
    if normalized_channel not in TEXT_GENERATION_CHANNELS or normalized_provider not in ALL_PROVIDERS:
        return GenerationCapabilities(False, False, None, False, ())
    if normalized_provider == PROVIDER_DEEPSEEK:
        return GenerationCapabilities(
            max_output_tokens=True,
            max_output_tokens_required=False,
            output_limit=get_chat_output_token_limit(normalized_provider, normalized_model, REASONING_MAX),
            temperature=True,
            reasoning_effort=REASONING_VALUES,
            temperature_ignored_for_reasoning=True,
        )
    if normalized_provider == PROVIDER_OPENAI:
        return GenerationCapabilities(
            max_output_tokens=True,
            max_output_tokens_required=False,
            output_limit=get_chat_output_token_limit(normalized_provider, normalized_model),
            temperature=not normalized_model.startswith("gpt-5.6"),
            reasoning_effort=(),
        )
    if normalized_provider == PROVIDER_CLAUDE:
        return GenerationCapabilities(
            max_output_tokens=True,
            max_output_tokens_required=True,
            output_limit=get_chat_output_token_limit(normalized_provider, normalized_model),
            temperature=not should_omit_claude_sampling(normalized_model),
            reasoning_effort=(),
        )
    if normalized_provider == PROVIDER_GEMINI:
        return GenerationCapabilities(
            max_output_tokens=True,
            max_output_tokens_required=False,
            output_limit=get_chat_output_token_limit(normalized_provider, normalized_model),
            temperature=not normalized_model.startswith(("gemini-3.7", "gemini-3.6")),
            reasoning_effort=(),
        )
    if normalized_provider == PROVIDER_KIE:
        return GenerationCapabilities(
            max_output_tokens=True,
            max_output_tokens_required=False,
            output_limit=get_chat_output_token_limit(normalized_provider, normalized_model),
            temperature=True,
            reasoning_effort=(),
        )
    if normalized_provider == PROVIDER_OPENROUTER:
        spec = get_openrouter_model_spec(normalized_model)
        reasoning_modes = tuple(
            mode
            for mode in (spec.reasoning.modes if spec and spec.reasoning else ())
            if not (spec.reasoning.mandatory and mode == REASONING_NONE)
        ) if spec and spec.reasoning else ()
        return GenerationCapabilities(
            max_output_tokens=True,
            max_output_tokens_required=False,
            output_limit=get_chat_output_token_limit(normalized_provider, normalized_model),
            temperature=bool(spec.temperature) if spec else False,
            reasoning_effort=reasoning_modes,
            temperature_ignored_for_reasoning=bool(
                spec and spec.reasoning and not spec.reasoning.temperature_supported_with_reasoning
            ),
        )
    if normalized_provider == PROVIDER_PERPLEXITY:
        is_preset = is_perplexity_preset(normalized_model)
        return GenerationCapabilities(
            max_output_tokens=True,
            max_output_tokens_required=False,
            output_limit=get_chat_output_token_limit(normalized_provider, normalized_model),
            temperature=not is_preset,
            reasoning_effort=(),
        )
    return GenerationCapabilities(True, False, get_chat_output_token_limit(normalized_provider, normalized_model), True, ())


def normalize_reasoning_effort(provider: str | None, model: str | None, value: Any) -> str:
    normalized_provider = canonical_provider_name(provider)
    normalized_model = str(model or "").strip()
    if normalized_provider == PROVIDER_OPENROUTER:
        capabilities = get_generation_capabilities(normalized_provider, normalized_model)
        normalized = str(value or REASONING_AUTO).strip().lower()
        aliases = {"default": REASONING_AUTO, "off": REASONING_NONE, "disabled": REASONING_NONE, "on": REASONING_ENABLED}
        normalized = aliases.get(normalized, normalized)
        return normalized if normalized in capabilities.reasoning_effort else REASONING_AUTO
    if normalized_provider != PROVIDER_DEEPSEEK:
        return REASONING_AUTO
    normalized = str(value or REASONING_AUTO).strip().lower()
    aliases = {"default": REASONING_AUTO, "off": REASONING_NONE, "disabled": REASONING_NONE}
    normalized = aliases.get(normalized, normalized)
    return normalized if normalized in REASONING_VALUES else REASONING_AUTO


def _parse_persisted_max_output_tokens(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 1 else None


def reasoning_from_legacy(value: bool | None) -> str:
    if value is True:
        return REASONING_HIGH
    if value is False:
        return REASONING_NONE
    return REASONING_AUTO


def validate_model_setting(
    provider: str | None,
    model: str | None,
    name: str,
    value: Any,
    *,
    reasoning_effort: str | None = None,
    channel: str = "chat",
) -> Any:
    normalized_provider, normalized_model, normalized_channel = normalize_model_scope(provider, model, channel)
    capabilities = get_generation_capabilities(normalized_provider, normalized_model, normalized_channel)
    if name == "max_output_tokens":
        if not capabilities.max_output_tokens:
            raise ValueError("Ограничение токенов для этой модели не поддерживается.")
        if value is None or str(value).strip().casefold() in {"auto", "авто", "default", "по умолчанию", "по умолчанию."}:
            return None
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Введите целое число токенов или «Авто».") from exc
        if parsed < 1:
            raise ValueError("Минимальное значение — 1 токен.")
        limit = capabilities.output_limit
        if normalized_provider == PROVIDER_DEEPSEEK:
            limit = get_chat_output_token_limit(
                normalized_provider,
                normalized_model,
                normalize_reasoning_effort(normalized_provider, normalized_model, reasoning_effort),
            )
        if limit is not None and parsed > limit:
            raise ValueError(f"Для выбранной модели максимальное значение — {limit} токенов.")
        return parsed
    if name == "temperature":
        if not capabilities.temperature:
            raise ValueError("Температура для этой модели не поддерживается.")
        if value is None or str(value).strip().casefold() in {"auto", "авто", "default", "по умолчанию", "по умолчанию."}:
            return None
        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("Введите число от 0.0 до 2.0.") from exc
        if not 0.0 <= parsed <= 2.0:
            raise ValueError("Введите число от 0.0 до 2.0.")
        return parsed
    if name == "reasoning_effort":
        parsed = normalize_reasoning_effort(normalized_provider, normalized_model, value)
        if parsed not in capabilities.reasoning_effort:
            raise ValueError("Этот режим рассуждений для модели не поддерживается.")
        return parsed
    raise ValueError("Неизвестный параметр модели.")


def _legacy_scope(config: AIConfig | None, provider: str, model: str) -> bool:
    if config is None:
        return False
    current_provider, current_model, _ = normalize_model_scope(config.provider, None)
    if current_provider == PROVIDER_KIE:
        current_model = getattr(config, "kie_model", None) or current_model
    else:
        current_model = getattr(config, f"{current_provider.lower()}_model", None) or current_model
    current_provider, current_model, _ = normalize_model_scope(current_provider, current_model)
    return current_provider == provider and current_model == model


async def _session_scalar(session, statement):
    scalar = getattr(session, "scalar", None)
    if scalar is not None:
        return await scalar(statement)
    execute = getattr(session, "execute", None)
    if execute is None:
        return None
    result = await execute(statement)
    if hasattr(result, "scalar_one_or_none"):
        return result.scalar_one_or_none()
    if hasattr(result, "scalar"):
        return result.scalar()
    return None


async def resolve_model_settings(
    session,
    provider: str | None,
    model: str | None,
    channel: str = "chat",
    *,
    config: AIConfig | None = None,
) -> ResolvedModelSettings:
    normalized_provider, normalized_model, normalized_channel = normalize_model_scope(provider, model, channel)
    row = None
    scoped_rows_exist = False
    scoped_table_available = True
    if normalized_model:
        statement = select(AIModelSettings).where(
            AIModelSettings.provider == normalized_provider,
            AIModelSettings.model == normalized_model,
            AIModelSettings.channel == normalized_channel,
        )
        try:
            row = await _session_scalar(session, statement)
        except OperationalError as exc:
            if "no such table" not in str(exc).lower() and "does not exist" not in str(exc).lower():
                raise
            scoped_table_available = False
            row = None
    if row is None and normalized_channel == "fallback" and normalized_model and scoped_table_available:
        chat_statement = select(AIModelSettings).where(
            AIModelSettings.provider == normalized_provider,
            AIModelSettings.model == normalized_model,
            AIModelSettings.channel == "chat",
        )
        try:
            chat_row = await _session_scalar(session, chat_statement)
        except OperationalError as exc:
            if "no such table" not in str(exc).lower() and "does not exist" not in str(exc).lower():
                raise
            chat_row = None
        if chat_row is not None and all(
            hasattr(chat_row, field)
            for field in ("max_output_tokens", "temperature", "reasoning_effort")
        ):
            normalized_reasoning = normalize_reasoning_effort(normalized_provider, normalized_model, chat_row.reasoning_effort)
            return ResolvedModelSettings(
                normalized_provider,
                normalized_model,
                normalized_channel,
                _parse_persisted_max_output_tokens(chat_row.max_output_tokens),
                chat_row.temperature,
                normalized_reasoning,
                "chat_fallback",
            )
    if row is None and scoped_table_available:
        try:
            scoped_rows_exist = bool(await _session_scalar(session, select(AIModelSettings.id).limit(1)))
        except OperationalError as exc:
            if "no such table" not in str(exc).lower() and "does not exist" not in str(exc).lower():
                raise
            scoped_table_available = False
    if row is not None and all(
        hasattr(row, field)
        for field in ("max_output_tokens", "temperature", "reasoning_effort")
    ):
        normalized_reasoning = normalize_reasoning_effort(normalized_provider, normalized_model, row.reasoning_effort)
        return ResolvedModelSettings(
            normalized_provider,
            normalized_model,
            normalized_channel,
            _parse_persisted_max_output_tokens(row.max_output_tokens),
            row.temperature,
            normalized_reasoning,
            "model",
        )
    if config is None:
        config = await session.get(AIConfig, 1)
    if normalized_channel == "chat" and not scoped_rows_exist and _legacy_scope(config, normalized_provider, normalized_model):
        legacy_reasoning = reasoning_from_legacy(getattr(config, "deepseek_thinking_enabled", None)) if normalized_provider == PROVIDER_DEEPSEEK else REASONING_AUTO
        return ResolvedModelSettings(
            normalized_provider,
            normalized_model,
            normalized_channel,
            _parse_persisted_max_output_tokens(getattr(config, "max_output_tokens", None)),
            getattr(config, "temperature", None),
            legacy_reasoning,
            "legacy",
        )
    return ResolvedModelSettings(normalized_provider, normalized_model, normalized_channel, None, None, REASONING_AUTO, "default")


async def get_or_create_model_settings(session, provider: str | None, model: str | None, channel: str = "chat", *, config: AIConfig | None = None) -> AIModelSettings:
    normalized_provider, normalized_model, normalized_channel = normalize_model_scope(provider, model, channel)
    row = await session.scalar(
        select(AIModelSettings).where(
            AIModelSettings.provider == normalized_provider,
            AIModelSettings.model == normalized_model,
            AIModelSettings.channel == normalized_channel,
        )
    )
    if row is not None:
        return row
    resolved = await resolve_model_settings(session, normalized_provider, normalized_model, normalized_channel, config=config)
    row = AIModelSettings(
        provider=normalized_provider,
        model=normalized_model,
        channel=normalized_channel,
        max_output_tokens=resolved.max_output_tokens,
        temperature=resolved.temperature,
        reasoning_effort=resolved.reasoning_effort if get_generation_capabilities(normalized_provider, normalized_model, normalized_channel).reasoning_effort else None,
    )
    session.add(row)
    await session.flush()
    return row


def extract_capture_output_budget(request_capture: Any) -> int | None:
    """Return the explicit wire max-output-token integer recorded on request_capture, if any."""
    if not isinstance(request_capture, dict):
        return None
    resolved = _parse_persisted_max_output_tokens(request_capture.get("_resolved_max_output_tokens"))
    if resolved is not None:
        return resolved
    payload = request_capture.get("payload")
    if isinstance(payload, dict):
        for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            candidate = _parse_persisted_max_output_tokens(payload.get(key))
            if candidate is not None:
                return candidate
        gen_cfg = payload.get("generationConfig")
        if isinstance(gen_cfg, dict):
            candidate = _parse_persisted_max_output_tokens(gen_cfg.get("maxOutputTokens"))
            if candidate is not None:
                return candidate
    return None


def resolve_reported_output_budget(
    request_capture: Any,
    provider: str | None,
    model: str | None,
) -> int | None:
    """Resolve the explicit output-token limit to display in budget-exhausted alerts, or None when Auto omitted it."""
    captured = extract_capture_output_budget(request_capture)
    if captured is not None:
        return captured
    capabilities = get_generation_capabilities(provider or "", model or "", "chat")
    if capabilities.max_output_tokens_required:
        reasoning = request_capture.get("_resolved_reasoning_effort") if isinstance(request_capture, dict) else None
        return get_chat_output_token_limit(provider, model, reasoning)
    return None


def wire_max_output_tokens(settings: ResolvedModelSettings) -> int | None:
    capabilities = get_generation_capabilities(settings.provider, settings.model, settings.channel)
    if settings.max_output_tokens is not None:
        parsed = _parse_persisted_max_output_tokens(settings.max_output_tokens)
        if parsed is None:
            return capabilities.output_limit if capabilities.max_output_tokens_required else None
        normalized_provider = canonical_provider_name(settings.provider)
        normalized_model = str(settings.model or "").strip()
        normalized_reasoning = normalize_reasoning_effort(
            normalized_provider,
            normalized_model,
            settings.reasoning_effort,
        )
        limit = get_chat_output_token_limit(normalized_provider, normalized_model, normalized_reasoning)
        if limit is not None and parsed > limit:
            if normalized_provider == PROVIDER_OPENROUTER:
                logger.warning(
                    "Persisted OpenRouter max_output_tokens=%s for %s exceeds static catalog limit %s; sending without silent clamp",
                    parsed,
                    normalized_model,
                    limit,
                )
                return parsed
            logger.warning(
                "Persisted %s max_output_tokens=%s for %s exceeds limit %s (reasoning=%s); clamping for wire request only",
                normalized_provider,
                parsed,
                normalized_model,
                limit,
                normalized_reasoning,
            )
            return limit
        return parsed
    if capabilities.max_output_tokens_required:
        return capabilities.output_limit
    return None


def wire_temperature(settings: ResolvedModelSettings) -> float | None:
    capabilities = get_generation_capabilities(settings.provider, settings.model, settings.channel)
    normalized_reasoning = normalize_reasoning_effort(
        settings.provider,
        settings.model,
        settings.reasoning_effort,
    )
    reasoning_override = settings.provider == PROVIDER_DEEPSEEK and normalized_reasoning != REASONING_NONE
    if settings.provider == PROVIDER_OPENROUTER:
        reasoning_override = normalized_reasoning != REASONING_AUTO
    if not capabilities.temperature or (
        capabilities.temperature_ignored_for_reasoning and reasoning_override
    ):
        return None
    if settings.temperature is None:
        return None
    return validate_model_setting(
        settings.provider,
        settings.model,
        "temperature",
        settings.temperature,
        channel=settings.channel,
    )


def wire_reasoning_effort(settings: ResolvedModelSettings) -> str | None:
    if settings.provider not in (PROVIDER_DEEPSEEK, PROVIDER_OPENROUTER):
        return None
    effort = normalize_reasoning_effort(settings.provider, settings.model, settings.reasoning_effort)
    return None if effort == REASONING_AUTO else effort
