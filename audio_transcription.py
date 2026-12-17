"""Shared, documentation-backed audio transcription limits, helpers, and media utilities.

This module is the single source of truth shared by Telegram and MAX handlers,
admin UIs, and provider adapters. Every size, duration, MIME, and timeout limit
here maps directly to an official platform or provider specification — there are
no bitrate guesses, silent MIME fallbacks, or hidden provider fallbacks.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
import html
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import urlsplit

import httpx

from provider_models import (
    ALL_TRANSCRIPTION_PROVIDERS,
    DEEPGRAM_DEFAULT_MODEL,
    DEFAULT_KIE_TRANSCRIPTION_MODEL,
    DEFAULT_OPENAI_TRANSCRIPTION_MODEL,
    ModelUnavailableError,
    PROVIDER_DEEPGRAM,
    PROVIDER_GEMINI,
    PROVIDER_KIE,
    PROVIDER_OPENAI,
    canonical_provider_name,
    get_default_model,
    get_selectable_models,
)

logger = logging.getLogger("audio_transcription")

# ============================================================================
# Official Platform & Provider Specifications
# ============================================================================

# Telegram Bot API (`getFile` / download limit)
TELEGRAM_MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB

# MAX Bot API (dev.max.ru audio attachment limits)
MAX_PLATFORM_AUDIO_MAX_BYTES = 256 * 1024 * 1024  # 256 MiB
MAX_PLATFORM_AUDIO_MAX_DURATION_SEC = 60 * 60  # 60 minutes (3600 s)

# Application default & lower bound for admin-configured max_voice_duration_sec
DEFAULT_VOICE_DURATION_LIMIT_SEC = 180
MIN_VOICE_DURATION_LIMIT_SEC = 1
DISABLED_TRANSCRIPTION_PROVIDER = "None"

# OpenAI Speech-to-Text (`POST /v1/audio/transcriptions`)
OPENAI_MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB (no separate duration cap)
OPENAI_TRANSCRIPTION_TIMEOUT_SEC = 600.0
OPENAI_WHISPER_SHUTDOWN_DATE = "2027-02-26"
OPENAI_SUPPORTED_EXTENSIONS = frozenset({
    ".flac",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".m4a",
    ".ogg",
    ".wav",
    ".webm",
})
# RFC 5334 canonical extension equivalence for Ogg Audio containers
OPENAI_EXTENSION_ALIASES = {
    ".oga": ".ogg",
}

# Gemini Audio & Files API (`generateContent` / `upload/v1beta/files`)
GEMINI_INLINE_MAX_REQUEST_BYTES = 20 * 1024 * 1024  # 20 MiB total inline request
GEMINI_FILES_API_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB per file
GEMINI_MAX_DURATION_SEC = int(9.5 * 60 * 60)  # 9.5 hours (34200 s)
GEMINI_TRANSCRIPTION_TIMEOUT_SEC = 600.0
GEMINI_FILE_POLL_INTERVAL_SEC = 1.0
GEMINI_FILE_POLL_MAX_INTERVAL_SEC = 5.0
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com"
GEMINI_TRANSCRIPTION_PROMPT = (
    "Transcribe this speech accurately in its original language. "
    "Return only the transcription text without commentary."
)

# Deepgram Pre-recorded Audio (`POST /v1/listen`)
DEEPGRAM_MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
DEEPGRAM_PROCESSING_TIMEOUT_SEC = 600.0  # 10 minutes processing window (Nova/Base/Enhanced)

# KIE Speech-to-Text (`elevenlabs/speech-to-text`)
# Note: docs.kie.ai does not document an explicit max file size or duration cap.
KIE_TRANSCRIPTION_POLL_TIMEOUT_SEC = 600
KIE_TRANSCRIPTION_UPLOAD_TIMEOUT_SEC = 300.0

# Media subprocess timeouts (hard bounds with kill-on-timeout / cancel)
FFMPEG_CONVERT_TIMEOUT_SEC = 120.0
FFPROBE_TIMEOUT_SEC = 30.0

# Explicit extension -> MIME maps per provider documentation (zero silent fallback)
GEMINI_EXTENSION_TO_MIME: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".aif": "audio/aiff",
    ".aiff": "audio/aiff",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".flac": "audio/flac",
    ".mpeg": "audio/mpeg",
    ".mpga": "audio/mpeg",
    ".m4a": "audio/m4a",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
}

DEEPGRAM_EXTENSION_TO_MIME: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".mp2": "audio/mpeg",
    ".mpeg": "audio/mpeg",
    ".mpga": "audio/mpeg",
    ".mp4": "audio/mp4",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
}

# Deterministic ffprobe format_name -> extension mapping when source omits extension
_FFPROBE_FORMAT_TO_EXTENSION: tuple[tuple[str, str], ...] = (
    ("ogg", ".ogg"),
    ("wav", ".wav"),
    ("mp3", ".mp3"),
    ("flac", ".flac"),
    ("aac", ".aac"),
    ("aiff", ".aiff"),
    ("webm", ".webm"),
    ("matroska", ".webm"),
    ("m4a", ".m4a"),
    ("mp4", ".m4a"),
    ("mpeg", ".mpeg"),
)

TRANSCRIPTION_MODEL_INFO: dict[str, dict[str, dict[str, str]]] = {
    PROVIDER_OPENAI: {
        "gpt-transcribe": {
            "name": "gpt-transcribe (рекомендуется)",
            "desc": "Актуальная модель OpenAI для распознавания речи (до 25 МБ, автоопределение языка).",
        },
        "whisper-1": {
            "name": "whisper-1 (устаревает 26.02.2027)",
            "desc": "Legacy-модель OpenAI (deprecated, отключение 26.02.2027; до 25 МБ).",
        },
    },
    PROVIDER_GEMINI: {
        "gemini-3.7-flash": {
            "name": "gemini-3.7-flash",
            "desc": "Мультимодальная модель Gemini для речи (до 9.5 ч; до 20 МБ inline, до 2 ГБ через Files API).",
        },
    },
    PROVIDER_KIE: {
        DEFAULT_KIE_TRANSCRIPTION_MODEL: {
            "name": DEFAULT_KIE_TRANSCRIPTION_MODEL,
            "desc": "Распознавание речи через KIE (ElevenLabs STT; OGG/Opus конвертируется в WAV 16 кГц).",
        },
    },
    PROVIDER_DEEPGRAM: {
        "nova-3": {
            "name": "nova-3 (рекомендуется)",
            "desc": "Deepgram Nova-3 (мультиязычный режим multi, до 2 ГБ, обработка до 10 мин).",
        },
        "nova-2": {
            "name": "nova-2",
            "desc": "Deepgram Nova-2 (автоопределение языка, до 2 ГБ, обработка до 10 мин).",
        },
    },
}

_PROVIDER_KEY_ATTRS: dict[str, str] = {
    PROVIDER_OPENAI: "openai_api_key",
    PROVIDER_GEMINI: "gemini_api_key",
    PROVIDER_DEEPGRAM: "deepgram_api_key",
    PROVIDER_KIE: "kie_api_key",
}


@dataclass(frozen=True)
class TranscriptionProviderSpec:
    provider: str
    max_file_bytes: int | None
    max_duration_sec: int | None
    processing_timeout_sec: float | None
    limits_summary: str


TRANSCRIPTION_PROVIDER_SPECS: dict[str, TranscriptionProviderSpec] = {
    PROVIDER_OPENAI: TranscriptionProviderSpec(
        provider=PROVIDER_OPENAI,
        max_file_bytes=OPENAI_MAX_FILE_BYTES,
        max_duration_sec=None,
        processing_timeout_sec=OPENAI_TRANSCRIPTION_TIMEOUT_SEC,
        limits_summary="до 25 МБ, без лимита по длительности",
    ),
    PROVIDER_GEMINI: TranscriptionProviderSpec(
        provider=PROVIDER_GEMINI,
        max_file_bytes=GEMINI_FILES_API_MAX_BYTES,
        max_duration_sec=GEMINI_MAX_DURATION_SEC,
        processing_timeout_sec=GEMINI_TRANSCRIPTION_TIMEOUT_SEC,
        limits_summary="до 9.5 ч, до 2 ГБ (Files API > 20 МБ)",
    ),
    PROVIDER_DEEPGRAM: TranscriptionProviderSpec(
        provider=PROVIDER_DEEPGRAM,
        max_file_bytes=DEEPGRAM_MAX_FILE_BYTES,
        max_duration_sec=None,
        processing_timeout_sec=DEEPGRAM_PROCESSING_TIMEOUT_SEC,
        limits_summary="без лимита по длительности, до 2 ГБ, обработка до 10 мин",
    ),
    PROVIDER_KIE: TranscriptionProviderSpec(
        provider=PROVIDER_KIE,
        max_file_bytes=None,
        max_duration_sec=None,
        processing_timeout_sec=float(KIE_TRANSCRIPTION_POLL_TIMEOUT_SEC),
        limits_summary="лимит провайдером не документирован",
    ),
}


@dataclass(frozen=True)
class AudioProbeResult:
    duration_sec: float
    format_name: str
    codec_name: str | None = None


class TranscriptionUserError(Exception):
    """Expected, user-facing rejection that must NOT be reported as a provider outage."""

    def __init__(self, code: str, user_message: str, *, details: dict[str, Any] | None = None):
        super().__init__(user_message)
        self.code = code
        self.user_message = user_message
        self.details: dict[str, Any] = dict(details or {})


class AudioDurationProbeError(TranscriptionUserError):
    """Raised when ffprobe cannot deterministically inspect audio metadata/duration."""

    def __init__(self, user_message: str, *, details: dict[str, Any] | None = None):
        super().__init__("unreadable_audio", user_message, details=details)


class UnsupportedAudioFormatError(TranscriptionUserError):
    """Raised when an audio file's extension/format is not supported by the target provider."""

    def __init__(self, user_message: str, *, details: dict[str, Any] | None = None):
        super().__init__("unsupported_format", user_message, details=details)


@dataclass
class GeminiFilesApiError(Exception):
    """Structured error from Gemini Files API / generateContent calls."""

    message: str
    stage: str
    status_code: int | None = None
    body: Any = None
    headers: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__init__(self.message)


# ============================================================================
# Configuration & Formatting Helpers
# ============================================================================


def normalize_transcription_provider(raw: Any) -> str | None:
    """Return canonical provider name, or None when transcription is disabled/unset."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.casefold() == "none":
        return None
    return canonical_provider_name(text)


def is_transcription_enabled(raw: Any) -> bool:
    return normalize_transcription_provider(raw) is not None


def get_transcription_provider_spec(provider: str | None) -> TranscriptionProviderSpec | None:
    normalized = normalize_transcription_provider(provider)
    if not normalized:
        return None
    return TRANSCRIPTION_PROVIDER_SPECS.get(normalized)


def resolve_transcription_duration_limit(config: Any) -> int:
    """Return a positive integer duration cap (seconds), handling unsaved AIConfig() defaults."""
    raw = getattr(config, "max_voice_duration_sec", None) if config is not None else None
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= MIN_VOICE_DURATION_LIMIT_SEC:
        return raw
    return DEFAULT_VOICE_DURATION_LIMIT_SEC


def resolve_configured_transcription_model(config: Any, provider: str | None) -> str | None:
    """Return the configured transcription model for ``provider`` without mutating stale values."""
    normalized = normalize_transcription_provider(provider)
    if not normalized or normalized not in ALL_TRANSCRIPTION_PROVIDERS:
        return None
    if normalized == PROVIDER_OPENAI:
        raw = str(getattr(config, "openai_transcription_model", None) or "").strip() if config is not None else ""
        return raw or DEFAULT_OPENAI_TRANSCRIPTION_MODEL
    if normalized == PROVIDER_DEEPGRAM:
        raw = str(getattr(config, "deepgram_model", None) or "").strip() if config is not None else ""
        return raw or DEEPGRAM_DEFAULT_MODEL
    if normalized == PROVIDER_KIE:
        raw = str(getattr(config, "kie_transcription_model", None) or "").strip() if config is not None else ""
        return raw or DEFAULT_KIE_TRANSCRIPTION_MODEL
    if normalized == PROVIDER_GEMINI:
        return get_default_model(PROVIDER_GEMINI, channel="transcription")
    return None


def select_or_default_transcription_model(config: Any, provider: str | None) -> str:
    """Preserve an existing valid transcription model when switching back; reset only if missing/invalid."""
    normalized = normalize_transcription_provider(provider)
    if not normalized or normalized not in ALL_TRANSCRIPTION_PROVIDERS:
        raise ModelUnavailableError(f"Провайдер '{provider or 'AI'}' не поддерживает транскрибацию.")
    selectable = get_selectable_models(normalized, channel="transcription")
    current = resolve_configured_transcription_model(config, normalized)
    if current and current in selectable:
        return current
    return get_default_model(normalized, channel="transcription")


def apply_transcription_model_to_config(config: Any, provider: str, model: str) -> None:
    """Persist ``model`` onto the provider-specific transcription column of ``AIConfig``."""
    normalized = canonical_provider_name(provider)
    if normalized == PROVIDER_OPENAI:
        config.openai_transcription_model = model
    elif normalized == PROVIDER_DEEPGRAM:
        config.deepgram_model = model
    elif normalized == PROVIDER_KIE:
        config.kie_transcription_model = model


def get_transcription_api_key(config: Any, provider: str | None) -> str | None:
    normalized = normalize_transcription_provider(provider)
    if not normalized or config is None:
        return None
    attr = _PROVIDER_KEY_ATTRS.get(normalized)
    if not attr:
        return None
    raw = str(getattr(config, attr, None) or "").strip()
    return raw or None


def format_transcription_summary(config: Any) -> str:
    """Format a compact human-readable label for admin overview screens."""
    provider = normalize_transcription_provider(getattr(config, "transcription_provider", None) if config else None)
    if not provider:
        return "выключено"
    if provider not in ALL_TRANSCRIPTION_PROVIDERS:
        return f"{provider} (не поддерживается)"
    model = resolve_configured_transcription_model(config, provider)
    if model:
        return f"{provider} / {model}"
    return provider


@dataclass(frozen=True)
class ResolvedTranscriptionFallback:
    provider: str
    model: str
    api_key: str


def resolve_transcription_fallback(
    config: Any,
    *,
    primary_provider: str | None,
    file_size_bytes: int,
    duration_sec: float | None,
    filename: str,
) -> tuple[ResolvedTranscriptionFallback | None, str | None]:
    """Deterministically resolve an explicit, opt-in transcription fallback target.

    Returns ``(target, None)`` when fallback is enabled, configured, distinct from
    ``primary_provider``, has an API key, a selectable model, and officially
    accepts the audio's size, duration, and format. Otherwise returns
    ``(None, skip_reason)`` (with ``skip_reason=None`` when disabled).
    """
    if config is None or not bool(getattr(config, "allow_transcription_fallback", False)):
        return None, None
    fb_provider = normalize_transcription_provider(getattr(config, "transcription_fallback_provider", None))
    if not fb_provider:
        return None, "fallback_provider_not_configured"
    if fb_provider not in ALL_TRANSCRIPTION_PROVIDERS:
        return None, f"fallback_provider_unsupported:{fb_provider}"
    norm_primary = normalize_transcription_provider(primary_provider)
    if norm_primary and fb_provider == norm_primary:
        return None, "fallback_same_as_primary"
    raw_model = str(getattr(config, "transcription_fallback_model", None) or "").strip()
    fb_model = raw_model or (resolve_configured_transcription_model(config, fb_provider) or "")
    selectable = get_selectable_models(fb_provider, channel="transcription_fallback")
    if not fb_model or fb_model not in selectable:
        return None, f"fallback_model_unavailable:{fb_model or 'empty'}"
    fb_key = get_transcription_api_key(config, fb_provider)
    if not fb_key:
        return None, f"fallback_api_key_missing:{fb_provider}"
    try:
        validate_audio_limits(
            provider=fb_provider,
            file_size_bytes=file_size_bytes,
            duration_sec=duration_sec,
        )
        if fb_provider == PROVIDER_OPENAI:
            resolve_openai_upload_filename(filename)
        elif fb_provider in {PROVIDER_GEMINI, PROVIDER_DEEPGRAM}:
            resolve_audio_mime_type(fb_provider, filename)
    except TranscriptionUserError as exc:
        return None, f"fallback_{exc.code}:{fb_provider}"
    return ResolvedTranscriptionFallback(provider=fb_provider, model=fb_model, api_key=fb_key), None


def format_transcription_fallback_summary(config: Any) -> str:
    """Format a compact status string for the optional audio fallback."""
    if config is None:
        return "выключен · провайдер не выбран"
    enabled = bool(getattr(config, "allow_transcription_fallback", False))
    provider = normalize_transcription_provider(getattr(config, "transcription_fallback_provider", None))
    if not provider:
        return "выключен · провайдер не выбран"
    model = str(getattr(config, "transcription_fallback_model", None) or "").strip() or "не выбрана"
    status = "включён" if enabled else "выключен"
    return f"{status} · {provider} · {model}"


AUDIO_STRICT_LIMIT_RULE = "Срабатывает самое строгое ограничение: лимит бота, мессенджер и провайдер."
AUDIO_FALLBACK_SKIP_NOTE = "Если файл не проходит лимиты резерва, резервная попытка будет пропущена."


def get_transcription_warnings(config: Any, *, platform: str | None = None) -> list[str]:
    """Return explicit operator warnings for the primary audio transcription config."""
    warnings: list[str] = []
    provider = normalize_transcription_provider(getattr(config, "transcription_provider", None) if config else None)
    model = resolve_configured_transcription_model(config, provider) if (config and provider) else None
    if provider and provider not in ALL_TRANSCRIPTION_PROVIDERS:
        warnings.append("⚠️ Провайдер не поддерживается — выберите актуального.")
        return warnings
    if not provider:
        return warnings
    if not get_transcription_api_key(config, provider):
        warnings.append("⚠️ API-ключ не задан.")
    selectable = get_selectable_models(provider, channel="transcription")
    if model and model not in selectable:
        warnings.append("⚠️ Модель не поддерживается — выберите актуальную.")
    limit_sec = resolve_transcription_duration_limit(config)
    caps: list[tuple[int, str]] = []
    platform_norm = (platform or "").strip().lower()
    if platform_norm == "max":
        caps.append((
            MAX_PLATFORM_AUDIO_MAX_DURATION_SEC,
            f"MAX ({format_duration_minutes(MAX_PLATFORM_AUDIO_MAX_DURATION_SEC)} мин.)",
        ))
    spec = get_transcription_provider_spec(provider)
    if spec is not None and spec.max_duration_sec is not None:
        caps.append((spec.max_duration_sec, f"{provider} ({format_duration_minutes(spec.max_duration_sec)} мин.)"))
    if caps:
        effective_cap, cap_label = min(caps, key=lambda item: item[0])
        if limit_sec > effective_cap:
            warnings.append(
                f"⚠️ Лимит бота ({format_duration_minutes(limit_sec)} мин.) выше лимита {cap_label} — "
                f"фактически сработает {format_duration_minutes(effective_cap)} мин."
            )
    return warnings


def get_transcription_fallback_warnings(config: Any, *, platform: str | None = None) -> list[str]:
    """Return explicit operator warnings for the configured audio fallback."""
    if config is None:
        return []
    fb_provider = normalize_transcription_provider(getattr(config, "transcription_fallback_provider", None))
    if not fb_provider:
        return []
    warnings: list[str] = []
    if fb_provider not in ALL_TRANSCRIPTION_PROVIDERS:
        warnings.append("⚠️ Резервный провайдер не поддерживается — выберите актуального.")
        return warnings
    primary = normalize_transcription_provider(getattr(config, "transcription_provider", None))
    if primary and fb_provider == primary:
        warnings.append("⚠️ Резервный провайдер совпадает с основным — при сбое будет пропущен.")
    if not get_transcription_api_key(config, fb_provider):
        warnings.append("⚠️ API-ключ для резервного провайдера не задан.")
    fb_model = str(getattr(config, "transcription_fallback_model", None) or "").strip()
    selectable = get_selectable_models(fb_provider, channel="transcription_fallback")
    if fb_model and fb_model not in selectable:
        warnings.append("⚠️ Резервная модель не поддерживается — выберите актуальную.")
    platform_norm = (platform or "").strip().lower()
    if platform_norm in {"telegram", "max"}:
        fb_spec = get_transcription_provider_spec(fb_provider)
        platform_label = "Telegram" if platform_norm == "telegram" else "MAX"
        platform_max_bytes = TELEGRAM_MAX_FILE_BYTES if platform_norm == "telegram" else MAX_PLATFORM_AUDIO_MAX_BYTES
        if fb_spec is not None and fb_spec.max_file_bytes is not None and fb_spec.max_file_bytes < platform_max_bytes:
            warnings.append(
                f"⚠️ В {platform_label} резерв {fb_provider} примет только файлы до "
                f"{format_bytes_mb(fb_spec.max_file_bytes)} (более крупные будут пропущены)."
            )
        platform_max_dur = MAX_PLATFORM_AUDIO_MAX_DURATION_SEC if platform_norm == "max" else None
        if (
            fb_spec is not None
            and platform_max_dur is not None
            and fb_spec.max_duration_sec is not None
            and fb_spec.max_duration_sec < platform_max_dur
        ):
            warnings.append(
                f"⚠️ В {platform_label} резерв {fb_provider} примет только записи до "
                f"{format_duration_minutes(fb_spec.max_duration_sec)} мин. (более длинные будут пропущены)."
            )
    return warnings


def format_audio_limits_line(provider: str | None, *, platform: str) -> str:
    platform_norm = (platform or "").strip().lower()
    platform_part = (
        "Telegram: до 20 МБ"
        if platform_norm == "telegram"
        else "MAX: до 256 МБ, до 60 мин"
    )
    spec = get_transcription_provider_spec(provider)
    if spec is None:
        return platform_part
    return f"{spec.provider}: {spec.limits_summary} · {platform_part}"


def format_bytes_mb(num_bytes: int) -> str:
    mib = num_bytes / (1024 * 1024)
    if mib >= 1024:
        gib = mib / 1024
        return f"{int(gib)} ГБ" if gib.is_integer() else f"{gib:.1f} ГБ"
    return f"{int(mib)} МБ" if mib.is_integer() else f"{mib:.1f} МБ"


def format_duration_minutes(seconds: float | int) -> str:
    minutes = float(seconds) / 60.0
    if minutes.is_integer():
        return str(int(minutes))
    return f"{minutes:.1f}"


def format_duration_sec_and_min(seconds: float | int) -> str:
    sec = int(seconds)
    if sec < 60:
        return f"{sec} сек."
    return f"{sec} сек. ({format_duration_minutes(sec)} мин.)"


def format_audio_providers_hint_html(
    *,
    platform: str,
    providers: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Return a compact HTML block comparing official limits for audio providers."""
    platform_norm = (platform or "").strip().lower()
    target_providers = tuple(providers) if providers is not None else ALL_TRANSCRIPTION_PROVIDERS
    lines = ["<i>Лимиты провайдеров:</i>"]
    for provider in target_providers:
        spec = get_transcription_provider_spec(provider)
        summary = spec.limits_summary if spec is not None else "лимит не указан"
        lines.append(f"• <b>{html.escape(provider)}</b> — {html.escape(summary)}")
    if platform_norm == "telegram":
        platform_note = (
            f"Telegram: до {format_bytes_mb(TELEGRAM_MAX_FILE_BYTES)} "
            "(длительность зависит от кодека/битрейта)."
        )
    else:
        platform_note = (
            f"MAX: до {format_bytes_mb(MAX_PLATFORM_AUDIO_MAX_BYTES)}, "
            f"до {format_duration_minutes(MAX_PLATFORM_AUDIO_MAX_DURATION_SEC)} мин."
        )
    lines.append(f"<i>Платформа:</i> {html.escape(platform_note)}")
    lines.append(f"<i>{html.escape(AUDIO_STRICT_LIMIT_RULE)}</i>")
    return "\n".join(lines)


def format_audio_models_hint_html(
    provider: str,
    *,
    channel: str = "transcription",
    extra_info: dict[str, dict[str, str]] | None = None,
) -> str:
    """Return compact HTML bullet descriptions for selectable audio models."""
    models = get_selectable_models(provider, channel=channel)
    info = {**(extra_info or {}), **TRANSCRIPTION_MODEL_INFO.get(canonical_provider_name(provider), {})}
    lines: list[str] = []
    for model_id in models:
        meta = info.get(model_id, {"name": model_id, "desc": "Доступная модель."})
        lines.append(f"▪️ <b>{html.escape(meta['name'])}</b> — {html.escape(meta.get('desc', ''))}")
    return "\n".join(lines)


def format_audio_limit_prompt_html(config: Any, *, platform: str) -> str:
    """Return the shared HTML prompt for editing ``max_voice_duration_sec``."""
    current_limit = resolve_transcription_duration_limit(config)
    provider = normalize_transcription_provider(getattr(config, "transcription_provider", None) if config else None)
    limits_line = format_audio_limits_line(provider, platform=platform)
    return (
        "⏱️ <b>Лимит длительности аудио</b>\n\n"
        f"Текущий лимит: <b>{html.escape(format_duration_sec_and_min(current_limit))}</b>\n"
        f"Лимиты API: {html.escape(limits_line)}\n"
        f"<i>{html.escape(AUDIO_STRICT_LIMIT_RULE)}</i>\n\n"
        f"Введите новое значение в секундах (целое число не меньше {MIN_VOICE_DURATION_LIMIT_SEC}, "
        "например, <code>180</code> для 3 минут):"
    )


def effective_platform_audio_max_bytes(platform: str, provider: str | None) -> int:
    platform_norm = (platform or "").strip().lower()
    platform_cap = TELEGRAM_MAX_FILE_BYTES if platform_norm == "telegram" else MAX_PLATFORM_AUDIO_MAX_BYTES
    spec = get_transcription_provider_spec(provider)
    if spec is not None and spec.max_file_bytes is not None:
        return min(platform_cap, spec.max_file_bytes)
    return platform_cap


def validate_audio_limits(
    *,
    provider: str,
    platform: str | None = None,
    file_size_bytes: int | None = None,
    duration_sec: float | None = None,
    max_duration_sec: int | None = None,
) -> None:
    """Validate audio size and duration against explicit platform, provider, and admin caps."""
    if file_size_bytes is not None and file_size_bytes <= 0:
        raise TranscriptionUserError(
            "empty_audio",
            "Получен пустой аудиофайл. Попробуйте записать сообщение ещё раз.",
            details={"file_size_bytes": file_size_bytes},
        )

    platform_norm = (platform or "").strip().lower()
    if file_size_bytes is not None and platform_norm == "telegram" and file_size_bytes > TELEGRAM_MAX_FILE_BYTES:
        raise TranscriptionUserError(
            "file_too_large",
            f"Аудиофайл слишком большой ({format_bytes_mb(file_size_bytes)}). "
            f"Telegram позволяет скачивать файлы размером до {format_bytes_mb(TELEGRAM_MAX_FILE_BYTES)}.",
            details={"file_size_bytes": file_size_bytes, "limit_bytes": TELEGRAM_MAX_FILE_BYTES, "source": "telegram"},
        )
    if file_size_bytes is not None and platform_norm == "max" and file_size_bytes > MAX_PLATFORM_AUDIO_MAX_BYTES:
        raise TranscriptionUserError(
            "file_too_large",
            f"Аудиофайл слишком большой ({format_bytes_mb(file_size_bytes)}). "
            f"Максимальный размер аудио в MAX — {format_bytes_mb(MAX_PLATFORM_AUDIO_MAX_BYTES)}.",
            details={"file_size_bytes": file_size_bytes, "limit_bytes": MAX_PLATFORM_AUDIO_MAX_BYTES, "source": "max"},
        )

    spec = get_transcription_provider_spec(provider)
    if file_size_bytes is not None and spec is not None and spec.max_file_bytes is not None:
        if file_size_bytes > spec.max_file_bytes:
            raise TranscriptionUserError(
                "file_too_large",
                f"Аудиофайл слишком большой ({format_bytes_mb(file_size_bytes)}). "
                f"Провайдер {spec.provider} принимает файлы до {format_bytes_mb(spec.max_file_bytes)}.",
                details={"file_size_bytes": file_size_bytes, "limit_bytes": spec.max_file_bytes, "source": spec.provider},
            )

    if duration_sec is not None:
        if not math.isfinite(duration_sec) or duration_sec <= 0:
            raise TranscriptionUserError(
                "unreadable_audio",
                "Не удалось определить корректную длительность аудиофайла.",
                details={"duration_sec": duration_sec},
            )
        if max_duration_sec is not None and duration_sec > max_duration_sec:
            display_sec = int(math.ceil(duration_sec))
            raise TranscriptionUserError(
                "duration_too_long",
                f"К сожалению, слишком длинное голосовое сообщение ({display_sec} сек.).\n"
                f"Попробуйте ещё раз, максимум до {format_duration_minutes(max_duration_sec)} минут(ы) "
                f"({max_duration_sec} сек.).",
                details={"duration_sec": duration_sec, "limit_sec": max_duration_sec, "source": "admin"},
            )
        if platform_norm == "max" and duration_sec > MAX_PLATFORM_AUDIO_MAX_DURATION_SEC:
            display_sec = int(math.ceil(duration_sec))
            raise TranscriptionUserError(
                "duration_too_long",
                f"Аудиофайл слишком длинный ({display_sec} сек.). "
                f"Максимальная длительность аудио в MAX — {format_duration_minutes(MAX_PLATFORM_AUDIO_MAX_DURATION_SEC)} мин.",
                details={"duration_sec": duration_sec, "limit_sec": MAX_PLATFORM_AUDIO_MAX_DURATION_SEC, "source": "max"},
            )
        if spec is not None and spec.max_duration_sec is not None and duration_sec > spec.max_duration_sec:
            display_sec = int(math.ceil(duration_sec))
            raise TranscriptionUserError(
                "duration_too_long",
                f"Аудиофайл слишком длинный ({display_sec} сек.). "
                f"Провайдер {spec.provider} поддерживает аудио до {format_duration_minutes(spec.max_duration_sec)} мин.",
                details={"duration_sec": duration_sec, "limit_sec": spec.max_duration_sec, "source": spec.provider},
            )


def _safe_extension(filename: str | None) -> str:
    if not filename:
        return ""
    base = Path(str(filename).strip()).name
    return Path(base).suffix.lower()


def resolve_openai_upload_filename(filename: str | None) -> str:
    """Validate and return a safe filename matching OpenAI STT supported extensions."""
    raw_name = Path(str(filename or "").strip()).name or "audio"
    stem = Path(raw_name).stem or "audio"
    ext = Path(raw_name).suffix.lower()
    ext = OPENAI_EXTENSION_ALIASES.get(ext, ext)
    if ext not in OPENAI_SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(e.lstrip(".") for e in OPENAI_SUPPORTED_EXTENSIONS))
        raise UnsupportedAudioFormatError(
            f"Формат аудио «{ext or 'неизвестен'}» не поддерживается OpenAI. "
            f"Поддерживаются: {supported}.",
            details={"provider": PROVIDER_OPENAI, "extension": ext},
        )
    return f"{stem}{ext}"


def resolve_audio_mime_type(provider: str, filename: str | None) -> str:
    """Resolve an exact, provider-documented MIME type from ``filename`` (no silent fallback)."""
    normalized = canonical_provider_name(provider)
    ext = _safe_extension(filename)
    mapping = GEMINI_EXTENSION_TO_MIME if normalized == PROVIDER_GEMINI else DEEPGRAM_EXTENSION_TO_MIME
    mime = mapping.get(ext)
    if not mime:
        supported = ", ".join(sorted(e.lstrip(".") for e in mapping))
        raise UnsupportedAudioFormatError(
            f"Формат аудио «{ext or 'неизвестен'}» не поддерживается {normalized}. "
            f"Поддерживаются: {supported}.",
            details={"provider": normalized, "extension": ext},
        )
    return mime


def extract_max_audio_filename(message: Any) -> str | None:
    """Extract an explicit audio filename (with extension) from a MAX message or its URL path."""
    raw = getattr(message, "raw", None)
    if isinstance(raw, dict):
        body = raw.get("body")
        if not isinstance(body, dict):
            msg_obj = raw.get("message")
            body = msg_obj.get("body") if isinstance(msg_obj, dict) else None
        attachments = body.get("attachments") if isinstance(body, dict) else None
        if isinstance(attachments, list):
            for item in attachments:
                if not isinstance(item, dict):
                    continue
                if str(item.get("type") or "").lower() != "audio":
                    continue
                payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
                candidate = payload.get("filename") or payload.get("file_name") or item.get("filename")
                if isinstance(candidate, str) and candidate.strip():
                    base = Path(candidate.strip()).name
                    if Path(base).suffix:
                        return base
    media_url = getattr(message, "media_url", None)
    if isinstance(media_url, str) and media_url.strip():
        parsed = urlsplit(media_url.strip())
        base = Path(parsed.path).name
        if base and Path(base).suffix:
            return base
    return None


def extension_from_probe(probe: AudioProbeResult) -> str | None:
    """Map an exact ``ffprobe`` ``format_name`` to its canonical file extension."""
    tokens = [token.strip().lower() for token in (probe.format_name or "").split(",") if token.strip()]
    for marker, ext in _FFPROBE_FORMAT_TO_EXTENSION:
        if marker in tokens:
            return ext
    return None


def split_plain_text_for_html_italic(
    text: str,
    *,
    max_len: int = 4000,
    prefix: str = "",
) -> list[str]:
    """Split plain text so each wrapped ``<i>escaped</i>`` chunk is guaranteed ``<= max_len``.

    Splitting happens *before* ``html.escape`` so HTML entities (e.g. ``&amp;``,
    ``&lt;``) are never broken across chunk boundaries.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    wrapper_len = len("<i></i>")
    chunks: list[str] = []
    pos = 0
    total = len(cleaned)
    while pos < total:
        active_prefix = prefix if not chunks else ""
        budget = max_len - wrapper_len - len(active_prefix)
        if budget < 6:
            raise ValueError(f"max_len={max_len} is too small for prefix length {len(active_prefix)}")
        end = min(total, pos + budget)
        slice_text = cleaned[pos:end]
        escaped = html.escape(slice_text)
        # Shrink deterministically via binary search if HTML escaping expanded length past budget.
        if len(escaped) > budget:
            lo, hi = 1, len(slice_text)
            best = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if len(html.escape(cleaned[pos:pos + mid])) <= budget:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            end = pos + best
            slice_text = cleaned[pos:end]
            escaped = html.escape(slice_text)
        # Prefer breaking cleanly on a newline or space when not at the end.
        if end < total:
            for sep in ("\n", " "):
                split_idx = slice_text.rfind(sep)
                if split_idx > 0:
                    candidate = slice_text[:split_idx].rstrip()
                    if candidate:
                        end = pos + split_idx + 1
                        slice_text = candidate
                        escaped = html.escape(slice_text)
                        break
        chunks.append(f"{active_prefix}<i>{escaped}</i>")
        pos = end
        while pos < total and cleaned[pos] in {" ", "\n"}:
            pos += 1
    return chunks


# ============================================================================
# Subprocess Media Helpers (ffprobe / ffmpeg with strict timeout & cleanup)
# ============================================================================


async def _run_subprocess_with_timeout(
    args: list[str],
    *,
    timeout: float,
    stdin_bytes: bytes | None = None,
) -> tuple[int, bytes, bytes]:
    process = await asyncio.create_subprocess_exec(
        *args,
        stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(stdin_bytes), timeout=timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        try:
            process.kill()
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except Exception:
            pass
        raise
    return int(process.returncode if process.returncode is not None else -1), stdout, stderr


async def probe_audio_metadata(file_bytes: bytes, *, timeout: float = FFPROBE_TIMEOUT_SEC) -> AudioProbeResult:
    """Deterministically read exact audio duration and container format via ``ffprobe``.

    Uses a temporary file so seekable containers (such as MP4/M4A with trailing
    ``moov`` atoms) are inspected accurately. Fails closed with
    :class:`AudioDurationProbeError` on corrupt, non-audio, or durationless input.
    """
    if not file_bytes:
        raise AudioDurationProbeError("Получен пустой аудиофайл.")

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="audio_probe_", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        try:
            returncode, stdout, stderr = await _run_subprocess_with_timeout(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    tmp_path,
                ],
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise AudioDurationProbeError(
                "Не удалось проверить аудиофайл: утилита ffprobe не установлена на сервере.",
                details={"reason": "ffprobe_missing"},
            ) from exc
        except asyncio.TimeoutError as exc:
            raise AudioDurationProbeError(
                "Превышено время проверки аудиофайла.",
                details={"reason": "ffprobe_timeout", "timeout_sec": timeout},
            ) from exc
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)

    if returncode != 0 or not stdout:
        err_text = stderr.decode("utf-8", errors="replace").strip()
        raise AudioDurationProbeError(
            "Не удалось прочитать аудиофайл. Проверьте формат и попробуйте отправить снова.",
            details={"reason": "ffprobe_failed", "returncode": returncode, "stderr": err_text[:300]},
        )

    try:
        payload = json.loads(stdout.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise AudioDurationProbeError(
            "Не удалось прочитать метаданные аудиофайла.",
            details={"reason": "ffprobe_invalid_json"},
        ) from exc

    streams = payload.get("streams") if isinstance(payload, dict) else None
    audio_streams = [
        s for s in (streams or [])
        if isinstance(s, dict) and s.get("codec_type") == "audio"
    ]
    if not audio_streams:
        raise AudioDurationProbeError(
            "Файл не содержит аудиодорожки.",
            details={"reason": "no_audio_stream"},
        )

    fmt = payload.get("format") if isinstance(payload, dict) else None
    fmt = fmt if isinstance(fmt, dict) else {}
    raw_duration = fmt.get("duration")
    if raw_duration in (None, "", "N/A"):
        raw_duration = audio_streams[0].get("duration")
    try:
        duration_sec = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise AudioDurationProbeError(
            "Не удалось определить длительность аудиофайла.",
            details={"reason": "duration_missing"},
        ) from exc
    if not math.isfinite(duration_sec) or duration_sec <= 0:
        raise AudioDurationProbeError(
            "Не удалось определить корректную длительность аудиофайла.",
            details={"reason": "duration_invalid", "duration_sec": raw_duration},
        )

    format_name = str(fmt.get("format_name") or "").strip().lower()
    codec_name = str(audio_streams[0].get("codec_name") or "").strip().lower() or None
    return AudioProbeResult(duration_sec=duration_sec, format_name=format_name, codec_name=codec_name)


async def convert_ogg_to_wav_16k_mono(
    file_bytes: bytes,
    filename: str,
    *,
    timeout: float = FFMPEG_CONVERT_TIMEOUT_SEC,
) -> tuple[bytes, str]:
    """Convert OGG/OGA/Opus audio to 16 kHz mono WAV via ``ffmpeg`` for KIE STT."""
    if not (filename or "").lower().endswith((".ogg", ".oga", ".opus")):
        return file_bytes, filename

    in_path: str | None = None
    out_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix="kie_in_", suffix=_safe_extension(filename) or ".ogg", delete=False) as fin:
            fin.write(file_bytes)
            in_path = fin.name
        with tempfile.NamedTemporaryFile(prefix="kie_out_", suffix=".wav", delete=False) as fout:
            out_path = fout.name
        try:
            returncode, _, stderr = await _run_subprocess_with_timeout(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    in_path,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    out_path,
                ],
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("Не удалось запустить конвертацию OGG для KIE: ffmpeg не найден.") from exc
        except asyncio.TimeoutError as exc:
            raise RuntimeError(
                f"Превышено время конвертации OGG в WAV для KIE ({int(timeout)} сек.)."
            ) from exc

        wav_bytes = Path(out_path).read_bytes() if out_path and Path(out_path).exists() else b""
        if returncode != 0 or not wav_bytes:
            ffmpeg_error = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"Не удалось конвертировать OGG в WAV для KIE: {ffmpeg_error or f'ffmpeg exit {returncode}'}"
            )
    finally:
        if in_path:
            Path(in_path).unlink(missing_ok=True)
        if out_path:
            Path(out_path).unlink(missing_ok=True)

    stem = os.path.splitext(filename)[0]
    return wav_bytes, f"{stem}.wav"


# ============================================================================
# Shared Gemini Transcription (Exact 20 MiB Inline Check + Files API)
# ============================================================================


def _safe_json(response: Any) -> Any:
    try:
        return response.json()
    except (ValueError, TypeError):
        return {}


def _extract_gemini_error_message(response: Any, body: Any) -> str:
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
    text = str(getattr(response, "text", "") or "").strip()
    if text:
        return text[:500]
    return f"HTTP {getattr(response, 'status_code', 'unknown')} без описания"


def build_gemini_inline_payload_bytes(
    *,
    mime_type: str,
    file_bytes: bytes,
    prompt: str = GEMINI_TRANSCRIPTION_PROMPT,
) -> bytes:
    """Return exact compact UTF-8 JSON bytes for a Gemini inline audio request."""
    b64_data = base64.b64encode(file_bytes).decode("ascii")
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": b64_data}},
                ]
            }
        ]
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


async def upload_gemini_file_resumable(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    file_bytes: bytes,
    mime_type: str,
    display_name: str,
) -> tuple[str, str, str]:
    """Upload ``file_bytes`` via Gemini Files API resumable protocol.

    Returns ``(file_name, file_uri, state)`` using the ``x-goog-api-key`` header
    (never a query string parameter).
    """
    start_url = f"{GEMINI_API_BASE_URL}/upload/v1beta/files"
    start_headers = {
        "x-goog-api-key": api_key,
        "X-Goog-Upload-Protocol": "resumable",
        "X-Goog-Upload-Command": "start",
        "X-Goog-Upload-Header-Content-Length": str(len(file_bytes)),
        "X-Goog-Upload-Header-Content-Type": mime_type,
        "Content-Type": "application/json",
    }
    start_resp = await client.post(
        start_url,
        headers=start_headers,
        json={"file": {"display_name": display_name}},
    )
    if start_resp.status_code != 200:
        body = _safe_json(start_resp)
        raise GeminiFilesApiError(
            _extract_gemini_error_message(start_resp, body),
            stage="files_start",
            status_code=start_resp.status_code,
            body=body,
            headers=dict(getattr(start_resp, "headers", None) or {}),
        )
    upload_url = ""
    for key, val in (getattr(start_resp, "headers", None) or {}).items():
        if str(key).lower() == "x-goog-upload-url":
            upload_url = str(val).strip()
            break
    if not upload_url or not upload_url.startswith("https://"):
        raise GeminiFilesApiError(
            "Gemini Files API не вернул корректный HTTPS upload URL.",
            stage="files_start",
            status_code=start_resp.status_code,
            body={"error": {"code": "invalid_response", "message": "Missing x-goog-upload-url header"}},
            headers=dict(getattr(start_resp, "headers", None) or {}),
        )
    upload_host = (urlsplit(upload_url).hostname or "").lower()
    if not (upload_host == "googleapis.com" or upload_host.endswith(".googleapis.com")):
        raise GeminiFilesApiError(
            "Gemini Files API вернул неожиданный хост для загрузки файла.",
            stage="files_start",
            status_code=start_resp.status_code,
            body={"error": {"code": "invalid_response", "message": "Unexpected x-goog-upload-url host"}},
            headers=dict(getattr(start_resp, "headers", None) or {}),
        )

    upload_resp = await client.post(
        upload_url,
        headers={
            "x-goog-api-key": api_key,
            "Content-Length": str(len(file_bytes)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
            "Content-Type": mime_type,
        },
        content=file_bytes,
    )
    if upload_resp.status_code != 200:
        body = _safe_json(upload_resp)
        raise GeminiFilesApiError(
            _extract_gemini_error_message(upload_resp, body),
            stage="files_upload",
            status_code=upload_resp.status_code,
            body=body,
            headers=dict(getattr(upload_resp, "headers", None) or {}),
        )
    try:
        upload_json = upload_resp.json()
    except (ValueError, TypeError) as exc:
        raise GeminiFilesApiError(
            "Gemini Files API вернул некорректный JSON при загрузке файла.",
            stage="files_upload",
            status_code=upload_resp.status_code,
            body={"error": {"code": "invalid_response", "message": "Invalid JSON in file upload response"}},
            headers=dict(getattr(upload_resp, "headers", None) or {}),
        ) from exc

    file_obj = upload_json.get("file") if isinstance(upload_json, dict) else None
    if not isinstance(file_obj, dict):
        file_obj = upload_json if isinstance(upload_json, dict) else {}
    file_name = str(file_obj.get("name") or "").strip()
    file_uri = str(file_obj.get("uri") or "").strip()
    state = str(file_obj.get("state") or "ACTIVE").strip().upper()
    if not file_name or not file_uri:
        raise GeminiFilesApiError(
            "Gemini Files API не вернул name/uri загруженного файла.",
            stage="files_upload",
            status_code=upload_resp.status_code,
            body={"error": {"code": "invalid_response", "message": "Missing file name/uri in upload response"}},
            headers=dict(getattr(upload_resp, "headers", None) or {}),
        )
    return file_name, file_uri, state


async def wait_gemini_file_active(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    file_name: str,
    initial_state: str,
    deadline: float,
) -> None:
    """Poll Gemini Files API until ``file_name`` reaches ``ACTIVE``."""
    state = (initial_state or "").strip().upper()
    delay = GEMINI_FILE_POLL_INTERVAL_SEC
    normalized_name = file_name.lstrip("/")
    while state != "ACTIVE":
        if state == "FAILED":
            raise GeminiFilesApiError(
                f"Gemini не смог обработать загруженный аудиофайл ({normalized_name}).",
                stage="files_poll",
                status_code=500,
                body={"error": {"code": "internal", "message": "Uploaded Gemini file entered FAILED state"}},
            )
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise httpx.ReadTimeout(f"Timed out waiting for Gemini file {normalized_name} to become ACTIVE")
        await asyncio.sleep(min(delay, remaining))
        delay = min(delay * 1.5, GEMINI_FILE_POLL_MAX_INTERVAL_SEC)
        poll_resp = await client.get(
            f"{GEMINI_API_BASE_URL}/v1beta/{normalized_name}",
            headers={"x-goog-api-key": api_key},
        )
        if poll_resp.status_code != 200:
            body = _safe_json(poll_resp)
            raise GeminiFilesApiError(
                _extract_gemini_error_message(poll_resp, body),
                stage="files_poll",
                status_code=poll_resp.status_code,
                body=body,
                headers=dict(getattr(poll_resp, "headers", None) or {}),
            )
        poll_json = _safe_json(poll_resp)
        if not isinstance(poll_json, dict) or not poll_json:
            raise GeminiFilesApiError(
                "Gemini Files API вернул некорректный JSON при проверке статуса файла.",
                stage="files_poll",
                status_code=poll_resp.status_code,
                body={"error": {"code": "invalid_response", "message": "Invalid JSON in file poll response"}},
                headers=dict(getattr(poll_resp, "headers", None) or {}),
            )
        file_obj = poll_json.get("file") if isinstance(poll_json.get("file"), dict) else poll_json
        state = str(file_obj.get("state") or "").strip().upper()


async def delete_gemini_file(
    client: httpx.AsyncClient,
    *,
    api_key: str,
    file_name: str,
) -> None:
    """Best-effort delete of a temporary Gemini Files API resource."""
    normalized_name = (file_name or "").lstrip("/")
    if not normalized_name:
        return
    try:
        resp = await client.delete(
            f"{GEMINI_API_BASE_URL}/v1beta/{normalized_name}",
            headers={"x-goog-api-key": api_key},
            timeout=10.0,
        )
        if resp.status_code >= 400 and resp.status_code != 404:
            logger.warning("Failed to delete Gemini temp file %s: HTTP %s", normalized_name, resp.status_code)
    except Exception as exc:
        logger.warning("Failed to delete Gemini temp file %s: %s", normalized_name, type(exc).__name__)


async def call_gemini_generate_transcription(
    *,
    api_key: str,
    model: str,
    file_bytes: bytes,
    filename: str,
    transport: httpx.AsyncBaseTransport | None = None,
    timeout: float = GEMINI_TRANSCRIPTION_TIMEOUT_SEC,
    inline_max_request_bytes: int = GEMINI_INLINE_MAX_REQUEST_BYTES,
    prompt: str = GEMINI_TRANSCRIPTION_PROMPT,
    request_capture: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Send an audio transcription request to Gemini using exact inline-vs-Files-API routing.

    - Authenticates via ``x-goog-api-key`` header (never ``?key=`` in the URL).
    - Always uses ``trust_env=False``.
    - Uses inline ``inline_data`` iff the exact serialized UTF-8 JSON payload
      is ``<= inline_max_request_bytes`` (20 MiB per Gemini docs).
    - Otherwise uploads via Gemini Files API, waits for ``ACTIVE``, sends
      ``file_data``, and deletes the uploaded file in ``finally``.
    - Returns ``(status_code, parsed_json, headers_dict)``.
    """
    validate_audio_limits(provider=PROVIDER_GEMINI, file_size_bytes=len(file_bytes))
    mime_type = resolve_audio_mime_type(PROVIDER_GEMINI, filename)
    safe_name = Path(str(filename or "audio")).name or "audio"
    empty_wrapper_len = len(build_gemini_inline_payload_bytes(mime_type=mime_type, file_bytes=b"", prompt=prompt))
    # Base64 output is strictly ASCII (no JSON-escaping expansion) and exactly 4 * ceil(n / 3) bytes.
    exact_inline_bytes_len = empty_wrapper_len + 4 * ((len(file_bytes) + 2) // 3)
    use_files_api = exact_inline_bytes_len > inline_max_request_bytes
    inline_bytes = (
        b""
        if use_files_api
        else build_gemini_inline_payload_bytes(mime_type=mime_type, file_bytes=file_bytes, prompt=prompt)
    )
    if request_capture is not None:
        request_capture["mime_type"] = mime_type
        request_capture["gemini_transport_mode"] = "files_api" if use_files_api else "inline"
        request_capture["inline_payload_bytes"] = exact_inline_bytes_len

    url = f"{GEMINI_API_BASE_URL}/v1beta/models/{model}:generateContent"
    deadline = asyncio.get_running_loop().time() + max(float(timeout), 1.0)
    uploaded_file_name: str | None = None

    async with httpx.AsyncClient(transport=transport, trust_env=False, timeout=timeout) as client:
        try:
            if use_files_api:
                uploaded_file_name, file_uri, initial_state = await upload_gemini_file_resumable(
                    client,
                    api_key=api_key,
                    file_bytes=file_bytes,
                    mime_type=mime_type,
                    display_name=safe_name,
                )
                await wait_gemini_file_active(
                    client,
                    api_key=api_key,
                    file_name=uploaded_file_name,
                    initial_state=initial_state,
                    deadline=deadline,
                )
                body_bytes = json.dumps(
                    {
                        "contents": [
                            {
                                "parts": [
                                    {"text": prompt},
                                    {"file_data": {"mime_type": mime_type, "file_uri": file_uri}},
                                ]
                            }
                        ]
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
            else:
                body_bytes = inline_bytes

            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise httpx.ReadTimeout("Timed out before Gemini generateContent transcription request")

            response = await client.post(
                url,
                content=body_bytes,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                timeout=remaining,
            )
            resp_headers = dict(getattr(response, "headers", None) or {})
            if response.status_code != 200:
                body = _safe_json(response)
                raise GeminiFilesApiError(
                    _extract_gemini_error_message(response, body),
                    stage="generate_content",
                    status_code=response.status_code,
                    body=body,
                    headers=resp_headers,
                )
            try:
                data = response.json()
            except (ValueError, TypeError) as exc:
                raise GeminiFilesApiError(
                    "Gemini вернул некорректный JSON в ответе транскрибации.",
                    stage="generate_content",
                    status_code=response.status_code,
                    body={"error": {"code": "invalid_response", "message": "Invalid JSON in generateContent response"}},
                    headers=resp_headers,
                ) from exc
            if not isinstance(data, dict):
                raise GeminiFilesApiError(
                    "Gemini вернул ответ транскрибации неожиданного типа.",
                    stage="generate_content",
                    status_code=response.status_code,
                    body={"error": {"code": "invalid_response", "message": "Non-object JSON in generateContent response"}},
                    headers=resp_headers,
                )
            return response.status_code, data, resp_headers
        finally:
            if uploaded_file_name:
                await delete_gemini_file(client, api_key=api_key, file_name=uploaded_file_name)


# ============================================================================
# Best-Effort Transcription AILog Telemetry (never logs raw bytes or secrets)
# ============================================================================


async def record_transcription_ai_log(
    session_maker: Any,
    *,
    platform: str,
    user_id: int | None,
    provider: str,
    model: str,
    filename: str | None,
    byte_size: int,
    duration_sec: float | None,
    latency_ms: int,
    status: str,
    transcript_text: str | None = None,
    error: BaseException | None = None,
    extra_capture: dict[str, Any] | None = None,
    request_group_id: str | None = None,
    attempt_no: int = 1,
    attempt_role: str = "primary",
) -> int | None:
    """Record a single transcription attempt in ``AILog`` (strictly best-effort)."""
    from ai_log_context import record_ai_attempt_log

    safe_filename = Path(str(filename or "audio")).name
    capture: dict[str, Any] = {
        "operation": "transcription",
        "filename": safe_filename,
        "byte_size": int(byte_size),
    }
    if duration_sec is not None:
        capture["duration_sec"] = round(float(duration_sec), 3)
    if extra_capture:
        for key, value in extra_capture.items():
            if key not in {"content", "file_bytes", "data", "audio", "api_key"}:
                capture[key] = value

    error_type = type(error).__name__ if error is not None else None
    error_message = str(error) if error is not None else None
    failure = getattr(error, "failure", None) if error is not None else None
    error_classification = (
        getattr(failure, "classification", None)
        or getattr(error, "classification", None)
    )
    http_status = (
        getattr(failure, "http_status", None)
        or getattr(error, "http_status", None)
    )
    if http_status is None and isinstance(extra_capture, dict):
        http_status = extra_capture.get("http_status")

    try:
        async with session_maker() as session:
            return await record_ai_attempt_log(
                session,
                user_id=user_id,
                platform=platform,
                request_type="transcription",
                provider=provider,
                model=model,
                prompt_summary=f"audio:{safe_filename} ({byte_size} bytes)",
                request_capture=capture,
                raw_response=transcript_text or "",
                clean_text=transcript_text if status == "success" else None,
                latency_ms=max(0, int(latency_ms)),
                status=status,
                request_group_id=request_group_id,
                attempt_no=attempt_no,
                attempt_role=attempt_role,
                error_type=error_type,
                error_message=error_message,
                error_classification=error_classification,
                http_status=http_status,
            )
    except Exception as exc:
        logger.debug("Skipping transcription AILog persistence: %s", exc)
        return None
