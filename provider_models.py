from dataclasses import dataclass
from hashlib import sha256
from hmac import compare_digest
import logging
import re
import time
from typing import Any, Callable
import httpx


# ==========================================
# 1. PROVIDER CANONICAL IDENTIFIERS & DEFAULTS
# ==========================================

PROVIDER_GEMINI = "Gemini"
PROVIDER_CLAUDE = "Claude"
PROVIDER_OPENAI = "OpenAI"
PROVIDER_DEEPSEEK = "Deepseek"
PROVIDER_KIE = "KIE"
PROVIDER_OPENROUTER = "OpenRouter"
PROVIDER_PERPLEXITY = "Perplexity"
PROVIDER_DEEPGRAM = "Deepgram"

ALL_PROVIDERS = (
    PROVIDER_GEMINI,
    PROVIDER_CLAUDE,
    PROVIDER_OPENAI,
    PROVIDER_DEEPSEEK,
    PROVIDER_KIE,
    PROVIDER_OPENROUTER,
    PROVIDER_PERPLEXITY,
)

ALL_TRANSCRIPTION_PROVIDERS = (
    PROVIDER_OPENAI,
    PROVIDER_GEMINI,
    PROVIDER_KIE,
    PROVIDER_DEEPGRAM,
)

DEEPSEEK_DEFAULT_MODEL = "deepseek-flash"
DEEPSEEK_MODELS = (
    "deepseek-flash",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
)
DEEPSEEK_LEGACY_MODELS = (
    "deepseek-chat",
    "deepseek-reasoner",
    "deepseek-coder",
)
DEEPSEEK_CHAT_MAX_TOKENS = 393216
DEEPSEEK_REASONING_MAX_TOKENS = 393216
OPENAI_CHAT_MAX_TOKENS = 128000
CLAUDE_CHAT_MAX_TOKENS = 128000
CLAUDE_HAIKU_4_5_MAX_TOKENS = 64000
CLAUDE_NONSTREAMING_MAX_TOKENS = 21333
CLAUDE_MODEL_MAX_TOKENS: dict[str, int] = {
    "claude-sonnet-5": 128000,
    "claude-opus-5": 128000,
    "claude-haiku-4-5-20251001": CLAUDE_HAIKU_4_5_MAX_TOKENS,
    "claude-haiku-4-5": CLAUDE_HAIKU_4_5_MAX_TOKENS,
}
GEMINI_CHAT_MAX_TOKENS = 65536
KIE_CHAT_MODEL_MAX_TOKENS: dict[str, int] = {
    "gemini-3-flash": GEMINI_CHAT_MAX_TOKENS,
    "gemini-2.5-flash": GEMINI_CHAT_MAX_TOKENS,
    "gemini-3-7-flash": GEMINI_CHAT_MAX_TOKENS,
    "claude-haiku-4-5": CLAUDE_HAIKU_4_5_MAX_TOKENS,
    "gpt-5-6-luna": OPENAI_CHAT_MAX_TOKENS,
    "grok-4-3": 1000000,
}
KIE_CHAT_MAX_TOKENS = GEMINI_CHAT_MAX_TOKENS
PERPLEXITY_CHAT_MAX_TOKENS = 128000
DEEPGRAM_TRANSCRIPTION_MODELS = (
    "nova-3",
    "nova-2",
)
DEEPGRAM_DEFAULT_MODEL = "nova-3"
PERPLEXITY_MODE_OUTPUT_LIMITS = {
    "fast": PERPLEXITY_CHAT_MAX_TOKENS,
    "low": PERPLEXITY_CHAT_MAX_TOKENS,
    "medium": PERPLEXITY_CHAT_MAX_TOKENS,
    "high": PERPLEXITY_CHAT_MAX_TOKENS,
    "xhigh": PERPLEXITY_CHAT_MAX_TOKENS,
}
PERPLEXITY_MODE_INFO = {
    "fast": {
        "name": "Быстрый поиск",
        "desc": "Один короткий web-поиск с цитатами.",
    },
    "low": {
        "name": "Обычный поиск",
        "desc": "Повседневное исследование с актуальными источниками.",
    },
    "medium": {
        "name": "Расширенное исследование",
        "desc": "Многошаговый поиск по нескольким источникам.",
    },
    "high": {
        "name": "Глубокое исследование",
        "desc": "Углубленный поиск и анализ сложных тем.",
    },
    "xhigh": {
        "name": "Максимальное исследование",
        "desc": "Максимальная детализация с кодовым анализом и поиском.",
    },
}

KIE_DEFAULT_CHAT_MODEL = "gemini-3-flash"

PROVIDER_DEFAULT_MODELS = {
    PROVIDER_GEMINI: "gemini-3.7-flash",
    PROVIDER_CLAUDE: "claude-sonnet-5",
    PROVIDER_OPENAI: "gpt-5.6-terra",
    PROVIDER_DEEPSEEK: DEEPSEEK_DEFAULT_MODEL,
    PROVIDER_KIE: KIE_DEFAULT_CHAT_MODEL,
    PROVIDER_OPENROUTER: "openai/gpt-5.6-terra",
    PROVIDER_PERPLEXITY: "low",
    PROVIDER_DEEPGRAM: DEEPGRAM_DEFAULT_MODEL,
}


@dataclass(frozen=True)
class OpenRouterReasoningSpec:
    modes: tuple[str, ...]
    supported_efforts: tuple[str, ...] | None
    mandatory: bool
    default_enabled: bool | None
    default_effort: str | None
    supports_max_tokens: bool | None
    can_disable: bool
    temperature_supported_with_reasoning: bool
    exclude_supported: bool
    effort_map: tuple[tuple[str, str], ...] = ()
    supported_efforts_present: bool = True
    supports_max_tokens_present: bool = False


@dataclass(frozen=True)
class OpenRouterModelSpec:
    model_id: str
    friendly_name: str
    text: bool
    vision: bool
    audio_input: bool
    context_limit: int
    output_limit: int
    status: str = "active"
    reasoning: OpenRouterReasoningSpec | None = None
    temperature: bool = True


OPENROUTER_MODEL_SPECS: dict[str, OpenRouterModelSpec] = {
    "google/gemini-2.5-flash": OpenRouterModelSpec("google/gemini-2.5-flash", "Google Gemini 2.5 Flash", True, True, True, 1048576, 65535),
    "google/gemini-3-flash-preview": OpenRouterModelSpec("google/gemini-3-flash-preview", "Google Gemini 3 Flash Preview", True, True, True, 1048576, 65536),
    "openai/gpt-5.6-luna": OpenRouterModelSpec("openai/gpt-5.6-luna", "OpenAI GPT-5.6 Luna", True, True, False, 1050000, 128000, temperature=False),
    "deepseek/deepseek-v4-flash": OpenRouterModelSpec("deepseek/deepseek-v4-flash", "DeepSeek V4 Flash", True, False, False, 1048576, 943718, reasoning=OpenRouterReasoningSpec(("auto", "none", "high", "max"), ("xhigh", "high", "none"), False, None, "high", None, True, True, True, (("max", "xhigh"),))),
    "deepseek/deepseek-v4-pro": OpenRouterModelSpec("deepseek/deepseek-v4-pro", "DeepSeek V4 Pro", True, False, False, 1048576, 393216, reasoning=OpenRouterReasoningSpec(("auto", "none", "high", "max"), ("xhigh", "high", "none"), False, None, "high", None, True, True, True, (("max", "xhigh"),))),
    "openai/gpt-5.6-terra": OpenRouterModelSpec("openai/gpt-5.6-terra", "OpenAI GPT-5.6 Terra", True, True, False, 1050000, 128000, temperature=False),
    "openai/gpt-5.6-sol": OpenRouterModelSpec("openai/gpt-5.6-sol", "OpenAI GPT-5.6 Sol", True, True, False, 1050000, 128000, temperature=False),
    "openai/gpt-5.6-luna-pro": OpenRouterModelSpec("openai/gpt-5.6-luna-pro", "OpenAI GPT-5.6 Luna Pro", True, True, False, 1050000, 128000, temperature=False),
    "google/gemini-3.7-flash": OpenRouterModelSpec("google/gemini-3.7-flash", "Google Gemini 3.7 Flash", True, True, True, 1048576, 65536),
    "google/gemini-3.8-flash": OpenRouterModelSpec("google/gemini-3.8-flash", "Google Gemini 3.8 Flash", True, True, True, 1048576, 65536),
    "google/gemini-3.1-pro-preview": OpenRouterModelSpec("google/gemini-3.1-pro-preview", "Google Gemini 3.1 Pro Preview", True, True, True, 1048576, 65536),
    "anthropic/claude-sonnet-4.6": OpenRouterModelSpec("anthropic/claude-sonnet-4.6", "Anthropic Claude Sonnet 4.6", True, True, False, 1000000, 128000),
    "anthropic/claude-opus-4.6": OpenRouterModelSpec("anthropic/claude-opus-4.6", "Anthropic Claude Opus 4.6", True, True, False, 1000000, 128000),
    "anthropic/claude-haiku-4.5": OpenRouterModelSpec("anthropic/claude-haiku-4.5", "Anthropic Claude Haiku 4.5", True, True, False, 200000, 64000),
    "x-ai/grok-4.7": OpenRouterModelSpec("x-ai/grok-4.7", "xAI Grok 4.7", True, True, False, 500000, 450000),
    "x-ai/grok-4.6": OpenRouterModelSpec("x-ai/grok-4.6", "xAI Grok 4.6", True, True, False, 500000, 450000),
    "deepseek/deepseek-v4.1-flash": OpenRouterModelSpec("deepseek/deepseek-v4.1-flash", "DeepSeek V4.1 Flash", True, True, False, 1048576, 943718, reasoning=OpenRouterReasoningSpec(("auto", "none", "low", "high", "max"), ("max", "high", "low", "none"), False, True, "high", None, True, True, True)),
    "~deepseek/deepseek-flash-latest": OpenRouterModelSpec("~deepseek/deepseek-flash-latest", "DeepSeek Flash Latest", True, True, False, 1048576, 943718, reasoning=OpenRouterReasoningSpec(("auto", "none", "low", "high", "max"), ("max", "high", "low", "none"), False, True, "high", None, True, True, True)),
    "~deepseek/deepseek-pro-latest": OpenRouterModelSpec("~deepseek/deepseek-pro-latest", "DeepSeek Pro Latest", True, False, False, 1048576, 943718, reasoning=OpenRouterReasoningSpec(("auto", "none", "low", "high", "max"), ("max", "high", "low", "none"), False, None, "high", None, True, True, True)),
    "qwen/qwen3-vl-235b-a22b-instruct": OpenRouterModelSpec("qwen/qwen3-vl-235b-a22b-instruct", "Qwen3 VL 235B Instruct", True, True, False, 262144, 32768),
    "qwen/qwen3.7-plus": OpenRouterModelSpec("qwen/qwen3.7-plus", "Qwen3.7 Plus", True, True, False, 1000000, 131072, reasoning=OpenRouterReasoningSpec(("auto", "none", "enabled"), None, False, True, None, None, True, True, True, supported_efforts_present=False)),
    "qwen/qwen3.8-27b": OpenRouterModelSpec("qwen/qwen3.8-27b", "Qwen3.8 27B", True, True, False, 1000000, 900000, reasoning=OpenRouterReasoningSpec(("auto", "none", "low", "medium", "max"), ("xhigh", "medium", "low", "none"), False, True, "xhigh", None, True, True, True, (("max", "xhigh"),))),
    "moonshotai/kimi-k2.6": OpenRouterModelSpec("moonshotai/kimi-k2.6", "Kimi K2.6", True, True, False, 262144, 235929),
    "mistralai/mistral-medium-3-5": OpenRouterModelSpec("mistralai/mistral-medium-3-5", "Mistral Medium 3.5", True, True, False, 262144, 209715),
}

OPENROUTER_MODELS = tuple(OPENROUTER_MODEL_SPECS)
OPENROUTER_VISION_MODELS = tuple(spec.model_id for spec in OPENROUTER_MODEL_SPECS.values() if spec.vision)
PERPLEXITY_MODES = ("fast", "low", "medium", "high", "xhigh")


@dataclass(frozen=True)
class OpenRouterRequestContract:
    model_id: str
    reasoning_mode: str
    required_parameters: tuple[str, ...]
    requires_parameter_routing: bool
    temperature_present: bool
    vision: bool
    max_output_tokens_present: bool


def openrouter_endpoint_is_active(endpoint: dict[str, Any]) -> bool:
    status = endpoint.get("status")
    return status in (0, "0", "active")


def openrouter_endpoint_supports_contract(endpoint: dict[str, Any], contract: OpenRouterRequestContract) -> bool:
    if not openrouter_endpoint_is_active(endpoint):
        return False
    if not contract.requires_parameter_routing:
        return True
    supported = {str(value) for value in endpoint.get("supported_parameters") or ()}
    return set(contract.required_parameters).issubset(supported)


def get_openrouter_model_spec(model: str | None) -> OpenRouterModelSpec | None:
    return OPENROUTER_MODEL_SPECS.get(str(model or "").strip())


def get_openrouter_reasoning_spec(model: str | None) -> OpenRouterReasoningSpec | None:
    spec = get_openrouter_model_spec(model)
    return spec.reasoning if spec else None


def openrouter_reasoning_modes(model: str | None) -> tuple[str, ...]:
    reasoning = get_openrouter_reasoning_spec(model)
    return reasoning.modes if reasoning else ()


def openrouter_required_parameters(
    model: str | None,
    reasoning_mode: str = "auto",
    *,
    temperature_present: bool = False,
    vision: bool = False,
    max_output_tokens_present: bool = True,
) -> OpenRouterRequestContract:
    model_id = str(model or "").strip()
    spec = get_openrouter_model_spec(model_id)
    if spec is None:
        raise ModelUnavailableError(f"Недоступная модель OpenRouter: {model_id or 'не указана'}")
    mode = str(reasoning_mode or "auto").strip().lower()
    reasoning = spec.reasoning
    if mode != "auto" and (reasoning is None or mode not in reasoning.modes):
        raise ModelUnavailableError(f"Режим reasoning '{mode}' не поддерживается моделью OpenRouter '{model_id}'.")
    if mode == "none" and reasoning.mandatory:
        raise ModelUnavailableError(f"Reasoning нельзя отключить для модели OpenRouter '{model_id}'.")
    required = []
    if max_output_tokens_present:
        required.append("max_tokens")
    if temperature_present:
        required.append("temperature")
    if mode != "auto":
        required.append("reasoning")
        effort_map = dict(reasoning.effort_map) if reasoning else {}
        if mode != "enabled" and (
            mode in effort_map
            or mode in (reasoning.supported_efforts or () if reasoning else ())
        ):
            required.append("reasoning_effort")
    return OpenRouterRequestContract(
        model_id=model_id,
        reasoning_mode=mode,
        required_parameters=tuple(sorted(set(required))),
        requires_parameter_routing=mode != "auto",
        temperature_present=temperature_present,
        vision=vision,
        max_output_tokens_present=max_output_tokens_present,
    )


def openrouter_request_contracts(model: str | None) -> tuple[OpenRouterRequestContract, ...]:
    spec = get_openrouter_model_spec(model)
    if spec is None:
        return ()
    modes = ("auto",) + tuple(mode for mode in (spec.reasoning.modes if spec.reasoning else ()) if mode != "auto")
    temperatures = (False, True) if spec.temperature else (False,)
    visions = (False, True) if spec.vision else (False,)
    contracts = []
    for mode in modes:
        for temperature_present in temperatures:
            for vision in visions:
                for max_output_tokens_present in (False, True):
                    contracts.append(
                        openrouter_required_parameters(
                            model,
                            mode,
                            temperature_present=temperature_present,
                            vision=vision,
                            max_output_tokens_present=max_output_tokens_present,
                        )
                    )
    return tuple(contracts)


def openrouter_reasoning_payload(model: str | None, reasoning_mode: str = "auto") -> dict[str, Any] | None:
    spec = get_openrouter_model_spec(model)
    reasoning = spec.reasoning if spec else None
    mode = str(reasoning_mode or "auto").strip().lower()
    if mode == "auto" or reasoning is None or mode not in reasoning.modes:
        return None
    if mode == "none" and reasoning.mandatory:
        return None
    if mode == "enabled":
        payload: dict[str, Any] = {"enabled": True}
    else:
        effort_map = dict(reasoning.effort_map)
        if mode in effort_map:
            payload = {"effort": effort_map[mode]}
        elif mode in (reasoning.supported_efforts or ()):
            payload = {"effort": mode}
        elif mode == "none" and "none" in (reasoning.supported_efforts or ()):
            payload = {"effort": "none"}
        elif mode == "none" and reasoning.can_disable:
            payload = {"enabled": False}
        else:
            return None
    if reasoning.exclude_supported and mode not in {"none"}:
        payload["exclude"] = True
    elif reasoning.exclude_supported and payload.get("effort") == "none":
        payload["exclude"] = True
    return payload

PERPLEXITY_STATIC_DIRECT_MODELS: tuple[str, ...] = (
    # Anthropic
    "anthropic/claude-sonnet-4-6",
    "anthropic/claude-sonnet-4-5",
    "anthropic/claude-haiku-4-5",
    "anthropic/claude-opus-4-6",
    "anthropic/claude-fable-5",
    # OpenAI
    "openai/gpt-5.6-sol",
    "openai/gpt-5.6-terra",
    "openai/gpt-5.6-luna",
    "openai/gpt-6.1-sol",
    "openai/gpt-6-sol",
    # Google
    "google/gemini-3.7-flash",
    "google/gemini-3.5-flash",
    "google/gemini-3.1-pro-preview",
    # xAI
    "xai/grok-4.20-reasoning",
    "xai/grok-4.7",
    "xai/grok-4.5",
    # Open / Partner models
    "perplexity/glm-5.3",
    "perplexity/kimi-k3",
    "perplexity/nemotron-3-ultra-550b-a55b",
    # Perplexity
    "perplexity/sonar",
)


@dataclass(frozen=True)
class PerplexityCatalogState:
    models: tuple[str, ...]
    source: str  # "live", "stale_live", "static_fallback"
    is_fresh: bool
    is_authoritative: bool
    fetched_at: float
    last_failure: dict[str, Any] | None = None


_current_perplexity_catalog_state: PerplexityCatalogState | None = None
_previous_generation_perplexity_models: tuple[str, ...] = ()
_previous_generation_created_at: float = 0.0
PERPLEXITY_CATALOG_TTL_SECONDS = 3600.0
PERPLEXITY_GENERATION_RETENTION_SECONDS = 300.0

_perplexity_monotonic_time_provider: Callable[[], float] = time.monotonic


def _get_perplexity_monotonic_time() -> float:
    return _perplexity_monotonic_time_provider()


def set_perplexity_monotonic_time_provider(provider: Callable[[], float] | None = None) -> None:
    global _perplexity_monotonic_time_provider
    _perplexity_monotonic_time_provider = provider if provider is not None else time.monotonic


def is_perplexity_preset(model: str | None) -> bool:
    """Return True if model is a recognized Perplexity preset."""
    normalized = (model or "").strip().lower()
    return normalized in PERPLEXITY_MODES


def get_perplexity_catalog_state() -> PerplexityCatalogState:
    """Return current synchronous in-memory catalog state with dynamic TTL freshness without network I/O."""
    global _current_perplexity_catalog_state
    now = _get_perplexity_monotonic_time()
    if _current_perplexity_catalog_state is None:
        return PerplexityCatalogState(
            models=PERPLEXITY_STATIC_DIRECT_MODELS,
            source="static_fallback",
            is_fresh=False,
            is_authoritative=False,
            fetched_at=0.0,
        )
    state = _current_perplexity_catalog_state
    if state.source in ("live", "stale_live"):
        is_fresh = (now - state.fetched_at) < PERPLEXITY_CATALOG_TTL_SECONDS
        is_authoritative = is_fresh
        effective_source = "live" if is_fresh else "stale_live"
        return PerplexityCatalogState(
            models=state.models,
            source=effective_source,
            is_fresh=is_fresh,
            is_authoritative=is_authoritative,
            fetched_at=state.fetched_at,
            last_failure=state.last_failure,
        )
    return state


def get_perplexity_selectable_models(
    *,
    include_presets: bool = True,
) -> tuple[str, ...]:
    """Return active selectable Perplexity models for visible UI and persistence."""
    state = get_perplexity_catalog_state()
    items: list[str] = []
    if include_presets:
        items.extend(PERPLEXITY_MODES)
    for m in state.models:
        if m not in items:
            items.append(m)
    return tuple(items)


def get_perplexity_callback_resolution_models(channel: str = "chat") -> tuple[str, ...]:
    """Return model candidates for decoding already-rendered Perplexity callbacks.

    Contains active models + unexpired previous generation models + static fallback models.
    These candidates are strictly used for callback decoding and are NEVER exposed as selectable models.
    """
    now = _get_perplexity_monotonic_time()
    items: list[str] = list(PERPLEXITY_MODES)
    state = get_perplexity_catalog_state()
    for m in state.models:
        if m not in items:
            items.append(m)
    global _previous_generation_perplexity_models, _previous_generation_created_at
    if (now - _previous_generation_created_at) < PERPLEXITY_GENERATION_RETENTION_SECONDS:
        for m in _previous_generation_perplexity_models:
            if m not in items:
                items.append(m)
    for m in PERPLEXITY_STATIC_DIRECT_MODELS:
        if m not in items:
            items.append(m)
    return tuple(items)


def get_callback_resolution_models(provider: str | None, channel: str = "chat") -> tuple[str, ...]:
    """Return model candidates for callback resolution (supports bounded retention)."""
    p_name = _canonical_provider_name(provider)
    channel_name = (channel or "chat").strip().lower()
    if p_name == PROVIDER_PERPLEXITY:
        return get_perplexity_callback_resolution_models(channel=channel_name)
    return get_selectable_models(p_name, channel=channel_name)


async def refresh_perplexity_catalog(
    timeout: float = 5.0,
    force: bool = False,
    http_client: Any | None = None,
) -> PerplexityCatalogState:
    """Async refresh of Perplexity catalog via GET /v1/models (no auth required)."""
    global _current_perplexity_catalog_state, _previous_generation_perplexity_models, _previous_generation_created_at
    now = _get_perplexity_monotonic_time()
    current = get_perplexity_catalog_state()
    if not force and current.source == "live" and current.is_fresh:
        return current

    endpoint = "https://api.perplexity.ai/v1/models"
    failure = None
    try:
        if http_client is not None:
            resp = await http_client.get(endpoint, timeout=timeout)
        else:
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                resp = await client.get(endpoint)
        try:
            data = resp.json()
        except (TypeError, ValueError):
            data = {}
        from provider_failures import parse_provider_failure
        failure = parse_provider_failure(
            "Perplexity",
            "catalog",
            getattr(resp, "status_code", None),
            data,
            getattr(resp, "headers", None) or {},
        )
        if failure is None and getattr(resp, "status_code", None) == 200:
            raw_list: list[Any] = []
            if isinstance(data, list):
                raw_list = data
            elif isinstance(data, dict):
                if isinstance(data.get("data"), list):
                    raw_list = data["data"]
                elif isinstance(data.get("models"), list):
                    raw_list = data["models"]
            parsed_models: list[str] = []
            for item in raw_list:
                model_id = ""
                if isinstance(item, str):
                    model_id = item.strip()
                elif isinstance(item, dict):
                    model_id = str(item.get("id") or item.get("name") or "").strip()
                if model_id and "/" in model_id and model_id not in parsed_models:
                    parsed_models.append(model_id)
            if parsed_models:
                parsed_models.sort()
                if current.models and current.models != tuple(parsed_models):
                    _previous_generation_perplexity_models = current.models
                    _previous_generation_created_at = now
                _current_perplexity_catalog_state = PerplexityCatalogState(
                    models=tuple(parsed_models),
                    source="live",
                    is_fresh=True,
                    is_authoritative=True,
                    fetched_at=now,
                    last_failure=None,
                )
                return _current_perplexity_catalog_state
        if failure is None:
            from provider_failures import parse_provider_failure
            failure = parse_provider_failure(
                "Perplexity",
                "catalog",
                getattr(resp, "status_code", None),
                {"error": {"code": "invalid_response", "message": "catalog contained no selectable models"}},
                getattr(resp, "headers", None) or {},
            )
    except Exception as exc:
        from provider_failures import normalize_exception
        failure = normalize_exception(exc, "Perplexity", "catalog")

    if failure is not None:
        logging.warning(
            "Perplexity catalog refresh failed classification=%s detail=%s request_id=%s",
            failure.classification,
            failure.detail_code,
            failure.request_id,
        )
        failure_diagnostics = failure.diagnostics()
    else:
        failure_diagnostics = None

    # Fallback on network or status failure
    if current.source in {"live", "stale_live"} and current.models:
        _current_perplexity_catalog_state = PerplexityCatalogState(
            models=current.models,
            source="stale_live",
            is_fresh=False,
            is_authoritative=False,
            fetched_at=current.fetched_at,
            last_failure=failure_diagnostics,
        )
    else:
        _current_perplexity_catalog_state = PerplexityCatalogState(
            models=PERPLEXITY_STATIC_DIRECT_MODELS,
            source="static_fallback",
            is_fresh=False,
            is_authoritative=False,
            fetched_at=0.0,
            last_failure=failure_diagnostics,
        )
    return _current_perplexity_catalog_state


def reset_perplexity_catalog_state_for_tests() -> None:
    """Reset catalog state, retention, and time provider for deterministic testing."""
    global _current_perplexity_catalog_state, _previous_generation_perplexity_models, _previous_generation_created_at
    _current_perplexity_catalog_state = None
    _previous_generation_perplexity_models = ()
    _previous_generation_created_at = 0.0
    set_perplexity_monotonic_time_provider(None)


def get_perplexity_model_label(model_id: str) -> str:
    """Format human-readable label for a Perplexity preset or model."""
    if is_perplexity_preset(model_id):
        info = PERPLEXITY_MODE_INFO.get(model_id)
        return info["name"] if info else model_id
    parts = model_id.split("/", 1)
    if len(parts) == 2:
        owner, name = parts
        return f"{name} ({owner.capitalize()})"
    return model_id

DEFAULT_VISION_MODEL = "gemini-3.7-flash"
DEFAULT_OPENAI_IMAGE_MODEL = "gpt-image-2"
DEFAULT_GEMINI_IMAGE_MODEL = "gemini-3.1-flash-image"
GEMINI_IMAGE_MODELS = (
    DEFAULT_GEMINI_IMAGE_MODEL,
    "gemini-3-pro-image",
)
DEFAULT_OPENAI_TRANSCRIPTION_MODEL = "gpt-transcribe"
OPENAI_TRANSCRIPTION_MODELS = (
    DEFAULT_OPENAI_TRANSCRIPTION_MODEL,
    "whisper-1",
)
DEPRECATED_TRANSCRIPTION_MODELS: dict[str, str] = {
    "whisper-1": "2027-02-26",
}
DEFAULT_KIE_TRANSCRIPTION_MODEL = "elevenlabs/speech-to-text"


# ==========================================
# 2. MODEL STATUS TAXONOMY
# ==========================================

# Models permanently shut down by providers. MUST NEVER be transmitted over HTTP.
RETIRED_UPSTREAM_MODELS = frozenset({
    "gemini-2.0-flash",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.5-flash-preview-05-20",
    "gemini-2.5-pro-preview-05-06",
    "claude-opus-4-1-20250805",
    "claude-3-haiku-20240307",
    "imagen-4.0-generate-001",
    "gemini-3-pro-image-preview",
})

# Models decommissioned from active UI selection by product policy and migrated in DB.
APP_DISABLED_OR_MIGRATED_MODELS = frozenset({
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4-turbo",
    "gpt-3.5-turbo",
    "gpt-4.1",
    "claude-sonnet-4-5-20250929",
    "gpt-image-1.5",
})


# ==========================================
# 3. SELECTABLE CATALOGS (SINGLE SOURCE OF TRUTH)
# ==========================================

# Active primary chat models offered in Telegram and MAX admin settings
SELECTABLE_CHAT_MODELS: dict[str, tuple[str, ...]] = {
    PROVIDER_GEMINI: (
        "gemini-3.7-flash",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
    ),
    PROVIDER_CLAUDE: (
        "claude-sonnet-5",
        "claude-opus-5",
        "claude-haiku-4-5-20251001",
    ),
    PROVIDER_OPENAI: (
        "gpt-5.6-terra",
        "gpt-5.6-sol",
        "gpt-5.6-luna",
    ),
    PROVIDER_DEEPSEEK: DEEPSEEK_MODELS,
    PROVIDER_KIE: (
        "gemini-3-flash",
        "gemini-2.5-flash",
        "claude-haiku-4-5",
        "grok-4-3",
        "gemini-3-7-flash",
        "gpt-5-6-luna",
    ),
    PROVIDER_OPENROUTER: OPENROUTER_MODELS,
    PROVIDER_PERPLEXITY: PERPLEXITY_MODES,
}

# Active fallback models offered in Telegram and MAX admin settings
SELECTABLE_FALLBACK_MODELS: dict[str, tuple[str, ...]] = {
    PROVIDER_GEMINI: (
        "gemini-3.7-flash",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
    ),
    PROVIDER_CLAUDE: (
        "claude-sonnet-5",
        "claude-opus-5",
        "claude-haiku-4-5-20251001",
    ),
    PROVIDER_OPENAI: (
        "gpt-5.6-terra",
        "gpt-5.6-sol",
        "gpt-5.6-luna",
    ),
    PROVIDER_DEEPSEEK: DEEPSEEK_MODELS,
    PROVIDER_KIE: (
        "gemini-3-flash",
        "gemini-2.5-flash",
        "claude-haiku-4-5",
        "grok-4-3",
        "gemini-3-7-flash",
        "gpt-5-6-luna",
    ),
    PROVIDER_OPENROUTER: OPENROUTER_MODELS,
    PROVIDER_PERPLEXITY: PERPLEXITY_MODES,
}

# Active vision models offered in Telegram and MAX admin settings
SELECTABLE_VISION_MODELS: dict[str, tuple[str, ...]] = {
    PROVIDER_GEMINI: (
        "gemini-3.7-flash",
        "gemini-2.5-pro",
        "gemini-2.5-flash",
    ),
    PROVIDER_CLAUDE: (
        "claude-sonnet-5",
        "claude-opus-5",
        "claude-haiku-4-5-20251001",
    ),
    PROVIDER_OPENAI: (
        "gpt-5.6-terra",
        "gpt-5.6-sol",
        "gpt-5.6-luna",
    ),
    PROVIDER_KIE: (
        "gemini-2.5-flash",
        "gemini-3-flash",
    ),
    PROVIDER_OPENROUTER: OPENROUTER_VISION_MODELS,
    PROVIDER_DEEPSEEK: ("deepseek-flash",),
}

# Active direct Gemini and KIE text-to-image models.
SELECTABLE_IMAGE_GEN_MODELS: dict[str, tuple[str, ...]] = {
    PROVIDER_GEMINI: GEMINI_IMAGE_MODELS,
    PROVIDER_OPENAI: (
        DEFAULT_OPENAI_IMAGE_MODEL,
    ),
    PROVIDER_KIE: (
        "seedream/4.5-text-to-image",
        "bytedance/seedream-v4-text-to-image",
        "google/imagen4-fast",
        "google/imagen4-ultra",
    ),
}

# Active direct Gemini and KIE image edit models.
SELECTABLE_IMAGE_EDIT_MODELS: dict[str, tuple[str, ...]] = {
    PROVIDER_GEMINI: GEMINI_IMAGE_MODELS,
    PROVIDER_KIE: (
        "seedream/4.5-edit",
        "bytedance/seedream-v4-edit",
        "google/nano-banana-edit",
    ),
}

# Active audio transcription models
SELECTABLE_TRANSCRIPTION_MODELS: dict[str, tuple[str, ...]] = {
    PROVIDER_OPENAI: OPENAI_TRANSCRIPTION_MODELS,
    PROVIDER_GEMINI: (
        "gemini-3.7-flash",
    ),
    PROVIDER_KIE: (
        DEFAULT_KIE_TRANSCRIPTION_MODEL,
    ),
    PROVIDER_DEEPGRAM: DEEPGRAM_TRANSCRIPTION_MODELS,
}

CAPABILITY_PROVIDERS: dict[str, tuple[str, ...]] = {
    "chat": tuple(SELECTABLE_CHAT_MODELS),
    "fallback": tuple(SELECTABLE_FALLBACK_MODELS),
    "transcription": tuple(SELECTABLE_TRANSCRIPTION_MODELS),
    "transcription_fallback": tuple(SELECTABLE_TRANSCRIPTION_MODELS),
    "vision": tuple(SELECTABLE_VISION_MODELS),
    "vision_fallback": tuple(SELECTABLE_VISION_MODELS),
    "image_gen": tuple(SELECTABLE_IMAGE_GEN_MODELS),
    "image_generation": tuple(SELECTABLE_IMAGE_GEN_MODELS),
    "image_edit": tuple(SELECTABLE_IMAGE_EDIT_MODELS),
}


def get_capability_providers(channel: str) -> tuple[str, ...]:
    return tuple(CAPABILITY_PROVIDERS.get((channel or "").strip().lower(), ()))


# ==========================================
# 4. KIE PROTOCOL SPECS & HELPERS
# ==========================================

@dataclass(frozen=True)
class KIEChatModelSpec:
    model_id: str
    protocol: str
    endpoint_path: str
    stream: bool = False


KIE_CHAT_PROTOCOL_OPENAI = "openai_chat"
KIE_CHAT_PROTOCOL_ANTHROPIC = "anthropic_messages"
KIE_CHAT_PROTOCOL_RESPONSES = "responses"
KIE_CHAT_PROTOCOL_GEMINI = "gemini_native"

KIE_CHAT_MODELS = SELECTABLE_CHAT_MODELS[PROVIDER_KIE]

KIE_CHAT_MODEL_SPECS = {
    "gemini-3-flash": KIEChatModelSpec(
        "gemini-3-flash",
        KIE_CHAT_PROTOCOL_OPENAI,
        "/{model}/v1/chat/completions",
    ),
    "gemini-2.5-flash": KIEChatModelSpec(
        "gemini-2.5-flash",
        KIE_CHAT_PROTOCOL_OPENAI,
        "/{model}/v1/chat/completions",
    ),
    "claude-haiku-4-5": KIEChatModelSpec(
        "claude-haiku-4-5",
        KIE_CHAT_PROTOCOL_ANTHROPIC,
        "/claude/v1/messages",
    ),
    "grok-4-3": KIEChatModelSpec(
        "grok-4-3",
        KIE_CHAT_PROTOCOL_RESPONSES,
        "/grok/v1/responses",
        stream=True,
    ),
    "gemini-3-7-flash": KIEChatModelSpec(
        "gemini-3-7-flash",
        KIE_CHAT_PROTOCOL_GEMINI,
        "/gemini/v1/models/{model}:streamGenerateContent",
        stream=True,
    ),
    "gpt-5-6-luna": KIEChatModelSpec(
        "gpt-5-6-luna",
        KIE_CHAT_PROTOCOL_RESPONSES,
        "/codex/v1/responses",
    ),
}


def get_kie_chat_model_spec(model: str | None) -> KIEChatModelSpec:
    """Return the documented KIE protocol, retaining the legacy route for custom IDs."""
    normalized = (model or "").strip()
    spec = KIE_CHAT_MODEL_SPECS.get(normalized)
    if spec:
        return spec
    return KIEChatModelSpec(
        normalized,
        KIE_CHAT_PROTOCOL_OPENAI,
        "/{model}/v1/chat/completions",
    )


# ==========================================
# 5. SHARED AVAILABILITY & NORMALIZATION LOGIC
# ==========================================

def _canonical_provider_name(provider: str | None) -> str:
    p = (provider or "").strip()
    for canonical in (*ALL_PROVIDERS, *ALL_TRANSCRIPTION_PROVIDERS):
        if p.lower() == canonical.lower():
            return canonical
    return p


def is_retired_model(model: str | None) -> bool:
    """Return True if the model is known to be permanently shut down upstream."""
    if not model:
        return False
    normalized = model.strip()
    return normalized in RETIRED_UPSTREAM_MODELS


def canonical_provider_name(provider: str | None) -> str:
    """Return the canonical provider identifier used by the catalogs."""
    return _canonical_provider_name(provider)


class ModelUnavailableError(Exception):
    """Raised when a model is retired or unsupported for its capability."""
    pass


_SELECTABLE_MODEL_CATALOGS = {
    "chat": SELECTABLE_CHAT_MODELS,
    "fallback": SELECTABLE_FALLBACK_MODELS,
    "vision": SELECTABLE_VISION_MODELS,
    "vision_fallback": SELECTABLE_VISION_MODELS,
    "image_gen": SELECTABLE_IMAGE_GEN_MODELS,
    "image_generation": SELECTABLE_IMAGE_GEN_MODELS,
    "image_edit": SELECTABLE_IMAGE_EDIT_MODELS,
    "transcription": SELECTABLE_TRANSCRIPTION_MODELS,
    "transcription_fallback": SELECTABLE_TRANSCRIPTION_MODELS,
}

_CAPABILITY_CHANNELS = frozenset({
    "vision",
    "vision_fallback",
    "image_gen",
    "image_generation",
    "image_edit",
    "transcription",
    "transcription_fallback",
})

TELEGRAM_MODEL_CALLBACK_PREFIX = "ai_m_"
TELEGRAM_CALLBACK_DATA_LIMIT = 64

_TELEGRAM_MODEL_CALLBACK_CHANNEL_CODES = {
    "chat": "c",
    "fallback": "f",
    "vision": "v",
    "vision_fallback": "w",
    "image_gen": "g",
    "image_edit": "e",
    "transcription": "t",
    "transcription_fallback": "u",
}
_TELEGRAM_MODEL_CALLBACK_CHANNELS = {
    code: channel for channel, code in _TELEGRAM_MODEL_CALLBACK_CHANNEL_CODES.items()
}
_TELEGRAM_MODEL_CALLBACK_TOKEN_RE = re.compile(r"^ai_m_[a-z]_([0-9a-f]{32})$")


def _normalize_model_channel(channel: str | None) -> str:
    channel_name = (channel or "chat").strip().lower()
    if channel_name == "image_generation":
        channel_name = "image_gen"
    return channel_name


def _telegram_model_callback_digest(channel: str, provider: str, model: str) -> str:
    value = f"{channel}\0{provider}\0{model}".encode("utf-8")
    return sha256(value).hexdigest()[:32]


def build_telegram_model_callback_data(provider: str, channel: str, model: str) -> str:
    """Build a compact callback resolved against the current model catalog."""
    channel_name = _normalize_model_channel(channel)
    channel_code = _TELEGRAM_MODEL_CALLBACK_CHANNEL_CODES.get(channel_name)
    if channel_code is None:
        raise ModelUnavailableError(f"Канал '{channel}' не поддерживается для callback модели.")

    normalized_model = validate_model_selection(provider, model, channel=channel_name)
    canonical_provider = canonical_provider_name(provider)
    callback_data = (
        f"{TELEGRAM_MODEL_CALLBACK_PREFIX}{channel_code}_"
        f"{_telegram_model_callback_digest(channel_name, canonical_provider, normalized_model)}"
    )
    if len(callback_data.encode("utf-8")) > TELEGRAM_CALLBACK_DATA_LIMIT:
        raise ModelUnavailableError("Сформирован слишком длинный callback модели.")
    return callback_data


def resolve_telegram_model_callback(callback_data: str | None) -> tuple[str, str, str] | None:
    """Resolve a compact callback only if its tuple is active in the current catalog."""
    match = _TELEGRAM_MODEL_CALLBACK_TOKEN_RE.fullmatch(callback_data or "")
    if not match:
        return None

    channel_code = (callback_data or "").split("_")[2]
    channel = _TELEGRAM_MODEL_CALLBACK_CHANNELS.get(channel_code)
    if channel is None:
        return None
    digest = match.group(1)

    for provider in (*ALL_PROVIDERS, PROVIDER_DEEPGRAM):
        for model in get_callback_resolution_models(provider, channel=channel):
            expected = _telegram_model_callback_digest(channel, provider, model)
            if compare_digest(digest, expected):
                return provider, channel, model
    return None


REASONING_CALLBACK_PREFIX = "r_"
REASONING_CALLBACK_TOKEN_RE = re.compile(r"^r_([0-9a-f]{32})$")
DIRECT_DEEPSEEK_REASONING_MODES = ("auto", "none", "low", "high", "max")
LEGACY_REASONING_CALLBACK_VALUES = frozenset({
    "auto",
    "none",
    "enabled",
    "low",
    "medium",
    "high",
    "max",
})


def _reasoning_callback_digest(provider: str, model: str, value: str) -> str:
    return sha256(f"reasoning\0{provider}\0{model}\0{value}".encode("utf-8")).hexdigest()[:32]


def reasoning_callback_modes(provider: str | None, model: str | None) -> tuple[str, ...]:
    normalized_provider = canonical_provider_name(provider)
    if normalized_provider == PROVIDER_OPENROUTER:
        return openrouter_reasoning_modes(model)
    if normalized_provider == PROVIDER_DEEPSEEK:
        return DIRECT_DEEPSEEK_REASONING_MODES
    return ()


def build_reasoning_callback_token(provider: str, model: str, value: str) -> str:
    normalized_provider = canonical_provider_name(provider)
    normalized_model = validate_model_selection(normalized_provider, model, channel="chat")
    normalized_value = str(value or "").strip().lower()
    if normalized_value not in reasoning_callback_modes(normalized_provider, normalized_model):
        raise ModelUnavailableError("Недопустимый режим reasoning для выбранной модели.")
    token = f"{REASONING_CALLBACK_PREFIX}{_reasoning_callback_digest(normalized_provider, normalized_model, normalized_value)}"
    if len(token.encode("utf-8")) > TELEGRAM_CALLBACK_DATA_LIMIT:
        raise ModelUnavailableError("Сформирован слишком длинный callback reasoning.")
    return token


def resolve_reasoning_callback_token(token: str | None) -> tuple[str, str, str] | None:
    match = REASONING_CALLBACK_TOKEN_RE.fullmatch(token or "")
    if not match:
        return None
    digest = match.group(1)
    for provider in (PROVIDER_DEEPSEEK, PROVIDER_OPENROUTER):
        for model in get_callback_resolution_models(provider, channel="chat"):
            for value in reasoning_callback_modes(provider, model):
                expected = _reasoning_callback_digest(provider, model, value)
                if compare_digest(digest, expected):
                    return provider, model, value
    return None


def is_reasoning_callback_payload(payload: str | None) -> bool:
    return str(payload or "").startswith(REASONING_CALLBACK_PREFIX)


def parse_legacy_reasoning_callback(payload: str | None) -> tuple[str, str] | None:
    if is_reasoning_callback_payload(payload):
        return None
    provider_raw, separator, value = str(payload or "").rpartition("_")
    if not separator or value not in LEGACY_REASONING_CALLBACK_VALUES:
        return None
    provider = canonical_provider_name(provider_raw)
    if provider not in {PROVIDER_DEEPSEEK, PROVIDER_OPENROUTER}:
        return None
    if provider == PROVIDER_DEEPSEEK and value not in DIRECT_DEEPSEEK_REASONING_MODES:
        return None
    return provider, value


def parse_legacy_reasoning_provider_callback(payload: str | None) -> str | None:
    if is_reasoning_callback_payload(payload):
        return None
    provider = canonical_provider_name(payload)
    if provider not in {PROVIDER_DEEPSEEK, PROVIDER_OPENROUTER}:
        return None
    return provider


def ensure_model_available(provider: str | None, model: str | None, channel: str = "chat") -> None:
    """Validate a provider/model/channel tuple before persistence or HTTP."""
    p_name = canonical_provider_name(provider)
    channel_name = (channel or "chat").strip().lower()
    normalized = normalize_model_for_provider(p_name, model)

    if p_name not in (*ALL_PROVIDERS, *ALL_TRANSCRIPTION_PROVIDERS):
        raise ModelUnavailableError(
            f"Провайдер '{provider or 'AI'}' не поддерживается. "
            "Выберите провайдера из доступных настроек."
        )

    if channel_name not in _SELECTABLE_MODEL_CATALOGS:
        raise ModelUnavailableError(
            f"Канал '{channel_name}' не поддерживается для выбора модели."
        )

    if not normalized:
        raise ModelUnavailableError(
            f"Для провайдера '{p_name}' не задана модель для канала '{channel_name}'. "
            "Выберите актуальную модель в настройках."
        )

    if is_retired_model(normalized):
        raise ModelUnavailableError(
            f"Модель '{normalized}' ({p_name}) отключена провайдером. "
            f"Пожалуйста, выберите актуальную модель в настройках."
        )

    if normalized in APP_DISABLED_OR_MIGRATED_MODELS:
        raise ModelUnavailableError(
            f"Модель '{normalized}' ({p_name}) отключена в приложении. "
            "Пожалуйста, выберите актуальную модель в настройках."
        )

    if p_name == PROVIDER_PERPLEXITY:
        if is_perplexity_preset(normalized):
            return
        catalog_state = get_perplexity_catalog_state()
        if catalog_state.is_authoritative:
            if normalized not in catalog_state.models:
                raise ModelUnavailableError(
                    f"Модель '{normalized}' ({p_name}) отключена провайдером. "
                    "Пожалуйста, выберите актуальную модель в настройках."
                )
        else:
            if "/" not in normalized:
                raise ModelUnavailableError(
                    f"Модель '{normalized}' не поддерживается провайдером '{p_name}' "
                    f"для канала '{channel_name}'. Выберите актуальную модель в настройках."
                )
        return

    selectable = get_selectable_models(p_name, channel=channel_name)
    if not selectable:
        raise ModelUnavailableError(
            f"Для провайдера '{p_name}' нет доступной модели для канала '{channel_name}'. "
            "Выберите провайдера с поддержкой этой возможности."
        )
    if normalized not in selectable:
        raise ModelUnavailableError(
            f"Модель '{normalized}' не поддерживается провайдером '{p_name}' "
            f"для канала '{channel_name}'. Выберите актуальную модель в настройках."
        )


# Models that omit sampling parameters (temperature, top_p, top_k)
CLAUDE_OMIT_SAMPLING_MODELS = frozenset({
    "claude-sonnet-5",
    "claude-opus-5",
})


def should_omit_claude_sampling(model: str | None) -> bool:
    """Return True if the Claude model does not accept non-default temperature/sampling parameters."""
    normalized = (model or "").strip()
    return normalized in CLAUDE_OMIT_SAMPLING_MODELS


def normalize_deepseek_model(model: str | None) -> str:
    """Normalize local legacy DeepSeek aliases to the default active model."""
    normalized = (model or "").strip()
    if not normalized or normalized in DEEPSEEK_LEGACY_MODELS:
        return DEEPSEEK_DEFAULT_MODEL
    return normalized


def normalize_model_for_provider(provider: str | None, model: str | None) -> str:
    """Normalize local compatibility aliases before catalog validation."""
    normalized = (model or "").strip()
    if canonical_provider_name(provider) == PROVIDER_DEEPSEEK:
        return normalize_deepseek_model(normalized)
    return normalized


def validate_model_selection(provider: str | None, model: str | None, channel: str = "chat") -> str:
    """Validate and return the canonical model for an admin/runtime selection."""
    normalized = normalize_model_for_provider(provider, model)
    ensure_model_available(provider, normalized, channel=channel)
    return normalized


def get_selectable_models(provider: str | None, channel: str = "chat") -> tuple[str, ...]:
    """Return the tuple of active selectable models for a provider and channel."""
    p_name = _canonical_provider_name(provider)
    channel_name = (channel or "chat").strip().lower()
    if p_name == PROVIDER_PERPLEXITY:
        return get_perplexity_selectable_models(include_presets=True)
    catalog = _SELECTABLE_MODEL_CATALOGS.get(channel_name, SELECTABLE_CHAT_MODELS)
    return catalog.get(p_name, ())


def get_default_model(provider: str | None, channel: str = "chat") -> str:
    """Return the active default model for a provider and channel."""
    p_name = _canonical_provider_name(provider)
    channel_name = (channel or "chat").strip().lower()
    if channel_name in _CAPABILITY_CHANNELS:
        selectable = get_selectable_models(p_name, channel=channel_name)
        if not selectable:
            raise ModelUnavailableError(
                f"Для провайдера '{p_name or provider or 'AI'}' нет доступной модели "
                f"для канала '{channel_name}'. Выберите провайдера с поддержкой этой возможности."
            )
        return selectable[0]
    return PROVIDER_DEFAULT_MODELS.get(p_name, "gemini-3.7-flash")


def get_chat_output_token_limit(provider: str | None, model: str | None, reasoning_effort: str | None = None) -> int:
    p_name = canonical_provider_name(provider)
    normalized_model = (model or "").strip()
    if p_name == PROVIDER_DEEPSEEK:
        return DEEPSEEK_REASONING_MAX_TOKENS
    if p_name == PROVIDER_OPENAI:
        return OPENAI_CHAT_MAX_TOKENS
    if p_name == PROVIDER_CLAUDE:
        if normalized_model in CLAUDE_MODEL_MAX_TOKENS:
            return CLAUDE_MODEL_MAX_TOKENS[normalized_model]
        if normalized_model.lower().startswith(("claude-haiku-4-5", "claude-haiku-4.5")):
            return CLAUDE_HAIKU_4_5_MAX_TOKENS
        return CLAUDE_CHAT_MAX_TOKENS
    if p_name == PROVIDER_GEMINI:
        return GEMINI_CHAT_MAX_TOKENS
    if p_name == PROVIDER_KIE:
        if normalized_model in KIE_CHAT_MODEL_MAX_TOKENS:
            return KIE_CHAT_MODEL_MAX_TOKENS[normalized_model]
        return KIE_CHAT_MAX_TOKENS
    if p_name == PROVIDER_OPENROUTER:
        spec = OPENROUTER_MODEL_SPECS.get(normalized_model)
        return spec.output_limit if spec else max(spec.output_limit for spec in OPENROUTER_MODEL_SPECS.values())
    if p_name == PROVIDER_PERPLEXITY:
        if is_perplexity_preset(normalized_model):
            return PERPLEXITY_MODE_OUTPUT_LIMITS.get(normalized_model, PERPLEXITY_CHAT_MAX_TOKENS)
        if normalized_model.startswith("anthropic/"):
            anthropic_slug = normalized_model.split("/", 1)[1].lower()
            if anthropic_slug.startswith(("claude-haiku-4-5", "claude-haiku-4.5")):
                return CLAUDE_HAIKU_4_5_MAX_TOKENS
        return PERPLEXITY_CHAT_MAX_TOKENS
    return 4096


def effective_chat_output_tokens(
    provider: str | None,
    model: str | None,
    configured_value: int | None,
    reasoning_effort: str | None = None,
) -> int:
    limit = get_chat_output_token_limit(provider, model, reasoning_effort)
    try:
        value = int(configured_value) if configured_value is not None else None
    except (TypeError, ValueError):
        value = None
    if value is None or value < 1 or value > limit:
        return limit
    return value


def validate_chat_output_tokens(
    provider: str | None,
    model: str | None,
    value: int | str | None,
    reasoning_effort: str | None = None,
) -> int | None:
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Введите целое число токенов.") from exc
    if parsed < 1:
        raise ValueError("Минимальное значение — 1 токен.")
    limit = get_chat_output_token_limit(provider, model, reasoning_effort)
    if parsed > limit:
        raise ValueError(f"Для выбранной модели максимальное значение — {limit} токенов.")
    return parsed


# ==========================================
# 7. DEEPSEEK RESPONSE INSPECTION & DIAGNOSTICS
# ==========================================

@dataclass(frozen=True)
class DeepSeekDiagnostics:
    provider: str
    model: str
    platform: str
    finish_reason: str | None
    visible_content_present: bool
    visible_content_length: int
    reasoning_content_present: bool
    reasoning_content_length: int
    output_budget_exhausted: bool


def inspect_deepseek_response(
    response: Any,
    *,
    model: str,
    platform: str,
) -> tuple[str | None, DeepSeekDiagnostics]:
    """Safely inspect DeepSeek chat completion response and extract metadata.

    The raw reasoning string is only inspected transiently to derive presence
    and length. It is NEVER retained in diagnostics or returned to callers.
    """
    effective_model = str(model or DEEPSEEK_DEFAULT_MODEL)

    if response is None:
        return None, DeepSeekDiagnostics(
            provider="Deepseek",
            model=effective_model,
            platform=platform,
            finish_reason=None,
            visible_content_present=False,
            visible_content_length=0,
            reasoning_content_present=False,
            reasoning_content_length=0,
            output_budget_exhausted=False,
        )

    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")

    if not choices:
        return None, DeepSeekDiagnostics(
            provider="Deepseek",
            model=effective_model,
            platform=platform,
            finish_reason=None,
            visible_content_present=False,
            visible_content_length=0,
            reasoning_content_present=False,
            reasoning_content_length=0,
            output_budget_exhausted=False,
        )

    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    if finish_reason is None and isinstance(choice, dict):
        finish_reason = choice.get("finish_reason")
    finish_reason_str = str(finish_reason).strip() if finish_reason is not None else None

    message = getattr(choice, "message", None)
    if message is None and isinstance(choice, dict):
        message = choice.get("message")

    content: Any = None
    reasoning_content: Any = None

    if message is not None:
        if isinstance(message, dict):
            content = message.get("content")
            reasoning_content = message.get("reasoning_content")
        else:
            content = getattr(message, "content", None)
            reasoning_content = getattr(message, "reasoning_content", None)
            if reasoning_content is None:
                model_extra = getattr(message, "model_extra", None)
                if isinstance(model_extra, dict):
                    reasoning_content = model_extra.get("reasoning_content")
            if reasoning_content is None:
                pydantic_extra = getattr(message, "__pydantic_extra__", None)
                if isinstance(pydantic_extra, dict):
                    reasoning_content = pydantic_extra.get("reasoning_content")

    visible_str = content if isinstance(content, str) else ""
    visible_present = bool(visible_str and visible_str.strip())
    visible_len = len(visible_str)

    reasoning_str = reasoning_content if isinstance(reasoning_content, str) else ""
    reasoning_present = bool(reasoning_str and reasoning_str.strip())
    reasoning_len = len(reasoning_str)

    # Security invariant: reasoning string is never preserved
    del reasoning_content
    del reasoning_str

    output_exhausted = (finish_reason_str.lower() == "length") if finish_reason_str else False

    diagnostics = DeepSeekDiagnostics(
        provider="Deepseek",
        model=effective_model,
        platform=platform,
        finish_reason=finish_reason_str,
        visible_content_present=visible_present,
        visible_content_length=visible_len,
        reasoning_content_present=reasoning_present,
        reasoning_content_length=reasoning_len,
        output_budget_exhausted=output_exhausted,
    )

    clean_content = visible_str if visible_present else None
    return clean_content, diagnostics


# ==========================================
# 8. VISION TOKEN BUDGETS (SINGLE SOURCE OF TRUTH)
# ==========================================

KIE_VISION_INITIAL_MAX_TOKENS: int = KIE_CHAT_MAX_TOKENS
DIRECT_VISION_MAX_TOKENS: int = OPENAI_CHAT_MAX_TOKENS


def get_provider_vision_max_tokens(provider: str | None, model: str | None = None) -> int:
    """Return max token budget for vision requests by provider and model."""
    p_name = canonical_provider_name(provider)
    if p_name == PROVIDER_KIE:
        return get_chat_output_token_limit(PROVIDER_KIE, model)
    if p_name in (PROVIDER_OPENAI, PROVIDER_CLAUDE, PROVIDER_GEMINI, PROVIDER_DEEPSEEK):
        return get_chat_output_token_limit(p_name, model)
    if p_name == PROVIDER_OPENROUTER:
        spec = OPENROUTER_MODEL_SPECS.get((model or "").strip())
        if not spec or not spec.vision:
            raise ValueError(f"Модель OpenRouter '{model}' не поддерживает vision")
        return spec.output_limit
    raise ValueError(f"Unknown or unsupported vision provider: {provider}")
