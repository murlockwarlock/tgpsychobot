from __future__ import annotations

import html
from pathlib import Path

from ..api import MaxApiClient
from ..keyboards import (
    admin_ai_model_selection_keyboard,
    admin_ai_perplexity_category_keyboard,
    admin_ai_perplexity_presets_keyboard,
    admin_ai_perplexity_models_keyboard,
    admin_ai_settings_keyboard,
    admin_ai_vision_models_keyboard,
    callback_button,
    inline_keyboard,
)
from ..legacy import AIConfig, AIModelSettings, async_session_maker
from ..storage import StateStore
from memory_mode import MEMORY_MODE_RESET, get_metadata_reset_mode, memory_mode_label, metadata_reset_mode_label, next_memory_mode, normalize_memory_mode
from provider_models import (
    build_reasoning_callback_token,
    PROVIDER_CLAUDE,
    PROVIDER_DEEPSEEK,
    PROVIDER_GEMINI,
    PROVIDER_KIE,
    PROVIDER_OPENAI,
    PROVIDER_OPENROUTER,
    PROVIDER_PERPLEXITY,
    PROVIDER_DEEPGRAM,
    PERPLEXITY_MODES,
    PERPLEXITY_MODE_INFO,
    ModelUnavailableError,
    canonical_provider_name,
    get_chat_output_token_limit,
    get_default_model,
    get_capability_providers,
    get_perplexity_catalog_state,
    get_selectable_models,
    refresh_perplexity_catalog,
    validate_model_selection,
)
from ai_model_settings import (
    MIN_AI_TIMEOUT_SECONDS,
    format_timeout_seconds,
    get_generation_capabilities,
    get_or_create_model_settings,
    normalize_model_scope,
    resolve_fallback_timeout,
    resolve_model_settings,
    resolve_primary_timeout,
    validate_model_setting,
    REASONING_AUTO,
    REASONING_NONE,
    REASONING_ENABLED,
    REASONING_LOW,
    REASONING_MEDIUM,
    REASONING_HIGH,
    REASONING_MAX,
)
from audio_transcription import (
    AUDIO_FALLBACK_SKIP_NOTE,
    AUDIO_STRICT_LIMIT_RULE,
    MIN_VOICE_DURATION_LIMIT_SEC,  # noqa: F401 (re-exported for max_messenger_bot.app)
    TRANSCRIPTION_MODEL_INFO,
    apply_transcription_model_to_config,
    format_audio_limit_prompt_html,
    format_audio_limits_line,
    format_audio_models_hint_html,
    format_audio_providers_hint_html,
    format_duration_sec_and_min,
    format_transcription_fallback_summary,
    format_transcription_summary,
    get_transcription_fallback_warnings,
    get_transcription_warnings,
    normalize_transcription_provider,
    resolve_configured_transcription_model,
    resolve_transcription_duration_limit,
    select_or_default_transcription_model,
)

FALLBACK_PROVIDERS = list(get_capability_providers("fallback"))

ADMIN_AI_INPUT_STATES = frozenset({
    "admin_ai_set_key",
    "admin_ai_set_context_first",
    "admin_ai_set_context_recent",
    "admin_ai_set_audio_limit",
    "admin_ai_set_primary_timeout",
    "admin_ai_set_fallback_timeout",
    "admin_ai_set_temperature",
    "admin_ai_model_max_tokens",
    "admin_ai_model_temperature",
    "admin_ai_set_system_prompt",
    "admin_ai_set_global_prompt_appendix",
    "admin_ai_set_kie_threshold",
})


async def clear_pending_input_state(states: StateStore | None, user_id: int) -> None:
    """Clear any pending admin AI text-input state without disturbing unrelated states."""
    if states is None or not hasattr(states, "get") or not hasattr(states, "clear"):
        return
    snapshot = await states.get(user_id)
    if snapshot and snapshot.state in ADMIN_AI_INPUT_STATES:
        await states.clear(user_id)

KEY_FIELDS = {
    "Deepseek": "deepseek_api_key",
    "Claude": "claude_api_key",
    "Gemini": "gemini_api_key",
    "OpenAI": "openai_api_key",
    "KIE": "kie_api_key",
    "OpenRouter": "openrouter_api_key",
    "Perplexity": "perplexity_api_key",
    "Deepgram": "deepgram_api_key",
}

MODEL_FIELDS = {
    "Deepseek": "deepseek_model",
    "Claude": "claude_model",
    "Gemini": "gemini_model",
    "OpenAI": "openai_model",
    "KIE": "kie_model",
    "OpenRouter": "openrouter_model",
    "Perplexity": "perplexity_model",
    "Deepgram": "deepgram_model",
}

KIE_EXTRA_FIELDS = {
    "kie_base_url": "KIE Base URL",
    "kie_upload_base_url": "KIE Upload URL",
    "kie_transcription_model": "KIE Transcription Model",
}


def _mask(value: str | None) -> str:
    if not value:
        return "Не задан"
    if len(value) <= 8:
        return "••••"
    return f"{value[:4]}...{value[-4:]}"


def _provider_model(provider: str | None, model: str | None) -> str:
    provider_label = provider or "нет"
    model_label = model or "нет"
    return f"{provider_label}/{model_label}"


def _transcription_model(config: AIConfig, provider: str | None) -> str:
    return resolve_configured_transcription_model(config, provider) or "не выбрана"


def _split_provider_model_payload(payload: str) -> tuple[str | None, str]:
    """Parse provider-bound callbacks while retaining validated legacy support."""
    provider, separator, model = (payload or "").partition("_")
    if separator and provider in MODEL_FIELDS:
        return provider, model
    return None, payload or ""


async def _reject_model_selection(client: MaxApiClient, chat_id: int) -> None:
    await client.send_message(chat_id=chat_id, text="Недопустимая модель. Настройки не изменены.")


def _fallback_model_for_provider(config: AIConfig, provider: str | None) -> str:
    selectable = get_selectable_models(provider or "", channel="fallback")
    current_fb_provider = getattr(config, "fallback_provider", None)
    current_fb_model = getattr(config, "fallback_model", None)
    if current_fb_provider == provider and current_fb_model in selectable:
        return current_fb_model
    return get_default_model(provider or "", channel="fallback")


def _prompt_input_keyboard(cancel_payload: str) -> list[dict]:
    return inline_keyboard([[callback_button("⬅️ Отмена", cancel_payload)]])


def _status_model_button(prefix: str, enabled: bool, provider: str | None, model: str | None) -> str:
    status = "✅" if enabled else "❌"
    return f"{prefix} {status} {_provider_model(provider, model)}"


async def _get_config() -> AIConfig:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        await session.commit()
        await session.refresh(config)
        return config


async def _ensure_session_config(session) -> AIConfig:
    config = await session.get(AIConfig, 1)
    if not config:
        config = AIConfig(id=1)
        session.add(config)
        await session.flush()
    return config


async def show_settings(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    model_name = getattr(config, MODEL_FIELDS.get(config.provider or "", ""), None) or "не выбрана"
    text = (
        "🤖 <b>Настройки ИИ</b>\n\n"
        f"▫️ Текущий провайдер: <b>{html.escape(config.provider or 'Не задан')}</b>\n"
        f"▫️ Активная модель: <code>{html.escape(model_name)}</code>\n\n"
        f"🎙 <b>Аудио:</b> {html.escape(format_transcription_summary(config))}\n"
        f"🖼 <b>Vision:</b> {html.escape(config.vision_provider)} / <code>{html.escape(config.vision_model)}</code>\n"
        f"⏱️ <b>Лимит аудио:</b> {html.escape(format_duration_sec_and_min(resolve_transcription_duration_limit(config)))}"
    )
    await client.send_message(chat_id=chat_id, text=text, attachments=admin_ai_settings_keyboard(config.provider or "Gemini"))


async def set_provider(client: MaxApiClient, chat_id: int, provider: str) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.provider = provider
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_settings(client, chat_id)


VISION_FALLBACK_PROVIDERS = list(get_capability_providers("vision"))


def _vision_fallback_model_for_provider(config: AIConfig, provider: str | None) -> str:
    if not provider:
        return "—"
    selectable = get_selectable_models(provider, channel="vision_fallback")
    current_fb_provider = getattr(config, "vision_fallback_provider", None)
    current_fb_model = getattr(config, "vision_fallback_model", None)
    if current_fb_provider == provider and current_fb_model in selectable:
        return current_fb_model
    try:
        return get_default_model(provider, channel="vision_fallback")
    except Exception:
        return "—"


def _build_keys_keyboard(config) -> list:
    img_gen_enabled = getattr(config, 'allow_image_generation', False)
    img_edit_enabled = getattr(config, 'allow_image_edit', False)
    fallback_enabled = getattr(config, 'allow_fallback', False)
    vision_fallback_enabled = getattr(config, 'allow_vision_fallback', False)
    vision_fb_provider = getattr(config, 'vision_fallback_provider', None)
    vision_fb_model = getattr(config, 'vision_fallback_model', None) or _vision_fallback_model_for_provider(config, vision_fb_provider)
    memory = normalize_memory_mode(config)
    transcription_provider = getattr(config, "transcription_provider", None) or "None"
    transcription_label = transcription_provider
    if transcription_provider == PROVIDER_DEEPGRAM:
        transcription_label = f"{transcription_provider} / {getattr(config, 'deepgram_model', None) or get_default_model(PROVIDER_DEEPGRAM, channel='transcription')}"
    elif transcription_provider == "None":
        transcription_label = "выкл"
    rows = [
        [callback_button(f"Deepseek: {_mask(config.deepseek_api_key)}", "admin_ai_key_Deepseek"),
         callback_button(f"Claude: {_mask(config.claude_api_key)}", "admin_ai_key_Claude")],
        [callback_button(f"Gemini: {_mask(config.gemini_api_key)}", "admin_ai_key_Gemini"),
         callback_button(f"OpenAI: {_mask(config.openai_api_key)}", "admin_ai_key_OpenAI")],
        [callback_button(f"KIE: {_mask(config.kie_api_key)}", "admin_ai_key_KIE"),
         callback_button(f"OpenRouter: {_mask(getattr(config, 'openrouter_api_key', None))}", "admin_ai_key_OpenRouter")],
        [callback_button(f"Perplexity: {_mask(getattr(config, 'perplexity_api_key', None))}", "admin_ai_key_Perplexity"),
         callback_button(f"Deepgram: {_mask(getattr(config, 'deepgram_api_key', None))}", "admin_ai_key_Deepgram")],
        [callback_button("🧠 Deepseek", "admin_ai_models_Deepseek"), callback_button("🧠 Claude", "admin_ai_models_Claude")],
        [callback_button("🧠 Gemini", "admin_ai_models_Gemini"), callback_button("🧠 OpenAI", "admin_ai_models_OpenAI")],
        [callback_button("🧠 KIE", "admin_ai_models_KIE"), callback_button("🧠 OpenRouter", "admin_ai_models_OpenRouter")],
        [callback_button("🧠 Perplexity", "admin_ai_models_Perplexity"), callback_button("🗣️ Deepgram", "admin_ai_models_Deepgram")],
        [callback_button("💬 Основной чат", "admin_ai_main_chat")],
        [callback_button("🔄 Резерв текста", "admin_ai_text_fallback")],
        [callback_button("🎙 Аудио", "admin_ai_audio")],
        [callback_button("🖼 Vision", "admin_ai_vision")],
        [callback_button("🛡 Vision резерв", "admin_ai_vision_fallback")],
        [callback_button("🎨 Генерация изображений", "admin_ai_image_generation")],
        [callback_button("✏️ Редактирование изображений", "admin_ai_image_edit")],
        [callback_button("⚙️ Общие настройки", "admin_ai_common")],
        [callback_button("◀️ Назад", "admin_ai_settings")],
    ]
    return inline_keyboard(rows)


async def show_keys(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    active_provider, active_model = _active_chat_scope(config)
    current_memory_mode = normalize_memory_mode(config)
    img_gen_enabled = getattr(config, 'allow_image_generation', False)
    img_edit_enabled = getattr(config, 'allow_image_edit', False)
    fallback_enabled = getattr(config, 'allow_fallback', False)
    vision_fallback_enabled = getattr(config, 'allow_vision_fallback', False)
    img_gen = _provider_model(config.image_generation_provider, config.image_generation_model)
    img_edit = _provider_model(config.image_edit_provider, config.image_edit_model)
    fallback_info = _provider_model(config.fallback_provider, config.fallback_model or _fallback_model_for_provider(config, config.fallback_provider))
    vision_fb_provider = getattr(config, 'vision_fallback_provider', None)
    vision_fb_model = getattr(config, 'vision_fallback_model', None) or _vision_fallback_model_for_provider(config, vision_fb_provider)
    vision_fallback_info = _provider_model(vision_fb_provider, vision_fb_model)
    transcription_info = format_transcription_summary(config)
    kie_key = config.kie_api_key
    kie_threshold = config.kie_credit_alert_threshold
    text = (
        "<b>Провайдеры и модели</b>\n\n"
        f"💬 <b>Основной чат:</b> {html.escape(active_provider)} · <code>{html.escape(active_model)}</code>\n"
        f"<b>Deepseek:</b> <code>{_mask(config.deepseek_api_key)}</code>\n"
        f"<b>Claude:</b> <code>{_mask(config.claude_api_key)}</code>\n"
        f"<b>Gemini:</b> <code>{_mask(config.gemini_api_key)}</code>\n"
        f"<b>OpenAI:</b> <code>{_mask(config.openai_api_key)}</code>\n"
        f"🤖 <b>KIE:</b> <code>{_mask(kie_key)}</code> / порог: {kie_threshold}\n"
        f"<b>OpenRouter:</b> <code>{_mask(getattr(config, 'openrouter_api_key', None))}</code>\n"
        f"<b>Perplexity:</b> <code>{_mask(getattr(config, 'perplexity_api_key', None))}</code>\n"
        f"<b>Deepgram:</b> <code>{_mask(getattr(config, 'deepgram_api_key', None))}</code>\n"
        f"<b>Режим памяти:</b> {html.escape(memory_mode_label(current_memory_mode))}\n\n"
        f"🗣 <b>Распознавание:</b> {html.escape(transcription_info)}\n"
        f"🛡 <b>Аудио резерв:</b> {html.escape(format_transcription_fallback_summary(config))}\n"
        f"🎨 <b>Генерация изображений:</b> {'✅' if img_gen_enabled else '❌'} / {html.escape(img_gen)}\n"
        f"✏️ <b>Редактирование изображений:</b> {'✅' if img_edit_enabled else '❌'} / {html.escape(img_edit)}\n"
        f"🔄 <b>Фолбэк:</b> {'✅' if fallback_enabled else '❌'} / {html.escape(fallback_info)}\n"
        f"🖼 <b>Фото (Vision) резерв:</b> {'включён' if vision_fallback_enabled else 'выключен'} · {html.escape(vision_fallback_info)}\n\n"
        "Ниже доступны смена моделей, лимитов контекста и vision/audio-параметров."
    )
    await client.send_message(
        chat_id=chat_id,
        text=text,
        attachments=_build_keys_keyboard(config),
    )


async def show_main_chat(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider, model = _active_chat_scope(config)
    rows = [
        [callback_button("🏢 Выбрать провайдера", "admin_ai_main_chat_provider")],
        [callback_button("🤖 Выбрать модель", "admin_ai_main_chat_model")],
        [callback_button("⚙️ Параметры модели", f"admin_ai_models_{provider}")],
        [callback_button("⏱️ Таймаут", "admin_ai_set_primary_timeout")],
        [callback_button("◀️ Назад", "admin_ai_keys")],
    ]
    primary_timeout = format_timeout_seconds(resolve_primary_timeout(config))
    await client.send_message(
        chat_id=chat_id,
        text=f"<b>💬 Основной чат</b>\n\nПровайдер: <b>{html.escape(provider)}</b>\nМодель: <code>{html.escape(model)}</code>\n⏱️ Таймаут: <b>{primary_timeout} сек.</b>",
        attachments=inline_keyboard(rows),
    )


async def show_audio(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider = normalize_transcription_provider(getattr(config, "transcription_provider", None))
    provider_label = provider or "выключено"
    model = resolve_configured_transcription_model(config, provider) if provider else None
    limit_sec = resolve_transcription_duration_limit(config)
    warnings = get_transcription_warnings(config, platform="max")
    warning_block = ("\n\n" + "\n".join(html.escape(w) for w in warnings)) if warnings else ""
    limits_line = format_audio_limits_line(provider, platform="max")
    rows = [
        [callback_button("🏢 Выбрать провайдера", "admin_ai_select_transcription_provider")],
        [callback_button("🤖 Выбрать модель", "admin_ai_audio_model")],
        [callback_button("⏱️ Лимит аудио", "admin_ai_set_audio_limit")],
        [callback_button("🛡 Аудио резерв", "admin_ai_audio_fallback")],
        [callback_button("◀️ Назад", "admin_ai_keys")],
    ]
    await client.send_message(
        chat_id=chat_id,
        text=(
            "<b>🎙 Аудио</b>\n\n"
            f"Провайдер: <b>{html.escape(provider_label)}</b>\n"
            f"Модель: <code>{html.escape(model or 'не выбрана')}</code>\n"
            f"Резерв: <b>{html.escape(format_transcription_fallback_summary(config))}</b>\n"
            f"Лимит: <b>{html.escape(format_duration_sec_and_min(limit_sec))}</b>\n"
            f"Лимиты API: {html.escape(limits_line)}\n"
            f"<i>{html.escape(AUDIO_STRICT_LIMIT_RULE)}</i>"
            f"{warning_block}"
        ),
        attachments=inline_keyboard(rows),
    )


async def show_vision(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    rows = [
        [callback_button("🏢 Выбрать провайдера", "admin_ai_select_vision_provider")],
        [callback_button("🤖 Выбрать модель", "admin_ai_vision_models")],
        [callback_button("🛡 Vision резерв", "admin_ai_vision_fallback")],
        [callback_button("◀️ Назад", "admin_ai_keys")],
    ]
    await client.send_message(chat_id=chat_id, text=f"<b>🖼 Vision</b>\n\nПровайдер: <b>{html.escape(config.vision_provider or 'не выбран')}</b>\nМодель: <code>{html.escape(config.vision_model or 'не выбрана')}</code>", attachments=inline_keyboard(rows))


async def show_image_generation(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    rows = [
        [callback_button("❌ Выключить" if config.allow_image_generation else "✅ Включить", "admin_ai_image_generation_toggle")],
        [callback_button("🏢 Выбрать провайдера", "admin_ai_select_image_generation_provider")],
        [callback_button("🤖 Выбрать модель", "admin_ai_image_generation_models")],
        [callback_button("◀️ Назад", "admin_ai_keys")],
    ]
    await client.send_message(chat_id=chat_id, text=f"<b>🎨 Генерация изображений</b>\n\nСтатус: <b>{'Включена' if config.allow_image_generation else 'Выключена'}</b>\nПровайдер: <b>{html.escape(config.image_generation_provider or 'не выбран')}</b>\nМодель: <code>{html.escape(config.image_generation_model or 'не выбрана')}</code>", attachments=inline_keyboard(rows))


async def show_image_edit(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    rows = [
        [callback_button("❌ Выключить" if config.allow_image_edit else "✅ Включить", "admin_ai_image_edit_toggle")],
        [callback_button("🏢 Выбрать провайдера", "admin_ai_select_image_edit_provider")],
        [callback_button("🤖 Выбрать модель", "admin_ai_image_edit_models")],
        [callback_button("◀️ Назад", "admin_ai_keys")],
    ]
    await client.send_message(chat_id=chat_id, text=f"<b>✏️ Редактирование изображений</b>\n\nСтатус: <b>{'Включено' if config.allow_image_edit else 'Выключено'}</b>\nПровайдер: <b>{html.escape(config.image_edit_provider or 'не выбран')}</b>\nМодель: <code>{html.escape(config.image_edit_model or 'не выбрана')}</code>", attachments=inline_keyboard(rows))


async def show_common(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    primary_timeout = format_timeout_seconds(resolve_primary_timeout(config))
    fallback_timeout = format_timeout_seconds(resolve_fallback_timeout(config))
    rows = [
        [callback_button("📌 Первые", "admin_ai_set_context_first"), callback_button("🔄 Последние", "admin_ai_set_context_recent")],
        [callback_button("🧠 Память", "admin_ai_cycle_memory_scope")],
        [callback_button("Метаданные при новом диалоге", "admin_ai_metadata_reset")],
        [callback_button("💳 Порог KIE", "admin_ai_set_kie_threshold")],
        [callback_button("◀️ Назад", "admin_ai_keys")],
    ]
    await client.send_message(chat_id=chat_id, text=f"<b>⚙️ Общие настройки</b>\n\nПервые сообщения: <b>{config.context_limit_first}</b>\nПоследние сообщения: <b>{config.context_limit_recent}</b>\nПамять: <b>{memory_mode_label(normalize_memory_mode(config))}</b>\nМетаданные при новом диалоге: <b>{metadata_reset_mode_label(get_metadata_reset_mode(config))}</b>\nТаймаут (основной): <b>{primary_timeout} сек.</b>\nТаймаут (резерв): <b>{fallback_timeout} сек.</b>", attachments=inline_keyboard(rows))


async def show_metadata_reset(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    mode = get_metadata_reset_mode(config)
    rows = [
        [callback_button(f"{'✅ ' if mode == 'reset' else ''}Сбрасывать", "admin_ai_set_metadata_reset_reset")],
        [callback_button(f"{'✅ ' if mode == 'preserve' else ''}Сохранять", "admin_ai_set_metadata_reset_preserve")],
        [callback_button("◀️ Назад", "admin_ai_common")],
    ]
    await client.send_message(
        chat_id=chat_id,
        text="<b>Метаданные при новом диалоге</b>\n\nСбрасывать — очищать диалоговые метаданные.\nСохранять — переносить только диалоговые метаданные, без истории и контекста.",
        attachments=inline_keyboard(rows),
    )


async def set_metadata_reset(client: MaxApiClient, chat_id: int, mode: str) -> None:
    if mode not in {"reset", "preserve"}:
        await client.send_message(chat_id=chat_id, text="Недопустимое значение.")
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.metadata_reset_mode = mode
        await session.commit()
    await show_metadata_reset(client, chat_id)


async def show_main_chat_provider_picker(client: MaxApiClient, chat_id: int) -> None:
    rows = [[callback_button(provider, f"admin_ai_main_chat_set_provider_{provider}")] for provider in get_capability_providers("chat")]
    rows.append([callback_button("◀️ Назад", "admin_ai_main_chat")])
    await client.send_message(chat_id=chat_id, text="Выберите провайдера основного чата.", attachments=inline_keyboard(rows))


async def show_main_chat_model(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider, current_model = _active_chat_scope(config)
    models = list(get_selectable_models(provider, channel="chat"))
    rows = [
        [callback_button(f"✅ {model}" if model == current_model else model, f"admin_ai_main_chat_set_model_{provider}_{model}")]
        for model in models
    ]
    rows.append([callback_button("◀️ Назад", "admin_ai_main_chat")])
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите модель основного чата ({html.escape(provider)}):",
        attachments=inline_keyboard(rows),
    )


async def set_main_chat_model(client: MaxApiClient, chat_id: int, provider: str, model: str) -> None:
    provider = canonical_provider_name(provider)
    try:
        normalized = validate_model_selection(provider, model, channel="chat")
    except ModelUnavailableError:
        await _reject_model_selection(client, chat_id)
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        active_provider, _ = _active_chat_scope(config)
        if active_provider != provider:
            await client.send_message(chat_id=chat_id, text="Провайдер основного чата изменился. Откройте выбор модели заново.")
            return
        field = MODEL_FIELDS.get(provider) or f"{provider.lower()}_model"
        setattr(config, field, normalized)
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_main_chat(client, chat_id)


async def set_main_chat_provider(client: MaxApiClient, chat_id: int, provider: str) -> None:
    provider = canonical_provider_name(provider)
    if provider not in get_capability_providers("chat"):
        await client.send_message(chat_id=chat_id, text="Провайдер недоступен.")
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.provider = provider
        field = MODEL_FIELDS.get(provider) or f"{provider.lower()}_model"
        if not getattr(config, field, None):
            setattr(config, field, get_default_model(provider, channel="chat"))
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_main_chat(client, chat_id)


async def show_audio_model(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider = config.transcription_provider
    if not provider or provider == "None":
        await show_capability_providers(client, chat_id, "transcription", back_callback="admin_ai_audio")
        return
    await show_channel_models(client, chat_id, provider, "transcription", back_callback="admin_ai_audio")


async def toggle_image_generation_screen(client: MaxApiClient, chat_id: int) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.allow_image_generation = not bool(config.allow_image_generation)
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_image_generation(client, chat_id)


async def toggle_image_edit_screen(client: MaxApiClient, chat_id: int) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.allow_image_edit = not bool(config.allow_image_edit)
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_image_edit(client, chat_id)


async def show_capability_providers(client: MaxApiClient, chat_id: int, channel: str, *, back_callback: str = "admin_ai_keys") -> None:
    labels = {
        "transcription": "Выберите провайдера распознавания голосовых:",
        "vision": "Выберите провайдера анализа фото:",
        "image_gen": "Выберите провайдера генерации изображений:",
        "image_edit": "Выберите провайдера редактирования изображений:",
    }
    providers = get_capability_providers(channel)
    rows = [[callback_button(provider, f"admin_ai_choose_capability_{channel}_{provider}")] for provider in providers]
    if channel in {"transcription", "image_gen", "image_edit"}:
        rows.append([callback_button("Выкл", f"admin_ai_choose_capability_{channel}_None")])
    rows.append([callback_button("⬅️ Назад", back_callback)])
    text = labels.get(channel, "Выберите провайдера:")
    if channel == "transcription":
        text = f"{text}\n\n{format_audio_providers_hint_html(platform='max', providers=providers)}"
    await client.send_message(chat_id=chat_id, text=text, attachments=inline_keyboard(rows))


async def choose_capability_provider(client: MaxApiClient, chat_id: int, channel: str, provider_value: str) -> None:
    if provider_value == "None":
        async with async_session_maker() as session:
            config = await _ensure_session_config(session)
            if channel == "transcription":
                config.transcription_provider = "None"
            elif channel == "image_gen":
                config.image_generation_provider = "None"
                config.image_generation_model = ""
            elif channel == "image_edit":
                config.image_edit_provider = "None"
                config.image_edit_model = ""
            await session.commit()
        from ai_incident_manager import reconcile_incidents_for_ai_config
        await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
        if channel == "transcription":
            await show_audio(client, chat_id)
        else:
            await show_keys(client, chat_id)
        return
    provider = canonical_provider_name(provider_value)
    if provider not in get_capability_providers(channel):
        await client.send_message(chat_id=chat_id, text="Провайдер не поддерживает этот канал.")
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        if channel == "transcription":
            model = select_or_default_transcription_model(config, provider)
            config.transcription_provider = provider
            apply_transcription_model_to_config(config, provider, model)
        elif channel == "vision":
            model = get_default_model(provider, channel=channel)
            config.vision_provider = provider
            config.vision_model = model
        elif channel == "image_gen":
            model = get_default_model(provider, channel=channel)
            config.image_generation_provider = provider
            config.image_generation_model = model
        elif channel == "image_edit":
            model = get_default_model(provider, channel=channel)
            config.image_edit_provider = provider
            config.image_edit_model = model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_models(client, chat_id, provider) if channel == "chat" else await show_channel_models(
        client,
        chat_id,
        provider,
        channel,
        back_callback={
            "transcription": "admin_ai_audio",
            "vision": "admin_ai_vision",
            "image_gen": "admin_ai_image_generation",
            "image_edit": "admin_ai_image_edit",
        }.get(channel, "admin_ai_keys"),
    )


async def show_channel_models(client: MaxApiClient, chat_id: int, provider: str, channel: str, *, back_callback: str = "admin_ai_keys") -> None:
    models = list(get_selectable_models(provider, channel=channel))
    current = ""
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        if channel == "transcription":
            current = _transcription_model(config, provider)
        elif channel == "vision":
            current = config.vision_model
        elif channel == "image_gen":
            current = config.image_generation_model
        elif channel == "image_edit":
            current = config.image_edit_model
    provider = canonical_provider_name(provider)
    model_info = TRANSCRIPTION_MODEL_INFO.get(provider, {}) if channel == "transcription" else {}
    rows = [
        [
            callback_button(
                f"✅ {model_info.get(m, {}).get('name', m)}" if m == current else model_info.get(m, {}).get("name", m),
                f"admin_ai_set_channel_model_{channel}_{provider}_{m}",
            )
        ]
        for m in models
    ]
    rows.append([callback_button("⬅️ Назад", back_callback)])
    if channel == "transcription":
        models_hint = format_audio_models_hint_html(provider, channel="transcription")
        prompt_text = f"Выберите модель для <b>{html.escape(provider)}</b>:\n{models_hint}"
    else:
        prompt_text = f"Выберите модель для {provider}:"
    await client.send_message(chat_id=chat_id, text=prompt_text, attachments=inline_keyboard(rows))


async def set_channel_model(client: MaxApiClient, chat_id: int, channel: str, provider: str, model: str) -> None:
    provider = canonical_provider_name(provider)
    try:
        normalized = validate_model_selection(provider, model, channel=channel)
    except ModelUnavailableError:
        await _reject_model_selection(client, chat_id)
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        if channel == "transcription":
            config.transcription_provider = provider
            apply_transcription_model_to_config(config, provider, normalized)
        elif channel == "vision":
            config.vision_provider = provider
            config.vision_model = normalized
        elif channel == "image_gen":
            config.image_generation_provider = provider
            config.image_generation_model = normalized
        elif channel == "image_edit":
            config.image_edit_provider = provider
            config.image_edit_model = normalized
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    if channel == "transcription":
        await show_audio(client, chat_id)
    elif channel == "vision":
        await show_vision(client, chat_id)
    elif channel == "image_gen":
        await show_image_generation(client, chat_id)
    elif channel == "image_edit":
        await show_image_edit(client, chat_id)
    else:
        await show_keys(client, chat_id)


def _active_chat_scope(config: AIConfig) -> tuple[str, str]:
    return _provider_scope(config, config.provider, channel="chat")


def _provider_scope(config: AIConfig, provider: str | None, *, channel: str = "chat") -> tuple[str, str]:
    normalized_provider = canonical_provider_name(provider)
    field = MODEL_FIELDS.get(normalized_provider) or f"{normalized_provider.lower()}_model"
    model = getattr(config, field, None)
    if not model:
        model = get_default_model(normalized_provider, channel=channel)
    return normalized_provider, model


def _reasoning_label(value: str) -> str:
    return {
        REASONING_AUTO: "Авто",
        REASONING_NONE: "Выкл",
        REASONING_ENABLED: "Вкл",
        REASONING_LOW: "Low",
        REASONING_MEDIUM: "Medium",
        REASONING_HIGH: "High",
        REASONING_MAX: "Max",
    }.get(value, "Авто")


async def show_provider_settings(client: MaxApiClient, chat_id: int, provider: str) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        provider, model = _provider_scope(config, provider, channel="transcription" if provider == PROVIDER_DEEPGRAM else "chat")
        settings = await resolve_model_settings(session, provider, model, "chat", config=config) if provider != PROVIDER_DEEPGRAM else None
    if provider == PROVIDER_DEEPGRAM:
        text = (
            "<b>Deepgram</b>\n\n"
            f"Модель: <code>{html.escape(model)}</code>\n"
            "Распознавание голосовых"
        )
        rows = [
            [callback_button("🤖 Выбрать модель", f"admin_ai_provider_models_{provider}")],
            [callback_button("🔑 API-ключ", f"admin_ai_model_key_{provider}")],
            [callback_button("⬅️ Назад", "admin_ai_keys")],
        ]
        await client.send_message(chat_id=chat_id, text=text, attachments=inline_keyboard(rows))
        return
    caps = get_generation_capabilities(provider, model, "chat")
    max_label = "Авто" if settings.max_output_tokens is None else str(settings.max_output_tokens)
    text = (
        "<b>Параметры модели</b>\n\n"
        f"Провайдер: <b>{html.escape(provider)}</b>\n"
        f"Модель: <code>{html.escape(model)}</code>\n\n"
        f"📏 Max tokens: <b>{max_label}</b>\n"
    )
    if caps.reasoning_effort:
        text += f"🧠 Reasoning: <b>{_reasoning_label(settings.reasoning_effort)}</b>\n"
    if caps.temperature or provider == PROVIDER_DEEPSEEK:
        temp = "не применяется" if provider == PROVIDER_DEEPSEEK and settings.reasoning_effort != REASONING_NONE else ("Авто" if settings.temperature is None else str(settings.temperature))
        text += f"🌡 Temperature: <b>{temp}</b>\n"
    if provider == PROVIDER_DEEPSEEK:
        text += f"🌍 Proxy: <b>{'Включён' if getattr(config, 'use_proxy', True) else 'Выключен'}</b>\n"
    rows = [[callback_button("📏 Max tokens", f"admin_ai_model_max_tokens_{provider}")]]
    if caps.reasoning_effort:
        reasoning_callback = f"admin_ai_model_reasoning_{provider}"
        if provider == PROVIDER_OPENROUTER:
            reasoning_callback = f"admin_ai_model_reasoning_{build_reasoning_callback_token(provider, model, 'auto')}"
        rows.append([
            callback_button(
                "🧠 Reasoning",
                reasoning_callback,
            )
        ])
    if caps.temperature and (provider != PROVIDER_DEEPSEEK or settings.reasoning_effort == REASONING_NONE):
        rows.append([callback_button("🌡 Temperature", f"admin_ai_model_temperature_{provider}")])
    if provider == PROVIDER_DEEPSEEK:
        rows.append([callback_button("🌍 Proxy", "admin_ai_deepseek_proxy")])
    if provider == PROVIDER_PERPLEXITY:
        rows.extend([
            [callback_button("⚡ Пресеты поиска", "admin_ai_ppx_presets")],
            [callback_button("🤖 Прямые модели", "admin_ai_ppx_models_0")],
        ])
    else:
        rows.append([callback_button("🤖 Выбрать модель", f"admin_ai_provider_models_{provider}")])
    rows.extend([
        [callback_button("🔑 API-ключ", f"admin_ai_model_key_{provider}")],
        [callback_button("⬅️ Назад", "admin_ai_keys")],
    ])
    await client.send_message(chat_id=chat_id, text=text, attachments=inline_keyboard(rows))


async def toggle_deepseek_proxy(client: MaxApiClient, chat_id: int) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.use_proxy = not bool(getattr(config, "use_proxy", True))
        await session.commit()
    await show_provider_settings(client, chat_id, PROVIDER_DEEPSEEK)


async def show_model_settings(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    await show_provider_settings(client, chat_id, _active_chat_scope(config)[0])


async def show_model_reasoning(
    client: MaxApiClient,
    chat_id: int,
    provider: str | None = None,
    model: str | None = None,
) -> None:
    config = await _get_config()
    provider, active_model = _provider_scope(config, provider or config.provider)
    model = model or active_model
    if model != active_model:
        await client.send_message(chat_id=chat_id, text="Модель изменилась. Откройте настройки заново.")
        return
    capabilities = get_generation_capabilities(provider, model, "chat")
    if not capabilities.reasoning_effort:
        await client.send_message(chat_id=chat_id, text="Reasoning недоступен для выбранной модели.")
        return
    rows = [
        [callback_button(
            label,
            f"admin_ai_reasoning_{build_reasoning_callback_token(provider, model, value)}"
            if provider == PROVIDER_OPENROUTER
            else f"admin_ai_reasoning_{provider}_{value}",
        )]
        for value, label in (
            ("auto", "Авто"),
            ("none", "Выкл"),
            ("enabled", "Вкл"),
            ("low", "Low"),
            ("medium", "Medium"),
            ("high", "High"),
            ("max", "Max"),
        )
        if value in capabilities.reasoning_effort
    ]
    rows.append([callback_button("⬅️ Назад", f"admin_ai_models_{provider}")])
    await client.send_message(
        chat_id=chat_id,
        text=f"<b>🧠 Reasoning</b>\nМодель: <code>{html.escape(model)}</code>",
        attachments=inline_keyboard(rows),
    )


async def save_model_reasoning(
    client: MaxApiClient,
    chat_id: int,
    value: str,
    provider: str | None = None,
    model: str | None = None,
) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        provider, active_model = _provider_scope(config, provider or config.provider)
        if model and model != active_model:
            await client.send_message(chat_id=chat_id, text="Модель изменилась. Настройки не изменены.")
            return
        model = model or active_model
        try:
            value = validate_model_setting(provider, model, "reasoning_effort", value)
        except ValueError as exc:
            await client.send_message(chat_id=chat_id, text=str(exc))
            return
        row = await get_or_create_model_settings(session, provider, model, "chat", config=config)
        row.reasoning_effort = value
        await session.commit()
    await show_provider_settings(client, chat_id, provider)


async def start_model_max_tokens(
    client: MaxApiClient,
    states: StateStore,
    chat_id: int,
    user_id: int,
    provider: str | None = None,
    *,
    channel: str = "chat",
) -> None:
    missing_fallback = False
    unsupported = False
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        if channel == "fallback":
            fb_provider = str(config.fallback_provider or "").strip()
            fb_model = str(config.fallback_model or "").strip()
            if not fb_provider or not fb_model:
                missing_fallback = True
            else:
                provider = canonical_provider_name(fb_provider)
                model = fb_model
                cancel_callback = "admin_ai_cancel_fb_max_tokens"
                title_suffix = " (резерв)"
                settings = await resolve_model_settings(session, provider, model, channel, config=config)
        else:
            raw_provider = canonical_provider_name(provider or config.provider)
            if raw_provider == PROVIDER_DEEPGRAM:
                unsupported = True
            else:
                provider, model = _provider_scope(config, raw_provider)
                cancel_callback = f"admin_ai_cancel_model_max_tokens_{provider}"
                title_suffix = ""
                settings = await resolve_model_settings(session, provider, model, channel, config=config)
    if missing_fallback:
        await client.send_message(chat_id=chat_id, text="Сначала выберите провайдера и модель резерва.")
        return
    if unsupported or not get_generation_capabilities(provider, model, channel).max_output_tokens:
        await client.send_message(chat_id=chat_id, text="Ограничение токенов не поддерживается выбранной моделью.")
        return
    limit = get_chat_output_token_limit(provider, model, settings.reasoning_effort)
    current = "Авто" if settings.max_output_tokens is None else str(settings.max_output_tokens)
    await states.set(
        user_id,
        chat_id,
        "admin_ai_model_max_tokens",
        {
            "provider": provider,
            "model": model,
            "channel": channel,
            "cancel_callback": cancel_callback,
        },
    )
    await client.send_message(
        chat_id=chat_id,
        text=(
            f"<b>📏 Max tokens{title_suffix}</b>\n\n"
            f"Модель: <code>{html.escape(model)}</code>\n"
            f"Текущее значение: <b>{current}</b>\n"
            f"Введите число от 1 до {limit} или «Авто»."
        ),
        attachments=_prompt_input_keyboard(cancel_callback),
    )


async def start_fallback_model_max_tokens(
    client: MaxApiClient,
    states: StateStore,
    chat_id: int,
    user_id: int,
) -> None:
    await start_model_max_tokens(client, states, chat_id, user_id, channel="fallback")


async def save_model_max_tokens(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, text: str) -> None:
    state = await states.get(user_id)
    state_data = state.data if state and isinstance(state.data, dict) else {}
    channel = state_data.get("channel") or "chat"
    cancel_callback = state_data.get("cancel_callback")
    stale_fallback = False
    stale_chat = False
    validation_error: str | None = None
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        if channel == "fallback":
            raw_provider = str(state_data.get("provider") or config.fallback_provider or "").strip()
            raw_model = str(state_data.get("model") or config.fallback_model or "").strip()
            active_fb_provider = str(config.fallback_provider or "").strip()
            active_fb_model = str(config.fallback_model or "").strip()
            if (
                not raw_provider
                or not raw_model
                or not active_fb_provider
                or not active_fb_model
                or normalize_model_scope(active_fb_provider, active_fb_model, "fallback")
                != normalize_model_scope(raw_provider, raw_model, "fallback")
            ):
                stale_fallback = True
            else:
                provider = canonical_provider_name(active_fb_provider)
                model = active_fb_model
        else:
            provider, model = _active_chat_scope(config)
            if state_data:
                provider = canonical_provider_name(state_data.get("provider") or provider) if (state_data.get("provider") or provider) else provider
                model = str(state_data.get("model") or model).strip()
                active_prov, active_mod = _provider_scope(config, provider)
                if state_data.get("model") and normalize_model_scope(active_prov, active_mod, "chat") != normalize_model_scope(provider, model, "chat"):
                    stale_chat = True
                    provider = active_prov
        if not stale_fallback and not stale_chat:
            settings = await resolve_model_settings(session, provider, model, channel, config=config)
            try:
                value = validate_model_setting(
                    provider,
                    model,
                    "max_output_tokens",
                    text.strip(),
                    reasoning_effort=settings.reasoning_effort,
                    channel=channel,
                )
            except ValueError as exc:
                validation_error = str(exc)
            else:
                row = await get_or_create_model_settings(session, provider, model, channel, config=config)
                row.max_output_tokens = value
                await session.commit()
    if stale_fallback:
        await states.clear(user_id)
        await client.send_message(chat_id=chat_id, text="Резервная модель изменилась. Настройки не изменены.")
        await show_fallback_screen(client, chat_id)
        return
    if stale_chat:
        await states.clear(user_id)
        await client.send_message(chat_id=chat_id, text="Активная модель изменилась. Настройки не изменены.")
        await show_provider_settings(client, chat_id, provider)
        return
    if validation_error is not None:
        attachments = _prompt_input_keyboard(cancel_callback) if cancel_callback else None
        await client.send_message(chat_id=chat_id, text=validation_error, attachments=attachments)
        return
    await states.clear(user_id)
    if channel == "fallback":
        await show_fallback_screen(client, chat_id)
    else:
        await show_provider_settings(client, chat_id, provider)


async def show_fallback_model_reasoning(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    fb_provider = str(config.fallback_provider or "").strip()
    fb_model = str(config.fallback_model or "").strip()
    if not fb_provider or not fb_model:
        await client.send_message(chat_id=chat_id, text="Сначала выберите провайдера и модель резерва.")
        return
    provider = canonical_provider_name(fb_provider)
    model = fb_model
    capabilities = get_generation_capabilities(provider, model, "fallback")
    if not capabilities.reasoning_effort:
        await client.send_message(chat_id=chat_id, text="Reasoning недоступен для выбранной резервной модели.")
        return
    try:
        rows = [
            [callback_button(
                label,
                f"admin_ai_fb_reasoning_save_{build_reasoning_callback_token(provider, model, value)}",
            )]
            for value, label in (
                ("auto", "Авто"),
                ("none", "Выкл"),
                ("enabled", "Вкл"),
                ("low", "Low"),
                ("medium", "Medium"),
                ("high", "High"),
                ("max", "Max"),
            )
            if value in capabilities.reasoning_effort
        ]
    except ModelUnavailableError:
        await client.send_message(
            chat_id=chat_id,
            text="Выбранная резервная модель недоступна. Пожалуйста, выберите резервную модель заново.",
        )
        return
    rows.append([callback_button("⬅️ Назад", "admin_ai_text_fallback")])
    await client.send_message(
        chat_id=chat_id,
        text=f"<b>🧠 Reasoning (резерв)</b>\nМодель: <code>{html.escape(model)}</code>\n\nВыберите режим:",
        attachments=inline_keyboard(rows),
    )


async def save_fallback_model_reasoning(
    client: MaxApiClient,
    chat_id: int,
    value: str,
    *,
    provider: str,
    model: str,
) -> None:
    provider = canonical_provider_name(provider)
    model = str(model or "").strip()
    stale = False
    validation_error: str | None = None
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        active_provider = str(config.fallback_provider or "").strip()
        active_model = str(config.fallback_model or "").strip()
        if (
            not active_provider
            or not active_model
            or normalize_model_scope(active_provider, active_model, "fallback")
            != normalize_model_scope(provider, model, "fallback")
        ):
            stale = True
        else:
            norm_provider, norm_model, _ = normalize_model_scope(active_provider, active_model, "fallback")
            try:
                normalized = validate_model_setting(norm_provider, norm_model, "reasoning_effort", value, channel="fallback")
            except ValueError as exc:
                validation_error = str(exc)
            else:
                row = await get_or_create_model_settings(session, norm_provider, norm_model, "fallback", config=config)
                row.reasoning_effort = normalized
                await session.commit()
    if stale:
        await client.send_message(chat_id=chat_id, text="Резервная модель изменилась. Настройки не изменены.")
        await show_fallback_screen(client, chat_id)
        return
    if validation_error is not None:
        await client.send_message(chat_id=chat_id, text=validation_error)
        return
    await show_fallback_screen(client, chat_id)


async def start_model_temperature(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, provider: str | None = None) -> None:
    config = await _get_config()
    raw_provider = canonical_provider_name(provider or config.provider)
    if raw_provider == PROVIDER_DEEPGRAM:
        await client.send_message(chat_id=chat_id, text="Температура не поддерживается выбранной моделью.")
        return
    provider, model = _provider_scope(config, raw_provider)
    if not get_generation_capabilities(provider, model, "chat").temperature:
        await client.send_message(chat_id=chat_id, text="Температура не поддерживается выбранной моделью.")
        return
    async with async_session_maker() as session:
        settings = await resolve_model_settings(session, provider, model, "chat", config=config)
    if provider == PROVIDER_DEEPSEEK and settings.reasoning_effort != REASONING_NONE:
        await client.send_message(chat_id=chat_id, text="Температура не применяется в режиме Reasoning.")
        return
    cancel_callback = f"admin_ai_cancel_model_temperature_{provider}"
    current = "Авто" if settings.temperature is None else f"{settings.temperature:g}"
    await states.set(
        user_id,
        chat_id,
        "admin_ai_model_temperature",
        {"provider": provider, "model": model, "cancel_callback": cancel_callback},
    )
    await client.send_message(
        chat_id=chat_id,
        text=(
            f"<b>🌡️ Temperature</b>\n\n"
            f"Модель: <code>{html.escape(model)}</code>\n"
            f"Текущее значение: <b>{current}</b>\n"
            "Введите число от 0.0 до 2.0 или «Авто»."
        ),
        attachments=_prompt_input_keyboard(cancel_callback),
    )


async def save_model_temperature(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, text: str) -> None:
    state = await states.get(user_id)
    state_data = state.data if state and isinstance(state.data, dict) else {}
    cancel_callback = state_data.get("cancel_callback")
    stale_model = False
    reasoning_conflict = False
    validation_error: str | None = None
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        provider, model = _active_chat_scope(config)
        if state_data:
            provider = canonical_provider_name(state_data.get("provider") or provider) if (state_data.get("provider") or provider) else provider
            model = str(state_data.get("model") or model).strip()
            active_prov, active_mod = _provider_scope(config, provider)
            if state_data.get("model") and normalize_model_scope(active_prov, active_mod, "chat") != normalize_model_scope(provider, model, "chat"):
                stale_model = True
                provider = active_prov
        if not stale_model:
            current_settings = await resolve_model_settings(session, provider, model, "chat", config=config)
            if provider == PROVIDER_DEEPSEEK and current_settings.reasoning_effort != REASONING_NONE:
                reasoning_conflict = True
            else:
                try:
                    value = validate_model_setting(provider, model, "temperature", text.strip().replace(",", "."))
                except ValueError as exc:
                    validation_error = str(exc)
                else:
                    row = await get_or_create_model_settings(session, provider, model, "chat", config=config)
                    row.temperature = value
                    await session.commit()
    if stale_model:
        await states.clear(user_id)
        await client.send_message(chat_id=chat_id, text="Активная модель изменилась. Настройки не изменены.")
        await show_provider_settings(client, chat_id, provider)
        return
    if reasoning_conflict:
        await states.clear(user_id)
        await client.send_message(chat_id=chat_id, text="Температура не применяется в режиме Reasoning. Настройки не изменены.")
        await show_provider_settings(client, chat_id, provider)
        return
    if validation_error is not None:
        attachments = _prompt_input_keyboard(cancel_callback) if cancel_callback else None
        await client.send_message(chat_id=chat_id, text=validation_error, attachments=attachments)
        return
    await states.clear(user_id)
    await show_provider_settings(client, chat_id, provider)


async def start_set_key(
    client: MaxApiClient,
    states: StateStore,
    chat_id: int,
    user_id: int,
    provider: str,
    *,
    return_to_model_settings: bool = False,
) -> None:
    field = KEY_FIELDS.get(provider)
    if not field:
        await client.send_message(chat_id=chat_id, text="Неизвестный провайдер.")
        return
    data = {"field": field, "provider": provider}
    if return_to_model_settings:
        config = await _get_config()
        scoped_provider, scoped_model = _provider_scope(
            config,
            provider,
            channel="transcription" if provider == PROVIDER_DEEPGRAM else "chat",
        )
        data.update({"model_settings": True, "provider": scoped_provider, "model": scoped_model})
    cancel_callback = f"admin_ai_cancel_set_key_{provider}" if return_to_model_settings else "admin_ai_cancel_set_key"
    data["cancel_callback"] = cancel_callback
    await states.set(user_id, chat_id, "admin_ai_set_key", data)
    await client.send_message(
        chat_id=chat_id,
        text=f"Введите новый API key для {provider}.",
        attachments=_prompt_input_keyboard(cancel_callback),
    )


_ALLOWED_KEY_AND_EXTRA_FIELDS = frozenset(KEY_FIELDS.values()) | frozenset(KIE_EXTRA_FIELDS.keys())
_KEY_FIELD_TO_PROVIDER = {col: prov for prov, col in KEY_FIELDS.items()}
_ALLOWED_INT_FIELDS = frozenset({
    "context_limit_first",
    "context_limit_recent",
    "max_voice_duration_sec",
    "primary_timeout",
    "fallback_timeout",
})


async def save_key(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, text: str) -> None:
    from urllib.parse import urlsplit

    snapshot = await states.get(user_id)
    data = snapshot.data if snapshot and isinstance(snapshot.data, dict) else {}
    field = data.get("field")
    if not field or field not in _ALLOWED_KEY_AND_EXTRA_FIELDS:
        await states.clear(user_id)
        await client.send_message(chat_id=chat_id, text="Недопустимое поле настройки. Изменения не сохранены.")
        return
    value = (text or "").strip()
    if not value:
        cancel_callback = data.get("cancel_callback")
        await client.send_message(
            chat_id=chat_id,
            text="Значение не может быть пустым. Настройки не изменены.",
            attachments=_prompt_input_keyboard(cancel_callback) if cancel_callback else None,
        )
        return
    if field == "kie_transcription_model":
        try:
            value = validate_model_selection(PROVIDER_KIE, value, channel="transcription")
        except ModelUnavailableError:
            await client.send_message(chat_id=chat_id, text="Недопустимая модель транскрибации KIE. Настройки не изменены.")
            return
    elif field in {"kie_base_url", "kie_upload_base_url"}:
        parsed = urlsplit(value)
        if parsed.scheme != "https" or not parsed.hostname or any(ch.isspace() for ch in value):
            await client.send_message(chat_id=chat_id, text="URL должен начинаться с https:// и содержать корректный хост.")
            return
        value = value.rstrip("/")

    key_provider = _KEY_FIELD_TO_PROVIDER.get(field)
    if key_provider is not None:
        from ai_incident_manager import IncidentSecurityError, handle_key_rotation
        try:
            async with async_session_maker() as session:
                async with session.begin():
                    config = await _ensure_session_config(session)
                    old_key = getattr(config, field, None)
                    b_url = (getattr(config, "kie_base_url", None) or "https://api.kie.ai") if key_provider == PROVIDER_KIE else None
                    setattr(config, field, value)
                    await handle_key_rotation(
                        origin_instance_id=None,
                        provider=key_provider,
                        new_key=value,
                        base_url=b_url,
                        old_key=old_key,
                        session=session,
                    )
        except IncidentSecurityError:
            await states.clear(user_id)
            await client.send_message(chat_id=chat_id, text="Ошибка авторизации экземпляра бота. Настройки не изменены.")
            return
    else:
        async with async_session_maker() as session:
            async with session.begin():
                config = await _ensure_session_config(session)
                old_b_url = (getattr(config, "kie_base_url", None) or "https://api.kie.ai") if field == "kie_base_url" else None
                setattr(config, field, value)
                if field == "kie_base_url" and getattr(config, "kie_api_key", None) and old_b_url != value:
                    from ai_incident_manager import get_provider_account_fingerprint, handle_key_rotation
                    kie_k = getattr(config, "kie_api_key", None)
                    await handle_key_rotation(
                        origin_instance_id=None,
                        provider=PROVIDER_KIE,
                        new_key=kie_k,
                        base_url=value,
                        old_credential_scope=get_provider_account_fingerprint(kie_k, old_b_url),
                        session=session,
                    )
        if field == "kie_transcription_model":
            from ai_incident_manager import reconcile_incidents_for_ai_config
            await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    model_settings = bool(data.get("model_settings"))
    await states.clear(user_id)
    if model_settings:
        await show_provider_settings(client, chat_id, data.get("provider") or "Deepseek")
    else:
        await show_keys(client, chat_id)


async def show_models(client: MaxApiClient, chat_id: int, provider: str) -> None:
    config = await _get_config()
    provider = canonical_provider_name(provider)
    if provider == PROVIDER_PERPLEXITY:
        text = (
            "<b>Модели Perplexity</b>\n\n"
            "⚡ <b>Пресеты поиска</b> — системные поисковые режимы\n"
            "🤖 <b>Прямые модели</b> — LLM-модели из каталога Perplexity"
        )
        await client.send_message(
            chat_id=chat_id,
            text=text,
            attachments=admin_ai_perplexity_category_keyboard(back_callback=f"admin_ai_models_{provider}"),
        )
        return
    field = MODEL_FIELDS.get(provider)
    channel = "transcription" if canonical_provider_name(provider) == PROVIDER_DEEPGRAM else "chat"
    models = list(get_selectable_models(provider, channel=channel))
    current_model = getattr(config, field) if field else ""
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите модель для {provider}.",
        attachments=admin_ai_model_selection_keyboard(provider, current_model or "", models, back_callback=f"admin_ai_models_{provider}"),
    )


async def show_perplexity_presets(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    current_model = getattr(config, "perplexity_model", "")
    text = (
        "<b>⚡ Пресеты поиска Perplexity</b>\n\n"
        "Выберите системный режим Agent API:\n\n"
    )
    for mode in PERPLEXITY_MODES:
        info = PERPLEXITY_MODE_INFO.get(mode, {})
        text += f"▪️ <b>{info.get('name', mode)}</b>: {info.get('desc', '')}\n"
    await client.send_message(
        chat_id=chat_id,
        text=text,
        attachments=admin_ai_perplexity_presets_keyboard(current_model or "", back_callback=f"admin_ai_models_{PROVIDER_PERPLEXITY}"),
    )


async def show_perplexity_models(client: MaxApiClient, chat_id: int, page: int = 0) -> None:
    await refresh_perplexity_catalog()
    catalog_state = get_perplexity_catalog_state()
    models = list(catalog_state.models)
    config = await _get_config()
    current_model = getattr(config, "perplexity_model", "")
    text = "<b>🤖 Прямые модели Perplexity:</b>"
    await client.send_message(
        chat_id=chat_id,
        text=text,
        attachments=admin_ai_perplexity_models_keyboard(current_model or "", models, page=page, page_size=10, back_callback=f"admin_ai_models_{PROVIDER_PERPLEXITY}"),
    )


async def set_model(client: MaxApiClient, chat_id: int, provider: str, model_name: str) -> None:
    provider = canonical_provider_name(provider)
    field = MODEL_FIELDS.get(provider)
    if not field:
        await _reject_model_selection(client, chat_id)
        return
    channel = "transcription" if provider == PROVIDER_DEEPGRAM else "chat"
    try:
        normalized_model = validate_model_selection(provider, model_name, channel=channel)
    except ModelUnavailableError:
        await _reject_model_selection(client, chat_id)
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        setattr(config, field, normalized_model)
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_provider_settings(client, chat_id, provider)


async def toggle_transcription(client: MaxApiClient, chat_id: int) -> None:
    await show_capability_providers(client, chat_id, "transcription")


async def toggle_vision(client: MaxApiClient, chat_id: int) -> None:
    await show_capability_providers(client, chat_id, "vision")


async def show_vision_models(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider = canonical_provider_name(config.vision_provider)
    models = list(get_selectable_models(provider, channel="vision"))
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите vision-модель для {provider}.",
        attachments=admin_ai_vision_models_keyboard(provider, config.vision_model, models),
    )


async def set_vision_model(
    client: MaxApiClient,
    chat_id: int,
    model_name: str,
    provider: str | None = None,
) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        intended_provider = canonical_provider_name(provider or config.vision_provider)
        try:
            normalized_model = validate_model_selection(
                intended_provider,
                model_name,
                channel="vision",
            )
        except ModelUnavailableError:
            await _reject_model_selection(client, chat_id)
            return
        config.vision_provider = intended_provider
        config.vision_model = normalized_model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_vision(client, chat_id)


async def start_set_int(
    client: MaxApiClient,
    states: StateStore,
    chat_id: int,
    user_id: int,
    state_name: str,
    field: str,
    prompt: str,
    *,
    cancel_callback: str | None = None,
) -> None:
    data: dict[str, str] = {"field": field}
    if cancel_callback:
        data["cancel_callback"] = cancel_callback
    await states.set(user_id, chat_id, state_name, data)
    attachments = _prompt_input_keyboard(cancel_callback) if cancel_callback else None
    await client.send_message(chat_id=chat_id, text=prompt, attachments=attachments)


async def save_int(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, text: str, *, minimum: int = 0) -> None:
    snapshot = await states.get(user_id)
    cancel_callback = snapshot.data.get("cancel_callback") if snapshot and isinstance(snapshot.data, dict) else None
    try:
        value = int(text.strip())
    except ValueError:
        attachments = _prompt_input_keyboard(cancel_callback) if cancel_callback else None
        await client.send_message(chat_id=chat_id, text=f"Введите целое число не меньше {minimum}.", attachments=attachments)
        return
    if value < minimum:
        attachments = _prompt_input_keyboard(cancel_callback) if cancel_callback else None
        await client.send_message(chat_id=chat_id, text=f"Введите целое число не меньше {minimum}.", attachments=attachments)
        return
    if value > 2_147_483_647:
        attachments = _prompt_input_keyboard(cancel_callback) if cancel_callback else None
        await client.send_message(chat_id=chat_id, text=f"Введите целое число от {minimum} до 2147483647.", attachments=attachments)
        return
    field = snapshot.data.get("field") if snapshot and isinstance(snapshot.data, dict) else None
    if not field or field not in _ALLOWED_INT_FIELDS:
        await states.clear(user_id)
        await client.send_message(chat_id=chat_id, text="Состояние настройки потеряно.")
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        setattr(config, field, value)
        await session.commit()
    await states.clear(user_id)
    if field == "primary_timeout":
        await show_main_chat(client, chat_id)
    elif field == "fallback_timeout":
        await show_fallback_screen(client, chat_id)
    elif field == "max_voice_duration_sec":
        await show_audio(client, chat_id)
    elif field in {"context_limit_first", "context_limit_recent"}:
        await show_common(client, chat_id)
    else:
        await show_keys(client, chat_id)


async def start_set_temperature(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int) -> None:
    await start_model_temperature(client, states, chat_id, user_id)


async def save_temperature(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, text: str) -> None:
    await save_model_temperature(client, states, chat_id, user_id, text)


async def cycle_memory_scope(client: MaxApiClient, chat_id: int) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        new_mode = next_memory_mode(normalize_memory_mode(config))
        config.memory_mode = new_mode
        config.preserve_topic_context = new_mode != MEMORY_MODE_RESET
        await session.commit()
    await show_keys(client, chat_id)


async def start_edit_system_prompt(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int) -> None:
    config = await _get_config()
    preview = (config.system_prompt or "Не задан.")[:3000]
    await states.set(user_id, chat_id, "admin_ai_set_system_prompt", {})
    from ..time_utils import format_msk
    time_str = ""
    if config.system_prompt and config.system_prompt_updated_at:
        time_str = f"<b>Загружен:</b> {format_msk(config.system_prompt_updated_at, '%d.%m.%y %H:%M')}\n\n"
    elif config.system_prompt:
        time_str = "<b>Загружен:</b> —\n\n"
    await client.send_message(
        chat_id=chat_id,
        text=f"<b>Текущий системный промпт</b>\n<pre><code>{html.escape(preview)}</code></pre>\n{time_str}Отправьте новый текст промпта сообщением или загрузите <b>.txt/.md</b> файл.",
        attachments=_prompt_input_keyboard("admin_ai_cancel_system_prompt"),
    )


async def start_edit_global_prompt_appendix(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int) -> None:
    config = await _get_config()
    preview = (config.shared_prompt_block or "Не задан.")[:3000]
    await states.set(user_id, chat_id, "admin_ai_set_global_prompt_appendix", {})
    await client.send_message(
        chat_id=chat_id,
        text=f"<b>Общий блок для всех промптов</b>\n<pre><code>{html.escape(preview)}</code></pre>\nОтправьте новый текст сообщением или загрузите <b>.txt/.md</b> файл. Для очистки отправьте <code>-</code>.",
        attachments=_prompt_input_keyboard("admin_ai_cancel_global_prompt_appendix"),
    )


async def _send_prompt_text_file(client: MaxApiClient, chat_id: int, filename: str, content: str) -> None:
    safe_name = Path(filename).name or "system_prompt.txt"
    try:
        await client.send_text_file(chat_id=chat_id, filename=safe_name, content=content, caption=f"📥 {safe_name}")
    except Exception as exc:
        await client.send_message(chat_id=chat_id, text=f"Не удалось отправить файл: {html.escape(str(exc))}")


async def download_system_prompt(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    content = config.system_prompt or ""
    filename = config.prompt_filename or "system_prompt.txt"
    if not filename.endswith(".txt"):
        filename = f"{filename}.txt"
    await _send_prompt_text_file(client, chat_id, filename, content)


async def download_global_prompt_appendix(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    await _send_prompt_text_file(client, chat_id, "shared_prompt_block.txt", config.shared_prompt_block or "")


async def save_system_prompt(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, text: str) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        from datetime import datetime
        config.system_prompt = text
        config.prompt_mode = "text"
        config.prompt_filename = None
        config.system_prompt_updated_at = datetime.utcnow()
        await session.commit()
    await states.clear(user_id)
    await show_settings(client, chat_id)


async def save_global_prompt_appendix(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, text: str) -> None:
    value = None if text.strip() == "-" else text
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.shared_prompt_block = value
        await session.commit()
    await states.clear(user_id)
    await show_settings(client, chat_id)


async def toggle_image_generation(client: MaxApiClient, chat_id: int) -> None:
    await show_capability_providers(client, chat_id, "image_gen")


async def toggle_image_edit(client: MaxApiClient, chat_id: int) -> None:
    await show_capability_providers(client, chat_id, "image_edit")


async def show_image_generation_models(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    current_model = config.image_generation_model or ""
    provider = canonical_provider_name(config.image_generation_provider or "OpenAI")
    models = list(get_selectable_models(provider, channel="image_gen"))
    rows = [[callback_button(f"{'✅ ' if m == current_model else ''}{m}", f"admin_ai_set_image_gen_model_{provider}_{m}")] for m in models]
    rows.append([callback_button("◀️ Назад", "admin_ai_keys")])
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите модель генерации изображений для {provider}.",
        attachments=inline_keyboard(rows),
    )


async def set_image_generation_model(
    client: MaxApiClient,
    chat_id: int,
    model_name: str,
    provider: str | None = None,
) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        intended_provider = canonical_provider_name(
            provider or getattr(config, "image_generation_provider", None) or "OpenAI"
        )
        try:
            normalized_model = validate_model_selection(
                intended_provider,
                model_name,
                channel="image_gen",
            )
        except ModelUnavailableError:
            await _reject_model_selection(client, chat_id)
            return
        config.image_generation_provider = intended_provider
        config.image_generation_model = normalized_model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_image_generation(client, chat_id)


async def show_image_edit_models(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    current_model = config.image_edit_model or ""
    provider = canonical_provider_name(config.image_edit_provider or "KIE")
    models = list(get_selectable_models(provider, channel="image_edit"))
    rows = [[callback_button(f"{'✅ ' if m == current_model else ''}{m}", f"admin_ai_set_image_edit_model_{provider}_{m}")] for m in models]
    rows.append([callback_button("◀️ Назад", "admin_ai_keys")])
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите модель редактирования изображений для {provider}.",
        attachments=inline_keyboard(rows),
    )


async def set_image_edit_model(
    client: MaxApiClient,
    chat_id: int,
    model_name: str,
    provider: str | None = None,
) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        intended_provider = canonical_provider_name(
            provider or getattr(config, "image_edit_provider", None) or "KIE"
        )
        try:
            normalized_model = validate_model_selection(
                intended_provider,
                model_name,
                channel="image_edit",
            )
        except ModelUnavailableError:
            await _reject_model_selection(client, chat_id)
            return
        config.image_edit_provider = intended_provider
        config.image_edit_model = normalized_model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_image_edit(client, chat_id)


async def show_fallback_screen(client: MaxApiClient, chat_id: int) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        raw_provider = config.fallback_provider
        canon_provider = canonical_provider_name(raw_provider) if raw_provider else None
        model_str = str(config.fallback_model or "").strip() or None
        fb_settings = (
            await resolve_model_settings(session, canon_provider, model_str, "fallback", config=config)
            if canon_provider and model_str
            else None
        )
    provider = canon_provider or "не выбран"
    model = model_str or "не выбрана"
    status = "Включён" if config.allow_fallback else "Выключен"
    capabilities = get_generation_capabilities(canon_provider, model_str, "fallback") if canon_provider and model_str else None
    rows = [
        [callback_button("❌ Выключить" if config.allow_fallback else "✅ Включить", "admin_ai_fallback_toggle")],
        [callback_button("🏢 Выбрать провайдера", "admin_ai_fallback_provider")],
        [callback_button("🤖 Выбрать модель", "admin_ai_fallback_model")],
        [callback_button("⏱️ Таймаут", "admin_ai_set_fallback_timeout")],
    ]
    if canon_provider and model_str:
        rows.append([callback_button("📏 Max tokens", "admin_ai_fb_max_tokens")])
        if capabilities and capabilities.reasoning_effort:
            rows.append([callback_button("🧠 Reasoning", "admin_ai_fb_reasoning")])
    rows.append([callback_button("⬅️ Назад", "admin_ai_keys")])
    fb_timeout = format_timeout_seconds(resolve_fallback_timeout(config))
    text = (
        f"<b>🔄 Резерв текста</b>\n\n"
        f"Статус: <b>{status}</b>\n"
        f"Провайдер: <b>{html.escape(provider)}</b>\n"
        f"Модель: <code>{html.escape(model)}</code>\n"
        f"⏱️ Таймаут: <b>{fb_timeout} сек.</b>"
    )
    if fb_settings is not None and canon_provider and model_str:
        limit = get_chat_output_token_limit(canon_provider, model_str, fb_settings.reasoning_effort)
        max_label = "Авто" if fb_settings.max_output_tokens is None else str(fb_settings.max_output_tokens)
        text += f"\n📏 Max tokens: <b>{max_label}</b> (макс. {limit})"
        if capabilities and capabilities.reasoning_effort:
            text += f"\n🧠 Reasoning: <b>{_reasoning_label(fb_settings.reasoning_effort)}</b>"
    await client.send_message(
        chat_id=chat_id,
        text=text,
        attachments=inline_keyboard(rows),
    )


async def toggle_fallback(client: MaxApiClient, chat_id: int) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        if not config.allow_fallback and not config.fallback_provider:
            await show_fallback_models(client, chat_id)
            return
        config.allow_fallback = not bool(config.allow_fallback)
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_fallback_screen(client, chat_id)


async def show_fallback_models(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    current_provider = config.fallback_provider or ""
    rows = [
        [callback_button(f"{'✅ ' if p == current_provider else ''}{p}", f"admin_ai_set_fallback_provider_{p}")]
        for p in FALLBACK_PROVIDERS
    ]
    rows.append([callback_button("◀️ Назад", "admin_ai_text_fallback")])
    await client.send_message(
        chat_id=chat_id,
        text="Выберите провайдер фолбэка.",
        attachments=inline_keyboard(rows),
    )


async def set_fallback_provider(client: MaxApiClient, chat_id: int, provider: str) -> None:
    provider = canonical_provider_name(provider)
    try:
        default_model = get_default_model(provider, channel="fallback")
        normalized_model = validate_model_selection(provider, default_model, channel="fallback")
    except ModelUnavailableError:
        await _reject_model_selection(client, chat_id)
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.fallback_provider = provider
        config.fallback_model = normalized_model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    if provider == PROVIDER_PERPLEXITY:
        await show_fallback_model(client, chat_id)
        return
    models = list(get_selectable_models(provider, channel="fallback"))
    rows = [[callback_button(f"{'✅ ' if m == normalized_model else ''}{m}", f"admin_ai_save_fallback_{provider}_{m}")] for m in models]
    rows.append([callback_button("◀️ Назад", "admin_ai_text_fallback")])
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите модель фолбэка для {provider}.",
        attachments=inline_keyboard(rows),
    )


async def save_fallback_model(client: MaxApiClient, chat_id: int, provider: str, model_name: str) -> None:
    provider = canonical_provider_name(provider)
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        try:
            normalized_model = validate_model_selection(provider, model_name, channel="fallback")
        except ModelUnavailableError:
            await _reject_model_selection(client, chat_id)
            return
        config.fallback_provider = provider
        config.fallback_model = normalized_model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_fallback_screen(client, chat_id)


async def show_fallback_model(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider = config.fallback_provider
    if not provider:
        await show_fallback_models(client, chat_id)
        return
    if canonical_provider_name(provider) == PROVIDER_PERPLEXITY:
        await client.send_message(
            chat_id=chat_id,
            text="Настройка резервной модели Perplexity.\nВыберите категорию: пресеты поиска или прямые модели.",
            attachments=admin_ai_perplexity_category_keyboard(
                back_callback="admin_ai_text_fallback",
                presets_callback="admin_ai_fb_ppx_presets",
                models_callback="admin_ai_fb_ppx_models_0",
            ),
        )
        return
    models = list(get_selectable_models(provider, channel="fallback"))
    rows = [[callback_button(f"{'✅ ' if m == config.fallback_model else ''}{m}", f"admin_ai_save_fallback_{provider}_{m}")] for m in models]
    rows.append([callback_button("◀️ Назад", "admin_ai_text_fallback")])
    await client.send_message(chat_id=chat_id, text=f"Выберите модель резерва текста для {provider}.", attachments=inline_keyboard(rows))


async def show_fallback_perplexity_presets(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    current_model = getattr(config, "fallback_model", "")
    await client.send_message(
        chat_id=chat_id,
        text="<b>⚡ Пресеты поиска Perplexity для резерва текста</b>\n\nВыберите желаемый уровень детализации поиска:\n",
        attachments=admin_ai_perplexity_presets_keyboard(
            current_model or "",
            back_callback="admin_ai_fallback_model",
            action_prefix="admin_ai_save_fallback_Perplexity_",
        ),
    )


async def show_fallback_perplexity_models(client: MaxApiClient, chat_id: int, page: int = 0) -> None:
    await refresh_perplexity_catalog()
    catalog_state = get_perplexity_catalog_state()
    models = list(catalog_state.models)
    config = await _get_config()
    current_model = getattr(config, "fallback_model", "")
    text = "<b>🤖 Прямые модели Perplexity для резерва текста:</b>"
    await client.send_message(
        chat_id=chat_id,
        text=text,
        attachments=admin_ai_perplexity_models_keyboard(
            current_model or "",
            models,
            page=page,
            page_size=10,
            back_callback="admin_ai_fallback_model",
            callback_prefix="admin_ai_fb_ppx_models_",
            action_prefix="admin_ai_save_fallback_Perplexity_",
        ),
    )


async def toggle_vision_fallback(client: MaxApiClient, chat_id: int) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        if not config.allow_vision_fallback and not config.vision_fallback_provider:
            await show_vision_fallback_models(client, chat_id)
            return
        config.allow_vision_fallback = not bool(config.allow_vision_fallback)
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_vision_fallback_screen(client, chat_id)


async def show_vision_fallback_screen(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider = config.vision_fallback_provider or "не выбран"
    model = config.vision_fallback_model or "не выбрана"
    status = "Включён" if config.allow_vision_fallback else "Выключен"
    rows = [
        [callback_button("❌ Выключить" if config.allow_vision_fallback else "✅ Включить", "admin_ai_vision_fallback_toggle")],
        [callback_button("🏢 Выбрать провайдера", "admin_ai_vision_fallback_provider")],
        [callback_button("🤖 Выбрать модель", "admin_ai_vision_fallback_model")],
        [callback_button("⬅️ Назад", "admin_ai_keys")],
    ]
    await client.send_message(
        chat_id=chat_id,
        text=f"<b>🛡 Vision резерв</b>\n\nСтатус: <b>{status}</b>\nПровайдер: <b>{html.escape(provider)}</b>\nМодель: <code>{html.escape(model)}</code>",
        attachments=inline_keyboard(rows),
    )


async def show_vision_fallback_models(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    current_provider = config.vision_fallback_provider or ""
    rows = [
        [callback_button(f"{'✅ ' if p == current_provider else ''}{p}", f"admin_ai_set_vision_fallback_provider_{p}")]
        for p in VISION_FALLBACK_PROVIDERS
    ]
    rows.append([callback_button("◀️ Назад", "admin_ai_vision_fallback")])
    await client.send_message(
        chat_id=chat_id,
        text="Выберите провайдер фолбэка для Vision.",
        attachments=inline_keyboard(rows),
    )


async def set_vision_fallback_provider(client: MaxApiClient, chat_id: int, provider: str) -> None:
    provider = canonical_provider_name(provider)
    try:
        default_model = get_default_model(provider, channel="vision_fallback")
        normalized_model = validate_model_selection(provider, default_model, channel="vision_fallback")
    except ModelUnavailableError:
        await _reject_model_selection(client, chat_id)
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.vision_fallback_provider = provider
        config.vision_fallback_model = normalized_model
        await session.commit()
        current_model = config.vision_fallback_model
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    models = list(get_selectable_models(provider, channel="vision_fallback"))
    rows = [[callback_button(f"{'✅ ' if m == current_model else ''}{m}", f"admin_ai_save_vision_fallback_{provider}_{m}")] for m in models]
    rows.append([callback_button("◀️ Назад", "admin_ai_vision_fallback")])
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите модель фолбэка Vision для {provider}.",
        attachments=inline_keyboard(rows),
    )


async def save_vision_fallback_model(client: MaxApiClient, chat_id: int, provider: str, model_name: str) -> None:
    provider = canonical_provider_name(provider)
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        try:
            normalized_model = validate_model_selection(provider, model_name, channel="vision_fallback")
        except ModelUnavailableError:
            await _reject_model_selection(client, chat_id)
            return
        config.vision_fallback_provider = provider
        config.vision_fallback_model = normalized_model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_vision_fallback_screen(client, chat_id)


async def show_vision_fallback_model(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider = config.vision_fallback_provider
    if not provider:
        await show_vision_fallback_models(client, chat_id)
        return
    models = list(get_selectable_models(provider, channel="vision_fallback"))
    rows = [[callback_button(f"{'✅ ' if m == config.vision_fallback_model else ''}{m}", f"admin_ai_save_vision_fallback_{provider}_{m}")] for m in models]
    rows.append([callback_button("◀️ Назад", "admin_ai_vision_fallback")])
    await client.send_message(chat_id=chat_id, text=f"Выберите модель Vision резерва для {provider}.", attachments=inline_keyboard(rows))


async def toggle_audio_fallback(client: MaxApiClient, chat_id: int) -> None:
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        if not config.allow_transcription_fallback and not normalize_transcription_provider(getattr(config, "transcription_fallback_provider", None)):
            await show_audio_fallback_models(client, chat_id)
            return
        config.allow_transcription_fallback = not bool(config.allow_transcription_fallback)
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_audio_fallback_screen(client, chat_id)


async def show_audio_fallback_screen(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    enabled = bool(getattr(config, "allow_transcription_fallback", False))
    provider = normalize_transcription_provider(getattr(config, "transcription_fallback_provider", None))
    model = str(getattr(config, "transcription_fallback_model", None) or "").strip()
    status = "Включён" if enabled else "Выключен"
    warnings = get_transcription_fallback_warnings(config, platform="max")
    warning_block = ("\n\n" + "\n".join(html.escape(w) for w in warnings)) if warnings else ""
    limits_line = format_audio_limits_line(provider, platform="max") if provider else ""
    limits_block = f"\nЛимиты API: {html.escape(limits_line)}" if limits_line else ""
    rows = [
        [callback_button("❌ Выключить" if enabled else "✅ Включить", "admin_ai_audio_fallback_toggle")],
        [callback_button("🏢 Выбрать провайдера", "admin_ai_audio_fallback_provider")],
        [callback_button("🤖 Выбрать модель", "admin_ai_audio_fallback_model")],
        [callback_button("◀️ Назад", "admin_ai_audio")],
    ]
    await client.send_message(
        chat_id=chat_id,
        text=(
            "<b>🛡 Аудио резерв</b>\n\n"
            f"Статус: <b>{status}</b>\n"
            f"Провайдер: <b>{html.escape(provider or 'не выбран')}</b>\n"
            f"Модель: <code>{html.escape(model or 'не выбрана')}</code>"
            f"{limits_block}\n"
            f"<i>{html.escape(AUDIO_FALLBACK_SKIP_NOTE)}</i>"
            f"{warning_block}"
        ),
        attachments=inline_keyboard(rows),
    )


async def show_audio_fallback_models(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    current_provider = str(getattr(config, "transcription_fallback_provider", None) or "").strip()
    providers = get_capability_providers("transcription_fallback")
    rows = [
        [callback_button(f"{'✅ ' if p == current_provider else ''}{p}", f"admin_ai_set_audio_fallback_provider_{p}")]
        for p in providers
    ]
    rows.append([callback_button("◀️ Назад", "admin_ai_audio_fallback")])
    hint = format_audio_providers_hint_html(platform="max", providers=providers)
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите провайдера для аудио резерва:\n\n{hint}",
        attachments=inline_keyboard(rows),
    )


def _audio_fallback_model_rows(provider: str, current_model: str | None) -> list[list[dict]]:
    models = list(get_selectable_models(provider, channel="transcription_fallback"))
    model_info = TRANSCRIPTION_MODEL_INFO.get(provider, {})
    rows = [
        [
            callback_button(
                f"{'✅ ' if m == current_model else ''}{model_info.get(m, {}).get('name', m)}",
                f"admin_ai_save_audio_fallback_{provider}_{m}",
            )
        ]
        for m in models
    ]
    rows.append([callback_button("◀️ Назад", "admin_ai_audio_fallback")])
    return rows


async def set_audio_fallback_provider(client: MaxApiClient, chat_id: int, provider: str) -> None:
    provider = canonical_provider_name(provider)
    if provider not in get_capability_providers("transcription_fallback"):
        await _reject_model_selection(client, chat_id)
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        same_provider = canonical_provider_name(getattr(config, "transcription_fallback_provider", None)) == provider
        existing_model = str(getattr(config, "transcription_fallback_model", None) or "").strip()
        selectable = get_selectable_models(provider, channel="transcription_fallback")
        if same_provider and existing_model in selectable:
            next_model = existing_model
        else:
            next_model = select_or_default_transcription_model(config, provider)
        config.transcription_fallback_provider = provider
        config.transcription_fallback_model = next_model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    models_hint = format_audio_models_hint_html(provider, channel="transcription_fallback")
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите модель аудио резерва для <b>{html.escape(provider)}</b>:\n{models_hint}",
        attachments=inline_keyboard(_audio_fallback_model_rows(provider, next_model)),
    )


async def save_audio_fallback_model(client: MaxApiClient, chat_id: int, provider: str, model_name: str) -> None:
    provider = canonical_provider_name(provider)
    try:
        normalized_model = validate_model_selection(provider, model_name, channel="transcription_fallback")
    except ModelUnavailableError:
        await _reject_model_selection(client, chat_id)
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.transcription_fallback_provider = provider
        config.transcription_fallback_model = normalized_model
        await session.commit()
    from ai_incident_manager import reconcile_incidents_for_ai_config
    await reconcile_incidents_for_ai_config(session_maker=async_session_maker)
    await show_audio_fallback_screen(client, chat_id)


async def show_audio_fallback_model(client: MaxApiClient, chat_id: int) -> None:
    config = await _get_config()
    provider = normalize_transcription_provider(getattr(config, "transcription_fallback_provider", None))
    if not provider or provider not in get_capability_providers("transcription_fallback"):
        await show_audio_fallback_models(client, chat_id)
        return
    current_model = str(getattr(config, "transcription_fallback_model", None) or "").strip()
    models_hint = format_audio_models_hint_html(provider, channel="transcription_fallback")
    await client.send_message(
        chat_id=chat_id,
        text=f"Выберите модель аудио резерва для <b>{html.escape(provider)}</b>:\n{models_hint}",
        attachments=inline_keyboard(_audio_fallback_model_rows(provider, current_model)),
    )


async def start_set_audio_limit(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int) -> None:
    config = await _get_config()
    await start_set_int(
        client,
        states,
        chat_id,
        user_id,
        "admin_ai_set_audio_limit",
        "max_voice_duration_sec",
        format_audio_limit_prompt_html(config, platform="max"),
        cancel_callback="admin_ai_cancel_audio_limit",
    )


async def cancel_prompt_input(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int) -> None:
    await states.clear(user_id)
    await show_settings(client, chat_id)


async def start_set_kie_threshold(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int) -> None:
    await states.set(user_id, chat_id, "admin_ai_set_kie_threshold", {})
    await client.send_message(
        chat_id=chat_id,
        text="Введите порог остатка кредитов KIE для оповещения (0 = выключено, например 100.0):",
    )


async def save_kie_threshold(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, text: str) -> None:
    try:
        value = float(text.strip().replace(",", "."))
        if value < 0:
            raise ValueError
    except ValueError:
        await client.send_message(chat_id=chat_id, text="Введите число не меньше 0.")
        return
    async with async_session_maker() as session:
        config = await _ensure_session_config(session)
        config.kie_credit_alert_threshold = value
        await session.commit()
    await states.clear(user_id)
    await show_keys(client, chat_id)


async def start_set_kie_field(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, field: str) -> None:
    if field not in KIE_EXTRA_FIELDS:
        await client.send_message(chat_id=chat_id, text="Недопустимое поле настройки KIE.")
        return
    cancel_callback = "admin_ai_cancel_set_key"
    await states.set(user_id, chat_id, "admin_ai_set_key", {"field": field, "provider": "KIE_extra", "cancel_callback": cancel_callback})
    label = KIE_EXTRA_FIELDS[field]
    await client.send_message(
        chat_id=chat_id,
        text=f"Введите новое значение для {label}:",
        attachments=_prompt_input_keyboard(cancel_callback),
    )
