from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

os.environ.setdefault("BOT_TOKEN", "test")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

from provider_models import (
    ALL_PROVIDERS,
    APP_DISABLED_OR_MIGRATED_MODELS,
    PROVIDER_CLAUDE,
    PROVIDER_DEEPGRAM,
    PROVIDER_DEEPSEEK,
    PROVIDER_GEMINI,
    PROVIDER_KIE,
    PROVIDER_OPENAI,
    PROVIDER_PERPLEXITY,
    RETIRED_UPSTREAM_MODELS,
    SELECTABLE_VISION_MODELS,
    ModelUnavailableError,
    build_telegram_model_callback_data,
    ensure_model_available,
    get_capability_providers,
    get_perplexity_catalog_state,
    get_selectable_models,
    resolve_telegram_model_callback,
    validate_model_selection,
)


class _SessionContext:
    def __init__(self, config=None, user=None):
        self.config = config
        self.user = user
        self.committed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, model, key):
        from database import AIConfig

        return self.config if model is AIConfig else None

    async def scalar(self, statement):
        return self.user

    async def execute(self, statement):
        return _Rows([])

    def add(self, item):
        pass

    async def commit(self):
        self.committed = True


class _Rows:
    def __init__(self, rows):
        self._rows = list(rows)

    def all(self):
        return list(self._rows)

    def scalars(self):
        return self


class _MaxClient:
    def __init__(self):
        self.send_message = AsyncMock()


class _TelegramCallback:
    def __init__(self, data, *, with_message=False, user_id=1):
        self.data = data
        self.from_user = SimpleNamespace(id=user_id)
        self.answers = []
        if with_message:
            self.message = SimpleNamespace(edit_text=AsyncMock())

    async def answer(self, text="", **kwargs):
        self.answers.append((text, kwargs))


class _HttpResponse:
    def __init__(self, payload):
        self.status_code = 200
        self._payload = payload
        self.text = ""

    def json(self):
        return self._payload


class _HttpClient:
    def __init__(self, response):
        self.response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, *args, **kwargs):
        return self.response


def test_runtime_catalog_rejects_retired_disabled_unknown_and_cross_provider_models():
    invalid_values = (
        (PROVIDER_GEMINI, "gemini-2.0-flash"),
        (PROVIDER_OPENAI, "gpt-4o"),
        (PROVIDER_OPENAI, "gemini-3.7-flash"),
        (PROVIDER_KIE, "not-a-real-kie-model"),
    )
    for provider, model in invalid_values:
        with pytest.raises(ModelUnavailableError):
            ensure_model_available(provider, model, channel="chat")

    assert RETIRED_UPSTREAM_MODELS
    assert APP_DISABLED_OR_MIGRATED_MODELS


def test_deepseek_legacy_alias_is_normalized_before_validation():
    assert validate_model_selection(PROVIDER_DEEPSEEK, "deepseek-reasoner") == "deepseek-flash"
    ensure_model_available(PROVIDER_DEEPSEEK, "deepseek-chat", channel="chat")


def test_gemini_preview_cannot_return_to_the_vision_picker_after_migration():
    assert "gemini-3-flash-preview" not in SELECTABLE_VISION_MODELS[PROVIDER_GEMINI]
    assert "gemini-3-flash-preview" not in get_selectable_models(PROVIDER_GEMINI, channel="vision")

    from sqlalchemy import create_engine, text
    from database import _migrate_ai_config_models

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE ai_config (
                id INTEGER PRIMARY KEY,
                openai_model VARCHAR,
                claude_model VARCHAR,
                gemini_model VARCHAR,
                deepseek_model VARCHAR,
                vision_provider VARCHAR,
                vision_model VARCHAR,
                fallback_provider VARCHAR,
                fallback_model VARCHAR,
                image_generation_provider VARCHAR,
                image_generation_model VARCHAR,
                image_edit_provider VARCHAR,
                image_edit_model VARCHAR
            )
        """))
        conn.execute(text("""
            INSERT INTO ai_config (
                id, openai_model, claude_model, gemini_model, deepseek_model,
                vision_provider, vision_model, fallback_provider, fallback_model
            ) VALUES (
                1, 'gpt-5.6-terra', 'claude-sonnet-5', 'gemini-3.7-flash',
                'deepseek-v4-flash', 'Gemini', 'gemini-3-flash-preview', NULL, NULL
            )
        """))
        _migrate_ai_config_models(conn)
        migrated = conn.execute(text("SELECT vision_model FROM ai_config WHERE id = 1")).scalar_one()

    assert migrated == "gemini-3.7-flash"
    assert migrated in get_selectable_models(PROVIDER_GEMINI, channel="vision")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "channel",
    ("chat", "fallback", "vision", "vision_fallback", "image_gen", "image_edit", "transcription", "transcription_fallback"),
)
async def test_all_telegram_ai_model_callbacks_are_bounded_and_catalog_bound(channel, monkeypatch):
    import handlers

    monkeypatch.setattr(
        handlers,
        "refresh_perplexity_catalog",
        AsyncMock(side_effect=lambda *args, **kwargs: get_perplexity_catalog_state()),
    )

    def _config_for(provider):
        fields = {f"{item.lower()}_model": None for item in ALL_PROVIDERS}
        fields.update(
            provider=provider,
            fallback_provider=provider,
            fallback_model=None,
            vision_provider=provider,
            vision_model=None,
            vision_fallback_provider=provider,
            vision_fallback_model=None,
            image_generation_provider=provider,
            image_generation_model=None,
            image_edit_provider=provider,
            image_edit_model=None,
            transcription_provider=provider,
            transcription_fallback_provider=provider,
            transcription_fallback_model=None,
            openai_transcription_model=None,
            kie_transcription_model=None,
            deepgram_model=None,
        )
        return SimpleNamespace(**fields)

    async def _render_markup(handler, data, provider):
        session = _SessionContext(config=_config_for(provider))
        monkeypatch.setattr(handlers, "async_session_maker", lambda: session)
        monkeypatch.setattr(handlers, "is_admin", AsyncMock(return_value=True))
        callback = _TelegramCallback(data, with_message=True)
        await handler(callback)
        assert callback.message.edit_text.await_count == 1, (handler.__name__, provider, data, callback.answers)
        return callback.message.edit_text.await_args.kwargs["reply_markup"]

    async def _render_perplexity_pages(handler, prefix, provider):
        markups = []
        page_cb = f"{prefix}0"
        visited = set()
        while page_cb and page_cb not in visited:
            visited.add(page_cb)
            markup = await _render_markup(handler, page_cb, provider)
            markups.append((f"{handler.__name__}:{page_cb}", markup))
            next_btn = next(
                (
                    btn
                    for row in markup.inline_keyboard
                    for btn in row
                    if btn.text == "Далее ➡️" and btn.callback_data
                ),
                None,
            )
            page_cb = next_btn.callback_data if next_btn else None
        return markups

    all_oversized = []
    all_legacy = []
    all_mismatches = []

    def _collect_rendered_keyboard_issues(screen_label, provider, markups, expected_models):
        resolved_models = set()
        for label, markup in markups:
            assert markup is not None and markup.inline_keyboard, (screen_label, label, provider)
            for row in markup.inline_keyboard:
                for button in row:
                    cb = button.callback_data
                    if cb is None:
                        continue
                    byte_len = len(cb.encode("utf-8"))
                    if not (1 <= byte_len <= 64):
                        all_oversized.append((screen_label, label, provider, byte_len, cb))
                    if cb.startswith("admin_ai_main_chat_set_model_"):
                        all_legacy.append((screen_label, label, provider, cb))
                    if cb.startswith("ai_m_"):
                        resolved = resolve_telegram_model_callback(cb)
                        assert resolved is not None, (label, provider, cb)
                        assert resolved[:2] == (provider, channel), (label, provider, channel, resolved)
                        resolved_models.add(resolved[2])
        if resolved_models != set(expected_models):
            all_mismatches.append((screen_label, provider, channel, sorted(resolved_models), sorted(expected_models)))

    for provider in get_capability_providers(channel):
        expected_models = get_selectable_models(provider, channel=channel)
        assert expected_models, (channel, provider)
        for model in expected_models:
            callback_data = build_telegram_model_callback_data(provider, channel, model)
            assert 1 <= len(callback_data.encode("utf-8")) <= 64
            assert resolve_telegram_model_callback(callback_data) == (provider, channel, model)

        if channel == "chat":
            main_markup = await _render_markup(
                handlers.open_main_chat_model_picker, "admin_ai_main_chat_model", provider
            )
            main_screens = [("open_main_chat_model_picker", main_markup)]
            if provider == PROVIDER_PERPLEXITY:
                main_callbacks = {
                    btn.callback_data
                    for row in main_markup.inline_keyboard
                    for btn in row
                    if btn.callback_data
                }
                if "ai_ppx_mc_presets" in main_callbacks and hasattr(handlers, "show_perplexity_main_chat_presets"):
                    main_screens.append((
                        "show_perplexity_main_chat_presets",
                        await _render_markup(handlers.show_perplexity_main_chat_presets, "ai_ppx_mc_presets", provider),
                    ))
                if "ai_ppx_mc_models:0" in main_callbacks and hasattr(handlers, "show_perplexity_main_chat_models"):
                    main_screens.extend(
                        await _render_perplexity_pages(
                            handlers.show_perplexity_main_chat_models, "ai_ppx_mc_models:", provider
                        )
                    )
            _collect_rendered_keyboard_issues("main_chat", provider, main_screens, expected_models)

            if provider == PROVIDER_PERPLEXITY:
                provider_screens = [
                    (
                        "view_perplexity_presets",
                        await _render_markup(handlers.view_perplexity_presets, "ai_ppx_presets", provider),
                    ),
                    *(await _render_perplexity_pages(handlers.view_perplexity_models, "ai_ppx_models:", provider)),
                ]
            else:
                provider_screens = [(
                    "view_provider_model_choices",
                    await _render_markup(
                        handlers.view_provider_model_choices, f"view_provider_models_{provider}", provider
                    ),
                )]
            _collect_rendered_keyboard_issues("provider_settings", provider, provider_screens, expected_models)
        elif channel == "fallback":
            fb_markup = await _render_markup(handlers.open_fallback_model_picker, "admin_ai_fallback_model", provider)
            fb_screens = [("open_fallback_model_picker", fb_markup)]
            if provider == PROVIDER_PERPLEXITY:
                fb_screens.append((
                    "show_perplexity_fallback_presets",
                    await _render_markup(handlers.show_perplexity_fallback_presets, "ai_ppx_fb_presets", provider),
                ))
                fb_screens.extend(
                    await _render_perplexity_pages(
                        handlers.show_perplexity_fallback_models, "ai_ppx_fb_models:", provider
                    )
                )
            _collect_rendered_keyboard_issues("fallback", provider, fb_screens, expected_models)
        elif channel == "vision_fallback":
            markup = await _render_markup(
                handlers.open_vision_fallback_model_picker, "admin_ai_vision_fallback_model", provider
            )
            _collect_rendered_keyboard_issues("vision_fallback", provider, [("open_vision_fallback_model_picker", markup)], expected_models)
        elif channel == "transcription":
            markup = await _render_markup(handlers.open_audio_model_picker, "admin_audio_model", provider)
            _collect_rendered_keyboard_issues("transcription", provider, [("open_audio_model_picker", markup)], expected_models)
            if provider == PROVIDER_DEEPGRAM:
                dg_markup = await _render_markup(
                    handlers.view_provider_model_choices, f"view_provider_models_{provider}", provider
                )
                _collect_rendered_keyboard_issues("provider_settings", provider, [("view_provider_model_choices", dg_markup)], expected_models)
        elif channel == "transcription_fallback":
            markup = await _render_markup(
                handlers.open_audio_fallback_model_picker, "admin_ai_audio_fallback_model", provider
            )
            _collect_rendered_keyboard_issues(
                "transcription_fallback", provider, [("open_audio_fallback_model_picker", markup)], expected_models
            )
        elif channel == "vision":
            markup = await _render_markup(handlers.admin_change_vision_model_list, "admin_change_vision_model", provider)
            _collect_rendered_keyboard_issues("vision", provider, [("admin_change_vision_model_list", markup)], expected_models)
        elif channel == "image_gen":
            markup = await _render_markup(
                handlers.admin_change_image_generation_model_list, "admin_change_image_generation_model", provider
            )
            _collect_rendered_keyboard_issues("image_gen", provider, [("admin_change_image_generation_model_list", markup)], expected_models)
        elif channel == "image_edit":
            markup = await _render_markup(
                handlers.admin_change_image_edit_model_list, "admin_change_image_edit_model", provider
            )
            _collect_rendered_keyboard_issues("image_edit", provider, [("admin_change_image_edit_model_list", markup)], expected_models)


    assert not all_oversized, f"{channel}: callback_data exceeds 1-64 UTF-8 bytes ({len(all_oversized)} total): {all_oversized}"
    assert not all_legacy, f"{channel}: legacy manual model callbacks found ({len(all_legacy)} total): {all_legacy}"
    assert not all_mismatches, f"{channel}: rendered catalog mismatches: {all_mismatches}"


def test_longest_kie_image_generation_callback_resolves_exact_model():
    model = "bytedance/seedream-v4-text-to-image"
    callback_data = build_telegram_model_callback_data(PROVIDER_KIE, "image_gen", model)

    assert len(callback_data.encode("utf-8")) <= 64
    assert resolve_telegram_model_callback(callback_data) == (PROVIDER_KIE, "image_gen", model)
    assert validate_model_selection(PROVIDER_KIE, model, channel="image_gen") == model


@pytest.mark.asyncio
async def test_telegram_legacy_callback_fails_closed_against_current_provider(monkeypatch):
    import handlers

    config = SimpleNamespace(
        fallback_provider=PROVIDER_OPENAI,
        fallback_model="gpt-5.6-terra",
    )
    session = _SessionContext(config=config)
    monkeypatch.setattr(handlers, "async_session_maker", lambda: session)
    monkeypatch.setattr(handlers, "is_admin", AsyncMock(return_value=True))

    callback = _TelegramCallback("save_fallback_model_gemini-3.7-flash")
    await handlers.save_fallback_model(callback)

    assert not session.committed
    assert config.fallback_provider == PROVIDER_OPENAI
    assert config.fallback_model == "gpt-5.6-terra"
    assert callback.answers[0][1]["show_alert"] is True


@pytest.mark.asyncio
async def test_telegram_compact_callback_persists_exact_kie_image_generation_pair(monkeypatch):
    import handlers

    model = "bytedance/seedream-v4-text-to-image"
    config = SimpleNamespace(
        image_generation_provider=PROVIDER_OPENAI,
        image_generation_model="gpt-image-2",
    )
    session = _SessionContext(config=config)
    monkeypatch.setattr(handlers, "async_session_maker", lambda: session)
    monkeypatch.setattr(handlers, "is_admin", AsyncMock(return_value=True))

    callback = _TelegramCallback(build_telegram_model_callback_data(PROVIDER_KIE, "image_gen", model))
    await handlers.handle_compact_model_callback(callback)

    assert session.committed
    assert config.image_generation_provider == PROVIDER_KIE
    assert config.image_generation_model == model
    assert callback.answers[0][1].get("show_alert") is None


@pytest.mark.asyncio
async def test_telegram_stale_compact_callback_does_not_write(monkeypatch):
    import handlers

    config = SimpleNamespace(
        image_generation_provider=PROVIDER_OPENAI,
        image_generation_model="gpt-image-2",
    )
    session = _SessionContext(config=config)
    monkeypatch.setattr(handlers, "async_session_maker", lambda: session)
    monkeypatch.setattr(handlers, "is_admin", AsyncMock(return_value=True))

    callback = _TelegramCallback("ai_m_g_" + ("0" * 32))
    await handlers.handle_compact_model_callback(callback)

    assert not session.committed
    assert config.image_generation_provider == PROVIDER_OPENAI
    assert config.image_generation_model == "gpt-image-2"
    assert callback.answers[0][1]["show_alert"] is True


@pytest.mark.asyncio
async def test_max_provider_bound_and_legacy_callbacks_fail_closed(monkeypatch):
    from max_messenger_bot.services import admin_ai

    config = SimpleNamespace(
        fallback_provider=PROVIDER_GEMINI,
        fallback_model="gemini-3.7-flash",
        vision_provider=PROVIDER_CLAUDE,
        vision_model="claude-sonnet-5",
    )
    session = _SessionContext(config=config)
    client = _MaxClient()
    monkeypatch.setattr(admin_ai, "async_session_maker", lambda: session)
    monkeypatch.setattr(admin_ai, "show_keys", AsyncMock())

    await admin_ai.save_fallback_model(client, 1, PROVIDER_OPENAI, "gemini-3.7-flash")
    await admin_ai.set_vision_model(client, 1, "gemini-3.7-flash")

    assert not session.committed
    assert config.fallback_provider == PROVIDER_GEMINI
    assert config.fallback_model == "gemini-3.7-flash"
    assert config.vision_provider == PROVIDER_CLAUDE
    assert config.vision_model == "claude-sonnet-5"
    assert client.send_message.await_count == 2


@pytest.mark.asyncio
async def test_max_temperature_zero_reaches_primary_and_fallback(monkeypatch):
    from max_messenger_bot import ai

    user = SimpleNamespace(
        id=1,
        current_topic_id=None,
        current_dialogue_id=1,
        current_topic=None,
        response_length="normal",
        name="Test",
        first_name="Test",
        gender="unknown",
    )
    config = SimpleNamespace(
        provider="Gemini",
        gemini_api_key="primary-key",
        gemini_model="gemini-3.7-flash",
        openai_api_key="fallback-key",
        openai_model="gpt-5.6-terra",
        fallback_provider="OpenAI",
        fallback_model="gpt-5.6-terra",
        allow_fallback=True,
        temperature=0.0,
        system_prompt="SYSTEM",
        shared_prompt_block="",
        context_limit_first=2,
        context_limit_recent=10,
        memory_mode="reset",
        preserve_topic_context=False,
    )
    session = _SessionContext(config=config, user=user)
    monkeypatch.setattr(ai, "async_session_maker", lambda: session)
    import automation_engine
    monkeypatch.setattr(automation_engine, "build_runtime_automation_context", AsyncMock(return_value=""))
    primary = AsyncMock(side_effect=ai.AIServiceError("primary failed"))
    fallback = AsyncMock(return_value="fallback answer")
    monkeypatch.setattr(ai, "_call_gemini", primary)
    monkeypatch.setattr(ai, "_call_openai", fallback)

    result = await ai.get_ai_response(1, "question")

    assert result == "fallback answer"
    assert primary.await_args.args[4] is None
    assert fallback.await_args.args[3] is None


@pytest.mark.asyncio
async def test_timeout_reaches_openai_gemini_deepseek_claude_and_kie(monkeypatch):
    import ai_integration

    openai_client = AsyncMock()
    openai_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
    )
    with patch.object(ai_integration, "AsyncOpenAI", return_value=openai_client) as factory:
        await ai_integration._call_openai_api(
            "key", "gpt-5.6-terra", [], "", "", timeout=37.0
        )
    assert factory.call_args.kwargs["timeout"] == 37.0

    gemini_http = _HttpClient(_HttpResponse({
        "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
    }))
    with patch.object(ai_integration.httpx, "AsyncClient", return_value=gemini_http) as factory:
        await ai_integration._call_gemini_api(
            "key", "gemini-3.7-flash", [{"role": "user", "content": "question"}], "", "", timeout=37.0
        )
    assert factory.call_args.kwargs["timeout"] == 37.0

    deepseek_transport = Mock()
    deepseek_client = AsyncMock()
    deepseek_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
    )
    with (
        patch.object(ai_integration.httpx, "AsyncClient", return_value=deepseek_transport) as http_factory,
        patch.object(ai_integration, "AsyncOpenAI", return_value=deepseek_client),
    ):
        await ai_integration._call_deepseek_api(
            "key", "deepseek-v4-flash", [], "", "", timeout=37.0
        )
    assert http_factory.call_args.kwargs["timeout"] == 37.0

    from tests.anthropic_stream_helpers import attach_anthropic_stream
    claude_client = AsyncMock()
    claude_client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(text="ok")]
    )
    attach_anthropic_stream(claude_client)
    with patch.object(ai_integration.anthropic, "AsyncAnthropic", return_value=claude_client) as factory:
        await ai_integration._call_claude_api(
            "key", "claude-haiku-4-5-20251001", [], "", "", timeout=37.0
        )
    assert factory.call_args.kwargs["timeout"] == 37.0

    kie_http = _HttpClient(_HttpResponse({
        "choices": [{"message": {"content": "ok"}}],
    }))
    with patch.object(ai_integration.httpx, "AsyncClient", return_value=kie_http) as factory:
        await ai_integration._call_kie_chat(
            "key", "https://kie.example", "gemini-3-flash", [], "", "", timeout=37.0
        )
    assert factory.call_args.kwargs["timeout"] == 37.0


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ("telegram", "max"))
async def test_kie_chat_rejects_cross_provider_model_before_http(surface):
    if surface == "telegram":
        import ai_integration as module

        call = module._call_kie_chat
        args = ("key", "https://kie.example", "gpt-5.6-terra", [], "", "")
    else:
        from max_messenger_bot import ai as module

        call = module._call_kie_text_chat
        args = ("key", "https://kie.example", "gpt-5.6-terra", [], "", 0.0)

    with patch.object(module.httpx, "AsyncClient", side_effect=AssertionError("HTTP must not start")) as factory:
        with pytest.raises(ModelUnavailableError):
            await call(*args)
    assert factory.call_count == 0
