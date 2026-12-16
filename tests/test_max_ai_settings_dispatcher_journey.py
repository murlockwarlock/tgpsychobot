import os

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

os.environ.setdefault("BOT_TOKEN", "test")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

from database import AIConfig, Base, BotAddressingConfig, BotGeneralConfig, BotSystemMessage
from max_messenger_bot.api import MaxApiClient
from max_messenger_bot.app import MaxBotApplication
from max_messenger_bot import app as max_app_module
from max_messenger_bot.keyboards import callback_button, inline_keyboard
from max_messenger_bot.services import admin_ai as max_admin_ai
from max_messenger_bot.services import admin_system_messages as max_system_messages
from max_messenger_bot.storage import StorageBase
from provider_models import get_capability_providers
from system_messages import (
    SYSTEM_MESSAGE_CATALOG,
    SYSTEM_MESSAGE_PAGE_SIZE,
    parse_system_message_callback,
    system_message_page_count,
    system_message_callback_data,
)


@pytest_asyncio.fixture
async def max_settings_db(monkeypatch):
    monkeypatch.setenv("BOT_INSTANCE_ID", "max_id519010411655_bot_new")
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr("ai_incident_manager.async_session_maker", sessions)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        await connection.run_sync(StorageBase.metadata.create_all)
    async with sessions() as session:
        session.add(
            AIConfig(
                id=1,
                provider="Deepseek",
                deepseek_model="deepseek-flash",
                transcription_provider="OpenAI",
                vision_provider="Gemini",
                vision_model="gemini-3.7-flash",
                image_generation_provider="OpenAI",
                image_generation_model="gpt-image-2",
                image_edit_provider="KIE",
                image_edit_model="seedream/4.5-edit",
                allow_image_generation=False,
                allow_image_edit=False,
                allow_vision_fallback=False,
            )
        )
        await session.commit()
    yield sessions
    await engine.dispose()


def _max_buttons(attachments):
    return [
        button
        for attachment in (attachments or [])
        if attachment.get("type") == "inline_keyboard"
        for row in attachment.get("payload", {}).get("buttons", [])
        for button in row
        if isinstance(button, dict) and button.get("type") == "callback"
    ]


def _classify_max_callback(payload):
    navigation = (
        "admin_panel",
        "admin_ai_settings",
        "admin_ai_keys",
        "admin_ai_main_chat",
        "admin_ai_main_chat_provider",
        "admin_ai_main_chat_model",
        "admin_ai_model_settings",
        "admin_ai_model_reasoning",
        "admin_ai_model_max_tokens",
        "admin_ai_model_temperature",
        "admin_ai_model_key",
        "admin_ai_model_choices",
        "admin_ai_models_",
        "admin_ai_provider_models_",
        "admin_ai_select_",
        "admin_ai_models_",
        "admin_ai_vision_fallback_models",
        "admin_ai_choose_capability_",
        "admin_ai_set_channel_model_",
        "admin_ai_set_model_",
        "admin_ai_cancel_",
        "admin_ai_text_fallback",
        "admin_ai_fallback_provider",
        "admin_ai_fallback_model",
        "admin_ai_vision_fallback",
        "admin_ai_vision_fallback_provider",
        "admin_ai_vision_fallback_model",
        "admin_ai_audio",
        "admin_ai_vision",
        "admin_ai_image_generation",
        "admin_ai_image_edit",
        "admin_ai_common",
        "admin_ai_provider_models_",
        "admin_ai_ppx_",
        "admin_ai_fb_ppx_",
        "admin_ai_fb_max_tokens",
        "admin_ai_fb_reasoning",
    )
    mutation = (
        "admin_ai_fb_reasoning_save_",
        "admin_ai_provider_",
        "admin_ai_key_",
        "admin_ai_reasoning_",
        "admin_ai_main_chat_set_model_",
        "admin_ai_model_max_tokens_",
        "admin_ai_model_reasoning_",
        "admin_ai_model_temperature_",
        "admin_ai_model_key_",
        "admin_ai_set_kie_",
        "admin_ai_toggle_",
        "admin_ai_set_context_",
        "admin_ai_set_audio_limit",
        "admin_ai_set_primary_timeout",
        "admin_ai_set_fallback_timeout",
        "admin_ai_cycle_memory_scope",
        "admin_ai_image_generation_models",
        "admin_ai_image_edit_models",
        "admin_ai_vision_models",
        "admin_ai_fallback_models",
        "admin_ai_set_fallback_provider_",
        "admin_ai_save_fallback_",
        "admin_ai_set_vision_model_",
        "admin_ai_set_image_gen_model_",
        "admin_ai_set_image_edit_model_",
        "admin_ai_set_vision_fallback_provider_",
        "admin_ai_save_vision_fallback_",
        "admin_ai_set_audio_fallback_provider_",
        "admin_ai_save_audio_fallback_",
        "admin_ai_vision_fallback_models",
        "admin_ai_fallback_toggle",
        "admin_ai_vision_fallback_toggle",
        "admin_ai_image_generation_toggle",
            "admin_ai_image_edit_toggle",
            "admin_ai_deepseek_proxy",
        )
    if payload.startswith(navigation) or payload.startswith(mutation):
        return "mutation" if payload.startswith(mutation) else "navigation"
    if payload.startswith("ai_retry:"):
        return "external"
    raise AssertionError(f"unclassified changed MAX AI callback: {payload}")


def _validate_max_payload(path, json_data):
    if path in {"/messages", "/answers"} and json_data is not None:
        assert isinstance(json_data, dict)
        body = json_data.get("text")
        if body is not None:
            assert isinstance(body, str)
        nested = json_data.get("message")
        if isinstance(nested, dict) and nested.get("text") is not None:
            assert isinstance(nested["text"], str)
        for attachment in json_data.get("attachments", []):
            assert attachment.get("type") == "inline_keyboard"
            buttons = attachment.get("payload", {}).get("buttons")
            assert isinstance(buttons, list)
            for row in buttons:
                assert isinstance(row, list)
                for button in row:
                    assert isinstance(button.get("text"), str)
                    assert isinstance(button.get("payload"), str)


@pytest.mark.asyncio
async def test_max_ai_settings_use_real_app_callback_journeys(max_settings_db, monkeypatch):
    monkeypatch.setattr(max_admin_ai, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())

    captured = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 1
    classified_callbacks = set()
    visible_callback_count = 0
    classified_callback_count = 0
    model_picker_back_passes = 0
    journey_counts = {
        "api_keys": 0,
        "text_fallback": 0,
        "vision_fallback": 0,
        "text_fallback_model_back": 0,
        "vision_fallback_model_back": 0,
        "api_key_back": 0,
        "deepseek_proxy": 0,
        "deepseek_reasoning": 0,
        "deepseek_reasoning_back": 0,
    }

    def classify_visible(attachments):
        nonlocal visible_callback_count, classified_callback_count
        for button in _max_buttons(attachments):
            visible_callback_count += 1
            _classify_max_callback(button["payload"])
            classified_callback_count += 1
            classified_callbacks.add(button["payload"])

    async def send_admin_command(command):
        nonlocal update_id
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": command},
                "recipient": {"chat_id": 1001},
                "sender": {"user_id": 1001, "name": "Admin"},
            },
        })
        return captured[-1]["body"]

    async def press(payload, attachments):
        nonlocal update_id
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": payload,
                "sender": {"user_id": 1001, "name": "Admin"},
            },
            "message": {
                "mid": "admin-message",
                "recipient": {"chat_id": 1001},
                "body": {"attachments": attachments},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert messages, payload
        return messages[-1]["body"]

    root = await send_admin_command("/admin")
    assert "Добро пожаловать в админ-панель MAX" in root["text"]
    ai = await press("admin_ai_settings", root.get("attachments", []))
    assert "Настройки ИИ" in ai["text"]
    keys = await press("admin_ai_keys", ai.get("attachments", []))
    assert "Провайдеры и модели" in keys["text"]
    classify_visible(keys.get("attachments"))

    key_buttons = _max_buttons(keys.get("attachments"))
    key_buttons_only = [button for button in key_buttons if button["payload"].startswith("admin_ai_key_")]
    model_buttons = [button for button in key_buttons if button["payload"].startswith("admin_ai_models_")]
    assert len(key_buttons_only) == 8
    assert len(model_buttons) == 8
    rows = keys["attachments"][0]["payload"]["buttons"]
    assert all(len(row) == 2 for row in rows[:8])
    assert all(len(row) == 1 for row in rows[8:])

    key_fields = {
        "Deepseek": "deepseek_api_key",
        "Claude": "claude_api_key",
        "Gemini": "gemini_api_key",
        "OpenAI": "openai_api_key",
        "KIE": "kie_api_key",
        "OpenRouter": "openrouter_api_key",
        "Perplexity": "perplexity_api_key",
        "Deepgram": "deepgram_api_key",
    }
    for button in key_buttons_only:
        provider = button["payload"].replace("admin_ai_key_", "", 1)
        secret = f"max-isolated-{provider.lower()}-key"
        prompt = await press(button["payload"], keys.get("attachments", []))
        assert "API key" in prompt["text"]
        keys = await send_admin_command(secret)
        assert "Провайдеры и модели" in keys["text"]
        async with max_settings_db() as session:
            config = await session.get(AIConfig, 1)
            assert getattr(config, key_fields[provider]) == secret
        detail = await press(f"admin_ai_models_{provider}", keys.get("attachments", []))
        assert provider in detail["text"]
        back = next(item for item in _max_buttons(detail.get("attachments", [])) if item["payload"] == "admin_ai_keys")
        keys = await press(back["payload"], detail.get("attachments", []))
        assert "Провайдеры и модели" in keys["text"]
        journey_counts["api_keys"] += 1
        journey_counts["api_key_back"] += 1
        classify_visible(keys.get("attachments"))
    assert journey_counts["api_keys"] == 8

    chat_providers = {payload.replace("admin_ai_models_", "", 1) for payload in (button["payload"] for button in model_buttons)}
    assert "Deepgram" in chat_providers
    chat_providers.discard("Deepgram")
    assert len(chat_providers) == 7
    for button in model_buttons:
        provider = button["payload"].replace("admin_ai_models_", "", 1)
        detail = await press(button["payload"], keys.get("attachments", []))
        assert provider in detail["text"]
        detail_buttons = _max_buttons(detail.get("attachments"))
        classify_visible(detail.get("attachments"))
        if provider != "Deepgram":
            assert any(item["payload"] == f"admin_ai_model_max_tokens_{provider}" for item in detail_buttons)
            prompt = await press(f"admin_ai_model_max_tokens_{provider}", detail.get("attachments", []))
            assert "Авто" in prompt["text"]
            classify_visible(prompt.get("attachments"))
            saved = await send_admin_command("Авто")
            assert provider in saved["text"] and "Max tokens" in saved["text"]
            classify_visible(saved.get("attachments"))
        else:
            saved = detail
        model_screen = await press(f"admin_ai_provider_models_{provider}", saved.get("attachments", []))
        classify_visible(model_screen.get("attachments"))
        choices = _max_buttons(model_screen.get("attachments"))
        assert choices, provider
        model_back = next(item for item in choices if item["payload"] == f"admin_ai_models_{provider}")
        detail = await press(model_back["payload"], model_screen.get("attachments", []))
        assert provider in detail["text"]
        model_picker_back_passes += 1
        model_screen = await press(f"admin_ai_provider_models_{provider}", detail.get("attachments", []))
        classify_visible(model_screen.get("attachments"))
        choices = _max_buttons(model_screen.get("attachments"))
        selected = await press(choices[0]["payload"], model_screen.get("attachments", []))
        assert provider in selected["text"]
        classify_visible(selected.get("attachments"))
        keys = await press("admin_ai_keys", selected.get("attachments", []))

    deepseek_detail = await press("admin_ai_models_Deepseek", keys.get("attachments", []))
    classify_visible(deepseek_detail.get("attachments"))
    proxy_button = next(item for item in _max_buttons(deepseek_detail.get("attachments", [])) if item["payload"] == "admin_ai_deepseek_proxy")
    async with max_settings_db() as session:
        config = await session.get(AIConfig, 1)
        proxy_before = bool(config.use_proxy)
    deepseek_detail = await press(proxy_button["payload"], deepseek_detail.get("attachments", []))
    classify_visible(deepseek_detail.get("attachments"))
    async with max_settings_db() as session:
        config = await session.get(AIConfig, 1)
        assert bool(config.use_proxy) is not proxy_before
    journey_counts["deepseek_proxy"] += 1
    keys = await press("admin_ai_keys", deepseek_detail.get("attachments", []))
    deepseek_detail = await press("admin_ai_models_Deepseek", keys.get("attachments", []))
    deepseek_detail = await press("admin_ai_deepseek_proxy", deepseek_detail.get("attachments", []))
    classify_visible(deepseek_detail.get("attachments"))
    async with max_settings_db() as session:
        config = await session.get(AIConfig, 1)
        assert bool(config.use_proxy) is proxy_before

    reasoning_picker = await press("admin_ai_model_reasoning_Deepseek", deepseek_detail.get("attachments", []))
    classify_visible(reasoning_picker.get("attachments"))
    reasoning_choices = [
        item
        for item in _max_buttons(reasoning_picker.get("attachments"))
        if item["payload"].startswith("admin_ai_reasoning_Deepseek_")
    ]
    assert {item["payload"].rsplit("_", 1)[-1] for item in reasoning_choices} == {"auto", "none", "low", "high", "max"}
    reasoning_back = next(item for item in _max_buttons(reasoning_picker.get("attachments")) if item["payload"] == "admin_ai_models_Deepseek")
    deepseek_detail = await press(reasoning_back["payload"], reasoning_picker.get("attachments", []))
    journey_counts["deepseek_reasoning_back"] += 1
    reasoning_picker = await press("admin_ai_model_reasoning_Deepseek", deepseek_detail.get("attachments", []))
    max_reasoning = next(item for item in _max_buttons(reasoning_picker.get("attachments")) if item["payload"] == "admin_ai_reasoning_Deepseek_max")
    deepseek_detail = await press(max_reasoning["payload"], reasoning_picker.get("attachments", []))
    classify_visible(deepseek_detail.get("attachments"))
    assert "Reasoning: <b>Max</b>" in deepseek_detail["text"]
    journey_counts["deepseek_reasoning"] += 1
    keys = await press("admin_ai_keys", deepseek_detail.get("attachments", []))
    deepseek_detail = await press("admin_ai_models_Deepseek", keys.get("attachments", []))
    assert "Reasoning: <b>Max</b>" in deepseek_detail["text"]
    keys = await press("admin_ai_keys", deepseek_detail.get("attachments", []))
    assert journey_counts["deepseek_proxy"] == 1
    assert journey_counts["deepseek_reasoning"] == 1
    assert journey_counts["deepseek_reasoning_back"] == 1

    picker_callbacks = {
        "admin_ai_select_transcription_provider": "transcription",
        "admin_ai_select_vision_provider": "vision",
        "admin_ai_select_image_generation_provider": "image_gen",
        "admin_ai_select_image_edit_provider": "image_edit",
    }
    for picker_payload, channel in picker_callbacks.items():
        picker = await press(picker_payload, keys.get("attachments", []))
        classify_visible(picker.get("attachments"))
        providers = [
            button
            for button in _max_buttons(picker.get("attachments"))
            if button["payload"].startswith("admin_ai_choose_capability_")
        ]
        expected = set(get_capability_providers(channel))
        assert expected <= {button["payload"].rsplit("_", 1)[-1] for button in providers}
        for provider_button in providers:
            chosen = await press(provider_button["payload"], picker.get("attachments", []))
            classify_visible(chosen.get("attachments"))
            if provider_button["payload"].endswith("_None"):
                if channel == "transcription":
                    assert "Аудио" in chosen["text"]
                    assert "выключено" in chosen["text"]
                    keys = await press("admin_ai_keys", chosen.get("attachments", []))
                else:
                    keys = chosen
                    assert "Провайдеры и модели" in keys["text"]
                continue
            model_choice = _max_buttons(chosen.get("attachments"))[0]
            keys = await press(model_choice["payload"], chosen.get("attachments", []))
            classify_visible(keys.get("attachments"))
            heading_title = {
                "transcription": "Аудио",
                "vision": "Vision",
                "image_gen": "Генерация",
                "image_edit": "Редактирование",
            }[channel]
            assert heading_title in keys["text"], (channel, provider_button["payload"], model_choice["payload"])
            picker = await press(picker_payload, keys.get("attachments", []))

    fallback_providers = get_capability_providers("fallback")
    for expected_provider in fallback_providers:
        fallback = await press("admin_ai_text_fallback", keys.get("attachments", []))
        classify_visible(fallback.get("attachments"))
        provider_picker = await press("admin_ai_fallback_provider", fallback.get("attachments", []))
        classify_visible(provider_picker.get("attachments"))
        provider_buttons = [
            item
            for item in _max_buttons(provider_picker.get("attachments"))
            if item["payload"].startswith("admin_ai_set_fallback_provider_")
        ]
        assert {item["payload"].replace("admin_ai_set_fallback_provider_", "", 1) for item in provider_buttons} == set(fallback_providers)
        provider_button = next(
            item
            for item in provider_buttons
            if item["payload"] == f"admin_ai_set_fallback_provider_{expected_provider}"
        )
        model_picker = await press(provider_button["payload"], provider_picker.get("attachments", []))
        classify_visible(model_picker.get("attachments"))
        if expected_provider == "Perplexity":
            category_picker = model_picker
            model_back = next(item for item in _max_buttons(category_picker.get("attachments")) if item["payload"] == "admin_ai_text_fallback")
            fallback = await press(model_back["payload"], category_picker.get("attachments", []))
            assert "Резерв текста" in fallback["text"]
            journey_counts["text_fallback_model_back"] += 1
            category_picker = await press("admin_ai_fallback_model", fallback.get("attachments", []))
            classify_visible(category_picker.get("attachments"))
            presets_screen = await press("admin_ai_fb_ppx_presets", category_picker.get("attachments", []))
            classify_visible(presets_screen.get("attachments"))
            model_buttons = [
                item
                for item in _max_buttons(presets_screen.get("attachments"))
                if item["payload"].startswith(f"admin_ai_save_fallback_{expected_provider}_")
            ]
            assert model_buttons
            selected_model_button = model_buttons[-1]
            selected_fallback_model = selected_model_button["payload"].replace(f"admin_ai_save_fallback_{expected_provider}_", "", 1)
            fallback = await press(selected_model_button["payload"], presets_screen.get("attachments", []))
        else:
            model_buttons = [
                item
                for item in _max_buttons(model_picker.get("attachments"))
                if item["payload"].startswith(f"admin_ai_save_fallback_{expected_provider}_")
            ]
            assert model_buttons
            model_back = next(item for item in _max_buttons(model_picker.get("attachments")) if item["payload"] == "admin_ai_text_fallback")
            fallback = await press(model_back["payload"], model_picker.get("attachments", []))
            assert "Резерв текста" in fallback["text"]
            journey_counts["text_fallback_model_back"] += 1
            model_picker = await press("admin_ai_fallback_model", fallback.get("attachments", []))
            classify_visible(model_picker.get("attachments"))
            model_buttons = [
                item
                for item in _max_buttons(model_picker.get("attachments"))
                if item["payload"].startswith(f"admin_ai_save_fallback_{expected_provider}_")
            ]
            selected_model_button = model_buttons[-1]
            selected_fallback_model = selected_model_button["payload"].replace(f"admin_ai_save_fallback_{expected_provider}_", "", 1)
            fallback = await press(selected_model_button["payload"], model_picker.get("attachments", []))
        classify_visible(fallback.get("attachments"))
        if "Включён" in fallback["text"]:
            fallback = await press("admin_ai_fallback_toggle", fallback.get("attachments", []))
            classify_visible(fallback.get("attachments"))
        assert "Выключен" in fallback["text"]
        fallback = await press("admin_ai_fallback_toggle", fallback.get("attachments", []))
        classify_visible(fallback.get("attachments"))
        assert "Включён" in fallback["text"]
        fallback = await press("admin_ai_fallback_toggle", fallback.get("attachments", []))
        classify_visible(fallback.get("attachments"))
        assert "Выключен" in fallback["text"]
        keys = await press("admin_ai_keys", fallback.get("attachments", []))
        fallback = await press("admin_ai_text_fallback", keys.get("attachments", []))
        classify_visible(fallback.get("attachments"))
        assert "Выключен" in fallback["text"]
        assert expected_provider in fallback["text"] and selected_fallback_model in fallback["text"]
        fallback = await press("admin_ai_fallback_toggle", fallback.get("attachments", []))
        classify_visible(fallback.get("attachments"))
        assert "Включён" in fallback["text"]
        assert expected_provider in fallback["text"] and selected_fallback_model in fallback["text"]
        keys = await press("admin_ai_keys", fallback.get("attachments", []))
        journey_counts["text_fallback"] += 1
    assert journey_counts["text_fallback"] == len(fallback_providers)

    for picker_payload, heading, channel in (
        ("admin_ai_audio", "Аудио", "transcription"),
        ("admin_ai_vision", "Vision", "vision"),
        ("admin_ai_image_generation", "Генерация", "image_gen"),
        ("admin_ai_image_edit", "Редактирование", "image_edit"),
    ):
        screen = await press(picker_payload, keys.get("attachments", []))
        classify_visible(screen.get("attachments"))
        assert heading in screen["text"]
        provider_picker = await press(
            {
                "admin_ai_audio": "admin_ai_select_transcription_provider",
                "admin_ai_vision": "admin_ai_select_vision_provider",
                "admin_ai_image_generation": "admin_ai_select_image_generation_provider",
                "admin_ai_image_edit": "admin_ai_select_image_edit_provider",
            }[picker_payload],
            screen.get("attachments", []),
        )
        classify_visible(provider_picker.get("attachments"))
        provider_buttons = [
            item for item in _max_buttons(provider_picker.get("attachments"))
            if item["payload"].startswith(f"admin_ai_choose_capability_{channel}_")
        ]
        assert provider_buttons, channel
        chosen = await press(provider_buttons[0]["payload"], provider_picker.get("attachments", []))
        classify_visible(chosen.get("attachments"))
        model_buttons_for_channel = _max_buttons(chosen.get("attachments"))
        if model_buttons_for_channel and not model_buttons_for_channel[0]["payload"].endswith("_None"):
            selected = next(item for item in model_buttons_for_channel if not item["payload"].endswith("_None"))
            chosen = await press(selected["payload"], chosen.get("attachments", []))
            classify_visible(chosen.get("attachments"))
        assert heading in chosen["text"]
        keys = await press("admin_ai_keys", chosen.get("attachments", []))

    vision_fallback_providers = get_capability_providers("vision_fallback")
    for expected_provider in vision_fallback_providers:
        vision_fallback = await press("admin_ai_vision_fallback", keys.get("attachments", []))
        classify_visible(vision_fallback.get("attachments"))
        provider_picker = await press("admin_ai_vision_fallback_provider", vision_fallback.get("attachments", []))
        classify_visible(provider_picker.get("attachments"))
        provider_buttons = [
            item
            for item in _max_buttons(provider_picker.get("attachments"))
            if item["payload"].startswith("admin_ai_set_vision_fallback_provider_")
        ]
        assert {item["payload"].replace("admin_ai_set_vision_fallback_provider_", "", 1) for item in provider_buttons} == set(vision_fallback_providers)
        provider_button = next(
            item
            for item in provider_buttons
            if item["payload"] == f"admin_ai_set_vision_fallback_provider_{expected_provider}"
        )
        model_picker = await press(provider_button["payload"], provider_picker.get("attachments", []))
        classify_visible(model_picker.get("attachments"))
        model_buttons = [
            item
            for item in _max_buttons(model_picker.get("attachments"))
            if item["payload"].startswith(f"admin_ai_save_vision_fallback_{expected_provider}_")
        ]
        assert model_buttons
        model_back = next(item for item in _max_buttons(model_picker.get("attachments")) if item["payload"] == "admin_ai_vision_fallback")
        vision_fallback = await press(model_back["payload"], model_picker.get("attachments", []))
        assert "Vision резерв" in vision_fallback["text"]
        journey_counts["vision_fallback_model_back"] += 1
        model_picker = await press("admin_ai_vision_fallback_model", vision_fallback.get("attachments", []))
        classify_visible(model_picker.get("attachments"))
        model_buttons = [
            item
            for item in _max_buttons(model_picker.get("attachments"))
            if item["payload"].startswith(f"admin_ai_save_vision_fallback_{expected_provider}_")
        ]
        selected_model_button = model_buttons[-1]
        selected_vision_model = selected_model_button["payload"].replace(f"admin_ai_save_vision_fallback_{expected_provider}_", "", 1)
        vision_fallback = await press(selected_model_button["payload"], model_picker.get("attachments", []))
        classify_visible(vision_fallback.get("attachments"))
        assert "Vision резерв" in vision_fallback["text"] and expected_provider in vision_fallback["text"]
        if "Включён" in vision_fallback["text"]:
            vision_fallback = await press("admin_ai_vision_fallback_toggle", vision_fallback.get("attachments", []))
            classify_visible(vision_fallback.get("attachments"))
        vision_fallback = await press("admin_ai_vision_fallback_toggle", vision_fallback.get("attachments", []))
        classify_visible(vision_fallback.get("attachments"))
        assert "Включён" in vision_fallback["text"]
        vision_fallback = await press("admin_ai_vision_fallback_toggle", vision_fallback.get("attachments", []))
        classify_visible(vision_fallback.get("attachments"))
        assert "Выключен" in vision_fallback["text"]
        keys = await press("admin_ai_keys", vision_fallback.get("attachments", []))
        vision_fallback = await press("admin_ai_vision_fallback", keys.get("attachments", []))
        classify_visible(vision_fallback.get("attachments"))
        assert "Выключен" in vision_fallback["text"]
        assert expected_provider in vision_fallback["text"] and selected_vision_model in vision_fallback["text"]
        vision_fallback = await press("admin_ai_vision_fallback_toggle", vision_fallback.get("attachments", []))
        classify_visible(vision_fallback.get("attachments"))
        assert "Включён" in vision_fallback["text"]
        assert expected_provider in vision_fallback["text"] and selected_vision_model in vision_fallback["text"]
        keys = await press("admin_ai_keys", vision_fallback.get("attachments", []))
        journey_counts["vision_fallback"] += 1
    assert journey_counts["vision_fallback"] == len(vision_fallback_providers)
    ai = await press("admin_ai_settings", keys.get("attachments", []))
    root = await press("admin_panel", ai.get("attachments", []))
    assert "Добро пожаловать" in root["text"]
    assert classified_callbacks
    assert model_picker_back_passes == 8
    assert classified_callback_count == visible_callback_count
    assert journey_counts["api_keys"] == 8
    assert journey_counts["text_fallback"] == len(get_capability_providers("fallback"))
    assert journey_counts["vision_fallback"] == len(get_capability_providers("vision_fallback"))
    assert journey_counts["deepseek_proxy"] == 1
    assert journey_counts["deepseek_reasoning"] == 1
    assert journey_counts["deepseek_reasoning_back"] == 1
    assert journey_counts["api_key_back"] == 8
    assert journey_counts["text_fallback_model_back"] == len(get_capability_providers("fallback"))
    assert journey_counts["vision_fallback_model_back"] == len(get_capability_providers("vision_fallback"))
    assert (
        model_picker_back_passes
        + journey_counts["api_key_back"]
        + journey_counts["text_fallback_model_back"]
        + journey_counts["vision_fallback_model_back"]
        + journey_counts["deepseek_reasoning_back"]
        == 30
    )


@pytest.mark.asyncio
async def test_max_openrouter_qwen_reasoning_is_a_real_attachment_journey(max_settings_db, monkeypatch):
    import httpx
    from database import Topic, User
    from max_messenger_bot import ai as max_ai
    from provider_models import resolve_reasoning_callback_token

    monkeypatch.setattr(max_admin_ai, "async_session_maker", max_settings_db)
    monkeypatch.setattr(max_ai, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())

    async with max_settings_db() as session:
        config = await session.get(AIConfig, 1)
        config.provider = "OpenRouter"
        config.openrouter_api_key = "sk-or-test-key"
        config.openrouter_model = "qwen/qwen3.8-27b"
        config.system_prompt = "Система"
        config.shared_prompt_block = ""
        config.memory_mode = "global"
        session.add(Topic(id=1, name="Тестовая тема", is_active=True, system_prompt="Система"))
        session.add(User(id=1001, first_name="Admin", name="Admin", current_topic_id=1, current_dialogue_id=1))
        await session.commit()

    captured = []
    wire_payloads = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 100
    classified_callbacks = {}
    executed_callbacks = set()

    def classify_visible(attachments):
        for button in _max_buttons(attachments):
            classified_callbacks[button["payload"]] = _classify_max_callback(button["payload"])

    async def spy_post(self, url, *args, **kwargs):
        wire_payloads.append(kwargs["json"])
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", spy_post)

    async def send_admin_command(command):
        nonlocal update_id
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": command},
                "recipient": {"chat_id": 1001},
                "sender": {"user_id": 1001, "name": "Admin"},
            },
        })
        return captured[-1]["body"]

    async def press(payload, attachments):
        nonlocal update_id
        visible = {button["payload"] for button in _max_buttons(attachments)}
        assert payload in visible
        executed_callbacks.add(payload)
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": payload,
                "sender": {"user_id": 1001, "name": "Admin"},
            },
            "message": {
                "mid": "admin-message",
                "recipient": {"chat_id": 1001},
                "body": {"attachments": attachments},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert messages, payload
        return messages[-1]["body"]

    root = await send_admin_command("/admin")
    ai = await press("admin_ai_settings", root.get("attachments", []))
    keys = await press("admin_ai_keys", ai.get("attachments", []))
    detail = await press("admin_ai_models_OpenRouter", keys.get("attachments", []))
    classify_visible(detail.get("attachments", []))
    reasoning_entry = next(
        button
        for button in _max_buttons(detail.get("attachments", []))
        if button["payload"].startswith("admin_ai_model_reasoning_r_")
    )
    picker = await press(reasoning_entry["payload"], detail.get("attachments", []))
    classify_visible(picker.get("attachments", []))
    choices = _max_buttons(picker.get("attachments", []))
    assert [button["text"] for button in choices[:-1]] == ["Авто", "Выкл", "Low", "Medium", "Max"]
    back_payload = choices[-1]["payload"]
    visible_modes = [(button["text"], button["payload"]) for button in choices[:-1]]
    assert resolve_reasoning_callback_token(dict(visible_modes)["Max"].replace("admin_ai_reasoning_", "", 1)) == (
        "OpenRouter",
        "qwen/qwen3.8-27b",
        "max",
    )
    for index, (label, mode_payload) in enumerate(visible_modes):
        if index:
            picker = await press(reasoning_entry["payload"], detail.get("attachments", []))
            classify_visible(picker.get("attachments", []))
        picker_choices = _max_buttons(picker.get("attachments", []))
        assert [button["text"] for button in picker_choices[:-1]] == ["Авто", "Выкл", "Low", "Medium", "Max"]
        assert next(button for button in picker_choices if button["text"] == label)["payload"] == mode_payload
        assert picker_choices[-1]["payload"] == back_payload
        detail = await press(mode_payload, picker.get("attachments", []))
        classify_visible(detail.get("attachments", []))
        assert f"Reasoning: <b>{label}</b>" in detail["text"]
        async with max_settings_db() as session:
            settings = await max_admin_ai.resolve_model_settings(
                session,
                "OpenRouter",
                "qwen/qwen3.8-27b",
                "chat",
            )
            assert settings.reasoning_effort == {"Авто": "auto", "Выкл": "none", "Low": "low", "Medium": "medium", "Max": "max"}[label]
        assert await max_ai.get_ai_response(
            1001,
            f"MAX {label}",
            track_user_activity=False,
            minutes_since_last_visit=1,
            minutes_since_last_message=1,
        ) == "ok"
        payload = wire_payloads[-1]
        assert payload["model"] == "qwen/qwen3.8-27b"
        expected_reasoning = {
            "Авто": None,
            "Выкл": {"effort": "none", "exclude": True},
            "Low": {"effort": "low", "exclude": True},
            "Medium": {"effort": "medium", "exclude": True},
            "Max": {"effort": "xhigh", "exclude": True},
        }[label]
        if expected_reasoning is None:
            assert "reasoning" not in payload
            assert "provider" not in payload
        else:
            assert payload["reasoning"] == expected_reasoning
            assert payload["provider"] == {"require_parameters": True}
        assert "extra_body" not in payload
        assert "reasoning_effort" not in payload
        picker = await press(reasoning_entry["payload"], detail.get("attachments", []))
        classify_visible(picker.get("attachments", []))
        back = next(button for button in _max_buttons(picker.get("attachments", [])) if button["text"] == "⬅️ Назад")
        assert back["payload"] == back_payload
        detail = await press(back["payload"], picker.get("attachments", []))
        assert f"Reasoning: <b>{label}</b>" in detail["text"]

    assert {payload for _, payload in visible_modes} <= executed_callbacks
    assert reasoning_entry["payload"] in executed_callbacks
    assert back_payload in executed_callbacks
    assert classified_callbacks[reasoning_entry["payload"]] == "mutation"
    assert all(classified_callbacks[payload] == "mutation" for _, payload in visible_modes)
    assert classified_callbacks[back_payload] == "navigation"

    model_picker = await press("admin_ai_provider_models_OpenRouter", detail.get("attachments", []))
    classify_visible(model_picker.get("attachments", []))
    non_reasoning = next(
        button
        for button in _max_buttons(model_picker.get("attachments", []))
        if button["text"] == "Qwen3 VL 235B Instruct"
    )
    detail = await press(non_reasoning["payload"], model_picker.get("attachments", []))
    classify_visible(detail.get("attachments", []))
    assert "qwen/qwen3-vl-235b-a22b-instruct" in detail["text"]
    assert "Reasoning:" not in detail["text"]
    assert not any(
        button["payload"].startswith("admin_ai_model_reasoning")
        for button in _max_buttons(detail.get("attachments", []))
    )
    assert await max_ai.get_ai_response(
        1001,
        "MAX Qwen VL",
        track_user_activity=False,
        minutes_since_last_visit=1,
        minutes_since_last_message=1,
    ) == "ok"
    assert wire_payloads[-1]["model"] == "qwen/qwen3-vl-235b-a22b-instruct"
    assert "reasoning" not in wire_payloads[-1]
    assert "provider" not in wire_payloads[-1]

    model_picker = await press("admin_ai_provider_models_OpenRouter", detail.get("attachments", []))
    classify_visible(model_picker.get("attachments", []))
    qwen_reasoning = next(
        button
        for button in _max_buttons(model_picker.get("attachments", []))
        if "Qwen3.8 27B" in button["text"]
    )
    detail = await press(qwen_reasoning["payload"], model_picker.get("attachments", []))
    classify_visible(detail.get("attachments", []))
    assert "Reasoning: <b>Max</b>" in detail["text"]
    assert await max_ai.get_ai_response(
        1001,
        "MAX Qwen restored",
        track_user_activity=False,
        minutes_since_last_visit=1,
        minutes_since_last_message=1,
    ) == "ok"
    assert wire_payloads[-1]["model"] == "qwen/qwen3.8-27b"
    assert wire_payloads[-1]["reasoning"] == {"effort": "xhigh", "exclude": True}
    assert wire_payloads[-1]["provider"] == {"require_parameters": True}


@pytest.mark.parametrize(
    ("model", "friendly_name", "modes"),
    [
        ("qwen/qwen3.7-plus", "Qwen3.7 Plus", [("Авто", "auto"), ("Выкл", "none"), ("Вкл", "enabled")]),
        ("qwen/qwen3.8-27b", "Qwen3.8 27B", [("Авто", "auto"), ("Выкл", "none"), ("Low", "low"), ("Medium", "medium"), ("Max", "max")]),
        ("deepseek/deepseek-v4-flash", "DeepSeek V4 Flash", [("Авто", "auto"), ("Выкл", "none"), ("High", "high"), ("Max", "max")]),
        ("deepseek/deepseek-v4-pro", "DeepSeek V4 Pro", [("Авто", "auto"), ("Выкл", "none"), ("High", "high"), ("Max", "max")]),
        ("deepseek/deepseek-v4.1-flash", "DeepSeek V4.1 Flash", [("Авто", "auto"), ("Выкл", "none"), ("Low", "low"), ("High", "high"), ("Max", "max")]),
    ],
)
@pytest.mark.asyncio
async def test_max_openrouter_reasoning_modes_have_real_scoped_wire_journeys(
    max_settings_db,
    monkeypatch,
    model,
    friendly_name,
    modes,
):
    import httpx
    from database import Topic, User
    from max_messenger_bot import ai as max_ai
    from provider_models import resolve_reasoning_callback_token

    monkeypatch.setattr(max_admin_ai, "async_session_maker", max_settings_db)
    monkeypatch.setattr(max_ai, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())

    async with max_settings_db() as session:
        config = await session.get(AIConfig, 1)
        config.provider = "OpenRouter"
        config.openrouter_api_key = "sk-or-test-key"
        config.openrouter_model = model
        config.system_prompt = "Система"
        config.shared_prompt_block = ""
        config.memory_mode = "global"
        session.add(Topic(id=1, name="Тестовая тема", is_active=True, system_prompt="Система"))
        session.add(User(id=1001, first_name="Admin", name="Admin", current_topic_id=1, current_dialogue_id=1))
        await session.commit()

    captured = []
    wire_payloads = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    async def spy_post(self, url, *args, **kwargs):
        wire_payloads.append(kwargs["json"])
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "ok"}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", spy_post)
    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 8000
    classified_callbacks = {}
    executed_callbacks = set()

    def classify_visible(attachments):
        for button in _max_buttons(attachments):
            classified_callbacks[button["payload"]] = _classify_max_callback(button["payload"])

    async def press(payload, attachments):
        nonlocal update_id
        visible = {button["payload"] for button in _max_buttons(attachments)}
        assert payload in visible
        executed_callbacks.add(payload)
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": payload,
                "sender": {"user_id": 1001, "name": "Admin"},
            },
            "message": {
                "mid": "admin-message",
                "recipient": {"chat_id": 1001},
                "body": {"attachments": attachments},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert messages, payload
        return messages[-1]["body"]

    update_id += 1
    await app.handle_update({
        "update_type": "message_created",
        "update_id": update_id,
        "message": {
            "body": {"text": "/admin"},
            "recipient": {"chat_id": 1001},
            "sender": {"user_id": 1001, "name": "Admin"},
        },
    })
    root = captured[-1]["body"]
    ai = await press("admin_ai_settings", root.get("attachments", []))
    keys = await press("admin_ai_keys", ai.get("attachments", []))
    detail = await press("admin_ai_models_OpenRouter", keys.get("attachments", []))
    model_picker = await press("admin_ai_provider_models_OpenRouter", detail.get("attachments", []))
    model_picker_buttons = _max_buttons(model_picker.get("attachments", []))
    classify_visible(model_picker.get("attachments", []))
    model_button = next(button for button in model_picker_buttons if friendly_name in button["text"])
    detail = await press(model_button["payload"], model_picker.get("attachments", []))
    assert f"<code>{model}</code>" in detail["text"]
    classify_visible(detail.get("attachments", []))
    reasoning_entry = next(
        button
        for button in _max_buttons(detail.get("attachments", []))
        if button["payload"].startswith("admin_ai_model_reasoning_r_")
    )
    picker = await press(reasoning_entry["payload"], detail.get("attachments", []))
    classify_visible(picker.get("attachments", []))
    picker_buttons = _max_buttons(picker.get("attachments", []))
    assert [button["text"] for button in picker_buttons[:-1]] == [label for label, _ in modes]
    back_payload = picker_buttons[-1]["payload"]
    assert back_payload == "admin_ai_models_OpenRouter"
    mode_callbacks = {button["text"]: button["payload"] for button in picker_buttons[:-1]}
    for label, value in modes:
        if value != modes[0][1]:
            picker = await press(reasoning_entry["payload"], detail.get("attachments", []))
            classify_visible(picker.get("attachments", []))
        current_buttons = _max_buttons(picker.get("attachments", []))
        assert [button["text"] for button in current_buttons[:-1]] == [label for label, _ in modes]
        assert current_buttons[-1]["payload"] == back_payload
        detail = await press(mode_callbacks[label], picker.get("attachments", []))
        classify_visible(detail.get("attachments", []))
        assert f"Reasoning: <b>{label}</b>" in detail["text"]
        async with max_settings_db() as session:
            settings = await max_admin_ai.resolve_model_settings(session, "OpenRouter", model, "chat")
            assert settings.reasoning_effort == value
        assert await max_ai.get_ai_response(
            1001,
            f"MAX {model} {value}",
            track_user_activity=False,
            minutes_since_last_visit=1,
            minutes_since_last_message=1,
        ) == "ok"
        payload = wire_payloads[-1]
        assert payload["model"] == model
        if value == "auto":
            assert "reasoning" not in payload
            assert "provider" not in payload
        elif model == "qwen/qwen3.7-plus" and value == "none":
            assert payload["reasoning"] == {"enabled": False}
            assert payload["provider"] == {"require_parameters": True}
        elif model == "qwen/qwen3.7-plus" and value == "enabled":
            assert payload["reasoning"] == {"enabled": True, "exclude": True}
            assert payload["provider"] == {"require_parameters": True}
        else:
            assert payload["reasoning"] == {
                "effort": (
                    "xhigh"
                    if value == "max" and model in {
                        "qwen/qwen3.8-27b",
                        "deepseek/deepseek-v4-flash",
                        "deepseek/deepseek-v4-pro",
                    }
                    else value
                ),
                "exclude": True,
            }
            assert payload["provider"] == {"require_parameters": True}
        assert "extra_body" not in payload
        assert "reasoning_effort" not in payload
        picker = await press(reasoning_entry["payload"], detail.get("attachments", []))
        classify_visible(picker.get("attachments", []))
        current_buttons = _max_buttons(picker.get("attachments", []))
        assert current_buttons[-1]["payload"] == back_payload
        detail = await press(back_payload, picker.get("attachments", []))
        assert f"Reasoning: <b>{label}</b>" in detail["text"]

    assert set(mode_callbacks.values()) <= executed_callbacks
    assert reasoning_entry["payload"] in executed_callbacks
    assert back_payload in executed_callbacks
    assert classified_callbacks[reasoning_entry["payload"]] == "mutation"
    assert all(classified_callbacks[payload] == "mutation" for payload in mode_callbacks.values())
    assert classified_callbacks[back_payload] == "navigation"


@pytest.mark.asyncio
async def test_max_unresolved_reasoning_token_is_rejected_without_scope_mutation(max_settings_db, monkeypatch):
    from database import AIModelSettings
    from provider_models import build_reasoning_callback_token

    monkeypatch.setattr(max_admin_ai, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())

    async with max_settings_db() as session:
        config = await session.get(AIConfig, 1)
        config.provider = "OpenRouter"
        config.deepseek_model = "deepseek-v4-pro"
        config.openrouter_model = "qwen/qwen3.8-27b"
        session.add_all([
            AIModelSettings(
                provider="Deepseek",
                model="deepseek-v4-pro",
                channel="chat",
                reasoning_effort="high",
            ),
            AIModelSettings(
                provider="OpenRouter",
                model="qwen/qwen3.8-27b",
                channel="chat",
                reasoning_effort="max",
            ),
        ])
        await session.commit()

    captured = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    valid_token = build_reasoning_callback_token("OpenRouter", "qwen/qwen3.8-27b", "max")
    unresolved_token = "r_" + "0" * 32
    assert valid_token != unresolved_token

    await app.handle_update({
        "update_type": "message_callback",
        "update_id": 900,
        "callback": {
            "callback_id": "cb-900",
            "payload": f"admin_ai_reasoning_{unresolved_token}",
            "sender": {"user_id": 1001, "name": "Admin"},
        },
        "message": {
            "mid": "admin-message",
            "recipient": {"chat_id": 1001},
            "body": {"attachments": []},
        },
    })

    async with max_settings_db() as session_check:
        deepseek = await session_check.scalar(
            select(AIModelSettings).where(
                AIModelSettings.provider == "Deepseek",
                AIModelSettings.model == "deepseek-v4-pro",
                AIModelSettings.channel == "chat",
            )
        )
        openrouter = await session_check.scalar(
            select(AIModelSettings).where(
                AIModelSettings.provider == "OpenRouter",
                AIModelSettings.model == "qwen/qwen3.8-27b",
                AIModelSettings.channel == "chat",
            )
        )
        config = await session_check.get(AIConfig, 1)
        assert deepseek.reasoning_effort == "high"
        assert openrouter.reasoning_effort == "max"
        assert config.provider == "OpenRouter"
        assert config.openrouter_model == "qwen/qwen3.8-27b"

    answers = [item for item in captured if item["path"] == "/answers"]
    assert answers, captured
    assert answers[-1]["body"].get("notification") == "Кнопка устарела. Откройте настройки модели заново."

    await app.handle_update({
        "update_type": "message_callback",
        "update_id": 901,
        "callback": {
            "callback_id": "cb-901",
            "payload": "admin_ai_reasoning_NotAProvider_max",
            "sender": {"user_id": 1001, "name": "Admin"},
        },
        "message": {
            "mid": "admin-message",
            "recipient": {"chat_id": 1001},
            "body": {"attachments": []},
        },
    })
    answers = [item for item in captured if item["path"] == "/answers"]
    assert answers[-1]["body"].get("notification") == "Недействительная кнопка настройки reasoning."
    async with max_settings_db() as session_check:
        deepseek = await session_check.scalar(
            select(AIModelSettings).where(
                AIModelSettings.provider == "Deepseek",
                AIModelSettings.model == "deepseek-v4-pro",
                AIModelSettings.channel == "chat",
            )
        )
        openrouter = await session_check.scalar(
            select(AIModelSettings).where(
                AIModelSettings.provider == "OpenRouter",
                AIModelSettings.model == "qwen/qwen3.8-27b",
                AIModelSettings.channel == "chat",
            )
        )
        assert deepseek.reasoning_effort == "high"
        assert openrouter.reasoning_effort == "max"

    async with max_settings_db() as session_update:
        config = await session_update.get(AIConfig, 1)
        config.openrouter_model = "qwen/qwen3.7-plus"
        await session_update.commit()
    await app.handle_update({
        "update_type": "message_callback",
        "update_id": 902,
        "callback": {
            "callback_id": "cb-902",
            "payload": f"admin_ai_reasoning_{valid_token}",
            "sender": {"user_id": 1001, "name": "Admin"},
        },
        "message": {
            "mid": "admin-message",
            "recipient": {"chat_id": 1001},
            "body": {"attachments": []},
        },
    })
    messages = [item for item in captured if item["path"] == "/messages"]
    assert messages[-1]["body"]["text"] == "Модель изменилась. Настройки не изменены."
    async with max_settings_db() as session_check:
        openrouter = await session_check.scalar(
            select(AIModelSettings).where(
                AIModelSettings.provider == "OpenRouter",
                AIModelSettings.model == "qwen/qwen3.8-27b",
                AIModelSettings.channel == "chat",
            )
        )
        config = await session_check.get(AIConfig, 1)
        assert openrouter.reasoning_effort == "max"
        assert config.openrouter_model == "qwen/qwen3.7-plus"


async def _true_async():
    return True


@pytest.mark.asyncio
async def test_max_legacy_system_message_mutations_are_non_mutating(max_settings_db, monkeypatch):
    from max_messenger_bot.services import common as max_common

    monkeypatch.setattr(max_system_messages, "async_session_maker", max_settings_db)
    monkeypatch.setattr(max_common, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())

    async with max_settings_db() as session:
        session.add(BotSystemMessage(
            bot_scope="max",
            translation_key="ui.ai.busy",
            locale="ru",
            addressing_style="formal",
            text="ORIGINAL MAX TEXT",
        ))
        await session.commit()

    captured = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 2000

    async def send_message(text):
        nonlocal update_id
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": text},
                "recipient": {"chat_id": 1001},
                "sender": {"user_id": 1001, "name": "Admin"},
            },
        })

    async def press(payload):
        nonlocal update_id
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": payload,
                "sender": {"user_id": 1001, "name": "Admin"},
            },
            "message": {
                "mid": "admin-message",
                "recipient": {"chat_id": 1001},
                "body": {"attachments": []},
            },
        })

    await press("admin_system_edit:ui.ai.busy:ru:formal:0")
    await send_message("LEGACY MAX SAVE MUST NOT APPLY")
    await press("admin_system_save:ui.ai.busy:ru:formal:0")

    async with max_settings_db() as session:
        row = await session.scalar(
            select(BotSystemMessage).where(
                BotSystemMessage.bot_scope == "max",
                BotSystemMessage.translation_key == "ui.ai.busy",
                BotSystemMessage.locale == "ru",
                BotSystemMessage.addressing_style == "formal",
            )
        )
        assert row.text == "ORIGINAL MAX TEXT"

    await press("admin_system_reset:ui.ai.busy:ru:formal:0")
    async with max_settings_db() as session:
        row = await session.scalar(
            select(BotSystemMessage).where(
                BotSystemMessage.bot_scope == "max",
                BotSystemMessage.translation_key == "ui.ai.busy",
                BotSystemMessage.locale == "ru",
                BotSystemMessage.addressing_style == "formal",
            )
        )
        assert row.text == "ORIGINAL MAX TEXT"


@pytest.mark.asyncio
async def test_max_addressing_style_system_message_journey_uses_real_app_callbacks(max_settings_db, monkeypatch):
    from database import SubscriptionConfig, User
    from max_messenger_bot import ai as max_ai
    from max_messenger_bot.services import common as max_common

    monkeypatch.setattr(max_system_messages, "async_session_maker", max_settings_db)
    monkeypatch.setattr(max_ai, "async_session_maker", max_settings_db)
    monkeypatch.setattr(max_common, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())

    captured = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 1000

    async def send_message(text):
        nonlocal update_id
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": text},
                "recipient": {"chat_id": 1001},
                "sender": {"user_id": 1001, "name": "Admin"},
            },
        })
        return [item for item in captured if item["path"] == "/messages"][-1]["body"]

    async def press(payload):
        nonlocal update_id
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": payload,
                "sender": {"user_id": 1001, "name": "Admin"},
            },
            "message": {
                "mid": "admin-message",
                "recipient": {"chat_id": 1001},
                "body": {"attachments": []},
            },
        })
        return [item for item in captured if item["path"] == "/messages"][-1]["body"]

    root = await send_message("/admin")
    assert any(
        button["payload"] == "admin_general_settings"
        for attachment in root.get("attachments", [])
        for row in attachment.get("payload", {}).get("buttons", [])
        for button in row
    )
    general = await press("admin_general_settings")
    assert "Общие настройки" in general["text"]
    addressing_buttons = [
        button
        for button in _max_buttons(general.get("attachments"))
        if button["payload"] == "admin_general_toggle_addressing_style"
        or button["payload"].startswith("admin_general_set_addressing_")
    ]
    assert len(addressing_buttons) == 1
    assert addressing_buttons[0]["payload"] == "admin_general_toggle_addressing_style"
    assert "Ты" in addressing_buttons[0]["text"]
    formal = await press("admin_general_toggle_addressing_style")
    assert "Обращение: <b>Вы</b>" in formal["text"]
    async with max_settings_db() as session:
        assert (await session.get(BotAddressingConfig, "max")).addressing_style == "formal"
    informal = await press("admin_general_toggle_addressing_style")
    assert "Обращение: <b>Ты</b>" in informal["text"]
    async with max_settings_db() as session:
        assert (await session.get(BotAddressingConfig, "max")).addressing_style == "informal"
    formal = await press("admin_general_toggle_addressing_style")
    assert "Обращение: <b>Вы</b>" in formal["text"]

    await press("admin_system_messages")
    await press(system_message_callback_data("p", locale="ru", page=1))
    await press(system_message_callback_data("p", locale="ru", page=2))
    await press(system_message_callback_data("d", "ui.ai.busy", "ru", page=2))
    await press(system_message_callback_data("e", "ui.ai.busy", "ru", "formal", 2))
    await send_message("Пожалуйста, подождите — Ваш предыдущий запрос ещё выполняется.")
    saved = await press(system_message_callback_data("s", "ui.ai.busy", "ru", "formal", 2))
    assert "Ваш предыдущий запрос" in saved["text"]
    reopened = await press(system_message_callback_data("d", "ui.ai.busy", "ru", page=2))
    assert "Ваш предыдущий запрос" in reopened["text"]
    await press("admin_general_settings")

    await press(system_message_callback_data("p", locale="ru", page=3))
    await press(system_message_callback_data("p", locale="ru", page=4))
    await press(system_message_callback_data("d", "ui.navigation.continue_prompt", "ru", page=4))
    await press(system_message_callback_data("e", "ui.navigation.continue_prompt", "ru", "formal", 4))
    await send_message("MAX CONTINUE CUSTOM")
    saved_continue = await press(system_message_callback_data("s", "ui.navigation.continue_prompt", "ru", "formal", 4))
    assert "MAX CONTINUE CUSTOM" in saved_continue["text"]
    await press("admin_general_settings")
    continue_message = await press("svc:continue")
    assert continue_message["text"] == "MAX CONTINUE CUSTOM"
    direct_continue_message = await send_message("💬 Начать/продолжить диалог")
    assert direct_continue_message["text"] == "MAX CONTINUE CUSTOM"

    stale_key = "ui.ai.thinking"
    stale_edit = system_message_callback_data("e", stale_key, "ru", "formal", 0)
    stale_save = system_message_callback_data("s", stale_key, "ru", "formal", 0)
    stale_cancel = system_message_callback_data("c", stale_key, "ru", "formal", 0)
    await press(stale_edit)
    await send_message("MAX CANCELLED DRAFT")
    await press(stale_cancel)
    stale_result = await press(stale_save)
    assert "устарело" in stale_result["text"]

    await press(stale_edit)
    await send_message("MAX LOCALE DRAFT")
    await press(system_message_callback_data("l", locale="en", page=0))
    await press(stale_cancel)
    stale_result = await press(stale_save)
    assert "устарело" in stale_result["text"]

    await press(stale_edit)
    await send_message("MAX BACK DRAFT")
    await press("admin_general_settings")
    stale_result = await press(stale_save)
    assert "устарело" in stale_result["text"]

    async with max_settings_db() as session:
        assert await session.scalar(
            select(BotSystemMessage).where(
                BotSystemMessage.bot_scope == "max",
                BotSystemMessage.translation_key == stale_key,
                BotSystemMessage.addressing_style == "formal",
            )
        ) is None

    async with max_settings_db() as session:
        config = await session.get(AIConfig, 1)
        config.provider = "OpenRouter"
        config.openrouter_api_key = "sk-test-key"
        config.openrouter_model = "qwen/qwen3.7-plus"
        config.system_prompt = "Система администратора"
        session.add(User(
            id=1001,
            first_name="Иван",
            name="Иван",
            gender="male",
            accepted_disclaimer=True,
            current_dialogue_id=1,
        ))
        session.add(SubscriptionConfig(id=1, subscriptions_enabled=False))
        await session.commit()

    captured_layouts = []

    async def fake_dispatch(config, request_layout, **kwargs):
        captured_layouts.append(request_layout)
        return "Ответ MAX пользователю"

    monkeypatch.setattr(max_ai, "_dispatch_provider", fake_dispatch)
    messages_before_runtime = len([item for item in captured if item["path"] == "/messages"])
    await max_common.run_ai_dialogue(client, chat_id=1001, user_id=1001, prompt_text="Привет")
    runtime_messages = [
        item["body"]
        for item in captured[messages_before_runtime:]
        if item["path"] == "/messages"
    ]
    assert any(item.get("text") == "Ответ MAX пользователю" for item in runtime_messages)
    assert captured_layouts
    assert "ОБРАЩЕНИЕ: обращайся к пользователю на «Вы»" in "\n".join(captured_layouts[-1].runtime_context)


@pytest.mark.asyncio
async def test_max_system_message_ux_journey_uses_real_keyboard_and_payloads(max_settings_db, monkeypatch):
    from max_messenger_bot.services import common as max_common

    monkeypatch.setattr(max_system_messages, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())
    monkeypatch.setattr(max_common, "async_session_maker", max_settings_db)

    captured = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 4000

    def inspect_body(body):
        buttons = _max_buttons(body.get("attachments", []))
        assert buttons
        for button in buttons:
            assert len(button["payload"].encode("utf-8")) <= 64
            assert "ui." not in button["text"]
        return buttons

    async def send_message(text):
        nonlocal update_id
        before = len([item for item in captured if item["path"] == "/messages"])
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": text},
                "recipient": {"chat_id": 1002},
                "sender": {"user_id": 1002, "name": "Admin"},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert len(messages) > before
        body = messages[-1]["body"]
        inspect_body(body)
        return body

    async def press(body, predicate):
        nonlocal update_id
        button = next(button for button in inspect_body(body) if predicate(button))
        before = len([item for item in captured if item["path"] == "/messages"])
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": button["payload"],
                "sender": {"user_id": 1002, "name": "Admin"},
            },
            "message": {
                "mid": "visible-admin-screen",
                "recipient": {"chat_id": 1002},
                "body": {"attachments": body.get("attachments", [])},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert len(messages) > before
        rendered = messages[-1]["body"]
        inspect_body(rendered)
        return rendered

    root = await send_message("/admin")
    general = await press(root, lambda button: button["payload"] == "admin_general_settings")
    system_list = await press(general, lambda button: button["payload"] == "admin_system_messages")
    assert "Сообщения бота · страница 1/2" in system_list["text"]
    system_list = await press(
        system_list,
        lambda button: parse_system_message_callback(button["payload"])
        and parse_system_message_callback(button["payload"])["action"] == "p"
        and parse_system_message_callback(button["payload"])["page"] == "1",
    )
    assert "Сообщения бота · страница 2/2" in system_list["text"]
    rows = next(
        attachment["payload"]["buttons"]
        for attachment in system_list["attachments"]
        if attachment["type"] == "inline_keyboard"
    )
    assert any({button["text"] for button in row} == {"⬅️ Назад"} for row in rows)
    assert "Язык: <b>Русский</b>" in system_list["text"]
    assert all(
        parse_system_message_callback(button["payload"]) is None
        or parse_system_message_callback(button["payload"]).get("key") != "ui.access.subscription_required"
        for button in inspect_body(system_list)
    )
    target = next(
        button
        for button in inspect_body(system_list)
        if parse_system_message_callback(button["payload"])
        and parse_system_message_callback(button["payload"])["action"] == "d"
        and parse_system_message_callback(button["payload"])["key"] == "ui.ai.busy"
    )
    detail = await press(system_list, lambda button: button["payload"] == target["payload"])
    assert "Предыдущий запрос ещё выполняется" in detail["text"]
    assert "ui.ai.busy" not in detail["text"]
    editor = await press(
        detail,
        lambda button: parse_system_message_callback(button["payload"])
        and parse_system_message_callback(button["payload"])["action"] == "e"
        and parse_system_message_callback(button["payload"])["style"] == "formal",
    )
    assert "Язык: <b>Русский</b>" in editor["text"]
    await send_message("MAX formal custom busy")
    draft = [item for item in captured if item["path"] == "/messages"][-1]["body"]
    saved_detail = await press(
        draft,
        lambda button: parse_system_message_callback(button["payload"])
        and parse_system_message_callback(button["payload"])["action"] == "s",
    )
    assert "MAX formal custom busy" in saved_detail["text"]
    async with max_settings_db() as session:
        saved = await session.scalar(
            select(BotSystemMessage).where(
                BotSystemMessage.bot_scope == "max",
                BotSystemMessage.translation_key == "ui.ai.busy",
                BotSystemMessage.locale == "ru",
                BotSystemMessage.addressing_style == "formal",
            )
        )
        assert saved.text == "MAX formal custom busy"

    system_list = await press(
        saved_detail,
        lambda button: parse_system_message_callback(button["payload"])
        and parse_system_message_callback(button["payload"])["action"] == "p",
    )
    assert "Сообщения бота · страница 2/2" in system_list["text"]
    assert "Язык: <b>Русский</b>" in system_list["text"]
    detail = await press(system_list, lambda button: button["payload"] == target["payload"])
    assert "MAX formal custom busy" in detail["text"]
    system_list = await press(
        detail,
        lambda button: parse_system_message_callback(button["payload"])
        and parse_system_message_callback(button["payload"])["action"] == "p",
    )
    general = await press(system_list, lambda button: button["payload"] == "admin_general_settings")
    assert "Общие настройки" in general["text"]


@pytest.mark.asyncio
async def test_max_system_message_catalog_walks_every_real_editor_button(max_settings_db, monkeypatch):
    from max_messenger_bot.services import common as max_common

    monkeypatch.setattr(max_system_messages, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())
    monkeypatch.setattr(max_common, "async_session_maker", max_settings_db)

    captured = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 3000
    categories = {}

    def classify(payload):
        if payload in {
            "admin_general_settings",
            "admin_system_messages",
            "admin_panel",
            "admin_language_settings",
            "noop",
        }:
            return "navigation"
        if payload.startswith(("admin_general_toggle_", "admin_general_edit_", "admin_general_set_")):
            return "mutation"
        if payload.startswith("admin_main_collections_page_"):
            return "navigation"
        if payload.startswith("admin_"):
            if any(token in payload for token in ("delete", "reset", "remove")):
                return "destructive"
            if any(token in payload for token in ("set", "save", "toggle", "edit", "confirm")):
                return "mutation"
            return "navigation"
        parsed = parse_system_message_callback(payload)
        assert parsed is not None, payload
        if parsed["action"] == "r":
            return "destructive"
        if parsed["action"] in {"e", "s"}:
            return "mutation"
        if parsed["action"] in {"c", "d", "l", "p", "v"}:
            return "navigation"
        raise AssertionError(f"unclassified system-message callback: {payload}")

    def inspect_body(body):
        buttons = []
        for attachment in body.get("attachments", []):
            if attachment.get("type") != "inline_keyboard":
                continue
            for row in attachment.get("payload", {}).get("buttons", []):
                for button in row:
                    if button.get("type") == "link":
                        categories[button.get("url", "")] = "external"
                        continue
                    if button.get("type") != "callback":
                        continue
                    payload = button["payload"]
                    assert len(payload.encode("utf-8")) <= 64
                    assert "ui." not in button.get("text", "")
                    categories[payload] = classify(payload)
                    buttons.append(button)
        assert buttons
        return buttons

    async def send_message(text):
        nonlocal update_id
        before = len([item for item in captured if item["path"] == "/messages"])
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": text},
                "recipient": {"chat_id": 1002},
                "sender": {"user_id": 1002, "name": "Admin"},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert len(messages) > before, text
        return messages[-1]["body"]

    async def press(payload, *, expect_message=True):
        nonlocal update_id
        before_messages = len([item for item in captured if item["path"] == "/messages"])
        before_answers = len([item for item in captured if item["path"] == "/answers"])
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": payload,
                "sender": {"user_id": 1002, "name": "Admin"},
            },
            "message": {
                "mid": "system-message-editor",
                "recipient": {"chat_id": 1002},
                "body": {"attachments": []},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        if not expect_message:
            assert len([item for item in captured if item["path"] == "/answers"]) > before_answers
            return None
        assert len(messages) > before_messages, payload
        body = messages[-1]["body"]
        inspect_body(body)
        return body

    root = await send_message("/admin")
    general_button = next(button for button in inspect_body(root) if button["payload"] == "admin_general_settings")
    general = await press(general_button["payload"])
    system_button = next(button for button in inspect_body(general) if button["payload"] == "admin_system_messages")
    system_list = await press(system_button["payload"])
    total_pages = system_message_page_count("max")

    async def restore_page(target_page, current_list):
        current_page = 0
        while current_page < target_page:
            next_button = next(
                button
                for button in inspect_body(current_list)
                if parse_system_message_callback(button["payload"])
                and parse_system_message_callback(button["payload"])["action"] == "p"
                and int(parse_system_message_callback(button["payload"])["page"]) == current_page + 1
            )
            current_list = await press(next_button["payload"])
            current_page += 1
        return current_list

    for page in range(total_pages):
        if page:
            system_list = await restore_page(page, system_list)
        list_buttons = inspect_body(system_list)
        locale_buttons = [
            button
            for button in list_buttons
            if parse_system_message_callback(button["payload"])
            and parse_system_message_callback(button["payload"])["action"] == "l"
        ]
        assert locale_buttons == []
        list_buttons = inspect_body(system_list)
        item_buttons = [
            button
            for button in list_buttons
            if parse_system_message_callback(button["payload"])
            and parse_system_message_callback(button["payload"])["action"] == "d"
        ]
        for item_index, item_button in enumerate(item_buttons):
            detail = await press(item_button["payload"])
            detail_buttons = inspect_body(detail)
            for detail_button in detail_buttons:
                parsed = parse_system_message_callback(detail_button["payload"])
                if not parsed or parsed["action"] != "v":
                    continue
                preview = await press(detail_button["payload"])
                back_button = next(
                    button
                    for button in inspect_body(preview)
                    if parse_system_message_callback(button["payload"])
                    and parse_system_message_callback(button["payload"])["action"] == "d"
                )
                detail = await press(back_button["payload"])
            detail_buttons = inspect_body(detail)
            for detail_button in detail_buttons:
                parsed = parse_system_message_callback(detail_button["payload"])
                if not parsed or parsed["action"] != "e":
                    continue
                await press(detail_button["payload"])
                draft = await send_message(f"MAX CATALOG DRAFT {page} {item_index} {parsed['style']}")
                draft_buttons = inspect_body(draft)
                draft_action = "c" if parsed["style"] == "informal" else "s"
                draft_button = next(
                    button
                    for button in draft_buttons
                    if parse_system_message_callback(button["payload"])
                    and parse_system_message_callback(button["payload"])["action"] == draft_action
                )
                detail = await press(draft_button["payload"])
            detail_buttons = inspect_body(detail)
            for detail_button in detail_buttons:
                parsed = parse_system_message_callback(detail_button["payload"])
                if not parsed or parsed["action"] != "r":
                    continue
                detail = await press(detail_button["payload"])
            back_button = next(
                button
                for button in inspect_body(detail)
                if parse_system_message_callback(button["payload"])
                and parse_system_message_callback(button["payload"])["action"] == "p"
            )
            system_list = await press(back_button["payload"])

        list_buttons = inspect_body(system_list)
        page_buttons = [
            button
            for button in list_buttons
            if parse_system_message_callback(button["payload"])
            and parse_system_message_callback(button["payload"])["action"] == "p"
        ]
        for page_button in page_buttons:
            target = int(parse_system_message_callback(page_button["payload"])["page"])
            if target == page:
                continue
            target_list = await press(page_button["payload"])
            return_button = next(
                button
                for button in inspect_body(target_list)
                if parse_system_message_callback(button["payload"])
                and parse_system_message_callback(button["payload"])["action"] == "p"
                and int(parse_system_message_callback(button["payload"])["page"]) == page
            )
            system_list = await press(return_button["payload"])
        general_button = next(button for button in inspect_body(system_list) if button["payload"] == "admin_general_settings")
        general = await press(general_button["payload"])
        system_button = next(button for button in inspect_body(general) if button["payload"] == "admin_system_messages")
        system_list = await press(system_button["payload"])

    assert {category for category in categories.values()} >= {"navigation", "mutation", "destructive"}


@pytest.mark.asyncio
async def test_max_system_message_scope_matches_ru_only_runtime(max_settings_db, monkeypatch):
    monkeypatch.setattr(max_system_messages, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())

    captured = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 8000

    async def send_message(text):
        nonlocal update_id
        before = len([item for item in captured if item["path"] == "/messages"])
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": text},
                "recipient": {"chat_id": 1002},
                "sender": {"user_id": 1002, "name": "Admin"},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert len(messages) > before
        return messages[-1]["body"]

    async def press(body, payload):
        nonlocal update_id
        before = len([item for item in captured if item["path"] == "/messages"])
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": payload,
                "sender": {"user_id": 1002, "name": "Admin"},
            },
            "message": {
                "mid": "visible-admin-screen",
                "recipient": {"chat_id": 1002},
                "body": {"attachments": body.get("attachments", [])},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert len(messages) > before
        return messages[-1]["body"]

    root = await send_message("/admin")
    general = await press(root, "admin_general_settings")
    system_list = await press(general, "admin_system_messages")
    locale_buttons = [
        button
        for button in _max_buttons(system_list.get("attachments", []))
        if (parse_system_message_callback(button["payload"]) or {}).get("action") == "l"
    ]
    assert locale_buttons == []

    messages_before = len([item for item in captured if item["path"] == "/messages"])
    answers_before = len([item for item in captured if item["path"] == "/answers"])
    update_id += 1
    await app.handle_update({
        "update_type": "message_callback",
        "update_id": update_id,
        "callback": {
            "callback_id": f"cb-{update_id}",
            "payload": system_message_callback_data("l", locale="pt", page=0),
            "sender": {"user_id": 1002, "name": "Admin"},
        },
        "message": {
            "mid": "visible-admin-screen",
            "recipient": {"chat_id": 1002},
            "body": {"attachments": system_list.get("attachments", [])},
        },
    })
    assert len([item for item in captured if item["path"] == "/messages"]) == messages_before
    assert len([item for item in captured if item["path"] == "/answers"]) > answers_before


def _historical_max_system_message_screen(key, locale, style, page, protocol, screen):
    if screen == "editor":
        text = "✏️ <b>Редактирование сообщения</b>"
        label = "Отмена"
        payload = (
            system_message_callback_data("c", key, locale, style, page)
            if protocol == "compact"
            else f"admin_system_cancel:{key}:{locale}:{style}:{page}"
        )
    else:
        text = "💬 <b>Системное сообщение</b>"
        label = "◀️ К списку"
        payload = (
            system_message_callback_data("p", locale=locale, page=page)
            if protocol == "compact"
            else f"admin_system_messages_page:{page}:{locale}"
        )
    return {"text": text, "attachments": inline_keyboard([[callback_button(label, payload)]])}


@pytest.mark.parametrize("hidden_locale", ["en", "pt"])
@pytest.mark.parametrize("protocol", ["compact", "legacy"])
@pytest.mark.parametrize("screen", ["editor", "detail"])
@pytest.mark.asyncio
async def test_max_hidden_locale_cancel_returns_to_ru_list_and_clears_state(
    max_settings_db,
    monkeypatch,
    hidden_locale,
    protocol,
    screen,
):
    monkeypatch.setattr(max_system_messages, "async_session_maker", max_settings_db)
    monkeypatch.setattr("max_messenger_bot.storage.async_session_maker", max_settings_db)
    monkeypatch.setattr(max_app_module.common, "is_admin", lambda _user_id: _true_async())
    monkeypatch.setattr(max_app_module.common, "ensure_user", lambda *args, **kwargs: _true_async())

    key = "ui.ai.thinking"
    original_text = f"Сохранённый MAX текст {hidden_locale}"
    async with max_settings_db() as session:
        session.add(
            BotSystemMessage(
                bot_scope="max",
                translation_key=key,
                locale=hidden_locale,
                addressing_style="formal",
                text=original_text,
            )
        )
        await session.commit()
        rows_before = [
            (row.translation_key, row.locale, row.addressing_style, row.text)
            for row in (
                await session.scalars(
                    select(BotSystemMessage).where(
                        BotSystemMessage.bot_scope == "max",
                        BotSystemMessage.locale == hidden_locale,
                    )
                )
            ).all()
        ]

    captured = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        _validate_max_payload(path, json_data)
        captured.append({"method": method, "path": path, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": str(len(captured))}}}
        return {}

    client = MaxApiClient(token="test", base_url="http://max.test")
    client._request = fake_request
    app = MaxBotApplication(client=client)
    update_id = 9000
    max_user_id = 100_000_001_002

    async def send_message(text):
        nonlocal update_id
        before = len([item for item in captured if item["path"] == "/messages"])
        update_id += 1
        await app.handle_update({
            "update_type": "message_created",
            "update_id": update_id,
            "message": {
                "body": {"text": text},
                "recipient": {"chat_id": 1002},
                "sender": {"user_id": 1002, "name": "Admin"},
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert len(messages) > before
        return messages[-1]["body"]

    async def press(body, payload):
        nonlocal update_id
        buttons = _max_buttons(body.get("attachments", []))
        assert any(button["payload"] == payload for button in buttons), payload
        before_messages = len([item for item in captured if item["path"] == "/messages"])
        before_answers = len([item for item in captured if item["path"] == "/answers"])
        update_id += 1
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": update_id,
            "callback": {
                "callback_id": f"cb-{update_id}",
                "payload": payload,
                "sender": {"user_id": 1002, "name": "Admin"},
            },
            "message": {
                "mid": "visible-admin-screen",
                "recipient": {"chat_id": 1002},
                "body": {
                    "text": body.get("text", ""),
                    "attachments": body.get("attachments", []),
                },
            },
        })
        messages = [item for item in captured if item["path"] == "/messages"]
        assert len(messages) > before_messages
        assert len([item for item in captured if item["path"] == "/answers"]) > before_answers
        return messages[-1]["body"]

    def button(body, predicate):
        for item in _max_buttons(body.get("attachments", [])):
            assert len(item["payload"].encode("utf-8")) <= 64
        return next(item for item in _max_buttons(body.get("attachments", [])) if predicate(item))

    def has_locale_buttons(body):
        return [
            item
            for item in _max_buttons(body.get("attachments", []))
            if (parse_system_message_callback(item["payload"]) or {}).get("action") == "l"
        ]

    root = await send_message("/admin")
    general = await press(root, button(root, lambda item: item["payload"] == "admin_general_settings")["payload"])
    system_list = await press(general, button(general, lambda item: item["payload"] == "admin_system_messages")["payload"])
    assert has_locale_buttons(system_list) == []
    page_two = await press(
        system_list,
        button(
            system_list,
            lambda item: (parse_system_message_callback(item["payload"]) or {}).get("action") == "p"
            and (parse_system_message_callback(item["payload"]) or {}).get("page") == "1",
        )["payload"],
    )
    assert "Сообщения бота · страница 2/2" in page_two["text"]

    historical_screen = _historical_max_system_message_screen(
        key,
        hidden_locale,
        "formal",
        1,
        protocol,
        screen,
    )
    await app.states.set(
        max_user_id,
        1002,
        "max_system_message_edit",
        {"key": key, "locale": hidden_locale, "style": "formal", "page": 1, "draft": "Не сохранять"},
    )
    hidden_button = button(historical_screen, lambda item: item["text"] in {"Отмена", "◀️ К списку"})
    ru_list = await press(historical_screen, hidden_button["payload"])
    assert "Сообщения бота · страница 2/2" in ru_list["text"]
    assert "Язык: <b>Русский</b>" in ru_list["text"]
    assert has_locale_buttons(ru_list) == []
    assert all(not item["payload"].startswith("admin_system_") for item in _max_buttons(ru_list.get("attachments", [])))
    assert await app.states.get(max_user_id) is None

    ru_first_page = await press(
        ru_list,
        button(
            ru_list,
            lambda item: (parse_system_message_callback(item["payload"]) or {}).get("action") == "p"
            and (parse_system_message_callback(item["payload"]) or {}).get("page") == "0",
        )["payload"],
    )
    assert "Сообщения бота · страница 1/2" in ru_first_page["text"]
    general = await press(ru_first_page, button(ru_first_page, lambda item: item["payload"] == "admin_general_settings")["payload"])
    reopened = await press(general, button(general, lambda item: item["payload"] == "admin_system_messages")["payload"])
    assert "Сообщения бота · страница 1/2" in reopened["text"]
    assert "Язык: <b>Русский</b>" in reopened["text"]
    assert has_locale_buttons(reopened) == []
    assert all(not item["payload"].startswith("admin_system_") for item in _max_buttons(reopened.get("attachments", [])))

    async with max_settings_db() as session:
        rows_after = [
            (row.translation_key, row.locale, row.addressing_style, row.text)
            for row in (
                await session.scalars(
                    select(BotSystemMessage).where(
                        BotSystemMessage.bot_scope == "max",
                        BotSystemMessage.locale == hidden_locale,
                    )
                )
            ).all()
        ]
    assert rows_after == rows_before
