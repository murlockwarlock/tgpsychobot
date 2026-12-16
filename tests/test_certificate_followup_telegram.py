"""Telegram Dispatcher integration & admin UI tests for simplified post-issuance continuation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from unittest.mock import AsyncMock

os.environ.setdefault("BOT_TOKEN", "123456:TEST_BOT_TOKEN")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

from aiogram import Bot, Dispatcher
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError
from aiogram.methods import (
    AnswerCallbackQuery,
    EditMessageReplyMarkup,
    EditMessageText,
    GetFile,
    SendDocument,
    SendMessage,
    SendPhoto,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    Message,
    PhotoSize,
    Update,
    User as TelegramUser,
)
import pytest
import pytest_asyncio
from sqlalchemy import select

import ai_integration
from ai_integration import AIServiceError
from ai_request_context import (
    build_anthropic_system,
    build_gemini_contents,
    build_gemini_system_parts,
    build_openai_chat_messages,
    build_responses_input,
)
import automation_admin
import automation_events
import certificate_followup_service as cfs
from certificate_followup_service import (
    CONT_COMPLETED,
    CONT_FAILED,
    CONT_PENDING,
    CONT_SKIPPED,
    CONT_UNCERTAIN,
    CONTINUATION_FAILED_USER_MESSAGE,
    DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE,
    DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE,
    EVENT_PENDING,
    EVENT_RECORDED,
    LEGACY_CERT_BUTTON_MESSAGE,
    LEGACY_CERT_TEST_BUTTON_MESSAGE,
    STATUS_CERT_SENT,
    STATUS_COMPLETED,
    STATUS_FAILED_BEFORE_SEND,
    STATUS_LEGACY_FAILED,
    STATUS_UNCERTAIN,
    build_issued_snapshot,
    make_issuance_key,
    make_legacy_issuance_key,
    serialize_issued_snapshot,
    serialize_service_blocks,
)
import database
from database import (
    AIConfig,
    AILog,
    AutomationAction,
    AutomationCondition,
    AutomationConversationState,
    AutomationEvent,
    AutomationHandler,
    AutomationStepTransition,
    CertificateFollowupConfig,
    CertificateIssuanceReceipt,
    MediaLibrary,
    Message as DBMessage,
    TestConfig,
    TestQuestion,
    TestSession,
    Topic,
    User,
    media_collection_items,
)
import handlers
import media_templates
from media_template_admin import BUTTON_CONTRACTS
from media_template_renderer import bind_source, normalized_source
from memory_mode import MEMORY_MODE_GLOBAL, MEMORY_MODE_TOPIC
from result_history import non_technical_role_filter
from user_metadata import ServiceDataBlock
from tests.test_media_image_edit import (  # noqa: F401
    TelegramTransport,
    async_engine,
    clean_runtime,
    media_setup,
    session_factory,
    setup_tg_user,
)
from tests.test_media_templates import VALUES, assert_pixels, seed_template, source_png


class ValidatingCertTelegramTransport(TelegramTransport):
    async def make_request(self, bot, method, timeout=None):
        if isinstance(method, SendDocument):
            self.calls.append(method)
            type(method).model_validate(method.model_dump())
            return Message(
                message_id=len(self.calls),
                date=datetime.now(timezone.utc),
                chat=Chat(id=method.chat_id, type=ChatType.PRIVATE),
                text=method.caption or "",
                caption=method.caption,
            ).as_(bot)
        return await super().make_request(bot, method, timeout)


@pytest_asyncio.fixture(autouse=True)
async def patch_session_makers(session_factory, monkeypatch):
    for mod in (database, handlers, ai_integration, automation_admin, automation_events):
        if hasattr(mod, "async_session_maker"):
            monkeypatch.setattr(mod, "async_session_maker", session_factory)


async def _seed_custom_diploma(session_factory):
    """Seeds a non-panda, non-certificate template with custom fields."""
    source, _ = await seed_template(session_factory)
    w, _ = normalized_source(source).size
    base = {
        "font_key": "certificate_regular",
        "min_font_size": 12,
        "max_font_size": 30,
        "align": "center",
        "valign": "middle",
        "color": "#FFFFFF",
        "uppercase": False,
        "max_lines": 1,
        "required": True,
    }
    config = bind_source(
        source,
        {
            "student": {**base, "label": "Слушатель", "bbox": [20, 20, w - 20, 90], "sample_value": "Анна Петрова"},
            "program": {**base, "label": "Программа", "bbox": [20, 110, w - 20, 175], "sample_value": "Практикум"},
            "issue_date": {**base, "label": "Дата выдачи", "bbox": [20, 200, w - 20, 260], "sample_value": "07.11.2026"},
        },
    )
    async with session_factory() as session:
        media = await session.get(MediaLibrary, 3)
        media.file_name = "diploma_2026"
        media.render_template_enabled = True
        media.render_template_config = config
        topic = await session.get(Topic, 1)
        if topic is not None:
            topic.system_prompt = "TOPIC_1_PROMPT_MARKER: после выдачи документа спроси о впечатлениях."
        ai_cfg = await session.get(AIConfig, 1)
        if ai_cfg is not None:
            ai_cfg.system_prompt = "GENERAL_SYSTEM_PROMPT_MARKER"
        await session.commit()
    return source, config


def _make_dispatcher(transport: ValidatingCertTelegramTransport, *, include_automation: bool = False):
    bot = Bot("123456:TEST_BOT_TOKEN", session=transport)
    handlers.router._parent_router = None
    dp = Dispatcher()
    if include_automation:
        automation_admin.router._parent_router = None
        dp.include_router(automation_admin.router)
    dp.include_router(handlers.router)
    return bot, dp


async def _close_dispatcher(bot: Bot, dp: Dispatcher):
    dp.sub_routers.clear()
    handlers.router._parent_router = None
    automation_admin.router._parent_router = None
    await bot.session.close()


async def _send_user_text(dp: Dispatcher, bot: Bot, user_id: int, text: str, update_id: int = 1001):
    await dp.feed_update(
        bot,
        Update(
            update_id=update_id,
            message=Message(
                message_id=update_id,
                date=datetime.now(timezone.utc),
                chat=Chat(id=user_id, type="private"),
                from_user=TelegramUser(id=user_id, is_bot=False, first_name="Anna"),
                text=text,
            ),
        ),
    )
    task = handlers.user_processing_tasks.get(user_id)
    if task is not None:
        await task


@pytest.mark.asyncio
async def test_telegram_full_journey_custom_template_payload_and_continuation(session_factory, media_setup, monkeypatch):
    source, diploma_cfg = await _seed_custom_diploma(session_factory)
    # 21:05 UTC on Nov 6 == 07.11.2026 MSK
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 6, 21, 5, 0, tzinfo=timezone.utc))

    issuance_reply = (
        "Ваш документ готов!\n"
        '[RENDER_IMG_MEDIA: diploma_2026 | {"student": "Анна Петрова", "program": "Практикум", "issue_date": "01.01.2020"}]\n'
        '<DATA>{"current_state": {"diploma_ready": true}}</DATA>'
    )
    continuation_reply = "Поздравляю с завершением! Какие впечатления от практикума?"
    model = AsyncMock(side_effect=[issuance_reply, continuation_reply])
    monkeypatch.setattr(ai_integration, "_call_gemini_api", model)

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        await _send_user_text(dp, bot, media_setup, "Выдайте диплом, Анна Петрова", update_id=2001)

        docs = [c for c in transport.calls if isinstance(c, SendDocument)]
        assert len(docs) == 1
        assert docs[0].document.filename == "certificate.png"
        assert_pixels(source, docs[0].document.data, diploma_cfg)
        assert "Ваш документ готов!" in (docs[0].caption or "")
        assert model.await_count == 2
        assert any(isinstance(c, SendMessage) and continuation_reply in (c.text or "") for c in transport.calls)
        # No special invitation keyboard on sent messages
        assert not any(getattr(c, "reply_markup", None) and "cert_meet:" in str(c.reply_markup) for c in transport.calls)

        # Verify actual AI payloads and provider serialization parity
        layout1 = model.await_args_list[0].kwargs["request_layout"]
        layout2 = model.await_args_list[1].kwargs["request_layout"]
        assert layout1.provider_stable_prefix == layout2.provider_stable_prefix
        assert "TOPIC_1_PROMPT_MARKER" in layout2.provider_stable_prefix

        chat_msgs = build_openai_chat_messages(layout2)
        non_sys = [m for m in chat_msgs if m["role"] != "system"]
        # Strict user -> assistant -> user alternation on the wire, no duplicate system_event
        assert [m["role"] for m in non_sys[-3:]] == ["user", "assistant", "user"]
        sys_event_hits = [m for m in non_sys if "Выдан документ по шаблону" in str(m["content"])]
        assert len(sys_event_hits) == 1
        ev_text = str(sys_event_hits[0]["content"])
        assert "diploma_2026" in ev_text
        assert 'Слушатель: "Анна Петрова"' in ev_text
        assert 'Программа: "Практикум"' in ev_text
        assert "07.11.2026" in ev_text
        assert "01.01.2020" not in ev_text
        assert "сертификат" not in ev_text.lower()

        # Provider serializers succeed and keep alternating history
        assert build_anthropic_system(layout2)
        assert build_gemini_system_parts(layout2)
        gem_contents = build_gemini_contents(layout2)
        assert [c["role"] for c in gem_contents[-3:]] == ["user", "model", "user"]
        resp_input = build_responses_input(layout2)
        assert [item["role"] for item in resp_input[-3:]] == ["user", "assistant", "user"]

        async with session_factory() as session:
            msgs = (await session.scalars(select(DBMessage).where(DBMessage.user_id == media_setup).order_by(DBMessage.id.asc()))).all()
            assert [m.role for m in msgs] == ["user", "assistant", "system_event", "assistant"]
            assert msgs[3].content == continuation_reply

            # system_event hidden from human-visible history filter
            visible = (
                await session.scalars(
                    select(DBMessage).where(DBMessage.user_id == media_setup, non_technical_role_filter(DBMessage))
                )
            ).all()
            assert all(m.role != "system_event" for m in visible)

            # <DATA> applied without forcing OFFER_MEETING
            conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == media_setup))
            assert conv is not None
            assert json.loads(conv.current_state_json).get("diploma_ready") is True
            assert conv.current_step != "OFFER_MEETING"

            # Only the AI-emitted <DATA> record exists; no synthetic metadata or AutomationEvent
            user = await session.get(User, media_setup)
            meta_payload = json.loads(user.metadata_json)
            assert len(meta_payload["records"]) == 1
            assert meta_payload["records"][0]["data"]["metadata"] == {}
            assert meta_payload["records"][0]["data"]["events"] == []
            assert meta_payload["records"][0]["data"]["current_state"] == {"diploma_ready": True}
            events = (await session.scalars(select(AutomationEvent).where(AutomationEvent.user_id == media_setup))).all()
            assert events == []

            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            assert rec.status == STATUS_COMPLETED
            assert rec.event_status == EVENT_RECORDED
            assert rec.continuation_status == CONT_COMPLETED
            assert rec.continuation_attempts == 1
            assert rec.issuance_key.startswith("v2:")
            assert rec.certificate_message_id is not None
            assert rec.deferred_data_json is None
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_general_prompt_empty_caption_and_memory_modes(session_factory, media_setup, monkeypatch):
    source, _ = await _seed_custom_diploma(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    async with session_factory() as session:
        user = await session.get(User, media_setup)
        user.current_topic_id = None  # Main dialogue -> general system_prompt
        ai_cfg = await session.get(AIConfig, 1)
        ai_cfg.memory_mode = MEMORY_MODE_GLOBAL
        await session.commit()

    # Empty caption (directive only)
    issuance_reply = '[RENDER_IMG_MEDIA: diploma_2026 | {"student": "Игорь", "program": "Старт"}]'
    model = AsyncMock(side_effect=[issuance_reply, "Продолжаем в общем чате!"])
    monkeypatch.setattr(ai_integration, "_call_gemini_api", model)

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        await _send_user_text(dp, bot, media_setup, "Нужен документ", update_id=2101)
        docs = [c for c in transport.calls if isinstance(c, SendDocument)]
        assert len(docs) == 1
        assert docs[0].caption is None
        layout2 = model.await_args_list[1].kwargs["request_layout"]
        assert "GENERAL_SYSTEM_PROMPT_MARKER" in layout2.provider_stable_prefix
        chat_msgs = [m for m in build_openai_chat_messages(layout2) if m["role"] != "system"]
        assert [m["role"] for m in chat_msgs[-3:]] == ["user", "assistant", "user"]
        assert chat_msgs[-2]["content"] == "[Шаблон изображения]"

        # Also verify MEMORY_MODE_TOPIC works on topic 1 without cross-contamination
        async with session_factory() as session:
            user = await session.get(User, media_setup)
            user.current_topic_id = 1
            ai_cfg = await session.get(AIConfig, 1)
            ai_cfg.memory_mode = MEMORY_MODE_TOPIC
            await session.commit()
        model.reset_mock(side_effect=True)
        model.side_effect = [
            'Готово!\n[RENDER_IMG_MEDIA: diploma_2026 | {"student": "Игорь", "program": "Старт"}]',
            "Ответ в теме 1!",
        ]
        await _send_user_text(dp, bot, media_setup, "Теперь в теме 1", update_id=2102)
        assert model.await_count == 2
        assert any(isinstance(c, SendMessage) and "Ответ в теме 1!" in (c.text or "") for c in transport.calls)
        topic_layout = model.await_args_list[1].kwargs["request_layout"]
        assert "TOPIC_1_PROMPT_MARKER" in topic_layout.provider_stable_prefix
        assert "GENERAL_SYSTEM_PROMPT_MARKER" not in topic_layout.provider_stable_prefix
        topic_wire = json.dumps(build_openai_chat_messages(topic_layout), ensure_ascii=False)
        assert "Нужен документ" not in topic_wire
        assert "Продолжаем в общем чате!" not in topic_wire
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
@pytest.mark.parametrize("altered", [False, True])
async def test_telegram_repeated_render_directive_on_continuation_is_suppressed(session_factory, media_setup, monkeypatch, altered):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    second_recipient = "ДРУГОЙ ЧЕЛОВЕК" if altered else VALUES["recipient"]
    issuance = f'Держите:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
    hallucinated_repeat = (
        "Вот ваш второй сертификат!\n"
        f'[RENDER_IMG_MEDIA: panda_certificate | {{"recipient": "{second_recipient}"}}]\n'
        '<DATA>{"current_state": {"should_not_apply": true, "current_step": "WRONG_STEP"}}</DATA>'
    )
    model = AsyncMock(side_effect=[issuance, hallucinated_repeat])
    monkeypatch.setattr(ai_integration, "_call_gemini_api", model)

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        await _send_user_text(dp, bot, media_setup, "Выдай", update_id=2201 + int(altered))
        docs = [c for c in transport.calls if isinstance(c, SendDocument)]
        assert len(docs) == 1
        assert model.await_count == 2
        # No false "второй сертификат" text delivered
        assert not any(isinstance(c, SendMessage) and "второй сертификат" in (c.text or "") for c in transport.calls)
        async with session_factory() as session:
            msgs = (await session.scalars(select(DBMessage).where(DBMessage.user_id == media_setup).order_by(DBMessage.id.asc()))).all()
            assert [m.role for m in msgs] == ["user", "assistant", "system_event"]
            conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == media_setup))
            assert conv is None
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            assert rec.status == STATUS_COMPLETED
            assert rec.continuation_status == CONT_SKIPPED
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_delivery_errors_bad_request_vs_network_timeout(session_factory, media_setup, monkeypatch):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    issuance = (
        f'Вот документ:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]\n'
        '<DATA>{"current_state": {"applied": true}}</DATA>'
    )
    mode = {"fail": "bad_request"}

    class FlakyTransport(ValidatingCertTelegramTransport):
        async def make_request(self, bot, method, timeout=None):
            if isinstance(method, SendDocument):
                self.calls.append(method)
                if mode["fail"] == "bad_request":
                    raise TelegramBadRequest(method=method, message="Bad Request: file is too big")
                if mode["fail"] == "timeout":
                    raise TelegramNetworkError(method=method, message="Request timeout")
                return Message(
                    message_id=len(self.calls),
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=method.chat_id, type=ChatType.PRIVATE),
                    caption=method.caption,
                ).as_(bot)
            return await super().make_request(bot, method, timeout)

    transport = FlakyTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    model = AsyncMock(side_effect=[issuance, issuance, "Ура, доставили!"])
    monkeypatch.setattr(ai_integration, "_call_gemini_api", model)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # 1. TelegramBadRequest -> failed_before_send, no event, no <DATA>, no continuation
        await _send_user_text(dp, bot, media_setup, "Попытка 1", update_id=2301)
        assert model.await_count == 1
        async with session_factory() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            assert rec.status == STATUS_FAILED_BEFORE_SEND
            assert await session.scalar(select(DBMessage).where(DBMessage.role == "system_event")) is None
            assert await session.scalar(select(AutomationConversationState)) is None

        # 2. Retry succeeds
        mode["fail"] = None
        await _send_user_text(dp, bot, media_setup, "Попытка 2", update_id=2302)
        assert model.await_count == 3
        async with session_factory() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            assert rec.status == STATUS_COMPLETED and rec.continuation_status == CONT_COMPLETED
            assert await session.scalar(select(AutomationConversationState)) is not None

        # 3. Network timeout on a new recipient -> uncertain, no duplicate retry, no event, no <DATA>, no continuation
        vals2 = {"recipient": "ПЁТР ИВАНОВ", "issue_date": "07.11.2026"}
        issuance2 = (
            f'Документ 2:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals2, ensure_ascii=False)}]\n'
            '<DATA>{"current_state": {"second_applied": true}}</DATA>'
        )
        mode["fail"] = "timeout"
        model.reset_mock(side_effect=True)
        model.side_effect = [issuance2, issuance2]
        docs_before = sum(1 for c in transport.calls if isinstance(c, SendDocument))
        await _send_user_text(dp, bot, media_setup, "Второй документ", update_id=2303)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == docs_before + 1
        assert model.await_count == 1

        # Second attempt with same recipient must NOT re-send document, and must send honest uncertain notice
        mode["fail"] = None
        msgs_before_rep = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Повтори второй", update_id=2304)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == docs_before + 1
        rep_texts = [c.text or "" for c in transport.calls[msgs_before_rep:] if isinstance(c, SendMessage)]
        assert any(DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE in t for t in rep_texts), rep_texts
        assert not any("Документ 2" in t for t in rep_texts)
        async with session_factory() as session:
            key2 = make_issuance_key(3, media_setup, vals2, date="07.11.2026")
            rec2 = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == key2))
            assert rec2.status == STATUS_UNCERTAIN
            conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == media_setup))
            assert json.loads(conv.current_state_json).get("second_applied") is None
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_continuation_ai_error_zero_extra_retries_and_notice(session_factory, media_setup, monkeypatch):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    issuance = f'Вот:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
    gen_calls = 0
    orig_generate = ai_integration.generate_response

    async def spy_generate(*args, **kwargs):
        nonlocal gen_calls
        gen_calls += 1
        if gen_calls == 2:
            raise AIServiceError("provider outage")
        return await orig_generate(*args, **kwargs)

    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[issuance, "Следующий ответ"]))
    monkeypatch.setattr(ai_integration, "generate_response", spy_generate)

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        await _send_user_text(dp, bot, media_setup, "Выдай", update_id=2401)
        # Exactly 1 issuance call + 1 continuation attempt (0 extra retries above PR #107 policy)
        assert gen_calls == 2
        assert any(isinstance(c, SendMessage) and CONTINUATION_FAILED_USER_MESSAGE in (c.text or "") for c in transport.calls)
        async with session_factory() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            assert rec.status == STATUS_COMPLETED
            assert rec.continuation_status == CONT_FAILED
            assert rec.continuation_attempts == 1
            ev = await session.scalar(select(DBMessage).where(DBMessage.role == "system_event"))
            assert ev is not None

        # Next user message succeeds normally and sees system_event in history
        await _send_user_text(dp, bot, media_setup, "Продолжим", update_id=2402)
        assert gen_calls == 3
        last_layout = ai_integration._call_gemini_api.await_args_list[-1].kwargs["request_layout"]
        assert any("Выдан документ по шаблону" in str(m["content"]) for m in build_openai_chat_messages(last_layout))
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_phase2_failure_and_scheduler_recovery_without_resend(session_factory, media_setup, monkeypatch):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    issuance = f'Вот:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
    model = AsyncMock(side_effect=[issuance, "Восстановленное продолжение!"])
    monkeypatch.setattr(ai_integration, "_call_gemini_api", model)

    orig_record = handlers.record_issuance_event_and_data
    boom = AsyncMock(side_effect=RuntimeError("transient DB hiccup"))
    monkeypatch.setattr(handlers, "record_issuance_event_and_data", boom)

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        await _send_user_text(dp, bot, media_setup, "Выдай", update_id=2501)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert model.await_count == 1
        # Must NOT send a fake template-error message after document was confirmed sent
        assert not any(isinstance(c, SendMessage) and "Не удалось" in (c.text or "") for c in transport.calls)
        async with session_factory() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            assert rec.status == STATUS_CERT_SENT
            assert rec.event_status == EVENT_PENDING
            assert rec.certificate_message_id is not None

        # Restore Phase 2 function and run scheduler recovery
        monkeypatch.setattr(handlers, "record_issuance_event_and_data", orig_record)
        # Age receipt past grace period
        async with session_factory() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            rec.updated_at = datetime.utcnow() - timedelta(seconds=60)
            await session.commit()

        # If single_flight is busy, scheduler skips the user safely
        lease = handlers.single_flight.try_claim("telegram", media_setup)
        assert lease is not None
        try:
            assert await handlers.process_pending_telegram_certificate_continuations(bot, grace_seconds=20.0) == 0
        finally:
            handlers.single_flight.release(lease)

        processed = await handlers.process_pending_telegram_certificate_continuations(bot, grace_seconds=20.0)
        assert processed == 1
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert model.await_count == 2
        assert any(isinstance(c, SendMessage) and "Восстановленное продолжение!" in (c.text or "") for c in transport.calls)
        async with session_factory() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            assert rec.status == STATUS_COMPLETED
            assert rec.event_status == EVENT_RECORDED
            assert rec.continuation_status == CONT_COMPLETED
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_user_message_supersedes_pending_recovery(session_factory, media_setup, monkeypatch):
    source, _ = await seed_template(session_factory)
    async with session_factory() as session:
        snap = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=3,
                template_name="panda_certificate",
                config_identity="c1",
                source_sha256=None,
                user_id=media_setup,
                platform="telegram",
                chat_id=media_setup,
                dialogue_id=1,
                topic_id=1,
                issue_date="07.11.2026",
                values=VALUES,
                assistant_history_text="Готово!",
            )
        )
        session.add(
            CertificateIssuanceReceipt(
                user_id=media_setup,
                topic_id=1,
                dialogue_id=1,
                issuance_key="v2:supersede",
                status=STATUS_CERT_SENT,
                event_status=EVENT_PENDING,
                continuation_status=CONT_PENDING,
                issued_snapshot_json=snap,
                certificate_message_id="55",
            )
        )
        await session.commit()

    model = AsyncMock(return_value="Отвечаю на твоё спасибо!")
    monkeypatch.setattr(ai_integration, "_call_gemini_api", model)
    transport = ValidatingCertTelegramTransport()
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        await _send_user_text(dp, bot, media_setup, "Спасибо!", update_id=2601)
        assert model.await_count == 1
        assert any(isinstance(c, SendMessage) and "Отвечаю на твоё спасибо!" in (c.text or "") for c in transport.calls)
        sup_layout = model.await_args_list[0].kwargs["request_layout"]
        sup_msgs = [str(m["content"]) for m in build_openai_chat_messages(sup_layout) if m["role"] != "system"]
        assert any("Выдан документ по шаблону" in m for m in sup_msgs[:-1])
        assert "Спасибо!" in sup_msgs[-1]
        async with session_factory() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == "v2:supersede"))
            assert rec.status == STATUS_COMPLETED
            assert rec.event_status == EVENT_RECORDED
            assert rec.continuation_status == CONT_SKIPPED
            assert rec.continuation_error == "superseded_by_user_message"
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_scope_change_during_send_and_during_continuation(session_factory, media_setup, monkeypatch):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    issuance1 = f'Вот 1:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'

    class ScopeShiftOnSendTransport(ValidatingCertTelegramTransport):
        shift_on_send = True

        async def make_request(self, bot, method, timeout=None):
            res = await super().make_request(bot, method, timeout)
            if isinstance(method, SendDocument) and self.shift_on_send:
                self.shift_on_send = False
                async with session_factory() as session:
                    (await session.get(User, media_setup)).current_topic_id = 2
                    await session.commit()
            return res

    transport = ScopeShiftOnSendTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    model = AsyncMock(side_effect=[issuance1, "НЕ ДОЛЖНО ОТПРАВИТЬСЯ"])
    monkeypatch.setattr(ai_integration, "_call_gemini_api", model)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        await _send_user_text(dp, bot, media_setup, "Выдай 1", update_id=2701)
        assert model.await_count == 1
        async with session_factory() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))
            assert rec.certificate_message_id is not None
            assert rec.status == STATUS_COMPLETED
            assert rec.event_status == EVENT_RECORDED
            assert rec.continuation_status == CONT_SKIPPED
            assert rec.continuation_error == "skipped_scope_changed"

        # Now shift scope during continuation AI call (back in topic 1, new recipient)
        async with session_factory() as session:
            (await session.get(User, media_setup)).current_topic_id = 1
            await session.commit()
        vals2 = {"recipient": "МАРИЯ СИДОРОВА", "issue_date": "07.11.2026"}
        issuance2 = f'Вот 2:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals2, ensure_ascii=False)}]'
        calls = {"n": 0}

        async def shift_on_cont(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return issuance2
            async with session_factory() as session:
                (await session.get(User, media_setup)).current_topic_id = 2
                await session.commit()
            return "ОТВЕТ ПОСЛЕ СМЕНЫ ТЕМЫ"

        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=shift_on_cont))
        await _send_user_text(dp, bot, media_setup, "Выдай 2", update_id=2702)
        assert not any(isinstance(c, SendMessage) and "ОТВЕТ ПОСЛЕ СМЕНЫ ТЕМЫ" in (c.text or "") for c in transport.calls)
        async with session_factory() as session:
            k2 = make_issuance_key(3, media_setup, vals2, date="07.11.2026")
            rec2 = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == k2))
            assert rec2.status == STATUS_COMPLETED and rec2.continuation_status == CONT_SKIPPED
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_process_user_prompt_and_handle_photo_message(session_factory, media_setup, monkeypatch):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # 1. process_user_prompt triggers continuation after delivery
        issuance = f'Вот:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[issuance, "Продолжение из prompt!"]))
        msg = Message(
            message_id=2801,
            date=datetime.now(timezone.utc),
            chat=Chat(id=media_setup, type="private"),
            from_user=TelegramUser(id=media_setup, is_bot=False, first_name="Anna"),
            text="Промпт",
        ).as_(bot)
        await handlers.process_user_prompt(msg, media_setup, "Промпт", bot, state=None)
        assert any(isinstance(c, SendDocument) for c in transport.calls)
        assert any(isinstance(c, SendMessage) and "Продолжение из prompt!" in (c.text or "") for c in transport.calls)

        # 2. handle_photo_message settles pending receipt BEFORE user photo message & triggers continuation
        async with session_factory() as session:
            ai_cfg = await session.get(AIConfig, 1)
            ai_cfg.vision_provider = "Gemini"
            ai_cfg.gemini_api_key = "test-key"
            session.add(
                CertificateIssuanceReceipt(
                    user_id=media_setup,
                    topic_id=1,
                    dialogue_id=1,
                    issuance_key="v2:pre-photo",
                    status=STATUS_CERT_SENT,
                    event_status=EVENT_PENDING,
                    continuation_status=CONT_PENDING,
                    issued_snapshot_json=serialize_issued_snapshot(
                        build_issued_snapshot(
                            media_id=3,
                            template_name="panda_certificate",
                            config_identity="c1",
                            source_sha256=None,
                            user_id=media_setup,
                            platform="telegram",
                            chat_id=media_setup,
                            dialogue_id=1,
                            topic_id=1,
                            issue_date="07.11.2026",
                            values={"recipient": "ДО ФОТО", "issue_date": "07.11.2026"},
                            assistant_history_text="До фото!",
                        )
                    ),
                )
            )
            await session.commit()
        vals_photo = {"recipient": "ФОТО КЛИЕНТ", "issue_date": "07.11.2026"}
        photo_reply = (
            f'По фото:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals_photo, ensure_ascii=False)}]\n'
            '<DATA>{"current_state": {"from_photo": true}}</DATA>'
        )
        monkeypatch.setattr(ai_integration, "analyze_image_content", AsyncMock(return_value=photo_reply))
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value="Продолжение после фото!"))

        photo_msg = Message(
            message_id=2802,
            date=datetime.now(timezone.utc),
            chat=Chat(id=media_setup, type="private"),
            from_user=TelegramUser(id=media_setup, is_bot=False, first_name="Anna"),
            photo=[PhotoSize(file_id="telegram-source", file_unique_id="phu-1", width=100, height=100)],
            caption="Выдай по фото",
        ).as_(bot)
        state = dp.fsm.get_context(bot=bot, chat_id=media_setup, user_id=media_setup)
        await handlers.handle_photo_message(photo_msg, state, bot)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2
        assert any(isinstance(c, SendMessage) and "Продолжение после фото!" in (c.text or "") for c in transport.calls)
        async with session_factory() as session:
            pre_rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == "v2:pre-photo"))
            assert pre_rec.event_status == EVENT_RECORDED and pre_rec.continuation_status == CONT_SKIPPED
            photo_db_msg = await session.scalar(select(DBMessage).where(DBMessage.content.like("[Фото для анализа]%")))
            assert photo_db_msg is not None and pre_rec.event_message_id < photo_db_msg.id
            conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == media_setup))
            assert conv is not None and json.loads(conv.current_state_json).get("from_photo") is True
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_legacy_config_ignored_and_legacy_receipts_and_buttons(session_factory, media_setup, monkeypatch):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    async with session_factory() as session:
        # Active legacy config must be completely ignored
        session.add(
            CertificateFollowupConfig(
                media_id=3,
                topic_id=1,
                is_active=True,
                caption_template="LEGACY CAPTION {name}",
                invitation_text="LEGACY INVITATION",
                target_stage="OFFER_MEETING",
            )
        )
        # Legacy failed receipt (fail-closed)
        session.add(
            CertificateIssuanceReceipt(
                user_id=media_setup,
                topic_id=1,
                dialogue_id=1,
                issuance_key=make_legacy_issuance_key(3, media_setup, "LEGACY FAIL", date="07.11.2026"),
                status=STATUS_LEGACY_FAILED,
            )
        )
        # Legacy completed receipt (prevents duplicate)
        session.add(
            CertificateIssuanceReceipt(
                user_id=media_setup,
                topic_id=1,
                dialogue_id=1,
                issuance_key=make_legacy_issuance_key(3, media_setup, "LEGACY DONE", date="07.11.2026"),
                status=STATUS_COMPLETED,
            )
        )
        await session.commit()

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # 1. Normal issuance ignores active legacy config
        issuance = f'Обычная подпись:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[issuance, "AI продолжение!"]))
        await _send_user_text(dp, bot, media_setup, "Выдай", update_id=2901)
        docs = [c for c in transport.calls if isinstance(c, SendDocument)]
        assert len(docs) == 1
        assert "LEGACY CAPTION" not in (docs[0].caption or "")
        assert not any(isinstance(c, SendMessage) and "LEGACY INVITATION" in (c.text or "") for c in transport.calls)
        assert any(isinstance(c, SendMessage) and "AI продолжение!" in (c.text or "") for c in transport.calls)

        # 2. Legacy failed & legacy done receipts are NOT re-sent
        for rec_name, uid in (("LEGACY FAIL", 2902), ("LEGACY DONE", 2903)):
            rep = f'Повтор:\n[RENDER_IMG_MEDIA: panda_certificate | {{"recipient": "{rec_name}"}}]'
            monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value=rep))
            await _send_user_text(dp, bot, media_setup, rec_name, update_id=uid)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1

        # 3. Legacy cert_meet:* and cert_meet:test:* buttons -> Variant A read-only stub
        for cb_data, expected in (
            ("cert_meet:accept:1:99", LEGACY_CERT_BUTTON_MESSAGE),
            ("cert_meet:test:1:accept", LEGACY_CERT_TEST_BUTTON_MESSAGE),
        ):
            start = len(transport.calls)
            await dp.feed_update(
                bot,
                Update(
                    update_id=3000 + start,
                    callback_query=CallbackQuery(
                        id=f"cm-{start}",
                        from_user=TelegramUser(id=media_setup, is_bot=False, first_name="Anna"),
                        chat_instance="ci",
                        data=cb_data,
                        message=Message(message_id=3000, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"), text="old"),
                    ),
                ),
            )
            calls = transport.calls[start:]
            assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert and expected in (c.text or "") for c in calls)
            assert any(isinstance(c, EditMessageReplyMarkup) for c in calls)

        async with session_factory() as session:
            assert (await session.scalars(select(AutomationConversationState))).all() == []
            assert (await session.scalars(select(AutomationStepTransition))).all() == []
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
@pytest.mark.ui_journey
async def test_telegram_admin_automation_menu_and_retired_cert_followup_list(session_factory, media_setup, monkeypatch):
    transport = ValidatingCertTelegramTransport()
    bot, dp = _make_dispatcher(transport, include_automation=True)

    async def press(user_id: int, data: str, update_id: int):
        start = len(transport.calls)
        await dp.feed_update(
            bot,
            Update(
                update_id=update_id,
                callback_query=CallbackQuery(
                    id=f"au-{update_id}",
                    from_user=TelegramUser(id=user_id, is_bot=False, first_name="User"),
                    chat_instance="ci",
                    data=data,
                    message=Message(message_id=4000, date=datetime.now(timezone.utc), chat=Chat(id=user_id, type="private"), text="menu"),
                ),
            ),
        )
        return transport.calls[start:]

    try:
        # Non-admin denied by DatabaseAdminFilter
        non_admin_calls = await press(media_setup, "cert_followup_list", 4001)
        assert not any(isinstance(c, EditMessageText) and "Автоматизации" in (c.text or "") for c in non_admin_calls)

        # Grant admin in DB
        async with session_factory() as session:
            (await session.get(User, media_setup)).is_admin = True
            await session.commit()
        monkeypatch.setattr(handlers, "is_admin", AsyncMock(return_value=True))

        # Automation menu has NO «Сценарии после сертификатов» button
        menu_calls = await press(media_setup, "automation_menu", 4002)
        edits = [c for c in menu_calls if isinstance(c, EditMessageText)]
        assert edits
        menu_buttons = [b for row in edits[-1].reply_markup.inline_keyboard for b in row]
        assert not any("Сценарии после сертификатов" in b.text for b in menu_buttons)
        assert not any((b.callback_data or "").startswith("cert_followup_list") for b in menu_buttons)

        # Every remaining visible button on automation_menu is wired
        expected_callbacks = {
            "automation_handlers",
            "followup_campaigns",
            "admin_events",
            "automation_stage_stats",
            "automation_data_help",
            "admin_panel",
        }
        assert {b.callback_data for b in menu_buttons} == expected_callbacks

        # Old cert_followup_list and cert_followup_list:1 callbacks alert and return to automation_menu
        for cb, uid in (("cert_followup_list", 4003), ("cert_followup_list:1", 4004)):
            calls = await press(media_setup, cb, uid)
            assert any(isinstance(c, AnswerCallbackQuery) and c.show_alert and "удалён" in (c.text or "") for c in calls)
            assert any(isinstance(c, EditMessageText) and "Автоматизации" in (c.text or "") for c in calls)

        # Template card retains toggle/fields/preview/bind/back only (11 total contracts, no scenario)
        assert set(BUTTON_CONTRACTS) == {"home", "fields", "field", "edit", "add", "back", "cancel", "toggle", "bind", "save", "preview"}
    finally:
        await _close_dispatcher(bot, dp)


def test_main_registers_certificate_continuation_recovery_job():
    with open("main.py", "r", encoding="utf-8") as f:
        src = f.read()
    assert 'id="certificate_continuation_recovery"' in src
    assert "process_pending_telegram_certificate_continuations" in src


@pytest.mark.asyncio
async def test_telegram_hardening_safe_send_none_mark_cert_sent_error_and_no_pre_fence_message(
    session_factory, media_setup, monkeypatch
):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport)
    try:
        # 1. _safe_send_html returning None (broken tags-only caption) falls back to SendDocument(caption=None)
        monkeypatch.setattr(handlers, "_safe_send_html", AsyncMock(return_value=None))
        resp1 = f'<b></b>\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
        res1 = await handlers._deliver_media_template(bot, media_setup, resp1, 1, 1)
        docs = [c for c in transport.calls if isinstance(c, SendDocument)]
        assert len(docs) == 1 and docs[0].caption is None
        assert res1.continuation_receipt_id is not None

        # 2. On continuation turn with lease_lost, NO persistent SendMessage is emitted before before_send_hook
        start_msgs = sum(1 for c in transport.calls if isinstance(c, SendMessage))
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value="Не должно уйти"))
        monkeypatch.setattr(handlers, "mark_continuation_send_started", AsyncMock(return_value=False))
        outcome = await handlers._run_telegram_certificate_continuation(bot, media_setup, res1.continuation_receipt_id)
        assert outcome == "lease_lost"
        assert sum(1 for c in transport.calls if isinstance(c, SendMessage)) == start_msgs

        # 3. mark_receipt_cert_sent DB error after confirmed SendDocument sends NO fake template-error message
        vals2 = {"recipient": "БД СБОЙ", "issue_date": "07.11.2026"}
        monkeypatch.setattr(handlers, "mark_receipt_cert_sent", AsyncMock(side_effect=RuntimeError("db down")))
        msg_count_before = sum(1 for c in transport.calls if isinstance(c, SendMessage))
        resp2 = f'[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals2, ensure_ascii=False)}]'
        res2 = await handlers._deliver_media_template(bot, media_setup, resp2, 1, 1)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2
        assert sum(1 for c in transport.calls if isinstance(c, SendMessage)) == msg_count_before
        assert res2.continuation_receipt_id is None
        async with session_factory() as session:
            k2 = make_issuance_key(3, media_setup, vals2, date="07.11.2026")
            rec2 = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == k2))
            assert rec2.status == "sending_cert"
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_status,event_status",
    [
        (STATUS_COMPLETED, EVENT_RECORDED),
        (STATUS_UNCERTAIN, None),
        ("sending_cert", None),
        (STATUS_LEGACY_FAILED, None),
        (STATUS_CERT_SENT, EVENT_RECORDED),
        (STATUS_CERT_SENT, EVENT_PENDING),
    ],
)
async def test_telegram_incoming_user_message_never_lost_on_existing_or_blocked_receipt(
    session_factory, media_setup, monkeypatch, blocked_status, event_status
):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    rendered_vals = {**VALUES, "issue_date": "07.11.2026"}
    key = make_issuance_key(3, media_setup, rendered_vals, date="07.11.2026")
    snap = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=3,
            template_name="panda_certificate",
            config_identity="c1",
            source_sha256=None,
            user_id=media_setup,
            platform="telegram",
            chat_id=media_setup,
            dialogue_id=1,
            topic_id=1,
            issue_date="07.11.2026",
            values=VALUES,
            assistant_history_text="Старая выдача",
            pending_user_text="Старый запрос",
        )
    )
    async with session_factory() as session:
        session.add(
            CertificateIssuanceReceipt(
                user_id=media_setup,
                topic_id=1,
                dialogue_id=1,
                issuance_key=key,
                status=blocked_status,
                event_status=event_status,
                continuation_status=CONT_PENDING if blocked_status == STATUS_CERT_SENT else CONT_COMPLETED,
                issued_snapshot_json=snap,
                certificate_message_id="77" if blocked_status in (STATUS_CERT_SENT, STATUS_COMPLETED) else None,
            )
        )
        await session.commit()

    # Keep settle from preempting the existing cert_sent row in the _deliver_media_template branch itself
    monkeypatch.setattr(handlers, "settle_pending_receipts_on_user_message", AsyncMock(return_value=()))
    issuance = f'Повтор:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
    monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value=issuance))

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport)
    try:
        fresh_text = f"Новое важное сообщение ({blocked_status}/{event_status})"
        await _send_user_text(dp, bot, media_setup, fresh_text, update_id=3501)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 0
        async with session_factory() as session:
            user_msgs = (
                await session.scalars(
                    select(DBMessage).where(DBMessage.user_id == media_setup, DBMessage.role == "user").order_by(DBMessage.id.asc())
                )
            ).all()
            assert any(m.content == fresh_text for m in user_msgs), [m.content for m in user_msgs]
            asst_msgs = (
                await session.scalars(
                    select(DBMessage).where(DBMessage.user_id == media_setup, DBMessage.role == "assistant")
                )
            ).all()
            assert all(m.content != "[Шаблон изображения]" for m in asst_msgs), [m.content for m in asst_msgs]
        sent_texts = [c.text or "" for c in transport.calls if isinstance(c, SendMessage)]
        assert not any("Повтор:" in t for t in sent_texts)
        if blocked_status == STATUS_COMPLETED:
            # Mock returned repeated RENDER_IMG_MEDIA -> suppressed and falls back to DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE
            assert any(DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE in t for t in sent_texts), sent_texts
        elif blocked_status in (STATUS_UNCERTAIN, "sending_cert", STATUS_LEGACY_FAILED):
            # sending_cert here has lease_until=None (expired/stale) -> honest uncertain reply
            assert any(DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE in t for t in sent_texts), sent_texts
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_incoming_user_message_preserved_on_claim_loss_and_mark_sent_failure(
    session_factory, media_setup, monkeypatch
):
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport)
    try:
        # 1. Concurrent claim loss (claim_receipt_for_sending returns None)
        monkeypatch.setattr(handlers, "claim_receipt_for_sending", AsyncMock(return_value=None))
        issuance = f'Повтор:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value=issuance))
        await _send_user_text(dp, bot, media_setup, "Сообщение при проигрыше claim", update_id=3511)

        # 2. mark_receipt_cert_sent returns False / raises after SendDocument
        monkeypatch.setattr(handlers, "claim_receipt_for_sending", cfs.claim_receipt_for_sending)
        monkeypatch.setattr(handlers, "mark_receipt_cert_sent", AsyncMock(return_value=False))
        await _send_user_text(dp, bot, media_setup, "Сообщение при mark_sent=False", update_id=3512)

        async with session_factory() as session:
            user_texts = [
                m.content
                for m in (await session.scalars(select(DBMessage).where(DBMessage.user_id == media_setup, DBMessage.role == "user"))).all()
            ]
            assert "Сообщение при проигрыше claim" in user_texts
            assert "Сообщение при mark_sent=False" in user_texts
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_continuation_fences_all_side_effects_data_events_debug_and_typing(
    session_factory, media_setup, monkeypatch
):
    import automation_engine
    from aiogram.methods import SendChatAction

    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    async with session_factory() as session:
        user = await session.get(User, media_setup)
        user.ai_debug_enabled = True
        await session.commit()

    async def _seed_pending_receipt(key_suffix: str) -> int:
        snap = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=3,
                template_name="panda_certificate",
                config_identity="c1",
                source_sha256=None,
                user_id=media_setup,
                platform="telegram",
                chat_id=media_setup,
                dialogue_id=1,
                topic_id=1,
                issue_date="07.11.2026",
                values={"recipient": key_suffix, "issue_date": "07.11.2026"},
                assistant_history_text="Готово!",
            )
        )
        async with session_factory() as session:
            r = CertificateIssuanceReceipt(
                user_id=media_setup,
                topic_id=1,
                dialogue_id=1,
                issuance_key=f"v2:fence-{key_suffix}",
                status=STATUS_CERT_SENT,
                event_status=EVENT_PENDING,
                continuation_status=CONT_PENDING,
                issued_snapshot_json=snap,
                certificate_message_id="99",
                updated_at=datetime.utcnow() - timedelta(seconds=60),
            )
            session.add(r)
            await session.commit()
            rid = r.id
        await cfs.record_issuance_event_and_data(session_factory, rid, user_id=media_setup)
        return rid

    cont_with_data = (
        "Продолжаем разговор!\n"
        '<DATA>{"current_state": {"fenced_ok": true}, "events": ["AFTER_DOC_EV"]}</DATA>'
    )
    transport = ValidatingCertTelegramTransport()
    bot, dp = _make_dispatcher(transport)
    proc_spy = AsyncMock()
    monkeypatch.setattr(handlers, "_process_pending_automation_events_best_effort", proc_spy)
    try:
        # Case A: Lease lost during AI call -> ZERO DATA, ZERO events, ZERO AI debug, ZERO typing, ZERO messages
        rid_a = await _seed_pending_receipt("A")
        async def expire_during_ai(*args, **kwargs):
            async with session_factory() as session:
                row = await session.get(CertificateIssuanceReceipt, rid_a)
                row.claim_token = "stolen-by-other-worker"
                await session.commit()
            return cont_with_data

        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=expire_during_ai))
        res_a = await handlers._run_telegram_certificate_continuation(bot, media_setup, rid_a)
        assert res_a == "lease_lost"
        assert not any(isinstance(c, (SendMessage, SendChatAction)) for c in transport.calls)
        proc_spy.assert_not_awaited()
        async with session_factory() as session:
            assert await session.scalar(select(AutomationConversationState)) is None
            assert (await session.scalars(select(AutomationEvent))).all() == []
            row_a = await session.get(CertificateIssuanceReceipt, rid_a)
            assert row_a.send_started_at is None
            # Clean up A so it does not interfere with later sub-cases
            row_a.status = STATUS_COMPLETED
            await session.commit()

        # Case B: Scope changed concurrently right before gate (caught atomically inside gate) -> ZERO side effects, CONT_SKIPPED
        rid_b = await _seed_pending_receipt("B")
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value=cont_with_data))
        orig_mark = handlers.mark_continuation_send_started
        async def shift_then_mark(*args, **kwargs):
            async with session_factory() as session:
                (await session.get(User, media_setup)).current_topic_id = 2
                await session.commit()
            return await orig_mark(*args, **kwargs)
        monkeypatch.setattr(handlers, "mark_continuation_send_started", shift_then_mark)
        res_b = await handlers._run_telegram_certificate_continuation(bot, media_setup, rid_b)
        assert res_b == "skipped"
        assert not any(isinstance(c, (SendMessage, SendChatAction)) for c in transport.calls)
        async with session_factory() as session:
            assert await session.scalar(select(AutomationConversationState)) is None
            assert (await session.scalars(select(AutomationEvent))).all() == []
            row_b = await session.get(CertificateIssuanceReceipt, rid_b)
            assert row_b.status == STATUS_COMPLETED and row_b.continuation_status == CONT_SKIPPED and row_b.continuation_error == "skipped_scope_changed"
            (await session.get(User, media_setup)).current_topic_id = 1
            await session.commit()
        monkeypatch.setattr(handlers, "mark_continuation_send_started", orig_mark)

        # Case C: Atomic rollback when apply_service_data_blocks crashes inside gate -> send_started_at stays NULL, then clean single recovery
        rid_c = await _seed_pending_receipt("C")
        orig_apply = automation_engine.apply_service_data_blocks
        monkeypatch.setattr(automation_engine, "apply_service_data_blocks", AsyncMock(side_effect=RuntimeError("data boom")))
        res_c1 = await handlers._run_telegram_certificate_continuation(bot, media_setup, rid_c)
        assert res_c1 == "failed"
        assert not any(isinstance(c, SendMessage) and "AI DEBUG" in (c.text or "") for c in transport.calls)
        assert not any(isinstance(c, SendMessage) and "Продолжаем разговор!" in (c.text or "") for c in transport.calls)
        async with session_factory() as session:
            row_c = await session.get(CertificateIssuanceReceipt, rid_c)
            assert row_c.send_started_at is None
            assert await session.scalar(select(AutomationConversationState)) is None
            # Reset to pending to simulate pre-send crash recovery (reconcile_stuck_receipts)
            row_c.status = STATUS_CERT_SENT
            row_c.continuation_status = CONT_PENDING
            row_c.updated_at = datetime.utcnow() - timedelta(seconds=60)
            await session.commit()

        monkeypatch.setattr(automation_engine, "apply_service_data_blocks", orig_apply)
        transport.calls.clear()
        proc_spy.reset_mock()
        processed = await handlers.process_pending_telegram_certificate_continuations(bot, grace_seconds=20.0)
        assert processed == 1
        assert sum(1 for c in transport.calls if isinstance(c, SendMessage) and "AI DEBUG" in (c.text or "")) == 1
        assert sum(
            1
            for c in transport.calls
            if isinstance(c, SendMessage) and "AI DEBUG" not in (c.text or "") and "Продолжаем разговор!" in (c.text or "")
        ) == 1
        assert proc_spy.await_count >= 1
        async with session_factory() as session:
            assert len((await session.scalars(select(AutomationEvent).where(AutomationEvent.name == "AFTER_DOC_EV"))).all()) == 1
            conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == media_setup))
            assert json.loads(conv.current_state_json).get("fenced_ok") is True

        # Case D: Crash AFTER gate commits (before SendMessage) -> reconcile marks CONT_UNCERTAIN, never duplicates DATA
        rid_d = await _seed_pending_receipt("D")
        cont_d = 'Финал D!\n<DATA>{"current_state": {"d_done": true}, "events": ["EV_D"]}</DATA>'
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(return_value=cont_d))
        claim_d = await cfs.claim_receipt_for_continuation(session_factory, rid_d, user_id=media_setup, lease_seconds=1.0)
        assert claim_d is not None
        ok_d = await cfs.mark_continuation_send_started(
            session_factory,
            rid_d,
            user_id=media_setup,
            claim_token=claim_d.claim_token,
            deferred_service_blocks=[ServiceDataBlock(current_state={"d_done": True}, events=["EV_D"], metadata={}, save_mode="merge", raw_json="{}")],
        )
        assert ok_d is True
        # Second gate call with same token is rejected (send_started_at IS NULL guard)
        assert await cfs.mark_continuation_send_started(
            session_factory,
            rid_d,
            user_id=media_setup,
            claim_token=claim_d.claim_token,
            deferred_service_blocks=[ServiceDataBlock(current_state={"d_done": True}, events=["EV_D"], metadata={}, save_mode="merge", raw_json="{}")],
        ) is False
        await cfs.reconcile_stuck_receipts(session_factory, platform="telegram", now=datetime.utcnow() + timedelta(minutes=5))
        async with session_factory() as session:
            row_d = await session.get(CertificateIssuanceReceipt, rid_d)
            assert row_d.status == STATUS_COMPLETED and row_d.continuation_status == CONT_UNCERTAIN
            assert len((await session.scalars(select(AutomationEvent).where(AutomationEvent.name == "EV_D"))).all()) == 1
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_non_certificate_template_without_issue_date_and_kill_switch(
    session_factory, media_setup, monkeypatch
):
    source, _ = await seed_template(session_factory)
    w, _ = normalized_source(source).size
    base = {
        "font_key": "certificate_regular",
        "min_font_size": 12,
        "max_font_size": 28,
        "align": "center",
        "valign": "middle",
        "color": "#FFFFFF",
        "uppercase": False,
        "max_lines": 1,
        "required": True,
    }
    badge_cfg = bind_source(
        source,
        {
            "guest": {**base, "label": "Гость", "bbox": [20, 20, w - 20, 90], "sample_value": "Елена"},
            "role": {**base, "label": "Роль", "bbox": [20, 110, w - 20, 175], "sample_value": "Спикер"},
        },
    )
    async with session_factory() as session:
        media = await session.get(MediaLibrary, 3)
        media.file_name = "event_badge"
        media.render_template_config = badge_cfg
        media.render_template_enabled = True
        await session.commit()

    transport = ValidatingCertTelegramTransport()

    async def stream(*args, **kwargs):
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport)
    try:
        # 1. With continuation enabled: neutral event (no "сертификат", no issue_date) + 1 continuation call
        issuance = (
            'Ваш бейдж:\n[RENDER_IMG_MEDIA: event_badge | {"guest": "Елена", "role": "Спикер"}]\n'
            '<DATA>{"current_state": {"badge_issued": true}}</DATA>'
        )
        model = AsyncMock(side_effect=[issuance, "Увидимся на мероприятии!"])
        monkeypatch.setattr(ai_integration, "_call_gemini_api", model)
        await _send_user_text(dp, bot, media_setup, "Сделай бейдж", update_id=3601)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert model.await_count == 2
        async with session_factory() as session:
            ev = await session.scalar(select(DBMessage).where(DBMessage.role == "system_event"))
            assert "event_badge" in ev.content
            assert 'Гость: "Елена"' in ev.content and 'Роль: "Спикер"' in ev.content
            assert "сертификат" not in ev.content.lower()

        # 2. Operational kill-switch POST_ISSUANCE_CONTINUATION_ENABLED=false keeps v2 dedup & system_event & DATA, skips AI continuation
        monkeypatch.setenv("POST_ISSUANCE_CONTINUATION_ENABLED", "false")
        issuance2 = (
            'Бейдж 2:\n[RENDER_IMG_MEDIA: event_badge | {"guest": "Олег", "role": "Участник"}]\n'
            '<DATA>{"current_state": {"badge2": true}}</DATA>'
        )
        model2 = AsyncMock(side_effect=[issuance2, issuance2])
        monkeypatch.setattr(ai_integration, "_call_gemini_api", model2)
        await _send_user_text(dp, bot, media_setup, "Бейдж для Олега", update_id=3602)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2
        assert model2.await_count == 1  # No continuation AI call
        # Repeat does NOT re-send (v2 dedup preserved!), preserves user message, and replies without extra AI call
        ks_before = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Повтори бейдж Олега", update_id=3603)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2
        assert model2.await_count == 2
        assert any(
            isinstance(c, SendMessage) and DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE in (c.text or "")
            for c in transport.calls[ks_before:]
        )
        async with session_factory() as session:
            k2 = make_issuance_key(3, media_setup, {"guest": "Олег", "role": "Участник"})
            rec2 = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == k2))
            assert rec2.status == STATUS_COMPLETED
            assert rec2.event_status == EVENT_RECORDED
            assert rec2.continuation_status == CONT_SKIPPED
            assert rec2.continuation_error == "disabled_by_config"
            conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == media_setup))
            assert json.loads(conv.current_state_json).get("badge2") is True
            user_texts = [m.content for m in (await session.scalars(select(DBMessage).where(DBMessage.role == "user"))).all()]
            assert "Повтори бейдж Олега" in user_texts
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_duplicate_issuance_new_turn_vs_same_event_and_active_lease(session_factory, media_setup, monkeypatch):
    """Distinguish new real user turn (gets useful reply) from exact replay, hidden kickoff, and active concurrent lease."""
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    issuance = f'Вот новый сертификат!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]\n<DATA>{{"current_state": {{"dup_flag": true}}}}</DATA>'
    transport = ValidatingCertTelegramTransport()
    async def stream(*args, **kwargs):
        yield source
    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # Initial issuance (update_id / message_id = 5001)
        model = AsyncMock(side_effect=[
            f'Готово!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]',
            "Первое продолжение!",
        ])
        monkeypatch.setattr(ai_integration, "_call_gemini_api", model)
        await _send_user_text(dp, bot, media_setup, "Иван Солдатов", update_id=5001)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1

        # 1. New user turn (5002): AI mistakenly emits RENDER_IMG_MEDIA + false claim + DATA -> canonical re-turn answers question cleanly
        model.reset_mock(side_effect=True)
        model.side_effect = [issuance, "Встреча в пятницу в 15:00!"]
        s1 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Спасибо, а когда встреча?", update_id=5002)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        t1 = [c.text or "" for c in transport.calls[s1:] if isinstance(c, SendMessage)]
        assert any("Встреча в пятницу в 15:00!" in t for t in t1), t1
        assert not any("Вот новый сертификат!" in t for t in t1)
        # Verify strict user -> assistant -> user alternation on the canonical re-turn
        re_layout = model.await_args_list[1].kwargs["request_layout"]
        non_sys = [m["role"] for m in build_openai_chat_messages(re_layout) if m["role"] != "system"]
        assert non_sys[-3:] == ["user", "assistant", "user"], non_sys
        assert [c["role"] for c in build_gemini_contents(re_layout)[-3:]] == ["user", "model", "user"]
        async with session_factory() as session:
            assert await session.scalar(select(AutomationConversationState)) is None

        # 2. Exact same-event replay (message_id = 5001) -> 0 doc, 0 reply, 0 extra AI re-turn, 0 duplicate user row
        async with session_factory() as session:
            u_before = len((await session.scalars(select(DBMessage).where(DBMessage.user_id == media_setup, DBMessage.role == "user"))).all())
        model.reset_mock(side_effect=True)
        model.side_effect = [issuance]
        s2 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Иван Солдатов", update_id=5001)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert [c for c in transport.calls[s2:] if isinstance(c, SendMessage)] == []
        assert model.await_count == 1
        async with session_factory() as session:
            u_after = len((await session.scalars(select(DBMessage).where(DBMessage.user_id == media_setup, DBMessage.role == "user"))).all())
            assert u_after == u_before

        # 3. Hidden kickoff on completed receipt -> silent (no extra reply)
        model.reset_mock(side_effect=True)
        model.side_effect = [issuance]
        s3 = len(transport.calls)
        kickoff = handlers.ScopedAIKickoff(user_id=media_setup, expected_dialogue_id=1, expected_topic_id=1, synthetic_prompt="[hidden]", is_hidden=True)
        await handlers.process_buffered_messages(media_setup, bot, None, scoped_kickoff=kickoff)
        assert [c for c in transport.calls[s3:] if isinstance(c, SendMessage)] == []

        # 4. New turn where canonical re-turn fails (AIServiceError) -> fallback notice
        orig_gen = ai_integration.generate_response
        calls_n = {"n": 0}
        async def fail_second(*args, **kwargs):
            calls_n["n"] += 1
            if calls_n["n"] == 2:
                raise AIServiceError("boom")
            return issuance
        monkeypatch.setattr(ai_integration, "generate_response", fail_second)
        s4 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Повтори ещё раз", update_id=5004)
        assert any(isinstance(c, SendMessage) and DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE in (c.text or "") for c in transport.calls[s4:])
        monkeypatch.setattr(ai_integration, "generate_response", orig_gen)

        # 5. process_user_prompt & handle_photo_message on completed receipt -> both get replies
        model.reset_mock(side_effect=True)
        model.side_effect = [issuance, "Ответ из prompt!"]
        s5 = len(transport.calls)
        fake_msg = Message(message_id=5005, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"), from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"), text="btn").as_(bot)
        await handlers.process_user_prompt(fake_msg, media_setup, "кнопка", bot, state=None)
        assert any(isinstance(c, SendMessage) and "Ответ из prompt!" in (c.text or "") for c in transport.calls[s5:])

        monkeypatch.setattr(ai_integration, "analyze_image_content", AsyncMock(return_value=issuance))
        model.reset_mock(side_effect=True)
        model.side_effect = ["Ответ на фото!"]
        s6 = len(transport.calls)
        await dp.feed_update(bot, Update(update_id=5006, message=Message(
            message_id=5006, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"),
            from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"), caption="ещё раз",
            photo=[PhotoSize(file_id="telegram-source", file_unique_id="u", width=100, height=100)],
        )))
        assert any(isinstance(c, SendMessage) and "Ответ на фото!" in (c.text or "") for c in transport.calls[s6:])

        # 6. Active concurrent lease on STATUS_SENDING -> silent (0 SendMessage), user message saved
        vals_act = {"recipient": "Активный Лизинг", "issue_date": "07.11.2026"}
        async with session_factory() as session:
            session.add(CertificateIssuanceReceipt(
                user_id=media_setup, topic_id=1, dialogue_id=1,
                issuance_key=make_issuance_key(3, media_setup, vals_act, date="07.11.2026"),
                status="sending_cert", claim_token="tok-act",
                lease_until=datetime.utcnow() + timedelta(seconds=60),
            ))
            await session.commit()
        model.reset_mock(side_effect=True)
        model.side_effect = [f'[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals_act, ensure_ascii=False)}]']
        s7 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Пока идёт отправка", update_id=5007)
        assert [c for c in transport.calls[s7:] if isinstance(c, SendMessage)] == []
        async with session_factory() as session:
            assert any(m.content == "Пока идёт отправка" for m in (await session.scalars(select(DBMessage).where(DBMessage.role == "user"))).all())

        # 7. STATUS_CERT_SENT with kill-switch OFF (stale snapshot guard) & transient Phase 2 failure
        monkeypatch.setenv("POST_ISSUANCE_CONTINUATION_ENABLED", "false")
        vals_cs = {"recipient": "Через CertSent", "issue_date": "07.11.2026"}
        snap_cs = serialize_issued_snapshot(build_issued_snapshot(
            media_id=3, template_name="panda_certificate", config_identity="c1", source_sha256=None,
            user_id=media_setup, platform="telegram", chat_id=media_setup, dialogue_id=1, topic_id=1,
            issue_date="07.11.2026", values=vals_cs, assistant_history_text="ok",
        ))
        async with session_factory() as session:
            session.add(CertificateIssuanceReceipt(
                user_id=media_setup, topic_id=1, dialogue_id=1,
                issuance_key=make_issuance_key(3, media_setup, vals_cs, date="07.11.2026"),
                status=STATUS_CERT_SENT, event_status=EVENT_PENDING, continuation_status=CONT_PENDING,
                issued_snapshot_json=snap_cs, certificate_message_id="88",
            ))
            await session.commit()
        monkeypatch.setattr(handlers, "settle_pending_receipts_on_user_message", AsyncMock(return_value=()))
        model.reset_mock(side_effect=True)
        model.side_effect = [f'[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals_cs, ensure_ascii=False)}]']
        s8 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Повтор при cert_sent", update_id=5008)
        assert any(isinstance(c, SendMessage) and DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE in (c.text or "") for c in transport.calls[s8:])
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_entry_points_ai_button_photo_kickoff_and_retry(session_factory, media_setup, monkeypatch):
    """Real Dispatcher routing for AI-button callback, photo message, hidden kickoff, and ai_retry callback."""
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    transport = ValidatingCertTelegramTransport()
    async def stream(*args, **kwargs):
        yield source
    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # 1. AI-button callback (ai_btn:get_cert) via Dispatcher
        from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
        kb_markup = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="Получить", callback_data="ai_btn:get_cert")]])
        model = AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Кнопка Тест"}]',
            "После кнопки!",
        ])
        monkeypatch.setattr(ai_integration, "_call_gemini_api", model)
        await dp.feed_update(bot, Update(update_id=5101, callback_query=CallbackQuery(
            id="cb-btn-1", from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"),
            chat_instance="ci", data="ai_btn:get_cert",
            message=Message(message_id=5101, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"), text="Выбери", reply_markup=kb_markup),
        )))
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert any(isinstance(c, SendMessage) and "После кнопки!" in (c.text or "") for c in transport.calls)

        # 2. Photo message through real Dispatcher.feed_update
        monkeypatch.setattr(ai_integration, "analyze_image_content", AsyncMock(return_value='[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Фото Диспатчер"}]'))
        model.reset_mock(side_effect=True)
        model.side_effect = ["После фото!"]
        await dp.feed_update(bot, Update(update_id=5102, message=Message(
            message_id=5102, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"),
            from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"), caption="сделай",
            photo=[PhotoSize(file_id="telegram-source", file_unique_id="u2", width=100, height=100)],
        )))
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2
        assert any(isinstance(c, SendMessage) and "После фото!" in (c.text or "") for c in transport.calls)

        # 3. Hidden kickoff via _start_telegram_hidden_kickoff
        model.reset_mock(side_effect=True)
        model.side_effect = [
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Скрытый Кикофф"}]',
            "После кикоффа!",
        ]
        await handlers._start_telegram_hidden_kickoff(media_setup, bot, None, "[СИСТЕМНОЕ СООБЩЕНИЕ: старт]", dialogue_id=1, topic_id=1)
        task = handlers.user_processing_tasks.get(media_setup)
        if task:
            await task
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 3
        assert any(isinstance(c, SendMessage) and "После кикоффа!" in (c.text or "") for c in transport.calls)

        # 4. Terminal AI failure -> real ai_retry:<log_id> callback via Dispatcher -> succeeds with doc + continuation
        model.reset_mock(side_effect=True)
        model.side_effect = TimeoutError("primary down")
        s_fail = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Попробуй выдать ретраем", update_id=5104)
        retry_btn = None
        retry_msg_id = 5105
        for c in transport.calls[s_fail:]:
            if isinstance(c, SendMessage) and c.reply_markup:
                for row in c.reply_markup.inline_keyboard:
                    for b in row:
                        if (b.callback_data or "").startswith("ai_retry:"):
                            retry_btn = b
        assert retry_btn is not None, [getattr(c, "reply_markup", None) for c in transport.calls[s_fail:] if isinstance(c, SendMessage)]
        model.reset_mock(side_effect=True)
        model.side_effect = [
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Ретрай Успех"}]',
            "После ретрая!",
        ]
        await dp.feed_update(bot, Update(update_id=5106, callback_query=CallbackQuery(
            id="cb-retry-1", from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"),
            chat_instance="ci", data=retry_btn.callback_data,
            message=Message(message_id=retry_msg_id, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"), text="err",
                            reply_markup=InlineKeyboardMarkup(inline_keyboard=[[retry_btn]])),
        )))
        task = handlers.user_processing_tasks.get(media_setup)
        if task:
            await task
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 4
        assert any(isinstance(c, SendMessage) and "После ретрая!" in (c.text or "") for c in transport.calls)
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_real_ai_fallback_retry_and_terminal_without_mocking_generate_response(session_factory, media_setup, monkeypatch):
    """Exercise real ai_integration.generate_response primary/fallback/retry paths on issuance and continuation."""
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    async with session_factory() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.provider = "Deepseek"
        cfg.deepseek_model = "deepseek-v4-flash"
        cfg.deepseek_api_key = "ds-test-key"
        cfg.fallback_provider = "Gemini"
        cfg.fallback_model = "gemini-2.5-flash"
        cfg.gemini_api_key = "gm-test-key"
        cfg.allow_fallback = True
        cfg.primary_timeout = 5
        cfg.fallback_timeout = 5
        await session.commit()

    transport = ValidatingCertTelegramTransport()
    async def stream(*args, **kwargs):
        yield source
    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # 1. Primary fails on issuance -> fallback succeeds; primary fails on continuation -> fallback fails once (TimeoutError) then retry succeeds
        ds_mock = AsyncMock(side_effect=[TimeoutError("ds issue"), TimeoutError("ds cont")])
        gm_mock = AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Фоллбек Ретрай"}]',
            TimeoutError("gm cont transient"),
            "Продолжение после ретрая fallback!",
        ])
        monkeypatch.setattr(ai_integration, "_call_deepseek_api", ds_mock)
        monkeypatch.setattr(ai_integration, "_call_gemini_api", gm_mock)
        await _send_user_text(dp, bot, media_setup, "Сделай с fallback", update_id=5201)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert any(isinstance(c, SendMessage) and "Продолжение после ретрая fallback!" in (c.text or "") for c in transport.calls)
        assert ds_mock.await_count == 2
        assert gm_mock.await_count == 3

        # 2. Primary + fallback both fail on continuation -> terminal AIServiceError -> notice, 0 extra outer retries
        ds_mock2 = AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Оба Упали"}]',
            TimeoutError("ds down"),
        ])
        gm_mock2 = AsyncMock(side_effect=TimeoutError("gm down"))
        monkeypatch.setattr(ai_integration, "_call_deepseek_api", ds_mock2)
        monkeypatch.setattr(ai_integration, "_call_gemini_api", gm_mock2)
        s2 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Второй с падением", update_id=5202)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2
        assert any(isinstance(c, SendMessage) and CONTINUATION_FAILED_USER_MESSAGE in (c.text or "") for c in transport.calls[s2:])
        async with session_factory() as session:
            k = make_issuance_key(3, media_setup, {"recipient": "Оба Упали", "issue_date": "07.11.2026"}, date="07.11.2026")
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == k))
            assert rec.status == STATUS_COMPLETED and rec.continuation_status == CONT_FAILED and rec.continuation_attempts == 1
            logs = (await session.scalars(select(AILog).where(AILog.user_id == media_setup))).all()
            assert any(l.attempt_role == "fallback" and l.status == "success" for l in logs)
            assert any(l.attempt_role == "fallback" and l.status == "error" for l in logs)
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_continuation_shapes_html_fallback_empty_guard_and_directives(session_factory, media_setup, monkeypatch):
    """Test long split, HTML + invalid-HTML fallback, DATA-only empty reply guard, AI button click, real automation, SHOW_IMG, and RUN_TEST."""
    source, _ = await seed_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    async with session_factory() as session:
        # Real automation handler triggered by CERT_REAL_AUTO event
        handler = AutomationHandler(name="RealAuto", is_active=True, all_topics=True, include_main_dialogue=True)
        handler.conditions = [AutomationCondition(condition_type="event", operator="equals", expected_value="CERT_REAL_AUTO", sort_order=0)]
        handler.actions = [AutomationAction(action_type="send_message", recipient_type="selected_user", recipient_user_id=media_setup, message_template="АВТОМАТИЗАЦИЯ СРАБОТАЛА!", sort_order=0)]
        session.add(handler)
        session.add(TestConfig(id=1, is_enabled=True, show_progress=True))
        session.add(TestQuestion(text="Первый вопрос теста?", category="cat", sort_order=0))
        await session.commit()

    bad_html_fired = {"done": False}
    class HtmlFlakyTransport(ValidatingCertTelegramTransport):
        async def make_request(self, bot, method, timeout=None):
            if isinstance(method, SendMessage) and method.parse_mode == "HTML" and "СЛОМАННЫЙ" in (method.text or "") and not bad_html_fired["done"]:
                bad_html_fired["done"] = True
                raise TelegramBadRequest(method=method, message="Bad Request: can't parse entities: Can't find end tag")
            return await super().make_request(bot, method, timeout)

    transport = HtmlFlakyTransport()
    async def stream(*args, **kwargs):
        yield source
    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # 1. Long reply (>4500 chars) + HTML/Markdown -> split into >=2 chunks with parse_mode='HTML'
        long_cont = "**Заголовок** & <ok>\n\n" + ("Длинный абзац текста. " * 230)
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Длинный Ответ"}]',
            long_cont,
        ]))
        s1 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "1", update_id=5301)
        chunks = [c for c in transport.calls[s1:] if isinstance(c, SendMessage) and ("Заголовок" in (c.text or "") or "Длинный абзац" in (c.text or ""))]
        assert len(chunks) >= 2 and chunks[0].parse_mode == "HTML" and "<b>Заголовок</b>" in chunks[0].text and "&amp;" in chunks[0].text

        # 2. Invalid HTML on continuation -> real _safe_send_html recovers and delivers text
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Битый HTML"}]',
            "СЛОМАННЫЙ <b>текст",
        ]))
        s2 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "2", update_id=5302)
        assert bad_html_fired["done"] is True
        assert any(isinstance(c, SendMessage) and "СЛОМАННЫЙ" in (c.text or "") for c in transport.calls[s2:])

        # 3. Empty visible continuation (only <DATA>...) -> rejected BEFORE send-gate, DATA NOT applied, failure notice sent
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Пустой Ответ"}]',
            '<DATA>{"current_state": {"blank_only": true}}</DATA>',
        ]))
        s3 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "3", update_id=5303)
        assert any(isinstance(c, SendMessage) and CONTINUATION_FAILED_USER_MESSAGE in (c.text or "") for c in transport.calls[s3:])
        async with session_factory() as session:
            k3 = make_issuance_key(3, media_setup, {"recipient": "Пустой Ответ", "issue_date": "07.11.2026"}, date="07.11.2026")
            rec3 = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == k3))
            assert rec3.continuation_status == CONT_FAILED
            assert await session.scalar(select(AutomationConversationState)) is None

        # 4. Continuation with AI button + real AutomationHandler + SHOW_IMG -> click actual button -> follow-up AI reply
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Кнопка Авто"}]',
            'Продолжаем!\n[SHOW_IMG: portrait]\n[Записаться](btn:book_now)\n<DATA>{"events": ["CERT_REAL_AUTO"], "current_state": {"offered": true}}</DATA>',
            "Отлично, записал тебя!",
        ]))
        s4 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "4", update_id=5304)
        after4 = transport.calls[s4:]
        assert any(isinstance(c, SendMessage) and "АВТОМАТИЗАЦИЯ СРАБОТАЛА!" in (c.text or "") for c in after4), [getattr(c, "text", None) for c in after4 if isinstance(c, SendMessage)]
        assert any(isinstance(c, SendPhoto) for c in after4)
        book_msg = next(c for c in after4 if isinstance(c, SendMessage) and c.reply_markup and "book_now" in str(c.reply_markup))
        book_btn = next(b for row in book_msg.reply_markup.inline_keyboard for b in row if b.callback_data and "book_now" in b.callback_data)
        s4b = len(transport.calls)
        await dp.feed_update(bot, Update(update_id=5305, callback_query=CallbackQuery(
            id="cb-book-1", from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"),
            chat_instance="ci", data=book_btn.callback_data,
            message=Message(message_id=5305, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"), text=book_msg.text, reply_markup=book_msg.reply_markup),
        )))
        assert any(isinstance(c, SendMessage) and "Отлично, записал тебя!" in (c.text or "") for c in transport.calls[s4b:])

        # 5. Continuation with [START_TEST] directive -> starts TestSession and sends question 1
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Старт Теста"}]',
            "Пройдём короткий тест!\n[START_TEST]",
        ]))
        s5 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "5", update_id=5306)
        assert any(isinstance(c, SendMessage) and "Первый вопрос теста?" in (c.text or "") for c in transport.calls[s5:])
        async with session_factory() as session:
            assert await session.scalar(select(TestSession).where(TestSession.user_id == media_setup)) is not None
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_different_templates_dates_real_topic_switch_new_dialogue_and_max_isolation(session_factory, media_setup, monkeypatch):
    """Cover 2 different templates in same scope, MSK date rollover, real select_topic_ callback, new dialogue, and TG recovery ignoring MAX."""
    source, _ = await seed_template(session_factory)
    w, _ = normalized_source(source).size
    cfg2 = bind_source(source, {
        "guest": {"label": "Гость", "bbox": [40, 40, min(w - 40, 260), 100], "font_key": "certificate_regular",
                  "min_font_size": 12, "max_font_size": 24, "align": "center", "valign": "middle",
                  "color": "#FFFFFF", "uppercase": False, "max_lines": 1, "required": True},
    })
    async with session_factory() as session:
        m2 = MediaLibrary(id=301, file_id="telegram-source", file_name="second_badge", media_type="photo",
                          render_template_enabled=True, render_template_config=cfg2)
        session.add(m2)
        await session.flush()
        await session.execute(media_collection_items.insert().values(collection_id=1, media_id=301))
        # Seed a pending MAX receipt to confirm TG recovery ignores MAX
        session.add(CertificateIssuanceReceipt(
            user_id=100000000007, topic_id=1, dialogue_id=1, issuance_key="v2:max-only-rec",
            status=STATUS_CERT_SENT, event_status=EVENT_PENDING, continuation_status=CONT_PENDING,
            updated_at=datetime.utcnow() - timedelta(minutes=5),
        ))
        await session.commit()

    clock = {"now": datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc)}
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: clock["now"])
    transport = ValidatingCertTelegramTransport()
    async def stream(*args, **kwargs):
        yield source
    monkeypatch.setattr(transport, "stream_content", stream)
    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # 1. Two different templates in same topic/dialogue
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Один Клиент"}]', "Cont 1",
            '[RENDER_IMG_MEDIA: second_badge | {"guest": "Один Клиент"}]', "Cont 2",
        ]))
        await _send_user_text(dp, bot, media_setup, "Шаблон 1", update_id=5401)
        await _send_user_text(dp, bot, media_setup, "Шаблон 2", update_id=5402)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2

        # 2. Same template + same recipient on next MSK date -> issues 3rd doc
        clock["now"] = datetime(2026, 11, 7, 21, 5, 0, tzinfo=timezone.utc)  # 08.11.2026 MSK
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Один Клиент"}]', "Cont 3",
        ]))
        await _send_user_text(dp, bot, media_setup, "На следующий день", update_id=5403)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 3

        # 3. Real select_topic_2 callback changes current_topic_id -> then new dialogue (dialogue_id=2) allows re-issuance
        await dp.feed_update(bot, Update(update_id=5404, callback_query=CallbackQuery(
            id="cb-t2", from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"),
            chat_instance="ci", data="select_topic_2",
            message=Message(message_id=5404, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"), text="topics"),
        )))
        async with session_factory() as session:
            u = await session.get(User, media_setup)
            assert u.current_topic_id == 2
            u.current_topic_id = 1
            u.current_dialogue_id = 2
            await session.commit()
        monkeypatch.setattr(ai_integration, "_call_gemini_api", AsyncMock(side_effect=[
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Один Клиент"}]', "Cont 4 new dlg",
        ]))
        await _send_user_text(dp, bot, media_setup, "В новом диалоге", update_id=5405)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 4

        # 4. TG recovery ignores pending MAX receipt
        recovered = await handlers.process_pending_telegram_certificate_continuations(bot, grace_seconds=0)
        assert recovered == 0
        async with session_factory() as session:
            mx_rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == "v2:max-only-rec"))
            assert mx_rec.status == STATUS_CERT_SENT and mx_rec.event_status == EVENT_PENDING
    finally:
        await _close_dispatcher(bot, dp)


@pytest.mark.asyncio
async def test_telegram_restart_same_event_replay_across_date_and_params_vs_new_message(session_factory, media_setup, monkeypatch):
    """After restart, replaying the same source event must never re-issue on date rollover or altered AI params; new user turns still issue."""
    from ai_request_singleflight import single_flight
    from ai_retry_policy import clear_retry_claims
    from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
    from event_service import _user_tx_locks

    source, _ = await seed_template(session_factory)
    clock = {"now": datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc)}  # 07.11.2026 MSK
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: clock["now"])

    fail_next_send = {"value": False}

    class FlakyReplayTransport(ValidatingCertTelegramTransport):
        async def make_request(self, bot, method, timeout=None):
            if isinstance(method, SendDocument) and fail_next_send["value"]:
                fail_next_send["value"] = False
                raise TelegramBadRequest(method=method, message="Bad Request: temporary bad file")
            return await super().make_request(bot, method, timeout)

    stream_calls = {"count": 0}
    transport = FlakyReplayTransport()

    async def stream(*args, **kwargs):
        stream_calls["count"] += 1
        yield source

    monkeypatch.setattr(transport, "stream_content", stream)

    def _clear_in_memory():
        clear_retry_claims()
        handlers.user_message_buffers.clear()
        handlers.user_message_buffer_event_ids.clear()
        handlers.user_message_buffer_leases.clear()
        handlers.user_processing_tasks.clear()
        handlers.user_isolated_turn_queues.clear()
        handlers.user_scheduling_locks.clear()
        handlers._ai_button_claims.clear()
        handlers.user_locks.clear()
        single_flight._active_leases.clear()
        _user_tx_locks.clear()

    async def _restart(cur_bot, cur_dp):
        await _close_dispatcher(cur_bot, cur_dp)
        _clear_in_memory()
        new_bot, new_dp = _make_dispatcher(transport, include_automation=True)
        return new_bot, new_dp

    bot, dp = _make_dispatcher(transport, include_automation=True)
    try:
        # 1. Initial successful issuance on 07.11.2026 MSK (update_id/message_id = 6001)
        model = AsyncMock(side_effect=[
            f'Готово!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]',
            "Первое продолжение!",
        ])
        monkeypatch.setattr(ai_integration, "_call_gemini_api", model)
        await _send_user_text(dp, bot, media_setup, "Иван Солдатов", update_id=6001)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert stream_calls["count"] == 1
        async with session_factory() as session:
            receipts_1 = (await session.scalars(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))).all()
            assert len(receipts_1) == 1 and receipts_1[0].status == STATUS_COMPLETED
            users_1 = len((await session.scalars(select(DBMessage).where(DBMessage.user_id == media_setup, DBMessage.role == "user"))).all())

        # 2. Restart + replay of the exact same source event AFTER server MSK date rollover (08.11.2026)
        bot, dp = await _restart(bot, dp)
        clock["now"] = datetime(2026, 11, 7, 21, 5, 0, tzinfo=timezone.utc)  # 08.11.2026 MSK
        model.reset_mock(side_effect=True)
        model.side_effect = [
            f'Готово!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]',
        ]
        s2 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Иван Солдатов", update_id=6001)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1, "Date-rollover replay must not re-issue"
        assert [c for c in transport.calls[s2:] if isinstance(c, SendMessage)] == []
        assert stream_calls["count"] == 1

        # 3. Restart + replay of the exact same source event when AI returns altered params + DATA (and even broken directive / topic switch)
        bot, dp = await _restart(bot, dp)
        model.reset_mock(side_effect=True)
        model.side_effect = [
            'Готово!\n[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Иван И. Солдатов"}]\n<DATA>{"current_state": {"replay_leak": true}}</DATA>',
        ]
        s3 = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Иван Солдатов", update_id=6001)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1, "Altered-params replay must not re-issue"
        assert [c for c in transport.calls[s3:] if isinstance(c, SendMessage)] == []
        assert stream_calls["count"] == 1

        # 3b. Replay after restart with invalid RENDER_IMG_MEDIA payload -> still silent, no TemplateRenderError
        bot, dp = await _restart(bot, dp)
        model.reset_mock(side_effect=True)
        model.side_effect = ["[RENDER_IMG_MEDIA: panda_certificate | {}]"]
        s3b = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Иван Солдатов", update_id=6001)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert [c for c in transport.calls[s3b:] if isinstance(c, SendMessage)] == []

        # 3c. Replay after switching topic -> still suppressed against original source event
        async with session_factory() as session:
            (await session.get(User, media_setup)).current_topic_id = 2
            await session.commit()
        bot, dp = await _restart(bot, dp)
        model.reset_mock(side_effect=True)
        model.side_effect = ['[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Другой После Темы"}]']
        s3c = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Иван Солдатов", update_id=6001)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 1
        assert [c for c in transport.calls[s3c:] if isinstance(c, SendMessage)] == []
        async with session_factory() as session:
            (await session.get(User, media_setup)).current_topic_id = 1
            await session.commit()
            assert len((await session.scalars(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == media_setup))).all()) == 1
            assert len((await session.scalars(select(DBMessage).where(DBMessage.user_id == media_setup, DBMessage.role == "user"))).all()) == users_1
            assert await session.scalar(select(AutomationConversationState)) is None

        # 3d. Callback (ai_btn:) issuance + restart + same callback.id replay on new date/params -> suppressed
        kb_markup = InlineKeyboardMarkup(inline_keyboard=[[InlineKeyboardButton(text="Выдать", callback_data="ai_btn:cert_go")]])
        model.reset_mock(side_effect=True)
        model.side_effect = [
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Кнопка Повтор"}]',
            "После кнопки!",
        ]
        await dp.feed_update(bot, Update(update_id=6010, callback_query=CallbackQuery(
            id="cb-replay-6010", from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"),
            chat_instance="ci", data="ai_btn:cert_go",
            message=Message(message_id=6010, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"), text="go", reply_markup=kb_markup),
        )))
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2

        bot, dp = await _restart(bot, dp)
        model.reset_mock(side_effect=True)
        model.side_effect = ['[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Кнопка Другое Имя"}]']
        s3d = len(transport.calls)
        await dp.feed_update(bot, Update(update_id=6010, callback_query=CallbackQuery(
            id="cb-replay-6010", from_user=TelegramUser(id=media_setup, is_bot=False, first_name="A"),
            chat_instance="ci", data="ai_btn:cert_go",
            message=Message(message_id=6010, date=datetime.now(timezone.utc), chat=Chat(id=media_setup, type="private"), text="go", reply_markup=kb_markup),
        )))
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 2
        assert [c for c in transport.calls[s3d:] if isinstance(c, SendMessage) and c.text != "Ответ принят: Выдать"] == []
        assert stream_calls["count"] == 2

        # 4. New real user messages with altered params and with new date -> legitimate new issuances
        bot, dp = await _restart(bot, dp)
        model.reset_mock(side_effect=True)
        model.side_effect = [
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Мария Смирнова"}]',
            "Для Марии готово!",
        ]
        s4a = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Теперь для Марии Смирновой", update_id=6002)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 3
        assert any(isinstance(c, SendMessage) and "Для Марии готово!" in (c.text or "") for c in transport.calls[s4a:])

        model.reset_mock(side_effect=True)
        model.side_effect = [
            f'[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]',
            "Новый за 08.11.2026 готов!",
        ]
        s4b = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Сделай новый для Ивана на сегодня", update_id=6003)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 4
        assert any(isinstance(c, SendMessage) and "Новый за 08.11.2026 готов!" in (c.text or "") for c in transport.calls[s4b:])

        # 4b. Replay of 6001 when AI picks an already-completed OTHER doc (Мария Смирнова) -> still silent same_event (not a new-turn reply)
        bot, dp = await _restart(bot, dp)
        model.reset_mock(side_effect=True)
        model.side_effect = ['[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Мария Смирнова"}]']
        s4c = len(transport.calls)
        await _send_user_text(dp, bot, media_setup, "Иван Солдатов", update_id=6001)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 4
        assert [c for c in transport.calls[s4c:] if isinstance(c, SendMessage)] == []

        # 5. failed_before_send on 6004 -> restart + date rollover + altered params -> single retryable issuance updates issuance_key
        fail_next_send["value"] = True
        model.reset_mock(side_effect=True)
        model.side_effect = ['[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Олег Черновик"}]']
        await _send_user_text(dp, bot, media_setup, "Олег", update_id=6004)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 4

        bot, dp = await _restart(bot, dp)
        clock["now"] = datetime(2026, 11, 8, 21, 5, 0, tzinfo=timezone.utc)  # 09.11.2026 MSK
        model.reset_mock(side_effect=True)
        model.side_effect = [
            '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Олег Итоговый"}]',
            "Олегу выдано!",
        ]
        await _send_user_text(dp, bot, media_setup, "Олег", update_id=6004)
        assert sum(1 for c in transport.calls if isinstance(c, SendDocument)) == 5
        async with session_factory() as session:
            k_final = make_issuance_key(3, media_setup, {"recipient": "Олег Итоговый", "issue_date": "09.11.2026"}, date="09.11.2026")
            k_old = make_issuance_key(3, media_setup, {"recipient": "Олег Черновик", "issue_date": "08.11.2026"}, date="08.11.2026")
            rec_final = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == k_final))
            rec_old = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == k_old))
            assert rec_final is not None and rec_final.status == STATUS_COMPLETED
            assert rec_old is None
    finally:
        await _close_dispatcher(bot, dp)
