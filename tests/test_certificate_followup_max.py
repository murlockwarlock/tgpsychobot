"""MAX Application integration tests for simplified post-issuance continuation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import select

import ai_integration
import automation_admin
import automation_events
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
    STATUS_CERT_SENT,
    STATUS_COMPLETED,
    STATUS_FAILED_BEFORE_SEND,
    STATUS_UNCERTAIN,
    build_issued_snapshot,
    serialize_issued_snapshot,
)
import database
from database import (
    AIConfig,
    AutomationConversationState,
    CertificateIssuanceReceipt,
    MediaLibrary,
    Message as DBMessage,
    TestConfig,
    TestQuestion,
    TestSession,
    Topic,
    User,
)
import handlers
from max_messenger_bot import ai as max_ai, app as max_app, storage as max_storage
from max_messenger_bot.api import MaxApiError
from max_messenger_bot.identity import raw_max_user_id
from max_messenger_bot.services import common
import media_templates
from tests.test_media_image_edit import (  # noqa: F401
    MaxTransport,
    async_engine,
    clean_runtime,
    media_setup,
    session_factory,
    setup_tg_user,
)
from tests.test_media_templates import VALUES, assert_pixels, seed_template

MAX_RAW_UID = 7
MAX_UID = 100000000007


@pytest_asyncio.fixture(autouse=True)
async def patch_session_makers(session_factory, monkeypatch):
    from max_messenger_bot import legacy as max_legacy
    from max_messenger_bot.services import tests as max_tests
    for mod in (database, handlers, ai_integration, automation_admin, automation_events, common, max_ai, max_app, max_storage, max_tests, max_legacy):
        if hasattr(mod, "async_session_maker"):
            monkeypatch.setattr(mod, "async_session_maker", session_factory)


async def _seed_max_template(session_factory):
    source, config = await seed_template(session_factory)
    async with session_factory() as session:
        tg_tpl = await session.get(MediaLibrary, 3)
        if tg_tpl is not None:
            tg_tpl.file_name = "telegram-template"
        mx = await session.get(MediaLibrary, 40)
        mx.render_template_enabled = True
        mx.render_template_config = config
        mx.file_name = "panda_certificate"
        user = await session.get(User, MAX_UID)
        if user is not None:
            user.current_topic_id = 1
            user.current_dialogue_id = 1
        await session.commit()
    return source, config


async def _wait_tasks(application: max_app.MaxBotApplication):
    if application.background_tasks:
        await asyncio.gather(*list(application.background_tasks))


@pytest.mark.asyncio
async def test_max_full_delivery_and_inline_continuation(session_factory, media_setup, monkeypatch):
    source, config = await _seed_max_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))

    issuance = (
        f'Вот документ:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]\n'
        '<DATA>{"current_state": {"max_done": true}}</DATA>'
    )
    continuation = "Продолжаем диалог в MAX!"
    model = AsyncMock(side_effect=[issuance, continuation])
    monkeypatch.setattr(max_ai, "_dispatch_provider", model)

    application = max_app.MaxBotApplication(client)
    await application.handle_update(
        {
            "update_type": "message_created",
            "update_id": "mx-1",
            "message": {
                "sender": {"user_id": MAX_RAW_UID, "name": "MaxUser"},
                "recipient": {"chat_id": 100},
                "body": {"mid": "m-1", "text": "Выдайте документ"},
            },
        }
    )
    await _wait_tasks(application)

    assert len(client.uploads) == 1
    assert_pixels(source, client.uploads[0][1], config)
    assert model.await_count == 2
    assert any(continuation in kwargs.get("json_data", {}).get("text", "") for _, _, kwargs in client.wire)
    assert not any("cert_meet:" in json.dumps(kwargs, ensure_ascii=False) for _, _, kwargs in client.wire)

    async with session_factory() as session:
        rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == MAX_UID))
        assert rec.chat_id == 100
        assert rec.status == STATUS_COMPLETED
        assert rec.event_status == EVENT_RECORDED
        assert rec.continuation_status == CONT_COMPLETED
        conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == MAX_UID))
        assert conv is not None and json.loads(conv.current_state_json).get("max_done") is True
        msgs = (await session.scalars(select(DBMessage).where(DBMessage.user_id == MAX_UID).order_by(DBMessage.id.asc()))).all()
        assert [m.role for m in msgs] == ["user", "assistant", "system_event", "assistant"]


@pytest.mark.asyncio
async def test_max_run_ai_dialogue_with_image_defers_data_and_continues(session_factory, media_setup, monkeypatch):
    source, _ = await _seed_max_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    async with session_factory() as session:
        ai_cfg = await session.get(database.AIConfig, 1)
        ai_cfg.vision_provider = "Gemini"
        ai_cfg.gemini_api_key = "test-key"
        await session.commit()

    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))

    issuance = (
        f'По фото готово:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]\n'
        '<DATA>{"current_state": {"img_deferred": true}}</DATA>'
    )
    monkeypatch.setattr(max_ai, "_analyze_gemini", AsyncMock(return_value=issuance))
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(return_value="Продолжение после фото MAX!"))

    # Verify analyze_image defers <DATA> and does NOT apply it if upload fails
    orig_upload = client.upload_file
    client.upload_file = AsyncMock(side_effect=RuntimeError("upload failed"))
    await common.run_ai_dialogue_with_image(client, 100, MAX_UID, source, "Разбери")
    async with session_factory() as session:
        assert await session.scalar(select(AutomationConversationState)) is None
        rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == MAX_UID))
        assert rec is not None and rec.status == STATUS_FAILED_BEFORE_SEND

    # Now upload succeeds -> <DATA> applied and continuation runs
    client.upload_file = orig_upload
    monkeypatch.setattr(max_ai, "_analyze_gemini", AsyncMock(return_value=issuance))
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(return_value="Продолжение после фото MAX!"))
    await common.run_ai_dialogue_with_image(client, 100, MAX_UID, source, "Разбери ещё раз")
    assert any("Продолжение после фото MAX!" in kwargs.get("json_data", {}).get("text", "") for _, _, kwargs in client.wire)
    async with session_factory() as session:
        conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == MAX_UID))
        assert conv is not None and json.loads(conv.current_state_json).get("img_deferred") is True


@pytest.mark.asyncio
async def test_max_upload_error_vs_send_timeout(session_factory, media_setup, monkeypatch):
    source, _ = await _seed_max_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))

    issuance = (
        f'Готово:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]\n'
        '<DATA>{"current_state": {"should_apply": false}}</DATA>'
    )
    # 1. upload_file error -> failed_before_send, send_media_attachment not called
    client.upload_file = AsyncMock(side_effect=MaxApiError("upload boom"))
    monkeypatch.setattr(client, "send_media_attachment", AsyncMock())
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(return_value=issuance))
    app = max_app.MaxBotApplication(client)
    await app.handle_update(
        {
            "update_type": "message_created",
            "update_id": "mx-up-err",
            "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "m1", "text": "go"}},
        }
    )
    await _wait_tasks(app)
    client.send_media_attachment.assert_not_awaited()
    async with session_factory() as session:
        rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == MAX_UID))
        assert rec.status == STATUS_FAILED_BEFORE_SEND

    # 2. send_media_attachment timeout -> uncertain, no duplicate, no event, no <DATA>, no continuation
    client.upload_file = AsyncMock(return_value={"token": "tok-1"})
    client.send_media_attachment = AsyncMock(side_effect=asyncio.TimeoutError())
    model = AsyncMock(return_value=issuance)
    monkeypatch.setattr(max_ai, "_dispatch_provider", model)
    await app.handle_update(
        {
            "update_type": "message_created",
            "update_id": "mx-send-to",
            "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "m2", "text": "retry"}},
        }
    )
    await _wait_tasks(app)
    assert client.send_media_attachment.await_count == 1
    assert model.await_count == 1
    async with session_factory() as session:
        rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == MAX_UID))
        assert rec.status == STATUS_UNCERTAIN
        assert await session.scalar(select(DBMessage).where(DBMessage.role == "system_event")) is None
        assert await session.scalar(select(AutomationConversationState)) is None


@pytest.mark.asyncio
async def test_max_repeated_directive_suppressed_and_ai_or_send_error(session_factory, media_setup, monkeypatch):
    source, _ = await _seed_max_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))

    issuance = f'Вот:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
    repeat = (
        f'Ложный повтор!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]\n'
        '<DATA>{"current_state": {"bad": true}}</DATA>'
    )
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(side_effect=[issuance, repeat]))
    app = max_app.MaxBotApplication(client)
    await app.handle_update(
        {
            "update_type": "message_created",
            "update_id": "mx-rep",
            "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mr", "text": "go"}},
        }
    )
    await _wait_tasks(app)
    assert len(client.uploads) == 1
    assert not any("Ложный повтор" in kwargs.get("json_data", {}).get("text", "") for _, _, kwargs in client.wire)
    async with session_factory() as session:
        rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == MAX_UID))
        assert rec.status == STATUS_COMPLETED and rec.continuation_status == CONT_SKIPPED
        assert await session.scalar(select(AutomationConversationState)) is None

    # AIServiceError on continuation -> continuation_status='failed', user notice sent
    vals2 = {"recipient": "АЛЕКСЕЙ", "issue_date": "07.11.2026"}
    issuance2 = f'Вот 2:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals2, ensure_ascii=False)}]'
    n = {"c": 0}
    orig_gen = common.get_ai_response

    async def fail_second(*args, **kwargs):
        n["c"] += 1
        if n["c"] == 2:
            raise ai_integration.AIServiceError("max provider down")
        return await orig_gen(*args, **kwargs)

    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(return_value=issuance2))
    monkeypatch.setattr(common, "get_ai_response", fail_second)
    await app.handle_update(
        {
            "update_type": "message_created",
            "update_id": "mx-aierr",
            "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "me", "text": "go2"}},
        }
    )
    await _wait_tasks(app)
    assert n["c"] == 2
    assert any(CONTINUATION_FAILED_USER_MESSAGE in kwargs.get("json_data", {}).get("text", "") for _, _, kwargs in client.wire)
    async with session_factory() as session:
        recs = (await session.scalars(select(CertificateIssuanceReceipt).order_by(CertificateIssuanceReceipt.id.asc()))).all()
        assert recs[-1].status == STATUS_COMPLETED and recs[-1].continuation_status == CONT_FAILED

    # Send error during _send_ai_text on continuation -> continuation_status='uncertain'
    monkeypatch.setattr(common, "get_ai_response", orig_gen)
    vals3 = {"recipient": "СЕРГЕЙ", "issue_date": "07.11.2026"}
    issuance3 = f'Вот 3:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals3, ensure_ascii=False)}]'
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(side_effect=[issuance3, "Текст с ошибкой отправки"]))
    orig_send_ai = common._send_ai_text

    async def fail_cont_send(*args, **kwargs):
        if kwargs.get("raise_on_error"):
            raise MaxApiError("send text timeout")
        return await orig_send_ai(*args, **kwargs)

    monkeypatch.setattr(common, "_send_ai_text", fail_cont_send)
    await app.handle_update(
        {
            "update_type": "message_created",
            "update_id": "mx-senderr",
            "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "ms", "text": "go3"}},
        }
    )
    await _wait_tasks(app)
    async with session_factory() as session:
        recs = (await session.scalars(select(CertificateIssuanceReceipt).order_by(CertificateIssuanceReceipt.id.asc()))).all()
        assert recs[-1].status == STATUS_COMPLETED and recs[-1].continuation_status == CONT_UNCERTAIN


@pytest.mark.asyncio
async def test_max_recovery_chat_id_state_and_user_id_fallbacks_and_tg_isolation(tmp_path, monkeypatch):
    """Use file-backed SQLite (NullPool) so the 3 concurrent recovery tasks get isolated connections."""
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool
    from database import Base, Topic
    from tests.test_media_templates import source_png, template_config

    db_path = tmp_path / "max_recovery.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("PRAGMA journal_mode=WAL"))
            await conn.execute(text("PRAGMA busy_timeout=5000"))
            await conn.run_sync(Base.metadata.create_all)
            await conn.run_sync(max_storage.StorageBase.metadata.create_all)
        sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        for mod in (database, handlers, ai_integration, automation_admin, automation_events, common, max_ai, max_app, max_storage):
            if hasattr(mod, "async_session_maker"):
                monkeypatch.setattr(mod, "async_session_maker", sm)

        old = datetime.utcnow() - timedelta(seconds=120)
        cfg = template_config(source_png())

        def _snap(uid, cid, name):
            return serialize_issued_snapshot(
                build_issued_snapshot(
                    media_id=40,
                    template_name="panda_certificate",
                    config_identity="c1",
                    source_sha256=None,
                    user_id=uid,
                    platform="max",
                    chat_id=cid,
                    dialogue_id=1,
                    topic_id=1,
                    issue_date="07.11.2026",
                    values={"recipient": name, "issue_date": "07.11.2026"},
                    assistant_history_text="Готово",
                )
            )

        tg_uid = 1001
        u2 = 100000000008
        u3 = 100000000009
        async with sm() as session:
            session.add_all([
                Topic(id=1, name="T1"),
                database.AIConfig(id=1, provider="Gemini", gemini_api_key="test-key", allow_image_edit=False),
                MediaLibrary(id=40, file_id="max-f", source_platform="max", file_name="panda_certificate", media_type="photo", render_template_enabled=True, render_template_config=cfg),
                User(id=tg_uid, name="TG", first_name="TG", gender="female", age="25", accepted_disclaimer=True, current_dialogue_id=1, current_topic_id=1),
                User(id=MAX_UID, name="U1", first_name="U1", gender="female", age="25", accepted_disclaimer=True, current_dialogue_id=1, current_topic_id=1),
                User(id=u2, name="U2", first_name="U2", gender="female", age="25", accepted_disclaimer=True, current_dialogue_id=1, current_topic_id=1),
                User(id=u3, name="U3", first_name="U3", gender="female", age="25", accepted_disclaimer=True, current_dialogue_id=1, current_topic_id=1),
            ])
            # u2 has chat_id in MaxState only
            session.add(max_storage.MaxState(user_id=u2, chat_id=222, state="idle", payload_json="{}"))
            session.add_all(
                [
                    CertificateIssuanceReceipt(user_id=MAX_UID, topic_id=1, dialogue_id=1, issuance_key="v2:r1", status=STATUS_CERT_SENT, chat_id=111, event_status=EVENT_PENDING, continuation_status=CONT_PENDING, issued_snapshot_json=_snap(MAX_UID, 111, "A"), updated_at=old),
                    CertificateIssuanceReceipt(user_id=u2, topic_id=1, dialogue_id=1, issuance_key="v2:r2", status=STATUS_CERT_SENT, chat_id=None, event_status=EVENT_PENDING, continuation_status=CONT_PENDING, issued_snapshot_json=_snap(u2, None, "B"), updated_at=old),
                    CertificateIssuanceReceipt(user_id=u3, topic_id=1, dialogue_id=1, issuance_key="v2:r3", status=STATUS_CERT_SENT, chat_id=None, event_status=EVENT_PENDING, continuation_status=CONT_PENDING, issued_snapshot_json=_snap(u3, None, "C"), updated_at=old),
                    # Telegram receipt must NOT be picked up by MAX recovery
                    CertificateIssuanceReceipt(user_id=tg_uid, topic_id=1, dialogue_id=1, issuance_key="v2:rtg", status=STATUS_CERT_SENT, chat_id=tg_uid, event_status=EVENT_PENDING, continuation_status=CONT_PENDING, issued_snapshot_json=_snap(tg_uid, tg_uid, "TG"), updated_at=old),
                ]
            )
            await session.commit()

        client = MaxTransport()
        monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(return_value="Восстановлено!"))
        app = max_app.MaxBotApplication(client)
        scheduled = await app.process_pending_certificate_continuations(grace_seconds=20.0)
        await _wait_tasks(app)
        assert scheduled == 3

        params_list = [kwargs.get("params", {}) for _, path, kwargs in client.wire if path == "/messages"]
        assert any(p.get("chat_id") == 111 for p in params_list), params_list
        assert any(p.get("chat_id") == 222 for p in params_list), params_list
        assert any(p.get("user_id") == raw_max_user_id(u3) for p in params_list), params_list

        async with sm() as session:
            tg_rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == "v2:rtg"))
            assert tg_rec.status == STATUS_CERT_SENT and tg_rec.event_status == EVENT_PENDING
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_max_legacy_cert_meet_callback_is_read_only(session_factory, media_setup, monkeypatch):
    await _seed_max_template(session_factory)
    client = MaxTransport()
    client.answer_callback = AsyncMock()
    app = max_app.MaxBotApplication(client)

    await app.handle_update(
        {
            "update_type": "message_callback",
            "update_id": "mx-cb",
            "callback": {
                "callback_id": "cb-42",
                "payload": "cert_meet:accept:1:5",
                "user": {"user_id": MAX_RAW_UID, "name": "U"},
            },
            "message": {"recipient": {"chat_id": 100}, "body": {"mid": "m-cb"}},
        }
    )
    client.answer_callback.assert_awaited_once_with("cb-42", notification=LEGACY_CERT_BUTTON_MESSAGE)
    async with session_factory() as session:
        assert await session.scalar(select(AutomationConversationState)) is None


@pytest.mark.asyncio
async def test_max_concurrent_delivery_single_attachment(tmp_path, monkeypatch):
    """Use file-backed SQLite (NullPool) so concurrent sessions get isolated connections."""
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
    from sqlalchemy.pool import NullPool
    from database import (
        AIConfig,
        Base,
        MediaCollection,
        Topic,
        main_dialogue_collection_association,
        media_collection_items,
        topic_collection_association,
    )
    from tests.test_media_templates import source_png, template_config

    db_path = tmp_path / "max_concurrent.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}", poolclass=NullPool)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("PRAGMA journal_mode=WAL"))
            await conn.execute(text("PRAGMA busy_timeout=5000"))
            await conn.run_sync(Base.metadata.create_all)
            await conn.run_sync(max_storage.StorageBase.metadata.create_all)
        sm = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        for mod in (database, handlers, ai_integration, automation_admin, automation_events, common, max_ai, max_app, max_storage):
            if hasattr(mod, "async_session_maker"):
                monkeypatch.setattr(mod, "async_session_maker", sm)

        source = source_png()
        cfg = template_config(source)
        async with sm() as session:
            session.add_all([
                Topic(id=1, name="T1"),
                MediaCollection(id=1, name="C1"),
                AIConfig(id=1, allow_image_edit=False),
                MediaLibrary(id=40, file_id="max-f", source_platform="max", source_url="https://max.test/src.png", file_name="panda_certificate", media_type="photo", render_template_enabled=True, render_template_config=cfg),
                User(id=MAX_UID, name="U", first_name="U", gender="female", age="25", accepted_disclaimer=True, current_dialogue_id=1, current_topic_id=1),
            ])
            await session.flush()
            await session.execute(topic_collection_association.insert().values(topic_id=1, collection_id=1))
            await session.execute(main_dialogue_collection_association.insert().values(collection_id=1))
            await session.execute(media_collection_items.insert().values(collection_id=1, media_id=40))
            await session.commit()

        monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
        client = MaxTransport()
        monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))

        send_count = {"n": 0}
        orig_send = client.send_media_attachment

        async def slow_send(*args, **kwargs):
            send_count["n"] += 1
            await asyncio.sleep(0.05)
            return await orig_send(*args, **kwargs)

        monkeypatch.setattr(client, "send_media_attachment", slow_send)
        resp = f'Вот:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
        res1, res2 = await asyncio.gather(
            common._deliver_media_template(client, 100, MAX_UID, resp, 1, 1),
            common._deliver_media_template(client, 100, MAX_UID, resp, 1, 1),
        )
        assert send_count["n"] == 1
        assert sum(1 for r in (res1, res2) if r.continuation_receipt_id is not None) == 1
        async with sm() as session:
            recs = (await session.scalars(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == MAX_UID))).all()
            assert len(recs) == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_max_hardening_no_pre_fence_message_and_mark_cert_sent_error(session_factory, media_setup, monkeypatch):
    source, _ = await _seed_max_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))

    # 1. mark_receipt_cert_sent failure after send_media_attachment emits NO fake template-error message
    monkeypatch.setattr(common, "mark_receipt_cert_sent", AsyncMock(side_effect=RuntimeError("db down")))
    resp1 = f'[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
    res1 = await common._deliver_media_template(client, 100, MAX_UID, resp1, 1, 1)
    assert res1.continuation_receipt_id is None
    assert not any("Не удалось заполнить шаблон" in kwargs.get("json_data", {}).get("text", "") for _, _, kwargs in client.wire)

    # 2. On continuation turn with lease_lost, NO persistent thinking message is emitted before before_send_hook
    old = datetime.utcnow() - timedelta(seconds=60)
    async with session_factory() as session:
        rec = CertificateIssuanceReceipt(
            user_id=MAX_UID, topic_id=1, dialogue_id=1, issuance_key="v2:mx-fence",
            status=STATUS_CERT_SENT, chat_id=100, event_status=EVENT_PENDING, continuation_status=CONT_PENDING,
            issued_snapshot_json=serialize_issued_snapshot(
                build_issued_snapshot(
                    media_id=40, template_name="panda_certificate", config_identity="c1", source_sha256=None,
                    user_id=MAX_UID, platform="max", chat_id=100, dialogue_id=1, topic_id=1,
                    issue_date="07.11.2026", values={"recipient": "F", "issue_date": "07.11.2026"},
                    assistant_history_text="Готово",
                )
            ),
            updated_at=old,
        )
        session.add(rec)
        await session.commit()
        rid = rec.id
    await common.record_issuance_event_and_data(session_factory, rid, user_id=MAX_UID)
    wire_before = len(client.wire)
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(return_value="Не должно уйти"))
    monkeypatch.setattr(common, "mark_continuation_send_started", AsyncMock(return_value=False))
    outcome = await common._run_max_certificate_continuation(client, 100, MAX_UID, rid)
    assert outcome == "lease_lost"
    assert len(client.wire) == wire_before


@pytest.mark.asyncio
async def test_max_fences_continuation_data_preserves_user_messages_and_kill_switch(
    session_factory, media_setup, monkeypatch
):
    from database import AutomationEvent
    from certificate_followup_service import make_issuance_key, record_issuance_event_and_data

    source, _ = await _seed_max_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))

    async def _seed_pending(suffix: str) -> int:
        async with session_factory() as session:
            r = CertificateIssuanceReceipt(
                user_id=MAX_UID,
                topic_id=1,
                dialogue_id=1,
                issuance_key=f"v2:mx-f-{suffix}",
                status=STATUS_CERT_SENT,
                chat_id=100,
                event_status=EVENT_PENDING,
                continuation_status=CONT_PENDING,
                issued_snapshot_json=serialize_issued_snapshot(
                    build_issued_snapshot(
                        media_id=40, template_name="panda_certificate", config_identity="c1", source_sha256=None,
                        user_id=MAX_UID, platform="max", chat_id=100, dialogue_id=1, topic_id=1,
                        issue_date="07.11.2026", values={"recipient": suffix, "issue_date": "07.11.2026"},
                        assistant_history_text="Готово",
                    )
                ),
                updated_at=datetime.utcnow() - timedelta(seconds=60),
            )
            session.add(r)
            await session.commit()
            rid = r.id
        await record_issuance_event_and_data(session_factory, rid, user_id=MAX_UID)
        return rid

    cont_with_data = 'Ответ MAX!\n<DATA>{"current_state": {"mx_fenced": true}, "events": ["MX_EV"]}</DATA>'

    # 1. Lease lost during MAX continuation AI call -> ZERO DATA, ZERO events, ZERO wire messages
    rid1 = await _seed_pending("1")
    async def steal_lease(*args, **kwargs):
        async with session_factory() as session:
            (await session.get(CertificateIssuanceReceipt, rid1)).claim_token = "stolen"
            await session.commit()
        return cont_with_data
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(side_effect=steal_lease))
    wire_before = len(client.wire)
    assert await common._run_max_certificate_continuation(client, 100, MAX_UID, rid1) == "lease_lost"
    assert len(client.wire) == wire_before
    async with session_factory() as session:
        assert await session.scalar(select(AutomationConversationState)) is None
        assert (await session.scalars(select(AutomationEvent))).all() == []
        (await session.get(CertificateIssuanceReceipt, rid1)).status = STATUS_COMPLETED
        await session.commit()

    # 2. Scope changed inside gate -> skipped_scope_changed, ZERO DATA
    rid2 = await _seed_pending("2")
    orig_mark = common.mark_continuation_send_started
    async def shift_then_mark(*args, **kwargs):
        async with session_factory() as session:
            (await session.get(User, MAX_UID)).current_topic_id = 2
            await session.commit()
        return await orig_mark(*args, **kwargs)
    monkeypatch.setattr(common, "mark_continuation_send_started", shift_then_mark)
    monkeypatch.setattr(max_ai, "_dispatch_provider", AsyncMock(return_value=cont_with_data))
    assert await common._run_max_certificate_continuation(client, 100, MAX_UID, rid2) == "skipped"
    async with session_factory() as session:
        assert await session.scalar(select(AutomationConversationState)) is None
        row2 = await session.get(CertificateIssuanceReceipt, rid2)
        assert row2.continuation_status == CONT_SKIPPED and row2.continuation_error == "skipped_scope_changed"
        (await session.get(User, MAX_UID)).current_topic_id = 1
        await session.commit()
    monkeypatch.setattr(common, "mark_continuation_send_started", orig_mark)

    # 3. Kill-switch + incoming user message preserved on blocked repeat
    monkeypatch.setenv("POST_ISSUANCE_CONTINUATION_ENABLED", "false")
    issuance = f'Вот:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]\n<DATA>{{"current_state": {{"ks": true}}}}</DATA>'
    model = AsyncMock(side_effect=[issuance, issuance])
    monkeypatch.setattr(max_ai, "_dispatch_provider", model)
    await common.run_ai_dialogue(client, 100, MAX_UID, "Первое MAX")
    assert len(client.uploads) == 1 and model.await_count == 1
    w_before = len(client.wire)
    await common.run_ai_dialogue(client, 100, MAX_UID, "Второе MAX после completed")
    assert len(client.uploads) == 1 and model.await_count == 2
    assert any(DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE in (kw.get("json_data") or {}).get("text", "") for _, _, kw in client.wire[w_before:])
    async with session_factory() as session:
        texts = [m.content for m in (await session.scalars(select(DBMessage).where(DBMessage.user_id == MAX_UID, DBMessage.role == "user"))).all()]
        assert "Второе MAX после completed" in texts
        k = make_issuance_key(40, MAX_UID, {**VALUES, "issue_date": "07.11.2026"}, date="07.11.2026")
        rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == k))
        assert rec.continuation_status == CONT_SKIPPED and rec.continuation_error == "disabled_by_config"


@pytest.mark.asyncio
async def test_max_duplicate_issuance_new_turn_vs_same_event_and_retry(session_factory, media_setup, monkeypatch):
    """MAX: new user turn replies on completed/uncertain; exact mid replay (post-restart), retry of original msg, and hidden kickoff stay silent."""
    from certificate_followup_service import make_issuance_key

    source, _ = await _seed_max_template(session_factory)
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))
    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))
    issuance = f'Ложный повтор!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]\n<DATA>{{"current_state": {{"dup": true}}}}</DATA>'

    # 1. Initial issuance via MaxBotApplication with body.mid='mid-orig'
    model = AsyncMock(side_effect=[
        f'Готово!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]',
        "Первое MAX продолжение!",
    ])
    monkeypatch.setattr(max_ai, "_dispatch_provider", model)
    app1 = max_app.MaxBotApplication(client)
    await app1.handle_update({
        "update_type": "message_created",
        "update_id": "mx-dup-1",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-orig", "text": "Иван"}},
    })
    await _wait_tasks(app1)
    assert len(client.uploads) == 1
    async with session_factory() as session:
        orig_msg = await session.scalar(select(DBMessage).where(DBMessage.user_id == MAX_UID, DBMessage.role == "user").order_by(DBMessage.id.asc()))
        orig_msg_id = orig_msg.id

    # 2. New real user message (mid-new-2) -> AI repeats directive -> canonical re-turn answers cleanly, no 2nd upload, no false text, no DATA
    model.reset_mock(side_effect=True)
    model.side_effect = [issuance, "Отвечаю на новый вопрос в MAX!"]
    w2 = len(client.wire)
    await app1.handle_update({
        "update_type": "message_created",
        "update_id": "mx-dup-2",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-new-2", "text": "Когда встреча?"}},
    })
    await _wait_tasks(app1)
    assert len(client.uploads) == 1
    sent2 = [(kw.get("json_data") or {}).get("text", "") for m, p, kw in client.wire[w2:] if m == "POST" and p == "/messages"]
    assert any("Отвечаю на новый вопрос в MAX!" in t for t in sent2), sent2
    assert not any("Ложный повтор!" in t for t in sent2)
    async with session_factory() as session:
        assert await session.scalar(select(AutomationConversationState)) is None

    # 3. Post-restart exact replay (fresh MaxBotApplication, new update_id, SAME body.mid='mid-orig') -> 0 upload, 0 reply
    model.reset_mock(side_effect=True)
    model.side_effect = [issuance]
    w3 = len(client.wire)
    app2 = max_app.MaxBotApplication(client)
    await app2.handle_update({
        "update_type": "message_created",
        "update_id": "mx-dup-1-restarted",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-orig", "text": "Иван"}},
    })
    await _wait_tasks(app2)
    assert len(client.uploads) == 1 and model.await_count == 1
    sent3 = [t for m, p, kw in client.wire[w3:] if m == "POST" and p == "/messages" for t in [(kw.get("json_data") or {}).get("text", "")] if "Думаю" not in t]
    assert sent3 == [], sent3

    # 4. retry_ai_dialogue on ORIGINAL message_id -> silent; retry on LATER message_id -> gets fallback when AI repeats twice
    model.reset_mock(side_effect=True)
    model.side_effect = [issuance]
    w4 = len(client.wire)
    await common.retry_ai_dialogue(client, 100, MAX_UID, orig_msg_id)
    sent4 = [t for m, p, kw in client.wire[w4:] if m == "POST" and p == "/messages" for t in [(kw.get("json_data") or {}).get("text", "")] if "Думаю" not in t]
    assert sent4 == [], sent4

    async with session_factory() as session:
        later_msg = DBMessage(user_id=MAX_UID, role="user", content="Поздний вопрос", dialogue_id=1, topic_id=1)
        session.add(later_msg)
        await session.commit()
        later_id = later_msg.id
    model.reset_mock(side_effect=True)
    model.side_effect = [issuance, issuance]
    w5 = len(client.wire)
    await common.retry_ai_dialogue(client, 100, MAX_UID, later_id)
    sent5 = [(kw.get("json_data") or {}).get("text", "") for m, p, kw in client.wire[w5:] if m == "POST" and p == "/messages"]
    assert any(DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE in t for t in sent5), sent5

    # 5. STATUS_UNCERTAIN -> honest uncertain notice
    vals_u = {"recipient": "Неопределённый", "issue_date": "07.11.2026"}
    async with session_factory() as session:
        session.add(CertificateIssuanceReceipt(
            user_id=MAX_UID, topic_id=1, dialogue_id=1,
            issuance_key=make_issuance_key(40, MAX_UID, vals_u, date="07.11.2026"),
            status=STATUS_UNCERTAIN,
        ))
        await session.commit()
    model.reset_mock(side_effect=True)
    model.side_effect = [f'[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(vals_u, ensure_ascii=False)}]']
    w6 = len(client.wire)
    await common.run_ai_dialogue(client, 100, MAX_UID, "Повтори неопределённый")
    sent6 = [(kw.get("json_data") or {}).get("text", "") for m, p, kw in client.wire[w6:] if m == "POST" and p == "/messages"]
    assert any(DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE in t for t in sent6), sent6

    # 6. MAX _handle_voice propagates body.mid via ContextVar and resets afterward
    import io, wave
    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    real_wav = wav_io.getvalue()
    async with session_factory() as session:
        cfg_v = await session.get(AIConfig, 1)
        cfg_v.transcription_provider = "OpenAI"
        cfg_v.openai_api_key = "sk-test-max-voice"
        await session.commit()
    seen_voice_mid = []
    async def fake_voice(_client, _chat_id, _uid, _audio, *_args, **_kwargs):
        seen_voice_mid.append(common.current_source_message_id.get())
    monkeypatch.setattr(common, "run_ai_dialogue_with_voice", fake_voice)
    monkeypatch.setattr(client, "download_attachment", AsyncMock(return_value=real_wav))
    from max_messenger_bot.models import parse_message
    v_msg = parse_message({
        "update_type": "message_created",
        "message": {
            "sender": {"user_id": MAX_RAW_UID, "name": "U"},
            "recipient": {"chat_id": 100},
            "body": {"mid": "mid-voice-9", "attachments": [{"type": "audio", "payload": {"token": "t-aud"}}]},
        },
    })
    assert v_msg is not None and v_msg.message_id == "mid-voice-9"
    await app2._handle_voice(v_msg)
    assert seen_voice_mid == ["mid-voice-9"]
    assert common.current_source_message_id.get() is None


@pytest.mark.asyncio
async def test_max_general_dialogue_entry_points_continuation_shapes_and_fallback(session_factory, media_setup, monkeypatch):
    """MAX: topic_id=None, AI button issuance & continuation click, successful DATA, long/empty/RUN_TEST/altered repeat, fallback, cert_meet:test."""
    source, _ = await _seed_max_template(session_factory)
    clock = {"now": datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc)}
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: clock["now"])
    async with session_factory() as session:
        cfg = await session.get(AIConfig, 1)
        cfg.allow_fallback = True
        cfg.fallback_provider = "Deepseek"
        cfg.fallback_model = "deepseek-flash"
        cfg.deepseek_api_key = "ds-key"
        session.add(TestConfig(id=1, is_enabled=True, show_progress=True))
        session.add(TestQuestion(text="MAX вопрос 1?", category="c", sort_order=0))
        (await session.get(User, MAX_UID)).current_topic_id = None  # General dialogue
        await session.commit()

    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", AsyncMock(return_value=source))
    monkeypatch.setattr(client, "download_attachment", AsyncMock(return_value=source))
    application = max_app.MaxBotApplication(client)

    # 1. General dialogue (topic_id=None) + successful continuation <DATA> + AI button + click rendered button
    model = AsyncMock(side_effect=[
        '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Общий Чат"}]',
        'Поздравляю в MAX!\n[Далее](btn:mx_next)\n<DATA>{"current_state": {"mx_cont_ok": true}}</DATA>',
        "Дальше по кнопке!",
    ])
    monkeypatch.setattr(max_ai, "_dispatch_provider", model)
    w1 = len(client.wire)
    await application.handle_update({
        "update_type": "message_callback",
        "update_id": "mx-btn-issue",
        "callback": {"callback_id": "cb-m1", "payload": "ai_btn:start_cert", "user": {"user_id": MAX_RAW_UID, "name": "U"}},
        "message": {"sender": {"user_id": 1, "name": "Bot"}, "recipient": {"chat_id": 100}, "body": {"mid": "m-b", "text": "go"}},
    })
    await _wait_tasks(application)
    assert len(client.uploads) == 1
    # Find rendered ai_btn:mx_next payload in wire
    wire_dump = json.dumps(client.wire[w1:], ensure_ascii=False)
    assert "mx_next" in wire_dump
    async with session_factory() as session:
        conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == MAX_UID))
        assert conv is not None and json.loads(conv.current_state_json).get("mx_cont_ok") is True

    # 2. Click rendered button -> follow-up reply
    w2 = len(client.wire)
    await application.handle_update({
        "update_type": "message_callback",
        "update_id": "mx-btn-next",
        "callback": {"callback_id": "cb-m2", "payload": "ai_btn:mx_next", "user": {"user_id": MAX_RAW_UID, "name": "U"}},
        "message": {"sender": {"user_id": 1, "name": "Bot"}, "recipient": {"chat_id": 100}, "body": {"mid": "m-b2", "text": "next"}},
    })
    await _wait_tasks(application)
    assert any("Дальше по кнопке!" in (kw.get("json_data") or {}).get("text", "") for _, _, kw in client.wire[w2:])

    # 3. Altered repeated directive during continuation -> suppressed
    model.reset_mock(side_effect=True)
    model.side_effect = [
        '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Альт Один"}]',
        'Ложь!\n[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Альт Два"}]',
    ]
    w3 = len(client.wire)
    await common.run_hidden_ai_kickoff(client, 100, MAX_UID, "[start]", expected_dialogue_id=1, expected_topic_id=None)
    assert len(client.uploads) == 2
    assert not any("Ложь!" in (kw.get("json_data") or {}).get("text", "") for _, _, kw in client.wire[w3:])

    # 4. Real fallback on continuation (Gemini primary fails -> Deepseek fallback succeeds via max_ai._call_deepseek) + long reply (>4500)
    model.reset_mock(side_effect=True)
    long_text = "**MAX** " + ("Слово " * 800)
    model.side_effect = [
        '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Фоллбек Макс"}]',
        TimeoutError("primary down"),
    ]
    monkeypatch.setattr(max_ai, "_call_deepseek", AsyncMock(return_value=long_text))
    w4 = len(client.wire)
    await common.run_ai_dialogue(client, 100, MAX_UID, "Длинный фоллбек")
    assert len(client.uploads) == 3
    long_posts = [c for m, p, c in client.wire[w4:] if m == "POST" and p == "/messages" and "Слово" in (c.get("json_data") or {}).get("text", "")]
    assert len(long_posts) >= 2

    # Empty (<DATA>-only) continuation rejected before gate
    model.reset_mock(side_effect=True)
    model.side_effect = [
        '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Пустой Макс"}]',
        '<DATA>{"current_state": {"mx_blank": true}}</DATA>',
    ]
    w5 = len(client.wire)
    await common.run_ai_dialogue(client, 100, MAX_UID, "Пустой")
    assert any(CONTINUATION_FAILED_USER_MESSAGE in (kw.get("json_data") or {}).get("text", "") for _, _, kw in client.wire[w5:])
    async with session_factory() as session:
        conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == MAX_UID))
        assert "mx_blank" not in json.loads(conv.current_state_json)

    # Date rollover + RUN_TEST
    clock["now"] = datetime(2026, 11, 7, 21, 5, 0, tzinfo=timezone.utc)
    model.reset_mock(side_effect=True)
    model.side_effect = [
        '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Общий Чат"}]',
        "Стартуем тест!\n[START_TEST]",
    ]
    w6 = len(client.wire)
    await common.run_ai_dialogue(client, 100, MAX_UID, "На завтра с тестом", states=application.states)
    assert len(client.uploads) == 5
    assert any("MAX вопрос 1?" in (kw.get("json_data") or {}).get("text", "") for _, _, kw in client.wire[w6:])

    # cert_meet:test:* callback via MaxBotApplication
    from certificate_followup_service import LEGACY_CERT_TEST_BUTTON_MESSAGE
    client.answer_callback = AsyncMock()
    await application.handle_update({
        "update_type": "message_callback",
        "update_id": "mx-cb-test",
        "callback": {"callback_id": "cb-t9", "payload": "cert_meet:test:1:accept", "user": {"user_id": MAX_RAW_UID, "name": "U"}},
        "message": {"sender": {"user_id": 1, "name": "Bot"}, "recipient": {"chat_id": 100}, "body": {"mid": "m-t9", "text": "old"}},
    })
    client.answer_callback.assert_awaited_once_with("cb-t9", notification=LEGACY_CERT_TEST_BUTTON_MESSAGE)


@pytest.mark.asyncio
async def test_max_restart_same_event_replay_across_date_and_params_vs_new_message(session_factory, media_setup, monkeypatch):
    """MAX: after restart, replaying the same source event (mid or retry original_message_id) never re-issues on date rollover or altered AI params."""
    from ai_request_singleflight import single_flight
    from ai_retry_policy import clear_retry_claims
    from event_service import _user_tx_locks

    source, _ = await _seed_max_template(session_factory)
    clock = {"now": datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc)}  # 07.11.2026 MSK
    monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: clock["now"])

    dl_mock = AsyncMock(return_value=source)
    client = MaxTransport()
    monkeypatch.setattr(client, "download_attachment_url", dl_mock)

    def _restart_app():
        clear_retry_claims()
        single_flight._active_leases.clear()
        _user_tx_locks.clear()
        return max_app.MaxBotApplication(client)

    def _non_thinking_texts(start_idx: int) -> list[str]:
        return [
            t
            for m, p, kw in client.wire[start_idx:]
            if m == "POST" and p == "/messages"
            for t in [(kw.get("json_data") or {}).get("text", "")]
            if "Думаю" not in t
        ]

    # 1. Initial successful issuance on 07.11.2026 MSK (body.mid = 'mid-6001')
    model = AsyncMock(side_effect=[
        f'Готово!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]',
        "Первое MAX продолжение!",
    ])
    monkeypatch.setattr(max_ai, "_dispatch_provider", model)
    app = max_app.MaxBotApplication(client)
    await app.handle_update({
        "update_type": "message_created",
        "update_id": "mx-r-1",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-6001", "text": "Иван Солдатов"}},
    })
    await _wait_tasks(app)
    assert len(client.uploads) == 1
    assert dl_mock.await_count == 1
    async with session_factory() as session:
        orig_msg = await session.scalar(select(DBMessage).where(DBMessage.user_id == MAX_UID, DBMessage.role == "user").order_by(DBMessage.id.asc()))
        orig_msg_id = orig_msg.id
        assert len((await session.scalars(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == MAX_UID))).all()) == 1

    # 2. Restart + replay of mid-6001 AFTER server MSK date rollover (08.11.2026)
    app = _restart_app()
    clock["now"] = datetime(2026, 11, 7, 21, 5, 0, tzinfo=timezone.utc)  # 08.11.2026 MSK
    model.reset_mock(side_effect=True)
    model.side_effect = [f'Готово!\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]']
    w2 = len(client.wire)
    await app.handle_update({
        "update_type": "message_created",
        "update_id": "mx-r-2",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-6001", "text": "Иван Солдатов"}},
    })
    await _wait_tasks(app)
    assert len(client.uploads) == 1, "MAX date-rollover replay must not re-issue"
    assert _non_thinking_texts(w2) == []
    assert dl_mock.await_count == 1

    # 3. Restart + replay of mid-6001 when AI returns altered params + DATA
    app = _restart_app()
    model.reset_mock(side_effect=True)
    model.side_effect = [
        'Готово!\n[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Иван И. Солдатов"}]\n<DATA>{"current_state": {"mx_replay_leak": true}}</DATA>',
    ]
    w3 = len(client.wire)
    await app.handle_update({
        "update_type": "message_created",
        "update_id": "mx-r-3",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-6001", "text": "Иван Солдатов"}},
    })
    await _wait_tasks(app)
    assert len(client.uploads) == 1, "MAX altered-params replay must not re-issue"
    assert _non_thinking_texts(w3) == []
    assert dl_mock.await_count == 1

    # 3b. Restart + replay with invalid directive -> silent, no render error
    app = _restart_app()
    model.reset_mock(side_effect=True)
    model.side_effect = ["[RENDER_IMG_MEDIA: panda_certificate | {}]"]
    w3b = len(client.wire)
    await app.handle_update({
        "update_type": "message_created",
        "update_id": "mx-r-3b",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-6001", "text": "Иван Солдатов"}},
    })
    await _wait_tasks(app)
    assert len(client.uploads) == 1
    assert _non_thinking_texts(w3b) == []

    # 3c. retry_ai_dialogue on original DB message_id after date rollover & altered params -> suppressed
    model.reset_mock(side_effect=True)
    model.side_effect = ['[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Иван Ретрай"}]']
    w3c = len(client.wire)
    await common.retry_ai_dialogue(client, 100, MAX_UID, orig_msg_id)
    assert len(client.uploads) == 1
    assert _non_thinking_texts(w3c) == []

    async with session_factory() as session:
        assert len((await session.scalars(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == MAX_UID))).all()) == 1
        assert await session.scalar(select(AutomationConversationState)) is None

    # 4. New real user messages with altered params and with new date -> legitimate new issuances
    app = _restart_app()
    model.reset_mock(side_effect=True)
    model.side_effect = [
        '[RENDER_IMG_MEDIA: panda_certificate | {"recipient": "Мария Смирнова"}]',
        "MAX для Марии готово!",
    ]
    w4a = len(client.wire)
    await app.handle_update({
        "update_type": "message_created",
        "update_id": "mx-r-4a",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-6002", "text": "Мария Смирнова"}},
    })
    await _wait_tasks(app)
    assert len(client.uploads) == 2
    assert any("MAX для Марии готово!" in t for t in _non_thinking_texts(w4a))

    model.reset_mock(side_effect=True)
    model.side_effect = [
        f'[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]',
        "MAX новый за 08.11.2026!",
    ]
    w4b = len(client.wire)
    await app.handle_update({
        "update_type": "message_created",
        "update_id": "mx-r-4b",
        "message": {"sender": {"user_id": MAX_RAW_UID, "name": "U"}, "recipient": {"chat_id": 100}, "body": {"mid": "mid-6003", "text": "Новый на сегодня"}},
    })
    await _wait_tasks(app)
    assert len(client.uploads) == 3
    assert any("MAX новый за 08.11.2026!" in t for t in _non_thinking_texts(w4b))
