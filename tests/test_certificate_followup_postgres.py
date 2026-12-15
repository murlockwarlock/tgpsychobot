"""Real PostgreSQL integration tests for migration, concurrency, atomicity, fencing, and recovery."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from unittest.mock import AsyncMock

from aiogram import Bot
from aiogram.enums import ChatType
from aiogram.methods import SendDocument
from aiogram.types import Chat, Message
import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import ai_integration
import automation_admin
import automation_engine
import automation_events
from certificate_followup_service import (
    CONT_COMPLETED,
    CONT_PENDING,
    CONT_RUNNING,
    CONT_UNCERTAIN,
    EVENT_PENDING,
    EVENT_RECORDED,
    STATUS_CERT_SENT,
    STATUS_COMPLETED,
    STATUS_LEGACY_FAILED,
    STATUS_LEGACY_RESUMING,
    STATUS_SENDING,
    STATUS_UNCERTAIN,
    build_issued_snapshot,
    claim_receipt_for_continuation,
    claim_receipt_for_sending,
    finalize_receipt_continuation,
    get_or_create_receipt,
    make_issuance_key,
    make_legacy_issuance_key,
    mark_continuation_send_started,
    mark_receipt_cert_sent,
    receipt_lease_heartbeat,
    reconcile_stuck_receipts,
    record_issuance_event_and_data,
    serialize_issued_snapshot,
    serialize_service_blocks,
)
import database
from database import (
    AIConfig,
    AutomationConversationState,
    Base,
    CertificateFollowupConfig,
    CertificateIssuanceReceipt,
    MediaCollection,
    MediaLibrary,
    Message as DBMessage,
    Topic,
    User,
    _migrate_certificate_followup,
    main_dialogue_collection_association,
    media_collection_items,
    topic_collection_association,
)
import handlers
from max_messenger_bot.services import common
from max_messenger_bot.storage import StorageBase
import media_templates
from user_metadata import ServiceDataBlock
from tests.test_certificate_followup_telegram import ValidatingCertTelegramTransport
from tests.test_event_chains_db import _get_safe_postgres_engine
from tests.test_media_templates import VALUES, source_png, template_config


def _patch_pg_sessions(monkeypatch, sessions, pg_engine):
    monkeypatch.setattr(database, "engine", pg_engine)
    for mod in (database, handlers, ai_integration, automation_admin, automation_events, common):
        if hasattr(mod, "async_session_maker"):
            monkeypatch.setattr(mod, "async_session_maker", sessions)


async def _clean_pg_schema(pg_engine):
    async with pg_engine.begin() as conn:
        await conn.execute(text("DROP SCHEMA public CASCADE;"))
        await conn.execute(text("CREATE SCHEMA public;"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(StorageBase.metadata.create_all)


async def _seed_pg_user_and_template(sessions, user_id: int = 7701):
    source = source_png()
    cfg = template_config(source)
    async with sessions() as session:
        session.add_all(
            [
                Topic(id=1, name="PG Topic"),
                MediaCollection(id=1, name="PG Coll"),
                AIConfig(id=1, allow_image_edit=True),
                MediaLibrary(
                    id=10,
                    file_id="telegram-source",
                    file_name="panda_certificate",
                    media_type="photo",
                    render_template_enabled=True,
                    render_template_config=cfg,
                ),
                User(
                    id=user_id,
                    name="PGAlice",
                    first_name="PGAlice",
                    gender="female",
                    age="30",
                    accepted_disclaimer=True,
                    current_dialogue_id=1,
                    current_topic_id=1,
                ),
            ]
        )
        await session.flush()
        await session.execute(topic_collection_association.insert().values(topic_id=1, collection_id=1))
        await session.execute(main_dialogue_collection_association.insert().values(collection_id=1))
        await session.execute(media_collection_items.insert().values(collection_id=1, media_id=10))
        await session.commit()
    return source, cfg


@pytest.mark.postgres_integration
@pytest.mark.asyncio
async def test_pg_migration_additive_idempotent_and_timestamp_dialect():
    pg_engine, skip_reason = await _get_safe_postgres_engine()
    if pg_engine is None:
        pytest.skip(skip_reason)
    try:
        async with pg_engine.begin() as conn:
            await conn.execute(text("DROP SCHEMA public CASCADE;"))
            await conn.execute(text("CREATE SCHEMA public;"))
            await conn.run_sync(Base.metadata.create_all)
            await conn.execute(text("DROP TABLE certificate_issuance_receipts;"))
            # Minimal pre-PR table (even missing selected_at to verify TIMESTAMP fix)
            await conn.execute(
                text(
                    """
                    CREATE TABLE certificate_issuance_receipts (
                        id SERIAL PRIMARY KEY,
                        user_id BIGINT NOT NULL,
                        topic_id INTEGER NOT NULL DEFAULT 0,
                        dialogue_id INTEGER NOT NULL,
                        issuance_key VARCHAR(128) NOT NULL,
                        status VARCHAR(32) NOT NULL DEFAULT 'started',
                        certificate_message_id VARCHAR(64),
                        invitation_message_id VARCHAR(64),
                        error_details TEXT,
                        created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                        completed_at TIMESTAMP
                    );
                    """
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO certificate_issuance_receipts (user_id, topic_id, dialogue_id, issuance_key, status, created_at, completed_at) "
                    "VALUES (1, 1, 1, 'oldkey', 'completed', TIMESTAMP '2026-11-01 10:00:00', TIMESTAMP '2026-11-01 10:05:00');"
                )
            )
            # Also seed a legacy config row to verify preservation
            await conn.execute(
                text(
                    "INSERT INTO media_library (id, file_id, file_name, media_type) VALUES (5, 'f5', 'tpl', 'photo');"
                )
            )
            await conn.execute(
                text(
                    "INSERT INTO certificate_followup_configs (media_id, is_active, caption_template, invitation_text, created_at, updated_at) "
                    "VALUES (5, TRUE, 'cap', 'inv', NOW(), NOW());"
                )
            )

        # Run migration twice (idempotent)
        async with pg_engine.begin() as conn:
            await conn.run_sync(_migrate_certificate_followup)
            await conn.run_sync(_migrate_certificate_followup)

        async with pg_engine.connect() as conn:
            cols = await conn.run_sync(lambda sc: {c["name"]: str(c["type"]).upper() for c in inspect(sc).get_columns("certificate_issuance_receipts")})
            indexes = await conn.run_sync(lambda sc: {i["name"] for i in inspect(sc).get_indexes("certificate_issuance_receipts")})
            for required in (
                "selected_at",
                "chat_id",
                "issued_snapshot_json",
                "event_status",
                "event_message_id",
                "event_recorded_at",
                "continuation_status",
                "continuation_message_id",
                "continuation_attempts",
                "continuation_error",
                "claim_token",
                "lease_until",
                "send_started_at",
                "updated_at",
            ):
                assert required in cols, f"Missing column {required}"
            assert "TIMESTAMP" in cols["selected_at"]
            assert "TIMESTAMP" in cols["lease_until"]
            assert "idx_cert_receipt_lease" in indexes

            updated_at = (await conn.execute(text("SELECT updated_at FROM certificate_issuance_receipts WHERE issuance_key = 'oldkey'"))).scalar_one()
            assert updated_at == datetime(2026, 11, 1, 10, 5, 0)
            cfg_count = (await conn.execute(text("SELECT COUNT(*) FROM certificate_followup_configs"))).scalar_one()
            assert cfg_count == 1
    finally:
        await pg_engine.dispose()


@pytest.mark.postgres_integration
@pytest.mark.asyncio
async def test_pg_concurrent_issuance_and_continuation_claim(monkeypatch):
    pg_engine, skip_reason = await _get_safe_postgres_engine()
    if pg_engine is None:
        pytest.skip(skip_reason)
    try:
        await _clean_pg_schema(pg_engine)
        sessions = async_sessionmaker(pg_engine, class_=AsyncSession, expire_on_commit=False)
        _patch_pg_sessions(monkeypatch, sessions, pg_engine)
        source, _ = await _seed_pg_user_and_template(sessions, user_id=7701)
        monkeypatch.setattr(media_templates, "_TEST_CLOCK", lambda: datetime(2026, 11, 7, 10, 0, 0, tzinfo=timezone.utc))

        class SlowTransport(ValidatingCertTelegramTransport):
            async def make_request(self, bot, method, timeout=None):
                if isinstance(method, SendDocument):
                    await asyncio.sleep(0.05)
                return await super().make_request(bot, method, timeout)

        transport = SlowTransport()

        async def stream(*args, **kwargs):
            yield source

        monkeypatch.setattr(transport, "stream_content", stream)
        bot = Bot("123456:TEST_BOT_TOKEN", session=transport)
        resp = f'Готово:\n[RENDER_IMG_MEDIA: panda_certificate | {json.dumps(VALUES, ensure_ascii=False)}]'
        try:
            results = await asyncio.gather(
                handlers._deliver_media_template(bot, 7701, resp, 1, 1),
                handlers._deliver_media_template(bot, 7701, resp, 1, 1),
                handlers._deliver_media_template(bot, 7701, resp, 1, 1),
            )
            docs = [c for c in transport.calls if isinstance(c, SendDocument)]
            assert len(docs) == 1
            winners = [r.continuation_receipt_id for r in results if r.continuation_receipt_id is not None]
            assert len(winners) == 1
            receipt_id = winners[0]

            async with sessions() as session:
                recs = (await session.scalars(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == 7701))).all()
                assert len(recs) == 1
                evs = (await session.scalars(select(DBMessage).where(DBMessage.user_id == 7701, DBMessage.role == "system_event"))).all()
                assert len(evs) == 1

            # Concurrent claim_receipt_for_continuation -> strictly 1 winner
            claims = await asyncio.gather(
                claim_receipt_for_continuation(sessions, receipt_id, user_id=7701),
                claim_receipt_for_continuation(sessions, receipt_id, user_id=7701),
                claim_receipt_for_continuation(sessions, receipt_id, user_id=7701),
            )
            won = [c for c in claims if c is not None]
            assert len(won) == 1
        finally:
            await bot.session.close()
    finally:
        await pg_engine.dispose()


@pytest.mark.postgres_integration
@pytest.mark.asyncio
async def test_pg_phase2_atomicity_and_snapshot_recovery(monkeypatch):
    pg_engine, skip_reason = await _get_safe_postgres_engine()
    if pg_engine is None:
        pytest.skip(skip_reason)
    try:
        await _clean_pg_schema(pg_engine)
        sessions = async_sessionmaker(pg_engine, class_=AsyncSession, expire_on_commit=False)
        _patch_pg_sessions(monkeypatch, sessions, pg_engine)
        await _seed_pg_user_and_template(sessions, user_id=7702)

        snap_json = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=10,
                template_name="panda_certificate",
                config_identity="cfg-1",
                source_sha256="c" * 64,
                user_id=7702,
                platform="telegram",
                chat_id=7702,
                dialogue_id=1,
                topic_id=1,
                issue_date="07.11.2026",
                values=VALUES,
                field_labels={"recipient": "Получатель", "issue_date": "Дата выдачи"},
                assistant_history_text="Держите!",
            )
        )
        blocks_json = serialize_service_blocks([ServiceDataBlock(current_state={"pg_atomic": True}, events=[], metadata={}, save_mode="merge", raw_json='{"current_state":{"pg_atomic":true}}')])
        rec, _ = await get_or_create_receipt(
            sessions,
            user_id=7702,
            topic_id=1,
            dialogue_id=1,
            issuance_key=make_issuance_key(10, 7702, VALUES, date="07.11.2026"),
            deferred_data_json=blocks_json,
            issued_snapshot_json=snap_json,
        )
        tok = await claim_receipt_for_sending(sessions, rec.id, user_id=7702)
        assert await mark_receipt_cert_sent(sessions, rec.id, user_id=7702, claim_token=tok, message_id="88") is True

        # Inject failure inside apply_service_data_blocks -> must roll back system_event & assistant message
        orig_apply = automation_engine.apply_service_data_blocks
        monkeypatch.setattr(automation_engine, "apply_service_data_blocks", AsyncMock(side_effect=RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            await record_issuance_event_and_data(sessions, rec.id, user_id=7702)

        async with sessions() as session:
            assert (await session.scalars(select(DBMessage).where(DBMessage.user_id == 7702))).all() == []
            assert await session.scalar(select(AutomationConversationState)) is None
            row = await session.get(CertificateIssuanceReceipt, rec.id)
            assert row.status == STATUS_CERT_SENT and row.event_status == EVENT_PENDING

        # Delete MediaLibrary row, restore apply_service_data_blocks -> recovery succeeds strictly from snapshot
        async with sessions() as session:
            await session.delete(await session.get(MediaLibrary, 10))
            await session.commit()
        monkeypatch.setattr(automation_engine, "apply_service_data_blocks", orig_apply)

        res = await record_issuance_event_and_data(sessions, rec.id, user_id=7702)
        assert res.recorded is True and "panda_certificate" in res.event_text
        async with sessions() as session:
            msgs = (await session.scalars(select(DBMessage).where(DBMessage.user_id == 7702).order_by(DBMessage.id.asc()))).all()
            assert [m.role for m in msgs] == ["assistant", "system_event"]
            conv = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == 7702))
            assert json.loads(conv.current_state_json).get("pg_atomic") is True
    finally:
        await pg_engine.dispose()


@pytest.mark.postgres_integration
@pytest.mark.asyncio
async def test_pg_lease_fencing_heartbeat_and_legacy_compat(monkeypatch):
    pg_engine, skip_reason = await _get_safe_postgres_engine()
    if pg_engine is None:
        pytest.skip(skip_reason)
    try:
        await _clean_pg_schema(pg_engine)
        sessions = async_sessionmaker(pg_engine, class_=AsyncSession, expire_on_commit=False)
        _patch_pg_sessions(monkeypatch, sessions, pg_engine)
        await _seed_pg_user_and_template(sessions, user_id=7703)

        now = datetime.utcnow()
        snap_json = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=10, template_name="panda_certificate", config_identity="c1", source_sha256=None,
                user_id=7703, platform="telegram", chat_id=7703, dialogue_id=1, topic_id=1,
                issue_date="07.11.2026", values=VALUES, assistant_history_text="Готово",
            )
        )
        rec, _ = await get_or_create_receipt(
            sessions, user_id=7703, topic_id=1, dialogue_id=1,
            issuance_key=make_issuance_key(10, 7703, VALUES, date="07.11.2026"),
            issued_snapshot_json=snap_json,
        )
        tok = await claim_receipt_for_sending(sessions, rec.id, user_id=7703, lease_seconds=0.35)
        async with sessions() as session:
            before = (await session.get(CertificateIssuanceReceipt, rec.id)).lease_until
        async with receipt_lease_heartbeat(sessions, rec.id, tok, lease_seconds=0.35):
            await asyncio.sleep(0.2)
        async with sessions() as session:
            after = (await session.get(CertificateIssuanceReceipt, rec.id)).lease_until
        assert after > before

        assert await mark_receipt_cert_sent(sessions, rec.id, user_id=7703, claim_token=tok, message_id="101") is True
        await record_issuance_event_and_data(sessions, rec.id, user_id=7703)
        c1 = await claim_receipt_for_continuation(sessions, rec.id, user_id=7703, lease_seconds=1.0)
        assert c1 is not None

        # Simulate lease expiry before send_started_at -> reconciles to pending once
        await reconcile_stuck_receipts(sessions, platform="telegram", now=now + timedelta(minutes=5))
        c2 = await claim_receipt_for_continuation(sessions, rec.id, user_id=7703, lease_seconds=30.0)
        assert c2 is not None and c2.claim_token != c1.claim_token and c2.attempts == 2

        # Stale writer c1 is rejected
        assert await mark_continuation_send_started(sessions, rec.id, user_id=7703, claim_token=c1.claim_token) is False
        assert await finalize_receipt_continuation(sessions, rec.id, user_id=7703, claim_token=c1.claim_token, continuation_status=CONT_COMPLETED) is False

        # Active writer c2 succeeds
        assert await mark_continuation_send_started(sessions, rec.id, user_id=7703, claim_token=c2.claim_token) is True
        assert await finalize_receipt_continuation(sessions, rec.id, user_id=7703, claim_token=c2.claim_token, continuation_status=CONT_COMPLETED, message_id="202") is True

        # Legacy failed non-retryable, legacy resuming_invite reconciled, legacy key lookup matched
        leg_key = make_legacy_issuance_key(10, 7703, "ОЛЕГ", date="07.11.2026")
        async with sessions() as session:
            r_fail = CertificateIssuanceReceipt(user_id=7703, topic_id=1, dialogue_id=1, issuance_key=leg_key, status=STATUS_LEGACY_FAILED)
            r_res = CertificateIssuanceReceipt(user_id=7703, topic_id=1, dialogue_id=1, issuance_key="leg_res", status=STATUS_LEGACY_RESUMING, created_at=now - timedelta(hours=1), updated_at=now - timedelta(hours=1))
            r_send = CertificateIssuanceReceipt(user_id=7703, topic_id=1, dialogue_id=1, issuance_key="v2:exps", status=STATUS_SENDING, lease_until=now - timedelta(seconds=5))
            session.add_all([r_fail, r_res, r_send])
            await session.commit()
            fail_id, res_id, send_id = r_fail.id, r_res.id, r_send.id

        found, created = await get_or_create_receipt(
            sessions, user_id=7703, topic_id=1, dialogue_id=1,
            issuance_key=make_issuance_key(10, 7703, {"recipient": "ОЛЕГ"}, date="07.11.2026"),
            legacy_issuance_key=leg_key,
        )
        assert created is False and found.id == fail_id
        assert await claim_receipt_for_sending(sessions, fail_id, user_id=7703) is None

        await reconcile_stuck_receipts(sessions, platform="telegram", now=now)
        async with sessions() as session:
            assert (await session.get(CertificateIssuanceReceipt, res_id)).status == STATUS_UNCERTAIN
            assert (await session.get(CertificateIssuanceReceipt, send_id)).status == STATUS_UNCERTAIN
    finally:
        await pg_engine.dispose()
