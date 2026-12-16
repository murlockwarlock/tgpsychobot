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


@pytest.mark.postgres_integration
@pytest.mark.asyncio
async def test_pg_rollback_preflight_shadow_backfill_and_atomic_send_gate(monkeypatch):
    from certificate_followup_service import (
        CONT_SKIPPED,
        STATUS_FAILED_BEFORE_SEND,
        prepare_rollback_to_legacy_runtime,
    )
    from database import AutomationEvent
    import scripts.prepare_certificate_rollback_to_14e6a4f as rb_cli

    pg_engine, skip_reason = await _get_safe_postgres_engine()
    if pg_engine is None:
        pytest.skip(skip_reason)
    try:
        await _clean_pg_schema(pg_engine)
        sessions = async_sessionmaker(pg_engine, class_=AsyncSession, expire_on_commit=False)
        _patch_pg_sessions(monkeypatch, sessions, pg_engine)
        await _seed_pg_user_and_template(sessions, user_id=7704)
        now = datetime.utcnow()

        def _snap(media_id, values, issue_date="07.11.2026"):
            return serialize_issued_snapshot(
                build_issued_snapshot(
                    media_id=media_id,
                    template_name="tpl",
                    config_identity="c1",
                    source_sha256="d" * 64,
                    user_id=7704,
                    platform="telegram",
                    chat_id=7704,
                    dialogue_id=1,
                    topic_id=1,
                    issue_date=issue_date,
                    values=values,
                    assistant_history_text="Готово",
                )
            )

        # 1. Fail-closed blockers: missing active config, extra fields, sending_cert, unrecorded cert_sent
        async with sessions() as session:
            r_no_cfg = CertificateIssuanceReceipt(
                user_id=7704, topic_id=1, dialogue_id=1,
                issuance_key=make_issuance_key(10, 7704, {"recipient": "Аня", "issue_date": "07.11.2026"}, date="07.11.2026"),
                status=STATUS_COMPLETED, event_status=EVENT_RECORDED,
                issued_snapshot_json=_snap(10, {"recipient": "Аня", "issue_date": "07.11.2026"}),
            )
            r_extra = CertificateIssuanceReceipt(
                user_id=7704, topic_id=1, dialogue_id=1,
                issuance_key=make_issuance_key(10, 7704, {"student": "Аня", "program": "Pro"}, date="07.11.2026"),
                status=STATUS_COMPLETED, event_status=EVENT_RECORDED,
                issued_snapshot_json=_snap(10, {"student": "Аня", "program": "Pro"}),
            )
            r_sending = CertificateIssuanceReceipt(
                user_id=7704, topic_id=1, dialogue_id=1,
                issuance_key="v2:sending",
                status=STATUS_SENDING,
                issued_snapshot_json=_snap(10, {"recipient": "Б", "issue_date": "07.11.2026"}),
            )
            r_unrec = CertificateIssuanceReceipt(
                user_id=7704, topic_id=1, dialogue_id=1,
                issuance_key="v2:unrec",
                status=STATUS_CERT_SENT, event_status=EVENT_PENDING,
                issued_snapshot_json=_snap(10, {"recipient": "В", "issue_date": "07.11.2026"}),
            )
            session.add_all([r_no_cfg, r_extra, r_sending, r_unrec])
            await session.commit()
            extra_id, sending_id, unrec_id = r_extra.id, r_sending.id, r_unrec.id

        blocked = await prepare_rollback_to_legacy_runtime(sessions, apply=True, now=now)
        assert blocked.safe_for_14e6a4f is False and blocked.applied is False
        assert blocked.shadows_created == 0
        assert len(blocked.blockers) >= 4
        assert await rb_cli._main(apply=False) == 1
        # Clear blockers & add active CertificateFollowupConfig (must remain active for 14e6a4f!)
        async with sessions() as session:
            for rid in (extra_id, sending_id, unrec_id):
                await session.delete(await session.get(CertificateIssuanceReceipt, rid))
            session.add(
                CertificateFollowupConfig(
                    media_id=10, topic_id=1, is_active=True, caption_template="cap", invitation_text="inv", target_stage="S"
                )
            )
            # Add cert_sent (recorded), uncertain, and failed_before_send
            session.add_all([
                CertificateIssuanceReceipt(
                    user_id=7704, topic_id=1, dialogue_id=1,
                    issuance_key=make_issuance_key(10, 7704, {"recipient": "Олег", "issue_date": "07.11.2026"}, date="07.11.2026"),
                    status=STATUS_CERT_SENT, event_status=EVENT_RECORDED, continuation_status=CONT_PENDING,
                    issued_snapshot_json=_snap(10, {"recipient": "Олег", "issue_date": "07.11.2026"}),
                ),
                CertificateIssuanceReceipt(
                    user_id=7704, topic_id=1, dialogue_id=1,
                    issuance_key=make_issuance_key(10, 7704, {"recipient": "Иван", "issue_date": "07.11.2026"}, date="07.11.2026"),
                    status=STATUS_UNCERTAIN,
                    issued_snapshot_json=_snap(10, {"recipient": "Иван", "issue_date": "07.11.2026"}),
                ),
                CertificateIssuanceReceipt(
                    user_id=7704, topic_id=1, dialogue_id=1,
                    issuance_key=make_issuance_key(10, 7704, {"recipient": "НетОтправки", "issue_date": "07.11.2026"}, date="07.11.2026"),
                    status=STATUS_FAILED_BEFORE_SEND,
                    issued_snapshot_json=_snap(10, {"recipient": "НетОтправки", "issue_date": "07.11.2026"}),
                ),
            ])
            await session.commit()

        # 2. Dry-run mutates nothing
        dry = await prepare_rollback_to_legacy_runtime(sessions, apply=False, now=now)
        assert dry.safe_for_14e6a4f is True and dry.applied is False
        assert dry.shadows_created == 3 and dry.cert_sent_finalized == 1
        async with sessions() as session:
            assert len((await session.scalars(select(CertificateIssuanceReceipt))).all()) == 4

        # 3. Apply creates 3 legacy shadows, preserves all 4 v2 rows + snapshots, finalizes cert_sent
        rep = await prepare_rollback_to_legacy_runtime(sessions, apply=True, now=now)
        assert rep.safe_for_14e6a4f is True and rep.applied is True and rep.shadows_created == 3
        async with sessions() as session:
            cfg = await session.scalar(select(CertificateFollowupConfig).where(CertificateFollowupConfig.media_id == 10))
            assert cfg.is_active is True
            # Exact 14e6a4f lookup keys exist with blocking statuses
            lk_anya = make_legacy_issuance_key(10, 7704, "Аня", "07.11.2026")
            lk_oleg = make_legacy_issuance_key(10, 7704, "Олег", "07.11.2026")
            lk_ivan = make_legacy_issuance_key(10, 7704, "Иван", "07.11.2026")
            lk_none = make_legacy_issuance_key(10, 7704, "НетОтправки", "07.11.2026")
            sh_anya = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == lk_anya))
            sh_oleg = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == lk_oleg))
            sh_ivan = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == lk_ivan))
            sh_none = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == lk_none))
            assert sh_anya.status == STATUS_COMPLETED and sh_anya.config_id == cfg.id
            assert sh_oleg.status == STATUS_COMPLETED  # 14e6a4f will NOT re-send invitation
            assert sh_ivan.status == STATUS_UNCERTAIN  # 14e6a4f will NOT retry uncertain
            assert sh_none is None  # failed_before_send stays retryable
            v2_oleg = await session.scalar(
                select(CertificateIssuanceReceipt).where(
                    CertificateIssuanceReceipt.issuance_key == make_issuance_key(10, 7704, {"recipient": "Олег", "issue_date": "07.11.2026"}, date="07.11.2026")
                )
            )
            assert v2_oleg.status == STATUS_COMPLETED and v2_oleg.continuation_status == CONT_SKIPPED and v2_oleg.issued_snapshot_json is not None

        # 4. Idempotent second apply + CLI exits 0 when safe
        rep2 = await prepare_rollback_to_legacy_runtime(sessions, apply=True, now=now)
        assert rep2.safe_for_14e6a4f is True and rep2.shadows_created == 0 and rep2.shadows_existing == 3
        assert await rb_cli._main(apply=False) == 0

        # 5. Atomic mark_continuation_send_started + <DATA> rollback & single-fire on real PG
        rec_g, _ = await get_or_create_receipt(
            sessions, user_id=7704, topic_id=1, dialogue_id=2,
            issuance_key="v2:pg-gate",
            issued_snapshot_json=_snap(10, {"recipient": "Gate", "issue_date": "07.11.2026"}),
        )
        tok = await claim_receipt_for_sending(sessions, rec_g.id, user_id=7704)
        await mark_receipt_cert_sent(sessions, rec_g.id, user_id=7704, claim_token=tok, message_id="301")
        async with sessions() as session:
            (await session.get(User, 7704)).current_dialogue_id = 2
            await session.commit()
        await record_issuance_event_and_data(sessions, rec_g.id, user_id=7704)
        claim = await claim_receipt_for_continuation(sessions, rec_g.id, user_id=7704)
        assert claim is not None
        block = [ServiceDataBlock(current_state={"pg_fenced": True}, events=["PG_GATE_EV"], metadata={}, save_mode="merge", raw_json="{}")]
        orig_apply = automation_engine.apply_service_data_blocks
        monkeypatch.setattr(automation_engine, "apply_service_data_blocks", AsyncMock(side_effect=RuntimeError("pg boom")))
        with pytest.raises(RuntimeError, match="pg boom"):
            await mark_continuation_send_started(sessions, rec_g.id, user_id=7704, claim_token=claim.claim_token, deferred_service_blocks=block)
        async with sessions() as session:
            assert (await session.get(CertificateIssuanceReceipt, rec_g.id)).send_started_at is None
            assert (await session.scalars(select(AutomationEvent).where(AutomationEvent.name == "PG_GATE_EV"))).all() == []
        monkeypatch.setattr(automation_engine, "apply_service_data_blocks", orig_apply)

        r_g1, r_g2 = await asyncio.gather(
            mark_continuation_send_started(sessions, rec_g.id, user_id=7704, claim_token=claim.claim_token, deferred_service_blocks=block),
            mark_continuation_send_started(sessions, rec_g.id, user_id=7704, claim_token=claim.claim_token, deferred_service_blocks=block),
        )
        assert sorted([r_g1, r_g2]) == [False, True]
        async with sessions() as session:
            assert (await session.get(CertificateIssuanceReceipt, rec_g.id)).send_started_at is not None
            assert len((await session.scalars(select(AutomationEvent).where(AutomationEvent.name == "PG_GATE_EV"))).all()) == 1
    finally:
        await pg_engine.dispose()


@pytest.mark.asyncio
@pytest.mark.postgres_integration
async def test_pg_two_isolated_instances_concurrent_issuance_and_continuation(monkeypatch):
    """Simulate two separate bot processes against one PostgreSQL DB (separate pools, no shared in-process locks)."""
    from sqlalchemy.ext.asyncio import async_sessionmaker as _asm, create_async_engine as _cae
    from database import AutomationEvent
    from event_service import _user_tx_locks
    from ai_request_singleflight import single_flight

    pg_engine_a, skip_reason = await _get_safe_postgres_engine()
    if pg_engine_a is None:
        pytest.skip(skip_reason)
    pg_engine_b = _cae(pg_engine_a.url, future=True)
    sessions_a = _asm(pg_engine_a, expire_on_commit=False)
    sessions_b = _asm(pg_engine_b, expire_on_commit=False)
    try:
        await _clean_pg_schema(pg_engine_a)
        await _seed_pg_user_and_template(sessions_a, user_id=7799)

        key = "v2:pg-two-instances"
        snap = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=10,
                template_name="panda_certificate",
                config_identity="c1",
                source_sha256=None,
                user_id=7799,
                platform="telegram",
                chat_id=7799,
                dialogue_id=1,
                topic_id=1,
                issue_date="07.11.2026",
                values={"recipient": "Два Инстанса", "issue_date": "07.11.2026"},
                assistant_history_text="Готово",
            )
        )

        async def worker_send(sf):
            _user_tx_locks.clear()
            single_flight._active_leases.clear()
            rec, _ = await get_or_create_receipt(
                sf, user_id=7799, topic_id=1, dialogue_id=1, issuance_key=key, issued_snapshot_json=snap,
            )
            _user_tx_locks.clear()
            return await claim_receipt_for_sending(sf, rec.id, user_id=7799)

        t1, t2 = await asyncio.gather(worker_send(sessions_a), worker_send(sessions_b))
        winners = [t for t in (t1, t2) if t is not None]
        assert len(winners) == 1

        async with sessions_a() as session:
            rec = await session.scalar(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.issuance_key == key))
            assert rec is not None
            rid = rec.id
        assert await mark_receipt_cert_sent(sessions_a, rid, user_id=7799, claim_token=winners[0], message_id="901") is True
        await record_issuance_event_and_data(sessions_a, rid, user_id=7799)

        async def worker_cont(sf):
            _user_tx_locks.clear()
            return await claim_receipt_for_continuation(sf, rid, user_id=7799)

        c1, c2 = await asyncio.gather(worker_cont(sessions_a), worker_cont(sessions_b))
        cont_winners = [c for c in (c1, c2) if c is not None]
        assert len(cont_winners) == 1

        # Concurrent continuation send-gate across separate pools: strictly 1 winner
        block = [ServiceDataBlock(current_state={"two_inst": True}, events=["TWO_INST_EV"], metadata={}, save_mode="merge", raw_json="{}")]
        async def worker_gate(sf):
            _user_tx_locks.clear()
            return await mark_continuation_send_started(
                sf, rid, user_id=7799, claim_token=cont_winners[0].claim_token, deferred_service_blocks=block,
            )

        g1, g2 = await asyncio.gather(worker_gate(sessions_a), worker_gate(sessions_b))
        assert sorted([g1, g2]) == [False, True]
        async with sessions_a() as session:
            assert len((await session.scalars(select(AutomationEvent).where(AutomationEvent.name == "TWO_INST_EV"))).all()) == 1
    finally:
        await pg_engine_b.dispose()
        await pg_engine_a.dispose()


@pytest.mark.asyncio
@pytest.mark.postgres_integration
async def test_pg_concurrent_same_source_event_different_keys_single_receipt_and_claim():
    """Two isolated PG pools racing on the same source event with different issuance_keys must share one receipt and allow only one claim."""
    from sqlalchemy.ext.asyncio import async_sessionmaker as _asm, create_async_engine as _cae
    from event_service import _user_tx_locks
    from ai_request_singleflight import single_flight

    pg_engine_a, skip_reason = await _get_safe_postgres_engine()
    if pg_engine_a is None:
        pytest.skip(skip_reason)
    pg_engine_b = _cae(pg_engine_a.url, future=True)
    sessions_a = _asm(pg_engine_a, expire_on_commit=False)
    sessions_b = _asm(pg_engine_b, expire_on_commit=False)
    try:
        await _clean_pg_schema(pg_engine_a)
        await _seed_pg_user_and_template(sessions_a, user_id=7801)

        snap_a = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=10, template_name="panda_certificate", config_identity="c1", source_sha256=None,
                user_id=7801, platform="telegram", chat_id=7801, dialogue_id=1, topic_id=1,
                issue_date="07.11.2026", values={"recipient": "Иван А", "issue_date": "07.11.2026"},
                source_event_ids=["tg:pg-race-1"],
            )
        )
        snap_b = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=10, template_name="panda_certificate", config_identity="c1", source_sha256=None,
                user_id=7801, platform="telegram", chat_id=7801, dialogue_id=1, topic_id=1,
                issue_date="08.11.2026", values={"recipient": "Иван Б", "issue_date": "08.11.2026"},
                source_event_ids=["tg:pg-race-1"],
            )
        )
        key_a = make_issuance_key(10, 7801, {"recipient": "Иван А", "issue_date": "07.11.2026"}, date="07.11.2026")
        key_b = make_issuance_key(10, 7801, {"recipient": "Иван Б", "issue_date": "08.11.2026"}, date="08.11.2026")

        async def worker(sf, key, snap, label):
            _user_tx_locks.clear()
            single_flight._active_leases.clear()
            rec, created = await get_or_create_receipt(
                sf, user_id=7801, topic_id=1, dialogue_id=1, issuance_key=key, issued_snapshot_json=snap,
            )
            _user_tx_locks.clear()
            tok = await claim_receipt_for_sending(
                sf, rec.id, user_id=7801, issuance_key=key, topic_id=1, dialogue_id=1, issued_snapshot_json=snap,
            )
            return rec.id, created, tok, label, key

        ra, rb = await asyncio.gather(
            worker(sessions_a, key_a, snap_a, "a"),
            worker(sessions_b, key_b, snap_b, "b"),
        )
        assert ra[0] == rb[0], (ra, rb)
        assert sorted([ra[1], rb[1]]) == [False, True]
        winners = [r for r in (ra, rb) if r[2] is not None]
        assert len(winners) == 1
        winner = winners[0]
        async with sessions_a() as session:
            all_rows = (await session.scalars(select(CertificateIssuanceReceipt).where(CertificateIssuanceReceipt.user_id == 7801))).all()
            assert len(all_rows) == 1
            assert all_rows[0].issuance_key == winner[4]
            assert ("Иван А" if winner[3] == "a" else "Иван Б") in (all_rows[0].issued_snapshot_json or "")

        # After completion, same source event with a 3rd key still resolves to the same row; new source event creates row #2.
        assert await mark_receipt_cert_sent(sessions_a, winner[0], user_id=7801, claim_token=winner[2], message_id="991") is True
        await record_issuance_event_and_data(sessions_a, winner[0], user_id=7801)
        async with sessions_a() as session:
            (await session.get(CertificateIssuanceReceipt, winner[0])).status = "completed"
            await session.commit()

        snap_c_replay = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=10, template_name="panda_certificate", config_identity="c1", source_sha256=None,
                user_id=7801, platform="telegram", chat_id=7801, dialogue_id=1, topic_id=1,
                issue_date="09.11.2026", values={"recipient": "Иван В", "issue_date": "09.11.2026"},
                source_event_ids=["tg:pg-race-1"],
            )
        )
        snap_c_new = serialize_issued_snapshot(
            build_issued_snapshot(
                media_id=10, template_name="panda_certificate", config_identity="c1", source_sha256=None,
                user_id=7801, platform="telegram", chat_id=7801, dialogue_id=1, topic_id=1,
                issue_date="09.11.2026", values={"recipient": "Иван В", "issue_date": "09.11.2026"},
                source_event_ids=["tg:pg-race-2"],
            )
        )
        key_c = make_issuance_key(10, 7801, {"recipient": "Иван В", "issue_date": "09.11.2026"}, date="09.11.2026")
        rep_rec, rep_created = await get_or_create_receipt(
            sessions_b, user_id=7801, topic_id=1, dialogue_id=1, issuance_key=key_c, issued_snapshot_json=snap_c_replay,
        )
        assert rep_created is False and rep_rec.id == winner[0] and rep_rec.status == "completed"
        new_rec, new_created = await get_or_create_receipt(
            sessions_b, user_id=7801, topic_id=1, dialogue_id=1, issuance_key=key_c, issued_snapshot_json=snap_c_new,
        )
        assert new_created is True and new_rec.id != winner[0]
    finally:
        await pg_engine_b.dispose()
        await pg_engine_a.dispose()
