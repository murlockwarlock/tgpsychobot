"""Unit tests for durable media template receipt, snapshot, fencing, and recovery service."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
import inspect
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

import certificate_followup_service as cfs
from certificate_followup_service import (
    CONT_COMPLETED,
    CONT_FAILED,
    CONT_PENDING,
    CONT_RUNNING,
    CONT_SKIPPED,
    CONT_UNCERTAIN,
    DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE,
    DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE,
    EVENT_PENDING,
    EVENT_RECORDED,
    ISSUANCE_KEY_V2_PREFIX,
    LEGACY_CERT_BUTTON_MESSAGE,
    LEGACY_CERT_TEST_BUTTON_MESSAGE,
    MAX_CRASH_RECOVERY_ATTEMPTS,
    STATUS_CERT_SENT,
    STATUS_COMPLETED,
    STATUS_FAILED_BEFORE_SEND,
    STATUS_LEGACY_FAILED,
    STATUS_LEGACY_RESUMING,
    STATUS_SENDING,
    STATUS_STARTED,
    STATUS_UNCERTAIN,
    ReceiptSnapshot,
    build_issued_snapshot,
    claim_receipt_for_continuation,
    claim_receipt_for_sending,
    classify_existing_receipt_reply,
    commit_scoped_service_data_blocks,
    deserialize_issued_snapshot,
    finalize_receipt_continuation,
    find_due_pending_receipts,
    flush_legacy_deferred_data_if_any,
    get_or_create_receipt,
    handle_cert_callback_max,
    is_same_source_event,
    legacy_cert_callback_message,
    legacy_lookup_key_if_applicable,
    make_issuance_key,
    make_legacy_issuance_key,
    mark_continuation_send_started,
    mark_receipt_cert_sent,
    mark_receipt_delivery_uncertain,
    mark_receipt_failed_before_send,
    ordered_snapshot_fields,
    receipt_lease_heartbeat,
    reconcile_stuck_receipts,
    record_issuance_event_and_data,
    renew_receipt_lease,
    serialize_issued_snapshot,
    serialize_service_blocks,
    settle_pending_receipts_on_user_message,
)
from database import (
    AutomationConversationState,
    AutomationEvent,
    CertificateIssuanceReceipt,
    MediaLibrary,
    Message as DBMessage,
    User,
)
from max_messenger_bot.models import MAX_ID_OFFSET
from system_events import build_media_template_issued_system_message
from user_metadata import ServiceDataBlock
from tests.test_media_image_edit import async_engine, clean_runtime, session_factory, setup_tg_user  # noqa: F401


async def _ensure_user(session_factory, user_id: int, *, dialogue_id: int = 1, topic_id: int | None = 1) -> None:
    async with session_factory() as session:
        user = await session.get(User, user_id)
        if user is None:
            session.add(
                User(
                    id=user_id,
                    name="Test",
                    first_name="Test",
                    gender="female",
                    age="30",
                    accepted_disclaimer=True,
                    current_dialogue_id=dialogue_id,
                    current_topic_id=topic_id,
                )
            )
        else:
            user.current_dialogue_id = dialogue_id
            user.current_topic_id = topic_id
        await session.commit()


def test_legacy_scenario_constants_and_handlers_removed():
    source = inspect.getsource(cfs)
    for forbidden in (
        "OFFER_MEETING",
        "MEETING_BOOKING",
        "MEETING_INFO",
        "MEETING_POSTPONED",
        "get_or_create_followup_config",
        "handle_cert_meet_click",
        "override_service_blocks_target_stage",
        "transition_user_to_stage",
        "build_followup_telegram_keyboard",
        "build_followup_max_keyboard",
        "DEFAULT_CAPTION_TEMPLATE",
        "DEFAULT_INVITATION_TEXT",
        "DEFAULT_TARGET_STAGE",
    ):
        assert forbidden not in source, f"Legacy symbol still present: {forbidden}"


def test_issuance_key_v2_normalizes_arbitrary_fields_and_avoids_legacy_collision():
    k1 = make_issuance_key(10, 42, {"student": "  Анна Иванова ", "program": "Курс А"}, date="07.11.2026")
    k2 = make_issuance_key(10, 42, {"program": "курс а", "student": "анна иванова"}, date="07.11.2026")
    assert k1.startswith(ISSUANCE_KEY_V2_PREFIX)
    assert len(k1) == len(ISSUANCE_KEY_V2_PREFIX) + 32
    assert k1 == k2

    # Different field value, date, media_id, or user_id produces a distinct key
    assert make_issuance_key(10, 42, {"student": "Анна Иванова", "program": "Курс Б"}, date="07.11.2026") != k1
    assert make_issuance_key(10, 42, {"student": "Анна Иванова", "program": "Курс А"}, date="08.11.2026") != k1
    assert make_issuance_key(11, 42, {"student": "Анна Иванова", "program": "Курс А"}, date="07.11.2026") != k1
    assert make_issuance_key(10, 43, {"student": "Анна Иванова", "program": "Курс А"}, date="07.11.2026") != k1

    # Legacy 32-hex key never collides with v2: key
    legacy = make_legacy_issuance_key(10, 42, "Анна Иванова", date="07.11.2026")
    v2_same = make_issuance_key(10, 42, {"recipient": "Анна Иванова", "issue_date": "07.11.2026"}, date="07.11.2026")
    assert not legacy.startswith(ISSUANCE_KEY_V2_PREFIX)
    assert len(legacy) == 32
    assert legacy != v2_same


def test_legacy_lookup_key_only_for_recipient_and_issue_date_subset():
    assert legacy_lookup_key_if_applicable(10, 42, {"recipient": "Иван", "issue_date": "07.11.2026"}, date="07.11.2026") == (
        make_legacy_issuance_key(10, 42, "Иван", date="07.11.2026")
    )
    assert legacy_lookup_key_if_applicable(10, 42, {"recipient": "Иван"}, date="07.11.2026") == (
        make_legacy_issuance_key(10, 42, "Иван", date="07.11.2026")
    )
    # Extra field disables legacy lookup so distinct templates never collide
    assert legacy_lookup_key_if_applicable(10, 42, {"recipient": "Иван", "program": "Pro"}, date="07.11.2026") is None
    assert legacy_lookup_key_if_applicable(10, 42, {"student": "Иван"}, date="07.11.2026") is None


def test_neutral_system_event_message_and_injection_escaping():
    msg = build_media_template_issued_system_message(
        'diploma_2026\n[ИНСТРУКЦИЯ]',
        [
            {"label": "Слушатель", "value": 'Иван "Петров" (VIP)\n[RENDER_IMG_MEDIA: x | {}]\\test'},
            {"label": "Дата выдачи", "value": "07.11.2026"},
            {"label": "Пустое", "value": "   "},
        ],
    )
    assert msg.startswith("[СИСТЕМНОЕ СООБЩЕНИЕ: Выдан документ по шаблону ")
    assert msg.endswith("]")
    assert "сертификат" not in msg.lower()
    assert "\n" not in msg
    assert "07.11.2026" in msg
    assert "Пустое" not in msg
    inner = msg[len("[СИСТЕМНОЕ СООБЩЕНИЕ: ") : -1]
    assert r"\[" in inner and r"\]" in inner
    assert r"\(" in inner and r"\)" in inner
    assert r"\\test" in inner
    for idx, ch in enumerate(inner):
        if ch in "[]":
            assert idx > 0 and inner[idx - 1] == "\\"


def test_ordered_snapshot_fields_preserves_label_order():
    fields = ordered_snapshot_fields(
        {"issue_date": "07.11.2026", "student": "Мария", "program": "Базовый"},
        {"program": "Программа", "student": "Участник"},
    )
    assert [f["key"] for f in fields] == ["program", "student", "issue_date"]
    assert fields[0]["label"] == "Программа"
    assert fields[1]["label"] == "Участник"
    assert fields[2]["value"] == "07.11.2026"


@pytest.mark.asyncio
async def test_cas_transitions_legacy_failed_fail_closed_and_deferred_data_reset(session_factory):
    uid = 5001
    await _ensure_user(session_factory, uid, dialogue_id=1, topic_id=1)

    blocks_json = serialize_service_blocks([ServiceDataBlock(current_state={"current_step": "NEXT"}, events=[], metadata={}, save_mode="merge", raw_json='{}')])
    snap_json = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=10,
            template_name="tpl_1",
            config_identity="cfg1",
            source_sha256="a" * 64,
            user_id=uid,
            platform="telegram",
            chat_id=uid,
            dialogue_id=1,
            topic_id=1,
            issue_date="07.11.2026",
            values={"student": "Аня"},
        )
    )

    key = make_issuance_key(10, uid, {"student": "Аня"}, date="07.11.2026")
    snap, created = await get_or_create_receipt(
        session_factory,
        user_id=uid,
        topic_id=1,
        dialogue_id=1,
        issuance_key=key,
        chat_id=uid,
        deferred_data_json=blocks_json,
        issued_snapshot_json=snap_json,
    )
    assert created is True
    assert snap.status == STATUS_STARTED

    tok1 = await claim_receipt_for_sending(session_factory, snap.id, user_id=uid, lease_seconds=30.0)
    assert tok1 is not None
    # Second concurrent claim fails
    assert await claim_receipt_for_sending(session_factory, snap.id, user_id=uid) is None
    # Wrong claim token cannot mark failed_before_send
    assert await mark_receipt_failed_before_send(session_factory, snap.id, user_id=uid, claim_token="wrong", error="bad") is False
    # Valid token marks failed_before_send (retryable)
    assert await mark_receipt_failed_before_send(session_factory, snap.id, user_id=uid, claim_token=tok1, error="bad_req") is True

    # Retry with deferred_data_json=None clears stale deferred blocks!
    snap_retry, created2 = await get_or_create_receipt(
        session_factory,
        user_id=uid,
        topic_id=1,
        dialogue_id=1,
        issuance_key=key,
        chat_id=uid,
        deferred_data_json=None,
        issued_snapshot_json=snap_json,
    )
    assert created2 is False
    assert snap_retry.id == snap.id
    assert snap_retry.deferred_data_json is None

    tok2 = await claim_receipt_for_sending(session_factory, snap.id, user_id=uid, deferred_data_json=None)
    assert tok2 is not None and tok2 != tok1
    assert await mark_receipt_delivery_uncertain(session_factory, snap.id, user_id=uid, claim_token=tok2, error="timeout") is True
    # Uncertain is NOT claimable
    assert await claim_receipt_for_sending(session_factory, snap.id, user_id=uid) is None

    # Legacy status='failed' is strictly terminal fail-closed (never re-claimable)
    legacy_key = make_legacy_issuance_key(10, uid, "Legacy", date="07.11.2026")
    async with session_factory() as session:
        legacy_row = CertificateIssuanceReceipt(
            user_id=uid,
            topic_id=1,
            dialogue_id=1,
            issuance_key=legacy_key,
            status=STATUS_LEGACY_FAILED,
            error_details="old send error",
        )
        session.add(legacy_row)
        await session.commit()
        legacy_id = legacy_row.id

    assert await claim_receipt_for_sending(session_factory, legacy_id, user_id=uid) is None
    for terminal_status in (STATUS_CERT_SENT, STATUS_LEGACY_RESUMING, STATUS_COMPLETED):
        async with session_factory() as session:
            row = await session.get(CertificateIssuanceReceipt, legacy_id)
            row.status = terminal_status
            await session.commit()
        assert await claim_receipt_for_sending(session_factory, legacy_id, user_id=uid) is None

    # Scope separation: same issuance_key in a new dialogue or topic creates a fresh receipt
    snap_new_dlg, created_dlg = await get_or_create_receipt(
        session_factory, user_id=uid, topic_id=1, dialogue_id=2, issuance_key=key
    )
    snap_new_topic, created_topic = await get_or_create_receipt(
        session_factory, user_id=uid, topic_id=2, dialogue_id=1, issuance_key=key
    )
    assert created_dlg and created_topic
    assert len({snap.id, snap_new_dlg.id, snap_new_topic.id}) == 3


@pytest.mark.asyncio
async def test_legacy_lookup_matches_existing_row_on_get_or_create(session_factory):
    uid = 5002
    await _ensure_user(session_factory, uid)
    legacy_key = make_legacy_issuance_key(10, uid, "Иван", date="07.11.2026")
    v2_key = make_issuance_key(10, uid, {"recipient": "Иван", "issue_date": "07.11.2026"}, date="07.11.2026")
    async with session_factory() as session:
        session.add(
            CertificateIssuanceReceipt(
                user_id=uid,
                topic_id=1,
                dialogue_id=1,
                issuance_key=legacy_key,
                status=STATUS_COMPLETED,
            )
        )
        await session.commit()

    found, created = await get_or_create_receipt(
        session_factory,
        user_id=uid,
        topic_id=1,
        dialogue_id=1,
        issuance_key=v2_key,
        legacy_issuance_key=legacy_key,
    )
    assert created is False
    assert found.issuance_key == legacy_key
    assert found.status == STATUS_COMPLETED


@pytest.mark.asyncio
async def test_snapshot_isolation_and_no_synthetic_metadata_or_automation_events(session_factory):
    uid = 5003
    await _ensure_user(session_factory, uid, dialogue_id=1, topic_id=1)
    async with session_factory() as session:
        session.add(
            MediaLibrary(
                id=77,
                file_id="f-77",
                file_name="diploma_original",
                media_type="photo",
                render_template_enabled=True,
                render_template_config={"fields": {"student": {"label": "Слушатель"}}},
            )
        )
        await session.commit()

    snap_dict = build_issued_snapshot(
        media_id=77,
        template_name="diploma_original",
        config_identity="cfg-v1",
        source_sha256="b" * 64,
        user_id=uid,
        platform="telegram",
        chat_id=uid,
        dialogue_id=1,
        topic_id=1,
        issue_date="07.11.2026",
        values={"student": "Олег", "issue_date": "07.11.2026"},
        field_labels={"student": "Слушатель", "issue_date": "Дата выдачи"},
        assistant_history_text="Готово!",
        pending_user_text="Выдай документ",
    )
    snap_json = serialize_issued_snapshot(snap_dict)
    assert deserialize_issued_snapshot(snap_json)["template_name"] == "diploma_original"

    rec, _ = await get_or_create_receipt(
        session_factory,
        user_id=uid,
        topic_id=1,
        dialogue_id=1,
        issuance_key=make_issuance_key(77, uid, {"student": "Олег"}, date="07.11.2026"),
        issued_snapshot_json=snap_json,
    )
    tok = await claim_receipt_for_sending(session_factory, rec.id, user_id=uid)
    assert await mark_receipt_cert_sent(session_factory, rec.id, user_id=uid, claim_token=tok, message_id="901") is True

    # Delete the MediaLibrary row before Phase 2 runs
    async with session_factory() as session:
        media = await session.get(MediaLibrary, 77)
        await session.delete(media)
        await session.commit()

    res = await record_issuance_event_and_data(session_factory, rec.id, user_id=uid)
    assert res.recorded is True
    assert res.scope_current is True
    assert res.history_persisted is True
    assert res.event_names == ()
    assert "diploma_original" in res.event_text
    assert 'Слушатель: "Олег"' in res.event_text
    assert '07.11.2026' in res.event_text
    assert "сертификат" not in res.event_text.lower()

    # Idempotent replay creates no duplicate rows
    res2 = await record_issuance_event_and_data(session_factory, rec.id, user_id=uid)
    assert res2.recorded is True and res2.event_message_id == res.event_message_id

    async with session_factory() as session:
        msgs = (await session.scalars(select(DBMessage).where(DBMessage.user_id == uid).order_by(DBMessage.id.asc()))).all()
        assert [m.role for m in msgs] == ["user", "assistant", "system_event"]
        user = await session.get(User, uid)
        assert not user.metadata_json or user.metadata_json == "{}"
        events = (await session.scalars(select(AutomationEvent).where(AutomationEvent.user_id == uid))).all()
        assert events == []
        states = (await session.scalars(select(AutomationConversationState).where(AutomationConversationState.user_id == uid))).all()
        assert states == []


@pytest.mark.asyncio
async def test_lease_fencing_and_heartbeat(session_factory):
    uid = 5004
    await _ensure_user(session_factory, uid)
    snap_json = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=10,
            template_name="tpl",
            config_identity="c1",
            source_sha256=None,
            user_id=uid,
            platform="telegram",
            chat_id=uid,
            dialogue_id=1,
            topic_id=1,
            issue_date="07.11.2026",
            values={"student": "Нина"},
            assistant_history_text="Готово",
        )
    )
    rec, _ = await get_or_create_receipt(
        session_factory,
        user_id=uid,
        topic_id=1,
        dialogue_id=1,
        issuance_key=make_issuance_key(10, uid, {"student": "Нина"}, date="07.11.2026"),
        issued_snapshot_json=snap_json,
    )
    tok = await claim_receipt_for_sending(session_factory, rec.id, user_id=uid, lease_seconds=0.3)
    async with session_factory() as session:
        initial_lease = (await session.get(CertificateIssuanceReceipt, rec.id)).lease_until

    async with receipt_lease_heartbeat(session_factory, rec.id, tok, lease_seconds=0.3):
        await asyncio.sleep(0.18)

    async with session_factory() as session:
        renewed_lease = (await session.get(CertificateIssuanceReceipt, rec.id)).lease_until
    assert renewed_lease > initial_lease

    assert await renew_receipt_lease(session_factory, rec.id, claim_token="stale-token", lease_seconds=30.0) is False

    # Mark sent + record event + claim continuation
    assert await mark_receipt_cert_sent(session_factory, rec.id, user_id=uid, claim_token=tok, message_id="12") is True
    await record_issuance_event_and_data(session_factory, rec.id, user_id=uid)
    claim = await claim_receipt_for_continuation(session_factory, rec.id, user_id=uid, lease_seconds=30.0)
    assert claim is not None and claim.attempts == 1

    # Stale token rejected on send gate and finalization
    assert await mark_continuation_send_started(session_factory, rec.id, user_id=uid, claim_token="stale") is False
    assert await finalize_receipt_continuation(
        session_factory, rec.id, user_id=uid, claim_token="stale", continuation_status=CONT_COMPLETED
    ) is False

    # Valid token passes both
    assert await mark_continuation_send_started(session_factory, rec.id, user_id=uid, claim_token=claim.claim_token) is True
    assert await finalize_receipt_continuation(
        session_factory, rec.id, user_id=uid, claim_token=claim.claim_token, continuation_status=CONT_COMPLETED, message_id="99"
    ) is True

    # Double-finalization after completion rejected
    assert await finalize_receipt_continuation(
        session_factory, rec.id, user_id=uid, claim_token=claim.claim_token, continuation_status=CONT_FAILED
    ) is False


@pytest.mark.asyncio
async def test_reconcile_stuck_receipts_and_platform_isolation(session_factory):
    tg_uid = 5005
    max_uid = MAX_ID_OFFSET + 5005
    await _ensure_user(session_factory, tg_uid)
    await _ensure_user(session_factory, max_uid)
    now = datetime(2026, 11, 7, 12, 0, 0)
    ancient = now - timedelta(hours=5)

    async with session_factory() as session:
        rows = {
            "active_old": CertificateIssuanceReceipt(
                user_id=tg_uid, topic_id=1, dialogue_id=1, issuance_key="v2:active",
                status=STATUS_SENDING, claim_token="t1", lease_until=now + timedelta(seconds=30), created_at=ancient, updated_at=ancient,
            ),
            "expired_sending": CertificateIssuanceReceipt(
                user_id=tg_uid, topic_id=1, dialogue_id=1, issuance_key="v2:expsend",
                status=STATUS_SENDING, claim_token="t2", lease_until=now - timedelta(seconds=1), created_at=ancient, updated_at=ancient,
            ),
            "expired_resuming": CertificateIssuanceReceipt(
                user_id=tg_uid, topic_id=1, dialogue_id=1, issuance_key="v2:expres",
                status=STATUS_LEGACY_RESUMING, lease_until=None, created_at=ancient, updated_at=ancient,
            ),
            "running_post_send": CertificateIssuanceReceipt(
                user_id=tg_uid, topic_id=1, dialogue_id=1, issuance_key="v2:postsend",
                status=STATUS_CERT_SENT, event_status=EVENT_RECORDED, continuation_status=CONT_RUNNING,
                continuation_attempts=1, send_started_at=now - timedelta(seconds=10),
                claim_token="t3", lease_until=now - timedelta(seconds=1), created_at=ancient, updated_at=ancient,
            ),
            "running_pre_send_ok": CertificateIssuanceReceipt(
                user_id=tg_uid, topic_id=1, dialogue_id=1, issuance_key="v2:presend1",
                status=STATUS_CERT_SENT, event_status=EVENT_RECORDED, continuation_status=CONT_RUNNING,
                continuation_attempts=1, send_started_at=None,
                claim_token="t4", lease_until=now - timedelta(seconds=1), created_at=ancient, updated_at=ancient,
            ),
            "running_pre_send_maxed": CertificateIssuanceReceipt(
                user_id=tg_uid, topic_id=1, dialogue_id=1, issuance_key="v2:presend2",
                status=STATUS_CERT_SENT, event_status=EVENT_RECORDED, continuation_status=CONT_RUNNING,
                continuation_attempts=MAX_CRASH_RECOVERY_ATTEMPTS, send_started_at=None,
                claim_token="t5", lease_until=now - timedelta(seconds=1), created_at=ancient, updated_at=ancient,
            ),
            "max_expired_sending": CertificateIssuanceReceipt(
                user_id=max_uid, topic_id=1, dialogue_id=1, issuance_key="v2:maxsend",
                status=STATUS_SENDING, claim_token="tm", lease_until=now - timedelta(seconds=1), created_at=ancient, updated_at=ancient,
            ),
        }
        session.add_all(rows.values())
        await session.commit()
        ids = {k: r.id for k, r in rows.items()}

    # Reconciling telegram only must leave MAX untouched and active_old untouched
    count_tg = await reconcile_stuck_receipts(session_factory, platform="telegram", now=now)
    assert count_tg == 5

    async with session_factory() as session:
        assert (await session.get(CertificateIssuanceReceipt, ids["active_old"])).status == STATUS_SENDING
        assert (await session.get(CertificateIssuanceReceipt, ids["expired_sending"])).status == STATUS_UNCERTAIN
        assert (await session.get(CertificateIssuanceReceipt, ids["expired_resuming"])).status == STATUS_UNCERTAIN

        post = await session.get(CertificateIssuanceReceipt, ids["running_post_send"])
        assert post.status == STATUS_COMPLETED and post.continuation_status == CONT_UNCERTAIN

        pre1 = await session.get(CertificateIssuanceReceipt, ids["running_pre_send_ok"])
        assert pre1.status == STATUS_CERT_SENT and pre1.continuation_status == CONT_PENDING and pre1.claim_token is None

        pre2 = await session.get(CertificateIssuanceReceipt, ids["running_pre_send_maxed"])
        assert pre2.status == STATUS_COMPLETED and pre2.continuation_status == CONT_UNCERTAIN

        max_row = await session.get(CertificateIssuanceReceipt, ids["max_expired_sending"])
        assert max_row.status == STATUS_SENDING

    # Reconciling MAX picks up the MAX row
    assert await reconcile_stuck_receipts(session_factory, platform="max", now=now) == 1
    async with session_factory() as session:
        assert (await session.get(CertificateIssuanceReceipt, ids["max_expired_sending"])).status == STATUS_UNCERTAIN

    # Due pending receipt check respects grace period
    assert await find_due_pending_receipts(session_factory, platform="telegram", grace_seconds=20.0, now=now) == []
    due = await find_due_pending_receipts(
        session_factory, platform="telegram", grace_seconds=20.0, now=now + timedelta(seconds=25)
    )
    assert [d.receipt_id for d in due] == [ids["running_pre_send_ok"]]
    assert due[0].needs_event is False and due[0].needs_continuation is True


@pytest.mark.asyncio
async def test_settle_pending_receipts_and_flush_legacy_deferred_data(session_factory):
    uid = 5006
    await _ensure_user(session_factory, uid, dialogue_id=1, topic_id=1)
    snap_json = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=10,
            template_name="tpl",
            config_identity="c1",
            source_sha256=None,
            user_id=uid,
            platform="telegram",
            chat_id=uid,
            dialogue_id=1,
            topic_id=1,
            issue_date="07.11.2026",
            values={"student": "Кира"},
            assistant_history_text="Держите!",
        )
    )
    async with session_factory() as session:
        r_new = CertificateIssuanceReceipt(
            user_id=uid,
            topic_id=1,
            dialogue_id=1,
            issuance_key="v2:pending",
            status=STATUS_CERT_SENT,
            event_status=EVENT_PENDING,
            continuation_status=CONT_PENDING,
            issued_snapshot_json=snap_json,
            deferred_data_json=serialize_service_blocks([ServiceDataBlock(current_state={"current_step": "AFTER_DOC"}, events=[], metadata={}, save_mode="merge", raw_json='{}')]),
        )
        r_legacy = CertificateIssuanceReceipt(
            user_id=uid,
            topic_id=1,
            dialogue_id=1,
            issuance_key="a" * 32,
            status=STATUS_COMPLETED,
            deferred_data_json=serialize_service_blocks([ServiceDataBlock(current_state={"flag": True}, events=[], metadata={}, save_mode="merge", raw_json='{}')]),
        )
        session.add_all([r_new, r_legacy])
        await session.commit()
        r_new_id, r_legacy_id = r_new.id, r_legacy.id

    await settle_pending_receipts_on_user_message(session_factory, user_id=uid, dialogue_id=1, topic_id=1)
    async with session_factory() as session:
        row = await session.get(CertificateIssuanceReceipt, r_new_id)
        assert row.status == STATUS_COMPLETED
        assert row.event_status == EVENT_RECORDED
        assert row.continuation_status == CONT_SKIPPED
        assert row.continuation_error == "superseded_by_user_message"
        state = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == uid))
        assert state is not None and state.current_step == "AFTER_DOC"

    await flush_legacy_deferred_data_if_any(session_factory, r_legacy_id, user_id=uid)
    async with session_factory() as session:
        lrow = await session.get(CertificateIssuanceReceipt, r_legacy_id)
        assert lrow.deferred_data_json is None
        state = await session.scalar(select(AutomationConversationState).where(AutomationConversationState.user_id == uid))
        assert json.loads(state.current_state_json).get("flag") is True


@pytest.mark.asyncio
async def test_legacy_cert_callback_messages_and_max_stub():
    assert legacy_cert_callback_message("cert_meet:accept:1:2") == LEGACY_CERT_BUTTON_MESSAGE
    assert legacy_cert_callback_message("cert_meet:later:1:0") == LEGACY_CERT_BUTTON_MESSAGE
    assert legacy_cert_callback_message("cert_meet:test:1:accept") == LEGACY_CERT_TEST_BUTTON_MESSAGE
    assert legacy_cert_callback_message(None) == LEGACY_CERT_BUTTON_MESSAGE

    client = SimpleNamespace(answer_callback=AsyncMock())
    cb = SimpleNamespace(callback_id="cb-1", payload="cert_meet:accept:1:2")
    await handle_cert_callback_max(client, cb)
    client.answer_callback.assert_awaited_once_with("cb-1", notification=LEGACY_CERT_BUTTON_MESSAGE)


@pytest.mark.asyncio
async def test_mark_continuation_send_started_rejects_lease_expired_while_waiting_for_lock(session_factory):
    from event_service import get_user_tx_lock

    uid = 5007
    await _ensure_user(session_factory, uid, dialogue_id=1, topic_id=1)
    snap_json = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=10,
            template_name="tpl",
            config_identity="c1",
            source_sha256=None,
            user_id=uid,
            platform="telegram",
            chat_id=uid,
            dialogue_id=1,
            topic_id=1,
            issue_date="07.11.2026",
            values={"student": "Вера"},
            assistant_history_text="Готово",
        )
    )
    rec, _ = await get_or_create_receipt(
        session_factory,
        user_id=uid,
        topic_id=1,
        dialogue_id=1,
        issuance_key=make_issuance_key(10, uid, {"student": "Вера"}, date="07.11.2026"),
        issued_snapshot_json=snap_json,
    )
    tok = await claim_receipt_for_sending(session_factory, rec.id, user_id=uid)
    assert await mark_receipt_cert_sent(session_factory, rec.id, user_id=uid, claim_token=tok, message_id="44") is True
    await record_issuance_event_and_data(session_factory, rec.id, user_id=uid)

    # Short lease: valid when mark_continuation_send_started is invoked, expires while waiting on user tx lock
    claim = await claim_receipt_for_continuation(session_factory, rec.id, user_id=uid, lease_seconds=0.12)
    assert claim is not None

    reasons: list[str] = []
    block = [ServiceDataBlock(current_state={"late": True}, events=["LATE_EV"], metadata={}, save_mode="merge", raw_json="{}")]
    async with get_user_tx_lock(uid):
        gate_task = asyncio.create_task(
            mark_continuation_send_started(
                session_factory,
                rec.id,
                user_id=uid,
                claim_token=claim.claim_token,
                deferred_service_blocks=block,
                reason_out=reasons,
            )
        )
        # Yield so gate_task enters mark_continuation_send_started and blocks on the user tx lock
        await asyncio.sleep(0.02)
        # Wait until the lease expires before releasing the lock
        await asyncio.sleep(0.18)

    ok = await gate_task
    assert ok is False
    assert reasons == ["lease_lost"]
    async with session_factory() as session:
        row = await session.get(CertificateIssuanceReceipt, rec.id)
        assert row.send_started_at is None
        assert await session.scalar(select(AutomationConversationState)) is None
        assert (await session.scalars(select(AutomationEvent))).all() == []


@pytest.mark.asyncio
async def test_source_event_dedup_classify_reply_and_scoped_data_commit(session_factory):
    from max_messenger_bot.models import parse_message
    from system_events import build_media_template_suppressed_system_message

    # Neutral suppressed-issuance transient system message escapes injection chars and avoids "сертификат"
    msg = build_media_template_suppressed_system_message(
        'event_badge"x',
        [{"label": "Гость [1]", "value": "Иван\n(Петров)\\z"}],
    )
    assert msg.startswith("[СИСТЕМНОЕ СООБЩЕНИЕ:")
    assert "сертификат" not in msg.lower()
    assert "\n" not in msg
    assert '\\"' in msg and "\\[" in msg and "\\(" in msg and "\\\\" in msg
    assert "RENDER_IMG_MEDIA" in msg

    # is_same_source_event: exact/subset match vs mixed batch vs db_message_id vs None
    snap = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=3,
            template_name="tpl",
            config_identity="c1",
            source_sha256=None,
            user_id=5010,
            platform="telegram",
            chat_id=5010,
            dialogue_id=1,
            topic_id=None,
            issue_date="07.11.2026",
            values={"guest": "Анна"},
            source_event_ids=["tg:10", "tg:11"],
            source_db_message_id=77,
        )
    )
    assert is_same_source_event(snap, event_ids=["tg:10"]) is True
    assert is_same_source_event(snap, event_ids=["tg:10", "tg:11"]) is True
    assert is_same_source_event(snap, event_ids=["tg:10", "tg:12"]) is False
    assert is_same_source_event(snap, event_ids=["tg:12"]) is False
    assert is_same_source_event(snap, db_message_id=77) is True
    assert is_same_source_event(snap, db_message_id=78) is False
    assert is_same_source_event(None, event_ids=["tg:10"], db_message_id=77) is False

    # MAX parse_message extracts body.mid into IncomingMessage.message_id
    parsed = parse_message({
        "update_type": "message_created",
        "message": {
            "sender": {"user_id": 42, "name": "U"},
            "recipient": {"chat_id": 99},
            "body": {"mid": "mid-body-42", "text": "Привет"},
        },
    })
    assert parsed is not None and parsed.message_id == "mid-body-42"

    # classify_existing_receipt_reply covers every status and lease/replay flag
    def _rs(status, cont_status=None, lease_active=False):
        return ReceiptSnapshot(
            id=1, user_id=1, topic_id=0, dialogue_id=1, issuance_key="v2:x",
            status=status, event_status=EVENT_RECORDED, event_message_id=1,
            continuation_status=cont_status, continuation_attempts=0,
            certificate_message_id="1", deferred_data_json=None,
            issued_snapshot_json=snap, chat_id=1, lease_active=lease_active,
        )

    assert classify_existing_receipt_reply(_rs(STATUS_COMPLETED), is_hidden_turn=True, same_source_event=False) is None
    assert classify_existing_receipt_reply(_rs(STATUS_COMPLETED), is_hidden_turn=False, same_source_event=True) is None
    assert classify_existing_receipt_reply(_rs(STATUS_COMPLETED), is_hidden_turn=False, same_source_event=False, scope_ok=False) is None
    assert classify_existing_receipt_reply(_rs(STATUS_COMPLETED), is_hidden_turn=False, same_source_event=False) == "already_sent"
    assert classify_existing_receipt_reply(_rs(STATUS_CERT_SENT, CONT_RUNNING, lease_active=True), is_hidden_turn=False, same_source_event=False) is None
    assert classify_existing_receipt_reply(_rs(STATUS_CERT_SENT, CONT_RUNNING, lease_active=False), is_hidden_turn=False, same_source_event=False) == "already_sent"
    assert classify_existing_receipt_reply(_rs(STATUS_CERT_SENT, CONT_SKIPPED), is_hidden_turn=False, same_source_event=False) == "already_sent"
    assert classify_existing_receipt_reply(_rs(STATUS_CERT_SENT, CONT_PENDING), is_hidden_turn=False, same_source_event=False, event_record_failed=True) == "pending_continuation"
    assert classify_existing_receipt_reply(_rs(STATUS_SENDING, lease_active=True), is_hidden_turn=False, same_source_event=False) is None
    assert classify_existing_receipt_reply(_rs(STATUS_SENDING, lease_active=False), is_hidden_turn=False, same_source_event=False) == "uncertain"
    for st in (STATUS_UNCERTAIN, STATUS_LEGACY_FAILED, STATUS_LEGACY_RESUMING):
        assert classify_existing_receipt_reply(_rs(st), is_hidden_turn=False, same_source_event=False) == "uncertain"
    assert "сертификат" not in DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE.lower()
    assert "сертификат" not in DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE.lower()

    # commit_scoped_service_data_blocks + topic_id=None CAS separation (distinct source events)
    from certificate_followup_service import find_non_claimable_receipt_by_source_event

    uid = 5011
    await _ensure_user(session_factory, uid, dialogue_id=1, topic_id=None)
    snap_main = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=3, template_name="tpl", config_identity="c1", source_sha256=None,
            user_id=uid, platform="telegram", chat_id=uid, dialogue_id=1, topic_id=None,
            issue_date="07.11.2026", values={"guest": "Анна"}, source_event_ids=["tg:100"], source_db_message_id=100,
        )
    )
    snap_t1 = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=3, template_name="tpl", config_identity="c1", source_sha256=None,
            user_id=uid, platform="telegram", chat_id=uid, dialogue_id=1, topic_id=1,
            issue_date="07.11.2026", values={"guest": "Анна"}, source_event_ids=["tg:101"], source_db_message_id=101,
        )
    )
    rec_main, created = await get_or_create_receipt(
        session_factory, user_id=uid, topic_id=None, dialogue_id=1, issuance_key="v2:main-scope", issued_snapshot_json=snap_main,
    )
    assert created is True and rec_main.topic_id == 0
    rec_t1, created_t1 = await get_or_create_receipt(
        session_factory, user_id=uid, topic_id=1, dialogue_id=1, issuance_key="v2:main-scope", issued_snapshot_json=snap_t1,
    )
    assert created_t1 is True and rec_t1.id != rec_main.id

    # While claimable (started), find_non_claimable_receipt_by_source_event returns None,
    # and get_or_create_receipt with the same source event & different key/topic reuses rec_main without mutating its key.
    assert await find_non_claimable_receipt_by_source_event(session_factory, user_id=uid, source_event_ids=["tg:100"]) is None
    snap_main_alt = serialize_issued_snapshot(
        build_issued_snapshot(
            media_id=3, template_name="tpl", config_identity="c1", source_sha256=None,
            user_id=uid, platform="telegram", chat_id=uid, dialogue_id=1, topic_id=None,
            issue_date="08.11.2026", values={"guest": "Анна Новая"}, source_event_ids=["tg:100"],
        )
    )
    reused, reused_created = await get_or_create_receipt(
        session_factory, user_id=uid, topic_id=2, dialogue_id=1, issuance_key="v2:alt-key", issued_snapshot_json=snap_main_alt,
    )
    assert reused_created is False and reused.id == rec_main.id and reused.issuance_key == "v2:main-scope"

    # Priority: while rec_main (tg:100) is still claimable, a conflicting issuance_key already owned by rec_t1 wins over claimable source_event.
    conflict_rec, conflict_created = await get_or_create_receipt(
        session_factory, user_id=uid, topic_id=1, dialogue_id=1, issuance_key="v2:main-scope", issued_snapshot_json=snap_main_alt,
    )
    assert conflict_created is False and conflict_rec.id == rec_t1.id

    # claim_receipt_for_sending refuses to update rec_main into a conflicting (topic, dialogue, issuance_key), returning None without IntegrityError.
    assert await claim_receipt_for_sending(
        session_factory, rec_main.id, user_id=uid, issuance_key="v2:main-scope", topic_id=1, dialogue_id=1,
    ) is None

    # Once rec_main transitions to failed_before_send, claiming with a new non-conflicting key updates it atomically.
    assert await mark_receipt_failed_before_send(session_factory, rec_main.id, user_id=uid, claim_token=None, error="pre") is True
    tok = await claim_receipt_for_sending(
        session_factory, rec_main.id, user_id=uid, issuance_key="v2:alt-key", topic_id=2, dialogue_id=1, issued_snapshot_json=snap_main_alt,
    )
    assert tok is not None
    found_nc = await find_non_claimable_receipt_by_source_event(session_factory, user_id=uid, source_event_ids=["tg:100"])
    assert found_nc is not None and found_nc.id == rec_main.id and found_nc.issuance_key == "v2:alt-key" and found_nc.topic_id == 2

    # Priority: once rec_main (tg:100) is non-claimable, it beats another receipt's issuance_key (rec_t1).
    beat_rec, beat_created = await get_or_create_receipt(
        session_factory, user_id=uid, topic_id=1, dialogue_id=1, issuance_key="v2:main-scope", issued_snapshot_json=snap_main_alt,
    )
    assert beat_created is False and beat_rec.id == rec_main.id

    # Guard against 3-way race: claiming rec_t1 (still started) with a snapshot carrying tg:100 (already non-claimable on rec_main) returns None.
    assert await claim_receipt_for_sending(
        session_factory, rec_t1.id, user_id=uid, issued_snapshot_json=snap_main_alt,
    ) is None

    reasons: list[str] = []
    ev_out: list[str] = []
    block = [ServiceDataBlock(current_state={"dup_ok": True}, events=["DUP_EV"], metadata={}, save_mode="merge", raw_json="{}")]
    assert await commit_scoped_service_data_blocks(
        session_factory, user_id=uid, dialogue_id=1, topic_id=2,
        deferred_service_blocks=block, event_names_out=ev_out, reason_out=reasons,
    ) is False
    assert reasons == ["scope_changed"] and ev_out == []
    assert await commit_scoped_service_data_blocks(
        session_factory, user_id=uid, dialogue_id=1, topic_id=None,
        deferred_service_blocks=block, event_names_out=ev_out, reason_out=reasons,
    ) is True
    assert ev_out == ["DUP_EV"]
