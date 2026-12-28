"""Durable receipt, snapshot, fencing, and recovery service for rendered media templates.

Separates three phases on ``CertificateIssuanceReceipt``:
1. Document delivery (``status``): at-most-once on ambiguous transport errors (fail-closed
   ``uncertain``) because Telegram/MAX do not provide client idempotency keys.
2. Event & deferred ``<DATA>`` recording (``event_status``): atomic per-user transaction
   built strictly from the immutable ``issued_snapshot_json`` captured before sending.
3. Automatic AI continuation (``continuation_status``): launched via the existing canonical
   hidden scoped kickoff, guarded by ``claim_token`` / ``lease_until`` / ``send_started_at``
   fencing without multiplying PR #107 primary/fallback retries.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import logging
import os
from typing import Any
import uuid

from sqlalchemy import func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from database import CertificateFollowupConfig, CertificateIssuanceReceipt, Message, User
from max_messenger_bot.models import MAX_ID_OFFSET
from system_events import build_media_template_issued_system_message, record_system_event

log = logging.getLogger(__name__)

ISSUANCE_KEY_V2_PREFIX = "v2:"

# Delivery phase statuses (CertificateIssuanceReceipt.status)
STATUS_STARTED = "started"
STATUS_SENDING = "sending_cert"
STATUS_FAILED_BEFORE_SEND = "failed_before_send"  # New proven non-delivery; safe to retry
STATUS_LEGACY_FAILED = "failed"  # Legacy: historically set after send errors; fail-closed
STATUS_UNCERTAIN = "uncertain"  # Document delivery uncertain; never blind-retry
STATUS_CERT_SENT = "cert_sent"  # External API confirmed document delivery
STATUS_LEGACY_RESUMING = "resuming_invite"  # Legacy in-flight invite; reconciled to uncertain
STATUS_COMPLETED = "completed"  # Terminal state after delivery confirmation + phase 2/3 resolution

CLAIMABLE_SEND_STATUSES = (STATUS_STARTED, STATUS_FAILED_BEFORE_SEND)

# Event & deferred <DATA> phase statuses (CertificateIssuanceReceipt.event_status)
EVENT_PENDING = "pending"
EVENT_RECORDED = "recorded"

# Continuation phase statuses (CertificateIssuanceReceipt.continuation_status)
CONT_PENDING = "pending"
CONT_RUNNING = "running"
CONT_COMPLETED = "completed"
CONT_FAILED = "failed"
CONT_UNCERTAIN = "uncertain"
CONT_SKIPPED = "skipped"

TERMINAL_CONTINUATION_STATUSES = (CONT_COMPLETED, CONT_FAILED, CONT_UNCERTAIN, CONT_SKIPPED)

DEFAULT_LEASE_SECONDS = 60.0
DEFAULT_RECOVERY_GRACE_SECONDS = 20.0
LEGACY_RECONCILE_FALLBACK_SECONDS = 120
# 1 initial execution + at most 1 automatic recovery when a worker dies before send_started_at.
# Terminal AIServiceError (after PR #107 primary + fallback + single auto-retry) triggers 0 retries.
MAX_CRASH_RECOVERY_ATTEMPTS = 2

LEGACY_CERT_BUTTON_MESSAGE = "Эта кнопка устарела. Напишите ваш ответ в чат, чтобы продолжить диалог."
LEGACY_CERT_TEST_BUTTON_MESSAGE = "Тестовый сценарий после выдачи удалён."
CONTINUATION_FAILED_USER_MESSAGE = (
    "Документ доставлен, но не удалось автоматически продолжить диалог. "
    "Напишите любое сообщение — продолжим с этого места."
)
DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE = (
    "Документ с этими же данными уже был отправлен ранее в этом диалоге. "
    "Если нужен вариант с другими данными (например, другим именем или датой), напишите их — "
    "или напишите, чем ещё я могу помочь."
)
DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE = (
    "Статус предыдущей отправки этого документа не подтверждён — возможно, он уже был доставлен. "
    "Чтобы избежать дубликата, повторная отправка заблокирована. "
    "Проверьте сообщения выше или напишите, если нужна помощь."
)

# Pre-v2 receipts hashed only (media_id, user_id, recipient, date).
_LEGACY_KEY_FIELD_NAMES = frozenset({"recipient", "issue_date"})


@dataclass(frozen=True)
class ReceiptSnapshot:
    id: int
    user_id: int
    topic_id: int
    dialogue_id: int
    issuance_key: str
    status: str
    event_status: str | None
    event_message_id: int | None
    continuation_status: str | None
    continuation_attempts: int
    certificate_message_id: str | None
    deferred_data_json: str | None
    issued_snapshot_json: str | None
    chat_id: int | None
    lease_active: bool = False


@dataclass(frozen=True)
class EventRecordResult:
    recorded: bool
    event_message_id: int | None
    event_text: str | None
    scope_current: bool
    event_names: tuple[str, ...]
    history_persisted: bool
    user_message_persisted: bool = False


@dataclass(frozen=True)
class RollbackReport:
    safe_for_14e6a4f: bool
    applied: bool
    blockers: tuple[str, ...]
    shadows_created: int
    shadows_existing: int
    cert_sent_finalized: int


_DISABLED_FLAG_VALUES = frozenset({"0", "false", "no", "off"})


def is_post_issuance_continuation_enabled() -> bool:
    """Operational env kill-switch for Phase 3 automatic AI continuation.

    When disabled (``POST_ISSUANCE_CONTINUATION_ENABLED=false``), document delivery,
    ``v2:`` receipt deduplication, immutable snapshots, ``system_event`` recording,
    and deferred ``<DATA>`` persistence all remain intact; only the automatic AI
    continuation turn is skipped (``continuation_status='skipped'``).
    """
    raw = os.getenv("POST_ISSUANCE_CONTINUATION_ENABLED")
    if raw is None:
        return True
    return raw.strip().lower() not in _DISABLED_FLAG_VALUES


@dataclass(frozen=True)
class ContinuationClaim:
    receipt_id: int
    user_id: int
    chat_id: int | None
    dialogue_id: int
    topic_id: int | None  # None for main dialogue
    claim_token: str
    event_message_id: int
    event_text: str
    attempts: int


@dataclass(frozen=True)
class PendingReceiptWork:
    receipt_id: int
    user_id: int
    chat_id: int | None
    dialogue_id: int
    topic_id: int | None
    needs_event: bool
    needs_continuation: bool


def _to_receipt_snapshot(
    receipt: CertificateIssuanceReceipt,
    *,
    now: datetime | None = None,
) -> ReceiptSnapshot:
    ref_now = now if now is not None else datetime.utcnow()
    lease_active = bool(receipt.lease_until is not None and receipt.lease_until > ref_now)
    return ReceiptSnapshot(
        id=int(receipt.id),
        user_id=int(receipt.user_id),
        topic_id=int(receipt.topic_id or 0),
        dialogue_id=int(receipt.dialogue_id),
        issuance_key=str(receipt.issuance_key),
        status=str(receipt.status),
        event_status=receipt.event_status,
        event_message_id=receipt.event_message_id,
        continuation_status=receipt.continuation_status,
        continuation_attempts=int(receipt.continuation_attempts or 0),
        certificate_message_id=receipt.certificate_message_id,
        deferred_data_json=receipt.deferred_data_json,
        issued_snapshot_json=receipt.issued_snapshot_json,
        chat_id=receipt.chat_id,
        lease_active=lease_active,
    )


def scope_topic_id(topic_id: int | None) -> int:
    """Convert optional topic_id (None for main dialogue) to receipt column int (0 for main)."""
    return int(topic_id) if topic_id else 0


def message_topic_id(topic_id: int | None) -> int | None:
    """Convert receipt topic_id (0 for main dialogue) to Message/AI topic_id (None for main)."""
    return int(topic_id) if topic_id else None


def make_legacy_issuance_key(media_id: int, user_id: int, recipient: str, date: str | None = None) -> str:
    """Legacy pre-v2 issuance key kept strictly for read-only lookup of pre-deploy receipts."""
    raw = f"{media_id}:{user_id}:{(recipient or '').strip().lower()}:{date or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def make_issuance_key(
    media_id: int,
    user_id: int,
    values: Mapping[str, Any] | None = None,
    date: str | None = None,
) -> str:
    """Build a collision-free v2 issuance key from all rendered template fields."""
    normalized = {
        str(key): str(value).strip().lower()
        for key, value in (values or {}).items()
        if value is not None
    }
    canonical = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    raw = f"v2:{media_id}:{user_id}:{canonical}:{date or ''}"
    return f"{ISSUANCE_KEY_V2_PREFIX}{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:32]}"


def legacy_lookup_key_if_applicable(
    media_id: int,
    user_id: int,
    values: Mapping[str, Any] | None,
    date: str | None = None,
) -> str | None:
    """Return legacy key only when rendered fields fit the exact pre-v2 hash schema.

    Used strictly for read-only migration lookup against pre-deploy rows
    (``issuance_key NOT LIKE 'v2:%'``), never for document classification.
    """
    if not values:
        return None
    keys = {str(k) for k, v in values.items() if v is not None}
    if not keys or not keys.issubset(_LEGACY_KEY_FIELD_NAMES):
        return None
    recipient = str(values.get("recipient") or "")
    return make_legacy_issuance_key(media_id, user_id, recipient, date)


def ordered_snapshot_fields(
    values: Mapping[str, Any] | None,
    field_labels: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Return rendered fields in deterministic template-config order."""
    if not values:
        return []
    labels = field_labels or {}
    seen: set[str] = set()
    ordered: list[dict[str, str]] = []
    for key in labels:
        if key in values and values[key] is not None:
            ordered.append({
                "key": str(key),
                "label": str(labels.get(key) or key),
                "value": str(values[key]),
            })
            seen.add(key)
    for key in sorted(str(k) for k in values if k not in seen):
        val = values.get(key)
        if val is not None:
            ordered.append({
                "key": key,
                "label": str(labels.get(key) or key),
                "value": str(val),
            })
    return ordered


def build_issued_snapshot(
    *,
    media_id: int,
    template_name: str | None,
    config_identity: str | None,
    source_sha256: str | None,
    user_id: int,
    platform: str,
    chat_id: int | None,
    dialogue_id: int,
    topic_id: int | None,
    issue_date: str | None,
    values: Mapping[str, Any] | None,
    field_labels: Mapping[str, str] | None = None,
    assistant_history_text: str | None = None,
    pending_user_text: str | None = None,
    pending_user_ai_context: str | None = None,
    source_event_ids: Sequence[str] | None = None,
    source_db_message_id: int | None = None,
) -> dict[str, Any]:
    """Capture immutable factual issuance metadata before any external delivery call."""
    snapshot: dict[str, Any] = {
        "version": 1,
        "media_id": int(media_id),
        "template_name": str(template_name) if template_name else f"#{media_id}",
        "config_identity": config_identity,
        "source_sha256": source_sha256,
        "user_id": int(user_id),
        "platform": str(platform),
        "chat_id": int(chat_id) if chat_id is not None else None,
        "dialogue_id": int(dialogue_id),
        "topic_id": message_topic_id(topic_id),
        "issue_date": issue_date,
        "fields": ordered_snapshot_fields(values, field_labels),
        "assistant_history_text": assistant_history_text,
        "pending_user_text": pending_user_text,
        "pending_user_ai_context": pending_user_ai_context,
    }
    clean_eids = [str(eid) for eid in (source_event_ids or ()) if eid]
    if clean_eids:
        snapshot["source_event_ids"] = list(dict.fromkeys(clean_eids))
    if source_db_message_id is not None:
        snapshot["source_db_message_id"] = int(source_db_message_id)
    return snapshot


def is_same_source_event(
    snapshot_json: str | None,
    *,
    event_ids: Sequence[str] | None = None,
    db_message_id: int | None = None,
) -> bool:
    """Return True if the current incoming turn replays the exact source event stored on a receipt."""
    snapshot = deserialize_issued_snapshot(snapshot_json)
    if not snapshot:
        return False
    cur_eids = [str(eid) for eid in (event_ids or ()) if eid]
    rec_eids = snapshot.get("source_event_ids")
    if cur_eids and isinstance(rec_eids, list) and rec_eids:
        rec_set = {str(eid) for eid in rec_eids if eid}
        if rec_set and all(eid in rec_set for eid in cur_eids):
            return True
    rec_db_id = snapshot.get("source_db_message_id")
    if db_message_id is not None and rec_db_id is not None:
        try:
            if int(db_message_id) == int(rec_db_id):
                return True
        except (TypeError, ValueError):
            pass
    return False


def classify_existing_receipt_reply(
    receipt: ReceiptSnapshot,
    *,
    is_hidden_turn: bool,
    same_source_event: bool,
    event_record_failed: bool = False,
    scope_ok: bool = True,
) -> str | None:
    """Decide whether a suppressed repeat RENDER_IMG_MEDIA requires a user-facing reply.

    Returns ``None`` for hidden kickoffs, exact replays of the triggering event, stale
    scopes, or actively leased concurrent deliveries; otherwise returns one of
    ``'already_sent'``, ``'pending_continuation'``, or ``'uncertain'``.
    """
    if is_hidden_turn or same_source_event or not scope_ok:
        return None
    if receipt.status == STATUS_COMPLETED:
        return "already_sent"
    if receipt.status == STATUS_CERT_SENT:
        if event_record_failed:
            return "pending_continuation"
        if receipt.continuation_status == CONT_RUNNING and receipt.lease_active:
            return None
        return "already_sent"
    if receipt.status == STATUS_SENDING and receipt.lease_active:
        return None
    return "uncertain"


def serialize_issued_snapshot(snapshot: Mapping[str, Any] | None) -> str | None:
    if not snapshot:
        return None
    return json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))


def deserialize_issued_snapshot(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except Exception as exc:
        log.warning("Failed to deserialize issued_snapshot_json: %s", exc)
        return None
    return parsed if isinstance(parsed, dict) else None


def serialize_service_blocks(blocks: list[Any] | None) -> str | None:
    if not blocks:
        return None
    data = [
        {
            "current_state": getattr(b, "current_state", {}),
            "events": getattr(b, "events", []),
            "metadata": getattr(b, "metadata", {}),
            "save_mode": getattr(b, "save_mode", "merge"),
            "raw_json": getattr(b, "raw_json", "{}"),
            "legacy": getattr(b, "legacy", False),
        }
        for b in blocks
    ]
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def deserialize_service_blocks(raw: str | None) -> list[Any]:
    if not raw:
        return []
    from user_metadata import ServiceDataBlock

    try:
        items = json.loads(raw)
        if not isinstance(items, list):
            return []
        return [
            ServiceDataBlock(
                current_state=dict(item.get("current_state") or {}),
                events=list(item.get("events") or []),
                metadata=dict(item.get("metadata") or {}),
                save_mode=str(item.get("save_mode") or "merge"),
                raw_json=str(item.get("raw_json") or "{}"),
                legacy=bool(item.get("legacy", False)),
            )
            for item in items
            if isinstance(item, dict)
        ]
    except Exception as exc:
        log.warning("Failed to deserialize service blocks: %s", exc)
        return []


def _platform_filter(platform: str | None):
    if platform == "max":
        return CertificateIssuanceReceipt.user_id >= MAX_ID_OFFSET
    if platform == "telegram":
        return CertificateIssuanceReceipt.user_id < MAX_ID_OFFSET
    return None


def _build_event_text_for_receipt(receipt_id: int, snapshot: Mapping[str, Any] | None) -> str:
    if snapshot:
        return build_media_template_issued_system_message(
            snapshot.get("template_name"),
            snapshot.get("fields"),
        )
    return f"[СИСТЕМНОЕ СООБЩЕНИЕ: Выдан документ по шаблону (историческая запись #{receipt_id})]"


def _extract_source_event_identity(
    snapshot_json: str | None,
    *,
    source_event_ids: Sequence[str] | None = None,
    source_db_message_id: int | None = None,
) -> tuple[tuple[str, ...], int | None]:
    """Resolve canonical source event identifiers from explicit args or snapshot JSON."""
    eids = tuple(str(eid) for eid in (source_event_ids or ()) if eid)
    db_id: Any = source_db_message_id
    if (not eids or db_id is None) and snapshot_json:
        snap = deserialize_issued_snapshot(snapshot_json)
        if snap:
            if not eids and isinstance(snap.get("source_event_ids"), list):
                eids = tuple(str(eid) for eid in snap["source_event_ids"] if eid)
            if db_id is None and snap.get("source_db_message_id") is not None:
                db_id = snap.get("source_db_message_id")
    norm_db_id: int | None = None
    if db_id is not None:
        try:
            norm_db_id = int(db_id)
        except (TypeError, ValueError):
            norm_db_id = None
    return eids, norm_db_id


async def _find_source_event_receipt_ids(
    session: AsyncSession,
    *,
    user_id: int,
    event_ids: Sequence[str],
    db_message_id: int | None,
    only_non_claimable: bool = False,
) -> tuple[int | None, int | None]:
    """Return ``(non_claimable_id, claimable_id)`` for the newest receipts matching a source event."""
    if not event_ids and db_message_id is None:
        return None, None
    conds = [
        CertificateIssuanceReceipt.user_id == user_id,
        CertificateIssuanceReceipt.issued_snapshot_json.is_not(None),
    ]
    if only_non_claimable:
        conds.append(CertificateIssuanceReceipt.status.notin_(CLAIMABLE_SEND_STATUSES))
    rows = (
        await session.execute(
            select(
                CertificateIssuanceReceipt.id,
                CertificateIssuanceReceipt.status,
                CertificateIssuanceReceipt.issued_snapshot_json,
            )
            .where(*conds)
            .order_by(CertificateIssuanceReceipt.id.desc())
        )
    ).all()
    claimable_id: int | None = None
    for rid, status, snap_json in rows:
        if not is_same_source_event(snap_json, event_ids=event_ids, db_message_id=db_message_id):
            continue
        if status not in CLAIMABLE_SEND_STATUSES:
            return int(rid), claimable_id
        if claimable_id is None:
            claimable_id = int(rid)
    return None, claimable_id


async def find_non_claimable_receipt_by_source_event(
    session_maker: Any,
    *,
    user_id: int,
    source_event_ids: Sequence[str] | None = None,
    source_db_message_id: int | None = None,
) -> ReceiptSnapshot | None:
    """Return the newest non-claimable receipt triggered by the exact same source event, if any."""
    eids, db_id = _extract_source_event_identity(
        None,
        source_event_ids=source_event_ids,
        source_db_message_id=source_db_message_id,
    )
    if not eids and db_id is None:
        return None
    async with session_maker() as session:
        non_claimable_id, _ = await _find_source_event_receipt_ids(
            session,
            user_id=user_id,
            event_ids=eids,
            db_message_id=db_id,
            only_non_claimable=True,
        )
        if non_claimable_id is None:
            return None
        row = await session.get(CertificateIssuanceReceipt, non_claimable_id)
        if row is None:
            return None
        return _to_receipt_snapshot(row, now=datetime.utcnow())


async def get_or_create_receipt(
    session_maker: Any,
    *,
    user_id: int,
    topic_id: int | None,
    dialogue_id: int,
    issuance_key: str,
    legacy_issuance_key: str | None = None,
    chat_id: int | None = None,
    deferred_data_json: str | None = None,
    issued_snapshot_json: str | None = None,
    source_event_ids: Sequence[str] | None = None,
    source_db_message_id: int | None = None,
) -> tuple[ReceiptSnapshot, bool]:
    """Find or create a durable receipt without prematurely altering in-flight statuses.

    Lookup priority (all serialized inside ``run_user_transaction``):
    1. Existing non-claimable receipt for the exact same source event (regardless of
       date rollover, altered AI parameters, template, or topic/dialogue change).
    2. Existing receipt matching ``(user_id, topic_id, dialogue_id, issuance_key)``
       or read-only ``legacy_issuance_key``.
    3. Existing claimable receipt (``started`` / ``failed_before_send``) for the exact
       same source event, so concurrent attempts serialize and retries reuse one row.
    """
    from event_service import run_user_transaction

    norm_topic = scope_topic_id(topic_id)
    cur_eids, cur_db_id = _extract_source_event_identity(
        issued_snapshot_json,
        source_event_ids=source_event_ids,
        source_db_message_id=source_db_message_id,
    )

    async def _find_existing(session: AsyncSession) -> tuple[CertificateIssuanceReceipt | None, bool]:
        non_claimable_id, claimable_id = await _find_source_event_receipt_ids(
            session,
            user_id=user_id,
            event_ids=cur_eids,
            db_message_id=cur_db_id,
        )
        if non_claimable_id is not None:
            matched = await session.get(CertificateIssuanceReceipt, non_claimable_id)
            if matched is not None:
                return matched, True

        existing = await session.scalar(
            select(CertificateIssuanceReceipt).where(
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.topic_id == norm_topic,
                CertificateIssuanceReceipt.dialogue_id == dialogue_id,
                CertificateIssuanceReceipt.issuance_key == issuance_key,
            )
        )
        if existing is not None:
            return existing, False
        if legacy_issuance_key and legacy_issuance_key != issuance_key:
            legacy = await session.scalar(
                select(CertificateIssuanceReceipt).where(
                    CertificateIssuanceReceipt.user_id == user_id,
                    CertificateIssuanceReceipt.topic_id == norm_topic,
                    CertificateIssuanceReceipt.dialogue_id == dialogue_id,
                    CertificateIssuanceReceipt.issuance_key == legacy_issuance_key,
                    ~CertificateIssuanceReceipt.issuance_key.startswith(ISSUANCE_KEY_V2_PREFIX),
                )
            )
            if legacy is not None:
                return legacy, False

        if claimable_id is not None:
            claimable = await session.get(CertificateIssuanceReceipt, claimable_id)
            if claimable is not None:
                return claimable, True
        return None, False

    async def _op(session: AsyncSession, _user: User) -> tuple[ReceiptSnapshot, bool]:
        now = datetime.utcnow()
        existing, matched_by_source_event = await _find_existing(session)
        if existing is not None:
            if existing.status in CLAIMABLE_SEND_STATUSES:
                if chat_id is not None:
                    existing.chat_id = chat_id
                key_changed = (
                    int(existing.topic_id),
                    int(existing.dialogue_id),
                    str(existing.issuance_key),
                ) != (norm_topic, dialogue_id, issuance_key)
                if not (matched_by_source_event and key_changed):
                    existing.deferred_data_json = deferred_data_json
                    if issued_snapshot_json is not None:
                        existing.issued_snapshot_json = issued_snapshot_json
                existing.updated_at = now
                await session.flush()
            elif existing.chat_id is None and chat_id is not None:
                existing.chat_id = chat_id
                await session.flush()
            return _to_receipt_snapshot(existing, now=now), False

        receipt = CertificateIssuanceReceipt(
            user_id=user_id,
            topic_id=norm_topic,
            dialogue_id=dialogue_id,
            issuance_key=issuance_key,
            status=STATUS_STARTED,
            chat_id=chat_id,
            deferred_data_json=deferred_data_json,
            issued_snapshot_json=issued_snapshot_json,
            created_at=now,
            updated_at=now,
        )
        session.add(receipt)
        await session.flush()
        return _to_receipt_snapshot(receipt, now=now), True

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except IntegrityError:
        async with session_maker() as session:
            existing, _ = await _find_existing(session)
            if existing is not None:
                return _to_receipt_snapshot(existing, now=datetime.utcnow()), False
            raise


_UNSET = object()


async def claim_receipt_for_sending(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
    chat_id: int | None = None,
    deferred_data_json: str | None | object = _UNSET,
    issued_snapshot_json: str | None | object = _UNSET,
    issuance_key: str | None = None,
    legacy_issuance_key: str | None = None,
    topic_id: int | None | object = _UNSET,
    dialogue_id: int | None | object = _UNSET,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
) -> str | None:
    """Atomically claim ``started`` or ``failed_before_send`` receipt with a fenced lease.

    Never claims legacy ``failed``, ``sending_cert``, ``uncertain``, ``cert_sent``, or ``completed``.
    When optional ``issuance_key`` / ``topic_id`` / ``dialogue_id`` are supplied (e.g. retrying a
    ``failed_before_send`` source event after a date rollover or altered AI fields), updates them
    atomically alongside ``issued_snapshot_json`` after verifying no conflicting receipt exists.
    """
    from event_service import run_user_transaction

    token = uuid.uuid4().hex
    base_values: dict[str, Any] = {
        "status": STATUS_SENDING,
        "claim_token": token,
        "error_details": None,
    }
    if chat_id is not None:
        base_values["chat_id"] = chat_id
    if deferred_data_json is not _UNSET:
        base_values["deferred_data_json"] = deferred_data_json
    if issued_snapshot_json is not _UNSET:
        base_values["issued_snapshot_json"] = issued_snapshot_json

    async def _op(session: AsyncSession, _user: User) -> str | None:
        now = datetime.utcnow()
        op_values = {
            **base_values,
            "lease_until": now + timedelta(seconds=lease_seconds),
            "send_started_at": now,
            "updated_at": now,
        }
        if issuance_key is not None or topic_id is not _UNSET or dialogue_id is not _UNSET:
            current = await session.get(CertificateIssuanceReceipt, receipt_id)
            if current is None or int(current.user_id) != int(user_id) or current.status not in CLAIMABLE_SEND_STATUSES:
                return None
            target_topic = scope_topic_id(topic_id) if topic_id is not _UNSET else int(current.topic_id)
            target_dialogue = int(dialogue_id) if dialogue_id is not _UNSET else int(current.dialogue_id)
            target_key = str(issuance_key) if issuance_key is not None else str(current.issuance_key)
            if (target_topic, target_dialogue, target_key) != (
                int(current.topic_id),
                int(current.dialogue_id),
                str(current.issuance_key),
            ):
                conflict = await session.scalar(
                    select(CertificateIssuanceReceipt.id).where(
                        CertificateIssuanceReceipt.user_id == user_id,
                        CertificateIssuanceReceipt.topic_id == target_topic,
                        CertificateIssuanceReceipt.dialogue_id == target_dialogue,
                        CertificateIssuanceReceipt.issuance_key == target_key,
                        CertificateIssuanceReceipt.id != receipt_id,
                    )
                )
                if conflict is not None:
                    return None
                if legacy_issuance_key and legacy_issuance_key != target_key:
                    legacy_conflict = await session.scalar(
                        select(CertificateIssuanceReceipt.id).where(
                            CertificateIssuanceReceipt.user_id == user_id,
                            CertificateIssuanceReceipt.topic_id == target_topic,
                            CertificateIssuanceReceipt.dialogue_id == target_dialogue,
                            CertificateIssuanceReceipt.issuance_key == legacy_issuance_key,
                            ~CertificateIssuanceReceipt.issuance_key.startswith(ISSUANCE_KEY_V2_PREFIX),
                            CertificateIssuanceReceipt.id != receipt_id,
                        )
                    )
                    if legacy_conflict is not None:
                        return None
                op_values["topic_id"] = target_topic
                op_values["dialogue_id"] = target_dialogue
                op_values["issuance_key"] = target_key
        if issued_snapshot_json is not _UNSET and isinstance(issued_snapshot_json, str):
            claim_eids, claim_db_id = _extract_source_event_identity(issued_snapshot_json)
            if claim_eids or claim_db_id is not None:
                other_nc_id, _ = await _find_source_event_receipt_ids(
                    session,
                    user_id=user_id,
                    event_ids=claim_eids,
                    db_message_id=claim_db_id,
                    only_non_claimable=True,
                )
                if other_nc_id is not None and other_nc_id != int(receipt_id):
                    return None
        res = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.status.in_(CLAIMABLE_SEND_STATUSES),
            )
            .values(**op_values)
        )
        return token if (getattr(res, "rowcount", 0) or 0) > 0 else None

    return await run_user_transaction(session_maker, user_id, _op)


async def mark_receipt_failed_before_send(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
    claim_token: str | None,
    error: str,
) -> bool:
    """Record proven non-delivery before external send or rejected deterministically by API."""
    from event_service import run_user_transaction

    now = datetime.utcnow()

    async def _op(session: AsyncSession, _user: User) -> bool:
        if claim_token is not None:
            cond = (
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.status == STATUS_SENDING,
                CertificateIssuanceReceipt.claim_token == claim_token,
            )
        else:
            cond = (
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.status == STATUS_STARTED,
            )
        res = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(*cond)
            .values(
                status=STATUS_FAILED_BEFORE_SEND,
                claim_token=None,
                lease_until=None,
                send_started_at=None,
                error_details=str(error)[:1000],
                updated_at=now,
            )
        )
        return (getattr(res, "rowcount", 0) or 0) > 0

    return await run_user_transaction(session_maker, user_id, _op)


async def mark_receipt_delivery_uncertain(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
    claim_token: str,
    error: str,
) -> bool:
    """Mark document delivery itself as uncertain (fenced by claim_token)."""
    from event_service import run_user_transaction

    now = datetime.utcnow()

    async def _op(session: AsyncSession, _user: User) -> bool:
        res = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.status == STATUS_SENDING,
                CertificateIssuanceReceipt.claim_token == claim_token,
            )
            .values(
                status=STATUS_UNCERTAIN,
                claim_token=None,
                lease_until=None,
                error_details=str(error)[:1000],
                updated_at=now,
            )
        )
        return (getattr(res, "rowcount", 0) or 0) > 0

    return await run_user_transaction(session_maker, user_id, _op)


async def mark_receipt_cert_sent(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
    claim_token: str,
    message_id: str | None = None,
    chat_id: int | None = None,
) -> bool:
    """Persist external API confirmation of document delivery (Phase 1 -> cert_sent).

    Fenced by ``claim_token`` on ``sending_cert``. Also upgrades an ``uncertain`` row
    with no ``certificate_message_id`` when the external API returns a confirmed message_id
    after a lease expired mid-request (since ``uncertain`` is never re-sent).
    """
    from event_service import run_user_transaction

    now = datetime.utcnow()
    clean_msg_id = str(message_id)[:64] if message_id is not None and str(message_id).strip() else None

    values: dict[str, Any] = {
        "status": STATUS_CERT_SENT,
        "event_status": EVENT_PENDING,
        "continuation_status": CONT_PENDING,
        "certificate_message_id": clean_msg_id,
        "claim_token": None,
        "lease_until": None,
        "send_started_at": None,
        "error_details": None,
        "updated_at": now,
    }
    if chat_id is not None:
        values["chat_id"] = chat_id

    async def _op(session: AsyncSession, _user: User) -> bool:
        if clean_msg_id is not None:
            ownership = or_(
                (CertificateIssuanceReceipt.status == STATUS_SENDING)
                & (CertificateIssuanceReceipt.claim_token == claim_token),
                (CertificateIssuanceReceipt.status == STATUS_UNCERTAIN)
                & (CertificateIssuanceReceipt.certificate_message_id.is_(None)),
            )
        else:
            ownership = (CertificateIssuanceReceipt.status == STATUS_SENDING) & (
                CertificateIssuanceReceipt.claim_token == claim_token
            )
        res = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.user_id == user_id,
                ownership,
            )
            .values(**values)
        )
        return (getattr(res, "rowcount", 0) or 0) > 0

    return await run_user_transaction(session_maker, user_id, _op)


async def record_issuance_event_and_data(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
) -> EventRecordResult:
    """Atomically record ordered history messages, neutral system_event, and deferred <DATA>.

    Reads strictly from ``issued_snapshot_json`` and ``deferred_data_json`` persisted on the
    receipt, so recovery does not depend on re-rendering or current template configuration.
    Does not inject synthetic ``User.metadata_json`` entries or synthetic ``AutomationEvent``s,
    and never overrides ``current_step``.
    """
    from automation_engine import apply_service_data_blocks
    from event_service import run_user_transaction

    now = datetime.utcnow()

    async def _op(session: AsyncSession, user: User) -> EventRecordResult:
        receipt = await session.get(CertificateIssuanceReceipt, receipt_id)
        if receipt is None or receipt.user_id != user_id:
            return EventRecordResult(False, None, None, False, (), False)

        msg_topic = message_topic_id(receipt.topic_id)
        current_scope = (
            user.current_dialogue_id == receipt.dialogue_id and user.current_topic_id == msg_topic
        )
        snapshot = deserialize_issued_snapshot(receipt.issued_snapshot_json)

        if receipt.event_status == EVENT_RECORDED and receipt.event_message_id is not None:
            event_msg = await session.get(Message, receipt.event_message_id)
            event_text = (
                event_msg.content if event_msg and event_msg.content else _build_event_text_for_receipt(receipt.id, snapshot)
            )
            return EventRecordResult(True, receipt.event_message_id, event_text, current_scope, (), True)

        if receipt.status not in (STATUS_CERT_SENT, STATUS_COMPLETED):
            return EventRecordResult(False, None, None, current_scope, (), False)

        event_text = _build_event_text_for_receipt(receipt.id, snapshot)
        history_persisted = False
        user_message_persisted = False

        if receipt.event_message_id is None:
            if snapshot:
                pending_user_text = snapshot.get("pending_user_text")
                if pending_user_text is not None:
                    session.add(
                        Message(
                            user_id=user_id,
                            dialogue_id=receipt.dialogue_id,
                            topic_id=msg_topic,
                            role="user",
                            content=str(pending_user_text),
                            ai_context_content=snapshot.get("pending_user_ai_context"),
                            timestamp=now,
                        )
                    )
                    await session.flush()
                    history_persisted = True
                    user_message_persisted = True

                assistant_text = snapshot.get("assistant_history_text")
                if assistant_text is not None:
                    session.add(
                        Message(
                            user_id=user_id,
                            dialogue_id=receipt.dialogue_id,
                            topic_id=msg_topic,
                            role="assistant",
                            content=str(assistant_text),
                            timestamp=now,
                        )
                    )
                    await session.flush()
                    history_persisted = True

            event_msg = await record_system_event(
                session,
                user_id=user_id,
                dialogue_id=receipt.dialogue_id,
                topic_id=msg_topic,
                text=event_text,
            )
            event_msg_id = int(event_msg.id)
        else:
            event_msg_id = int(receipt.event_message_id)

        event_names: tuple[str, ...] = ()
        blocks = deserialize_service_blocks(receipt.deferred_data_json)
        if blocks:
            apply_res = await apply_service_data_blocks(
                session,
                user=user,
                dialogue_id=receipt.dialogue_id,
                topic_id=msg_topic,
                blocks=blocks,
            )
            event_names = tuple(apply_res.event_names)
        receipt.deferred_data_json = None

        receipt.event_status = EVENT_RECORDED
        receipt.event_message_id = event_msg_id
        receipt.event_recorded_at = now
        receipt.updated_at = now
        if receipt.continuation_status is None:
            receipt.continuation_status = CONT_PENDING

        if receipt.continuation_status == CONT_PENDING and receipt.status == STATUS_CERT_SENT:
            if not current_scope:
                receipt.continuation_status = CONT_SKIPPED
                receipt.continuation_error = "skipped_scope_changed"
                receipt.status = STATUS_COMPLETED
                receipt.completed_at = now
            elif not is_post_issuance_continuation_enabled():
                receipt.continuation_status = CONT_SKIPPED
                receipt.continuation_error = "disabled_by_config"
                receipt.status = STATUS_COMPLETED
                receipt.completed_at = now

        await session.flush()
        return EventRecordResult(
            True,
            event_msg_id,
            event_text,
            current_scope,
            event_names,
            history_persisted,
            user_message_persisted=user_message_persisted,
        )

    return await run_user_transaction(session_maker, user_id, _op)


async def flush_legacy_deferred_data_if_any(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
) -> tuple[str, ...]:
    """Idempotently persist leftover deferred <DATA> on an already-completed receipt."""
    from automation_engine import apply_service_data_blocks
    from event_service import run_user_transaction

    async def _op(session: AsyncSession, user: User) -> tuple[str, ...]:
        receipt = await session.get(CertificateIssuanceReceipt, receipt_id)
        if receipt is None or receipt.user_id != user_id or not receipt.deferred_data_json:
            return ()
        if receipt.status not in (STATUS_CERT_SENT, STATUS_COMPLETED):
            return ()
        blocks = deserialize_service_blocks(receipt.deferred_data_json)
        event_names: tuple[str, ...] = ()
        if blocks:
            res = await apply_service_data_blocks(
                session,
                user=user,
                dialogue_id=receipt.dialogue_id,
                topic_id=message_topic_id(receipt.topic_id),
                blocks=blocks,
            )
            event_names = tuple(res.event_names)
        receipt.deferred_data_json = None
        receipt.updated_at = datetime.utcnow()
        await session.flush()
        return event_names

    return await run_user_transaction(session_maker, user_id, _op)


async def _has_newer_dialogue_message(
    session: AsyncSession,
    *,
    user_id: int,
    dialogue_id: int,
    topic_id: int | None,
    after_message_id: int,
) -> bool:
    topic_cond = Message.topic_id == topic_id if topic_id is not None else Message.topic_id.is_(None)
    existing_id = await session.scalar(
        select(Message.id)
        .where(
            Message.user_id == user_id,
            Message.dialogue_id == dialogue_id,
            topic_cond,
            Message.role.in_(("user", "assistant")),
            Message.id > after_message_id,
        )
        .limit(1)
    )
    return existing_id is not None


async def claim_receipt_for_continuation(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
    max_attempts: int = MAX_CRASH_RECOVERY_ATTEMPTS,
) -> ContinuationClaim | None:
    """Atomically claim Phase 3 continuation with a fenced lease."""
    from event_service import run_user_transaction

    now = datetime.utcnow()
    token = uuid.uuid4().hex
    lease_until = now + timedelta(seconds=lease_seconds)

    async def _op(session: AsyncSession, user: User) -> ContinuationClaim | None:
        receipt = await session.get(CertificateIssuanceReceipt, receipt_id)
        if receipt is None or receipt.user_id != user_id:
            return None
        if (
            receipt.status != STATUS_CERT_SENT
            or receipt.event_status != EVENT_RECORDED
            or receipt.continuation_status != CONT_PENDING
            or receipt.event_message_id is None
        ):
            return None

        if not is_post_issuance_continuation_enabled():
            receipt.continuation_status = CONT_SKIPPED
            receipt.continuation_error = "disabled_by_config"
            receipt.status = STATUS_COMPLETED
            receipt.completed_at = now
            receipt.updated_at = now
            await session.flush()
            return None

        msg_topic = message_topic_id(receipt.topic_id)
        if user.current_dialogue_id != receipt.dialogue_id or user.current_topic_id != msg_topic:
            receipt.continuation_status = CONT_SKIPPED
            receipt.continuation_error = "skipped_scope_changed"
            receipt.status = STATUS_COMPLETED
            receipt.completed_at = now
            receipt.updated_at = now
            await session.flush()
            return None

        if await _has_newer_dialogue_message(
            session,
            user_id=user_id,
            dialogue_id=receipt.dialogue_id,
            topic_id=msg_topic,
            after_message_id=int(receipt.event_message_id),
        ):
            receipt.continuation_status = CONT_SKIPPED
            receipt.continuation_error = "superseded_by_newer_message"
            receipt.status = STATUS_COMPLETED
            receipt.completed_at = now
            receipt.updated_at = now
            await session.flush()
            return None

        attempts_before = int(receipt.continuation_attempts or 0)
        if attempts_before >= max_attempts:
            receipt.continuation_status = CONT_UNCERTAIN
            receipt.continuation_error = "continuation_attempt_limit_reached"
            receipt.status = STATUS_COMPLETED
            receipt.completed_at = now
            receipt.updated_at = now
            await session.flush()
            return None

        event_msg = await session.get(Message, int(receipt.event_message_id))
        if event_msg and event_msg.content:
            event_text = str(event_msg.content)
        else:
            event_text = _build_event_text_for_receipt(
                receipt.id, deserialize_issued_snapshot(receipt.issued_snapshot_json)
            )

        res = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.status == STATUS_CERT_SENT,
                CertificateIssuanceReceipt.event_status == EVENT_RECORDED,
                CertificateIssuanceReceipt.continuation_status == CONT_PENDING,
                CertificateIssuanceReceipt.continuation_attempts < max_attempts,
            )
            .values(
                continuation_status=CONT_RUNNING,
                claim_token=token,
                lease_until=lease_until,
                send_started_at=None,
                continuation_attempts=attempts_before + 1,
                updated_at=now,
            )
        )
        if (getattr(res, "rowcount", 0) or 0) <= 0:
            return None

        return ContinuationClaim(
            receipt_id=int(receipt.id),
            user_id=user_id,
            chat_id=receipt.chat_id,
            dialogue_id=int(receipt.dialogue_id),
            topic_id=msg_topic,
            claim_token=token,
            event_message_id=int(receipt.event_message_id),
            event_text=event_text,
            attempts=attempts_before + 1,
        )

    return await run_user_transaction(session_maker, user_id, _op)


async def renew_receipt_lease(
    session_maker: Any,
    receipt_id: int,
    *,
    claim_token: str,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
) -> bool:
    """Extend an active lease only if the caller still owns the unexpired claim_token."""
    now = datetime.utcnow()
    new_lease = now + timedelta(seconds=lease_seconds)
    async with session_maker() as session:
        res = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.claim_token == claim_token,
                CertificateIssuanceReceipt.lease_until > now,
            )
            .values(lease_until=new_lease, updated_at=now)
        )
        await session.commit()
        return (getattr(res, "rowcount", 0) or 0) > 0


@asynccontextmanager
async def receipt_lease_heartbeat(
    session_maker: Any,
    receipt_id: int,
    claim_token: str,
    *,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
):
    """Keep a claimed receipt lease alive while the owning coroutine is actively running."""
    lease_lost = asyncio.Event()
    interval = max(0.05, float(lease_seconds) / 3.0)

    async def _beat() -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                ok = await renew_receipt_lease(
                    session_maker,
                    receipt_id,
                    claim_token=claim_token,
                    lease_seconds=lease_seconds,
                )
                if not ok:
                    lease_lost.set()
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("Receipt lease heartbeat error receipt_id=%s: %s", receipt_id, exc)

    task = asyncio.create_task(_beat())
    try:
        yield lease_lost
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def mark_continuation_send_started(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
    claim_token: str,
    deferred_service_blocks: Any = None,
    service_scope: tuple[int | None, int | None] | None = None,
    check_current_scope: bool = False,
    event_names_out: list[str] | None = None,
    reason_out: list[str] | None = None,
) -> bool:
    """Fenced gate called immediately before any irreversible continuation side effect.

    Atomically sets ``send_started_at`` (at most once per receipt while ``claim_token``
    and ``lease_until`` remain valid), optionally verifies the user's current scope,
    and applies any deferred ``<DATA>`` blocks inside the same ``run_user_transaction``.
    """
    from automation_engine import apply_service_data_blocks
    from event_service import run_user_transaction

    async def _op(session: AsyncSession, user: User) -> bool:
        # Capture UTC clock *inside* the locked transaction (after waiting on row/user locks)
        # so a lease that expired while waiting cannot pass the gate.
        now = datetime.utcnow()
        receipt = await session.get(CertificateIssuanceReceipt, receipt_id)
        if (
            receipt is None
            or receipt.user_id != user_id
            or receipt.status != STATUS_CERT_SENT
            or receipt.continuation_status != CONT_RUNNING
            or receipt.claim_token != claim_token
            or receipt.send_started_at is not None
            or (receipt.lease_until is not None and receipt.lease_until <= now)
        ):
            if reason_out is not None:
                reason_out.append("lease_lost")
            return False

        msg_topic = message_topic_id(receipt.topic_id)
        if check_current_scope and (
            user.current_dialogue_id != receipt.dialogue_id or user.current_topic_id != msg_topic
        ):
            if reason_out is not None:
                reason_out.append("scope_changed")
            return False

        res = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.status == STATUS_CERT_SENT,
                CertificateIssuanceReceipt.continuation_status == CONT_RUNNING,
                CertificateIssuanceReceipt.claim_token == claim_token,
                CertificateIssuanceReceipt.send_started_at.is_(None),
                or_(
                    CertificateIssuanceReceipt.lease_until.is_(None),
                    CertificateIssuanceReceipt.lease_until > now,
                ),
            )
            .values(send_started_at=now, updated_at=now)
        )
        if (getattr(res, "rowcount", 0) or 0) <= 0:
            if reason_out is not None:
                reason_out.append("lease_lost")
            return False

        if deferred_service_blocks:
            eff_dialogue_id = (
                service_scope[0]
                if service_scope is not None and service_scope[0] is not None
                else receipt.dialogue_id
            )
            eff_topic_id = service_scope[1] if service_scope is not None else msg_topic
            apply_res = await apply_service_data_blocks(
                session,
                user=user,
                dialogue_id=eff_dialogue_id,
                topic_id=eff_topic_id,
                blocks=list(deferred_service_blocks),
            )
            if event_names_out is not None:
                event_names_out.extend(apply_res.event_names)
        return True

    return await run_user_transaction(session_maker, user_id, _op)


async def commit_scoped_service_data_blocks(
    session_maker: Any,
    *,
    user_id: int,
    dialogue_id: int | None,
    topic_id: int | None,
    deferred_service_blocks: Any = None,
    service_scope: tuple[int | None, int | None] | None = None,
    event_names_out: list[str] | None = None,
    reason_out: list[str] | None = None,
) -> bool:
    """Atomically verify current user scope and apply deferred ``<DATA>`` blocks for a reply turn."""
    from automation_engine import apply_service_data_blocks
    from event_service import run_user_transaction

    async def _op(session: AsyncSession, user: User) -> bool:
        if user.current_dialogue_id != dialogue_id or user.current_topic_id != topic_id:
            if reason_out is not None:
                reason_out.append("scope_changed")
            return False
        if deferred_service_blocks:
            eff_dialogue_id = (
                service_scope[0]
                if service_scope is not None and service_scope[0] is not None
                else dialogue_id
            )
            eff_topic_id = service_scope[1] if service_scope is not None else topic_id
            apply_res = await apply_service_data_blocks(
                session,
                user=user,
                dialogue_id=eff_dialogue_id,
                topic_id=eff_topic_id,
                blocks=list(deferred_service_blocks),
            )
            if event_names_out is not None:
                event_names_out.extend(apply_res.event_names)
        return True

    return await run_user_transaction(session_maker, user_id, _op)


async def finalize_receipt_continuation(
    session_maker: Any,
    receipt_id: int,
    *,
    user_id: int,
    claim_token: str,
    continuation_status: str,
    message_id: str | None = None,
    error: str | None = None,
    in_tx_hook: Any = None,
) -> bool:
    """Fenced transition of a running continuation into a terminal Phase 3 outcome.

    Sets ``status='completed'`` because Phase 1 document delivery is already confirmed;
    ``continuation_status`` preserves the exact continuation outcome separately from
    document delivery uncertainty. If ``in_tx_hook(session, user)`` is provided, it runs
    atomically inside the exact same ``run_user_transaction`` when finalization succeeds.
    """
    if continuation_status not in TERMINAL_CONTINUATION_STATUSES:
        raise ValueError(f"Unsupported terminal continuation_status: {continuation_status}")

    from event_service import run_user_transaction

    now = datetime.utcnow()
    clean_msg_id = str(message_id)[:64] if message_id is not None and str(message_id).strip() else None
    clean_err = str(error)[:1000] if error else None

    async def _op(session: AsyncSession, _user: User) -> bool:
        res = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                CertificateIssuanceReceipt.id == receipt_id,
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.claim_token == claim_token,
                CertificateIssuanceReceipt.continuation_status == CONT_RUNNING,
            )
            .values(
                continuation_status=continuation_status,
                continuation_message_id=clean_msg_id,
                continuation_error=clean_err,
                status=STATUS_COMPLETED,
                completed_at=now,
                claim_token=None,
                lease_until=None,
                updated_at=now,
            )
        )
        finalized = (getattr(res, "rowcount", 0) or 0) > 0
        if finalized and in_tx_hook is not None:
            await in_tx_hook(session, _user)
        return finalized

    return await run_user_transaction(session_maker, user_id, _op)


async def settle_pending_receipts_on_user_message(
    session_maker: Any,
    *,
    user_id: int,
    dialogue_id: int,
    topic_id: int | None,
) -> tuple[str, ...]:
    """Ensure pending events/DATA are recorded and supersede unstarted continuations.

    Called before a real incoming user message runs AI, so the user's own turn sees the
    confirmed issuance event without triggering a duplicate back-to-back AI reply.
    """
    from event_service import run_user_transaction

    norm_topic = scope_topic_id(topic_id)
    async with session_maker() as session:
        stmt = (
            select(CertificateIssuanceReceipt.id)
            .where(
                CertificateIssuanceReceipt.user_id == user_id,
                CertificateIssuanceReceipt.dialogue_id == dialogue_id,
                CertificateIssuanceReceipt.topic_id == norm_topic,
                CertificateIssuanceReceipt.status == STATUS_CERT_SENT,
                or_(
                    CertificateIssuanceReceipt.event_status.is_(None),
                    CertificateIssuanceReceipt.event_status == EVENT_PENDING,
                    CertificateIssuanceReceipt.continuation_status.is_(None),
                    CertificateIssuanceReceipt.continuation_status == CONT_PENDING,
                ),
            )
            .order_by(CertificateIssuanceReceipt.id.asc())
        )
        try:
            receipt_ids = list((await session.scalars(stmt)).all())
        except Exception:
            return ()

    all_events: list[str] = []
    for rid in receipt_ids:
        ev_res = await record_issuance_event_and_data(session_maker, int(rid), user_id=user_id)
        all_events.extend(ev_res.event_names)
        now = datetime.utcnow()

        async def _supersede(session: AsyncSession, _user: User, target_id: int = int(rid)) -> None:
            await session.execute(
                update(CertificateIssuanceReceipt)
                .where(
                    CertificateIssuanceReceipt.id == target_id,
                    CertificateIssuanceReceipt.user_id == user_id,
                    CertificateIssuanceReceipt.status == STATUS_CERT_SENT,
                    or_(
                        CertificateIssuanceReceipt.continuation_status.is_(None),
                        CertificateIssuanceReceipt.continuation_status == CONT_PENDING,
                    ),
                )
                .values(
                    continuation_status=CONT_SKIPPED,
                    continuation_error="superseded_by_user_message",
                    status=STATUS_COMPLETED,
                    completed_at=now,
                    updated_at=now,
                )
            )

        await run_user_transaction(session_maker, user_id, _supersede)

    return tuple(all_events)


async def reconcile_stuck_receipts(
    session_maker: Any,
    *,
    platform: str | None = None,
    now: datetime | None = None,
    legacy_stale_seconds: int = LEGACY_RECONCILE_FALLBACK_SECONDS,
    max_attempts: int = MAX_CRASH_RECOVERY_ATTEMPTS,
    force_expire_leases: bool = False,
) -> int:
    """Reconcile expired leases (or dead-process leases on fresh startup) and legacy stuck states."""
    ref_now = now or datetime.utcnow()
    legacy_cutoff = ref_now - timedelta(seconds=legacy_stale_seconds)
    plat_cond = _platform_filter(platform)
    if force_expire_leases:
        expired_cond = CertificateIssuanceReceipt.id.is_not(None)
    else:
        expired_cond = or_(
            CertificateIssuanceReceipt.lease_until <= ref_now,
            CertificateIssuanceReceipt.lease_until.is_(None)
            & (
                func.coalesce(
                    CertificateIssuanceReceipt.updated_at, CertificateIssuanceReceipt.created_at
                )
                <= legacy_cutoff
            ),
        )

    def _where(*conds):
        return (*conds, plat_cond) if plat_cond is not None else conds

    total = 0
    async with session_maker() as session:
        # 1. Expired document send -> document delivery uncertain (never re-send)
        r1 = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(*_where(CertificateIssuanceReceipt.status == STATUS_SENDING, expired_cond))
            .values(
                status=STATUS_UNCERTAIN,
                claim_token=None,
                lease_until=None,
                error_details="Sending lease expired; document delivery uncertain.",
                updated_at=ref_now,
            )
        )
        total += getattr(r1, "rowcount", 0) or 0

        # 2. Expired legacy resuming_invite -> uncertain
        r2 = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(*_where(CertificateIssuanceReceipt.status == STATUS_LEGACY_RESUMING, expired_cond))
            .values(
                status=STATUS_UNCERTAIN,
                claim_token=None,
                lease_until=None,
                error_details="Legacy resuming_invite expired; reconciled to uncertain.",
                updated_at=ref_now,
            )
        )
        total += getattr(r2, "rowcount", 0) or 0

        # 3. Expired continuation after send_started_at -> continuation uncertain (no duplicate message)
        r3 = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                *_where(
                    CertificateIssuanceReceipt.status == STATUS_CERT_SENT,
                    CertificateIssuanceReceipt.continuation_status == CONT_RUNNING,
                    CertificateIssuanceReceipt.send_started_at.is_not(None),
                    expired_cond,
                )
            )
            .values(
                continuation_status=CONT_UNCERTAIN,
                continuation_error="Continuation lease expired after send started; delivery uncertain.",
                status=STATUS_COMPLETED,
                completed_at=ref_now,
                claim_token=None,
                lease_until=None,
                updated_at=ref_now,
            )
        )
        total += getattr(r3, "rowcount", 0) or 0

        # 4. Expired continuation BEFORE send_started_at with recovery budget -> return to pending once
        r4 = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                *_where(
                    CertificateIssuanceReceipt.status == STATUS_CERT_SENT,
                    CertificateIssuanceReceipt.continuation_status == CONT_RUNNING,
                    CertificateIssuanceReceipt.send_started_at.is_(None),
                    CertificateIssuanceReceipt.continuation_attempts < max_attempts,
                    expired_cond,
                )
            )
            .values(
                continuation_status=CONT_PENDING,
                continuation_error="Recovered after pre-send interruption; scheduled for single continuation recovery.",
                claim_token=None,
                lease_until=None,
                updated_at=ref_now,
            )
        )
        total += getattr(r4, "rowcount", 0) or 0

        # 5. Expired continuation BEFORE send_started_at at limit -> continuation uncertain
        r5 = await session.execute(
            update(CertificateIssuanceReceipt)
            .where(
                *_where(
                    CertificateIssuanceReceipt.status == STATUS_CERT_SENT,
                    CertificateIssuanceReceipt.continuation_status == CONT_RUNNING,
                    CertificateIssuanceReceipt.send_started_at.is_(None),
                    CertificateIssuanceReceipt.continuation_attempts >= max_attempts,
                    expired_cond,
                )
            )
            .values(
                continuation_status=CONT_UNCERTAIN,
                continuation_error="Continuation crash-recovery limit reached; marked uncertain.",
                status=STATUS_COMPLETED,
                completed_at=ref_now,
                claim_token=None,
                lease_until=None,
                updated_at=ref_now,
            )
        )
        total += getattr(r5, "rowcount", 0) or 0

        await session.commit()
    return total


async def find_due_pending_receipts(
    session_maker: Any,
    *,
    platform: str,
    grace_seconds: float = DEFAULT_RECOVERY_GRACE_SECONDS,
    limit: int = 20,
    now: datetime | None = None,
) -> list[PendingReceiptWork]:
    """Return confirmed ``cert_sent`` receipts awaiting Phase 2 or Phase 3 after grace period."""
    ref_now = now or datetime.utcnow()
    cutoff = ref_now - timedelta(seconds=grace_seconds)
    plat_cond = _platform_filter(platform)
    if plat_cond is None:
        raise ValueError(f"Unsupported platform: {platform}")

    async with session_maker() as session:
        stmt = (
            select(CertificateIssuanceReceipt)
            .where(
                plat_cond,
                CertificateIssuanceReceipt.status == STATUS_CERT_SENT,
                func.coalesce(
                    CertificateIssuanceReceipt.updated_at, CertificateIssuanceReceipt.created_at
                )
                <= cutoff,
                or_(
                    CertificateIssuanceReceipt.event_status.is_(None),
                    CertificateIssuanceReceipt.event_status == EVENT_PENDING,
                    CertificateIssuanceReceipt.continuation_status.is_(None),
                    CertificateIssuanceReceipt.continuation_status == CONT_PENDING,
                ),
            )
            .order_by(CertificateIssuanceReceipt.id.asc())
            .limit(limit)
        )
        rows = (await session.scalars(stmt)).all()
        return [
            PendingReceiptWork(
                receipt_id=int(r.id),
                user_id=int(r.user_id),
                chat_id=r.chat_id,
                dialogue_id=int(r.dialogue_id),
                topic_id=message_topic_id(r.topic_id),
                needs_event=r.event_status in (None, EVENT_PENDING),
                needs_continuation=r.continuation_status in (None, CONT_PENDING),
            )
            for r in rows
        ]


def legacy_cert_callback_message(callback_data: str | None) -> str:
    """Return read-only retirement notice for legacy ``cert_meet:*`` buttons."""
    parts = (callback_data or "").split(":")
    if len(parts) >= 2 and parts[1] == "test":
        return LEGACY_CERT_TEST_BUTTON_MESSAGE
    return LEGACY_CERT_BUTTON_MESSAGE


async def handle_cert_callback_max(client: Any, callback: Any) -> None:
    """Read-only retirement handler for previously sent MAX ``cert_meet:*`` buttons."""
    notice = legacy_cert_callback_message(str(getattr(callback, "payload", "") or ""))
    await client.answer_callback(callback.callback_id, notification=notice)


async def prepare_rollback_to_legacy_runtime(
    session_maker: Any,
    *,
    apply: bool = False,
    now: datetime | None = None,
) -> RollbackReport:
    """Auxiliary fail-closed SQL preflight and legacy-shadow backfill for ``14e6a4f``.

    The primary and only universally safe emergency rollback mechanism is setting
    ``POST_ISSUANCE_CONTINUATION_ENABLED=false`` while keeping the new runtime.
    Direct rollback to ``14e6a4f`` is NOT universally safe, and SQL shadow backfill
    alone does not prove that ``14e6a4f`` runtime behavior works on post-release data.

    Why a blind rollback to ``14e6a4f`` is unsafe:
    - ``14e6a4f`` bypasses ``certificate_issuance_receipts`` completely whenever
      ``CertificateFollowupConfig`` is missing or ``is_active=FALSE``.
    - ``14e6a4f`` queries receipts only by the pre-v2 32-hex key (media_id, user_id,
      recipient, date), so it ignores ``v2:`` rows and treats ``failed`` as retryable.

    This helper preserves every ``v2:`` receipt and ``issued_snapshot_json`` intact,
    keeps ``certificate_followup_configs.is_active`` enabled, refuses rollback when any
    in-flight/unrecorded row, missing active config, non-legacy extra field, or key
    collision would lose deduplication under ``14e6a4f``, and (when ``apply=True``)
    idempotently inserts legacy 32-hex shadow rows (``completed`` or ``uncertain``) so
    ``14e6a4f`` will not match them as unissued or re-send invitations.
    """
    ref_now = now or datetime.utcnow()
    blockers: list[str] = []

    async with session_maker() as session:
        active_configs = {
            int(cfg.media_id): int(cfg.id)
            for cfg in (
                await session.scalars(
                    select(CertificateFollowupConfig).where(CertificateFollowupConfig.is_active.is_(True))
                )
            ).all()
        }
        v2_rows = (
            await session.scalars(
                select(CertificateIssuanceReceipt)
                .where(CertificateIssuanceReceipt.issuance_key.startswith(ISSUANCE_KEY_V2_PREFIX))
                .order_by(CertificateIssuanceReceipt.id.asc())
            )
        ).all()

        # Check non-v2 in-flight rows too (sending_cert or unrecorded cert_sent)
        legacy_inflight = (
            await session.scalars(
                select(CertificateIssuanceReceipt).where(
                    ~CertificateIssuanceReceipt.issuance_key.startswith(ISSUANCE_KEY_V2_PREFIX),
                    or_(
                        CertificateIssuanceReceipt.status.in_((STATUS_SENDING, STATUS_LEGACY_RESUMING)),
                        CertificateIssuanceReceipt.continuation_status == CONT_RUNNING,
                        (CertificateIssuanceReceipt.status == STATUS_CERT_SENT)
                        & or_(
                            CertificateIssuanceReceipt.event_status == EVENT_PENDING,
                            CertificateIssuanceReceipt.deferred_data_json.is_not(None),
                        ),
                    ),
                )
            )
        ).all()
        for row in legacy_inflight:
            blockers.append(
                f"in-flight legacy receipt id={row.id} status={row.status} event_status={row.event_status}"
            )

        planned: list[tuple[CertificateIssuanceReceipt, str, str, int]] = []
        seen_legacy_targets: dict[tuple[int, int, int, str], int] = {}

        for row in v2_rows:
            if row.status in (STATUS_STARTED, STATUS_FAILED_BEFORE_SEND):
                continue
            if row.status == STATUS_SENDING:
                blockers.append(f"receipt id={row.id} is still sending_cert; drain before rollback")
                continue
            if row.status == STATUS_CERT_SENT and row.continuation_status == CONT_RUNNING:
                blockers.append(f"receipt id={row.id} has an active continuation (running); wait or reconcile before rollback")
                continue
            if row.status == STATUS_CERT_SENT and (
                row.event_status in (None, EVENT_PENDING) or row.deferred_data_json is not None
            ):
                blockers.append(
                    f"receipt id={row.id} is cert_sent with unrecorded event/deferred DATA; finish Phase 2 first"
                )
                continue

            snapshot = deserialize_issued_snapshot(row.issued_snapshot_json)
            if not snapshot or snapshot.get("media_id") is None:
                blockers.append(f"receipt id={row.id} ({row.issuance_key}) lacks valid issued_snapshot_json")
                continue

            media_id = int(snapshot["media_id"])
            cfg_id = active_configs.get(media_id)
            if cfg_id is None:
                blockers.append(
                    f"receipt id={row.id} media_id={media_id} has no active CertificateFollowupConfig; "
                    "14e6a4f falls back to receipt-less delivery without an active config"
                )
                continue

            fields_list = snapshot.get("fields") or []
            values_map = {
                str(item["key"]): item.get("value")
                for item in fields_list
                if isinstance(item, Mapping) and item.get("key") is not None
            }
            issue_date = snapshot.get("issue_date")
            if values_map and not set(values_map).issubset(_LEGACY_KEY_FIELD_NAMES):
                extra = sorted(set(values_map) - _LEGACY_KEY_FIELD_NAMES)
                blockers.append(
                    f"receipt id={row.id} media_id={media_id} uses non-legacy fields {extra}; "
                    "14e6a4f cannot deduplicate them (use POST_ISSUANCE_CONTINUATION_ENABLED=false instead)"
                )
                continue

            recipient = str(values_map.get("recipient") or "")
            legacy_key = make_legacy_issuance_key(media_id, int(row.user_id), recipient, issue_date)
            target = (int(row.user_id), int(row.topic_id), int(row.dialogue_id), legacy_key)
            if target in seen_legacy_targets:
                blockers.append(
                    f"receipt id={row.id} collides on legacy key {legacy_key} with receipt id={seen_legacy_targets[target]}"
                )
                continue
            seen_legacy_targets[target] = int(row.id)

            shadow_status = (
                STATUS_COMPLETED
                if row.status in (STATUS_COMPLETED, STATUS_CERT_SENT)
                else STATUS_UNCERTAIN
            )
            planned.append((row, legacy_key, shadow_status, cfg_id))

        if blockers:
            return RollbackReport(
                safe_for_14e6a4f=False,
                applied=False,
                blockers=tuple(blockers),
                shadows_created=0,
                shadows_existing=0,
                cert_sent_finalized=0,
            )

        shadows_created = 0
        shadows_existing = 0
        cert_sent_finalized = 0

        for row, legacy_key, shadow_status, cfg_id in planned:
            existing = await session.scalar(
                select(CertificateIssuanceReceipt).where(
                    CertificateIssuanceReceipt.user_id == row.user_id,
                    CertificateIssuanceReceipt.topic_id == row.topic_id,
                    CertificateIssuanceReceipt.dialogue_id == row.dialogue_id,
                    CertificateIssuanceReceipt.issuance_key == legacy_key,
                )
            )
            if existing is not None:
                shadows_existing += 1
                if apply and existing.status in (STATUS_STARTED, STATUS_FAILED_BEFORE_SEND, STATUS_LEGACY_FAILED):
                    existing.status = shadow_status
                    existing.config_id = existing.config_id or cfg_id
                    existing.updated_at = ref_now
                    if shadow_status == STATUS_COMPLETED and existing.completed_at is None:
                        existing.completed_at = row.completed_at or ref_now
            else:
                shadows_created += 1
                if apply:
                    session.add(
                        CertificateIssuanceReceipt(
                            user_id=row.user_id,
                            topic_id=row.topic_id,
                            dialogue_id=row.dialogue_id,
                            issuance_key=legacy_key,
                            status=shadow_status,
                            config_id=cfg_id,
                            chat_id=row.chat_id,
                            certificate_message_id=row.certificate_message_id,
                            deferred_data_json=None,
                            error_details=f"rollback_shadow_from:{row.issuance_key}",
                            created_at=row.created_at or ref_now,
                            updated_at=ref_now,
                            completed_at=(row.completed_at or ref_now) if shadow_status == STATUS_COMPLETED else None,
                        )
                    )
            if row.status == STATUS_CERT_SENT:
                cert_sent_finalized += 1
                if apply:
                    row.status = STATUS_COMPLETED
                    if row.continuation_status in (None, CONT_PENDING, CONT_RUNNING):
                        row.continuation_status = CONT_SKIPPED
                        row.continuation_error = "skipped_rollback"
                    row.claim_token = None
                    row.lease_until = None
                    row.completed_at = row.completed_at or ref_now
                    row.updated_at = ref_now

        if apply:
            await session.commit()

    return RollbackReport(
        safe_for_14e6a4f=True,
        applied=apply,
        blockers=(),
        shadows_created=shadows_created,
        shadows_existing=shadows_existing,
        cert_sent_finalized=cert_sent_finalized,
    )
