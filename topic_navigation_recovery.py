"""Durable state, fencing, lease heartbeat, and crash/restart recovery for topic navigation.

Guarantees:
1. Every state transition executes inside ``event_service.run_user_transaction``
   (``SELECT ... FOR UPDATE`` on PostgreSQL; ``get_user_tx_lock`` + ``BEGIN IMMEDIATE``
   on SQLite), serializing AI switches against concurrent manual navigation.
2. Separates definitely unfinished phases (``intent_saved``, ``switched`` before welcome HTTP,
   ``welcome_sent``, ``kickoff_queued``, ``kickoff_running`` before ``kickoff_send_started_at``,
   and ``awaiting_gate``) from ambiguous external HTTP deliveries (``welcome_send_started_at``
   or ``kickoff_send_started_at`` already set when a lease expires -> fail-closed ``uncertain``
   without blind duplicate sends).
3. Preserves ``AutoNavigationChain`` across restarts, gate completions, and chained kickoffs.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import logging
from typing import Any, Awaitable, Callable
import uuid

from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from database import PendingTopicNavigation, User
from event_service import run_user_transaction
from response_buttons import AutoNavigationChain, TopicSwitchDirective
from result_history import record_topic_welcome_shown
from system_events import AITurnScopeSnapshot, is_ai_turn_scope_current

log = logging.getLogger(__name__)

NAV_STATUS_INTENT_SAVED = "intent_saved"
NAV_STATUS_SWITCHED = "switched"
NAV_STATUS_AWAITING_GATE = "awaiting_gate"
NAV_STATUS_WELCOME_SENT = "welcome_sent"
NAV_STATUS_KICKOFF_QUEUED = "kickoff_queued"
NAV_STATUS_KICKOFF_RUNNING = "kickoff_running"

NAV_STATUS_COMPLETED = "completed"
NAV_STATUS_SUPERSEDED = "superseded"
NAV_STATUS_UNCERTAIN = "uncertain"
NAV_STATUS_FAILED = "failed"

TERMINAL_NAV_STATUSES = (
    NAV_STATUS_COMPLETED,
    NAV_STATUS_SUPERSEDED,
    NAV_STATUS_UNCERTAIN,
    NAV_STATUS_FAILED,
)

ACTIVE_NAV_STATUSES = (
    NAV_STATUS_INTENT_SAVED,
    NAV_STATUS_SWITCHED,
    NAV_STATUS_AWAITING_GATE,
    NAV_STATUS_WELCOME_SENT,
    NAV_STATUS_KICKOFF_QUEUED,
    NAV_STATUS_KICKOFF_RUNNING,
)

DEFAULT_NAV_LEASE_SECONDS = 60.0
DEFAULT_NAV_RECOVERY_GRACE_SECONDS = 15.0
DEFAULT_PROMPTED_GATE_BATCH_SIZE = 50
MAX_NAV_KICKOFF_RECOVERY_ATTEMPTS = 2
_MAX_LOCAL_SUPERSEDED_CACHE = 4096

_locally_superseded_nav_ids: OrderedDict[int, None] = OrderedDict()


def mark_navigation_locally_superseded(nav_ids: list[int] | tuple[int, ...]) -> None:
    for nid in nav_ids:
        int_id = int(nid)
        _locally_superseded_nav_ids[int_id] = None
        _locally_superseded_nav_ids.move_to_end(int_id)
    while len(_locally_superseded_nav_ids) > _MAX_LOCAL_SUPERSEDED_CACHE:
        _locally_superseded_nav_ids.popitem(last=False)


def is_navigation_locally_superseded(nav_id: int) -> bool:
    """Zero-await synchronous in-process check preventing pre-send HTTP/FSM races right after DB fence."""
    return int(nav_id) in _locally_superseded_nav_ids


def clear_local_superseded_navigations() -> None:
    _locally_superseded_nav_ids.clear()


@dataclass(frozen=True)
class NavigationSnapshot:
    id: int
    user_id: int
    platform: str
    chat_id: int | None
    origin: str
    target_kind: str
    target_topic_id: int | None
    source_dialogue_id: int
    source_topic_id: int | None
    source_system_event_id: int
    target_dialogue_id: int | None
    navigation_message_id: int | None
    synthetic_prompt: str | None
    memory_mode: str | None
    restored: bool
    welcome_needed: bool
    kickoff_needed: bool
    kickoff_kind: str | None
    auto_nav_chain: AutoNavigationChain
    status: str
    gate_kind: str | None
    gate_prompt_sent: bool
    welcome_send_started: bool
    kickoff_send_started: bool
    kickoff_attempts: int
    claim_token: str | None
    gate_prompt_send_started: bool = False

    @property
    def is_gate_prompted(self) -> bool:
        return bool(self.gate_prompt_sent or self.gate_prompt_send_started)


def serialize_auto_nav_chain(chain: AutoNavigationChain | None, fallback_scope: int | None = None) -> str:
    eff = chain if chain is not None else AutoNavigationChain.from_user_turn(fallback_scope)
    return json.dumps(eff.to_resume_dict(), separators=(",", ":"))


def deserialize_auto_nav_chain(raw: str | None, fallback_scope: int | None = None) -> AutoNavigationChain:
    if raw:
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            chain = AutoNavigationChain.from_resume_dict(loaded, fallback_topic_id=fallback_scope)
            if chain is not None:
                return chain
    return AutoNavigationChain.from_user_turn(fallback_scope)


def directive_from_navigation(nav: PendingTopicNavigation | NavigationSnapshot) -> TopicSwitchDirective:
    if nav.target_kind == "main":
        return TopicSwitchDirective("main", None, "[SWITCH_TOPIC: MAIN]")
    tid = int(nav.target_topic_id or 0)
    return TopicSwitchDirective("topic", tid, f"[SWITCH_TOPIC: {tid}]")


def source_snapshot_of(nav: PendingTopicNavigation | NavigationSnapshot) -> AITurnScopeSnapshot:
    return AITurnScopeSnapshot(
        dialogue_id=int(nav.source_dialogue_id),
        topic_id=int(nav.source_topic_id) if nav.source_topic_id is not None else None,
        last_system_event_id=int(nav.source_system_event_id),
    )


def entry_snapshot_of(nav: PendingTopicNavigation | NavigationSnapshot) -> AITurnScopeSnapshot | None:
    if nav.target_dialogue_id is None or nav.navigation_message_id is None:
        return None
    expected_topic = int(nav.target_topic_id) if (nav.target_kind == "topic" and nav.target_topic_id is not None) else None
    return AITurnScopeSnapshot(
        dialogue_id=int(nav.target_dialogue_id),
        topic_id=expected_topic,
        last_system_event_id=int(nav.navigation_message_id),
    )


def to_navigation_snapshot(row: PendingTopicNavigation) -> NavigationSnapshot:
    fallback_scope = (
        (int(row.target_topic_id) if row.target_kind == "topic" and row.target_topic_id is not None else None)
        if row.status != NAV_STATUS_INTENT_SAVED
        else row.source_topic_id
    )
    return NavigationSnapshot(
        id=int(row.id),
        user_id=int(row.user_id),
        platform=str(row.platform),
        chat_id=int(row.chat_id) if row.chat_id is not None else None,
        origin=str(row.origin or "ai_turn"),
        target_kind=str(row.target_kind),
        target_topic_id=int(row.target_topic_id) if row.target_topic_id is not None else None,
        source_dialogue_id=int(row.source_dialogue_id),
        source_topic_id=int(row.source_topic_id) if row.source_topic_id is not None else None,
        source_system_event_id=int(row.source_system_event_id),
        target_dialogue_id=int(row.target_dialogue_id) if row.target_dialogue_id is not None else None,
        navigation_message_id=int(row.navigation_message_id) if row.navigation_message_id is not None else None,
        synthetic_prompt=row.synthetic_prompt,
        memory_mode=row.memory_mode,
        restored=bool(row.restored),
        welcome_needed=bool(row.welcome_needed),
        kickoff_needed=bool(row.kickoff_needed),
        kickoff_kind=row.kickoff_kind,
        auto_nav_chain=deserialize_auto_nav_chain(row.auto_nav_chain_json, fallback_scope=fallback_scope),
        status=str(row.status),
        gate_kind=row.gate_kind,
        gate_prompt_sent=row.gate_prompt_sent_at is not None,
        gate_prompt_send_started=getattr(row, "gate_prompt_send_started_at", None) is not None,
        welcome_send_started=row.welcome_send_started_at is not None,
        kickoff_send_started=row.kickoff_send_started_at is not None,
        kickoff_attempts=int(row.kickoff_attempts or 0),
        claim_token=row.claim_token,
    )


async def supersede_active_navigations_in_session(
    session: AsyncSession,
    user_id: int,
    *,
    reason: str,
    exclude_nav_id: int | None = None,
    now: datetime | None = None,
) -> int:
    """Supersede all unfinished navigation records for ``user_id`` inside a locked transaction."""
    ref_now = now or datetime.utcnow()
    conds = [
        PendingTopicNavigation.user_id == user_id,
        PendingTopicNavigation.status.in_(ACTIVE_NAV_STATUSES),
    ]
    if exclude_nav_id is not None:
        conds.append(PendingTopicNavigation.id != int(exclude_nav_id))
    superseded_ids = [
        int(nid)
        for nid in (await session.scalars(select(PendingTopicNavigation.id).where(*conds))).all()
    ]
    if not superseded_ids:
        return 0
    res = await session.execute(
        update(PendingTopicNavigation)
        .where(PendingTopicNavigation.id.in_(superseded_ids))
        .values(
            status=NAV_STATUS_SUPERSEDED,
            claim_token=None,
            lease_until=None,
            error_details=str(reason)[:500],
            updated_at=ref_now,
            completed_at=ref_now,
        )
    )
    mark_navigation_locally_superseded(superseded_ids)
    return int(getattr(res, "rowcount", 0) or len(superseded_ids))


async def supersede_active_navigations(
    session_maker: Any,
    user_id: int,
    *,
    reason: str,
    exclude_nav_id: int | None = None,
) -> int:
    """Supersede active navigations under ``run_user_transaction``."""
    async def _op(session: AsyncSession, _user: User) -> int:
        return await supersede_active_navigations_in_session(
            session,
            user_id,
            reason=reason,
            exclude_nav_id=exclude_nav_id,
        )

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return 0


async def create_navigation_intent_in_session(
    session: AsyncSession,
    *,
    user: User,
    platform: str,
    chat_id: int | None,
    turn_snapshot: AITurnScopeSnapshot | None,
    directive: TopicSwitchDirective | None,
    auto_nav_chain: AutoNavigationChain,
    origin: str = "ai_turn",
    claim_immediately: bool = True,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
) -> NavigationSnapshot | None:
    """Verify turn snapshot fail-closed and persist ``intent_saved`` inside caller's user transaction."""
    if directive is None:
        return None
    if not await is_ai_turn_scope_current(session, int(user.id), turn_snapshot, user=user):
        return None
    assert turn_snapshot is not None

    transition_status = auto_nav_chain.check_transition(turn_snapshot.topic_id, directive)
    if transition_status != "allowed":
        if transition_status in ("cycle_detected", "resource_limit_exceeded"):
            log.warning(
                "Suppressed %s AI SWITCH_TOPIC (%s) user_id=%s target=%s chain=%s",
                platform,
                transition_status,
                user.id,
                directive.raw_directive,
                auto_nav_chain,
            )
        return None

    now = datetime.utcnow()
    await supersede_active_navigations_in_session(
        session,
        int(user.id),
        reason=f"superseded_by_{origin}",
        now=now,
    )
    token = uuid.uuid4().hex if claim_immediately else None
    lease_until = (now + timedelta(seconds=lease_seconds)) if claim_immediately else None
    row = PendingTopicNavigation(
        user_id=int(user.id),
        platform=platform,
        chat_id=chat_id,
        origin=origin[:64],
        target_kind=directive.target_kind,
        target_topic_id=directive.topic_id if directive.target_kind == "topic" else None,
        source_dialogue_id=int(turn_snapshot.dialogue_id),
        source_topic_id=turn_snapshot.topic_id,
        source_system_event_id=int(turn_snapshot.last_system_event_id),
        auto_nav_chain_json=serialize_auto_nav_chain(auto_nav_chain, fallback_scope=turn_snapshot.topic_id),
        status=NAV_STATUS_INTENT_SAVED,
        claim_token=token,
        lease_until=lease_until,
        created_at=now,
        updated_at=now,
    )
    session.add(row)
    await session.flush()
    return to_navigation_snapshot(row)


@dataclass(frozen=True)
class AppliedSwitchPayload:
    outcome_status: str  # 'switched' | 'inaccessible' | 'already_current' | 'noop'
    target_dialogue_id: int | None = None
    navigation_message_id: int | None = None
    synthetic_prompt: str | None = None
    memory_mode: str | None = None
    restored: bool = False
    welcome_needed: bool = False
    kickoff_needed: bool = False
    kickoff_kind: str | None = None
    extra: Any = None


async def apply_navigation_intent_switch(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
    switch_applier: Callable[[AsyncSession, User, NavigationSnapshot], Awaitable[AppliedSwitchPayload]],
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
) -> tuple[NavigationSnapshot | None, Any]:
    """Atomically transition ``intent_saved`` -> ``switched`` under ``run_user_transaction``."""
    async def _op(session: AsyncSession, user: User) -> tuple[NavigationSnapshot | None, Any]:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if (
            row is None
            or row.user_id != user_id
            or row.status != NAV_STATUS_INTENT_SAVED
            or row.claim_token != claim_token
            or (row.lease_until is not None and row.lease_until <= now)
        ):
            return None, None

        src_snap = source_snapshot_of(row)
        if not await is_ai_turn_scope_current(session, user_id, src_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "source_scope_changed_before_switch"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return to_navigation_snapshot(row), None

        snap_before = to_navigation_snapshot(row)
        directive = directive_from_navigation(snap_before)
        check = snap_before.auto_nav_chain.check_transition(snap_before.source_topic_id, directive)
        if check != "allowed":
            row.status = NAV_STATUS_COMPLETED
            row.claim_token = None
            row.lease_until = None
            row.error_details = f"suppressed_{check}"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return to_navigation_snapshot(row), None

        applied = await switch_applier(session, user, snap_before)
        if applied.outcome_status != "switched":
            row.status = NAV_STATUS_FAILED if applied.outcome_status == "inaccessible" else NAV_STATUS_COMPLETED
            row.claim_token = None
            row.lease_until = None
            row.error_details = applied.outcome_status
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return to_navigation_snapshot(row), applied.extra

        next_chain = snap_before.auto_nav_chain.advance(snap_before.source_topic_id, directive)
        row.status = NAV_STATUS_SWITCHED
        row.target_dialogue_id = applied.target_dialogue_id
        row.navigation_message_id = applied.navigation_message_id
        row.synthetic_prompt = applied.synthetic_prompt
        row.memory_mode = applied.memory_mode
        row.restored = bool(applied.restored)
        row.welcome_needed = bool(applied.welcome_needed)
        row.kickoff_needed = bool(applied.kickoff_needed)
        row.kickoff_kind = applied.kickoff_kind
        row.auto_nav_chain_json = serialize_auto_nav_chain(
            next_chain,
            fallback_scope=row.target_topic_id if row.target_kind == "topic" else None,
        )
        row.lease_until = now + timedelta(seconds=lease_seconds)
        row.updated_at = now
        await session.flush()
        return to_navigation_snapshot(row), applied.extra

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None, None


async def renew_navigation_lease(
    session_maker: Any,
    nav_id: int,
    *,
    claim_token: str,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
) -> bool:
    now = datetime.utcnow()
    lease_until = now + timedelta(seconds=lease_seconds)
    async with session_maker() as session:
        res = await session.execute(
            update(PendingTopicNavigation)
            .where(
                PendingTopicNavigation.id == nav_id,
                PendingTopicNavigation.claim_token == claim_token,
                PendingTopicNavigation.status.in_(ACTIVE_NAV_STATUSES),
                or_(
                    PendingTopicNavigation.lease_until.is_(None),
                    PendingTopicNavigation.lease_until > now,
                ),
            )
            .values(lease_until=lease_until, updated_at=now)
        )
        await session.commit()
        return (getattr(res, "rowcount", 0) or 0) > 0


@asynccontextmanager
async def navigation_lease_heartbeat(
    session_maker: Any,
    nav_id: int,
    claim_token: str,
    *,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
):
    interval = max(5.0, lease_seconds / 3.0)
    lease_lost = asyncio.Event()

    async def _beat() -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                ok = await renew_navigation_lease(
                    session_maker,
                    nav_id,
                    claim_token=claim_token,
                    lease_seconds=lease_seconds,
                )
                if not ok:
                    lease_lost.set()
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("Navigation lease heartbeat error nav_id=%s: %s", nav_id, exc)

    task = asyncio.create_task(_beat())
    try:
        yield lease_lost
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def verify_navigation_entry_current(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str | None = None,
) -> NavigationSnapshot | None:
    """Verify under ``run_user_transaction`` that ``nav_id`` is still active and its entry epoch is current."""
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id or row.status in TERMINAL_NAV_STATUSES:
            return None
        if claim_token is not None:
            if row.claim_token != claim_token or (row.lease_until is not None and row.lease_until <= now):
                return None
        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return None
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def enter_navigation_gate(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
    gate_kind: str,
) -> NavigationSnapshot | None:
    """Transition ``switched`` / ``welcome_sent`` -> ``awaiting_gate`` before prompting user."""
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if (
            row is None
            or row.user_id != user_id
            or row.claim_token != claim_token
            or row.status not in (NAV_STATUS_SWITCHED, NAV_STATUS_WELCOME_SENT, NAV_STATUS_AWAITING_GATE)
            or (row.lease_until is not None and row.lease_until <= now)
        ):
            return None
        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_before_gate"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return None
        row.status = NAV_STATUS_AWAITING_GATE
        row.gate_kind = gate_kind
        row.gate_prompt_send_started_at = None
        row.gate_prompt_sent_at = None
        row.updated_at = now
        await session.flush()
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def begin_navigation_gate_prompt_send(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
    on_fenced_in_tx: Callable[[AsyncSession, User], Awaitable[None]] | None = None,
) -> NavigationSnapshot | None:
    """Fence ``gate_prompt_send_started_at`` and optionally mutate FSM/StateStore inside ``run_user_transaction``.

    Guarantees:
    - If a concurrent manual navigation superseded this entry right after ``enter_navigation_gate()``,
      ``on_fenced_in_tx`` does NOT run (active FSM / MaxState is never overwritten) and returns ``None``.
    - Marks ``gate_prompt_send_started_at`` before the outbound HTTP call so a crash after HTTP delivery
      but before ``mark_navigation_gate_prompt_sent()`` never triggers a blind duplicate prompt retry.
    """
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if (
            row is None
            or row.user_id != user_id
            or row.status != NAV_STATUS_AWAITING_GATE
            or row.claim_token != claim_token
            or row.gate_prompt_send_started_at is not None
            or row.gate_prompt_sent_at is not None
            or (row.lease_until is not None and row.lease_until <= now)
        ):
            return None
        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_before_gate_prompt_send"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            mark_navigation_locally_superseded((int(row.id),))
            return None
        row.gate_prompt_send_started_at = now
        row.updated_at = now
        if on_fenced_in_tx is not None:
            await on_fenced_in_tx(session, user)
        await session.flush()
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def clear_aborted_pre_send_marker(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    clear_welcome: bool = False,
    clear_gate_prompt: bool = False,
) -> None:
    """Clear ``welcome_send_started_at`` / ``gate_prompt_send_started_at`` when synchronous pre-HTTP fence prevented the call."""
    async def _op(session: AsyncSession, _user: User) -> None:
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id:
            return
        if clear_welcome:
            row.welcome_send_started_at = None
        if clear_gate_prompt:
            row.gate_prompt_send_started_at = None
        await session.flush()

    try:
        await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return


async def mark_navigation_gate_prompt_sent(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
) -> bool:
    """Record that the onboarding/disclaimer prompt was delivered and release worker lease while waiting for user."""
    async def _op(session: AsyncSession, _user: User) -> bool:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id or row.status != NAV_STATUS_AWAITING_GATE or row.claim_token != claim_token:
            return False
        if row.gate_prompt_send_started_at is None:
            row.gate_prompt_send_started_at = now
        row.gate_prompt_sent_at = now
        row.claim_token = None
        row.lease_until = None
        row.updated_at = now
        await session.flush()
        return True

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return False


async def advance_awaiting_gate_kind_for_user(
    session_maker: Any,
    user_id: int,
    *,
    platform: str,
    gate_kind: str,
) -> bool:
    """Update ``gate_kind`` on an active ``awaiting_gate`` navigation when user advances to a subsequent gate."""
    async def _op(session: AsyncSession, user: User) -> bool:
        now = datetime.utcnow()
        stmt = (
            select(PendingTopicNavigation)
            .where(
                PendingTopicNavigation.user_id == user_id,
                PendingTopicNavigation.platform == platform,
                PendingTopicNavigation.status == NAV_STATUS_AWAITING_GATE,
            )
            .order_by(PendingTopicNavigation.id.desc())
            .limit(1)
        )
        row = await session.scalar(stmt)
        if row is None:
            return False
        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_during_gate_advance"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            mark_navigation_locally_superseded((int(row.id),))
            return False
        row.gate_kind = gate_kind
        row.gate_prompt_send_started_at = now
        row.gate_prompt_sent_at = now
        row.claim_token = None
        row.lease_until = None
        row.updated_at = now
        await session.flush()
        return True

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return False


async def peek_current_prompted_gate_for_user(
    session_maker: Any,
    user_id: int,
    *,
    platform: str,
) -> NavigationSnapshot | None:
    """Verify and return the active prompted ``awaiting_gate`` navigation for ``user_id`` without consuming it."""
    stmt = (
        select(PendingTopicNavigation)
        .where(
            PendingTopicNavigation.user_id == user_id,
            PendingTopicNavigation.platform == platform,
            PendingTopicNavigation.status == NAV_STATUS_AWAITING_GATE,
            or_(
                PendingTopicNavigation.gate_prompt_sent_at.is_not(None),
                PendingTopicNavigation.gate_prompt_send_started_at.is_not(None),
            ),
        )
        .order_by(PendingTopicNavigation.id.desc())
        .limit(1)
    )
    # Fast read-only pre-check avoids opening a write transaction (`BEGIN IMMEDIATE` on SQLite)
    # on ordinary chat messages when the user has no pending gate row.
    try:
        async with session_maker() as ro_session:
            if await ro_session.scalar(stmt) is None:
                return None
    except Exception:
        return None

    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.scalar(stmt)
        if row is None:
            return None
        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_during_gate_peek"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            mark_navigation_locally_superseded((int(row.id),))
            return None
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def claim_awaiting_gate_navigation_for_user(
    session_maker: Any,
    user_id: int,
    *,
    platform: str,
    expected_gate_kinds: tuple[str, ...] | None = None,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
) -> NavigationSnapshot | None:
    """Claim an ``awaiting_gate`` navigation after user satisfies onboarding/disclaimer (survives TG MemoryStorage wipe)."""
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        stmt = (
            select(PendingTopicNavigation)
            .where(
                PendingTopicNavigation.user_id == user_id,
                PendingTopicNavigation.platform == platform,
                PendingTopicNavigation.status == NAV_STATUS_AWAITING_GATE,
            )
            .order_by(PendingTopicNavigation.id.desc())
        )
        row = (await session.scalars(stmt)).first()
        if row is None:
            return None
        if expected_gate_kinds is not None and row.gate_kind not in expected_gate_kinds:
            return None
        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_during_gate"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            mark_navigation_locally_superseded((int(row.id),))
            return None

        token = uuid.uuid4().hex
        row.status = NAV_STATUS_SWITCHED if row.welcome_needed else NAV_STATUS_WELCOME_SENT
        row.gate_kind = None
        row.gate_prompt_send_started_at = None
        row.gate_prompt_sent_at = None
        row.claim_token = token
        row.lease_until = now + timedelta(seconds=lease_seconds)
        row.updated_at = now
        await session.flush()
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def begin_navigation_welcome_send(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
) -> NavigationSnapshot | None:
    """Fence ``welcome_send_started_at`` immediately before sending welcome/resume/main notice."""
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if (
            row is None
            or row.user_id != user_id
            or row.status != NAV_STATUS_SWITCHED
            or row.claim_token != claim_token
            or row.welcome_send_started_at is not None
            or (row.lease_until is not None and row.lease_until <= now)
        ):
            return None
        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_before_welcome"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return None
        row.welcome_send_started_at = now
        row.updated_at = now
        await session.flush()
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def complete_navigation_welcome_send(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
) -> NavigationSnapshot | None:
    """Persist ``topic_welcome`` marker and advance ``switched`` -> ``welcome_sent`` or ``completed``."""
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id or row.claim_token != claim_token or row.status != NAV_STATUS_SWITCHED:
            return None
        if row.target_kind == "topic" and row.kickoff_kind == "first_entry" and row.target_dialogue_id is not None and row.target_topic_id is not None:
            await record_topic_welcome_shown(session, user_id, int(row.target_dialogue_id), int(row.target_topic_id))

        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.welcome_needed = False
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_after_welcome"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return to_navigation_snapshot(row)

        row.welcome_needed = False
        if not row.kickoff_needed:
            row.status = NAV_STATUS_COMPLETED
            row.claim_token = None
            row.lease_until = None
            row.completed_at = now
        else:
            row.status = NAV_STATUS_WELCOME_SENT
            row.lease_until = now + timedelta(seconds=lease_seconds)
        row.updated_at = now
        await session.flush()
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def mark_navigation_completed_without_kickoff(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str | None,
    note: str | None = None,
) -> bool:
    """Finalize navigation cleanly when a terminal policy gate (e.g. subscription required) halts kickoff."""
    async def _op(session: AsyncSession, _user: User) -> bool:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id or row.status in TERMINAL_NAV_STATUSES:
            return False
        if claim_token is not None and row.claim_token != claim_token:
            return False
        row.status = NAV_STATUS_COMPLETED
        row.kickoff_needed = False
        row.claim_token = None
        row.lease_until = None
        if note:
            row.error_details = str(note)[:500]
        row.updated_at = now
        row.completed_at = now
        await session.flush()
        return True

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return False


async def mark_navigation_failed(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str | None,
    reason: str,
    uncertain: bool = False,
) -> bool:
    async def _op(session: AsyncSession, _user: User) -> bool:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id or row.status in TERMINAL_NAV_STATUSES:
            return False
        if claim_token is not None and row.claim_token != claim_token:
            return False
        row.status = NAV_STATUS_UNCERTAIN if uncertain else NAV_STATUS_FAILED
        row.claim_token = None
        row.lease_until = None
        row.error_details = str(reason)[:500]
        row.updated_at = now
        row.completed_at = now
        await session.flush()
        return True

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return False


async def stage_navigation_kickoff_queued(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
    release_lease: bool = False,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
) -> NavigationSnapshot | None:
    """Transition ``welcome_sent`` -> ``kickoff_queued`` right before queuing/launching auto-start."""
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if (
            row is None
            or row.user_id != user_id
            or row.claim_token != claim_token
            or row.status not in (NAV_STATUS_WELCOME_SENT, NAV_STATUS_SWITCHED)
            or (row.lease_until is not None and row.lease_until <= now)
        ):
            return None
        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_before_kickoff_queue"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return None
        row.welcome_needed = False
        row.status = NAV_STATUS_KICKOFF_QUEUED
        if release_lease:
            row.claim_token = None
            row.lease_until = None
        else:
            row.lease_until = now + timedelta(seconds=lease_seconds)
        row.updated_at = now
        await session.flush()
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def claim_navigation_kickoff_running(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    existing_claim_token: str | None = None,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
    max_attempts: int = MAX_NAV_KICKOFF_RECOVERY_ATTEMPTS,
) -> NavigationSnapshot | None:
    """Transition ``kickoff_queued`` -> ``kickoff_running`` right before calling AI provider."""
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id or row.status != NAV_STATUS_KICKOFF_QUEUED:
            return None
        if existing_claim_token is not None:
            if row.claim_token != existing_claim_token or (row.lease_until is not None and row.lease_until <= now):
                return None
        elif row.claim_token is not None and row.lease_until is not None and row.lease_until > now:
            return None

        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_superseded_before_kickoff_ai"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return None

        attempts = int(row.kickoff_attempts or 0)
        if attempts >= max_attempts:
            row.status = NAV_STATUS_UNCERTAIN
            row.claim_token = None
            row.lease_until = None
            row.error_details = "kickoff_attempt_limit_reached"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            return None

        token = existing_claim_token or uuid.uuid4().hex
        row.status = NAV_STATUS_KICKOFF_RUNNING
        row.claim_token = token
        row.lease_until = now + timedelta(seconds=lease_seconds)
        row.kickoff_send_started_at = None
        row.kickoff_attempts = attempts + 1
        row.updated_at = now
        await session.flush()
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None


async def mark_navigation_kickoff_send_started(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
    deferred_service_blocks: Any = None,
    service_scope: tuple[int | None, int | None] | None = None,
    event_names_out: list[str] | None = None,
    reason_out: list[str] | None = None,
) -> bool:
    """Fenced gate called immediately before sending the kickoff AI response to Telegram/MAX."""
    from automation_engine import apply_service_data_blocks

    async def _op(session: AsyncSession, user: User) -> bool:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if (
            row is None
            or row.user_id != user_id
            or row.status != NAV_STATUS_KICKOFF_RUNNING
            or row.claim_token != claim_token
            or row.kickoff_send_started_at is not None
            or (row.lease_until is not None and row.lease_until <= now)
        ):
            if reason_out is not None:
                reason_out.append("lease_lost")
            return False

        entry_snap = entry_snapshot_of(row)
        if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
            row.status = NAV_STATUS_SUPERSEDED
            row.claim_token = None
            row.lease_until = None
            row.error_details = "entry_scope_changed_before_kickoff_send"
            row.updated_at = now
            row.completed_at = now
            await session.flush()
            if reason_out is not None:
                reason_out.append("scope_changed")
            return False

        row.kickoff_send_started_at = now
        row.updated_at = now
        await session.flush()

        if deferred_service_blocks:
            eff_d = (
                service_scope[0]
                if service_scope is not None and service_scope[0] is not None
                else entry_snap.dialogue_id
            )
            eff_t = service_scope[1] if service_scope is not None else entry_snap.topic_id
            apply_res = await apply_service_data_blocks(
                session,
                user=user,
                dialogue_id=eff_d,
                topic_id=eff_t,
                blocks=list(deferred_service_blocks),
            )
            if event_names_out is not None:
                event_names_out.extend(apply_res.event_names)
        return True

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return False


async def finalize_navigation_kickoff_completed(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    claim_token: str,
    in_tx_hook: Callable[[AsyncSession, User], Awaitable[Any]] | None = None,
) -> tuple[bool, Any]:
    """Atomically finalize ``kickoff_running`` -> ``completed`` and optionally run ``in_tx_hook`` (e.g. persist assistant msg + child switch intent)."""
    async def _op(session: AsyncSession, user: User) -> tuple[bool, Any]:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id or row.claim_token != claim_token or row.status != NAV_STATUS_KICKOFF_RUNNING:
            return False, None
        row.status = NAV_STATUS_COMPLETED
        row.claim_token = None
        row.lease_until = None
        row.updated_at = now
        row.completed_at = now
        await session.flush()
        hook_res = None
        if in_tx_hook is not None:
            hook_res = await in_tx_hook(session, user)
        return True, hook_res

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return False, None


async def reconcile_stuck_pending_navigations(
    session_maker: Any,
    *,
    platform: str,
    now: datetime | None = None,
    force_expire_leases: bool = False,
    max_attempts: int = MAX_NAV_KICKOFF_RECOVERY_ATTEMPTS,
) -> int:
    """Reconcile expired leases (or all leases on fresh process startup) without blind duplicate sends."""
    ref_now = now or datetime.utcnow()
    if force_expire_leases:
        expired_cond = PendingTopicNavigation.platform == platform
    else:
        expired_cond = (PendingTopicNavigation.platform == platform) & or_(
            PendingTopicNavigation.lease_until.is_(None),
            PendingTopicNavigation.lease_until <= ref_now,
        )

    total = 0
    async with session_maker() as session:
        # 1. Expired during welcome HTTP send: never blind-retry welcome bubble!
        #    - If no kickoff needed -> uncertain terminal.
        r1 = await session.execute(
            update(PendingTopicNavigation)
            .where(
                expired_cond,
                PendingTopicNavigation.status == NAV_STATUS_SWITCHED,
                PendingTopicNavigation.welcome_send_started_at.is_not(None),
                PendingTopicNavigation.kickoff_needed == False,  # noqa: E712
            )
            .values(
                status=NAV_STATUS_UNCERTAIN,
                welcome_needed=False,
                claim_token=None,
                lease_until=None,
                error_details="welcome_lease_expired_after_send_started_uncertain",
                updated_at=ref_now,
                completed_at=ref_now,
            )
        )
        total += int(getattr(r1, "rowcount", 0) or 0)

        #    - If kickoff IS needed -> skip re-sending welcome, advance to welcome_sent so kickoff still recovers.
        stuck_welcomes_with_kickoff = (
            await session.scalars(
                select(PendingTopicNavigation).where(
                    expired_cond,
                    PendingTopicNavigation.status == NAV_STATUS_SWITCHED,
                    PendingTopicNavigation.welcome_send_started_at.is_not(None),
                    PendingTopicNavigation.kickoff_needed == True,  # noqa: E712
                )
            )
        ).all()
        for row in stuck_welcomes_with_kickoff:
            if row.target_kind == "topic" and row.kickoff_kind == "first_entry" and row.target_dialogue_id is not None and row.target_topic_id is not None:
                await record_topic_welcome_shown(session, int(row.user_id), int(row.target_dialogue_id), int(row.target_topic_id))
            row.welcome_needed = False
            row.status = NAV_STATUS_WELCOME_SENT
            row.claim_token = None
            row.lease_until = None
            row.error_details = "welcome_delivery_uncertain_no_resend_continuing_kickoff"
            row.updated_at = ref_now
            total += 1

        # 2. Expired during kickoff AFTER kickoff_send_started_at -> uncertain terminal (no duplicate AI send!)
        r2 = await session.execute(
            update(PendingTopicNavigation)
            .where(
                expired_cond,
                PendingTopicNavigation.status == NAV_STATUS_KICKOFF_RUNNING,
                PendingTopicNavigation.kickoff_send_started_at.is_not(None),
            )
            .values(
                status=NAV_STATUS_UNCERTAIN,
                claim_token=None,
                lease_until=None,
                error_details="kickoff_lease_expired_after_send_started_uncertain",
                updated_at=ref_now,
                completed_at=ref_now,
            )
        )
        total += int(getattr(r2, "rowcount", 0) or 0)

        # 3. Expired during kickoff BEFORE kickoff_send_started_at with recovery budget -> return to kickoff_queued
        r3 = await session.execute(
            update(PendingTopicNavigation)
            .where(
                expired_cond,
                PendingTopicNavigation.status == NAV_STATUS_KICKOFF_RUNNING,
                PendingTopicNavigation.kickoff_send_started_at.is_(None),
                PendingTopicNavigation.kickoff_attempts < max_attempts,
            )
            .values(
                status=NAV_STATUS_KICKOFF_QUEUED,
                claim_token=None,
                lease_until=None,
                error_details="recovered_pre_send_kickoff_interruption",
                updated_at=ref_now,
            )
        )
        total += int(getattr(r3, "rowcount", 0) or 0)

        # 4. Expired during kickoff BEFORE kickoff_send_started_at at limit -> uncertain
        r4 = await session.execute(
            update(PendingTopicNavigation)
            .where(
                expired_cond,
                PendingTopicNavigation.status == NAV_STATUS_KICKOFF_RUNNING,
                PendingTopicNavigation.kickoff_send_started_at.is_(None),
                PendingTopicNavigation.kickoff_attempts >= max_attempts,
            )
            .values(
                status=NAV_STATUS_UNCERTAIN,
                claim_token=None,
                lease_until=None,
                error_details="kickoff_recovery_limit_reached",
                updated_at=ref_now,
                completed_at=ref_now,
            )
        )
        total += int(getattr(r4, "rowcount", 0) or 0)

        # 5a. Expired during gate prompt send AFTER gate_prompt_send_started_at (before mark_navigation_gate_prompt_sent):
        #     Release dead lease WITHOUT re-sending prompt (prevent blind duplicate prompt), keeping it eligible for FSM rehydration.
        r5_gate_started = await session.execute(
            update(PendingTopicNavigation)
            .where(
                expired_cond,
                PendingTopicNavigation.claim_token.is_not(None),
                PendingTopicNavigation.status == NAV_STATUS_AWAITING_GATE,
                PendingTopicNavigation.gate_prompt_send_started_at.is_not(None),
                PendingTopicNavigation.gate_prompt_sent_at.is_(None),
            )
            .values(
                claim_token=None,
                lease_until=None,
                error_details="gate_prompt_delivery_started_before_crash_no_resend",
                updated_at=ref_now,
            )
        )
        total += int(getattr(r5_gate_started, "rowcount", 0) or 0)

        # 5b. Release expired leases on pre-send phases (intent_saved, switched before welcome, welcome_sent, kickoff_queued, unprompted awaiting_gate)
        r5 = await session.execute(
            update(PendingTopicNavigation)
            .where(
                expired_cond,
                PendingTopicNavigation.claim_token.is_not(None),
                PendingTopicNavigation.status.in_((
                    NAV_STATUS_INTENT_SAVED,
                    NAV_STATUS_SWITCHED,
                    NAV_STATUS_WELCOME_SENT,
                    NAV_STATUS_KICKOFF_QUEUED,
                    NAV_STATUS_AWAITING_GATE,
                )),
            )
            .values(
                claim_token=None,
                lease_until=None,
                updated_at=ref_now,
            )
        )
        total += int(getattr(r5, "rowcount", 0) or 0)

        await session.commit()
    return total


async def find_prompted_gate_navigations_batch(
    session_maker: Any,
    *,
    platform: str,
    after_id: int = 0,
    batch_size: int = DEFAULT_PROMPTED_GATE_BATCH_SIZE,
) -> list[NavigationSnapshot]:
    """Keyset-paginated (`id > after_id`) query for all ``awaiting_gate`` rows whose prompt send started/completed."""
    async with session_maker() as session:
        stmt = (
            select(PendingTopicNavigation)
            .where(
                PendingTopicNavigation.platform == platform,
                PendingTopicNavigation.status == NAV_STATUS_AWAITING_GATE,
                PendingTopicNavigation.claim_token.is_(None),
                PendingTopicNavigation.id > int(after_id),
                or_(
                    PendingTopicNavigation.gate_prompt_sent_at.is_not(None),
                    PendingTopicNavigation.gate_prompt_send_started_at.is_not(None),
                ),
            )
            .order_by(PendingTopicNavigation.id.asc())
            .limit(max(1, int(batch_size)))
        )
        rows = (await session.scalars(stmt)).all()
        return [to_navigation_snapshot(r) for r in rows]


async def find_due_pending_navigations(
    session_maker: Any,
    *,
    platform: str,
    grace_seconds: float = DEFAULT_NAV_RECOVERY_GRACE_SECONDS,
    include_prompted_gates: bool = False,
    after_id: int = 0,
    limit: int = 20,
    now: datetime | None = None,
) -> list[NavigationSnapshot]:
    """Return unleased unfinished navigations ready for recovery (supports keyset pagination via ``after_id``)."""
    ref_now = now or datetime.utcnow()
    cutoff = ref_now - timedelta(seconds=max(0.0, float(grace_seconds)))

    gate_cond = (
        PendingTopicNavigation.status == NAV_STATUS_AWAITING_GATE
        if include_prompted_gates
        else (
            (PendingTopicNavigation.status == NAV_STATUS_AWAITING_GATE)
            & PendingTopicNavigation.gate_prompt_sent_at.is_(None)
            & PendingTopicNavigation.gate_prompt_send_started_at.is_(None)
        )
    )

    async with session_maker() as session:
        stmt = (
            select(PendingTopicNavigation)
            .where(
                PendingTopicNavigation.platform == platform,
                PendingTopicNavigation.claim_token.is_(None),
                PendingTopicNavigation.id > int(after_id),
                PendingTopicNavigation.updated_at <= cutoff,
                or_(
                    PendingTopicNavigation.status.in_((
                        NAV_STATUS_INTENT_SAVED,
                        NAV_STATUS_SWITCHED,
                        NAV_STATUS_WELCOME_SENT,
                        NAV_STATUS_KICKOFF_QUEUED,
                    )),
                    gate_cond,
                ),
            )
            .order_by(PendingTopicNavigation.id.asc())
            .limit(limit)
        )
        rows = (await session.scalars(stmt)).all()
        return [to_navigation_snapshot(r) for r in rows]


async def claim_pending_navigation_for_recovery(
    session_maker: Any,
    nav_id: int,
    *,
    user_id: int,
    allow_prompted_gate: bool = False,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
) -> NavigationSnapshot | None:
    """Atomically claim an unleased ``PendingTopicNavigation`` row for recovery under ``run_user_transaction``."""
    async def _op(session: AsyncSession, user: User) -> NavigationSnapshot | None:
        now = datetime.utcnow()
        row = await session.get(PendingTopicNavigation, nav_id)
        if row is None or row.user_id != user_id or row.status in TERMINAL_NAV_STATUSES:
            return None
        if row.claim_token is not None and row.lease_until is not None and row.lease_until > now:
            return None
        is_prompted_gate = row.status == NAV_STATUS_AWAITING_GATE and (
            row.gate_prompt_sent_at is not None or row.gate_prompt_send_started_at is not None
        )
        if is_prompted_gate and not allow_prompted_gate:
            return None

        if row.status == NAV_STATUS_INTENT_SAVED:
            if not await is_ai_turn_scope_current(session, user_id, source_snapshot_of(row), user=user):
                row.status = NAV_STATUS_SUPERSEDED
                row.claim_token = None
                row.lease_until = None
                row.error_details = "source_scope_superseded_before_recovery"
                row.updated_at = now
                row.completed_at = now
                await session.flush()
                mark_navigation_locally_superseded((int(row.id),))
                return None
        else:
            entry_snap = entry_snapshot_of(row)
            if entry_snap is None or not await is_ai_turn_scope_current(session, user_id, entry_snap, user=user):
                row.status = NAV_STATUS_SUPERSEDED
                row.claim_token = None
                row.lease_until = None
                row.error_details = "entry_scope_superseded_before_recovery"
                row.updated_at = now
                row.completed_at = now
                await session.flush()
                mark_navigation_locally_superseded((int(row.id),))
                return None

        if is_prompted_gate:
            # Prompt already delivered / started before crash; return snapshot without taking a worker lease
            return to_navigation_snapshot(row)

        token = uuid.uuid4().hex
        row.claim_token = token
        row.lease_until = now + timedelta(seconds=lease_seconds)
        row.updated_at = now
        await session.flush()
        return to_navigation_snapshot(row)

    try:
        return await run_user_transaction(session_maker, user_id, _op)
    except ValueError:
        return None
