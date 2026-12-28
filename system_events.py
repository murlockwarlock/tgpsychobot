"""Canonical synthetic system messages for AI dialogue history."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import re
from typing import Any

from sqlalchemy import func, select

SYSTEM_EVENT_ROLE = "system_event"
log = logging.getLogger(__name__)


class ScopeVerificationError(RuntimeError):
    """Raised when the user's current dialogue/topic navigation epoch cannot be verified from DB."""


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class AITurnScopeSnapshot:
    """Canonical fail-closed snapshot of a user's navigation epoch at AI-turn start.

    Combines ``(dialogue_id, topic_id)`` with ``last_system_event_id`` — the
    monotonically increasing primary key of the user's latest ``role='system_event'``
    row in ``messages`` (``0`` when zero ``system_event`` rows exist in DB).
    ``None`` is never permitted for ``dialogue_id`` or ``last_system_event_id``.
    """

    dialogue_id: int
    topic_id: int | None
    last_system_event_id: int

    def __post_init__(self) -> None:
        if not _is_strict_int(self.dialogue_id):
            raise ScopeVerificationError(f"Invalid snapshot dialogue_id: {self.dialogue_id!r}")
        if self.topic_id is not None and not _is_strict_int(self.topic_id):
            raise ScopeVerificationError(f"Invalid snapshot topic_id: {self.topic_id!r}")
        if not _is_strict_int(self.last_system_event_id) or self.last_system_event_id < 0:
            raise ScopeVerificationError(
                f"Invalid snapshot last_system_event_id: {self.last_system_event_id!r}"
            )


async def get_latest_user_system_event_id(session, user_id: int) -> int:
    """Return ``COALESCE(MAX(messages.id), 0)`` for ``role='system_event'``.

    Distinguishes ``0`` (verified absence of prior system events) from inability
    to read DB state (raises ``ScopeVerificationError``, never fails open).
    """
    if session is None or not _is_strict_int(user_id):
        raise ScopeVerificationError(f"Cannot query system_event epoch: session={session!r}, user_id={user_id!r}")
    from database import Message

    stmt = select(func.coalesce(func.max(Message.id), 0)).where(
        Message.user_id == user_id,
        Message.role == SYSTEM_EVENT_ROLE,
    )
    try:
        if hasattr(session, "scalar"):
            latest_id = await session.scalar(stmt)
        elif hasattr(session, "execute"):
            res = await session.execute(stmt)
            latest_id = res.scalar_one_or_none()
        else:
            raise ScopeVerificationError("Session lacks scalar/execute methods")
    except ScopeVerificationError:
        raise
    except Exception as exc:
        raise ScopeVerificationError(
            f"DB failure reading latest system_event epoch for user_id={user_id}: {exc}"
        ) from exc

    if not _is_strict_int(latest_id) or latest_id < 0:
        raise ScopeVerificationError(
            f"Non-integer system_event epoch {latest_id!r} returned for user_id={user_id}"
        )
    return int(latest_id)


async def capture_ai_turn_scope_snapshot(
    session,
    user: Any = None,
    *,
    user_id: int | None = None,
    expected_dialogue_id: int | None = None,
    expected_topic_id: int | None = None,
    use_expected_topic: bool = False,
    expected_system_event_id: int | None = None,
) -> AITurnScopeSnapshot:
    """Capture a verified, fail-closed turn scope snapshot before an outbound AI call.

    Raises ``ScopeVerificationError`` if the user row or ``system_event`` epoch cannot
    be authoritatively confirmed from ``session``.
    """
    if session is None:
        raise ScopeVerificationError("Cannot capture AI turn scope snapshot without a DB session")

    db_user = user
    eff_user_id = user_id if _is_strict_int(user_id) else (getattr(db_user, "id", None) if db_user is not None else user_id)
    if db_user is None:
        if not _is_strict_int(eff_user_id) or not hasattr(session, "get"):
            raise ScopeVerificationError(f"Cannot resolve user for scope snapshot: user_id={eff_user_id!r}")
        from database import User

        try:
            db_user = await session.get(User, eff_user_id)
        except Exception as exc:
            raise ScopeVerificationError(f"DB failure loading user {eff_user_id} for snapshot: {exc}") from exc

    if db_user is None:
        raise ScopeVerificationError(f"User {eff_user_id!r} not found while capturing AI turn snapshot")

    if not _is_strict_int(eff_user_id):
        raise ScopeVerificationError(f"Invalid user.id {eff_user_id!r} while capturing AI turn snapshot")

    dialogue_id = (
        expected_dialogue_id
        if expected_dialogue_id is not None
        else getattr(db_user, "current_dialogue_id", None)
    )
    if not _is_strict_int(dialogue_id):
        raise ScopeVerificationError(f"Invalid dialogue_id {dialogue_id!r} for user_id={eff_user_id}")

    topic_id = (
        expected_topic_id
        if use_expected_topic
        else getattr(db_user, "current_topic_id", None)
    )
    if topic_id is not None and not _is_strict_int(topic_id):
        raise ScopeVerificationError(f"Invalid topic_id {topic_id!r} for user_id={eff_user_id}")

    if expected_system_event_id is not None:
        if not _is_strict_int(expected_system_event_id) or expected_system_event_id < 0:
            raise ScopeVerificationError(
                f"Invalid expected_system_event_id {expected_system_event_id!r} for user_id={eff_user_id}"
            )
        last_event_id = int(expected_system_event_id)
    else:
        last_event_id = await get_latest_user_system_event_id(session, eff_user_id)

    return AITurnScopeSnapshot(
        dialogue_id=int(dialogue_id),
        topic_id=int(topic_id) if topic_id is not None else None,
        last_system_event_id=int(last_event_id),
    )


async def try_capture_ai_turn_scope_snapshot(
    session,
    user: Any = None,
    *,
    user_id: int | None = None,
    expected_dialogue_id: int | None = None,
    expected_topic_id: int | None = None,
    use_expected_topic: bool = False,
    expected_system_event_id: int | None = None,
) -> AITurnScopeSnapshot | None:
    """Attempt snapshot capture; log error and return ``None`` on failure.

    Because ``is_ai_turn_scope_current(..., None)`` is strictly ``False``,
    a ``None`` snapshot guarantees fail-closed blocking of ``SWITCH_TOPIC``.
    """
    try:
        return await capture_ai_turn_scope_snapshot(
            session,
            user,
            user_id=user_id,
            expected_dialogue_id=expected_dialogue_id,
            expected_topic_id=expected_topic_id,
            use_expected_topic=use_expected_topic,
            expected_system_event_id=expected_system_event_id,
        )
    except Exception as exc:
        log.warning(
            "Failed to capture AI turn scope snapshot (fail-closed) user_id=%s: %s",
            getattr(user, "id", user_id),
            exc,
        )
        return None


async def is_ai_turn_scope_current(
    session,
    user_id: int,
    snapshot: AITurnScopeSnapshot | None,
    *,
    user: Any = None,
) -> bool:
    """Fail-closed verification that no navigation or dialogue reset occurred since ``snapshot``."""
    if not isinstance(snapshot, AITurnScopeSnapshot):
        return False
    if (
        not _is_strict_int(snapshot.dialogue_id)
        or (snapshot.topic_id is not None and not _is_strict_int(snapshot.topic_id))
        or not _is_strict_int(snapshot.last_system_event_id)
        or snapshot.last_system_event_id < 0
    ):
        return False
    if session is None or not _is_strict_int(user_id):
        return False

    db_user = user
    if db_user is None:
        if not hasattr(session, "get"):
            return False
        from database import User

        try:
            db_user = await session.get(User, user_id)
        except Exception as exc:
            log.warning("Fail-closed scope check: failed loading user_id=%s: %s", user_id, exc)
            return False

    if db_user is None:
        return False

    cur_dialogue_id = getattr(db_user, "current_dialogue_id", None)
    cur_topic_id = getattr(db_user, "current_topic_id", None)
    if not _is_strict_int(cur_dialogue_id) or cur_dialogue_id != snapshot.dialogue_id:
        return False
    if (cur_topic_id is not None and not _is_strict_int(cur_topic_id)) or cur_topic_id != snapshot.topic_id:
        return False

    try:
        current_event_id = await get_latest_user_system_event_id(session, user_id)
    except Exception as exc:
        log.warning("Fail-closed scope check: failed reading system_event epoch user_id=%s: %s", user_id, exc)
        return False

    return current_event_id == snapshot.last_system_event_id


async def record_system_event(
    session,
    *,
    user_id: int,
    dialogue_id: int,
    topic_id: int | None,
    text: str,
):
    """Persist a synthetic system event into messages table with role='system_event'."""
    from database import Message
    msg = Message(
        user_id=user_id,
        dialogue_id=dialogue_id,
        topic_id=topic_id,
        role=SYSTEM_EVENT_ROLE,
        content=text,
    )
    session.add(msg)
    await session.flush()
    return msg


async def record_navigation_system_event(
    session,
    *,
    user_id: int,
    dialogue_id: int,
    topic_id: int | None,
    text: str,
):
    """Persist a navigation system event into messages table with role='system_event'."""
    return await record_system_event(
        session,
        user_id=user_id,
        dialogue_id=dialogue_id,
        topic_id=topic_id,
        text=text,
    )


def sanitize_synthetic_text_fragment(value: str | None) -> str:
    """Sanitize arbitrary text for inclusion in synthetic system events.

    Escapes backslashes, quotes, square brackets, parentheses and replaces
    newlines/tabs with spaces to prevent prompt injection / markup corruption.
    """
    value = value if isinstance(value, str) else ""
    value = value.replace("\\", "\\\\")
    value = re.sub(r"[\r\n\t]+", " ", value)
    for character in ('"', "[", "]", "(", ")"):
        value = value.replace(character, f"\\{character}")
    return value.strip()


def build_topic_auto_start_system_message(topic_name: str | None) -> str:
    """Build canonical hidden event message for topic auto-start."""
    sanitized_name = sanitize_synthetic_text_fragment(topic_name)
    return f'[СИСТЕМНОЕ СООБЩЕНИЕ: Пользователь выбрал тему "{sanitized_name}"]'


def build_topic_resume_system_message(topic_name: str | None) -> str:
    """Build canonical hidden event message for topic resume."""
    sanitized_name = sanitize_synthetic_text_fragment(topic_name)
    return f'[СИСТЕМНОЕ СООБЩЕНИЕ: Пользователь вернулся к теме "{sanitized_name}"]'


def build_main_dialogue_resume_system_message() -> str:
    """Build canonical hidden event message for main dialogue return/resume."""
    return '[СИСТЕМНОЕ СООБЩЕНИЕ: Пользователь вернулся в общий режим диалога]'


def build_media_template_issued_system_message(
    template_name: str | None,
    fields: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Build canonical neutral system event for a confirmed rendered media template issuance."""
    sanitized_name = sanitize_synthetic_text_fragment(template_name) or "шаблон"
    parts: list[str] = []
    for entry in fields or ():
        raw_value = entry.get("value")
        if raw_value is None:
            continue
        sanitized_value = sanitize_synthetic_text_fragment(str(raw_value))
        if not sanitized_value:
            continue
        raw_label = entry.get("label") or entry.get("key") or ""
        sanitized_label = sanitize_synthetic_text_fragment(str(raw_label)) or "поле"
        parts.append(f'{sanitized_label}: "{sanitized_value}"')
    if parts:
        return f'[СИСТЕМНОЕ СООБЩЕНИЕ: Выдан документ по шаблону "{sanitized_name}" ({", ".join(parts)})]'
    return f'[СИСТЕМНОЕ СООБЩЕНИЕ: Выдан документ по шаблону "{sanitized_name}"]'


def build_media_template_suppressed_system_message(
    template_name: str | None,
    fields: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Build transient canonical system note when a duplicate rendered-template issuance is suppressed."""
    sanitized_name = sanitize_synthetic_text_fragment(template_name) or "шаблон"
    parts: list[str] = []
    for entry in fields or ():
        raw_value = entry.get("value")
        if raw_value is None:
            continue
        sanitized_value = sanitize_synthetic_text_fragment(str(raw_value))
        if not sanitized_value:
            continue
        raw_label = entry.get("label") or entry.get("key") or ""
        sanitized_label = sanitize_synthetic_text_fragment(str(raw_label)) or "поле"
        parts.append(f'{sanitized_label}: "{sanitized_value}"')
    spec = f'"{sanitized_name}" ({", ".join(parts)})' if parts else f'"{sanitized_name}"'
    return (
        f'[СИСТЕМНОЕ СООБЩЕНИЕ: Повторная отправка документа по шаблону {spec} отменена, '
        'так как документ с этими же данными уже был выдан ранее в этом диалоге. '
        'Не используй RENDER_IMG_MEDIA и не пиши, что только что отправил новый документ. '
        'Ответь пользователю на его сообщение согласно промпту темы; '
        'если ему нужен документ с другими данными, предложи указать их.]'
    )
