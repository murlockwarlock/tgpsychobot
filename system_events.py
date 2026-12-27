"""Canonical synthetic system messages for AI dialogue history."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any

from sqlalchemy import func, select

SYSTEM_EVENT_ROLE = "system_event"


@dataclass(frozen=True)
class AITurnScopeSnapshot:
    """Canonical snapshot of a user's dialogue/topic navigation epoch at AI-turn start.

    Combines ``(dialogue_id, topic_id)`` with ``last_system_event_id`` — the
    monotonically increasing primary key of the user's latest ``role='system_event'``
    row in ``messages``. Because every canonical topic switch and main-dialogue
    transition appends a navigation ``system_event`` row (and dialogue resets
    increment ``dialogue_id``), this detects ABA races (Topic A -> Topic B -> Topic A)
    across ``reset``, ``topic``, and ``global`` memory modes without introducing
    a parallel counter table.
    """

    dialogue_id: int | None
    topic_id: int | None
    last_system_event_id: int | None = None


async def get_latest_user_system_event_id(session, user_id: int) -> int | None:
    """Return ``COALESCE(MAX(messages.id), 0)`` for ``role='system_event'`` or ``None`` if unavailable."""
    if session is None or not hasattr(session, "scalar"):
        return None
    from database import Message

    try:
        latest_id = await session.scalar(
            select(func.coalesce(func.max(Message.id), 0)).where(
                Message.user_id == user_id,
                Message.role == SYSTEM_EVENT_ROLE,
            )
        )
    except Exception:
        return None
    return latest_id if isinstance(latest_id, int) and not isinstance(latest_id, bool) else None


async def capture_ai_turn_scope_snapshot(
    session,
    user: Any,
    *,
    expected_dialogue_id: int | None = None,
    expected_topic_id: int | None = None,
     use_expected_topic: bool = False,
    expected_system_event_id: int | None = None,
) -> AITurnScopeSnapshot | None:
    """Capture canonical turn scope snapshot before an outbound conversational AI call."""
    if user is None and expected_dialogue_id is None and not use_expected_topic:
        return None
    dialogue_id = (
        expected_dialogue_id
        if expected_dialogue_id is not None
        else getattr(user, "current_dialogue_id", None)
    )
    topic_id = (
        expected_topic_id
        if use_expected_topic
        else getattr(user, "current_topic_id", None)
    )
    user_id = getattr(user, "id", None)
    if expected_system_event_id is not None:
        last_event_id: int | None = int(expected_system_event_id)
    elif isinstance(user_id, int):
        last_event_id = await get_latest_user_system_event_id(session, user_id)
    else:
        last_event_id = None
    return AITurnScopeSnapshot(
        dialogue_id=dialogue_id,
        topic_id=topic_id,
        last_system_event_id=last_event_id,
    )


async def is_ai_turn_scope_current(
    session,
    user_id: int,
    snapshot: AITurnScopeSnapshot | None,
    *,
    user: Any = None,
) -> bool:
    """Verify that no navigation or dialogue reset occurred since ``snapshot`` was captured."""
    if snapshot is None:
        return True
    db_user = user
    if db_user is None:
        if session is None or not hasattr(session, "get"):
            return True
        from database import User

        db_user = await session.get(User, user_id)
    if db_user is None:
        return False
    if snapshot.dialogue_id is not None and getattr(db_user, "current_dialogue_id", None) != snapshot.dialogue_id:
        return False
    if getattr(db_user, "current_topic_id", None) != snapshot.topic_id:
        return False
    if snapshot.last_system_event_id is not None:
        current_event_id = await get_latest_user_system_event_id(session, user_id)
        if current_event_id is not None and current_event_id != snapshot.last_system_event_id:
            return False
    return True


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
