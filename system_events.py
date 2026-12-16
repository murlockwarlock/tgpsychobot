"""Canonical synthetic system messages for AI dialogue history."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import re
from typing import Any

SYSTEM_EVENT_ROLE = "system_event"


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
