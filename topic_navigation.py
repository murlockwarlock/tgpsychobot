"""Canonical Telegram callback helpers for topic list/editor pagination."""

from __future__ import annotations

import re
from typing import Any, Mapping

_TOPIC_PAGE_SUFFIX_RE = re.compile(r"_p_(\d+)$")
TOPIC_LIST_PAGE_STATE_KEY = "topic_list_page"


def normalize_topic_page(page: Any) -> int:
    try:
        parsed = int(page)
    except (TypeError, ValueError):
        return 0
    return parsed if parsed > 0 else 0


def append_topic_page(callback_data: str, page: Any) -> str:
    """Append canonical `_p_<page>` suffix only when page > 0."""
    normalized = normalize_topic_page(page)
    return f"{callback_data}_p_{normalized}" if normalized > 0 else callback_data


def split_topic_page(callback_data: str | None) -> tuple[str, int]:
    """Split optional trailing `_p_<page>` suffix into `(base_callback, page)`."""
    raw = callback_data or ""
    match = _TOPIC_PAGE_SUFFIX_RE.search(raw)
    if not match:
        return raw, 0
    return raw[:match.start()], normalize_topic_page(match.group(1))


def topic_list_callback(page: Any = 0) -> str:
    return f"admin_topics_page_{normalize_topic_page(page)}"


def topic_edit_callback(topic_id: int, page: Any = 0) -> str:
    return append_topic_page(f"edit_topic_{int(topic_id)}", page)


def topic_languages_callback(topic_id: int, locale: str = "ru", page: Any = 0) -> str:
    return f"ca:view:topic:{int(topic_id)}:{locale or 'ru'}:{normalize_topic_page(page)}"


def topic_page_from_state_data(data: Mapping[str, Any] | None) -> int:
    if not data:
        return 0
    return normalize_topic_page(data.get(TOPIC_LIST_PAGE_STATE_KEY, 0))
