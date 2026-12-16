from __future__ import annotations

import asyncio
from datetime import date, datetime
import html
import math
import re
import tempfile  # noqa: F401 - preserved for monkeypatching in tests/test_max_ai_logs_ui.py
from pathlib import Path
from typing import Any, Collection

from sqlalchemy import func, select

from ..api import MaxApiClient, MaxApiError
from ..formatting import MAX_TRANSPORT_TEXT_LEN
from ..identity import is_max_user_id, max_public_name, max_username, raw_max_user_id
from ..keyboards import (
    admin_ai_log_detail_keyboard,
    admin_ai_logs_date_prompt_keyboard,
    admin_ai_logs_keyboard,
    callback_button,
    inline_keyboard,
    max_ai_logs_list_callback,
)
from ..legacy import AILog, User, async_session_maker
from ..logging_utils import get_bot_logger
from ..time_utils import format_msk
from ai_log_context import (
    ai_log_context_label,
    build_ai_attempt_txt_file,
    format_ai_log_usage_html_lines,
)
from ai_log_export import (
    AI_LOG_STATUS_LABELS,
    AI_LOG_TYPE_LABELS,
    DEFAULT_EXPORT_LOGS_LIMIT,
    MAX_EXPORT_COMPRESSED_BYTES as _DEFAULT_MAX_EXPORT_COMPRESSED_BYTES,
    MAX_EXPORT_UNCOMPRESSED_BYTES as _DEFAULT_MAX_EXPORT_UNCOMPRESSED_BYTES,
    MAX_SELECTED_LOG_IDS,
    ai_log_period_start as _ai_log_period_start,  # noqa: F401 - preserved for tests/test_max_ai_logs_ui.py
    apply_ai_log_filters as _shared_apply_ai_log_filters,
    build_ai_logs_export_next_callback,
    build_ai_logs_export_selected_callback,
    build_max_manifest_entry,
    export_ai_logs_to_zip,
    format_msk_export_window,
    format_period_label,
    parse_ai_logs_compact_callback,
    parse_msk_date_range,
    validate_ai_log_filters,
)

log = get_bot_logger("admin_ai_logs")

PER_PAGE = 8
MAX_AI_LOG_DETAIL_TEXT_LIMIT = 3800
MAX_EXPORT_LOGS_LIMIT = DEFAULT_EXPORT_LOGS_LIMIT
MAX_EXPORT_UNCOMPRESSED_BYTES = _DEFAULT_MAX_EXPORT_UNCOMPRESSED_BYTES
MAX_EXPORT_COMPRESSED_BYTES = _DEFAULT_MAX_EXPORT_COMPRESSED_BYTES

AI_LOGS_SELECTING_STATE = "admin_ai_logs_selecting"
_AI_LOG_SELECTION_LOCKS: dict[int, asyncio.Lock] = {}


def _selection_lock(user_id: int) -> asyncio.Lock:
    lock = _AI_LOG_SELECTION_LOCKS.get(user_id)
    if lock is None:
        lock = asyncio.Lock()
        _AI_LOG_SELECTION_LOCKS[user_id] = lock
    return lock
AI_LOGS_DATE_RANGE_STATE = "admin_ai_logs_date_range"
_ACTIVE_AI_LOG_EXPORTS: set[tuple[int, int]] = set()


def _format_byte_limit(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024 * 1024 and num_bytes % (1024 * 1024 * 1024) == 0:
        return f"{num_bytes // (1024 * 1024 * 1024)} ГБ"
    if num_bytes >= 1024 * 1024:
        mb = num_bytes / (1024 * 1024)
        return f"{int(mb)} МБ" if mb.is_integer() else f"{mb:.1f} МБ"
    if num_bytes >= 1024:
        kb = num_bytes / 1024
        return f"{int(kb)} КБ" if kb.is_integer() else f"{kb:.1f} КБ"
    return f"{num_bytes} Б"


def validate_filters(
    period: str,
    request_type: str = "all",
    status: str = "all",
    *,
    date_from: date | None = None,
    date_to: date | None = None,
) -> bool:
    return validate_ai_log_filters(
        period,
        request_type,
        status,
        date_from=date_from,
        date_to=date_to,
        allow_custom=True,
    )


def _ai_log_platform(log_entry: AILog) -> str | None:
    platform = str(getattr(log_entry, "platform", "") or "").strip().lower()
    if platform in {"telegram", "max"}:
        return platform
    if log_entry.user_id is None:
        return None
    return "max" if is_max_user_id(log_entry.user_id) else "telegram"


def _ai_log_platform_label(log_entry: AILog) -> str:
    return {"telegram": "Telegram", "max": "MAX"}.get(_ai_log_platform(log_entry), "не зафиксирована")


def _ai_log_display_user_id(log_entry: AILog) -> int | None:
    if _ai_log_platform(log_entry) == "max" and log_entry.user_id is not None:
        return raw_max_user_id(log_entry.user_id)
    return log_entry.user_id


def _ai_log_user_filter_label(user_id: int) -> str:
    if is_max_user_id(user_id):
        return f"ID max: {raw_max_user_id(user_id)}"
    return f"ID {user_id}"


def _apply_ai_log_filters(
    query,
    *,
    filter_user_id: int | None,
    period: str,
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
    selected_ids: Collection[int] | None = None,
    cursor_created_at: datetime | None = None,
    cursor_id: int | None = None,
    cursor_created_at_is_null: bool = False,
):
    return _shared_apply_ai_log_filters(
        query,
        filter_user_id=filter_user_id,
        period=period,
        date_from=date_from,
        date_to=date_to,
        request_type=request_type,
        status=status,
        selected_ids=selected_ids,
        cursor_created_at=cursor_created_at,
        cursor_id=cursor_id,
        cursor_created_at_is_null=cursor_created_at_is_null,
    )


async def _get_state_snapshot(states: Any, user_id: int) -> Any:
    if states is None or not hasattr(states, "get"):
        return None
    return await states.get(user_id)


async def _get_selected_ids(states: Any, user_id: int, filter_user_id: int | None) -> set[int]:
    snapshot = await _get_state_snapshot(states, user_id)
    if not snapshot or snapshot.state not in {AI_LOGS_SELECTING_STATE, AI_LOGS_DATE_RANGE_STATE}:
        return set()
    data = snapshot.data if isinstance(snapshot.data, dict) else {}
    if data.get("scope") != int(filter_user_id or 0):
        return set()
    return {int(item) for item in (data.get("selected_ids") or ())}


async def _save_selected_ids(
    states: Any,
    user_id: int,
    chat_id: int,
    filter_user_id: int | None,
    selected_ids: set[int],
) -> None:
    if states is None or not hasattr(states, "set"):
        return
    await states.set(
        user_id,
        chat_id,
        AI_LOGS_SELECTING_STATE,
        {
            "scope": int(filter_user_id or 0),
            "selected_ids": sorted(int(item) for item in selected_ids),
        },
    )


async def clear_ai_logs_state(
    states: Any,
    user_id: int,
    *,
    chat_id: int | None = None,
    keep_selection: bool = False,
) -> None:
    """Clear MAX AI logs FSM state without disturbing unrelated admin states."""
    snapshot = await _get_state_snapshot(states, user_id)
    if not snapshot:
        return
    if snapshot.state == AI_LOGS_DATE_RANGE_STATE:
        data = snapshot.data if isinstance(snapshot.data, dict) else {}
        if keep_selection and data.get("selecting") and hasattr(states, "set"):
            target_chat_id = chat_id if chat_id is not None else int(getattr(snapshot, "chat_id", 0) or 0)
            await states.set(
                user_id,
                target_chat_id,
                AI_LOGS_SELECTING_STATE,
                {
                    "scope": int(data.get("scope", 0) or 0),
                    "selected_ids": sorted(int(item) for item in (data.get("selected_ids") or ())),
                },
            )
            return
        if hasattr(states, "clear"):
            await states.clear(user_id)
        return
    if snapshot.state == AI_LOGS_SELECTING_STATE and not keep_selection and hasattr(states, "clear"):
        await states.clear(user_id)


def _build_ai_log_file_content(log_entry: AILog) -> str:
    return build_ai_attempt_txt_file(log_entry)


def _safe_truncate_escaped(raw_text: str, max_escaped_len: int, truncation_suffix: str = "...") -> str:
    escaped_full = html.escape(raw_text)
    if len(escaped_full) <= max_escaped_len:
        return escaped_full

    budget = max(0, max_escaped_len - len(truncation_suffix))
    if budget == 0:
        return truncation_suffix[:max_escaped_len]

    low = 0
    high = min(len(raw_text), budget)
    best_k = 0
    while low <= high:
        mid = (low + high) // 2
        escaped_prefix = html.escape(raw_text[:mid])
        if len(escaped_prefix) <= budget:
            best_k = mid
            low = mid + 1
        else:
            high = mid - 1

    return html.escape(raw_text[:best_k]) + truncation_suffix


def _format_bounded_detail_text(log_entry: AILog, user: User | None) -> str:
    platform = _ai_log_platform(log_entry)

    def _esc_meta(val: str | None, max_len: int = 60, default: str = "не указан") -> str:
        if not val:
            return html.escape(default)
        return _safe_truncate_escaped(str(val), max_len, "…")

    if platform == "max":
        max_id = raw_max_user_id(log_entry.user_id) if log_entry.user_id is not None else "не указан"
        comm_name = _esc_meta(user.name if user else None, 60, "Не указано")
        pub_name = _esc_meta(max_public_name(user) if user else None, 60, "Не указано")
        u_name = _esc_meta(max_username(user) if user else None, 60, "не указан")
        identity_lines = [
            "📱 <b>Платформа:</b> MAX",
            f"🆔 <b>ID max:</b> <code>{max_id}</code>",
            f"💬 <b>Имя для общения:</b> {comm_name}",
            f"👤 <b>Имя в max:</b> {pub_name}",
            f"<b>Username:</b> {u_name}",
        ]
        if user and user.tg_user_id:
            identity_lines.append(f"🔗 <b>Telegram ID:</b> <code>{user.tg_user_id}</code>")
    elif platform == "telegram":
        if user:
            uname = f"@{user.username}" if user.username else (user.first_name or user.name or "")
            user_info = f"<b>{_esc_meta(uname, 60, '')}</b> (ID: {log_entry.user_id})"
        else:
            user_info = f"ID: {log_entry.user_id}"
        comm_name = _esc_meta(user.name if user else None, 60, "Не указано")
        identity_lines = [
            "📱 <b>Платформа:</b> Telegram",
            f"👤 <b>Пользователь:</b> {user_info}",
            f"🆔 <b>Telegram ID:</b> <code>{log_entry.user_id if log_entry.user_id is not None else 'не указан'}</code>",
            f"💬 <b>Имя для общения:</b> {comm_name}",
        ]
    else:
        if user:
            uname = f"@{user.username}" if user.username else (user.first_name or user.name or "")
            user_info = f"<b>{_esc_meta(uname, 60, '')}</b> (ID: {log_entry.user_id})"
        else:
            user_info = f"ID: {log_entry.user_id}"
        identity_lines = [
            "📱 <b>Платформа:</b> не зафиксирована",
            f"👤 <b>Пользователь:</b> {user_info}",
            f"🆔 <b>ID:</b> <code>{log_entry.user_id if log_entry.user_id is not None else 'не указан'}</code>",
        ]
        if user and user.name:
            identity_lines.append(f"💬 <b>Имя для общения:</b> {_esc_meta(user.name, 60, '')}")

    lat_text = f"{log_entry.latency_ms / 1000:.2f} сек" if log_entry.latency_ms is not None else "не измерялось"
    usage_lines = format_ai_log_usage_html_lines(log_entry, max_usage_preview=300)
    dt_str = format_msk(log_entry.created_at, "%d-%m-%Y %H:%M:%S МСК")
    log_type = getattr(log_entry, "request_type", "chat") or "chat"

    context_str = _esc_meta(ai_log_context_label(log_entry), 80, "—")
    provider_str = _esc_meta(log_entry.provider, 50, "—")
    model_str = _esc_meta(log_entry.model, 60, "—")
    type_str = _esc_meta(AI_LOG_TYPE_LABELS.get(log_type, log_type), 40, log_type)

    log_status = getattr(log_entry, "status", None) or "success"
    attempt_no = getattr(log_entry, "attempt_no", None) or 1
    attempt_role = getattr(log_entry, "attempt_role", None) or "primary"
    attempt_role_label = "primary" if attempt_role == "primary" else "fallback"
    group_id = getattr(log_entry, "request_group_id", None)
    group_line = f"🔗 <b>Группа запроса:</b> <code>{group_id}</code>\n" if group_id else ""

    if log_status == "error":
        err_type = _esc_meta(getattr(log_entry, "error_type", None), 60, "UnknownError")
        err_msg = _safe_truncate_escaped(getattr(log_entry, "error_message", None) or "не указано", 500, "...")
        err_cls = _esc_meta(getattr(log_entry, "error_classification", None), 60, "не классифицировано")

        header_text = (
            f"❌ <b>Ошибка вызова ИИ #{log_entry.id}</b>\n\n"
            + "\n".join(identity_lines)
            + "\n"
            f"🧾 <b>Тип запроса:</b> {type_str}\n"
            f"📍 <b>Контекст:</b> {context_str}\n"
            f"{group_line}"
            f"🤖 <b>Провайдер:</b> <b>{provider_str}</b> (Попытка {attempt_no} / {attempt_role_label})\n"
            f"🧠 <b>Модель:</b> <code>{model_str}</code>\n"
            f"⏱ <b>Время до ошибки:</b> <code>{lat_text}</code>\n"
            f"{usage_lines}"
            f"📅 <b>Дата вызова:</b> {dt_str}\n\n"
            f"🚨 <b>Ошибка приложения:</b>\n"
            f"<code>{err_type}</code>: <code>{err_msg}</code>\n\n"
            f"🏷 <b>Классификация ошибки:</b>\n"
            f"<code>{err_cls}</code>\n\n"
        )
        diag_json = getattr(log_entry, "diagnostics_json", None)
        if diag_json:
            diag_preview = _safe_truncate_escaped(diag_json, 500, "...")
            header_text += f"🔬 <b>Диагностика:</b>\n<code>{diag_preview}</code>\n\n"

        section1_prefix = "📤 <b>Полный payload запроса (превью):</b>\n<code>"
        section1_suffix = "</code>\n\n"
        section2_prefix = "📥 <b>Сырой ответ провайдера (Raw Response / Payload):</b>\n<code>"
        section2_suffix = "</code>"

        overhead = (
            len(header_text)
            + len(section1_prefix) + len(section1_suffix)
            + len(section2_prefix) + len(section2_suffix)
        )
        available_budget = max(90, MAX_AI_LOG_DETAIL_TEXT_LIMIT - overhead)

        raw_payload = log_entry.request_payload
        raw_response = getattr(log_entry, "provider_response_payload", None) or log_entry.raw_response or ""

        if not raw_payload:
            payload_preview = "не зафиксирован"
            payload_cost = len(payload_preview)
        else:
            max_p = min(700, max(30, int(available_budget * 0.35)))
            payload_preview = _safe_truncate_escaped(raw_payload, max_p, "...")
            payload_cost = len(payload_preview)

        rem_after_payload = max(40, available_budget - payload_cost)
        raw_preview = _safe_truncate_escaped(
            raw_response,
            rem_after_payload,
            "\n\n[...] (Полный сырой файл скачайте по кнопке ниже)",
        )

        final_text = (
            header_text
            + section1_prefix
            + payload_preview
            + section1_suffix
            + section2_prefix
            + raw_preview
            + section2_suffix
        )

        if len(final_text) > MAX_AI_LOG_DETAIL_TEXT_LIMIT:
            excess = len(final_text) - MAX_AI_LOG_DETAIL_TEXT_LIMIT
            tighter_raw_budget = max(10, rem_after_payload - excess)
            raw_preview = _safe_truncate_escaped(
                raw_response,
                tighter_raw_budget,
                "\n\n[...] (Полный сырой файл скачайте по кнопке ниже)",
            )
            final_text = (
                header_text
                + section1_prefix
                + payload_preview
                + section1_suffix
                + section2_prefix
                + raw_preview
                + section2_suffix
            )
        return final_text

    header_text = (
        f"📄 <b>Детали лога ИИ #{log_entry.id}</b>\n\n"
        + "\n".join(identity_lines)
        + "\n"
        f"🧾 <b>Тип запроса:</b> {type_str}\n"
        f"📍 <b>Контекст:</b> {context_str}\n"
        f"{group_line}"
        f"🤖 <b>Провайдер:</b> <b>{provider_str}</b> (Попытка {attempt_no} / {attempt_role_label})\n"
        f"🧠 <b>Модель:</b> <code>{model_str}</code>\n"
        f"⏱ <b>Время ответа:</b> <code>{lat_text}</code>\n"
        f"{usage_lines}"
        f"📅 <b>Дата вызова:</b> {dt_str}\n\n"
    )

    section1_prefix = "📤 <b>Полный payload запроса (превью):</b>\n<code>"
    section1_suffix = "</code>\n\n"
    section2_prefix = "🤖 <b>Сырой ответ модели (Raw LLM Output):</b>\n<code>"
    section2_suffix = "</code>\n\n"
    section3_prefix = "💬 <b>Текст ответа пользователю (Clean Text):</b>\n<code>"
    section3_suffix = "</code>"

    overhead = (
        len(header_text)
        + len(section1_prefix) + len(section1_suffix)
        + len(section2_prefix) + len(section2_suffix)
        + len(section3_prefix) + len(section3_suffix)
    )
    available_budget = max(90, MAX_AI_LOG_DETAIL_TEXT_LIMIT - overhead)

    raw_payload = log_entry.request_payload
    raw_response = log_entry.raw_response or ""
    clean_text = log_entry.clean_text or ""

    if not raw_payload:
        payload_preview = "не зафиксирован"
        payload_cost = len(payload_preview)
    else:
        max_p = min(700, max(30, int(available_budget * 0.25)))
        payload_preview = _safe_truncate_escaped(raw_payload, max_p, "...")
        payload_cost = len(payload_preview)

    rem_after_payload = max(60, available_budget - payload_cost)

    clean_escaped = html.escape(clean_text)
    max_c = min(900, max(30, int(rem_after_payload * 0.35)))
    if len(clean_escaped) <= max_c:
        clean_preview = clean_escaped
    else:
        clean_preview = _safe_truncate_escaped(clean_text, max_c, "...")
    clean_cost = len(clean_preview)

    raw_budget = max(30, rem_after_payload - clean_cost)
    raw_preview = _safe_truncate_escaped(
        raw_response,
        raw_budget,
        "\n\n[...] (Полный сырой файл скачайте по кнопке ниже)",
    )

    final_text = (
        header_text
        + section1_prefix
        + payload_preview
        + section1_suffix
        + section2_prefix
        + raw_preview
        + section2_suffix
        + section3_prefix
        + clean_preview
        + section3_suffix
    )

    if len(final_text) > MAX_AI_LOG_DETAIL_TEXT_LIMIT:
        excess = len(final_text) - MAX_AI_LOG_DETAIL_TEXT_LIMIT
        tighter_raw_budget = max(10, raw_budget - excess)
        raw_preview = _safe_truncate_escaped(
            raw_response,
            tighter_raw_budget,
            "\n\n[...] (Полный сырой файл скачайте по кнопке ниже)",
        )
        final_text = (
            header_text
            + section1_prefix
            + payload_preview
            + section1_suffix
            + section2_prefix
            + raw_preview
            + section2_suffix
            + section3_prefix
            + clean_preview
            + section3_suffix
        )
        if len(final_text) > MAX_AI_LOG_DETAIL_TEXT_LIMIT:
            excess = len(final_text) - MAX_AI_LOG_DETAIL_TEXT_LIMIT
            tighter_clean_budget = max(10, clean_cost - excess)
            clean_preview = _safe_truncate_escaped(clean_text, tighter_clean_budget, "...")
            final_text = (
                header_text
                + section1_prefix
                + payload_preview
                + section1_suffix
                + section2_prefix
                + raw_preview
                + section2_suffix
                + section3_prefix
                + clean_preview
                + section3_suffix
            )

    return final_text


async def show_ai_logs_list(
    client: MaxApiClient,
    chat_id: int,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    request_type: str = "all",
    status: str = "all",
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    selecting: bool = False,
    selected_ids: Collection[int] = (),
) -> None:
    if not validate_filters(period=period, request_type=request_type, status=status, date_from=date_from, date_to=date_to):
        raise ValueError(f"Invalid AI log filter period='{period}', request_type='{request_type}', status='{status}'")

    selected_set = {int(item) for item in (selected_ids or ())}
    async with async_session_maker() as session:
        query = _apply_ai_log_filters(
            select(AILog),
            filter_user_id=filter_user_id,
            period=period,
            date_from=date_from,
            date_to=date_to,
            request_type=request_type,
            status=status,
        )

        count_query = select(func.count()).select_from(query.subquery())
        total_count = (await session.execute(count_query)).scalar() or 0
        total_pages = math.ceil(total_count / PER_PAGE) if total_count > 0 else 1
        page = max(0, min(page, total_pages - 1))

        stmt = (
            query.order_by(AILog.created_at.desc().nulls_last(), AILog.id.desc())
            .offset(page * PER_PAGE)
            .limit(PER_PAGE)
        )
        logs = (await session.execute(stmt)).scalars().all()

    filter_text = f" пользователя <code>{_ai_log_user_filter_label(filter_user_id)}</code>" if filter_user_id else ""
    period_label = html.escape(format_period_label(period, date_from, date_to))
    selected_line = f"Выбрано: <b>{len(selected_set)}</b> (макс. {MAX_SELECTED_LOG_IDS})\n" if selecting else ""

    if not logs:
        text = (
            f"📜 <b>Логи вызовов ИИ{filter_text} пусты.</b>\n\n"
            f"Период: <b>{period_label}</b>\n"
            f"Тип: <b>{AI_LOG_TYPE_LABELS[request_type]}</b>\n"
            f"Статус: <b>{AI_LOG_STATUS_LABELS[status]}</b>\n"
            f"{selected_line}"
        ).rstrip()
        markup = admin_ai_logs_keyboard(
            [],
            page=0,
            total_pages=1,
            filter_user_id=filter_user_id,
            period=period,
            request_type=request_type,
            status=status,
            date_from=date_from,
            date_to=date_to,
            selecting=selecting,
            selected_ids=selected_set,
        )
        await client.send_message(chat_id=chat_id, text=text, attachments=markup)
        return

    action_hint = "Отметьте нужные записи галочками:" if selecting else "Выберите запись:"
    header = (
        f"📜 <b>Логи вызовов ИИ{filter_text}</b> (Стр. {page + 1}/{total_pages})\n\n"
        f"Период: <b>{period_label}</b>\n"
        f"Тип: <b>{AI_LOG_TYPE_LABELS[request_type]}</b>\n"
        f"Статус: <b>{AI_LOG_STATUS_LABELS[status]}</b>\n"
        f"{selected_line}"
        f"Всего вызовов: <b>{total_count}</b>\n{action_hint}"
    )

    markup = admin_ai_logs_keyboard(
        logs,
        page=page,
        total_pages=total_pages,
        filter_user_id=filter_user_id,
        period=period,
        request_type=request_type,
        status=status,
        date_from=date_from,
        date_to=date_to,
        selecting=selecting,
        selected_ids=selected_set,
    )
    await client.send_message(chat_id=chat_id, text=header, attachments=markup)


async def show_ai_log_detail(
    client: MaxApiClient,
    chat_id: int,
    log_id: int,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    request_type: str = "all",
    status: str = "all",
    *,
    date_from: date | None = None,
    date_to: date | None = None,
) -> None:
    if not validate_filters(period=period, request_type=request_type, status=status, date_from=date_from, date_to=date_to):
        raise ValueError(f"Invalid AI log filter period='{period}', request_type='{request_type}', status='{status}'")

    async with async_session_maker() as session:
        log_entry = await session.get(AILog, log_id)
        if not log_entry:
            await client.send_message(chat_id=chat_id, text="Запись лога не найдена.")
            return

        user = await session.get(User, log_entry.user_id) if log_entry.user_id else None

    text = _format_bounded_detail_text(log_entry, user)
    markup = admin_ai_log_detail_keyboard(
        log_id,
        page=page,
        filter_user_id=filter_user_id,
        period=period,
        request_type=request_type,
        status=status,
        date_from=date_from,
        date_to=date_to,
    )
    await client.send_message(chat_id=chat_id, text=text, attachments=markup)


async def download_ai_log_file(client: MaxApiClient, chat_id: int, log_id: int) -> None:
    async with async_session_maker() as session:
        log_entry = await session.get(AILog, log_id)
        if not log_entry:
            await client.send_message(chat_id=chat_id, text="Запись лога не найдена.")
            return

    content = _build_ai_log_file_content(log_entry)
    if len(content.encode("utf-8")) > MAX_EXPORT_COMPRESSED_BYTES:
        await client.send_message(
            chat_id=chat_id,
            text=f"Файл лога #{log_id} превышает максимальный лимит загрузки MAX ({_format_byte_limit(MAX_EXPORT_COMPRESSED_BYTES)}).",
        )
        return
    safe_provider = re.sub(r"[^A-Za-z0-9_.-]+", "_", log_entry.provider or "provider")[:32]
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", log_entry.model or "model")[:32]
    filename = f"ai_log_{log_id}_{safe_provider}_{safe_model}.txt"
    try:
        await client.send_text_file(
            chat_id=chat_id,
            filename=filename,
            content=content,
            caption=f"📄 Полный сырой лог ИИ #{log_id}",
        )
    except Exception as exc:
        log.exception("Failed to send AI log text file: %s", exc)
        await client.send_message(chat_id=chat_id, text=f"Не удалось отправить файл лога: {html.escape(str(exc))}")


async def export_ai_logs_package(
    client: MaxApiClient,
    chat_id: int,
    filter_user_id: int | None = None,
    period: str = "all",
    request_type: str = "all",
    status: str = "all",
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    selected_ids: Collection[int] | None = None,
    before_id: int | None = None,
    user_id: int | None = None,
) -> None:
    if selected_ids is None and not validate_filters(
        period=period,
        request_type=request_type,
        status=status,
        date_from=date_from,
        date_to=date_to,
    ):
        raise ValueError(f"Invalid AI log filter period='{period}', request_type='{request_type}', status='{status}'")

    selected_set = {int(item) for item in selected_ids} if selected_ids is not None else None
    if selected_set is not None and not selected_set:
        msg = (
            "Выбранные записи не найдены (возможно, сессия сброшена). Выберите логи заново."
            if before_id
            else "Отметьте хотя бы один лог галочкой."
        )
        await client.send_message(chat_id=chat_id, text=msg)
        return

    lock_key = (int(chat_id), int(user_id or 0))
    if lock_key in _ACTIVE_AI_LOG_EXPORTS:
        await client.send_message(chat_id=chat_id, text="⏳ Архив уже формируется, дождитесь завершения.")
        return

    _ACTIVE_AI_LOG_EXPORTS.add(lock_key)
    tmp_path: Path | None = None
    try:
        cursor_created_at: datetime | None = None
        cursor_id: int | None = None
        cursor_is_null = False
        async with async_session_maker() as session:
            if before_id is not None:
                cursor_row = await session.get(AILog, int(before_id))
                if cursor_row is None or (filter_user_id and cursor_row.user_id != filter_user_id):
                    await client.send_message(
                        chat_id=chat_id,
                        text="Не удалось продолжить выгрузку: опорная запись удалена. Запустите экспорт заново.",
                    )
                    return
                cursor_id = int(cursor_row.id)
                cursor_created_at = cursor_row.created_at
                cursor_is_null = cursor_row.created_at is None

            base_query = _apply_ai_log_filters(
                select(AILog),
                filter_user_id=filter_user_id,
                period=period,
                date_from=date_from,
                date_to=date_to,
                request_type=request_type,
                status=status,
                selected_ids=selected_set,
                cursor_created_at=cursor_created_at,
                cursor_id=cursor_id,
                cursor_created_at_is_null=cursor_is_null,
            )
            count_query = select(func.count()).select_from(base_query.subquery())
            total_count = (await session.execute(count_query)).scalar() or 0
            if total_count == 0:
                if before_id is not None:
                    empty_msg = "Более ранних логов по этому фильтру нет."
                elif selected_set is not None:
                    empty_msg = "Выбранные логи не найдены."
                else:
                    empty_msg = "По выбранному фильтру логов нет."
                await client.send_message(chat_id=chat_id, text=empty_msg)
                return

        def _manifest_builder(log_entry: AILog, filename: str) -> dict:
            platform = _ai_log_platform(log_entry)
            raw_uid = (
                raw_max_user_id(log_entry.user_id)
                if (platform == "max" and log_entry.user_id is not None and is_max_user_id(log_entry.user_id))
                else (log_entry.user_id if platform == "max" else None)
            )
            return build_max_manifest_entry(
                log_entry,
                filename,
                platform=platform,
                raw_max_uid=raw_uid,
            )

        result = await export_ai_logs_to_zip(
            async_session_maker,
            base_query,
            total_count=total_count,
            manifest_builder=_manifest_builder,
            content_builder=_build_ai_log_file_content,
            max_logs=MAX_EXPORT_LOGS_LIMIT,
            max_uncompressed_bytes=MAX_EXPORT_UNCOMPRESSED_BYTES,
            max_compressed_bytes=MAX_EXPORT_COMPRESSED_BYTES,
        )
        tmp_path = result.zip_path

        if not result.included_count or tmp_path is None:
            if result.first_entry_too_large:
                limit_label = _format_byte_limit(
                    MAX_EXPORT_COMPRESSED_BYTES
                    if result.truncated_reason == "compressed_bytes"
                    else MAX_EXPORT_UNCOMPRESSED_BYTES
                )
                await client.send_message(
                    chat_id=chat_id,
                    text=(
                        f"Не удалось сформировать архив: первая же запись лога превышает максимальный лимит объёма экспорта "
                        f"({limit_label}). Вы можете скачать эту запись отдельно через просмотр лога."
                    ),
                )
            else:
                await client.send_message(chat_id=chat_id, text="По выбранному фильтру логов нет.")
            return

        upload_res = await client.upload_file("file", str(tmp_path))
        token = upload_res.get("token") or upload_res.get("fileId") or upload_res.get("id")
        if not token:
            raise MaxApiError(f"MAX upload did not return file token: {upload_res}")

        limit_note = ""
        extra_attachments: list[dict[str, Any]] | None = None
        if result.truncated_reason is not None and result.included_ids:
            remaining = max(0, result.total_count - result.included_count)
            window = format_msk_export_window(result.oldest_created_at, result.newest_created_at)
            window_part = f", {window}" if window else ""
            if result.total_count > result.included_count:
                if result.truncated_reason in {"uncompressed_bytes", "compressed_bytes"}:
                    limit_note = f" (лимит экспорта по объёму данных: {result.included_count} из {result.total_count}{window_part})"
                else:
                    limit_note = f" (лимит экспорта по количеству: {result.included_count} из {result.total_count}{window_part})"
            last_id = result.included_ids[-1]
            next_cb = (
                build_ai_logs_export_selected_callback(filter_user_id=filter_user_id, before_id=last_id)
                if selected_set is not None
                else build_ai_logs_export_next_callback(
                    last_id,
                    filter_user_id=filter_user_id,
                    period=period,
                    date_from=date_from,
                    date_to=date_to,
                    request_type=request_type,
                    status=status,
                )
            )
            btn_label = f"📦 Скачать следующие (осталось {remaining})" if remaining > 0 else "📦 Скачать следующие"
            extra_attachments = inline_keyboard([[callback_button(btn_label, next_cb)]])

        if selected_set is not None:
            period_desc = "выбранные записи"
        else:
            period_desc = format_period_label(period, date_from, date_to)
        title_prefix = "📦 Логи ИИ (продолжение)" if before_id is not None else "📦 Логи ИИ"
        caption = f"{title_prefix}: {result.included_count} шт.{limit_note}, период — {period_desc}"
        if selected_set is None:
            caption += f", статус — {AI_LOG_STATUS_LABELS[status]}"

        send_kwargs: dict[str, Any] = {
            "chat_id": chat_id,
            "media_type": "file",
            "token": token,
            "caption": caption[:MAX_TRANSPORT_TEXT_LEN],
        }
        if extra_attachments is not None:
            send_kwargs["extra_attachments"] = extra_attachments
        await client.send_media_attachment(**send_kwargs)
    except Exception as exc:
        log.exception("Failed to export AI logs package: %s", exc)
        await client.send_message(chat_id=chat_id, text=f"Не удалось отправить архив логов: {html.escape(str(exc)[:1000])}")
    finally:
        _ACTIVE_AI_LOG_EXPORTS.discard(lock_key)
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


def _deserialize_date_context(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    d_from_raw = raw.get("date_from")
    d_to_raw = raw.get("date_to")
    try:
        d_from = date.fromisoformat(d_from_raw) if d_from_raw else None
        d_to = date.fromisoformat(d_to_raw) if d_to_raw else None
    except (TypeError, ValueError):
        d_from, d_to = None, None
    period = str(raw.get("period") or "all")
    request_type = str(raw.get("request_type") or "all")
    status = str(raw.get("status") or "all")
    if request_type not in AI_LOG_TYPE_LABELS:
        request_type = "all"
    if status not in AI_LOG_STATUS_LABELS:
        status = "all"
    if not validate_ai_log_filters(period, request_type, status, date_from=d_from, date_to=d_to):
        period = "all"
        d_from, d_to = None, None
    return {
        "page": max(0, int(raw.get("page", 0) or 0)),
        "filter_user_id": int(raw["filter_user_id"]) if raw.get("filter_user_id") else None,
        "period": period,
        "date_from": d_from,
        "date_to": d_to,
        "request_type": request_type,
        "status": status,
        "selecting": bool(raw.get("selecting", False)),
    }


def _date_prompt_markup(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    has_custom = ctx["period"] == "custom" and ctx["date_from"] is not None and ctx["date_to"] is not None
    back_cb = max_ai_logs_list_callback(
        page=ctx["page"],
        filter_user_id=ctx["filter_user_id"],
        period=ctx["period"],
        date_from=ctx["date_from"] if has_custom else None,
        date_to=ctx["date_to"] if has_custom else None,
        request_type=ctx["request_type"],
        status=ctx["status"],
        selecting=ctx["selecting"],
    )
    reset_cb = max_ai_logs_list_callback(
        page=0,
        filter_user_id=ctx["filter_user_id"],
        period="all",
        request_type=ctx["request_type"],
        status=ctx["status"],
        selecting=ctx["selecting"],
    )
    return admin_ai_logs_date_prompt_keyboard(
        has_custom_dates=has_custom,
        back_callback=back_cb,
        reset_callback=reset_cb,
    )


async def handle_ai_logs_compact_callback(
    client: MaxApiClient,
    states: Any,
    callback_id: str,
    chat_id: int,
    user_id: int,
    data: str,
) -> None:
    try:
        parsed = parse_ai_logs_compact_callback(data)
    except ValueError:
        await client.answer_callback(callback_id, notification="Некорректная или устаревшая кнопка логов.")
        return

    action = parsed.action
    if action in {"dc", "dr"}:
        snapshot = await _get_state_snapshot(states, user_id)
        raw_ctx = snapshot.data if (snapshot and snapshot.state == AI_LOGS_DATE_RANGE_STATE) else None
        ctx = _deserialize_date_context(raw_ctx)
        await clear_ai_logs_state(states, user_id, chat_id=chat_id, keep_selection=bool(ctx and ctx["selecting"]))
        await client.answer_callback(
            callback_id,
            notification="Фильтр дат сброшен." if action == "dr" else ("Контекст фильтра был сброшен." if ctx is None else None),
        )
        if ctx is None:
            await show_ai_logs_list(client, chat_id, page=0, period="all")
            return
        selected = await _get_selected_ids(states, user_id, ctx["filter_user_id"]) if ctx["selecting"] else set()
        if action == "dr":
            await show_ai_logs_list(
                client,
                chat_id,
                page=0,
                filter_user_id=ctx["filter_user_id"],
                period="all",
                request_type=ctx["request_type"],
                status=ctx["status"],
                selecting=ctx["selecting"],
                selected_ids=selected,
            )
        else:
            await show_ai_logs_list(
                client,
                chat_id,
                page=ctx["page"],
                filter_user_id=ctx["filter_user_id"],
                period=ctx["period"],
                date_from=ctx["date_from"],
                date_to=ctx["date_to"],
                request_type=ctx["request_type"],
                status=ctx["status"],
                selecting=ctx["selecting"],
                selected_ids=selected,
            )
        return

    if action == "d":
        selected = await _get_selected_ids(states, user_id, parsed.filter_user_id) if parsed.selecting else set()
        ctx = {
            "page": parsed.page,
            "filter_user_id": parsed.filter_user_id,
            "period": parsed.period,
            "date_from": parsed.date_from,
            "date_to": parsed.date_to,
            "request_type": parsed.request_type,
            "status": parsed.status,
            "selecting": parsed.selecting,
        }
        if states is not None and hasattr(states, "set"):
            await states.set(
                user_id,
                chat_id,
                AI_LOGS_DATE_RANGE_STATE,
                {
                    "page": parsed.page,
                    "filter_user_id": parsed.filter_user_id,
                    "period": parsed.period,
                    "date_from": parsed.date_from.isoformat() if parsed.date_from else None,
                    "date_to": parsed.date_to.isoformat() if parsed.date_to else None,
                    "request_type": parsed.request_type,
                    "status": parsed.status,
                    "selecting": parsed.selecting,
                    "scope": int(parsed.filter_user_id or 0),
                    "selected_ids": sorted(selected),
                },
            )
        await client.answer_callback(callback_id)
        current_label = html.escape(format_period_label(parsed.period, parsed.date_from, parsed.date_to))
        prompt_text = (
            "📅 <b>Фильтр логов по датам (МСК)</b>\n"
            f"Текущий период: <b>{current_label}</b>\n\n"
            "Введите период в одном из форматов:\n"
            "• <code>ДД.ММ.ГГГГ</code> — за один день (например <code>15.12.2026</code>)\n"
            "• <code>ДД.ММ.ГГГГ - ДД.ММ.ГГГГ</code> — диапазон включительно "
            "(например <code>10.12.2026 - 15.12.2026</code>)"
        )
        await client.send_message(chat_id=chat_id, text=prompt_text, attachments=_date_prompt_markup(ctx))
        return

    if action == "l":
        await clear_ai_logs_state(states, user_id, chat_id=chat_id, keep_selection=parsed.selecting)
        selected = await _get_selected_ids(states, user_id, parsed.filter_user_id) if parsed.selecting else set()
        await client.answer_callback(callback_id)
        await show_ai_logs_list(
            client,
            chat_id,
            page=parsed.page,
            filter_user_id=parsed.filter_user_id,
            period=parsed.period,
            date_from=parsed.date_from,
            date_to=parsed.date_to,
            request_type=parsed.request_type,
            status=parsed.status,
            selecting=parsed.selecting,
            selected_ids=selected,
        )
        return

    if action == "sm":
        await _save_selected_ids(states, user_id, chat_id, parsed.filter_user_id, set())
        await client.answer_callback(callback_id, notification="Отметьте нужные логи галочками.")
        await show_ai_logs_list(
            client,
            chat_id,
            page=parsed.page,
            filter_user_id=parsed.filter_user_id,
            period=parsed.period,
            date_from=parsed.date_from,
            date_to=parsed.date_to,
            request_type=parsed.request_type,
            status=parsed.status,
            selecting=True,
            selected_ids=set(),
        )
        return

    if action == "sx":
        await clear_ai_logs_state(states, user_id, chat_id=chat_id, keep_selection=False)
        await client.answer_callback(callback_id)
        await show_ai_logs_list(
            client,
            chat_id,
            page=parsed.page,
            filter_user_id=parsed.filter_user_id,
            period=parsed.period,
            date_from=parsed.date_from,
            date_to=parsed.date_to,
            request_type=parsed.request_type,
            status=parsed.status,
            selecting=False,
        )
        return

    if action == "t" and parsed.log_id is not None:
        async with _selection_lock(user_id):
            selected = await _get_selected_ids(states, user_id, parsed.filter_user_id)
            if parsed.log_id in selected:
                selected.remove(parsed.log_id)
            else:
                if len(selected) >= MAX_SELECTED_LOG_IDS:
                    await client.answer_callback(
                        callback_id,
                        notification=f"Можно выбрать не более {MAX_SELECTED_LOG_IDS} логов за один раз.",
                    )
                    return
                selected.add(parsed.log_id)
            await _save_selected_ids(states, user_id, chat_id, parsed.filter_user_id, selected)
        await client.answer_callback(callback_id)
        await show_ai_logs_list(
            client,
            chat_id,
            page=parsed.page,
            filter_user_id=parsed.filter_user_id,
            period=parsed.period,
            date_from=parsed.date_from,
            date_to=parsed.date_to,
            request_type=parsed.request_type,
            status=parsed.status,
            selecting=True,
            selected_ids=selected,
        )
        return

    if action == "sp":
        async with _selection_lock(user_id):
            selected = await _get_selected_ids(states, user_id, parsed.filter_user_id)
            async with async_session_maker() as session:
                query = _apply_ai_log_filters(
                    select(AILog.id),
                    filter_user_id=parsed.filter_user_id,
                    period=parsed.period,
                    date_from=parsed.date_from,
                    date_to=parsed.date_to,
                    request_type=parsed.request_type,
                    status=parsed.status,
                )
                total_count = (await session.execute(select(func.count()).select_from(query.subquery()))).scalar() or 0
                total_pages = math.ceil(total_count / PER_PAGE) if total_count > 0 else 1
                clamped_page = max(0, min(parsed.page, total_pages - 1))
                page_ids = [
                    int(row[0])
                    for row in (
                        await session.execute(
                            query.order_by(AILog.created_at.desc().nulls_last(), AILog.id.desc())
                            .offset(clamped_page * PER_PAGE)
                            .limit(PER_PAGE)
                        )
                    ).all()
                ]
            limit_hit = False
            if page_ids and all(item in selected for item in page_ids):
                selected.difference_update(page_ids)
            else:
                for item in page_ids:
                    if item not in selected:
                        if len(selected) >= MAX_SELECTED_LOG_IDS:
                            limit_hit = True
                            break
                        selected.add(item)
            await _save_selected_ids(states, user_id, chat_id, parsed.filter_user_id, selected)
        await client.answer_callback(
            callback_id,
            notification=f"Достигнут лимит: не более {MAX_SELECTED_LOG_IDS} логов." if limit_hit else None,
        )
        await show_ai_logs_list(
            client,
            chat_id,
            page=parsed.page,
            filter_user_id=parsed.filter_user_id,
            period=parsed.period,
            date_from=parsed.date_from,
            date_to=parsed.date_to,
            request_type=parsed.request_type,
            status=parsed.status,
            selecting=True,
            selected_ids=selected,
        )
        return

    if action == "sc":
        await _save_selected_ids(states, user_id, chat_id, parsed.filter_user_id, set())
        await client.answer_callback(callback_id, notification="Выбор очищен.")
        await show_ai_logs_list(
            client,
            chat_id,
            page=parsed.page,
            filter_user_id=parsed.filter_user_id,
            period=parsed.period,
            date_from=parsed.date_from,
            date_to=parsed.date_to,
            request_type=parsed.request_type,
            status=parsed.status,
            selecting=True,
            selected_ids=set(),
        )
        return

    if action == "v" and parsed.log_id is not None:
        await clear_ai_logs_state(states, user_id, chat_id=chat_id, keep_selection=False)
        await client.answer_callback(callback_id)
        await show_ai_log_detail(
            client,
            chat_id,
            parsed.log_id,
            page=parsed.page,
            filter_user_id=parsed.filter_user_id,
            period=parsed.period,
            date_from=parsed.date_from,
            date_to=parsed.date_to,
            request_type=parsed.request_type,
            status=parsed.status,
        )
        return

    if action in {"x", "xp"}:
        await clear_ai_logs_state(states, user_id, chat_id=chat_id, keep_selection=(action == "xp"))
        await client.answer_callback(callback_id)
        await export_ai_logs_package(
            client,
            chat_id,
            filter_user_id=parsed.filter_user_id,
            period=parsed.period,
            date_from=parsed.date_from,
            date_to=parsed.date_to,
            request_type=parsed.request_type,
            status=parsed.status,
            before_id=parsed.before_id if action == "xp" else None,
            user_id=user_id,
        )
        return

    if action == "xs":
        selected = await _get_selected_ids(states, user_id, parsed.filter_user_id)
        await clear_ai_logs_state(states, user_id, chat_id=chat_id, keep_selection=True)
        await client.answer_callback(callback_id)
        await export_ai_logs_package(
            client,
            chat_id,
            filter_user_id=parsed.filter_user_id,
            selected_ids=selected,
            before_id=parsed.before_id,
            user_id=user_id,
        )
        return

    await client.answer_callback(callback_id, notification="Неизвестное действие.")


async def process_ai_logs_date_range_input(
    client: MaxApiClient,
    states: Any,
    chat_id: int,
    user_id: int,
    text: str,
) -> None:
    snapshot = await _get_state_snapshot(states, user_id)
    raw_ctx = snapshot.data if (snapshot and snapshot.state == AI_LOGS_DATE_RANGE_STATE) else None
    ctx = _deserialize_date_context(raw_ctx) or {
        "page": 0,
        "filter_user_id": None,
        "period": "all",
        "date_from": None,
        "date_to": None,
        "request_type": "all",
        "status": "all",
        "selecting": False,
    }
    try:
        date_from, date_to = parse_msk_date_range(text)
    except ValueError as exc:
        await client.send_message(chat_id=chat_id, text=f"❌ {exc}", attachments=_date_prompt_markup(ctx))
        return

    selected = await _get_selected_ids(states, user_id, ctx["filter_user_id"]) if ctx["selecting"] else set()
    await clear_ai_logs_state(states, user_id, chat_id=chat_id, keep_selection=ctx["selecting"])
    await show_ai_logs_list(
        client,
        chat_id,
        page=0,
        filter_user_id=ctx["filter_user_id"],
        period="custom",
        date_from=date_from,
        date_to=date_to,
        request_type=ctx["request_type"],
        status=ctx["status"],
        selecting=ctx["selecting"],
        selected_ids=selected,
    )
