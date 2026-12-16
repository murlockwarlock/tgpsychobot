"""Canonical AI log filtering, MSK date-range parsing, compact callbacks, and bounded ZIP export."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Callable, Collection, Sequence
import zipfile
import zlib

from sqlalchemy import and_, or_

from ai_log_context import ai_log_usage_manifest_fields, build_ai_attempt_txt_file
from time_helpers import MSK, format_msk, utc_now

VALID_PRESET_PERIODS = frozenset({"all", "today", "7d", "30d"})
VALID_PERIODS = VALID_PRESET_PERIODS | frozenset({"custom"})
VALID_REQUEST_TYPES = frozenset({"all", "chat", "followup"})
VALID_STATUSES = frozenset({"all", "success", "error"})

AI_LOG_PERIOD_LABELS = {
    "all": "всё время",
    "today": "сегодня",
    "7d": "7 дней",
    "30d": "30 дней",
}

AI_LOG_TYPE_LABELS = {
    "all": "все типы",
    "chat": "обычные запросы",
    "followup": "догоняющие",
}

AI_LOG_STATUS_LABELS = {
    "all": "все статусы",
    "success": "успешные",
    "error": "с ошибками",
}

DEFAULT_EXPORT_LOGS_LIMIT = 500
# Streaming/unzip safety bound for uncompressed text per ZIP batch (512 MiB);
# transport upload limits are enforced separately via max_compressed_bytes:
# Telegram Bot API sendDocument = 50 MiB, MAX Bot API POST /uploads?type=file = 4 GiB.
MAX_EXPORT_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_EXPORT_COMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
TELEGRAM_EXPORT_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
TELEGRAM_EXPORT_COMPRESSED_BYTES = 50 * 1024 * 1024
EXPORT_DB_BATCH_SIZE = 25
MAX_SELECTED_LOG_IDS = 500
TELEGRAM_CALLBACK_DATA_MAX_BYTES = 64

AI_LOGS_DATE_CANCEL_CALLBACK = "ail:dc"
AI_LOGS_DATE_RESET_CALLBACK = "ail:dr"

_TYPE_TO_CODE = {"all": "a", "chat": "c", "followup": "f"}
_CODE_TO_TYPE = {v: k for k, v in _TYPE_TO_CODE.items()}
_STATUS_TO_CODE = {"all": "a", "success": "s", "error": "e"}
_CODE_TO_STATUS = {v: k for k, v in _STATUS_TO_CODE.items()}

_MSK_DATE_RANGE_RE = re.compile(r"^(\d{2}\.\d{2}\.\d{4})(?:\s*-\s*(\d{2}\.\d{2}\.\d{4}))?$")
_COMPACT_DATE_RANGE_RE = re.compile(r"^(\d{8})\.(\d{8})$")
_SAFE_PROVIDER_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_ASCII_DIGITS_RE = re.compile(r"^[0-9]{1,19}$")

_ZIP_ENTRY_HEADER_MARGIN = 128
_ZIP_EOCD_MARGIN = 120
_ZIP_COMPRESS_LEVEL = 6
_MANIFEST_FILENAME = "manifest.json"
_MANIFEST_HEADER_OVERHEAD = _ZIP_ENTRY_HEADER_MARGIN + 2 * len(_MANIFEST_FILENAME.encode("utf-8"))
_MSK_OFFSET = MSK.utcoffset(None) or timedelta(hours=3)
MIN_AI_LOG_DATE = date(1970, 1, 1)
MAX_AI_LOG_DATE = date(9998, 12, 31)


def _is_valid_calendar_date(value: Any) -> bool:
    return (
        isinstance(value, date)
        and not isinstance(value, datetime)
        and MIN_AI_LOG_DATE <= value <= MAX_AI_LOG_DATE
    )


def _deflate_upper_bound(raw_len: int) -> int:
    # Exact zlib deflateBound(raw_len) for default windowBits=15, memLevel=8.
    return raw_len + (raw_len >> 12) + (raw_len >> 14) + (raw_len >> 25) + 13


def validate_ai_log_filters(
    period: str,
    request_type: str = "all",
    status: str = "all",
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    allow_custom: bool = True,
) -> bool:
    if request_type not in VALID_REQUEST_TYPES or status not in VALID_STATUSES:
        return False
    if period in VALID_PRESET_PERIODS:
        return date_from is None and date_to is None
    if allow_custom and period == "custom":
        return _is_valid_calendar_date(date_from) and _is_valid_calendar_date(date_to) and date_from <= date_to
    return False


def ai_log_period_start(period: str, *, now_utc: datetime | None = None) -> datetime | None:
    now = now_utc if now_utc is not None else utc_now()
    if now.tzinfo is not None:
        now = now.astimezone(timezone.utc).replace(tzinfo=None)
    if period == "today":
        now_msk = now + _MSK_OFFSET
        return now_msk.replace(hour=0, minute=0, second=0, microsecond=0) - _MSK_OFFSET
    if period == "7d":
        return now - timedelta(days=7)
    if period == "30d":
        return now - timedelta(days=30)
    return None


def parse_msk_date_range(raw_text: str | None) -> tuple[date, date]:
    """Strictly parse `ДД.ММ.ГГГГ` or `ДД.ММ.ГГГГ - ДД.ММ.ГГГГ` (inclusive MSK dates)."""
    cleaned = (raw_text or "").strip()
    match = _MSK_DATE_RANGE_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            "Неверный формат. Введите дату <code>ДД.ММ.ГГГГ</code> "
            "(например <code>15.12.2026</code>) или диапазон "
            "<code>ДД.ММ.ГГГГ - ДД.ММ.ГГГГ</code>."
        )
    start_raw, end_raw = match.group(1), match.group(2)
    try:
        date_from = datetime.strptime(start_raw, "%d.%m.%Y").date()
    except ValueError as exc:
        raise ValueError(f"Несуществующая дата: <code>{start_raw}</code>. Проверьте день и месяц.") from exc
    if not _is_valid_calendar_date(date_from):
        raise ValueError(
            f"Дата должна быть в диапазоне с {MIN_AI_LOG_DATE:%d.%m.%Y} по {MAX_AI_LOG_DATE:%d.%m.%Y}."
        )
    if end_raw is None:
        return date_from, date_from
    try:
        date_to = datetime.strptime(end_raw, "%d.%m.%Y").date()
    except ValueError as exc:
        raise ValueError(f"Несуществующая дата: <code>{end_raw}</code>. Проверьте день и месяц.") from exc
    if not _is_valid_calendar_date(date_to):
        raise ValueError(
            f"Дата должна быть в диапазоне с {MIN_AI_LOG_DATE:%d.%m.%Y} по {MAX_AI_LOG_DATE:%d.%m.%Y}."
        )
    if date_from > date_to:
        raise ValueError("Дата начала не может быть позже даты окончания.")
    return date_from, date_to


def msk_date_range_to_utc_bounds(date_from: date, date_to: date) -> tuple[datetime, datetime]:
    """Convert inclusive MSK calendar dates to half-open naive UTC `[start, end_exclusive)`."""
    if not _is_valid_calendar_date(date_from) or not _is_valid_calendar_date(date_to):
        raise ValueError(
            f"Dates must be within {MIN_AI_LOG_DATE.isoformat()}..{MAX_AI_LOG_DATE.isoformat()}"
        )
    if date_from > date_to:
        raise ValueError("date_from must not be after date_to")
    start_utc = datetime(date_from.year, date_from.month, date_from.day) - _MSK_OFFSET
    end_utc_exclusive = datetime(date_to.year, date_to.month, date_to.day) + timedelta(days=1) - _MSK_OFFSET
    return start_utc, end_utc_exclusive


def format_period_label(
    period: str,
    date_from: date | None = None,
    date_to: date | None = None,
) -> str:
    if period == "custom" and date_from is not None and date_to is not None:
        if date_from == date_to:
            return f"{date_from:%d.%m.%Y} (МСК)"
        return f"{date_from:%d.%m.%Y} – {date_to:%d.%m.%Y} (МСК)"
    return AI_LOG_PERIOD_LABELS.get(period, AI_LOG_PERIOD_LABELS["all"])


def format_period_short_label(date_from: date | None, date_to: date | None) -> str:
    if date_from is None or date_to is None:
        return ""
    if date_from == date_to:
        return f"{date_from:%d.%m.%y}"
    if date_from.year == date_to.year:
        return f"{date_from:%d.%m}–{date_to:%d.%m}"
    return f"{date_from:%d.%m.%y}–{date_to:%d.%m.%y}"


def encode_period_token(
    period: str,
    date_from: date | None = None,
    date_to: date | None = None,
) -> str:
    if period in VALID_PRESET_PERIODS:
        return period
    if period == "custom" and _is_valid_calendar_date(date_from) and _is_valid_calendar_date(date_to) and date_from <= date_to:
        return f"{date_from.year:04d}{date_from.month:02d}{date_from.day:02d}.{date_to.year:04d}{date_to.month:02d}{date_to.day:02d}"
    raise ValueError(f"Unsupported AI log period: {period!r}")


def decode_period_token(token: str) -> tuple[str, date | None, date | None]:
    if token in VALID_PRESET_PERIODS:
        return token, None, None
    match = _COMPACT_DATE_RANGE_RE.fullmatch(token or "")
    if not match:
        raise ValueError(f"Invalid AI log period token: {token!r}")
    date_from = datetime.strptime(match.group(1), "%Y%m%d").date()
    date_to = datetime.strptime(match.group(2), "%Y%m%d").date()
    if not _is_valid_calendar_date(date_from) or not _is_valid_calendar_date(date_to):
        raise ValueError(f"Out-of-range AI log date token: {token!r}")
    if date_from > date_to:
        raise ValueError(f"Inverted AI log date range token: {token!r}")
    return "custom", date_from, date_to


def _encode_ts(request_type: str, status: str) -> str:
    rt = request_type if request_type in _TYPE_TO_CODE else "all"
    st = status if status in _STATUS_TO_CODE else "all"
    return f"{_TYPE_TO_CODE[rt]}{_STATUS_TO_CODE[st]}"


def _decode_ts(token: str) -> tuple[str, str]:
    if len(token) != 2 or token[0] not in _CODE_TO_TYPE or token[1] not in _CODE_TO_STATUS:
        raise ValueError(f"Invalid AI log type/status token: {token!r}")
    return _CODE_TO_TYPE[token[0]], _CODE_TO_STATUS[token[1]]


def _normalize_uid(filter_user_id: int | None) -> int:
    return int(filter_user_id) if filter_user_id else 0


def _normalize_page(page: int) -> int:
    parsed = int(page)
    return parsed if parsed > 0 else 0


def _ensure_cb_limit(callback_data: str) -> str:
    if len(callback_data.encode("utf-8")) > TELEGRAM_CALLBACK_DATA_MAX_BYTES:
        raise ValueError(f"Telegram callback_data exceeds {TELEGRAM_CALLBACK_DATA_MAX_BYTES} bytes: {callback_data!r}")
    return callback_data


def build_ai_logs_list_callback(
    *,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
    selecting: bool = False,
) -> str:
    uid = _normalize_uid(filter_user_id)
    norm_page = _normalize_page(page)
    rt = request_type if request_type in VALID_REQUEST_TYPES else "all"
    st = status if status in VALID_STATUSES else "all"
    if not selecting and period in VALID_PRESET_PERIODS:
        suffix = f"_{rt}_{st}" if (st != "all" or rt != "all") else ""
        legacy = (
            f"admin_user_ai_logs_{uid}_{norm_page}_{period}{suffix}"
            if uid
            else f"admin_ai_logs_{norm_page}_{period}{suffix}"
        )
        if len(legacy.encode("utf-8")) <= TELEGRAM_CALLBACK_DATA_MAX_BYTES:
            return legacy
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(f"ail:l:{uid}:{norm_page}:{ptok}:{_encode_ts(rt, st)}:{1 if selecting else 0}")


def build_ai_log_detail_callback(
    log_id: int,
    *,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
) -> str:
    uid = _normalize_uid(filter_user_id)
    norm_page = _normalize_page(page)
    rt = request_type if request_type in VALID_REQUEST_TYPES else "all"
    st = status if status in VALID_STATUSES else "all"
    if period in VALID_PRESET_PERIODS:
        legacy = f"admin_ai_log_{int(log_id)}_{norm_page}_{uid}_{period}_{rt}_{st}"
        if len(legacy.encode("utf-8")) <= TELEGRAM_CALLBACK_DATA_MAX_BYTES:
            return legacy
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(f"ail:v:{int(log_id)}:{norm_page}:{uid}:{ptok}:{_encode_ts(rt, st)}")


def build_ai_logs_export_callback(
    *,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
) -> str:
    uid = _normalize_uid(filter_user_id)
    rt = request_type if request_type in VALID_REQUEST_TYPES else "all"
    st = status if status in VALID_STATUSES else "all"
    if period in VALID_PRESET_PERIODS:
        legacy = f"export_ai_logs_{uid}_{period}_{rt}_{st}"
        if len(legacy.encode("utf-8")) <= TELEGRAM_CALLBACK_DATA_MAX_BYTES:
            return legacy
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(f"ail:x:{uid}:{ptok}:{_encode_ts(rt, st)}")


def build_ai_logs_export_next_callback(
    before_id: int,
    *,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
) -> str:
    uid = _normalize_uid(filter_user_id)
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(f"ail:xp:{int(before_id)}:{uid}:{ptok}:{_encode_ts(request_type, status)}")


def build_ai_logs_export_selected_callback(
    *,
    filter_user_id: int | None = None,
    before_id: int = 0,
) -> str:
    return _ensure_cb_limit(f"ail:xs:{_normalize_uid(filter_user_id)}:{_normalize_page(before_id)}")


def build_ai_logs_select_enter_callback(
    *,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
) -> str:
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(
        f"ail:sm:{_normalize_uid(filter_user_id)}:{_normalize_page(page)}:{ptok}:{_encode_ts(request_type, status)}"
    )


def build_ai_logs_select_exit_callback(
    *,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
) -> str:
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(
        f"ail:sx:{_normalize_uid(filter_user_id)}:{_normalize_page(page)}:{ptok}:{_encode_ts(request_type, status)}"
    )


def build_ai_logs_toggle_callback(
    log_id: int,
    *,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
) -> str:
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(
        f"ail:t:{int(log_id)}:{_normalize_page(page)}:{_normalize_uid(filter_user_id)}:{ptok}:{_encode_ts(request_type, status)}"
    )


def build_ai_logs_select_page_callback(
    *,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
) -> str:
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(
        f"ail:sp:{_normalize_page(page)}:{_normalize_uid(filter_user_id)}:{ptok}:{_encode_ts(request_type, status)}"
    )


def build_ai_logs_select_clear_callback(
    *,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
) -> str:
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(
        f"ail:sc:{_normalize_page(page)}:{_normalize_uid(filter_user_id)}:{ptok}:{_encode_ts(request_type, status)}"
    )


def build_ai_logs_date_prompt_callback(
    *,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
    selecting: bool = False,
) -> str:
    ptok = encode_period_token(period, date_from, date_to)
    return _ensure_cb_limit(
        f"ail:d:{_normalize_page(page)}:{_normalize_uid(filter_user_id)}:{ptok}:{_encode_ts(request_type, status)}:{1 if selecting else 0}"
    )


@dataclass(frozen=True)
class ParsedAILogsCallback:
    action: str
    filter_user_id: int | None = None
    page: int = 0
    period: str = "all"
    date_from: date | None = None
    date_to: date | None = None
    request_type: str = "all"
    status: str = "all"
    selecting: bool = False
    log_id: int | None = None
    before_id: int | None = None


def _parse_non_negative_int(token: str) -> int:
    if not isinstance(token, str) or not _ASCII_DIGITS_RE.fullmatch(token):
        raise ValueError(f"Expected non-negative ASCII integer, got {token!r}")
    return int(token)


def _parse_optional_uid(token: str) -> int | None:
    if not isinstance(token, str) or not _ASCII_DIGITS_RE.fullmatch(token):
        raise ValueError(f"Expected non-negative ASCII user id, got {token!r}")
    value = int(token)
    return value if value != 0 else None


def parse_ai_logs_compact_callback(data: str) -> ParsedAILogsCallback:
    raw = data or ""
    if len(raw.encode("utf-8")) > TELEGRAM_CALLBACK_DATA_MAX_BYTES:
        raise ValueError(f"Compact AI logs callback exceeds {TELEGRAM_CALLBACK_DATA_MAX_BYTES} bytes")
    parts = raw.split(":")
    if len(parts) < 2 or parts[0] != "ail":
        raise ValueError(f"Not a compact AI logs callback: {data!r}")
    action = parts[1]
    if action in {"dc", "dr"} and len(parts) == 2:
        return ParsedAILogsCallback(action=action)
    if action == "l" and len(parts) == 7:
        uid = _parse_optional_uid(parts[2])
        page = _parse_non_negative_int(parts[3])
        period, d_from, d_to = decode_period_token(parts[4])
        rt, st = _decode_ts(parts[5])
        if parts[6] not in {"0", "1"}:
            raise ValueError(f"Invalid selecting flag: {parts[6]!r}")
        return ParsedAILogsCallback(
            action=action,
            filter_user_id=uid,
            page=page,
            period=period,
            date_from=d_from,
            date_to=d_to,
            request_type=rt,
            status=st,
            selecting=parts[6] == "1",
        )
    if action in {"sm", "sx"} and len(parts) == 6:
        uid = _parse_optional_uid(parts[2])
        page = _parse_non_negative_int(parts[3])
        period, d_from, d_to = decode_period_token(parts[4])
        rt, st = _decode_ts(parts[5])
        return ParsedAILogsCallback(
            action=action,
            filter_user_id=uid,
            page=page,
            period=period,
            date_from=d_from,
            date_to=d_to,
            request_type=rt,
            status=st,
            selecting=(action == "sm"),
        )
    if action in {"v", "t"} and len(parts) == 7:
        log_id = _parse_non_negative_int(parts[2])
        page = _parse_non_negative_int(parts[3])
        uid = _parse_optional_uid(parts[4])
        period, d_from, d_to = decode_period_token(parts[5])
        rt, st = _decode_ts(parts[6])
        return ParsedAILogsCallback(
            action=action,
            log_id=log_id,
            page=page,
            filter_user_id=uid,
            period=period,
            date_from=d_from,
            date_to=d_to,
            request_type=rt,
            status=st,
            selecting=(action == "t"),
        )
    if action in {"sp", "sc"} and len(parts) == 6:
        page = _parse_non_negative_int(parts[2])
        uid = _parse_optional_uid(parts[3])
        period, d_from, d_to = decode_period_token(parts[4])
        rt, st = _decode_ts(parts[5])
        return ParsedAILogsCallback(
            action=action,
            page=page,
            filter_user_id=uid,
            period=period,
            date_from=d_from,
            date_to=d_to,
            request_type=rt,
            status=st,
            selecting=True,
        )
    if action == "d" and len(parts) == 7:
        page = _parse_non_negative_int(parts[2])
        uid = _parse_optional_uid(parts[3])
        period, d_from, d_to = decode_period_token(parts[4])
        rt, st = _decode_ts(parts[5])
        if parts[6] not in {"0", "1"}:
            raise ValueError(f"Invalid selecting flag: {parts[6]!r}")
        return ParsedAILogsCallback(
            action=action,
            page=page,
            filter_user_id=uid,
            period=period,
            date_from=d_from,
            date_to=d_to,
            request_type=rt,
            status=st,
            selecting=parts[6] == "1",
        )
    if action == "x" and len(parts) == 5:
        uid = _parse_optional_uid(parts[2])
        period, d_from, d_to = decode_period_token(parts[3])
        rt, st = _decode_ts(parts[4])
        return ParsedAILogsCallback(
            action=action,
            filter_user_id=uid,
            period=period,
            date_from=d_from,
            date_to=d_to,
            request_type=rt,
            status=st,
        )
    if action == "xp" and len(parts) == 6:
        before_id = _parse_non_negative_int(parts[2])
        uid = _parse_optional_uid(parts[3])
        period, d_from, d_to = decode_period_token(parts[4])
        rt, st = _decode_ts(parts[5])
        return ParsedAILogsCallback(
            action=action,
            before_id=before_id or None,
            filter_user_id=uid,
            period=period,
            date_from=d_from,
            date_to=d_to,
            request_type=rt,
            status=st,
        )
    if action == "xs" and len(parts) == 4:
        uid = _parse_optional_uid(parts[2])
        before_id = _parse_non_negative_int(parts[3])
        return ParsedAILogsCallback(
            action=action,
            filter_user_id=uid,
            before_id=before_id or None,
        )
    raise ValueError(f"Malformed AI logs compact callback: {data!r}")


def apply_ai_log_filters(
    query,
    *,
    filter_user_id: int | None = None,
    period: str = "all",
    date_from: date | None = None,
    date_to: date | None = None,
    request_type: str = "all",
    status: str = "all",
    selected_ids: Collection[int] | None = None,
    cursor_created_at: datetime | None = None,
    cursor_id: int | None = None,
    cursor_created_at_is_null: bool = False,
):
    from database import AILog

    if filter_user_id:
        query = query.where(AILog.user_id == filter_user_id)
    if selected_ids is not None:
        id_list = sorted({int(item) for item in selected_ids})
        query = query.where(AILog.id.in_(id_list)) if id_list else query.where(AILog.id == -1)
    else:
        if period == "custom" and date_from is not None and date_to is not None:
            start_utc, end_utc_exclusive = msk_date_range_to_utc_bounds(date_from, date_to)
            query = query.where(AILog.created_at >= start_utc, AILog.created_at < end_utc_exclusive)
        else:
            period_start = ai_log_period_start(period)
            if period_start is not None:
                query = query.where(AILog.created_at >= period_start)
        if request_type in AI_LOG_TYPE_LABELS and request_type != "all":
            query = query.where(AILog.request_type == request_type)
        if status == "success":
            query = query.where(or_(AILog.status == "success", AILog.status.is_(None)))
        elif status == "error":
            query = query.where(AILog.status == "error")

    if cursor_id is not None:
        if cursor_created_at_is_null:
            query = query.where(and_(AILog.created_at.is_(None), AILog.id < int(cursor_id)))
        elif cursor_created_at is not None:
            query = query.where(
                or_(
                    AILog.created_at < cursor_created_at,
                    and_(AILog.created_at == cursor_created_at, AILog.id < int(cursor_id)),
                    AILog.created_at.is_(None),
                )
            )
        else:
            query = query.where(AILog.id < int(cursor_id))
    return query


def safe_log_entry_filename(log_entry: Any) -> str:
    safe_provider = _SAFE_PROVIDER_RE.sub("_", log_entry.provider or "provider")[:32]
    return f"ai_log_{log_entry.id}_{safe_provider}.txt"


def _indented_json_item_byte_len(entry_data: dict[str, Any]) -> int:
    rendered = json.dumps(entry_data, ensure_ascii=False, indent=2)
    return len(rendered.encode("utf-8")) + 2 * (rendered.count("\n") + 1)


def _extract_provider_diagnostics(log_entry: Any) -> tuple[Any, Any]:
    try:
        diagnostics = json.loads(getattr(log_entry, "diagnostics_json", None) or "{}")
    except (TypeError, ValueError):
        return None, None
    if not isinstance(diagnostics, dict):
        return None, None
    return diagnostics.get("provider_code"), diagnostics.get("provider_message")


def build_telegram_manifest_entry(
    log_entry: Any,
    filename: str,
    *,
    display_user_id: int | None,
    platform_label: str,
) -> dict[str, Any]:
    entry = {
        "id": log_entry.id,
        "status": getattr(log_entry, "status", None) or "success",
        "request_group_id": getattr(log_entry, "request_group_id", None),
        "attempt_no": getattr(log_entry, "attempt_no", None) or 1,
        "attempt_role": getattr(log_entry, "attempt_role", None) or "primary",
        "created_at": log_entry.created_at.isoformat() if log_entry.created_at else None,
        "user_id": display_user_id,
        "platform": platform_label,
        "provider": log_entry.provider,
        "model": log_entry.model,
        "latency_ms": log_entry.latency_ms,
        **ai_log_usage_manifest_fields(log_entry),
        "error_type": getattr(log_entry, "error_type", None),
        "error_classification": getattr(log_entry, "error_classification", None),
        "http_status": getattr(log_entry, "http_status", None),
        "file": filename,
    }
    provider_code, provider_message = _extract_provider_diagnostics(log_entry)
    entry["provider_code"] = provider_code
    entry["provider_message"] = provider_message
    return entry


def build_max_manifest_entry(
    log_entry: Any,
    filename: str,
    *,
    platform: str | None,
    raw_max_uid: int | None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": log_entry.id,
        "created_at": log_entry.created_at.isoformat() if log_entry.created_at else None,
        "platform": platform or "unknown",
        "provider": log_entry.provider,
        "model": log_entry.model,
        "request_type": getattr(log_entry, "request_type", "chat") or "chat",
        "status": getattr(log_entry, "status", None) or "success",
        "request_group_id": getattr(log_entry, "request_group_id", None),
        "attempt_no": getattr(log_entry, "attempt_no", None) or 1,
        "attempt_role": getattr(log_entry, "attempt_role", None) or "primary",
        "error_type": getattr(log_entry, "error_type", None),
        "error_classification": getattr(log_entry, "error_classification", None),
        "http_status": getattr(log_entry, "http_status", None),
        "latency_ms": log_entry.latency_ms,
        **ai_log_usage_manifest_fields(log_entry),
        "file": filename,
    }
    provider_code, provider_message = _extract_provider_diagnostics(log_entry)
    entry["provider_code"] = provider_code
    entry["provider_message"] = provider_message
    if platform == "max":
        entry["max_id"] = raw_max_uid
    elif platform == "telegram":
        entry["telegram_id"] = log_entry.user_id
    return entry


@dataclass(frozen=True)
class AILogExportResult:
    zip_path: Path | None
    included_ids: tuple[int, ...]
    included_count: int
    total_count: int
    newest_created_at: datetime | None
    oldest_created_at: datetime | None
    truncated_reason: str | None
    first_entry_too_large: bool
    compressed_size: int


@dataclass(frozen=True)
class _PreparedEntry:
    log_id: int
    created_at: datetime | None
    filename: str
    content_bytes: bytes
    manifest_entry: dict[str, Any]


class _BoundedZipWriter:
    def __init__(
        self,
        tmp_path: Path | None,
        *,
        max_logs: int,
        max_uncompressed_bytes: int,
        max_compressed_bytes: int | None,
        tmp_dir: str | Path | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._cancel_event = cancel_event or threading.Event()
        self._aborted = False
        self.max_logs = max(1, int(max_logs))
        self.max_uncompressed_bytes = max(1, int(max_uncompressed_bytes))
        self.max_compressed_bytes = int(max_compressed_bytes) if max_compressed_bytes is not None else None
        self.tmp_path: Path | None = None
        self._archive: zipfile.ZipFile | None = None
        if self._cancel_event.is_set():
            self._aborted = True
        else:
            if tmp_path is None:
                tmp_kwargs: dict[str, Any] = {"suffix": ".zip", "delete": False}
                if tmp_dir is not None:
                    tmp_kwargs["dir"] = str(tmp_dir)
                with tempfile.NamedTemporaryFile(**tmp_kwargs) as tmp_file:
                    created_path = Path(tmp_file.name)
            else:
                created_path = tmp_path
            if self._cancel_event.is_set():
                created_path.unlink(missing_ok=True)
                self._aborted = True
            else:
                self.tmp_path = created_path
                try:
                    self._archive = zipfile.ZipFile(
                        created_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=_ZIP_COMPRESS_LEVEL
                    )
                except BaseException:
                    created_path.unlink(missing_ok=True)
                    self.tmp_path = None
                    raise
                if self._cancel_event.is_set():
                    self.abort()
        self.included_ids: list[int] = []
        self.manifest: list[dict[str, Any]] = []
        self.newest_created_at: datetime | None = None
        self.oldest_created_at: datetime | None = None
        self.total_txt_bytes = 0
        self.manifest_bytes_len = 2  # "[]"
        self.compressed_data_bytes = 0
        self.header_overhead_bytes = 0
        self.truncated_reason: str | None = None
        self.first_entry_too_large = False

    def _cleanup_unlocked(self) -> None:
        self._aborted = True
        try:
            if self._archive is not None:
                try:
                    self._archive.close()
                except Exception:
                    pass
                self._archive = None
        finally:
            if self.tmp_path is not None:
                self.tmp_path.unlink(missing_ok=True)
                self.tmp_path = None

    def _append_item_unlocked(self, item: _PreparedEntry) -> bool:
        if self._aborted or self._cancel_event.is_set() or self._archive is None:
            self._cleanup_unlocked()
            return False
        if len(self.included_ids) >= self.max_logs:
            self.truncated_reason = "count"
            return False

        item_manifest_bytes = _indented_json_item_byte_len(item.manifest_entry)
        if not self.manifest:
            candidate_manifest_bytes = 4 + item_manifest_bytes
        else:
            candidate_manifest_bytes = self.manifest_bytes_len + 2 + item_manifest_bytes

        candidate_uncompressed = self.total_txt_bytes + len(item.content_bytes) + candidate_manifest_bytes
        if candidate_uncompressed > self.max_uncompressed_bytes:
            self.truncated_reason = "uncompressed_bytes"
            if not self.included_ids:
                self.first_entry_too_large = True
            return False

        name_bytes_len = len(item.filename.encode("utf-8"))
        entry_overhead = _ZIP_ENTRY_HEADER_MARGIN + 2 * name_bytes_len
        if self.max_compressed_bytes is not None:
            fixed_overhead = (
                self.compressed_data_bytes
                + self.header_overhead_bytes
                + entry_overhead
                + _MANIFEST_HEADER_OVERHEAD
                + _ZIP_EOCD_MARGIN
            )
            manifest_raw_bound = _deflate_upper_bound(candidate_manifest_bytes)
            # Fast upper-bound check accounting for DEFLATE expansion on incompressible data.
            if (
                fixed_overhead
                + _deflate_upper_bound(len(item.content_bytes))
                + manifest_raw_bound
                > self.max_compressed_bytes
            ):
                entry_comp_bound = len(zlib.compress(item.content_bytes, level=_ZIP_COMPRESS_LEVEL))
                if fixed_overhead + entry_comp_bound + manifest_raw_bound > self.max_compressed_bytes:
                    manifest_comp_bound = len(
                        zlib.compress(
                            json.dumps(self.manifest + [item.manifest_entry], ensure_ascii=False, indent=2).encode("utf-8"),
                            level=_ZIP_COMPRESS_LEVEL,
                        )
                    )
                    if fixed_overhead + entry_comp_bound + manifest_comp_bound > self.max_compressed_bytes:
                        self.truncated_reason = "compressed_bytes"
                        if not self.included_ids:
                            self.first_entry_too_large = True
                        return False

        self._archive.writestr(item.filename, item.content_bytes)
        self.compressed_data_bytes += self._archive.getinfo(item.filename).compress_size
        self.header_overhead_bytes += entry_overhead
        self.total_txt_bytes += len(item.content_bytes)
        self.manifest_bytes_len = candidate_manifest_bytes
        self.manifest.append(item.manifest_entry)
        self.included_ids.append(item.log_id)
        if self.newest_created_at is None:
            self.newest_created_at = item.created_at
        self.oldest_created_at = item.created_at
        return True

    def append_batch(self, items: Sequence[_PreparedEntry]) -> bool:
        """Write entries until a limit is hit. Returns False if stopped by a limit."""
        with self._lock:
            try:
                for item in items:
                    if not self._append_item_unlocked(item):
                        return False
                return True
            finally:
                if self._cancel_event.is_set() and not self._aborted:
                    self._cleanup_unlocked()

    def append_rows(
        self,
        rows: Sequence[Any],
        *,
        content_builder: Callable[[Any], str],
        manifest_builder: Callable[[Any, str], dict[str, Any]],
    ) -> bool:
        """Format and write one row at a time off the event loop, stopping as soon as a limit is hit."""
        with self._lock:
            try:
                for row in rows:
                    if self._aborted or self._cancel_event.is_set() or self._archive is None:
                        self._cleanup_unlocked()
                        return False
                    if len(self.included_ids) >= self.max_logs:
                        self.truncated_reason = "count"
                        return False
                    fn = safe_log_entry_filename(row)
                    item = _PreparedEntry(
                        log_id=int(row.id),
                        created_at=row.created_at,
                        filename=fn,
                        content_bytes=content_builder(row).encode("utf-8"),
                        manifest_entry=manifest_builder(row, fn),
                    )
                    if not self._append_item_unlocked(item):
                        return False
                return True
            finally:
                if self._cancel_event.is_set() and not self._aborted:
                    self._cleanup_unlocked()

    def finalize(self, *, total_count: int, has_more: bool = False) -> AILogExportResult:
        with self._lock:
            final_path: Path | None = None
            try:
                if self._aborted or self._cancel_event.is_set() or self._archive is None or self.tmp_path is None:
                    self._cleanup_unlocked()
                    raise asyncio.CancelledError()
                if self.included_ids:
                    manifest_bytes = json.dumps(self.manifest, ensure_ascii=False, indent=2).encode("utf-8")
                    self._archive.writestr(_MANIFEST_FILENAME, manifest_bytes)
                self._archive.close()
                self._archive = None
                if not self.included_ids:
                    self.tmp_path.unlink(missing_ok=True)
                    self.tmp_path = None
                    return AILogExportResult(
                        zip_path=None,
                        included_ids=(),
                        included_count=0,
                        total_count=total_count,
                        newest_created_at=None,
                        oldest_created_at=None,
                        truncated_reason=self.truncated_reason,
                        first_entry_too_large=self.first_entry_too_large,
                        compressed_size=0,
                    )
                reason = self.truncated_reason
                if reason is None and has_more:
                    reason = "count"
                effective_total = max(total_count, len(self.included_ids)) if reason is not None else len(self.included_ids)
                final_path = self.tmp_path
                size = final_path.stat().st_size
                self.tmp_path = None
                if self._cancel_event.is_set():
                    final_path.unlink(missing_ok=True)
                    raise asyncio.CancelledError()
                return AILogExportResult(
                    zip_path=final_path,
                    included_ids=tuple(self.included_ids),
                    included_count=len(self.included_ids),
                    total_count=effective_total,
                    newest_created_at=self.newest_created_at,
                    oldest_created_at=self.oldest_created_at,
                    truncated_reason=reason,
                    first_entry_too_large=False,
                    compressed_size=size,
                )
            except BaseException:
                if final_path is not None:
                    final_path.unlink(missing_ok=True)
                if not self._aborted:
                    self._cleanup_unlocked()
                raise

    def abort(self) -> None:
        self._cancel_event.set()
        if self._lock.acquire(blocking=False):
            try:
                self._cleanup_unlocked()
            finally:
                self._lock.release()


async def export_ai_logs_to_zip(
    session_maker: Callable[[], Any],
    base_query: Any,
    *,
    total_count: int,
    manifest_builder: Callable[[Any, str], dict[str, Any]],
    content_builder: Callable[[Any], str] = build_ai_attempt_txt_file,
    max_logs: int = DEFAULT_EXPORT_LOGS_LIMIT,
    max_uncompressed_bytes: int = TELEGRAM_EXPORT_UNCOMPRESSED_BYTES,
    max_compressed_bytes: int | None = TELEGRAM_EXPORT_COMPRESSED_BYTES,
    batch_size: int = EXPORT_DB_BATCH_SIZE,
    tmp_dir: str | Path | None = None,
) -> AILogExportResult:
    """Stream matching `AILog` rows in batches into a bounded ZIP file without blocking the event loop."""
    from database import AILog

    if total_count <= 0:
        return AILogExportResult(
            zip_path=None,
            included_ids=(),
            included_count=0,
            total_count=0,
            newest_created_at=None,
            oldest_created_at=None,
            truncated_reason=None,
            first_entry_too_large=False,
            compressed_size=0,
        )

    cancel_event = threading.Event()
    writer: _BoundedZipWriter | None = None
    try:
        writer = await asyncio.to_thread(
            _BoundedZipWriter,
            None,
            max_logs=max_logs,
            max_uncompressed_bytes=max_uncompressed_bytes,
            max_compressed_bytes=max_compressed_bytes,
            tmp_dir=tmp_dir,
            cancel_event=cancel_event,
        )
        effective_batch = max(1, int(batch_size))
        cursor_created_at: datetime | None = None
        cursor_id: int | None = None
        cursor_is_null = False
        remaining_limit = max(1, int(max_logs))
        has_more = False

        while remaining_limit > 0:
            fetch_size = min(effective_batch, remaining_limit)
            stmt = base_query
            if cursor_id is not None:
                if cursor_is_null:
                    stmt = stmt.where(and_(AILog.created_at.is_(None), AILog.id < cursor_id))
                elif cursor_created_at is not None:
                    stmt = stmt.where(
                        or_(
                            AILog.created_at < cursor_created_at,
                            and_(AILog.created_at == cursor_created_at, AILog.id < cursor_id),
                            AILog.created_at.is_(None),
                        )
                    )
                else:
                    stmt = stmt.where(AILog.id < cursor_id)
            stmt = stmt.order_by(AILog.created_at.desc().nulls_last(), AILog.id.desc()).limit(fetch_size + 1)
            async with session_maker() as session:
                rows = list((await session.execute(stmt)).scalars().all())
                if hasattr(session, "expunge_all"):
                    session.expunge_all()
            if not rows:
                has_more = False
                break
            has_more = len(rows) > fetch_size
            if has_more:
                rows = rows[:fetch_size]

            keep_going = await asyncio.to_thread(
                writer.append_rows,
                rows,
                content_builder=content_builder,
                manifest_builder=manifest_builder,
            )
            last_row = rows[-1]
            cursor_id = int(last_row.id)
            cursor_created_at = last_row.created_at
            cursor_is_null = last_row.created_at is None
            remaining_limit -= len(rows)
            if not keep_going:
                has_more = True
                break
            if not has_more:
                break

        return await asyncio.to_thread(writer.finalize, total_count=total_count, has_more=has_more)
    except BaseException:
        cancel_event.set()
        if writer is not None:
            writer.abort()
        raise


def format_msk_export_window(oldest: datetime | None, newest: datetime | None) -> str:
    if oldest is None or newest is None:
        return ""
    oldest_str = format_msk(oldest, "%d.%m.%Y %H:%M")
    newest_str = format_msk(newest, "%d.%m.%Y %H:%M")
    if oldest_str == newest_str:
        return f"{oldest_str} МСК"
    return f"{oldest_str}–{newest_str} МСК"
