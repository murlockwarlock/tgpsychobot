from __future__ import annotations

import asyncio
import html
import json
import re
import tempfile
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import selectinload

from ..ai import AIServiceError, generate_image, get_ai_response, edit_image
from ..api import MaxApiClient
from ..identity import raw_max_user_id
from ..models import extract_sent_message_id
from ..formatting import markdown_to_html, split_text
from ..keyboards import callback_button, disclaimer_keyboard, inline_keyboard, link_button, main_menu_row, response_buttons_keyboard
from ..logging_utils import get_bot_logger
from ..legacy import (
    AIConfig,
    Content,
    ContentMedia,
    Message as DBMessage,
    RandomMessage,
    SubscriptionConfig,
    Topic,
    User,
    UserSubscription,
    UserTopicState,
    async_session_maker,
)
from automation_engine import apply_service_data_blocks, persist_service_data_blocks
from certificate_followup_service import (
    CLAIMABLE_SEND_STATUSES,
    CONT_COMPLETED,
    CONT_FAILED,
    CONT_PENDING,
    CONT_SKIPPED,
    CONT_UNCERTAIN,
    CONTINUATION_FAILED_USER_MESSAGE,
    DEFAULT_LEASE_SECONDS,
    DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE,
    DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE,
    EVENT_RECORDED,
    PendingReceiptWork,
    STATUS_CERT_SENT,
    STATUS_COMPLETED,
    build_issued_snapshot,
    claim_receipt_for_continuation,
    claim_receipt_for_sending,
    classify_existing_receipt_reply,
    commit_scoped_service_data_blocks,
    finalize_receipt_continuation,
    find_non_claimable_receipt_by_source_event,
    flush_legacy_deferred_data_if_any,
    get_or_create_receipt,
    is_post_issuance_continuation_enabled,
    is_same_source_event,
    legacy_lookup_key_if_applicable,
    make_issuance_key,
    mark_continuation_send_started,
    mark_receipt_cert_sent,
    mark_receipt_delivery_uncertain,
    mark_receipt_failed_before_send,
    ordered_snapshot_fields,
    receipt_lease_heartbeat,
    record_issuance_event_and_data,
    scope_topic_id,
    serialize_issued_snapshot,
    serialize_service_blocks,
    settle_pending_receipts_on_user_message,
)
from ..storage import MaxContentMedia, StateStore
from ..time_utils import utc_now
from .subscription_access import load_active_subscription
from memory_mode import normalize_memory_mode
from dialogue_reset_policy import configured_metadata_reset_mode, start_new_dialogue_scope
from ai_retry_policy import is_retryable_ai_error
from translation_service import resolve_user_effective_locale, translate
from database import BotGeneralConfig
from response_buttons import (
    AutoNavigationChain,
    ResponseButton,
    TopicSwitchDirective,
    build_action_callback_data,
    extract_response_buttons,
    extract_test_start_directive,
    extract_topic_switch_directive,
    filter_url_buttons_only,
    has_conflicting_navigation_buttons,
)
from event_service import run_user_transaction
from result_history import is_topic_welcome_shown, record_topic_welcome_shown
from system_events import (
    AITurnScopeSnapshot,
    is_ai_turn_scope_current,
    try_capture_ai_turn_scope_snapshot,
)
from topic_navigation_recovery import (
    AppliedSwitchPayload,
    DEFAULT_NAV_LEASE_SECONDS,
    NAV_STATUS_AWAITING_GATE,
    NAV_STATUS_INTENT_SAVED,
    NAV_STATUS_KICKOFF_QUEUED,
    NAV_STATUS_SWITCHED,
    NAV_STATUS_WELCOME_SENT,
    NavigationSnapshot,
    apply_navigation_intent_switch,
    begin_navigation_gate_prompt_send,
    begin_navigation_welcome_send,
    claim_awaiting_gate_navigation_for_user,
    claim_navigation_kickoff_running,
    claim_pending_navigation_for_recovery,
    clear_aborted_pre_send_marker,
    complete_navigation_welcome_send,
    create_navigation_intent_in_session,
    enter_navigation_gate,
    finalize_navigation_kickoff_completed,
    is_navigation_locally_superseded,
    mark_navigation_completed_without_kickoff,
    mark_navigation_failed,
    mark_navigation_gate_prompt_sent,
    mark_navigation_kickoff_send_started,
    navigation_lease_heartbeat,
    stage_navigation_kickoff_queued,
    supersede_active_navigations_in_session,
    verify_navigation_entry_current,
)
from telegram_client import create_telegram_bot
from telegram_start_service import grant_subscription_days
from kie_image_inputs import ImageGeometryError
from media_templates import extract_template_directive, render_media_template, validate_rendered_template, synchronize_template_caption
from media_template_renderer import TemplateRenderError
from media_image_edit import extract_media_edit_directive, edit_media_image, media_edit_context_is_current, validate_edited_media_source, MediaSourceError
from system_messages import limit_callback_answer, resolve_system_text
from message_cleanup import BackgroundCleanupTracker, DEFAULT_MESSAGE_CLEANUP_TIMEOUT_SEC


log = get_bot_logger("common")
current_source_message_id: ContextVar[str | None] = ContextVar("max_current_source_message_id", default=None)

MAX_MESSAGE_CLEANUP_TIMEOUT_SEC = DEFAULT_MESSAGE_CLEANUP_TIMEOUT_SEC
_message_cleanup_tracker = BackgroundCleanupTracker("max", logger=log)


def schedule_max_message_cleanup(
    client: MaxApiClient | None,
    message_id: str | None,
    *,
    user_id: int | None = None,
    chat_id: int | None = None,
    context: str = "",
    timeout: float | None = None,
):
    if client is None or not message_id:
        return None
    target_client = client
    target_message_id = message_id

    async def _op() -> None:
        await target_client.delete_message(target_message_id)

    dedup_key = (id(target_client), target_message_id) if isinstance(target_message_id, str) else None
    label_parts = [
        part
        for part in (
            context or None,
            f"user_id={user_id}" if user_id is not None else None,
            f"chat_id={chat_id}" if chat_id is not None else None,
            f"message_id={target_message_id}",
        )
        if part
    ]
    effective_timeout = MAX_MESSAGE_CLEANUP_TIMEOUT_SEC if timeout is None else timeout
    return _message_cleanup_tracker.schedule(
        _op,
        label=" ".join(label_parts),
        timeout=effective_timeout,
        dedup_key=dedup_key,
    )


def pending_message_cleanup_count() -> int:
    return _message_cleanup_tracker.pending_count()


async def wait_pending_message_cleanups(timeout: float = 5.0) -> None:
    await _message_cleanup_tracker.wait_all(timeout=timeout)


def begin_message_cleanup_shutdown() -> None:
    _message_cleanup_tracker.begin_shutdown()


def reopen_message_cleanups() -> None:
    _message_cleanup_tracker.reopen()


async def cancel_pending_message_cleanups(timeout: float = 5.0, *, close: bool = False) -> int:
    return await _message_cleanup_tracker.cancel_pending(timeout=timeout, close=close)


MSK = timezone(timedelta(hours=3))


async def localized_system_text(
    user_id: int,
    key: str,
    fallback: str | None = None,
    **variables,
) -> str:
    try:
        async with async_session_maker() as session:
            locale = await resolve_user_effective_locale(session, user_id, platform="max")
            text = await resolve_system_text(
                session,
                key,
                locale,
                bot_scope="max",
                fallback=fallback,
                **variables,
            )
            return text if isinstance(text, str) else (fallback or "")
    except Exception:
        return fallback or ""


async def localized_callback_text(
    user_id: int,
    key: str,
    fallback: str | None = None,
    **variables,
) -> str:
    return limit_callback_answer(await localized_system_text(user_id, key, fallback, **variables))


async def _localized_ai_terminal_message(user_id: int, retryable: bool) -> str:
    key = "ui.ai.overloaded.max" if retryable else "ui.ai.service_unavailable"
    fallback = (
        "Ой. Нейросеть сейчас перегружена и не отвечает. Загляни через несколько минут и повтори запрос."
        if retryable
        else "К сожалению, сервис временно недоступен из-за технической проблемы."
    )
    return await localized_system_text(user_id, key, fallback)


async def _notify_referrer_about_registration(
    client: MaxApiClient,
    referrer_id: int,
    bonus_days: int,
) -> None:
    from ..models import MAX_ID_OFFSET

    await client.send_message(
        user_id=referrer_id - MAX_ID_OFFSET,
        text=(
            "🎉 По вашей реферальной ссылке зарегистрировался новый пользователь!\n"
            f"Вам начислено <b>{bonus_days} бонусных дн.</b> к доступу. "
            "Спасибо, что рекомендуете нас!"
        ),
    )


def _response_buttons_keyboard(response_buttons: list[list[ResponseButton]] | None) -> list[dict]:
    return response_buttons_keyboard(response_buttons or [], include_main_menu=True)


async def _send_ai_text(
    client: MaxApiClient,
    chat_id: int | None,
    thinking_message_id: str | None,
    chunks: list[str],
    response_buttons: list[list[ResponseButton]] | None = None,
    *,
    user_id: int | None = None,
    raise_on_error: bool = False,
) -> tuple[str | None, bool]:
    main_menu_kb = _response_buttons_keyboard(response_buttons)
    chunks = [c for c in chunks if c.strip()]
    if not chunks:
        if thinking_message_id:
            schedule_max_message_cleanup(
                client,
                thinking_message_id,
                user_id=user_id,
                chat_id=chat_id,
                context="_send_ai_text.empty_chunks",
            )
        return None, False

    send_target: dict = {"chat_id": chat_id} if chat_id is not None else {"user_id": raw_max_user_id(user_id)} if user_id is not None else {"chat_id": chat_id}

    if len(chunks) == 1:
        if thinking_message_id:
            try:
                await client.edit_message(
                    thinking_message_id,
                    text=chunks[0],
                    attachments=main_menu_kb,
                )
                return None, bool(response_buttons)
            except Exception as exc:
                log.warning("Failed to edit thinking message %s into text: %s", thinking_message_id, exc)
                if raise_on_error:
                    raise
                return thinking_message_id, False
        else:
            try:
                await client.send_message(text=chunks[0], attachments=main_menu_kb, **send_target)
                return None, bool(response_buttons)
            except Exception as exc:
                log.warning("Failed to send text chunk: %s", exc)
                if raise_on_error:
                    raise
                return None, False

    if thinking_message_id:
        try:
            await client.edit_message(
                thinking_message_id,
                text=chunks[0],
                attachments=None,
            )
            thinking_message_id = None
        except Exception as exc:
            log.warning("Failed to edit thinking message %s into first chunk: %s", thinking_message_id, exc)
            if raise_on_error:
                raise
            return thinking_message_id, False
        remaining_chunks = chunks[1:]
    else:
        remaining_chunks = chunks

    all_sent = True
    for i, chunk in enumerate(remaining_chunks):
        is_last = (i == len(remaining_chunks) - 1)
        kb = main_menu_kb if is_last else None
        try:
            await client.send_message(text=chunk, attachments=kb, **send_target)
        except Exception as exc:
            log.warning("Failed to send chunk %s: %s", i + 1, exc)
            if raise_on_error:
                raise
            all_sent = False
            break

    return None, (all_sent and bool(response_buttons))


async def is_admin(user_id: int) -> bool:
    from ..settings import apply_legacy_env_defaults
    from config import OWNER_IDS  # type: ignore

    apply_legacy_env_defaults()
    if user_id in OWNER_IDS:
        return True
    async with async_session_maker() as session:
        user = await session.get(User, user_id)
        return bool(user and user.is_admin)


MEDIA_COLLECTION_ADMIN_STATES = frozenset({
    "admin_coll_creating",
    "admin_coll_renaming",
    "admin_media_add_file",
    "admin_media_add_type",
    "admin_media_add_name",
    "admin_media_add_category",
    "admin_media_add_desc",
    "admin_media_edit_name",
    "admin_media_edit_category",
    "admin_media_edit_desc",
    "admin_media_edit_file",
})


async def require_media_collection_admin(
    client: MaxApiClient,
    states,
    chat_id: int,
    user_id: int,
) -> bool:
    if await is_admin(user_id):
        return True
    await states.clear(user_id)
    await client.send_message(chat_id=chat_id, text="Недостаточно прав администратора.")
    return False


async def notify_telegram_admins(
    text: str,
    category: Any = "user_event",
) -> bool:
    """
    Deliver administrative notifications strictly using isolated routing.
    Routes MAX bot events to its companion Telegram bot and verified Telegram admins.
    Never sends via foreign bots (e.g. Autobus) and never raises unhandled exceptions.
    """
    try:
        from notification_routing import send_admin_notification, EventCategory
        if isinstance(category, EventCategory):
            cat = category
        elif str(category).lower() == "payment":
            cat = EventCategory.PAYMENT
        elif str(category).lower() == "ai_error":
            cat = EventCategory.AI_ERROR
        elif str(category).lower() == "system_diagnostic":
            cat = EventCategory.SYSTEM_DIAGNOSTIC
        else:
            cat = EventCategory.USER_EVENT
        return await send_admin_notification(text, category=cat)
    except Exception as exc:
        log.error("Failed to route admin notification: %s", exc)
        return False


async def ensure_user(
    user_id: int,
    username: str | None,
    full_name: str,
    *,
    public_name: str | None = None,
) -> User:
    public_name = public_name.strip() if public_name and public_name.strip() else None
    async with async_session_maker() as session:
        user = await session.get(User, user_id)
        if user:
            changed = False
            if username and user.username != username:
                user.username = username
                changed = True
            if public_name and user.first_name != public_name:
                user.first_name = public_name
                changed = True
            if changed:
                await session.commit()
            return user
        user = User(
            id=user_id,
            username=username,
            first_name=public_name or full_name,
            is_admin=await is_admin(user_id),
        )
        session.add(user)
        await session.commit()
        return user


async def get_random_message_by_topic(topic_id: int | None) -> str | None:
    if not topic_id:
        return None
    async with async_session_maker() as session:
        return await session.scalar(
            select(RandomMessage.content)
            .where(RandomMessage.topic_id == topic_id)
            .order_by(func.random())
            .limit(1)
        )


async def get_content(content_key: str) -> Content | None:
    async with async_session_maker() as session:
        return await session.get(Content, content_key)


async def get_content_attachments(content_key: str) -> list[dict]:
    async with async_session_maker() as session:
        canonical_rows = (
            await session.execute(
                select(ContentMedia)
                .where(ContentMedia.content_key == content_key)
                .order_by(ContentMedia.id.asc())
            )
        ).scalars().all()
        media_rows = (
            await session.execute(
                select(MaxContentMedia).where(MaxContentMedia.content_key == content_key).order_by(MaxContentMedia.id.asc())
            )
        ).scalars().all()
    expected_types = ["image" if row.file_type in {"photo", "image"} else row.file_type for row in canonical_rows]
    actual_types = ["image" if row.media_type == "photo" else row.media_type for row in media_rows]
    source_mismatch = any(
        (row.source_media_id is not None and row.source_media_id != source.id)
        or (row.source_file_id is not None and row.source_file_id != source.file_id)
        for source, row in zip(canonical_rows, media_rows)
    ) or len(canonical_rows) != len(media_rows)
    if canonical_rows and (source_mismatch or expected_types != actual_types):
        try:
            from ..content_media import materialize_missing_content_media

            await materialize_missing_content_media(content_key, session_factory=async_session_maker)
        except Exception as exc:
            log.warning(
                "MAX content media recovery failed content_key=%s error_type=%s",
                content_key,
                type(exc).__name__,
            )
        async with async_session_maker() as session:
            media_rows = (
                await session.execute(
                    select(MaxContentMedia).where(MaxContentMedia.content_key == content_key).order_by(MaxContentMedia.id.asc())
                )
            ).scalars().all()
    elif canonical_rows and media_rows and all(
        row.source_media_id is None and row.source_file_id is None for row in media_rows
    ):
        try:
            from ..content_media import bind_legacy_content_media

            await bind_legacy_content_media(content_key, session_factory=async_session_maker)
        except Exception as exc:
            log.warning(
                "MAX legacy content media binding failed content_key=%s error_type=%s",
                content_key,
                type(exc).__name__,
            )
    attachments = []
    for row in media_rows:
        mtype = "image" if row.media_type == "photo" else row.media_type
        attachments.append({"type": mtype, "payload": {"token": row.token}})
    return attachments


def compose_max_keyboard(
    parsed_rows: list[list[ResponseButton]],
    *,
    is_start: bool = False,
    is_menu: bool = False,
) -> list[dict] | None:
    if not parsed_rows:
        keyboard_rows = [main_menu_row("⬅️ В меню")] if not is_start and not is_menu else []
        return inline_keyboard(keyboard_rows) if keyboard_rows else None

    action_counts: dict[str, int] = {}
    for row in parsed_rows:
        for btn in row:
            if btn.kind == "action":
                action_counts[btn.value] = action_counts.get(btn.value, 0) + 1

    keyboard_rows: list[list[dict]] = []
    action_button_index = 0
    for row in parsed_rows:
        converted_row: list[dict] = []
        for btn in row:
            if btn.kind == "url":
                converted_row.append(link_button(btn.text, btn.value))
            else:
                payload = build_action_callback_data(
                    btn.value,
                    action_button_index if action_counts[btn.value] > 1 else None,
                )
                converted_row.append(callback_button(btn.text, payload))
                action_button_index += 1
        if converted_row:
            keyboard_rows.append(converted_row)
    if not is_start and not is_menu:
        keyboard_rows.append(main_menu_row("⬅️ В меню"))
    return inline_keyboard(keyboard_rows) if keyboard_rows else None


async def render_static_content(
    client: MaxApiClient,
    chat_id: int,
    user_id: int,
    content_key: str,
    *,
    is_start: bool = False,
    is_menu: bool = False,
) -> bool:
    content = await get_content(content_key)
    if not content:
        if is_menu:
            await client.send_message(chat_id=chat_id, text="Раздел меню пока не настроен.")
            return True
        if is_start:
            await client.send_message(chat_id=chat_id, text="Здравствуйте. Бот в MAX готов к работе.")
            return True
        return False

    if not is_menu and not is_start and not content.is_visible:
        return False

    from ..formatting import translate_telegram_links_to_max

    raw_text = content.text_content or ""
    clean_text, parsed_rows = extract_response_buttons(raw_text)
    formatted_text = translate_telegram_links_to_max(clean_text) if clean_text else ""
    media_attachments = await get_content_attachments(content_key)
    kb_attachment = compose_max_keyboard(parsed_rows, is_start=is_start, is_menu=is_menu)
    order = content.content_order or "media_top"

    if is_menu and not formatted_text and not media_attachments and not parsed_rows:
        formatted_text = "Раздел меню пока не настроен."

    if (is_start or content_key == "start_message") and media_attachments:
        await client.send_message(
            chat_id=chat_id,
            text=formatted_text,
            attachments=media_attachments + (kb_attachment or []),
        )
        return True

    if media_attachments and order == "media_top":
        if formatted_text or kb_attachment:
            await client.send_message(
                chat_id=chat_id,
                text="",
                attachments=media_attachments,
            )
            await asyncio.sleep(0.2)
            await client.send_message(
                chat_id=chat_id,
                text=formatted_text,
                attachments=kb_attachment,
            )
        else:
            await client.send_message(
                chat_id=chat_id,
                text="",
                attachments=media_attachments + (kb_attachment or []),
            )
    elif media_attachments and order == "text_top":
        if formatted_text or kb_attachment:
            await client.send_message(
                chat_id=chat_id,
                text=formatted_text,
                attachments=kb_attachment,
            )
            await asyncio.sleep(0.2)
            await client.send_message(
                chat_id=chat_id,
                text="",
                attachments=media_attachments,
            )
        else:
            await client.send_message(
                chat_id=chat_id,
                text="",
                attachments=media_attachments + (kb_attachment or []),
            )
    else:
        text_to_send = formatted_text if formatted_text else ("" if kb_attachment else "Раздел пока пуст.")
        await client.send_message(
            chat_id=chat_id,
            text=text_to_send,
            attachments=kb_attachment,
        )
    return True


async def show_menu(client: MaxApiClient, chat_id: int, user_id: int | None = None) -> None:
    target_user_id = user_id or chat_id
    await render_static_content(client, chat_id, target_user_id, "menu", is_menu=True)


async def send_main_menu(client: MaxApiClient, chat_id: int, text: str = "Главное меню:", user_id: int | None = None) -> None:
    target_user_id = user_id or chat_id
    await show_menu(client, chat_id, user_id=target_user_id)


async def show_help(client: MaxApiClient, chat_id: int, user_id: int) -> None:
    if not await is_admin(user_id):
        text = (
            "👋 Я персональный ИИ-помощник.\n\n"
            "Пишите вопрос в чат или пользуйтесь кнопками меню."
        )
    else:
        text = (
            "<b>Режим администратора</b>\n\n"
            "Доступны основные экраны: статистика, подписки, темы, рефералка и тест. "
            "Для MAX я вынес логику в отдельный модуль, поэтому административные сценарии будут расширяться поэтапно без возврата к монолиту."
        )
    await client.send_message(chat_id=chat_id, text=text)


async def show_start_screen(client: MaxApiClient, chat_id: int, user_id: int, start_payload: str | None = None, states: StateStore | None = None, *, skip_content: bool = False) -> None:
    referrer_notification: tuple[int, int] | None = None
    bonus_messages: list[str] = []
    bonus_days_total = 0
    async with async_session_maker() as session:
        user = await session.get(User, user_id, options=[selectinload(User.current_topic), selectinload(User.subscription)])
        if not user:
            return

        is_new_trial_needed = user.subscription is None
        sub_config = await session.get(SubscriptionConfig, 1)
        is_probably_new_user = (
            user.subscription is None
            and not user.referred_by
            and not user.name
            and (user.current_dialogue_id or 1) == 1
            and user.current_topic_id is None
        )

        if start_payload and start_payload.startswith("ref_") and is_probably_new_user and sub_config and sub_config.referral_enabled:
            try:
                referrer_id = int(start_payload.split("_", 1)[1])
            except ValueError:
                referrer_id = 0
            # If the referral link used the original MAX ID (without offset), add offset for DB lookup
            from ..models import MAX_ID_OFFSET
            if 0 < referrer_id < MAX_ID_OFFSET:
                referrer_id += MAX_ID_OFFSET
            if referrer_id and referrer_id != user_id:
                locked_users = (
                    await session.execute(
                        select(User)
                        .where(User.id.in_(sorted({user_id, referrer_id})))
                        .order_by(User.id.asc())
                        .with_for_update()
                        .options(selectinload(User.subscription))
                    )
                ).scalars().all()
                locked_by_id = {locked.id: locked for locked in locked_users}
                user = locked_by_id.get(user_id)
                referrer = locked_by_id.get(referrer_id)
                if user and referrer:
                    is_new_trial_needed = user.subscription is None
                    now = utc_now()
                    user.referred_by = referrer_id
                    referee_granted = await grant_subscription_days(
                        session,
                        grant_key=f"max_registration_referee:{user.id}",
                        grant_type="registration_referee",
                        beneficiary_user_id=user.id,
                        source_user_id=referrer_id,
                        days=sub_config.referral_bonus_days_referral,
                        payment_provider="Trial Referral",
                        now=now,
                    )
                    if referee_granted:
                        bonus_messages.append(
                            f"🎁 <b>Вам начислено {sub_config.referral_bonus_days_referral} бонусных дн.</b>\n"
                            "Регистрация выполнена по пригласительной ссылке."
                        )
                        bonus_days_total += sub_config.referral_bonus_days_referral
                    referrer_granted = await grant_subscription_days(
                        session,
                        grant_key=f"max_registration_referrer:{user.id}:{referrer_id}",
                        grant_type="registration_referrer",
                        beneficiary_user_id=referrer_id,
                        source_user_id=user.id,
                        days=sub_config.referral_bonus_days_referrer,
                        payment_provider="Trial Referral Bonus",
                        now=now,
                    )
                    if referrer_granted:
                        referrer_notification = (referrer_id, sub_config.referral_bonus_days_referrer)
                    await session.commit()

        if is_new_trial_needed and sub_config and sub_config.subscriptions_enabled and sub_config.welcome_bonus_days > 0:
            now = utc_now()
            welcome_granted = await grant_subscription_days(
                session,
                grant_key=f"max_welcome:{user.id}",
                grant_type="welcome",
                beneficiary_user_id=user.id,
                days=sub_config.welcome_bonus_days,
                payment_provider="Trial Welcome",
                now=now,
            )
            if welcome_granted:
                bonus_messages.append(
                    f"🎁 <b>Вам начислен приветственный бонус!</b>\n"
                    f"Бесплатный доступ на {sub_config.welcome_bonus_days} дн."
                )
                bonus_days_total += sub_config.welcome_bonus_days
            await session.commit()

        if not skip_content and not (start_payload or "").strip():
            general_config = await session.get(BotGeneralConfig, 1)
            if bool(getattr(general_config, "reset_topic_on_start", False)) and user.current_topic_id is not None:
                await session.commit()

                async def _max_start_reset_tx(tx_session, locked_user: User) -> None:
                    g_cfg = await tx_session.get(BotGeneralConfig, 1)
                    if bool(getattr(g_cfg, "reset_topic_on_start", False)) and locked_user.current_topic_id is not None:
                        from .topics import transition_max_user_to_main_in_session

                        await supersede_active_navigations_in_session(
                            tx_session,
                            user_id,
                            reason="max_plain_start_reset",
                        )
                        await transition_max_user_to_main_in_session(tx_session, locked_user)

                try:
                    await run_user_transaction(async_session_maker, user_id, _max_start_reset_tx)
                except ValueError:
                    pass

    if referrer_notification:
        referrer_id, bonus_days = referrer_notification
        try:
            await _notify_referrer_about_registration(client, referrer_id, bonus_days)
        except Exception:
            log.exception(
                "Failed to notify MAX referrer user_id=%s about registration",
                referrer_id,
            )

    if skip_content:
        return

    if start_payload:
        if start_payload == "menu":
            await show_menu(client, chat_id, user_id=user_id)
            return
        if start_payload == "sub":
            from .subscriptions import show_subscription_info

            await show_subscription_info(client, chat_id, user_id)
            return
        if start_payload == "test":
            from .tests import start_test

            await start_test(client, chat_id, user_id, states)
            return
        from event_service import handle_event_start_max
        if await handle_event_start_max(client, chat_id, user_id, start_payload):
            return

        rendered = await render_static_content(client, chat_id, user_id, start_payload)
        if rendered:
            return

    await render_static_content(client, chat_id, user_id, "start_message", is_start=True)
    if bonus_messages:
        from ..formatting import translate_telegram_links_to_max
        bonus_text = "\n\n".join(bonus_messages)
        if len(bonus_messages) > 1:
            bonus_text = (
                f"🎁 <b>Всего начислено {bonus_days_total} бонусных дн.</b>\n\n"
                f"{bonus_text}"
            )
        await client.send_message(chat_id=chat_id, text=translate_telegram_links_to_max(bonus_text))


async def reset_dialogue(client: MaxApiClient, chat_id: int, user_id: int) -> None:
    async def _reset_dlg_tx(session, user: User) -> None:
        await supersede_active_navigations_in_session(
            session,
            user_id,
            reason="max_reset_dialogue",
        )
        config = await session.get(AIConfig, 1)
        await start_new_dialogue_scope(
            session,
            user,
            user.current_topic_id or 0,
            normalize_memory_mode(config),
            configured_metadata_reset_mode(config),
        )
        await session.execute(
            delete(DBMessage).where(
                DBMessage.user_id == user_id,
                DBMessage.dialogue_id == user.current_dialogue_id - 1,
            )
        )

    try:
        await run_user_transaction(async_session_maker, user_id, _reset_dlg_tx)
    except ValueError:
        pass
    await client.send_message(chat_id=chat_id, text="✅ Память очищена.", attachments=inline_keyboard([main_menu_row()]))


async def request_reset_dialogue(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int) -> None:
    async with async_session_maker() as session:
        user = await session.get(User, user_id, options=[selectinload(User.current_topic)])
        if not user:
            return
        dialogue_id = user.current_dialogue_id or 1
        topic_id = user.current_topic_id
        topic_name = user.current_topic.name if user.current_topic else None

    import secrets
    token = secrets.token_hex(4)
    await states.set(
        user_id,
        chat_id,
        "confirm_reset",
        {
            "reset_token": token,
            "reset_dialogue_id": dialogue_id,
            "reset_topic_id": topic_id or 0,
        },
    )

    from ..keyboards import reset_confirmation_keyboard
    if topic_name:
        text = (
            f"Вы находитесь в теме «{html.escape(topic_name)}».\n\n"
            "Сбросить диалог и очистить контекст?"
        )
    else:
        text = "Вы уверены, что хотите сбросить диалог и очистить контекст?"
    await client.send_message(chat_id=chat_id, text=text, attachments=reset_confirmation_keyboard(token, dialogue_id, topic_id))


async def cancel_reset_dialogue(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, token: str | None = None) -> None:
    snapshot = await states.get(user_id)
    if snapshot and snapshot.state == "confirm_reset":
        stored_token = snapshot.data.get("reset_token")
        if token is None or stored_token == token:
            await states.clear(user_id)
    await client.send_message(chat_id=chat_id, text="Ок. Продолжаем текущий диалог.", attachments=inline_keyboard([main_menu_row()]))


async def execute_dialogue_reset(
    client: MaxApiClient,
    states: StateStore,
    chat_id: int,
    user_id: int,
    token: str,
    expected_dialogue_id: int,
    expected_topic_id: int,
) -> None:
    snapshot = await states.get(user_id)
    if not snapshot or snapshot.state != "confirm_reset":
        return
    stored_token = snapshot.data.get("reset_token")
    if stored_token != token:
        return
    await states.clear(user_id)

    topic = None
    topic_id = None
    new_dialogue_id = 1
    navigation_message_id = None
    synthetic_text = None

    async def _exec_reset_tx(session, user: User):
        current_d_id = user.current_dialogue_id or 1
        current_t_id = user.current_topic_id or 0
        if current_d_id != expected_dialogue_id or current_t_id != expected_topic_id:
            return ("mismatch", None, None, 1, None, None)
        await supersede_active_navigations_in_session(
            session,
            user_id,
            reason="max_execute_dialogue_reset",
        )
        config = await session.get(AIConfig, 1)
        await start_new_dialogue_scope(
            session,
            user,
            user.current_topic_id or 0,
            normalize_memory_mode(config),
            configured_metadata_reset_mode(config),
        )
        n_d_id = user.current_dialogue_id
        t_id = user.current_topic_id
        t_obj = await session.get(Topic, t_id) if t_id is not None else None
        await session.execute(
            delete(DBMessage).where(
                DBMessage.user_id == user_id,
                DBMessage.dialogue_id == user.current_dialogue_id - 1,
            )
        )
        nav_id = None
        synth = None
        if t_obj and t_id:
            from system_events import build_topic_auto_start_system_message, record_navigation_system_event
            synth = build_topic_auto_start_system_message(t_obj.name)
            nav_msg = await record_navigation_system_event(
                session,
                user_id=user_id,
                dialogue_id=n_d_id,
                topic_id=t_id,
                text=synth,
            )
            nav_id = nav_msg.id
        return ("ok", t_obj, t_id, n_d_id, nav_id, synth)

    try:
        reset_status, topic, topic_id, new_dialogue_id, navigation_message_id, synthetic_text = await run_user_transaction(
            async_session_maker,
            user_id,
            _exec_reset_tx,
        )
    except ValueError:
        return
    if reset_status == "missing":
        return
    if reset_status == "mismatch":
        await client.send_message(chat_id=chat_id, text="Состояние диалога изменилось. Действие отменено.")
        return

    if topic and topic_id:
        from ..formatting import translate_telegram_links_to_max
        if topic.start_message:
            text = translate_telegram_links_to_max(topic.start_message)
        else:
            text = f"✅ Диалог в теме «{topic.name}» перезапущен. Память очищена."

        auto_start = getattr(topic, "auto_start_dialogue", False)
        if auto_start:
            attachments = inline_keyboard([main_menu_row()])
        else:
            attachments = inline_keyboard([[
                callback_button("💬 Начать диалог", "topic_start_dialogue"),
            ], main_menu_row()])

        await client.send_message(
            chat_id=chat_id,
            text=text,
            attachments=attachments,
        )

        async with async_session_maker() as s_mark:
            await record_topic_welcome_shown(s_mark, user_id, new_dialogue_id, topic_id)
            await s_mark.commit()

        if auto_start:
            async with async_session_maker() as session:
                fresh_user = await session.get(User, user_id, options=[selectinload(User.subscription)])

            if fresh_user and not fresh_user.name:
                await begin_onboarding(
                    client,
                    states,
                    chat_id,
                    user_id,
                    resume_data={
                        "pending_auto_start_topic_id": topic_id,
                        "pending_auto_start_dialogue_id": new_dialogue_id,
                        "pending_auto_start_kind": "first_entry",
                        "pending_auto_start_message_id": navigation_message_id,
                    },
                )
                return

            if fresh_user:
                if await maybe_require_disclaimer(
                    client,
                    states,
                    chat_id,
                    fresh_user,
                    resume_data={
                        "pending_auto_start_topic_id": topic_id,
                        "pending_auto_start_dialogue_id": new_dialogue_id,
                        "pending_auto_start_kind": "first_entry",
                        "pending_auto_start_message_id": navigation_message_id,
                    },
                ):
                    return

            if fresh_user and not await ensure_access_before_chat(client, chat_id, fresh_user):
                return

            await run_hidden_ai_kickoff(
                client,
                chat_id,
                user_id,
                synthetic_text,
                expected_dialogue_id=new_dialogue_id,
                expected_topic_id=topic_id,
                states=states,
                exclude_message_id=navigation_message_id,
            )
    else:
        await client.send_message(chat_id=chat_id, text="✅ Память очищена.", attachments=inline_keyboard([main_menu_row()]))


async def ensure_access_before_chat(client: MaxApiClient, chat_id: int, user: User) -> bool:
    async with async_session_maker() as session:
        config = await session.get(SubscriptionConfig, 1)
    if await is_admin(user.id):
        return True
    if config and config.subscriptions_enabled:
        async with async_session_maker() as session:
            active_subscription = await load_active_subscription(session, user.id)
        if not active_subscription:
            await client.send_message(
                chat_id=chat_id,
                text="Чтобы продолжить диалог, активируйте подписку или бонусные дни.",
                attachments=[{
                    "type": "inline_keyboard",
                    "payload": {
                        "buttons": [
                            [{"type": "callback", "text": "Открыть подписки", "payload": "show_subscription_info_from_chat"}],
                            main_menu_row(),
                        ]
                    },
                }],
            )
            return False
    return True


async def begin_onboarding(client: MaxApiClient, states: StateStore, chat_id: int, user_id: int, initial_prompt: str | None = None, resume_data: dict | None = None) -> None:
    data = {"is_onboarding": True}
    if resume_data:
        data.update(resume_data)
    if initial_prompt:
        data["initial_prompt"] = initial_prompt
    data["is_onboarding"] = True
    await states.set(user_id, chat_id, "awaiting_name", data)
    await client.send_message(chat_id=chat_id, text="Прежде чем начнём, как мне к вам обращаться?")


async def save_user_message(user_id: int, prompt_text: str) -> DBMessage | None:
    async with async_session_maker() as session:
        user = await session.get(User, user_id)
        if not user:
            return None
        msg = DBMessage(
            user_id=user_id,
            role="user",
            content=prompt_text,
            dialogue_id=user.current_dialogue_id,
            topic_id=user.current_topic_id,
        )
        session.add(msg)
        await session.flush()
        await session.commit()
        return msg


async def save_ai_message(user_id: int, response_text: str, dialogue_id: int | None = None, topic_id: int | None = None, *, require_current_scope: bool = False) -> None:
    async with async_session_maker() as session:
        user = await session.get(User, user_id)
        if not user:
            return
        if require_current_scope and (user.current_dialogue_id != dialogue_id or user.current_topic_id != topic_id):
            return
        target_dialogue_id = dialogue_id if dialogue_id is not None else user.current_dialogue_id
        target_topic_id = topic_id if require_current_scope or topic_id is not None else user.current_topic_id
        session.add(
            DBMessage(
                user_id=user_id,
                role="assistant",
                content=response_text,
                dialogue_id=target_dialogue_id,
                topic_id=target_topic_id,
            )
        )
        await session.commit()


async def _transition_image_progress_status(
    client: MaxApiClient,
    chat_id: int,
    status_text: str,
    reusable_mid: str | None = None,
) -> tuple[str | None, str | None]:
    """Transition to an image progress status (GEN_IMG / EDIT_IMG) without gating image work.

    Returns:
        (progress_mid, remaining_reusable_mid)

    Semantics:
    1. If reusable_mid is provided, we attempt to edit it into status_text.
       - If edit succeeds: progress_mid = reusable_mid, remaining_reusable_mid = None.
       - If edit fails: logs warning, STILL returns (reusable_mid, None) so that the
         MID remains owned for later cleanup in finally.
    2. If reusable_mid is None:
       - We attempt to send a new status message with status_text.
       - If send succeeds: progress_mid = extract_sent_message_id(sent).
       - If send fails: logs warning, returns (None, None).
    3. Failure never raises and never prevents image generation or editing.
    """
    if reusable_mid:
        try:
            await client.edit_message(reusable_mid, text=status_text)
        except Exception as exc:
            log.warning("Failed to edit temporary image progress status %s: %s", reusable_mid, exc)
        return reusable_mid, None

    progress_mid = None
    try:
        sent = await client.send_message(chat_id=chat_id, text=status_text)
        progress_mid = extract_sent_message_id(sent)
    except Exception as exc:
        log.warning("Failed to send temporary image progress status: %s", exc)
    return progress_mid, None


async def _transition_localized_image_progress_status(
    client: MaxApiClient,
    chat_id: int,
    user_id: int,
    key: str,
    fallback: str,
    reusable_mid: str | None = None,
) -> tuple[str | None, str | None]:
    status_text = await localized_system_text(user_id, key, fallback)
    return await _transition_image_progress_status(client, chat_id, status_text, reusable_mid=reusable_mid)


@dataclass(frozen=True)
class MaxMediaDelivery:
    continuation_receipt_id: int | None = None
    duplicate_reply_kind: str | None = None
    duplicate_template_name: str | None = None
    duplicate_fields: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class MaxKickoffOutcome:
    status: str  # 'delivered', 'scope_changed', 'suppressed_template', 'lease_lost', 'failed_before_send', 'failed_uncertain'
    message_id: str | None = None
    error: str | None = None
    pending_topic_switch: TopicSwitchDirective | None = None
    pending_turn_snapshot: AITurnScopeSnapshot | None = None
    pending_auto_nav_chain: AutoNavigationChain | None = None
    assistant_text: str | None = None


@dataclass(frozen=True)
class _MaxTurnCommitOutcome:
    scope_current: bool
    switch_action: str = "none"  # 'none', 'intent_saved', 'switched_to_topic', 'switched_to_main', 'inaccessible', 'noop'
    topic_switch_result: object = None
    main_dialogue_id: int | None = None
    main_navigation_message_id: int | None = None
    main_synthetic_text: str | None = None
    next_chain: AutoNavigationChain | None = None
    pending_navigation: NavigationSnapshot | None = None


async def _can_execute_max_ai_topic_switch(
    user_id: int,
    source_topic_id: int | None,
    directive: TopicSwitchDirective | None,
    auto_nav_chain: AutoNavigationChain,
) -> bool:
    if directive is None:
        return False
    check = auto_nav_chain.check_transition(source_topic_id, directive)
    if check != "allowed":
        return False
    if directive.target_kind == "main":
        return source_topic_id is not None
    if directive.topic_id is None:
        return False
    from .topics import is_max_topic_accessible

    async with async_session_maker() as session:
        user = await session.get(User, user_id)
        topic = await session.get(Topic, directive.topic_id)
        return is_max_topic_accessible(topic, user)


async def _commit_max_ai_turn_and_prepare_switch(
    *,
    user_id: int,
    turn_snapshot: AITurnScopeSnapshot | None,
    assistant_text: str | None,
    directive: TopicSwitchDirective | None,
    auto_nav_chain: AutoNavigationChain,
    chat_id: int | None = None,
) -> _MaxTurnCommitOutcome:
    """Atomically verify fail-closed ABA freshness, persist assistant history, and save durable switch intent."""
    cleaned_assistant = (assistant_text or "").strip()
    if directive is None:
        if turn_snapshot is None:
            if cleaned_assistant:
                await save_ai_message(
                    user_id,
                    cleaned_assistant,
                    dialogue_id=None,
                    topic_id=None,
                    require_current_scope=False,
                )
            return _MaxTurnCommitOutcome(scope_current=True)

        async def _plain_commit_tx(session, user: User) -> _MaxTurnCommitOutcome:
            if not await is_ai_turn_scope_current(session, user_id, turn_snapshot, user=user):
                return _MaxTurnCommitOutcome(scope_current=False)
            if cleaned_assistant:
                session.add(
                    DBMessage(
                        user_id=user_id,
                        role="assistant",
                        content=cleaned_assistant,
                        dialogue_id=turn_snapshot.dialogue_id,
                        topic_id=turn_snapshot.topic_id,
                    )
                )
                await session.flush()
            return _MaxTurnCommitOutcome(scope_current=True)

        try:
            return await run_user_transaction(async_session_maker, user_id, _plain_commit_tx)
        except ValueError:
            return _MaxTurnCommitOutcome(scope_current=False)

    if turn_snapshot is None:
        log.warning(
            "Fail-closed: refusing MAX SWITCH_TOPIC without verified turn_snapshot user_id=%s",
            user_id,
        )
        return _MaxTurnCommitOutcome(scope_current=False)

    async def _switch_intent_tx(session, user: User) -> _MaxTurnCommitOutcome:
        if not await is_ai_turn_scope_current(session, user_id, turn_snapshot, user=user):
            return _MaxTurnCommitOutcome(scope_current=False)

        if cleaned_assistant:
            session.add(
                DBMessage(
                    user_id=user_id,
                    role="assistant",
                    content=cleaned_assistant,
                    dialogue_id=turn_snapshot.dialogue_id,
                    topic_id=turn_snapshot.topic_id,
                )
            )
            await session.flush()

        nav_snap = await create_navigation_intent_in_session(
            session,
            user=user,
            platform="max",
            chat_id=chat_id,
            turn_snapshot=turn_snapshot,
            directive=directive,
            auto_nav_chain=auto_nav_chain,
            origin="ai_turn",
        )
        if nav_snap is None:
            return _MaxTurnCommitOutcome(scope_current=True, switch_action="noop")
        return _MaxTurnCommitOutcome(
            scope_current=True,
            switch_action="intent_saved",
            pending_navigation=nav_snap,
        )

    try:
        return await run_user_transaction(async_session_maker, user_id, _switch_intent_tx)
    except ValueError:
        return _MaxTurnCommitOutcome(scope_current=False)


async def _drive_max_pending_navigation(
    initial_nav: NavigationSnapshot,
    client: MaxApiClient,
    states: StateStore | None = None,
    *,
    lease_seconds: float = DEFAULT_NAV_LEASE_SECONDS,
) -> None:
    """Drive a durable MAX ``PendingTopicNavigation`` through switch, welcome, gates, and auto-start kickoff."""
    from .topics import perform_max_topic_switch_in_session, transition_max_user_to_main_in_session
    from ..formatting import translate_telegram_links_to_max

    current_nav: NavigationSnapshot | None = initial_nav
    while current_nav is not None:
        user_id = current_nav.user_id
        claim_token = current_nav.claim_token
        if not claim_token:
            return
        chat_id = await _resolve_max_delivery_chat_id(user_id, current_nav.chat_id)

        # Phase 1: intent_saved -> switched
        if current_nav.status == NAV_STATUS_INTENT_SAVED:
            async def _apply_max_switch(session, user: User, snap: NavigationSnapshot) -> AppliedSwitchPayload:
                if snap.target_kind == "main":
                    if user.current_topic_id is None:
                        return AppliedSwitchPayload(outcome_status="noop")
                    main_d_id, main_nav_id, main_synth = await transition_max_user_to_main_in_session(session, user)
                    return AppliedSwitchPayload(
                        outcome_status="switched",
                        target_dialogue_id=main_d_id,
                        navigation_message_id=main_nav_id,
                        synthetic_prompt=main_synth,
                        welcome_needed=True,
                        kickoff_needed=True,
                        kickoff_kind="main_resume",
                    )

                assert snap.target_topic_id is not None
                res = await perform_max_topic_switch_in_session(session, user, int(snap.target_topic_id))
                if res.status != "switched":
                    if res.status == "inaccessible":
                        log.warning(
                            "Ignored MAX AI SWITCH_TOPIC to inaccessible topic_id=%s for user_id=%s",
                            snap.target_topic_id,
                            user_id,
                        )
                    return AppliedSwitchPayload(outcome_status=res.status)

                first_entry = not res.welcome_shown
                kickoff_needed = (
                    bool(res.topic and getattr(res.topic, "auto_start_dialogue", False))
                    if first_entry
                    else True
                )
                return AppliedSwitchPayload(
                    outcome_status="switched",
                    target_dialogue_id=res.dialogue_id,
                    navigation_message_id=res.navigation_message_id,
                    synthetic_prompt=res.synthetic_text,
                    memory_mode=res.memory_mode,
                    restored=res.restored,
                    welcome_needed=True,
                    kickoff_needed=kickoff_needed,
                    kickoff_kind="first_entry" if first_entry else "resume",
                )

            current_nav, _ = await apply_navigation_intent_switch(
                async_session_maker,
                current_nav.id,
                user_id=user_id,
                claim_token=claim_token,
                switch_applier=_apply_max_switch,
                lease_seconds=lease_seconds,
            )
            if current_nav is None or current_nav.status != NAV_STATUS_SWITCHED:
                return
            claim_token = current_nav.claim_token or claim_token

        # Phase 2: switched / awaiting_gate (unprompted) / welcome_sent -> gates & welcome
        if current_nav.status in (NAV_STATUS_SWITCHED, NAV_STATUS_AWAITING_GATE, NAV_STATUS_WELCOME_SENT):
            verified_nav = await verify_navigation_entry_current(
                async_session_maker,
                current_nav.id,
                user_id=user_id,
                claim_token=claim_token,
            )
            if verified_nav is None:
                return
            current_nav = verified_nav

            async with async_session_maker() as session:
                user = await session.get(User, user_id, options=[selectinload(User.subscription)])
                topic = (
                    await session.get(Topic, int(current_nav.target_topic_id))
                    if current_nav.target_kind == "topic" and current_nav.target_topic_id is not None
                    else None
                )
            if user is None:
                return
            if current_nav.target_kind == "topic":
                from .topics import is_max_topic_accessible

                if not is_max_topic_accessible(topic, user):
                    await mark_navigation_failed(
                        async_session_maker,
                        current_nav.id,
                        user_id=user_id,
                        claim_token=claim_token,
                        reason="target_topic_inaccessible",
                    )
                    return

            send_target: dict = {"chat_id": chat_id} if chat_id is not None else {"user_id": raw_max_user_id(user_id)}
            chain_resume = current_nav.auto_nav_chain.to_resume_dict()
            resume_payload = {
                "pending_navigation_id": current_nav.id,
                "pending_auto_start_topic_id": (
                    int(current_nav.target_topic_id)
                    if current_nav.target_kind == "topic" and current_nav.target_topic_id is not None
                    else None
                ),
                "pending_auto_start_dialogue_id": current_nav.target_dialogue_id,
                "pending_auto_start_kind": current_nav.kickoff_kind or "first_entry",
                "pending_auto_start_message_id": current_nav.navigation_message_id,
                **chain_resume,
            }

            async def _upsert_max_gate_state_in_tx(
                tx_session,
                gate_nav_id: int,
                state_name: str,
                payload_dict: dict,
            ) -> None:
                if states is None or chat_id is None or is_navigation_locally_superseded(gate_nav_id):
                    return
                from ..storage import MaxState
                from ..time_utils import utc_now

                payload_str = json.dumps(payload_dict, ensure_ascii=False)
                st_row = await tx_session.get(MaxState, user_id)
                if st_row is not None:
                    st_row.chat_id = chat_id
                    st_row.state = state_name
                    st_row.payload_json = payload_str
                    st_row.updated_at = utc_now()
                else:
                    tx_session.add(
                        MaxState(
                            user_id=user_id,
                            chat_id=chat_id,
                            state=state_name,
                            payload_json=payload_str,
                        )
                    )

            if current_nav.kickoff_kind == "resume" and current_nav.welcome_needed:
                if not user.name:
                    gated = await enter_navigation_gate(
                        async_session_maker,
                        current_nav.id,
                        user_id=user_id,
                        claim_token=claim_token,
                        gate_kind="profile:name",
                    )
                    if gated is None:
                        return
                    if states is not None and chat_id is not None:
                        onb_data = {**resume_payload, "pending_navigation_id": gated.id, "is_onboarding": True}

                        async def _set_mx_resume_name_state(tx_s, _tx_u) -> None:
                            await _upsert_max_gate_state_in_tx(tx_s, gated.id, "awaiting_name", onb_data)

                        fenced_gate = await begin_navigation_gate_prompt_send(
                            async_session_maker,
                            gated.id,
                            user_id=user_id,
                            claim_token=claim_token,
                            on_fenced_in_tx=_set_mx_resume_name_state,
                        )
                        if fenced_gate is None:
                            return
                        if is_navigation_locally_superseded(gated.id):
                            await clear_aborted_pre_send_marker(
                                async_session_maker,
                                gated.id,
                                user_id=user_id,
                                clear_gate_prompt=True,
                            )
                            return
                        await client.send_message(chat_id=chat_id, text="Прежде чем начнём, как мне к вам обращаться?")
                        await mark_navigation_gate_prompt_sent(
                            async_session_maker,
                            gated.id,
                            user_id=user_id,
                            claim_token=claim_token,
                        )
                    return
                if not user.accepted_disclaimer and states is not None and chat_id is not None:
                    disclaimer = await get_content("disclaimer")
                    if disclaimer and disclaimer.is_visible:
                        gated = await enter_navigation_gate(
                            async_session_maker,
                            current_nav.id,
                            user_id=user_id,
                            claim_token=claim_token,
                            gate_kind="disclaimer",
                        )
                        if gated is None:
                            return
                        disc_text_mx = disclaimer.text_content or "Примите дисклеймер для продолжения."
                        disc_att_mx = (await get_content_attachments("disclaimer") or []) + disclaimer_keyboard()
                        disc_data = {**resume_payload, "pending_navigation_id": gated.id}

                        async def _set_mx_resume_disc_state(tx_s, _tx_u) -> None:
                            await _upsert_max_gate_state_in_tx(tx_s, gated.id, "awaiting_disclaimer_acceptance", disc_data)

                        fenced_gate = await begin_navigation_gate_prompt_send(
                            async_session_maker,
                            gated.id,
                            user_id=user_id,
                            claim_token=claim_token,
                            on_fenced_in_tx=_set_mx_resume_disc_state,
                        )
                        if fenced_gate is None:
                            return
                        if is_navigation_locally_superseded(gated.id):
                            await clear_aborted_pre_send_marker(
                                async_session_maker,
                                gated.id,
                                user_id=user_id,
                                clear_gate_prompt=True,
                            )
                            return
                        await client.send_message(
                            chat_id=chat_id,
                            text=disc_text_mx,
                            attachments=disc_att_mx,
                        )
                        await mark_navigation_gate_prompt_sent(
                            async_session_maker,
                            gated.id,
                            user_id=user_id,
                            claim_token=claim_token,
                        )
                        return
                    async with async_session_maker() as s_disc:
                        await s_disc.execute(update(User).where(User.id == user_id).values(accepted_disclaimer=True))
                        await s_disc.commit()
                    user.accepted_disclaimer = True

                if await verify_navigation_entry_current(
                    async_session_maker, current_nav.id, user_id=user_id, claim_token=claim_token
                ) is None:
                    return
                if chat_id is not None and not await ensure_access_before_chat(client, chat_id, user):
                    await mark_navigation_completed_without_kickoff(
                        async_session_maker,
                        current_nav.id,
                        user_id=user_id,
                        claim_token=claim_token,
                        note="subscription_required",
                    )
                    return

            if current_nav.welcome_needed:
                if current_nav.status == NAV_STATUS_AWAITING_GATE:
                    async def _unpark_max_switched(s_un, _u_un: User) -> None:
                        from database import PendingTopicNavigation as _PTN

                        r_un = await s_un.get(_PTN, current_nav.id)
                        if r_un and r_un.claim_token == claim_token and r_un.status == NAV_STATUS_AWAITING_GATE:
                            r_un.status = NAV_STATUS_SWITCHED
                            r_un.gate_kind = None
                            r_un.gate_prompt_send_started_at = None
                            r_un.gate_prompt_sent_at = None

                    await run_user_transaction(async_session_maker, user_id, _unpark_max_switched)

                mx_welcome_text: str | None = None
                mx_welcome_attachments: list[dict] | None = None
                if current_nav.target_kind == "main":
                    mx_welcome_text = "✅ Мы вернулись в основной диалог."
                    mx_welcome_attachments = inline_keyboard([main_menu_row()])
                elif current_nav.kickoff_kind == "resume" and topic is not None:
                    mx_welcome_text = f"✅ Продолжаем тему: <b>{html.escape(topic.name)}</b>."
                elif topic is not None:
                    cur_mm = current_nav.memory_mode or "reset"
                    if topic.start_message:
                        mx_welcome_text = translate_telegram_links_to_max(topic.start_message)
                    elif cur_mm == "global":
                        mx_welcome_text = f"✅ Переключились на тему: <b>{html.escape(topic.name)}</b>.\n\nТекущий диалог продолжается. Память сохранена."
                    elif current_nav.restored:
                        mx_welcome_text = f"✅ Продолжаем тему: <b>{html.escape(topic.name)}</b>."
                    else:
                        mx_welcome_text = f"✅ Переключились на тему: <b>{html.escape(topic.name)}</b>.\n\nПамять диалога очищена."
                    auto_start = getattr(topic, "auto_start_dialogue", False)
                    mx_welcome_attachments = (
                        inline_keyboard([main_menu_row()])
                        if auto_start
                        else inline_keyboard([[callback_button("💬 Начать диалог", "topic_start_dialogue")], main_menu_row()])
                    )

                fenced_welcome = await begin_navigation_welcome_send(
                    async_session_maker,
                    current_nav.id,
                    user_id=user_id,
                    claim_token=claim_token,
                )
                if fenced_welcome is None:
                    return
                if is_navigation_locally_superseded(current_nav.id):
                    await clear_aborted_pre_send_marker(
                        async_session_maker,
                        current_nav.id,
                        user_id=user_id,
                        clear_welcome=True,
                    )
                    return
                try:
                    if mx_welcome_text is not None:
                        send_kw: dict = {"text": mx_welcome_text, **send_target}
                        if mx_welcome_attachments is not None:
                            send_kw["attachments"] = mx_welcome_attachments
                        await client.send_message(**send_kw)
                except Exception as send_exc:
                    log.warning(
                        "MAX navigation welcome delivery uncertain nav_id=%s user_id=%s: %s",
                        current_nav.id,
                        user_id,
                        send_exc,
                    )
                    if not current_nav.kickoff_needed:
                        await mark_navigation_failed(
                            async_session_maker,
                            current_nav.id,
                            user_id=user_id,
                            claim_token=claim_token,
                            reason=str(send_exc),
                            uncertain=True,
                        )
                    return

                current_nav = await complete_navigation_welcome_send(
                    async_session_maker,
                    current_nav.id,
                    user_id=user_id,
                    claim_token=claim_token,
                    lease_seconds=lease_seconds,
                )
                if current_nav is None or current_nav.status != NAV_STATUS_WELCOME_SENT:
                    return

            if not current_nav.kickoff_needed:
                await mark_navigation_completed_without_kickoff(
                    async_session_maker,
                    current_nav.id,
                    user_id=user_id,
                    claim_token=claim_token,
                )
                return

            async with async_session_maker() as s_post:
                fresh_user = await s_post.get(User, user_id, options=[selectinload(User.subscription)])
            if fresh_user is None:
                return
            if not fresh_user.name:
                gated = await enter_navigation_gate(
                    async_session_maker,
                    current_nav.id,
                    user_id=user_id,
                    claim_token=claim_token,
                    gate_kind="profile:name",
                )
                if gated is None:
                    return
                if states is not None and chat_id is not None:
                    onb_post_data = {**resume_payload, "pending_navigation_id": gated.id, "is_onboarding": True}

                    async def _set_mx_post_name_state(tx_s, _tx_u) -> None:
                        await _upsert_max_gate_state_in_tx(tx_s, gated.id, "awaiting_name", onb_post_data)

                    fenced_gate = await begin_navigation_gate_prompt_send(
                        async_session_maker,
                        gated.id,
                        user_id=user_id,
                        claim_token=claim_token,
                        on_fenced_in_tx=_set_mx_post_name_state,
                    )
                    if fenced_gate is None:
                        return
                    if is_navigation_locally_superseded(gated.id):
                        await clear_aborted_pre_send_marker(
                            async_session_maker,
                            gated.id,
                            user_id=user_id,
                            clear_gate_prompt=True,
                        )
                        return
                    await client.send_message(chat_id=chat_id, text="Прежде чем начнём, как мне к вам обращаться?")
                    await mark_navigation_gate_prompt_sent(
                        async_session_maker,
                        gated.id,
                        user_id=user_id,
                        claim_token=claim_token,
                    )
                return
            if not fresh_user.accepted_disclaimer and states is not None and chat_id is not None:
                disclaimer = await get_content("disclaimer")
                if disclaimer and disclaimer.is_visible:
                    gated = await enter_navigation_gate(
                        async_session_maker,
                        current_nav.id,
                        user_id=user_id,
                        claim_token=claim_token,
                        gate_kind="disclaimer",
                    )
                    if gated is None:
                        return
                    disc_post_text = disclaimer.text_content or "Примите дисклеймер для продолжения."
                    disc_post_att = (await get_content_attachments("disclaimer") or []) + disclaimer_keyboard()
                    disc_post_data = {**resume_payload, "pending_navigation_id": gated.id}

                    async def _set_mx_post_disc_state(tx_s, _tx_u) -> None:
                        await _upsert_max_gate_state_in_tx(tx_s, gated.id, "awaiting_disclaimer_acceptance", disc_post_data)

                    fenced_gate = await begin_navigation_gate_prompt_send(
                        async_session_maker,
                        gated.id,
                        user_id=user_id,
                        claim_token=claim_token,
                        on_fenced_in_tx=_set_mx_post_disc_state,
                    )
                    if fenced_gate is None:
                        return
                    if is_navigation_locally_superseded(gated.id):
                        await clear_aborted_pre_send_marker(
                            async_session_maker,
                            gated.id,
                            user_id=user_id,
                            clear_gate_prompt=True,
                        )
                        return
                    await client.send_message(
                        chat_id=chat_id,
                        text=disc_post_text,
                        attachments=disc_post_att,
                    )
                    await mark_navigation_gate_prompt_sent(
                        async_session_maker,
                        gated.id,
                        user_id=user_id,
                        claim_token=claim_token,
                    )
                    return
                async with async_session_maker() as s_disc:
                    await s_disc.execute(update(User).where(User.id == user_id).values(accepted_disclaimer=True))
                    await s_disc.commit()

            if await verify_navigation_entry_current(
                async_session_maker, current_nav.id, user_id=user_id, claim_token=claim_token
            ) is None:
                return
            if chat_id is not None and not await ensure_access_before_chat(client, chat_id, fresh_user):
                await mark_navigation_completed_without_kickoff(
                    async_session_maker,
                    current_nav.id,
                    user_id=user_id,
                    claim_token=claim_token,
                    note="subscription_required",
                )
                return

            current_nav = await stage_navigation_kickoff_queued(
                async_session_maker,
                current_nav.id,
                user_id=user_id,
                claim_token=claim_token,
                release_lease=False,
                lease_seconds=lease_seconds,
            )
            if current_nav is None:
                return

        # Phase 3: kickoff_queued -> kickoff_running -> completed (+ optional child hop)
        if current_nav.status != NAV_STATUS_KICKOFF_QUEUED:
            return

        running_nav = await claim_navigation_kickoff_running(
            async_session_maker,
            current_nav.id,
            user_id=user_id,
            existing_claim_token=current_nav.claim_token,
            lease_seconds=lease_seconds,
        )
        if running_nav is None or running_nav.claim_token is None or running_nav.target_dialogue_id is None:
            return

        expected_dialogue_id = int(running_nav.target_dialogue_id)
        expected_topic_id = (
            int(running_nav.target_topic_id)
            if running_nav.target_kind == "topic" and running_nav.target_topic_id is not None
            else None
        )
        run_claim_token = running_nav.claim_token
        run_nav_id = running_nav.id

        async def _gate_max_nav_kickoff_send(
            *,
            deferred_service_blocks=None,
            service_scope=None,
            reason_out=None,
        ) -> bool:
            return await mark_navigation_kickoff_send_started(
                async_session_maker,
                run_nav_id,
                user_id=user_id,
                claim_token=run_claim_token,
                deferred_service_blocks=deferred_service_blocks,
                service_scope=service_scope,
                reason_out=reason_out,
            )

        from system_events import (
            build_main_dialogue_resume_system_message,
            build_topic_auto_start_system_message,
            build_topic_resume_system_message,
        )

        synth_text = running_nav.synthetic_prompt
        if not synth_text:
            if running_nav.target_kind == "main":
                synth_text = build_main_dialogue_resume_system_message()
            else:
                async with async_session_maker() as s_tp:
                    tp = await s_tp.get(Topic, expected_topic_id) if expected_topic_id is not None else None
                t_name = tp.name if tp is not None else ""
                synth_text = (
                    build_topic_resume_system_message(t_name)
                    if running_nav.kickoff_kind == "resume"
                    else build_topic_auto_start_system_message(t_name)
                )

        async with navigation_lease_heartbeat(
            async_session_maker,
            run_nav_id,
            run_claim_token,
            lease_seconds=lease_seconds,
        ):
            outcome = await run_hidden_ai_kickoff(
                client,
                chat_id,
                user_id,
                synth_text,
                expected_dialogue_id=expected_dialogue_id,
                expected_topic_id=expected_topic_id,
                states=states,
                exclude_message_id=running_nav.navigation_message_id,
                before_send_hook=_gate_max_nav_kickoff_send,
                auto_nav_chain=running_nav.auto_nav_chain,
                defer_topic_switch=True,
            )

        status = outcome.status if isinstance(outcome, MaxKickoffOutcome) else "failed_uncertain"
        if status == "delivered":
            async def _finalize_max_kickoff_hook(session, user: User) -> NavigationSnapshot | None:
                cleaned_resp = (
                    (outcome.assistant_text or "").strip()
                    if isinstance(outcome, MaxKickoffOutcome)
                    else ""
                )
                if cleaned_resp:
                    session.add(
                        DBMessage(
                            user_id=user.id,
                            role="assistant",
                            content=cleaned_resp,
                            dialogue_id=expected_dialogue_id,
                            topic_id=expected_topic_id,
                        )
                    )
                    await session.flush()
                if isinstance(outcome, MaxKickoffOutcome) and outcome.pending_topic_switch is not None:
                    return await create_navigation_intent_in_session(
                        session,
                        user=user,
                        platform="max",
                        chat_id=chat_id,
                        turn_snapshot=outcome.pending_turn_snapshot,
                        directive=outcome.pending_topic_switch,
                        auto_nav_chain=outcome.pending_auto_nav_chain or running_nav.auto_nav_chain,
                        origin="ai_kickoff",
                    )
                return None

            ok, child_nav = await finalize_navigation_kickoff_completed(
                async_session_maker,
                run_nav_id,
                user_id=user_id,
                claim_token=run_claim_token,
                in_tx_hook=_finalize_max_kickoff_hook,
            )
            current_nav = child_nav if ok else None
            continue

        if status == "scope_changed":
            await verify_navigation_entry_current(async_session_maker, run_nav_id, user_id=user_id)
            return
        if status == "lease_lost":
            return
        await mark_navigation_failed(
            async_session_maker,
            run_nav_id,
            user_id=user_id,
            claim_token=run_claim_token,
            reason=(outcome.error if isinstance(outcome, MaxKickoffOutcome) else None) or status,
            uncertain=(status == "failed_uncertain"),
        )
        return


async def recover_max_pending_navigation(
    client: MaxApiClient,
    nav_item: NavigationSnapshot,
    states: StateStore | None = None,
) -> None:
    """Claim and recover one unfinished MAX ``PendingTopicNavigation``."""
    claimed = await claim_pending_navigation_for_recovery(
        async_session_maker,
        nav_item.id,
        user_id=nav_item.user_id,
    )
    if claimed is None:
        return
    await _drive_max_pending_navigation(claimed, client, states=states)


async def _complete_max_prepared_switch(
    client: MaxApiClient,
    chat_id: int | None,
    user_id: int,
    outcome: _MaxTurnCommitOutcome,
    states: StateStore | None = None,
) -> None:
    if not outcome.scope_current:
        return
    if outcome.pending_navigation is not None:
        nav_to_drive = (
            outcome.pending_navigation
            if outcome.pending_navigation.chat_id is not None
            else replace(outcome.pending_navigation, chat_id=chat_id)
        )
        await _drive_max_pending_navigation(nav_to_drive, client, states=states)
        return
    from .topics import MaxTopicSwitchResult, complete_max_main_continuation, complete_max_topic_entry

    if outcome.switch_action == "switched_to_topic" and isinstance(outcome.topic_switch_result, MaxTopicSwitchResult):
        await complete_max_topic_entry(
            client,
            chat_id,
            user_id,
            outcome.topic_switch_result,
            states=states,
            initiated_by_ai=True,
            auto_nav_chain=outcome.next_chain,
        )
    elif outcome.switch_action == "switched_to_main" and outcome.main_dialogue_id is not None:
        await complete_max_main_continuation(
            client,
            chat_id,
            user_id,
            outcome.main_dialogue_id,
            outcome.main_navigation_message_id,
            outcome.main_synthetic_text or "",
            states=states,
            auto_nav_chain=outcome.next_chain,
        )


async def _settle_max_pending_receipts(user_id: int, dialogue_id: int | None = None, topic_id: int | None = None) -> None:
    try:
        eff_dialogue_id = dialogue_id
        eff_topic_id = topic_id
        if eff_dialogue_id is None:
            async with async_session_maker() as session:
                user = await session.get(User, user_id)
                if not user:
                    return
                eff_dialogue_id = user.current_dialogue_id
                eff_topic_id = user.current_topic_id
        if eff_dialogue_id is None:
            return
        await settle_pending_receipts_on_user_message(
            async_session_maker,
            user_id=user_id,
            dialogue_id=eff_dialogue_id,
            topic_id=eff_topic_id,
        )
    except Exception as settle_err:
        log.debug("settle_pending_receipts_on_user_message error ignored on MAX: %s", settle_err)


async def _resolve_max_delivery_chat_id(user_id: int, chat_id: int | None) -> int | None:
    if chat_id is not None:
        return chat_id
    from ..storage import MaxState
    try:
        async with async_session_maker() as session:
            row = await session.get(MaxState, user_id)
            if row is not None and row.chat_id is not None:
                return int(row.chat_id)
    except Exception:
        pass
    return None


async def _reply_after_suppressed_duplicate_template(
    client: MaxApiClient,
    chat_id: int,
    user_id: int,
    dialogue_id: int | None,
    topic_id: int | None,
    delivery: MaxMediaDelivery,
    *,
    user_text: str | None = None,
    exclude_user_message_id: int | None = None,
    states: StateStore | None = None,
) -> None:
    """Ensure a new MAX user turn never ends silently when a duplicate RENDER_IMG_MEDIA is suppressed."""
    kind = delivery.duplicate_reply_kind
    if not kind:
        return
    if not await media_edit_context_is_current(async_session_maker, user_id, dialogue_id, topic_id):
        return

    async def _send_fallback(text: str) -> None:
        if not await media_edit_context_is_current(async_session_maker, user_id, dialogue_id, topic_id):
            return
        await client.send_message(chat_id=chat_id, text=text)
        await save_ai_message(user_id, text, dialogue_id=dialogue_id, topic_id=topic_id, require_current_scope=True)

    if kind == "uncertain":
        await _send_fallback(DUPLICATE_ISSUANCE_UNCERTAIN_MESSAGE)
        return
    if kind == "pending_continuation":
        await _send_fallback(CONTINUATION_FAILED_USER_MESSAGE)
        return

    if is_post_issuance_continuation_enabled() and dialogue_id is not None:
        from system_events import build_media_template_suppressed_system_message

        note = build_media_template_suppressed_system_message(
            delivery.duplicate_template_name,
            delivery.duplicate_fields,
        )
        if user_text and exclude_user_message_id is not None:
            synthetic_prompt = f"{user_text}\n\n{note}"
            excl_id: int | None = exclude_user_message_id
        else:
            synthetic_prompt = note
            excl_id = None

        send_gated = False

        async def _gate_duplicate_reply(
            *,
            deferred_service_blocks=None,
            service_scope=None,
            reason_out=None,
        ) -> bool:
            nonlocal send_gated
            ok = await commit_scoped_service_data_blocks(
                async_session_maker,
                user_id=user_id,
                dialogue_id=dialogue_id,
                topic_id=topic_id,
                deferred_service_blocks=deferred_service_blocks,
                service_scope=service_scope,
                reason_out=reason_out,
            )
            if ok:
                send_gated = True
            return ok

        try:
            outcome = await run_hidden_ai_kickoff(
                client,
                chat_id,
                user_id,
                synthetic_prompt,
                expected_dialogue_id=dialogue_id,
                expected_topic_id=topic_id,
                states=states,
                exclude_message_id=excl_id,
                allow_media_template_render=False,
                track_user_activity=False,
                suppress_error_message=True,
                before_send_hook=_gate_duplicate_reply,
            )
        except Exception:
            log.exception("MAX duplicate-template reply turn failed user_id=%s", user_id)
            outcome = MaxKickoffOutcome("failed_uncertain" if send_gated else "failed_before_send")
        status = outcome.status if isinstance(outcome, MaxKickoffOutcome) else (
            "failed_uncertain" if send_gated else "failed_before_send"
        )
        if status in ("delivered", "scope_changed", "failed_uncertain"):
            return

    await _send_fallback(DUPLICATE_ISSUANCE_ALREADY_SENT_MESSAGE)


async def _run_max_certificate_continuation(
    client: MaxApiClient,
    chat_id: int | None,
    user_id: int,
    receipt_id: int,
    states: StateStore | None = None,
    *,
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
) -> str:
    """Claim and execute a single canonical hidden AI continuation turn on MAX."""
    claim = await claim_receipt_for_continuation(
        async_session_maker,
        receipt_id,
        user_id=user_id,
        lease_seconds=lease_seconds,
    )
    if claim is None:
        return "skipped"

    effective_chat_id = await _resolve_max_delivery_chat_id(user_id, chat_id if chat_id is not None else claim.chat_id)

    send_gated = False

    async def _gate_send(
        *,
        deferred_service_blocks=None,
        service_scope=None,
        reason_out=None,
    ) -> bool:
        nonlocal send_gated
        ok = await mark_continuation_send_started(
            async_session_maker,
            claim.receipt_id,
            user_id=user_id,
            claim_token=claim.claim_token,
            deferred_service_blocks=deferred_service_blocks,
            service_scope=service_scope,
            check_current_scope=True,
            reason_out=reason_out,
        )
        if ok:
            send_gated = True
        return ok

    try:
        async with receipt_lease_heartbeat(
            async_session_maker,
            claim.receipt_id,
            claim.claim_token,
            lease_seconds=lease_seconds,
        ):
            outcome = await run_hidden_ai_kickoff(
                client,
                effective_chat_id,
                user_id,
                claim.event_text,
                expected_dialogue_id=claim.dialogue_id,
                expected_topic_id=claim.topic_id,
                states=states,
                exclude_message_id=claim.event_message_id,
                allow_media_template_render=False,
                track_user_activity=False,
                suppress_error_message=True,
                before_send_hook=_gate_send,
                defer_topic_switch=True,
            )
    except Exception as exc:
        log.exception("MAX continuation execution raised user_id=%s receipt_id=%s", user_id, receipt_id)
        outcome = MaxKickoffOutcome("failed_uncertain" if send_gated else "failed_before_send", error=str(exc))

    status = (
        outcome.status
        if isinstance(outcome, MaxKickoffOutcome)
        else ("failed_uncertain" if send_gated else "failed_before_send")
    )
    msg_id = outcome.message_id if isinstance(outcome, MaxKickoffOutcome) else None
    err = outcome.error if isinstance(outcome, MaxKickoffOutcome) else "Unexpected kickoff return"

    if status == "delivered":
        created_nav_holder: list[NavigationSnapshot] = []

        async def _cert_max_finalize_hook(session, user: User) -> None:
            cleaned_cont = (
                (outcome.assistant_text or "").strip()
                if isinstance(outcome, MaxKickoffOutcome)
                else ""
            )
            if cleaned_cont:
                session.add(
                    DBMessage(
                        user_id=user.id,
                        role="assistant",
                        content=cleaned_cont,
                        dialogue_id=claim.dialogue_id,
                        topic_id=claim.topic_id,
                    )
                )
                await session.flush()
            if isinstance(outcome, MaxKickoffOutcome) and outcome.pending_topic_switch is not None:
                nav_snap = await create_navigation_intent_in_session(
                    session,
                    user=user,
                    platform="max",
                    chat_id=effective_chat_id,
                    turn_snapshot=outcome.pending_turn_snapshot,
                    directive=outcome.pending_topic_switch,
                    auto_nav_chain=outcome.pending_auto_nav_chain or AutoNavigationChain.from_user_turn(claim.topic_id),
                    origin=f"cert_receipt:{claim.receipt_id}",
                )
                if nav_snap is not None:
                    created_nav_holder.append(nav_snap)

        finalized_ok = await finalize_receipt_continuation(
            async_session_maker,
            claim.receipt_id,
            user_id=user_id,
            claim_token=claim.claim_token,
            continuation_status=CONT_COMPLETED,
            message_id=msg_id,
            in_tx_hook=_cert_max_finalize_hook,
        )
        if finalized_ok and created_nav_holder:
            await _drive_max_pending_navigation(
                created_nav_holder[0],
                client,
                states=states,
            )
        return "delivered"
    if status == "scope_changed":
        await finalize_receipt_continuation(
            async_session_maker,
            claim.receipt_id,
            user_id=user_id,
            claim_token=claim.claim_token,
            continuation_status=CONT_SKIPPED,
            error="skipped_scope_changed",
        )
        return "skipped"
    if status == "suppressed_template":
        await finalize_receipt_continuation(
            async_session_maker,
            claim.receipt_id,
            user_id=user_id,
            claim_token=claim.claim_token,
            continuation_status=CONT_SKIPPED,
            error=err or "suppressed_template_directive",
        )
        return "skipped"
    if status == "lease_lost":
        log.warning("MAX continuation lost lease before send user_id=%s receipt_id=%s", user_id, receipt_id)
        return "lease_lost"
    if status == "failed_uncertain":
        await finalize_receipt_continuation(
            async_session_maker,
            claim.receipt_id,
            user_id=user_id,
            claim_token=claim.claim_token,
            continuation_status=CONT_UNCERTAIN,
            error=err,
        )
        return "uncertain"

    finalized = await finalize_receipt_continuation(
        async_session_maker,
        claim.receipt_id,
        user_id=user_id,
        claim_token=claim.claim_token,
        continuation_status=CONT_FAILED,
        error=err,
    )
    if finalized and await media_edit_context_is_current(async_session_maker, user_id, claim.dialogue_id, claim.topic_id):
        try:
            target = {"chat_id": effective_chat_id} if effective_chat_id is not None else {"user_id": raw_max_user_id(user_id)}
            await client.send_message(text=CONTINUATION_FAILED_USER_MESSAGE, **target)
        except Exception as notify_err:
            log.warning("Could not send MAX continuation failure notice user_id=%s: %s", user_id, notify_err)
    return "failed"


async def recover_max_certificate_receipt(
    client: MaxApiClient,
    item: PendingReceiptWork,
    states: StateStore | None = None,
) -> None:
    """Recover pending Phase 2 event/DATA and/or Phase 3 continuation for one MAX receipt."""
    if item.needs_event:
        ev_res = await record_issuance_event_and_data(
            async_session_maker,
            item.receipt_id,
            user_id=item.user_id,
        )
        if not ev_res.recorded or not ev_res.scope_current:
            return
    if item.needs_continuation:
        await _run_max_certificate_continuation(
            client,
            item.chat_id,
            item.user_id,
            item.receipt_id,
            states=states,
        )


async def _deliver_media_template(
    client,
    chat_id,
    user_id,
    response,
    dialogue_id,
    topic_id,
    deferred_service_blocks=None,
    *,
    is_hidden_turn: bool = False,
    source_event_ids: tuple[str, ...] | list[str] = (),
    source_db_message_id: int | None = None,
) -> MaxMediaDelivery:
    async def current():
        return await media_edit_context_is_current(async_session_maker, user_id, dialogue_id, topic_id)
    if not await current():
        return MaxMediaDelivery()
    directive, clean = extract_template_directive(response)
    try:
        rendered = None
        max_caption = ""
        legacy_key = None
        serialized_deferred = None
        serialized_snapshot = None
        dup_fields: tuple = ()

        existing_by_event = await find_non_claimable_receipt_by_source_event(
            async_session_maker,
            user_id=user_id,
            source_event_ids=source_event_ids,
            source_db_message_id=source_db_message_id,
        )
        if existing_by_event is not None:
            receipt = existing_by_event
            issuance_key = receipt.issuance_key
            same_event = True
        else:
            if directive is None:
                raise TemplateRenderError('Не удалось распознать запрос на заполнение шаблона.')
            rendered = await render_media_template(
                directive,
                session_factory=async_session_maker,
                user_id=user_id,
                dialogue_id=dialogue_id,
                topic_id=topic_id,
                max_client=client,
            )
            if not rendered or not await current():
                return MaxMediaDelivery()
            await validate_rendered_template(async_session_maker, rendered, topic_id)

            clean, _buttons = extract_response_buttons(clean)
            clean = synchronize_template_caption(clean, rendered.actual_issue_date)
            max_caption = markdown_to_html(clean) if clean else ""
            if max_caption:
                max_caption = split_text(max_caption, 1024)[0]
            assistant_history_text = clean or '[Шаблон изображения]'

            issuance_key = make_issuance_key(rendered.media_id, user_id, rendered.values, rendered.actual_issue_date)
            legacy_key = legacy_lookup_key_if_applicable(rendered.media_id, user_id, rendered.values, rendered.actual_issue_date)
            serialized_deferred = serialize_service_blocks(deferred_service_blocks)
            serialized_snapshot = serialize_issued_snapshot(
                build_issued_snapshot(
                    media_id=rendered.media_id,
                    template_name=rendered.file_name,
                    config_identity=rendered.config_identity,
                    source_sha256=rendered.source_sha256,
                    user_id=user_id,
                    platform="max",
                    chat_id=chat_id,
                    dialogue_id=dialogue_id,
                    topic_id=topic_id,
                    issue_date=rendered.actual_issue_date,
                    values=rendered.values,
                    field_labels=rendered.field_labels,
                    assistant_history_text=assistant_history_text,
                    source_event_ids=source_event_ids,
                    source_db_message_id=source_db_message_id,
                )
            )

            receipt, created = await get_or_create_receipt(
                async_session_maker,
                user_id=user_id,
                topic_id=topic_id,
                dialogue_id=dialogue_id,
                issuance_key=issuance_key,
                legacy_issuance_key=legacy_key,
                chat_id=chat_id,
                deferred_data_json=serialized_deferred,
                issued_snapshot_json=serialized_snapshot,
                source_event_ids=source_event_ids,
                source_db_message_id=source_db_message_id,
            )

            same_event = (not created) and is_same_source_event(
                receipt.issued_snapshot_json,
                event_ids=source_event_ids,
                db_message_id=source_db_message_id,
            )
            dup_fields = tuple(ordered_snapshot_fields(rendered.values, rendered.field_labels))

        dup_template_name = rendered.file_name if rendered is not None else None

        if receipt.status == STATUS_COMPLETED:
            log.info("MAX template document already delivered and completed for user %s, key %s", user_id, issuance_key)
            await flush_legacy_deferred_data_if_any(async_session_maker, receipt.id, user_id=user_id)
            reply_kind = classify_existing_receipt_reply(
                receipt,
                is_hidden_turn=is_hidden_turn,
                same_source_event=same_event,
            )
            return MaxMediaDelivery(
                duplicate_reply_kind=reply_kind,
                duplicate_template_name=dup_template_name if reply_kind else None,
                duplicate_fields=dup_fields if reply_kind else (),
            )

        if receipt.status == STATUS_CERT_SENT:
            log.info("MAX template document already delivered (cert_sent) for user %s, receipt=%s", user_id, receipt.id)
            scope_ok = receipt.topic_id == scope_topic_id(topic_id) and receipt.dialogue_id == dialogue_id
            event_record_failed = False
            if receipt.event_status != EVENT_RECORDED:
                try:
                    ev_res = await record_issuance_event_and_data(async_session_maker, receipt.id, user_id=user_id)
                    scope_ok = bool(ev_res.recorded and ev_res.scope_current)
                except Exception as ev_err:
                    log.exception(
                        "Failed to record event/DATA for already-sent MAX receipt=%s user_id=%s; recovery will retry: %s",
                        receipt.id,
                        user_id,
                        ev_err,
                    )
                    event_record_failed = True
            cont_id = (
                receipt.id
                if scope_ok
                and not event_record_failed
                and receipt.continuation_status in (None, CONT_PENDING)
                and is_post_issuance_continuation_enabled()
                else None
            )
            reply_kind = None
            if cont_id is None:
                reply_kind = classify_existing_receipt_reply(
                    receipt,
                    is_hidden_turn=is_hidden_turn,
                    same_source_event=same_event,
                    event_record_failed=event_record_failed,
                    scope_ok=scope_ok,
                )
            return MaxMediaDelivery(
                continuation_receipt_id=cont_id,
                duplicate_reply_kind=reply_kind,
                duplicate_template_name=dup_template_name if reply_kind else None,
                duplicate_fields=dup_fields if reply_kind else (),
            )

        if receipt.status not in CLAIMABLE_SEND_STATUSES:
            log.warning(
                "MAX template issuance receipt %s is in non-claimable status=%s for user_id=%s; skipping repeat send.",
                receipt.id,
                receipt.status,
                user_id,
            )
            reply_kind = classify_existing_receipt_reply(
                receipt,
                is_hidden_turn=is_hidden_turn,
                same_source_event=same_event,
            )
            return MaxMediaDelivery(
                duplicate_reply_kind=reply_kind,
                duplicate_template_name=dup_template_name if reply_kind else None,
                duplicate_fields=dup_fields if reply_kind else (),
            )

        # Upload and re-validate BEFORE claiming sending_cert (upload does not deliver to chat)
        try:
            with tempfile.NamedTemporaryFile(suffix='.png') as temporary:
                temporary.write(rendered.image_bytes)
                temporary.flush()
                upload = await client.upload_file('file', temporary.name)
            token = upload.get('token') or upload.get('fileId') or upload.get('id')
            if not isinstance(token, str) or not token:
                raise TemplateRenderError('Не удалось отправить заполненный шаблон.')
            if not await current():
                await mark_receipt_failed_before_send(
                    async_session_maker,
                    receipt.id,
                    user_id=user_id,
                    claim_token=None,
                    error="Scope changed before MAX attachment delivery.",
                )
                return MaxMediaDelivery()
            await validate_rendered_template(async_session_maker, rendered, topic_id)
            if not await current():
                await mark_receipt_failed_before_send(
                    async_session_maker,
                    receipt.id,
                    user_id=user_id,
                    claim_token=None,
                    error="Scope changed after MAX template re-validation.",
                )
                return MaxMediaDelivery()
        except Exception as prep_err:
            await mark_receipt_failed_before_send(
                async_session_maker,
                receipt.id,
                user_id=user_id,
                claim_token=None,
                error=str(prep_err),
            )
            raise

        claim_token = await claim_receipt_for_sending(
            async_session_maker,
            receipt.id,
            user_id=user_id,
            chat_id=chat_id,
            deferred_data_json=serialized_deferred,
            issued_snapshot_json=serialized_snapshot,
            issuance_key=issuance_key,
            legacy_issuance_key=legacy_key,
            topic_id=topic_id,
            dialogue_id=dialogue_id,
        )
        if not claim_token:
            log.info("MAX template sending already claimed concurrently for receipt %s", receipt.id)
            return MaxMediaDelivery()

        try:
            async with receipt_lease_heartbeat(async_session_maker, receipt.id, claim_token):
                sent_cert = await client.send_media_attachment(
                    chat_id=chat_id,
                    media_type='file',
                    token=token,
                    caption=max_caption or 'certificate.png',
                )
        except Exception as send_err:
            await mark_receipt_delivery_uncertain(
                async_session_maker,
                receipt.id,
                user_id=user_id,
                claim_token=claim_token,
                error=str(send_err),
            )
            raise

        cert_msg_id = extract_sent_message_id(sent_cert) or (
            str(sent_cert) if sent_cert and not isinstance(sent_cert, (dict, list)) else None
        )
        try:
            marked_sent = await mark_receipt_cert_sent(
                async_session_maker,
                receipt.id,
                user_id=user_id,
                claim_token=claim_token,
                message_id=cert_msg_id,
                chat_id=chat_id,
            )
        except Exception as mark_err:
            log.exception(
                "MAX template document delivered (receipt=%s, user_id=%s, message_id=%s), "
                "but mark_receipt_cert_sent failed; leaving fail-closed for lease expiry: %s",
                receipt.id,
                user_id,
                cert_msg_id,
                mark_err,
            )
            return MaxMediaDelivery()
        if not marked_sent:
            log.warning(
                "MAX template document delivered (receipt=%s, user_id=%s, message_id=%s), "
                "but mark_receipt_cert_sent returned False; skipping Phase 2/3.",
                receipt.id,
                user_id,
                cert_msg_id,
            )
            return MaxMediaDelivery()

        try:
            ev_res = await record_issuance_event_and_data(async_session_maker, receipt.id, user_id=user_id)
        except Exception as ev_err:
            log.exception(
                "MAX template document delivered (receipt=%s, user_id=%s), but recording event/DATA failed; recovery will retry: %s",
                receipt.id,
                user_id,
                ev_err,
            )
            return MaxMediaDelivery()

        return MaxMediaDelivery(continuation_receipt_id=receipt.id if ev_res.scope_current else None)
    except Exception as exc:
        if await current():
            text = str(exc) if isinstance(exc, (TemplateRenderError, MediaSourceError)) else 'Не удалось заполнить шаблон изображения.'
            await client.send_message(chat_id=chat_id, text=text)
            await save_ai_message(user_id, text, dialogue_id=dialogue_id, topic_id=topic_id, require_current_scope=True)
        return MaxMediaDelivery()


async def _deliver_media_edit(
    client,
    chat_id,
    user_id,
    response,
    dialogue_id,
    topic_id,
    deferred_service_blocks=None,
    *,
    is_hidden_turn: bool = False,
    source_event_ids: tuple[str, ...] | list[str] = (),
    source_db_message_id: int | None = None,
) -> MaxMediaDelivery | None:
    if re.search(r'\bRENDER_IMG_MEDIA\b', response, re.I):
        return await _deliver_media_template(
            client,
            chat_id,
            user_id,
            response,
            dialogue_id,
            topic_id,
            deferred_service_blocks=deferred_service_blocks,
            is_hidden_turn=is_hidden_turn,
            source_event_ids=source_event_ids,
            source_db_message_id=source_db_message_id,
        )
    directive, clean_text = extract_media_edit_directive(response)
    if directive is None and clean_text == response.strip():
        return None

    async def current():
        return await media_edit_context_is_current(async_session_maker, user_id, dialogue_id, topic_id)

    if not await current():
        return True
    clean_text, buttons = extract_response_buttons(clean_text)
    if directive is None:
        error_text = "Не удалось распознать запрос на редактирование изображения."
        await client.send_message(chat_id=chat_id, text=error_text)
        await save_ai_message(user_id, error_text, dialogue_id=dialogue_id, topic_id=topic_id, require_current_scope=True)
        return True
    try:
        edited = await edit_media_image(
            directive, session_factory=async_session_maker, user_id=user_id,
            dialogue_id=dialogue_id, topic_id=topic_id, edit_image=edit_image, max_client=client,
        )
        if not await current():
            return True
        if not edited or not edited.image_bytes:
            raise MediaSourceError("Не удалось отредактировать изображение.")
        with tempfile.NamedTemporaryFile(suffix=".png") as temporary:
            temporary.write(edited.image_bytes)
            temporary.flush()
            result = await client.upload_file("image", temporary.name)
        if not await current():
            return True
        token = result.get("token") or result.get("fileId")
        if not token:
            raise MediaSourceError("Не удалось отправить отредактированное изображение.")
        await validate_edited_media_source(async_session_maker, media_id=edited.media_id, topic_id=topic_id, source_identity=edited.source_identity)
        if clean_text or buttons:
            choice_text = clean_text or await localized_system_text(user_id, "ui.ai.choose_action", "Выберите действие:")
            chunks = split_text(markdown_to_html(choice_text))
            for index, chunk in enumerate(chunks):
                if not await current():
                    return True
                await _send_ai_text(client, chat_id, None, [chunk], buttons if index == len(chunks) - 1 else [])
        if not await current():
            return True
        await validate_edited_media_source(async_session_maker, media_id=edited.media_id, topic_id=topic_id, source_identity=edited.source_identity)
        if not await current():
            return True
        await client.send_media_attachment(chat_id=chat_id, media_type="image", token=token)
        await save_ai_message(user_id, clean_text or '[Изображение]', dialogue_id=dialogue_id, topic_id=topic_id, require_current_scope=True)
    except Exception as exc:
        if await current():
            text = str(exc) if isinstance(exc, (MediaSourceError, ImageGeometryError)) else "Не удалось отредактировать изображение. Попробуйте позже."
            await client.send_message(chat_id=chat_id, text=text)
            await save_ai_message(user_id, text, dialogue_id=dialogue_id, topic_id=topic_id, require_current_scope=True)
    return True


async def _execute_ai_dialogue_turn(
    client: MaxApiClient,
    chat_id: int,
    user_id: int,
    prompt_text: str,
    *,
    exclude_message_id: int | None = None,
    original_message_id: int | None = None,
    states: StateStore | None = None,
    source_event_ids: tuple[str, ...] = (),
) -> None:
    thinking = await client.send_message(
        chat_id=chat_id,
        text=await localized_system_text(user_id, "ui.ai.thinking", "🤖 Думаю..."),
    )
    thinking_message_id = extract_sent_message_id(thinking)

    try:
        topic_phrase = None
        async with async_session_maker() as session:
            user = await session.get(User, user_id)
            request_dialogue_id = user.current_dialogue_id if user else None
            request_topic_id = user.current_topic_id if user else None
            if user and user.current_topic_id:
                topic_phrase = await get_random_message_by_topic(user.current_topic_id)
        final_prompt = prompt_text
        if topic_phrase:
            final_prompt = f"{prompt_text}\n\nКонтекст для ответа: {topic_phrase}"

        await _settle_max_pending_receipts(user_id, request_dialogue_id, request_topic_id)
        snapshot_capture_failed = False
        turn_snapshot: AITurnScopeSnapshot | None = None
        async with async_session_maker() as session:
            snap_user = await session.get(User, user_id)
            if snap_user is not None:
                turn_snapshot = await try_capture_ai_turn_scope_snapshot(
                    session,
                    snap_user,
                    expected_dialogue_id=request_dialogue_id,
                    expected_topic_id=request_topic_id,
                    use_expected_topic=True,
                )
                if turn_snapshot is None:
                    snapshot_capture_failed = True
        auto_nav_chain = AutoNavigationChain.from_user_turn(request_topic_id)

        resp_capture = {}
        response_text = await get_ai_response(
            user_id,
            final_prompt,
            exclude_message_id=exclude_message_id,
            response_capture=resp_capture,
        )
        if not response_text or not response_text.strip():
            raise AIServiceError("ИИ вернул пустой ответ")

        if turn_snapshot is not None:
            async with async_session_maker() as session:
                if not await is_ai_turn_scope_current(session, user_id, turn_snapshot):
                    log.info("Dropping stale MAX AI response after navigation user_id=%s", user_id)
                    if thinking_message_id:
                        schedule_max_message_cleanup(
                            client,
                            thinking_message_id,
                            user_id=user_id,
                            chat_id=chat_id,
                            context="_execute_ai_dialogue_turn.stale_scope",
                        )
                        thinking_message_id = None
                    return

        media_delivery = await _deliver_media_edit(
            client,
            chat_id,
            user_id,
            response_text,
            request_dialogue_id,
            request_topic_id,
            deferred_service_blocks=resp_capture.get("deferred_service_blocks"),
            source_event_ids=source_event_ids,
            source_db_message_id=original_message_id,
        )
        if media_delivery:
            if thinking_message_id:
                schedule_max_message_cleanup(
                    client,
                    thinking_message_id,
                    user_id=user_id,
                    chat_id=chat_id,
                    context="_execute_ai_dialogue_turn.media_delivery",
                )
                thinking_message_id = None
            if isinstance(media_delivery, MaxMediaDelivery) and media_delivery.continuation_receipt_id is not None:
                await _run_max_certificate_continuation(
                    client,
                    chat_id,
                    user_id,
                    media_delivery.continuation_receipt_id,
                    states=states,
                )
            elif isinstance(media_delivery, MaxMediaDelivery) and media_delivery.duplicate_reply_kind is not None:
                await _reply_after_suppressed_duplicate_template(
                    client,
                    chat_id,
                    user_id,
                    request_dialogue_id,
                    request_topic_id,
                    media_delivery,
                    user_text=prompt_text,
                    exclude_user_message_id=exclude_message_id,
                    states=states,
                )
            return

        switch_extraction = extract_topic_switch_directive(response_text)
        effective_switch_directive = switch_extraction.directive
        if switch_extraction.conflict_reason:
            log.warning(
                "Suppressed invalid/conflicting MAX SWITCH_TOPIC (%s) for user_id=%s",
                switch_extraction.conflict_reason,
                user_id,
            )

        should_start_test, response_without_test_directive = extract_test_start_directive(switch_extraction.clean_text)
        if should_start_test and switch_extraction.had_switch_directive:
            log.warning("Suppressed conflicting START_TEST and SWITCH_TOPIC directives in MAX response user_id=%s", user_id)
            should_start_test = False
            effective_switch_directive = None

        if should_start_test:
            clean_text = (response_without_test_directive or "").strip()
            text_to_send = markdown_to_html(clean_text) if clean_text else "Запускаю тест."
            if thinking_message_id:
                await client.edit_message(thinking_message_id, text=text_to_send)
                thinking_message_id = None
            else:
                await client.send_message(chat_id=chat_id, text=text_to_send)
            commit_res = await _commit_max_ai_turn_and_prepare_switch(
                user_id=user_id,
                turn_snapshot=turn_snapshot,
                assistant_text=response_without_test_directive,
                directive=None,
                auto_nav_chain=auto_nav_chain,
            )
            if not commit_res.scope_current:
                return
            from .tests import start_test

            await start_test(client, chat_id, user_id, states)
            return

        clean_response_text, response_buttons = extract_response_buttons(response_without_test_directive)

        img_match = re.search(r"GEN_IMG:\s*\[(.*?)\]|\[IMG:\s*(.*?)\]", clean_response_text, re.DOTALL)
        if img_match and switch_extraction.had_switch_directive:
            log.warning("Suppressed conflicting GEN_IMG/IMG and SWITCH_TOPIC directives in MAX response user_id=%s", user_id)
            clean_response_text = re.sub(r"GEN_IMG:\s*\[.*?\]|\[IMG:\s*.*?\]", "", clean_response_text, flags=re.DOTALL).strip()
            response_without_test_directive = re.sub(r"GEN_IMG:\s*\[.*?\]|\[IMG:\s*.*?\]", "", response_without_test_directive, flags=re.DOTALL).strip()
            img_match = None
            effective_switch_directive = None

        if switch_extraction.had_switch_directive and has_conflicting_navigation_buttons(response_buttons):
            log.warning("Suppressed conflicting navigation buttons and SWITCH_TOPIC in MAX response user_id=%s", user_id)
            effective_switch_directive = None

        if snapshot_capture_failed and effective_switch_directive is not None:
            log.warning(
                "Fail-closed: suppressed MAX SWITCH_TOPIC because turn snapshot capture failed user_id=%s",
                user_id,
            )
            effective_switch_directive = None

        will_switch_topic = (
            False
            if (snapshot_capture_failed or turn_snapshot is None)
            else await _can_execute_max_ai_topic_switch(
                user_id,
                request_topic_id,
                effective_switch_directive,
                auto_nav_chain,
            )
        )
        if will_switch_topic:
            response_buttons = filter_url_buttons_only(response_buttons)
        else:
            effective_switch_directive = None

        # Check for image generation directive GEN_IMG: [...] or [IMG: ...]
        if img_match:
            img_prompt = (img_match.group(1) or img_match.group(2) or "").strip()
            clean_text = re.sub(r"GEN_IMG:\s*\[.*?\]|\[IMG:\s*.*?\]", "", clean_response_text, flags=re.DOTALL).strip()
            buttons_sent = False
            gen_status_id: str | None = None
            if clean_text:
                if thinking_message_id:
                    try:
                        await client.edit_message(
                            thinking_message_id,
                            text=markdown_to_html(clean_text),
                            attachments=_response_buttons_keyboard(response_buttons),
                        )
                        thinking_message_id = None
                        buttons_sent = bool(response_buttons)
                        gen_status_id, _ = await _transition_localized_image_progress_status(
                            client,
                            chat_id,
                            user_id,
                            "ui.ai.generating_image",
                            "🖼 Генерирую новое изображение...",
                        )
                    except Exception as exc:
                        log.warning("Failed to deliver visible text before image generation: %s", exc)
                        gen_status_id, thinking_message_id = await _transition_localized_image_progress_status(
                            client,
                            chat_id,
                            user_id,
                            "ui.ai.generating_image",
                            "🖼 Генерирую новое изображение...",
                            reusable_mid=thinking_message_id,
                        )
                else:
                    try:
                        await client.send_message(
                            chat_id=chat_id,
                            text=markdown_to_html(clean_text),
                            attachments=_response_buttons_keyboard(response_buttons),
                        )
                        buttons_sent = bool(response_buttons)
                    except Exception as exc:
                        log.warning("Failed to deliver visible text before image generation: %s", exc)
                    gen_status_id, _ = await _transition_localized_image_progress_status(
                        client,
                        chat_id,
                        user_id,
                        "ui.ai.generating_image",
                        "🖼 Генерирую новое изображение...",
                    )
            else:
                gen_status_id, thinking_message_id = await _transition_localized_image_progress_status(
                    client,
                    chat_id,
                    user_id,
                    "ui.ai.generating_image",
                    "🖼 Генерирую новое изображение...",
                    reusable_mid=thinking_message_id,
                )

            try:
                img_bytes = await generate_image(img_prompt)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp.write(img_bytes)
                    tmp_path = tmp.name
                try:
                    result = await client.upload_file("image", tmp_path)
                    token = result.get("token") or result.get("fileId")
                    if token:
                        await client.send_media_attachment(chat_id=chat_id, media_type="image", token=token)
                    else:
                        await client.send_message(chat_id=chat_id, text="⚠️ Изображение сгенерировано, но не удалось отправить.")
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            except Exception as img_exc:
                log.exception("Image generation failed user_id=%s: %s", user_id, img_exc)
                await client.send_message(chat_id=chat_id, text="⚠️ Не удалось создать изображение. Попробуйте позже.")
            finally:
                if gen_status_id:
                    schedule_max_message_cleanup(
                        client,
                        gen_status_id,
                        user_id=user_id,
                        chat_id=chat_id,
                        context="_execute_ai_dialogue_turn.gen_status",
                    )
                    gen_status_id = None

            if response_buttons and not buttons_sent:
                try:
                    await client.send_message(
                        chat_id=chat_id,
                        text=await localized_system_text(user_id, "ui.ai.choose_action", "Выберите действие:"),
                        attachments=_response_buttons_keyboard(response_buttons),
                    )
                except Exception as exc:
                    log.warning("Failed to deliver fallback response buttons: %s", exc)
            await _commit_max_ai_turn_and_prepare_switch(
                user_id=user_id,
                turn_snapshot=turn_snapshot,
                assistant_text=response_without_test_directive,
                directive=None,
                auto_nav_chain=auto_nav_chain,
            )
            return

        if not clean_response_text and response_buttons:
            clean_response_text = await localized_system_text(user_id, "ui.ai.choose_action", "Выберите действие:")
        html_text = markdown_to_html(clean_response_text)
        chunks = split_text(html_text)
        thinking_message_id, _ = await _send_ai_text(
            client,
            chat_id,
            thinking_message_id,
            chunks,
            response_buttons,
            user_id=user_id,
            raise_on_error=bool(effective_switch_directive is not None),
        )
        if thinking_message_id:
            schedule_max_message_cleanup(
                client,
                thinking_message_id,
                user_id=user_id,
                chat_id=chat_id,
                context="_execute_ai_dialogue_turn.remaining_thinking",
            )
            thinking_message_id = None
        commit_outcome = await _commit_max_ai_turn_and_prepare_switch(
            user_id=user_id,
            turn_snapshot=turn_snapshot,
            assistant_text=response_without_test_directive,
            directive=effective_switch_directive,
            auto_nav_chain=auto_nav_chain,
            chat_id=chat_id,
        )
        await _complete_max_prepared_switch(
            client,
            chat_id,
            user_id,
            commit_outcome,
            states=states,
        )
        log.info("AI dialogue completed user_id=%s chat_id=%s chunks=%s", user_id, chat_id, len(chunks))
    except AIServiceError as exc:
        log.exception("AIServiceError: %s", exc)
        attachments = []
        failed_log_id = getattr(exc, "ai_log_id", None)
        if not failed_log_id and getattr(exc, "ai_log_ids", None):
            failed_log_id = exc.ai_log_ids[-1]
        retryable_group = is_retryable_ai_error(exc)
        retryable_terminal = bool(original_message_id and failed_log_id and retryable_group)
        if retryable_terminal:
            from ..keyboards import ai_retry_keyboard_max
            retry_text = await localized_system_text(
                user_id,
                "ui.ai.retry_request",
                "🔄 Повторить запрос",
            )
            attachments = ai_retry_keyboard_max(
                original_message_id,
                failed_log_id=failed_log_id,
                text=retry_text,
            )
        text = await _localized_ai_terminal_message(user_id, retryable_group)
        if thinking_message_id:
            await client.edit_message(thinking_message_id, text=text, attachments=attachments)
            thinking_message_id = None
        else:
            await client.send_message(chat_id=chat_id, text=text, attachments=attachments)
    except Exception:
        log.exception("Unexpected bot dialogue failure user_id=%s chat_id=%s", user_id, chat_id)
        error_text = await localized_system_text(
            user_id,
            "ui.ai.internal_failed",
            "Произошла внутренняя ошибка. Попробуйте позже.",
        )
        if thinking_message_id:
            await client.edit_message(thinking_message_id, text=error_text)
            thinking_message_id = None
        else:
            await client.send_message(chat_id=chat_id, text=error_text)
    finally:
        if thinking_message_id:
            schedule_max_message_cleanup(
                client,
                thinking_message_id,
                user_id=user_id,
                chat_id=chat_id,
                context="_execute_ai_dialogue_turn.finally",
            )
            thinking_message_id = None


async def run_ai_dialogue(
    client: MaxApiClient,
    chat_id: int,
    user_id: int,
    prompt_text: str,
    states: StateStore | None = None,
    *,
    source_message_id: str | None = None,
) -> None:
    log.info("AI dialogue requested user_id=%s chat_id=%s", user_id, chat_id)
    await _settle_max_pending_receipts(user_id)
    user_msg = await save_user_message(user_id, prompt_text)
    exclude_message_id = user_msg.id if user_msg else None
    eff_source_mid = source_message_id if source_message_id is not None else current_source_message_id.get()
    event_ids = (f"max_mid:{eff_source_mid}",) if eff_source_mid else ()
    await _execute_ai_dialogue_turn(
        client,
        chat_id,
        user_id,
        prompt_text,
        exclude_message_id=exclude_message_id,
        original_message_id=exclude_message_id,
        states=states,
        source_event_ids=event_ids,
    )


async def retry_ai_dialogue(
    client: MaxApiClient,
    chat_id: int,
    user_id: int,
    original_message_id: int,
    states: StateStore | None = None,
) -> None:
    log.info("AI dialogue retry requested user_id=%s chat_id=%s original_message_id=%s", user_id, chat_id, original_message_id)
    async with async_session_maker() as session:
        original_msg = await session.get(DBMessage, original_message_id)
        user = await session.get(User, user_id)
        if not original_msg or not user:
            log.warning("Original message or user not found for retry: msg=%s user=%s", original_message_id, user_id)
            return
        if original_msg.user_id != user_id or original_msg.role != "user":
            log.warning("Original message does not match user or role for retry: %s", original_msg)
            return
        if original_msg.dialogue_id != user.current_dialogue_id or original_msg.topic_id != user.current_topic_id:
            log.warning("Original message scope does not match user current scope for retry")
            return
        prompt_text = original_msg.content

    await _execute_ai_dialogue_turn(
        client,
        chat_id,
        user_id,
        prompt_text,
        exclude_message_id=original_message_id,
        original_message_id=original_message_id,
        states=states,
    )


async def run_hidden_ai_kickoff(
    client: MaxApiClient,
    chat_id: int | None,
    user_id: int,
    synthetic_prompt: str,
    expected_dialogue_id: int | None = None,
    expected_topic_id: int | None = None,
    states: StateStore | None = None,
    exclude_message_id: int | None = None,
    *,
    allow_media_template_render: bool = True,
    track_user_activity: bool = True,
    suppress_error_message: bool = False,
    before_send_hook: object = None,
    auto_nav_chain: AutoNavigationChain | None = None,
    defer_topic_switch: bool = False,
) -> MaxKickoffOutcome:
    log.info(
        "Hidden AI kickoff requested user_id=%s chat_id=%s expected_d=%s expected_t=%s",
        user_id,
        chat_id,
        expected_dialogue_id,
        expected_topic_id,
    )
    send_target: dict = {"chat_id": chat_id} if chat_id is not None else {"user_id": raw_max_user_id(user_id)}
    is_continuation_turn = not allow_media_template_render
    send_started = False
    resp_capture: dict = {}
    last_gate_fail_status = "lease_lost"

    async def _enter_send_gate() -> bool:
        nonlocal send_started, last_gate_fail_status
        if send_started:
            return True
        if callable(before_send_hook):
            deferred_blocks = resp_capture.get("deferred_service_blocks") if is_continuation_turn else None
            deferred_scope = resp_capture.get("deferred_service_scope") if is_continuation_turn else None
            reason_out: list[str] = []
            ok = await before_send_hook(
                deferred_service_blocks=deferred_blocks,
                service_scope=deferred_scope,
                reason_out=reason_out,
            )
            if not ok:
                last_gate_fail_status = reason_out[0] if reason_out else "lease_lost"
                return False
        send_started = True
        return True

    # Pre-call validation (ABA-safe via navigation system_event ID)
    async with async_session_maker() as session:
        user = await session.get(User, user_id)
        if not user:
            return MaxKickoffOutcome("scope_changed")
        if expected_dialogue_id is not None and user.current_dialogue_id != expected_dialogue_id:
            log.info("Pre-call drop: dialogue_id mismatch (user=%s, expected=%s)", user.current_dialogue_id, expected_dialogue_id)
            return MaxKickoffOutcome("scope_changed")
        if expected_topic_id is not None and user.current_topic_id != expected_topic_id:
            log.info("Pre-call drop: topic_id mismatch (user=%s, expected=%s)", user.current_topic_id, expected_topic_id)
            return MaxKickoffOutcome("scope_changed")
        if expected_topic_id is None and user.current_topic_id is not None:
            log.info("Pre-call drop: expected main (None) but user.current_topic_id=%s", user.current_topic_id)
            return MaxKickoffOutcome("scope_changed")
        snapshot_capture_failed = False
        turn_snapshot = await try_capture_ai_turn_scope_snapshot(
            session,
            user,
            user_id=user_id,
            expected_dialogue_id=expected_dialogue_id if expected_dialogue_id is not None else user.current_dialogue_id,
            expected_topic_id=expected_topic_id,
            use_expected_topic=True,
            expected_system_event_id=exclude_message_id if not is_continuation_turn else None,
        )
        if turn_snapshot is None:
            snapshot_capture_failed = True
            if is_continuation_turn or defer_topic_switch:
                log.warning("Pre-call fail-closed drop: snapshot capture failed user_id=%s", user_id)
                return MaxKickoffOutcome("failed_before_send", error="scope_snapshot_capture_failed")
        elif not await is_ai_turn_scope_current(session, user_id, turn_snapshot, user=user):
            log.info("Pre-call drop: ABA navigation epoch changed user_id=%s", user_id)
            return MaxKickoffOutcome("scope_changed")
    effective_chain = (
        auto_nav_chain.with_current_scope(expected_topic_id)
        if auto_nav_chain is not None
        else AutoNavigationChain.from_user_turn(expected_topic_id)
    )

    # Avoid emitting a persistent thinking message before before_send_hook fencing on continuation turns.
    thinking_message_id = None
    if not is_continuation_turn:
        thinking = await client.send_message(
            text=await localized_system_text(user_id, "ui.ai.thinking", "🤖 Думаю..."),
            **send_target,
        )
        thinking_message_id = extract_sent_message_id(thinking)

    try:
        topic_phrase = None
        if expected_topic_id:
            topic_phrase = await get_random_message_by_topic(expected_topic_id)
        final_prompt = synthetic_prompt
        if topic_phrase:
            final_prompt = f"{synthetic_prompt}\n\nКонтекст для ответа: {topic_phrase}"

        resp_capture = {}
        ai_kwargs: dict = {
            "exclude_message_id": exclude_message_id,
            "response_capture": resp_capture,
            "track_user_activity": track_user_activity,
        }
        if is_continuation_turn:
            ai_kwargs["defer_side_effects"] = True
        response_text = await get_ai_response(
            user_id,
            final_prompt,
            **ai_kwargs,
        )
        if not response_text or not response_text.strip():
            raise AIServiceError("ИИ вернул пустой ответ")

        # Post-call validation (ABA-safe)
        async with async_session_maker() as session:
            db_user = await session.get(User, user_id)
            if not db_user:
                scope_ok = False
            elif turn_snapshot is not None:
                scope_ok = await is_ai_turn_scope_current(session, user_id, turn_snapshot, user=db_user)
            else:
                scope_ok = (
                    (expected_dialogue_id is None or db_user.current_dialogue_id == expected_dialogue_id)
                    and db_user.current_topic_id == expected_topic_id
                )
            if not scope_ok:
                log.info("Post-call drop: scope/ABA mismatch user_id=%s", user_id)
                if thinking_message_id:
                    schedule_max_message_cleanup(
                        client,
                        thinking_message_id,
                        user_id=user_id,
                        chat_id=chat_id,
                        context="run_hidden_ai_kickoff.scope_mismatch",
                    )
                    thinking_message_id = None
                return MaxKickoffOutcome("scope_changed")

        if is_continuation_turn and re.search(r'\bRENDER_IMG_MEDIA\b', response_text, re.I):
            if thinking_message_id:
                schedule_max_message_cleanup(
                    client,
                    thinking_message_id,
                    user_id=user_id,
                    chat_id=chat_id,
                    context="run_hidden_ai_kickoff.suppressed_template",
                )
                thinking_message_id = None
            log.warning(
                "Suppressed unexpected RENDER_IMG_MEDIA directive during MAX continuation turn "
                "user_id=%s dialogue_id=%s topic_id=%s",
                user_id,
                expected_dialogue_id,
                expected_topic_id,
            )
            return MaxKickoffOutcome(
                "suppressed_template",
                error="Suppressed unexpected RENDER_IMG_MEDIA directive during continuation turn",
            )

        if is_continuation_turn and re.search(r'\bEDIT_IMG_MEDIA\b', response_text, re.I):
            if chat_id is None or not await _enter_send_gate():
                if thinking_message_id:
                    schedule_max_message_cleanup(
                        client,
                        thinking_message_id,
                        user_id=user_id,
                        chat_id=chat_id,
                        context="run_hidden_ai_kickoff.edit_gate_failed",
                    )
                    thinking_message_id = None
                return MaxKickoffOutcome(last_gate_fail_status if chat_id is not None else "failed_before_send", error="MAX chat_id unavailable for EDIT_IMG_MEDIA" if chat_id is None else None)

        if chat_id is not None:
            media_delivery = await _deliver_media_edit(
                client,
                chat_id,
                user_id,
                response_text,
                expected_dialogue_id,
                expected_topic_id,
                deferred_service_blocks=None if is_continuation_turn else resp_capture.get("deferred_service_blocks"),
                is_hidden_turn=True,
            )
            if media_delivery:
                if thinking_message_id:
                    schedule_max_message_cleanup(
                        client,
                        thinking_message_id,
                        user_id=user_id,
                        chat_id=chat_id,
                        context="run_hidden_ai_kickoff.media_delivery",
                    )
                    thinking_message_id = None
                if isinstance(media_delivery, MaxMediaDelivery) and media_delivery.continuation_receipt_id is not None:
                    await _run_max_certificate_continuation(
                        client,
                        chat_id,
                        user_id,
                        media_delivery.continuation_receipt_id,
                        states=states,
                    )
                return MaxKickoffOutcome("delivered")

        switch_extraction = extract_topic_switch_directive(response_text)
        effective_switch_directive = switch_extraction.directive
        if switch_extraction.conflict_reason:
            log.warning(
                "Suppressed invalid/conflicting MAX kickoff SWITCH_TOPIC (%s) for user_id=%s",
                switch_extraction.conflict_reason,
                user_id,
            )

        should_start_test, response_without_test_directive = extract_test_start_directive(switch_extraction.clean_text)
        if should_start_test and switch_extraction.had_switch_directive:
            log.warning("Suppressed conflicting START_TEST and SWITCH_TOPIC in MAX kickoff user_id=%s", user_id)
            should_start_test = False
            effective_switch_directive = None

        clean_response_text, response_buttons = extract_response_buttons(response_without_test_directive)

        img_match = re.search(r"GEN_IMG:\s*\[(.*?)\]|\[IMG:\s*(.*?)\]", clean_response_text, re.DOTALL)
        if img_match and switch_extraction.had_switch_directive:
            log.warning("Suppressed conflicting GEN_IMG/IMG and SWITCH_TOPIC in MAX kickoff user_id=%s", user_id)
            clean_response_text = re.sub(r"GEN_IMG:\s*\[.*?\]|\[IMG:\s*.*?\]", "", clean_response_text, flags=re.DOTALL).strip()
            response_without_test_directive = re.sub(r"GEN_IMG:\s*\[.*?\]|\[IMG:\s*.*?\]", "", response_without_test_directive, flags=re.DOTALL).strip()
            img_match = None
            effective_switch_directive = None

        if switch_extraction.had_switch_directive and has_conflicting_navigation_buttons(response_buttons):
            log.warning("Suppressed conflicting navigation buttons and SWITCH_TOPIC in MAX kickoff user_id=%s", user_id)
            effective_switch_directive = None

        will_switch_topic = (
            False
            if (snapshot_capture_failed or turn_snapshot is None)
            else await _can_execute_max_ai_topic_switch(
                user_id,
                expected_topic_id,
                effective_switch_directive,
                effective_chain,
            )
        )
        if will_switch_topic:
            response_buttons = filter_url_buttons_only(response_buttons)
        else:
            effective_switch_directive = None

        if (
            is_continuation_turn
            and not should_start_test
            and effective_switch_directive is None
            and not (clean_response_text or "").strip()
            and not response_buttons
        ):
            raise AIServiceError("ИИ вернул пустой ответ")

        if not await _enter_send_gate():
            if thinking_message_id:
                schedule_max_message_cleanup(
                    client,
                    thinking_message_id,
                    user_id=user_id,
                    chat_id=chat_id,
                    context="run_hidden_ai_kickoff.send_gate_failed",
                )
                thinking_message_id = None
            return MaxKickoffOutcome(last_gate_fail_status)

        if should_start_test:
            clean_text = (response_without_test_directive or "").strip()
            text_to_send = markdown_to_html(clean_text) if clean_text else "Запускаю тест."
            sent_mid = thinking_message_id
            if thinking_message_id:
                await client.edit_message(thinking_message_id, text=text_to_send)
                thinking_message_id = None
            else:
                sent = await client.send_message(text=text_to_send, **send_target)
                sent_mid = extract_sent_message_id(sent)
            commit_res = await _commit_max_ai_turn_and_prepare_switch(
                user_id=user_id,
                turn_snapshot=turn_snapshot,
                assistant_text=response_without_test_directive,
                directive=None,
                auto_nav_chain=effective_chain,
            )
            if not commit_res.scope_current:
                return MaxKickoffOutcome("scope_changed")
            if chat_id is not None:
                from .tests import start_test

                await start_test(client, chat_id, user_id, states)
            return MaxKickoffOutcome("delivered", message_id=sent_mid)

        # Check for image generation directive GEN_IMG: [...] or [IMG: ...]
        if img_match and chat_id is not None:
            img_prompt = (img_match.group(1) or img_match.group(2) or "").strip()
            clean_text = re.sub(r"GEN_IMG:\s*\[.*?\]|\[IMG:\s*.*?\]", "", clean_response_text, flags=re.DOTALL).strip()
            buttons_sent = False
            gen_status_id: str | None = None
            if clean_text:
                if thinking_message_id:
                    try:
                        await client.edit_message(
                            thinking_message_id,
                            text=markdown_to_html(clean_text),
                            attachments=_response_buttons_keyboard(response_buttons),
                        )
                        thinking_message_id = None
                        buttons_sent = bool(response_buttons)
                        gen_status_id, _ = await _transition_localized_image_progress_status(
                            client,
                            chat_id,
                            user_id,
                            "ui.ai.generating_image",
                            "🖼 Генерирую новое изображение...",
                        )
                    except Exception as exc:
                        log.warning("Failed to deliver visible text before kickoff image generation: %s", exc)
                        gen_status_id, thinking_message_id = await _transition_localized_image_progress_status(
                            client,
                            chat_id,
                            user_id,
                            "ui.ai.generating_image",
                            "🖼 Генерирую новое изображение...",
                            reusable_mid=thinking_message_id,
                        )
                else:
                    try:
                        await client.send_message(
                            chat_id=chat_id,
                            text=markdown_to_html(clean_text),
                            attachments=_response_buttons_keyboard(response_buttons),
                        )
                        buttons_sent = bool(response_buttons)
                    except Exception as exc:
                        log.warning("Failed to deliver visible text before kickoff image generation: %s", exc)
                    gen_status_id, _ = await _transition_localized_image_progress_status(
                        client,
                        chat_id,
                        user_id,
                        "ui.ai.generating_image",
                        "🖼 Генерирую новое изображение...",
                    )
            else:
                gen_status_id, thinking_message_id = await _transition_localized_image_progress_status(
                    client,
                    chat_id,
                    user_id,
                    "ui.ai.generating_image",
                    "🖼 Генерирую новое изображение...",
                    reusable_mid=thinking_message_id,
                )

            try:
                img_bytes = await generate_image(img_prompt)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp.write(img_bytes)
                    tmp_path = tmp.name
                try:
                    result = await client.upload_file("image", tmp_path)
                    token = result.get("token") or result.get("fileId")
                    if token:
                        await client.send_media_attachment(chat_id=chat_id, media_type="image", token=token)
                    else:
                        await client.send_message(chat_id=chat_id, text="⚠️ Изображение сгенерировано, но не удалось отправить.")
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            except Exception as img_exc:
                log.exception("Image generation failed user_id=%s: %s", user_id, img_exc)
                await client.send_message(chat_id=chat_id, text="⚠️ Не удалось создать изображение. Попробуйте позже.")
            finally:
                if gen_status_id:
                    schedule_max_message_cleanup(
                        client,
                        gen_status_id,
                        user_id=user_id,
                        chat_id=chat_id,
                        context="run_hidden_ai_kickoff.gen_status",
                    )
                    gen_status_id = None

            if response_buttons and not buttons_sent:
                try:
                    await client.send_message(
                        chat_id=chat_id,
                        text=await localized_system_text(user_id, "ui.ai.choose_action", "Выберите действие:"),
                        attachments=_response_buttons_keyboard(response_buttons),
                    )
                except Exception as exc:
                    log.warning("Failed to deliver kickoff fallback response buttons: %s", exc)
            await _commit_max_ai_turn_and_prepare_switch(
                user_id=user_id,
                turn_snapshot=turn_snapshot,
                assistant_text=response_without_test_directive,
                directive=None,
                auto_nav_chain=effective_chain,
            )
            return MaxKickoffOutcome("delivered")

        if not clean_response_text and response_buttons:
            clean_response_text = await localized_system_text(user_id, "ui.ai.choose_action", "Выберите действие:")
        html_text = markdown_to_html(clean_response_text)
        chunks = split_text(html_text)
        used_mid = thinking_message_id
        thinking_message_id, _ = await _send_ai_text(
            client,
            chat_id,
            thinking_message_id,
            chunks,
            response_buttons,
            user_id=user_id,
            raise_on_error=bool(is_continuation_turn or effective_switch_directive is not None),
        )
        if thinking_message_id:
            schedule_max_message_cleanup(
                client,
                thinking_message_id,
                user_id=user_id,
                chat_id=chat_id,
                context="run_hidden_ai_kickoff.remaining_thinking",
            )
            thinking_message_id = None
        if is_continuation_turn or defer_topic_switch:
            async with async_session_maker() as s_chk:
                if not await is_ai_turn_scope_current(s_chk, user_id, turn_snapshot):
                    return MaxKickoffOutcome("scope_changed")
            return MaxKickoffOutcome(
                "delivered",
                message_id=used_mid,
                pending_topic_switch=effective_switch_directive,
                pending_turn_snapshot=turn_snapshot,
                pending_auto_nav_chain=effective_chain,
                assistant_text=response_without_test_directive,
            )

        commit_outcome = await _commit_max_ai_turn_and_prepare_switch(
            user_id=user_id,
            turn_snapshot=turn_snapshot,
            assistant_text=response_without_test_directive,
            directive=effective_switch_directive,
            auto_nav_chain=effective_chain,
            chat_id=chat_id,
        )
        if not commit_outcome.scope_current:
            return MaxKickoffOutcome("scope_changed")
        await _complete_max_prepared_switch(
            client,
            chat_id,
            user_id,
            commit_outcome,
            states=states,
        )
        log.info("Hidden AI kickoff completed user_id=%s chat_id=%s chunks=%s", user_id, chat_id, len(chunks))
        return MaxKickoffOutcome("delivered", message_id=used_mid)
    except AIServiceError as exc:
        log.exception("AIServiceError: %s", exc)
        if suppress_error_message:
            if thinking_message_id:
                schedule_max_message_cleanup(
                    client,
                    thinking_message_id,
                    user_id=user_id,
                    chat_id=chat_id,
                    context="run_hidden_ai_kickoff.ai_service_error",
                )
                thinking_message_id = None
            return MaxKickoffOutcome("failed_uncertain" if send_started else "failed_before_send", error=str(exc))
        error_text = await localized_system_text(
            user_id,
            "ui.ai.service_unavailable.max",
            "Сервис ИИ временно недоступен. Попробуйте позже.",
        )
        if thinking_message_id:
            await client.edit_message(thinking_message_id, text=error_text)
            thinking_message_id = None
        else:
            await client.send_message(text=error_text, **send_target)
        return MaxKickoffOutcome("failed_uncertain" if send_started else "failed_before_send", error=str(exc))
    except Exception as exc:
        log.exception("Unexpected bot dialogue failure user_id=%s chat_id=%s", user_id, chat_id)
        if suppress_error_message:
            if thinking_message_id:
                schedule_max_message_cleanup(
                    client,
                    thinking_message_id,
                    user_id=user_id,
                    chat_id=chat_id,
                    context="run_hidden_ai_kickoff.unexpected_error",
                )
                thinking_message_id = None
            return MaxKickoffOutcome("failed_uncertain" if send_started else "failed_before_send", error=str(exc))
        error_text = await localized_system_text(
            user_id,
            "ui.ai.internal_failed",
            "Произошла внутренняя ошибка. Попробуйте позже.",
        )
        if thinking_message_id:
            await client.edit_message(thinking_message_id, text=error_text)
            thinking_message_id = None
        else:
            await client.send_message(text=error_text, **send_target)
        return MaxKickoffOutcome("failed_uncertain" if send_started else "failed_before_send", error=str(exc))
    finally:
        if thinking_message_id:
            schedule_max_message_cleanup(
                client,
                thinking_message_id,
                user_id=user_id,
                chat_id=chat_id,
                context="run_hidden_ai_kickoff.finally",
            )
            thinking_message_id = None


def _extract_ai_directive_payload(text: str, directive: str) -> tuple[str | None, str]:
    pattern = rf"{directive}:\s*(.+?)(?=\n\s*\n|\n(?:[#>*-]|\d+\.)\s|\Z)"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if not match:
        return None, text.strip()

    payload = match.group(1).strip()
    clean_text = (text[:match.start()] + text[match.end():]).strip()
    return payload, clean_text


async def run_ai_dialogue_with_image(
    client: MaxApiClient,
    chat_id: int,
    user_id: int,
    image_bytes: bytes,
    caption: str,
    *,
    source_message_id: str | None = None,
) -> None:
    """Run AI vision analysis on the provided image bytes."""
    from ..ai import analyze_image
    from vision_reliability import VisionExecutionContext

    log.info("AI vision requested user_id=%s chat_id=%s", user_id, chat_id)
    prompt = caption or "Опиши это изображение подробно."
    await _settle_max_pending_receipts(user_id)
    user_msg = await save_user_message(user_id, f"[Изображение] {prompt}")
    user_msg_id = getattr(user_msg, "id", None) if user_msg else None
    request_dialogue_id = getattr(user_msg, 'dialogue_id', None)
    request_topic_id = getattr(user_msg, 'topic_id', None)
    snapshot_capture_failed = False
    turn_snapshot: AITurnScopeSnapshot | None = None
    try:
        async with async_session_maker() as session:
            snap_user = await session.get(User, user_id)
            if snap_user is not None:
                turn_snapshot = await try_capture_ai_turn_scope_snapshot(
                    session,
                    snap_user,
                    expected_dialogue_id=request_dialogue_id,
                    expected_topic_id=request_topic_id,
                    use_expected_topic=True,
                )
                if turn_snapshot is None:
                    snapshot_capture_failed = True
    except OperationalError:
        turn_snapshot = None
    auto_nav_chain = AutoNavigationChain.from_user_turn(request_topic_id)
    thinking = await client.send_message(
        chat_id=chat_id,
        text=await localized_system_text(user_id, "ui.ai.image_analyzing", "🤖 Анализирую изображение..."),
    )
    thinking_message_id = extract_sent_message_id(thinking)

    execution_context = VisionExecutionContext(
        user_id=user_id,
        chat_id=chat_id,
        platform="max",
        bot_name=None,
        bot=None,
    )

    try:
        resp_capture = {}
        response_text = await analyze_image(
            user_id,
            image_bytes,
            prompt,
            exclude_message_id=user_msg_id,
            execution_context=execution_context,
            response_capture=resp_capture,
        )
        if not response_text or not response_text.strip():
            raise AIServiceError("ИИ вернул пустой ответ при анализе изображения")

        if turn_snapshot is not None:
            async with async_session_maker() as session:
                if not await is_ai_turn_scope_current(session, user_id, turn_snapshot):
                    if thinking_message_id:
                        schedule_max_message_cleanup(
                            client,
                            thinking_message_id,
                            user_id=user_id,
                            chat_id=chat_id,
                            context="run_ai_dialogue_with_image.stale_scope",
                        )
                        thinking_message_id = None
                    return

        eff_source_mid = source_message_id if source_message_id is not None else current_source_message_id.get()
        media_delivery = await _deliver_media_edit(
            client,
            chat_id,
            user_id,
            response_text,
            request_dialogue_id,
            request_topic_id,
            deferred_service_blocks=resp_capture.get("deferred_service_blocks"),
            source_event_ids=(f"max_mid:{eff_source_mid}",) if eff_source_mid else (),
            source_db_message_id=user_msg_id,
        )
        if media_delivery:
            if thinking_message_id:
                schedule_max_message_cleanup(
                    client,
                    thinking_message_id,
                    user_id=user_id,
                    chat_id=chat_id,
                    context="run_ai_dialogue_with_image.media_delivery",
                )
                thinking_message_id = None
            if isinstance(media_delivery, MaxMediaDelivery) and media_delivery.continuation_receipt_id is not None:
                await _run_max_certificate_continuation(
                    client,
                    chat_id,
                    user_id,
                    media_delivery.continuation_receipt_id,
                )
            elif isinstance(media_delivery, MaxMediaDelivery) and media_delivery.duplicate_reply_kind is not None:
                await _reply_after_suppressed_duplicate_template(
                    client,
                    chat_id,
                    user_id,
                    request_dialogue_id,
                    request_topic_id,
                    media_delivery,
                    user_text=f"[Изображение] {prompt}",
                    exclude_user_message_id=user_msg_id,
                )
            return
        switch_extraction = extract_topic_switch_directive(response_text)
        effective_switch_directive = switch_extraction.directive
        edit_prompt, clean_text = _extract_ai_directive_payload(switch_extraction.clean_text, "EDIT_IMG")
        gen_prompt, clean_text = _extract_ai_directive_payload(clean_text, "GEN_IMG")
        if switch_extraction.had_switch_directive and (edit_prompt or gen_prompt):
            log.warning("Suppressed conflicting EDIT_IMG/GEN_IMG and SWITCH_TOPIC in MAX vision user_id=%s", user_id)
            edit_prompt = None
            gen_prompt = None
            effective_switch_directive = None

        clean_text, vision_buttons = extract_response_buttons(clean_text)
        if switch_extraction.had_switch_directive and has_conflicting_navigation_buttons(vision_buttons):
            effective_switch_directive = None
        will_switch_topic = (
            False
            if (snapshot_capture_failed or turn_snapshot is None)
            else await _can_execute_max_ai_topic_switch(
                user_id,
                request_topic_id,
                effective_switch_directive,
                auto_nav_chain,
            )
        )
        if will_switch_topic:
            vision_buttons = filter_url_buttons_only(vision_buttons)
        else:
            effective_switch_directive = None

        html_text = markdown_to_html(clean_text)
        chunks = [c for c in split_text(html_text) if c.strip()] if clean_text else []

        if chunks or vision_buttons:
            if not chunks and vision_buttons:
                fallback_choose = await localized_system_text(user_id, "ui.ai.choose_action", "Выберите действие:")
                chunks = [markdown_to_html(fallback_choose)]
            thinking_message_id, _ = await _send_ai_text(
                client,
                chat_id,
                thinking_message_id,
                chunks,
                vision_buttons,
                user_id=user_id,
                raise_on_error=bool(effective_switch_directive is not None),
            )

        if edit_prompt:
            edit_status_id, thinking_message_id = await _transition_localized_image_progress_status(
                client,
                chat_id,
                user_id,
                "ui.ai.editing_image",
                "🎨 Редактирую ваше фото...",
                reusable_mid=thinking_message_id,
            )

            try:
                edited_data = await edit_image(edit_prompt, image_bytes)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp.write(edited_data)
                    tmp_path = tmp.name
                try:
                    result = await client.upload_file("image", tmp_path)
                    token = result.get("token") or result.get("fileId")
                    if token:
                        await client.send_media_attachment(chat_id=chat_id, media_type="image", token=token)
                    else:
                        await client.send_message(chat_id=chat_id, text="⚠️ Фото отредактировано, но не удалось отправить.")
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            except ImageGeometryError as img_exc:
                if await media_edit_context_is_current(async_session_maker, user_id, request_dialogue_id, request_topic_id):
                    await client.send_message(chat_id=chat_id, text=str(img_exc))
                    await save_ai_message(user_id, str(img_exc), dialogue_id=request_dialogue_id, topic_id=request_topic_id, require_current_scope=True)
            except Exception as img_exc:
                log.exception("Image edit failed user_id=%s: %s", user_id, img_exc)
                await client.send_message(chat_id=chat_id, text="⚠️ Не удалось изменить изображение.")
            finally:
                if edit_status_id:
                    schedule_max_message_cleanup(
                        client,
                        edit_status_id,
                        user_id=user_id,
                        chat_id=chat_id,
                        context="run_ai_dialogue_with_image.edit_status",
                    )
                    edit_status_id = None

        elif gen_prompt:
            gen_status_id, thinking_message_id = await _transition_localized_image_progress_status(
                client,
                chat_id,
                user_id,
                "ui.ai.generating_image",
                "🖼 Генерирую новое изображение...",
                reusable_mid=thinking_message_id,
            )

            try:
                new_img = await generate_image(gen_prompt)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp.write(new_img)
                    tmp_path = tmp.name
                try:
                    result = await client.upload_file("image", tmp_path)
                    token = result.get("token") or result.get("fileId")
                    if token:
                        await client.send_media_attachment(chat_id=chat_id, media_type="image", token=token)
                    else:
                        await client.send_message(chat_id=chat_id, text="⚠️ Изображение сгенерировано, но не удалось отправить.")
                finally:
                    Path(tmp_path).unlink(missing_ok=True)
            except Exception as img_exc:
                log.exception("Image generation failed user_id=%s: %s", user_id, img_exc)
                await client.send_message(chat_id=chat_id, text="⚠️ Не удалось сгенерировать изображение.")
            finally:
                if gen_status_id:
                    schedule_max_message_cleanup(
                        client,
                        gen_status_id,
                        user_id=user_id,
                        chat_id=chat_id,
                        context="run_ai_dialogue_with_image.gen_status",
                    )
                    gen_status_id = None
        else:
            if thinking_message_id:
                schedule_max_message_cleanup(
                    client,
                    thinking_message_id,
                    user_id=user_id,
                    chat_id=chat_id,
                    context="run_ai_dialogue_with_image.remaining_thinking",
                )
                thinking_message_id = None

        commit_outcome = await _commit_max_ai_turn_and_prepare_switch(
            user_id=user_id,
            turn_snapshot=turn_snapshot,
            assistant_text=clean_text,
            directive=effective_switch_directive,
            auto_nav_chain=auto_nav_chain,
            chat_id=chat_id,
        )
        await _complete_max_prepared_switch(
            client,
            chat_id,
            user_id,
            commit_outcome,
        )

    except AIServiceError as exc:
        log.exception("Vision AIServiceError: %s", exc)
        if thinking_message_id:
            await client.edit_message(thinking_message_id, text="Сервис анализа изображений временно недоступен.")
            thinking_message_id = None
        else:
            await client.send_message(chat_id=chat_id, text="Сервис анализа изображений временно недоступен.")
    except Exception:
        log.exception("Vision unexpected failure user_id=%s", user_id)
        if thinking_message_id:
            await client.edit_message(thinking_message_id, text="Произошла ошибка при анализе изображения.")
            thinking_message_id = None
        else:
            await client.send_message(chat_id=chat_id, text="Произошла ошибка при анализе изображения.")
    finally:
        if thinking_message_id:
            schedule_max_message_cleanup(
                client,
                thinking_message_id,
                user_id=user_id,
                chat_id=chat_id,
                context="run_ai_dialogue_with_image.finally",
            )
            thinking_message_id = None


async def run_ai_dialogue_with_voice(
    client: MaxApiClient,
    chat_id: int,
    user_id: int,
    audio_bytes: bytes,
    filename: str = "audio.ogg",
    *,
    duration_sec: float | None = None,
    skip_access_check: bool = False,
) -> None:
    """Transcribe audio and run AI dialogue with the transcription."""
    from audio_transcription import TranscriptionUserError, split_plain_text_for_html_italic
    from ..ai import transcribe_audio

    async def _deliver_status(msg_text: str) -> None:
        nonlocal thinking_message_id
        if thinking_message_id:
            try:
                await client.edit_message(thinking_message_id, text=msg_text)
                thinking_message_id = None
                return
            except Exception as edit_exc:
                log.warning("Failed to edit MAX voice status message user_id=%s: %s", user_id, edit_exc)
        try:
            await client.send_message(chat_id=chat_id, text=msg_text)
        except Exception as send_exc:
            log.warning("Failed to send MAX voice status message user_id=%s: %s", user_id, send_exc)

    log.info("Voice message received user_id=%s chat_id=%s", user_id, chat_id)
    thinking = await client.send_message(chat_id=chat_id, text="🎙 Распознаю голосовое сообщение...")
    thinking_message_id = extract_sent_message_id(thinking)

    try:
        transcription = await transcribe_audio(
            audio_bytes,
            filename,
            user_id=user_id,
            duration_sec=duration_sec,
        )
        chunks = split_plain_text_for_html_italic(transcription, max_len=4000, prefix="🎙 ")
        if not chunks:
            await _deliver_status("Не удалось распознать речь в аудиосообщении. Попробуйте записать ещё раз.")
            return
        log.info("Voice transcribed user_id=%s len=%s chunks=%s", user_id, len(transcription.strip()), len(chunks))
        await _deliver_status(chunks[0])
        for extra_chunk in chunks[1:]:
            await client.send_message(chat_id=chat_id, text=extra_chunk)
        transcription = transcription.strip()
    except TranscriptionUserError as exc:
        log.info("MAX voice rejected before/during transcription user_id=%s code=%s", user_id, exc.code)
        await _deliver_status(exc.user_message)
        return
    except AIServiceError as exc:
        log.warning("Transcription failed user_id=%s: %s", user_id, exc)
        await _deliver_status("Не удалось распознать аудио. Сервис временно недоступен.")
        return
    except Exception:
        log.exception("Unexpected transcription failure user_id=%s", user_id)
        await _deliver_status("Произошла ошибка при распознавании аудио.")
        return
    finally:
        if thinking_message_id:
            schedule_max_message_cleanup(
                client,
                thinking_message_id,
                user_id=user_id,
                chat_id=chat_id,
                context="run_ai_dialogue_with_voice.finally",
            )
            thinking_message_id = None

    if skip_access_check:
        await run_ai_dialogue(client, chat_id, user_id, transcription)
        return

    async with async_session_maker() as session:
        user = await session.get(User, user_id, options=[selectinload(User.subscription)])
    if user and await ensure_access_before_chat(client, chat_id, user):
        await run_ai_dialogue(client, chat_id, user_id, transcription)


async def maybe_require_disclaimer(client: MaxApiClient, states: StateStore, chat_id: int, user: User, pending_prompt: str | None = None, resume_data: dict | None = None) -> bool:
    if user.accepted_disclaimer:
        return False
    disclaimer = await get_content("disclaimer")
    if disclaimer and disclaimer.is_visible:
        data = {}
        if resume_data:
            data.update(resume_data)
        if pending_prompt:
            data["initial_prompt"] = pending_prompt
        await states.set(user.id, chat_id, "awaiting_disclaimer_acceptance", data)
        await client.send_message(
            chat_id=chat_id,
            text=disclaimer.text_content or "Примите дисклеймер для продолжения.",
            attachments=(await get_content_attachments("disclaimer") or []) + disclaimer_keyboard(),
        )
        return True
    async with async_session_maker() as session:
        await session.execute(update(User).where(User.id == user.id).values(accepted_disclaimer=True))
        await session.commit()
    return False


async def rehydrate_max_gate_state_if_missing(states: StateStore, nav: NavigationSnapshot) -> None:
    """Ensure MAX persistent StateStore matches a verified prompted ``awaiting_gate`` row without clobbering active state."""
    existing = await states.get(nav.user_id)
    if existing is not None:
        return
    chat_id = nav.chat_id if nav.chat_id is not None else raw_max_user_id(nav.user_id)
    gate_kind = nav.gate_kind or ""
    resume_data = {
        "pending_navigation_id": nav.id,
        "pending_auto_start_topic_id": (
            int(nav.target_topic_id)
            if nav.target_kind == "topic" and nav.target_topic_id is not None
            else None
        ),
        "pending_auto_start_dialogue_id": nav.target_dialogue_id,
        "pending_auto_start_kind": nav.kickoff_kind or "first_entry",
        "pending_auto_start_message_id": nav.navigation_message_id,
        **nav.auto_nav_chain.to_resume_dict(),
    }
    if gate_kind.startswith("profile:"):
        field = gate_kind.split(":", 1)[1]
        st_name = "awaiting_name" if field == "name" else ("awaiting_gender" if field == "gender" else "awaiting_age")
        await states.set(nav.user_id, chat_id, st_name, {**resume_data, "is_onboarding": True, "is_settings": False})
    elif gate_kind == "disclaimer":
        await states.set(nav.user_id, chat_id, "awaiting_disclaimer_acceptance", resume_data)


async def resume_pending_ai_turn(client: MaxApiClient, chat_id: int, user_id: int, data: dict, states: StateStore | None = None) -> None:
    claimed_nav = await claim_awaiting_gate_navigation_for_user(
        async_session_maker,
        user_id,
        platform="max",
    )
    if claimed_nav is not None:
        nav_with_chat = claimed_nav if claimed_nav.chat_id is not None else replace(claimed_nav, chat_id=chat_id)
        await _drive_max_pending_navigation(nav_with_chat, client, states=states)
        return

    async with async_session_maker() as session:
        user = await session.get(User, user_id, options=[selectinload(User.subscription)])
    if not user:
        return

    pending_kind = data.get("pending_auto_start_kind")
    pending_topic_id = data.get("pending_auto_start_topic_id")
    pending_dialogue_id = data.get("pending_auto_start_dialogue_id")

    if pending_kind == "main_resume" or (pending_kind is None and pending_topic_id is None and "pending_auto_start_dialogue_id" in data):
        if user.current_topic_id is not None:
            return
        if pending_dialogue_id is not None and user.current_dialogue_id != int(pending_dialogue_id):
            return
        if not user.accepted_disclaimer and states is not None:
            if await maybe_require_disclaimer(client, states, chat_id, user, resume_data=data):
                return
        if not await ensure_access_before_chat(client, chat_id, user):
            return
        from system_events import build_main_dialogue_resume_system_message, record_navigation_system_event
        synthetic_text = build_main_dialogue_resume_system_message()
        nav_msg_id = data.get("pending_auto_start_message_id")
        if not nav_msg_id:
            async with async_session_maker() as session:
                nav_msg = await record_navigation_system_event(
                    session,
                    user_id=user_id,
                    dialogue_id=user.current_dialogue_id,
                    topic_id=None,
                    text=synthetic_text,
                )
                await session.commit()
                nav_msg_id = nav_msg.id
        await run_hidden_ai_kickoff(
            client,
            chat_id,
            user_id,
            synthetic_text,
            expected_dialogue_id=user.current_dialogue_id,
            expected_topic_id=None,
            states=states,
            exclude_message_id=nav_msg_id,
            auto_nav_chain=AutoNavigationChain.from_resume_dict(data, fallback_topic_id=None),
        )
        return

    if pending_topic_id is not None:
        topic_id_int = int(pending_topic_id)
        if user.current_topic_id != topic_id_int:
            return
        if pending_dialogue_id is not None and user.current_dialogue_id != int(pending_dialogue_id):
            return
        async with async_session_maker() as session:
            topic = await session.get(Topic, topic_id_int)
        if not topic or not topic.is_active or (topic.admin_only and not user.is_admin):
            await client.send_message(chat_id=chat_id, text="Тема недоступна.")
            return
        if pending_kind == "first_entry" and not getattr(topic, "auto_start_dialogue", False):
            return
        if not user.accepted_disclaimer and states is not None:
            if await maybe_require_disclaimer(client, states, chat_id, user, resume_data=data):
                return
        if not await ensure_access_before_chat(client, chat_id, user):
            return

        if pending_kind == "resume":
            from system_events import build_topic_resume_system_message, record_navigation_system_event
            synthetic_text = build_topic_resume_system_message(topic.name)
            await client.send_message(
                chat_id=chat_id,
                text=f"✅ Продолжаем тему: <b>{html.escape(topic.name)}</b>.",
            )
        else:
            from system_events import build_topic_auto_start_system_message, record_navigation_system_event
            synthetic_text = build_topic_auto_start_system_message(topic.name)

        nav_msg_id = data.get("pending_auto_start_message_id")
        if not nav_msg_id:
            async with async_session_maker() as session:
                nav_msg = await record_navigation_system_event(
                    session,
                    user_id=user_id,
                    dialogue_id=user.current_dialogue_id,
                    topic_id=topic_id_int,
                    text=synthetic_text,
                )
                await session.commit()
                nav_msg_id = nav_msg.id

        await run_hidden_ai_kickoff(
            client,
            chat_id,
            user_id,
            synthetic_text,
            expected_dialogue_id=user.current_dialogue_id,
            expected_topic_id=topic_id_int,
            states=states,
            exclude_message_id=nav_msg_id,
            auto_nav_chain=AutoNavigationChain.from_resume_dict(data, fallback_topic_id=topic_id_int),
        )
        return

    initial_prompt = data.get("initial_prompt")
    if initial_prompt:
        if not user.accepted_disclaimer and states is not None:
            if await maybe_require_disclaimer(client, states, chat_id, user, pending_prompt=initial_prompt):
                return
        if not await ensure_access_before_chat(client, chat_id, user):
            return
        await run_ai_dialogue(client, chat_id, user_id, initial_prompt, states=states)
