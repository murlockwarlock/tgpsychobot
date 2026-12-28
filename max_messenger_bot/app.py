from __future__ import annotations

import asyncio
import inspect
import json
import os
from typing import Any

from aiohttp import web
from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import selectinload

from .api import MaxApiClient
from .legacy import Content, Message as DBMessage, SubscriptionConfig, Topic, User, async_session_maker, init_db
from ai_retry_policy import claim_retry_token, unclaim_retry_token, validate_terminal_failure_retry_eligibility
from translation_service import translate
from .logging_utils import configure_logging, get_bot_logger, get_max_logger
from .models import IncomingCallback, IncomingMessage, canonical_media_type, parse_callback, parse_message
from .services import admin as admin_service
from .services import admin_ai as admin_ai_service
from .services import admin_ai_logs as admin_ai_logs_service
from .services import admin_admins as admin_admins_service
from .services import admin_billing as admin_billing_service
from .services import admin_buttons as admin_buttons_service
from .services import admin_clients as admin_clients_service
from .services import admin_content as admin_content_service
from .services import admin_export as admin_export_service
from .services import admin_kb as admin_kb_service
from .services import admin_mailing as admin_mailing_service
from .services import admin_payments as admin_payments_service
from .services import admin_test_content as admin_test_content_service
from .services import admin_followups as admin_followups_service
from .services import admin_events as admin_events_service
from .services import admin_tests as admin_tests_service
from .services import admin_topics as admin_topics_service
from .services import admin_referral as admin_referral_service
from .services import admin_collections as admin_collections_service
from .services import admin_topic_media as admin_topic_media_service
from .services import admin_system_messages as admin_system_messages_service
from .services import common, settings as settings_service, subscriptions as subscriptions_service, tests as tests_service, topics as topics_service
from .settings import get_settings, validate_webhook_runtime_settings
from .keyboards import callback_button, inline_keyboard, main_menu_row
from .identity import is_max_user_id
from provider_models import (
    is_reasoning_callback_payload,
    parse_legacy_reasoning_callback,
    parse_legacy_reasoning_provider_callback,
    resolve_reasoning_callback_token,
)
from response_buttons import MAIN_TOPIC_ACTIONS, build_ai_button_system_message, split_action_callback_data
from .storage import StateStore, init_storage
from ai_request_singleflight import AI_BUSY_MESSAGE, SingleFlightLease, single_flight
from system_messages import parse_system_message_callback


configure_logging()
log = get_bot_logger("app")
max_log = get_max_logger("transport")

TEXT_FILE_INPUT_STATES = {
    "admin_edit_content",
    "admin_edit_content_text",
    "admin_edit_topic_prompt",
    "admin_edit_topic_intro",
    "admin_test_set_prompt",
    "admin_test_set_result_prompt",
    "admin_kb_create_content",
    "admin_kb_edit_content",
    "admin_ai_set_system_prompt",
    "admin_ai_set_global_prompt_appendix",
    "admin_mailing_text",
    "admin_ref_tpl_add",
    "admin_ref_tpl_edit",
}


def _parse_numeric_callback_payload(data: str, prefix: str, count: int) -> tuple[int, ...] | None:
    if not data.startswith(prefix):
        return None
    parts = data[len(prefix):].split("_")
    if len(parts) != count or not all(part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)


def _event_page_back_from_parts(parts: list[str], *, page_index: int | None = None) -> str:
    if page_index is not None:
        if len(parts) > page_index + 1 and parts[page_index].isdigit() and parts[page_index + 1] in {"0", "1"}:
            return f"admin_ev_page_{parts[page_index]}_{parts[page_index + 1]}"
        return "admin_events"
    if len(parts) >= 2 and parts[-2].isdigit() and parts[-1] in {"0", "1"}:
        return f"admin_ev_page_{parts[-2]}_{parts[-1]}"
    return "admin_events"


def _log_background_task_result(task: asyncio.Task[None]) -> None:
    try:
        task.result()
    except asyncio.CancelledError:
        max_log.info("MAX background task cancelled")
    except Exception:
        max_log.exception("MAX background task failed")


def _close_unawaited_coroutine(coro: Any) -> None:
    """Close a coroutine only if it has never been started (CORO_CREATED)."""
    if inspect.iscoroutine(coro) and inspect.getcoroutinestate(coro) == inspect.CORO_CREATED:
        coro.close()


def _track_task(tasks: set[asyncio.Task[None]], task: asyncio.Task[None]) -> None:
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    task.add_done_callback(_log_background_task_result)


async def _reject_unavailable_system_message_locale(
    client: MaxApiClient,
    callback_id: str,
    locale: str,
) -> bool:
    if admin_system_messages_service.locale_is_available(locale):
        return False
    await client.answer_callback(
        callback_id,
        notification="В MAX доступен только русский язык.",
    )
    return True


async def _reject_foreign_event_draft_callback(
    app: "MaxBotApplication",
    callback: IncomingCallback,
    event_id: int,
) -> bool:
    """Keep stale event buttons from changing another event's draft.

    MAX keyboards can remain visible after a newer edit flow has started.  A
    callback carrying a different event id must therefore be rejected before
    any service call can clear state or mutate the database.
    """
    snapshot = await app.states.get(callback.sender.user_id)
    if admin_events_service.has_foreign_event_draft(snapshot, event_id):
        await app.client.answer_callback(
            callback.callback_id,
            notification="Сначала завершите или отмените текущее редактирование.",
        )
        return True
    return False


async def _return_to_max_system_message_ru_list(
    app: "MaxBotApplication",
    callback: IncomingCallback,
    page: int,
) -> None:
    await app.states.clear(callback.sender.user_id)
    await admin_system_messages_service.show_system_messages(
        app.client,
        callback.chat_id,
        "ru",
        page,
    )
    await app.client.answer_callback(
        callback.callback_id,
        notification="Язык скрыт. Открыт русский список.",
    )


def _spawn_update_task(app: web.Application, update: dict[str, Any]) -> None:
    task = asyncio.create_task(app["bot_app"].handle_update(update))
    _track_task(app["background_tasks"], task)


def resolve_max_ai_button_label(callback: IncomingCallback) -> str | None:
    message = callback.message or {}
    if not isinstance(message, dict):
        return None
    body = message.get("body") if isinstance(message.get("body"), dict) else {}

    attachments = body.get("attachments")
    if not isinstance(attachments, list):
        attachments = message.get("attachments")
    if not isinstance(attachments, list):
        attachments = []

    target_payload = callback.payload
    matching_buttons: list[dict] = []
    for attachment in attachments:
        if not isinstance(attachment, dict):
            continue
        if attachment.get("type") != "inline_keyboard":
            continue

        payload = attachment.get("payload")
        buttons_matrix = None
        if isinstance(payload, dict):
            buttons_matrix = payload.get("buttons")
        elif isinstance(attachment.get("buttons"), list):
            buttons_matrix = attachment.get("buttons")

        if not isinstance(buttons_matrix, list):
            continue

        for row in buttons_matrix:
            if not isinstance(row, list):
                continue
            for btn in row:
                if not isinstance(btn, dict):
                    continue
                if btn.get("payload") == target_payload:
                    matching_buttons.append(btn)

    if not matching_buttons:
        return None
    if len(matching_buttons) == 1:
        text = matching_buttons[0].get("text")
        return str(text) if text is not None else None

    first_text = matching_buttons[0].get("text")
    for btn in matching_buttons[1:]:
        if btn.get("text") != first_text:
            return None
    return str(first_text) if first_text is not None else None


class MaxBotApplication:
    def __init__(self, client: MaxApiClient) -> None:
        self.client = client
        self.states = StateStore()
        self.background_tasks: set[asyncio.Task[None]] = set()
        self._user_locks: dict[int, asyncio.Lock] = {}
        self.user_tasks: dict[int, asyncio.Task[None]] = {}
        self._processed_updates: set[str] = set()
        self._processed_updates_list: list[str] = []

    def spawn_user_task(self, user_id: int, coro, on_complete=None) -> asyncio.Task[None]:
        lock = self._user_locks.setdefault(user_id, asyncio.Lock())

        async def runner() -> None:
            try:
                async with lock:
                    try:
                        await coro
                    finally:
                        if on_complete is not None:
                            try:
                                await on_complete()
                            except Exception:
                                log.exception("MAX user task completion callback failed user_id=%s", user_id)
            finally:
                _close_unawaited_coroutine(coro)

        def _on_done(finished: asyncio.Task[None]) -> None:
            _close_unawaited_coroutine(coro)
            if self.user_tasks.get(user_id) is finished:
                self.user_tasks.pop(user_id, None)

        runner_coro = runner()
        previous_task = self.user_tasks.get(user_id)
        task: asyncio.Task[None] | None = None
        try:
            task = asyncio.create_task(runner_coro)
            task.add_done_callback(_on_done)
            _track_task(self.background_tasks, task)
            self.user_tasks[user_id] = task
        except BaseException:
            if task is None:
                _close_unawaited_coroutine(runner_coro)
                _close_unawaited_coroutine(coro)
            else:
                task.cancel()
                if self.user_tasks.get(user_id) is task:
                    if previous_task is not None and not previous_task.done():
                        self.user_tasks[user_id] = previous_task
                    else:
                        self.user_tasks.pop(user_id, None)
                self.background_tasks.discard(task)
                _close_unawaited_coroutine(coro)
            raise
        return task

    async def _spawn_message_topic_task(self, user_id: int, coro, on_complete=None) -> asyncio.Task[None]:
        previous_task = self.user_tasks.get(user_id)
        task = self.spawn_user_task(user_id, coro, on_complete=on_complete)
        if previous_task is None or previous_task.done():
            await task
        return task

    def spawn_ai_user_task(self, user_id: int, coro, lease: SingleFlightLease) -> None:
        lock = self._user_locks.setdefault(user_id, asyncio.Lock())

        async def runner() -> None:
            try:
                async with lock:
                    await coro
            finally:
                _close_unawaited_coroutine(coro)
                single_flight.release(lease)

        def _on_done(finished: asyncio.Task[None]) -> None:
            _close_unawaited_coroutine(coro)
            single_flight.release(lease)
            if self.user_tasks.get(user_id) is finished:
                self.user_tasks.pop(user_id, None)

        runner_coro = runner()
        previous_task = self.user_tasks.get(user_id)
        task: asyncio.Task[None] | None = None
        try:
            task = asyncio.create_task(runner_coro)
            task.add_done_callback(_on_done)
            _track_task(self.background_tasks, task)
            self.user_tasks[user_id] = task
        except BaseException:
            if task is None:
                _close_unawaited_coroutine(runner_coro)
                _close_unawaited_coroutine(coro)
                single_flight.release(lease)
            else:
                task.cancel()
                if self.user_tasks.get(user_id) is task:
                    if previous_task is not None and not previous_task.done():
                        self.user_tasks[user_id] = previous_task
                    else:
                        self.user_tasks.pop(user_id, None)
                self.background_tasks.discard(task)
                _close_unawaited_coroutine(coro)
                single_flight.release(lease)
            raise

    async def process_pending_certificate_continuations(
        self,
        *,
        grace_seconds: float | None = None,
        limit: int = 20,
        startup: bool = False,
    ) -> int:
        from certificate_followup_service import (
            DEFAULT_RECOVERY_GRACE_SECONDS,
            find_due_pending_receipts,
            reconcile_stuck_receipts,
        )
        from topic_navigation_recovery import (
            NAV_STATUS_AWAITING_GATE,
            claim_pending_navigation_for_recovery,
            find_due_pending_navigations,
            find_prompted_gate_navigations_batch,
            reconcile_stuck_pending_navigations,
        )

        eff_grace = 0.0 if startup else (DEFAULT_RECOVERY_GRACE_SECONDS if grace_seconds is None else grace_seconds)
        try:
            await reconcile_stuck_receipts(
                async_session_maker,
                platform="max",
                force_expire_leases=startup,
            )
        except Exception:
            max_log.exception("MAX receipt reconciliation failed")

        try:
            await reconcile_stuck_pending_navigations(
                async_session_maker,
                platform="max",
                force_expire_leases=startup,
            )
        except Exception:
            max_log.exception("MAX pending topic navigation reconciliation failed")

        try:
            items = await find_due_pending_receipts(
                async_session_maker,
                platform="max",
                grace_seconds=eff_grace,
                limit=limit,
            )
        except Exception:
            max_log.exception("Failed to query due MAX template receipts")
            items = []

        scheduled = 0
        for item in items:
            lease = single_flight.try_claim("max", item.user_id)
            if lease is None:
                continue
            try:
                self.spawn_ai_user_task(
                    item.user_id,
                    common.recover_max_certificate_receipt(self.client, item, self.states),
                    lease,
                )
                scheduled += 1
            except Exception:
                single_flight.release(lease)
                max_log.exception(
                    "Failed to schedule MAX receipt recovery receipt_id=%s user_id=%s",
                    item.receipt_id,
                    item.user_id,
                )

        if startup:
            try:
                gate_cursor_id = 0
                gate_batch_size = max(1, int(limit))
                while True:
                    prompted_gates = await find_prompted_gate_navigations_batch(
                        async_session_maker,
                        platform="max",
                        after_id=gate_cursor_id,
                        batch_size=gate_batch_size,
                    )
                    if not prompted_gates:
                        break
                    gate_cursor_id = prompted_gates[-1].id
                    for g_nav in prompted_gates:
                        if g_nav.status == NAV_STATUS_AWAITING_GATE and g_nav.is_gate_prompted:
                            verified = await claim_pending_navigation_for_recovery(
                                async_session_maker,
                                g_nav.id,
                                user_id=g_nav.user_id,
                                allow_prompted_gate=True,
                            )
                            if verified is not None:
                                await common.rehydrate_max_gate_state_if_missing(self.states, verified)
                            else:
                                snap_st = await self.states.get(g_nav.user_id)
                                if snap_st and snap_st.data.get("pending_navigation_id") == g_nav.id:
                                    await self.states.clear(g_nav.user_id)
                    if len(prompted_gates) < gate_batch_size:
                        break
            except Exception:
                max_log.exception("Failed to reconcile/rehydrate MAX awaiting_gate states on startup")

        due_cursor_id = 0
        eff_batch_limit = max(1, int(limit))
        while True:
            try:
                due_navs = await find_due_pending_navigations(
                    async_session_maker,
                    platform="max",
                    grace_seconds=eff_grace,
                    include_prompted_gates=False,
                    after_id=due_cursor_id,
                    limit=eff_batch_limit,
                )
            except Exception:
                max_log.exception("Failed to query due MAX pending topic navigations")
                due_navs = []

            if not due_navs:
                break
            due_cursor_id = due_navs[-1].id

            for nav_item in due_navs:
                lease = single_flight.try_claim("max", nav_item.user_id)
                if lease is None:
                    continue
                try:
                    self.spawn_ai_user_task(
                        nav_item.user_id,
                        common.recover_max_pending_navigation(self.client, nav_item, self.states),
                        lease,
                    )
                    scheduled += 1
                except Exception:
                    single_flight.release(lease)
                    max_log.exception(
                        "Failed to schedule MAX pending navigation recovery nav_id=%s user_id=%s",
                        nav_item.id,
                        nav_item.user_id,
                    )
            if not startup or len(due_navs) < eff_batch_limit:
                break
        return scheduled

    async def handle_update(self, update: dict[str, Any]) -> None:
        update_type = update.get("update_type") or update.get("type") or ""
        update_id = update.get("update_id") or update.get("id") or update.get("event_id")
        if update_id:
            update_id_str = str(update_id)
            if update_id_str in self._processed_updates:
                max_log.info("MAX update already processed, skipping. update_id=%s", update_id_str)
                return
            self._processed_updates.add(update_id_str)
            self._processed_updates_list.append(update_id_str)
            if len(self._processed_updates_list) > 10000:
                oldest = self._processed_updates_list.pop(0)
                self._processed_updates.discard(oldest)

        try:
            max_log.info("MAX update received update_type=%s update_id=%s", update_type, update_id)
            if update_type in {"message_created", "bot_started"}:
                message = parse_message(update)
                if message:
                    await self.handle_message(message, force_start=(update_type == "bot_started"))
                return
            if update_type == "message_callback":
                callback = parse_callback(update)
                if callback:
                    await self.handle_callback(callback)
                else:
                    log.warning("Received message_callback but parse_callback returned None update=%s", update)
                return
            max_log.info("Skipping unsupported MAX update type=%s update_id=%s", update_type, update_id)
        except Exception:
            log.exception("Update processing failed update_type=%s update_id=%s payload=%s", update_type, update_id, update)
            await self._notify_update_failure(update_type, update)

    async def _notify_update_failure(self, update_type: str, update: dict[str, Any]) -> None:
        try:
            if update_type in {"message_created", "bot_started"}:
                message = parse_message(update)
                if message:
                    await self.client.send_message(
                        chat_id=message.chat_id,
                        text="Произошла внутренняя ошибка. Попробуйте позже.",
                    )
                    return
            if update_type == "message_callback":
                callback = parse_callback(update)
                if callback:
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Произошла ошибка. Попробуйте позже.",
                    )
                    return
        except Exception:
            log.exception("Failed to notify user about update failure update_type=%s", update_type)

    async def _handle_start_command(self, chat_id: int, user_id: int, start_payload: str | None, on_topic_switch_complete=None):
        if start_payload and start_payload.startswith("topic_"):
            try:
                topic_id = int(start_payload.split("_", 1)[1])
            except ValueError:
                topic_id = None
            if topic_id is not None:
                await common.show_start_screen(self.client, chat_id, user_id, start_payload=None, states=self.states, skip_content=True)
                return await self._spawn_message_topic_task(
                    user_id,
                    topics_service.select_topic(self.client, chat_id, user_id, topic_id, self.states),
                    on_complete=on_topic_switch_complete,
                )
        if not (start_payload or "").strip():
            return await self._spawn_message_topic_task(
                user_id,
                common.show_start_screen(self.client, chat_id, user_id, start_payload, self.states),
                on_complete=on_topic_switch_complete,
            )
        await common.show_start_screen(self.client, chat_id, user_id, start_payload, self.states)

    async def _followup_scope(self, user_id: int) -> tuple[int, int] | None:
        async with async_session_maker() as session:
            user = await session.get(User, user_id)
        if user is None:
            return None
        return user.current_dialogue_id or 1, user.current_topic_id or 0

    async def _begin_max_followup_activity(self, user_id: int):
        if not is_max_user_id(user_id):
            return None
        if await common.is_admin(user_id):
            return None
        scope = await self._followup_scope(user_id)
        if scope is None:
            return None
        from followups import begin_user_activity

        return await begin_user_activity(user_id, dialogue_id=scope[0], topic_id=scope[1])

    async def _finalize_max_followup_activity(self, user_id: int, ingress) -> None:
        if ingress is None or not is_max_user_id(user_id):
            return
        scope = await self._followup_scope(user_id)
        if scope is None:
            return
        from followups import finalize_user_activity

        await finalize_user_activity(
            user_id,
            ingress,
            dialogue_id=scope[0],
            topic_id=scope[1],
        )

    async def _invalidate_stale_followup_callback_state(self, user_id: int, data: str) -> None:
        try:
            snapshot = await self.states.get(user_id)
        except OperationalError:
            log.warning("MAX state store is unavailable during callback invalidation user_id=%s", user_id)
            return
        if snapshot is None:
            return
        if snapshot.state in admin_followups_service.MAX_FOLLOWUP_INPUT_STATES:
            campaign_id = snapshot.data.get("campaign_id")
            valid_metadata_callback = (
                snapshot.state == "max_followup_metadata_operator"
                and data.startswith(f"admin_fu_metadata_op_{campaign_id}_")
            ) or (
                snapshot.state == "max_followup_metadata_value"
                and data == f"admin_fu_metadata_operator_edit_{campaign_id}"
            )
            if valid_metadata_callback:
                return
            await self.states.clear(user_id)
            return
        if data == "noop":
            return
        if snapshot.state in admin_ai_service.ADMIN_AI_INPUT_STATES:
            await admin_ai_service.clear_pending_input_state(self.states, user_id)
            return
        if (
            not data.startswith("ail:")
            and not data.startswith("admin_ai_log_file_")
            and snapshot.state in {
                admin_ai_logs_service.AI_LOGS_DATE_RANGE_STATE,
                admin_ai_logs_service.AI_LOGS_SELECTING_STATE,
            }
        ):
            await admin_ai_logs_service.clear_ai_logs_state(
                self.states,
                user_id,
                keep_selection=False,
            )

    async def _guard_followup_input_state(self, user_id: int, snapshot, chat_id: int) -> bool:
        if snapshot is None or snapshot.state not in admin_followups_service.MAX_FOLLOWUP_INPUT_STATES:
            return True
        if not await common.is_admin(user_id):
            await self.states.clear(user_id)
            await self.client.send_message(chat_id=chat_id, text="Недостаточно прав администратора.")
            return False
        if not await admin_followups_service.validate_followup_input_state(snapshot):
            await self.states.clear(user_id)
            await self.client.send_message(chat_id=chat_id, text="Состояние редактирования устарело. Откройте экран ещё раз.")
            return False
        return True

    async def handle_message(self, message: IncomingMessage, force_start: bool = False) -> None:
        await common.ensure_user(
            message.sender.user_id,
            message.sender.username,
            message.sender.full_name,
            public_name=message.sender.public_name,
        )
        ingress = None
        try:
            ingress = await self._begin_max_followup_activity(message.sender.user_id)
        except Exception:
            log.exception("Could not begin MAX follow-up activity user_id=%s", message.sender.user_id)
        topic_switch_completion = None
        if ingress is not None:
            async def finalize_topic_switch_activity():
                await self._finalize_max_followup_activity(message.sender.user_id, ingress)

            topic_switch_completion = finalize_topic_switch_activity
        try:
            topic_task = await self._handle_message_impl(
                message,
                force_start=force_start,
                on_topic_switch_complete=topic_switch_completion,
            )
            if isinstance(topic_task, asyncio.Task):
                ingress = None
        finally:
            try:
                await self._finalize_max_followup_activity(message.sender.user_id, ingress)
            except Exception:
                log.exception("Could not finalize MAX follow-up activity user_id=%s", message.sender.user_id)

    async def _handle_message_impl(self, message: IncomingMessage, force_start: bool = False, on_topic_switch_complete=None):
        log.info(
            "Incoming message user_id=%s chat_id=%s force_start=%s text=%s",
            message.sender.user_id,
            message.chat_id,
            force_start,
            (message.text or "")[:300],
        )
        if force_start:
            return await self._handle_start_command(
                message.chat_id,
                message.sender.user_id,
                message.start_payload,
                on_topic_switch_complete=on_topic_switch_complete,
            )

        text = (message.text or "").strip()
        state = await self.states.get(message.sender.user_id)
        if state and not text and message.media_type == "file" and message.media_token and state.state in TEXT_FILE_INPUT_STATES:
            text = await self._read_text_attachment(message)
            if not text:
                return
        # Commands always escape any pending input state so users can't get stuck
        if state and text.startswith("/"):
            await self.states.clear(message.sender.user_id)
            state = None
        if state and not await self._guard_followup_input_state(
            message.sender.user_id,
            state,
            message.chat_id,
        ):
            return
        if state:
            if state.state == "max_system_message_edit":
                if not await common.is_admin(message.sender.user_id):
                    await self.states.clear(message.sender.user_id)
                    await self.client.send_message(chat_id=message.chat_id, text="Недостаточно прав администратора.")
                    return
                await admin_system_messages_service.receive_system_message(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    text,
                )
                return
            if state.state == "max_followup_campaign_name":
                await admin_followups_service.receive_campaign_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "max_followup_campaign_rename":
                await admin_followups_service.receive_rename(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "max_followup_stage_values":
                await admin_followups_service.receive_stage_values(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "max_followup_metadata_field":
                await admin_followups_service.receive_metadata_field(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "max_followup_metadata_value":
                await admin_followups_service.receive_metadata_value(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "max_followup_stop_events":
                await admin_followups_service.receive_stops(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "max_followup_step_add":
                await admin_followups_service.receive_step_add(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    text,
                    formatted_value=message.html_text,
                )
                return
            if state.state == "max_followup_step_edit":
                await admin_followups_service.receive_step_edit(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    text,
                    formatted_value=message.html_text,
                )
                return
            if state.state == "max_followup_step_text":
                await admin_followups_service.receive_step_text(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    text,
                    formatted_value=message.html_text,
                )
                return
            if state.state == "max_followup_quiet":
                await admin_followups_service.receive_quiet(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "max_followup_jitter":
                await admin_followups_service.receive_jitter(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state in admin_events_service.MAX_EVENT_INPUT_STATES:
                if not await common.is_admin(message.sender.user_id):
                    await self.states.clear(message.sender.user_id)
                    await self.client.send_message(chat_id=message.chat_id, text="Недостаточно прав администратора.")
                    return
                if state.state == "max_event_create_code":
                    await admin_events_service.receive_create_code(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_create_title":
                    await admin_events_service.receive_create_title(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_create_starts_at":
                    await admin_events_service.receive_create_starts_at(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_create_duration":
                    await admin_events_service.receive_create_duration(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_create_link":
                    await admin_events_service.receive_create_link(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_create_place":
                    await admin_events_service.receive_create_place(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_create_meeting_link":
                    await admin_events_service.receive_create_meeting_link(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_edit_title":
                    await admin_events_service.receive_edit_title(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_edit_duration":
                    await admin_events_service.receive_edit_duration(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_edit_link":
                    await admin_events_service.receive_edit_link(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_edit_place":
                    await admin_events_service.receive_edit_place(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_edit_description":
                    await admin_events_service.receive_edit_description(self.client, self.states, message.chat_id, message.sender.user_id, message.html_text or text)
                    return
                if state.state == "max_event_edit_media_add":
                    await admin_events_service.receive_media(
                        self.client,
                        self.states,
                        message.chat_id,
                        message.sender.user_id,
                        media_type=message.media_type,
                        media_token=message.media_token,
                    )
                    return
                if state.state == "max_event_reschedule_starts_at":
                    await admin_events_service.receive_reschedule(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_copy_code":
                    await admin_events_service.receive_copy_code(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_copy_starts_at":
                    await admin_events_service.receive_copy_starts_at(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_step_offset_custom":
                    await admin_events_service.receive_step_offset_custom(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_step_text":
                    await admin_events_service.receive_step_text(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_step_edit_offset_custom":
                    await admin_events_service.receive_edit_step_offset_custom(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_step_edit_text":
                    await admin_events_service.receive_edit_step_text(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
                if state.state == "max_event_resolve_reason":
                    await admin_events_service.receive_resolve_reason(self.client, self.states, message.chat_id, message.sender.user_id, text)
                    return
            if state.state in common.MEDIA_COLLECTION_ADMIN_STATES and not await common.require_media_collection_admin(
                self.client,
                self.states,
                message.chat_id,
                message.sender.user_id,
            ):
                return
            if state.state in {"admin_test_upload_questions", "admin_test_upload_formulas"}:
                if message.media_type == "file" and message.media_token:
                    kind = "questions" if state.state.endswith("questions") else "formulas"
                    await admin_tests_service.receive_test_file(self.client, self.states, message, kind)
                else:
                    await self.client.send_message(
                        chat_id=message.chat_id,
                        text="Отправьте файл .xlsx, .csv или .txt. Для выхода используйте /admin.",
                    )
                return
            if state.state == "awaiting_tg_id":
                from .services.link_tg import process_tg_link

                await process_tg_link(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "awaiting_name":
                state_data = state.data
                saved_name = await settings_service.save_name_only(self.states, message.sender.user_id, text)
                if saved_name is None:
                    await self.client.send_message(chat_id=message.chat_id, text="Введите корректное имя (не более 50 символов).")
                    return
                await settings_service.start_change_gender(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    is_settings=False,
                    initial_prompt=state_data.get("initial_prompt"),
                    resume_data={k: v for k, v in state_data.items() if k != "initial_prompt"},
                )
                from topic_navigation_recovery import advance_awaiting_gate_kind_for_user

                await advance_awaiting_gate_kind_for_user(
                    async_session_maker,
                    message.sender.user_id,
                    platform="max",
                    gate_kind="profile:gender",
                )
                return
            if state.state == "awaiting_new_name":
                await settings_service.process_new_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "awaiting_age":
                snapshot = await settings_service.save_age(self.client, self.states, message.chat_id, message.sender.user_id, text)
                if snapshot and not snapshot.get("is_settings"):
                    if snapshot.get("pending_navigation_id") or snapshot.get("is_onboarding"):
                        self.spawn_user_task(
                            message.sender.user_id,
                            common.resume_pending_ai_turn(
                                self.client,
                                message.chat_id,
                                message.sender.user_id,
                                snapshot,
                                self.states,
                            ),
                        )
                    else:
                        await tests_service.start_test(self.client, message.chat_id, message.sender.user_id, self.states)
                return
            if state.state == "test_answering":
                await tests_service.process_text_answer(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "awaiting_promo_code":
                await subscriptions_service.apply_promo_code(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_edit_content":
                await admin_content_service.receive_message(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    message.html_text or text or None,
                    message.media_token,
                    message.media_type,
                )
                return
            if state.state == "admin_create_topic_name":
                await admin_topics_service.create_topic(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_edit_topic_name":
                await admin_topics_service.save_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_edit_topic_prompt":
                await admin_topics_service.save_prompt(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_edit_topic_intro":
                await admin_topics_service.save_intro(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_set_admin_username":
                await admin_tests_service.save_admin_username(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_set_marathon_url":
                await admin_tests_service.save_marathon_url(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_add_secret_question":
                await admin_tests_service.save_secret_question(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_set_prompt":
                await admin_tests_service.save_prompt(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_set_result_prompt":
                await admin_tests_service.save_result_prompt(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_set_selected_vars":
                await admin_tests_service.save_selected_variables(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_question_create_text":
                await admin_test_content_service.save_new_question_text(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_question_edit_text":
                await admin_test_content_service.save_question_text(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_test_question_edit_sort":
                await admin_test_content_service.save_question_sort(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_case_study_create_text":
                await admin_test_content_service.save_new_case_study(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_case_study_edit_text":
                await admin_test_content_service.save_case_study_text(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_mailing_text":
                await admin_mailing_service.save_input(self.client, self.states, message.chat_id, message.sender.user_id, message)
                return
            if state.state == "admin_topics_button_name":
                await admin_topics_service.save_topics_button_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_button_edit_title":
                await admin_buttons_service.save_title(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_button_create_title":
                await admin_buttons_service.create_button(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_kb_create_filename":
                await admin_kb_service.save_new_filename(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_kb_create_content":
                await admin_kb_service.save_new_content(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_kb_edit_filename":
                await admin_kb_service.save_filename(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_kb_edit_content":
                await admin_kb_service.save_content(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_kb_upload_file":
                if message.media_type == "file" and message.media_token:
                    await admin_kb_service.receive_upload_file(self.client, self.states, message)
                else:
                    await self.client.send_message(
                        chat_id=message.chat_id,
                        text="Пожалуйста, отправьте файл (txt, md, pdf, docx, xlsx) или завершите загрузку кнопкой."
                    )
                return
            if state.state == "admin_add_admin_id":
                await admin_admins_service.add_admin(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state in admin_ai_service.ADMIN_AI_INPUT_STATES:
                if not await common.is_admin(message.sender.user_id):
                    await self.states.clear(message.sender.user_id)
                    await self.client.send_message(chat_id=message.chat_id, text="Недостаточно прав администратора.")
                    return
            if state.state == "admin_ai_set_key":
                await admin_ai_service.save_key(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_ai_set_context_first":
                await admin_ai_service.save_int(self.client, self.states, message.chat_id, message.sender.user_id, text, minimum=0)
                return
            if state.state == "admin_ai_set_context_recent":
                await admin_ai_service.save_int(self.client, self.states, message.chat_id, message.sender.user_id, text, minimum=0)
                return
            if state.state == "admin_ai_set_audio_limit":
                await admin_ai_service.save_int(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    text,
                    minimum=admin_ai_service.MIN_VOICE_DURATION_LIMIT_SEC,
                )
                return
            if state.state in {"admin_ai_set_primary_timeout", "admin_ai_set_fallback_timeout"}:
                await admin_ai_service.save_int(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    text,
                    minimum=admin_ai_service.MIN_AI_TIMEOUT_SECONDS,
                )
                return
            if state.state == "admin_ai_set_temperature":
                await admin_ai_service.save_model_temperature(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_ai_model_max_tokens":
                await admin_ai_service.save_model_max_tokens(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == admin_ai_logs_service.AI_LOGS_DATE_RANGE_STATE:
                if not await common.is_admin(message.sender.user_id):
                    await self.states.clear(message.sender.user_id)
                    await self.client.send_message(chat_id=message.chat_id, text="Недостаточно прав администратора.")
                    return
                await admin_ai_logs_service.process_ai_logs_date_range_input(
                    self.client,
                    self.states,
                    message.chat_id,
                    message.sender.user_id,
                    text,
                )
                return
            if state.state == "admin_ai_model_temperature":
                await admin_ai_service.save_model_temperature(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_ai_set_system_prompt":
                await admin_ai_service.save_system_prompt(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_ai_set_global_prompt_appendix":
                await admin_ai_service.save_global_prompt_appendix(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_payment_set_bonus":
                await admin_payments_service.save_bonus(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_payment_set_key":
                await admin_payments_service.save_key(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_create_name":
                await admin_billing_service.save_new_plan_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_create_description":
                await admin_billing_service.save_new_plan_description(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_create_price":
                await admin_billing_service.save_new_plan_price(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_create_duration_value":
                await admin_billing_service.save_new_plan_duration_value(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_edit_name":
                await admin_billing_service.save_plan_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_edit_description":
                await admin_billing_service.save_plan_description(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_edit_price":
                await admin_billing_service.save_plan_price(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_edit_duration_value":
                await admin_billing_service.save_plan_duration_value(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_plan_edit_cooldown":
                await admin_billing_service.save_plan_trial_cooldown(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_promo_create_code":
                await admin_billing_service.save_new_promo_code(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_promo_create_discount":
                await admin_billing_service.save_new_promo_discount(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_promo_create_days":
                await admin_billing_service.save_new_promo_days(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_promo_create_uses":
                await admin_billing_service.save_new_promo_uses(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_promo_edit_code":
                await admin_billing_service.save_promo_code(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_promo_edit_discount":
                await admin_billing_service.save_promo_discount(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_promo_edit_days":
                await admin_billing_service.save_promo_days(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_promo_edit_uses":
                await admin_billing_service.save_promo_uses(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "secret_test_answering":
                await tests_service.save_secret_answers(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "awaiting_disclaimer_acceptance":
                await self.client.send_message(message.chat_id, text="Подтвердите дисклеймер кнопкой ниже.")
                return
            if state.state == "admin_client_search":
                if text:
                    await admin_clients_service.search_clients(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_ai_set_kie_threshold":
                await admin_ai_service.save_kie_threshold(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_referral_set_bonus_referrer":
                await admin_referral_service.save_bonus_referrer(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_referral_set_bonus_referral":
                await admin_referral_service.save_bonus_referral(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_referral_set_pay_days":
                await admin_referral_service.save_pay_days(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_referral_set_btn_name":
                await admin_referral_service.save_btn_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_referral_set_sub_btn_name":
                await admin_referral_service.save_sub_btn_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_ref_tpl_add":
                await admin_referral_service.save_new_template(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_ref_tpl_edit":
                await admin_referral_service.save_template_edit(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            # ── Collections states ──────────────────────────────────────────
            if state.state == "admin_coll_creating":
                await admin_collections_service.save_create(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_coll_renaming":
                await admin_collections_service.save_rename(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            # ── Topic media states ─────────────────────────────────────────
            if state.state == "admin_media_edit_name":
                await admin_topic_media_service.save_edit_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_media_edit_category":
                await admin_topic_media_service.save_edit_category(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_media_edit_desc":
                await admin_topic_media_service.save_edit_description(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_media_edit_file":
                token = message.media_token or text.strip()
                mtype = canonical_media_type(message.media_type) if message.media_token else None
                await admin_topic_media_service.save_edit_file(self.client, self.states, message.chat_id, message.sender.user_id, token=token, media_type=mtype, source_url=message.media_url)
                return
            if state.state == "admin_media_add_file":
                if message.media_token:
                    await admin_topic_media_service.receive_add_file(
                        self.client,
                        self.states,
                        message.chat_id,
                        message.sender.user_id,
                        media_token=message.media_token,
                        media_type=canonical_media_type(message.media_type),
                        source_url=message.media_url,
                    )
                else:
                    await admin_topic_media_service.receive_add_file(
                        self.client,
                        self.states,
                        message.chat_id,
                        message.sender.user_id,
                        text=text,
                    )
                return
            if state.state == "admin_media_add_type":
                await admin_topic_media_service.resolve_add_type(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_media_add_name":
                await admin_topic_media_service.save_add_name(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_media_add_category":
                await admin_topic_media_service.save_add_category(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_media_add_desc":
                await admin_topic_media_service.save_add_description(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            # ── Export date states ─────────────────────────────────────────
            if state.state == "admin_export_date_from":
                await admin_export_service.save_date_from(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return
            if state.state == "admin_export_date_to":
                await admin_export_service.save_date_to(self.client, self.states, message.chat_id, message.sender.user_id, text)
                return

        if not text:
            # Handle media attachments for admin upload states
            if message.media_token and state:
                if state.state in {"admin_media_add_file", "admin_media_edit_file"}:
                    token = message.media_token
                    mtype = canonical_media_type(message.media_type)
                    if state.state == "admin_media_add_file":
                        await admin_topic_media_service.receive_add_file(self.client, self.states, message.chat_id, message.sender.user_id, media_token=token, media_type=mtype, source_url=message.media_url)
                    else:
                        await admin_topic_media_service.save_edit_file(self.client, self.states, message.chat_id, message.sender.user_id, token=token, media_type=mtype, source_url=message.media_url)
                    return

            # Handle media attachments
            if message.media_type == "audio" and (message.media_token or message.media_url):
                lease = single_flight.try_claim("max", message.sender.user_id)
                if lease is None:
                    await self.client.send_message(
                        chat_id=message.chat_id,
                        text=await common.localized_system_text(
                            message.sender.user_id,
                            "ui.ai.busy",
                            AI_BUSY_MESSAGE,
                        ),
                    )
                    return
                self.spawn_ai_user_task(message.sender.user_id, self._handle_voice(message), lease)
                return
            if message.media_type == "video" and (message.media_token or message.media_url):
                await self.client.send_message(
                    chat_id=message.chat_id,
                    text="🎬 Видео-сообщения пока не поддерживаются в этом боте.",
                )
                return
            if message.media_type in {"image", "photo"} and message.media_token:
                lease = single_flight.try_claim("max", message.sender.user_id)
                if lease is None:
                    await self.client.send_message(
                        chat_id=message.chat_id,
                        text=await common.localized_system_text(
                            message.sender.user_id,
                            "ui.ai.busy",
                            AI_BUSY_MESSAGE,
                        ),
                    )
                    return
                self.spawn_ai_user_task(message.sender.user_id, self._handle_image(message, caption=""), lease)
                return
            if message.media_type == "file" and message.media_token:
                await self.client.send_message(chat_id=message.chat_id, text="📎 Файлы пока не поддерживаются в этом боте.")
                return
            await self.client.send_message(chat_id=message.chat_id, text="Пожалуйста, отправьте текстовое сообщение.")
            return

        if text.startswith("/start"):
            payload = text.split(" ", 1)[1].strip() if " " in text else None
            await self._handle_start_command(message.chat_id, message.sender.user_id, payload)
            return
        if text == "/help":
            await common.show_help(self.client, message.chat_id, message.sender.user_id)
            return
        if text == "/admin":
            if await common.is_admin(message.sender.user_id):
                await admin_service.show_admin_panel(self.client, message.chat_id)
            return
        if text == "/promo":
            await subscriptions_service.start_promo_entry(self.client, self.states, message.chat_id, message.sender.user_id)
            return
        if text == "/ref":
            await subscriptions_service.show_referral_info(self.client, message.chat_id, message.sender.user_id)
            return
        if text == "/test" or text == "📝 Пройти тест":
            await tests_service.start_test(self.client, message.chat_id, message.sender.user_id, self.states)
            return
        if text == "/subscription" or text == "⭐️ Подписка":
            await subscriptions_service.show_subscription_info(self.client, message.chat_id, message.sender.user_id)
            return
        if text == "/settings" or text == "⚙️ Настройки":
            await settings_service.show_settings(self.client, message.chat_id, message.sender.user_id)
            return
        if text == "/new_dialogue" or text == "🗑️ Сбросить диалог":
            await common.request_reset_dialogue(self.client, self.states, message.chat_id, message.sender.user_id)
            return
        if text == "/topics":
            await topics_service.show_topics(self.client, message.chat_id, message.sender.user_id)
            return
        if text == "💬 Начать/продолжить диалог":
            await self.client.send_message(
                chat_id=message.chat_id,
                text=await common.localized_system_text(
                    message.sender.user_id,
                    "ui.navigation.continue_prompt",
                    "Введите ваше сообщение для начала/продолжения диалога:",
                ),
            )
            return

        async with async_session_maker() as session:
            user = await session.get(User, message.sender.user_id)
            sub_config = await session.get(SubscriptionConfig, 1)
            topics = (await session.execute(select(Topic).where(Topic.is_active == True))).scalars().all()

        if sub_config:
            if text == sub_config.topics_btn_name:
                await topics_service.show_topics(self.client, message.chat_id, message.sender.user_id)
                return
            if sub_config.referral_enabled and text == sub_config.referral_btn_name:
                await subscriptions_service.show_referral_info(self.client, message.chat_id, message.sender.user_id)
                return

        topic_by_name = next((topic for topic in topics if topic.name == text and topic.show_in_main_menu), None)
        if topic_by_name:
            return await self._spawn_message_topic_task(
                message.sender.user_id,
                topics_service.select_topic(self.client, message.chat_id, message.sender.user_id, topic_by_name.id, self.states),
                on_complete=on_topic_switch_complete,
            )

        async with async_session_maker() as session:
            content = await session.scalar(select(Content).where(Content.button_title == text, Content.is_visible == True).limit(1))
            user = await session.get(User, message.sender.user_id, options=[selectinload(User.subscription)])
        if content:
            await common.render_static_content(self.client, message.chat_id, message.sender.user_id, content.key)
            return

        if not user:
            return
        if not user.name:
            await common.begin_onboarding(self.client, self.states, message.chat_id, message.sender.user_id, text)
            return
        if await common.maybe_require_disclaimer(self.client, self.states, message.chat_id, user, text):
            return
        if not await common.ensure_access_before_chat(self.client, message.chat_id, user):
            return
        # If user sent image with caption, handle as vision
        if message.media_type in {"image", "photo"} and message.media_token:
            lease = single_flight.try_claim("max", message.sender.user_id)
            if lease is None:
                await self.client.send_message(
                    chat_id=message.chat_id,
                    text=await common.localized_system_text(
                        message.sender.user_id,
                        "ui.ai.busy",
                        AI_BUSY_MESSAGE,
                    ),
                )
                return
            self.spawn_ai_user_task(message.sender.user_id, self._handle_image(message, caption=text), lease)
            return
        lease = single_flight.try_claim("max", message.sender.user_id)
        if lease is None:
            await self.client.send_message(
                chat_id=message.chat_id,
                text=await common.localized_system_text(
                    message.sender.user_id,
                    "ui.ai.busy",
                    AI_BUSY_MESSAGE,
                ),
            )
            return
        mid_token = common.current_source_message_id.set(getattr(message, "message_id", None))
        try:
            self.spawn_ai_user_task(
                message.sender.user_id,
                common.run_ai_dialogue(self.client, message.chat_id, message.sender.user_id, text, self.states),
                lease,
            )
        finally:
            common.current_source_message_id.reset(mid_token)

    async def _read_text_attachment(self, message: IncomingMessage) -> str | None:
        try:
            payload = await self.client.download_attachment(message.media_token, message.media_url)
        except Exception:
            log.exception("Failed to download text attachment token=%s", message.media_token)
            await self.client.send_message(chat_id=message.chat_id, text="Не удалось скачать файл. Отправьте текст сообщением или повторите файл.")
            return None
        if len(payload) > 512 * 1024:
            await self.client.send_message(chat_id=message.chat_id, text="Файл слишком большой. Максимум для текстового поля — 512 КБ.")
            return None
        for encoding in ("utf-8-sig", "utf-8", "cp1251"):
            try:
                text = payload.decode(encoding).strip()
                break
            except UnicodeDecodeError:
                text = ""
        if not text:
            await self.client.send_message(chat_id=message.chat_id, text="Не удалось прочитать файл как текст. Поддерживаются обычные .txt/.md в UTF-8 или Windows-1251.")
            return None
        return text

    async def _handle_voice(self, message: IncomingMessage) -> None:
        """Validate access & config, then download, probe, and transcribe an audio message."""
        from audio_transcription import (
            AudioDurationProbeError,
            TranscriptionUserError,
            effective_platform_audio_max_bytes,
            extension_from_probe,
            extract_max_audio_filename,
            format_bytes_mb,
            get_transcription_api_key,
            normalize_transcription_provider,
            probe_audio_metadata,
            resolve_configured_transcription_model,
            resolve_transcription_duration_limit,
            validate_audio_limits,
        )
        from provider_models import ALL_TRANSCRIPTION_PROVIDERS, ModelUnavailableError, ensure_model_available
        from .api import MaxAttachmentTooLargeError
        from .legacy import AIConfig

        async with async_session_maker() as session:
            ai_config = await session.get(AIConfig, 1)
            user = await session.get(User, message.sender.user_id, options=[selectinload(User.subscription)])

        provider = normalize_transcription_provider(getattr(ai_config, "transcription_provider", None))
        if provider is None:
            await self.client.send_message(
                chat_id=message.chat_id,
                text="Извините, но распознавание голосовых сообщений в данный момент отключено администратором.",
            )
            return

        if not user or not user.name:
            await self.client.send_message(chat_id=message.chat_id, text="Пожалуйста, пройдите первоначальную настройку.")
            return
        if await common.maybe_require_disclaimer(self.client, self.states, message.chat_id, user, ""):
            return
        if not await common.ensure_access_before_chat(self.client, message.chat_id, user):
            return

        if provider not in ALL_TRANSCRIPTION_PROVIDERS:
            log.error("Unsupported MAX transcription provider configured: %s", provider)
            await self.client.send_message(chat_id=message.chat_id, text="Не удалось распознать аудио. Сервис временно недоступен.")
            return
        if not get_transcription_api_key(ai_config, provider):
            log.error("Missing API key for MAX transcription provider=%s", provider)
            await self.client.send_message(chat_id=message.chat_id, text="Не удалось распознать аудио. Сервис временно недоступен.")
            return
        model = resolve_configured_transcription_model(ai_config, provider) or ""
        try:
            ensure_model_available(provider, model, channel="transcription")
        except ModelUnavailableError as exc:
            log.error("Invalid MAX transcription model provider=%s model=%s: %s", provider, model, exc)
            await self.client.send_message(chat_id=message.chat_id, text="Не удалось распознать аудио. Сервис временно недоступен.")
            return

        max_bytes = effective_platform_audio_max_bytes("max", provider)
        max_duration_sec = resolve_transcription_duration_limit(ai_config)

        try:
            audio_bytes = await self.client.download_attachment(
                message.media_token,
                message.media_url,
                max_bytes=max_bytes,
                timeout_sec=300.0,
            )
        except MaxAttachmentTooLargeError:
            await self.client.send_message(
                chat_id=message.chat_id,
                text=f"Аудиофайл слишком большой. Максимально допустимый размер — {format_bytes_mb(max_bytes)}.",
            )
            return
        except Exception as exc:
            log.warning("Failed to download MAX audio error=%s", type(exc).__name__)
            await self.client.send_message(chat_id=message.chat_id, text="Не удалось загрузить аудиофайл. Попробуйте ещё раз.")
            return

        if not audio_bytes:
            await self.client.send_message(
                chat_id=message.chat_id,
                text="Получен пустой аудиофайл. Попробуйте записать сообщение ещё раз.",
            )
            return

        try:
            probe = await probe_audio_metadata(audio_bytes)
            validate_audio_limits(
                provider=provider,
                platform="max",
                file_size_bytes=len(audio_bytes),
                duration_sec=probe.duration_sec,
                max_duration_sec=max_duration_sec,
            )
        except (AudioDurationProbeError, TranscriptionUserError) as exc:
            await self.client.send_message(chat_id=message.chat_id, text=exc.user_message)
            return

        filename = extract_max_audio_filename(message)
        if not filename:
            probed_ext = extension_from_probe(probe)
            filename = f"audio{probed_ext}" if probed_ext else "audio.ogg"

        mid_token = common.current_source_message_id.set(getattr(message, "message_id", None))
        try:
            await common.run_ai_dialogue_with_voice(
                self.client,
                message.chat_id,
                message.sender.user_id,
                audio_bytes,
                filename=filename,
                duration_sec=probe.duration_sec,
                skip_access_check=True,
            )
        finally:
            common.current_source_message_id.reset(mid_token)

    async def _handle_image(self, message: IncomingMessage, caption: str) -> None:
        """Download and analyze an image message."""
        try:
            image_bytes = await self.client.download_attachment(message.media_token, message.media_url)
        except Exception as exc:
            log.exception("Failed to download image token=%s: %s", message.media_token, exc)
            await self.client.send_message(chat_id=message.chat_id, text="Не удалось загрузить изображение. Попробуйте ещё раз.")
            return

        async with async_session_maker() as session:
            user = await session.get(User, message.sender.user_id, options=[selectinload(User.subscription)])
        if not user or not user.name:
            await self.client.send_message(chat_id=message.chat_id, text="Пожалуйста, пройдите первоначальную настройку.")
            return
        if await common.maybe_require_disclaimer(self.client, self.states, message.chat_id, user, caption or ""):
            return
        if not await common.ensure_access_before_chat(self.client, message.chat_id, user):
            return
        mid_token = common.current_source_message_id.set(getattr(message, "message_id", None))
        try:
            await common.run_ai_dialogue_with_image(
                self.client,
                message.chat_id,
                message.sender.user_id,
                image_bytes,
                caption,
            )
        finally:
            common.current_source_message_id.reset(mid_token)


    async def handle_callback(self, callback: IncomingCallback) -> None:
        if is_max_user_id(callback.sender.user_id):
            await common.ensure_user(
                callback.sender.user_id,
                callback.sender.username,
                callback.sender.full_name,
                public_name=callback.sender.public_name,
            )
        ingress = None
        try:
            ingress = await self._begin_max_followup_activity(callback.sender.user_id)
        except Exception:
            log.exception("Could not begin MAX follow-up activity user_id=%s", callback.sender.user_id)
        try:
            await self._handle_callback_impl(callback)
        finally:
            try:
                await self._finalize_max_followup_activity(callback.sender.user_id, ingress)
            except Exception:
                log.exception("Could not finalize MAX follow-up activity user_id=%s", callback.sender.user_id)

    async def _handle_callback_impl(self, callback: IncomingCallback) -> None:
        log.info("Incoming callback user_id=%s chat_id=%s payload=%s", callback.sender.user_id, callback.chat_id, callback.payload)
        data = callback.payload
        user_id = callback.sender.user_id
        chat_id = callback.chat_id
        await self._invalidate_stale_followup_callback_state(user_id, data)

        if data.startswith("ev_cancel:") or data.startswith("ev_rejoin:"):
            from event_service import handle_event_callback_max
            await handle_event_callback_max(self.client, callback)
            return

        if data.startswith("cert_meet:"):
            from certificate_followup_service import handle_cert_callback_max
            await handle_cert_callback_max(self.client, callback)
            return

        if data == "main_menu":
            await self.client.answer_callback(callback.callback_id)
            state = await self.states.get(user_id)
            if state and state.state == "awaiting_promo_code":
                await self.states.clear(user_id)
            await common.show_menu(self.client, chat_id, user_id=user_id)
            return
        if data == "topic_start_dialogue":
            await self.client.answer_callback(callback.callback_id)
            await self.client.send_message(chat_id=chat_id, text="✍️ Напишите ваш первый вопрос, и я отвечу.")
            return
        if data == "noop":
            await self.client.answer_callback(callback.callback_id)
            return
        compact_system_message = parse_system_message_callback(data)
        if compact_system_message is not None:
            if not await common.is_admin(user_id):
                await self.client.answer_callback(callback.callback_id, notification="Недостаточно прав администратора.")
                return
            action = compact_system_message["action"]
            locale = compact_system_message.get("locale", "ru")
            page = compact_system_message.get("page", 0)
            key = compact_system_message.get("key")
            style = compact_system_message.get("style")
            if not admin_system_messages_service.locale_is_available(locale) and action in {"p", "c"}:
                await _return_to_max_system_message_ru_list(self, callback, page)
                return
            if await _reject_unavailable_system_message_locale(
                self.client,
                callback.callback_id,
                locale,
            ):
                return
            try:
                if action == "l":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_messages(self.client, chat_id, locale, page)
                elif action == "p":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_messages(self.client, chat_id, locale, page)
                elif action == "d":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_message(self.client, chat_id, key, locale, page)
                elif action == "v":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.preview_system_message(self.client, chat_id, key, locale, style, page)
                elif action == "e":
                    await admin_system_messages_service.start_edit_system_message(
                        self.client,
                        self.states,
                        chat_id,
                        user_id,
                        key,
                        locale,
                        style,
                        page,
                    )
                elif action == "s":
                    await admin_system_messages_service.save_system_message_draft(
                        self.client,
                        self.states,
                        chat_id,
                        user_id,
                        key,
                        locale,
                        style,
                        page,
                    )
                elif action == "c":
                    await admin_system_messages_service.cancel_system_message_edit(
                        self.client,
                        self.states,
                        chat_id,
                        user_id,
                        key,
                        locale,
                        style,
                        page,
                    )
                elif action == "r":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.reset_system_message_text(
                        self.client,
                        chat_id,
                        key,
                        locale,
                        style,
                        page,
                    )
                else:
                    raise ValueError
            except ValueError:
                await self.client.answer_callback(callback.callback_id, notification="Некорректная кнопка системного сообщения.")
                return
            await self.client.answer_callback(callback.callback_id)
            return
        is_system_message_admin_callback = (
            data in {
                "admin_general_settings",
                "admin_general_toggle_addressing_style",
                "admin_general_toggle_reset_topic_on_start",
                "admin_general_set_addressing_informal",
                "admin_general_set_addressing_formal",
                "admin_system_messages",
            }
            or data.startswith("admin_system_messages_")
            or data.startswith("admin_system_message:")
            or data.startswith("admin_system_preview:")
            or data.startswith("admin_system_edit:")
            or data.startswith("admin_system_save:")
            or data.startswith("admin_system_cancel:")
            or data.startswith("admin_system_reset:")
        )
        if is_system_message_admin_callback:
            if not await common.is_admin(user_id):
                await self.client.answer_callback(callback.callback_id, notification="Недостаточно прав администратора.")
                return
            try:
                if data == "admin_general_settings":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_general_settings(self.client, chat_id)
                elif data == "admin_general_toggle_addressing_style":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.toggle_addressing_style(self.client, chat_id)
                elif data == "admin_general_toggle_reset_topic_on_start":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.toggle_reset_topic_on_start(self.client, chat_id)
                elif data == "admin_general_set_addressing_informal":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.set_addressing_style(self.client, chat_id, "informal")
                elif data == "admin_general_set_addressing_formal":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.set_addressing_style(self.client, chat_id, "formal")
                elif data == "admin_system_messages":
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_messages(self.client, chat_id)
                elif data.startswith("admin_system_messages_locale:"):
                    _, locale, page = data.split(":", 2)
                    if await _reject_unavailable_system_message_locale(
                        self.client,
                        callback.callback_id,
                        locale,
                    ):
                        return
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_messages(self.client, chat_id, locale, page)
                elif data.startswith("admin_system_messages_page:"):
                    _, page, locale = data.split(":", 2)
                    if not admin_system_messages_service.locale_is_available(locale):
                        await _return_to_max_system_message_ru_list(self, callback, int(page) if page.isdigit() else 0)
                        return
                    if await _reject_unavailable_system_message_locale(
                        self.client,
                        callback.callback_id,
                        locale,
                    ):
                        return
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_messages(self.client, chat_id, locale, page)
                elif data.startswith("admin_system_message:"):
                    _, key, locale, page = data.split(":", 3)
                    if await _reject_unavailable_system_message_locale(
                        self.client,
                        callback.callback_id,
                        locale,
                    ):
                        return
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_message(self.client, chat_id, key, locale, page)
                elif data.startswith("admin_system_preview:"):
                    _, key, locale, style, page = data.split(":", 4)
                    if await _reject_unavailable_system_message_locale(
                        self.client,
                        callback.callback_id,
                        locale,
                    ):
                        return
                    await self.states.clear(user_id)
                    await admin_system_messages_service.preview_system_message(self.client, chat_id, key, locale, style, page)
                elif data.startswith("admin_system_edit:"):
                    _, key, locale, style, page = data.split(":", 4)
                    if await _reject_unavailable_system_message_locale(
                        self.client,
                        callback.callback_id,
                        locale,
                    ):
                        return
                    await admin_system_messages_service.start_edit_system_message(
                        self.client,
                        self.states,
                        chat_id,
                        user_id,
                        key,
                        locale,
                        style,
                        page,
                    )
                elif data.startswith("admin_system_save:"):
                    _, key, locale, style, page = data.split(":", 4)
                    if await _reject_unavailable_system_message_locale(
                        self.client,
                        callback.callback_id,
                        locale,
                    ):
                        return
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_message(
                        self.client,
                        chat_id,
                        key,
                        locale,
                        page,
                    )
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Кнопка устарела. Откройте сообщение заново.",
                    )
                    return
                elif data.startswith("admin_system_cancel:"):
                    _, key, locale, style, page = data.split(":", 4)
                    if not admin_system_messages_service.locale_is_available(locale):
                        await _return_to_max_system_message_ru_list(self, callback, int(page) if page.isdigit() else 0)
                        return
                    if await _reject_unavailable_system_message_locale(
                        self.client,
                        callback.callback_id,
                        locale,
                    ):
                        return
                    await admin_system_messages_service.cancel_system_message_edit(
                        self.client,
                        self.states,
                        chat_id,
                        user_id,
                        key,
                        locale,
                        style,
                        page,
                    )
                elif data.startswith("admin_system_reset:"):
                    _, key, locale, style, page = data.split(":", 4)
                    if await _reject_unavailable_system_message_locale(
                        self.client,
                        callback.callback_id,
                        locale,
                    ):
                        return
                    await self.states.clear(user_id)
                    await admin_system_messages_service.show_system_message(
                        self.client,
                        chat_id,
                        key,
                        locale,
                        page,
                    )
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Кнопка устарела. Откройте сообщение заново.",
                    )
                    return
                else:
                    raise ValueError
            except ValueError:
                await self.client.answer_callback(callback.callback_id, notification="Некорректная кнопка системного сообщения.")
                return
            await self.client.answer_callback(callback.callback_id)
            return
        if data.startswith("ai_retry:"):
            parts = data.split(":")
            if len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
                await self.client.answer_callback(callback.callback_id)
                return
            original_message_id = int(parts[1])
            failed_log_id = int(parts[2])
            claim_key = f"{original_message_id}:{failed_log_id}"

            async with async_session_maker() as session:
                msg = await session.get(DBMessage, original_message_id)
                user = await session.get(User, user_id, options=[selectinload(User.subscription)])

                if not msg or not user or msg.user_id != user_id or msg.role != "user":
                    await self.client.answer_callback(callback.callback_id)
                    return

                if msg.dialogue_id != user.current_dialogue_id or msg.topic_id != user.current_topic_id:
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification=await common.localized_callback_text(
                            user_id,
                            "ui.ai.retry_stale",
                            fallback="Этот запрос уже относится к предыдущему диалогу. Отправьте сообщение заново.",
                        ),
                    )
                    return

                eligible, reason, terminal_row = await validate_terminal_failure_retry_eligibility(
                    session,
                    platform="max",
                    user_id=user_id,
                    failed_log_id=failed_log_id,
                    expected_dialogue_id=user.current_dialogue_id,
                    expected_topic_id=user.current_topic_id,
                )

                if not eligible:
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    if reason in {"stale_dialogue", "stale_topic"}:
                        await self.client.answer_callback(
                            callback.callback_id,
                            notification=await common.localized_callback_text(
                                user_id,
                                "ui.ai.retry_stale",
                                fallback="Этот запрос уже относится к предыдущему диалогу. Отправьте сообщение заново.",
                            ),
                        )
                    else:
                        await self.client.answer_callback(callback.callback_id)
                    return

                # Mandatory durable binding: terminal failed AILog MUST contain valid diagnostics_json
                # with diagnostics.user_message_id == original_message_id (DBMessage.id)
                if not terminal_row.diagnostics_json:
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    await self.client.answer_callback(callback.callback_id)
                    return

                try:
                    diag = json.loads(terminal_row.diagnostics_json)
                except Exception:
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    await self.client.answer_callback(callback.callback_id)
                    return

                if not isinstance(diag, dict):
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    await self.client.answer_callback(callback.callback_id)
                    return

                if "user_message_id" not in diag:
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    await self.client.answer_callback(callback.callback_id)
                    return

                diag_user_msg_id = diag["user_message_id"]
                if not isinstance(diag_user_msg_id, int) and not (
                    isinstance(diag_user_msg_id, str) and diag_user_msg_id.isdigit()
                ):
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    await self.client.answer_callback(callback.callback_id)
                    return

                if int(diag_user_msg_id) != original_message_id:
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    await self.client.answer_callback(callback.callback_id)
                    return

                # Additional defense: verify prompt consistency between DBMessage and terminal AILog
                prompt = (terminal_row.prompt_summary or "").strip()
                msg_text = (msg.content or "").strip()
                matches_prompt = (prompt == msg_text) or prompt.startswith(f"{msg_text}\n\nКонтекст для ответа:")
                if not matches_prompt:
                    if callback.message_id:
                        try:
                            await self.client.edit_message(callback.message_id, attachments=[])
                        except Exception:
                            pass
                    await self.client.answer_callback(callback.callback_id)
                    return

            if not claim_retry_token("max", claim_key):
                if callback.message_id:
                    try:
                        await self.client.edit_message(callback.message_id, attachments=[])
                    except Exception:
                        pass
                await self.client.answer_callback(
                    callback.callback_id,
                    notification=await common.localized_callback_text(
                        user_id,
                        "ui.ai.retry_already_used",
                        fallback="Этот запрос уже был отправлен на повторную обработку.",
                    ),
                )
                return

            if not await common.ensure_access_before_chat(self.client, chat_id, user):
                unclaim_retry_token("max", claim_key)
                await self.client.answer_callback(callback.callback_id)
                return

            lease = single_flight.try_claim("max", user_id)
            if lease is None:
                unclaim_retry_token("max", claim_key)
                await self.client.answer_callback(callback.callback_id)
                await self.client.send_message(
                    chat_id=chat_id,
                    text=await common.localized_system_text(user_id, "ui.ai.busy", AI_BUSY_MESSAGE),
                )
                return

            await self.client.answer_callback(callback.callback_id)
            if callback.message_id:
                try:
                    await self.client.edit_message(callback.message_id, attachments=[])
                except Exception:
                    pass

            self.spawn_ai_user_task(
                user_id,
                common.retry_ai_dialogue(self.client, chat_id, user_id, original_message_id, self.states),
                lease,
            )
            return
        if data.startswith("ai_btn:") or data.startswith("action:") or data.startswith("svc:"):
            action, _ = split_action_callback_data(data)
            if action.startswith("action:"):
                action = action[7:]
            await self.client.answer_callback(callback.callback_id)
            if action in ("main_menu", "svc:menu"):
                await common.show_menu(self.client, chat_id, user_id=user_id)
                return
            if action in ("topics", "svc:topics"):
                await topics_service.show_topics(self.client, chat_id, user_id)
                return
            if action in MAIN_TOPIC_ACTIONS:
                await self.spawn_user_task(user_id, topics_service.reset_topic(self.client, chat_id, user_id, self.states))
                return
            if (action.startswith("topic_") and action[6:].isdigit() and int(action[6:]) > 0) or (action.startswith("svc:topic:") and action[10:].isdigit() and int(action[10:]) > 0):
                topic_id = int(action[10:] if action.startswith("svc:topic:") else action[6:])
                await self.spawn_user_task(user_id, topics_service.select_topic(self.client, chat_id, user_id, topic_id, self.states))
                return
            if action in ("subscription", "svc:subscription"):
                await subscriptions_service.show_subscription_info(self.client, chat_id, user_id)
                return
            if action in ("referral", "svc:referral"):
                await subscriptions_service.show_referral_info(self.client, chat_id, user_id)
                return
            if action == "svc:settings":
                await settings_service.show_settings(self.client, chat_id, user_id)
                return
            if action == "svc:start":
                await common.render_static_content(self.client, chat_id, user_id, "start_message", is_start=True)
                return
            if action in ("new_dialogue", "svc:reset"):
                await common.request_reset_dialogue(self.client, self.states, chat_id, user_id)
                return
            if action == "svc:continue":
                await self.client.send_message(
                    chat_id=chat_id,
                    text=await common.localized_system_text(
                        user_id,
                        "ui.navigation.continue_prompt",
                        "Введите ваше сообщение для начала/продолжения диалога:",
                    ),
                )
                return
            if action.startswith("svc:content:"):
                content_key = action[12:]
                await common.render_static_content(self.client, chat_id, user_id, content_key)
                return
            if action == "start_test":
                await tests_service.start_test(self.client, chat_id, user_id, self.states)
                return
            if action.startswith("svc:"):
                max_log.warning("Unknown service action in MAX: %s", action)
                return

            button_text = resolve_max_ai_button_label(callback) or action
            prompt = build_ai_button_system_message(button_text, action)

            async with async_session_maker() as session:
                user = await session.get(User, user_id, options=[selectinload(User.subscription)])
            if user and await common.ensure_access_before_chat(self.client, chat_id, user):
                lease = single_flight.try_claim("max", user_id)
                if lease is None:
                    await self.client.send_message(
                        chat_id=chat_id,
                        text=await common.localized_system_text(user_id, "ui.ai.busy", AI_BUSY_MESSAGE),
                    )
                    return
                cb_id = getattr(callback, "callback_id", None)
                mid_token = common.current_source_message_id.set(f"cb:{cb_id}" if cb_id else None)
                try:
                    self.spawn_ai_user_task(
                        user_id,
                        common.run_ai_dialogue(self.client, chat_id, user_id, prompt, self.states),
                        lease,
                    )
                finally:
                    common.current_source_message_id.reset(mid_token)
            return
        if data == "cancel_test":
            await self.states.clear(user_id)
            await self.client.send_message(
                chat_id=chat_id,
                text="❌ Тестирование прервано.",
                attachments=inline_keyboard([main_menu_row()]),
            )
            return
        if data == "admin_panel":
            if not await common.is_admin(user_id):
                await self.client.answer_callback(callback.callback_id, notification="Недостаточно прав.")
                return
            await admin_ai_logs_service.clear_ai_logs_state(self.states, user_id, chat_id=chat_id)
            await admin_service.show_admin_panel(self.client, chat_id)
            return
        if data == "disclaimer_accepted":
            await self.client.answer_callback(callback.callback_id, notification="Дисклеймер принят")
            snapshot = await self.states.get(user_id)
            async with async_session_maker() as session:
                await session.execute(update(User).where(User.id == user_id).values(accepted_disclaimer=True))
                await session.commit()
            state_data = snapshot.data if snapshot else {}
            await self.states.clear(user_id)
            self.spawn_user_task(user_id, common.resume_pending_ai_turn(self.client, chat_id, user_id, state_data, self.states))
            return
        if data.startswith("gender_"):
            state_data = await settings_service.save_gender(self.client, self.states, chat_id, user_id, data.split("_", 1)[1])
            await self.client.answer_callback(callback.callback_id, notification="Пол сохранён")
            if state_data.get("is_onboarding"):
                # Onboarding complete — show main menu and continue with pending turn
                await self.client.send_message(
                    chat_id=chat_id,
                    text="✅ Отлично! Теперь можете начать диалог. Используйте меню ниже или просто напишите сообщение.",
                    attachments=inline_keyboard([main_menu_row()]),
                )
                self.spawn_user_task(user_id, common.resume_pending_ai_turn(self.client, chat_id, user_id, state_data, self.states))
            return
        if data == "settings_back":
            await settings_service.show_settings(self.client, chat_id, user_id)
            return
        if data == "settings_change_name":
            await settings_service.start_change_name(self.client, self.states, chat_id, user_id)
            return
        if data == "settings_change_gender":
            await settings_service.start_change_gender(self.client, self.states, chat_id, user_id)
            return
        if data == "settings_change_age":
            await settings_service.start_change_age(self.client, self.states, chat_id, user_id)
            return
        if data == "settings_change_length":
            await settings_service.show_response_length(self.client, chat_id, user_id)
            return
        if data == "response_length_short":
            await settings_service.set_response_length(self.client, chat_id, user_id, "short")
            return
        if data == "response_length_normal":
            await settings_service.set_response_length(self.client, chat_id, user_id, "normal")
            return
        if data.startswith("select_topic_"):
            await self.client.answer_callback(callback.callback_id)
            await self.spawn_user_task(user_id, topics_service.select_topic(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]), self.states))
            return
        if data == "reset_topic":
            await self.client.answer_callback(callback.callback_id)
            await self.spawn_user_task(user_id, topics_service.reset_topic(self.client, chat_id, user_id, self.states))
            return
        if data.startswith("confirm_reset_dialogue:"):
            await self.client.answer_callback(callback.callback_id)
            parts = data.split(":")
            if len(parts) == 4:
                token = parts[1]
                expected_dialogue_id = int(parts[2])
                expected_topic_id = int(parts[3])
                await self.spawn_user_task(user_id, common.execute_dialogue_reset(self.client, self.states, chat_id, user_id, token, expected_dialogue_id, expected_topic_id))
            elif len(parts) == 3:
                expected_dialogue_id = int(parts[1])
                expected_topic_id = int(parts[2])
                await self.spawn_user_task(user_id, common.execute_dialogue_reset(self.client, self.states, chat_id, user_id, "", expected_dialogue_id, expected_topic_id))
            return
        if data.startswith("cancel_reset_dialogue"):
            await self.client.answer_callback(callback.callback_id)
            parts = data.split(":")
            token = parts[1] if len(parts) > 1 else None
            self.spawn_user_task(user_id, common.cancel_reset_dialogue(self.client, self.states, chat_id, user_id, token))
            return
        if data in {"show_subscription_info_from_chat", "back_to_sub_info", "sub_info"}:
            await subscriptions_service.show_subscription_info(self.client, chat_id, user_id)
            return
        if data == "sub_select_plan":
            await subscriptions_service.show_plans(self.client, chat_id, user_id)
            return
        if data.startswith("sub_pay_"):
            await subscriptions_service.choose_payment_provider(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]))
            return
        if data.startswith("pay_yookassa_"):
            await subscriptions_service.create_yookassa_link(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]))
            return
        if data.startswith("pay_robokassa_"):
            await subscriptions_service.create_robokassa_link(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]))
            return
        if data == "sub_enter_promo":
            await subscriptions_service.start_promo_entry(self.client, self.states, chat_id, user_id)
            return
        if data == "link_tg_start":
            from .services.link_tg import show_link_tg_prompt

            await self.states.set(user_id, chat_id, "awaiting_tg_id", {})
            await show_link_tg_prompt(self.client, chat_id, user_id)
            return
        if data == "sub_enable_renewal":
            await subscriptions_service.set_renewal(self.client, chat_id, user_id, True)
            return
        if data == "sub_disable_renewal":
            await subscriptions_service.set_renewal(self.client, chat_id, user_id, False)
            return
        if data == "sub_cancel_retry":
            await self.client.answer_callback(callback.callback_id)
            await subscriptions_service.cancel_retry(self.client, chat_id, user_id)
            return
        if data == "sub_retry_now":
            await self.client.answer_callback(callback.callback_id)
            await subscriptions_service.handle_max_manual_retry(self.client, chat_id, user_id)
            return
        if data == "referral_sub_info":
            await subscriptions_service.show_referral_info(self.client, chat_id, user_id)
            return
        if data.startswith("test_opt_"):
            await self.client.answer_callback(callback.callback_id)
            await tests_service.process_answer(self.client, chat_id, user_id, data, self.states)
            return
        if data.startswith("test_ans_"):
            await tests_service.process_answer(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]), self.states)
            return
        if data == "test_confirm_case":
            await tests_service.show_results(self.client, chat_id, user_id)
            return
        if data == "start_secret_test":
            await tests_service.start_secret_test(self.client, self.states, chat_id, user_id)
            return
        if data == "continue_dialogue_after_test":
            await self.states.clear(user_id)
            await self.client.send_message(chat_id=chat_id, text="Я здесь. Можем обсудить результаты или любой другой вопрос.")
            return
        if await common.is_admin(user_id):
            if data == "admin_followups":
                await self.states.clear(user_id)
                await admin_followups_service.show_campaigns(self.client, chat_id)
                return
            if data == "admin_fu_list":
                await self.states.clear(user_id)
                await admin_followups_service.show_campaigns(self.client, chat_id)
                return
            if data == "admin_fu_add":
                await admin_followups_service.start_campaign_add(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_fu_campaign_"):
                await self.states.clear(user_id)
                await admin_followups_service.show_campaign(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_toggle_"):
                await admin_followups_service.toggle_campaign(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_rename_"):
                await admin_followups_service.start_rename(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_topics_"):
                await self.states.clear(user_id)
                await admin_followups_service.show_topics(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_scope_all_"):
                await admin_followups_service.toggle_scope(self.client, chat_id, int(data.rsplit("_", 1)[1]), "all")
                return
            if data.startswith("admin_fu_scope_main_"):
                await admin_followups_service.toggle_scope(self.client, chat_id, int(data.rsplit("_", 1)[1]), "main")
                return
            if data.startswith("admin_fu_scope_topic_"):
                parts = data.split("_")
                await admin_followups_service.toggle_scope(self.client, chat_id, int(parts[4]), "topic", int(parts[5]))
                return
            if data.startswith("admin_fu_conditions_"):
                await self.states.clear(user_id)
                await admin_followups_service.show_conditions(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_stage_mode_"):
                parts = data.split("_")
                await admin_followups_service.select_stage_mode(self.client, self.states, chat_id, user_id, int(parts[4]), parts[5])
                return
            if data.startswith("admin_fu_stage_"):
                await self.states.clear(user_id)
                await admin_followups_service.show_stage_picker(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_metadata_op_"):
                parts = data.split("_")
                await admin_followups_service.select_metadata_operator(self.client, self.states, chat_id, user_id, int(parts[4]), parts[5])
                return
            if data.startswith("admin_fu_metadata_operator_edit_"):
                await admin_followups_service.show_metadata_operator(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_metadata_clear_"):
                await admin_followups_service.clear_metadata(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_metadata_"):
                await admin_followups_service.start_metadata(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_stops_clear_"):
                await admin_followups_service.clear_stops(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_stops_"):
                await self.states.clear(user_id)
                await admin_followups_service.start_stops(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_steps_"):
                await self.states.clear(user_id)
                await admin_followups_service.show_steps(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_step_add_"):
                parts = data.split("_")
                await admin_followups_service.start_step_add(self.client, self.states, chat_id, user_id, int(parts[4]), parts[5])
                return
            if data.startswith("admin_fu_step_edit_"):
                parts = data.split("_")
                await admin_followups_service.start_step_edit(self.client, self.states, chat_id, user_id, int(parts[4]), int(parts[5]))
                return
            if data.startswith("admin_fu_step_text_"):
                parts = data.split("_")
                state = await self.states.get(user_id)
                if state and state.state == "max_followup_step_text":
                    await self.states.clear(user_id)
                if len(parts) == 7 and parts[4] == "edit":
                    await admin_followups_service.start_step_text_edit(self.client, self.states, chat_id, user_id, int(parts[5]), parts[6])
                    return
                if len(parts) == 7 and parts[4] == "locale":
                    await admin_followups_service.show_step_text(self.client, chat_id, int(parts[5]), parts[6])
                    return
                await admin_followups_service.show_step_text(self.client, chat_id, int(parts[4]))
                return
            if data.startswith("admin_fu_step_delete_yes_"):
                parts = data.split("_")
                await admin_followups_service.delete_step(self.client, chat_id, int(parts[5]), int(parts[6]))
                return
            if data.startswith("admin_fu_step_delete_"):
                parts = data.split("_")
                await admin_followups_service.ask_delete_step(self.client, chat_id, int(parts[4]), int(parts[5]))
                return
            if data.startswith("admin_fu_step_"):
                parts = data.split("_")
                await self.states.clear(user_id)
                await admin_followups_service.show_step(self.client, chat_id, int(parts[3]), int(parts[4]))
                return
            if data.startswith("admin_fu_quiet_"):
                await admin_followups_service.start_quiet(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_jitter_"):
                await admin_followups_service.start_jitter(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_delete_yes_"):
                await admin_followups_service.delete_campaign(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_fu_delete_ask_"):
                campaign_id = int(data.rsplit("_", 1)[1])
                await self.client.send_message(chat_id=chat_id, text="Удалить цепочку, её шаги и все ожидающие отправки? Уже отправленные сообщения останутся у пользователей.", attachments=inline_keyboard([[callback_button("Да, удалить", f"admin_fu_delete_yes_{campaign_id}")], [callback_button("⬅️ Назад", f"admin_fu_campaign_{campaign_id}")]]))
                return
            if data.startswith("admin_fu_self_test_send_"):
                await admin_followups_service.send_self_test(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]), self.states)
                return
            if data.startswith("admin_fu_self_test_"):
                await admin_followups_service.show_self_test(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]), self.states)
                return
            # Event Reminders Admin Callbacks
            if data == "admin_events" or data == "admin_ev_list":
                await self.states.clear(user_id)
                await admin_events_service.show_scenarios(self.client, chat_id, page=0, include_archived=False)
                return
            if data.startswith("admin_ev_page_"):
                parts = data.split("_")
                page = int(parts[3])
                include_archived = bool(int(parts[4])) if len(parts) > 4 else False
                await admin_events_service.show_scenarios(
                    self.client,
                    chat_id,
                    page=page,
                    include_archived=include_archived,
                )
                return
            if data.startswith("admin_ev_toggle_archive_view_"):
                inc_arch = data.endswith("_1")
                await admin_events_service.show_scenarios(self.client, chat_id, page=0, include_archived=inc_arch)
                return
            if data.startswith("admin_ev_open_"):
                parts = data.split("_")
                event_id = int(parts[3])
                back = f"admin_ev_page_{parts[4]}_{parts[5]}" if len(parts) >= 6 else "admin_events"
                snapshot = await self.states.get(user_id)
                if admin_events_service.has_foreign_event_draft(snapshot, event_id):
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Сначала завершите или отмените текущее редактирование.",
                    )
                    return
                await self.states.clear(user_id)
                await self.states.set(
                    user_id,
                    chat_id,
                    "max_event_card",
                    {"event_id": event_id, "event_list_back": back},
                )
                await admin_events_service.show_scenario(self.client, chat_id, event_id, back=back)
                return
            if data.startswith("admin_ev_toggle_"):
                snapshot = await self.states.get(user_id)
                list_back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                if data.startswith("admin_ev_toggle_media_order_"):
                    event_id = int(data.split("_")[-1])
                    if await _reject_foreign_event_draft_callback(self, callback, event_id):
                        return
                    await admin_events_service.toggle_media_order(
                        self.client,
                        chat_id,
                        event_id,
                        back=list_back,
                    )
                    return
                event_id = int(data.split("_")[-1])
                if await _reject_foreign_event_draft_callback(self, callback, event_id):
                    return
                await admin_events_service.toggle_scenario(
                    self.client,
                    chat_id,
                    event_id,
                    back=list_back,
                )
                return
            if data.startswith("admin_ev_archive_ask_"):
                event_id = int(data.split("_")[-1])
                if await _reject_foreign_event_draft_callback(self, callback, event_id):
                    return
                snapshot = await self.states.get(user_id)
                list_back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.archive_scenario_ask(
                    self.client,
                    chat_id,
                    event_id,
                    back=list_back,
                )
                return
            if data.startswith("admin_ev_archive_yes_"):
                event_id = int(data.split("_")[-1])
                if await _reject_foreign_event_draft_callback(self, callback, event_id):
                    return
                snapshot = await self.states.get(user_id)
                list_back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.archive_scenario_confirm(
                    self.client,
                    chat_id,
                    event_id,
                    back=list_back,
                )
                return
            if data == "admin_ev_create_webinar":
                await admin_events_service.start_scenario_create(self.client, self.states, chat_id, user_id, "webinar")
                return
            if data == "admin_ev_create_meeting":
                await admin_events_service.start_scenario_create(self.client, self.states, chat_id, user_id, "meeting")
                return
            if data == "admin_ev_skip_meeting_link":
                await admin_events_service.skip_meeting_link(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_ev_edit_menu_"):
                snapshot = await self.states.get(user_id)
                parts = data.split("_")
                event_id = int(parts[4])
                if admin_events_service.has_foreign_event_draft(snapshot, event_id):
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Это старое меню другого мероприятия. Сначала завершите или отмените текущее редактирование.",
                    )
                    return
                list_back = (
                    f"admin_ev_page_{parts[5]}_{parts[6]}"
                    if len(parts) >= 7
                    else (snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events")
                )
                same_event_context = bool(
                    snapshot
                    and snapshot.data.get("event_id") == event_id
                    and admin_events_service.has_active_event_draft(snapshot)
                )
                if same_event_context:
                    state_data = dict(snapshot.data)
                    state_data["event_list_back"] = list_back
                    await self.states.set(user_id, chat_id, snapshot.state or "max_event_edit_menu", state_data)
                else:
                    await self.states.clear(user_id)
                    data_to_store = {"event_id": event_id, "event_list_back": list_back}
                    if snapshot and snapshot.data.get("locale"):
                        data_to_store["locale"] = snapshot.data["locale"]
                    await self.states.set(user_id, chat_id, "max_event_edit_menu", data_to_store)
                show_menu_kwargs = {"back": list_back}
                preserve_content_screen = bool(
                    same_event_context
                    and any(
                        snapshot.data.get(key) is not None
                        for key in ("description_draft", "draft_title", "draft_format")
                    )
                )
                if preserve_content_screen:
                    show_menu_kwargs.update(states=self.states, user_id=user_id)
                await admin_events_service.show_edit_menu(
                    self.client,
                    chat_id,
                    event_id,
                    **show_menu_kwargs,
                )
                return
            if data.startswith("admin_ev_format_menu_"):
                parts = data.split("_")
                event_id = int(parts[4])
                if await _reject_foreign_event_draft_callback(self, callback, event_id):
                    return
                snapshot = await self.states.get(user_id)
                back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.show_format_menu(self.client, chat_id, event_id, back=back, states=self.states, user_id=user_id)
                return
            if data.startswith("admin_ev_set_fmt_"):
                parts = data.split("_")
                event_id = int(parts[4])
                new_fmt = "_".join(parts[5:])
                await admin_events_service.set_format_handler(self.client, self.states, chat_id, user_id, event_id, new_fmt)
                return
            if data.startswith("admin_ev_preview_tg_"):
                parts = data.split("_")
                event_id = int(parts[4])
                if await _reject_foreign_event_draft_callback(self, callback, event_id):
                    return
                snapshot = await self.states.get(user_id)
                back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.show_telegram_preview(self.client, chat_id, event_id, user_id, back=back)
                return
            if data.startswith("admin_ev_preview_max_"):
                parts = data.split("_")
                event_id = int(parts[4])
                if await _reject_foreign_event_draft_callback(self, callback, event_id):
                    return
                snapshot = await self.states.get(user_id)
                back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.show_max_preview(self.client, chat_id, event_id, user_id, back=back)
                return
            if data.startswith("admin_ev_edit_description_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_edit_description(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_description_save_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.save_description(self.client, self.states, chat_id, user_id, event_id=event_id)
                return
            if data.startswith("admin_ev_cancel_draft_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.cancel_draft(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_description_delete_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.delete_description(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_edit_media_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.show_media_editor(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_media_add_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_add_media(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_media_remove_"):
                parts = data.split("_")
                await admin_events_service.mutate_media_draft(self.client, self.states, chat_id, user_id, int(parts[4]), int(parts[5]))
                return
            if data.startswith("admin_ev_media_up_"):
                parts = data.split("_")
                await admin_events_service.mutate_media_draft(self.client, self.states, chat_id, user_id, int(parts[4]), int(parts[5]), -1)
                return
            if data.startswith("admin_ev_media_down_"):
                parts = data.split("_")
                await admin_events_service.mutate_media_draft(self.client, self.states, chat_id, user_id, int(parts[4]), int(parts[5]), 1)
                return
            if data.startswith("admin_ev_media_save_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.save_media(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_edit_title_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_edit_title(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_edit_duration_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_edit_duration(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_edit_link_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_edit_link(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_edit_place_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_edit_place(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_reschedule_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_reschedule(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_copy_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_copy(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_steps_"):
                snapshot = await self.states.get(user_id)
                parts = data.split("_")
                event_id = int(parts[3])
                if await _reject_foreign_event_draft_callback(self, callback, event_id):
                    return
                back = (
                    f"admin_ev_page_{parts[4]}_{parts[5]}"
                    if len(parts) >= 6
                    else (snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events")
                )
                await self.states.clear(user_id)
                await self.states.set(
                    user_id,
                    chat_id,
                    "max_event_steps_menu",
                    {"event_id": event_id, "event_list_back": back},
                )
                await admin_events_service.show_steps(self.client, chat_id, event_id, back=back)
                return
            if data.startswith("admin_ev_step_add_"):
                parts = data.split("_")
                event_id = int(parts[4])
                back = _event_page_back_from_parts(parts, page_index=5)
                await admin_events_service.start_step_add(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    event_id,
                    back=back if back != "admin_events" else None,
                )
                return
            if data.startswith("admin_ev_offset_preset_"):
                parts = data.split("_")
                await admin_events_service.select_step_offset_preset(self.client, self.states, chat_id, user_id, int(parts[4]), int(parts[5]))
                return
            if data.startswith("admin_ev_offset_custom_"):
                event_id = int(data.split("_")[-1])
                await admin_events_service.start_step_offset_custom(self.client, self.states, chat_id, user_id, event_id)
                return
            if data.startswith("admin_ev_step_edit_text_"):
                parts = data.split("_")
                step_id = int(parts[5])
                back = _event_page_back_from_parts(parts, page_index=6)
                await admin_events_service.start_edit_step_text(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    step_id,
                    back=back if back != "admin_events" else None,
                )
                return
            if data.startswith("admin_ev_step_toggle_details_"):
                parts = data.split("_")
                step_id = int(parts[5])
                back = _event_page_back_from_parts(parts, page_index=6)
                if back == "admin_events":
                    snapshot = await self.states.get(user_id)
                    back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.toggle_step_event_details(self.client, chat_id, step_id, back=back)
                return
            if data.startswith("admin_ev_step_edit_offset_"):
                parts = data.split("_")
                step_id = int(parts[5])
                back = _event_page_back_from_parts(parts, page_index=6)
                await admin_events_service.start_edit_step_offset(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    step_id,
                    back=back if back != "admin_events" else None,
                )
                return
            if data.startswith("admin_ev_step_edit_preset_"):
                parts = data.split("_")
                back = _event_page_back_from_parts(parts, page_index=7)
                if back != "admin_events":
                    await self.states.update(user_id, event_list_back=back)
                await admin_events_service.select_edit_step_offset_preset(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(parts[5]),
                    int(parts[6]),
                )
                return
            if data.startswith("admin_ev_step_edit_custom_"):
                parts = data.split("_")
                step_id = int(parts[5])
                back = _event_page_back_from_parts(parts, page_index=6)
                await admin_events_service.start_edit_step_offset_custom(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    step_id,
                    back=back if back != "admin_events" else None,
                )
                return
            if data.startswith("admin_ev_step_up_"):
                parts = data.split("_")
                step_id = int(parts[4])
                back = _event_page_back_from_parts(parts, page_index=5)
                if back == "admin_events":
                    snapshot = await self.states.get(user_id)
                    back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.step_move_up(self.client, chat_id, step_id, back=back)
                return
            if data.startswith("admin_ev_step_down_"):
                parts = data.split("_")
                step_id = int(parts[4])
                back = _event_page_back_from_parts(parts, page_index=5)
                if back == "admin_events":
                    snapshot = await self.states.get(user_id)
                    back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.step_move_down(self.client, chat_id, step_id, back=back)
                return
            if data.startswith("admin_ev_step_del_ask_"):
                parts = data.split("_")
                step_id = int(parts[5])
                back = _event_page_back_from_parts(parts, page_index=6)
                if back == "admin_events":
                    snapshot = await self.states.get(user_id)
                    back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.ask_delete_step(self.client, chat_id, step_id, back=back)
                return
            if data.startswith("admin_ev_step_del_yes_"):
                parts = data.split("_")
                step_id = int(parts[5])
                back = _event_page_back_from_parts(parts, page_index=6)
                if back == "admin_events":
                    snapshot = await self.states.get(user_id)
                    back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.confirm_delete_step(self.client, chat_id, step_id, back=back)
                return
            if data.startswith("admin_ev_step_"):
                parts = data.split("_")
                if len(parts) < 4 or not parts[3].isdigit():
                    return
                step_id = int(parts[3])
                back = _event_page_back_from_parts(parts, page_index=4)
                if back == "admin_events":
                    snapshot = await self.states.get(user_id)
                    back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.show_step(self.client, chat_id, step_id, back=back)
                return
            if data.startswith("admin_ev_stats_"):
                event_id = int(data.split("_")[-1])
                snapshot = await self.states.get(user_id)
                list_back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.show_stats(
                    self.client,
                    chat_id,
                    event_id,
                    back=list_back,
                )
                return
            if data.startswith("admin_ev_problems_"):
                parts = data.split("_")
                await admin_events_service.show_problems(self.client, chat_id, int(parts[3]), int(parts[4]))
                return
            if data.startswith("admin_ev_problem_item_"):
                parts = data.split("_")
                delivery_id = int(parts[4])
                problem_page = int(parts[5]) if len(parts) > 5 else 0
                snapshot = await self.states.get(user_id)
                if snapshot is not None:
                    if snapshot.state == "max_event_resolve_reason":
                        list_back = snapshot.data.get("event_list_back", "admin_events")
                        await self.states.clear(user_id)
                        await self.states.set(
                            user_id,
                            chat_id,
                            "max_event_card",
                            {"event_list_back": list_back, "problem_page": problem_page},
                        )
                    else:
                        await self.states.set(
                            user_id,
                            chat_id,
                            snapshot.state,
                            {**snapshot.data, "problem_page": problem_page},
                        )
                await admin_events_service.show_problem_detail(
                    self.client,
                    chat_id,
                    delivery_id,
                    problem_page=problem_page,
                )
                return
            if data.startswith("admin_ev_resolve_"):
                parts = data.split("_")
                part_id = int(parts[5]) if len(parts) > 5 else None
                snapshot = await self.states.get(user_id)
                problem_page = int(snapshot.data.get("problem_page", 0)) if snapshot else 0
                list_back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.start_resolve(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(parts[4]),
                    parts[3],
                    part_id,
                    problem_page=problem_page,
                    list_back=list_back,
                )
                return
            if data.startswith("admin_ev_test_send_menu_"):
                event_id = int(data.split("_")[-1])
                snapshot = await self.states.get(user_id)
                back = snapshot.data.get("event_list_back", "admin_events") if snapshot else "admin_events"
                await admin_events_service.show_test_send_menu(self.client, chat_id, event_id, back=back)
                return
            if data.startswith("admin_ev_test_step_"):
                step_id = int(data.split("_")[4])
                from event_admin_service import get_step_item as _get_step_item
                st = await _get_step_item(async_session_maker, step_id)
                if st:
                    await admin_events_service.do_test_send(self.client, chat_id, user_id, st.event_id, st.id)
                return
            if data.startswith("admin_ev_do_test_send_"):
                parts = data.split("_")
                event_id = int(parts[5])
                step_id = int(parts[6])
                target_step_id = None if step_id == 0 else step_id
                await admin_events_service.do_test_send(self.client, chat_id, user_id, event_id, target_step_id)
                return
            if data == "admin_stats":
                await admin_service.show_stats(self.client, chat_id)
                return
            if data == "admin_ai_settings":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await admin_ai_logs_service.clear_ai_logs_state(self.states, user_id, chat_id=chat_id)
                await admin_ai_service.show_settings(self.client, chat_id)
                return
            if data.startswith("admin_ai_provider_") and not data.startswith("admin_ai_provider_models_"):
                await admin_ai_service.set_provider(self.client, chat_id, data.replace("admin_ai_provider_", "", 1))
                return
            if data == "admin_ai_keys":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await admin_ai_service.show_keys(self.client, chat_id)
                return
            if data == "admin_ai_main_chat":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await admin_ai_service.show_main_chat(self.client, chat_id)
                return
            if data == "admin_ai_main_chat_provider":
                await admin_ai_service.show_main_chat_provider_picker(self.client, chat_id)
                return
            if data == "admin_ai_main_chat_model":
                await admin_ai_service.show_main_chat_model(self.client, chat_id)
                return
            if data.startswith("admin_ai_main_chat_set_provider_"):
                await admin_ai_service.set_main_chat_provider(self.client, chat_id, data.replace("admin_ai_main_chat_set_provider_", "", 1))
                return
            if data.startswith("admin_ai_main_chat_set_model_"):
                payload = data.replace("admin_ai_main_chat_set_model_", "", 1)
                provider, separator, model_name = payload.partition("_")
                if not separator:
                    await self.client.send_message(chat_id=chat_id, text="Недопустимая модель. Настройки не изменены.")
                    return
                await admin_ai_service.set_main_chat_model(self.client, chat_id, provider, model_name)
                return
            if data == "admin_ai_text_fallback":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await admin_ai_service.show_fallback_screen(self.client, chat_id)
                return
            if data == "admin_ai_fallback_toggle":
                await admin_ai_service.toggle_fallback(self.client, chat_id)
                return
            if data == "admin_ai_fallback_provider":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await admin_ai_service.show_fallback_models(self.client, chat_id)
                return
            if data == "admin_ai_fallback_model":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await admin_ai_service.show_fallback_model(self.client, chat_id)
                return
            if data == "admin_ai_fb_max_tokens":
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.start_fallback_model_max_tokens(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_ai_cancel_fb_max_tokens":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_fallback_screen(self.client, chat_id)
                return
            if data.startswith("admin_ai_cancel_model_max_tokens_"):
                provider = data.replace("admin_ai_cancel_model_max_tokens_", "", 1)
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_provider_settings(self.client, chat_id, provider)
                return
            if data.startswith("admin_ai_cancel_model_temperature_"):
                provider = data.replace("admin_ai_cancel_model_temperature_", "", 1)
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_provider_settings(self.client, chat_id, provider)
                return
            if data == "admin_ai_fb_reasoning":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_fallback_model_reasoning(self.client, chat_id)
                return
            if data.startswith("admin_ai_fb_reasoning_save_"):
                payload = data.replace("admin_ai_fb_reasoning_save_", "", 1)
                resolved = resolve_reasoning_callback_token(payload)
                if resolved:
                    provider, model, value = resolved
                    await self.client.answer_callback(callback.callback_id)
                    await admin_ai_service.save_fallback_model_reasoning(
                        self.client,
                        chat_id,
                        value,
                        provider=provider,
                        model=model,
                    )
                elif is_reasoning_callback_payload(payload):
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Кнопка устарела. Откройте настройки резерва заново.",
                    )
                else:
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Недействительная кнопка настройки reasoning.",
                    )
                return
            if data == "admin_ai_vision_fallback":
                await admin_ai_service.show_vision_fallback_screen(self.client, chat_id)
                return
            if data == "admin_ai_vision_fallback_toggle":
                await admin_ai_service.toggle_vision_fallback(self.client, chat_id)
                return
            if data == "admin_ai_vision_fallback_provider":
                await admin_ai_service.show_vision_fallback_models(self.client, chat_id)
                return
            if data == "admin_ai_vision_fallback_model":
                await admin_ai_service.show_vision_fallback_model(self.client, chat_id)
                return
            if data == "admin_ai_audio":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_audio(self.client, chat_id)
                return
            if data in {"admin_ai_audio_model", "admin_audio_model"}:
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_audio_model(self.client, chat_id)
                return
            if data == "admin_ai_audio_fallback":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_audio_fallback_screen(self.client, chat_id)
                return
            if data == "admin_ai_audio_fallback_toggle":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.toggle_audio_fallback(self.client, chat_id)
                return
            if data == "admin_ai_audio_fallback_provider":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_audio_fallback_models(self.client, chat_id)
                return
            if data == "admin_ai_audio_fallback_model":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_audio_fallback_model(self.client, chat_id)
                return
            if data == "admin_ai_vision":
                await admin_ai_service.show_vision(self.client, chat_id)
                return
            if data == "admin_ai_image_generation":
                await admin_ai_service.show_image_generation(self.client, chat_id)
                return
            if data == "admin_ai_image_generation_toggle":
                await admin_ai_service.toggle_image_generation_screen(self.client, chat_id)
                return
            if data == "admin_ai_image_edit":
                await admin_ai_service.show_image_edit(self.client, chat_id)
                return
            if data == "admin_ai_image_edit_toggle":
                await admin_ai_service.toggle_image_edit_screen(self.client, chat_id)
                return
            if data == "admin_ai_common":
                await admin_ai_service.show_common(self.client, chat_id)
                return
            if data == "admin_ai_metadata_reset":
                await admin_ai_service.show_metadata_reset(self.client, chat_id)
                return
            if data.startswith("admin_ai_set_metadata_reset_"):
                await admin_ai_service.set_metadata_reset(self.client, chat_id, data.rsplit("_", 1)[1])
                return
            if data == "admin_ai_deepseek_proxy":
                await admin_ai_service.toggle_deepseek_proxy(self.client, chat_id)
                return
            if data == "admin_ai_model_settings":
                await admin_ai_service.show_model_settings(self.client, chat_id)
                return
            if data.startswith("admin_ai_model_settings_"):
                await admin_ai_service.show_provider_settings(
                    self.client,
                    chat_id,
                    data.replace("admin_ai_model_settings_", "", 1),
                )
                return
            if data == "admin_ai_model_reasoning":
                await admin_ai_service.show_model_reasoning(self.client, chat_id)
                return
            if data.startswith("admin_ai_model_reasoning_"):
                payload = data.replace("admin_ai_model_reasoning_", "", 1)
                resolved = resolve_reasoning_callback_token(payload)
                if resolved:
                    provider, model, _ = resolved
                    await admin_ai_service.show_model_reasoning(self.client, chat_id, provider, model)
                elif is_reasoning_callback_payload(payload):
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Кнопка устарела. Откройте настройки модели заново.",
                    )
                else:
                    provider = parse_legacy_reasoning_provider_callback(payload)
                    if provider is None:
                        await self.client.answer_callback(
                            callback.callback_id,
                            notification="Недействительная кнопка настройки reasoning.",
                        )
                        return
                    await admin_ai_service.show_model_reasoning(self.client, chat_id, provider)
                return
            if data == "admin_ai_model_choices":
                config = await admin_ai_service._get_config()
                provider, _ = admin_ai_service._active_chat_scope(config)
                await admin_ai_service.show_models(self.client, chat_id, provider)
                return
            if data == "admin_ai_model_key":
                config = await admin_ai_service._get_config()
                provider, _ = admin_ai_service._active_chat_scope(config)
                await admin_ai_service.start_set_key(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    provider,
                    return_to_model_settings=True,
                )
                return
            if data.startswith("admin_ai_model_key_"):
                await admin_ai_service.start_set_key(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_ai_model_key_", "", 1),
                    return_to_model_settings=True,
                )
                return
            if data.startswith("admin_ai_reasoning_"):
                payload = data.replace("admin_ai_reasoning_", "", 1)
                resolved = resolve_reasoning_callback_token(payload)
                if resolved:
                    provider, model, value = resolved
                    await admin_ai_service.save_model_reasoning(
                        self.client,
                        chat_id,
                        value,
                        provider=provider,
                        model=model,
                    )
                elif is_reasoning_callback_payload(payload):
                    await self.client.answer_callback(
                        callback.callback_id,
                        notification="Кнопка устарела. Откройте настройки модели заново.",
                    )
                else:
                    legacy = parse_legacy_reasoning_callback(payload)
                    if legacy is None:
                        await self.client.answer_callback(
                            callback.callback_id,
                            notification="Недействительная кнопка настройки reasoning.",
                        )
                        return
                    provider, value = legacy
                    await admin_ai_service.save_model_reasoning(self.client, chat_id, value, provider=provider)
                return
            if data == "admin_ai_model_max_tokens":
                await admin_ai_service.start_model_max_tokens(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_ai_model_max_tokens_"):
                await admin_ai_service.start_model_max_tokens(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_ai_model_max_tokens_", "", 1),
                )
                return
            if data == "admin_ai_model_temperature":
                await admin_ai_service.start_model_temperature(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_ai_model_temperature_"):
                await admin_ai_service.start_model_temperature(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_ai_model_temperature_", "", 1),
                )
                return
            if data == "admin_ai_select_transcription_provider":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_capability_providers(self.client, chat_id, "transcription", back_callback="admin_ai_audio")
                return
            if data == "admin_ai_select_vision_provider":
                await admin_ai_service.show_capability_providers(self.client, chat_id, "vision", back_callback="admin_ai_vision")
                return
            if data == "admin_ai_select_image_generation_provider":
                await admin_ai_service.show_capability_providers(self.client, chat_id, "image_gen", back_callback="admin_ai_image_generation")
                return
            if data == "admin_ai_select_image_edit_provider":
                await admin_ai_service.show_capability_providers(self.client, chat_id, "image_edit", back_callback="admin_ai_image_edit")
                return
            if data.startswith("admin_ai_choose_capability_"):
                payload = data.replace("admin_ai_choose_capability_", "", 1)
                channel, _, provider = payload.rpartition("_")
                await admin_ai_service.choose_capability_provider(self.client, chat_id, channel, provider)
                return
            if data.startswith("admin_ai_set_channel_model_"):
                payload = data.replace("admin_ai_set_channel_model_", "", 1)
                channel = ""
                remainder = ""
                for candidate in ("image_generation", "image_gen", "image_edit", "transcription", "vision"):
                    prefix = f"{candidate}_"
                    if payload.startswith(prefix):
                        channel = candidate
                        remainder = payload[len(prefix):]
                        break
                if not channel:
                    channel, _, remainder = payload.partition("_")
                provider, _, model_name = remainder.partition("_")
                await admin_ai_service.set_channel_model(self.client, chat_id, channel, provider, model_name)
                return
            if data.startswith("admin_ai_key_"):
                await admin_ai_service.start_set_key(self.client, self.states, chat_id, user_id, data.replace("admin_ai_key_", "", 1))
                return
            if data.startswith("admin_ai_models_"):
                await admin_ai_service.show_provider_settings(self.client, chat_id, data.replace("admin_ai_models_", "", 1))
                return
            if data.startswith("admin_ai_provider_models_"):
                await admin_ai_service.show_models(self.client, chat_id, data.replace("admin_ai_provider_models_", "", 1))
                return
            if data == "admin_ai_ppx_presets":
                await admin_ai_service.show_perplexity_presets(self.client, chat_id)
                return
            if data.startswith("admin_ai_ppx_models_"):
                page_str = data.replace("admin_ai_ppx_models_", "", 1)
                try:
                    page = int(page_str)
                except ValueError:
                    page = 0
                await admin_ai_service.show_perplexity_models(self.client, chat_id, page=page)
                return
            if data == "admin_ai_fb_ppx_presets":
                await admin_ai_service.show_fallback_perplexity_presets(self.client, chat_id)
                return
            if data.startswith("admin_ai_fb_ppx_models_"):
                page_str = data.replace("admin_ai_fb_ppx_models_", "", 1)
                try:
                    page = int(page_str)
                except ValueError:
                    page = 0
                await admin_ai_service.show_fallback_perplexity_models(self.client, chat_id, page=page)
                return
            if data.startswith("admin_ai_set_model_"):
                payload = data.replace("admin_ai_set_model_", "", 1)
                provider, separator, model_name = payload.partition("_")
                if not separator:
                    await self.client.send_message(chat_id=chat_id, text="Недопустимая модель. Настройки не изменены.")
                    return
                await admin_ai_service.set_model(self.client, chat_id, provider, model_name)
                return
            if data == "admin_ai_toggle_transcription":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_capability_providers(self.client, chat_id, "transcription", back_callback="admin_ai_audio")
                return
            if data == "admin_ai_toggle_vision":
                await admin_ai_service.show_capability_providers(self.client, chat_id, "vision")
                return
            if data == "admin_ai_vision_models":
                await admin_ai_service.show_vision_models(self.client, chat_id)
                return
            if data.startswith("admin_ai_set_vision_model_"):
                payload = data.replace("admin_ai_set_vision_model_", "", 1)
                provider, model_name = admin_ai_service._split_provider_model_payload(payload)
                await admin_ai_service.set_vision_model(self.client, chat_id, model_name, provider=provider)
                return
            if data == "admin_ai_set_context_first":
                await admin_ai_service.start_set_int(self.client, self.states, chat_id, user_id, "admin_ai_set_context_first", "context_limit_first", "Введите количество первых сообщений контекста.")
                return
            if data == "admin_ai_set_context_recent":
                await admin_ai_service.start_set_int(self.client, self.states, chat_id, user_id, "admin_ai_set_context_recent", "context_limit_recent", "Введите количество последних сообщений контекста.")
                return
            if data == "admin_ai_set_audio_limit":
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.start_set_audio_limit(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_ai_set_primary_timeout":
                await admin_ai_service.start_set_int(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    "admin_ai_set_primary_timeout",
                    "primary_timeout",
                    f"Введите таймаут основной модели в секундах (целое число, не меньше {admin_ai_service.MIN_AI_TIMEOUT_SECONDS}).",
                    cancel_callback="admin_ai_cancel_primary_timeout",
                )
                return
            if data == "admin_ai_set_fallback_timeout":
                await admin_ai_service.start_set_int(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    "admin_ai_set_fallback_timeout",
                    "fallback_timeout",
                    f"Введите таймаут резервной модели в секундах (целое число, не меньше {admin_ai_service.MIN_AI_TIMEOUT_SECONDS}).",
                    cancel_callback="admin_ai_cancel_fallback_timeout",
                )
                return
            if data == "admin_ai_set_timeout":
                await self.client.send_message(chat_id=chat_id, text="Таймауты разделены на основной и резервный. Настройте их в разделах «Основной чат» и «Резерв текста».")
                await admin_ai_service.show_common(self.client, chat_id)
                return
            if data == "admin_ai_set_temperature":
                await admin_ai_service.start_set_temperature(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_ai_cycle_memory_scope":
                await admin_ai_service.cycle_memory_scope(self.client, chat_id)
                return
            if data == "admin_ai_system_prompt":
                await admin_ai_service.start_edit_system_prompt(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_ai_download_system_prompt":
                await admin_ai_service.download_system_prompt(self.client, chat_id)
                return
            if data == "admin_ai_global_prompt_appendix":
                await admin_ai_service.start_edit_global_prompt_appendix(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_ai_download_global_prompt_appendix":
                await admin_ai_service.download_global_prompt_appendix(self.client, chat_id)
                return
            if data in {"admin_ai_cancel_system_prompt", "admin_ai_cancel_global_prompt_appendix"}:
                await admin_ai_service.cancel_prompt_input(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_ai_cancel_primary_timeout":
                await self.states.clear(user_id)
                await admin_ai_service.show_main_chat(self.client, chat_id)
                return
            if data == "admin_ai_cancel_fallback_timeout":
                await self.states.clear(user_id)
                await admin_ai_service.show_fallback_screen(self.client, chat_id)
                return
            if data == "admin_ai_cancel_audio_limit":
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.show_audio(self.client, chat_id)
                return
            if data == "admin_ai_cancel_set_key" or data.startswith("admin_ai_cancel_set_key_"):
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                provider = data.replace("admin_ai_cancel_set_key_", "", 1) if data.startswith("admin_ai_cancel_set_key_") else ""
                if provider and provider in admin_ai_service.KEY_FIELDS:
                    await admin_ai_service.show_provider_settings(self.client, chat_id, provider)
                else:
                    await admin_ai_service.show_keys(self.client, chat_id)
                return
            if data.startswith("ail:"):
                await admin_ai_logs_service.handle_ai_logs_compact_callback(
                    self.client,
                    self.states,
                    callback.callback_id,
                    chat_id,
                    user_id,
                    data,
                )
                return
            if data.startswith("admin_ai_log_file_"):
                await self.client.answer_callback(callback.callback_id)
                parts = data.split("_")
                if len(parts) != 5:
                    log.warning("Malformed admin_ai_log_file callback payload: %s", data)
                    return
                try:
                    log_id = int(parts[4])
                except ValueError:
                    log.warning("Malformed admin_ai_log_file id in callback payload: %s", data)
                    return
                await admin_ai_logs_service.download_ai_log_file(self.client, chat_id, log_id)
                return
            if data.startswith("admin_ai_log_"):
                await admin_ai_logs_service.clear_ai_logs_state(self.states, user_id, chat_id=chat_id)
                await self.client.answer_callback(callback.callback_id)
                parts = data.split("_")
                if len(parts) not in {8, 9}:
                    log.warning("Malformed admin_ai_log detail callback payload: %s", data)
                    return
                try:
                    log_id = int(parts[3])
                    page = int(parts[4])
                    filter_user_id = int(parts[5]) if int(parts[5]) else None
                    period = parts[6]
                    request_type = parts[7]
                    status = parts[8] if len(parts) > 8 else "all"
                except ValueError:
                    log.warning("Malformed admin_ai_log callback payload: %s", data)
                    return
                if not admin_ai_logs_service.validate_filters(period, request_type, status) or page < 0:
                    log.warning("Invalid filter values in admin_ai_log callback payload: %s", data)
                    await self.client.send_message(chat_id=chat_id, text="Некорректные параметры фильтра логов.")
                    return
                await admin_ai_logs_service.show_ai_log_detail(
                    self.client,
                    chat_id,
                    log_id,
                    page=page,
                    filter_user_id=filter_user_id,
                    period=period,
                    request_type=request_type,
                    status=status,
                )
                return
            if data.startswith("admin_user_ai_logs_"):
                await admin_ai_logs_service.clear_ai_logs_state(self.states, user_id, chat_id=chat_id)
                await self.client.answer_callback(callback.callback_id)
                parts = data.split("_")
                if len(parts) not in {8, 9}:
                    log.warning("Malformed admin_user_ai_logs callback payload: %s", data)
                    return
                try:
                    target_user_id = int(parts[4])
                    page = int(parts[5])
                    period = parts[6]
                    request_type = parts[7]
                    status = parts[8] if len(parts) > 8 else "all"
                except ValueError:
                    log.warning("Malformed admin_user_ai_logs callback payload: %s", data)
                    return
                if not admin_ai_logs_service.validate_filters(period, request_type, status) or page < 0:
                    log.warning("Invalid filter values in admin_user_ai_logs callback payload: %s", data)
                    await self.client.send_message(chat_id=chat_id, text="Некорректные параметры фильтра логов.")
                    return
                await admin_ai_logs_service.show_ai_logs_list(
                    self.client,
                    chat_id,
                    page=page,
                    filter_user_id=target_user_id,
                    period=period,
                    request_type=request_type,
                    status=status,
                )
                return
            if data.startswith("admin_ai_logs_"):
                await admin_ai_logs_service.clear_ai_logs_state(self.states, user_id, chat_id=chat_id)
                await self.client.answer_callback(callback.callback_id)
                parts = data.split("_")
                if len(parts) not in {6, 7}:
                    log.warning("Malformed admin_ai_logs callback payload: %s", data)
                    return
                try:
                    page = int(parts[3])
                    period = parts[4]
                    request_type = parts[5]
                    status = parts[6] if len(parts) > 6 else "all"
                except ValueError:
                    log.warning("Malformed admin_ai_logs callback payload: %s", data)
                    return
                if not admin_ai_logs_service.validate_filters(period, request_type, status) or page < 0:
                    log.warning("Invalid filter values in admin_ai_logs callback payload: %s", data)
                    await self.client.send_message(chat_id=chat_id, text="Некорректные параметры фильтра логов.")
                    return
                await admin_ai_logs_service.show_ai_logs_list(
                    self.client,
                    chat_id,
                    page=page,
                    period=period,
                    request_type=request_type,
                    status=status,
                )
                return
            if data.startswith("export_ai_logs_"):
                await admin_ai_logs_service.clear_ai_logs_state(self.states, user_id, chat_id=chat_id)
                await self.client.answer_callback(callback.callback_id)
                parts = data.split("_")
                if len(parts) not in {6, 7}:
                    log.warning("Malformed export_ai_logs callback payload: %s", data)
                    return
                try:
                    filter_user_id = int(parts[3]) if int(parts[3]) else None
                    period = parts[4]
                    request_type = parts[5]
                    status = parts[6] if len(parts) > 6 else "all"
                except ValueError:
                    log.warning("Malformed export_ai_logs callback payload: %s", data)
                    return
                if not admin_ai_logs_service.validate_filters(period, request_type, status):
                    log.warning("Invalid filter values in export_ai_logs callback payload: %s", data)
                    await self.client.send_message(chat_id=chat_id, text="Некорректные параметры фильтра для экспорта логов.")
                    return
                await admin_ai_logs_service.export_ai_logs_package(
                    self.client,
                    chat_id,
                    filter_user_id=filter_user_id,
                    period=period,
                    request_type=request_type,
                    status=status,
                    user_id=user_id,
                )
                return
            if data == "admin_clients":
                await admin_clients_service.list_clients(self.client, chat_id, 0)
                return
            if data.startswith("admin_clients_page_"):
                await admin_clients_service.list_clients(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("view_client_"):
                await admin_ai_logs_service.clear_ai_logs_state(self.states, user_id, chat_id=chat_id)
                await admin_clients_service.show_client_profile(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("client_history_"):
                _, _, user_part, page_part = data.split("_", 3)
                await admin_clients_service.show_client_history(self.client, chat_id, int(user_part), int(page_part))
                return
            if data == "admin_client_search":
                await admin_clients_service.start_search(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_export":
                await admin_export_service.start_export_mode(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_export_page_"):
                await admin_export_service.show_export_clients(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("toggle_export_"):
                _, _, target_id, page = data.split("_")
                await admin_export_service.toggle_export_selection(self.client, self.states, chat_id, user_id, int(target_id), int(page))
                return
            if data == "export_select_all_no_admins":
                await admin_export_service.select_all_no_admins(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_export_confirm_options":
                await admin_export_service.confirm_selected_export(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_export_all_confirm":
                await admin_export_service.confirm_all_export(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_clients_reset_export":
                await self.states.clear(user_id)
                await admin_clients_service.list_clients(self.client, chat_id, 0)
                return
            if data == "admin_subscriptions":
                await admin_service.show_subscriptions_summary(self.client, chat_id)
                return
            if data == "admin_payment_settings":
                await admin_payments_service.show_settings(self.client, chat_id)
                return
            if data == "admin_plans":
                await admin_billing_service.list_plans(self.client, chat_id)
                return
            if data == "admin_create_plan":
                await admin_billing_service.start_create_plan(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_edit_plan_"):
                await admin_billing_service.show_plan_editor(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_edit_name_"):
                await admin_billing_service.start_edit_plan_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_plan_edit_name",
                    "Введите новое название тарифа.",
                )
                return
            if data.startswith("admin_plan_edit_description_"):
                await admin_billing_service.start_edit_plan_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_plan_edit_description",
                    "Введите новое описание тарифа.",
                )
                return
            if data.startswith("admin_plan_edit_price_"):
                await admin_billing_service.start_edit_plan_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_plan_edit_price",
                    "Введите новую цену тарифа.",
                )
                return
            if data.startswith("admin_plan_edit_duration_value_"):
                await admin_billing_service.start_edit_plan_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_plan_edit_duration_value",
                    "Введите новую длительность тарифа.",
                )
                return
            if data.startswith("admin_plan_duration_unit_menu_"):
                await admin_billing_service.show_duration_unit_menu(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_set_duration_unit_"):
                _, _, _, _, _, plan_id, duration_unit = data.split("_", 6)
                await admin_billing_service.save_plan_duration_unit(self.client, chat_id, int(plan_id), duration_unit)
                return
            if data.startswith("admin_plan_toggle_active_"):
                await admin_billing_service.toggle_plan_active(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_toggle_admin_"):
                await admin_billing_service.toggle_plan_admin_only(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_toggle_renewal_"):
                await admin_billing_service.toggle_plan_renewal(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_toggle_trial_"):
                await admin_billing_service.toggle_plan_trial(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_edit_cooldown_"):
                await admin_billing_service.start_edit_plan_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_plan_edit_cooldown",
                    "Введите кулдаун пробного тарифа в днях.",
                )
                return
            if data.startswith("admin_plan_upgrade_menu_"):
                await admin_billing_service.show_plan_upgrade_menu(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_set_upgrade_none_"):
                await admin_billing_service.set_plan_upgrade_target(self.client, chat_id, int(data.rsplit("_", 1)[1]), None)
                return
            if data.startswith("admin_plan_set_upgrade_"):
                _, _, _, _, plan_id, target_plan_id = data.split("_", 5)
                await admin_billing_service.set_plan_upgrade_target(self.client, chat_id, int(plan_id), int(target_plan_id))
                return
            if data.startswith("admin_plan_create_duration_unit_"):
                await admin_billing_service.save_new_plan_duration_unit(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_plan_create_duration_unit_", "", 1),
                )
                return
            if data.startswith("admin_plan_delete_"):
                await admin_billing_service.delete_plan(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_promocodes":
                await admin_billing_service.list_promocodes(self.client, chat_id)
                return
            if data == "admin_create_promo":
                await admin_billing_service.start_create_promo(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_edit_promo_"):
                await admin_billing_service.show_promo_editor(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_promo_edit_code_"):
                await admin_billing_service.start_edit_promo_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_promo_edit_code",
                    "Введите новый код промокода.",
                )
                return
            if data.startswith("admin_promo_edit_discount_"):
                await admin_billing_service.start_edit_promo_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_promo_edit_discount",
                    "Введите новую скидку в процентах.",
                )
                return
            if data.startswith("admin_promo_edit_days_"):
                await admin_billing_service.start_edit_promo_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_promo_edit_days",
                    "Введите новое количество бесплатных дней.",
                )
                return
            if data.startswith("admin_promo_edit_uses_"):
                await admin_billing_service.start_edit_promo_field(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    "admin_promo_edit_uses",
                    "Введите новое максимальное количество использований.",
                )
                return
            if data.startswith("admin_promo_toggle_active_"):
                await admin_billing_service.toggle_promo_active(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_promo_toggle_all_"):
                await admin_billing_service.toggle_promo_all_plans(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_promo_assign_toggle_all_"):
                await admin_billing_service.toggle_promo_all_plans_from_assign_menu(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_promo_assign_menu_"):
                await admin_billing_service.show_promo_assign_menu(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_promo_assign_toggle_"):
                _, _, _, _, promo_id, plan_id = data.split("_", 5)
                await admin_billing_service.toggle_promo_plan_assignment(self.client, chat_id, int(promo_id), int(plan_id))
                return
            if data.startswith("admin_promo_delete_"):
                await admin_billing_service.delete_promo(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_toggle_sub_notifs":
                await admin_payments_service.toggle_notifications(self.client, chat_id)
                return
            if data == "admin_toggle_subscriptions":
                await admin_payments_service.toggle_subscriptions(self.client, chat_id)
                return
            if data == "admin_set_welcome_bonus":
                await admin_payments_service.start_set_bonus(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_payment_keys_menu":
                await admin_payments_service.show_keys(self.client, chat_id)
                return
            if data.startswith("set_payment_key_"):
                await admin_payments_service.start_set_key(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("set_payment_key_", "", 1),
                )
                return
            if data == "admin_topics":
                await self.states.clear(user_id)
                await admin_topics_service.list_topics(self.client, chat_id)
                return
            if data == "admin_topics_toggle_enabled":
                await admin_topics_service.toggle_topics_enabled(self.client, chat_id)
                return
            if data == "admin_topics_toggle_position":
                await admin_topics_service.toggle_topics_position(self.client, chat_id)
                return
            if data == "admin_topics_edit_button_name":
                await admin_topics_service.start_edit_topics_button_name(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_create_topic":
                await admin_topics_service.start_create_topic(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_edit_topic_"):
                await self.states.clear(user_id)
                await admin_topics_service.show_topic_editor(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_edit_name_"):
                await admin_topics_service.start_edit_name(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_prompt_download_"):
                await admin_topics_service.download_prompt(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_prompt_"):
                await self.states.clear(user_id)
                await admin_topics_service.show_topic_prompt(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_edit_prompt_card_"):
                await admin_topics_service.start_edit_prompt(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    origin="prompt_card",
                )
                return
            if data.startswith("admin_topic_edit_prompt_"):
                await admin_topics_service.start_edit_prompt(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                    origin="editor",
                )
                return
            if data.startswith("admin_topic_edit_intro_"):
                await admin_topics_service.start_edit_intro(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_toggle_active_"):
                await admin_topics_service.toggle_active(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_toggle_admin_"):
                await admin_topics_service.toggle_admin_only(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_toggle_menu_"):
                await admin_topics_service.toggle_menu(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_toggle_list_"):
                await admin_topics_service.toggle_list(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_toggle_auto_start_"):
                await admin_topics_service.toggle_auto_start(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_topic_kb_") and "_page_" in data:
                payload = data.replace("admin_topic_kb_", "", 1)
                topic_id_str, page_str = payload.split("_page_", 1)
                await admin_kb_service.show_topic_assignments(self.client, chat_id, int(topic_id_str), int(page_str))
                return
            if data.startswith("admin_topic_kb_toggle_"):
                payload = data.replace("admin_topic_kb_toggle_", "", 1)
                topic_id_str, kb_id_str, page_str = payload.split("_", 2)
                await admin_kb_service.toggle_topic_assignment(self.client, chat_id, int(topic_id_str), int(kb_id_str), int(page_str))
                return
            if data.startswith("admin_topic_delete_"):
                await admin_topics_service.delete_topic(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_kb":
                await admin_kb_service.list_entries(self.client, chat_id, 0)
                return
            if data.startswith("admin_kb_page_"):
                await admin_kb_service.list_entries(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_kb_create":
                await admin_kb_service.start_create_entry(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_kb_upload_start":
                await admin_kb_service.start_upload_file(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_kb_open_"):
                await admin_kb_service.show_entry_editor(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_kb_edit_filename_"):
                await admin_kb_service.start_edit_filename(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_kb_edit_content_"):
                await admin_kb_service.start_edit_content(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_kb_toggle_general_"):
                await admin_kb_service.toggle_general_mode(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_kb_delete_"):
                await admin_kb_service.delete_entry(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_content":
                await admin_content_service.show_content_list(self.client, chat_id)
                return
            if data.startswith("admin_edit_content_"):
                await admin_content_service.show_content_editor(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_edit_content_", "", 1)
                )
                return
            if data.startswith("admin_content_toggle_order_"):
                await admin_content_service.handle_order_toggle(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_content_toggle_order_", "", 1)
                )
                return
            if data.startswith("admin_toggle_content_visibility_"):
                await admin_content_service.toggle_visibility(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_toggle_content_visibility_", "", 1),
                )
                return
            if data.startswith("admin_content_delete_media_"):
                payload = data.replace("admin_content_delete_media_", "", 1)
                content_key, index_str = payload.rsplit("_", 1)
                await admin_content_service.handle_media_delete(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    content_key,
                    int(index_str),
                )
                return
            if data.startswith("admin_content_save_"):
                await admin_content_service.handle_save_content(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_content_save_", "", 1),
                )
                return
            if data.startswith("admin_content_cancel_"):
                await admin_content_service.handle_cancel_edit(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_content_cancel_", "", 1),
                )
                return
            if data == "admin_referral_menu":
                await admin_referral_service.show_menu(self.client, chat_id)
                return
            if data == "admin_referral_settings":
                await admin_referral_service.show_settings(self.client, chat_id)
                return
            if data == "admin_referral_toggle_enabled":
                await admin_referral_service.toggle_enabled(self.client, chat_id)
                return
            if data == "admin_referral_toggle_pay_bonus":
                await admin_referral_service.toggle_pay_bonus(self.client, chat_id)
                return
            if data == "admin_referral_toggle_pay_first_only":
                await admin_referral_service.toggle_pay_first_only(self.client, chat_id)
                return
            if data == "admin_referral_set_bonus_referrer":
                await admin_referral_service.start_set_bonus_referrer(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_referral_set_bonus_referral":
                await admin_referral_service.start_set_bonus_referral(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_referral_set_pay_days":
                await admin_referral_service.start_set_pay_days(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_referral_set_btn_name":
                await admin_referral_service.start_set_btn_name(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_referral_set_sub_btn_name":
                await admin_referral_service.start_set_sub_btn_name(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_referral_cancel_input":
                await admin_referral_service.cancel_input(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_referral_templates":
                await admin_referral_service.show_templates(self.client, chat_id)
                return
            if data == "admin_ref_tpl_add":
                await admin_referral_service.start_add_template(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_ref_tpl_edit_"):
                await admin_referral_service.start_edit_template(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_ref_tpl_toggle_"):
                await admin_referral_service.toggle_template(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_ref_tpl_up_"):
                await admin_referral_service.move_template(self.client, chat_id, int(data.rsplit("_", 1)[1]), "up")
                return
            if data.startswith("admin_ref_tpl_down_"):
                await admin_referral_service.move_template(self.client, chat_id, int(data.rsplit("_", 1)[1]), "down")
                return
            if data.startswith("admin_ref_tpl_del_confirm_"):
                await admin_referral_service.delete_template(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_ref_tpl_del_"):
                await admin_referral_service.confirm_delete_template(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_ref_tpl_"):
                await admin_referral_service.show_template_detail(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_referral_referrers_page_"):
                await admin_referral_service.show_referrers_page(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_referral_referrers_"):
                await admin_referral_service.show_referrers_page(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_referral_referrer_detail_"):
                payload = data.replace("admin_referral_referrer_detail_", "", 1)
                parts = payload.rsplit("_", 1)
                await admin_referral_service.show_referrer_detail(self.client, chat_id, int(parts[0]), int(parts[1]))
                return
            if data.startswith("admin_referral_referrer_"):
                payload = data.replace("admin_referral_referrer_", "", 1)
                parts = payload.rsplit("_", 1)
                await admin_referral_service.show_referrer_detail(self.client, chat_id, int(parts[0]), int(parts[1]))
                return
            if data == "admin_manage_buttons":
                await admin_buttons_service.show_buttons(self.client, chat_id)
                return
            if data == "admin_add_button":
                await admin_buttons_service.start_create_button(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_button_open_"):
                await admin_buttons_service.show_button_editor(self.client, chat_id, data.replace("admin_button_open_", "", 1))
                return
            if data.startswith("admin_button_edit_title_"):
                await admin_buttons_service.start_edit_title(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("admin_button_edit_title_", "", 1),
                )
                return
            if data.startswith("admin_button_toggle_visibility_"):
                await admin_buttons_service.toggle_visibility(self.client, chat_id, data.replace("admin_button_toggle_visibility_", "", 1))
                return
            if data.startswith("admin_button_move_up_"):
                await admin_buttons_service.move_button(self.client, chat_id, data.replace("admin_button_move_up_", "", 1), "up")
                return
            if data.startswith("admin_button_move_down_"):
                await admin_buttons_service.move_button(self.client, chat_id, data.replace("admin_button_move_down_", "", 1), "down")
                return
            if data.startswith("admin_button_delete_"):
                await admin_buttons_service.delete_button(self.client, chat_id, data.replace("admin_button_delete_", "", 1))
                return
            if data == "admin_manage_admins":
                await admin_admins_service.show_admins(self.client, chat_id)
                return
            if data == "admin_add_admin":
                await admin_admins_service.start_add_admin(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_profile_"):
                await admin_admins_service.show_admin_profile(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_toggle_history_"):
                await admin_admins_service.toggle_history_access(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_revoke_"):
                await admin_admins_service.revoke_admin(self.client, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_mailing_menu":
                await admin_mailing_service.show_menu(self.client, chat_id)
                return
            if data == "mailing_create":
                await admin_mailing_service.start_create(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("mailing_audience_"):
                request_id = await admin_mailing_service.choose_audience(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    data.replace("mailing_audience_", "", 1),
                )
                if request_id:
                    task = asyncio.create_task(admin_mailing_service.watch_for_shared_input(
                        self.client, self.states, chat_id, user_id, request_id
                    ))
                    _track_task(self.background_tasks, task)
                return
            if data == "mailing_edit_content":
                request_id = await admin_mailing_service.restart_text_edit(self.client, self.states, chat_id, user_id)
                if request_id:
                    task = asyncio.create_task(admin_mailing_service.watch_for_shared_input(
                        self.client, self.states, chat_id, user_id, request_id
                    ))
                    _track_task(self.background_tasks, task)
                return
            if data == "mailing_use_latest":
                await self.client.answer_callback(callback.callback_id)
                await admin_mailing_service.capture_latest_input(
                    self.client, self.states, chat_id, user_id
                )
                return
            if data == "mailing_confirm_send":
                await admin_mailing_service.confirm_send(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("mailing_history_page_"):
                await admin_mailing_service.show_history(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("mailing_details_"):
                parsed_callback = admin_mailing_service.parse_mailing_details_callback(data)
                if parsed_callback is None:
                    await self.client.answer_callback(callback.callback_id, notification="Рассылка не найдена.")
                    return
                mailing_id, page = parsed_callback
                await admin_mailing_service.show_details(self.client, chat_id, mailing_id, page)
                return
            if data == "admin_test_menu":
                await admin_tests_service.show_menu(self.client, chat_id)
                return
            if data == "admin_test_toggle_status":
                await admin_tests_service.toggle_status(self.client, chat_id)
                return
            if data == "admin_test_toggle_progress":
                await admin_tests_service.toggle_progress(self.client, chat_id)
                return
            if data == "admin_test_toggle_formulas":
                await admin_tests_service.toggle_formulas(self.client, chat_id)
                return
            if data == "admin_test_toggle_input_mode":
                await admin_tests_service.toggle_input_mode(self.client, chat_id)
                return
            if data == "admin_test_set_selected_vars":
                await admin_tests_service.start_selected_variables(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_test_toggle_separate_prompt":
                await admin_tests_service.toggle_separate_prompt(self.client, chat_id)
                return
            if data == "admin_edit_test_result_prompt":
                await admin_tests_service.start_edit_result_prompt(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_test_upload_questions":
                await admin_tests_service.start_upload(self.client, self.states, chat_id, user_id, "questions")
                return
            if data == "admin_test_upload_formulas":
                await admin_tests_service.start_upload(self.client, self.states, chat_id, user_id, "formulas")
                return
            if data == "admin_test_links":
                await admin_tests_service.show_links(self.client, chat_id)
                return
            if data == "admin_test_set_link_admin":
                await admin_tests_service.start_set_admin_username(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_test_set_link_marathon":
                await admin_tests_service.start_set_marathon_url(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_secret_questions":
                await admin_tests_service.show_secret_questions(self.client, chat_id)
                return
            if data == "admin_test_questions":
                await admin_test_content_service.list_questions(self.client, chat_id)
                return
            if data == "admin_test_question_create":
                await admin_test_content_service.start_create_question(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_edit_test_question_"):
                await admin_test_content_service.show_question_editor(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_test_question_edit_text_"):
                await admin_test_content_service.start_edit_question_text(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                )
                return
            if data.startswith("admin_test_question_category_menu_"):
                await admin_test_content_service.show_question_category_menu(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_test_question_set_category_"):
                payload = data.replace("admin_test_question_set_category_", "", 1)
                question_id_str, category = payload.split("_", 1)
                await admin_test_content_service.set_question_category(self.client, chat_id, int(question_id_str), category)
                return
            if data.startswith("admin_test_question_toggle_reverse_"):
                await admin_test_content_service.toggle_question_reverse(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_test_question_edit_sort_"):
                await admin_test_content_service.start_edit_question_sort(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(data.rsplit("_", 1)[1]),
                )
                return
            if data.startswith("admin_test_question_delete_"):
                await admin_test_content_service.delete_question(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_test_question_create_category_"):
                category = data.replace("admin_test_question_create_category_", "", 1)
                await admin_test_content_service.choose_new_question_category(self.client, self.states, chat_id, user_id, category)
                return
            if data.startswith("admin_test_question_create_reverse_"):
                reverse_mode = data.replace("admin_test_question_create_reverse_", "", 1)
                await admin_test_content_service.create_question(self.client, self.states, chat_id, user_id, reverse_mode)
                return
            if data == "admin_secret_question_add":
                await admin_tests_service.start_add_secret_question(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_secret_question_delete_"):
                await admin_tests_service.delete_secret_question(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_edit_test_prompt":
                await admin_tests_service.start_edit_prompt(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_case_studies_page_"):
                await admin_test_content_service.list_case_studies(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_case_study_create":
                await admin_test_content_service.start_create_case_study(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_edit_case_study_"):
                payload = data.replace("admin_edit_case_study_", "", 1)
                case_id_str, page_str = payload.rsplit("_", 1)
                await admin_test_content_service.show_case_study_editor(self.client, chat_id, int(case_id_str), int(page_str))
                return
            if data.startswith("admin_case_study_edit_text_"):
                payload = data.replace("admin_case_study_edit_text_", "", 1)
                case_id_str, page_str = payload.rsplit("_", 1)
                await admin_test_content_service.start_edit_case_study(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    int(case_id_str),
                    int(page_str),
                )
                return
            if data.startswith("admin_case_study_delete_"):
                payload = data.replace("admin_case_study_delete_", "", 1)
                case_id_str, page_str = payload.rsplit("_", 1)
                await admin_test_content_service.delete_case_study(self.client, chat_id, int(case_id_str), int(page_str))
                return
            # ── Client extras ──────────────────────────────────────────────
            if data.startswith("download_history_"):
                await admin_clients_service.download_history_txt(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("run_single_"):
                parts = data.split("_")
                fmt = parts[2]
                anonymize = parts[3] == "yes"
                target_user_id = int(parts[4])
                await admin_clients_service.run_single_export(self.client, chat_id, target_user_id, fmt, anonymize)
                return
            if data.startswith("admin_delete_history_confirmed_"):
                await admin_clients_service.delete_history_confirmed(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_delete_history_"):
                await admin_clients_service.confirm_delete_history(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("client_payment_info_"):
                await admin_clients_service.show_client_payment_info(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_reset_sub_confirmed_"):
                await admin_clients_service.reset_subscription_confirmed(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_reset_sub_"):
                await admin_clients_service.reset_subscription(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_reset_account_confirmed_"):
                await admin_clients_service.reset_account_confirmed(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_reset_account_"):
                await admin_clients_service.reset_account(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("reset_user_promos_"):
                await admin_billing_service.reset_user_promos(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            # ── Payment stats & log ────────────────────────────────────────
            if data == "admin_payment_stats":
                await admin_payments_service.show_payment_stats(self.client, chat_id)
                return
            if data.startswith("admin_plog_"):
                parts = data.replace("admin_plog_", "", 1).split("_", 1)
                await admin_payments_service.show_payment_log(self.client, chat_id, int(parts[0]), parts[1] if len(parts) > 1 else "all")
                return
            # ── AI extras ─────────────────────────────────────────────────
            if data == "admin_ai_toggle_image_generation":
                await admin_ai_service.show_capability_providers(self.client, chat_id, "image_gen")
                return
            if data == "admin_ai_toggle_image_edit":
                await admin_ai_service.show_capability_providers(self.client, chat_id, "image_edit")
                return
            if data == "admin_ai_image_generation_models":
                await admin_ai_service.show_image_generation_models(self.client, chat_id)
                return
            if data.startswith("admin_ai_set_image_gen_model_"):
                payload = data.replace("admin_ai_set_image_gen_model_", "", 1)
                provider, model_name = admin_ai_service._split_provider_model_payload(payload)
                await admin_ai_service.set_image_generation_model(self.client, chat_id, model_name, provider=provider)
                return
            if data == "admin_ai_image_edit_models":
                await admin_ai_service.show_image_edit_models(self.client, chat_id)
                return
            if data.startswith("admin_ai_set_image_edit_model_"):
                payload = data.replace("admin_ai_set_image_edit_model_", "", 1)
                provider, model_name = admin_ai_service._split_provider_model_payload(payload)
                await admin_ai_service.set_image_edit_model(self.client, chat_id, model_name, provider=provider)
                return
            if data == "admin_ai_toggle_fallback":
                await admin_ai_service.toggle_fallback(self.client, chat_id)
                return
            if data == "admin_ai_fallback_models":
                await admin_ai_service.show_fallback_models(self.client, chat_id)
                return
            if data.startswith("admin_ai_set_fallback_provider_"):
                await admin_ai_service.set_fallback_provider(self.client, chat_id, data.replace("admin_ai_set_fallback_provider_", "", 1))
                return
            if data.startswith("admin_ai_save_fallback_"):
                payload = data.replace("admin_ai_save_fallback_", "", 1)
                provider, separator, model_name = payload.partition("_")
                if not separator:
                    await self.client.send_message(chat_id=chat_id, text="Недопустимая модель. Настройки не изменены.")
                    return
                await admin_ai_service.save_fallback_model(self.client, chat_id, provider, model_name)
                return
            if data == "admin_ai_toggle_vision_fallback":
                await admin_ai_service.toggle_vision_fallback(self.client, chat_id)
                return
            if data == "admin_ai_vision_fallback_models":
                await admin_ai_service.show_vision_fallback_models(self.client, chat_id)
                return
            if data.startswith("admin_ai_set_vision_fallback_provider_"):
                await admin_ai_service.set_vision_fallback_provider(self.client, chat_id, data.replace("admin_ai_set_vision_fallback_provider_", "", 1))
                return
            if data.startswith("admin_ai_save_vision_fallback_"):
                payload = data.replace("admin_ai_save_vision_fallback_", "", 1)
                provider, separator, model_name = payload.partition("_")
                if not separator:
                    await self.client.send_message(chat_id=chat_id, text="Недопустимая модель. Настройки не изменены.")
                    return
                await admin_ai_service.save_vision_fallback_model(self.client, chat_id, provider, model_name)
                return
            if data.startswith("admin_ai_set_audio_fallback_provider_"):
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                await admin_ai_service.set_audio_fallback_provider(
                    self.client,
                    chat_id,
                    data.replace("admin_ai_set_audio_fallback_provider_", "", 1),
                )
                return
            if data.startswith("admin_ai_save_audio_fallback_"):
                await admin_ai_service.clear_pending_input_state(self.states, user_id)
                await self.client.answer_callback(callback.callback_id)
                payload = data.replace("admin_ai_save_audio_fallback_", "", 1)
                provider, separator, model_name = payload.partition("_")
                if not separator:
                    await self.client.send_message(chat_id=chat_id, text="Недопустимая модель. Настройки не изменены.")
                    return
                await admin_ai_service.save_audio_fallback_model(self.client, chat_id, provider, model_name)
                return
            if data == "admin_ai_set_kie_threshold":
                await admin_ai_service.start_set_kie_threshold(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_ai_set_kie_field_"):
                await admin_ai_service.start_set_kie_field(self.client, self.states, chat_id, user_id, data.replace("admin_ai_set_kie_field_", "", 1))
                return
            # ── Billing extras ────────────────────────────────────────────
            if data.startswith("admin_plan_toggle_is_trial_"):
                await admin_billing_service.toggle_plan_is_trial(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_upgrade_target_"):
                await admin_billing_service.show_upgrade_target_picker(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_plan_clear_upgrade_"):
                await admin_billing_service.clear_upgrade_target(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            # ── Collections ───────────────────────────────────────────────
            if data.startswith("admin_collections_page_"):
                await admin_collections_service.show_list(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_coll_view_"):
                await admin_collections_service.show_detail(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_coll_create":
                await admin_collections_service.start_create(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_coll_rename_"):
                await admin_collections_service.start_rename(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_coll_delete_"):
                await admin_collections_service.delete(self.client, chat_id, int(data.rsplit("_", 1)[1]))
                return
            if data.startswith("admin_coll_files_"):
                parts = data.split("_")
                # admin_coll_files_{coll_id}_{page}
                await admin_collections_service.show_files(self.client, chat_id, int(parts[3]), int(parts[4]))
                return
            if data.startswith("coll_file_"):
                # coll_file_{action}_{coll_id}_{media_id}_{page}
                parts = data.split("_")
                await admin_collections_service.toggle_file(self.client, chat_id, parts[2], int(parts[3]), int(parts[4]), int(parts[5]))
                return
            # ── Topic media ───────────────────────────────────────────────
            if data.startswith("admin_topic_media_"):
                # admin_topic_media_{topic_id}_{page}
                context = _parse_numeric_callback_payload(data, "admin_topic_media_", 2)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст темы потерян.")
                    return
                topic_id, page = context
                await self.states.clear(user_id)
                await admin_topic_media_service.show_list(self.client, chat_id, topic_id, page)
                return
            if data.startswith("admin_media_view_"):
                context = _parse_numeric_callback_payload(data, "admin_media_view_", 3)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                topic_id, page, media_id = context
                await admin_topic_media_service.show_media_detail(self.client, chat_id, media_id, topic_id, page)
                return
            if data.startswith("admin_media_editname_"):
                context = _parse_numeric_callback_payload(data, "admin_media_editname_", 3)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                topic_id, page, media_id = context
                await admin_topic_media_service.start_edit_name(self.client, self.states, chat_id, user_id, media_id, topic_id, page)
                return
            if data.startswith("admin_media_editcat_"):
                context = _parse_numeric_callback_payload(data, "admin_media_editcat_", 3)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                topic_id, page, media_id = context
                await admin_topic_media_service.start_edit_category(self.client, self.states, chat_id, user_id, media_id, topic_id, page)
                return
            if data.startswith("admin_media_clear_desc_"):
                context = _parse_numeric_callback_payload(data, "admin_media_clear_desc_", 3)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                await admin_topic_media_service.clear_description(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("admin_media_editdesc_"):
                context = _parse_numeric_callback_payload(data, "admin_media_editdesc_", 3)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                topic_id, page, media_id = context
                await admin_topic_media_service.start_edit_description(self.client, self.states, chat_id, user_id, media_id, topic_id, page)
                return
            if data.startswith("admin_media_editfile_"):
                context = _parse_numeric_callback_payload(data, "admin_media_editfile_", 3)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                topic_id, page, media_id = context
                await admin_topic_media_service.start_edit_file(self.client, self.states, chat_id, user_id, media_id, topic_id, page)
                return
            if data.startswith("admin_media_add_collection_"):
                context = _parse_numeric_callback_payload(data, "admin_media_add_collection_", 3)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                topic_id, page, collection_id = context
                await admin_topic_media_service.start_add_media(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    topic_id,
                    page,
                    collection_id,
                )
                return
            if data == "admin_media_add_skip_description":
                await admin_topic_media_service.save_add_description(
                    self.client,
                    self.states,
                    chat_id,
                    user_id,
                    "",
                )
                return
            if data.startswith("admin_media_add_"):
                context = _parse_numeric_callback_payload(data, "admin_media_add_", 2)
                if context is None:
                    context = _parse_numeric_callback_payload(data, "admin_media_add_", 1)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                topic_id = context[0]
                page = context[1] if len(context) == 2 else 0
                await admin_topic_media_service.start_add_media(self.client, self.states, chat_id, user_id, topic_id, page)
                return
            if data.startswith("admin_media_delete_"):
                context = _parse_numeric_callback_payload(data, "admin_media_delete_", 3)
                if context is None:
                    await self.client.answer_callback(callback.callback_id, notification="Контекст медиатеки потерян.")
                    return
                topic_id, page, media_id = context
                await admin_topic_media_service.delete_media(self.client, chat_id, media_id, topic_id, page)
                return
            # ── Export with date filters ───────────────────────────────────
            if data == "admin_export_date_filter":
                await admin_export_service.show_date_filter_menu(self.client, self.states, chat_id, user_id)
                return
            if data == "admin_export_date_all":
                await admin_export_service.set_date_preset(self.client, self.states, chat_id, user_id, 0)
                return
            if data.startswith("admin_export_date_preset_"):
                await admin_export_service.set_date_preset(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "admin_export_date_manual":
                await admin_export_service.start_date_manual_from(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("export_date_preset_"):
                await admin_export_service.set_date_preset(self.client, self.states, chat_id, user_id, int(data.rsplit("_", 1)[1]))
                return
            if data == "export_date_manual":
                await admin_export_service.start_date_manual_from(self.client, self.states, chat_id, user_id)
                return
            if data.startswith("run_export_"):
                parts = data.split("_")
                fmt = parts[2]
                anonymize = parts[3] == "yes" if len(parts) > 3 else False
                await admin_export_service.run_mass_export(self.client, self.states, chat_id, user_id, fmt, anonymize)
                return
        await self.client.answer_callback(callback.callback_id, notification="Команда пока не реализована в MAX-версии")


async def webhook_handler(request: web.Request) -> web.Response:
    settings = request.app["settings"]
    if settings.webhook_secret:
        if request.headers.get("X-Max-Bot-Api-Secret") != settings.webhook_secret:
            max_log.error("Rejected MAX webhook due to invalid secret remote=%s path=%s", request.remote, request.path)
            return web.Response(status=403, text="forbidden")
    try:
        update = await request.json()
    except Exception:
        max_log.exception("Failed to decode MAX webhook JSON remote=%s path=%s", request.remote, request.path)
        return web.Response(status=400, text="invalid json")
    _spawn_update_task(request.app, update)
    return web.Response(text="ok")


async def polling_loop(bot_app: MaxBotApplication, client: MaxApiClient, background_tasks: set[asyncio.Task[None]]) -> None:
    settings = get_settings()
    marker: int | None = None
    while True:
        try:
            data = await client.get_updates(marker, settings.polling_timeout, settings.polling_limit, settings.update_types)
            for update in data.get("updates", []):
                task = asyncio.create_task(bot_app.handle_update(update))
                _track_task(background_tasks, task)
            marker = data.get("marker", marker)
        except Exception:
            max_log.exception("MAX polling error marker=%s", marker)
            await asyncio.sleep(3)


def build_max_global_commands(
    *,
    topics_enabled: bool = True,
    subscriptions_enabled: bool = True,
    referral_enabled: bool = False,
) -> list[dict[str, str]]:
    commands = [
        {"name": "start", "description": "Запустить / Перезапустить бота"},
        {"name": "help", "description": "Помощь"},
    ]
    if topics_enabled:
        commands.append({"name": "topics", "description": "Выбрать тему"})
    commands.append({"name": "new_dialogue", "description": "Новый диалог"})
    commands.append({"name": "settings", "description": "Настройки"})
    if subscriptions_enabled:
        commands.append({"name": "subscription", "description": "Подписка"})
    if referral_enabled:
        commands.append({"name": "ref", "description": "🤝 Пригласить друзей"})
    return commands


async def create_web_app() -> web.Application:
    settings = get_settings()
    validate_webhook_runtime_settings(settings)
    if not settings.max_token:
        raise RuntimeError("MAX_BOT_TOKEN не задан в переменных окружения.")

    # Mandatory fail-closed startup validation: verify routing, database and companion bot identity
    from notification_routing import (
        detect_current_instance,
        validate_process_notification_configuration_async,
        ConfigurationError,
    )
    is_test_env = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    skip_requested = os.environ.get("SKIP_LIVE_BOT_VERIFICATION") == "1"
    if skip_requested and not is_test_env:
        log.warning("[Security] SKIP_LIVE_BOT_VERIFICATION is forbidden outside test environments. Enforcing live verification.")
        verify_live_flag = True
    else:
        verify_live_flag = not (skip_requested and is_test_env)

    await validate_process_notification_configuration_async(fail_closed=True, verify_live=verify_live_flag)

    current_inst = detect_current_instance()
    if not current_inst:
        raise ConfigurationError("Cannot start MAX bot: BOT_INSTANCE_ID is missing or not registered")

    await init_db()
    await init_storage()

    client = MaxApiClient(settings.max_token, settings.max_api_base)
    await client.__aenter__()

    # Live verification of MAX bot identity via client.get_me() with 3 retries
    if verify_live_flag:
        max_me = None
        max_err = None
        for attempt in range(1, 4):
            try:
                max_me = await client.get_me()
                max_err = None
                break
            except Exception as exc:
                max_err = exc
                if attempt < 3:
                    await asyncio.sleep(0.5 * attempt)
        if max_err is not None or not max_me:
            raise ConfigurationError(f"Live MAX bot identity verification failed after 3 attempts: {max_err}")

        # Mandatory user_id check
        raw_user_id = max_me.get("user_id")
        if raw_user_id is None:
            raise ConfigurationError(
                f"Live MAX bot identity verification failed: missing mandatory user_id in get_me response for {current_inst.get('pm2_name')}"
            )
        try:
            actual_id = int(raw_user_id)
        except (ValueError, TypeError):
            raise ConfigurationError(
                f"Live MAX bot identity verification failed: invalid user_id {raw_user_id!r} in get_me response for {current_inst.get('pm2_name')}"
            )

        expected_platform_id = current_inst.get("platform_id")
        if not expected_platform_id or actual_id != expected_platform_id:
            raise ConfigurationError(
                f"MAX bot ID mismatch: API returned user_id {actual_id}, expected {expected_platform_id} for {current_inst.get('pm2_name')}"
            )

        # Mandatory is_bot check
        if not max_me.get("is_bot"):
            raise ConfigurationError(
                f"MAX identity verification failed: is_bot is not True in get_me response for {current_inst.get('pm2_name')}"
            )

        # Verify username when present (do NOT use deprecated 'name' field for identity confirmation)
        expected_user = current_inst.get("username", "").lstrip("@").lower()
        actual_user = (max_me.get("username") or "").lstrip("@").lower()
        if expected_user and actual_user and actual_user != expected_user:
            raise ConfigurationError(
                f"MAX bot username mismatch: API returned @{actual_user}, expected @{expected_user} for {current_inst.get('pm2_name')}"
            )
        client.bot_name = actual_user or current_inst.get("username")
    else:
        if settings.bot_name:
            client.bot_name = settings.bot_name
        else:
            try:
                me = await client.get_me()
                client.bot_name = (me.get("username") or "").strip().lstrip("@") or None
            except Exception:
                max_log.exception("Failed to load MAX bot name for deep links")
    # Load flags from database
    referral_enabled = False
    topics_enabled = True
    subscriptions_enabled = True

    try:
        async with async_session_maker() as session:
            sub_config = await session.get(SubscriptionConfig, 1)
            if sub_config:
                referral_enabled = bool(sub_config.referral_enabled)
                topics_enabled = bool(sub_config.topics_enabled)
                subscriptions_enabled = bool(sub_config.subscriptions_enabled)
    except Exception:
        max_log.exception("Failed to load SubscriptionConfig on startup to set commands")

    commands = build_max_global_commands(
        topics_enabled=topics_enabled,
        subscriptions_enabled=subscriptions_enabled,
        referral_enabled=referral_enabled,
    )

    try:
        await client.set_commands(commands)
    except Exception:
        max_log.exception("Failed to set MAX commands; continuing startup")
    bot_app = MaxBotApplication(client)
    background_tasks: set[asyncio.Task[None]] = set()
    bot_app.background_tasks = background_tasks

    if settings.webhook_base_url and not settings.use_polling:
        webhook_url = f"{settings.webhook_base_url}{settings.webhook_path}"
        await client.set_webhook(webhook_url, settings.webhook_secret or None, settings.update_types)
        max_log.info("MAX webhook configured url=%s", webhook_url)

    app = web.Application()
    app["settings"] = settings
    app["max_client"] = client
    app["bot_app"] = bot_app
    app["background_tasks"] = background_tasks
    app.router.add_post(settings.webhook_path, webhook_handler)

    async def _cert_recovery_loop() -> None:
        while True:
            try:
                await bot_app.process_pending_certificate_continuations()
            except asyncio.CancelledError:
                raise
            except Exception:
                max_log.exception("MAX certificate continuation recovery loop iteration failed")
            await asyncio.sleep(30)

    async def on_startup(app: web.Application) -> None:
        common.reopen_message_cleanups()
        try:
            await bot_app.process_pending_certificate_continuations(grace_seconds=0.0, startup=True)
        except Exception:
            max_log.exception("MAX initial startup pending operations recovery failed")
        app["cert_recovery_task"] = asyncio.create_task(_cert_recovery_loop())
        if settings.use_polling:
            app["polling_task"] = asyncio.create_task(polling_loop(bot_app, client, background_tasks))
            max_log.info("MAX polling started")
        else:
            max_log.info("MAX webhook app started path=%s", settings.webhook_path)

    async def on_shutdown(app: web.Application) -> None:
        common.begin_message_cleanup_shutdown()
        polling_task = app.get("polling_task")
        cert_recovery_task = app.get("cert_recovery_task")
        background_tasks: set[asyncio.Task[None]] = app.get("background_tasks", set())
        tasks_to_cancel: list[asyncio.Task[Any]] = []
        if polling_task:
            tasks_to_cancel.append(polling_task)
        if cert_recovery_task:
            tasks_to_cancel.append(cert_recovery_task)
        if background_tasks:
            tasks_to_cancel.extend(list(background_tasks))
        for pending_task in tasks_to_cancel:
            pending_task.cancel()
        if tasks_to_cancel:
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
        # Cancel any follow-up background tasks spawned during polling_task unwind before closing client.
        if background_tasks:
            remaining_tasks = list(background_tasks)
            for bg_task in remaining_tasks:
                bg_task.cancel()
            await asyncio.gather(*remaining_tasks, return_exceptions=True)
        await common.cancel_pending_message_cleanups(close=True)
        await client.__aexit__(None, None, None)
        max_log.info("MAX application shutdown completed")

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    return app


def main() -> None:
    settings = get_settings()
    web.run_app(create_web_app(), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
