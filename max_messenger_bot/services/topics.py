from __future__ import annotations

from dataclasses import dataclass
import html
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from ..api import MaxApiClient
from ..keyboards import callback_button, inline_keyboard, main_menu_row, topics_keyboard
from ..legacy import AIConfig, Topic, User, async_session_maker
from ..storage import StateStore
from event_service import run_user_transaction
from memory_mode import apply_memory_mode_topic_switch, normalize_memory_mode
from response_buttons import AutoNavigationChain
from result_history import record_topic_welcome_shown, resolve_topic_entry_state
from system_events import AITurnScopeSnapshot, ScopeVerificationError, is_ai_turn_scope_current
from topic_navigation_recovery import supersede_active_navigations_in_session


def is_max_topic_accessible(topic: Topic | None, user: User | None) -> bool:
    return bool(
        user
        and topic
        and topic.name
        and str(topic.name).strip()
        and topic.is_active
        and (not topic.admin_only or user.is_admin)
    )


@dataclass(frozen=True)
class MaxTopicSwitchResult:
    status: str  # "switched", "already_current", "inaccessible"
    topic: Topic | None = None
    restored: bool = False
    memory_mode: str = "reset"
    welcome_shown: bool = False
    dialogue_id: int = 1
    topic_id: int | None = None
    navigation_message_id: int | None = None
    synthetic_text: str | None = None


async def perform_max_topic_switch_in_session(
    session,
    user: User | None,
    topic_id: int,
) -> MaxTopicSwitchResult:
    """Execute canonical MAX DB topic switch inside an active session without committing."""
    topic = await session.get(Topic, topic_id)
    config = await session.get(AIConfig, 1)
    if not is_max_topic_accessible(topic, user):
        return MaxTopicSwitchResult("inaccessible", topic=topic, topic_id=topic_id)
    assert user is not None and topic is not None
    if user.current_topic_id == topic_id:
        return MaxTopicSwitchResult(
            "already_current",
            topic=topic,
            dialogue_id=user.current_dialogue_id,
            topic_id=topic_id,
        )

    current_memory_mode = normalize_memory_mode(config)
    restored = await apply_memory_mode_topic_switch(session, user, topic_id, current_memory_mode)
    user.current_topic_id = topic_id
    dialogue_id = user.current_dialogue_id
    welcome_shown = await resolve_topic_entry_state(session, user.id, dialogue_id, topic_id)

    from system_events import (
        build_topic_auto_start_system_message,
        build_topic_resume_system_message,
        record_navigation_system_event,
    )

    synthetic_text = (
        build_topic_resume_system_message(topic.name)
        if welcome_shown
        else build_topic_auto_start_system_message(topic.name)
    )
    nav_msg = await record_navigation_system_event(
        session,
        user_id=user.id,
        dialogue_id=dialogue_id,
        topic_id=topic_id,
        text=synthetic_text,
    )
    return MaxTopicSwitchResult(
        "switched",
        topic=topic,
        restored=restored,
        memory_mode=current_memory_mode,
        welcome_shown=welcome_shown,
        dialogue_id=dialogue_id,
        topic_id=topic_id,
        navigation_message_id=nav_msg.id,
        synthetic_text=synthetic_text,
    )


async def transition_max_user_to_main_in_session(
    session,
    user: User,
) -> tuple[int, int, str]:
    """Shared canonical DB state transition to the main dialogue (used by reset_topic, SWITCH_TOPIC: MAIN, and /start)."""
    config = await session.get(AIConfig, 1)
    current_memory_mode = normalize_memory_mode(config)
    await apply_memory_mode_topic_switch(session, user, 0, current_memory_mode)
    user.current_topic_id = None
    dialogue_id = user.current_dialogue_id
    from system_events import build_main_dialogue_resume_system_message, record_navigation_system_event

    synthetic_text = build_main_dialogue_resume_system_message()
    nav_msg = await record_navigation_system_event(
        session,
        user_id=user.id,
        dialogue_id=dialogue_id,
        topic_id=None,
        text=synthetic_text,
    )
    return dialogue_id, nav_msg.id, synthetic_text


async def _is_max_manual_entry_epoch_current(
    user_id: int,
    expected_dialogue_id: int,
    expected_topic_id: int | None,
    navigation_message_id: int | None,
) -> bool:
    """Fenced check under ``run_user_transaction`` that no newer navigation superseded a manual MAX entry."""
    async def _check(session, user: User) -> bool:
        if navigation_message_id is None:
            return (
                user.current_dialogue_id == expected_dialogue_id
                and user.current_topic_id == expected_topic_id
            )
        snap = AITurnScopeSnapshot(
            dialogue_id=int(expected_dialogue_id),
            topic_id=int(expected_topic_id) if expected_topic_id is not None else None,
            last_system_event_id=int(navigation_message_id),
        )
        return await is_ai_turn_scope_current(session, user_id, snap, user=user)

    try:
        return await run_user_transaction(async_session_maker, user_id, _check)
    except (ValueError, ScopeVerificationError):
        return False


async def complete_max_topic_entry(
    client: MaxApiClient,
    chat_id: int | None,
    user_id: int,
    switch_res: MaxTopicSwitchResult,
    states: StateStore | None = None,
    *,
    initiated_by_ai: bool = False,
    auto_nav_chain: AutoNavigationChain | None = None,
) -> None:
    """Complete canonical MAX entry into a switched topic (welcome, gates, optional hidden kickoff)."""
    if switch_res.status == "inaccessible":
        if not initiated_by_ai and chat_id is not None:
            await client.send_message(chat_id=chat_id, text="Тема недоступна.")
        return

    if switch_res.status == "already_current":
        if not initiated_by_ai and chat_id is not None and switch_res.topic is not None:
            escaped_topic_name = html.escape(switch_res.topic.name)
            await client.send_message(
                chat_id=chat_id,
                text=(
                    f"Вы уже находитесь в теме «{escaped_topic_name}».\n\n"
                    "Продолжайте диалог — просто напишите ваш вопрос или сообщение.\n\n"
                    "Если хотите начать эту тему заново, начните новый диалог."
                ),
            )
        return

    topic = switch_res.topic
    topic_id = switch_res.topic_id
    if topic is None or topic_id is None:
        return
    dialogue_id = switch_res.dialogue_id
    navigation_message_id = switch_res.navigation_message_id
    synthetic_text = switch_res.synthetic_text or ""
    current_memory_mode = switch_res.memory_mode
    restored = switch_res.restored
    chain_resume = auto_nav_chain.to_resume_dict() if auto_nav_chain is not None else {}

    async def _entry_is_current() -> bool:
        return await _is_max_manual_entry_epoch_current(
            user_id,
            dialogue_id,
            topic_id,
            navigation_message_id,
        )

    if not await _entry_is_current():
        return

    from ..identity import raw_max_user_id

    send_target: dict = {"chat_id": chat_id} if chat_id is not None else {"user_id": raw_max_user_id(user_id)}

    if not switch_res.welcome_shown:
        from ..formatting import translate_telegram_links_to_max

        if topic.start_message:
            text = translate_telegram_links_to_max(topic.start_message)
        elif current_memory_mode == "global":
            text = f"✅ Переключились на тему: <b>{html.escape(topic.name)}</b>.\n\nТекущий диалог продолжается. Память сохранена."
        elif restored:
            text = f"✅ Продолжаем тему: <b>{html.escape(topic.name)}</b>."
        else:
            text = f"✅ Переключились на тему: <b>{html.escape(topic.name)}</b>.\n\nПамять диалога очищена."

        auto_start = getattr(topic, "auto_start_dialogue", False)
        if auto_start:
            attachments = inline_keyboard([main_menu_row()])
        else:
            attachments = inline_keyboard([[
                callback_button("💬 Начать диалог", "topic_start_dialogue"),
            ], main_menu_row()])

        if not await _entry_is_current():
            return
        await client.send_message(
            text=text,
            attachments=attachments,
            **send_target,
        )

        if not await _entry_is_current():
            return
        async with async_session_maker() as s_mark:
            await record_topic_welcome_shown(s_mark, user_id, dialogue_id, topic_id)
            await s_mark.commit()

        if auto_start:
            from . import common

            async with async_session_maker() as session:
                fresh_user = await session.get(User, user_id, options=[selectinload(User.subscription)])

            resume_payload = {
                "pending_auto_start_topic_id": topic_id,
                "pending_auto_start_dialogue_id": dialogue_id,
                "pending_auto_start_kind": "first_entry",
                "pending_auto_start_message_id": navigation_message_id,
                **chain_resume,
            }
            if fresh_user and not fresh_user.name:
                if states is not None and chat_id is not None and await _entry_is_current():
                    await common.begin_onboarding(
                        client,
                        states,
                        chat_id,
                        user_id,
                        resume_data=resume_payload,
                    )
                return

            if fresh_user and states is not None and chat_id is not None:
                if not await _entry_is_current():
                    return
                if await common.maybe_require_disclaimer(
                    client,
                    states,
                    chat_id,
                    fresh_user,
                    resume_data=resume_payload,
                ):
                    return

            if not await _entry_is_current():
                return
            if fresh_user and chat_id is not None and not await common.ensure_access_before_chat(client, chat_id, fresh_user):
                return

            if not await _entry_is_current():
                return
            await common.run_hidden_ai_kickoff(
                client,
                chat_id,
                user_id,
                synthetic_text,
                expected_dialogue_id=dialogue_id,
                expected_topic_id=topic_id,
                states=states,
                exclude_message_id=navigation_message_id,
                auto_nav_chain=auto_nav_chain,
            )
    else:
        from . import common

        async with async_session_maker() as session:
            fresh_user = await session.get(User, user_id, options=[selectinload(User.subscription)])

        resume_payload = {
            "pending_auto_start_topic_id": topic_id,
            "pending_auto_start_dialogue_id": dialogue_id,
            "pending_auto_start_kind": "resume",
            "pending_auto_start_message_id": navigation_message_id,
            **chain_resume,
        }
        if fresh_user and not fresh_user.name:
            if states is not None and chat_id is not None and await _entry_is_current():
                await common.begin_onboarding(
                    client,
                    states,
                    chat_id,
                    user_id,
                    resume_data=resume_payload,
                )
            return

        if fresh_user and states is not None and chat_id is not None:
            if not await _entry_is_current():
                return
            if await common.maybe_require_disclaimer(
                client,
                states,
                chat_id,
                fresh_user,
                resume_data=resume_payload,
            ):
                return

        if not await _entry_is_current():
            return
        if fresh_user and chat_id is not None and not await common.ensure_access_before_chat(client, chat_id, fresh_user):
            return

        if not await _entry_is_current():
            return
        await client.send_message(
            text=f"✅ Продолжаем тему: <b>{html.escape(topic.name)}</b>.",
            **send_target,
        )

        if not await _entry_is_current():
            return
        await common.run_hidden_ai_kickoff(
            client,
            chat_id,
            user_id,
            synthetic_text,
            expected_dialogue_id=dialogue_id,
            expected_topic_id=topic_id,
            states=states,
            exclude_message_id=navigation_message_id,
            auto_nav_chain=auto_nav_chain,
        )


async def complete_max_main_continuation(
    client: MaxApiClient,
    chat_id: int | None,
    user_id: int,
    dialogue_id: int,
    navigation_message_id: int | None,
    synthetic_text: str,
    states: StateStore | None = None,
    *,
    auto_nav_chain: AutoNavigationChain | None = None,
) -> None:
    """Complete canonical MAX return-to-main continuation (notice, gates, hidden kickoff)."""
    from ..identity import raw_max_user_id

    async def _entry_is_current() -> bool:
        return await _is_max_manual_entry_epoch_current(
            user_id,
            dialogue_id,
            None,
            navigation_message_id,
        )

    if not await _entry_is_current():
        return

    send_target: dict = {"chat_id": chat_id} if chat_id is not None else {"user_id": raw_max_user_id(user_id)}
    chain_resume = auto_nav_chain.to_resume_dict() if auto_nav_chain is not None else {}

    await client.send_message(
        text="✅ Мы вернулись в основной диалог.",
        attachments=inline_keyboard([main_menu_row()]),
        **send_target,
    )

    from . import common

    async with async_session_maker() as session:
        fresh_user = await session.get(User, user_id, options=[selectinload(User.subscription)])

    resume_payload = {
        "pending_auto_start_topic_id": None,
        "pending_auto_start_dialogue_id": dialogue_id,
        "pending_auto_start_kind": "main_resume",
        "pending_auto_start_message_id": navigation_message_id,
        **chain_resume,
    }
    if fresh_user and not fresh_user.name:
        if states is not None and chat_id is not None and await _entry_is_current():
            await common.begin_onboarding(
                client,
                states,
                chat_id,
                user_id,
                resume_data=resume_payload,
            )
        return

    if fresh_user and states is not None and chat_id is not None:
        if not await _entry_is_current():
            return
        if await common.maybe_require_disclaimer(
            client,
            states,
            chat_id,
            fresh_user,
            resume_data=resume_payload,
        ):
            return

    if not await _entry_is_current():
        return
    if fresh_user and chat_id is not None and not await common.ensure_access_before_chat(client, chat_id, fresh_user):
        return

    if not await _entry_is_current():
        return
    await common.run_hidden_ai_kickoff(
        client,
        chat_id,
        user_id,
        synthetic_text,
        expected_dialogue_id=dialogue_id,
        expected_topic_id=None,
        states=states,
        exclude_message_id=navigation_message_id,
        auto_nav_chain=auto_nav_chain,
    )


async def show_topics(client: MaxApiClient, chat_id: int, user_id: int) -> None:
    async with async_session_maker() as session:
        user = await session.get(User, user_id, options=[selectinload(User.current_topic)])
        is_admin_user = bool(user and user.is_admin)
        query = select(Topic).where(Topic.is_active == True, Topic.show_in_list == True)
        if not is_admin_user:
            query = query.where(Topic.admin_only == False)
        topics = (await session.execute(query.order_by(Topic.sort_order.asc(), Topic.id.asc()))).scalars().all()
        current_topic_id = user.current_topic_id if user else None
        current_status = "в <b>Основном диалоге</b>"
        if user and user.current_topic:
            current_status = f"в диалоге: <b>{html.escape(user.current_topic.name)}</b>"

    if not topics:
        await client.send_message(chat_id=chat_id, text="Сейчас нет доступных тем.")
        return

    text = (
        f"Вы находитесь {current_status}.\n"
        "Выберите тему для диалога."
    )
    await client.send_message(chat_id=chat_id, text=text, attachments=topics_keyboard(topics, current_topic_id))


async def select_topic(client: MaxApiClient, chat_id: int, user_id: int, topic_id: int, states: StateStore | None = None) -> None:
    async def _tx(session, user: User) -> MaxTopicSwitchResult:
        res = await perform_max_topic_switch_in_session(session, user, topic_id)
        if res.status == "switched":
            await supersede_active_navigations_in_session(
                session,
                user_id,
                reason="max_manual_select_topic",
            )
        return res

    try:
        switch_res = await run_user_transaction(async_session_maker, user_id, _tx)
    except ValueError:
        async with async_session_maker() as session:
            user = await session.get(User, user_id)
            switch_res = await perform_max_topic_switch_in_session(session, user, topic_id)

    await complete_max_topic_entry(
        client,
        chat_id,
        user_id,
        switch_res,
        states=states,
        initiated_by_ai=False,
    )


async def reset_topic(client: MaxApiClient, chat_id: int, user_id: int, states: StateStore | None = None) -> None:
    async def _reset_tx(session, user: User) -> tuple[int | None, int | None, str]:
        if user.current_topic_id is None:
            return None, None, ""
        await supersede_active_navigations_in_session(
            session,
            user_id,
            reason="max_manual_reset_topic",
        )
        return await transition_max_user_to_main_in_session(session, user)

    try:
        dialogue_id, navigation_message_id, synthetic_text = await run_user_transaction(
            async_session_maker,
            user_id,
            _reset_tx,
        )
    except ValueError:
        return
    if dialogue_id is None:
        return

    await complete_max_main_continuation(
        client,
        chat_id,
        user_id,
        dialogue_id,
        navigation_message_id,
        synthetic_text,
        states=states,
    )
