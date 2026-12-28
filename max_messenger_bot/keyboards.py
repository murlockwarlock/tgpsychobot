from __future__ import annotations

from datetime import date
from typing import Collection, Iterable

from sqlalchemy import select
from ai_log_export import (
    AI_LOGS_DATE_CANCEL_CALLBACK,
    AI_LOGS_DATE_RESET_CALLBACK,
    VALID_PRESET_PERIODS,
    build_ai_log_detail_callback,
    build_ai_logs_date_prompt_callback,
    build_ai_logs_export_callback,
    build_ai_logs_export_selected_callback,
    build_ai_logs_list_callback,
    build_ai_logs_select_clear_callback,
    build_ai_logs_select_enter_callback,
    build_ai_logs_select_exit_callback,
    build_ai_logs_select_page_callback,
    build_ai_logs_toggle_callback,
    format_period_short_label,
)
from response_buttons import ResponseButton, build_action_callback_data

from .legacy import Content, SubscriptionConfig, SubscriptionPlan, TestConfig, Topic, async_session_maker
from .identity import max_client_list_label
from .time_utils import format_msk
from provider_models import (
    PERPLEXITY_MODES,
    PERPLEXITY_MODE_INFO,
    PROVIDER_OPENROUTER,
    get_openrouter_model_spec,
    get_perplexity_model_label,
)


def callback_button(text: str, payload: str) -> dict:
    return {"type": "callback", "text": text, "payload": payload}


def message_button(text: str, message: str | None = None) -> dict:
    return {"type": "message", "text": text, "message": message or text}


def link_button(text: str, url: str) -> dict:
    return {"type": "link", "text": text, "url": url}


def inline_keyboard(rows: list[list[dict]]) -> list[dict]:
    return [{"type": "inline_keyboard", "payload": {"buttons": rows}}]


def response_buttons_keyboard(
    rows: list[list[ResponseButton]],
    *,
    include_main_menu: bool = False,
) -> list[dict]:
    if not rows:
        return inline_keyboard([main_menu_row()]) if include_main_menu else []
    action_counts: dict[str, int] = {}
    for row in rows:
        for button in row:
            if button.kind == "action":
                action_counts[button.value] = action_counts.get(button.value, 0) + 1

    converted_rows: list[list[dict]] = []
    action_button_index = 0
    for row in rows:
        converted = []
        for button in row:
            if button.kind == "url":
                converted.append(link_button(button.text, button.value))
            else:
                payload = build_action_callback_data(
                    button.value,
                    action_button_index if action_counts[button.value] > 1 else None,
                )
                converted.append(callback_button(button.text, payload))
                action_button_index += 1
        if converted:
            converted_rows.append(converted)
    if include_main_menu:
        converted_rows.append(main_menu_row())
    return inline_keyboard(converted_rows) if converted_rows else []


def main_menu_row(text: str = "⬅️ В меню") -> list[dict]:
    return [callback_button(text, "main_menu")]


async def build_main_menu(user_id: int | None = None) -> list[dict]:
    async with async_session_maker() as session:
        content_items = (
            await session.execute(
                select(Content)
                .where(
                    Content.is_visible == True,
                    Content.button_title != None,
                    Content.key.not_in(["disclaimer", "test_results", "test_intro", "secret_test_outro", "test_button"]),
                )
                .order_by(Content.sort_order.asc())
            )
        ).scalars().all()
        topics = (
            await session.execute(
                select(Topic)
                .where(Topic.is_active == True, Topic.show_in_main_menu == True)
                .order_by(Topic.sort_order.asc(), Topic.id.asc())
            )
        ).scalars().all()
        sub_config = await session.get(SubscriptionConfig, 1)
        test_config = await session.get(TestConfig, 1)

    topics_btn_name = sub_config.topics_btn_name if sub_config else "📚 Темы диалога"
    referral_btn_name = sub_config.referral_btn_name if sub_config else "👥 Пригласить друзей"
    rows: list[list[dict]] = []

    if sub_config and sub_config.topics_enabled and sub_config.topics_btn_on_top:
        rows.append([message_button(topics_btn_name)])

    for index in range(0, len(content_items), 2):
        rows.append([message_button(item.button_title) for item in content_items[index:index + 2] if item.button_title])

    topics = [topic for topic in topics if topic.name]
    for index in range(0, len(topics), 2):
        rows.append([message_button(item.name) for item in topics[index:index + 2]])

    is_user_admin = False
    if user_id is not None:
        from .services.common import is_admin
        is_user_admin = await is_admin(user_id)

    static_row: list[dict] = []
    if test_config and (test_config.is_enabled or is_user_admin):
        static_row.append(message_button("📝 Пройти тест"))
    if not sub_config or sub_config.subscriptions_enabled:
        static_row.append(message_button("⭐️ Подписка"))
    if static_row:
        rows.append(static_row)

    if sub_config and sub_config.referral_enabled:
        rows.append([message_button(referral_btn_name)])

    if not sub_config or sub_config.topics_enabled:
        if not sub_config or not sub_config.topics_btn_on_top:
            rows.append([message_button(topics_btn_name)])

    bottom_row = [message_button("⚙️ Настройки"), message_button("🗑️ Сбросить диалог")]
    rows.append(bottom_row)
    rows.append([message_button("💬 Начать/продолжить диалог")])
    return inline_keyboard(rows)


def admin_panel_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("📊 Статистика", "admin_stats"), callback_button("👥 Клиенты", "admin_clients")],
            [callback_button("🧩 Тест", "admin_test_menu"), callback_button("🤖 ИИ", "admin_ai_settings")],
            [callback_button("⭐️ Подписки", "admin_subscriptions"), callback_button("💬 Темы", "admin_topics")],
            [callback_button("📚 База знаний", "admin_kb"), callback_button("✏️ Контент", "admin_content")],
            [callback_button("👮 Админы", "admin_manage_admins"), callback_button("👫 Рефералы", "admin_referral_menu")],
            [callback_button("✉️ Рассылки", "admin_mailing_menu"), callback_button("🎨 Коллекции", "admin_collections_page_0")],
            [callback_button("💬 Догоняющие сообщения", "admin_followups"), callback_button("📅 Мероприятия", "admin_events")],
            [callback_button("⚙️ Общие настройки", "admin_general_settings")],
        ]
    )


def settings_keyboard(user) -> list[dict]:
    response_length = getattr(user, "response_length", "normal") or "normal"
    length_label = "📏 Длина: Краткий ✅" if response_length == "short" else "📏 Длина: Обычный ✅"
    return inline_keyboard(
        [
            [callback_button("✏️ Имя", "settings_change_name")],
            [callback_button("👤 Пол", "settings_change_gender")],
            [callback_button("🔢 Возраст", "settings_change_age")],
            [callback_button(length_label, "settings_change_length")],
            main_menu_row(),
        ]
    )


def gender_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("👨 Мужской", "gender_male"), callback_button("👩 Женский", "gender_female")],
        ]
    )


def response_length_keyboard(current_length: str) -> list[dict]:
    short_label = "📝 Краткий ✅" if current_length == "short" else "📝 Краткий"
    normal_label = "📄 Обычный ✅" if current_length == "normal" else "📄 Обычный"
    return inline_keyboard(
        [
            [callback_button(short_label, "response_length_short"), callback_button(normal_label, "response_length_normal")],
            [callback_button("⬅️ Назад", "settings_back")],
        ]
    )


def disclaimer_keyboard() -> list[dict]:
    return inline_keyboard([[callback_button("✅ Я понимаю и принимаю", "disclaimer_accepted")]])


def topics_keyboard(topics: Iterable, current_topic_id: int | None) -> list[dict]:
    rows: list[list[dict]] = []
    for topic in topics:
        if not topic.name:
            continue
        text = f"✅ {topic.name}" if topic.id == current_topic_id else topic.name
        rows.append([callback_button(text, f"select_topic_{topic.id}")])
    rows.append([callback_button("🏠 Перейти в основной диалог", "reset_topic")])
    rows.append(main_menu_row())
    return inline_keyboard(rows)


def subscription_keyboard(
    sub_info: dict | None,
    referral_enabled: bool,
    referral_btn_name: str,
    tg_user_id: int | None = None,
) -> list[dict]:
    rows = [[callback_button("💳 Оформить/Сменить тариф", "sub_select_plan")]]
    if sub_info and sub_info.get("allow_auto_renewal", True):
        callback_data = "sub_disable_renewal" if sub_info.get("auto_renewal") else "sub_enable_renewal"
        text = "❌ Отменить автопродление" if sub_info.get("auto_renewal") else "✅ Включить автопродление"
        rows.append([callback_button(text, callback_data)])
    rows.append([callback_button("🎁 Ввести промокод", "sub_enter_promo")])
    if tg_user_id is None:
        rows.append([callback_button("🔗 Привязать TG аккаунт", "link_tg_start")])
    if referral_enabled:
        rows.append([callback_button(referral_btn_name, "referral_sub_info")])
    rows.append(main_menu_row())
    return inline_keyboard(rows)


def retry_subscription_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("💳 Списать сейчас", "sub_retry_now")],
            [callback_button("❌ Отменить автопродление", "sub_disable_renewal")],
            [callback_button("🔄 Оформить заново", "sub_cancel_retry")],
            [callback_button("🎁 Ввести промокод", "sub_enter_promo")],
            main_menu_row(),
        ]
    )


def plans_keyboard(plans: Iterable[SubscriptionPlan], discount_percent: int, user_promos: list) -> list[dict]:
    rows: list[list[dict]] = []
    for plan in plans:
        if not plan.name:
            continue
        price = plan.price
        plan_discount = discount_percent
        specific = next(
            (
                promo
                for promo in user_promos
                if not promo.applies_to_all_plans and any(item.id == plan.id for item in promo.applicable_plans)
            ),
            None,
        )
        if specific:
            plan_discount = specific.discount_percent
        elif not specific and plan_discount == 0:
            all_plans = next((promo for promo in user_promos if promo.applies_to_all_plans), None)
            if all_plans:
                plan_discount = all_plans.discount_percent
        if plan_discount > 0 and not plan.is_trial:
            price = price * (1 - plan_discount / 100)
        unit = "дн." if plan.duration_unit == "days" else "мес."
        label = f"{plan.name} ({plan.duration_value} {unit}) - {price:.2f} руб."
        rows.append([callback_button(label, f"sub_pay_{plan.id}")])
    rows.append([callback_button("⬅️ Назад", "back_to_sub_info")])
    rows.append(main_menu_row())
    return inline_keyboard(rows)


def payment_providers_keyboard(providers: list[dict]) -> list[dict]:
    rows = [[button] for button in providers]
    rows.append([callback_button("⬅️ К тарифам", "sub_select_plan")])
    rows.append(main_menu_row())
    return inline_keyboard(rows)


def test_answers_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("1", "test_ans_1"), callback_button("2", "test_ans_2"), callback_button("3", "test_ans_3")],
            [callback_button("4", "test_ans_4"), callback_button("5", "test_ans_5")],
        ]
    )


def universal_test_answers_keyboard(options, horizontal: bool = False, question_index: int = 0) -> list[dict]:
    from universal_tests import answer_callback_data

    buttons = [
        callback_button(
            getattr(option, "button_text", None) or getattr(option, "text", str(option)),
            answer_callback_data(question_index, option.callback_id if getattr(option, "callback_id", None) is not None else index),
        )
        for index, option in enumerate(options)
    ]
    if horizontal:
        rows = [buttons[index:index + 8] for index in range(0, len(buttons), 8)]
    else:
        rows = [[button] for button in buttons]
    rows.append([callback_button("❌ Выйти из теста", "cancel_test")])
    return inline_keyboard(rows)


def case_study_keyboard() -> list[dict]:
    return inline_keyboard([[callback_button("Продолжить", "test_confirm_case")]])


def secret_test_keyboard(marathon_url: str) -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("🔐 Пройти секретный тест", "start_secret_test")],
            [link_button("Сразу на марафон 🚀", marathon_url)],
        ]
    )


def final_test_keyboard(marathon_url: str) -> list[dict]:
    return inline_keyboard(
        [
            [link_button("🔥 Программа марафона", marathon_url)],
            [callback_button("🗣 Продолжить общение", "continue_dialogue_after_test")],
        ]
    )


def admin_clients_keyboard(
    page: int,
    total_pages: int,
    clients: list,
    *,
    export_mode: bool = False,
    selected_ids: list[int] | None = None,
) -> list[dict]:
    selected = set(selected_ids or [])
    rows: list[list[dict]] = []
    for client in clients:
        label = max_client_list_label(client)
        if export_mode:
            mark = "✅ " if client.id in selected else ""
            rows.append([callback_button(f"{mark}{label}", f"toggle_export_{client.id}_{page}")])
        else:
            rows.append([callback_button(label, f"view_client_{client.id}")])

    nav_row: list[dict] = []
    page_prefix = "admin_export_page" if export_mode else "admin_clients_page"
    if page > 0:
        nav_row.append(callback_button("⬅️", f"{page_prefix}_{page - 1}"))
    nav_row.append(callback_button(f"{page + 1}/{total_pages}", "noop"))
    if page < total_pages - 1:
        nav_row.append(callback_button("➡️", f"{page_prefix}_{page + 1}"))
    if nav_row:
        rows.append(nav_row)
    if total_pages > 1:
        rows.append([
            callback_button("⏮ В начало", f"{page_prefix}_0"),
            callback_button("В конец ⏭", f"{page_prefix}_{total_pages - 1}"),
        ])
    if export_mode:
        rows.append([callback_button("☑️ Выбрать всех (кроме админов)", "export_select_all_no_admins")])
        rows.append([callback_button("📥 Экспортировать выбранных", "admin_export_confirm_options")])
        rows.append([callback_button("📥 Экспортировать ВСЕХ", "admin_export_all_confirm")])
        rows.append([callback_button("❌ Отмена", "admin_clients_reset_export")])
    else:
        rows.append([callback_button("🔍 Поиск", "admin_client_search"), callback_button("📤 Экспорт", "admin_export")])
        rows.append([callback_button("⬅️ В админ-панель", "admin_panel")])
    return inline_keyboard(rows)


def admin_client_search_keyboard() -> list[dict]:
    return inline_keyboard([[callback_button("⬅️ К клиентам", "admin_clients")]])


def admin_export_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("👥 Пользователи (CSV)", "admin_export_users_csv")],
            [callback_button("💬 Сообщения (CSV)", "admin_export_date_filter")],
            [callback_button("◀️ Назад", "admin_clients")],
        ]
    )


def admin_date_filter_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("📅 За последние 7 дней", "export_date_preset_7")],
            [callback_button("📅 За последние 30 дней", "export_date_preset_30")],
            [callback_button("📅 За последние 90 дней", "export_date_preset_90")],
            [callback_button("✏️ Ввести даты вручную", "export_date_manual")],
            [callback_button("♾️ Все даты (без фильтра)", "export_date_preset_0")],
        ]
    )


def mass_export_options_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("TXT (Обычный)", "run_export_txt_no"), callback_button("TXT (Анонимно)", "run_export_txt_yes")],
            [callback_button("JSON (Обычный)", "run_export_json_no"), callback_button("JSON (Анонимно)", "run_export_json_yes")],
            [callback_button("⬅️ Назад к выбору", "admin_export_page_0")],
        ]
    )


def admin_client_profile_keyboard(user_id: int) -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("📜 История диалога", f"client_history_{user_id}_0")],
            [callback_button("📥 Скачать историю", f"download_history_{user_id}"), callback_button("🗑️ Удалить историю", f"admin_delete_history_{user_id}")],
            [callback_button("🤖 Логи запросов ИИ", f"admin_user_ai_logs_{user_id}_0_all_all")],
            [callback_button("💳 Платежи", f"client_payment_info_{user_id}"), callback_button("🔄 Сбросить подписку", f"admin_reset_sub_{user_id}")],
            [callback_button("🔄 Сбросить промокоды", f"reset_user_promos_{user_id}")],
            [callback_button("🗑️ Сбросить аккаунт", f"admin_reset_account_{user_id}")],
            [callback_button("⬅️ К клиентам", "admin_clients")],
        ]
    )


def single_export_options_keyboard(user_id: int) -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("TXT (Обычный)", f"run_single_txt_no_{user_id}"), callback_button("TXT (Анонимно)", f"run_single_txt_yes_{user_id}")],
            [callback_button("JSON (Обычный)", f"run_single_json_no_{user_id}"), callback_button("JSON (Анонимно)", f"run_single_json_yes_{user_id}")],
            [callback_button("⬅️ Назад в профиль", f"view_client_{user_id}")],
        ]
    )


def admin_history_keyboard(user_id: int, page: int, total_pages: int) -> list[dict]:
    nav_row: list[dict] = []
    if page > 0:
        nav_row.append(callback_button("⬅️", f"client_history_{user_id}_{page - 1}"))
    nav_row.append(callback_button(f"{page + 1}/{total_pages}", "noop"))
    if page < total_pages - 1:
        nav_row.append(callback_button("➡️", f"client_history_{user_id}_{page + 1}"))
    rows = [nav_row] if nav_row else []
    if total_pages > 1:
        rows.append([
            callback_button("⏮ В начало", f"client_history_{user_id}_0"),
            callback_button("В конец ⏭", f"client_history_{user_id}_{total_pages - 1}"),
        ])
    rows.append([callback_button("⬅️ К профилю", f"view_client_{user_id}")])
    return inline_keyboard(rows)


def admin_content_list_keyboard(items: list[tuple[str, str, bool]]) -> list[dict]:
    rows: list[list[dict]] = []
    for key, title, is_visible in items:
        status = "✅" if is_visible else "❌"
        rows.append([callback_button(f"{status} {title}", f"admin_edit_content_{key}")])
    rows.append([callback_button("⬅️ В админ-панель", "admin_panel")])
    return inline_keyboard(rows)


def admin_content_editor_keyboard(
    content_key: str,
    media_files: list[dict],
    content_order: str,
    is_visible: bool
) -> list[dict]:
    rows: list[list[dict]] = []

    # 1. Order toggle button
    order_text = "🖼 Медиа сверху ⬇️ Текст снизу" if content_order == 'media_top' else "📝 Текст сверху ⬇️ Медиа снизу"
    rows.append([callback_button(order_text, f"admin_content_toggle_order_{content_key}")])

    # 2. Visibility toggle button
    status_text = "👁 Скрыть раздел" if is_visible else "👁 Показать раздел"
    rows.append([callback_button(status_text, f"admin_toggle_content_visibility_{content_key}")])

    # 3. Delete buttons for media
    for i, mf in enumerate(media_files):
        emoji = "🖼️" if mf["type"] == "photo" else "📹"
        rows.append([callback_button(f"❌ Удалить {emoji} #{i + 1}", f"admin_content_delete_media_{content_key}_{i}")])

    # 4. Save and Cancel buttons
    rows.append([
        callback_button("✅ Сохранить", f"admin_content_save_{content_key}"),
        callback_button("❌ Отмена", f"admin_content_cancel_{content_key}")
    ])

    return inline_keyboard(rows)


def admin_buttons_keyboard(items: list) -> list[dict]:
    rows: list[list[dict]] = []
    for item in items:
        status = "✅" if item.is_visible else "❌"
        title = item.button_title or item.key
        rows.append([callback_button(f"{status} {title}", f"admin_button_open_{item.key}")])
    rows.append([callback_button("➕ Добавить новую кнопку", "admin_add_button")])
    rows.append([callback_button("⬅️ В админ-панель", "admin_panel")])
    return inline_keyboard(rows)


def admin_button_editor_keyboard(button_key: str, is_visible: bool) -> list[dict]:
    visibility_text = "👁 Скрыть" if is_visible else "👁 Показать"
    return inline_keyboard(
        [
            [callback_button("✏️ Переименовать", f"admin_button_edit_title_{button_key}")],
            [callback_button(visibility_text, f"admin_button_toggle_visibility_{button_key}")],
            [callback_button("⬆️ Выше", f"admin_button_move_up_{button_key}"), callback_button("⬇️ Ниже", f"admin_button_move_down_{button_key}")],
            [callback_button("🗑️ Удалить кнопку", f"admin_button_delete_{button_key}")],
            [callback_button("⬅️ К кнопкам", "admin_manage_buttons")],
        ]
    )


def admin_admins_keyboard(admins: list) -> list[dict]:
    rows: list[list[dict]] = []
    for admin in admins:
        rows.append([callback_button(f"👮 {max_client_list_label(admin)}", f"admin_profile_{admin.id}")])
    rows.append([callback_button("➕ Добавить администратора", "admin_add_admin")])
    rows.append([callback_button("⬅️ В админ-панель", "admin_panel")])
    return inline_keyboard(rows)


def admin_profile_keyboard(admin_id: int, can_view_history: bool, can_revoke: bool) -> list[dict]:
    rows = [[callback_button("❌ Забрать доступ к истории" if can_view_history else "✅ Дать доступ к истории", f"admin_toggle_history_{admin_id}")]]
    if can_revoke:
        rows.append([callback_button("➖ Разжаловать", f"admin_revoke_{admin_id}")])
    rows.append([callback_button("⬅️ К списку админов", "admin_manage_admins")])
    return inline_keyboard(rows)


def admin_referral_templates_keyboard(templates: list) -> list[dict]:
    rows: list[list[dict]] = []
    for tpl in templates:
        short_text = (tpl.text or "")[:40].replace("\n", " ")
        suffix = "..." if len(tpl.text or "") > 40 else ""
        status = "✅" if tpl.is_enabled else "❌"
        rows.append([callback_button(f"{status} {tpl.order_num + 1}. {short_text}{suffix}", f"admin_ref_tpl_{tpl.id}")])
    rows.append([callback_button("➕ Добавить шаблон", "admin_ref_tpl_add")])
    rows.append([callback_button("⬅️ Назад", "admin_referral_menu")])
    return inline_keyboard(rows)


def admin_referral_template_detail_keyboard(tpl_id: int, is_enabled: bool) -> list[dict]:
    toggle_label = "❌ Отключить" if is_enabled else "✅ Включить"
    return inline_keyboard(
        [
            [callback_button("✏️ Редактировать", f"admin_ref_tpl_edit_{tpl_id}")],
            [callback_button(toggle_label, f"admin_ref_tpl_toggle_{tpl_id}")],
            [callback_button("⬆️ Выше", f"admin_ref_tpl_up_{tpl_id}"), callback_button("⬇️ Ниже", f"admin_ref_tpl_down_{tpl_id}")],
            [callback_button("🗑 Удалить", f"admin_ref_tpl_del_{tpl_id}")],
            [callback_button("⬅️ К шаблонам", "admin_referral_templates")],
        ]
    )


def admin_referral_template_confirm_delete_keyboard(tpl_id: int) -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("🗑 Да, удалить", f"admin_ref_tpl_del_confirm_{tpl_id}")],
            [callback_button("⬅️ Отмена", f"admin_ref_tpl_{tpl_id}")],
        ]
    )


def admin_referral_template_input_cancel_keyboard() -> list[dict]:
    return inline_keyboard([[callback_button("⬅️ Отмена", "admin_referral_templates")]])


def admin_topics_list_keyboard(topics: list, config: SubscriptionConfig | None = None) -> list[dict]:
    rows: list[list[dict]] = []
    for topic in topics:
        status = "🟢" if topic.is_active else "⚪️"
        admin_only = " 🔒" if topic.admin_only else ""
        rows.append([callback_button(f"{status} {topic.name}{admin_only}", f"admin_edit_topic_{topic.id}")])
    rows.append([callback_button("➕ Создать тему", "admin_create_topic")])
    if config:
        status_text = "✅ Включены" if config.topics_enabled else "❌ Выключены"
        position_text = "⬆️ Сверху" if config.topics_btn_on_top else "⬇️ Снизу"
        rows.append([callback_button(f"Темы диалогов: {status_text}", "admin_topics_toggle_enabled")])
        rows.append([callback_button(f"Кнопка тем: {position_text}", "admin_topics_toggle_position")])
        rows.append([callback_button(f"Название: {config.topics_btn_name}", "admin_topics_edit_button_name")])
    rows.append([callback_button("⬅️ В админ-панель", "admin_panel")])
    return inline_keyboard(rows)


def admin_topic_editor_keyboard(topic, topic_url: str | None = None) -> list[dict]:
    active_text = "⚪️ Сделать неактивной" if topic.is_active else "🟢 Сделать активной"
    admin_only_text = "🔒 Только для админов: ВКЛ" if topic.admin_only else "🔓 Только для админов: ВЫКЛ"
    menu_text = "❌ Убрать из меню" if topic.show_in_main_menu else "✅ Показать в меню"
    list_text = "❌ Убрать из списка" if topic.show_in_list else "✅ Показать в списке"
    auto_start_text = "▶️ Начинать диалог сразу: ВКЛ" if getattr(topic, "auto_start_dialogue", False) else "⏸️ Начинать диалог сразу: ВЫКЛ"
    rows = [
        [callback_button("✏️ Название", f"admin_topic_edit_name_{topic.id}")],
        [callback_button("📝 Системный промпт", f"admin_topic_prompt_{topic.id}")],
        [callback_button("✏️ Изменить системный промпт", f"admin_topic_edit_prompt_{topic.id}")],
        [callback_button("💬 Приветственное сообщение", f"admin_topic_edit_intro_{topic.id}")],
        [callback_button(active_text, f"admin_topic_toggle_active_{topic.id}")],
        [callback_button(admin_only_text, f"admin_topic_toggle_admin_{topic.id}")],
        [callback_button(menu_text, f"admin_topic_toggle_menu_{topic.id}")],
        [callback_button(list_text, f"admin_topic_toggle_list_{topic.id}")],
        [callback_button(auto_start_text, f"admin_topic_toggle_auto_start_{topic.id}")],
        [callback_button("📚 База знаний темы", f"admin_topic_kb_{topic.id}_page_0")],
        [callback_button("🖼️ Медиатека", f"admin_topic_media_{topic.id}_0")],
        [callback_button("🗑️ Удалить тему", f"admin_topic_delete_{topic.id}")],
        [callback_button("⬅️ К темам", "admin_topics")],
    ]
    if topic_url:
        rows.insert(1, [link_button("🔗 Открыть тему", topic_url)])
    return inline_keyboard(rows)


def reset_confirmation_keyboard(token: str, dialogue_id: int, topic_id: int | None = None) -> list[dict]:
    t_id = topic_id if topic_id is not None else 0
    return inline_keyboard(
        [
            [callback_button("🗑️ Да, сбросить диалог", f"confirm_reset_dialogue:{token}:{dialogue_id}:{t_id}")],
            [callback_button("❌ Отмена", f"cancel_reset_dialogue:{token}")],
        ]
    )


def admin_topic_prompt_keyboard(topic_id: int) -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("✏️ Изменить", f"admin_topic_edit_prompt_card_{topic_id}")],
            [
                callback_button("📥 Скачать", f"admin_topic_prompt_download_{topic_id}"),
                callback_button("⬅️ Назад", f"admin_edit_topic_{topic_id}"),
            ],
        ]
    )


def admin_topic_prompt_input_keyboard(topic_id: int, *, cancel_payload: str | None = None) -> list[dict]:
    target = cancel_payload or f"admin_edit_topic_{topic_id}"
    return inline_keyboard([[callback_button("⬅️ Отмена", target)]])


def admin_kb_list_keyboard(entries: list, page: int, total_pages: int) -> list[dict]:
    rows: list[list[dict]] = []
    for entry in entries:
        general = "✅" if entry.use_in_general_mode else "⭕️"
        topic_marker = " 🎯" if getattr(entry, "topics", None) else ""
        title = entry.filename or f"KB #{entry.id}"
        rows.append([callback_button(f"{general} {title}{topic_marker}", f"admin_kb_open_{entry.id}")])
    nav_row: list[dict] = []
    if page > 0:
        nav_row.append(callback_button("⬅️", f"admin_kb_page_{page - 1}"))
    nav_row.append(callback_button(f"{page + 1}/{total_pages}", "noop"))
    if page < total_pages - 1:
        nav_row.append(callback_button("➡️", f"admin_kb_page_{page + 1}"))
    if nav_row:
        rows.append(nav_row)
    rows.append([callback_button("➕ Добавить вручную", "admin_kb_create")])
    rows.append([callback_button("➕ Загрузить файл(ы)", "admin_kb_upload_start")])
    rows.append([callback_button("⬅️ В админ-панель", "admin_panel")])
    return inline_keyboard(rows)


def admin_kb_finish_upload_keyboard() -> list[dict]:
    return inline_keyboard([[callback_button("🏁 Завершить загрузку", "admin_kb")]])


def admin_kb_editor_keyboard(kb_id: int, use_in_general_mode: bool) -> list[dict]:
    general_text = "❌ Убрать из общего режима" if use_in_general_mode else "✅ Добавить в общий режим"
    return inline_keyboard(
        [
            [callback_button("✏️ Название", f"admin_kb_edit_filename_{kb_id}")],
            [callback_button("📝 Содержимое", f"admin_kb_edit_content_{kb_id}")],
            [callback_button(general_text, f"admin_kb_toggle_general_{kb_id}")],
            [callback_button("🗑️ Удалить запись", f"admin_kb_delete_{kb_id}")],
            [callback_button("⬅️ К базе знаний", "admin_kb")],
        ]
    )


def admin_topic_kb_keyboard(topic_id: int, entries: list, assigned_ids: set[int], page: int, total_pages: int) -> list[dict]:
    rows: list[list[dict]] = []
    for entry in entries:
        marker = "✅ " if entry.id in assigned_ids else ""
        title = entry.filename or f"KB #{entry.id}"
        rows.append([callback_button(f"{marker}{title}", f"admin_topic_kb_toggle_{topic_id}_{entry.id}_{page}")])
    nav_row: list[dict] = []
    if page > 0:
        nav_row.append(callback_button("⬅️", f"admin_topic_kb_{topic_id}_page_{page - 1}"))
    nav_row.append(callback_button(f"{page + 1}/{total_pages}", "noop"))
    if page < total_pages - 1:
        nav_row.append(callback_button("➡️", f"admin_topic_kb_{topic_id}_page_{page + 1}"))
    if nav_row:
        rows.append(nav_row)
    rows.append([callback_button("⬅️ К теме", f"admin_edit_topic_{topic_id}")])
    return inline_keyboard(rows)


def admin_test_menu_keyboard(config) -> list[dict]:
    status_text = "✅ Включен" if config.is_enabled else "❌ Выключен"
    progress_text = "✅ Да" if getattr(config, "show_progress", True) else "❌ Нет"
    formulas_text = "✅ Да" if getattr(config, "formulas_enabled", False) else "❌ Нет"
    mode = getattr(config, "interpretation_input_mode", "all") or "all"
    mode_text = {"all": "вопросы и ответы", "selected": "выбранные", "formulas": "только формулы"}.get(mode, "вопросы и ответы")
    separate_text = "✅ Да" if getattr(config, "separate_result_prompt_enabled", False) else "❌ Нет"
    return inline_keyboard(
        [
            [callback_button(f"Статус теста: {status_text}", "admin_test_toggle_status")],
            [callback_button(f"Прогресс: {progress_text}", "admin_test_toggle_progress")],
            [callback_button(f"Формулы: {formulas_text}", "admin_test_toggle_formulas")],
            [callback_button(f"В интерпретацию: {mode_text}", "admin_test_toggle_input_mode")],
            [callback_button("🎯 Выбранные переменные", "admin_test_set_selected_vars")],
            [callback_button(f"Отдельный промпт: {separate_text}", "admin_test_toggle_separate_prompt")],
            [callback_button("📝 Промпт результата", "admin_edit_test_result_prompt")],
            [callback_button("📥 Загрузить вопросы", "admin_test_upload_questions")],
            [callback_button("📐 Загрузить формулы", "admin_test_upload_formulas")],
            [callback_button("✏️ Приветствие теста", "admin_edit_content_test_intro")],
            [callback_button("✏️ Результаты теста", "admin_edit_content_test_results")],
            [callback_button("✏️ Финал секретного теста", "admin_edit_content_secret_test_outro")],
            [callback_button("🔗 Настройка ссылок", "admin_test_links")],
            [callback_button("❓ Вопросы теста", "admin_test_questions"), callback_button("📖 Кейсы", "admin_case_studies_page_0")],
            [callback_button("🔐 Секретные вопросы", "admin_secret_questions")],
            [callback_button("📝 Промпт теста", "admin_edit_test_prompt")],
            [callback_button("⬅️ В админ-панель", "admin_panel")],
        ]
    )


def admin_test_links_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("✏️ Username админа", "admin_test_set_link_admin")],
            [callback_button("✏️ Ссылка на марафон", "admin_test_set_link_marathon")],
            [callback_button("⬅️ Назад", "admin_test_menu")],
        ]
    )


def admin_secret_questions_keyboard(items: list) -> list[dict]:
    rows: list[list[dict]] = []
    for item in items:
        title = item.text[:40] + ("..." if len(item.text) > 40 else "")
        rows.append([callback_button(f"🗑️ {title}", f"admin_secret_question_delete_{item.id}")])
    rows.append([callback_button("➕ Добавить вопрос", "admin_secret_question_add")])
    rows.append([callback_button("⬅️ Назад", "admin_test_menu")])
    return inline_keyboard(rows)


def admin_test_questions_keyboard(questions: list) -> list[dict]:
    rows: list[list[dict]] = []
    for item in questions:
        title = item.text[:44] + ("..." if len(item.text) > 44 else "")
        marker = "🔁 " if item.is_reverse else ""
        rows.append([callback_button(f"{marker}{item.sort_order}. {title}", f"admin_edit_test_question_{item.id}")])
    rows.append([callback_button("➕ Добавить вопрос", "admin_test_question_create")])
    rows.append([callback_button("⬅️ Назад", "admin_test_menu")])
    return inline_keyboard(rows)


def admin_test_question_editor_keyboard(question_id: int, is_reverse: bool) -> list[dict]:
    reverse_text = "🔁 Обратный вопрос: ВКЛ" if is_reverse else "➡️ Прямой вопрос"
    return inline_keyboard(
        [
            [callback_button("✏️ Текст", f"admin_test_question_edit_text_{question_id}")],
            [callback_button("🏷 Категория", f"admin_test_question_category_menu_{question_id}")],
            [callback_button(reverse_text, f"admin_test_question_toggle_reverse_{question_id}")],
            [callback_button("↕️ Порядок", f"admin_test_question_edit_sort_{question_id}")],
            [callback_button("🗑️ Удалить вопрос", f"admin_test_question_delete_{question_id}")],
            [callback_button("⬅️ К вопросам", "admin_test_questions")],
        ]
    )


def admin_test_question_categories_keyboard(prefix: str, current_category: str | None = None) -> list[dict]:
    categories = [
        ("body", "Тело"),
        ("face", "Лицо"),
        ("age", "Возраст"),
        ("health", "Здоровье"),
        ("abilities", "Способности"),
        ("relations", "Отношения"),
        ("success", "Успех"),
    ]
    rows: list[list[dict]] = []
    for key, label in categories:
        text = f"✅ {label}" if key == current_category else label
        rows.append([callback_button(text, f"{prefix}_{key}")])
    return inline_keyboard(rows)


def admin_case_studies_keyboard(cases: list, page: int, total_pages: int) -> list[dict]:
    rows: list[list[dict]] = []
    for item in cases:
        title = item.text[:36].replace("\n", " ") + ("..." if len(item.text) > 36 else "")
        rows.append([callback_button(f"Кейс #{item.id}: {title}", f"admin_edit_case_study_{item.id}_{page}")])
    nav_row: list[dict] = []
    if page > 0:
        nav_row.append(callback_button("⬅️", f"admin_case_studies_page_{page - 1}"))
    nav_row.append(callback_button(f"{page + 1}/{total_pages}", "noop"))
    if page < total_pages - 1:
        nav_row.append(callback_button("➡️", f"admin_case_studies_page_{page + 1}"))
    if nav_row:
        rows.append(nav_row)
    rows.append([callback_button("➕ Добавить кейс", "admin_case_study_create")])
    rows.append([callback_button("⬅️ Назад", "admin_test_menu")])
    return inline_keyboard(rows)


def admin_case_study_editor_keyboard(case_id: int, page: int | None = None) -> list[dict]:
    page_value = page if page is not None else 0
    back_target = f"admin_case_studies_page_{page_value}"
    return inline_keyboard(
        [
            [callback_button("✏️ Изменить текст", f"admin_case_study_edit_text_{case_id}_{page_value}")],
            [callback_button("🗑️ Удалить кейс", f"admin_case_study_delete_{case_id}_{page_value}")],
            [callback_button("⬅️ К кейсам", back_target)],
        ]
    )


def admin_mailing_menu_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("🚀 Создать рассылку", "mailing_create")],
            [callback_button("📜 История рассылок", "mailing_history_page_0")],
            [callback_button("⬅️ В админ-панель", "admin_panel")],
        ]
    )


def admin_mailing_audience_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("Всем пользователям", "mailing_audience_all")],
            [callback_button("Кто не начал диалог", "mailing_audience_no_dialogue")],
            [callback_button("Кто ни разу не платил", "mailing_audience_no_subscription")],
            [callback_button("Активным подписчикам", "mailing_audience_active_subscription")],
            [callback_button("Без активной подписки", "mailing_audience_inactive_subscription")],
            [callback_button("👤 Только себе", "mailing_audience_self")],
            [callback_button("⬅️ Назад", "admin_mailing_menu")],
        ]
    )


def admin_mailing_preview_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("✅ Отправить", "mailing_confirm_send"), callback_button("✏️ Изменить", "mailing_edit_content")],
            [callback_button("❌ Отмена", "admin_mailing_menu")],
        ]
    )


def admin_mailing_input_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("📥 Взять последнее сообщение", "mailing_use_latest")],
            [callback_button("❌ Отмена", "admin_mailing_menu")],
        ]
    )


def admin_mailing_history_keyboard(mailings: list, page: int, total_pages: int) -> list[dict]:
    rows: list[list[dict]] = []
    status_map = {"pending": "⏳", "sending": "🚀", "completed": "✅", "failed": "❌"}
    for mailing in mailings:
        preview = (mailing.text or "Без текста").replace("\n", " ")[:28]
        rows.append([callback_button(f"{status_map.get(mailing.status, '❓')} #{mailing.id} {preview}", f"mailing_details_{mailing.id}_{page}")])
    if total_pages > 1:
        nav_row: list[dict] = []
        if page > 0:
            nav_row.append(callback_button("⬅️", f"mailing_history_page_{page - 1}"))
        nav_row.append(callback_button(f"{page + 1}/{total_pages}", "noop"))
        if page < total_pages - 1:
            nav_row.append(callback_button("➡️", f"mailing_history_page_{page + 1}"))
        rows.append(nav_row)
    rows.append([callback_button("⬅️ Назад", "admin_mailing_menu")])
    return inline_keyboard(rows)


def admin_mailing_details_keyboard() -> list[dict]:
    return inline_keyboard([[callback_button("⬅️ К истории", "mailing_history_page_0")]])


def admin_payment_settings_keyboard(config) -> list[dict]:
    notif_status = "✅ Включены" if config.notifications_enabled else "❌ Выключены"
    sub_status = "✅ Включены" if config.subscriptions_enabled else "❌ Выключены"
    return inline_keyboard(
        [
            [callback_button(f"Уведомления: {notif_status}", "admin_toggle_sub_notifs")],
            [callback_button(f"Подписки: {sub_status}", "admin_toggle_subscriptions")],
            [callback_button(f"🎁 Бонус при входе: {config.welcome_bonus_days} дн.", "admin_set_welcome_bonus")],
            [callback_button("🔑 Платёжные ключи", "admin_payment_keys_menu")],
            [callback_button("⬅️ К подпискам", "admin_subscriptions")],
        ]
    )


def admin_payment_keys_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("ЮKassa Shop ID", "set_payment_key_yookassa_shop_id")],
            [callback_button("ЮKassa Secret Key", "set_payment_key_yookassa_secret_key")],
            [callback_button("Robokassa Merchant", "set_payment_key_robokassa_merchant_login")],
            [callback_button("Robokassa Password 1", "set_payment_key_robokassa_password_1")],
            [callback_button("Robokassa Password 2", "set_payment_key_robokassa_password_2")],
            [callback_button("Telegram Pay Token", "set_payment_key_telegram_pay_token")],
            [callback_button("URL оферты", "set_payment_key_offer_agreement_url")],
            [callback_button("URL политики", "set_payment_key_privacy_policy_url")],
            [callback_button("⬅️ Назад", "admin_payment_settings")],
        ]
    )


def admin_subscriptions_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("📦 Тарифы", "admin_plans"), callback_button("🎁 Промокоды", "admin_promocodes")],
            [callback_button("⚙️ Платёжные настройки", "admin_payment_settings")],
            [callback_button("📊 Статистика платежей", "admin_payment_stats"), callback_button("📋 Журнал платежей", "admin_plog_0_all")],
            [callback_button("⬅️ В админ-панель", "admin_panel")],
        ]
    )


def admin_ai_settings_keyboard(current_provider: str) -> list[dict]:
    providers = ["Deepseek", "Claude", "Gemini", "OpenAI", "KIE", "OpenRouter", "Perplexity"]
    rows: list[list[dict]] = []
    for index in range(0, len(providers), 2):
        chunk = []
        for provider in providers[index:index + 2]:
            label = f"✅ {provider}" if provider.lower() == current_provider.lower() else provider
            chunk.append(callback_button(label, f"admin_ai_provider_{provider}"))
        rows.append(chunk)
    rows.append([callback_button("⚙️ Провайдеры и модели", "admin_ai_keys")])
    rows.append([callback_button("📝 Системный промпт", "admin_ai_system_prompt")])
    rows.append([callback_button("📥 Скачать системный промпт", "admin_ai_download_system_prompt")])
    rows.append([callback_button("📎 Общий блок для всех промптов", "admin_ai_global_prompt_appendix")])
    rows.append([callback_button("📥 Скачать общий блок", "admin_ai_download_global_prompt_appendix")])
    rows.append([callback_button("📜 Логи запросов ИИ", "admin_ai_logs_0_all_all")])
    rows.append([callback_button("⬅️ В админ-панель", "admin_panel")])
    return inline_keyboard(rows)


def admin_ai_keys_keyboard(
    transcription_provider: str,
    context_first: int,
    context_recent: int,
    vision_provider: str,
    vision_model: str,
    temperature: float,
    memory_mode_label: str,
    audio_limit: int,
) -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("🔑 Deepseek", "admin_ai_key_Deepseek"), callback_button("🔑 Claude", "admin_ai_key_Claude")],
            [callback_button("🔑 Gemini", "admin_ai_key_Gemini"), callback_button("🔑 OpenAI", "admin_ai_key_OpenAI")],
            [callback_button("🔑 KIE", "admin_ai_key_KIE"), callback_button("🔑 OpenRouter", "admin_ai_key_OpenRouter")],
            [callback_button("🔑 Perplexity", "admin_ai_key_Perplexity"), callback_button("🔑 Deepgram", "admin_ai_key_Deepgram")],
            [callback_button("🧠 Deepseek", "admin_ai_models_Deepseek"), callback_button("🧠 Claude", "admin_ai_models_Claude")],
            [callback_button("🧠 Gemini", "admin_ai_models_Gemini"), callback_button("🧠 OpenAI", "admin_ai_models_OpenAI")],
            [callback_button("🧠 KIE", "admin_ai_models_KIE"), callback_button("🧠 OpenRouter", "admin_ai_models_OpenRouter")],
            [callback_button("🧠 Perplexity", "admin_ai_models_Perplexity"), callback_button("🧠 Deepgram", "admin_ai_models_Deepgram")],
            [callback_button("💬 Основной чат", "admin_ai_main_chat")],
            [callback_button("🔄 Резерв текста", "admin_ai_text_fallback")],
            [callback_button("🎙 Аудио", "admin_ai_audio")],
            [callback_button("🖼 Vision", "admin_ai_vision")],
            [callback_button("🛡 Vision резерв", "admin_ai_vision_fallback")],
            [callback_button("🎨 Генерация изображений", "admin_ai_image_generation")],
            [callback_button("✏️ Редактирование изображений", "admin_ai_image_edit")],
            [callback_button("⚙️ Общие настройки", "admin_ai_common")],
            [callback_button("⬅️ Назад", "admin_ai_settings")],
        ]
    )


def admin_ai_model_selection_keyboard(provider: str, current_model: str, models: list[str], *, back_callback: str = "admin_ai_keys") -> list[dict]:
    rows: list[list[dict]] = []
    for model in models:
        display_name = model
        if provider == PROVIDER_OPENROUTER:
            spec = get_openrouter_model_spec(model)
            display_name = spec.friendly_name if spec else model
        label = f"✅ {display_name}" if model == current_model else display_name
        rows.append([callback_button(label, f"admin_ai_set_model_{provider}_{model}")])
    rows.append([callback_button("⬅️ Назад", back_callback)])
    return inline_keyboard(rows)


def admin_ai_perplexity_category_keyboard(
    *,
    back_callback: str = "admin_ai_models_Perplexity",
    presets_callback: str = "admin_ai_ppx_presets",
    models_callback: str = "admin_ai_ppx_models_0",
) -> list[dict]:
    rows = [
        [callback_button("⚡ Пресеты поиска", presets_callback)],
        [callback_button("🤖 Прямые модели", models_callback)],
        [callback_button("⬅️ Назад", back_callback)],
    ]
    return inline_keyboard(rows)


def admin_ai_perplexity_presets_keyboard(
    current_model: str,
    *,
    back_callback: str = "admin_ai_models_Perplexity",
    action_prefix: str = "admin_ai_set_model_Perplexity_",
) -> list[dict]:
    rows: list[list[dict]] = []
    for mode in PERPLEXITY_MODES:
        name = PERPLEXITY_MODE_INFO.get(mode, {}).get("name", mode)
        label = f"✅ {name}" if current_model == mode else name
        rows.append([callback_button(label, f"{action_prefix}{mode}")])
    rows.append([callback_button("К настройкам", back_callback)])
    return inline_keyboard(rows)


def admin_ai_perplexity_models_keyboard(
    current_model: str,
    models: list[str],
    page: int = 0,
    page_size: int = 10,
    *,
    back_callback: str = "admin_ai_models_Perplexity",
    callback_prefix: str = "admin_ai_ppx_models_",
    action_prefix: str = "admin_ai_set_model_Perplexity_",
) -> list[dict]:
    models_list = list(models or [])
    total_models = len(models_list)
    total_pages = max(1, (total_models + page_size - 1) // page_size) if total_models > 0 else 1
    page = max(0, min(page, total_pages - 1))
    start_idx = page * page_size
    page_models = models_list[start_idx : start_idx + page_size]

    rows: list[list[dict]] = []
    for model_id in page_models:
        label = get_perplexity_model_label(model_id)
        mark = f"✅ {label}" if current_model == model_id else label
        rows.append([callback_button(mark, f"{action_prefix}{model_id}")])

    if total_models > 0 and total_pages > 1:
        nav_buttons = []
        if page > 0:
            nav_buttons.append(callback_button("⬅️ Назад", f"{callback_prefix}{page - 1}"))
        if page < total_pages - 1:
            nav_buttons.append(callback_button("Далее ➡️", f"{callback_prefix}{page + 1}"))
        if nav_buttons:
            rows.append(nav_buttons)

    rows.append([callback_button("К настройкам", back_callback)])
    return inline_keyboard(rows)


def admin_ai_vision_models_keyboard(provider: str, current_model: str, models: list[str]) -> list[dict]:
    rows = [[callback_button(
        f"✅ {model}" if model == current_model else model,
        f"admin_ai_set_vision_model_{provider}_{model}",
    )] for model in models]
    rows.append([callback_button("⬅️ Назад", "admin_ai_keys")])
    return inline_keyboard(rows)


def admin_plans_list_keyboard(plans: list) -> list[dict]:
    rows: list[list[dict]] = []
    for plan in plans:
        status = "🟢" if plan.is_active else "⚪️"
        trial = " 🧪" if plan.is_trial else ""
        admin_only = " 🔒" if getattr(plan, "admin_only", False) else ""
        rows.append([callback_button(f"{status} {plan.name}{trial}{admin_only}", f"admin_edit_plan_{plan.id}")])
    rows.append([callback_button("➕ Создать тариф", "admin_create_plan")])
    rows.append([callback_button("⬅️ К подпискам", "admin_subscriptions")])
    return inline_keyboard(rows)


def admin_plan_editor_keyboard(plan) -> list[dict]:
    active_text = "⚪️ Сделать неактивным" if plan.is_active else "🟢 Сделать активным"
    admin_text = "🔒 Только для админов: ВКЛ" if getattr(plan, "admin_only", False) else "🔓 Только для админов: ВЫКЛ"
    renewal_text = "🔁 Автопродление: ВКЛ" if getattr(plan, "allow_auto_renewal", True) else "⛔️ Автопродление: ВЫКЛ"
    trial_text = "🧪 Пробный тариф: ВКЛ" if plan.is_trial else "🧪 Пробный тариф: ВЫКЛ"
    return inline_keyboard(
        [
            [callback_button("✏️ Название", f"admin_plan_edit_name_{plan.id}")],
            [callback_button("📝 Описание", f"admin_plan_edit_description_{plan.id}")],
            [callback_button("💰 Цена", f"admin_plan_edit_price_{plan.id}")],
            [callback_button("⏱ Длительность", f"admin_plan_edit_duration_value_{plan.id}")],
            [callback_button("📏 Единица длительности", f"admin_plan_duration_unit_menu_{plan.id}")],
            [callback_button(trial_text, f"admin_plan_toggle_trial_{plan.id}")],
            [callback_button("🔗 Апгрейд после триала", f"admin_plan_upgrade_menu_{plan.id}")],
            [callback_button("🧊 Кулдаун триала", f"admin_plan_edit_cooldown_{plan.id}")],
            [callback_button(active_text, f"admin_plan_toggle_active_{plan.id}")],
            [callback_button(admin_text, f"admin_plan_toggle_admin_{plan.id}")],
            [callback_button(renewal_text, f"admin_plan_toggle_renewal_{plan.id}")],
            [callback_button("🗑️ Удалить тариф", f"admin_plan_delete_{plan.id}")],
            [callback_button("⬅️ К тарифам", "admin_plans")],
        ]
    )


def admin_plan_duration_unit_keyboard(plan_id: int, prefix: str) -> list[dict]:
    return inline_keyboard(
        [
            [callback_button("Дни", f"{prefix}_{plan_id}_days"), callback_button("Месяцы", f"{prefix}_{plan_id}_months")],
            [callback_button("⬅️ Назад", f"admin_edit_plan_{plan_id}")],
        ]
    )


def admin_plan_create_duration_unit_keyboard() -> list[dict]:
    return inline_keyboard(
        [
            [
                callback_button("Дни", "admin_plan_create_duration_unit_days"),
                callback_button("Месяцы", "admin_plan_create_duration_unit_months"),
            ],
            [callback_button("⬅️ К тарифам", "admin_plans")],
        ]
    )


def admin_plan_upgrade_keyboard(plan_id: int, plans: list, current_target_id: int | None) -> list[dict]:
    rows: list[list[dict]] = []
    current_text = "✅ Без апгрейда" if current_target_id is None else "Без апгрейда"
    rows.append([callback_button(current_text, f"admin_plan_set_upgrade_none_{plan_id}")])
    for plan in plans:
        marker = "✅ " if plan.id == current_target_id else ""
        rows.append([callback_button(f"{marker}{plan.name}", f"admin_plan_set_upgrade_{plan_id}_{plan.id}")])
    rows.append([callback_button("⬅️ К тарифу", f"admin_edit_plan_{plan_id}")])
    return inline_keyboard(rows)


def admin_promocodes_list_keyboard(promos: list) -> list[dict]:
    rows: list[list[dict]] = []
    for promo in promos:
        status = "🟢" if promo.is_active else "⚪️"
        scope = " 🌍" if promo.applies_to_all_plans else " 🎯"
        rows.append([callback_button(f"{status} {promo.code}{scope}", f"admin_edit_promo_{promo.id}")])
    rows.append([callback_button("➕ Создать промокод", "admin_create_promo")])
    rows.append([callback_button("⬅️ К подпискам", "admin_subscriptions")])
    return inline_keyboard(rows)


def admin_promo_editor_keyboard(promo) -> list[dict]:
    active_text = "⚪️ Сделать неактивным" if promo.is_active else "🟢 Сделать активным"
    scope_text = "🌍 Применять ко всем тарифам" if not promo.applies_to_all_plans else "🎯 Ограничить по тарифам"
    return inline_keyboard(
        [
            [callback_button("✏️ Код", f"admin_promo_edit_code_{promo.id}")],
            [callback_button("💸 Скидка", f"admin_promo_edit_discount_{promo.id}")],
            [callback_button("🎁 Бесплатные дни", f"admin_promo_edit_days_{promo.id}")],
            [callback_button("🔢 Макс. использований", f"admin_promo_edit_uses_{promo.id}")],
            [callback_button(scope_text, f"admin_promo_toggle_all_{promo.id}")],
            [callback_button("📦 Привязка к тарифам", f"admin_promo_assign_menu_{promo.id}")],
            [callback_button(active_text, f"admin_promo_toggle_active_{promo.id}")],
            [callback_button("🗑️ Удалить промокод", f"admin_promo_delete_{promo.id}")],
            [callback_button("⬅️ К промокодам", "admin_promocodes")],
        ]
    )


def admin_promo_assign_keyboard(promo_id: int, plans: list, assigned_plan_ids: set[int], applies_to_all: bool) -> list[dict]:
    rows: list[list[dict]] = []
    header = "✅ Ко всем тарифам" if applies_to_all else "🎯 Выборочные тарифы"
    rows.append([callback_button(header, f"admin_promo_assign_toggle_all_{promo_id}")])
    for plan in plans:
        marker = "✅ " if plan.id in assigned_plan_ids else ""
        rows.append([callback_button(f"{marker}{plan.name}", f"admin_promo_assign_toggle_{promo_id}_{plan.id}")])
    rows.append([callback_button("⬅️ К промокоду", f"admin_edit_promo_{promo_id}")])
    return inline_keyboard(rows)


def _truncate_ai_log_model(value: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(value) <= limit:
        return value
    if limit == 1:
        return "…"
    return value[:limit - 1] + "…"


def format_ai_log_button(log, max_length: int = 60) -> str:
    status = getattr(log, "status", None) or "success"
    status_marker = "❌ " if status == "error" else "✅ "
    fallback_marker = "↪️ " if getattr(log, "attempt_role", None) == "fallback" else ""
    followup_marker = "[F] " if getattr(log, "request_type", "chat") == "followup" else ""
    timestamp = format_msk(log.created_at, "%d.%m %H:%M") if log.created_at else "--.-- --:--"
    provider = str(log.provider or "—")
    model = str(log.model or "—")
    latency = f" ({log.latency_ms / 1000:.1f}s)" if log.latency_ms else ""
    fixed = f"{fallback_marker}{status_marker}{followup_marker}{timestamp} | "
    provider_prefix = f"{provider}: "
    model_limit = max_length - len(fixed) - len(provider_prefix) - len(latency)
    if model_limit < 1:
        provider_limit = max(1, max_length - len(fixed) - len(": ") - len(latency) - 1)
        provider = _truncate_ai_log_model(provider, provider_limit)
        provider_prefix = f"{provider}: "
        model_limit = max(1, max_length - len(fixed) - len(provider_prefix) - len(latency))
    return f"{fixed}{provider_prefix}{_truncate_ai_log_model(model, model_limit)}{latency}"


def max_ai_logs_list_callback(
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
    """Build a MAX AI-logs list callback, preserving MAX's explicit 6-9 part legacy format for presets."""
    norm_page = max(0, int(page))
    uid = int(filter_user_id) if filter_user_id else 0
    rt = request_type if request_type in {"all", "chat", "followup"} else "all"
    st = status if status in {"all", "success", "error"} else "all"
    if not selecting and period in VALID_PRESET_PERIODS:
        if uid:
            return f"admin_user_ai_logs_{uid}_{norm_page}_{period}_{rt}_{st}"
        return f"admin_ai_logs_{norm_page}_{period}_{rt}_{st}"
    return build_ai_logs_list_callback(
        page=norm_page,
        filter_user_id=filter_user_id,
        period=period,
        date_from=date_from,
        date_to=date_to,
        request_type=rt,
        status=st,
        selecting=selecting,
    )


def admin_ai_logs_keyboard(
    logs: list,
    page: int,
    total_pages: int,
    filter_user_id: int | None = None,
    period: str = "all",
    request_type: str = "all",
    status: str = "all",
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    selecting: bool = False,
    selected_ids: Collection[int] = (),
) -> list[dict]:
    has_custom_dates = period == "custom" and date_from is not None and date_to is not None
    effective_period = "custom" if has_custom_dates else (period if period in VALID_PRESET_PERIODS else "all")
    eff_from = date_from if has_custom_dates else None
    eff_to = date_to if has_custom_dates else None
    request_type = request_type if request_type in {"all", "chat", "followup"} else "all"
    status = status if status in {"all", "success", "error"} else "all"
    selected_set = {int(item) for item in (selected_ids or ())}
    uid = int(filter_user_id) if filter_user_id else 0
    rows: list[list[dict]] = []

    def _list_cb(
        target_page: int,
        *,
        target_period: str = effective_period,
        target_from: date | None = eff_from,
        target_to: date | None = eff_to,
        target_type: str = request_type,
        target_status: str = status,
        target_selecting: bool = selecting,
    ) -> str:
        return max_ai_logs_list_callback(
            page=target_page,
            filter_user_id=filter_user_id,
            period=target_period,
            date_from=target_from,
            date_to=target_to,
            request_type=target_type,
            status=target_status,
            selecting=target_selecting,
        )

    for log in logs:
        if selecting:
            prefix = "☑️ " if int(log.id) in selected_set else "⬜️ "
            text = f"{prefix}{format_ai_log_button(log, max_length=57)}"
            cb = build_ai_logs_toggle_callback(
                int(log.id),
                page=page,
                filter_user_id=filter_user_id,
                period=effective_period,
                date_from=eff_from,
                date_to=eff_to,
                request_type=request_type,
                status=status,
            )
        else:
            text = format_ai_log_button(log)
            if has_custom_dates:
                cb = build_ai_log_detail_callback(
                    int(log.id),
                    page=page,
                    filter_user_id=filter_user_id,
                    period="custom",
                    date_from=eff_from,
                    date_to=eff_to,
                    request_type=request_type,
                    status=status,
                )
            else:
                cb = f"admin_ai_log_{log.id}_{page}_{uid}_{effective_period}_{request_type}_{status}"
        rows.append([callback_button(text, cb)])

    nav_row: list[dict] = []
    if page > 0:
        nav_row.append(callback_button("◀️", _list_cb(page - 1)))
    nav_row.append(callback_button(f"{page + 1}/{total_pages}", "noop"))
    if page < total_pages - 1:
        nav_row.append(callback_button("▶️", _list_cb(page + 1)))
    if nav_row:
        rows.append(nav_row)

    period_labels = (("Сегодня", "today"), ("7 дней", "7d"), ("30 дней", "30d"), ("Все", "all"))
    period_row = []
    for label, val in period_labels:
        active_prefix = "· " if val == effective_period else ""
        active_suffix = " ·" if val == effective_period else ""
        period_row.append(
            callback_button(
                f"{active_prefix}{label}{active_suffix}",
                _list_cb(0, target_period=val, target_from=None, target_to=None),
            )
        )
    rows.append(period_row)

    type_labels = (("Все типы", "all"), ("Обычные", "chat"), ("Догоняющие", "followup"))
    type_row = []
    for label, val in type_labels:
        active_prefix = "· " if val == request_type else ""
        active_suffix = " ·" if val == request_type else ""
        type_row.append(callback_button(f"{active_prefix}{label}{active_suffix}", _list_cb(0, target_type=val)))
    rows.append(type_row)

    status_labels = (("Все статусы", "all"), ("Успешные", "success"), ("Ошибки", "error"))
    status_row = []
    for label, val in status_labels:
        active_prefix = "· " if val == status else ""
        active_suffix = " ·" if val == status else ""
        status_row.append(callback_button(f"{active_prefix}{label}{active_suffix}", _list_cb(0, target_status=val)))
    rows.append(status_row)

    date_btn_text = f"✅ {format_period_short_label(eff_from, eff_to)}" if has_custom_dates else "📅 Даты"
    date_btn_cb = build_ai_logs_date_prompt_callback(
        page=page,
        filter_user_id=filter_user_id,
        period=effective_period,
        date_from=eff_from,
        date_to=eff_to,
        request_type=request_type,
        status=status,
        selecting=selecting,
    )
    if selecting:
        select_btn_text = "✖️ Отмена выбора"
        select_btn_cb = build_ai_logs_select_exit_callback(
            page=page,
            filter_user_id=filter_user_id,
            period=effective_period,
            date_from=eff_from,
            date_to=eff_to,
            request_type=request_type,
            status=status,
        )
    else:
        select_btn_text = "☑️ Выбрать"
        select_btn_cb = build_ai_logs_select_enter_callback(
            page=page,
            filter_user_id=filter_user_id,
            period=effective_period,
            date_from=eff_from,
            date_to=eff_to,
            request_type=request_type,
            status=status,
        )
    rows.append([callback_button(date_btn_text, date_btn_cb), callback_button(select_btn_text, select_btn_cb)])

    if selecting:
        sel_actions: list[dict] = []
        if logs:
            all_page_selected = all(int(log.id) in selected_set for log in logs)
            sel_actions.append(
                callback_button(
                    "☐ Снять стр." if all_page_selected else "☑️ Выбрать стр.",
                    build_ai_logs_select_page_callback(
                        page=page,
                        filter_user_id=filter_user_id,
                        period=effective_period,
                        date_from=eff_from,
                        date_to=eff_to,
                        request_type=request_type,
                        status=status,
                    ),
                )
            )
        if selected_set:
            sel_actions.append(
                callback_button(
                    "🗑 Очистить",
                    build_ai_logs_select_clear_callback(
                        page=page,
                        filter_user_id=filter_user_id,
                        period=effective_period,
                        date_from=eff_from,
                        date_to=eff_to,
                        request_type=request_type,
                        status=status,
                    ),
                )
            )
        if sel_actions:
            rows.append(sel_actions)
        rows.append([
            callback_button(
                f"📦 Скачать выбранные ({len(selected_set)})",
                build_ai_logs_export_selected_callback(filter_user_id=filter_user_id),
            )
        ])
    else:
        export_cb = (
            build_ai_logs_export_callback(
                filter_user_id=filter_user_id,
                period="custom",
                date_from=eff_from,
                date_to=eff_to,
                request_type=request_type,
                status=status,
            )
            if has_custom_dates
            else f"export_ai_logs_{uid}_{effective_period}_{request_type}_{status}"
        )
        rows.append([callback_button("📦 Скачать пакет логов", export_cb)])

    back_cb = f"view_client_{filter_user_id}" if filter_user_id else "admin_ai_settings"
    rows.append([callback_button("⬅️ Назад", back_cb)])

    return inline_keyboard(rows)


def admin_ai_logs_date_prompt_keyboard(
    *,
    has_custom_dates: bool = False,
    back_callback: str = AI_LOGS_DATE_CANCEL_CALLBACK,
    reset_callback: str = AI_LOGS_DATE_RESET_CALLBACK,
) -> list[dict]:
    rows: list[list[dict]] = []
    if has_custom_dates:
        rows.append([callback_button("🔄 Сбросить даты", reset_callback)])
    rows.append([callback_button("⬅️ Назад к логам", back_callback)])
    return inline_keyboard(rows)


def admin_ai_log_detail_keyboard(
    log_id: int,
    page: int = 0,
    filter_user_id: int | None = None,
    period: str = "all",
    request_type: str = "all",
    status: str = "all",
    *,
    date_from: date | None = None,
    date_to: date | None = None,
) -> list[dict]:
    if period == "custom" and date_from is not None and date_to is not None:
        back_cb = build_ai_logs_list_callback(
            page=page,
            filter_user_id=filter_user_id,
            period="custom",
            date_from=date_from,
            date_to=date_to,
            request_type=request_type,
            status=status,
        )
    else:
        status_suffix = f"_{status}" if status != "all" else ""
        back_cb = (
            f"admin_user_ai_logs_{filter_user_id}_{page}_{period}_{request_type}{status_suffix}"
            if filter_user_id
            else f"admin_ai_logs_{page}_{period}_{request_type}{status_suffix}"
        )
    return inline_keyboard(
        [
            [callback_button("📄 Скачать .txt файл лога", f"admin_ai_log_file_{log_id}")],
            [callback_button("⬅️ Назад к логам", back_cb)],
        ]
    )


def ai_retry_keyboard_max(
    message_id: int,
    *,
    failed_log_id: int | str | None = None,
    token: str | None = None,
    locale: str = "ru",
    text: str | None = None,
) -> list[dict]:
    from translation_service import translate
    button_text = text or translate("ui.ai.retry_request", locale, fallback="🔄 Повторить запрос")
    ref = failed_log_id if failed_log_id is not None else token
    payload = f"ai_retry:{message_id}:{ref}" if ref is not None else f"ai_retry:{message_id}"
    return inline_keyboard([[callback_button(button_text, payload)]])
