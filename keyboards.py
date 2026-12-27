from aiogram.types import ReplyKeyboardMarkup, KeyboardButton, InlineKeyboardMarkup, InlineKeyboardButton
from aiogram.utils.keyboard import InlineKeyboardBuilder
from sqlalchemy import select
from database import (
    async_session_maker,
    BotGeneralConfig,
    Content,
    SubscriptionConfig,
    TestConfig,
    Topic,
    User,
)
from config import OWNER_IDS
from datetime import timezone, timedelta, date
from mailing_utils import MAILING_AUDIENCE_LABELS, get_mailing_status_label, is_birthday_mailing
from memory_mode import memory_mode_label
from time_helpers import format_msk, to_msk
from topic_navigation import (
    append_topic_page,
    normalize_topic_page,
    topic_edit_callback,
    topic_languages_callback,
    topic_list_callback,
)
from ai_log_export import (
    AI_LOGS_DATE_CANCEL_CALLBACK,
    AI_LOGS_DATE_RESET_CALLBACK,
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
    VALID_PRESET_PERIODS,
)
from provider_models import (
    build_reasoning_callback_token,
    build_telegram_model_callback_data,
    canonical_provider_name,
    DEEPGRAM_DEFAULT_MODEL,
    PROVIDER_DEEPSEEK,
    PROVIDER_PERPLEXITY,
    PERPLEXITY_MODES,
    PERPLEXITY_MODE_INFO,
    PROVIDER_OPENROUTER,
    get_perplexity_model_label,
    reasoning_callback_modes,
)
from max_messenger_bot.identity import is_max_user_id, max_client_list_label
from translation_service import (
    LOCALE_LABELS,
    SUPPORTED_TELEGRAM_LOCALES,
    normalize_enabled_languages,
    resolve_effective_locale,
    runtime_enabled_languages,
    runtime_language_selection_enabled,
    translate,
)
from content_locales import admin_label
from system_messages import (
    ADDRESSING_STYLES,
    SYSTEM_MESSAGE_PAGE_SIZE,
    normalize_addressing_style,
    system_message_authoring_locales,
    system_message_catalog_for_platform,
    system_message_callback_data,
    system_message_page_count,
)


def should_show_test_button(test_config) -> bool:
    return bool(test_config and test_config.is_enabled)


def language_selection_keyboard(enabled_languages):
    builder = InlineKeyboardBuilder()
    for locale in normalize_enabled_languages(enabled_languages):
        builder.button(
            text=LOCALE_LABELS[locale],
            callback_data=f"select_telegram_language:{locale}",
        )
    builder.adjust(1)
    return builder.as_markup()


def language_settings_keyboard(enabled_languages):
    builder = InlineKeyboardBuilder()
    for locale in normalize_enabled_languages(enabled_languages):
        builder.button(
            text=LOCALE_LABELS[locale],
            callback_data=f"settings_select_language:{locale}",
        )
    builder.adjust(1)
    return builder.as_markup()


async def main_client_keyboard(user_id: int | None = None):
    async with async_session_maker() as session:
        user = await session.get(User, user_id) if user_id is not None else None
        general_config = await session.get(BotGeneralConfig, 1)
        locale = resolve_effective_locale(
            getattr(user, "telegram_language_code", None),
            getattr(general_config, "telegram_default_language", "ru"),
            runtime_language_selection_enabled(general_config),
            runtime_enabled_languages(general_config),
        )
        stmt = select(Content).where(
            Content.is_visible == True,
            Content.key.not_in(['disclaimer', 'test_results', 'test_intro', 'secret_test_outro', 'test_button'])
        ).order_by(Content.sort_order.asc())
        result = await session.execute(stmt)
        buttons = result.scalars().all()

        sub_config = await session.get(SubscriptionConfig, 1)

        subscriptions_active = sub_config.subscriptions_enabled if sub_config else True
        topics_active = sub_config.topics_enabled if sub_config else True
        topics_btn_source = sub_config.topics_btn_name if sub_config else "📚 Темы диалога"
        topics_btn_name = translate(
            f"subscription_config.{sub_config.id}.topics_btn_name" if sub_config else "ui.button.topics",
            locale,
            fallback=topics_btn_source,
            source=topics_btn_source,
        )
        topics_on_top = sub_config.topics_btn_on_top if sub_config else False
        change_name_active = sub_config.change_name_button_enabled if sub_config else True
        referral_active = sub_config.referral_enabled if sub_config else False
        referral_btn_source = sub_config.referral_btn_name if sub_config else "👥 Пригласить друзей"
        referral_btn_name = translate(
            f"subscription_config.{sub_config.id}.referral_btn_name" if sub_config else "ui.button.referral",
            locale,
            fallback=referral_btn_source,
            source=referral_btn_source,
        )

        test_config = await session.get(TestConfig, 1)
        test_active = should_show_test_button(test_config)

        topic_stmt = select(Topic).where(Topic.is_active == True, Topic.show_in_main_menu == True).order_by(Topic.sort_order.asc(), Topic.id.asc())
        topic_res = await session.execute(topic_stmt)
        menu_topics = topic_res.scalars().all()

    keyboard_rows = []

    buttons = [item for item in buttons if translate(f"content.{item.key}.button_title", locale, fallback=item.button_title, source=item.button_title or "")]
    menu_topics = [item for item in menu_topics if translate(f"topic.{item.id}.name", locale, fallback=item.name, source=item.name or "")]
    from content_menu import remember_menu
    await remember_menu(user_id, [
        (translate(f"content.{item.key}.button_title", locale, fallback=item.button_title, source=item.button_title or ""), "content", item.key)
        for item in buttons
    ] + [
        (translate(f"topic.{item.id}.name", locale, fallback=item.name, source=item.name or ""), "topic", item.id)
        for item in menu_topics
    ], session_maker=async_session_maker)

    if topics_active and topics_on_top:
        keyboard_rows.append([KeyboardButton(text=topics_btn_name)])

    content_rows = [
        [
            KeyboardButton(
                text=translate(
                    f"content.{btn.key}.button_title",
                    locale,
                    fallback=btn.button_title,
                    source=btn.button_title,
                )
            )
            for btn in buttons[i:i + 2]
        ]
        for i in range(0, len(buttons), 2)
    ]
    keyboard_rows.extend(content_rows)

    topic_rows = [
        [
            KeyboardButton(
                text=translate(
                    f"topic.{topic.id}.name",
                    locale,
                    fallback=topic.name,
                    source=topic.name,
                )
            )
            for topic in menu_topics[i:i + 2]
        ]
        for i in range(0, len(menu_topics), 2)
    ]
    keyboard_rows.extend(topic_rows)

    static_row = []
    if test_active:
        static_row.append(KeyboardButton(text=translate("ui.button.test", locale, fallback="📝 Пройти тест")))
    if subscriptions_active:
        static_row.append(KeyboardButton(text=translate("ui.button.subscription", locale, fallback="⭐️ Подписка")))

    if static_row:
        keyboard_rows.append(static_row)

    if referral_active:
        keyboard_rows.append([KeyboardButton(text=referral_btn_name)])

    last_static_row = []
    if topics_active and not topics_on_top:
        last_static_row.append(KeyboardButton(text=topics_btn_name))

    if last_static_row:
        keyboard_rows.append(last_static_row)

    bottom_row = []
    if change_name_active:
        bottom_row.append(KeyboardButton(text=translate("ui.button.settings", locale, fallback="⚙️ Настройки")))
    bottom_row.append(KeyboardButton(text=translate("ui.button.new_dialogue", locale, fallback="🗑️ Новый диалог")))
    keyboard_rows.append(bottom_row)

    full_keyboard = [row for row in keyboard_rows if row]
    return ReplyKeyboardMarkup(keyboard=full_keyboard, resize_keyboard=True)


def admin_panel_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="📊 Статистика", callback_data="admin_stats")
    builder.button(text="👥 Клиенты", callback_data="admin_clients_page_0")
    builder.button(text="⚙️ Общие настройки", callback_data="admin_general_settings")
    builder.button(text="🧩 Управление Тестом", callback_data="admin_test_menu")
    builder.button(text="⚙️ Автоматизации", callback_data="automation_menu")
    builder.button(text="🤖 Настройки ИИ", callback_data="admin_ai_settings")
    builder.button(text="⭐️ Подписки", callback_data="admin_subscriptions")
    builder.button(text="📚 База знаний", callback_data="admin_kb_page_0")
    builder.button(text="🎨 Медиа-коллекции", callback_data="admin_collections_page_0")
    builder.button(text="✏️ Контент", callback_data="admin_content")
    builder.button(text="💬 Темы диалогов", callback_data="admin_topics_page_0")
    builder.button(text="🎛️ Кнопки меню", callback_data="admin_manage_buttons")
    builder.button(text="👮‍♂️ Администраторы", callback_data="admin_manage_admins")
    builder.button(text="✉️ Рассылка", callback_data="admin_mailing_menu")
    builder.button(text="🔁 Перезагрузить бота", callback_data="admin_restart_bot")
    builder.adjust(2)
    return builder.as_markup()


def admin_test_menu_keyboard(config_or_enabled):
    builder = InlineKeyboardBuilder()
    is_enabled = config_or_enabled if isinstance(config_or_enabled, bool) else bool(config_or_enabled.is_enabled)
    show_progress = True if isinstance(config_or_enabled, bool) else bool(getattr(config_or_enabled, "show_progress", True))
    secret_test_enabled = True if isinstance(config_or_enabled, bool) else bool(getattr(config_or_enabled, "secret_test_enabled", True))
    formulas_enabled = False if isinstance(config_or_enabled, bool) else bool(getattr(config_or_enabled, "formulas_enabled", False))
    input_mode = "all" if isinstance(config_or_enabled, bool) else (getattr(config_or_enabled, "interpretation_input_mode", "all") or "all")
    status_text = "✅ Включен" if is_enabled else "❌ Выключен"
    progress_text = "✅ Да" if show_progress else "❌ Нет"
    secret_text = "✅ Да" if secret_test_enabled else "❌ Нет"
    formulas_text = "✅ Да" if formulas_enabled else "❌ Нет"
    if input_mode == "formulas":
        mode_text = "только формулы"
    elif input_mode == "selected":
        mode_text = "выбранные"
    else:
        mode_text = "вопросы и ответы"

    builder.button(text=f"Статус теста: {status_text}", callback_data="admin_test_toggle_status")
    builder.button(text=f"Прогресс: {progress_text}", callback_data="admin_test_toggle_progress")
    builder.button(text=f"Секретные вопросы: {secret_text}", callback_data="admin_test_toggle_secret_test")
    builder.button(text=f"Формулы: {formulas_text}", callback_data="admin_test_toggle_formulas")
    builder.button(text=f"В интерпретацию: {mode_text}", callback_data="admin_test_toggle_input_mode")
    builder.button(text="🎯 Выбранные переменные", callback_data="admin_test_set_selected_vars")
    if not isinstance(config_or_enabled, bool):
        separate_enabled = bool(getattr(config_or_enabled, "separate_result_prompt_enabled", False))
        separate_text = "✅ Да" if separate_enabled else "❌ Нет"
        result_final = bool(getattr(config_or_enabled, "result_prompt_is_final", False))
        result_final_text = "✅ Да" if result_final else "❌ Нет"
        builder.button(text=f"Отдельный промпт результата: {separate_text}", callback_data="admin_test_toggle_separate_prompt")
        builder.button(text=f"Промпт результата выдаёт итог: {result_final_text}", callback_data="admin_test_toggle_result_prompt_final")
        builder.button(text="📝 Промпт результата", callback_data="admin_edit_result_prompt")
    builder.button(text="✏️ Приветствие теста", callback_data="edit_content_test_intro")
    builder.button(text="✏️ Результаты теста", callback_data="edit_content_test_results")
    builder.button(text="✏️ Финал секретного теста", callback_data="edit_content_secret_test_outro")
    builder.button(text="📝 Промпт теста", callback_data="admin_edit_test_prompt")
    builder.button(text="📥 Загрузить вопросы", callback_data="admin_upload_questions")
    builder.button(text="❓ Вопросы теста", callback_data="admin_test_questions")
    builder.button(text="📐 Загрузить формулы", callback_data="admin_upload_formulas")
    builder.button(text="🔐 Секретные вопросы", callback_data="admin_secret_questions")
    builder.button(text="📖 Истории/Кейсы", callback_data="admin_case_studies_page_0")
    builder.button(text="🔗 Настройка ссылок", callback_data="admin_test_links")
    builder.button(text="⬅️ В админ-панель", callback_data="admin_panel")
    builder.adjust(1)
    return builder.as_markup()


def admin_general_settings_keyboard(config, addressing_style=None):
    builder = InlineKeyboardBuilder()
    fields = (
        ("name", "Имя", bool(getattr(config, "profile_collect_name", True))),
        ("gender", "Пол", bool(getattr(config, "profile_collect_gender", True))),
        ("age", "Возраст", bool(getattr(config, "profile_collect_age", False))),
        ("language", "Язык", runtime_language_selection_enabled(config)),
    )
    for field, title, enabled in fields:
        status = "✅ запрашивать" if enabled else "❌ не запрашивать"
        callback_data = (
            "admin_general_toggle_language_selection"
            if field == "language"
            else f"admin_general_toggle_profile_{field}"
        )
        builder.button(
            text=f"{title}: {status}",
            callback_data=callback_data,
        )
    processing_enabled = bool(getattr(config, "ai_processing_message_enabled", False))
    processing_status = "✅ включено" if processing_enabled else "❌ выключено"
    builder.button(
        text=f"Сообщение во время ожидания ответа: {processing_status}",
        callback_data="admin_general_toggle_ai_processing_message",
    )
    addressing_style = normalize_addressing_style(
        addressing_style if addressing_style is not None else getattr(config, "addressing_style", "informal")
    )
    builder.button(
        text=f"Обращение: ✅ {'Ты' if addressing_style == 'informal' else 'Вы'}",
        callback_data="admin_general_toggle_addressing_style",
    )
    reset_topic_on_start = bool(getattr(config, "reset_topic_on_start", False))
    reset_start_status = "✅ ВКЛ" if reset_topic_on_start else "❌ ВЫКЛ"
    builder.button(
        text=f"Возврат в основной диалог по /start: {reset_start_status}",
        callback_data="admin_general_toggle_reset_topic_on_start",
    )
    builder.button(
        text="💬 Системные сообщения",
        callback_data="admin_system_messages",
    )
    builder.button(
        text="🎨 Медиаколлекции основного диалога",
        callback_data="admin_main_collections_page_0",
    )
    builder.button(text="🌐 Языки", callback_data="admin_language_settings")
    builder.button(text="⬅️ В админ-панель", callback_data="admin_panel")
    builder.adjust(1)
    return builder.as_markup()


def admin_system_messages_keyboard(
    locale: str = "ru",
    page: int = 0,
    *,
    multilingual_enabled: bool = True,
    active_locales: tuple[str, ...] | None = None,
):
    available_locales = system_message_authoring_locales(
        "telegram",
        multilingual_enabled=multilingual_enabled,
    )
    normalized_locale = locale if locale in available_locales else "ru"
    definitions = system_message_catalog_for_platform("telegram")
    total_pages = system_message_page_count("telegram")
    current_page = max(0, min(page, total_pages - 1))
    start = current_page * SYSTEM_MESSAGE_PAGE_SIZE
    rows = [
        [InlineKeyboardButton(
            text=definition.title,
            callback_data=system_message_callback_data("d", definition.key, normalized_locale, page=current_page),
        )]
        for definition in definitions[start:start + SYSTEM_MESSAGE_PAGE_SIZE]
    ]
    if len(available_locales) > 1:
        active_set = set(active_locales) if active_locales is not None else set(available_locales)

        def locale_prefix(item: str) -> str:
            if item == normalized_locale:
                return "✅ "
            if active_locales is None:
                return ""
            if item in active_set:
                return "🟢 "
            return "⚪ "

        rows.append([
            InlineKeyboardButton(
                text=f"{locale_prefix(item)}{item.upper()}",
                callback_data=system_message_callback_data("l", locale=item, page=current_page),
            )
            for item in available_locales
        ])
    navigation = []
    if current_page > 0:
        navigation.append(InlineKeyboardButton(
            text="⬅️ Назад",
            callback_data=system_message_callback_data("p", locale=normalized_locale, page=current_page - 1),
        ))
    if current_page < total_pages - 1:
        navigation.append(InlineKeyboardButton(
            text="Далее ➡️",
            callback_data=system_message_callback_data("p", locale=normalized_locale, page=current_page + 1),
        ))
    if navigation:
        rows.append(navigation)
    rows.append([InlineKeyboardButton(text="⬅️ Назад к общим настройкам", callback_data="admin_general_settings")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def admin_system_message_detail_keyboard(
    key: str,
    locale: str,
    page: int = 0,
    *,
    processing_text_explicit: bool = False,
):
    rows = []
    if key == "ui.ai.processing_default" and processing_text_explicit:
        rows.append([
            InlineKeyboardButton(
                text="👁 Просмотр",
                callback_data=system_message_callback_data("v", key, locale, "informal", page),
            ),
            InlineKeyboardButton(
                text="✏️ Изменить",
                callback_data=system_message_callback_data("e", key, locale, "informal", page),
            ),
        ])
    else:
        for style in ADDRESSING_STYLES:
            style_label = "Ты" if style == "informal" else "Вы"
            rows.append([InlineKeyboardButton(
                text=f"👁 Просмотр «{style_label}»",
                callback_data=system_message_callback_data("v", key, locale, style, page),
            ), InlineKeyboardButton(
                text=f"✏️ Изменить «{style_label}»",
                callback_data=system_message_callback_data("e", key, locale, style, page),
            )])
            rows.append([InlineKeyboardButton(
                text=f"↩️ Восстановить «{style_label}» по умолчанию",
                callback_data=system_message_callback_data("r", key, locale, style, page),
            )])
    if key == "ui.ai.processing_default":
        rows.append([InlineKeyboardButton(
            text=(
                "🔀 Включить варианты по языку и обращению"
                if processing_text_explicit
                else "🔀 Включить единый текст"
            ),
            callback_data=system_message_callback_data(
                "m0" if processing_text_explicit else "m1",
                key,
                locale,
                page=page,
            ),
        )])
    rows.append([InlineKeyboardButton(
        text="⬅️ К списку сообщений",
        callback_data=system_message_callback_data("p", locale=locale, page=page),
    )])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def admin_system_message_preview_keyboard(key: str, locale: str, style: str, page: int = 0):
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(
            text="⬅️ Назад к сообщению",
            callback_data=system_message_callback_data("d", key, locale, page=page),
        ),
    ]])


def admin_system_message_draft_keyboard(key: str, locale: str, style: str, page: int = 0):
    return InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(
            text="💾 Сохранить",
            callback_data=system_message_callback_data("s", key, locale, style, page),
        ),
        InlineKeyboardButton(
            text="Отмена",
            callback_data=system_message_callback_data("c", key, locale, style, page),
        ),
    ]])


def admin_language_settings_keyboard(config, readiness=None):
    builder = InlineKeyboardBuilder()
    selector_enabled = runtime_language_selection_enabled(config)
    authoring_enabled = bool(getattr(config, "multilingual_authoring_enabled", False))

    builder.button(
        text=f"🌐 Мультиязычность: {'ВКЛ' if authoring_enabled else 'ВЫКЛ'}",
        callback_data="admin_toggle_multilingual_authoring",
    )

    if authoring_enabled:
        builder.button(
            text=(
                "⛔ Запретить пользователям выбирать язык"
                if selector_enabled
                else "✅ Разрешить пользователям выбирать язык"
            ),
            callback_data="admin_language_toggle_selector",
        )
    else:
        builder.button(
            text="🔒 Выбор языка неактивен до включения мультиязычности",
            callback_data="admin_language_settings",
        )
    for locale in SUPPORTED_TELEGRAM_LOCALES:
        builder.button(
            text=f"⚙️ {LOCALE_LABELS[locale]}",
            callback_data=f"admin_language_locale_{locale}",
        )
    builder.button(
        text="🔎 Проверка готовности переводов",
        callback_data="admin_translation_audit",
    )
    builder.button(
        text="↩️ Вернуть только русский",
        callback_data="admin_language_ru_only",
    )
    builder.button(text="⬅️ Назад", callback_data="admin_general_settings")
    builder.adjust(1)
    return builder.as_markup()


def admin_language_locale_keyboard(config, locale, readiness):
    builder = InlineKeyboardBuilder()
    enabled = set(
        normalize_enabled_languages(
            getattr(config, "telegram_enabled_languages", '["ru"]')
        )
    )
    locale_code = locale.upper()

    if locale in (set(SUPPORTED_TELEGRAM_LOCALES) - {"ru"}):
        builder.button(
            text=f"📤 Экспорт {locale_code}",
            callback_data=f"admin_translation_export_{locale}",
        )
        builder.button(
            text=f"📥 Импорт {locale_code}",
            callback_data=f"admin_translation_import_{locale}",
        )
        builder.button(
            text=f"🔎 Проверить {locale_code}",
            callback_data=f"admin_translation_audit_{locale}",
        )
        if locale in enabled:
            builder.button(
                text=f"🚫 Выключить {locale_code}",
                callback_data=f"admin_language_toggle_{locale}",
            )
        elif readiness.get("ready"):
            builder.button(
                text=f"✅ Включить {locale_code}",
                callback_data=f"admin_language_toggle_{locale}",
            )
    builder.button(text="⬅️ Назад", callback_data="admin_language_settings")
    builder.adjust(1)
    return builder.as_markup()


def admin_translation_readiness_keyboard():
    builder = InlineKeyboardBuilder()
    for locale in tuple(item for item in SUPPORTED_TELEGRAM_LOCALES if item != "ru"):
        locale_code = locale.upper()
        builder.button(
            text=f"📤 Экспорт {locale_code}",
            callback_data=f"admin_translation_export_{locale}",
        )
        builder.button(
            text=f"📥 Импорт {locale_code}",
            callback_data=f"admin_translation_import_{locale}",
        )
    builder.button(text="⬅️ Назад", callback_data="admin_language_settings")
    builder.adjust(1)
    return builder.as_markup()


def admin_translation_import_confirmation_keyboard(locale: str):
    builder = InlineKeyboardBuilder()
    builder.button(
        text=f"✅ Подтвердить импорт {locale.upper()}",
        callback_data="admin_translation_import_confirm",
    )
    builder.button(
        text="❌ Отмена",
        callback_data="admin_translation_import_cancel",
    )
    builder.adjust(1)
    return builder.as_markup()


def admin_translation_import_upload_keyboard(locale: str):
    builder = InlineKeyboardBuilder()
    builder.button(
        text=f"❌ Отмена импорта {locale.upper()}",
        callback_data="admin_translation_import_cancel",
    )
    builder.adjust(1)
    return builder.as_markup()


def admin_language_ru_only_confirmation_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(
        text="✅ Вернуть только русский",
        callback_data="admin_language_ru_only_confirm",
    )
    builder.button(
        text="❌ Отмена",
        callback_data="admin_language_ru_only_cancel",
    )
    builder.adjust(1)
    return builder.as_markup()

def admin_test_links_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="✏️ Username Админа (ЛС)", callback_data="set_test_link_admin")
    builder.button(text="✏️ Ссылка на Марафон", callback_data="set_test_link_marathon")
    builder.button(text="⬅️ Назад", callback_data="admin_test_menu")
    builder.adjust(1)
    return builder.as_markup()


def admin_secret_questions_keyboard(questions: list):
    builder = InlineKeyboardBuilder()
    for q in questions:
        builder.button(text=f"🗑️ {admin_label('secret_test_question', q, 'text')[:45]}...", callback_data=f"delete_secret_q_{q.id}")

    builder.button(text="➕ Добавить вопрос", callback_data="add_secret_question")
    builder.button(text="⬅️ Назад", callback_data="admin_test_menu")
    builder.adjust(1)
    return builder.as_markup()


def admin_case_studies_keyboard(cases: list, page: int, total_pages: int):
    builder = InlineKeyboardBuilder()
    for case in cases:
        builder.button(text=f"🗑️ Кейс #{case.id} ({case.text[:20]}...)", callback_data=f"delete_case_{case.id}")

    nav_buttons = []
    if page > 0:
        nav_buttons.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_case_studies_page_{page - 1}"))
    nav_buttons.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav_buttons.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_case_studies_page_{page + 1}"))

    if nav_buttons:
        builder.row(*nav_buttons)

    builder.row(InlineKeyboardButton(text="➕ Добавить кейс", callback_data="add_case_study"))
    builder.row(InlineKeyboardButton(text="⬅️ Назад", callback_data="admin_test_menu"))
    return builder.as_markup()

def ai_settings_keyboard(current_provider: str):
    providers = {
        "Deepseek": "ai_provider_Deepseek",
        "Claude": "ai_provider_Claude",
        "Gemini": "ai_provider_Gemini",
        "KIE": "ai_provider_KIE",
        "OpenAI": "ai_provider_OpenAI",
        "OpenRouter": "ai_provider_OpenRouter",
        "Perplexity": "ai_provider_Perplexity",
    }
    builder = InlineKeyboardBuilder()
    for name, data in providers.items():
        text = f"✅ {name}" if name == current_provider else name
        builder.button(text=text, callback_data=data)
    builder.button(text="⚙️ Провайдеры и модели", callback_data="admin_ai_keys")
    builder.button(text="📝 Изменить системный промпт", callback_data="admin_edit_system_prompt")
    builder.button(text="🧩 Общий блок для тем", callback_data="admin_edit_shared_prompt_block")
    builder.button(text="📦 Служебный блок промпта", callback_data="admin_edit_service_prompt_block")
    builder.button(text="📜 Логи запросов ИИ", callback_data="admin_ai_logs_0_all")
    builder.button(text="⬅️ Назад", callback_data="admin_panel")
    builder.adjust(1)
    return builder.as_markup()


def deepseek_thinking_keyboard():
    return model_reasoning_keyboard()


def mask_api_key(value: str | None) -> str:
    if not value:
        return "Не задан"
    if len(value) <= 8:
        return "••••"
    return f"{value[:4]}...{value[-4:]}"


def ai_keys_models_keyboard(current_transcription_provider: str, context_first: int, context_recent: int,
                            current_vision_provider: str, current_vision_model: str,
                            image_generation_provider: str, image_generation_model: str,
                            image_edit_provider: str, image_edit_model: str,
                            kie_credit_alert_threshold: float,
                            temperature: float = 0.7, memory_mode: str = "reset",
                            fallback_provider: str | None = None, fallback_model: str | None = None,
                            allow_fallback: bool = False,
                            use_proxy: bool = True,
                            api_keys: dict[str, str | None] | None = None,
                            allow_vision_fallback: bool = False,
                            vision_fallback_provider: str | None = None,
                            vision_fallback_model: str | None = None,
                            current_provider: str | None = None,
                            current_model: str | None = None,
                            max_output_tokens: int | None = None,
                            deepseek_thinking_enabled: bool | None = None):
    def short_model(model: str, limit: int = 16) -> str:
        if len(model) <= limit:
            return model
        return f"{model[:limit - 1]}…"

    builder = InlineKeyboardBuilder()

    api_keys = api_keys or {}
    builder.button(text=f"🔑 Deepseek: {mask_api_key(api_keys.get('Deepseek'))}", callback_data="set_key_Deepseek")
    builder.button(text=f"🔑 Claude: {mask_api_key(api_keys.get('Claude'))}", callback_data="set_key_Claude")
    builder.button(text=f"🔑 Gemini: {mask_api_key(api_keys.get('Gemini'))}", callback_data="set_key_Gemini")
    builder.button(text=f"🔑 KIE: {mask_api_key(api_keys.get('KIE'))}", callback_data="set_key_KIE")
    builder.button(text=f"🔑 OpenAI: {mask_api_key(api_keys.get('OpenAI'))}", callback_data="set_key_OpenAI")
    builder.button(text=f"🔑 OpenRouter: {mask_api_key(api_keys.get('OpenRouter'))}", callback_data="set_key_OpenRouter")
    builder.button(text=f"🔑 Perplexity: {mask_api_key(api_keys.get('Perplexity'))}", callback_data="set_key_Perplexity")
    builder.button(text=f"🔑 Deepgram: {mask_api_key(api_keys.get('Deepgram'))}", callback_data="set_key_Deepgram")

    builder.button(text="🧠 Deepseek", callback_data="view_models_Deepseek")
    builder.button(text="🧠 Claude", callback_data="view_models_Claude")
    builder.button(text="🧠 Gemini", callback_data="view_models_Gemini")
    builder.button(text="🧠 KIE", callback_data="view_models_KIE")
    builder.button(text="🧠 OpenAI", callback_data="view_models_OpenAI")
    builder.button(text="🧠 OpenRouter", callback_data="view_models_OpenRouter")
    builder.button(text="🧠 Perplexity", callback_data="view_models_Perplexity")
    deepgram_model = DEEPGRAM_DEFAULT_MODEL
    if str(current_transcription_provider).startswith("Deepgram / "):
        deepgram_model = str(current_transcription_provider).split(" / ", 1)[1] or deepgram_model
    builder.button(text="🗣️ Deepgram", callback_data="view_models_Deepgram")

    builder.button(text="💬 Основной чат", callback_data="admin_ai_main_chat")
    builder.button(text="🔄 Резерв текста", callback_data="admin_ai_text_fallback")
    builder.button(text="🎙 Аудио", callback_data="admin_ai_audio")
    builder.button(text="🖼 Vision", callback_data="admin_ai_vision")
    builder.button(text="🛡 Vision резерв", callback_data="admin_ai_vision_fallback")
    builder.button(text="🎨 Генерация изображений", callback_data="admin_ai_image_generation")
    builder.button(text="✏️ Редактирование изображений", callback_data="admin_ai_image_edit")
    builder.button(text="⚙️ Общие настройки", callback_data="admin_ai_common")
    builder.button(text="⬅️ Назад", callback_data="admin_ai_settings")
    builder.adjust(2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1)
    return builder.as_markup()


def model_selection_keyboard(
    provider: str,
    models: dict,
    channel: str = "chat",
    back_callback: str | None = None,
    current_model: str | None = None,
):
    builder = InlineKeyboardBuilder()
    for model_key, model_info in models.items():
        name = model_info['name']
        is_selected = (
            current_model == model_key
            or (current_model and (name == current_model or model_key.endswith(f"/{current_model}")))
        )
        button_text = f"✅ {name}" if is_selected and not name.startswith("✅") else name
        builder.button(
            text=button_text,
            callback_data=build_telegram_model_callback_data(provider, channel, model_key),
        )
    builder.button(
        text="⬅️ Назад",
        callback_data=back_callback or ("admin_ai_keys" if channel == "chat" else "admin_ai_keys"),
    )
    builder.adjust(1)
    return builder.as_markup()


def perplexity_category_keyboard(
    channel: str = "chat",
    back_callback: str | None = None,
    presets_callback: str = "ai_ppx_presets",
    models_callback: str = "ai_ppx_models:0",
) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    builder.button(text="⚡ Пресеты поиска", callback_data=presets_callback)
    builder.button(text="🤖 Прямые модели", callback_data=models_callback)
    builder.button(text="⬅️ Назад", callback_data=back_callback or f"view_models_{PROVIDER_PERPLEXITY}")
    builder.adjust(1)
    return builder.as_markup()


def perplexity_presets_keyboard(
    current_model: str | None = None,
    channel: str = "chat",
    back_callback: str | None = None,
) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    for mode in PERPLEXITY_MODES:
        info = PERPLEXITY_MODE_INFO.get(mode, {})
        name = info.get("name", mode)
        mark = " ✅" if current_model == mode else ""
        button_text = f"{name}{mark}"
        builder.button(
            text=button_text,
            callback_data=build_telegram_model_callback_data(PROVIDER_PERPLEXITY, channel, mode),
        )
    builder.button(text="⬅️ Назад", callback_data=back_callback or f"view_models_{PROVIDER_PERPLEXITY}")
    builder.adjust(1)
    return builder.as_markup()


def perplexity_models_keyboard(
    current_model: str | None = None,
    models: list[str] | None = None,
    page: int = 0,
    page_size: int = 10,
    channel: str = "chat",
    back_callback: str | None = None,
    callback_prefix: str = "ai_ppx_models:",
) -> InlineKeyboardMarkup:
    models_list = list(models or [])
    total_models = len(models_list)
    total_pages = max(1, (total_models + page_size - 1) // page_size) if total_models > 0 else 1
    page = max(0, min(page, total_pages - 1))
    start_idx = page * page_size
    page_models = models_list[start_idx : start_idx + page_size]

    builder = InlineKeyboardBuilder()
    for model_id in page_models:
        label = get_perplexity_model_label(model_id)
        mark = " ✅" if current_model == model_id else ""
        button_text = f"{label}{mark}"
        builder.button(
            text=button_text,
            callback_data=build_telegram_model_callback_data(PROVIDER_PERPLEXITY, channel, model_id),
        )
    builder.adjust(1)

    if total_models > 0 and total_pages > 1:
        nav_buttons = []
        if page > 0:
            nav_buttons.append(InlineKeyboardButton(text="⬅️ Назад", callback_data=f"{callback_prefix}{page - 1}"))
        if page < total_pages - 1:
            nav_buttons.append(InlineKeyboardButton(text="Далее ➡️", callback_data=f"{callback_prefix}{page + 1}"))
        if nav_buttons:
            builder.row(*nav_buttons)

    builder.row(InlineKeyboardButton(text="К настройкам", callback_data=back_callback or f"view_models_{PROVIDER_PERPLEXITY}"))
    return builder.as_markup()


def provider_model_settings_keyboard(
    provider: str,
    *,
    model: str | None = None,
    show_reasoning: bool,
    show_temperature: bool,
    transcription_only: bool = False,
    show_proxy: bool = False,
) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    if provider == PROVIDER_PERPLEXITY:
        builder.button(text="⚡ Пресеты поиска", callback_data="ai_ppx_presets")
        builder.button(text="🤖 Прямые модели", callback_data="ai_ppx_models:0")
    else:
        builder.button(text="🤖 Выбрать модель", callback_data=f"view_provider_models_{provider}")
    if not transcription_only:
        builder.button(text="📏 Max tokens", callback_data=f"model_setting_max_tokens_{provider}")
        if show_reasoning:
            reasoning_callback = f"model_setting_reasoning_{provider}"
            if model and canonical_provider_name(provider) == PROVIDER_OPENROUTER:
                reasoning_callback = f"model_setting_reasoning_{build_reasoning_callback_token(provider, model, 'auto')}"
            builder.button(text="🧠 Reasoning", callback_data=reasoning_callback)
        if show_temperature:
            builder.button(text="🌡 Temperature", callback_data=f"model_setting_temperature_{provider}")
        if show_proxy:
            builder.button(text="🌍 Proxy", callback_data="admin_ai_deepseek_proxy")
    builder.button(text="🔑 API-ключ", callback_data=f"model_setting_api_key_{provider}")
    builder.button(text="⬅️ Назад", callback_data="admin_ai_keys")
    builder.adjust(1)
    return builder.as_markup()


def model_settings_keyboard(*, show_reasoning: bool, show_temperature: bool) -> InlineKeyboardMarkup:
    return provider_model_settings_keyboard(
        "Deepseek",
        show_reasoning=show_reasoning,
        show_temperature=show_temperature,
    )


def model_reasoning_keyboard(
    provider: str = "Deepseek",
    model: str | None = None,
    modes: tuple[str, ...] | None = None,
    back_callback: str | None = None,
    callback_prefix: str = "model_reasoning_",
) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    values = tuple(modes) if modes is not None else reasoning_callback_modes(provider, model)
    labels = {
        "auto": "Авто",
        "none": "Выкл",
        "enabled": "Вкл",
        "low": "Low",
        "medium": "Medium",
        "high": "High",
        "max": "Max",
    }
    for value in values:
        if model and canonical_provider_name(provider) == PROVIDER_OPENROUTER:
            callback_data = f"{callback_prefix}{build_reasoning_callback_token(provider, model, value)}"
        else:
            callback_data = f"{callback_prefix}{provider}_{value}"
        builder.button(text=labels.get(value, value), callback_data=callback_data)
    builder.button(text="⬅️ Назад", callback_data=back_callback or f"view_models_{provider}")
    builder.adjust(1)
    return builder.as_markup()


def clients_paginator_keyboard(page: int, total_pages: int, clients: list, is_searching: bool = False,
                               export_mode: bool = False, selected_ids: list = None):
    if selected_ids is None:
        selected_ids = []

    builder = InlineKeyboardBuilder()
    for client in clients:
        status = "✅ " if client.id in selected_ids else ""
        cb_data = (
            f"toggle_export_{client.id}_{page}"
            if export_mode
            else f"view_client_{client.id}_page_{page}"
        )
        if is_max_user_id(client.id):
            builder.button(text=f"{status}{max_client_list_label(client)}", callback_data=cb_data)
        else:
            display_name = client.name or client.first_name
            builder.button(text=f"{status}{display_name} (@{client.username or 'N/A'})", callback_data=cb_data)

    builder.adjust(1)

    nav_buttons = []
    prefix = "admin_export_page_" if export_mode else "admin_clients_page_"

    if page > 0:
        nav_buttons.append(InlineKeyboardButton(text="⬅️", callback_data=f"{prefix}{page - 1}"))
    nav_buttons.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav_buttons.append(InlineKeyboardButton(text="➡️", callback_data=f"{prefix}{page + 1}"))

    builder.row(*nav_buttons)

    if export_mode:
        builder.row(InlineKeyboardButton(text="☑️ Выбрать всех (кроме админов)", callback_data="export_select_all_no_admins"))
        builder.row(
            InlineKeyboardButton(text="📥 Экспортировать выбранных", callback_data="admin_export_confirm_options"))
        builder.row(InlineKeyboardButton(text="📥 Экспортировать ВСЕХ", callback_data="admin_export_all_confirm"))
        builder.row(InlineKeyboardButton(text="❌ Отмена", callback_data="admin_clients_reset_export"))
    else:
        if is_searching:
            builder.row(InlineKeyboardButton(text="❌ Сбросить поиск", callback_data="admin_clients_reset_search"))
        else:
            builder.row(InlineKeyboardButton(text="🔍 Поиск", callback_data="admin_clients_start_search"))

        builder.row(InlineKeyboardButton(text="📦 Режим экспорта истории", callback_data="admin_export_mode_start"))
        builder.row(InlineKeyboardButton(text="🧩 Режим экспорта метаданных", callback_data="admin_metadata_export_mode_start"))
        builder.row(InlineKeyboardButton(text="⬅️ В админ-панель", callback_data="admin_panel"))

    return builder.as_markup()


def client_profile_keyboard(
    user_id: int,
    is_target_admin: bool,
    target_can_view: bool,
    is_owner: bool,
    list_page: int = 0,
):
    builder = InlineKeyboardBuilder()
    builder.button(text="💳 Платежная инфо", callback_data=f"client_payment_info_{user_id}")
    builder.button(text="📜 История диалога", callback_data=f"client_history_{user_id}")
    builder.button(text="📥 Скачать историю", callback_data=f"download_history_{user_id}")
    builder.button(text="🤖 Логи запросов ИИ", callback_data=f"admin_user_ai_logs_{user_id}_0_all")
    builder.button(text="✨ Итоговые метаданные (Merged)", callback_data=f"client_merged_metadata_{user_id}_0")
    builder.button(text="📜 История метаданных (Лог)", callback_data=f"client_metadata_{user_id}_0")
    builder.button(text="📥 Скачать метаданные", callback_data=f"download_metadata_{user_id}")
    builder.button(text="🧪 Результаты тестов", callback_data=f"client_test_attempts_{user_id}_0")
    builder.button(text="📥 Скачать результаты тестов", callback_data=f"download_test_attempts_{user_id}")
    builder.button(text="🎁 Сбросить промокоды", callback_data=f"reset_user_promos_{user_id}")
    builder.button(text="🔄 Сбросить подписку", callback_data=f"admin_reset_sub_{user_id}")
    builder.button(text="🗑️ Удалить историю", callback_data=f"admin_delete_client_history_{user_id}")
    builder.button(text="♻️ Сбросить аккаунт", callback_data=f"admin_reset_client_{user_id}")

    if is_owner and is_target_admin:
        btn_text = "❌ Забрать доступ к истории" if target_can_view else "✅ Дать доступ к истории"
        builder.button(text=btn_text, callback_data=f"toggle_history_access_{user_id}")

    builder.button(text="⬅️ К списку клиентов", callback_data=f"admin_clients_page_{max(0, int(list_page))}")
    builder.adjust(1)
    return builder.as_markup()


def knowledge_base_paginator_keyboard(page: int, total_pages: int, files: list):
    builder = InlineKeyboardBuilder()
    for file in files:
        builder.button(text=f"📥 {file.filename}", callback_data=f"download_kb_{file.id}")

        gen_status = "✅" if file.use_in_general_mode else "⭕️"
        builder.button(text=f"Gen: {gen_status}", callback_data=f"toggle_kb_general_{page}_{file.id}")

        builder.button(text="🗑️", callback_data=f"delete_kb_{file.id}")

    builder.adjust(3)

    nav_buttons = []
    if page > 0:
        nav_buttons.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_kb_page_{page - 1}"))
    nav_buttons.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav_buttons.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_kb_page_{page + 1}"))

    if nav_buttons:
        builder.row(*nav_buttons)

    builder.row(InlineKeyboardButton(text="➕ Добавить файл", callback_data="add_kb_file"))
    builder.row(InlineKeyboardButton(text="⬅️ Назад в админ-панель", callback_data="admin_panel"))
    return builder.as_markup()


async def content_management_keyboard():
    builder = InlineKeyboardBuilder()

    async with async_session_maker() as session:
        start_msg = await session.get(Content, "start_message")
        if start_msg:
            builder.button(text="✏️ Приветствие (/start)", callback_data="edit_content_start_message")

        menu_msg = await session.get(Content, "menu")
        if menu_msg:
            builder.button(text="✏️ Меню", callback_data="edit_content_menu")

        disclaimer_msg = await session.get(Content, "disclaimer")
        if disclaimer_msg:
            status = "✅" if disclaimer_msg.is_visible else "❌"
            builder.button(text=f"✏️ Дисклеймер {status}", callback_data="edit_content_disclaimer")

        test_only_keys = ("test_button", "test_intro", "test_results", "secret_test_outro", "menu")
        stmt = (
            select(Content)
            .where(Content.button_title != None, Content.key.notin_(test_only_keys))
            .order_by(Content.key)
        )
        result = await session.execute(stmt)
        content_items = result.scalars().all()

    for item in content_items:
        builder.button(text=f"✏️ {admin_label('content', item, 'button_title')}"[:64], callback_data=f"edit_content_{item.key}")

    builder.button(text="⬅️ Назад", callback_data="admin_panel")
    builder.adjust(1)
    return builder.as_markup()


def back_to_admin_panel():
    builder = InlineKeyboardBuilder()
    builder.button(text="⬅️ В админ-панель", callback_data="admin_panel")
    return builder.as_markup()


def back_to_previous_menu(callback_data: str):
    builder = InlineKeyboardBuilder()
    builder.button(text="⬅️ Назад", callback_data=f"cancel_state_{callback_data}")
    return builder.as_markup()


def back_to_client_profile(user_id: int):
    builder = InlineKeyboardBuilder()
    builder.button(text="⬅️ К профилю", callback_data=f"view_client_{user_id}")
    return builder.as_markup()

def finish_upload_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="✅ Завершить добавление", callback_data="finish_kb_upload")
    return builder.as_markup()


def balance_refilled_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="✅ Я пополнил баланс", callback_data="admin_balance_refilled")
    return builder.as_markup()


def user_history_keyboard(page: int, total_pages: int, for_admin_user_id: int | None = None):
    builder = InlineKeyboardBuilder()

    if for_admin_user_id:
        base_callback = f"admin_history_{for_admin_user_id}"
    else:
        base_callback = "user_history"

    nav_buttons = []

    if total_pages > 1:
        prev_page = page - 1 if page > 0 else total_pages - 1
        next_page = page + 1 if page < total_pages - 1 else 0

        nav_buttons.append(InlineKeyboardButton(text="⬅️ Назад", callback_data=f"{base_callback}_{prev_page}"))
        nav_buttons.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
        nav_buttons.append(InlineKeyboardButton(text="Вперёд ➡️", callback_data=f"{base_callback}_{next_page}"))
    else:
        nav_buttons.append(InlineKeyboardButton(text=f"1/1", callback_data="noop"))

    builder.row(*nav_buttons)

    if total_pages > 1:
        builder.row(
            InlineKeyboardButton(text="⏮ В начало", callback_data=f"{base_callback}_0"),
            InlineKeyboardButton(text="В конец ⏭", callback_data=f"{base_callback}_{total_pages - 1}"),
        )

    if for_admin_user_id:
        builder.row(InlineKeyboardButton(text="⬅️ К профилю", callback_data=f"view_client_{for_admin_user_id}"))

    return builder.as_markup()


def fixed_pagination_rows(page: int, total_pages: int, callback_for_page) -> list[list[InlineKeyboardButton]]:
    """Return the stable two-row navigation used by dialogue history screens."""
    total_pages = max(1, total_pages)
    page = max(0, min(page, total_pages - 1))
    if total_pages == 1:
        return [[InlineKeyboardButton(text="1/1", callback_data="noop")]]

    previous_page = page - 1 if page > 0 else total_pages - 1
    next_page = page + 1 if page < total_pages - 1 else 0
    return [
        [
            InlineKeyboardButton(text="⬅️ Назад", callback_data=callback_for_page(previous_page)),
            InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"),
            InlineKeyboardButton(text="Вперёд ➡️", callback_data=callback_for_page(next_page)),
        ],
        [
            InlineKeyboardButton(text="⏮ В начало", callback_data=callback_for_page(0)),
            InlineKeyboardButton(text="В конец ⏭", callback_data=callback_for_page(total_pages - 1)),
        ],
    ]

def confirm_delete_history_keyboard(token: str = "", locale: str = "ru"):
    builder = InlineKeyboardBuilder()
    confirm_data = f"delete_history_confirm:{token}" if token else "delete_history_confirm"
    cancel_data = f"delete_history_cancel:{token}" if token else "delete_history_cancel"
    builder.button(text=translate("ui.dialogue.confirm_delete", locale, fallback="Да, сбросить диалог"), callback_data=confirm_data)
    builder.button(text=translate("ui.dialogue.cancel_with_icon", locale, fallback="Отмена"), callback_data=cancel_data)
    return builder.as_markup()


def topic_reset_options_keyboard(token: str = "", locale: str = "ru"):
    builder = InlineKeyboardBuilder()
    keep_data = f"reset_topic_keep:{token}" if token else "reset_topic_keep"
    to_main_data = f"reset_topic_to_main:{token}" if token else "reset_topic_to_main"
    cancel_data = f"delete_history_cancel:{token}" if token else "delete_history_cancel"
    builder.button(text=translate("ui.dialogue.new_topic", locale, fallback="Да, сбросить диалог"), callback_data=keep_data)
    builder.button(text=translate("ui.dialogue.main_topic", locale, fallback="Перейти в основной диалог"), callback_data=to_main_data)
    builder.button(text=translate("ui.dialogue.cancel", locale, fallback="Отмена"), callback_data=cancel_data)
    builder.adjust(1)
    return builder.as_markup()


def confirm_disclaimer_keyboard(locale: str = "ru"):
    builder = InlineKeyboardBuilder()
    builder.button(
        text=translate("ui.profile.disclaimer_accept", locale, fallback="✅ Я понимаю и принимаю"),
        callback_data="disclaimer_accepted",
    )
    return builder.as_markup()


def confirm_delete_kb_keyboard(file_id: int):
    builder = InlineKeyboardBuilder()
    builder.button(text="✅ Да, удалить навсегда", callback_data=f"confirm_delete_kb_{file_id}")
    builder.button(text="❌ Нет, отмена", callback_data="admin_kb_page_0")
    builder.adjust(1)
    return builder.as_markup()


def content_editing_keyboard(content_key: str, media_items: list, content_order: str = 'media_top',
                             is_visible: bool = True):
    builder = InlineKeyboardBuilder()

    order_text = "🖼 Медиа сверху ⬇️ Текст снизу" if content_order == 'media_top' else "📝 Текст сверху ⬇️ Медиа снизу"
    builder.button(text=order_text, callback_data=f"toggle_order_{content_key}")

    visibility_text = "👁 Скрыть раздел" if is_visible else "👁 Показать раздел"
    builder.button(text=visibility_text, callback_data=f"toggle_content_visibility_{content_key}")

    if content_key == 'start_message':
        builder.button(text="🔘 Название кнопки действия", callback_data=f"edit_content_btn_text_{content_key}")
        builder.button(text="📩 Текст кнопки действия", callback_data=f"edit_content_btn_payload_{content_key}")
        builder.button(text="🗑️ Удалить кнопку действия", callback_data=f"clear_content_btn_{content_key}")

    for index, media in enumerate(media_items):
        file_type_emoji = "🖼️" if media['type'] == 'photo' else "📹"
        builder.button(
            text=f"❌ Удалить {file_type_emoji} #{index + 1}",
            callback_data=f"delete_media_{content_key}_{index}"
        )

    builder.adjust(1)

    builder.row(
        InlineKeyboardButton(text="✅ Сохранить и выйти", callback_data=f"save_content_{content_key}"),
        InlineKeyboardButton(text="❌ Отмена", callback_data=f"cancel_content_edit_{content_key}")
    )
    return builder.as_markup()


def system_prompt_keyboard(prompt_too_long: bool = False):
    builder = InlineKeyboardBuilder()
    if prompt_too_long:
        builder.button(text="📥 Скачать полный промпт", callback_data="download_system_prompt")
    builder.button(text="⬅️ Назад", callback_data="cancel_state_admin_ai_settings")
    builder.adjust(1)
    return builder.as_markup()


def prompt_block_keyboard(download_callback: str):
    builder = InlineKeyboardBuilder()
    builder.button(text="📥 Скачать блок", callback_data=download_callback)
    builder.button(text="⬅️ Назад", callback_data="cancel_state_admin_ai_settings")
    builder.adjust(1)
    return builder.as_markup()


def select_topic_keyboard(topics: list, current_topic_id: int | None, locale: str = "ru"):
    builder = InlineKeyboardBuilder()
    for topic in topics:
        topic_name = translate(
            f"topic.{topic.id}.name",
            locale,
            fallback=topic.name,
            source=topic.name,
        )
        if not topic_name:
            continue
        text = f"✅ {topic_name}" if topic.id == current_topic_id else topic_name
        builder.button(text=text, callback_data=f"select_topic_{topic.id}")
    builder.adjust(1)
    builder.row(
        InlineKeyboardButton(
            text=translate("ui.topics.main_button", locale, fallback="🏠 Перейти в основной диалог"),
            callback_data="reset_topic",
        )
    )
    builder.row(
        InlineKeyboardButton(
            text=translate("ui.topics.cancel", locale, fallback="❌ Отмена"),
            callback_data="topic_select_cancel",
        )
    )
    return builder.as_markup()


def topics_admin_list_keyboard(topics: list, page: int, total_pages: int, config):
    page = normalize_topic_page(page)
    builder = InlineKeyboardBuilder()
    for topic in topics:
        status = "🔒" if getattr(topic, 'admin_only', False) else ("🟢" if topic.is_active else "⚪️")
        builder.row(
            InlineKeyboardButton(text=f"{status} {admin_label('topic', topic, 'name')}"[:64], callback_data=topic_edit_callback(topic.id, page)),
            InlineKeyboardButton(text="⬆️", callback_data=f"move_topic_up_{topic.id}_{page}"),
            InlineKeyboardButton(text="⬇️", callback_data=f"move_topic_down_{topic.id}_{page}")
        )

    builder.adjust(*([3] * len(topics)), 1)

    if topics and total_pages > 1:
        nav_buttons = []
        if page > 0:
            nav_buttons.append(InlineKeyboardButton(text="⬅️ Назад", callback_data=f"admin_topics_page_{page - 1}"))
        if page < total_pages - 1:
            nav_buttons.append(InlineKeyboardButton(text="Далее ➡️", callback_data=f"admin_topics_page_{page + 1}"))
        if nav_buttons:
            builder.row(*nav_buttons)

    builder.row(InlineKeyboardButton(text="➕ Создать новую тему", callback_data=append_topic_page("create_topic", page)))
    status_text = "✅ Включены у всех" if config.topics_enabled else "❌ Выключены у всех"
    builder.row(InlineKeyboardButton(text=f"Темы диалогов: {status_text}", callback_data=append_topic_page("admin_toggle_topics", page)))
    topics_pos = "⬆️ Сверху" if config.topics_btn_on_top else "⬇️ В списке"
    builder.row(InlineKeyboardButton(text=f"Кнопка тем: {topics_pos}", callback_data=append_topic_page("admin_toggle_topics_on_top", page)))
    builder.row(InlineKeyboardButton(text=f"Название кнопки тем: {admin_label('subscription_config', config, 'topics_btn_name')}"[:64],
                                     callback_data=append_topic_page("admin_rename_topics_btn", page)))
    builder.row(InlineKeyboardButton(text="⬅️ В админ-панель", callback_data="admin_panel"))
    return builder.as_markup()


def edit_topic_keyboard(
    topic_id: int,
    is_active: bool,
    in_menu: bool = False,
    in_list: bool = True,
    admin_only: bool = False,
    auto_start: bool = False,
    *,
    page: int = 0,
    show_languages: bool = False,
):
    page = normalize_topic_page(page)
    builder = InlineKeyboardBuilder()
    status_text = "⚪️ Сделать неактивной" if is_active else "🟢 Сделать активной"
    admin_only_text = "🔒 Только для админов: ВКЛ" if admin_only else "🔓 Только для админов: ВЫКЛ"
    menu_text = "❌ Убрать из меню" if in_menu else "✅ Показать в меню"
    list_text = "❌ Убрать из списка" if in_list else "✅ Показать в списке"
    auto_start_text = "▶️ Начинать диалог сразу: ВКЛ" if auto_start else "⏸️ Начинать диалог сразу: ВЫКЛ"

    builder.button(text="✏️ Название", callback_data=append_topic_page(f"edit_topic_name_{topic_id}", page))
    if show_languages:
        builder.button(text="🌐 Редактировать языки", callback_data=topic_languages_callback(topic_id, "ru", page))
    builder.button(text=status_text, callback_data=append_topic_page(f"toggle_topic_activity_{topic_id}", page))
    builder.button(text=admin_only_text, callback_data=append_topic_page(f"toggle_topic_admin_only_{topic_id}", page))
    builder.button(text=menu_text, callback_data=append_topic_page(f"toggle_topic_display_menu_{topic_id}", page))
    builder.button(text=list_text, callback_data=append_topic_page(f"toggle_topic_display_list_{topic_id}", page))
    builder.button(text=auto_start_text, callback_data=append_topic_page(f"toggle_topic_auto_start_{topic_id}", page))

    builder.button(text="📝 Системный промпт", callback_data=append_topic_page(f"edit_topic_prompt_{topic_id}", page))
    builder.button(text="🎲 Случайные фразы", callback_data=append_topic_page(f"topic_random_phrases_{topic_id}", page))

    builder.button(text="💬 Приветственное сообщение", callback_data=append_topic_page(f"edit_topic_intro_{topic_id}", page))
    builder.button(text="🔘 Название кнопки действия", callback_data=append_topic_page(f"edit_topic_btn_text_{topic_id}", page))
    builder.button(text="📩 Текст кнопки действия", callback_data=append_topic_page(f"edit_topic_btn_payload_{topic_id}", page))
    builder.button(text="🗑️ Удалить кнопку действия", callback_data=append_topic_page(f"clear_topic_btn_{topic_id}", page))

    builder.button(text="📎 Привязать файлы БЗ", callback_data=append_topic_page(f"assign_kb_topic_{topic_id}_page_0", page))

    builder.button(text="🎨 Привязать коллекции", callback_data=append_topic_page(f"assign_coll_topic_{topic_id}_page_0", page))

    builder.button(text="⚡ Обработчики событий", callback_data=append_topic_page(f"topic_automation_handlers_{topic_id}", page))
    builder.button(text="💬 Догоняющие сообщения", callback_data=append_topic_page(f"topic_followup_campaigns_{topic_id}", page))
    builder.button(text="📊 Статистика этапов", callback_data=append_topic_page(f"topic_automation_stats_{topic_id}", page))

    builder.button(text="🗑️ Удалить тему", callback_data=append_topic_page(f"delete_topic_{topic_id}", page))
    builder.button(text="⬅️ К списку тем", callback_data=topic_list_callback(page))

    builder.adjust(1)
    return builder.as_markup()


def confirm_delete_topic_keyboard(topic_id: int, page: int = 0):
    page = normalize_topic_page(page)
    builder = InlineKeyboardBuilder()
    builder.button(text="✅ Да, удалить тему", callback_data=append_topic_page(f"confirm_delete_topic_{topic_id}", page))
    builder.button(text="❌ Отмена", callback_data=topic_edit_callback(topic_id, page))
    return builder.as_markup()


def assign_kb_to_topic_keyboard(topic_id: int, all_files: list, assigned_file_ids: set, page: int, total_pages: int, *, topic_page: int = 0):
    topic_page = normalize_topic_page(topic_page)
    builder = InlineKeyboardBuilder()
    for file in all_files:
        is_assigned = file.id in assigned_file_ids
        text = f"✅ {file.filename}" if is_assigned else f"⭕️ {file.filename}"
        action = "remove" if is_assigned else "add"
        callback_data = append_topic_page(f"kb_topic_{action}_{topic_id}_{file.id}_{page}", topic_page)
        builder.button(text=text, callback_data=callback_data)
    builder.adjust(1)

    nav_buttons = []
    if page > 0:
        nav_buttons.append(InlineKeyboardButton(text="⬅️", callback_data=append_topic_page(f"assign_kb_topic_{topic_id}_page_{page - 1}", topic_page)))
    nav_buttons.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav_buttons.append(InlineKeyboardButton(text="➡️", callback_data=append_topic_page(f"assign_kb_topic_{topic_id}_page_{page + 1}", topic_page)))

    if nav_buttons:
        builder.row(*nav_buttons)

    builder.row(InlineKeyboardButton(text="⬅️ Назад к теме", callback_data=f"cancel_state_{topic_edit_callback(topic_id, topic_page)}"))
    return builder.as_markup()


def subscription_info_keyboard(
    sub_info: dict | None,
    referral_info: dict | None = None,
    locale: str = "ru",
):
    builder = InlineKeyboardBuilder()
    builder.button(
        text=translate("ui.subscription.choose_plan", locale, fallback="💳 Оформить/Сменить тариф"),
        callback_data="sub_select_plan",
    )
    if sub_info and sub_info.get('allow_auto_renewal', True):
        if sub_info['auto_renewal']:
            builder.button(
                text=translate("ui.subscription.cancel_renewal", locale, fallback="❌ Отменить автопродление"),
                callback_data="sub_toggle_renewal",
            )
        else:
            builder.button(
                text=translate("ui.subscription.enable_renewal", locale, fallback="✅ Включить автопродление"),
                callback_data="sub_toggle_renewal",
            )
    builder.button(
        text=translate("ui.subscription.enter_promo", locale, fallback="🎁 Ввести промокод"),
        callback_data="sub_enter_promo",
    )

    if referral_info and referral_info.get('enabled'):
        referral_key = referral_info.get("translation_key")
        referral_source = referral_info.get("sub_btn_name", "🤝 Бонус за приглашение")
        builder.button(
            text=translate(referral_key, locale, fallback=referral_source, source=referral_source)
            if referral_key else referral_source,
            callback_data="referral_sub_info"
        )

    builder.adjust(1)
    return builder.as_markup()


def confirm_client_action_keyboard(confirm_callback: str, cancel_callback: str):
    builder = InlineKeyboardBuilder()
    builder.button(text="✅ Подтвердить", callback_data=confirm_callback)
    builder.button(text="❌ Отмена", callback_data=cancel_callback)
    builder.adjust(1)
    return builder.as_markup()


def subscription_retry_keyboard(locale: str = "ru"):
    builder = InlineKeyboardBuilder()
    builder.button(text=translate("ui.subscription.retry_now", locale, fallback="💳 Списать сейчас"), callback_data="sub_retry_now")
    builder.button(text=translate("ui.subscription.cancel_retry", locale, fallback="🔄 Отменить и оформить заново"), callback_data="sub_cancel_retry")
    builder.button(text=translate("ui.subscription.enter_promo", locale, fallback="🎁 Ввести промокод"), callback_data="sub_enter_promo")
    builder.adjust(1)
    return builder.as_markup()


def subscription_pending_keyboard(locale: str = "ru"):
    builder = InlineKeyboardBuilder()
    builder.button(text=translate("ui.subscription.check_status", locale, fallback="🔄 Проверить статус"), callback_data="sub_retry_now")
    builder.button(text=translate("ui.subscription.cancel_retry", locale, fallback="🔄 Отменить и оформить заново"), callback_data="sub_cancel_retry")
    builder.button(text=translate("ui.subscription.enter_promo", locale, fallback="🎁 Ввести промокод"), callback_data="sub_enter_promo")
    builder.adjust(1)
    return builder.as_markup()


def _localized_plan_name(plan, locale: str) -> str:
    return translate(
        f"plan.{plan.id}.name",
        locale,
        fallback=plan.name,
        source=plan.name,
    )


def _localized_duration_unit(plan, locale: str) -> str:
    key = "ui.subscription.days" if plan.duration_unit == "days" else "ui.subscription.months"
    return translate(key, locale, fallback="дн." if plan.duration_unit == "days" else "мес.")


def _localized_rubles(locale: str) -> str:
    return translate("ui.subscription.rubles", locale, fallback="руб.")


def plan_selection_keyboard(
    plans: list,
    global_discount_percent: int = 0,
    user_promos: list = None,
    locale: str = "ru",
):
    if user_promos is None:
        user_promos = []

    builder = InlineKeyboardBuilder()

    for plan in plans:
        price = plan.price
        text = _localized_plan_name(plan, locale)
        if not text:
            continue

        duration_unit_text = _localized_duration_unit(plan, locale)
        text += f" ({plan.duration_value} {duration_unit_text})"

        plan_discount_percent = global_discount_percent
        plan_specific_promo = next((
            p for p in user_promos
            if not p.applies_to_all_plans and any(ap.id == plan.id for ap in p.applicable_plans)
        ), None)

        if plan_specific_promo:
            plan_discount_percent = plan_specific_promo.discount_percent
        elif not plan_specific_promo and plan_discount_percent == 0:
            all_plans_promo = next((
                p for p in user_promos if p.applies_to_all_plans
            ), None)
            if all_plans_promo:
                plan_discount_percent = all_plans_promo.discount_percent

        has_discount = False
        if plan_discount_percent > 0 and not plan.is_trial:
            has_discount = True
            price = price * (1 - plan_discount_percent / 100)

        text += f" - {price:.2f} {_localized_rubles(locale)}"

        if plan.is_trial and plan.upgrades_to_plan:
            upgrade_duration_unit_text = _localized_duration_unit(plan.upgrades_to_plan, locale)

            upgrade_price = plan.upgrades_to_plan.price
            upgrade_plan_id = plan.upgrades_to_plan.id
            upgrade_plan_discount_percent = global_discount_percent

            upgrade_specific_promo = next((
                p for p in user_promos
                if not p.applies_to_all_plans and any(ap.id == upgrade_plan_id for ap in p.applicable_plans)
            ), None)

            if upgrade_specific_promo:
                upgrade_plan_discount_percent = upgrade_specific_promo.discount_percent
            elif not upgrade_specific_promo and upgrade_plan_discount_percent == 0:
                all_plans_promo = next((
                    p for p in user_promos if p.applies_to_all_plans
                ), None)
                if all_plans_promo:
                    upgrade_plan_discount_percent = all_plans_promo.discount_percent

            if upgrade_plan_discount_percent > 0:
                upgrade_price = upgrade_price * (1 - upgrade_plan_discount_percent / 100)

            text += translate(
                "ui.subscription.upgrade_note",
                locale,
                fallback=" (далее {price:.2f} {rubles}/{duration} {unit})",
            ).format(
                price=upgrade_price,
                rubles=_localized_rubles(locale),
                duration=plan.upgrades_to_plan.duration_value,
                unit=upgrade_duration_unit_text,
            )

        if has_discount:
            text += translate(
                "ui.subscription.discount_short",
                locale,
                fallback=" (со ск. {percent}%)",
            ).format(percent=int(plan_discount_percent))

        builder.button(text=text, callback_data=f"sub_pay_{plan.id}")
    builder.button(text=translate("ui.button.back", locale, fallback="⬅️ Назад"), callback_data="back_to_sub_info")
    builder.adjust(1)
    return builder.as_markup()


def promo_plan_selection_keyboard(
    plans: list,
    global_discount_percent: int = 0,
    user_promos: list = None,
    locale: str = "ru",
):
    if user_promos is None:
        user_promos = []

    builder = InlineKeyboardBuilder()

    for plan in plans:
        price = plan.price
        text = _localized_plan_name(plan, locale)
        if not text:
            continue

        duration_unit_text = _localized_duration_unit(plan, locale)
        text += f" ({plan.duration_value} {duration_unit_text})"

        plan_discount_percent = global_discount_percent
        plan_specific_promo = next((
            p for p in user_promos
            if not p.applies_to_all_plans and any(ap.id == plan.id for ap in p.applicable_plans)
        ), None)

        if plan_specific_promo:
            plan_discount_percent = plan_specific_promo.discount_percent
        elif not plan_specific_promo and plan_discount_percent == 0:
            all_plans_promo = next((
                p for p in user_promos if p.applies_to_all_plans
            ), None)
            if all_plans_promo:
                plan_discount_percent = all_plans_promo.discount_percent

        has_discount = False
        if plan_discount_percent > 0 and not plan.is_trial:
            has_discount = True
            price = price * (1 - plan_discount_percent / 100)

        text += f" - {price:.2f} {_localized_rubles(locale)}"

        if plan.is_trial and plan.upgrades_to_plan:
            upgrade_duration_unit_text = _localized_duration_unit(plan.upgrades_to_plan, locale)

            upgrade_price = plan.upgrades_to_plan.price
            upgrade_plan_id = plan.upgrades_to_plan.id
            upgrade_plan_discount_percent = global_discount_percent

            upgrade_specific_promo = next((
                p for p in user_promos
                if not p.applies_to_all_plans and any(ap.id == upgrade_plan_id for ap in p.applicable_plans)
            ), None)

            if upgrade_specific_promo:
                upgrade_plan_discount_percent = upgrade_specific_promo.discount_percent
            elif not upgrade_specific_promo and upgrade_plan_discount_percent == 0:
                all_plans_promo = next((
                    p for p in user_promos if p.applies_to_all_plans
                ), None)
                if all_plans_promo:
                    upgrade_plan_discount_percent = all_plans_promo.discount_percent

            if upgrade_plan_discount_percent > 0:
                upgrade_price = upgrade_price * (1 - upgrade_plan_discount_percent / 100)

            text += translate(
                "ui.subscription.upgrade_note",
                locale,
                fallback=" (далее {price:.2f} {rubles}/{duration} {unit})",
            ).format(
                price=upgrade_price,
                rubles=_localized_rubles(locale),
                duration=plan.upgrades_to_plan.duration_value,
                unit=upgrade_duration_unit_text,
            )

        if has_discount:
            text += translate(
                "ui.subscription.discount_short",
                locale,
                fallback=" (со ск. {percent}%)",
            ).format(percent=int(plan_discount_percent))

        builder.button(text=text, callback_data=f"sub_pay_{plan.id}")

    builder.adjust(1)
    return builder.as_markup()


async def payment_provider_keyboard(plan_id: int, final_price: float, locale: str = "ru"):
    builder = InlineKeyboardBuilder()

    async with async_session_maker() as session:
        config = await session.get(SubscriptionConfig, 1)

    if config:
        if config.yookassa_shop_id and config.yookassa_secret_key:
            builder.button(text="ЮKassa", callback_data=f"pay_yookassa_{plan_id}_{final_price}")
        if config.telegram_pay_token:
            builder.button(text="Telegram Pay", callback_data=f"pay_tg_{plan_id}_{final_price}")
        if config.robokassa_merchant_login and config.robokassa_password_1:
            builder.button(text="Robokassa", callback_data=f"pay_robokassa_{plan_id}_{final_price}")

    builder.button(
        text=translate("ui.subscription.back_to_plans", locale, fallback="⬅️ Назад к выбору тарифа"),
        callback_data="sub_select_plan",
    )
    builder.adjust(1)
    return builder.as_markup()

def admin_subscriptions_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="📈 Тарифные планы", callback_data="admin_plans")
    builder.button(text="🎁 Промокоды", callback_data="admin_promocodes")
    builder.button(text="⚙️ Настройки платежей", callback_data="admin_payment_settings")
    builder.button(text="👥 Подписчики", callback_data="admin_subs_0_all")
    builder.button(text="📋 Лог платежей", callback_data="admin_plog_0_all")
    builder.button(text="👫 Рефералы", callback_data="admin_referral_menu")
    builder.button(text="⬅️ В админ-панель", callback_data="admin_panel")
    builder.adjust(1)
    return builder.as_markup()

def admin_plans_keyboard(plans: list):
    builder = InlineKeyboardBuilder()
    for plan in plans:
        status = "🔒" if getattr(plan, 'admin_only', False) else ("🟢" if plan.is_active else "⚪️")

        duration_unit_text = "дн." if plan.duration_unit == 'days' else "мес."
        plan_text = f"{admin_label('plan', plan, 'name')} ({plan.duration_value} {duration_unit_text}) ({plan.price} руб)"

        if plan.is_trial and plan.upgrades_to_plan:
            plan_text += f" ➡️ «{admin_label('plan', plan.upgrades_to_plan, 'name')}»"

        builder.button(text=f"{status} {plan_text}", callback_data=f"admin_edit_plan_{plan.id}")
    builder.button(text="➕ Создать новый тариф", callback_data="admin_create_plan")
    builder.button(text="⬅️ Назад", callback_data="admin_subscriptions")
    builder.adjust(1)
    return builder.as_markup()


def admin_edit_plan_keyboard(plan_id: int, is_active: bool, is_trial: bool, allow_auto_renewal: bool = True, admin_only: bool = False):
    builder = InlineKeyboardBuilder()
    status_text = "⚪️ Сделать неактивным" if is_active else "🟢 Сделать активным"
    admin_only_text = "🔒 Только для админов: ВКЛ" if admin_only else "🔓 Только для админов: ВЫКЛ"
    trial_status_text = "❌ Сделать обычным" if is_trial else "⭐️ Сделать пробным"
    renewal_text = "🔄 Автопродление: ВКЛ → ВЫКЛ" if allow_auto_renewal else "🔄 Автопродление: ВЫКЛ → ВКЛ"

    builder.button(text="✏️ Название", callback_data=f"edit_plan_field_name_{plan_id}")
    builder.button(text="📝 Описание", callback_data=f"edit_plan_field_description_{plan_id}")
    builder.button(text="💰 Цена", callback_data=f"edit_plan_field_price_{plan_id}")
    builder.button(text="⏳ Длительность (число)", callback_data=f"edit_plan_field_duration_value_{plan_id}")
    builder.button(text="📅 Длительность (ед.)", callback_data=f"edit_plan_field_duration_unit_{plan_id}")
    builder.adjust(2)

    builder.row(InlineKeyboardButton(text=trial_status_text, callback_data=f"toggle_plan_is_trial_{plan_id}"))
    if is_trial:
        builder.row(InlineKeyboardButton(text="🎯 Назначить тариф для перехода",
                                         callback_data=f"set_plan_upgrade_target_{plan_id}"))
        builder.row(InlineKeyboardButton(text="⏳ Кулдаун (0=нельзя, >0=дни)",
                                         callback_data=f"edit_plan_field_trial_cooldown_days_{plan_id}"))

    builder.row(InlineKeyboardButton(text=renewal_text, callback_data=f"toggle_plan_allow_auto_renewal_{plan_id}"))
    builder.row(InlineKeyboardButton(text=admin_only_text, callback_data=f"toggle_plan_admin_only_{plan_id}"))
    builder.row(InlineKeyboardButton(text=status_text, callback_data=f"toggle_plan_activity_{plan_id}"))
    builder.row(InlineKeyboardButton(text="🗑️ Удалить тариф", callback_data=f"admin_delete_plan_{plan_id}"))
    builder.row(InlineKeyboardButton(text="⬅️ К списку тарифов", callback_data="admin_plans"))

    return builder.as_markup()


def admin_select_upgrade_plan_keyboard(plans: list, current_plan_id: int):
    builder = InlineKeyboardBuilder()
    for plan in plans:
        builder.button(text=f"{admin_label('plan', plan, 'name')} ({plan.price} руб)"[:64], callback_data=f"set_upgrade_plan_{plan.id}")
    builder.adjust(1)
    builder.row(InlineKeyboardButton(text="⬅️ Отмена", callback_data=f"cancel_state_admin_edit_plan_{current_plan_id}"))
    return builder.as_markup()


def admin_edit_promo_keyboard(promo_id: int, is_active: bool):
    builder = InlineKeyboardBuilder()
    status_text = "⚪️ Сделать неактивным" if is_active else "🟢 Сделать активным"

    builder.button(text="✏️ Изменить скидку (%)", callback_data=f"edit_promo_field_discount_percent_{promo_id}")
    builder.button(text="🎁 Изменить бонусные дни (Триал)", callback_data=f"edit_promo_field_free_days_{promo_id}")
    builder.button(text="🔄 Изменить кол-во использований", callback_data=f"edit_promo_field_max_uses_{promo_id}")
    builder.button(text="📎 Привязать тарифы", callback_data=f"admin_assign_promo_{promo_id}_page_0")
    builder.adjust(1)

    builder.row(InlineKeyboardButton(text=status_text, callback_data=f"toggle_promo_activity_{promo_id}"))
    builder.row(InlineKeyboardButton(text="🗑️ Удалить промокод", callback_data=f"admin_delete_promo_{promo_id}"))
    builder.row(InlineKeyboardButton(text="⬅️ К списку промокодов", callback_data="admin_promocodes"))

    return builder.as_markup()


def admin_promocodes_keyboard(codes: list):
    builder = InlineKeyboardBuilder()
    for code in codes:
        status = "🟢" if code.is_active else "⚪️"
        builder.button(text=f"{status} {code.code} ({code.times_used}/{code.max_uses})", callback_data=f"admin_edit_promo_{code.id}")
    builder.button(text="➕ Создать промокод", callback_data="admin_create_promo")
    builder.button(text="⬅️ Назад", callback_data="admin_subscriptions")
    builder.adjust(1)
    return builder.as_markup()


def admin_payment_settings_keyboard(config):
    notif_status = "✅ Включены" if config.notifications_enabled else "❌ Выключены"
    sub_status = "✅ Включены" if config.subscriptions_enabled else "❌ Выключены"
    bonus_days = config.welcome_bonus_days

    builder = InlineKeyboardBuilder()
    builder.button(text="📊 Статистика и Доход", callback_data="admin_payment_stats")
    builder.button(text="🔑 API Ключи", callback_data="admin_payment_keys_menu")
    builder.button(text=f"Уведомления о покупках: {notif_status}", callback_data="admin_toggle_sub_notifs")
    builder.button(text=f"Система подписок: {sub_status}", callback_data="admin_toggle_subscriptions")
    builder.button(text=f"🎁 Бонус при входе: {bonus_days} дн.", callback_data="admin_set_welcome_bonus")

    builder.button(text="⬅️ Назад", callback_data="admin_subscriptions")
    builder.adjust(1)
    return builder.as_markup()


def admin_management_keyboard(admins: list):
    builder = InlineKeyboardBuilder()

    for admin in admins:
        if admin.id not in OWNER_IDS:
            if is_max_user_id(admin.id):
                display_name = max_client_list_label(admin)
                builder.button(text=f"👮‍♂️ {display_name}", callback_data=f"admin_panel_profile_{admin.id}")
            else:
                display_name = admin.first_name or f"ID: {admin.id}"
                username = f"(@{admin.username})" if admin.username else ""
                builder.button(text=f"👮‍♂️ {display_name} {username}", callback_data=f"admin_panel_profile_{admin.id}")

    builder.adjust(1)
    builder.row(
        InlineKeyboardButton(text="➕ Добавить", callback_data="admin_add_admin")
    )
    builder.row(InlineKeyboardButton(text="⬅️ В админ-панель", callback_data="admin_panel"))
    return builder.as_markup()


def admin_view_admin_profile_keyboard(admin_id: int, can_view_history: bool):
    builder = InlineKeyboardBuilder()

    history_btn_text = "❌ Забрать доступ к истории" if can_view_history else "✅ Дать доступ к истории"

    builder.button(text=history_btn_text, callback_data=f"admin_panel_toggle_history_{admin_id}")
    builder.button(text="➖ Разжаловать (забрать права)", callback_data=f"admin_panel_revoke_{admin_id}")
    builder.button(text="⬅️ К списку админов", callback_data="admin_manage_admins")
    builder.adjust(1)
    return builder.as_markup()

def mailing_menu_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="🚀 Создать рассылку", callback_data="mailing_create")
    builder.button(text="🎂 Шаблон ДР", callback_data="mailing_birthday_template")
    builder.button(text="📜 История рассылок", callback_data="mailing_history_page_0")
    builder.button(text="⬅️ В админ-панель", callback_data="admin_panel")
    builder.adjust(1)
    return builder.as_markup()

def mailing_audience_keyboard():
    builder = InlineKeyboardBuilder()
    for key, text in MAILING_AUDIENCE_LABELS.items():
        builder.button(text=text, callback_data=f"mailing_audience_{key}")
    builder.button(text="⬅️ Назад", callback_data="admin_mailing_menu")
    builder.adjust(1)
    return builder.as_markup()

def mailing_content_keyboard(audience: str):
    builder = InlineKeyboardBuilder()
    if audience == "birthday_today":
        builder.button(text="✨ Подставить шаблон ДР", callback_data="mailing_use_birthday_template")
    back_callback = "mailing_birthday_template" if audience == "birthday_today" else "mailing_create"
    back_text = "⬅️ Назад к шаблону ДР" if audience == "birthday_today" else "⬅️ Назад к выбору аудитории"
    builder.button(text=back_text, callback_data=back_callback)
    builder.adjust(1)
    return builder.as_markup()

def mailing_media_position_keyboard(audience: str | None = None):
    builder = InlineKeyboardBuilder()
    if audience == "birthday_today":
        builder.button(text="✨ Подставить шаблон ДР", callback_data="mailing_use_birthday_template")
    builder.button(text="🖼 Медиа сверху", callback_data="mailing_pos_media_top")
    builder.button(text="📝 Текст сверху", callback_data="mailing_pos_text_top")
    builder.button(text="⬅️ Назад", callback_data="mailing_edit_content")
    builder.adjust(1)
    return builder.as_markup()

def mailing_confirmation_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="✅ Отправить", callback_data="mailing_confirm_send")
    builder.button(text="✏️ Изменить", callback_data="mailing_edit_content")
    builder.button(text="❌ Отмена", callback_data="admin_mailing_menu")
    builder.adjust(2)
    return builder.as_markup()


def manage_buttons_keyboard(buttons: list, change_name_status: bool):
    builder = InlineKeyboardBuilder()
    sorted_buttons = sorted(buttons, key=lambda x: (x.sort_order if x.sort_order is not None else 0, x.key))

    name_btn_emoji = "✅" if change_name_status else "❌"
    builder.row(InlineKeyboardButton(
        text=f"{name_btn_emoji} Кнопка '⚙️ Настройки'",
        callback_data="admin_toggle_change_name_btn_from_menu"
    ))

    for button in sorted_buttons:
        status = "✅" if button.is_visible else "❌"
        builder.row(
            InlineKeyboardButton(
                text=f"{status} {button.button_title}",
                callback_data=f"edit_button_visibility_{button.key}",
            ),
            InlineKeyboardButton(text="⬆️", callback_data=f"move_btn_up_{button.key}"),
            InlineKeyboardButton(text="⬇️", callback_data=f"move_btn_down_{button.key}"),
        )

    builder.row(InlineKeyboardButton(text="✏️ Названия пунктов меню", callback_data="admin_menu_labels"))
    builder.row(InlineKeyboardButton(text="⬅️ В админ-панель", callback_data="admin_panel"))
    return builder.as_markup()

def topic_prompt_keyboard(topic_id: int, page: int = 0):
    page = normalize_topic_page(page)
    builder = InlineKeyboardBuilder()
    builder.button(text="📥 Скачать промпт", callback_data=append_topic_page(f"download_topic_prompt_{topic_id}", page))
    builder.button(text="🗑️ Сбросить промпт", callback_data=append_topic_page(f"reset_topic_prompt_{topic_id}", page))
    builder.button(text="⬅️ Назад", callback_data=f"cancel_state_{topic_edit_callback(topic_id, page)}")
    builder.adjust(2, 1)
    return builder.as_markup()


def mailing_history_keyboard(mailings: list, page: int, total_pages: int):
    builder = InlineKeyboardBuilder()

    for mailing in mailings:
        date_utc = mailing.start_time or mailing.created_at
        date = to_msk(date_utc)
        status = "🎂" if is_birthday_mailing(mailing) else get_mailing_status_label(mailing).split(" ", 1)[0]

        text_preview = (mailing.text or "Без текста")[:20]
        builder.button(
            text=f"{status} {date.strftime('%d.%m %H:%M')} | {text_preview}...",
            callback_data=f"mailing_details_{mailing.id}_{page}"
        )
    builder.adjust(1)

    if total_pages > 1:
        nav_buttons = []
        if page > 0:
            nav_buttons.append(InlineKeyboardButton(text="⬅️", callback_data=f"mailing_history_page_{page - 1}"))
        nav_buttons.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav_buttons.append(InlineKeyboardButton(text="➡️", callback_data=f"mailing_history_page_{page + 1}"))
        builder.row(*nav_buttons)

    builder.row(InlineKeyboardButton(text="⬅️ Назад", callback_data="admin_mailing_menu"))
    return builder.as_markup()

def birthday_template_keyboard(mailing_id: int | None = None, is_enabled: bool = True):
    builder = InlineKeyboardBuilder()
    if mailing_id is None:
        builder.button(text="➕ Создать шаблон", callback_data="mailing_create_birthday_template")
    else:
        builder.button(text="✏️ Обновить шаблон", callback_data="mailing_create_birthday_template")
        builder.button(text="🧪 Отправить себе сейчас", callback_data=f"mailing_send_test_{mailing_id}")
        toggle_text = "⏸ Выключить шаблон" if is_enabled else "▶️ Включить шаблон"
        builder.button(text=toggle_text, callback_data=f"mailing_toggle_enabled_{mailing_id}")
        builder.button(text="🗑 Удалить шаблон", callback_data=f"mailing_delete_birthday_{mailing_id}")
    builder.button(text="⬅️ В меню рассылок", callback_data="admin_mailing_menu")
    builder.adjust(1)
    return builder.as_markup()

def birthday_template_delete_keyboard(mailing_id: int):
    builder = InlineKeyboardBuilder()
    builder.button(text="🗑 Да, удалить шаблон", callback_data=f"mailing_delete_birthday_confirm_{mailing_id}")
    builder.button(text="⬅️ Назад к шаблону", callback_data="mailing_birthday_template")
    builder.adjust(1)
    return builder.as_markup()

def mailing_details_keyboard(mailing, page: int = 0):
    builder = InlineKeyboardBuilder()
    if is_birthday_mailing(mailing):
        return birthday_template_keyboard(mailing.id, mailing.is_enabled)
    builder.button(text="⬅️ Назад к истории", callback_data=f"mailing_history_page_{page}")
    builder.adjust(1)
    return builder.as_markup()

def admin_payment_keys_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="ЮKassa Shop ID", callback_data="set_payment_key_yookassa_shop_id")
    builder.button(text="ЮKassa Secret Key", callback_data="set_payment_key_yookassa_secret_key")
    builder.button(text="Robokassa Merchant Login", callback_data="set_payment_key_robokassa_merchant_login")
    builder.button(text="Robokassa Password 1", callback_data="set_payment_key_robokassa_password_1")
    builder.button(text="Robokassa Password 2", callback_data="set_payment_key_robokassa_password_2")
    builder.button(text="Telegram Pay Token", callback_data="set_payment_key_telegram_pay_token")
    builder.button(text="URL: Договор оферты", callback_data="set_payment_key_offer_agreement_url")
    builder.button(text="URL: Политика конфид.", callback_data="set_payment_key_privacy_policy_url")
    builder.button(text="⬅️ Назад", callback_data="admin_payment_settings")
    builder.adjust(1)
    return builder.as_markup()

def admin_select_duration_unit_keyboard(editing: bool = False):
    builder = InlineKeyboardBuilder()
    builder.button(text="Дни", callback_data="set_duration_unit_days")
    builder.button(text="Месяцы", callback_data="set_duration_unit_months")
    if editing:
        builder.row(InlineKeyboardButton(text="⬅️ Отмена", callback_data="cancel_state_admin_plans"))
    return builder.as_markup()

def assign_promo_to_plan_keyboard(promo_id: int, all_plans: list, assigned_plan_ids: set, applies_to_all: bool, page: int, total_pages: int):
    builder = InlineKeyboardBuilder()

    all_plans_status = "✅ Применяется ко всем тарифам" if applies_to_all else "❌ Применяется только к выбранным"
    builder.button(text=all_plans_status, callback_data=f"promo_toggle_all_plans_{promo_id}_{page}")

    if not applies_to_all:
        for plan in all_plans:
            is_assigned = plan.id in assigned_plan_ids
            text = f"{'✅' if is_assigned else '⭕️'} {admin_label('plan', plan, 'name')}"[:64]
            action = "remove" if is_assigned else "add"
            callback_data = f"promo_plan_toggle_{action}_{promo_id}_{plan.id}_{page}"
            builder.button(text=text, callback_data=callback_data)
        builder.adjust(1)

        nav_buttons = []
        if page > 0:
            nav_buttons.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_assign_promo_{promo_id}_page_{page - 1}"))
        if total_pages > 1:
            nav_buttons.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav_buttons.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_assign_promo_{promo_id}_page_{page + 1}"))

        if nav_buttons:
            builder.row(*nav_buttons)

    builder.row(InlineKeyboardButton(text="⬅️ Назад к промокоду", callback_data=f"admin_edit_promo_{promo_id}"))
    return builder.as_markup()


def test_answer_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="1 ⛔️", callback_data="test_ans_1")
    builder.button(text="2 👎", callback_data="test_ans_2")
    builder.button(text="3 😐", callback_data="test_ans_3")
    builder.button(text="4 👍", callback_data="test_ans_4")
    builder.button(text="5 🔥", callback_data="test_ans_5")
    builder.adjust(5)
    return builder.as_markup()


def universal_test_answer_keyboard(
    options,
    horizontal: bool = False,
    question_index: int = 0,
    exit_text: str = "❌ Выйти из теста",
):
    from universal_tests import answer_callback_data

    builder = InlineKeyboardBuilder()
    for index, option in enumerate(options):
        label = getattr(option, "button_text", None) or getattr(option, "text", str(option))
        callback_id = getattr(option, "callback_id", None)
        builder.button(text=label, callback_data=answer_callback_data(question_index, callback_id if callback_id is not None else index))
    if horizontal and options:
        row_width = min(len(options), 8)
        builder.adjust(row_width)
    else:
        builder.adjust(1)
    builder.row(InlineKeyboardButton(text=exit_text, callback_data="cancel_test"))
    return builder.as_markup()


def case_study_confirmation_keyboard(locale: str = "ru"):
    builder = InlineKeyboardBuilder()
    builder.button(
        text=translate("ui.test.case_continue", locale, fallback="Поехали дальше"),
        callback_data="test_confirm_case",
    )
    builder.adjust(1)
    return builder.as_markup()


def test_prompt_keyboard(download_callback: str = "download_test_prompt"):
    builder = InlineKeyboardBuilder()
    builder.button(text="📥 Скачать промпт (.txt)", callback_data=download_callback)
    builder.button(text="⬅️ Назад", callback_data="cancel_state_admin_test_menu")
    builder.adjust(1)
    return builder.as_markup()


def gender_selection_keyboard(is_test: bool = False, locale: str = "ru"):
    builder = InlineKeyboardBuilder()
    builder.button(
        text=translate("ui.settings.male", locale, fallback="👨 Мужской"),
        callback_data="gender_male",
    )
    builder.button(
        text=translate("ui.settings.female", locale, fallback="👩 Женский"),
        callback_data="gender_female",
    )
    builder.adjust(2)
    if is_test:
        builder.row(InlineKeyboardButton(
            text=translate("ui.test.exit", locale, fallback="❌ Выйти из теста"),
            callback_data="cancel_test",
        ))
    return builder.as_markup()


def user_settings_keyboard(user, locale: str = "ru", *, language_available: bool = True):
    builder = InlineKeyboardBuilder()

    builder.button(
        text=translate("ui.settings.change_name", locale, fallback="✏️ Изменить имя"),
        callback_data="settings_change_name",
    )

    gender_label = (
        translate("ui.settings.male", locale, fallback="👨 Мужской")
        if user.gender == "male"
        else (
            translate("ui.settings.female", locale, fallback="👩 Женский")
            if user.gender == "female"
            else translate("ui.settings.gender_unknown", locale, fallback="❓ Не указан")
        )
    )
    builder.button(
        text=translate(
            "ui.settings.gender_button",
            locale,
            fallback=f"👤 Пол: {gender_label}",
        ).format(gender=gender_label),
        callback_data="settings_change_gender",
    )

    age_label = user.age if user.age else translate("ui.settings.not_specified_age", locale, fallback="Не указан")
    builder.button(
        text=translate(
            "ui.settings.age_button",
            locale,
            fallback=f"🎂 Возраст: {age_label}",
        ).format(age=age_label),
        callback_data="settings_change_age",
    )

    length_label = translate(
        "ui.settings.length_normal" if getattr(user, "response_length", "normal") != "short" else "ui.settings.length_short",
        locale,
        fallback="📏 Обычный" if getattr(user, "response_length", "normal") != "short" else "📏 Короткий",
    )
    builder.button(
        text=translate(
            "ui.settings.length_button",
            locale,
            fallback=f"Длина ответов: {length_label}",
        ).format(length=length_label),
        callback_data="settings_toggle_length",
    )

    if language_available:
        builder.button(text=translate("ui.settings.language", locale, fallback="🌐 Язык"), callback_data="settings_change_language")
    builder.button(text=translate("ui.settings.close", locale, fallback="❌ Закрыть"), callback_data="settings_close")
    builder.adjust(1)
    return builder.as_markup()


def action_button_keyboard(text: str, payload: str):
    builder = InlineKeyboardBuilder()
    builder.button(text=text, callback_data="action_btn_click")
    return builder.as_markup()


def export_date_filter_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="📅 За последние 7 дней", callback_data="export_date_preset_7")
    builder.button(text="📅 За последние 30 дней", callback_data="export_date_preset_30")
    builder.button(text="📅 За последние 90 дней", callback_data="export_date_preset_90")
    builder.button(text="✏️ Ввести даты вручную", callback_data="export_date_manual")
    builder.button(text="♾️ Все даты (без фильтра)", callback_data="export_date_preset_0")
    builder.adjust(1)
    return builder.as_markup()


def mass_export_options_keyboard(export_kind: str = "history", topic_id: int | None = None, topic_name: str | None = None):
    builder = InlineKeyboardBuilder()
    if export_kind == "metadata":
        builder.button(text="✨ JSON (Итоговые слитные)", callback_data="run_export_json_merged_no")
        builder.button(text="✨ JSON (Слитные - Анонимно)", callback_data="run_export_json_merged_yes")
        builder.button(text="📜 JSON (История логов)", callback_data="run_export_json_no")
        builder.button(text="🔒 JSON (История логов - Анонимно)", callback_data="run_export_json_yes")
        builder.button(text="⬅️ Назад к выбору", callback_data="admin_export_page_0")
        builder.adjust(2, 2, 1)
    else:
        topic_label = topic_name or "Все темы"
        builder.button(text=f"📁 Тема: {topic_label}", callback_data="mass_export_pick_topic")
        builder.button(text="TXT (Обычный)", callback_data="run_export_txt_no")
        builder.button(text="TXT (Анонимно)", callback_data="run_export_txt_yes")
        builder.button(text="JSON (Обычный)", callback_data="run_export_json_no")
        builder.button(text="JSON (Анонимно)", callback_data="run_export_json_yes")
        builder.button(text="⬅️ Назад к выбору", callback_data="admin_export_page_0")
        builder.adjust(1, 2, 2, 1)
    return builder.as_markup()


def mass_export_topic_selection_keyboard(topics: list, current_topic_id: int | None = None):
    builder = InlineKeyboardBuilder()
    all_check = "✅ " if current_topic_id is None else ""
    builder.button(text=f"{all_check}🌐 Все темы", callback_data="mass_export_set_topic_all")

    gen_check = "✅ " if current_topic_id == 0 else ""
    builder.button(text=f"{gen_check}💬 Основной диалог", callback_data="mass_export_set_topic_0")

    for t in topics:
        check = "✅ " if current_topic_id == t.id else ""
        builder.button(text=f"{check}{t.name}", callback_data=f"mass_export_set_topic_{t.id}")

    builder.button(text="⬅️ Назад", callback_data="admin_export_date_preset_0")
    builder.adjust(1)
    return builder.as_markup()


def single_export_options_keyboard(user_id: int, topic_id: int | None = None, topic_name: str | None = None):
    builder = InlineKeyboardBuilder()
    topic_label = topic_name or "Все темы"
    topic_val = "all" if topic_id is None else str(topic_id)
    builder.button(text=f"📁 Тема: {topic_label}", callback_data=f"export_pick_topic_{user_id}_{topic_val}")
    builder.button(text="TXT (Обычный)", callback_data=f"run_single_txt_no_{user_id}_{topic_val}")
    builder.button(text="TXT (Анонимно)", callback_data=f"run_single_txt_yes_{user_id}_{topic_val}")
    builder.button(text="JSON (Обычный)", callback_data=f"run_single_json_no_{user_id}_{topic_val}")
    builder.button(text="JSON (Анонимно)", callback_data=f"run_single_json_yes_{user_id}_{topic_val}")
    builder.button(text="⬅️ Назад в профиль", callback_data=f"view_client_{user_id}")
    builder.adjust(1, 2, 2, 1)
    return builder.as_markup()


def export_topic_selection_keyboard(user_id: int, topics: list, current_topic_id: int | None = None):
    builder = InlineKeyboardBuilder()
    all_check = "✅ " if current_topic_id is None else ""
    builder.button(text=f"{all_check}🌐 Все темы", callback_data=f"export_set_topic_{user_id}_all")

    gen_check = "✅ " if current_topic_id == 0 else ""
    builder.button(text=f"{gen_check}💬 Основной диалог", callback_data=f"export_set_topic_{user_id}_0")

    for t in topics:
        check = "✅ " if current_topic_id == t.id else ""
        builder.button(text=f"{check}{t.name}", callback_data=f"export_set_topic_{user_id}_{t.id}")

    builder.button(text="⬅️ Назад", callback_data=f"download_history_{user_id}")
    builder.adjust(1)
    return builder.as_markup()


def metadata_export_options_keyboard(user_id: int):
    builder = InlineKeyboardBuilder()
    builder.button(text="✨ JSON (Итоговые слитные метаданные)", callback_data=f"run_metadata_export_merged_{user_id}")
    builder.button(text="📜 JSON (Полная история логов)", callback_data=f"run_metadata_export_no_{user_id}")
    builder.button(text="🔒 JSON (Обезличенная история)", callback_data=f"run_metadata_export_yes_{user_id}")
    builder.button(text="⬅️ Назад в профиль", callback_data=f"view_client_{user_id}")
    builder.adjust(1)
    return builder.as_markup()


def test_attempt_export_options_keyboard(user_id: int):
    builder = InlineKeyboardBuilder()
    builder.button(text="JSON (Обычный)", callback_data=f"run_test_attempts_export_no_{user_id}")
    builder.button(text="JSON (Обезличенный)", callback_data=f"run_test_attempts_export_yes_{user_id}")
    builder.button(text="⬅️ Назад в профиль", callback_data=f"view_client_{user_id}")
    builder.adjust(1)
    return builder.as_markup()


def card_selection_keyboard(category: str, card_ids: list):
    builder = InlineKeyboardBuilder()
    for i, card_id in enumerate(card_ids, 1):
        builder.button(text=str(i), callback_data=f"card_select_{category}_{card_id}")
    n = len(card_ids)
    if n <= 3:
        builder.adjust(n)
    elif n == 4:
        builder.adjust(2, 2)
    elif n <= 6:
        builder.adjust(3, 3)
    elif n <= 8:
        builder.adjust(4, 4)
    elif n <= 16:
        builder.adjust(4)
    else:
        builder.adjust(3)
    return builder.as_markup()


# ──────────────── Медиа-коллекции — клавиатуры ────────────────

def admin_collections_list_keyboard(collections: list, page: int = 0, total_pages: int = 1):
    builder = InlineKeyboardBuilder()
    for c in collections:
        builder.button(text=f"📂 {c['name']} ({c['count']})", callback_data=f"admin_coll_view_{c['id']}_{page}")
    builder.adjust(1)

    if total_pages > 1:
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_collections_page_{page - 1}"))
        nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_collections_page_{page + 1}"))
        builder.row(*nav)

    builder.row(InlineKeyboardButton(text="➕ Создать коллекцию", callback_data=f"admin_coll_create_{page}"))
    builder.row(InlineKeyboardButton(text="⬅️ В админ-панель", callback_data="admin_panel"))
    return builder.as_markup()


def admin_collection_detail_keyboard(coll_id: int, list_page: int = 0):
    builder = InlineKeyboardBuilder()
    builder.button(text="✏️ Переименовать", callback_data=f"admin_coll_rename_{coll_id}_{list_page}")
    builder.button(text="📁 Файлы", callback_data=f"admin_coll_files_{coll_id}_0_{list_page}")
    builder.button(text="➕ Загрузить файл", callback_data=f"admin_coll_upload_{coll_id}_{list_page}")
    builder.button(text="🗑️ Удалить коллекцию", callback_data=f"admin_coll_delete_{coll_id}_{list_page}")
    builder.button(text="⬅️ К списку коллекций", callback_data=f"admin_collections_page_{list_page}")
    builder.adjust(1)
    return builder.as_markup()


def admin_collection_files_keyboard(
    coll_id: int,
    all_media: list,
    assigned_ids: set | None = None,
    page: int = 0,
    total_pages: int = 1,
    list_page: int = 0,
):
    builder = InlineKeyboardBuilder()
    for m in all_media:
        if m.media_type == "audio":
            icon = "🎵"
        elif m.media_type == "video":
            icon = "🎬"
        elif m.media_type == "document":
            icon = "📄"
        else:
            icon = "🖼️"
        label = f"{icon} {m.file_name or m.id} [{m.media_type}]"
        builder.button(text=label, callback_data=f"admin_coll_file_view_{coll_id}_{m.id}_{page}_{list_page}")
    builder.adjust(1)

    if total_pages > 1:
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_coll_files_{coll_id}_{page - 1}_{list_page}"))
        nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_coll_files_{coll_id}_{page + 1}_{list_page}"))
        builder.row(*nav)

    builder.row(InlineKeyboardButton(text="➕ Загрузить файл", callback_data=f"admin_coll_upload_files_{coll_id}_{page}_{list_page}"))
    builder.row(InlineKeyboardButton(text="📎 Подключить существующий", callback_data=f"admin_coll_attach_{coll_id}_{page}_{list_page}"))
    builder.row(InlineKeyboardButton(text="⬅️ К коллекции", callback_data=f"admin_coll_view_{coll_id}_{list_page}"))
    return builder.as_markup()


def admin_collection_attach_keyboard(
    coll_id: int,
    all_media: list,
    assigned_ids: set,
    page: int,
    total_pages: int,
    list_page: int = 0,
):
    builder = InlineKeyboardBuilder()
    for m in all_media:
        is_in = m.id in assigned_ids
        action = "remove" if is_in else "add"
        icon = "✅" if is_in else "⭕️"
        label = f"{icon} {m.file_name or m.id} [{m.media_type}]"
        builder.button(text=label, callback_data=f"coll_file_{action}_{coll_id}_{m.id}_{page}_{list_page}")
    builder.adjust(1)

    if total_pages > 1:
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_coll_attach_{coll_id}_{page - 1}_{list_page}"))
        nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_coll_attach_{coll_id}_{page + 1}_{list_page}"))
        builder.row(*nav)
    builder.row(InlineKeyboardButton(text="⬅️ К файлам коллекции", callback_data=f"admin_coll_files_{coll_id}_{page}_{list_page}"))
    return builder.as_markup()


def collection_media_edit_keyboard(media_id: int, coll_id: int, page: int = 0, list_page: int = 0, *, is_image: bool = False):
    builder = InlineKeyboardBuilder()
    if is_image:
        builder.button(text="🧩 Шаблон изображения", callback_data=f"mt:home:{media_id}:{coll_id}:{page}:{list_page}:-1")
    builder.button(text="✏️ Имя", callback_data=f"admin_coll_media_editname_{media_id}_{coll_id}_{page}_{list_page}")
    builder.button(text="📂 Категория", callback_data=f"admin_coll_media_editcat_{media_id}_{coll_id}_{page}_{list_page}")
    builder.button(text="📝 Описание", callback_data=f"admin_coll_media_editdesc_{media_id}_{coll_id}_{page}_{list_page}")
    builder.button(text="🔄 Заменить файл", callback_data=f"admin_coll_media_editfile_{media_id}_{coll_id}_{page}_{list_page}")
    builder.button(text="🗑️ Удалить", callback_data=f"admin_coll_media_delete_{media_id}_{coll_id}_{page}_{list_page}")
    builder.button(text="⬅️ Назад к файлам", callback_data=f"admin_coll_files_{coll_id}_{page}_{list_page}")
    builder.adjust(2, 2, 1, 1)
    return builder.as_markup()


def assign_collections_to_topic_keyboard(topic_id: int, all_colls: list, assigned_ids: set, page: int, total_pages: int, *, topic_page: int = 0):
    topic_page = normalize_topic_page(topic_page)
    builder = InlineKeyboardBuilder()
    for c in all_colls:
        is_assigned = c['id'] in assigned_ids
        text = f"✅ {c['name']}" if is_assigned else f"⭕️ {c['name']}"
        action = "remove" if is_assigned else "add"
        builder.button(text=text, callback_data=append_topic_page(f"topcoll_{action}_{topic_id}_{c['id']}_{page}", topic_page))
    builder.adjust(1)

    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton(text="⬅️", callback_data=append_topic_page(f"assign_coll_topic_{topic_id}_page_{page - 1}", topic_page)))
    nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav.append(InlineKeyboardButton(text="➡️", callback_data=append_topic_page(f"assign_coll_topic_{topic_id}_page_{page + 1}", topic_page)))
    if nav:
        builder.row(*nav)

    builder.row(InlineKeyboardButton(text="⬅️ Назад к теме", callback_data=f"cancel_state_{topic_edit_callback(topic_id, topic_page)}"))
    return builder.as_markup()


def assign_collections_to_main_keyboard(all_colls: list, assigned_ids: set, page: int, total_pages: int):
    builder = InlineKeyboardBuilder()
    for c in all_colls:
        is_assigned = c['id'] in assigned_ids
        text = f"✅ {c['name']}" if is_assigned else f"⭕️ {c['name']}"
        action = "remove" if is_assigned else "add"
        builder.button(text=text, callback_data=f"maincoll_{action}_{c['id']}_{page}")
    builder.adjust(1)

    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_main_collections_page_{page - 1}"))
    nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_main_collections_page_{page + 1}"))
    if nav:
        builder.row(*nav)
    builder.row(InlineKeyboardButton(text="⬅️ Назад к общим настройкам", callback_data="admin_general_settings"))
    return builder.as_markup()


# ──────────────── Реферальная программа — клавиатуры ────────────────

def admin_referral_menu_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="⚙️ Настройки", callback_data="admin_referral_settings")
    builder.button(text="📩 Шаблоны приглашений", callback_data="admin_referral_templates")
    builder.button(text="👥 Список рефереров", callback_data="admin_referral_referrers_0")
    builder.button(text="⬅️ Назад", callback_data="admin_subscriptions")
    builder.adjust(1)
    return builder.as_markup()


def admin_referral_settings_keyboard(config):
    builder = InlineKeyboardBuilder()

    enabled_label = "✅ Программа: Вкл" if config.referral_enabled else "❌ Программа: Выкл"
    builder.button(text=enabled_label, callback_data="admin_referral_toggle_enabled")

    builder.button(
        text=f"🎁 Бонус рефереру: {config.referral_bonus_days_referrer} дн.",
        callback_data="admin_referral_set_bonus_referrer"
    )
    builder.button(
        text=f"🎁 Бонус рефералу: {config.referral_bonus_days_referral} дн.",
        callback_data="admin_referral_set_bonus_referral"
    )

    pay_label = "✅ Бонус за оплату: Вкл" if config.referral_pay_bonus_enabled else "❌ Бонус за оплату: Выкл"
    builder.button(text=pay_label, callback_data="admin_referral_toggle_pay_bonus")

    builder.button(
        text=f"💰 Дней за оплату: {config.referral_pay_bonus_days}",
        callback_data="admin_referral_set_pay_days"
    )

    first_only_label = "1️⃣ За 1-ю оплату" if config.referral_pay_bonus_first_only else "♾️ За каждую оплату"
    builder.button(text=first_only_label, callback_data="admin_referral_toggle_pay_first_only")

    builder.button(
        text=f"🔤 Кнопка меню: «{admin_label('subscription_config', config, 'referral_btn_name')}»"[:64],
        callback_data="admin_referral_set_btn_name"
    )
    builder.button(
        text=f"🔤 Кнопка подписки: «{admin_label('subscription_config', config, 'referral_sub_btn_name')}»"[:64],
        callback_data="admin_referral_set_sub_btn_name"
    )

    builder.button(text="⬅️ Назад", callback_data="admin_referral_menu")
    builder.adjust(1)
    return builder.as_markup()


def admin_referral_input_cancel_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="⬅️ Назад", callback_data="admin_referral_cancel_input")
    return builder.as_markup()


def admin_referral_referrers_keyboard(referrers: list, page: int, total_pages: int):
    builder = InlineKeyboardBuilder()
    for r in referrers:
        name = r['name']
        count = r['count']
        total_amt = r['total']
        uid = r['id']
        builder.button(
            text=f"👤 {name} — {count} реф. | {total_amt:.0f} руб.",
            callback_data=f"admin_referral_referrer_{uid}_0"
        )
    builder.adjust(1)  # one referrer per row

    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_referral_referrers_{page - 1}"))
    if total_pages > 1:
        nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_referral_referrers_{page + 1}"))
    if nav:
        builder.row(*nav)

    builder.row(InlineKeyboardButton(text="⬅️ Назад", callback_data="admin_referral_menu"))
    return builder.as_markup()


def admin_referral_referrer_detail_keyboard(referrer_id: int, page: int, total_pages: int):
    builder = InlineKeyboardBuilder()

    nav = []
    if page > 0:
        nav.append(InlineKeyboardButton(text="⬅️", callback_data=f"admin_referral_referrer_{referrer_id}_{page - 1}"))
    if total_pages > 1:
        nav.append(InlineKeyboardButton(text=f"{page + 1}/{total_pages}", callback_data="noop"))
    if page < total_pages - 1:
        nav.append(InlineKeyboardButton(text="➡️", callback_data=f"admin_referral_referrer_{referrer_id}_{page + 1}"))
    if nav:
        builder.row(*nav)

    builder.row(InlineKeyboardButton(text="⬅️ К списку", callback_data="admin_referral_referrers_0"))
    return builder.as_markup()


def referral_template_share_keyboard(share_url: str, locale: str = "ru"):
    """Кнопка «Поделиться» под каждым шаблоном приглашения (открывает диалог контактов)."""
    builder = InlineKeyboardBuilder()
    builder.button(
        text=translate("ui.referral.share", locale, fallback="📤 Поделиться"),
        url=share_url,
    )
    return builder.as_markup()


def admin_referral_templates_keyboard(templates: list):
    """Список шаблонов приглашений для администратора."""
    builder = InlineKeyboardBuilder()
    for tpl in templates:
        short_text = admin_label('referral_template', tpl, 'text')[:40].replace('\n', ' ')
        status = "✅" if tpl.is_enabled else "❌"
        builder.button(
            text=f"{status} {tpl.order_num + 1}. {short_text}…",
            callback_data=f"admin_ref_tpl_{tpl.id}"
        )
    builder.button(text="➕ Добавить шаблон", callback_data="admin_ref_tpl_add")
    builder.button(text="⬅️ Назад", callback_data="admin_referral_menu")
    builder.adjust(1)
    return builder.as_markup()


def admin_referral_template_detail_keyboard(tpl_id: int, is_enabled: bool):
    """Кнопки для управления конкретным шаблоном приглашения."""
    builder = InlineKeyboardBuilder()
    toggle_label = "❌ Отключить" if is_enabled else "✅ Включить"
    builder.button(text="✏️ Редактировать", callback_data=f"admin_ref_tpl_edit_{tpl_id}")
    builder.button(text=toggle_label, callback_data=f"admin_ref_tpl_toggle_{tpl_id}")
    builder.button(text="⬆️ Выше", callback_data=f"admin_ref_tpl_up_{tpl_id}")
    builder.button(text="⬇️ Ниже", callback_data=f"admin_ref_tpl_down_{tpl_id}")
    builder.button(text="🗑 Удалить", callback_data=f"admin_ref_tpl_del_{tpl_id}")
    builder.button(text="⬅️ К шаблонам", callback_data="admin_referral_templates")
    builder.adjust(1)
    return builder.as_markup()


def admin_referral_template_confirm_delete_keyboard(tpl_id: int):
    builder = InlineKeyboardBuilder()
    builder.button(text="🗑 Да, удалить", callback_data=f"admin_ref_tpl_del_confirm_{tpl_id}")
    builder.button(text="⬅️ Отмена", callback_data=f"admin_ref_tpl_{tpl_id}")
    builder.adjust(1)
    return builder.as_markup()


def admin_referral_template_input_cancel_keyboard():
    builder = InlineKeyboardBuilder()
    builder.button(text="⬅️ Отмена", callback_data="admin_referral_templates")
    return builder.as_markup()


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


def admin_ai_logs_keyboard(
    logs,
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
    selected_ids=(),
):
    request_type = request_type if request_type in {"all", "chat", "followup"} else "all"
    status = status if status in {"all", "success", "error"} else "all"
    has_custom_dates = period == "custom" and date_from is not None and date_to is not None
    effective_period = "custom" if has_custom_dates else (period if period in VALID_PRESET_PERIODS else "all")
    selected_set = {int(item) for item in (selected_ids or ())}

    def list_callback(
        target_page: int,
        *,
        target_period: str = effective_period,
        target_date_from: date | None = date_from if has_custom_dates else None,
        target_date_to: date | None = date_to if has_custom_dates else None,
        target_type: str = request_type,
        target_status: str = status,
        target_selecting: bool = selecting,
    ) -> str:
        return build_ai_logs_list_callback(
            page=target_page,
            filter_user_id=filter_user_id,
            period=target_period,
            date_from=target_date_from,
            date_to=target_date_to,
            request_type=target_type,
            status=target_status,
            selecting=target_selecting,
        )

    builder = InlineKeyboardBuilder()
    for log in logs:
        if selecting:
            prefix = "☑️ " if int(log.id) in selected_set else "⬜️ "
            text = f"{prefix}{format_ai_log_button(log, max_length=57)}"
            cb = build_ai_logs_toggle_callback(
                int(log.id),
                page=page,
                filter_user_id=filter_user_id,
                period=effective_period,
                date_from=date_from if has_custom_dates else None,
                date_to=date_to if has_custom_dates else None,
                request_type=request_type,
                status=status,
            )
        else:
            text = format_ai_log_button(log)
            cb = build_ai_log_detail_callback(
                int(log.id),
                page=page,
                filter_user_id=filter_user_id,
                period=effective_period,
                date_from=date_from if has_custom_dates else None,
                date_to=date_to if has_custom_dates else None,
                request_type=request_type,
                status=status,
            )
        builder.button(text=text, callback_data=cb)

    builder.adjust(1)
    for navigation_row in fixed_pagination_rows(page, total_pages, list_callback):
        builder.row(*navigation_row)

    period_labels = (("Сегодня", "today"), ("7 дней", "7d"), ("30 дней", "30d"), ("Все", "all"))
    builder.row(*[
        InlineKeyboardButton(
            text=("✅ " if value == effective_period else "") + label,
            callback_data=list_callback(0, target_period=value, target_date_from=None, target_date_to=None),
        )
        for label, value in period_labels
    ])
    type_labels = (("Все типы", "all"), ("Обычные", "chat"), ("Догоняющие", "followup"))
    builder.row(*[
        InlineKeyboardButton(
            text=("✅ " if value == request_type else "") + label,
            callback_data=list_callback(0, target_type=value),
        )
        for label, value in type_labels
    ])
    status_labels = (("Все статусы", "all"), ("✅ Успех", "success"), ("❌ Ошибки", "error"))
    builder.row(*[
        InlineKeyboardButton(
            text=("✅ " if value == status else "") + label,
            callback_data=list_callback(0, target_status=value),
        )
        for label, value in status_labels
    ])

    date_btn_text = (
        f"✅ {format_period_short_label(date_from, date_to)}"
        if has_custom_dates
        else "📅 Даты"
    )
    date_btn_cb = build_ai_logs_date_prompt_callback(
        page=page,
        filter_user_id=filter_user_id,
        period=effective_period,
        date_from=date_from if has_custom_dates else None,
        date_to=date_to if has_custom_dates else None,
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
            date_from=date_from if has_custom_dates else None,
            date_to=date_to if has_custom_dates else None,
            request_type=request_type,
            status=status,
        )
    else:
        select_btn_text = "☑️ Выбрать"
        select_btn_cb = build_ai_logs_select_enter_callback(
            page=page,
            filter_user_id=filter_user_id,
            period=effective_period,
            date_from=date_from if has_custom_dates else None,
            date_to=date_to if has_custom_dates else None,
            request_type=request_type,
            status=status,
        )
    builder.row(
        InlineKeyboardButton(text=date_btn_text, callback_data=date_btn_cb),
        InlineKeyboardButton(text=select_btn_text, callback_data=select_btn_cb),
    )

    if selecting:
        sel_actions = []
        if logs:
            all_page_selected = all(int(log.id) in selected_set for log in logs)
            sel_actions.append(InlineKeyboardButton(
                text="☐ Снять стр." if all_page_selected else "☑️ Выбрать стр.",
                callback_data=build_ai_logs_select_page_callback(
                    page=page,
                    filter_user_id=filter_user_id,
                    period=effective_period,
                    date_from=date_from if has_custom_dates else None,
                    date_to=date_to if has_custom_dates else None,
                    request_type=request_type,
                    status=status,
                ),
            ))
        if selected_set:
            sel_actions.append(InlineKeyboardButton(
                text="🗑 Очистить",
                callback_data=build_ai_logs_select_clear_callback(
                    page=page,
                    filter_user_id=filter_user_id,
                    period=effective_period,
                    date_from=date_from if has_custom_dates else None,
                    date_to=date_to if has_custom_dates else None,
                    request_type=request_type,
                    status=status,
                ),
            ))
        if sel_actions:
            builder.row(*sel_actions)
        builder.row(InlineKeyboardButton(
            text=f"📦 Скачать выбранные ({len(selected_set)})",
            callback_data=build_ai_logs_export_selected_callback(filter_user_id=filter_user_id),
        ))
    else:
        builder.row(InlineKeyboardButton(
            text="📦 Скачать пакет логов",
            callback_data=build_ai_logs_export_callback(
                filter_user_id=filter_user_id,
                period=effective_period,
                date_from=date_from if has_custom_dates else None,
                date_to=date_to if has_custom_dates else None,
                request_type=request_type,
                status=status,
            ),
        ))

    back_cb = f"view_client_{filter_user_id}" if filter_user_id else "admin_ai_settings"
    builder.row(InlineKeyboardButton(text="⬅️ Назад", callback_data=back_cb))
    return builder.as_markup()


def admin_ai_logs_date_prompt_keyboard(
    *,
    has_custom_dates: bool = False,
    back_callback: str = AI_LOGS_DATE_CANCEL_CALLBACK,
    reset_callback: str = AI_LOGS_DATE_RESET_CALLBACK,
) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    if has_custom_dates:
        builder.button(text="🔄 Сбросить даты", callback_data=reset_callback)
    builder.button(text="⬅️ Назад к логам", callback_data=back_callback)
    builder.adjust(1)
    return builder.as_markup()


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
):
    builder = InlineKeyboardBuilder()
    builder.button(text="📄 Скачать .txt файл лога", callback_data=f"admin_ai_log_file_{log_id}")
    has_custom_dates = period == "custom" and date_from is not None and date_to is not None
    back_cb = build_ai_logs_list_callback(
        page=page,
        filter_user_id=filter_user_id,
        period="custom" if has_custom_dates else (period if period in VALID_PRESET_PERIODS else "all"),
        date_from=date_from if has_custom_dates else None,
        date_to=date_to if has_custom_dates else None,
        request_type=request_type,
        status=status,
    )
    builder.button(text="⬅️ Назад к логам", callback_data=back_cb)
    builder.adjust(1)
    return builder.as_markup()


def ai_retry_keyboard(
    log_id: int,
    *,
    locale: str = "ru",
    text: str | None = None,
) -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    button_text = text or translate("ui.ai.retry_request", locale, fallback="🔄 Повторить запрос")
    builder.button(text=button_text, callback_data=f"ai_retry:{log_id}")
    return builder.as_markup()
