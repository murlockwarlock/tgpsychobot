from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

os.environ.setdefault("BOT_TOKEN", "test")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")

import database
from database import (
    AIConfig,
    AIModelSettings,
    Base,
    BotAddressingConfig,
    BotGeneralConfig,
    BotSystemMessage,
    BotTranslation,
    Mailing,
    TelegramPendingAIReply,
    User,
)
from provider_models import PROVIDER_DEEPSEEK, PROVIDER_OPENROUTER


class _FakeConnection:
    def __init__(self, dialect_name: str, events: list):
        self.dialect = SimpleNamespace(name=dialect_name)
        self.events = events

    async def execute(self, statement, parameters=None):
        self.events.append(("execute", str(statement), parameters))

    async def run_sync(self, operation):
        self.events.append(("run_sync", operation))


class _BeginContext:
    def __init__(self, connection: _FakeConnection, events: list):
        self.connection = connection
        self.events = events

    async def __aenter__(self):
        self.events.append("begin")
        return self.connection

    async def __aexit__(self, *_args):
        self.events.append("commit")
        return False


class _FakeEngine:
    def __init__(self, connection: _FakeConnection, events: list):
        self.connection = connection
        self.events = events

    def begin(self):
        return _BeginContext(self.connection, self.events)


class _FakeSession:
    def __init__(self, events: list):
        self.events = events

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def get(self, _model, _key):
        return None

    async def execute(self, _statement, _parameters=None):
        return SimpleNamespace(
            scalars=lambda: SimpleNamespace(all=lambda: []),
        )

    def add(self, value):
        self.events.append(("add", value))

    async def commit(self):
        self.events.append("session_commit")


def _install_fake_init_dependencies(monkeypatch, dialect_name: str):
    events = []
    connection = _FakeConnection(dialect_name, events)
    monkeypatch.setattr(database, "engine", _FakeEngine(connection, events))
    monkeypatch.setattr(
        database,
        "async_session_maker",
        lambda: _FakeSession(events),
    )
    return events


@pytest.mark.asyncio
async def test_postgresql_init_locks_before_create_all_and_migrations(monkeypatch):
    events = _install_fake_init_dependencies(monkeypatch, "postgresql")

    await database.init_db()

    assert [event[0] if isinstance(event, tuple) else event for event in events[:5]] == [
        "begin",
        "execute",
        "run_sync",
        "run_sync",
        "commit",
    ]
    lock_event = events[1]
    assert "pg_advisory_xact_lock" in lock_event[1]
    assert lock_event[2] == {"lock_key": database.DATABASE_INIT_ADVISORY_LOCK_KEY}


@pytest.mark.asyncio
async def test_sqlite_init_does_not_execute_postgresql_advisory_lock(monkeypatch):
    events = _install_fake_init_dependencies(monkeypatch, "sqlite")

    await database.init_db()

    assert not any(
        isinstance(event, tuple) and event[0] == "execute"
        for event in events
    )
    assert [event[0] if isinstance(event, tuple) else event for event in events[:4]] == [
        "begin",
        "run_sync",
        "run_sync",
        "commit",
    ]


@pytest.mark.asyncio
async def test_init_db_still_succeeds_on_sqlite(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'database-init.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        await database.init_db()
        async with engine.connect() as connection:
            has_pending_table = await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).has_table(
                    TelegramPendingAIReply.__tablename__
                )
            )
        assert has_pending_table is True
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_adds_multilingual_foundation_with_safe_defaults(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'multilingual-foundation.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        await database.init_db()
        async with engine.connect() as connection:
            user_columns = await connection.run_sync(
                lambda sync_connection: {
                    column["name"] for column in inspect(sync_connection).get_columns("users")
                }
            )
            general_columns = await connection.run_sync(
                lambda sync_connection: {
                    column["name"] for column in inspect(sync_connection).get_columns("bot_general_config")
                }
            )
            has_translation_table = await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).has_table("bot_translations")
            )
            assert has_translation_table is True

        assert "telegram_language_code" in user_columns
        assert {
            "ai_processing_message_text_explicit",
            "telegram_default_language",
            "telegram_language_selection_enabled",
            "telegram_enabled_languages",
            "multilingual_authoring_enabled",
            "translations_revision",
        } <= general_columns

        async with sessions() as session:
            config = await session.get(BotGeneralConfig, 1)
            session.add(User(id=987654321, first_name="Legacy"))
            await session.commit()
            user = await session.get(User, 987654321)

        assert config.telegram_default_language == "ru"
        assert config.telegram_language_selection_enabled is False
        assert config.telegram_enabled_languages == '["ru"]'
        assert config.multilingual_authoring_enabled is False
        assert config.translations_revision == 0
        assert config.ai_processing_message_text_explicit is False
        assert user.telegram_language_code is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_adds_multilingual_authoring_flag_to_legacy_config(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'legacy-authoring-flag.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            await connection.execute(text(
                "ALTER TABLE bot_general_config DROP COLUMN multilingual_authoring_enabled"
            ))
        await database.init_db()
        async with sessions() as session:
            config = await session.get(BotGeneralConfig, 1)
            assert config.multilingual_authoring_enabled is False
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_preserves_legacy_waiting_text_and_marks_it_explicit(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'legacy-waiting-text.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            session.add(BotGeneralConfig(id=1, ai_processing_message_text="Старый текст ожидания"))
            await session.commit()
        async with engine.begin() as connection:
            await connection.execute(text(
                "ALTER TABLE bot_general_config DROP COLUMN ai_processing_message_text_explicit"
            ))

        await database.init_db()

        async with sessions() as session:
            config = await session.get(BotGeneralConfig, 1)

        assert config.ai_processing_message_text == "Старый текст ожидания"
        assert config.ai_processing_message_text_explicit is True
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_adds_informal_addressing_style_to_legacy_config(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'legacy-addressing-style.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            session.add(BotGeneralConfig(id=1, ai_processing_message_text="Думаю..."))
            await session.commit()
        async with engine.begin() as connection:
            await connection.execute(text(
                "ALTER TABLE bot_general_config DROP COLUMN addressing_style"
            ))

        await database.init_db()

        async with engine.connect() as connection:
            general_columns = await connection.run_sync(
                lambda sync_connection: {
                    column["name"] for column in inspect(sync_connection).get_columns("bot_general_config")
                }
            )
            has_system_messages_table = await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).has_table("bot_system_messages")
            )
        async with sessions() as session:
            config = await session.get(BotGeneralConfig, 1)

        assert "addressing_style" in general_columns
        assert has_system_messages_table is True
        assert config.addressing_style == "informal"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_scopes_legacy_system_messages_for_telegram_and_max(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'legacy-system-message-scope.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            await connection.execute(text("DROP TABLE bot_system_messages"))
            await connection.execute(text(
                "CREATE TABLE bot_system_messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "translation_key VARCHAR(255) NOT NULL, "
                "locale VARCHAR(8) NOT NULL, "
                "addressing_style VARCHAR(16) NOT NULL, "
                "text TEXT NOT NULL, "
                "updated_at DATETIME NOT NULL, "
                "CONSTRAINT uq_bot_system_message_key_locale_style "
                "UNIQUE (translation_key, locale, addressing_style)"
                ")"
            ))
            await connection.execute(text(
                "INSERT INTO bot_system_messages "
                "(translation_key, locale, addressing_style, text, updated_at) "
                "VALUES ('ui.ai.busy', 'ru', 'formal', 'LEGACY', CURRENT_TIMESTAMP)"
            ))

        await database.init_db()

        async with sessions() as session:
            rows = (
                await session.scalars(
                    select(BotSystemMessage).where(
                        BotSystemMessage.translation_key == "ui.ai.busy",
                        BotSystemMessage.locale == "ru",
                        BotSystemMessage.addressing_style == "formal",
                    )
                )
            ).all()
            scopes = (
                await session.scalars(select(BotAddressingConfig))
            ).all()

        assert {(row.bot_scope, row.text) for row in rows} == {
            ("telegram", "LEGACY"),
            ("max", "LEGACY"),
        }
        assert {row.bot_scope for row in scopes} == {"telegram", "max"}
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_repeated_init_db_does_not_resync_system_messages_between_scopes(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'repeated-system-message-init.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        await database.init_db()
        async with sessions() as session:
            session.add_all([
                BotSystemMessage(
                    bot_scope="telegram",
                    translation_key="ui.ai.busy",
                    locale="ru",
                    addressing_style="informal",
                    text="TELEGRAM EDIT",
                ),
                BotSystemMessage(
                    bot_scope="telegram",
                    translation_key="ui.ai.retry_stale",
                    locale="ru",
                    addressing_style="informal",
                    text="TELEGRAM RESET SOURCE",
                ),
                BotSystemMessage(
                    bot_scope="max",
                    translation_key="ui.ai.retry_already_used",
                    locale="ru",
                    addressing_style="informal",
                    text="MAX EDIT",
                ),
                BotSystemMessage(
                    bot_scope="max",
                    translation_key="ui.ai.retry_stale",
                    locale="ru",
                    addressing_style="informal",
                    text="MAX RESET",
                ),
            ])
            await session.commit()

        await database.init_db()

        async with sessions() as session:
            assert await session.scalar(
                select(BotSystemMessage).where(
                    BotSystemMessage.bot_scope == "max",
                    BotSystemMessage.translation_key == "ui.ai.busy",
                )
            ) is None
            assert await session.scalar(
                select(BotSystemMessage).where(
                    BotSystemMessage.bot_scope == "max",
                    BotSystemMessage.translation_key == "ui.ai.retry_request",
                )
            ) is None
            max_edit = await session.scalar(
                select(BotSystemMessage).where(
                    BotSystemMessage.bot_scope == "max",
                    BotSystemMessage.translation_key == "ui.ai.retry_already_used",
                )
            )
            telegram_edit = await session.scalar(
                select(BotSystemMessage).where(
                    BotSystemMessage.bot_scope == "telegram",
                    BotSystemMessage.translation_key == "ui.ai.busy",
                )
            )
            assert max_edit.text == "MAX EDIT"
            assert telegram_edit.text == "TELEGRAM EDIT"
            max_reset = await session.scalar(
                select(BotSystemMessage).where(
                    BotSystemMessage.bot_scope == "max",
                    BotSystemMessage.translation_key == "ui.ai.retry_stale",
                )
            )
            await session.delete(max_reset)
            await session.commit()

        await database.init_db()

        async with sessions() as session:
            assert await session.scalar(
                select(BotSystemMessage).where(
                    BotSystemMessage.bot_scope == "max",
                    BotSystemMessage.translation_key == "ui.ai.retry_stale",
                )
            ) is None
            telegram_reset_source = await session.scalar(
                select(BotSystemMessage).where(
                    BotSystemMessage.bot_scope == "telegram",
                    BotSystemMessage.translation_key == "ui.ai.retry_stale",
                )
            )
            assert telegram_reset_source.text == "TELEGRAM RESET SOURCE"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_maps_legacy_generation_settings_to_active_model_scope(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'model-settings-migration.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        await database.init_db()
        async with sessions() as session:
            config = await session.get(AIConfig, 1)
            config.provider = PROVIDER_DEEPSEEK
            config.deepseek_model = "deepseek-flash"
            config.max_output_tokens = 12000
            config.temperature = 0.4
            config.deepseek_thinking_enabled = True
            existing = await session.scalar(
                select(AIModelSettings).where(
                    AIModelSettings.provider == PROVIDER_DEEPSEEK,
                    AIModelSettings.model == "deepseek-flash",
                    AIModelSettings.channel == "chat",
                )
            )
            if existing is not None:
                await session.delete(existing)
            await session.commit()

        await database.init_db()

        async with sessions() as session:
            settings = await session.scalar(
                select(AIModelSettings).where(
                    AIModelSettings.provider == PROVIDER_DEEPSEEK,
                    AIModelSettings.model == "deepseek-flash",
                    AIModelSettings.channel == "chat",
                )
            )
            config = await session.get(AIConfig, 1)

        assert settings is not None
        assert settings.max_output_tokens == 12000
        assert settings.temperature == 0.4
        assert settings.reasoning_effort == "high"
        assert config.max_output_tokens == 12000
        assert config.deepseek_thinking_enabled is True
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_keeps_multilingual_mode_off_for_legacy_multilingual_config(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'legacy-multilingual-mode.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        async with sessions() as session:
            session.add(BotGeneralConfig(
                id=1,
                telegram_default_language="ru",
                telegram_language_selection_enabled=True,
                telegram_enabled_languages='["ru", "en", "pt"]',
                translations_revision=0,
            ))
            session.add_all([
                BotTranslation(locale="en", translation_key="topic.17.name", text="Relationships", source_hash="legacy"),
                BotTranslation(locale="pt", translation_key="topic.17.name", text="Relacionamentos", source_hash="legacy"),
            ])
            await session.commit()

        async with engine.begin() as connection:
            await connection.execute(text(
                "ALTER TABLE bot_general_config DROP COLUMN multilingual_authoring_enabled"
            ))

        await database.init_db()
        async with sessions() as session:
            config = await session.get(BotGeneralConfig, 1)
            assert config.multilingual_authoring_enabled is False
            assert config.telegram_enabled_languages == '["ru", "en", "pt"]'
            assert config.telegram_language_selection_enabled is True
            translations = (await session.execute(
                text("SELECT locale, text FROM bot_translations ORDER BY locale")
            )).all()
            assert translations == [("en", "Relationships"), ("pt", "Relacionamentos")]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_keeps_multilingual_mode_off_for_legacy_en_pt_without_selector(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'legacy-en-pt-no-selector.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            session.add(BotGeneralConfig(
                id=1,
                telegram_default_language="ru",
                telegram_language_selection_enabled=False,
                telegram_enabled_languages='["ru", "en", "pt"]',
                translations_revision=7,
            ))
            await session.commit()
        async with engine.begin() as connection:
            await connection.execute(text(
                "ALTER TABLE bot_general_config DROP COLUMN multilingual_authoring_enabled"
            ))

        await database.init_db()
        async with sessions() as session:
            config = await session.get(BotGeneralConfig, 1)
            assert config.multilingual_authoring_enabled is False
            assert config.telegram_enabled_languages == '["ru", "en", "pt"]'
            assert config.telegram_language_selection_enabled is False
            assert config.translations_revision == 7
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_keeps_multilingual_mode_off_for_legacy_ru_only_config(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'legacy-ru-only.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with engine.begin() as connection:
            await connection.execute(text(
                "ALTER TABLE bot_general_config DROP COLUMN multilingual_authoring_enabled"
            ))

        await database.init_db()
        async with sessions() as session:
            config = await session.get(BotGeneralConfig, 1)
            assert config.multilingual_authoring_enabled is False
            assert config.telegram_enabled_languages == '["ru"]'
            assert config.telegram_language_selection_enabled is False
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_adds_mailing_platform_without_rewriting_history(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'mailing-platform-migration.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with sessions() as session:
            session.add(Mailing(
                text="historical",
                target_audience="all",
                creator_id=42,
                status="completed",
                success_count=3,
                failure_count=1,
            ))
            await session.commit()
        async with engine.begin() as connection:
            await connection.execute(text("ALTER TABLE mailings DROP COLUMN platform"))

        await database.init_db()

        async with engine.connect() as connection:
            columns = await connection.run_sync(
                lambda sync_connection: {column["name"] for column in inspect(sync_connection).get_columns("mailings")}
            )
        async with sessions() as session:
            mailing = await session.scalar(select(Mailing))
        assert "platform" in columns
        assert mailing.text == "historical"
        assert mailing.success_count == 3
        assert mailing.failure_count == 1
        assert mailing.platform is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_migrates_existing_followup_columns(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'followup-migration.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            await connection.execute(text(
                "ALTER TABLE followup_campaigns DROP COLUMN stage_include_unset"
            ))
            await connection.execute(text(
                "ALTER TABLE followup_delivery_attempts DROP COLUMN attempt_count"
            ))
            await connection.execute(text(
                "ALTER TABLE followup_deliveries DROP COLUMN platform"
            ))
            await connection.execute(text(
                "ALTER TABLE followup_deliveries DROP COLUMN external_message_id"
            ))
            await connection.execute(text(
                "INSERT INTO followup_campaigns ("
                "name, is_active, all_topics, include_main_dialogue, stage_mode, stage_values, "
                "metadata_field_path, metadata_operator, metadata_expected_value, stop_events, "
                "timezone, quiet_start_minute, quiet_end_minute, jitter_min_seconds, jitter_max_seconds, "
                "created_at, updated_at"
                ") VALUES ("
                "'legacy', 1, 0, 1, 'selected', 'guide_choice', NULL, NULL, NULL, '', "
                "'Europe/Moscow', 1320, 540, 0, 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP"
                ")"
            ))
            for name, mode, stage_values in (
                ("legacy all", "all", ""),
                ("legacy all except", "all_except", "blocked"),
                ("legacy not set", "not_set", ""),
                ("canonical all except unset", "all_except", "blocked, [не задан]"),
            ):
                await connection.execute(text(
                    "INSERT INTO followup_campaigns ("
                    "name, is_active, all_topics, include_main_dialogue, stage_mode, stage_values, "
                    "metadata_field_path, metadata_operator, metadata_expected_value, stop_events, "
                    "timezone, quiet_start_minute, quiet_end_minute, jitter_min_seconds, jitter_max_seconds, "
                    "created_at, updated_at"
                    ") VALUES ("
                    ":name, 1, 0, 1, :stage_mode, :stage_values, NULL, NULL, NULL, '', "
                    "'Europe/Moscow', 1320, 540, 0, 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP"
                    ")"
                ), {"name": name, "stage_mode": mode, "stage_values": stage_values})
        await database.init_db()
        async with engine.connect() as connection:
            campaign_columns = await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).get_columns("followup_campaigns")
            )
            attempt_columns = await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).get_columns("followup_delivery_attempts")
            )
            delivery_columns = await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).get_columns("followup_deliveries")
            )
            migrated_value = await connection.scalar(text(
                "SELECT stage_include_unset FROM followup_campaigns WHERE name = 'legacy'"
            ))
            migrated_modes = dict((await connection.execute(text(
                "SELECT name, stage_mode FROM followup_campaigns "
                "WHERE name IN ('legacy all', 'legacy all except', 'legacy not set', "
                "'canonical all except unset')"
            ))).all())
        campaign_column = next(column for column in campaign_columns if column["name"] == "stage_include_unset")
        attempt_column = next(column for column in attempt_columns if column["name"] == "attempt_count")
        delivery_platform = next(column for column in delivery_columns if column["name"] == "platform")
        delivery_external_id = next(column for column in delivery_columns if column["name"] == "external_message_id")
        assert campaign_column["nullable"] is False
        assert attempt_column["nullable"] is False
        assert delivery_platform["nullable"] is True
        assert delivery_external_id["nullable"] is True
        assert migrated_value == 0
        assert migrated_modes == {
            "legacy all": "all_legacy",
            "legacy all except": "all_except_legacy",
            "legacy not set": "not_set",
            "canonical all except unset": "all_except",
        }
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_seeds_menu_content_and_preserves_custom_text(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'menu-content-init.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        # First run: fresh DB -> Content("menu") is seeded with neutral placeholder
        await database.init_db()

        async with sessions() as session:
            menu_content = await session.get(database.Content, "menu")
            assert menu_content is not None
            assert menu_content.text_content == "Раздел меню пока не настроен."

            # Update Content("menu") with custom text
            menu_content.text_content = "Пользовательское меню\n[Темы](btn:svc:topics)"
            await session.commit()

        # Second run: re-running init_db must NEVER overwrite custom text
        await database.init_db()

        async with sessions() as session:
            reloaded_menu = await session.get(database.Content, "menu")
            assert reloaded_menu is not None
            assert reloaded_menu.text_content == "Пользовательское меню\n[Темы](btn:svc:topics)"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_init_db_preserves_persisted_openrouter_output_override(tmp_path, monkeypatch):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'model-settings-limit-preservation.db'}"
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "engine", engine)
    monkeypatch.setattr(database, "async_session_maker", sessions)

    try:
        await database.init_db()
        async with sessions() as session:
            session.add(
                AIModelSettings(
                    provider=PROVIDER_OPENROUTER,
                    model="deepseek/deepseek-v4-pro",
                    channel="chat",
                    max_output_tokens=64000,
                )
            )
            session.add(
                AIModelSettings(
                    provider=PROVIDER_OPENROUTER,
                    model="deepseek/deepseek-v4-pro",
                    channel="fallback",
                    max_output_tokens=500000,
                )
            )
            await session.commit()

        await database.init_db()

        async with sessions() as session:
            chat_row = await session.scalar(
                select(AIModelSettings).where(
                    AIModelSettings.provider == PROVIDER_OPENROUTER,
                    AIModelSettings.model == "deepseek/deepseek-v4-pro",
                    AIModelSettings.channel == "chat",
                )
            )
            fb_row = await session.scalar(
                select(AIModelSettings).where(
                    AIModelSettings.provider == PROVIDER_OPENROUTER,
                    AIModelSettings.model == "deepseek/deepseek-v4-pro",
                    AIModelSettings.channel == "fallback",
                )
            )
            assert chat_row.max_output_tokens == 64000
            assert fb_row.max_output_tokens == 500000
    finally:
        await engine.dispose()
