import asyncio
import logging
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import and_, or_, select, update, func
from sqlalchemy.exc import DBAPIError, DisconnectionError, InterfaceError, OperationalError
from sqlalchemy.orm import selectinload

try:
    from asyncpg.exceptions import (
        AdminShutdownError as _AsyncpgAdminShutdownError,
        CannotConnectNowError as _AsyncpgCannotConnectNowError,
        ConnectionDoesNotExistError as _AsyncpgConnectionDoesNotExistError,
        ConnectionFailureError as _AsyncpgConnectionFailureError,
        CrashShutdownError as _AsyncpgCrashShutdownError,
        PostgresConnectionError as _AsyncpgPostgresConnectionError,
        TooManyConnectionsError as _AsyncpgTooManyConnectionsError,
    )

    _ASYNCPG_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
        _AsyncpgCannotConnectNowError,
        _AsyncpgAdminShutdownError,
        _AsyncpgCrashShutdownError,
        _AsyncpgConnectionDoesNotExistError,
        _AsyncpgConnectionFailureError,
        _AsyncpgPostgresConnectionError,
        _AsyncpgTooManyConnectionsError,
    )
except ImportError:
    _ASYNCPG_TRANSIENT_ERRORS = ()
from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramForbiddenError, TelegramRetryAfter

from database import (async_session_maker, BotGeneralConfig, IndexingQueue, KnowledgeBase, Mailing, User,
                      UserSubscription, Message as DBMessage)
from file_parser import parse_file
from mailing_utils import (
    MAX_PLATFORM_USER_ID_OFFSET,
    get_mailing_audience_label,
    render_mailing_text,
    send_mailing_content,
)
from result_history import non_technical_role_filter
from time_helpers import utc_now
from vector_store import delete_document_vectors, update_vector_index
import keyboards as kb
from error_reporting import notify_admins_about_error
from translation_service import (
    refresh_translation_cache,
    resolve_effective_locale,
    runtime_enabled_languages,
    runtime_language_selection_enabled,
    translate,
)
class DailyLimitError(Exception):
    pass


class InsufficientBalanceError(Exception):
    pass


STALE_MAILING_TIMEOUT = timedelta(minutes=30)
TRANSIENT_DB_RETRY_DELAY = 60
TRANSIENT_DB_ALERT_THRESHOLD = 5


_TRANSIENT_PG_SQLSTATES = frozenset({
    "08000",  # connection_exception
    "08003",  # connection_does_not_exist
    "08006",  # connection_failure
    "53300",  # too_many_connections
    "57P01",  # admin_shutdown
    "57P02",  # crash_shutdown
    "57P03",  # cannot_connect_now (recovery mode, starting up, shutting down)
})

_TRANSIENT_DB_MARKERS = (
    "connection refused",
    "connection is closed",
    "underlying connection is closed",
    "server closed the connection",
    "connection was closed",
    "connection reset by peer",
    "terminating connection",
    "the database system is in recovery mode",
    "the database system is starting up",
    "the database system is shutting down",
    "the database system is not yet accepting connections",
    "too many clients already",
)


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        chain.append(current)
        for attr in ("orig", "__cause__", "__context__"):
            nested = getattr(current, attr, None)
            if isinstance(nested, BaseException) and id(nested) not in seen:
                stack.append(nested)
    return chain


def _is_transient_db_error(exc: BaseException) -> bool:
    chain = _iter_exception_chain(exc)
    for current in chain:
        if isinstance(
            current,
            (ConnectionRefusedError, DisconnectionError, InterfaceError, OperationalError),
        ):
            return True
        if _ASYNCPG_TRANSIENT_ERRORS and isinstance(current, _ASYNCPG_TRANSIENT_ERRORS):
            return True
        if isinstance(current, DBAPIError) and getattr(current, "connection_invalidated", False):
            return True
        sqlstate = getattr(current, "sqlstate", None) or getattr(current, "pgcode", None)
        if isinstance(sqlstate, str) and sqlstate.upper() in _TRANSIENT_PG_SQLSTATES:
            return True

    combined_message = " ".join(str(item).lower() for item in chain)
    return any(marker in combined_message for marker in _TRANSIENT_DB_MARKERS)


async def _handle_transient_db_failure(
    bot: Bot,
    *,
    stage: str,
    exc: BaseException,
    failure_count: int,
) -> None:
    logging.warning(
        "Transient DB failure in %s (%s/%s): %s. Retrying in %ss.",
        stage,
        failure_count,
        TRANSIENT_DB_ALERT_THRESHOLD,
        exc,
        TRANSIENT_DB_RETRY_DELAY,
    )
    should_alert = (
        failure_count >= TRANSIENT_DB_ALERT_THRESHOLD
        and failure_count % TRANSIENT_DB_ALERT_THRESHOLD == 0
    )
    if should_alert:
        await notify_admins_about_error(
            bot,
            title="Повторный сбой подключения к БД",
            stage=stage,
            details=str(exc),
            extra={
                "failure_count": failure_count,
                "retry_delay_sec": TRANSIENT_DB_RETRY_DELAY,
            },
            exception=exc,
        )
    await asyncio.sleep(TRANSIENT_DB_RETRY_DELAY)


@dataclass(slots=True)
class IndexingJobPayload:
    id: int
    file_id: str
    filename: str
    uploader_id: int


async def _claim_next_indexing_job() -> IndexingJobPayload | None:
    async with async_session_maker() as session:
        stmt = (
            select(IndexingQueue)
            .where(IndexingQueue.status == 'pending')
            .order_by(IndexingQueue.created_at)
            .limit(1)
        )
        result = await session.execute(stmt)
        job = result.scalar_one_or_none()
        if not job:
            return None

        job.status = 'processing'
        await session.commit()
        return IndexingJobPayload(
            id=job.id,
            file_id=job.file_id,
            filename=job.filename,
            uploader_id=job.uploader_id,
        )


async def _set_indexing_job_status(job_id: int, status: str) -> None:
    async with async_session_maker() as session:
        await session.execute(
            update(IndexingQueue).where(IndexingQueue.id == job_id).values(status=status)
        )
        await session.commit()


async def _create_kb_entry(filename: str, indexed_content: str) -> int:
    async with async_session_maker() as session:
        new_kb_entry = KnowledgeBase(filename=filename, indexed_content=indexed_content)
        session.add(new_kb_entry)
        await session.flush()
        kb_entry_id = new_kb_entry.id
        await session.commit()
        return kb_entry_id


async def _delete_kb_entry(kb_entry_id: int) -> None:
    async with async_session_maker() as session:
        kb_entry = await session.get(KnowledgeBase, kb_entry_id)
        if kb_entry is not None:
            await session.delete(kb_entry)
            await session.commit()


async def process_queue(bot: Bot):
    logging.info("Background worker started.")
    transient_db_failures = 0
    while True:
        try:
            job = await _claim_next_indexing_job()
            transient_db_failures = 0
            if not job:
                await asyncio.sleep(10)
                continue

            logging.info(f"Processing job {job.id} for file {job.filename}")
            progress_msg = None
            kb_entry_id = None
            try:
                progress_msg = await bot.send_message(
                    job.uploader_id,
                    f"⏳ Начинаю обработку файла: `{job.filename}`...",
                )

                await asyncio.sleep(1)
                await bot.edit_message_text(
                    text=f"⏳ Загружаю файл: `{job.filename}`...",
                    chat_id=job.uploader_id,
                    message_id=progress_msg.message_id
                )
                file_info = await bot.get_file(job.file_id)
                file_bytes = await bot.download_file(file_info.file_path)

                await asyncio.sleep(1)
                await bot.edit_message_text(
                    text=f"⏳ Анализирую и извлекаю текст из `{job.filename}`...",
                    chat_id=job.uploader_id,
                    message_id=progress_msg.message_id
                )
                indexed_content = await parse_file(file_bytes, job.filename)
                if not indexed_content:
                    raise ValueError("Не удалось извлечь текст из файла.")

                kb_entry_id = await _create_kb_entry(job.filename, indexed_content)

                await bot.edit_message_text(
                    text=f"⏳ Создаю векторы и индексирую `{job.filename}`...",
                    chat_id=job.uploader_id,
                    message_id=progress_msg.message_id
                )
                await update_vector_index(kb_entry_id, indexed_content)

                await _set_indexing_job_status(job.id, 'completed')
                logging.info(f"Job {job.id} completed successfully.")

                await bot.delete_message(chat_id=job.uploader_id, message_id=progress_msg.message_id)
                await bot.send_message(
                    job.uploader_id,
                    f"✅ Файл `{job.filename}` полностью обработан и добавлен в Базу Знаний.",
                )

            except (DailyLimitError, InsufficientBalanceError) as api_error:
                error_type = 'paused_limit' if isinstance(api_error, DailyLimitError) else 'paused_balance'
                await _set_indexing_job_status(job.id, error_type)

                if isinstance(api_error, DailyLimitError):
                    logging.warning(f"Job {job.id} paused due to daily limit. Worker is sleeping.")
                    msg_text = f"⌛️ Достигнут дневной лимит. Обработка файла `{job.filename}` будет возобновлена позже. Очередь приостановлена."
                    await bot.edit_message_text(
                        text=msg_text,
                        chat_id=job.uploader_id,
                        message_id=progress_msg.message_id
                    )
                    await asyncio.sleep(24 * 60 * 60)
                    async with async_session_maker() as resume_session:
                        await resume_session.execute(
                            update(IndexingQueue).where(IndexingQueue.status == 'paused_limit').values(
                                status='pending'))
                        await resume_session.commit()
                    await bot.send_message(job.uploader_id, "🌞 Лимиты обновлены, возобновляю обработку файлов.")

                elif isinstance(api_error, InsufficientBalanceError):
                    logging.error(f"Job {job.id} paused due to zero balance.")
                    msg_text = f"❗️ Закончился баланс API! Обработка файла `{job.filename}` и вся очередь остановлены."
                    await bot.edit_message_text(
                        text=msg_text,
                        chat_id=job.uploader_id,
                        message_id=progress_msg.message_id
                    )
                    await bot.send_message(job.uploader_id, "Пожалуйста, пополните баланс и нажмите кнопку ниже.",
                                           reply_markup=kb.balance_refilled_keyboard())

            except (TelegramBadRequest, Exception) as e:
                if _is_transient_db_error(e):
                    raise

                if kb_entry_id is not None:
                    delete_document_vectors(kb_entry_id)
                    await _delete_kb_entry(kb_entry_id)

                await _set_indexing_job_status(job.id, 'failed')
                logging.error(f"Job {job.id} failed: {e}")
                await notify_admins_about_error(
                    bot,
                    title="Сбой индексации файла",
                    user_id=job.uploader_id,
                    stage="process_queue",
                    details=str(e),
                    extra={"job_id": job.id, "filename": job.filename},
                    exception=e,
                )
                if progress_msg:
                    await bot.edit_message_text(
                        text=f"❌ Ошибка при обработке `{job.filename}`: {e}",
                        chat_id=job.uploader_id,
                        message_id=progress_msg.message_id
                    )
        except Exception as e:
            if _is_transient_db_error(e):
                transient_db_failures += 1
                await _handle_transient_db_failure(
                    bot,
                    stage="process_queue",
                    exc=e,
                    failure_count=transient_db_failures,
                )
                continue

            transient_db_failures = 0
            logging.critical(f"Critical error in background worker: {e}. Restarting loop in 60s.")
            await notify_admins_about_error(
                bot,
                title="Критический сбой очереди индексации",
                stage="process_queue",
                details=str(e),
                exception=e,
            )
            await asyncio.sleep(60)


async def process_mailings(bot: Bot):
    logging.info("Mailing worker started.")
    transient_db_failures = 0
    while True:
        await asyncio.sleep(15)
        try:
            await refresh_translation_cache(async_session_maker)
            async with async_session_maker() as session:
                now = utc_now()
                telegram_mailing_filter = or_(
                    Mailing.platform == "telegram",
                    and_(
                        Mailing.platform.is_(None),
                        Mailing.creator_id.is_not(None),
                        Mailing.creator_id > 0,
                        Mailing.creator_id < MAX_PLATFORM_USER_ID_OFFSET,
                    ),
                )
                stale_stmt = select(Mailing).where(
                    Mailing.status == 'sending',
                    Mailing.recurring_type.is_(None),
                    telegram_mailing_filter,
                    Mailing.start_time.is_not(None),
                    Mailing.start_time < (now - STALE_MAILING_TIMEOUT),
                )
                stale_mailings = (await session.execute(stale_stmt)).scalars().all()
                if stale_mailings:
                    from database import get_all_admin_ids
                    admin_ids = await get_all_admin_ids()
                    for stale in stale_mailings:
                        stale.status = 'failed'
                        stale.end_time = now
                        stale.failure_count = stale.failure_count or 0
                        logging.error(
                            "Mailing %s marked failed after stale sending timeout audience=%s start_time=%s",
                            stale.id,
                            stale.target_audience,
                            stale.start_time,
                        )
                        for admin_id in admin_ids:
                            try:
                                await bot.send_message(
                                    admin_id,
                                    f"⚠️ Рассылка #{stale.id} помечена как failed\n"
                                    f"Аудитория: {get_mailing_audience_label(stale.target_audience)}\n"
                                    f"Причина: зависла в статусе sending более {int(STALE_MAILING_TIMEOUT.total_seconds() // 60)} минут"
                                )
                            except Exception:
                                pass
                    await session.commit()

                stmt = (
                    select(Mailing)
                    .where(
                        Mailing.status == 'pending',
                        Mailing.recurring_type.is_(None),
                        telegram_mailing_filter,
                    )
                    .order_by(Mailing.created_at)
                    .limit(1)
                )
                result = await session.execute(stmt)
                mailing = result.scalar_one_or_none()
                transient_db_failures = 0
                if not mailing:
                    continue

                general_config = await session.get(BotGeneralConfig, 1)

                mailing.status = 'sending'
                mailing.start_time = now
                await session.commit()

                audience = mailing.target_audience
                success_count, failure_count = 0, 0
                try:
                    telegram_user_filter = User.id < MAX_PLATFORM_USER_ID_OFFSET
                    target_users_stmt = None
                    if audience == "all":
                        target_users_stmt = select(User.id).where(telegram_user_filter)
                    elif audience == "self":
                        target_users_stmt = select(User.id).where(
                            User.id == mailing.creator_id,
                            telegram_user_filter,
                        )
                    elif audience == "no_dialogue":
                        subquery = select(DBMessage.user_id, func.count(DBMessage.id).label("msg_count")).where(
                            non_technical_role_filter(DBMessage)
                        ).group_by(
                            DBMessage.user_id).subquery()
                        target_users_stmt = select(User.id).outerjoin(subquery, User.id == subquery.c.user_id).where(
                            telegram_user_filter,
                            (subquery.c.msg_count == None) | (subquery.c.msg_count <= 1))
                    elif audience == "no_subscription":
                        target_users_stmt = select(User.id).outerjoin(UserSubscription).where(
                            telegram_user_filter,
                            UserSubscription.id == None,
                        )
                    elif audience == "active_subscription":
                        target_users_stmt = select(User.id).join(UserSubscription).where(
                            telegram_user_filter,
                            UserSubscription.end_date > now)
                    elif audience == "inactive_subscription":
                        target_users_stmt = select(User.id).join(UserSubscription).where(
                            telegram_user_filter,
                            UserSubscription.end_date <= now)

                    if target_users_stmt is None:
                        mailing.status = 'failed'
                        mailing.end_time = utc_now()
                        await session.commit()
                        continue

                    user_ids = (await session.execute(target_users_stmt)).scalars().all()
                    logging.info(
                        "Processing mailing id=%s audience=%s recipients=%s",
                        mailing.id,
                        audience,
                        len(user_ids),
                    )

                    for user_id in user_ids:
                        try:
                            target_user = await session.get(User, user_id)
                            locale = resolve_effective_locale(
                                getattr(target_user, "telegram_language_code", None),
                                getattr(general_config, "telegram_default_language", "ru"),
                                runtime_language_selection_enabled(general_config),
                                runtime_enabled_languages(general_config),
                                platform="telegram",
                            )
                            localized_text = translate(
                                f"mailing.{mailing.id}.text",
                                locale,
                                fallback=mailing.text,
                                source=mailing.text or "",
                            )
                            if not localized_text and not mailing.media_file_id:
                                logging.info("Mailing locale omitted mailing_id=%s locale=%s", mailing.id, locale)
                                continue
                            rendered_text = render_mailing_text(localized_text, target_user)
                            await send_mailing_content(bot, user_id, mailing, rendered_text=rendered_text)
                            success_count += 1
                        except TelegramRetryAfter as e:
                            await asyncio.sleep(e.retry_after)
                            try:
                                await send_mailing_content(bot, user_id, mailing, rendered_text=rendered_text)
                                success_count += 1
                            except Exception:
                                failure_count += 1
                        except (TelegramForbiddenError, TelegramBadRequest):
                            failure_count += 1
                        except Exception:
                            failure_count += 1

                        await asyncio.sleep(0.05)

                    mailing.status = 'completed'
                    mailing.end_time = utc_now()
                    mailing.success_count = success_count
                    mailing.failure_count = failure_count
                    await session.commit()

                    from database import get_all_admin_ids
                    report = (
                        f"✅ Рассылка #{mailing.id} завершена!\n"
                        f"Аудитория: {get_mailing_audience_label(audience)}\n"
                        f"Успешно: {success_count}\nОшибки: {failure_count}"
                    )
                    for admin_id in await get_all_admin_ids():
                        try:
                            await bot.send_message(admin_id, report)
                        except Exception:
                            pass
                except Exception as e:
                    if _is_transient_db_error(e):
                        raise

                    logging.exception("Mailing worker failed for mailing id=%s", mailing.id)
                    mailing.status = 'failed'
                    mailing.end_time = utc_now()
                    mailing.success_count = success_count
                    mailing.failure_count = failure_count
                    await session.commit()

                    from database import get_all_admin_ids
                    for admin_id in await get_all_admin_ids():
                        try:
                            await bot.send_message(
                                admin_id,
                                f"⚠️ Рассылка #{mailing.id} завершилась с ошибкой\n"
                                f"Аудитория: {get_mailing_audience_label(audience)}\n"
                                f"Успешно: {success_count}\nОшибки: {failure_count}\n"
                                f"Причина: {e}"
                            )
                        except Exception:
                            pass
        except Exception as e:
            if _is_transient_db_error(e):
                transient_db_failures += 1
                await _handle_transient_db_failure(
                    bot,
                    stage="process_mailings",
                    exc=e,
                    failure_count=transient_db_failures,
                )
                continue
            raise
