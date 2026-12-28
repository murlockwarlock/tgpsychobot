import asyncio
import logging
import os
from contextlib import suppress
from logging.handlers import RotatingFileHandler
from aiogram import Bot, Dispatcher
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.webhook.aiohttp_server import SimpleRequestHandler
from aiohttp import web
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from aiogram.client.default import DefaultBotProperties

from config import BOT_TOKEN, OWNER_IDS
import handlers
from handlers import router
from automation_admin import router as automation_admin_router
from admin_content_authoring import router as content_authoring_router
from event_admin_telegram import router as event_admin_router
from admin_authoring_context import AdminAuthoringMiddleware
from content_runtime import ContentRuntimeMiddleware
from database import async_session_maker, init_db
from background_worker import process_queue, process_mailings
from scheduler import check_subscriptions, check_kie_credit_balance
from notification_outbox import process_payment_notification_outbox
from webhooks import setup_webhooks
from error_reporting import notify_admins_about_error
from bot_restart import notify_admins_after_requested_restart
from bot_commands import (
    build_admin_commands,
    build_command_sets,
    build_user_commands,
    get_admin_ids_for_command_scope,
    refresh_commands_for_user,
    refresh_default_commands,
)
from telegram_client import create_telegram_bot
from automation_events import process_pending_events
from followups import FollowupActivityMiddleware, process_due_followups
from followups import FollowupTransportRegistry
from event_delivery_worker import run_event_delivery_worker_cycle, set_runtime_max_client
from max_messenger_bot.api import MaxApiClient
from max_messenger_bot.settings import get_settings as get_max_settings
from translation_service import refresh_translation_cache

WEB_SERVER_HOST = '0.0.0.0'
APP_PORT = int(os.environ.get('APP_PORT', 8080))
WEBHOOK_PATH_PREFIX = os.environ.get('WEBHOOK_PATH_PREFIX', '')
TELEGRAM_WEBHOOK_PATH = f'{WEBHOOK_PATH_PREFIX}/webhook'
BASE_WEBHOOK_URL = os.environ.get("BASE_WEBHOOK_URL")
if not BASE_WEBHOOK_URL:
    logging.critical("BASE_WEBHOOK_URL не задан в env (например, https://bots.example.com)")
    raise ValueError("BASE_WEBHOOK_URL не задан в env")

WEBHOOK_SETUP_RETRIES = int(os.environ.get("WEBHOOK_SETUP_RETRIES", 10))
WEBHOOK_RETRY_DELAY_SEC = int(os.environ.get("WEBHOOK_RETRY_DELAY_SEC", 15))
POLLING_TIMEOUT = int(os.environ.get("POLLING_TIMEOUT", 10))
TELEGRAM_DELIVERY_MODE = os.environ.get("TELEGRAM_DELIVERY_MODE", "auto").strip().lower()
MAX_BG_RESTARTS = 5
BG_RESTART_RESET_WINDOW_SECONDS = 300.0


def _compute_next_bg_restart_count(
    previous_count: int,
    elapsed_seconds: float,
    *,
    reset_window_seconds: float = BG_RESTART_RESET_WINDOW_SECONDS,
) -> int:
    if elapsed_seconds >= reset_window_seconds:
        return 1
    return previous_count + 1

if TELEGRAM_DELIVERY_MODE not in {"auto", "webhook", "polling"}:
    raise ValueError("TELEGRAM_DELIVERY_MODE must be one of: auto, webhook, polling")


async def configure_webhook(bot: Bot, webhook_url: str):
    last_error = None
    for attempt in range(1, WEBHOOK_SETUP_RETRIES + 1):
        try:
            logging.info(
                f"Setting webhook to: {webhook_url} "
                f"(attempt {attempt}/{WEBHOOK_SETUP_RETRIES})"
            )
            await bot.set_webhook(
                webhook_url,
                drop_pending_updates=True
            )
            logging.info("Webhook configured successfully.")
            return
        except Exception as exc:
            last_error = exc
            logging.warning(
                f"Failed to set webhook on attempt {attempt}/{WEBHOOK_SETUP_RETRIES}: {exc}"
            )
            if attempt < WEBHOOK_SETUP_RETRIES:
                await asyncio.sleep(WEBHOOK_RETRY_DELAY_SEC)

    raise last_error


async def _start_polling_fallback(bot: Bot, dispatcher: Dispatcher):
    logging.warning("Switching Telegram delivery to polling mode.")
    with suppress(Exception):
        await bot.delete_webhook(drop_pending_updates=True)

    polling_task = asyncio.create_task(
        dispatcher._polling(
            bot=bot,
            polling_timeout=POLLING_TIMEOUT,
            allowed_updates=dispatcher.resolve_used_update_types(),
            dispatcher=dispatcher,
            bots=(bot,),
        ),
        name=f"telegram_polling_{APP_PORT}",
    )
    dispatcher["_polling_task"] = polling_task
    return polling_task


async def _configure_telegram_delivery(bot: Bot, dispatcher: Dispatcher) -> str:
    webhook_url = f"{BASE_WEBHOOK_URL}{TELEGRAM_WEBHOOK_PATH}"

    if TELEGRAM_DELIVERY_MODE == "polling":
        await _start_polling_fallback(bot, dispatcher)
        return "polling"

    try:
        await configure_webhook(bot, webhook_url)
        return "webhook"
    except Exception as e:
        await notify_admins_about_error(
            bot,
            title="Сбой startup",
            stage="configure_webhook",
            details=str(e),
            extra={"webhook_url": webhook_url, "delivery_mode": TELEGRAM_DELIVERY_MODE},
            exception=e,
        )
        if TELEGRAM_DELIVERY_MODE == "webhook":
            raise

        logging.warning("Webhook setup failed, falling back to polling mode: %s", e)
        await _start_polling_fallback(bot, dispatcher)
        return "polling"


def setup_scheduler(
    bot: Bot,
    session_maker,
    dispatcher: Dispatcher,
    max_followup_client: MaxApiClient | None = None,
    start: bool = True,
) -> AsyncIOScheduler:
    followup_transports = FollowupTransportRegistry(
        telegram=bot,
        max_client=max_followup_client,
    )
    scheduler = AsyncIOScheduler(timezone="UTC")
    scheduler.add_job(check_subscriptions, 'interval', minutes=15, args=(bot,))
    scheduler.add_job(check_kie_credit_balance, 'interval', minutes=15, args=(bot,))
    scheduler.add_job(process_payment_notification_outbox, 'interval', seconds=30, args=(bot,), max_instances=1, coalesce=True)
    from ai_incident_manager import process_ai_incident_notifications
    scheduler.add_job(process_ai_incident_notifications, 'interval', seconds=15, args=(bot,), max_instances=1, coalesce=True)
    scheduler.add_job(process_pending_events, 'interval', minutes=1, args=(bot,), max_instances=1)
    from handlers import process_pending_telegram_certificate_continuations
    scheduler.add_job(
        process_pending_telegram_certificate_continuations,
        'interval',
        seconds=30,
        args=(bot,),
        kwargs={"dispatcher": dispatcher},
        max_instances=1,
        coalesce=True,
        id="certificate_continuation_recovery",
        name="certificate_continuation_recovery",
    )
    scheduler.add_job(process_due_followups, 'interval', minutes=1, args=(followup_transports,), max_instances=1)
    scheduler.add_job(
        run_event_delivery_worker_cycle,
        'interval',
        seconds=15,
        args=(session_maker,),
        kwargs={"bot": bot, "max_client": max_followup_client, "batch_size": 20},
        max_instances=1,
        coalesce=True,
        id="event_delivery_worker",
        name="event_delivery_worker",
    )
    if start:
        scheduler.start()
    dispatcher['_scheduler'] = scheduler
    return scheduler


async def on_startup(bot: Bot, dispatcher: Dispatcher):
    logging.info("Configuring startup...")
    handlers.reset_telegram_ai_runtime_shutdown()
    try:
        from notification_routing import validate_process_notification_configuration_async
        is_test_env = bool(os.environ.get("PYTEST_CURRENT_TEST"))
        skip_requested = os.environ.get("SKIP_LIVE_BOT_VERIFICATION") == "1"
        verify_live = not (skip_requested and is_test_env)
        await validate_process_notification_configuration_async(fail_closed=True, verify_live=verify_live)
    except Exception as exc:
        logging.critical("Live notification configuration check failed: %s", exc)
        raise
    await init_db()
    try:
        await refresh_translation_cache(async_session_maker)
    except Exception as exc:
        logging.warning("Could not refresh Telegram translation cache at startup: %s", exc)

    try:
        user_commands, admin_commands, command_flags = await build_command_sets()
        referral_enabled, topics_enabled, subscriptions_enabled = command_flags
    except Exception as e:
        logging.error("Failed to build bot commands: %s", e)
        await notify_admins_about_error(
            bot,
            title="Сбой startup",
            stage="build_bot_commands",
            details=str(e),
            exception=e,
        )
        referral_enabled = False
        topics_enabled = True
        subscriptions_enabled = True
        user_commands = build_user_commands(referral_enabled, topics_enabled, subscriptions_enabled)
        admin_commands = build_admin_commands(referral_enabled, topics_enabled, subscriptions_enabled)

    await refresh_default_commands(bot, user_commands)

    try:
        all_admin_ids = await get_admin_ids_for_command_scope()
    except Exception as e:
        logging.error(f"Failed to fetch admin IDs from DB for setting commands: {e}")
        await notify_admins_about_error(
            bot,
            title="Сбой startup",
            stage="load_admin_ids",
            details=str(e),
            exception=e,
        )
        all_admin_ids = {aid for aid in OWNER_IDS if aid < 100_000_000_000}

    for admin_id in all_admin_ids:
        try:
            await refresh_commands_for_user(bot, admin_id, True)
        except Exception as e:
            logging.warning(f"Could not set admin commands for {admin_id}: {e}")

    logging.info(
        "Set bot commands referral_enabled=%s user_commands=%s admin_commands=%s admins=%s.",
        referral_enabled,
        [command.command for command in user_commands],
        [command.command for command in admin_commands],
        len(all_admin_ids),
    )

    logging.info("Running initial subscription check on startup...")
    try:
        await check_subscriptions(bot)
        logging.info("Initial subscription check complete.")
    except Exception as e:
        logging.error(f"Error during initial subscription check: {e}")
        await notify_admins_about_error(
            bot,
            title="Сбой startup",
            stage="initial_subscription_check",
            details=str(e),
            exception=e,
        )

    logging.info("Running initial payment notification outbox drain...")
    try:
        await process_payment_notification_outbox(bot)
        logging.info("Initial payment notification outbox drain complete.")
    except Exception as e:
        logging.error(f"Error during initial payment notification outbox drain: {e}")
        await notify_admins_about_error(
            bot,
            title="Сбой startup",
            stage="initial_payment_notification_outbox_drain",
            details=str(e),
            exception=e,
        )

    try:
        await check_kie_credit_balance(bot)
    except Exception as e:
        logging.error(f"Error during initial KIE credit balance check: {e}")
        await notify_admins_about_error(
            bot,
            title="Сбой startup",
            stage="initial_kie_credit_check",
            details=str(e),
            exception=e,
        )

    max_followup_client = None
    max_token = os.environ.get("MAX_BOT_TOKEN", "").strip()
    if max_token:
        max_settings = get_max_settings()
        max_followup_client = MaxApiClient(max_token, max_settings.max_api_base)
        await max_followup_client.__aenter__()
        dispatcher["_followup_max_client"] = max_followup_client
    set_runtime_max_client(max_followup_client)
    scheduler = setup_scheduler(
        bot=bot,
        session_maker=async_session_maker,
        dispatcher=dispatcher,
        max_followup_client=max_followup_client,
        start=True,
    )
    try:
        await handlers.process_pending_telegram_certificate_continuations(
            bot,
            dispatcher=dispatcher,
            grace_seconds=0.0,
            startup=True,
        )
    except Exception as e:
        logging.error("Error during initial Telegram pending operations recovery: %s", e)

    bg_task_factories = {
        'process_queue': lambda: process_queue(bot),
        'process_mailings': lambda: process_mailings(bot),
    }
    bg_restart_counts: dict[str, int] = {}
    bg_started_at: dict[str, float] = {}

    def _start_bg_task(name: str):
        task = asyncio.create_task(bg_task_factories[name](), name=name)
        bg_started_at[name] = asyncio.get_running_loop().time()
        task.add_done_callback(_on_bg_task_done)
        bg_tasks = dispatcher.get('_bg_tasks', {})
        bg_tasks[name] = task
        dispatcher['_bg_tasks'] = bg_tasks
        return task

    def _on_bg_task_done(task: asyncio.Task):
        name = task.get_name()
        if task.cancelled():
            logging.info(f"Background task {name} cancelled.")
            return
        exc = task.exception()
        if exc:
            started_at = bg_started_at.get(name)
            elapsed = (
                asyncio.get_running_loop().time() - started_at
                if started_at is not None
                else 0.0
            )
            count = _compute_next_bg_restart_count(bg_restart_counts.get(name, 0), elapsed)
            bg_restart_counts[name] = count
            logging.error(f"Background task {name} crashed ({count}/{MAX_BG_RESTARTS}): {exc}", exc_info=exc)
            asyncio.create_task(
                notify_admins_about_error(
                    bot,
                    title="Сбой фоновой задачи",
                    stage=name,
                    details=f"task crashed ({count}/{MAX_BG_RESTARTS})",
                    extra={"restart_count": count, "max_restarts": MAX_BG_RESTARTS},
                    exception=exc,
                )
            )
            if count >= MAX_BG_RESTARTS:
                logging.error(f"Background task {name} exceeded max restarts ({MAX_BG_RESTARTS}). Giving up.")
                asyncio.create_task(
                    notify_admins_about_error(
                        bot,
                        title="Фоновая задача остановлена",
                        stage=name,
                        details=f"exceeded max restarts ({MAX_BG_RESTARTS})",
                        extra={"restart_count": count, "max_restarts": MAX_BG_RESTARTS},
                    )
                )
                return
            delay = min(5 * (2 ** (count - 1)), 300)
            logging.info(f"Restarting background task {name} in {delay}s...")
            asyncio.get_event_loop().call_later(delay, _start_bg_task, name)

    _start_bg_task('process_queue')
    _start_bg_task('process_mailings')
    telegram_delivery_mode = await _configure_telegram_delivery(bot, dispatcher)
    dispatcher['telegram_delivery_mode'] = telegram_delivery_mode
    logging.info("Startup complete. Telegram delivery mode: %s", telegram_delivery_mode)
    await notify_admins_after_requested_restart(bot, telegram_delivery_mode)


async def on_shutdown(bot: Bot, dispatcher: Dispatcher):
    logging.info("Shutting down...")
    polling_task = dispatcher.get('_polling_task')
    if polling_task and not polling_task.done():
        polling_task.cancel()
        with suppress(asyncio.CancelledError):
            await polling_task

    bg_tasks = dispatcher.get('_bg_tasks', {})
    for task in bg_tasks.values():
        if not task.done():
            task.cancel()
    for task in bg_tasks.values():
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    scheduler = dispatcher.get('_scheduler')
    if scheduler is not None and scheduler.running:
        scheduler.shutdown(wait=False)

    await handlers.shutdown_telegram_ai_runtime()

    max_followup_client = dispatcher.get("_followup_max_client")
    set_runtime_max_client(None)
    if max_followup_client is not None:
        with suppress(Exception):
            await max_followup_client.__aexit__(None, None, None)

    await bot.session.close()
    logging.info("Shutdown complete.")


async def aiogram_on_startup(app: web.Application):
    bot: Bot = app['bot']
    dp: Dispatcher = app['dp']
    await on_startup(bot, dp)

async def aiogram_on_shutdown(app: web.Application):
    bot: Bot = app['bot']
    dp: Dispatcher = app['dp']
    await on_shutdown(bot, dp)


class _MskFormatter(logging.Formatter):
    """Форматтер с временем МСК (UTC+3) для платёжного лога."""
    def formatTime(self, record, datefmt=None):
        from datetime import datetime, timezone, timedelta
        MSK = timezone(timedelta(hours=3))
        ct = datetime.fromtimestamp(record.created, tz=MSK)
        return ct.strftime(datefmt) if datefmt else ct.isoformat()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")

    log_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(log_dir, exist_ok=True)
    payment_logger = logging.getLogger("payment_events")
    payment_logger.setLevel(logging.INFO)
    _payment_handler = RotatingFileHandler(
        os.path.join(log_dir, f"payment_events_{APP_PORT}.log"),
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )
    _payment_handler.setFormatter(_MskFormatter("%(asctime)s | %(message)s", datefmt="%d.%m.%Y %H:%M:%S"))
    payment_logger.addHandler(_payment_handler)

    if not BOT_TOKEN:
        logging.critical("BOT_TOKEN не найден. Остановка.")
        return
    if not os.environ.get('SERVER_IP'):
        logging.critical("SERVER_IP не задан. Остановка.")
        return

    try:
        from notification_routing import validate_process_notification_configuration
        validate_process_notification_configuration(fail_closed=True)
    except Exception as _exc:
        logging.critical("Notification configuration check failed: %s", _exc)
        raise

    bot = create_telegram_bot(
        BOT_TOKEN,
        default=DefaultBotProperties(parse_mode="HTML"),
    )
    storage = MemoryStorage()
    dp = Dispatcher(storage=storage)

    activity_middleware = FollowupActivityMiddleware()
    dp.message.outer_middleware(ContentRuntimeMiddleware())
    dp.callback_query.outer_middleware(ContentRuntimeMiddleware())
    dp.message.outer_middleware(activity_middleware)
    dp.callback_query.outer_middleware(activity_middleware)

    # FSM messages from automation settings must be routed before the general
    # dialogue handler.
    dp.include_router(content_authoring_router)
    for admin_router in (event_admin_router, automation_admin_router, router):
        admin_router.message.middleware(AdminAuthoringMiddleware())
        admin_router.callback_query.middleware(AdminAuthoringMiddleware())
    dp.include_router(event_admin_router)
    dp.include_router(automation_admin_router)
    dp.include_router(router)

    app = web.Application()

    app['bot'] = bot
    app['dp'] = dp

    app.on_startup.append(aiogram_on_startup)
    app.on_shutdown.append(aiogram_on_shutdown)

    setup_webhooks(app, bot, storage, prefix='')

    webhook_request_handler = SimpleRequestHandler(
        dispatcher=dp,
        bot=bot,
    )
    webhook_request_handler.register(app, path='/webhook')

    logging.info(f"Starting web server on {WEB_SERVER_HOST}:{APP_PORT}")
    try:
        web.run_app(app, host=WEB_SERVER_HOST, port=APP_PORT)
    finally:
        close_session = getattr(bot.session, "close", None)
        if callable(close_session):
            asyncio.run(close_session())


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, SystemExit):
        logging.info("Бот остановлен.")
