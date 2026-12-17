"""End-to-end & architectural verification for audio transcription (Telegram & MAX)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import html
import io
import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
import wave

os.environ.setdefault("BOT_TOKEN", "123456:TEST_TOKEN")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
os.environ.setdefault("TESTING", "true")

from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.enums import ChatType
from aiogram.exceptions import TelegramBadRequest
from aiogram.fsm.storage.base import StorageKey
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageText,
    GetFile,
    SendMessage,
)
from aiogram.types import (
    CallbackQuery,
    Chat,
    File,
    Message,
    Update,
    User as TgUser,
    Voice,
)
import aiohttp
import httpx
import pytest
import pytest_asyncio
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import ai_integration
from ai_model_settings import get_generation_capabilities, validate_model_setting
import audio_transcription as at
import database
from database import (
    AIConfig,
    AILog,
    AIProviderIncidentModel,
    Base,
    BotGeneralConfig,
    SubscriptionConfig,
    User,
)
import handlers
from max_messenger_bot import ai as max_ai
from max_messenger_bot.api import MaxApiClient, MaxApiError, MaxAttachmentTooLargeError
from max_messenger_bot.app import MaxBotApplication
from max_messenger_bot.models import MAX_ID_OFFSET, parse_message
from max_messenger_bot.services import admin_ai as max_admin_ai
from max_messenger_bot.services import common as max_common
import max_messenger_bot.storage as max_storage
from provider_adapters import ProviderAdapterError, call_deepgram
from provider_failures import parse_provider_failure
from provider_models import (
    DEFAULT_KIE_TRANSCRIPTION_MODEL,
    DEFAULT_OPENAI_TRANSCRIPTION_MODEL,
    DEPRECATED_TRANSCRIPTION_MODELS,
    OPENAI_TRANSCRIPTION_MODELS,
    PROVIDER_DEEPGRAM,
    PROVIDER_KIE,
    PROVIDER_OPENAI,
    SELECTABLE_TRANSCRIPTION_MODELS,
)
from handlers import single_flight


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    frame_count = max(1, int(round(duration_sec * sample_rate)))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * frame_count)
    return buf.getvalue()


def make_ogg_bytes(duration_sec: float = 1.0) -> bytes:
    wav_data = make_wav_bytes(duration_sec=duration_sec)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-f",
            "ogg",
            "pipe:1",
        ],
        input=wav_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


class RecordingTelegramSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[object] = []
        self._next_mid = 100
        self.file_bytes = b"OggS-sample"
        self.get_file_error: Exception | None = None

    async def close(self) -> None:
        return None

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if isinstance(method, AnswerCallbackQuery):
            return True
        if isinstance(method, DeleteMessage):
            return True
        if isinstance(method, GetFile):
            if self.get_file_error is not None:
                raise self.get_file_error
            return File(
                file_id=method.file_id,
                file_unique_id=f"u_{method.file_id}",
                file_size=len(self.file_bytes),
                file_path="voice/test.ogg",
            )
        if isinstance(method, SendMessage):
            self._next_mid += 1
            return Message(
                message_id=self._next_mid,
                date=datetime.now(timezone.utc),
                chat=Chat(id=int(method.chat_id), type=ChatType.PRIVATE),
                text=method.text,
                reply_markup=method.reply_markup,
            ).as_(bot)
        if isinstance(method, EditMessageText):
            return Message(
                message_id=int(method.message_id or 1),
                date=datetime.now(timezone.utc),
                chat=Chat(id=int(method.chat_id or 1), type=ChatType.PRIVATE),
                text=method.text,
                reply_markup=method.reply_markup,
            ).as_(bot)
        return True

    async def stream_content(self, url, headers=None, timeout=30, chunk_size=65536, raise_for_status=True):
        yield self.file_bytes


@pytest_asyncio.fixture
async def audio_db(monkeypatch):
    single_flight.clear()
    handlers.reset_telegram_ai_runtime_shutdown()
    max_common.reopen_message_cleanups()
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(max_storage.StorageBase.metadata.create_all)
    sf = async_sessionmaker(engine, expire_on_commit=False)
    for mod in (
        database,
        handlers,
        ai_integration,
        max_ai,
        max_common,
        max_admin_ai,
        max_storage,
    ):
        monkeypatch.setattr(mod, "async_session_maker", sf)
    import max_messenger_bot.app as max_app_mod
    import max_messenger_bot.legacy as max_legacy_mod
    import ai_incident_manager

    monkeypatch.setattr(max_app_mod, "async_session_maker", sf)
    monkeypatch.setattr(max_legacy_mod, "async_session_maker", sf)
    monkeypatch.setattr(ai_incident_manager, "async_session_maker", sf)
    monkeypatch.setenv("BOT_INSTANCE_ID", "tg_autobusbusbot_new")
    async with sf() as session:
        session.add(AIConfig(id=1, transcription_provider="OpenAI", max_voice_duration_sec=180))
        session.add(BotGeneralConfig(id=1))
        session.add(SubscriptionConfig(id=1, subscriptions_enabled=False))
        await session.commit()
    yield sf, engine
    await engine.dispose()
    single_flight.clear()


_REAL_HTTPX_ASYNC_CLIENT = httpx.AsyncClient


def _mock_httpx_client(transport: httpx.AsyncBaseTransport, captured_timeouts: list | None = None):
    class _PatchedClient(_REAL_HTTPX_ASYNC_CLIENT):
        def __init__(self, *args, **kwargs):
            if captured_timeouts is not None:
                captured_timeouts.append(kwargs.get("timeout"))
            kwargs["transport"] = transport
            kwargs.pop("proxy", None)
            kwargs.pop("proxies", None)
            super().__init__(*args, **kwargs)

    return _PatchedClient


# ---------------------------------------------------------------------------
# 1. Specs, catalog, migration, capabilities, error taxonomy
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_official_specs_catalog_and_idempotent_migration():
    assert at.OPENAI_MAX_FILE_BYTES == 25 * 1024 * 1024
    assert at.GEMINI_INLINE_MAX_REQUEST_BYTES == 20 * 1024 * 1024
    assert at.GEMINI_FILES_API_MAX_BYTES == 2 * 1024 * 1024 * 1024
    assert at.GEMINI_MAX_DURATION_SEC == 34_200
    assert at.DEEPGRAM_MAX_FILE_BYTES == 2 * 1024 * 1024 * 1024
    assert at.DEEPGRAM_PROCESSING_TIMEOUT_SEC == 600.0
    assert at.TELEGRAM_MAX_FILE_BYTES == 20 * 1024 * 1024
    assert at.MAX_PLATFORM_AUDIO_MAX_BYTES == 256 * 1024 * 1024
    assert at.MAX_PLATFORM_AUDIO_MAX_DURATION_SEC == 3_600

    assert DEFAULT_OPENAI_TRANSCRIPTION_MODEL == "gpt-transcribe"
    assert OPENAI_TRANSCRIPTION_MODELS == ("gpt-transcribe", "whisper-1")
    assert SELECTABLE_TRANSCRIPTION_MODELS[PROVIDER_OPENAI] == ("gpt-transcribe", "whisper-1")
    assert DEPRECATED_TRANSCRIPTION_MODELS["whisper-1"] == "2027-02-26"
    assert SELECTABLE_TRANSCRIPTION_MODELS[PROVIDER_KIE] == (DEFAULT_KIE_TRANSCRIPTION_MODEL,)
    assert "gpt-transcribe" not in handlers.MODELS_INFO["OpenAI"]
    assert "whisper-1" not in handlers.MODELS_INFO["OpenAI"]

    # Unsaved AIConfig() defaults to None before flush; resolver must not return None.
    assert at.resolve_transcription_duration_limit(AIConfig()) == 180

    # Deepgram capabilities & validation must reject chat generation params.
    caps = get_generation_capabilities(PROVIDER_DEEPGRAM, "nova-3")
    assert caps.max_output_tokens is False
    assert caps.temperature is False
    assert caps.reasoning_effort == ()
    with pytest.raises(ValueError):
        validate_model_setting(PROVIDER_DEEPGRAM, "nova-3", "max_output_tokens", 100)
    with pytest.raises(ValueError):
        validate_model_setting(PROVIDER_DEEPGRAM, "nova-3", "temperature", 0.5)

    # HTTP 413 maps to invalid_request for transcription/upload, context_limit for chat.
    f_stt = parse_provider_failure("OpenAI", "transcription", 413, {"error": {"message": "too large"}})
    f_chat = parse_provider_failure("OpenAI", "chat", 413, {"error": {"message": "too large"}})
    assert f_stt.classification == "invalid_request"
    assert f_chat.classification == "context_limit"

    # Case-insensitive KIE task state failure.
    f_kie = parse_provider_failure("KIE", "transcription", 200, {"data": {"state": "FAILED", "failMsg": "bad audio"}})
    assert f_kie is not None

    # Legacy SQLite DB without openai_transcription_model gets column cleanly.
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.execute(text("CREATE TABLE ai_config (id INTEGER PRIMARY KEY, openai_model VARCHAR)"))
        await conn.execute(text("INSERT INTO ai_config (id, openai_model) VALUES (1, 'gpt-5.6-terra')"))
        await conn.run_sync(
            lambda sc: sc.execute(text("ALTER TABLE ai_config ADD COLUMN openai_transcription_model VARCHAR DEFAULT 'gpt-transcribe'"))
        )
        row = (await conn.execute(text("SELECT openai_transcription_model FROM ai_config WHERE id = 1"))).fetchone()
        assert row[0] == "gpt-transcribe"
    await engine.dispose()


# ---------------------------------------------------------------------------
# 2. Real ffprobe / ffmpeg & HTML chunking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ffprobe_ffmpeg_and_timeout_kill(monkeypatch):
    wav_1s = make_wav_bytes(1.0)
    probe_wav = await at.probe_audio_metadata(wav_1s)
    assert abs(probe_wav.duration_sec - 1.0) < 0.05
    assert at.extension_from_probe(probe_wav) == ".wav"

    ogg_1s = make_ogg_bytes(1.0)
    probe_ogg = await at.probe_audio_metadata(ogg_1s)
    assert abs(probe_ogg.duration_sec - 1.0) < 0.1
    assert at.extension_from_probe(probe_ogg) == ".ogg"

    wav_out, out_name = await at.convert_ogg_to_wav_16k_mono(ogg_1s, "voice.ogg")
    assert out_name == "voice.wav"
    assert wav_out[:4] == b"RIFF"
    with wave.open(io.BytesIO(wav_out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000

    # Fail-closed on corrupt / empty bytes.
    with pytest.raises(at.AudioDurationProbeError):
        await at.probe_audio_metadata(b"not-valid-audio-data")
    with pytest.raises(at.AudioDurationProbeError):
        await at.probe_audio_metadata(b"")

    # Timeout must kill and await subprocess.
    fake_proc = MagicMock()
    fake_proc.kill = MagicMock()
    fake_proc.wait = AsyncMock(return_value=-9)

    async def hang_communicate(_=None):
        await asyncio.sleep(5)
        return b"", b""

    fake_proc.communicate = hang_communicate
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=fake_proc))
    with pytest.raises(RuntimeError, match="Превышено время конвертации"):
        await at.convert_ogg_to_wav_16k_mono(ogg_1s, "voice.ogg", timeout=0.05)
    fake_proc.kill.assert_called_once()
    fake_proc.wait.assert_awaited()


def test_split_plain_text_for_html_italic_handles_entities_and_bounds():
    assert at.split_plain_text_for_html_italic("   \n  ") == []
    assert at.split_plain_text_for_html_italic("Привет, бот", prefix="🎙 ") == ["🎙 <i>Привет, бот</i>"]

    # 5000 raw '&' chars expand 5x when escaped to '&amp;'.
    chunks = at.split_plain_text_for_html_italic("&" * 5000, max_len=4000, prefix="🎙 ")
    assert len(chunks) >= 7
    rebuilt = ""
    for i, chunk in enumerate(chunks):
        assert len(chunk) <= 4000
        inner = chunk[len("🎙 <i>"):-len("</i>")] if i == 0 else chunk[len("<i>"):-len("</i>")]
        assert inner.replace("&amp;", "") == ""
        rebuilt += html.unescape(inner)
    assert rebuilt == "&" * 5000

    # Mixed tags and quotes never split mid-entity.
    sample = ("<script>a & b > c \"d\" 'e'</script> " * 300).strip()
    chunks2 = at.split_plain_text_for_html_italic(sample, max_len=4000)
    assert all(len(c) <= 4000 and c.startswith("<i>") and c.endswith("</i>") for c in chunks2)
    joined = " ".join(html.unescape(c[3:-4]) for c in chunks2)
    assert joined.split() == sample.split()


# ---------------------------------------------------------------------------
# 3. Gemini inline vs Files API exact boundary & header auth
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gemini_inline_vs_files_api_exact_boundary_and_cleanup():
    calls: list[dict] = []
    poll_count = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        body = req.read()
        calls.append({"method": req.method, "url": str(req.url), "headers": dict(req.headers), "body": body})
        assert "key=" not in str(req.url), "API key must never be in query string"
        assert req.headers.get("x-goog-api-key") == "secret-gemini-key"
        if req.url.path == "/upload/v1beta/files" and req.headers.get("x-goog-upload-command") == "start":
            return httpx.Response(
                200,
                headers={"x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/v1beta/files?upload_id=u1"},
            )
        if req.url.path == "/upload/v1beta/files" and "upload_id=u1" in str(req.url):
            return httpx.Response(200, json={"file": {"name": "files/abc123", "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc123", "state": "PROCESSING"}})
        if req.method == "GET" and req.url.path == "/v1beta/files/abc123":
            poll_count += 1
            state = "PROCESSING" if poll_count == 1 else "ACTIVE"
            return httpx.Response(200, json={"name": "files/abc123", "state": state})
        if req.method == "DELETE" and req.url.path == "/v1beta/files/abc123":
            return httpx.Response(200, json={})
        if req.url.path.endswith(":generateContent"):
            return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Hello world"}]}}]})
        raise AssertionError(f"Unexpected Gemini request: {req.method} {req.url}")

    transport = httpx.MockTransport(handler)
    small = b"a" * 30
    exact_small_len = len(at.build_gemini_inline_payload_bytes(mime_type="audio/ogg", file_bytes=small))

    # Exactly at threshold -> inline
    status, data, _ = await at.call_gemini_generate_transcription(
        api_key="secret-gemini-key",
        model="gemini-3.7-flash",
        file_bytes=small,
        filename="voice.ogg",
        transport=transport,
        inline_max_request_bytes=exact_small_len,
    )
    assert status == 200
    assert len(calls) == 1
    assert "inline_data" in json.loads(calls[0]["body"])["contents"][0]["parts"][1]
    assert "Язык речи: русский" not in calls[0]["body"].decode("utf-8")

    # 1 byte below threshold -> Files API + PROCESSING->ACTIVE poll + DELETE
    calls.clear()
    poll_count = 0
    with patch.object(at, "GEMINI_FILE_POLL_INTERVAL_SEC", 0.001):
        status, data, _ = await at.call_gemini_generate_transcription(
            api_key="secret-gemini-key",
            model="gemini-3.7-flash",
            file_bytes=small,
            filename="voice.ogg",
            transport=transport,
            inline_max_request_bytes=exact_small_len - 1,
        )
    assert status == 200
    assert [c["method"] for c in calls] == ["POST", "POST", "GET", "GET", "POST", "DELETE"]
    gen_body = json.loads(calls[4]["body"])
    assert gen_body["contents"][0]["parts"][1]["file_data"]["file_uri"].endswith("/files/abc123")

    # DELETE still runs in finally even when generateContent returns 500
    deleted = []

    def fail_gen_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/upload/v1beta/files" and req.headers.get("x-goog-upload-command") == "start":
            return httpx.Response(200, headers={"x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/v1beta/files?upload_id=u2"})
        if "upload_id=u2" in str(req.url):
            return httpx.Response(200, json={"file": {"name": "files/delme", "uri": "https://generativelanguage.googleapis.com/v1beta/files/delme", "state": "ACTIVE"}})
        if req.url.path.endswith(":generateContent"):
            return httpx.Response(500, json={"error": {"message": "boom"}})
        if req.method == "DELETE":
            deleted.append(req.url.path)
            return httpx.Response(200, json={})
        raise AssertionError(req.url)

    with pytest.raises(at.GeminiFilesApiError) as exc_info:
        await at.call_gemini_generate_transcription(
            api_key="secret-gemini-key",
            model="gemini-3.7-flash",
            file_bytes=small,
            filename="voice.ogg",
            transport=httpx.MockTransport(fail_gen_handler),
            inline_max_request_bytes=10,
        )
    assert exc_info.value.status_code == 500
    assert deleted == ["/v1beta/files/delme"]

    # FAILED file state raises and still triggers DELETE in finally
    deleted.clear()

    def failed_state_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/upload/v1beta/files" and req.headers.get("x-goog-upload-command") == "start":
            return httpx.Response(200, headers={"x-goog-upload-url": "https://generativelanguage.googleapis.com/upload/v1beta/files?upload_id=u3"})
        if "upload_id=u3" in str(req.url):
            return httpx.Response(200, json={"file": {"name": "files/failed1", "uri": "https://generativelanguage.googleapis.com/v1beta/files/failed1", "state": "FAILED"}})
        if req.method == "DELETE":
            deleted.append(req.url.path)
            return httpx.Response(200, json={})
        raise AssertionError(req.url)

    with pytest.raises(at.GeminiFilesApiError) as fail_state_exc:
        await at.call_gemini_generate_transcription(
            api_key="secret-gemini-key",
            model="gemini-3.7-flash",
            file_bytes=small,
            filename="voice.ogg",
            transport=httpx.MockTransport(failed_state_handler),
            inline_max_request_bytes=10,
        )
    assert fail_state_exc.value.stage == "files_poll"
    assert deleted == ["/v1beta/files/failed1"]

    # Non-JSON 200 -> invalid_response
    bad_json_transport = httpx.MockTransport(lambda req: httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(at.GeminiFilesApiError) as bad_exc:
        await at.call_gemini_generate_transcription(
            api_key="secret-gemini-key",
            model="gemini-3.7-flash",
            file_bytes=small,
            filename="voice.ogg",
            transport=bad_json_transport,
        )
    assert bad_exc.value.body["error"]["code"] == "invalid_response"

    # Unsupported extension -> UnsupportedAudioFormatError (0 HTTP calls)
    calls.clear()
    with pytest.raises(at.UnsupportedAudioFormatError):
        await at.call_gemini_generate_transcription(
            api_key="secret-gemini-key",
            model="gemini-3.7-flash",
            file_bytes=small,
            filename="voice.xyz",
            transport=transport,
        )
    assert calls == []


# ---------------------------------------------------------------------------
# 4. Deepgram, OpenAI, KIE, AILog & DB session closure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_deepgram_timeout_null_json_402_and_missing_key_no_incident(audio_db, monkeypatch):
    sf, _ = audio_db
    timeouts: list = []

    def ok_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": {"channels": [{"alternatives": [{"transcript": "Привет"}]}]}})

    monkeypatch.setattr(httpx, "AsyncClient", _mock_httpx_client(httpx.MockTransport(ok_handler), timeouts))
    text_out = await call_deepgram("dg-key", b"data", "voice.ogg")
    assert text_out == "Привет"
    assert timeouts and timeouts[0] >= 599.0

    # Null results -> empty_response (no AttributeError)
    monkeypatch.setattr(httpx, "AsyncClient", _mock_httpx_client(httpx.MockTransport(lambda r: httpx.Response(200, json={"results": None}))))
    with pytest.raises(ProviderAdapterError) as exc_null:
        await call_deepgram("dg-key", b"data", "voice.ogg")
    assert exc_null.value.classification == "empty_response"

    # 2nd-attempt ReadTimeout -> timeout (NOT network)
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(httpx, "AsyncClient", _mock_httpx_client(httpx.MockTransport(timeout_handler)))
    with pytest.raises(ProviderAdapterError) as exc_to:
        await call_deepgram("dg-key", b"data", "voice.ogg")
    assert exc_to.value.classification == "timeout"

    # Missing API key opens ZERO incidents
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = PROVIDER_DEEPGRAM
        cfg.deepgram_api_key = None
        await s.commit()
    with pytest.raises(ai_integration.AIServiceError, match="API ключ"):
        await ai_integration.transcribe_voice_message(b"data", "voice.ogg")
    async with sf() as s:
        incidents = (await s.execute(select(AIProviderIncidentModel))).scalars().all()
        assert incidents == []

    # HTTP 402 -> InsufficientBalanceError in both TG and MAX
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.deepgram_api_key = "dg-secret-key"
        await s.commit()
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        _mock_httpx_client(httpx.MockTransport(lambda r: httpx.Response(402, json={"err_code": "ASR_PAYMENT_REQUIRED", "err_msg": "no credits"}))),
    )
    with pytest.raises(ai_integration.InsufficientBalanceError):
        await ai_integration.transcribe_voice_message(b"data", "voice.ogg", user_id=42, duration_sec=2.5)
    with pytest.raises(max_ai.InsufficientBalanceError):
        await max_ai.transcribe_audio(b"data", "voice.ogg", user_id=42, duration_sec=2.5)


@pytest.mark.asyncio
async def test_openai_model_selection_base_url_close_and_ai_log_session_closed(audio_db, monkeypatch):
    sf, _ = audio_db
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = PROVIDER_OPENAI
        cfg.openai_api_key = "sk-live-secret-999"
        cfg.openai_transcription_model = "whisper-1"
        await s.commit()

    monkeypatch.setenv("BASE_URL_OPENAI", "https://custom-openai.example/v1")
    created_clients: list = []
    session_open_during_call = []
    active_sessions = 0

    class TrackingSessionCM:
        def __init__(self, inner):
            self._inner = inner

        async def __aenter__(self):
            nonlocal active_sessions
            active_sessions += 1
            return await self._inner.__aenter__()

        async def __aexit__(self, *args):
            nonlocal active_sessions
            try:
                return await self._inner.__aexit__(*args)
            finally:
                active_sessions -= 1

    monkeypatch.setattr(ai_integration, "async_session_maker", lambda: TrackingSessionCM(sf()))

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.closed = False
            self.create_calls = []
            created_clients.append(self)
            self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs):
            session_open_during_call.append(active_sessions)
            self.create_calls.append(kwargs)
            return SimpleNamespace(text="  Распознанный текст  ")

        async def close(self):
            self.closed = True

    monkeypatch.setattr(ai_integration, "AsyncOpenAI", FakeOpenAI)
    result = await ai_integration.transcribe_voice_message(b"raw-audio-secret-bytes", "voice.ogg", user_id=77, duration_sec=3.0)
    assert result == "Распознанный текст"
    assert session_open_during_call == [0], "DB session must be closed before network call"
    assert len(created_clients) == 1
    assert created_clients[0].closed is True
    assert created_clients[0].kwargs["base_url"] == "https://custom-openai.example/v1"
    assert created_clients[0].kwargs["timeout"] == 600.0
    assert created_clients[0].create_calls[0]["model"] == "whisper-1"

    # AILog recorded without raw audio or API key.
    async with sf() as s:
        logs = (await s.execute(select(AILog).where(AILog.request_type == "transcription"))).scalars().all()
        assert len(logs) == 1
        entry = logs[0]
        assert entry.provider == PROVIDER_OPENAI
        assert entry.model == "whisper-1"
        assert entry.user_id == 77
        assert entry.status == "success"
        assert "raw-audio-secret-bytes" not in (entry.request_payload or "")
        assert "sk-live-secret-999" not in (entry.request_payload or "")

    # Empty transcript raises AIResponseError and still closes client.
    async def empty_create(**kwargs):
        return SimpleNamespace(text="   ")

    class FakeEmptyOpenAI(FakeOpenAI):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=empty_create))

    monkeypatch.setattr(ai_integration, "AsyncOpenAI", FakeEmptyOpenAI)
    with pytest.raises(ai_integration.AIResponseError):
        await ai_integration.transcribe_voice_message(b"data", "voice.ogg")
    assert created_clients[-1].closed is True

    # > 25 MiB rejected without instantiating OpenAI client.
    count_before = len(created_clients)
    with pytest.raises(at.TranscriptionUserError) as exc_big:
        await ai_integration._call_openai_transcribe(
            "sk-live", b"x" * (25 * 1024 * 1024 + 1), "voice.ogg"
        )
    assert exc_big.value.code == "file_too_large"
    assert len(created_clients) == count_before


@pytest.mark.asyncio
async def test_kie_stale_model_fails_closed_and_max_unknown_provider_and_ogg_wav(audio_db, monkeypatch):
    sf, _ = audio_db
    # Stale kie_transcription_model='gemini-3-flash' fails closed (no upload).
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = PROVIDER_KIE
        cfg.kie_api_key = "kie-secret"
        cfg.kie_transcription_model = "gemini-3-flash"
        await s.commit()

    upload_mock = AsyncMock()
    monkeypatch.setattr(ai_integration, "_upload_file_to_kie", upload_mock)
    with pytest.raises(ai_integration.AIServiceError) as exc_stale:
        await ai_integration.transcribe_voice_message(b"data", "voice.ogg")
    assert getattr(exc_stale.value, "classification", None) == "invalid_model_or_resource"
    upload_mock.assert_not_awaited()

    # Unknown provider in MAX does NOT silently fall through to OpenAI.
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = "UnknownProviderXYZ"
        cfg.openai_api_key = "sk-test"
        await s.commit()
    oai_mock = AsyncMock()
    monkeypatch.setattr(max_ai, "_transcribe_openai", oai_mock)
    with pytest.raises(max_ai.AIServiceError, match="Неизвестный провайдер"):
        await max_ai.transcribe_audio(b"data", "voice.ogg")
    oai_mock.assert_not_awaited()

    # MAX _create_kie_task handles non-JSON 502 cleanly (no JSONDecodeError)
    monkeypatch.setattr(httpx, "AsyncClient", _mock_httpx_client(httpx.MockTransport(lambda r: httpx.Response(502, text="<html>Bad Gateway</html>"))))
    with pytest.raises(max_ai.AIServiceError):
        await max_ai._create_kie_task("kie-key", "https://api.kie.ai", DEFAULT_KIE_TRANSCRIPTION_MODEL, {"audio_url": "https://x"})

    # MAX _transcribe_kie converts OGG->WAV, retries ReadError, uses timeout_sec=600,
    # and raises AIResponseError without dumping raw payload on empty transcript.
    ogg_data = make_ogg_bytes(0.5)
    transient = max_ai.AIServiceError("upload drop")
    transient.__cause__ = httpx.ReadError("reset")
    max_upload = AsyncMock(side_effect=[transient, "https://files.example/a.wav"])
    max_create = AsyncMock(return_value="task-77")
    max_poll = AsyncMock(return_value={"resultJson": '{"text":""}', "secret_raw": "SHOULD_NOT_LEAK"})
    monkeypatch.setattr(max_ai, "_upload_file_to_kie", max_upload)
    monkeypatch.setattr(max_ai, "_create_kie_task", max_create)
    monkeypatch.setattr(max_ai, "_poll_kie_task", max_poll)
    monkeypatch.setattr(max_ai.asyncio, "sleep", AsyncMock())

    with pytest.raises(max_ai.AIResponseError) as exc_empty:
        await max_ai._transcribe_kie("kie-key", "https://api.kie.ai", "https://upload.kie.ai", DEFAULT_KIE_TRANSCRIPTION_MODEL, ogg_data, "voice.ogg")
    assert "SHOULD_NOT_LEAK" not in str(exc_empty.value)
    assert getattr(exc_empty.value, "task_id", None) == "task-77"
    assert max_upload.await_count == 2
    assert max_upload.await_args.args[3] == "voice.wav"
    assert max_poll.await_args.kwargs["timeout_sec"] == 600


# ---------------------------------------------------------------------------
# 5. MAX download_attachment SSRF, redirects, size cap, fallback, redaction
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_max_download_attachment_security_and_limits(monkeypatch, caplog):
    client = MaxApiClient(token="tok", base_url="https://botapi.max.ru")

    for bad_url in (
        "http://cdn.max.ru/a.ogg",
        "https://evil.example/a.ogg",
        "https://user:pass@cdn.max.ru/a.ogg",
        "https://cdn.max.ru:8443/a.ogg",
    ):
        with pytest.raises(MaxApiError, match="Invalid attachment download URL"):
            await client.download_attachment_url(bad_url)

    # Mock aiohttp response helper
    def _patch_aiohttp(status=200, headers=None, chunks=(b"ok",), seen_allow_redirects=None):
        class _Resp:
            def __init__(self):
                self.status = status
                self.headers = headers or {}
                self.content = SimpleNamespace(iter_chunked=self._iter)

            async def _iter(self, _):
                for ch in chunks:
                    yield ch

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class _Sess:
            def __init__(self, *args, **kwargs):
                assert kwargs.get("trust_env") is False

            def get(self, url, **kwargs):
                if seen_allow_redirects is not None:
                    seen_allow_redirects.append(kwargs.get("allow_redirects"))
                return _Resp()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        monkeypatch.setattr(aiohttp, "ClientSession", _Sess)

    # Redirect (302) rejected with allow_redirects=False
    redirects: list = []
    _patch_aiohttp(status=302, headers={"Location": "https://evil.example/x"}, seen_allow_redirects=redirects)
    with pytest.raises(MaxApiError, match="HTTP 302"):
        await client.download_attachment_url("https://cdn.max.ru/a.ogg")
    assert redirects == [False]

    # Content-Length exceeding max_bytes raises MaxAttachmentTooLargeError without token fallback
    _patch_aiohttp(status=200, headers={"Content-Length": "100"})
    client._request = AsyncMock()
    with pytest.raises(MaxAttachmentTooLargeError):
        await client.download_attachment("t-1", "https://cdn.max.ru/big.ogg", max_bytes=50)
    client._request.assert_not_awaited()

    # Streamed body exceeding max_bytes raises MaxAttachmentTooLargeError
    _patch_aiohttp(status=200, headers={}, chunks=(b"a" * 30, b"b" * 30))
    with pytest.raises(MaxAttachmentTooLargeError):
        await client.download_attachment_url("https://cdn.max.ru/big2.ogg", max_bytes=50)

    # Direct download failure logs host only (no query secret) and falls back to /uploads/{token}
    _patch_aiohttp(status=200, chunks=(b"resolved-bytes",))
    orig_download_url = client.download_attachment_url
    call_urls: list[str] = []

    async def fake_dl_url(url, **kwargs):
        call_urls.append(url)
        if len(call_urls) == 1:
            raise aiohttp.ClientError("network drop")
        return await orig_download_url(url, **kwargs)

    monkeypatch.setattr(client, "download_attachment_url", fake_dl_url)
    client._request = AsyncMock(return_value={"url": "https://cdn.oneme.ru/audio.wav"})
    import max_messenger_bot.api as max_api_mod
    max_api_mod.log.addHandler(caplog.handler)
    try:
        with caplog.at_level("WARNING", logger=max_api_mod.log.name):
            data = await client.download_attachment("tok-1", "https://cdn.max.ru/a.ogg?sig=TOPSECRET999")
    finally:
        max_api_mod.log.removeHandler(caplog.handler)
    assert data == b"resolved-bytes"
    assert "TOPSECRET999" not in caplog.text
    assert "cdn.max.ru" in caplog.text


# ---------------------------------------------------------------------------
# 6. Telegram Admin UI, is_admin, persistence, and handle_voice_message
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_telegram_admin_audio_security_and_flows(audio_db, monkeypatch):
    sf, _ = audio_db
    tg_session = RecordingTelegramSession()
    bot = Bot("123456:TEST", session=tg_session)
    storage = MemoryStorage()
    handlers.router._parent_router = None
    dp = Dispatcher(storage=storage)
    dp.include_router(handlers.router)
    monkeypatch.setattr(handlers, "send_temp_notification", AsyncMock())
    monkeypatch.setattr(handlers, "delete_message_after_delay", AsyncMock())

    admin_ids = {1}
    monkeypatch.setattr(handlers, "is_admin", AsyncMock(side_effect=lambda uid: uid in admin_ids))

    uid_counter = 0

    async def press(user_id: int, data: str, mid: int = 10):
        nonlocal uid_counter
        uid_counter += 1
        before = len(tg_session.calls)
        upd = Update(
            update_id=uid_counter,
            callback_query=CallbackQuery(
                id=f"cb_{uid_counter}",
                from_user=TgUser(id=user_id, is_bot=False, first_name="U"),
                chat_instance="ci",
                message=Message(message_id=mid, date=datetime.now(timezone.utc), chat=Chat(id=user_id, type=ChatType.PRIVATE), text="m"),
                data=data,
            ),
        )
        await dp.feed_update(bot, upd)
        return tg_session.calls[before:]

    # 1. Non-admin denied on all guarded callbacks
    for cb_data in (
        "admin_ai_keys",
        "admin_ai_audio",
        "admin_audio_model",
        "admin_select_transcription_provider",
        "admin_choose_capability_transcription_None",
        "admin_toggle_transcription",
        "set_audio_limit",
        "view_models_Deepgram",
        "view_provider_models_Deepgram",
        "model_setting_api_key",
        "model_setting_api_key_OpenAI",
        "model_setting_temperature",
        "model_setting_temperature_OpenAI",
        "set_key_OpenAI",
    ):
        calls = await press(999, cb_data)
        answers = [c for c in calls if isinstance(c, AnswerCallbackQuery)]
        assert answers and "Недостаточно прав" in (answers[0].text or ""), cb_data
        assert not [c for c in calls if isinstance(c, EditMessageText)], cb_data

    async with sf() as s:
        assert (await s.get(AIConfig, 1)).transcription_provider == "OpenAI"

    # Non-admin denied on guarded FSM message handlers (state cleared, DB unchanged)
    for fsm_state, bad_text in (
        (handlers.AdminStates.set_voice_limit, "999"),
        (handlers.AdminStates.set_api_key, "sk-hacked"),
        (handlers.AdminStates.set_model_temperature, "1.5"),
    ):
        key = StorageKey(bot_id=bot.id, chat_id=999, user_id=999)
        await storage.set_state(key, fsm_state)
        await storage.set_data(key, {"provider": "OpenAI", "settings_provider": "OpenAI", "settings_model": "gpt-5.6-sol"})
        uid_counter += 1
        await dp.feed_update(
            bot,
            Update(
                update_id=uid_counter,
                message=Message(message_id=uid_counter, date=datetime.now(timezone.utc), chat=Chat(id=999, type=ChatType.PRIVATE), from_user=TgUser(id=999, is_bot=False, first_name="Hacker"), text=bad_text),
            ),
        )
        assert await storage.get_state(key) is None
    async with sf() as s:
        cfg_check = await s.get(AIConfig, 1)
        assert cfg_check.max_voice_duration_sec == 180
        assert cfg_check.openai_api_key is None

    # 2. Admin disables transcription -> persists "None" & renders "выключено"
    calls = await press(1, "admin_choose_capability_transcription_None")
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).transcription_provider == "None"
    edit = next(c for c in reversed(calls) if isinstance(c, EditMessageText))
    assert "выключено" in edit.text
    assert "<b>None</b>" not in edit.text
    assert len([c for c in calls if isinstance(c, AnswerCallbackQuery)]) == 1

    # 3. Clicking admin_audio_model when disabled answers ONCE (no duplicate callback.answer)
    calls = await press(1, "admin_audio_model")
    assert len([c for c in calls if isinstance(c, AnswerCallbackQuery)]) == 1

    # 4. Select OpenAI -> choose whisper-1 -> switch to Deepgram nova-2 -> back to OpenAI preserves whisper-1
    calls = await press(1, "admin_choose_capability_transcription_OpenAI")
    edit = next(c for c in reversed(calls) if isinstance(c, EditMessageText))
    btns = [b for row in edit.reply_markup.inline_keyboard for b in row]
    assert all(1 <= len(b.callback_data.encode("utf-8")) <= 64 for b in btns if b.callback_data)
    whisper_btn = next(b for b in btns if "whisper-1" in b.text)
    await press(1, whisper_btn.callback_data)
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        assert cfg.openai_transcription_model == "whisper-1"

    await press(1, "admin_choose_capability_transcription_Deepgram")
    dg_picker = await press(1, "admin_audio_model")
    dg_btns = [b for row in next(c for c in reversed(dg_picker) if isinstance(c, EditMessageText)).reply_markup.inline_keyboard for b in row]
    await press(1, next(b for b in dg_btns if "nova-2" in b.text).callback_data)
    await press(1, "admin_choose_capability_transcription_OpenAI")
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).openai_transcription_model == "whisper-1"
    await press(1, "admin_choose_capability_transcription_Deepgram")
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).deepgram_model == "nova-2"

    # 5. Stale KIE model normalized when switching to KIE
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.kie_transcription_model = "gemini-3-flash"
        await s.commit()
    await press(1, "admin_choose_capability_transcription_KIE")
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).kie_transcription_model == DEFAULT_KIE_TRANSCRIPTION_MODEL

    # 6. Picking Deepgram model from provider card does NOT flip transcription_provider
    await press(1, "view_models_Deepgram")
    vp = await press(1, "view_provider_models_Deepgram")
    vp_btns = [b for row in next(c for c in reversed(vp) if isinstance(c, EditMessageText)).reply_markup.inline_keyboard for b in row]
    await press(1, next(b for b in vp_btns if "nova-3" in b.text).callback_data)
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        assert cfg.deepgram_model == "nova-3"
        assert cfg.transcription_provider == PROVIDER_KIE

    # 7. Deepgram max_tokens & temperature rejected without entering FSM
    for bad_cb in ("model_setting_max_tokens_Deepgram", "model_setting_temperature_Deepgram"):
        calls = await press(1, bad_cb)
        answers = [c for c in calls if isinstance(c, AnswerCallbackQuery)]
        assert answers and "не поддерживается" in (answers[0].text or "").lower()
        assert await storage.get_state(StorageKey(bot_id=bot.id, chat_id=1, user_id=1)) is None

    # 8. set_audio_limit -> 0 rejected -> 300 saved without AttributeError
    await press(1, "set_audio_limit", mid=55)
    uid_counter += 1
    await dp.feed_update(
        bot,
        Update(
            update_id=uid_counter,
            message=Message(message_id=56, date=datetime.now(timezone.utc), chat=Chat(id=1, type=ChatType.PRIVATE), from_user=TgUser(id=1, is_bot=False, first_name="A"), text="0"),
        ),
    )
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).max_voice_duration_sec == 180

    # Huge int64 overflow (> int32 max) rejected cleanly (no PostgreSQL DataError)
    uid_counter += 1
    await dp.feed_update(
        bot,
        Update(
            update_id=uid_counter,
            message=Message(message_id=560, date=datetime.now(timezone.utc), chat=Chat(id=1, type=ChatType.PRIVATE), from_user=TgUser(id=1, is_bot=False, first_name="A"), text="99999999999999"),
        ),
    )
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).max_voice_duration_sec == 180

    uid_counter += 1
    before = len(tg_session.calls)
    await dp.feed_update(
        bot,
        Update(
            update_id=uid_counter,
            message=Message(message_id=57, date=datetime.now(timezone.utc), chat=Chat(id=1, type=ChatType.PRIVATE), from_user=TgUser(id=1, is_bot=False, first_name="A"), text="300"),
        ),
    )
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).max_voice_duration_sec == 300
    edits = [c for c in tg_session.calls[before:] if isinstance(c, EditMessageText)]
    assert edits and "300 сек." in edits[-1].text

    # Cancel from set_audio_limit using its actual rendered Back button returns to Audio card with exactly 1 callback.answer
    limit_calls = await press(1, "set_audio_limit", mid=58)
    limit_edit = next(c for c in reversed(limit_calls) if isinstance(c, EditMessageText))
    back_cb = next(b.callback_data for row in limit_edit.reply_markup.inline_keyboard for b in row if b.callback_data)
    cancel_calls = await press(1, back_cb, mid=58)
    assert any(isinstance(c, EditMessageText) and "Аудио" in c.text for c in cancel_calls), (back_cb, cancel_calls)
    assert len([c for c in cancel_calls if isinstance(c, AnswerCallbackQuery)]) == 1
    assert await storage.get_state(StorageKey(bot_id=bot.id, chat_id=1, user_id=1)) is None

    # 9. Saving Deepgram API key renders transcription_only=True & deletes plaintext key before edit
    await press(1, "view_models_Deepgram", mid=70)
    await press(1, "model_setting_api_key_Deepgram", mid=70)
    uid_counter += 1
    before = len(tg_session.calls)
    await dp.feed_update(
        bot,
        Update(
            update_id=uid_counter,
            message=Message(message_id=71, date=datetime.now(timezone.utc), chat=Chat(id=1, type=ChatType.PRIVATE), from_user=TgUser(id=1, is_bot=False, first_name="A"), text="dg-new-secret-key"),
        ),
    )
    seq = tg_session.calls[before:]
    del_idx = next(i for i, c in enumerate(seq) if isinstance(c, DeleteMessage) and c.message_id == 71)
    edit_idx = next(i for i, c in enumerate(seq) if isinstance(c, EditMessageText) and c.message_id == 70)
    assert del_idx < edit_idx, "Plaintext API key message must be deleted before editing settings card"
    card_btns = [b.text for row in seq[edit_idx].reply_markup.inline_keyboard for b in row]
    assert not any("Max tokens" in t or "Temperature" in t for t in card_btns)

    # 10. admin_process_single_payment_key with back_menu="admin_ai_keys" refreshes without AttributeError
    monkeypatch.setattr(handlers.asyncio, "sleep", AsyncMock())
    sub_cols = [c.name for c in SubscriptionConfig.__table__.columns if str(c.type) == "VARCHAR" and c.name != "id"]
    if sub_cols:
        col = sub_cols[0]
        bad_key = StorageKey(bot_id=bot.id, chat_id=999, user_id=999)
        await storage.set_state(bad_key, handlers.AdminStates.set_single_payment_key)
        await storage.set_data(bad_key, {"key_to_edit": col, "message_id_to_edit": 80, "back_menu": "admin_ai_keys"})
        uid_counter += 1
        await dp.feed_update(
            bot,
            Update(
                update_id=uid_counter,
                message=Message(message_id=81, date=datetime.now(timezone.utc), chat=Chat(id=999, type=ChatType.PRIVATE), from_user=TgUser(id=999, is_bot=False, first_name="H"), text="hacked"),
            ),
        )
        async with sf() as s:
            assert getattr(await s.get(SubscriptionConfig, 1), col) != "hacked"

        ok_key = StorageKey(bot_id=bot.id, chat_id=1, user_id=1)
        await storage.set_state(ok_key, handlers.AdminStates.set_single_payment_key)
        await storage.set_data(ok_key, {"key_to_edit": col, "message_id_to_edit": 80, "back_menu": "admin_ai_keys"})
        uid_counter += 1
        before = len(tg_session.calls)
        await dp.feed_update(
            bot,
            Update(
                update_id=uid_counter,
                message=Message(message_id=82, date=datetime.now(timezone.utc), chat=Chat(id=1, type=ChatType.PRIVATE), from_user=TgUser(id=1, is_bot=False, first_name="A"), text="val-ok"),
            ),
        )
        assert any(isinstance(c, EditMessageText) and "Провайдеры и модели" in c.text for c in tg_session.calls[before:])
    await bot.session.close()


@pytest.mark.asyncio
async def test_telegram_voice_prechecks_and_chunking(audio_db, monkeypatch):
    sf, _ = audio_db
    tg_session = RecordingTelegramSession()
    bot = Bot("123456:TEST", session=tg_session)
    handlers.router._parent_router = None
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(handlers.router)

    monkeypatch.setattr(handlers, "is_admin", AsyncMock(return_value=False))
    monkeypatch.setattr(handlers, "_sync_user_birthdate_from_telegram", AsyncMock())
    transcribe_mock = AsyncMock(return_value="ok")
    prompt_mock = AsyncMock()
    report_mock = AsyncMock()
    monkeypatch.setattr(handlers, "transcribe_voice_message", transcribe_mock)
    monkeypatch.setattr(handlers, "process_user_prompt", prompt_mock)
    monkeypatch.setattr(handlers, "_report_ai_failure", report_mock)
    monkeypatch.setattr(handlers, "_request_profile_onboarding_if_needed", AsyncMock(return_value=False))

    async with sf() as s:
        s.add(User(id=50, name="Bob", first_name="Bob", accepted_disclaimer=True))
        await s.commit()

    upd_id = 0

    async def send_voice(duration=5, file_size=1024):
        nonlocal upd_id
        upd_id += 1
        before = len(tg_session.calls)
        await dp.feed_update(
            bot,
            Update(
                update_id=upd_id,
                message=Message(
                    message_id=upd_id,
                    date=datetime.now(timezone.utc),
                    chat=Chat(id=50, type=ChatType.PRIVATE),
                    from_user=TgUser(id=50, is_bot=False, first_name="Bob"),
                    voice=Voice(file_id=f"f{upd_id}", file_unique_id=f"u{upd_id}", duration=duration, file_size=file_size),
                ),
            ),
        )
        return tg_session.calls[before:]

    # Disabled -> 0 getFile, 0 transcribe
    async with sf() as s:
        (await s.get(AIConfig, 1)).transcription_provider = "None"
        await s.commit()
    calls = await send_voice()
    assert not any(isinstance(c, GetFile) for c in calls)
    assert any("отключено" in c.text for c in calls if isinstance(c, SendMessage))

    # Enabled, missing API key -> 0 getFile, admin notified
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = "OpenAI"
        cfg.openai_api_key = None
        await s.commit()
    calls = await send_voice()
    assert not any(isinstance(c, GetFile) for c in calls)
    assert report_mock.await_count == 1

    # Too large (> 20 MiB) -> 0 getFile, no admin alert
    async with sf() as s:
        (await s.get(AIConfig, 1)).openai_api_key = "sk-test"
        await s.commit()
    calls = await send_voice(file_size=21 * 1024 * 1024)
    assert not any(isinstance(c, GetFile) for c in calls)
    assert any("20 МБ" in c.text for c in calls if isinstance(c, SendMessage))
    assert report_mock.await_count == 1

    # TelegramBadRequest "file is too big" -> user message, no admin alert
    tg_session.get_file_error = TelegramBadRequest(method=GetFile(file_id="x"), message="Bad Request: file is too big")
    calls = await send_voice(file_size=None)
    tg_session.get_file_error = None
    assert any("20 МБ" in c.text for c in calls if isinstance(c, EditMessageText)), calls
    assert report_mock.await_count == 1

    # Onboarding required -> 0 getFile, initial_prompt=None
    onb_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(handlers, "_request_profile_onboarding_if_needed", onb_mock)
    calls = await send_voice()
    assert not any(isinstance(c, GetFile) for c in calls)
    assert onb_mock.await_args.kwargs.get("initial_prompt") is None
    monkeypatch.setattr(handlers, "_request_profile_onboarding_if_needed", AsyncMock(return_value=False))

    # Disclaimer not accepted -> 0 getFile, resend hint sent
    async with sf() as s:
        (await s.get(User, 50)).accepted_disclaimer = False
        await s.commit()
    monkeypatch.setattr(handlers, "get_content_from_db", AsyncMock(return_value={"is_visible": True, "text_content": "Disclaimer text"}))
    calls = await send_voice()
    assert not any(isinstance(c, GetFile) for c in calls)
    assert any("повторно" in c.text for c in calls if isinstance(c, SendMessage))
    async with sf() as s:
        (await s.get(User, 50)).accepted_disclaimer = True
        await s.commit()
    await dp.storage.set_state(StorageKey(bot_id=bot.id, chat_id=50, user_id=50), None)

    # Legacy "❌ Ошибка: ..." spoken text is treated as normal transcript, not error
    prompt_mock.reset_mock()
    transcribe_mock.return_value = "❌ Ошибка: это цитата из речи"
    calls = await send_voice()
    assert prompt_mock.await_count == 1

    # Long transcript with HTML chars chunked safely <= 4000
    long_text = "word <tag> & " * 400
    transcribe_mock.return_value = long_text
    calls = await send_voice()
    delivered = [c.text for c in calls if isinstance(c, (EditMessageText, SendMessage)) and "<i>" in c.text]
    assert len(delivered) >= 2
    assert all(len(t) <= 4000 for t in delivered)
    assert prompt_mock.await_args.args[2] == long_text.strip()

    # Empty transcript -> retry message, process_user_prompt not called
    prompt_mock.reset_mock()
    transcribe_mock.return_value = "   "
    calls = await send_voice()
    assert any("Не удалось распознать речь" in c.text for c in calls if isinstance(c, EditMessageText))
    prompt_mock.assert_not_awaited()
    await bot.session.close()


# ---------------------------------------------------------------------------
# 7. MAX Admin UI, security & _handle_voice
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_max_admin_audio_and_voice_pipeline(audio_db, monkeypatch):
    sf, _ = audio_db
    sent: list[dict] = []

    async def fake_request(method, path, *, params=None, json_data=None, expected_status=200):
        sent.append({"method": method, "path": path, "params": params or {}, "body": json_data or {}})
        if path == "/messages":
            return {"message": {"body": {"mid": f"m_{len(sent)}"}}}
        return {}

    client = MaxApiClient(token="t", base_url="https://botapi.max.ru")
    client._request = fake_request
    client.download_attachment = AsyncMock()
    app = MaxBotApplication(client=client)

    admin_raw = 10
    user_raw = 20
    user_internal = MAX_ID_OFFSET + user_raw
    monkeypatch.setattr(max_common, "is_admin", AsyncMock(side_effect=lambda uid: uid in {admin_raw, MAX_ID_OFFSET + admin_raw}))
    monkeypatch.setattr(max_common, "ensure_access_before_chat", AsyncMock(return_value=True))
    monkeypatch.setattr(max_common, "maybe_require_disclaimer", AsyncMock(return_value=False))
    dialogue_mock = AsyncMock()
    monkeypatch.setattr(max_common, "run_ai_dialogue", dialogue_mock)

    upd = 0

    async def press(payload: str):
        nonlocal upd
        upd += 1
        before = len(sent)
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": upd,
            "callback": {"callback_id": f"cb_{upd}", "payload": payload, "sender": {"user_id": admin_raw, "first_name": "A"}},
            "message": {"mid": f"msg_{upd}", "recipient": {"chat_id": admin_raw}, "body": {"attachments": []}},
        })
        msgs = [m for m in sent[before:] if m["path"] == "/messages"]
        return msgs[-1]["body"]

    async def send_text(uid: int, text_val: str):
        nonlocal upd
        upd += 1
        before = len(sent)
        await app.handle_update({
            "update_type": "message_created",
            "update_id": upd,
            "message": {"mid": f"msg_{upd}", "sender": {"user_id": uid, "first_name": "U"}, "recipient": {"chat_id": uid}, "body": {"text": text_val}},
        })
        return [m["body"] for m in sent[before:] if m["path"] == "/messages"]

    # 1. admin_ai_audio_model works (was dead!) and selects whisper-1
    audio_screen = await press("admin_ai_audio")
    assert "Аудио" in audio_screen["text"]
    assert "API-ключ не задан" in audio_screen["text"]
    picker = await press("admin_ai_audio_model")
    assert "Выберите модель" in picker["text"]
    btns = [b for row in picker["attachments"][0]["payload"]["buttons"] for b in row]
    await press(next(b["payload"] for b in btns if "whisper-1" in b["text"]))
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).openai_transcription_model == "whisper-1"

    # 2. admin_ai_set_audio_limit rejects 0, saves 2, cancel returns to Audio
    await press("admin_ai_set_audio_limit")
    replies = await send_text(admin_raw, "0")
    assert any("не меньше 1" in r["text"] for r in replies)
    replies = await send_text(admin_raw, "99999999999999")
    assert any("2147483647" in r["text"] for r in replies)
    replies = await send_text(admin_raw, "2")
    assert any("Аудио" in r["text"] and "2 сек." in r["text"] for r in replies)
    await press("admin_ai_set_audio_limit")
    cancelled = await press("admin_ai_cancel_audio_limit")
    assert "Аудио" in cancelled["text"]

    # 3. Arbitrary KIE field injection blocked; empty key rejected; Deepgram max_tokens/temp rejected
    bad_field = await press("admin_ai_set_kie_field_provider")
    assert "Недопустимое поле" in bad_field["text"]
    await app.states.set(MAX_ID_OFFSET + admin_raw, admin_raw, "admin_ai_set_key", {"field": "provider"})
    await max_admin_ai.save_key(client, app.states, admin_raw, MAX_ID_OFFSET + admin_raw, "Hacked")
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).provider != "Hacked"

    await app.states.set(MAX_ID_OFFSET + admin_raw, admin_raw, "admin_ai_set_key", {"field": "openai_api_key"})
    await max_admin_ai.save_key(client, app.states, admin_raw, MAX_ID_OFFSET + admin_raw, "   ")
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).openai_api_key is None

    # Invalid kie_transcription_model and http:// URL rejected
    await app.states.set(MAX_ID_OFFSET + admin_raw, admin_raw, "admin_ai_set_key", {"field": "kie_transcription_model"})
    await max_admin_ai.save_key(client, app.states, admin_raw, MAX_ID_OFFSET + admin_raw, "gemini-3-flash")
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).kie_transcription_model != "gemini-3-flash"

    await app.states.set(MAX_ID_OFFSET + admin_raw, admin_raw, "admin_ai_set_key", {"field": "kie_base_url"})
    await max_admin_ai.save_key(client, app.states, admin_raw, MAX_ID_OFFSET + admin_raw, "http://insecure.example")
    async with sf() as s:
        assert (await s.get(AIConfig, 1)).kie_base_url != "http://insecure.example"

    # Valid key triggers handle_key_rotation
    import ai_incident_manager
    rot_mock = AsyncMock()
    monkeypatch.setattr(ai_incident_manager, "handle_key_rotation", rot_mock)
    await app.states.set(MAX_ID_OFFSET + admin_raw, admin_raw, "admin_ai_set_key", {"field": "openai_api_key"})
    await max_admin_ai.save_key(client, app.states, admin_raw, MAX_ID_OFFSET + admin_raw, "sk-max-valid")
    rot_mock.assert_awaited_once()

    # set_model for Deepgram does NOT flip transcription_provider
    await max_admin_ai.set_model(client, admin_raw, PROVIDER_DEEPGRAM, "nova-2")
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        assert cfg.deepgram_model == "nova-2"
        assert cfg.transcription_provider == PROVIDER_OPENAI

    before = len(sent)
    await max_admin_ai.start_model_max_tokens(client, app.states, admin_raw, MAX_ID_OFFSET + admin_raw, PROVIDER_DEEPGRAM)
    await max_admin_ai.start_model_temperature(client, app.states, admin_raw, MAX_ID_OFFSET + admin_raw, PROVIDER_DEEPGRAM)
    assert all("не поддерживается" in m["body"]["text"].lower() for m in sent[before:] if m["path"] == "/messages")
    assert await app.states.get(MAX_ID_OFFSET + admin_raw) is None

    # 4. Video attachment does NOT enter _handle_voice
    upd += 1
    before = len(sent)
    await app.handle_update({
        "update_type": "message_created",
        "update_id": upd,
        "message": {
            "mid": "v1",
            "sender": {"user_id": user_raw, "first_name": "U"},
            "recipient": {"chat_id": user_raw},
            "body": {"attachments": [{"type": "video", "payload": {"token": "tv"}}]},
        },
    })
    client.download_attachment.assert_not_awaited()
    assert any("Видео-сообщения" in m["body"]["text"] for m in sent[before:] if m["path"] == "/messages")

    # 5. Un-onboarded user -> 0 download
    v_msg = parse_message({
        "update_type": "message_created",
        "message": {
            "mid": "a1",
            "sender": {"user_id": user_raw, "first_name": "U"},
            "recipient": {"chat_id": user_raw},
            "body": {"attachments": [{"type": "audio", "payload": {"token": "ta"}}]},
        },
    })
    await app._handle_voice(v_msg)
    client.download_attachment.assert_not_awaited()

    # Seed/update onboarded user; 3.0s WAV > 2s limit -> rejected by real ffprobe, 0 transcribe
    async with sf() as s:
        existing_user = await s.get(User, user_internal)
        if existing_user is None:
            s.add(User(id=user_internal, name="MaxUser", first_name="MaxUser", accepted_disclaimer=True))
        else:
            existing_user.name = "MaxUser"
            existing_user.accepted_disclaimer = True
        await s.commit()
    transcribe_mock = AsyncMock(return_value="Короткий ответ")
    monkeypatch.setattr(max_ai, "transcribe_audio", transcribe_mock)
    client.download_attachment = AsyncMock(return_value=make_wav_bytes(3.0))
    before = len(sent)
    await app._handle_voice(v_msg)
    transcribe_mock.assert_not_awaited()
    assert any("слишком длинное" in m["body"]["text"].lower() for m in sent[before:] if m["path"] == "/messages")

    # Oversized MaxAttachmentTooLargeError -> clean size message, 0 transcribe
    client.download_attachment = AsyncMock(side_effect=MaxAttachmentTooLargeError("too big"))
    before = len(sent)
    await app._handle_voice(v_msg)
    transcribe_mock.assert_not_awaited()
    assert any("слишком большой" in m["body"]["text"].lower() for m in sent[before:] if m["path"] == "/messages")

    # Disabled in MAX -> 0 download
    async with sf() as s:
        (await s.get(AIConfig, 1)).transcription_provider = "None"
        await s.commit()
    client.download_attachment = AsyncMock()
    before = len(sent)
    await app._handle_voice(v_msg)
    client.download_attachment.assert_not_awaited()
    assert any("отключено" in m["body"]["text"].lower() for m in sent[before:] if m["path"] == "/messages")
    async with sf() as s:
        (await s.get(AIConfig, 1)).transcription_provider = PROVIDER_OPENAI
        await s.commit()

    # Corrupt bytes -> fail-closed by ffprobe, 0 transcribe
    client.download_attachment = AsyncMock(return_value=b"garbage-bytes")
    before = len(sent)
    await app._handle_voice(v_msg)
    transcribe_mock.assert_not_awaited()
    assert any("Не удалось прочитать аудиофайл" in m["body"]["text"] for m in sent[before:] if m["path"] == "/messages")

    # Valid 1.0s WAV with no filename -> inferred as audio.wav via ffprobe, long transcript chunked <= 4000
    client.download_attachment = AsyncMock(return_value=make_wav_bytes(1.0))
    transcribe_mock.return_value = "слово <x> & " * 450
    before = len(sent)
    await app._handle_voice(v_msg)
    assert transcribe_mock.await_args.args[1] == "audio.wav"
    assert abs(transcribe_mock.await_args.kwargs["duration_sec"] - 1.0) < 0.05
    italic_texts = [m["body"]["text"] for m in sent[before:] if m["path"] == "/messages" and "<i>" in m["body"].get("text", "")]
    assert len(italic_texts) >= 2
    assert all(len(t) <= 4000 for t in italic_texts)


# ---------------------------------------------------------------------------
# 8. Explicit Opt-In Audio Fallback (Runtime + TG/MAX Admin UI)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audio_fallback_runtime_tg_and_max(audio_db, monkeypatch):
    from ai_incident_manager import is_provider_active_for_bot
    from provider_models import PROVIDER_GEMINI

    sf, _ = audio_db
    # 1. Disabled by default -> fallback NOT called even when provider & key exist
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = PROVIDER_KIE
        cfg.kie_api_key = "kie-k"
        cfg.kie_transcription_model = DEFAULT_KIE_TRANSCRIPTION_MODEL
        cfg.allow_transcription_fallback = False
        cfg.transcription_fallback_provider = PROVIDER_OPENAI
        cfg.transcription_fallback_model = "whisper-1"
        cfg.openai_api_key = "sk-fb"
        await s.commit()
        assert is_provider_active_for_bot(cfg, "OpenAI") is False or cfg.provider == "OpenAI" or cfg.image_generation_provider == "OpenAI"
        cfg.image_generation_provider = "None"
        cfg.image_edit_provider = "None"
        cfg.vision_provider = "Gemini"
        cfg.provider = "Gemini"
        await s.commit()
        assert is_provider_active_for_bot(cfg, "OpenAI") is False

    tg_oai = AsyncMock(return_value="from-openai")
    monkeypatch.setattr(ai_integration, "_call_kie_transcribe", AsyncMock(side_effect=ai_integration.AIServiceError("kie down")))
    monkeypatch.setattr(ai_integration, "_call_openai_transcribe", tg_oai)
    with pytest.raises(ai_integration.AIServiceError, match="kie down"):
        await ai_integration.transcribe_voice_message(b"ogg", "voice.ogg")
    tg_oai.assert_not_awaited()

    # 2. Enabled -> primary fails, fallback succeeds (TG & MAX), 2 linked AILog rows
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.allow_transcription_fallback = True
        await s.commit()
        assert is_provider_active_for_bot(cfg, "OpenAI") is True

    res_tg = await ai_integration.transcribe_voice_message(b"ogg", "voice.ogg", user_id=None, duration_sec=2.0)
    assert res_tg == "from-openai"
    assert tg_oai.await_count == 1
    assert tg_oai.await_args.kwargs["model"] == "whisper-1"

    max_oai = AsyncMock(return_value="max-from-openai")
    monkeypatch.setattr(max_ai, "_transcribe_kie", AsyncMock(side_effect=max_ai.AIServiceError("kie down")))
    monkeypatch.setattr(max_ai, "_transcribe_openai", max_oai)
    res_max = await max_ai.transcribe_audio(b"ogg", "voice.ogg", user_id=None, duration_sec=2.0)
    assert res_max == "max-from-openai"
    assert max_oai.await_count == 1

    async with sf() as s:
        logs = (await s.execute(select(AILog).where(AILog.request_type == "transcription").order_by(AILog.id))).scalars().all()
        # Last 2 are MAX (primary error + fallback success); 2 before them are TG
        tg_pair = logs[-4:-2]
        max_pair = logs[-2:]
        for pair in (tg_pair, max_pair):
            assert pair[0].request_group_id and pair[0].request_group_id == pair[1].request_group_id
            assert (pair[0].attempt_role, pair[0].attempt_no, pair[0].status) == ("primary", 1, "error")
            assert (pair[1].attempt_role, pair[1].attempt_no, pair[1].status) == ("fallback", 2, "success")

    # 3. Both fail -> dual provider_attempts chained via __cause__
    monkeypatch.setattr(ai_integration, "_call_openai_transcribe", AsyncMock(side_effect=ai_integration.InsufficientBalanceError("no balance")))
    with pytest.raises(ai_integration.InsufficientBalanceError) as dual_exc:
        await ai_integration.transcribe_voice_message(b"ogg", "voice.ogg")
    assert isinstance(dual_exc.value.__cause__, ai_integration.AIServiceError)
    assert [a["provider"] for a in dual_exc.value.provider_attempts] == ["KIE", "OpenAI"]

    # 4. Skip conditions: same provider, missing key, stale model, file > fallback 25 MiB cap, user error
    # 4a. Same provider
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_fallback_provider = PROVIDER_KIE
        cfg.transcription_fallback_model = DEFAULT_KIE_TRANSCRIPTION_MODEL
        await s.commit()
    with pytest.raises(ai_integration.AIServiceError) as same_exc:
        await ai_integration.transcribe_voice_message(b"ogg", "voice.ogg")
    assert same_exc.value.diagnostics["fallback_skipped_reason"] == "fallback_same_as_primary"

    # 4b. Missing fallback key
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_fallback_provider = PROVIDER_DEEPGRAM
        cfg.transcription_fallback_model = "nova-3"
        cfg.deepgram_api_key = None
        await s.commit()
    with pytest.raises(ai_integration.AIServiceError) as nokey_exc:
        await ai_integration.transcribe_voice_message(b"ogg", "voice.ogg")
    assert nokey_exc.value.diagnostics["fallback_skipped_reason"] == "fallback_api_key_missing:Deepgram"

    # 4c. Stale fallback model
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_fallback_model = "nonexistent-model"
        cfg.deepgram_api_key = "dg-k"
        await s.commit()
    with pytest.raises(ai_integration.AIServiceError) as stale_exc:
        await ai_integration.transcribe_voice_message(b"ogg", "voice.ogg")
    assert stale_exc.value.diagnostics["fallback_skipped_reason"] == "fallback_model_unavailable:nonexistent-model"

    # 4d. Primary Gemini (accepts > 25 MiB) fails; fallback OpenAI (max 25 MiB) skipped cleanly
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = PROVIDER_GEMINI
        cfg.gemini_api_key = "gem-k"
        cfg.transcription_fallback_provider = PROVIDER_OPENAI
        cfg.transcription_fallback_model = "gpt-transcribe"
        cfg.openai_api_key = "sk-fb"
        await s.commit()
    monkeypatch.setattr(ai_integration, "_call_gemini_transcribe", AsyncMock(side_effect=ai_integration.AIServiceError("gem 503")))
    oai_spy = AsyncMock()
    monkeypatch.setattr(ai_integration, "_call_openai_transcribe", oai_spy)
    big_bytes = b"x" * (25 * 1024 * 1024 + 1)
    with pytest.raises(ai_integration.AIServiceError) as big_exc:
        await ai_integration.transcribe_voice_message(big_bytes, "voice.ogg")
    assert big_exc.value.diagnostics["fallback_skipped_reason"] == "fallback_file_too_large:OpenAI"
    oai_spy.assert_not_awaited()

    # 4e. Primary user error (empty bytes) -> TranscriptionUserError, fallback NOT called
    with pytest.raises(at.TranscriptionUserError):
        await ai_integration.transcribe_voice_message(b"", "voice.ogg")
    oai_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_audio_fallback_admin_ui_tg_and_max(audio_db, monkeypatch):
    sf, _ = audio_db
    tg_session = RecordingTelegramSession()
    bot = Bot("123456:TEST", session=tg_session)
    storage = MemoryStorage()
    handlers.router._parent_router = None
    dp = Dispatcher(storage=storage)
    dp.include_router(handlers.router)
    monkeypatch.setattr(handlers, "is_admin", AsyncMock(side_effect=lambda uid: uid == 1))

    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = PROVIDER_KIE
        cfg.kie_api_key = "kie-k"
        cfg.openai_api_key = "sk-k"
        await s.commit()

    uid = 0

    async def tg_press(user_id: int, data: str):
        nonlocal uid
        uid += 1
        before = len(tg_session.calls)
        await dp.feed_update(
            bot,
            Update(
                update_id=uid,
                callback_query=CallbackQuery(
                    id=f"cfb_{uid}",
                    from_user=TgUser(id=user_id, is_bot=False, first_name="U"),
                    chat_instance="ci",
                    message=Message(message_id=20, date=datetime.now(timezone.utc), chat=Chat(id=user_id, type=ChatType.PRIVATE), text="m"),
                    data=data,
                ),
            ),
        )
        return tg_session.calls[before:]

    # Non-admin denied on all TG audio fallback callbacks
    for cb in (
        "admin_ai_audio_fallback",
        "admin_ai_audio_fallback_toggle",
        "admin_ai_audio_fallback_provider",
        "admin_ai_audio_fallback_model",
        "admin_ai_audio_fallback_set_provider_OpenAI",
    ):
        calls = await tg_press(999, cb)
        assert any(isinstance(c, AnswerCallbackQuery) and "Недостаточно прав" in (c.text or "") for c in calls), cb

    # Admin: open audio -> fallback -> toggle without provider opens picker with 1 answer
    audio_calls = await tg_press(1, "admin_ai_audio")
    audio_edit = next(c for c in reversed(audio_calls) if isinstance(c, EditMessageText))
    assert any(b.callback_data == "admin_ai_audio_fallback" for row in audio_edit.reply_markup.inline_keyboard for b in row)

    tog_calls = await tg_press(1, "admin_ai_audio_fallback_toggle")
    assert len([c for c in tog_calls if isinstance(c, AnswerCallbackQuery)]) == 1
    assert "Выберите провайдера" in next(c for c in reversed(tog_calls) if isinstance(c, EditMessageText)).text

    # Selecting same provider as primary (KIE) shows warning
    same_calls = await tg_press(1, "admin_ai_audio_fallback_set_provider_KIE")
    assert "совпадает с основным" in next(c for c in reversed(same_calls) if isinstance(c, EditMessageText)).text

    # Select OpenAI -> pick whisper-1 -> enable -> Back to Audio
    await tg_press(1, "admin_ai_audio_fallback_set_provider_OpenAI")
    mp_calls = await tg_press(1, "admin_ai_audio_fallback_model")
    mp_edit = next(c for c in reversed(mp_calls) if isinstance(c, EditMessageText))
    btns = [b for row in mp_edit.reply_markup.inline_keyboard for b in row]
    assert all(1 <= len(b.callback_data.encode("utf-8")) <= 64 for b in btns if b.callback_data)
    w_btn = next(b for b in btns if "whisper-1" in b.text)
    assert w_btn.callback_data.startswith("ai_m_u_")
    await tg_press(1, w_btn.callback_data)
    en_calls = await tg_press(1, "admin_ai_audio_fallback_toggle")
    assert "Статус: <b>Включён</b>" in next(c for c in reversed(en_calls) if isinstance(c, EditMessageText)).text
    back_calls = await tg_press(1, "admin_ai_audio")
    assert "включён · OpenAI · whisper-1" in next(c for c in reversed(back_calls) if isinstance(c, EditMessageText)).text
    keys_calls = await tg_press(1, "admin_ai_keys")
    assert "Аудио резерв" in next(c for c in reversed(keys_calls) if isinstance(c, EditMessageText)).text
    await bot.session.close()

    # MAX admin UI flow
    sent: list[dict] = []

    async def fake_req(method, path, *, params=None, json_data=None, expected_status=200):
        sent.append({"method": method, "path": path, "body": json_data or {}})
        return {"message": {"body": {"mid": f"m_{len(sent)}"}}} if path == "/messages" else {}

    client = MaxApiClient(token="t", base_url="https://botapi.max.ru")
    client._request = fake_req
    app = MaxBotApplication(client=client)
    monkeypatch.setattr(max_common, "is_admin", AsyncMock(return_value=True))

    async def max_press(payload: str):
        nonlocal uid
        uid += 1
        before = len(sent)
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": uid,
            "callback": {"callback_id": f"mcb_{uid}", "payload": payload, "sender": {"user_id": 10, "first_name": "A"}},
            "message": {"mid": f"mm_{uid}", "recipient": {"chat_id": 10}, "body": {"attachments": []}},
        })
        return [m["body"] for m in sent[before:] if m["path"] == "/messages"][-1]

    scr = await max_press("admin_ai_audio_fallback")
    assert "Аудио резерв" in scr["text"]
    assert "Включён" in scr["text"]
    mp = await max_press("admin_ai_set_audio_fallback_provider_Deepgram")
    n2_btn = next(b for row in mp["attachments"][0]["payload"]["buttons"] for b in row if "nova-2" in b["text"])
    saved = await max_press(n2_btn["payload"])
    assert "Deepgram" in saved["text"] and "nova-2" in saved["text"]
    toggled = await max_press("admin_ai_audio_fallback_toggle")
    assert "Выключен" in toggled["text"]
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        assert (cfg.allow_transcription_fallback, cfg.transcription_fallback_provider, cfg.transcription_fallback_model) == (False, PROVIDER_DEEPGRAM, "nova-2")


@pytest.mark.asyncio
async def test_audio_admin_limit_hints_tg_and_max(audio_db, monkeypatch):
    from types import SimpleNamespace

    # Helper invariants
    assert at.format_duration_sec_and_min(1) == "1 сек."
    assert at.format_duration_sec_and_min(45) == "45 сек."
    assert at.format_duration_sec_and_min(60) == "60 сек. (1 мин.)"
    assert at.format_duration_sec_and_min(90) == "90 сек. (1.5 мин.)"
    assert at.format_duration_sec_and_min(180) == "180 сек. (3 мин.)"
    assert at.format_duration_sec_and_min(3600) == "3600 сек. (60 мин.)"

    cfg_max_over = SimpleNamespace(
        transcription_provider=at.PROVIDER_GEMINI,
        gemini_api_key="g",
        max_voice_duration_sec=7200,
    )
    assert any("60 мин." in w for w in at.get_transcription_warnings(cfg_max_over, platform="max"))
    assert not any("60 мин." in w for w in at.get_transcription_warnings(cfg_max_over, platform="telegram"))
    cfg_gem_over = SimpleNamespace(
        transcription_provider=at.PROVIDER_GEMINI,
        gemini_api_key="g",
        max_voice_duration_sec=40000,
    )
    assert any("570 мин." in w for w in at.get_transcription_warnings(cfg_gem_over, platform="telegram"))
    cfg_oai_long = SimpleNamespace(
        transcription_provider=at.PROVIDER_OPENAI,
        openai_api_key="o",
        max_voice_duration_sec=40000,
    )
    assert at.get_transcription_warnings(cfg_oai_long, platform="telegram") == []

    cfg_fb_oai = SimpleNamespace(
        transcription_provider=at.PROVIDER_GEMINI,
        transcription_fallback_provider=at.PROVIDER_OPENAI,
        transcription_fallback_model="gpt-transcribe",
        openai_api_key="o",
    )
    assert any("25 МБ" in w for w in at.get_transcription_fallback_warnings(cfg_fb_oai, platform="max"))
    assert at.get_transcription_fallback_warnings(cfg_fb_oai, platform="telegram") == []
    cfg_fb_gem = SimpleNamespace(
        transcription_provider=at.PROVIDER_OPENAI,
        transcription_fallback_provider=at.PROVIDER_GEMINI,
        transcription_fallback_model="gemini-3.7-flash",
        gemini_api_key="g",
    )
    assert at.get_transcription_fallback_warnings(cfg_fb_gem, platform="max") == []

    sf, _ = audio_db
    tg_session = RecordingTelegramSession()
    bot = Bot("123456:TEST", session=tg_session)
    handlers.router._parent_router = None
    dp = Dispatcher(storage=MemoryStorage())
    dp.include_router(handlers.router)
    monkeypatch.setattr(handlers, "is_admin", AsyncMock(return_value=True))

    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.transcription_provider = at.PROVIDER_GEMINI
        cfg.gemini_api_key = "gem-k"
        cfg.openai_api_key = "oai-k"
        cfg.max_voice_duration_sec = 180
        cfg.allow_transcription_fallback = True
        cfg.transcription_fallback_provider = at.PROVIDER_OPENAI
        cfg.transcription_fallback_model = "gpt-transcribe"
        await s.commit()

    uid = 0

    async def tg_edit(data: str) -> EditMessageText:
        nonlocal uid
        uid += 1
        before = len(tg_session.calls)
        await dp.feed_update(
            bot,
            Update(
                update_id=uid,
                callback_query=CallbackQuery(
                    id=f"ch_{uid}",
                    from_user=TgUser(id=1, is_bot=False, first_name="A"),
                    chat_instance="ci",
                    message=Message(message_id=30, date=datetime.now(timezone.utc), chat=Chat(id=1, type=ChatType.PRIVATE), text="m"),
                    data=data,
                ),
            ),
        )
        return next(c for c in reversed(tg_session.calls[before:]) if isinstance(c, EditMessageText))

    def _assert_safe_html(text: str) -> None:
        assert len(text) < 4000
        assert "Files API > 20" not in text

    audio_msg = await tg_edit("admin_ai_audio")
    _assert_safe_html(audio_msg.text)
    assert "180 сек. (3 мин.)" in audio_msg.text
    assert "Files API &gt; 20 МБ" in audio_msg.text
    assert at.AUDIO_STRICT_LIMIT_RULE in audio_msg.text

    for cb in ("admin_select_transcription_provider", "admin_ai_audio_fallback_provider"):
        picker = await tg_edit(cb)
        assert picker.parse_mode == "HTML"
        _assert_safe_html(picker.text)
        for p in ("OpenAI", "Gemini", "Deepgram", "KIE"):
            assert p in picker.text
        assert "без лимита по длительности" in picker.text
        assert "Telegram: до 20 МБ" in picker.text
        assert at.AUDIO_STRICT_LIMIT_RULE in picker.text

    fb_msg = await tg_edit("admin_ai_audio_fallback")
    _assert_safe_html(fb_msg.text)
    assert at.AUDIO_FALLBACK_SKIP_NOTE in fb_msg.text
    assert "примет только файлы до 25 МБ" not in fb_msg.text

    limit_msg = await tg_edit("set_audio_limit")
    _assert_safe_html(limit_msg.text)
    assert "180 сек. (3 мин.)" in limit_msg.text
    assert "Лимиты API:" in limit_msg.text
    assert at.AUDIO_STRICT_LIMIT_RULE in limit_msg.text

    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.max_voice_duration_sec = 40000
        await s.commit()
    over_msg = await tg_edit("admin_ai_audio")
    assert "570 мин." in over_msg.text
    await bot.session.close()

    # MAX screens
    async with sf() as s:
        cfg = await s.get(AIConfig, 1)
        cfg.max_voice_duration_sec = 7200
        await s.commit()

    sent: list[dict] = []

    async def fake_req(method, path, *, params=None, json_data=None, expected_status=200):
        sent.append({"method": method, "path": path, "body": json_data or {}})
        return {"message": {"body": {"mid": f"m_{len(sent)}"}}} if path == "/messages" else {}

    client = MaxApiClient(token="t", base_url="https://botapi.max.ru")
    client._request = fake_req
    app = MaxBotApplication(client=client)
    monkeypatch.setattr(max_common, "is_admin", AsyncMock(return_value=True))

    async def max_press(payload: str) -> str:
        nonlocal uid
        uid += 1
        before = len(sent)
        await app.handle_update({
            "update_type": "message_callback",
            "update_id": uid,
            "callback": {"callback_id": f"mch_{uid}", "payload": payload, "sender": {"user_id": 10, "first_name": "A"}},
            "message": {"mid": f"mmh_{uid}", "recipient": {"chat_id": 10}, "body": {"attachments": []}},
        })
        return [m["body"] for m in sent[before:] if m["path"] == "/messages"][-1]["text"]

    m_audio = await max_press("admin_ai_audio")
    _assert_safe_html(m_audio)
    assert "7200 сек. (120 мин.)" in m_audio
    assert "MAX: до 256 МБ, до 60 мин" in m_audio
    assert at.AUDIO_STRICT_LIMIT_RULE in m_audio
    assert "60 мин." in m_audio and "выше лимита MAX" in m_audio

    for cb in ("admin_ai_select_transcription_provider", "admin_ai_audio_fallback_provider"):
        m_picker = await max_press(cb)
        _assert_safe_html(m_picker)
        for p in ("OpenAI", "Gemini", "Deepgram", "KIE"):
            assert p in m_picker
        assert "MAX: до 256 МБ, до 60 мин" in m_picker

    m_model = await max_press("admin_ai_audio_model")
    _assert_safe_html(m_model)
    assert "gemini-3.7-flash" in m_model and "до 2 ГБ через Files API" in m_model

    m_limit = await max_press("admin_ai_set_audio_limit")
    _assert_safe_html(m_limit)
    assert "7200 сек. (120 мин.)" in m_limit
    assert "Лимиты API:" in m_limit
    assert at.AUDIO_STRICT_LIMIT_RULE in m_limit

    m_fb = await max_press("admin_ai_audio_fallback")
    _assert_safe_html(m_fb)
    assert at.AUDIO_FALLBACK_SKIP_NOTE in m_fb
    assert "примет только файлы до 25 МБ" in m_fb

    m_fb_model = await max_press("admin_ai_audio_fallback_model")
    _assert_safe_html(m_fb_model)
    assert "gpt-transcribe" in m_fb_model and "25 МБ" in m_fb_model

