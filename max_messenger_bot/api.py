from __future__ import annotations

import asyncio
import json
import tempfile
import threading
from pathlib import Path
from typing import Any

import aiohttp

from .logging_utils import configure_logging, get_max_logger
from .formatting import MAX_TRANSPORT_TEXT_LEN

configure_logging()
log = get_max_logger("api")


class MaxApiError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        error_code: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.error_code = error_code
        self.payload = payload or {}

    @property
    def is_suspended_recipient(self) -> bool:
        return self.status == 403 and self.error_code == "chat.denied"

    @property
    def is_attachment_not_ready(self) -> bool:
        if self.error_code == "attachment.not.ready":
            return True
        text = str(self).lower()
        return "attachment.not.ready" in text


class MaxAttachmentTooLargeError(MaxApiError):
    """Raised when a downloaded MAX attachment exceeds the configured byte limit."""


def _upload_token(payload: dict[str, Any] | None) -> str | None:
    if not isinstance(payload, dict):
        return None
    token = payload.get("token")
    if isinstance(token, str) and token:
        return token
    photos = payload.get("photos")
    if isinstance(photos, dict):
        for photo in photos.values():
            if isinstance(photo, dict):
                token = photo.get("token")
                if isinstance(token, str) and token:
                    return token
    return None


class MaxApiClient:
    def __init__(self, token: str, base_url: str) -> None:
        self.token = token
        self.base_url = base_url.rstrip("/")
        self._session: aiohttp.ClientSession | None = None
        self.bot_name: str | None = None

    async def __aenter__(self) -> "MaxApiClient":
        self._session = aiohttp.ClientSession(
            headers={"Authorization": self.token},
            timeout=aiohttp.ClientTimeout(total=120),
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    @property
    def session(self) -> aiohttp.ClientSession:
        if not self._session:
            raise RuntimeError("MAX API session is not initialized")
        return self._session

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
        expected_status: int = 200,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        # yarl rejects bool query param values — convert them to lowercase strings
        if params:
            params = {k: str(v).lower() if isinstance(v, bool) else v for k, v in params.items()}
        try:
            async with self.session.request(method, url, params=params, json=json_data) as response:
                text = await response.text()
                if response.status != expected_status:
                    error_payload: dict[str, Any] | None = None
                    error_code: str | None = None
                    try:
                        error_payload = json.loads(text) if text else None
                    except json.JSONDecodeError:
                        error_payload = None
                    if isinstance(error_payload, dict):
                        error_code = error_payload.get("code") or error_payload.get("error_code")
                    log.error(
                        "MAX API request failed method=%s path=%s status=%s params=%s body=%s response=%s",
                        method,
                        path,
                        response.status,
                        params,
                        json_data,
                        text[:2000],
                    )
                    raise MaxApiError(
                        f"{method} {path} failed: HTTP {response.status}: {text}",
                        status=response.status,
                        error_code=error_code,
                        payload=error_payload,
                    )
                if not text:
                    return {}
                if response.content_type != "application/json":
                    return {"raw": text}
                return await response.json()
        except aiohttp.ClientError as exc:
            log.exception("MAX transport error method=%s path=%s params=%s body=%s", method, path, params, json_data)
            raise MaxApiError(f"{method} {path} transport error: {exc}") from exc
        except asyncio.TimeoutError as exc:
            log.exception("MAX timeout method=%s path=%s params=%s body=%s", method, path, params, json_data)
            raise MaxApiError(f"{method} {path} timeout") from exc

    async def get_me(self) -> dict[str, Any]:
        return await self._request("GET", "/me")

    async def set_commands(self, commands: list[dict[str, str]]) -> dict[str, Any]:
        """Set bot commands. commands = [{"name": "start", "description": "..."}]"""
        return await self._request("PATCH", "/me", json_data={"commands": commands})

    async def set_webhook(self, url: str, secret: str | None, update_types: tuple[str, ...]) -> dict[str, Any]:
        payload: dict[str, Any] = {"url": url, "update_types": list(update_types)}
        if secret:
            payload["secret"] = secret
        result = await self._request("POST", "/subscriptions", json_data=payload)
        log.info("MAX webhook subscription updated url=%s update_types=%s", url, list(update_types))
        return result

    async def get_updates(self, marker: int | None, timeout: int, limit: int, update_types: tuple[str, ...]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "timeout": timeout,
            "limit": limit,
        }
        if marker is not None:
            params["marker"] = marker
        if update_types:
            params["types"] = ",".join(update_types)
        result = await self._request("GET", "/updates", params=params)
        updates = result.get("updates", []) if isinstance(result, dict) else []
        log.info("MAX updates fetched marker=%s count=%s", marker, len(updates))
        return result

    async def get_messages(self, chat_id: int, count: int = 50) -> dict[str, Any]:
        return await self._request(
            "GET",
            "/messages",
            params={"chat_id": chat_id, "count": max(1, min(count, 100))},
        )

    async def send_message(
        self,
        *,
        user_id: int | None = None,
        chat_id: int | None = None,
        text: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        format_: str = "html",
        disable_link_preview: bool = True,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"disable_link_preview": disable_link_preview}
        if user_id is not None:
            params["user_id"] = user_id
        if chat_id is not None:
            params["chat_id"] = chat_id
        # MAX uses \n for line breaks (not <br/>); HTML format is only for bold/italic tags
        from event_content_validator import strip_telegram_custom_emoji

        normalized_text = strip_telegram_custom_emoji(text or "")
        if len(normalized_text) > MAX_TRANSPORT_TEXT_LEN:
            raise MaxApiError(
                f"MAX message text exceeds the transport limit ({len(normalized_text)} > {MAX_TRANSPORT_TEXT_LEN})"
            )
        body: dict[str, Any] = {"text": normalized_text}
        if attachments is not None:
            body["attachments"] = attachments
        if format_:
            body["format"] = format_
        result = await self._request("POST", "/messages", params=params, json_data=body)
        log.info(
            "MAX message sent user_id=%s chat_id=%s text_len=%s attachments=%s",
            user_id,
            chat_id,
            len(normalized_text),
            len(attachments or []),
        )
        return result

    async def edit_message(
        self,
        message_id: str,
        *,
        text: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        format_: str = "html",
    ) -> dict[str, Any]:
        from event_content_validator import strip_telegram_custom_emoji

        normalized_text = strip_telegram_custom_emoji(text) if text is not None else None
        if normalized_text is not None and len(normalized_text) > MAX_TRANSPORT_TEXT_LEN:
            raise MaxApiError(
                f"MAX message text exceeds the transport limit ({len(normalized_text)} > {MAX_TRANSPORT_TEXT_LEN})"
            )
        body: dict[str, Any] = {}
        if normalized_text is not None:
            body["text"] = normalized_text
        if attachments is not None:
            body["attachments"] = attachments
        if format_:
            body["format"] = format_
        result = await self._request("PUT", "/messages", params={"message_id": message_id}, json_data=body)
        log.info("MAX message edited message_id=%s text_len=%s attachments=%s", message_id, len(text or ""), len(attachments or []))
        return result

    async def delete_message(self, message_id: str) -> dict[str, Any]:
        return await self._request("DELETE", "/messages", params={"message_id": message_id}, expected_status=200)

    async def answer_callback(
        self,
        callback_id: str,
        *,
        text: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        notification: str | None = None,
        format_: str = "html",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if text is not None or attachments is not None:
            payload["message"] = {"text": text or "", "format": format_}
            if attachments is not None:
                payload["message"]["attachments"] = attachments
        if notification:
            payload["notification"] = notification
        try:
            result = await self._request(
                "POST",
                "/answers",
                params={"callback_id": callback_id},
                json_data=payload or None,
            )
            log.info("MAX callback answered callback_id=%s has_message=%s has_notification=%s", callback_id, "message" in payload, bool(notification))
            return result
        except Exception as e:
            log.warning("Failed to answer callback_id=%s: %s", callback_id, e)
            return {}

    async def create_upload(self, media_type: str) -> dict[str, Any]:
        return await self._request("POST", "/uploads", params={"type": media_type})

    async def upload_file(self, media_type: str, file_path: str | Path) -> dict[str, Any]:
        create_result = await self.create_upload(media_type)
        upload_url = create_result["url"]
        try:
            with Path(file_path).open("rb") as file_handle:
                data = aiohttp.FormData()
                data.add_field("data", file_handle)
                try:
                    file_size = Path(file_path).stat().st_size
                except OSError:
                    file_size = 0
                total_timeout = max(300.0, min(3600.0, (file_size / (256 * 1024)) + 300.0))
                upload_timeout = aiohttp.ClientTimeout(total=total_timeout, connect=30, sock_connect=30, sock_read=300)
                async with self.session.post(upload_url, data=data, timeout=upload_timeout) as response:
                    text = await response.text()
                    if response.status >= 400:
                        log.error(
                            "MAX upload failed media_type=%s file=%s status=%s response=%s",
                            media_type,
                            file_path,
                            response.status,
                            text[:2000],
                        )
                        raise MaxApiError(f"Upload failed: HTTP {response.status}: {text}")
                    result: dict[str, Any] = {}
                    if text.strip():
                        try:
                            parsed = json.loads(text)
                        except json.JSONDecodeError:
                            parsed = None
                        if isinstance(parsed, dict):
                            result = parsed
                    token = _upload_token(result) or _upload_token(create_result)
                    if token:
                        result["token"] = token
                    if not result:
                        result = dict(create_result)
        except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError) as exc:
            log.exception("MAX upload transport error media_type=%s file=%s", media_type, file_path)
            raise MaxApiError(f"Upload transport error: {exc}") from exc
        if media_type in {"audio", "video"}:
            result.setdefault("token", create_result.get("token"))
        return result

    async def send_media_attachment(
        self,
        *,
        chat_id: int,
        media_type: str,
        token: str,
        caption: str | None = None,
        max_attempts: int = 5,
        extra_attachments: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        attachments: list[dict[str, Any]] = [{"type": media_type, "payload": {"token": token}}]
        if extra_attachments:
            attachments.extend(extra_attachments)
        for attempt in range(1, max_attempts + 1):
            try:
                return await self.send_message(chat_id=chat_id, text=caption or "", attachments=attachments)
            except MaxApiError as exc:
                if not exc.is_attachment_not_ready or attempt >= max_attempts:
                    raise
                delay = min(5.0, 0.5 * attempt)
                log.warning(
                    "MAX attachment not ready media_type=%s token=%s chat_id=%s attempt=%s/%s delay=%.1fs",
                    media_type,
                    token,
                    chat_id,
                    attempt,
                    max_attempts,
                    delay,
                )
                await asyncio.sleep(delay)
        raise MaxApiError("MAX media send failed after retries")

    async def send_text_file(
        self,
        *,
        chat_id: int,
        filename: str,
        content: str,
        caption: str | None = None,
    ) -> dict[str, Any]:
        tmp_path: str | None = None
        cancel_event = threading.Event()
        suffix = Path(filename).suffix or ".txt"

        def _write_temp_file() -> str | None:
            if cancel_event.is_set():
                return None
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=suffix, delete=False) as tmp:
                created = tmp.name
                try:
                    if cancel_event.is_set():
                        return None
                    tmp.write(content)
                except BaseException:
                    tmp.close()
                    Path(created).unlink(missing_ok=True)
                    raise
            if cancel_event.is_set():
                Path(created).unlink(missing_ok=True)
                return None
            return created

        try:
            tmp_path = await asyncio.to_thread(_write_temp_file)
            if not tmp_path:
                raise asyncio.CancelledError()
            result = await self.upload_file("file", tmp_path)
            token = result.get("token") or result.get("fileId") or result.get("id")
            if not token:
                raise MaxApiError(f"MAX upload did not return file token: {result}")
            return await self.send_media_attachment(
                chat_id=chat_id,
                media_type="file",
                token=token,
                caption=caption or filename,
            )
        except BaseException:
            cancel_event.set()
            raise
        finally:
            if tmp_path:
                Path(tmp_path).unlink(missing_ok=True)

    async def download_attachment_url(
        self,
        url: str,
        *,
        max_bytes: int = 20 * 1024 * 1024,
        timeout_sec: float = 60.0,
    ) -> bytes:
        from urllib.parse import urlsplit

        if not isinstance(url, str) or not url.strip():
            raise MaxApiError("Invalid attachment download URL")
        parsed = urlsplit(url.strip())
        host = (parsed.hostname or "").lower()
        allowed_host = any(
            host == domain or host.endswith("." + domain)
            for domain in ("max.ru", "oneme.ru", "okcdn.ru")
        )
        if parsed.scheme != "https" or not allowed_host or parsed.username or parsed.password or parsed.port not in (None, 443):
            raise MaxApiError("Invalid attachment download URL")
        effective_timeout = max(float(timeout_sec), 1.0)
        effective_max_bytes = max(int(max_bytes), 1)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=effective_timeout), trust_env=False) as http:
            async with http.get(url.strip(), allow_redirects=False) as response:
                if response.status != 200:
                    raise MaxApiError(f"Attachment download failed: HTTP {response.status}", status=response.status)
                raw_cl = response.headers.get("Content-Length") if hasattr(response, "headers") else None
                if raw_cl is not None:
                    try:
                        declared_size = int(str(raw_cl).strip())
                    except (TypeError, ValueError):
                        declared_size = None
                    if declared_size is not None and declared_size > effective_max_bytes:
                        raise MaxAttachmentTooLargeError(
                            f"Attachment exceeds limit ({effective_max_bytes} bytes)",
                            status=413,
                        )
                content = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    content.extend(chunk)
                    if len(content) > effective_max_bytes:
                        raise MaxAttachmentTooLargeError(
                            f"Attachment exceeds limit ({effective_max_bytes} bytes)",
                            status=413,
                        )
                return bytes(content)

    async def download_attachment(
        self,
        token: str | None = None,
        url: str | None = None,
        *,
        max_bytes: int = 20 * 1024 * 1024,
        timeout_sec: float = 60.0,
    ) -> bytes:
        """Download a user-sent attachment via validated URL (preferred) or API token."""
        from urllib.parse import quote, urlsplit

        if url:
            try:
                return await self.download_attachment_url(
                    url,
                    max_bytes=max_bytes,
                    timeout_sec=timeout_sec,
                )
            except MaxAttachmentTooLargeError:
                raise
            except (MaxApiError, aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                safe_host = (urlsplit(str(url)).hostname or "unknown").lower()
                log.warning(
                    "MAX attachment direct download failed host=%s status=%s error=%s",
                    safe_host,
                    getattr(exc, "status", None),
                    type(exc).__name__,
                )
                if not token:
                    if isinstance(exc, MaxApiError):
                        raise
                    raise MaxApiError(f"Attachment download failed: {type(exc).__name__}") from exc

        if token:
            result = await self._request("GET", f"/uploads/{quote(str(token), safe='')}")
            download_url = result.get("url") or result.get("download_url") if isinstance(result, dict) else None
            if download_url:
                return await self.download_attachment_url(
                    str(download_url),
                    max_bytes=max_bytes,
                    timeout_sec=timeout_sec,
                )

        raise MaxApiError("Cannot resolve attachment download URL")
