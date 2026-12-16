"""Shared test helpers for mocking Anthropic AsyncMessages.stream alongside AsyncMessages.create."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import Any, Callable
from unittest.mock import AsyncMock, MagicMock, patch


class _FakeAsyncMessageStream:
    def __init__(self, handler: Callable[..., Any], kwargs: dict[str, Any]) -> None:
        self._handler = handler
        self._kwargs = kwargs
        self._message: Any = None

    async def __aenter__(self) -> "_FakeAsyncMessageStream":
        result = self._handler(**self._kwargs)
        if hasattr(result, "__await__"):
            result = await result
        self._message = result
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def get_final_message(self) -> Any:
        return self._message


def make_stream_callable(handler: Callable[..., Any]) -> Callable[..., _FakeAsyncMessageStream]:
    """Wrap an async `messages.create`-style callable into a sync `messages.stream` context-manager factory."""

    def _stream(*_args: Any, **kwargs: Any) -> _FakeAsyncMessageStream:
        if "stream" in kwargs:
            raise TypeError("AsyncMessages.stream() got an unexpected keyword argument 'stream'")
        return _FakeAsyncMessageStream(handler, kwargs)

    return _stream


def attach_anthropic_stream(mock_client: Any) -> MagicMock:
    """Attach `mock_client.messages.stream` delegating to `mock_client.messages.create`."""
    stream_mock = MagicMock(side_effect=make_stream_callable(mock_client.messages.create))
    mock_client.messages.stream = stream_mock
    return stream_mock


@contextmanager
def patch_anthropic_messages(
    *,
    side_effect: Any = None,
    return_value: Any = None,
):
    """Patch both `AsyncMessages.create` and `AsyncMessages.stream`, returning the `create` AsyncMock."""
    mock_create = AsyncMock()
    if side_effect is not None:
        mock_create.side_effect = side_effect
    elif return_value is not None:
        mock_create.return_value = return_value
    with ExitStack() as stack:
        stack.enter_context(patch("anthropic.resources.messages.AsyncMessages.create", mock_create))
        stack.enter_context(
            patch(
                "anthropic.resources.messages.AsyncMessages.stream",
                new=MagicMock(side_effect=make_stream_callable(mock_create)),
            )
        )
        yield mock_create
