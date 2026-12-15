"""Gemini access with timeouts, bounded retries and safe errors."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from config import Settings
from errors import AppError

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
MAX_BACKOFF_SECONDS = 30.0
log = logging.getLogger("docmind.llm")

Content = str | list[str | dict[str, Any]]


class ChatModel(Protocol):
    def invoke(self, input: list[BaseMessage]) -> Any: ...


class LLMError(AppError):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        fatal: bool = False,
        outage: bool = False,
    ) -> None:
        super().__init__(status_code, message)
        self.fatal = fatal  # True when further calls cannot succeed either.
        self.outage = outage  # True when the service, not this input, is failing.


def _causes(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def status_of(exc: BaseException) -> int | None:
    for item in _causes(exc):
        for attribute in ("status_code", "code"):
            value = getattr(item, attribute, None)
            if isinstance(value, int) and 100 <= value <= 599:
                return value
    return None


def _is_timeout(exc: BaseException) -> bool:
    return any(
        isinstance(item, (TimeoutError, httpx.TimeoutException)) for item in _causes(exc)
    )


def _is_network(exc: BaseException) -> bool:
    return any(
        isinstance(item, (ConnectionError, httpx.TransportError)) for item in _causes(exc)
    )


def response_text(result: Any) -> str:
    """Keep only text blocks; thinking blocks and signatures are dropped."""
    content = getattr(result, "content", result)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type", "text") == "text")
        )
    return ""


def build_model(settings: Settings) -> ChatModel | None:
    if not settings.gemini_api_key:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key,
        timeout=settings.llm_timeout_seconds,
        max_retries=1,  # One SDK attempt; retries are handled here. 0 means "default".
    )


class LLMClient:
    def __init__(
        self,
        model: ChatModel | None,
        settings: Settings,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._attempts = settings.llm_max_attempts
        self._base = settings.llm_retry_base_seconds
        self._slots = threading.BoundedSemaphore(settings.llm_max_concurrency)
        self._queue_timeout = settings.llm_timeout_seconds
        self._sleep = sleep

    @property
    def available(self) -> bool:
        return self._model is not None

    def require(self) -> ChatModel:
        if self._model is None:
            raise LLMError(503, "Gemini is not configured. Set GEMINI_API_KEY.", fatal=True)
        return self._model

    def generate(self, system: str, content: Content) -> str:
        model = self.require()
        messages = [SystemMessage(content=system), HumanMessage(content=content)]
        for attempt in range(1, self._attempts + 1):
            if not self._slots.acquire(timeout=self._queue_timeout):
                raise LLMError(429, "The server is busy. Try again shortly.")
            try:
                result = model.invoke(messages)
                metadata = getattr(result, "response_metadata", {}) or {}
                reason = str(metadata.get("finish_reason", "")).upper()
                text = response_text(result).strip()
            except Exception as exc:
                status, timeout = status_of(exc), _is_timeout(exc)
                log.warning(
                    "Gemini call failed (attempt %d/%d, type=%s, status=%s)",
                    attempt,
                    self._attempts,
                    type(exc).__name__,
                    status,
                )
                retryable = status in RETRYABLE_STATUS or timeout or _is_network(exc)
                if not retryable or attempt == self._attempts:
                    raise self._translate(status, timeout, retryable) from exc
            else:
                if reason.endswith("MAX_TOKENS") or len(text) > 100_000:
                    raise LLMError(
                        502, "Gemini cut the response short. Try a narrower question."
                    )
                if not text:
                    raise LLMError(502, "The language model returned an empty response.")
                return text
            finally:
                self._slots.release()
            delay = min(self._base * 2 ** (attempt - 1), MAX_BACKOFF_SECONDS)
            self._sleep(delay * random.uniform(0.8, 1.2))
        raise AssertionError("unreachable: llm_max_attempts is at least 1")

    @staticmethod
    def _translate(status: int | None, timeout: bool, outage: bool) -> LLMError:
        if status == 429:
            return LLMError(
                429, "Gemini rate limit or quota reached. Try again later.", outage=True
            )
        if timeout or status in (408, 504):
            return LLMError(504, "Gemini did not respond in time.", outage=True)
        if status in (401, 403, 404):
            return LLMError(
                502,
                "Gemini rejected the server configuration (API key or model).",
                fatal=True,
            )
        return LLMError(502, "The language model request failed.", outage=outage)
