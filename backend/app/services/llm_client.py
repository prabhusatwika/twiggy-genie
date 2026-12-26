"""Provider-independent OpenAI-compatible ChatCompletions client & test double."""

import json
import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMToolCall:
    """Normalized tool invocation returned by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized assistant response from an LLM."""

    content: str | None = None
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    finish_reason: str | None = None


class LLMClientError(Exception):
    """Safe error raised on LLM transport, HTTP, or response-schema failures."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class LLMClient(Protocol):
    """Protocol for async ChatCompletions clients."""

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


def _parse_tool_arguments(raw_args: Any, tool_name: str) -> dict[str, Any]:
    """Normalize tool arguments from JSON string or dict into a dict."""
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            raise LLMClientError(
                f"Malformed JSON arguments for tool '{tool_name}'."
            ) from exc
        if not isinstance(parsed, dict):
            raise LLMClientError(
                f"Tool '{tool_name}' arguments must decode to a JSON object."
            )
        return parsed
    raise LLMClientError(f"Unsupported argument type for tool '{tool_name}'.")


class OpenAICompatibleLLMClient:
    """Async ChatCompletions client compatible with Ollama, Groq, Gemini, OpenAI, etc."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 180.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key.strip()
        self.timeout_seconds = timeout_seconds
        self._external_client = http_client

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key and "CHANGE_ME" not in self.api_key.upper():
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _parse_response(self, data: Any) -> LLMResponse:
        if not isinstance(data, dict):
            raise LLMClientError("LLM response body must be a JSON object.")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMClientError("LLM response missing non-empty 'choices' list.")

        first = choices[0]
        if not isinstance(first, dict):
            raise LLMClientError("LLM choice entry must be an object.")
        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMClientError("LLM choice missing 'message' object.")

        raw_content = message.get("content")
        content = str(raw_content) if raw_content is not None else None

        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise LLMClientError("LLM 'tool_calls' must be a list.")

        normalized_calls: list[LLMToolCall] = []
        for idx, tc in enumerate(raw_calls):
            if not isinstance(tc, dict):
                raise LLMClientError("LLM tool_call entry must be an object.")
            fn = tc.get("function")
            if not isinstance(fn, dict) or not fn.get("name"):
                raise LLMClientError("LLM tool_call missing 'function.name'.")
            tool_name = str(fn["name"])
            raw_id = tc.get("id")
            call_id = (
                str(raw_id).strip()
                if raw_id is not None and str(raw_id).strip()
                else f"call_{uuid.uuid4().hex[:12]}"
            )
            args = _parse_tool_arguments(fn.get("arguments"), tool_name)
            raw_extra = tc.get("extra_content")
            extra_content = raw_extra if isinstance(raw_extra, dict) else None
            normalized_calls.append(
                LLMToolCall(
                    id=call_id,
                    name=tool_name,
                    arguments=args,
                    extra_content=extra_content,
                )
            )

        finish_reason = first.get("finish_reason")
        return LLMResponse(
            content=content,
            tool_calls=normalized_calls,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
        )

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Send an async ChatCompletions request and normalize the response."""
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            if self._external_client is not None:
                resp = await self._external_client.post(
                    url, headers=self._build_headers(), json=payload
                )
            else:
                timeout = httpx.Timeout(
                    self.timeout_seconds,
                    connect=min(10.0, self.timeout_seconds),
                )
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(
                        url, headers=self._build_headers(), json=payload
                    )
        except httpx.TimeoutException as exc:
            logger.warning("LLM request timed out for model=%s", self.model)
            raise LLMClientError("LLM request timed out.", retryable=True) from exc
        except httpx.RequestError as exc:
            logger.warning("LLM network error for model=%s", self.model)
            raise LLMClientError("LLM network communication error.", retryable=True) from exc

        if resp.status_code == 429:
            raise LLMClientError(
                "LLM rate limit exceeded.", status_code=429, retryable=True
            )
        if resp.status_code >= 500:
            raise LLMClientError(
                f"LLM provider server error ({resp.status_code}).",
                status_code=resp.status_code,
                retryable=True,
            )
        if resp.status_code >= 400:
            raise LLMClientError(
                f"LLM provider rejected request ({resp.status_code}).",
                status_code=resp.status_code,
                retryable=False,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMClientError("LLM returned invalid JSON.") from exc

        return self._parse_response(data)


ScriptStep = LLMResponse | Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], LLMResponse]


class ScriptedLLMClient:
    """Deterministic test double returning scripted LLMResponses in order."""

    def __init__(self, steps: Sequence[ScriptStep]) -> None:
        self._steps = list(steps)
        self._cursor = 0
        self.recorded_calls: list[dict[str, Any]] = []

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.recorded_calls.append(
            {"messages": list(messages), "tools": list(tools) if tools else None}
        )
        if self._cursor >= len(self._steps):
            raise AssertionError("ScriptedLLMClient ran out of scripted responses.")
        step = self._steps[self._cursor]
        self._cursor += 1
        if callable(step):
            return step(messages, tools)
        return step
