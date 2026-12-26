"""Offline unit tests for OpenAICompatibleLLMClient and ScriptedLLMClient."""

import json

import httpx
import pytest

from app.core.config import Settings
from app.services.llm_client import (
    LLMClientError,
    LLMResponse,
    LLMToolCall,
    OpenAICompatibleLLMClient,
    ScriptedLLMClient,
)


def test_agent_and_llm_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config exposes LLM and agent limits with safe defaults."""
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/twiggy_genie")
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/twiggy_genie_test")
    monkeypatch.setenv("JWT_SECRET_KEY", "valid-jwt")
    monkeypatch.setenv("EVAL_API_SECRET", "valid-eval")

    s = Settings(_env_file=None)
    assert s.AGENT_MAX_TOOL_ROUNDS == 6
    assert s.AGENT_HISTORY_LIMIT == 20
    assert s.LLM_BASE_URL == "http://localhost:11434/v1"
    assert s.LLM_MODEL == "qwen2.5:3b"
    assert s.LLM_TIMEOUT_SECONDS == 180.0

    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="LLM_TIMEOUT_SECONDS"):
        Settings(_env_file=None)

    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45.5")
    s_custom = Settings(_env_file=None)
    assert s_custom.LLM_TIMEOUT_SECONDS == 45.5


@pytest.mark.asyncio
async def test_openai_compatible_text_and_tool_call_normalization() -> None:
    """Normalizes both JSON-string and dict tool arguments and omits empty API key."""
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "test-model"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "search_restaurants",
                                        "arguments": '{"city": "Bengaluru"}',
                                    },
                                },
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "view_cart",
                                        "arguments": {},
                                    },
                                },
                            ],
                        },
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = OpenAICompatibleLLMClient(
            base_url="http://localhost:11434/v1",
            model="test-model",
            api_key="",
            http_client=hc,
        )
        res = await client.complete(
            messages=[{"role": "user", "content": "find food"}],
            tools=[{"type": "function", "function": {"name": "view_cart", "parameters": {}}}],
        )

    assert seen_auth == [None]
    assert res.content is None
    assert res.finish_reason == "tool_calls"
    assert res.tool_calls[0] == LLMToolCall(
        id="call_abc", name="search_restaurants", arguments={"city": "Bengaluru"}
    )
    assert res.tool_calls[1].name == "view_cart"
    assert res.tool_calls[1].arguments == {}
    assert res.tool_calls[1].id.startswith("call_") and len(res.tool_calls[1].id) > 5


@pytest.mark.asyncio
async def test_missing_tool_call_ids_are_unique_across_responses() -> None:
    """Fallback tool-call IDs never collide across separate LLM responses."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"id": "", "function": {"name": "view_cart", "arguments": {}}},
                                {"function": {"name": "search_restaurants", "arguments": {}}},
                            ]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
        client = OpenAICompatibleLLMClient(
            base_url="http://localhost:11434/v1", model="m", http_client=hc
        )
        r1 = await client.complete(messages=[{"role": "user", "content": "1"}])
        r2 = await client.complete(messages=[{"role": "user", "content": "2"}])

    ids = [tc.id for tc in (*r1.tool_calls, *r2.tool_calls)]
    assert all(isinstance(i, str) and i.startswith("call_") for i in ids)
    assert len(set(ids)) == 4


@pytest.mark.asyncio
async def test_openai_compatible_error_handling_and_secret_safety() -> None:
    """Handles 429, 401, timeouts, and malformed JSON without leaking API keys."""
    secret_key = "sk-super-secret-do-not-leak"

    # 1. Rate limit 429 -> retryable=True
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(429, text="slow down"))
    ) as hc:
        c = OpenAICompatibleLLMClient(
            base_url="https://api.example.com/v1",
            model="m",
            api_key=secret_key,
            http_client=hc,
        )
        with pytest.raises(LLMClientError) as exc:
            await c.complete(messages=[{"role": "user", "content": "hi"}])
        assert exc.value.status_code == 429
        assert exc.value.retryable is True
        assert secret_key not in str(exc.value)

    # 2. 401 -> retryable=False, no secret leaked
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(401, text=secret_key))
    ) as hc:
        c = OpenAICompatibleLLMClient(
            base_url="https://api.example.com/v1",
            model="m",
            api_key=secret_key,
            http_client=hc,
        )
        with pytest.raises(LLMClientError) as exc:
            await c.complete(messages=[{"role": "user", "content": "hi"}])
        assert exc.value.status_code == 401
        assert exc.value.retryable is False
        assert secret_key not in str(exc.value)

    # 3. Timeout -> retryable=True
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=req)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as hc:
        c = OpenAICompatibleLLMClient(
            base_url="https://api.example.com/v1", model="m", http_client=hc
        )
        with pytest.raises(LLMClientError) as exc:
            await c.complete(messages=[{"role": "user", "content": "hi"}])
        assert exc.value.retryable is True

    # 4. Malformed tool arguments -> LLMClientError
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "tool_calls": [
                                    {"id": "1", "function": {"name": "get_menu", "arguments": "{bad"}}
                                ]
                            }
                        }
                    ]
                },
            )
        )
    ) as hc:
        c = OpenAICompatibleLLMClient(
            base_url="https://api.example.com/v1", model="m", http_client=hc
        )
        with pytest.raises(LLMClientError, match="Malformed JSON arguments"):
            await c.complete(messages=[{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
async def test_scripted_llm_client_replays_and_records() -> None:
    """ScriptedLLMClient returns deterministic steps and records calls."""
    scripted = ScriptedLLMClient(
        [
            LLMResponse(
                tool_calls=[LLMToolCall(id="c1", name="view_cart", arguments={})]
            ),
            LLMResponse(content="Your cart is empty."),
        ]
    )
    r1 = await scripted.complete(messages=[{"role": "user", "content": "cart?"}])
    r2 = await scripted.complete(messages=[{"role": "user", "content": "cart?"}])
    assert r1.tool_calls[0].name == "view_cart"
    assert r2.content == "Your cart is empty."
    assert len(scripted.recorded_calls) == 2

    with pytest.raises(AssertionError):
        await scripted.complete(messages=[])


@pytest.mark.asyncio
async def test_openai_compatible_uses_180s_read_and_10s_connect_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Internal AsyncClient uses configured read timeout and bounded connect timeout."""
    captured_timeouts: list[httpx.Timeout] = []

    class FakeAsyncClient:
        def __init__(self, *, timeout: httpx.Timeout, **kwargs: object) -> None:
            captured_timeouts.append(timeout)

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(self, *args: object, **kwargs: object) -> httpx.Response:
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]},
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    client = OpenAICompatibleLLMClient(
        base_url="http://localhost:11434/v1",
        model="llama3.2:latest",
    )
    assert client.timeout_seconds == 180.0
    resp = await client.complete(messages=[{"role": "user", "content": "hi"}])
    assert resp.content == "OK"
    assert len(captured_timeouts) == 1
    assert captured_timeouts[0].read == 180.0
    assert captured_timeouts[0].connect == 10.0


@pytest.mark.asyncio
async def test_openai_compatible_preserves_dict_extra_content_and_ignores_invalid() -> None:
    """Gemini extra_content dicts are preserved while absent or non-dict values become None."""
    payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_gem_1",
                            "type": "function",
                            "function": {
                                "name": "search_restaurants",
                                "arguments": '{"city": "Hyderabad"}',
                            },
                            "extra_content": {"google": {"thought_signature": "sig_123"}},
                        },
                        {
                            "id": "call_oll_1",
                            "type": "function",
                            "function": {"name": "view_cart", "arguments": "{}"},
                        },
                        {
                            "id": "call_bad_1",
                            "type": "function",
                            "function": {"name": "view_cart", "arguments": "{}"},
                            "extra_content": "not-a-dict",
                        },
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ]
    }
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=payload))
    async with httpx.AsyncClient(transport=transport) as hc:
        client = OpenAICompatibleLLMClient(
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            model="gemini-3.5-flash-lite",
            api_key="synthetic-key",
            http_client=hc,
        )
        resp = await client.complete(messages=[{"role": "user", "content": "hi"}])

    assert len(resp.tool_calls) == 3
    assert resp.tool_calls[0].extra_content == {"google": {"thought_signature": "sig_123"}}
    assert resp.tool_calls[1].extra_content is None
    assert resp.tool_calls[2].extra_content is None
