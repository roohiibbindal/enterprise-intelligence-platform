"""LLM clients against fake HTTP servers (httpx.MockTransport): no Ollama needed."""

from __future__ import annotations

import json

import httpx
import pytest

from eip.config import LLMConfig, Settings
from eip.exceptions import LLMUnavailableError
from eip.llm.client import OllamaClient, OpenAICompatibleClient, make_chat_client

OPTIONS = LLMConfig()


def ollama(handler) -> OllamaClient:
    return OllamaClient(
        "http://ollama:11434/", "qwen3.5:2b", OPTIONS, transport=httpx.MockTransport(handler)
    )


def test_ollama_chat_sends_options_and_parses_reply():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "message": {"content": "  Ten business days [1].  "},
                "prompt_eval_count": 900,
                "eval_count": 20,
                "eval_duration": 2_000_000_000,
            },
        )

    result = ollama(handler).chat([{"role": "user", "content": "q"}])
    assert result.text == "Ten business days [1]."
    assert result.prompt_tokens == 900 and result.tokens_per_second == 10.0
    assert seen["think"] is False and seen["stream"] is False
    assert seen["options"] == {"temperature": 0.0, "seed": 7, "num_predict": 350, "num_ctx": 4096}


def test_ollama_check_reports_missing_model():
    def handler(request):
        return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})

    with pytest.raises(LLMUnavailableError, match="ollama pull qwen3.5:2b"):
        ollama(handler).check()


def test_ollama_check_passes_when_model_present():
    def handler(request):
        return httpx.Response(200, json={"models": [{"name": "qwen3.5:2b"}]})

    ollama(handler).check()


def test_ollama_not_running():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailableError, match="Start the Ollama app"):
        ollama(handler).chat([{"role": "user", "content": "q"}])


def test_ollama_error_status_is_explained():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'qwen3.5:2b' not found"})

    with pytest.raises(LLMUnavailableError, match="not found. Run: ollama pull"):
        ollama(handler).chat([{"role": "user", "content": "q"}])


def test_ollama_crash_suggests_memory_fix():
    def handler(request):
        return httpx.Response(500, json={"error": "error while running the model: unexpected EOF"})

    with pytest.raises(LLMUnavailableError, match="LLAMA_ARG_CACHE_RAM=0"):
        ollama(handler).chat([{"role": "user", "content": "q"}])


def test_ollama_timeout_message():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMUnavailableError, match="LLM_TIMEOUT_SECONDS"):
        ollama(handler).chat([{"role": "user", "content": "q"}])


def test_openai_compatible_client():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Answer [2]"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 3},
            },
        )

    client = OpenAICompatibleClient(
        "https://api.example.com",
        "some-model",
        OPTIONS,
        "sk-test",
        transport=httpx.MockTransport(handler),
    )
    result = client.chat([{"role": "user", "content": "q"}])
    assert result.text == "Answer [2]" and result.completion_tokens == 3
    assert seen["auth"] == "Bearer sk-test"
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["body"]["max_tokens"] == 350


def test_openai_compatible_error():
    def handler(request):
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    client = OpenAICompatibleClient(
        "https://api.example.com/v1", "m", OPTIONS, "bad", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LLMUnavailableError, match="401: invalid key"):
        client.chat([{"role": "user", "content": "q"}])


def test_factory(monkeypatch):
    assert make_chat_client(Settings(llm_provider="none"), OPTIONS) is None
    assert isinstance(make_chat_client(Settings(llm_provider="ollama"), OPTIONS), OllamaClient)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        Settings(llm_provider="openai_compatible", llm_api_key="")
    key = Settings(llm_provider="openai_compatible", llm_api_key="sk-x")
    assert "sk-x" not in repr(key)  # secret never printed
    assert isinstance(make_chat_client(key, OPTIONS), OpenAICompatibleClient)
