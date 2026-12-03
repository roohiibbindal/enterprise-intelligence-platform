"""Chat clients for the LLM providers, behind one small interface.

* ``ollama``            - local models through Ollama's native ``/api/chat`` (default, free)
* ``openai_compatible`` - any server that speaks OpenAI's ``/v1/chat/completions``
* ``none``              - no LLM; callers fall back to showing the retrieved passages

Every network or provider problem becomes :class:`LLMUnavailableError` with a message
that says how to fix it, so scripts and the API can report it instead of crashing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from eip.config import LLMConfig, Settings
from eip.exceptions import LLMUnavailableError


@dataclass(frozen=True)
class ChatResult:
    text: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float
    # Time spent generating the answer only (Ollama reports it). Excludes model loading and
    # reading the prompt, so tokens_per_second is the real generation speed.
    generation_seconds: float | None = None

    @property
    def tokens_per_second(self) -> float | None:
        seconds = self.generation_seconds or self.seconds
        if not self.completion_tokens or seconds <= 0:
            return None
        return round(self.completion_tokens / seconds, 1)


class ChatClient(Protocol):
    model: str

    def chat(self, messages: list[dict[str, str]]) -> ChatResult: ...

    def check(self) -> None: ...


class OllamaClient:
    """Ollama's native API (it exposes ``think`` and ``keep_alive``; the OpenAI one does not)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        options: LLMConfig,
        timeout: float = 300,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url, self.model, self.options = base_url.rstrip("/"), model, options
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=5),
            transport=transport,
            trust_env=False,  # Ollama is local: never route it through a system proxy
        )

    def _not_running(self, exc: Exception) -> LLMUnavailableError:
        return LLMUnavailableError(
            f"Cannot reach Ollama at {self.base_url} ({type(exc).__name__}). Start the Ollama "
            "app (or run 'ollama serve') and try again."
        )

    def check(self) -> None:
        """Raise LLMUnavailableError unless Ollama is running and the model is pulled."""
        try:
            response = self._http.get("/api/tags")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise self._not_running(exc) from exc
        names = {m.get("name") for m in response.json().get("models", [])}
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in names:
            raise LLMUnavailableError(
                f"Model '{self.model}' is not downloaded. Run: ollama pull {self.model}"
            )

    def chat(self, messages: list[dict[str, str]]) -> ChatResult:
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.options.think,
            "keep_alive": self.options.keep_alive,
            "options": {
                "temperature": self.options.temperature,
                "seed": self.options.seed,
                "num_predict": self.options.max_tokens,
                "num_ctx": self.options.context_tokens,
            },
        }
        start = time.perf_counter()
        try:
            response = self._http.post("/api/chat", json=body)
        except httpx.TimeoutException as exc:
            raise LLMUnavailableError(
                f"Ollama did not answer within {self._http.timeout.read:.0f} s. The first call "
                "loads the model and is slowest; raise LLM_TIMEOUT_SECONDS in .env if needed."
            ) from exc
        except httpx.HTTPError as exc:
            raise self._not_running(exc) from exc
        if response.status_code != 200:
            detail = _error_detail(response)
            if response.status_code == 404:
                detail += f". Run: ollama pull {self.model}"
            elif "EOF" in detail or "out of memory" in detail.lower():
                detail += (
                    ". The model process stopped, usually because the computer ran out of "
                    "memory. Set LLAMA_ARG_CACHE_RAM=0 and restart Ollama (see "
                    "docs/milestone_08_rag_llm.md), or use a smaller model"
                )
            raise LLMUnavailableError(f"Ollama error {response.status_code}: {detail}")
        data = response.json()
        return ChatResult(
            text=data.get("message", {}).get("content", "").strip(),
            model=self.model,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            seconds=round(time.perf_counter() - start, 2),
            generation_seconds=(
                round(data["eval_duration"] / 1e9, 2) if data.get("eval_duration") else None
            ),
        )


class OpenAICompatibleClient:
    """Any OpenAI-style chat-completions server (LM Studio, vLLM, hosted APIs)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        options: LLMConfig,
        api_key: str,
        timeout: float = 300,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model, self.options = model, options
        root = base_url.rstrip("/")
        self.base_url = root if root.endswith("/v1") else f"{root}/v1"
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=10),
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    def check(self) -> None:
        try:
            self._http.get("/models").raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMUnavailableError(
                f"LLM API at {self.base_url} returned {exc.response.status_code}: "
                f"{_error_detail(exc.response)}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"Cannot reach LLM API at {self.base_url}: {exc}") from exc

    def chat(self, messages: list[dict[str, str]]) -> ChatResult:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.options.temperature,
            "seed": self.options.seed,
            "max_tokens": self.options.max_tokens,
        }
        start = time.perf_counter()
        try:
            response = self._http.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"LLM API request failed: {exc}") from exc
        if response.status_code != 200:
            raise LLMUnavailableError(
                f"LLM API error {response.status_code}: {_error_detail(response)}"
            )
        data = response.json()
        usage = data.get("usage") or {}
        return ChatResult(
            text=(data["choices"][0]["message"].get("content") or "").strip(),
            model=self.model,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            seconds=round(time.perf_counter() - start, 2),
        )


def _error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:200]
    error = payload.get("error", payload)
    return str(error.get("message", error) if isinstance(error, dict) else error)[:200]


def make_chat_client(settings: Settings, options: LLMConfig) -> ChatClient | None:
    """Client for the provider in ``.env``; ``None`` when LLM_PROVIDER=none."""
    if settings.llm_provider == "none":
        return None
    if settings.llm_provider == "ollama":
        return OllamaClient(
            settings.llm_base_url, settings.llm_model, options, settings.llm_timeout_seconds
        )
    return OpenAICompatibleClient(
        settings.llm_base_url,
        settings.llm_model,
        options,
        settings.llm_api_key.get_secret_value(),
        settings.llm_timeout_seconds,
    )
