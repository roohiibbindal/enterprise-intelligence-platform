"""Small HTTP client for the API, used by the Streamlit app.

The UI never imports models: it calls the API, so it starts instantly and uses almost no
memory. Every failure becomes :class:`APIError` with a message a user can act on.
"""

from __future__ import annotations

from typing import Any

import httpx


class APIError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class APIClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        timeout: float = 30,
        llm_timeout: float = 330,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"X-API-Key": api_key} if api_key else {}
        self.llm_timeout = llm_timeout
        self._http = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout, connect=3),
            transport=transport,
            trust_env=False,  # the API is local: never send it through a system proxy
        )

    def _call(self, method: str, path: str, timeout: float | None = None, **kwargs) -> Any:
        try:
            response = self._http.request(
                method, path, timeout=timeout or httpx.USE_CLIENT_DEFAULT, **kwargs
            )
        except httpx.ConnectError as exc:
            raise APIError(
                f"Cannot reach the API at {self.base_url}. Start it in another window: "
                "python scripts\\run_api.py"
            ) from exc
        except httpx.TimeoutException as exc:
            raise APIError(
                "The API took too long to answer. LLM requests can take minutes on a slow "
                "laptop; close other programs and try again."
            ) from exc
        if response.status_code >= 400:
            try:
                body = response.json()
                detail = body.get("detail") or body.get("error") or response.text
            except ValueError:
                detail = response.text
            raise APIError(f"{detail}", response.status_code)
        return response.json()

    # --- service ------------------------------------------------------------------------
    def health(self) -> dict:
        return self._call("GET", "/health")

    def ready(self, check_llm: bool = True) -> dict:
        return self._call("GET", "/ready", params={"check_llm": str(check_llm).lower()}, timeout=60)

    def models(self) -> dict:
        return self._call("GET", "/v1/models", timeout=60)

    def monitoring(self) -> dict:
        return self._call("GET", "/v1/monitoring", timeout=60)

    # --- models -------------------------------------------------------------------------
    def risk(self, record: dict, explain: bool = True) -> dict:
        return self._call("POST", "/v1/risk", json={**record, "explain": explain}, timeout=120)

    def route(self, narrative: str, top_k: int = 3) -> dict:
        return self._call(
            "POST", "/v1/route", json={"narrative": narrative, "top_k": top_k}, timeout=120
        )

    def entities(self, narrative: str) -> dict:
        return self._call("POST", "/v1/entities", json={"narrative": narrative}, timeout=120)

    # --- documents ----------------------------------------------------------------------
    def search(self, question: str, k: int | None = None) -> dict:
        return self._call("POST", "/v1/search", json={"question": question, "k": k}, timeout=180)

    def ask(self, question: str) -> dict:
        return self._call("POST", "/v1/ask", json={"question": question}, timeout=self.llm_timeout)

    def brief(
        self,
        narrative: str,
        product: str | None = None,
        issue: str | None = None,
        company: str | None = None,
    ) -> dict:
        body = {"narrative": narrative, "product": product, "issue": issue, "company": company}
        return self._call("POST", "/v1/brief", json=body, timeout=self.llm_timeout)

    def documents(self) -> dict:
        return self._call("GET", "/v1/documents", timeout=60)

    def upload(self, filename: str, content: bytes) -> dict:
        try:
            return self._call(
                "POST", "/v1/documents", files={"file": (filename, content)}, timeout=900
            )
        except APIError as exc:
            if exc.status == 422:  # the API explains why a file could not be indexed
                return {"filename": filename, "status": "failed", "error": str(exc)}
            raise

    def delete(self, doc_id: str) -> dict:
        return self._call("DELETE", f"/v1/documents/{doc_id}")
