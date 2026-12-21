"""Async HTTP client for the Memoria REST API, used by the MCP server."""

from typing import Any
from urllib.parse import quote

import httpx

PREFIX = "/api/v1/memories"
TRANSCRIPTS = "/api/v1/transcripts"


class MemoriaAPIError(Exception):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class MemoriaClient:
    def __init__(self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(base_url=self.base_url, transport=transport, timeout=timeout)

    async def create(self, **payload: Any) -> dict[str, Any]:
        return await self._request("POST", PREFIX, json=payload)

    async def search(self, **body: Any) -> dict[str, Any]:
        return await self._request("POST", f"{PREFIX}/search", json=body)

    async def context(self, **body: Any) -> dict[str, Any]:
        return await self._request("POST", f"{PREFIX}/context", json=body)

    async def supersede(self, memory_id: str, **payload: Any) -> dict[str, Any]:
        return await self._request("POST", f"{PREFIX}/{memory_id}/supersede", json=payload)

    async def archive(self, memory_id: str, expected_version: int | None = None) -> dict[str, Any]:
        params = {"expected_version": expected_version} if expected_version is not None else None
        return await self._request("DELETE", f"{PREFIX}/{memory_id}", params=params)

    async def get(self, memory_id: str) -> dict[str, Any]:
        return await self._request("GET", f"{PREFIX}/{memory_id}")

    async def list(self, **params: Any) -> dict[str, Any]:
        return await self._request("GET", PREFIX, params=_params(params))

    async def update(self, memory_id: str, **payload: Any) -> dict[str, Any]:
        return await self._request("PATCH", f"{PREFIX}/{memory_id}", json=payload)

    async def verify(self, memory_id: str, **payload: Any) -> dict[str, Any]:
        return await self._request("POST", f"{PREFIX}/{memory_id}/verify", json=payload)

    async def core(self, repository_id: str | None = None, token_budget: int | None = None) -> dict[str, Any]:
        params = _params({"repository_id": repository_id, "token_budget": token_budget})
        return await self._request("GET", f"{PREFIX}/core", params=params)

    async def refresh_core(self, **body: Any) -> dict[str, Any]:
        return await self._request("POST", f"{PREFIX}/core/refresh", json=body)

    async def conflicts(self, **body: Any) -> dict[str, Any]:
        return await self._request("POST", f"{PREFIX}/conflicts", json=body)

    async def consolidate(self, **body: Any) -> dict[str, Any]:
        return await self._request("POST", f"{PREFIX}/consolidate", json=body)

    async def append_transcript(self, **body: Any) -> dict[str, Any]:
        return await self._request("POST", f"{TRANSCRIPTS}/events", json=body)

    async def transcript_sessions(self, **params: Any) -> dict[str, Any]:
        return await self._request("GET", f"{TRANSCRIPTS}/sessions", params=_params(params))

    async def transcript(self, session_id: str) -> dict[str, Any]:
        return await self._request("GET", f"{TRANSCRIPTS}/sessions/{quote(session_id, safe='/')}")

    async def search_transcripts(self, **body: Any) -> dict[str, Any]:
        return await self._request("POST", f"{TRANSCRIPTS}/search", json=body)

    async def history(self, memory_id: str) -> dict[str, Any]:
        return await self._request("GET", f"{PREFIX}/{memory_id}/history")

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = await self._http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise MemoriaAPIError(f"Cannot reach the Memoria API at {self.base_url}: {exc}") from exc
        if response.status_code >= 400:
            raise MemoriaAPIError(_error_detail(response), response.status_code)
        return response.json()


def _params(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if v is not None}


def _error_detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in detail)
    return f"Memoria API error {response.status_code}: {detail}"
