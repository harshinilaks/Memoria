"""Async HTTP client for the Memoria REST API, used by the MCP server."""

from typing import Any

import httpx

PREFIX = "/api/v1/memories"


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

    async def archive(self, memory_id: str) -> dict[str, Any]:
        return await self._request("DELETE", f"{PREFIX}/{memory_id}")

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


def _error_detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in detail)
    return f"Memoria API error {response.status_code}: {detail}"
