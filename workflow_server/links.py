import asyncio
import base64
import io
import json
import threading
import time
from concurrent.futures import Future
from threading import Event
from typing import Any, Generator
from urllib.parse import urlsplit

import httpx2
import numpy as np
from fastmcp import Client, FastMCP
from fastmcp.client.client import CallToolResult
from fastmcp.client.transports import ClientTransport, SSETransport, StreamableHttpTransport
from imageio.v3 import imread

from .roles import Picture, ScopeError, Stopped

unsure = "; it may still have happened, so check the microscope before doing it again"


def content(got: CallToolResult) -> Any:
    value = got.structured_content
    if isinstance(value, dict) and set(value) == {"result"}:
        value = value["result"]
    if value is None:
        value = next((block.text for block in got.content if getattr(block, "text", None)), None)
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def refused(name: str, value: Any) -> Any:
    if isinstance(value, dict) and value.get("ok") is False:
        said = value.get("error") or value.get("problems") or value.get("problem") or json.dumps(value, default=str)[:300]
        raise ScopeError(f"{name} said it failed: {'; '.join(map(str, said)) if isinstance(said, list) else said}")
    return value


def shown(url: str) -> str:
    try:
        parts = urlsplit(url)
        parts.port
    except ValueError:
        return "an address that is not valid"
    return parts._replace(netloc=parts.hostname + (f":{parts.port}" if parts.port else "") if parts.hostname else parts.netloc, query="", fragment="").geturl()


def pictures(got: CallToolResult) -> list[np.ndarray]:
    found = []
    for block in got.content:
        if getattr(block, "type", "") == "image":
            shown = imread(io.BytesIO(base64.b64decode(block.data)))
            found.append(shown.view(Picture) if shown.dtype == np.uint8 else shown)
    return found


def refusal(name: str, got: CallToolResult) -> str:
    held = got.structured_content if isinstance(got.structured_content, dict) else {}
    if held.get("status") == "approval_required":
        return (f"{name} is held until a person approves it (request {held.get('request_id')}, open until {held.get('expires_at')}). "
                "A person approves it in the instrument's app or with approve_call on its operator endpoint; run this again after that")
    words = " ".join(block.text for block in got.content if getattr(block, "text", None))
    return f"{name}: {words or json.dumps(held) or 'the server gave no reason'}"


class Headers(httpx2.Auth):
    def __init__(self, token: str | None = None) -> None:
        self.token = token
        self.run: str | None = None

    def auth_flow(self, request: httpx2.Request) -> Generator[httpx2.Request, httpx2.Response, None]:
        if self.token:
            request.headers["Authorization"] = f"Bearer {self.token}"
        if self.run:
            request.headers["X-Asyncroscopy-Run"] = self.run
        yield request


class Link:
    lease_s = 60.0
    longest_wait_s = 600.0

    def __init__(self, url: str | ClientTransport | FastMCP,
 token: str | None = None, timeout: float = 60.0) -> None:
        self.url, self.timeout = url, timeout
        self.headers, self.renewing = Headers(token), None
        way = SSETransport if str(url).endswith("/sse") else StreamableHttpTransport
        self.client = Client(way(url, auth=self.headers) if isinstance(url, str) else url)
        self.loop = asyncio.new_event_loop()
        self.leave = asyncio.Event()
        self.thread = threading.Thread(target=self.loop.run_forever, name="mcp link", daemon=True)
        self.thread.start()
        ready = Future()
        self.session = asyncio.run_coroutine_threadsafe(self._hold(ready), self.loop)
        try:
            self._wait(ready, f"connecting to {url}", timeout)
            self.refresh()
            self.about = self.call("endpoint_info") if "endpoint_info" in self.offered else {}
            if not isinstance(self.about, dict):
                self.about = {}
        except BaseException:
            self.close()
            raise

    async def _hold(self, ready: Future) -> None:
        try:
            async with self.client:
                ready.set_result(None)
                await self.leave.wait()
        except Exception as problem:
            if not ready.done():
                ready.set_exception(problem)

    def _wait(self, future: Future, what: str, limit: float, doubt: str = "", stop: Event | None = None) -> Any:
        end = time.monotonic() + limit
        while True:
            try:
                return future.result(limit if stop is None else min(0.2, max(0.0, end - time.monotonic())))
            except TimeoutError:
                if future.done():
                    raise ScopeError(f"{what} gave no answer{doubt}") from None
                if stop is not None and stop.is_set():
                    future.cancel()
                    raise Stopped(f"the run was stopped during {what}{doubt}") from None
                if time.monotonic() >= end:
                    future.cancel()
                    raise ScopeError(f"{what} gave no answer within {limit:g} s{doubt}") from None
            except Exception as problem:
                raise ScopeError(f"{what} failed: {str(problem) or type(problem).__name__}{doubt}") from problem

    def refresh(self) -> None:
        listing = asyncio.run_coroutine_threadsafe(self.client.list_tools(), self.loop)
        self.offered = {tool.name: tool for tool in self._wait(listing, "listing the server's tools", self.timeout)}

    def alive(self) -> bool:
        if not self.thread.is_alive():
            return False
        try:
            asyncio.run_coroutine_threadsafe(self.client.ping(), self.loop).result(5)
            return True
        except Exception:
            return False

    def close(self) -> None:
        if self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.leave.set)
            try:
                self.session.result(10)
            except Exception:
                self.session.cancel()
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(10)
            self.loop.close()

    def ask(self, name: str, args: dict[str, Any] | None = None, acts: bool = False, limit: float | None = None, stop: Event | None = None) -> CallToolResult:
        if not self.thread.is_alive():
            raise ScopeError(f"the connection to {self.url} is closed")
        future = asyncio.run_coroutine_threadsafe(self.client.call_tool(name, args or {}, raise_on_error=False), self.loop)
        got = self._wait(future, name, limit or self.timeout, unsure if acts else "", stop)
        if got.is_error:
            raise ScopeError(refusal(name, got))
        return got

    def call(self, name: str, args: dict[str, Any] | None = None, acts: bool = False, seconds: float = 0.0) -> Any:
        return refused(name, content(self.ask(name, args, acts, self.timeout + seconds)))

    def take_turn(self, run_id: str, what: str, stop: Event) -> None:
        if "take_turn" not in self.offered:
            return
        self.headers.run = run_id
        asked = {"what": what, "lease_s": self.lease_s}
        end = time.monotonic() + self.longest_wait_s
        while (turn := self.call("take_turn", asked))["state"] != "held":
            if turn["state"] != "queued":
                raise ScopeError(f"the server ended this run's turn: {turn.get('reason', turn['state'])}")
            if time.monotonic() > end:
                raise ScopeError(f"another run still has the microscope after {self.longest_wait_s:g} s: {turn['ahead'][0]['what']}")
            if stop.wait(2):
                raise Stopped("the run was stopped while it waited for the microscope")
        self.renewing = asyncio.run_coroutine_threadsafe(self._renew(asked), self.loop)

    async def _renew(self, asked: dict[str, Any]) -> None:
        while True:
            await asyncio.sleep(self.lease_s / 4)
            try:
                await self.client.call_tool("take_turn", asked, raise_on_error=False)
            except Exception:
                continue

    def give_turn(self) -> None:

        if not self.headers.run:
            return
        if self.renewing:
            self.renewing.cancel()
            self.renewing = None
        try:
            self.call("give_turn")
        finally:
            self.headers.run = None
