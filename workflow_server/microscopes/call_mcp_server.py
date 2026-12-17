"""Link, one connection to an MCP server, for code that is not async. Its event loop runs in a thread of its own."""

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

from ..core.roles import Picture, ScopeError, Stopped

unsure = "; it may still have happened, so check the microscope before doing it again"


def content(got: CallToolResult) -> Any:
    """The value of a tool's reply: its structured content, or its text read as JSON when it is JSON."""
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
    """Raise when a tool's reply says it failed: ok false, or nothing but an error, as pyTEMlib replies without MCP's error flag."""
    if isinstance(value, dict) and (value.get("ok") is False or set(value) == {"error"}):
        said = (
            value.get("error")
            or value.get("problems")
            or value.get("problem")
            or json.dumps(value, default=str)[:300]
        )
        if isinstance(said, dict):
            said = said.get("message") or json.dumps(said, default=str)[:300]
        raise ScopeError(
            f"{name} said it failed: {'; '.join(map(str, said)) if isinstance(said, list) else said}"
        )
    return value


def shown(url: str) -> str:
    """url without its login, query and fragment, safe to show in a message."""
    try:
        parts = urlsplit(url)
        parts.port
    except ValueError:
        return "an address that is not valid"
    return parts._replace(
        netloc=parts.hostname + (f":{parts.port}" if parts.port else "") if parts.hostname else parts.netloc,
        query="",
        fragment="",
    ).geturl()


def pictures(got: CallToolResult) -> list[np.ndarray]:
    """The images in a tool's reply. An 8-bit image becomes a Picture."""
    found = []
    for block in got.content:
        if getattr(block, "type", "") == "image":
            shown = imread(io.BytesIO(base64.b64decode(block.data)))
            found.append(shown.view(Picture) if shown.dtype == np.uint8 else shown)
    return found


def refusal(name: str, got: CallToolResult) -> str:
    """The message for a tool call that failed, or that waits for a person to approve it."""
    held = got.structured_content if isinstance(got.structured_content, dict) else {}
    if held.get("status") == "approval_required":
        return (
            f"{name} is held until a person approves it (request {held.get('request_id')}, open until {held.get('expires_at')}). "
            "A person approves it in the instrument's app or with approve_call on its operator endpoint; run this again after that"
        )
    words = " ".join(block.text for block in got.content if getattr(block, "text", None))
    return f"{name}: {words or json.dumps(held) or 'the server gave no reason'}"


def unreachable(problem: BaseException) -> bool:
    """True when the connection itself failed, rather than the server answering with an error."""
    seen: BaseException | None = problem
    while seen is not None:
        if isinstance(seen, (ConnectionError, httpx2.ConnectError)):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


class Headers(httpx2.Auth):
    """The headers of every request: the token, and the run that holds the microscope's turn."""

    def __init__(self, token: str | None = None) -> None:
        """Send token, when there is one, with every request."""
        self.token = token
        self.run: str | None = None

    def auth_flow(self, request: httpx2.Request) -> Generator[httpx2.Request, httpx2.Response, None]:
        """Add the token and the run id to a request."""
        if self.token:
            request.headers["Authorization"] = f"Bearer {self.token}"
        if self.run:
            request.headers["X-Asyncroscopy-Run"] = self.run
        yield request


class Link:
    """One connection to an MCP server, which code that is not async can call."""

    lease_s = 60.0
    longest_wait_s = 600.0

    def __init__(
        self, url: str | ClientTransport | FastMCP, token: str | None = None, timeout: float = 60.0
    ) -> None:
        """Connect, read the server's tools and its endpoint_info. Raises ScopeError when the server does not answer."""
        self.url, self.timeout = url, timeout
        self.headers, self.renewing = Headers(token), None
        if not isinstance(url, str):
            self.clients = [Client(url)]
        else:  # a server that rejects streamable HTTP, such as an SSE server at /mcp, is tried again over SSE
            ways = [SSETransport] if url.endswith("/sse") else [StreamableHttpTransport, SSETransport]
            self.clients = [Client(way(url, auth=self.headers)) for way in ways]
        self.client = self.clients[0]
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
        """Keep the session open until close. Try SSE after streamable HTTP fails, unless nothing listens."""
        first: Exception | None = None
        for client in self.clients:
            try:
                async with client:
                    self.client = client
                    ready.set_result(None)
                    await self.leave.wait()
                return
            except Exception as problem:
                if ready.done():
                    return
                first = first or problem
                if unreachable(problem):
                    break  # nothing listens there, so SSE will not answer either
        ready.set_exception(first)

    def _wait(
        self, future: Future, what: str, limit: float, doubt: str = "", stop: Event | None = None
    ) -> Any:
        """The result of future, after at most limit seconds. doubt is added to each error; stop ends the wait early."""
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
                raise ScopeError(
                    f"{what} failed: {str(problem) or type(problem).__name__}{doubt}"
                ) from problem

    def refresh(self) -> None:
        """Read the server's tools again."""
        listing = asyncio.run_coroutine_threadsafe(self.client.list_tools(), self.loop)
        self.offered = {
            tool.name: tool for tool in self._wait(listing, "listing the server's tools", self.timeout)
        }

    def alive(self) -> bool:
        """Whether the server still answers with the tools this link read. Ping is not used: FastMCP 4 servers do
        not know it, and the client reports a 404 as the same "method not found"."""
        if not self.thread.is_alive():
            return False
        try:
            listing = asyncio.run_coroutine_threadsafe(self.client.list_tools(), self.loop).result(5)
        except Exception:
            return False
        return {tool.name: tool for tool in listing} == self.offered

    def close(self) -> None:
        """Close the session and end the link's thread."""
        if self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.leave.set)
            try:
                self.session.result(10)
            except Exception:
                self.session.cancel()
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(10)
            self.loop.close()

    def ask(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        acts: bool = False,
        limit: float | None = None,
        stop: Event | None = None,
    ) -> CallToolResult:
        """Call a tool and return its whole reply. Raises ScopeError when the call fails."""
        if not self.thread.is_alive():
            raise ScopeError(f"the connection to {self.url} is closed")
        future = asyncio.run_coroutine_threadsafe(
            self.client.call_tool(name, args or {}, raise_on_error=False), self.loop
        )
        got = self._wait(future, name, limit or self.timeout, unsure if acts else "", stop)
        if got.is_error:
            raise ScopeError(refusal(name, got))
        return got

    def call(
        self, name: str, args: dict[str, Any] | None = None, acts: bool = False, seconds: float = 0.0
    ) -> Any:
        """Call a tool and return its value. seconds is how much longer than usual it may take."""
        return refused(name, content(self.ask(name, args, acts, self.timeout + seconds)))

    def take_turn(self, run_id: str, what: str, stop: Event) -> None:
        """Wait for the microscope's turn for this run, then keep renewing its lease."""
        if "take_turn" not in self.offered:
            return
        self.headers.run = run_id
        asked = {"what": what, "lease_s": self.lease_s}
        end = time.monotonic() + self.longest_wait_s
        while (turn := self.call("take_turn", asked))["state"] != "held":
            if turn["state"] != "queued":
                raise ScopeError(f"the server ended this run's turn: {turn.get('reason', turn['state'])}")
            if time.monotonic() > end:
                raise ScopeError(
                    f"another run still has the microscope after {self.longest_wait_s:g} s: {turn['ahead'][0]['what']}"
                )
            if stop.wait(2):
                raise Stopped("the run was stopped while it waited for the microscope")
        self.renewing = asyncio.run_coroutine_threadsafe(self._renew(asked), self.loop)

    async def _renew(self, asked: dict[str, Any]) -> None:
        """Renew the turn's lease until it is cancelled."""
        while True:
            await asyncio.sleep(self.lease_s / 4)
            try:
                await self.client.call_tool("take_turn", asked, raise_on_error=False)
            except Exception:
                continue

    def give_turn(self) -> None:
        """Give the microscope's turn back, and stop renewing its lease."""
        if not self.headers.run:
            return
        if self.renewing:
            self.renewing.cancel()
            self.renewing = None
        try:
            self.call("give_turn")
        finally:
            self.headers.run = None
