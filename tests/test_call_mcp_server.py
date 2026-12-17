import socket
import threading
import time

import anyio
import pytest
from fastmcp import FastMCP

from workflow_server.core.roles import ScopeError
from workflow_server.microscopes.call_mcp_server import Link, refused


def test_an_sse_server_at_mcp_is_reached_over_sse():
    """pyTEMlib serves SSE at /mcp, so the link falls back from streamable HTTP to SSE."""
    server = FastMCP("sse_only")

    @server.tool()
    def thickness(ratio: float) -> float:
        return ratio * 2

    with socket.create_server(("127.0.0.1", 0)) as plug:
        port = plug.getsockname()[1]
    serve = server.run_http_async(
        transport="sse", host="127.0.0.1", port=port, path="/mcp", show_banner=False
    )
    threading.Thread(daemon=True, target=lambda: anyio.run(lambda: serve)).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    link = Link(f"http://127.0.0.1:{port}/mcp", timeout=20)
    try:
        assert "thickness" in link.offered
        assert link.call("thickness", {"ratio": 0.2}) == 0.4
    finally:
        link.close()


def test_a_closed_port_fails_once_and_names_the_address():
    with socket.create_server(("127.0.0.1", 0)) as plug:
        port = plug.getsockname()[1]
    started = time.monotonic()
    with pytest.raises(ScopeError, match=f"connecting to http://127.0.0.1:{port}/mcp failed"):
        Link(f"http://127.0.0.1:{port}/mcp", timeout=20)
    assert time.monotonic() - started < 4.0  # not tried again over SSE


def test_a_reply_that_holds_only_an_error_is_a_failure():
    with pytest.raises(ScopeError, match="eds_identify_elements said it failed: ValueError: no peaks"):
        refused(
            "eds_identify_elements", {"error": {"code": "analysis_failed", "message": "ValueError: no peaks"}}
        )
    with pytest.raises(ScopeError, match="said it failed: busy"):
        refused("tool", {"ok": False, "error": "busy"})
    assert refused("tool", {"error_ev": 3.0, "peaks": []}) == {"error_ev": 3.0, "peaks": []}


def test_a_server_whose_tools_changed_is_not_alive():
    server = FastMCP("grows")

    @server.tool()
    def one() -> str:
        return "1"

    link = Link(server, timeout=20)
    try:
        assert link.alive()  # without ping, which FastMCP 4 servers do not know

        @server.tool()
        def two() -> str:
            return "2"

        assert not link.alive()
    finally:
        link.close()
