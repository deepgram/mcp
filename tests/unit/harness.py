"""Run the real proxy against a stand-in for Deepgram's remote server.

Nothing from the MCP SDK is mocked here. The only things replaced are the HTTP
connection to the remote server (served in memory by ``FakeRemote``) and, for
stdio, the process's own stdin and stdout. Everything between them is the code
that runs in production, so a change in the SDK that breaks the proxy breaks
these tests too.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from typing import Any
from unittest.mock import patch

import anyio
import mcp.types as types
import uvicorn
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import MCPError
from mcp.shared.memory import create_client_server_memory_streams
from pydantic import ConfigDict, TypeAdapter

from deepgram_mcp.proxy import run_proxy

# Fail instead of hanging the test run if a server never answers.
TIMEOUT = 20.0

# Shaped like the real remote's only tool, search_deepgram_knowledge_sources,
# which declares an output schema. A client rejects the result of such a tool
# when its structured content is missing.
SEARCH_TOOL = types.Tool(
    name="search_docs",
    description="Search Deepgram's documentation.",
    input_schema={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_url": {"type": "string"},
                        "content": {"type": "string"},
                    },
                },
            }
        },
    },
)
FAILING_TOOL = types.Tool(
    name="always_fails",
    description="Returns a tool error.",
    input_schema={"type": "object"},
)
REJECTED_TOOL = types.Tool(
    name="always_rejected",
    description="Answers with a protocol error.",
    input_schema={"type": "object"},
)


class FakeRemote:
    """An in-memory MCP server standing in for api.dx.deepgram.com/kapa/mcp."""

    def __init__(self) -> None:
        self.tools = [SEARCH_TOOL, FAILING_TOOL, REJECTED_TOOL]
        self.connections: list[dict[str, Any]] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.list_tools_requests = 0

    async def _list_tools(self, ctx: Any, params: Any) -> types.ListToolsResult:
        self.list_tools_requests += 1
        return types.ListToolsResult(tools=self.tools)

    async def _call_tool(
        self, ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        arguments = params.arguments or {}
        self.calls.append((params.name, arguments))
        if params.name == REJECTED_TOOL.name:
            raise MCPError(code=-32000, message="remote rejected the call")
        if params.name == FAILING_TOOL.name:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="remote tool error")],
                is_error=True,
            )
        text = f"results for {arguments['query']}"
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            structured_content={
                "results": [{"source_url": "https://example.test", "content": text}]
            },
        )

    @asynccontextmanager
    async def connect(
        self, url: str, *, http_client: Any = None, **_: Any
    ) -> AsyncIterator[tuple[Any, Any]]:
        """Replacement for ``mcp.client.streamable_http.streamable_http_client``."""
        self.connections.append({"url": url, "headers": dict(http_client.headers)})
        server: Server[Any] = Server(
            "fake-remote",
            version="1.0.0",
            on_list_tools=self._list_tools,
            on_call_tool=self._call_tool,
        )
        async with (
            create_client_server_memory_streams() as (client, (srv_read, srv_write)),
            anyio.create_task_group() as tg,
        ):
            tg.start_soon(
                server.run, srv_read, srv_write, server.create_initialization_options()
            )
            try:
                yield client
            finally:
                tg.cancel_scope.cancel()


async def handshake(session: ClientSession, era: str) -> None:
    """Open the session the way a client of the given protocol era does.

    ``legacy`` is the ``initialize`` handshake of revisions up to 2025-11-25.
    ``modern`` is ``server/discover`` from revision 2026-07-28, the revision
    the Skills extension is specified against.
    """
    if era == "legacy":
        await session.initialize()
    else:
        await session.discover()


@asynccontextmanager
async def proxy_over_stdio(
    remote: FakeRemote, *, era: str = "legacy", api_key: str = "test-key"
) -> AsyncIterator[ClientSession]:
    """Run the proxy on stdio and yield a client session connected to it."""
    async with create_client_server_memory_streams() as (client, server_streams):

        @asynccontextmanager
        async def stdio_server() -> AsyncIterator[tuple[Any, Any]]:
            yield server_streams

        with (
            patch("mcp.client.streamable_http.streamable_http_client", remote.connect),
            patch("mcp.server.stdio.stdio_server", stdio_server),
            anyio.fail_after(TIMEOUT),
        ):
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    partial(
                        run_proxy,
                        transport="stdio",
                        host="127.0.0.1",
                        port=0,
                        api_key=api_key,
                        base_url="https://remote.invalid",
                        debug=False,
                    )
                )
                async with ClientSession(*client) as session:
                    await handshake(session, era)
                    yield session
                tg.cancel_scope.cancel()


@asynccontextmanager
async def proxy_over_sse(
    remote: FakeRemote, *, era: str = "legacy", api_key: str = "test-key"
) -> AsyncIterator[ClientSession]:
    """Run the proxy's SSE server on a loopback port and yield a client session.

    This starts the real uvicorn server, because an SSE response cannot be
    streamed through an in-process ASGI transport. It binds port 0 on
    127.0.0.1 and reads back the port the OS assigned.
    """
    servers: list[uvicorn.Server] = []

    class RecordingServer(uvicorn.Server):
        def __init__(self, config: uvicorn.Config) -> None:
            super().__init__(config)
            servers.append(self)

    with (
        patch("mcp.client.streamable_http.streamable_http_client", remote.connect),
        patch("uvicorn.Server", RecordingServer),
        anyio.fail_after(TIMEOUT),
    ):
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                partial(
                    run_proxy,
                    transport="sse",
                    host="127.0.0.1",
                    port=0,
                    api_key=api_key,
                    base_url="https://remote.invalid",
                    debug=False,
                )
            )
            while not (servers and servers[0].started):
                await anyio.sleep(0.01)
            port = servers[0].servers[0].sockets[0].getsockname()[1]
            try:
                async with (
                    sse_client(f"http://127.0.0.1:{port}/sse") as (read, write),
                    ClientSession(read, write) as session,
                ):
                    await handshake(session, era)
                    yield session
            finally:
                servers[0].should_exit = True


class _AnyParams(types.RequestParams):
    model_config = ConfigDict(extra="allow")


_RAW_RESULT: TypeAdapter[dict[str, Any]] = TypeAdapter(dict[str, Any])


async def request(session: ClientSession, method: str, **params: Any) -> dict[str, Any]:
    """Send any request and return its result as the JSON object on the wire.

    The typed client methods parse results into models, which hides whether a
    field was really sent. This is also the only way to call a method the SDK
    has no client support for, such as ``skills/list``.
    """
    return await session.send_request(
        types.Request(method=method, params=_AnyParams(**params)), _RAW_RESULT
    )
