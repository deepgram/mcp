"""Run the real proxy against a stand-in for Deepgram's remote server.

Nothing is mocked or patched here. ``FakeRemote`` is a real MCP server that
stands where Deepgram's remote server would be, and the proxy is reached the
way a client reaches it:

- ``proxy_in_memory`` hands the proxy a session with the fake remote and runs
  the server it builds on in-memory streams. Most tests use it: it is fast and
  runs everything except the wire formats.
- ``proxy_over_sse`` serves the same server over SSE on a loopback port.
- ``sse_http_client`` sends single HTTP requests to that SSE app, for the
  requests it refuses.
- ``proxy_process_over_stdio`` and ``proxy_process_over_sse`` start the
  installed program as a real process, which connects to the fake remote over
  real HTTP. A few tests use them to cover what the others skip: the command
  line, the connection to the remote, and each transport end to end.
"""

from __future__ import annotations

import socket
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx2
import mcp.types as types
import uvicorn
from mcp.client.session import ClientSession
from mcp.client.sse import sse_client
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import MCPError
from mcp.shared.memory import create_client_server_memory_streams
from pydantic import ConfigDict, TypeAdapter
from sse_starlette.sse import AppStatus

from deepgram_mcp.proxy import build_server, sse_app

# Fail instead of hanging the test run if a server never answers.
TIMEOUT = 20.0
# Starting a Python process and importing the MCP SDK can take seconds on CI.
PROCESS_TIMEOUT = 60.0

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
    """An MCP server standing in for api.dx.deepgram.com/kapa/mcp.

    ``session`` reaches it in memory and ``serve_http`` over real HTTP. Either
    way it records what it was asked.
    """

    def __init__(self) -> None:
        self.tools = [SEARCH_TOOL, FAILING_TOOL, REJECTED_TOOL]
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.list_tools_requests = 0
        # One entry per HTTP request received through ``serve_http``.
        self.http_requests: list[dict[str, str | None]] = []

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

    def _server(self) -> Server[Any]:
        return Server(
            "fake-remote",
            version="1.0.0",
            on_list_tools=self._list_tools,
            on_call_tool=self._call_tool,
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ClientSession]:
        """Yield a session with this remote, as the proxy holds one in production."""
        async with _client_of(self._server()) as session:
            await session.initialize()
            yield session

    @asynccontextmanager
    async def serve_http(self) -> AsyncIterator[str]:
        """Serve this remote over HTTP on a loopback port and yield its base URL.

        The MCP endpoint is at ``/kapa/mcp`` under that URL, where the real
        remote has it.
        """
        app = self._server().streamable_http_app(streamable_http_path="/kapa/mcp")

        async def recording(scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] == "http":
                headers = {
                    name.decode("latin-1"): value.decode("latin-1")
                    for name, value in scope["headers"]
                }
                self.http_requests.append(
                    {
                        "path": scope["path"],
                        "authorization": headers.get("authorization"),
                    }
                )
            await app(scope, receive, send)

        async with _listening(recording) as port:
            yield f"http://127.0.0.1:{port}"


@asynccontextmanager
async def _client_of(server: Server[Any]) -> AsyncIterator[ClientSession]:
    """Run ``server`` on in-memory streams and yield a client session for it.

    The session has not opened the connection yet: the caller chooses how.
    """
    async with (
        create_client_server_memory_streams() as (client, (srv_read, srv_write)),
        anyio.create_task_group() as tg,
    ):
        tg.start_soon(
            server.run, srv_read, srv_write, server.create_initialization_options()
        )
        try:
            async with ClientSession(*client) as session:
                yield session
        finally:
            tg.cancel_scope.cancel()


@asynccontextmanager
async def _listening(app: Any) -> AsyncIterator[int]:
    """Serve an ASGI app on a loopback port the OS picks, and yield the port."""
    # sse-starlette, which the MCP SDK streams its responses with, keeps one
    # flag for the whole process that says a server is shutting down. It sets
    # the flag when it sees a uvicorn server stop and never clears it, and from
    # then on every streamed response in the process ends at once. A program
    # runs one server and then exits, so that is fine there. These tests run
    # many servers in one process: clear the flag, or a server stopped by an
    # earlier test breaks this one. Whether an earlier test sets it depends on
    # timing, so without this line the failures come and go.
    AppStatus.should_exit = False
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        log_level="warning",
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(config)
    async with anyio.create_task_group() as tg:
        tg.start_soon(server.serve)
        try:
            while not server.started:
                await anyio.sleep(0.01)
            yield server.servers[0].sockets[0].getsockname()[1]
        finally:
            server.should_exit = True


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
async def proxy_in_memory(
    remote: FakeRemote, *, era: str = "legacy", **options: Any
) -> AsyncIterator[ClientSession]:
    """Yield a client session connected to the proxy's server, all in memory.

    ``options`` are passed to ``build_server``.
    """
    with anyio.fail_after(TIMEOUT):
        async with remote.session() as remote_session:
            server = await build_server(remote_session, **options)
            async with _client_of(server) as session:
                await handshake(session, era)
                yield session


@asynccontextmanager
async def proxy_over_sse(
    remote: FakeRemote, *, era: str = "legacy"
) -> AsyncIterator[ClientSession]:
    """Yield a client session connected to the proxy's server over SSE.

    This runs a real HTTP server, because an SSE response cannot be streamed
    through an in-process ASGI transport.
    """
    with anyio.fail_after(TIMEOUT):
        async with remote.session() as remote_session:
            server = await build_server(remote_session)
            async with (
                _listening(sse_app(server)) as port,
                sse_client(f"http://127.0.0.1:{port}/sse") as (read, write),
                ClientSession(read, write) as session,
            ):
                await handshake(session, era)
                yield session


def _program(base_url: str, api_key: str, *arguments: str) -> list[str]:
    """The command line that starts the installed program."""
    return [
        sys.executable,
        "-m",
        "deepgram_mcp",
        "--base-url",
        base_url,
        "--api-key",
        api_key,
        *arguments,
    ]


@asynccontextmanager
async def sse_http_client(remote: FakeRemote) -> AsyncIterator[httpx2.AsyncClient]:
    """Yield an HTTP client that calls the proxy's SSE app in this process.

    Use it for requests the app answers at once, such as the ones it refuses.
    An SSE response cannot be streamed this way: see ``proxy_over_sse``.
    """
    with anyio.fail_after(TIMEOUT):
        async with remote.session() as remote_session:
            server = await build_server(remote_session)
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=sse_app(server)),
                base_url="http://127.0.0.1:8000",
            ) as client:
                yield client


@asynccontextmanager
async def proxy_process_over_stdio(
    base_url: str, *arguments: str, api_key: str = "test-key", stderr: Path
) -> AsyncIterator[ClientSession]:
    """Start the program on stdio and yield a client session on its pipes.

    What the process prints to stderr is written to the file ``stderr``.
    """
    command = _program(base_url, api_key, *arguments)
    parameters = StdioServerParameters(command=command[0], args=command[1:])
    with anyio.fail_after(PROCESS_TIMEOUT), stderr.open("w") as errlog:
        async with (
            stdio_client(parameters, errlog=errlog) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session


@asynccontextmanager
async def proxy_process_over_sse(
    base_url: str,
    *,
    host: str = "127.0.0.1",
    api_key: str = "test-key",
    stderr: Path,
) -> AsyncIterator[ClientSession]:
    """Start the program with ``--transport sse`` and yield a client session.

    The program is told to listen on ``host``, an IPv4 or IPv6 address, and on
    a port that was free a moment before the process starts.
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family) as probe:
        probe.bind((host, 0))
        port = probe.getsockname()[1]
    url = f"http://[{host}]:{port}/sse" if ":" in host else f"http://{host}:{port}/sse"
    command = _program(
        base_url, api_key, "--transport", "sse", "--host", host, "--port", str(port)
    )
    with anyio.fail_after(PROCESS_TIMEOUT), stderr.open("w") as errlog:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=errlog, stderr=errlog
        )
        try:
            while True:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"The program exited with {process.returncode}: "
                        f"{stderr.read_text()}"
                    )
                try:
                    stream = await anyio.connect_tcp(host, port)
                except OSError:
                    await anyio.sleep(0.05)
                else:
                    await stream.aclose()
                    break
            async with (
                sse_client(url) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                yield session
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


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
