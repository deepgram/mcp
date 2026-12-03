"""Core MCP proxy logic — connects to Deepgram's remote MCP server and exposes tools locally.

Three parts, composed by ``run_proxy``:

- the remote: a session with Deepgram's remote MCP server, opened by
  ``_connect_remote``;
- the local server: ``build_server`` turns a remote session into a server that
  proxies the remote's tools and serves the bundled skills;
- a transport: stdio or SSE, each a function that runs a given server.
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from .models import TransportType

if TYPE_CHECKING:
    from mcp.client.session import ClientSession
    from mcp.server.lowlevel import Server
    from starlette.applications import Starlette
    from starlette.types import ASGIApp, Receive, Scope, Send

    from .skills import SkillCatalog

DEFAULT_BASE_URL = "https://api.dx.deepgram.com"

# Timeouts for the connection to the remote server, in seconds. These are the
# MCP SDK's own defaults; httpx2's 5 second default is too short for a response
# stream the remote holds open while a tool runs.
REMOTE_TIMEOUT = 30.0
REMOTE_READ_TIMEOUT = 300.0


def package_version() -> str:
    """The installed deepgram-mcp version, reported to clients as serverInfo.version."""
    try:
        return version("deepgram-mcp")
    except PackageNotFoundError:  # running from a source tree that was never installed
        return "0.0.0"


async def run_proxy(
    *,
    transport: str,
    host: str,
    port: int,
    api_key: str,
    base_url: str,
    debug: bool,
) -> None:
    """Connect to remote Deepgram MCP server and expose tools locally.

    Raises:
        ValueError: ``transport`` is not a ``TransportType``. Raised before
            anything is connected.
    """
    serve = _runner_for(transport, host=host, port=port)
    async with _connect_remote(
        base_url=base_url, api_key=api_key, debug=debug
    ) as remote:
        await serve(await build_server(remote, debug=debug))


@asynccontextmanager
async def _connect_remote(
    *, base_url: str, api_key: str, debug: bool = False
) -> AsyncIterator[ClientSession]:
    """Open a session with Deepgram's remote MCP server, ready for requests."""
    import httpx2
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    mcp_url = f"{base_url.rstrip('/')}/kapa/mcp"
    headers = {"Authorization": f"Token {api_key}"}

    if debug:
        print(f"[DEBUG] Connecting to {mcp_url}", file=sys.stderr)

    async with (
        httpx2.AsyncClient(
            headers=headers,
            timeout=httpx2.Timeout(REMOTE_TIMEOUT, read=REMOTE_READ_TIMEOUT),
        ) as http_client,
        streamable_http_client(url=mcp_url, http_client=http_client) as (
            read_stream,
            write_stream,
        ),
        ClientSession(read_stream, write_stream) as remote,
    ):
        await remote.initialize()
        yield remote


async def build_server(
    remote: ClientSession,
    *,
    load_skills: Callable[[], SkillCatalog] | None = None,
    debug: bool = False,
) -> Server[Any]:
    """Build the local server: the remote's tools, plus the skills.

    Args:
        remote: A session with the remote server that has completed its
            handshake. Its tool list is fetched once, here; tool calls are
            forwarded to it for as long as the returned server runs, so it
            must stay open that long.
        load_skills: Returns the skills to serve. Defaults to the skills
            bundled with this package. The skills are an addition: if this
            raises, a warning is printed and the server serves the tools
            alone, so that a packaging fault never takes the tools down.
        debug: Print the tool and skill names to stderr.
    """
    import mcp.types as types
    from mcp.server.lowlevel import Server

    from . import skills

    # Discover remote tools
    tools_result = await remote.list_tools()
    remote_tools: list[types.Tool] = tools_result.tools

    if debug:
        names = [t.name for t in remote_tools]
        print(f"[DEBUG] Remote tools: {names}", file=sys.stderr)

    async def handle_list_tools(
        ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=remote_tools)

    async def handle_call_tool(
        ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        # The remote's result is returned unchanged. Dropping its
        # structuredContent breaks every tool that declares an outputSchema,
        # and dropping isError turns the remote's tool errors into successes.
        # A call the remote rejects outright is reported as a tool error
        # rather than a protocol error, as it was on MCP SDK 1.x.
        try:
            return await remote.call_tool(params.name, params.arguments or {})
        except Exception as exc:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(exc))],
                is_error=True,
            )

    # Create local server that proxies everything to the remote
    local: Server[Any] = Server(
        "deepgram-mcp",
        version=package_version(),
        title="Deepgram MCP",
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
    )

    try:
        catalog = (load_skills or skills.SkillCatalog.bundled)()
        skills.attach(local, catalog)
    except Exception as exc:
        print(f"Warning: not serving skills: {exc}", file=sys.stderr)
    else:
        if debug:
            names = [skill.frontmatter["name"] for skill in catalog.skills]
            print(f"[DEBUG] Skills: {names}", file=sys.stderr)

    return local


def _runner_for(
    transport: str, *, host: str, port: int
) -> Callable[[Server[Any]], Awaitable[None]]:
    """Return the function that runs a server on the named transport."""
    runners: dict[TransportType, Callable[[Server[Any]], Awaitable[None]]] = {
        TransportType.STDIO: _serve_stdio,
        TransportType.SSE: partial(_serve_sse, host=host, port=port),
    }
    # ValueError for a name that is not a transport.
    return runners[TransportType(transport)]


async def _serve_stdio(server: Server[Any]) -> None:
    """Run ``server`` on this process's stdin and stdout."""
    import mcp.server.stdio

    async with mcp.server.stdio.stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


async def _serve_sse(server: Server[Any], *, host: str, port: int) -> None:
    """Run ``server`` over SSE on ``host`` and ``port``."""
    import uvicorn

    config = uvicorn.Config(sse_app(server), host=host, port=port, log_level="warning")
    await uvicorn.Server(config).serve()


class _RawAsgiEndpoint:
    """Adapts an ASGI callable so that Starlette's ``Route`` serves it as one.

    ``Route`` wraps plain functions and bound methods as ``request -> response``
    handlers. The two SSE endpoints need the raw ASGI triple instead, and
    ``Route`` only passes that through to an endpoint that is neither.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._app(scope, receive, send)


def sse_app(server: Server[Any]) -> Starlette:
    """Return the ASGI app that serves ``server`` over SSE.

    ``GET /sse`` opens a connection and ``POST /messages`` carries the client's
    messages. Each connection runs the server on its own pair of streams.

    The app has no authentication, so it answers this machine only. A request
    whose ``Host`` header is not a loopback name gets 421, and one whose
    ``Origin`` header is not a loopback origin gets 403.
    """
    from mcp.server.sse import SseServerTransport
    from mcp.server.transport_security import (
        TransportSecurityMiddleware,
        TransportSecuritySettings,
    )
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.routing import Route

    # A web page can point a host name of its own at 127.0.0.1 (DNS rebinding)
    # and so reach a local server from the browser. Its requests still carry
    # that host name and the page's origin, and are refused by them.
    local = ["127.0.0.1", "localhost", "[::1]"]
    this_machine_only = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[f"{name}:*" for name in local],
        allowed_origins=[f"http://{name}:*" for name in local],
    )
    sse = SseServerTransport("/messages", security_settings=this_machine_only)
    security = TransportSecurityMiddleware(this_machine_only)
    init_options = server.create_initialization_options()

    async def handle_sse(scope: Scope, receive: Receive, send: Send) -> None:
        # connect_sse makes the same check, but it answers a refused request
        # and then raises, which the HTTP server logs as a crash. Refuse here.
        refusal = await security.validate_request(Request(scope, receive))
        if refusal is not None:
            await refusal(scope, receive, send)
            return
        async with sse.connect_sse(scope, receive, send) as (read, write):
            await server.run(read, write, init_options)

    return Starlette(
        routes=[
            Route("/sse", endpoint=_RawAsgiEndpoint(handle_sse), methods=["GET"]),
            Route(
                "/messages",
                endpoint=_RawAsgiEndpoint(sse.handle_post_message),
                methods=["POST"],
            ),
        ]
    )
