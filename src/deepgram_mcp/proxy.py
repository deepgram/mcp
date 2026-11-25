"""Core MCP proxy logic — connects to Deepgram's remote MCP server and exposes tools locally."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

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
    """Connect to remote Deepgram MCP server and expose tools locally."""
    import httpx2
    import mcp.server.stdio
    import mcp.types as types
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.server.lowlevel import Server

    from . import skills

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

        # Serve the skills bundled with this package next to the proxied tools.
        # They are an addition: if they cannot be loaded, say so and carry on,
        # so that a packaging fault never takes the tools down with it.
        try:
            catalog = skills.SkillCatalog.bundled()
            skills.attach(local, catalog)
        except Exception as exc:
            print(f"Warning: not serving skills: {exc}", file=sys.stderr)
        else:
            if debug:
                names = [skill.frontmatter["name"] for skill in catalog.skills]
                print(f"[DEBUG] Skills: {names}", file=sys.stderr)

        init_options = local.create_initialization_options()

        if transport == "stdio":
            async with mcp.server.stdio.stdio_server() as (srv_r, srv_w):
                await local.run(srv_r, srv_w, init_options)
        elif transport == "sse":
            await _run_sse_server(local, init_options, host, port)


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


async def _run_sse_server(
    server: Any,
    init_options: Any,
    host: str,
    port: int,
) -> None:
    """Run local MCP server with SSE transport."""
    import uvicorn
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.routing import Route

    sse = SseServerTransport("/messages")

    async def handle_sse(scope: Scope, receive: Receive, send: Send) -> None:
        async with sse.connect_sse(scope, receive, send) as (read, write):
            await server.run(read, write, init_options)

    app = Starlette(
        routes=[
            Route("/sse", endpoint=_RawAsgiEndpoint(handle_sse), methods=["GET"]),
            Route(
                "/messages",
                endpoint=_RawAsgiEndpoint(sse.handle_post_message),
                methods=["POST"],
            ),
        ]
    )

    config = uvicorn.Config(app, host=host, port=port, log_level="warning")
    srv = uvicorn.Server(config)
    await srv.serve()
