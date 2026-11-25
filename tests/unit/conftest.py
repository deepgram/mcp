"""Shared fixtures for deepgram-mcp tests."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture
def mock_tool() -> MagicMock:
    """A minimal fake MCP tool."""
    tool = MagicMock()
    tool.name = "ask_deepgram"
    return tool


@pytest.fixture
def mock_remote(mock_tool: MagicMock) -> AsyncMock:
    """Mock remote MCP ClientSession."""
    remote = AsyncMock()
    remote.initialize = AsyncMock()
    remote.list_tools = AsyncMock(return_value=MagicMock(tools=[mock_tool]))
    remote.call_tool = AsyncMock(
        return_value=MagicMock(content=[MagicMock(text="result")])
    )
    return remote


@pytest.fixture
def mock_local_server() -> MagicMock:
    """Mock local MCP Server that acts as a passthrough proxy."""
    server = MagicMock()
    server.create_initialization_options.return_value = MagicMock()
    server.run = AsyncMock()
    return server


@pytest.fixture
def mcp_stack(mock_remote: AsyncMock, mock_local_server: MagicMock) -> dict[str, Any]:
    """
    Patch the entire MCP library stack used inside run_proxy().

    Because all MCP imports are deferred (inside the function body), we patch
    the source module attributes rather than names in deepgram_mcp.proxy.
    """
    from unittest.mock import patch

    # streamable_http_client async context manager → (read, write)
    streams_cm = AsyncMock()
    streams_cm.__aenter__.return_value = (AsyncMock(), AsyncMock())
    streams_cm.__aexit__.return_value = None

    # ClientSession async context manager → remote
    session_cm = AsyncMock()
    session_cm.__aenter__.return_value = mock_remote
    session_cm.__aexit__.return_value = None

    # stdio_server async context manager → (read, write)
    stdio_cm = AsyncMock()
    stdio_cm.__aenter__.return_value = (AsyncMock(), AsyncMock())
    stdio_cm.__aexit__.return_value = None

    with (
        patch(
            "mcp.client.streamable_http.streamable_http_client",
            return_value=streams_cm,
        ) as p_http,
        patch(
            "mcp.client.session.ClientSession",
            return_value=session_cm,
        ) as p_session,
        patch(
            "mcp.server.lowlevel.Server",
            return_value=mock_local_server,
        ) as p_server,
        patch("mcp.server.stdio.stdio_server", return_value=stdio_cm) as p_stdio,
    ):
        yield {
            "streamable_http_client": p_http,
            "ClientSession": p_session,
            "Server": p_server,
            "stdio_server": p_stdio,
            "remote": mock_remote,
            "local": mock_local_server,
            "streams_cm": streams_cm,
            "stdio_cm": stdio_cm,
        }
