"""End-to-end tests: a real MCP client talking to the real proxy.

These would have caught the crash on MCP SDK 2.x. The tests in test_proxy.py
replace the SDK with mocks, so they keep passing whatever the SDK does.
"""

from __future__ import annotations

from importlib.metadata import version

import mcp.types as types
import pytest

from .harness import FakeRemote, proxy_over_sse, proxy_over_stdio

ERAS = ["legacy", "modern"]


@pytest.fixture
def remote() -> FakeRemote:
    return FakeRemote()


@pytest.mark.parametrize("era", ERAS)
class TestProxyOverStdio:
    async def test_reports_package_name_and_version(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_over_stdio(remote, era=era) as session:
            server_info = session.server_info
        assert server_info is not None
        assert server_info.name == "deepgram-mcp"
        assert server_info.version == version("deepgram-mcp")

    async def test_connects_to_remote_with_api_key(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_over_stdio(remote, era=era, api_key="secret"):
            pass
        assert len(remote.connections) == 1
        connection = remote.connections[0]
        assert connection["url"] == "https://remote.invalid/kapa/mcp"
        assert connection["headers"]["authorization"] == "Token secret"

    async def test_lists_the_remote_tools(self, remote: FakeRemote, era: str) -> None:
        async with proxy_over_stdio(remote, era=era) as session:
            listed = (await session.list_tools()).tools
        assert [tool.model_dump() for tool in listed] == [
            tool.model_dump() for tool in remote.tools
        ]

    async def test_fetches_the_remote_tool_list_once(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_over_stdio(remote, era=era) as session:
            await session.list_tools()
            await session.list_tools()
        assert remote.list_tools_requests == 1

    async def test_forwards_tool_calls(self, remote: FakeRemote, era: str) -> None:
        async with proxy_over_stdio(remote, era=era) as session:
            result = await session.call_tool("search_docs", {"query": "nova-3"})
        assert remote.calls == [("search_docs", {"query": "nova-3"})]
        assert result.is_error is False
        assert result.content == [
            types.TextContent(type="text", text="results for nova-3")
        ]

    async def test_forwards_structured_content(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_over_stdio(remote, era=era) as session:
            result = await session.call_tool("search_docs", {"query": "nova-3"})
        assert result.structured_content == {
            "results": [
                {"source_url": "https://example.test", "content": "results for nova-3"}
            ]
        }

    async def test_forwards_a_remote_tool_error_as_an_error(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_over_stdio(remote, era=era) as session:
            result = await session.call_tool("always_fails", {})
        assert result.is_error is True
        assert result.content == [
            types.TextContent(type="text", text="remote tool error")
        ]

    async def test_reports_a_rejected_call_as_a_tool_error(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_over_stdio(remote, era=era) as session:
            result = await session.call_tool("always_rejected", {})
        assert result.is_error is True
        assert len(result.content) == 1
        assert isinstance(result.content[0], types.TextContent)
        assert "remote rejected the call" in result.content[0].text


@pytest.mark.parametrize("era", ERAS)
class TestProxyOverSse:
    async def test_reports_package_name_and_version(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_over_sse(remote, era=era) as session:
            server_info = session.server_info
        assert server_info is not None
        assert server_info.name == "deepgram-mcp"
        assert server_info.version == version("deepgram-mcp")

    async def test_lists_the_remote_tools(self, remote: FakeRemote, era: str) -> None:
        async with proxy_over_sse(remote, era=era) as session:
            listed = (await session.list_tools()).tools
        assert [tool.name for tool in listed] == [tool.name for tool in remote.tools]

    async def test_forwards_tool_calls(self, remote: FakeRemote, era: str) -> None:
        async with proxy_over_sse(remote, era=era) as session:
            result = await session.call_tool("search_docs", {"query": "nova-3"})
        assert remote.calls == [("search_docs", {"query": "nova-3"})]
        assert result.content == [
            types.TextContent(type="text", text="results for nova-3")
        ]
