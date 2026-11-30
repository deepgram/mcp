"""Tests for deepgram_mcp.proxy.

A real MCP client talks to the real proxy, with ``FakeRemote`` standing in for
Deepgram's remote server. Nothing from the MCP SDK is mocked, so a change in
the SDK that breaks the proxy breaks these tests too. See ``harness.py``.
"""

from __future__ import annotations

import socket
from importlib.metadata import version
from pathlib import Path

import mcp.types as types
import pytest

from deepgram_mcp.proxy import DEFAULT_BASE_URL, run_proxy

from .harness import (
    FakeRemote,
    proxy_in_memory,
    proxy_over_sse,
    proxy_process_over_sse,
    proxy_process_over_stdio,
    request,
)

ERAS = ["legacy", "modern"]


def can_listen_on(host: str) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(family) as probe:
            probe.bind((host, 0))
    except OSError:
        return False
    return True


@pytest.fixture
def remote() -> FakeRemote:
    return FakeRemote()


class TestDefaultBaseUrl:
    def test_value(self) -> None:
        assert DEFAULT_BASE_URL == "https://api.dx.deepgram.com"

    def test_no_trailing_slash(self) -> None:
        assert not DEFAULT_BASE_URL.endswith("/")


@pytest.mark.parametrize("era", ERAS)
class TestToolProxying:
    async def test_reports_package_name_and_version(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            server_info = session.server_info
        assert server_info is not None
        assert server_info.name == "deepgram-mcp"
        assert server_info.version == version("deepgram-mcp")

    async def test_lists_the_remote_tools(self, remote: FakeRemote, era: str) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            listed = (await session.list_tools()).tools
        assert [tool.model_dump() for tool in listed] == [
            tool.model_dump() for tool in remote.tools
        ]

    async def test_fetches_the_remote_tool_list_once(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            await session.list_tools()
            await session.list_tools()
        assert remote.list_tools_requests == 1

    async def test_forwards_tool_calls(self, remote: FakeRemote, era: str) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            result = await session.call_tool("search_docs", {"query": "nova-3"})
        assert remote.calls == [("search_docs", {"query": "nova-3"})]
        assert result.is_error is False
        assert result.content == [
            types.TextContent(type="text", text="results for nova-3")
        ]

    async def test_forwards_structured_content(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            result = await session.call_tool("search_docs", {"query": "nova-3"})
        assert result.structured_content == {
            "results": [
                {"source_url": "https://example.test", "content": "results for nova-3"}
            ]
        }

    async def test_forwards_a_remote_tool_error_as_an_error(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            result = await session.call_tool("always_fails", {})
        assert result.is_error is True
        assert result.content == [
            types.TextContent(type="text", text="remote tool error")
        ]

    async def test_reports_a_rejected_call_as_a_tool_error(
        self, remote: FakeRemote, era: str
    ) -> None:
        async with proxy_in_memory(remote, era=era) as session:
            result = await session.call_tool("always_rejected", {})
        assert result.is_error is True
        assert len(result.content) == 1
        assert isinstance(result.content[0], types.TextContent)
        assert "remote rejected the call" in result.content[0].text


class TestDebugOutput:
    async def test_prints_the_tool_and_skill_names(
        self, remote: FakeRemote, capsys: pytest.CaptureFixture[str]
    ) -> None:
        async with proxy_in_memory(remote, debug=True):
            pass
        stderr = capsys.readouterr().err
        assert "[DEBUG] Remote tools: ['search_docs'," in stderr
        assert "[DEBUG] Skills: ['api'," in stderr

    async def test_prints_nothing_unless_asked(
        self, remote: FakeRemote, capsys: pytest.CaptureFixture[str]
    ) -> None:
        async with proxy_in_memory(remote):
            pass
        assert capsys.readouterr().err == ""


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


class TestRunProxy:
    async def test_rejects_an_unknown_transport_before_connecting(self) -> None:
        with pytest.raises(ValueError, match="websocket"):
            await run_proxy(
                transport="websocket",
                host="127.0.0.1",
                port=8000,
                api_key="test-key",
                base_url="https://remote.invalid",
                debug=False,
            )


class TestProgram:
    """The installed program as a real process, with the remote on real HTTP."""

    async def test_serves_tools_and_skills_over_stdio(
        self, remote: FakeRemote, tmp_path: Path
    ) -> None:
        async with (
            remote.serve_http() as base_url,
            proxy_process_over_stdio(base_url, stderr=tmp_path / "stderr") as session,
        ):
            tools = (await session.list_tools()).tools
            result = await session.call_tool("search_docs", {"query": "nova-3"})
            skills = (await request(session, "skills/list"))["skills"]
        assert [tool.name for tool in tools] == [tool.name for tool in remote.tools]
        assert remote.calls == [("search_docs", {"query": "nova-3"})]
        assert result.structured_content is not None
        assert "skill://api/SKILL.md" in [skill["uri"] for skill in skills]
        assert "[DEBUG]" not in (tmp_path / "stderr").read_text()

    async def test_connects_to_the_remote_with_the_api_key(
        self, remote: FakeRemote, tmp_path: Path
    ) -> None:
        async with remote.serve_http() as base_url:
            # A trailing slash on the base URL does not double the one in the path.
            async with proxy_process_over_stdio(
                f"{base_url}/", "--debug", api_key="secret", stderr=tmp_path / "stderr"
            ):
                pass
        assert remote.http_requests
        for http_request in remote.http_requests:
            assert http_request == {
                "path": "/kapa/mcp",
                "authorization": "Token secret",
            }
        stderr = (tmp_path / "stderr").read_text()
        assert f"[DEBUG] Connecting to {base_url}/kapa/mcp\n" in stderr
        assert "[DEBUG] Remote tools: ['search_docs'," in stderr

    @pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
    async def test_serves_over_sse_on_the_given_host_and_port(
        self, remote: FakeRemote, tmp_path: Path, host: str
    ) -> None:
        """The IPv6 case is the one that fails if ``--host`` is ignored."""
        if not can_listen_on(host):
            pytest.skip(f"this machine cannot listen on {host}")
        async with (
            remote.serve_http() as base_url,
            proxy_process_over_sse(
                base_url, host=host, stderr=tmp_path / "stderr"
            ) as session,
        ):
            tools = (await session.list_tools()).tools
            result = await session.call_tool("search_docs", {"query": "nova-3"})
        assert [tool.name for tool in tools] == [tool.name for tool in remote.tools]
        assert remote.calls == [("search_docs", {"query": "nova-3"})]
        assert result.is_error is False
