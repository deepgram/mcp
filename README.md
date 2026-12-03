# deepgram-mcp

Deepgram's [Model Context Protocol](https://modelcontextprotocol.io) server — gives AI editors (Claude Code, Cursor, Windsurf, and others) direct access to Deepgram's speech, transcription, and audio intelligence tools. It also serves Deepgram's [agent skills](#skills) to clients that support skills over MCP.

**Standalone package.** `deepgram-mcp` is separate from the [Deepgram CLI](https://github.com/deepgram/cli). The CLI's `dg mcp` command runs its own copy of this proxy, which serves the documentation search tool and not the skills. To get the skills, install `deepgram-mcp`.

## Why deepgram-mcp is different

Most MCP servers ship tools as hardcoded Python. When the provider adds a new tool, you must upgrade the package to get it.

`deepgram-mcp` fetches its tool list from Deepgram's API at runtime. New tools appear in your editor the next time you connect — no package upgrade required.

## Skills

`deepgram-mcp` also serves Deepgram's [agent skills](https://github.com/deepgram/skills): instructions that teach an AI coding tool how to use Deepgram's speech-to-text, text-to-speech, voice agent and audio intelligence APIs. An agent that runs `deepgram-mcp` gets the skills with no separate install.

The skills are served with the [MCP Skills extension](https://modelcontextprotocol.io/extensions/skills/overview) (`io.modelcontextprotocol/skills`), which is in beta. A client that supports the extension discovers them with `skills/list` and `skills/get`, and reads each file with `resources/read` under a `skill://` URI, for example `skill://speech-to-text/SKILL.md`. Each skill's entry lists all of its files with a SHA-256 digest and a size, so the client can verify what it reads. A client that does not support the extension sees the same files as ordinary MCP resources.

Unlike the tools, the skills are not fetched at runtime. A copy ships inside the package and is read from it when the server starts, so serving them makes no network requests and they change only when you upgrade `deepgram-mcp`. The server itself still has to connect to Deepgram with a valid API key before it serves anything, so the skills are not available without a key or a connection.

The extension is specified for MCP protocol revision 2026-07-28, and the server declares it to clients that connect with that revision. Both transports answer the skills methods. Use `stdio` for skills: the `sse` transport predates that revision, so a client that supports skills may not look for them there.

### Updating the bundled skills

The skills are a copy of [deepgram/skills](https://github.com/deepgram/skills) at one commit. They live in `src/deepgram_mcp/bundled_skills/` and are generated: do not edit them here. Change a skill in deepgram/skills, then bump the copy.

One skill is left out of the copy: `setup-mcp`, which tells an agent to install a Deepgram MCP server. An agent that gets its skills from this server is already connected to one. The skills that are left out are listed as `EXCLUDED_SKILLS` in [`scripts/sync_skills.py`](./scripts/sync_skills.py).

1. Put the new commit SHA in [`SKILLS_REVISION`](./SKILLS_REVISION). Use the full 40-character SHA of a commit on deepgram/skills, usually the one a release tag points to.
2. Regenerate the copy:

   ```bash
   uv run python scripts/sync_skills.py
   ```

   The script loads the new skills the way the server does before it writes anything. If the server could not serve one of them, it stops, says why, and leaves the copy as it was.

3. Run the tests and commit `SKILLS_REVISION` together with the regenerated files:

   ```bash
   uv run pytest
   ```

`uv run python scripts/sync_skills.py --check` reports whether the copy matches the pinned commit without changing anything. Both commands download from GitHub. The tests do not: they compare the bundled files with the digests the script recorded, so a hand edit, or a bumped pin without a regenerated copy, fails the test suite.

## Requirements

A **Deepgram API key**. Get one free at [console.deepgram.com](https://console.deepgram.com).

Set it as an environment variable:

```bash
export DEEPGRAM_API_KEY=your_api_key_here
```

## Installation

```bash
pipx install deepgram-mcp    # or: uv tool install deepgram-mcp
```

Both commands install `deepgram-mcp` in its own environment. `pip install deepgram-mcp` also works, but not in an environment that holds the Deepgram CLI: `deepgram-mcp` needs MCP SDK 2.3 or newer, and the CLI (`deepctl` 0.5.0 and older) needs an MCP SDK below 2.0. Installed together with `pip`, `dg mcp` stops working.

## Editor setup

### Claude Code

Add to `.mcp.json` in your project root (or `~/.claude/mcp.json` for global):

```json
{
  "mcpServers": {
    "deepgram": {
      "command": "deepgram-mcp",
      "env": {
        "DEEPGRAM_API_KEY": "your_api_key_here"
      }
    }
  }
}
```

Or via CLI:

```bash
claude mcp add deepgram -- deepgram-mcp
```

### Cursor

Add to `.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "deepgram": {
      "command": "deepgram-mcp",
      "env": {
        "DEEPGRAM_API_KEY": "your_api_key_here"
      }
    }
  }
}
```

### Windsurf

Add to your Windsurf MCP config:

```json
{
  "mcpServers": {
    "deepgram": {
      "command": "deepgram-mcp",
      "env": {
        "DEEPGRAM_API_KEY": "your_api_key_here"
      }
    }
  }
}
```

## Usage

### stdio (default — for editor integration)

```bash
deepgram-mcp --api-key your_api_key_here
```

### SSE (HTTP server)

```bash
deepgram-mcp --transport sse --port 8000
```

The SSE server has no authentication, so it answers requests from this machine only. A request must be addressed to `localhost`, `127.0.0.1` or `[::1]`, and a request from a web page must come from one of those origins. Any other `Host` header is refused with 421 and any other `Origin` header with 403, also when the server listens on another address with `--host`.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--transport` | `stdio` | Transport mode: `stdio` or `sse` |
| `--port` | `8000` | Port for SSE server |
| `--host` | `127.0.0.1` | Host for SSE server |
| `--api-key` | `$DEEPGRAM_API_KEY` | Deepgram API key |
| `--base-url` | `https://api.dx.deepgram.com` | Deepgram developer API base URL |
| `--debug` | `false` | Print debug info to stderr |

## Use as a library

```python
import asyncio
from deepgram_mcp import run_proxy

asyncio.run(run_proxy(
    transport="stdio",
    host="127.0.0.1",
    port=8000,
    api_key="your_api_key_here",
    base_url="https://api.dx.deepgram.com",
    debug=False,
))
```

## Deepgram CLI

The [Deepgram CLI](https://github.com/deepgram/cli) has its own `dg mcp` command. It runs the CLI's own copy of this proxy over stdio, with your API key from `dg login` or `DEEPGRAM_API_KEY`. It serves the documentation search tool and not the skills.

```bash
dg mcp
```

## License

MIT — see [LICENSE](./LICENSE).
