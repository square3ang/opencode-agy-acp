# opencode-agy-acp

An external [OpenCode](https://opencode.ai) v2 provider plugin that wraps Google Antigravity CLI (`agy acp`) using **official interfaces only** — ACP, custom agents (`agent.md`), Streamable HTTP MCP, lifecycle hooks, and environment variables. No binary patching or token extraction.

## Architecture

- **Antigravity (`agy acp`) owns:** model calls, agent loop, and ACP session state.
- **OpenCode owns:** tool execution, permissions, UI, canonical history, compaction timing/summaries, and instructions.
- **No OpenCode fork required:** built entirely on `@opencode/plugin` v2.4+ (`provider.transform`, `integration.transform`, `aisdk.hook`, `session.hook`, `permission.assert`).

### Key Features

- **Isolated `agy` environment (`--gemini-dir`):** Keeps OpenCode sessions isolated from your global `~/.gemini/config/` rules, skills, plugins, and MCP servers (`~/.local/share/opencode/agy` by default).
- **OpenCode-native tools + fast read-only routing:** Generates per-agent `agent.md` with `tools: ["read_file", "run_command"]` (when the session allows `shell`, otherwise `["read_file"]`) and bridges OpenCode's tools over a localhost Bearer-authenticated HTTP MCP server (`opencode-tools`, marked `eager: true` so full schemas are immediately available). Regular file reads via `read_file` skip `agy`'s cloud safety review while `PreToolUse` + `PostToolUse` bridge them through OpenCode's `read` tool (preserving UI cards, permissions, and `AGENTS.md` discovery); binary media (video, audio, PDF, images) run natively through `read_file` after OpenCode permission checks. Fast read-only shell inspections (`grep`, `ls`, `cat`, `head`/`tail`, `wc`, `diff`, `git status`/`diff`/`log`/`show`, and `|` pipe chains) run via `run_command` (~35ms vs ~1.4s) strictly gated by a `PreToolUse` read-only allowlist and OpenCode `shell` permission checks, while all writes, builds/tests, and compound commands stay on OpenCode's `shell` and file tools.
- **Deterministic tool-call matching:** Correlates ACP `tool_call`, `PreToolUse` hooks (via Unix domain socket IPC), and HTTP MCP `tools/call` using `toolCallId`, `(conversationId, stepIdx)` from `progressToken`, and normalized argument hashes.
- **In-OpenCode Google login:** Registers an `oauth` (`mode: "code"`) integration that drives `agy acp --login` directly from `opencode auth login agy-acp` or `/connect`.
- **Effort selector:** Exposes base models (`gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-carbon`, `claude-opus-5-5`, `claude-sonnet-5-5`) with OpenCode `variants` (`low`, `medium`, `high`, and `xhigh` where supported) mapped to ACP `session/set_config_option`.
- **History sync & compaction:** Fingerprints OpenCode message history (`continue` / `catch-up` / `changed` / `fresh`), persists session mappings for `session/load` recovery, raises `AGY_CLI_AUTO_COMPACT_OVERRIDE=95%`, and supports OpenCode-driven compaction (or optional `/compact` delegation).

## Requirements

- [Antigravity CLI (`agy`)](https://antigravity.google) `>= 1.5.15`
- [OpenCode](https://opencode.ai) `>= 2.4.3`
- [Bun](https://bun.sh) `>= 1.3`

## Installation

### Via OpenCode CLI (npm)

```bash
opencode plugin add agy-acp-opencode-provider
opencode service restart
```

Or add it directly to `~/.config/opencode/opencode.json`:

```json
{
  "plugins": [
    "agy-acp-opencode-provider"
  ]
}
```

### From GitHub / Local Checkout

```bash
opencode plugin add github:square3ang/opencode-agy-acp
```

Or clone locally:

```bash
git clone https://github.com/square3ang/opencode-agy-acp.git
cd opencode-agy-acp
bun install
```

Register the local path in `~/.config/opencode/opencode.json`:

```json
{
  "plugins": [
    {
      "package": "/absolute/path/to/opencode-agy-acp"
    }
  ]
}
```

Restart the OpenCode background service:

```bash
opencode service restart
```

## Authentication & Usage

Sign in to the isolated `agy` profile directly from OpenCode:

```bash
opencode auth login agy-acp
```

(Or use `/connect` → **Antigravity ACP** inside the OpenCode TUI.)

Run a prompt with any registered model and optional effort variant:

```bash
opencode run --model agy-acp/gemini-4-neon "Explain this repository"
opencode run --model agy-acp/gemini-4-neon#xhigh "Refactor the parser"
```

### Plugin Options

You can pass optional settings under `plugins[].options` in `opencode.json`:

| Option | Default | Description |
| --- | --- | --- |
| `geminiHome` | `~/.local/share/opencode/agy` | Isolated `--gemini-dir` path for configs, agents, and hooks |
| `agyBinary` | `"agy"` | Path to the `agy` CLI binary |
| `autoCompactOverride` | `"95%"` | Value for `AGY_CLI_AUTO_COMPACT_OVERRIDE` |
| `compactDelegation` | `false` | Delegate OpenCode compaction directly to `/compact` |
| `idleTimeoutMs` | `300000` | Idle timeout before reaping unused `agy acp` processes |
| `debug` | `false` | Enable debug logging to stderr |
| `includeDefaultCustomizations` | `false` | Pass `--include-default-customizations=true` to `agy acp` (default `false` for isolation) |

## Development

```bash
bun run typecheck
bun test
```

## License

MIT
