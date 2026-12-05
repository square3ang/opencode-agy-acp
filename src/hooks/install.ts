import { randomBytes } from "node:crypto";
import { accessSync, constants } from "node:fs";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { delimiter, join } from "node:path";
import { fileURLToPath } from "node:url";

export const HOOK_PLUGIN_NAME = "opencode-agy-hooks";

/**
 * Match only native agy tools and lazy `call_mcp_tool` in `PreToolUse`.
 * Eager `mcp_opencode-tools_*` calls bind directly via ACP `tool_call` + HTTP MCP `tools/call`
 * with zero per-call hook process spawn overhead.
 */
export const NATIVE_PRE_TOOL_USE_MATCHER =
  "read_file|view_file|run_command|write_file|edit_file|search_web|generate_image|schedule|manage_task|invoke_subagent|define_subagent|send_message|manage_subagents|ask_question|list_resources|read_resource|call_mcp_tool";

export interface InstallHooksOptions {
  /** Override path to client.mjs (defaults to sibling client.mjs). */
  clientPath?: string;
  /** Node binary used to invoke client.mjs (defaults to "node"). */
  nodeBinary?: string;
  /** Per-hook command timeout in seconds (defaults to 30; PreToolUse defaults to 300). */
  timeoutSeconds?: number;
}

export interface InstalledHookPlugin {
  pluginDir: string;
  pluginJsonPath: string;
  hooksJsonPath: string;
  clientPath: string;
}

export function resolveHookClientPath(): string {
  return fileURLToPath(new URL("./client.mjs", import.meta.url));
}

export function resolveHookRuntimeBinary(): string {
  const pathEnv = process.env.PATH ?? "";
  const binName = process.platform === "win32" ? "bun.exe" : "bun";
  for (const dir of pathEnv.split(delimiter)) {
    if (!dir) continue;
    try {
      accessSync(join(dir, binName), constants.X_OK);
      return "bun";
    } catch {
      // keep searching PATH
    }
  }
  return "node";
}

function shellQuote(arg: string): string {
  return `'${arg.replace(/'/g, "'\\''")}'`;
}

/**
 * Installs `<geminiHome>/config/plugins/opencode-agy-hooks/{plugin.json,hooks.json}`
 * pointing to `client.mjs`.
 *
 * Antigravity native plugin discovery requires `hooks.json` directly at `<plugin_dir>/hooks.json`
 * alongside `<plugin_dir>/plugin.json`.
 */
export async function installHooksPlugin(
  geminiHome: string,
  options: InstallHooksOptions = {},
): Promise<InstalledHookPlugin> {
  const clientPath = options.clientPath ?? resolveHookClientPath();
  const nodeBinary = options.nodeBinary ?? resolveHookRuntimeBinary();
  const timeout = options.timeoutSeconds ?? 30;
  // PreToolUse can wait for interactive OpenCode permission prompts on bridged read_file calls.
  const preToolTimeout = options.timeoutSeconds ?? 300;

  const pluginDir = join(geminiHome, "config", "plugins", HOOK_PLUGIN_NAME);
  const pluginJsonPath = join(pluginDir, "plugin.json");
  const hooksJsonPath = join(pluginDir, "hooks.json");

  await mkdir(pluginDir, { recursive: true });

  const command = `${shellQuote(nodeBinary)} ${shellQuote(clientPath)}`;
  const handler = {
    type: "command",
    command,
    timeout,
  };
  const preToolHandler = {
    type: "command",
    command,
    timeout: preToolTimeout,
  };

  const pluginManifest = {
    name: HOOK_PLUGIN_NAME,
  };

  // Register only the hooks the provider actually uses:
  // - PreToolUse (native tools + call_mcp_tool): media/step-output + text read_file bridge (0 spawns on eager MCP tools)
  // - PostToolUse (read_file only): overwriteResult with OpenCode `read` output (46KB+ without MCP 10KB truncation)
  // - PostInvocation: mid-turn reminder and steering injection
  const hooksConfig = {
    [HOOK_PLUGIN_NAME]: {
      PreToolUse: [
        {
          matcher: NATIVE_PRE_TOOL_USE_MATCHER,
          hooks: [preToolHandler],
        },
      ],
      PostToolUse: [
        {
          matcher: "read_file",
          hooks: [handler],
        },
      ],
      PostInvocation: [handler],
    },
  };

  const writeIfChanged = async (filePath: string, content: string): Promise<void> => {
    try {
      if ((await readFile(filePath, "utf8")) === content) return;
    } catch {
      // file does not exist yet
    }
    const tmpPath = `${filePath}.tmp.${process.pid}.${randomBytes(4).toString("hex")}`;
    await writeFile(tmpPath, content, "utf8");
    await rename(tmpPath, filePath);
  };

  await Promise.all([
    writeIfChanged(pluginJsonPath, `${JSON.stringify(pluginManifest, null, 2)}\n`),
    writeIfChanged(hooksJsonPath, `${JSON.stringify(hooksConfig, null, 2)}\n`),
  ]);

  return {
    pluginDir,
    pluginJsonPath,
    hooksJsonPath,
    clientPath,
  };
}
