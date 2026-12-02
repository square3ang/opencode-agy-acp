import { randomBytes } from "node:crypto";
import { mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export const HOOK_PLUGIN_NAME = "opencode-agy-hooks";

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
  const nodeBinary = options.nodeBinary ?? "node";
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
  // - PreToolUse (*): PendingToolStore registration + read_file/run_command bridge & gating
  // - PostToolUse (read_file, run_command): overwriteResult with OpenCode tool output (0 overhead on other tools)
  // - PostInvocation: mid-turn reminder and steering injection
  const hooksConfig = {
    [HOOK_PLUGIN_NAME]: {
      PreToolUse: [
        {
          matcher: "*",
          hooks: [preToolHandler],
        },
      ],
      PostToolUse: [
        {
          matcher: "read_file",
          hooks: [handler],
        },
        {
          matcher: "run_command",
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
