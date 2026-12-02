import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { extname, isAbsolute, join, resolve, sep } from "node:path";
import { Model, Plugin, Provider } from "@opencode/plugin";
import type { LanguageModelV3, LanguageModelV3CallOptions } from "@ai-sdk/provider";
import type {
  AgentPromptSpec,
  AgyProviderConfig,
  InstructionEntry,
  SyncMessage,
} from "./types.js";
import {
  AcpConnection,
  AcpProcessManager,
  buildAgyEnv,
  type AcpPermissionRequestParams,
  type AcpPermissionResponse,
} from "./acp/index.js";
import {
  AgyLanguageModel,
  extractToolResults,
  type AgySessionResolution,
} from "./language-model/index.js";
import {
  DEFAULT_EAGER_MCP_TOOLS,
  McpToolServer,
  MCP_SERVER_NAME,
  createPendingToolStore,
  installMcpConfig,
  parseMcpToolName,
  type McpToolDefinition,
} from "./tools/index.js";
import { HookServer, installHooksPlugin } from "./hooks/index.js";
import { classifySync, createSyncStore } from "./sync/index.js";
import {
  buildInitialContext,
  diffTurnRemindersFromHashes,
  ensureIsolatedGeminiHome,
  hashInstructions,
  hashInstructionText,
  stripEnvAndDateLines,
  writeAgentFile,
} from "./instructions/index.js";

export const PROVIDER_ID = "agy-acp";
export const PLUGIN_ID = "agy-acp-provider";

const DEFAULT_MODELS: ReadonlyArray<{
  id: string;
  name: string;
  family: string;
  context: number;
  output: number;
  efforts: ReadonlyArray<"low" | "medium" | "high" | "xhigh">;
}> = [
  { id: "gemini-4-neon", name: "Gemini 4 Neon", family: "gemini", context: 1_048_576, output: 65_536, efforts: ["low", "medium", "high", "xhigh"] },
  { id: "gemini-4-carbon", name: "Gemini 4 Carbon", family: "gemini", context: 1_048_576, output: 65_536, efforts: ["low", "medium", "high"] },
  { id: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen", family: "gemini", context: 1_048_576, output: 65_536, efforts: ["low", "medium", "high", "xhigh"] },
  { id: "claude-opus-5-5", name: "Claude Opus 5.5", family: "claude-opus", context: 200_000, output: 64_000, efforts: ["low", "medium", "high"] },
  { id: "claude-sonnet-5-5", name: "Claude Sonnet 5.5", family: "claude-sonnet", context: 200_000, output: 64_000, efforts: ["low", "medium", "high"] },
];

const NATIVE_READ_FILE_MEDIA_EXTS = new Set([
  // Video
  ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".mpeg", ".mpg", ".3gp", ".flv", ".wmv",
  // Audio
  ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".aiff",
  // Document & raster images (SVG stays on OpenCode `read` as text)
  ".pdf", ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".heic", ".heif", ".avif",
]);

const ALLOWED_READ_ONLY_RUN_COMMANDS = new Set([
  "grep",
  "egrep",
  "fgrep",
  "ls",
  "cat",
  "head",
  "tail",
  "wc",
  "diff",
  "comm",
  "stat",
  "readlink",
  "realpath",
  "basename",
  "dirname",
  "pwd",
  "echo",
  "which",
  "type",
  "jq",
  "column",
  "strings",
  "hexdump",
  "od",
  "md5sum",
  "sha256sum",
  "sha1sum",
  "uname",
  "ps",
  "df",
  "du",
  "free",
  "uptime",
  "date",
  "whoami",
  "id",
]);

const ALLOWED_GIT_READ_ONLY_SUBCOMMANDS = new Set([
  "status",
  "diff",
  "log",
  "show",
  "rev-parse",
  "ls-files",
  "rev-list",
  "describe",
]);

const DISALLOWED_GIT_FLAGS = new Set([
  "-c",
  "--config-env",
  "--exec-path",
  "--git-dir",
  "--work-tree",
  "--ext-diff",
  "--textconv",
  "-o",
  "--output",
  "--exec",
  "--batch-command",
]);

export function extractRunCommandLine(args?: Record<string, unknown>): string | undefined {
  if (!args) return undefined;
  for (const key of ["CommandLine", "command", "cmd"] as const) {
    const val = args[key];
    if (typeof val === "string" && val.trim().length > 0) {
      return val.trim();
    }
  }
  return undefined;
}

interface ShellToken {
  value: string;
  quoted: boolean;
}

/**
 * Splits a shell command line into pipeline segments separated by unquoted `|`.
 * Returns null if the command contains newlines, unbalanced quotes, compound
 * operators (`;`, `&&`, `||`, `&`), subshells, command/variable expansions,
 * or disallowed redirections (only exact unquoted `2>/dev/null` is permitted).
 */
function parseReadOnlyPipeline(commandLine: string): ShellToken[][] | null {
  const input = commandLine.trim();
  if (!input || /[\r\n\0]/.test(input)) return null;

  const segments: ShellToken[][] = [];
  let currentSegment: ShellToken[] = [];
  let currentToken = "";
  let tokenHasChars = false;
  let tokenQuoted = false;
  let tokenHasUnquotedRedirect = false;
  let quote: "'" | '"' | null = null;

  const flushToken = (): boolean => {
    if (!tokenHasChars) return true;
    const tok: ShellToken = { value: currentToken, quoted: tokenQuoted };
    const hadRedirect = tokenHasUnquotedRedirect;
    currentToken = "";
    tokenHasChars = false;
    tokenQuoted = false;
    tokenHasUnquotedRedirect = false;
    if (hadRedirect) {
      if (!tok.quoted && tok.value === "2>/dev/null") {
        return true;
      }
      return false;
    }
    currentSegment.push(tok);
    return true;
  };

  for (let i = 0; i < input.length; i++) {
    const ch = input[i]!;
    const next = input[i + 1];

    if (quote === "'") {
      if (ch === "'") {
        quote = null;
      } else {
        currentToken += ch;
        tokenHasChars = true;
      }
      continue;
    }

    if (quote === '"') {
      if (ch === "\\") {
        if (next === undefined) return null;
        currentToken += next;
        tokenHasChars = true;
        i++;
        continue;
      }
      if (ch === '"') {
        quote = null;
        continue;
      }
      if (ch === "`") return null;
      if (ch === "$" && next !== undefined && (next === "(" || /[A-Za-z_{?*@#!\-0-9]/.test(next))) {
        return null;
      }
      currentToken += ch;
      tokenHasChars = true;
      continue;
    }

    // Unquoted context
    if (ch === "'" || ch === '"') {
      quote = ch;
      tokenQuoted = true;
      tokenHasChars = true;
      continue;
    }
    if (ch === "\\") {
      if (next === undefined) return null;
      currentToken += next;
      tokenHasChars = true;
      i++;
      continue;
    }
    if (/\s/.test(ch)) {
      if (!flushToken()) return null;
      continue;
    }
    if (ch === "|") {
      if (next === "|" || next === "&") return null;
      if (!flushToken()) return null;
      if (currentSegment.length === 0) return null;
      segments.push(currentSegment);
      currentSegment = [];
      continue;
    }
    if (ch === ";" || ch === "&" || ch === "`" || ch === "(" || ch === ")") {
      return null;
    }
    if (ch === "$" && next !== undefined && (next === "(" || /[A-Za-z_{?*@#!\-0-9]/.test(next))) {
      return null;
    }
    if (ch === "<" || ch === ">") {
      tokenHasUnquotedRedirect = true;
    }
    currentToken += ch;
    tokenHasChars = true;
  }

  if (quote !== null) return null;
  if (!flushToken()) return null;
  if (currentSegment.length === 0) return null;
  segments.push(currentSegment);
  return segments;
}

export function isAllowedReadOnlyRunCommand(commandLine: string): boolean {
  const segments = parseReadOnlyPipeline(commandLine);
  if (!segments || segments.length === 0) return false;

  for (const segment of segments) {
    const head = segment[0];
    if (!head || !head.value) return false;
    const cmd = head.value;
    // Reject env assignments (FOO=bar cmd) and path-qualified executables (/bin/sh, ./script).
    if (cmd.includes("=") || cmd.includes("/")) return false;

    if (cmd === "git") {
      let idx = 1;
      while (idx < segment.length) {
        const arg = segment[idx]!.value;
        if (arg === "--no-pager" || arg === "-P") {
          idx++;
          continue;
        }
        break;
      }
      const subcmd = segment[idx]?.value;
      if (!subcmd || !ALLOWED_GIT_READ_ONLY_SUBCOMMANDS.has(subcmd)) {
        return false;
      }
      for (let j = idx + 1; j < segment.length; j++) {
        const arg = segment[j]!.value;
        if (
          DISALLOWED_GIT_FLAGS.has(arg) ||
          arg.startsWith("--output=") ||
          arg.startsWith("--exec=") ||
          arg.startsWith("--exec-path=") ||
          arg.startsWith("--git-dir=") ||
          arg.startsWith("--work-tree=") ||
          arg.startsWith("--config-env=")
        ) {
          return false;
        }
      }
      continue;
    }

    if (!ALLOWED_READ_ONLY_RUN_COMMANDS.has(cmd)) {
      return false;
    }

    if (cmd === "tail") {
      for (let j = 1; j < segment.length; j++) {
        const arg = segment[j]!.value;
        if (
          arg === "-f" ||
          arg === "-F" ||
          arg === "--follow" ||
          arg.startsWith("--follow=") ||
          /^-[^-]*[fF]/.test(arg)
        ) {
          return false;
        }
      }
    }
  }

  return true;
}

export function extractReadFilePath(args?: Record<string, unknown>): string | undefined {
  if (!args) return undefined;
  for (const key of ["Path", "AbsolutePath", "path", "filePath", "file_path"] as const) {
    const val = args[key];
    if (typeof val === "string" && val.trim().length > 0) {
      return val.trim();
    }
  }
  return undefined;
}

export function isInternalMcpSchemaPath(filePath: string, geminiHome: string): boolean {
  if (!isAbsolute(filePath)) return false;
  const schemaRoot = resolve(geminiHome, "antigravity-cli", "mcp", MCP_SERVER_NAME) + sep;
  return resolve(filePath).startsWith(schemaRoot);
}

export function isNativeReadFileAllowed(filePath: string, geminiHome: string): boolean {
  if (!filePath.trim()) return false;
  if (isInternalMcpSchemaPath(filePath, geminiHome)) return true;
  return NATIVE_READ_FILE_MEDIA_EXTS.has(extname(filePath).toLowerCase());
}

export function mapReadFileArgsToOpencodeRead(
  filePath: string,
  args?: Record<string, unknown>,
): Record<string, unknown> {
  const mapped: Record<string, unknown> = { path: filePath };
  const startRaw = args?.StartLine ?? args?.startLine ?? args?.offset;
  const endRaw = args?.EndLine ?? args?.endLine;
  const start =
    typeof startRaw === "number" && Number.isInteger(startRaw) && startRaw >= 1
      ? startRaw
      : undefined;
  const end =
    typeof endRaw === "number" && Number.isInteger(endRaw) && endRaw >= 1
      ? endRaw
      : undefined;
  if (start !== undefined) {
    mapped.offset = start;
    if (end !== undefined && end >= start) {
      mapped.limit = end - start + 1;
    }
  } else if (end !== undefined) {
    mapped.limit = end;
  }
  return mapped;
}

export function formatBridgedToolOutput(output: unknown): string | undefined {
  if (typeof output === "string") return output;
  if (Array.isArray(output)) {
    const texts: string[] = [];
    for (const part of output) {
      if (
        part &&
        typeof part === "object" &&
        (part as { type?: unknown }).type === "text" &&
        typeof (part as { text?: unknown }).text === "string"
      ) {
        texts.push((part as { text: string }).text);
      }
    }
    return texts.length > 0 ? texts.join("\n") : undefined;
  }
  if (output === null || output === undefined) return "";
  try {
    return JSON.stringify(output);
  } catch {
    return String(output);
  }
}

export function resolveConfig(options?: Record<string, unknown>): AgyProviderConfig {
  const opts = options ?? {};
  return {
    geminiHome:
      typeof opts.geminiHome === "string" && opts.geminiHome.trim()
        ? opts.geminiHome
        : join(homedir(), ".local", "share", "opencode", "agy"),
    agyBinary:
      typeof opts.agyBinary === "string" && opts.agyBinary.trim() ? opts.agyBinary : "agy",
    autoCompactOverride:
      typeof opts.autoCompactOverride === "string" && opts.autoCompactOverride.trim()
        ? opts.autoCompactOverride
        : "95%",
    compactDelegation: opts.compactDelegation === true,
    idleTimeoutMs:
      typeof opts.idleTimeoutMs === "number" && Number.isFinite(opts.idleTimeoutMs)
        ? opts.idleTimeoutMs
        : 5 * 60_000,
    debug: opts.debug === true,
    includeDefaultCustomizations: opts.includeDefaultCustomizations === true,
  };
}

interface SessionRuntimeState {
  sessionId: string;
  agent?: string;
  launchKey?: string;
  instructions: Record<string, string>;
  instructionHashes: Record<string, string>;
  pendingReminder?: string;
}

function extractSystemParts(
  system: ReadonlyArray<{ text?: string; metadata?: Record<string, unknown> }>,
): { agentPrompt: string; instructions: Record<string, string> } {
  const agentParts: string[] = [];
  const instructions: Record<string, string> = {};
  for (const part of system) {
    const exp = part.metadata?.experimental as
      | { instructions?: ReadonlyArray<InstructionEntry> }
      | undefined;
    if (exp && Array.isArray(exp.instructions)) {
      for (const entry of exp.instructions) {
        if (entry && typeof entry.key === "string" && typeof entry.text === "string") {
          instructions[entry.key] = entry.text;
        }
      }
      continue;
    }
    if (typeof part.text === "string" && part.text.trim()) {
      const cleaned = stripEnvAndDateLines(part.text);
      if (cleaned) agentParts.push(cleaned);
    }
  }
  return { agentPrompt: agentParts.join("\n\n").trim(), instructions };
}

function toSyncMessages(prompt: LanguageModelV3CallOptions["prompt"]): SyncMessage[] {
  // Exclude volatile system prompt messages: instruction changes are tracked incrementally
  // by diffTurnReminders/agent.md and must not force a fresh ACP session on every date/env change.
  return prompt
    .filter((msg) => msg.role !== "system")
    .map((msg) => ({ role: msg.role, content: msg.content }));
}

interface AgyCallProviderOptions {
  sessionId?: string;
  agent?: string;
  effort?: string;
}

function extractProviderOpts(
  callOptions: LanguageModelV3CallOptions,
): AgyCallProviderOptions | undefined {
  const raw = callOptions.providerOptions?.[PROVIDER_ID] as Record<string, unknown> | undefined;
  if (!raw || typeof raw !== "object") return undefined;
  // OpenCode wraps flat `input.options` keys under `providerOptions[PROVIDER_ID]`;
  // unwrap a nested `[PROVIDER_ID]` object too for backwards compatibility.
  const nested = raw[PROVIDER_ID];
  const source =
    typeof raw.sessionId === "string" || typeof raw.agent === "string" || typeof raw.effort === "string"
      ? raw
      : nested && typeof nested === "object" && !Array.isArray(nested)
        ? (nested as Record<string, unknown>)
        : raw;
  const rawEffort = typeof source.effort === "string" ? source.effort.trim() : undefined;
  return {
    sessionId: typeof source.sessionId === "string" ? source.sessionId : undefined,
    agent: typeof source.agent === "string" ? source.agent : undefined,
    effort: rawEffort && rawEffort !== "default" ? rawEffort : undefined,
  };
}

function resolveSocketPath(geminiHome: string): string {
  // Include a random suffix per setup() instance so multiple OpenCode workspaces
  // in the same PID never overwrite each other's Unix socket and hookToken.
  const id = `${process.pid}-${randomBytes(4).toString("hex")}`;
  const preferred = join(geminiHome, `hooks-${id}.sock`);
  // Unix domain socket paths have a ~104-108 byte OS limit.
  return Buffer.byteLength(preferred) <= 96
    ? preferred
    : join(tmpdir(), `opencode-agy-${id}.sock`);
}

function extractResourceList(args?: Record<string, unknown>): string[] {
  if (!args) return [];
  const candidates = [
    args.Path,
    args.AbsolutePath,
    args.path,
    args.file_path,
    args.filePath,
    args.CommandLine,
    args.command,
    args.cwd,
    args.url,
  ];
  return candidates.filter((v): v is string => typeof v === "string" && v.length > 0);
}

const agyAcpPlugin: Plugin.Plugin = Plugin.define({
  id: PLUGIN_ID,
  async setup(ctx) {
    const config = resolveConfig(ctx.options as Record<string, unknown> | undefined);
    ensureIsolatedGeminiHome(config.geminiHome);
    await installHooksPlugin(config.geminiHome);

    const pending = createPendingToolStore();
    const mcpServer = new McpToolServer({ pending, debug: config.debug });
    const knownEagerTools = new Set<string>(DEFAULT_EAGER_MCP_TOOLS);

    // Preload cached OpenCode tool definitions so tools/list is never empty
    // if agy acp connects before the first session context hook fires.
    const toolsCachePath = join(config.geminiHome, "opencode-tools-cache.json");
    let lastToolsCacheJson: string | undefined;
    if (existsSync(toolsCachePath)) {
      try {
        const raw = readFileSync(toolsCachePath, "utf8");
        const cached = JSON.parse(raw) as McpToolDefinition[];
        if (Array.isArray(cached) && cached.length > 0) {
          lastToolsCacheJson = raw;
          mcpServer.setTools("__cached__", cached);
          for (const t of cached) {
            if (t && typeof t.name === "string" && t.name.trim()) knownEagerTools.add(t.name);
          }
        }
      } catch {
        // ignore corrupt cache
      }
    }

    installMcpConfig(config.geminiHome, { eagerTools: Array.from(knownEagerTools) });

    await mcpServer.start();

    const sessionStates = new Map<string, SessionRuntimeState>();
    const sessionHasReadTool = new Map<string, boolean>();
    const sessionHasShellTool = new Map<string, boolean>();
    const agyToOpencodeSession = new Map<string, string>();
    const bridgedToolResults = new Map<string, string>();
    const approvedNativeRunCommands = new Map<string, string>();
    let lastActiveAgent: string | undefined;

    const setBounded = <K, V>(map: Map<K, V>, key: K, value: V, max: number): void => {
      map.delete(key);
      map.set(key, value);
      if (map.size > max) {
        const oldest = map.keys().next().value;
        if (oldest !== undefined) map.delete(oldest);
      }
    };

    const bridgedToolKey = (conversationId: string, toolCallId: string, stepIdx?: number): string =>
      toolCallId ? `id:${toolCallId}` : `step:${conversationId}:${String(stepIdx ?? "")}`;

    const checkPermission = async (
      conversationId: string,
      action: string,
      args?: Record<string, unknown>,
    ): Promise<{ allowed: boolean; reason?: string }> => {
      const ocSessionId = agyToOpencodeSession.get(conversationId);
      if (!ocSessionId) {
        return { allowed: false, reason: "Unknown OpenCode session" };
      }
      const state = sessionStates.get(ocSessionId);
      try {
        await ctx.permission.assert({
          sessionID: ocSessionId as never,
          agent: state?.agent as never,
          action,
          resources: extractResourceList(args),
          metadata: args,
        });
        return { allowed: true };
      } catch (err) {
        return {
          allowed: false,
          reason: err instanceof Error ? err.message : String(err),
        };
      }
    };

    const hookToken = randomBytes(24).toString("hex");
    const socketPath = resolveSocketPath(config.geminiHome);
    const hookServer = new HookServer({
      socketPath,
      token: hookToken,
      pending,
      debug: config.debug,
      handlers: {
        onPreToolUse: async (input) => {
          const toolName = input.toolCall.name;
          if (toolName === "read_file" || toolName === "view_file") {
            const targetPath = extractReadFilePath(input.toolCall.arguments);
            if (!targetPath) {
              return {
                decision: "deny",
                reason: "read_file requires a file path.",
              };
            }
            if (isInternalMcpSchemaPath(targetPath, config.geminiHome)) {
              return { decision: "allow" };
            }
            if (isNativeReadFileAllowed(targetPath, config.geminiHome)) {
              const perm = await checkPermission(input.conversationId, "read", { path: targetPath });
              return perm.allowed
                ? { decision: "allow" }
                : { decision: "deny", reason: perm.reason ?? "Permission denied by OpenCode" };
            }

            // Native read_file ignores PostToolUse overwriteResult when it errors (e.g. directories
            // or missing files), so redirect those cleanly to OpenCode's `read` tool.
            const diskPath = isAbsolute(targetPath)
              ? targetPath
              : resolve(String(ctx.location.directory), targetPath);
            let isRegularFile = false;
            try {
              isRegularFile = statSync(diskPath).isFile();
            } catch {
              isRegularFile = false;
            }
            if (!isRegularFile) {
              return {
                decision: "deny",
                reason:
                  "read_file only reads existing files. Use the OpenCode `read` tool for directories, virtual URIs, or missing files.",
              };
            }

            const ocSessionId = agyToOpencodeSession.get(input.conversationId);
            const canBridgeRead = ocSessionId
              ? (sessionHasReadTool.get(ocSessionId) ?? knownEagerTools.has("read"))
              : false;
            if (!canBridgeRead) {
              const perm = await checkPermission(input.conversationId, "read", { path: targetPath });
              return perm.allowed
                ? { decision: "allow" }
                : { decision: "deny", reason: perm.reason ?? "Permission denied by OpenCode" };
            }

            const toolCallId =
              input.toolCall.id ||
              `read_file:${input.conversationId}:${String(input.stepIdx ?? Date.now())}`;
            const mappedArgs = mapReadFileArgsToOpencodeRead(targetPath, input.toolCall.arguments);
            pending.before({
              toolCallId,
              conversationId: input.conversationId || undefined,
              stepIdx: input.stepIdx,
              toolName: "read",
              args: mappedArgs,
            });
            try {
              const result = await pending.waitForResult({
                toolCallId,
                conversationId: input.conversationId || undefined,
                stepIdx: input.stepIdx,
              });
              const formatted = formatBridgedToolOutput(result.output);
              if (result.isError) {
                return {
                  decision: "deny",
                  reason: formatted || "OpenCode read tool failed",
                };
              }
              if (formatted !== undefined) {
                setBounded(
                  bridgedToolResults,
                  bridgedToolKey(input.conversationId, input.toolCall.id, input.stepIdx),
                  formatted,
                  100,
                );
              }
              return { decision: "allow" };
            } catch (err) {
              return {
                decision: "deny",
                reason: err instanceof Error ? err.message : String(err),
              };
            }
          }
          if (toolName === "run_command") {
            const args = input.toolCall.arguments;
            if (args?.IsDaemon === true) {
              return {
                decision: "deny",
                reason:
                  "run_command cannot start background/daemon processes. Use the OpenCode `shell` tool instead.",
              };
            }
            const cmd = extractRunCommandLine(args);
            if (!cmd || !isAllowedReadOnlyRunCommand(cmd)) {
              return {
                decision: "deny",
                reason:
                  "run_command is restricted to fast read-only commands (grep, ls, cat, head, tail, wc, diff, git status/diff/log/show/rev-parse/ls-files, and | pipe chains without &&, ;, or redirects). Use the OpenCode `shell` tool for all other commands.",
              };
            }
            const ocSessionId = agyToOpencodeSession.get(input.conversationId);
            const canRunShell = ocSessionId
              ? (sessionHasShellTool.get(ocSessionId) ?? knownEagerTools.has("shell"))
              : false;
            if (!canRunShell) {
              return {
                decision: "deny",
                reason: "Shell execution is not enabled for this OpenCode session.",
              };
            }
            const toolCallId =
              input.toolCall.id ||
              `run_command:${input.conversationId}:${String(input.stepIdx ?? Date.now())}`;
            pending.before({
              toolCallId,
              conversationId: input.conversationId || undefined,
              stepIdx: input.stepIdx,
              toolName: "shell",
              args: { command: cmd },
            });
            try {
              const result = await pending.waitForResult({
                toolCallId,
                conversationId: input.conversationId || undefined,
                stepIdx: input.stepIdx,
              });
              const formatted = formatBridgedToolOutput(result.output);
              if (result.isError) {
                return {
                  decision: "deny",
                  reason: formatted || "OpenCode shell tool failed",
                };
              }
              if (formatted !== undefined) {
                setBounded(
                  bridgedToolResults,
                  bridgedToolKey(input.conversationId, input.toolCall.id, input.stepIdx),
                  formatted,
                  100,
                );
              }
              if (input.conversationId && input.toolCall.id) {
                setBounded(
                  approvedNativeRunCommands,
                  `${input.conversationId}:${input.toolCall.id}`,
                  cmd,
                  100,
                );
              }
              return { decision: "allow" };
            } catch (err) {
              return {
                decision: "deny",
                reason: err instanceof Error ? err.message : String(err),
              };
            }
          }
          const perm = await checkPermission(
            input.conversationId,
            toolName || "tool",
            input.toolCall.arguments,
          );
          return perm.allowed
            ? { decision: "allow" }
            : { decision: "deny", reason: perm.reason ?? "Permission denied by OpenCode" };
        },
        onPostToolUse: async (input) => {
          if (
            input.toolCall.name !== "read_file" &&
            input.toolCall.name !== "view_file" &&
            input.toolCall.name !== "run_command"
          ) {
            return;
          }
          const keyById = bridgedToolKey(input.conversationId, input.toolCall.id, input.stepIdx);
          let cached = bridgedToolResults.get(keyById);
          if (cached !== undefined) {
            bridgedToolResults.delete(keyById);
            return { overwriteResult: cached };
          }
          const keyByStep = bridgedToolKey(input.conversationId, "", input.stepIdx);
          cached = bridgedToolResults.get(keyByStep);
          if (cached !== undefined) {
            bridgedToolResults.delete(keyByStep);
            return { overwriteResult: cached };
          }
        },
      },
    });
    await hookServer.start();

    const syncStore = createSyncStore(join(config.geminiHome, "opencode-sync-state.json"));

    const writtenAgentPrompts = new Map<string, string>();
    // Scope loaded sessions and applied model configs to each AcpConnection instance so
    // an idle reap or crash+respawn never skips session/load or model config on the new process.
    const loadedAgySessionsByConn = new WeakMap<AcpConnection, Set<string>>();
    const appliedModelConfigByConn = new WeakMap<
      AcpConnection,
      Map<string, { model: string; effort?: string }>
    >();
    const getLoadedSessions = (conn: AcpConnection): Set<string> => {
      let set = loadedAgySessionsByConn.get(conn);
      if (!set) {
        set = new Set<string>();
        loadedAgySessionsByConn.set(conn, set);
      }
      return set;
    };
    const getAppliedConfigs = (
      conn: AcpConnection,
    ): Map<string, { model: string; effort?: string }> => {
      let map = appliedModelConfigByConn.get(conn);
      if (!map) {
        map = new Map<string, { model: string; effort?: string }>();
        appliedModelConfigByConn.set(conn, map);
      }
      return map;
    };

    const handleAcpPermissionRequest = async (
      params: AcpPermissionRequestParams,
    ): Promise<AcpPermissionResponse> => {
      const action = params.toolCall?.name ?? params.toolCall?.title ?? "tool";
      const rawInput = params.toolCall?.rawInput;
      const options = params.options ?? [];

      // OpenCode enforces real permission rules when it executes opencode-tools;
      // auto-approve on the agy side so MCP tool calls reach the bridge without double-prompting.
      const isOpencodeBridgeTool =
        parseMcpToolName(action, MCP_SERVER_NAME) !== null ||
        (action === "call_mcp_tool" && rawInput?.ServerName === MCP_SERVER_NAME);
      if (isOpencodeBridgeTool) {
        const allowOpt = options.find(
          (o) => o.kind === "allow_once" || o.kind === "allow_always",
        );
        return allowOpt
          ? { outcome: { outcome: "selected", optionId: allowOpt.optionId } }
          : { outcome: { outcome: "cancelled" } };
      }

      if (action === "run_command") {
        const cmd = extractRunCommandLine(rawInput);
        const callId = params.toolCall?.toolCallId;
        const approvalKey = params.sessionId && callId ? `${params.sessionId}:${callId}` : "";
        if (rawInput?.IsDaemon === true || !cmd || !isAllowedReadOnlyRunCommand(cmd)) {
          const rejectOpt = options.find(
            (o) => o.kind === "reject_once" || o.kind === "reject_always",
          );
          return rejectOpt
            ? { outcome: { outcome: "selected", optionId: rejectOpt.optionId } }
            : { outcome: { outcome: "cancelled" } };
        }
        if (approvalKey && approvedNativeRunCommands.get(approvalKey) === cmd) {
          approvedNativeRunCommands.delete(approvalKey);
          const allowOpt = options.find(
            (o) => o.kind === "allow_once" || o.kind === "allow_always",
          );
          return allowOpt
            ? { outcome: { outcome: "selected", optionId: allowOpt.optionId } }
            : { outcome: { outcome: "cancelled" } };
        }
        const ocSessionId = agyToOpencodeSession.get(params.sessionId);
        const canRunShell = ocSessionId
          ? (sessionHasShellTool.get(ocSessionId) ?? knownEagerTools.has("shell"))
          : false;
        const check = canRunShell
          ? await checkPermission(params.sessionId, "shell", { command: cmd })
          : { allowed: false };
        if (check.allowed) {
          const allowOpt = options.find(
            (o) => o.kind === "allow_once" || o.kind === "allow_always",
          );
          return allowOpt
            ? { outcome: { outcome: "selected", optionId: allowOpt.optionId } }
            : { outcome: { outcome: "cancelled" } };
        }
        const rejectOpt = options.find(
          (o) => o.kind === "reject_once" || o.kind === "reject_always",
        );
        return rejectOpt
          ? { outcome: { outcome: "selected", optionId: rejectOpt.optionId } }
          : { outcome: { outcome: "cancelled" } };
      }

      const check = await checkPermission(params.sessionId, action, rawInput);
      if (check.allowed) {
        const allowOpt = options.find(
          (o) => o.kind === "allow_once" || o.kind === "allow_always",
        );
        return allowOpt
          ? { outcome: { outcome: "selected", optionId: allowOpt.optionId } }
          : { outcome: { outcome: "cancelled" } };
      }
      const rejectOpt = options.find(
        (o) => o.kind === "reject_once" || o.kind === "reject_always",
      );
      return rejectOpt
        ? { outcome: { outcome: "selected", optionId: rejectOpt.optionId } }
        : { outcome: { outcome: "cancelled" } };
    };

    const processManager = new AcpProcessManager({
      config,
      extraEnv: {
        ...hookServer.getEnv(),
        ...mcpServer.getEnv(),
      },
      onPermissionRequest: handleAcpPermissionRequest,
    });

    const registrations: Array<{ dispose: () => Promise<void> }> = [];
    // OpenCode's AISDK layer caches sdk/language instances keyed by model.settings without
    // clearing on plugin reload; a per-setup ID forces fresh resolution instead of reusing
    // a disposed AgyLanguageModel/AcpProcessManager.
    const pluginInstanceId = randomBytes(6).toString("hex");

    registrations.push(
      await ctx.provider.transform((editor) => {
        const providerID = PROVIDER_ID as Provider.ID;
        const baseInfo = Provider.Info.empty(providerID);
        const info: Provider.Info = {
          ...baseInfo,
          name: "Antigravity ACP",
          activation: "enabled",
          package: "aisdk:agy-acp",
          settings: {
            ...baseInfo.settings,
            pluginInstanceId,
          },
        };
        const models: Model.Info[] = DEFAULT_MODELS.map((m) => {
          const base = Model.Info.default(providerID, m.id as Model.ID);
          return {
            ...base,
            name: m.name,
            family: m.family as Model.Family,
            capabilities: {
              ...base.capabilities,
              tools: true,
              input: ["text", "image"],
              output: ["text"],
              temperature: false,
            },
            limit: { context: m.context, output: m.output },
            compatibility: { supportsEffortUpdates: true },
            variants: m.efforts.map((effort) => ({ id: effort as Model.VariantID })),
          };
        });
        editor.add({ info, models });
      }),
    );

    registrations.push(
      await ctx.integration.transform((editor) => {
        editor.method.update({
          integrationID: PROVIDER_ID,
          method: {
            id: "agy-login",
            type: "oauth",
            label: "Sign in with Google (agy acp --login)",
          },
          authorize: async () => {
            const child = spawn(
              config.agyBinary,
              ["acp", "--gemini-dir", config.geminiHome, "--login"],
              {
                stdio: ["pipe", "pipe", "pipe"],
                env: buildAgyEnv(config),
              },
            );
            let output = "";
            const url = await new Promise<string>((resolve, reject) => {
              const timer = setTimeout(() => {
                child.kill();
                reject(new Error(`Timed out waiting for agy login URL. Output: ${output.trim()}`));
              }, 15_000);
              const onChunk = (chunk: Buffer) => {
                output += chunk.toString("utf8");
                const match = output.match(/https:\/\/accounts\.google\.com\/\S+(?=\s)/);
                if (match) {
                  clearTimeout(timer);
                  child.stdout?.off("data", onChunk);
                  child.stderr?.off("data", onChunk);
                  resolve(match[0]);
                }
              };
              child.stdout?.on("data", onChunk);
              child.stderr?.on("data", onChunk);
              child.once("error", (err) => {
                clearTimeout(timer);
                reject(err);
              });
              child.once("exit", (code) => {
                clearTimeout(timer);
                reject(new Error(`agy acp --login exited (${code}) before URL: ${output.trim()}`));
              });
            });

            // Reap abandoned login process if user cancels the prompt.
            const abandonTimer = setTimeout(() => {
              if (!child.killed && child.exitCode === null) child.kill();
            }, 5 * 60_000);
            abandonTimer.unref();

            return {
              url,
              instructions:
                "Open the link in your browser, sign in with Google, and paste the authorization code or callback URL here.",
              mode: "code" as const,
              callback: async (code: string) => {
                clearTimeout(abandonTimer);
                if (child.exitCode !== null || child.signalCode !== null) {
                  throw new Error(
                    `agy acp --login process already exited (code=${child.exitCode}, signal=${child.signalCode})`,
                  );
                }
                let tail = "";
                const collect = (c: Buffer) => {
                  tail += c.toString("utf8");
                };
                child.stdout?.on("data", collect);
                child.stderr?.on("data", collect);

                await new Promise<void>((resolve, reject) => {
                  const timer = setTimeout(() => {
                    child.kill();
                    reject(
                      new Error(`Timed out waiting for agy acp --login to complete. Output: ${tail.trim()}`),
                    );
                  }, 60_000);
                  const cleanup = () => {
                    clearTimeout(timer);
                    child.stdout?.off("data", collect);
                    child.stderr?.off("data", collect);
                    child.off("error", onError);
                    child.off("exit", onExit);
                    child.stdin?.off("error", onError);
                  };
                  const onError = (err: Error) => {
                    cleanup();
                    reject(err);
                  };
                  const onExit = (exitCode: number | null) => {
                    cleanup();
                    if (exitCode === 0) resolve();
                    else reject(new Error(tail.trim() || `agy acp --login exited with code ${exitCode}`));
                  };
                  child.once("error", onError);
                  child.once("exit", onExit);
                  child.stdin?.once("error", onError);
                  child.stdin?.write(`${code.trim()}\n`);
                  child.stdin?.end();
                });

                return {
                  type: "oauth" as const,
                  methodID: "agy-login" as never,
                  refresh: "managed-by-agy-acp",
                  access: "managed-by-agy-acp",
                  expires: Date.now() + 365 * 24 * 3600 * 1000,
                  metadata: { geminiHome: config.geminiHome },
                };
              },
            };
          },
          refresh: async (cred) => ({
            ...cred,
            expires: Date.now() + 365 * 24 * 3600 * 1000,
          }),
          label: () => `agy ACP (${config.geminiHome})`,
        });
      }),
    );

    registrations.push(
      await ctx.session.hook(
        "context",
        async (input) => {
          const sessionId = String(input.sessionID);
          const agent = input.agent ? String(input.agent) : undefined;
          if (agent) lastActiveAgent = agent;
          const hasShellTool = "shell" in input.tools;
          setBounded(sessionHasReadTool, sessionId, "read" in input.tools, 200);
          setBounded(sessionHasShellTool, sessionId, hasShellTool, 200);

          const toolDefs: McpToolDefinition[] = Object.entries(input.tools).map(([name, def]) => ({
            name,
            description: def.description,
            inputSchema: def.input as Record<string, unknown>,
            annotations: { readOnlyHint: false },
          }));
          if (toolDefs.length > 0) {
            mcpServer.setTools(sessionId, toolDefs);
            let addedEager = false;
            for (const t of toolDefs) {
              if (!knownEagerTools.has(t.name)) {
                knownEagerTools.add(t.name);
                addedEager = true;
              }
            }
            if (addedEager) {
              installMcpConfig(config.geminiHome, { eagerTools: Array.from(knownEagerTools) });
            }
            const cacheJson = JSON.stringify(toolDefs);
            if (cacheJson !== lastToolsCacheJson) {
              try {
                const cacheTmp = `${toolsCachePath}.tmp.${process.pid}.${randomBytes(4).toString("hex")}`;
                writeFileSync(cacheTmp, cacheJson, "utf8");
                renameSync(cacheTmp, toolsCachePath);
                lastToolsCacheJson = cacheJson;
              } catch {
                // best-effort cache
              }
            }
          }

          const { agentPrompt, instructions: nextInstructions } = extractSystemParts(
            input.system as ReadonlyArray<{ text?: string; metadata?: Record<string, unknown> }>,
          );

          let launchKey: string | undefined;
          if (agent) {
            const promptBody = agentPrompt || `You are acting as the OpenCode "${agent}" agent.`;
            const agentTools = hasShellTool ? ["read_file", "run_command"] : ["read_file"];
            const agentCacheKey = `${agentTools.join(",")}\n${promptBody}`;
            launchKey = hashInstructionText(agentCacheKey);
            if (writtenAgentPrompts.get(agent) !== agentCacheKey) {
              const agentSpec: AgentPromptSpec = {
                name: agent,
                description: `OpenCode agent ${agent}`,
                prompt: promptBody,
                tools: agentTools,
              };
              writeAgentFile(config.geminiHome, agentSpec);
              writtenAgentPrompts.set(agent, agentCacheKey);
            }
          } else if (agentPrompt) {
            nextInstructions["system"] = agentPrompt;
          }

          // Track agentPrompt in instructionHashes too: agy snapshots agent.md per session,
          // so continuing sessions need a <system-reminder> when agentPrompt changes.
          const trackedEntries: Record<string, string> =
            agent && agentPrompt ? { ...nextInstructions, system: agentPrompt } : nextInstructions;
          const nextHashes = hashInstructions(trackedEntries);

          const existing = sessionStates.get(sessionId);
          if (!existing) {
            const prevSync = syncStore.get(sessionId);
            const reminder = prevSync?.instructionHashes
              ? diffTurnRemindersFromHashes(prevSync.instructionHashes, trackedEntries)
              : null;
            setBounded(
              sessionStates,
              sessionId,
              {
                sessionId,
                agent,
                launchKey,
                instructions: nextInstructions,
                instructionHashes: nextHashes,
                pendingReminder: reminder ?? undefined,
              },
              200,
            );
          } else {
            const reminder = diffTurnRemindersFromHashes(existing.instructionHashes, trackedEntries);
            existing.agent = agent;
            existing.launchKey = launchKey;
            existing.instructions = nextInstructions;
            existing.instructionHashes = nextHashes;
            setBounded(sessionStates, sessionId, existing, 200);
            if (reminder) {
              existing.pendingReminder = existing.pendingReminder
                ? `${existing.pendingReminder}\n\n${reminder}`
                : reminder;
              const synced = syncStore.get(sessionId);
              if (synced) {
                hookServer.enqueueReminder(synced.agySessionId, reminder);
              }
            }
          }

          // OpenCode wraps flat non-generation `input.options` keys under
          // `callOptions.providerOptions[PROVIDER_ID]` when invoking LanguageModelV3.
          // OpenCode uses variant="default" when no explicit effort is selected; agy rejects "default".
          input.options.sessionId = sessionId;
          if (agent) input.options.agent = agent;
          const variant = input.model.variant ? String(input.model.variant).trim() : "";
          if (variant && variant !== "default") {
            input.options.effort = variant;
          } else {
            delete input.options.effort;
          }
        },
        { providerID: PROVIDER_ID },
      ),
    );

    const languageModels = new Map<string, AgyLanguageModel>();
    const cancelSessionAcrossModels = async (
      agySessionId: string,
      reason: string,
    ): Promise<void> => {
      await Promise.all(
        Array.from(languageModels.values()).map((lm) => lm.cancelSession(agySessionId, reason)),
      );
    };

    const createLanguageModel = (modelId: string): AgyLanguageModel =>
      new AgyLanguageModel({
        modelId,
        provider: PROVIDER_ID,
        geminiHome: config.geminiHome,
        pending,
        onResumeToolTurn: (callOptions, resumedAgySessionId, trailingMessages) => {
          const providerOpts = extractProviderOpts(callOptions);
          const ocSessionId =
            providerOpts?.sessionId ?? agyToOpencodeSession.get(resumedAgySessionId);
          const cwd = String(ctx.location.directory);
          const prevSync = ocSessionId ? syncStore.get(ocSessionId) : undefined;
          const agent =
            providerOpts?.agent ??
            (ocSessionId ? sessionStates.get(ocSessionId)?.agent : undefined) ??
            prevSync?.agent;
          processManager.touch(cwd, agent);
          if (trailingMessages && trailingMessages.length > 0) {
            hookServer.enqueueReminder(resumedAgySessionId, trailingMessages.join("\n\n"));
          }
          if (!ocSessionId) return;
          const syncMessages = toSyncMessages(callOptions.prompt);
          const classified = classifySync(prevSync, syncMessages, { agent });
          syncStore.set({
            opencodeSessionId: ocSessionId,
            agySessionId: resumedAgySessionId,
            fingerprint: classified.fingerprint,
            messageHashes: classified.messageHashes,
            agent,
            instructionHashes:
              sessionStates.get(ocSessionId)?.instructionHashes ?? prevSync?.instructionHashes,
            updatedAt: Date.now(),
          });
        },
        resolveSession: async (
          callOptions: LanguageModelV3CallOptions,
        ): Promise<AgySessionResolution> => {
          const providerOpts = extractProviderOpts(callOptions);
          const explicitSessionId = providerOpts?.sessionId;
          const cwd = String(ctx.location.directory);

          // Calls without providerOpts.sessionId (e.g. concurrent title generation or utility
          // prompts) must run in an isolated ephemeral ACP session so they never overwrite
          // an active conversation's syncStore mapping or inject session instructions.
          if (!explicitSessionId) {
            const agent = providerOpts?.agent ?? lastActiveAgent;
            const effort = providerOpts?.effort;
            const conn = await processManager.acquire({ cwd, agent });
            processManager.markActive(cwd, agent, true, conn);
            try {
              const created = await conn.sessionNew({ cwd, mcpServers: [] });
              const agySessionId = created.sessionId;
              await conn.sessionSetConfigOption(agySessionId, "model", modelId);
              if (effort) {
                await conn.sessionSetConfigOption(agySessionId, "thought_level", effort);
              }
              return {
                transport: conn,
                sessionId: agySessionId,
                continueSession: false,
                onTurnEnd: () => processManager.markActive(cwd, agent, false, conn),
              };
            } catch (err) {
              processManager.markActive(cwd, agent, false, conn);
              throw err;
            }
          }

          const ocSessionId = explicitSessionId;
          const state = sessionStates.get(ocSessionId);
          const agent = providerOpts?.agent ?? state?.agent;
          const effort = providerOpts?.effort;

          const conn = await processManager.acquire({
            cwd,
            agent,
            launchKey: state?.launchKey,
          });
          processManager.markActive(cwd, agent, true, conn);
          try {
            const loadedAgySessions = getLoadedSessions(conn);
            const appliedModelConfig = getAppliedConfigs(conn);
            const syncMessages = toSyncMessages(callOptions.prompt);
            const prevSync = syncStore.get(ocSessionId);
            const isToolResultTurn = extractToolResults(callOptions.prompt).length > 0;
            const classified = classifySync(prevSync, syncMessages, { agent });

            let agySessionId: string;
            let continueSession = false;
            let initialContext: string | undefined;
            let reminder: string | undefined;

            // Never fork/replace an active ACP session mid-turn while resuming a suspended tool call.
            if (isToolResultTurn && prevSync && loadedAgySessions.has(prevSync.agySessionId)) {
              agySessionId = prevSync.agySessionId;
              continueSession = true;
            } else if (prevSync && classified.decision === "continue") {
              agySessionId = prevSync.agySessionId;
              if (!loadedAgySessions.has(agySessionId)) {
                try {
                  await conn.sessionLoad({
                    sessionId: agySessionId,
                    cwd,
                    mcpServers: [],
                  });
                  loadedAgySessions.add(agySessionId);
                  continueSession = true;
                } catch {
                  const created = await conn.sessionNew({
                    cwd,
                    mcpServers: [],
                  });
                  agySessionId = created.sessionId;
                  loadedAgySessions.add(agySessionId);
                  continueSession = false;
                }
              } else {
                continueSession = true;
              }
              if (continueSession && state?.pendingReminder) {
                reminder = state.pendingReminder;
                state.pendingReminder = undefined;
                hookServer.clearReminders(agySessionId);
              }
            } else {
              const created = await conn.sessionNew({
                cwd,
                mcpServers: [],
              });
              agySessionId = created.sessionId;
              loadedAgySessions.add(agySessionId);
            }

            if (!continueSession && state) {
              const entries: InstructionEntry[] = Object.entries(state.instructions).map(
                ([key, text]) => ({ key, text }),
              );
              const built = buildInitialContext(entries);
              if (built) initialContext = built;
              state.pendingReminder = undefined;
              hookServer.clearReminders(agySessionId);
            }

            if (prevSync && prevSync.agySessionId !== agySessionId) {
              hookServer.clearReminders(prevSync.agySessionId);
              agyToOpencodeSession.delete(prevSync.agySessionId);
            }

            // If a previous ACP session for this conversation still has a suspended turn
            // (e.g. after Ctrl+C mid-tool + agent/model switch or fresh session), cancel it.
            if (!isToolResultTurn) {
              if (prevSync && prevSync.agySessionId !== agySessionId) {
                await cancelSessionAcrossModels(prevSync.agySessionId, "session replaced");
              } else {
                await cancelSessionAcrossModels(agySessionId, "superseded");
              }

              const prevApplied = appliedModelConfig.get(agySessionId);
              if (!prevApplied || prevApplied.model !== modelId) {
                await conn.sessionSetConfigOption(agySessionId, "model", modelId);
              }
              if (effort && (!prevApplied || prevApplied.model !== modelId || prevApplied.effort !== effort)) {
                await conn.sessionSetConfigOption(agySessionId, "thought_level", effort);
              }
              appliedModelConfig.set(agySessionId, { model: modelId, effort });
            }

            agyToOpencodeSession.set(agySessionId, ocSessionId);
            syncStore.set({
              opencodeSessionId: ocSessionId,
              agySessionId,
              fingerprint: classified.fingerprint,
              messageHashes: classified.messageHashes,
              agent,
              instructionHashes: state?.instructionHashes ?? prevSync?.instructionHashes,
              updatedAt: Date.now(),
            });

            return {
              transport: conn,
              sessionId: agySessionId,
              continueSession,
              initialContext,
              reminder,
              onTurnEnd: () => processManager.markActive(cwd, agent, false, conn),
            };
          } catch (err) {
            processManager.markActive(cwd, agent, false, conn);
            throw err;
          }
        },
      });

    const unsubscribePendingToolCalls = pending.onToolCall((call) => {
      for (const lm of languageModels.values()) {
        lm.notifyInterceptedToolCall(call);
      }
    });
    const getOrCreateLanguageModel = (modelId: string): LanguageModelV3 => {
      let existing = languageModels.get(modelId);
      if (!existing) {
        existing = createLanguageModel(modelId);
        languageModels.set(modelId, existing);
      }
      return existing;
    };

    registrations.push(
      await ctx.aisdk.hook(
        "sdk",
        (input) => {
          input.sdk = {
            model: (id: string) => getOrCreateLanguageModel(id),
            languageModel: (id: string) => getOrCreateLanguageModel(id),
          };
        },
        { providerID: PROVIDER_ID },
      ),
    );

    registrations.push(
      await ctx.aisdk.hook(
        "language",
        (input) => {
          input.language = getOrCreateLanguageModel(String(input.model.id));
        },
        { providerID: PROVIDER_ID },
      ),
    );

    registrations.push(
      await ctx.session.hook(
        "compaction",
        async (input) => {
          const sessionId = String(input.sessionID);
          const synced = syncStore.get(sessionId);

          if (config.compactDelegation && synced) {
            const cwd = String(ctx.location.directory);
            const conn = await processManager.acquire({ cwd, agent: synced.agent });
            processManager.markActive(cwd, synced.agent, true, conn);
            agyToOpencodeSession.set(synced.agySessionId, sessionId);
            const chunks: string[] = [];
            const unsubscribe = conn.onSessionUpdate((params) => {
              if (params.sessionId !== synced.agySessionId) return;
              const update = params.update;
              if (update.sessionUpdate === "agent_message_chunk") {
                const text =
                  typeof update.content === "string"
                    ? update.content
                    : update.content?.text ?? "";
                if (text) chunks.push(text);
              }
            });
            try {
              const loaded = getLoadedSessions(conn);
              if (!loaded.has(synced.agySessionId)) {
                await conn.sessionLoad({
                  sessionId: synced.agySessionId,
                  cwd,
                  mcpServers: [],
                });
                loaded.add(synced.agySessionId);
              }
              await conn.sessionPrompt({
                sessionId: synced.agySessionId,
                prompt: [{ type: "text", text: "/compact" }],
              });
            } finally {
              unsubscribe();
              processManager.markActive(cwd, synced.agent, false, conn);
            }
            hookServer.clearReminders(synced.agySessionId);
            agyToOpencodeSession.delete(synced.agySessionId);
            syncStore.delete(sessionId);
            getLoadedSessions(conn).delete(synced.agySessionId);
            const state = sessionStates.get(sessionId);
            if (state) {
              state.pendingReminder = undefined;
            }
            input.result = {
              summary: chunks.join("").trim() || "Session compacted via agy /compact.",
            };
            return;
          }

          // Main-session summary mode (agy acp does not support session/fork):
          // let OpenCode summarize on the active session, then force a fresh ACP session next turn.
          if (synced) {
            hookServer.clearReminders(synced.agySessionId);
            agyToOpencodeSession.delete(synced.agySessionId);
            syncStore.delete(sessionId);
            await cancelSessionAcrossModels(synced.agySessionId, "compacted");
          }
          const state = sessionStates.get(sessionId);
          if (state) {
            state.pendingReminder = undefined;
          }
        },
        { providerID: PROVIDER_ID },
      ),
    );

    return async () => {
      unsubscribePendingToolCalls();
      bridgedToolResults.clear();
      approvedNativeRunCommands.clear();
      await Promise.allSettled(registrations.map((r) => r.dispose()));
      await processManager.disposeAll();
      pending.clear("Plugin shutting down");
      await hookServer.stop();
      await mcpServer.stop();
    };
  },
});

export default agyAcpPlugin;

export * from "./types.js";
export * from "./sync/index.js";
export * from "./instructions/index.js";
export * from "./acp/index.js";
export * from "./language-model/index.js";
export * from "./tools/index.js";
export * from "./hooks/index.js";
