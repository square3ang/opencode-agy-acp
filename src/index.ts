import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { Model, Plugin, Provider } from "@opencode/plugin";
import type { LanguageModelV3, LanguageModelV3CallOptions } from "@ai-sdk/provider";
import type {
  AgentPromptSpec,
  AgyProviderConfig,
  InstructionEntry,
  InstructionState,
  SyncMessage,
} from "./types.js";
import {
  AcpProcessManager,
  buildAgyEnv,
  type AcpPermissionRequestParams,
  type AcpPermissionResponse,
} from "./acp/index.js";
import { AgyLanguageModel, type AgySessionResolution } from "./language-model/index.js";
import {
  McpToolServer,
  MCP_SERVER_NAME,
  createPendingToolStore,
  parseMcpToolName,
  type McpToolDefinition,
} from "./tools/index.js";
import { HookServer, installHooksPlugin } from "./hooks/index.js";
import { classifySync, createSyncStore } from "./sync/index.js";
import {
  buildInitialContext,
  diffTurnReminders,
  ensureIsolatedGeminiHome,
  stripEnvAndDateLines,
  writeAgentFile,
} from "./instructions/index.js";

export const PROVIDER_ID = "agy-acp";
export const PLUGIN_ID = "agy-acp-provider";

const DEFAULT_MODELS: ReadonlyArray<{
  id: string;
  name: string;
  context: number;
  output: number;
  efforts: ReadonlyArray<"low" | "medium" | "high" | "xhigh">;
}> = [
  { id: "gemini-4-neon", name: "Gemini 4 Neon", context: 1_000_000, output: 65_536, efforts: ["low", "medium", "high", "xhigh"] },
  { id: "gemini-4-carbon", name: "Gemini 4 Carbon", context: 1_000_000, output: 65_536, efforts: ["low", "medium", "high"] },
  { id: "gemini-4-hydrogen", name: "Gemini 4 Hydrogen", context: 1_000_000, output: 65_536, efforts: ["low", "medium", "high", "xhigh"] },
  { id: "claude-opus-5-5", name: "Claude Opus 5.5", context: 200_000, output: 64_000, efforts: ["low", "medium", "high"] },
  { id: "claude-sonnet-5-5", name: "Claude Sonnet 5.5", context: 200_000, output: 64_000, efforts: ["low", "medium", "high"] },
];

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
  instructions: Record<string, string>;
  instructionState: InstructionState;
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
  return prompt.map((msg) => ({ role: msg.role, content: msg.content }));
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
  const candidates = [args.path, args.file_path, args.filePath, args.command, args.cwd, args.url];
  return candidates.filter((v): v is string => typeof v === "string" && v.length > 0);
}

interface SharedBridgeRuntime {
  pending: ReturnType<typeof createPendingToolStore>;
  mcpServer: McpToolServer;
  hookServer: HookServer;
  refCount: number;
}

const sharedBridgeRuntimes = new Map<string, Promise<SharedBridgeRuntime>>();

async function acquireSharedBridge(config: AgyProviderConfig): Promise<SharedBridgeRuntime> {
  let promise = sharedBridgeRuntimes.get(config.geminiHome);
  if (!promise) {
    promise = (async () => {
      ensureIsolatedGeminiHome(config.geminiHome);
      await installHooksPlugin(config.geminiHome);

      const pending = createPendingToolStore();
      const mcpServer = new McpToolServer({ pending, debug: config.debug });

      // Preload cached OpenCode tool definitions so tools/list is never empty
      // if agy acp connects immediately after an OpenCode service restart.
      const toolsCachePath = join(config.geminiHome, "opencode-tools-cache.json");
      if (existsSync(toolsCachePath)) {
        try {
          const cached = JSON.parse(readFileSync(toolsCachePath, "utf8")) as McpToolDefinition[];
          if (Array.isArray(cached) && cached.length > 0) {
            mcpServer.setTools("__cached__", cached);
          }
        } catch {
          // ignore corrupt cache
        }
      }

      await mcpServer.start();

      // Register opencode-tools once in isolated <geminiHome>/config/mcp_config.json so all
      // workspaces in this OpenCode process share one stable MCP endpoint and PendingToolStore.
      writeFileSync(
        join(config.geminiHome, "config", "mcp_config.json"),
        JSON.stringify(
          {
            mcpServers: {
              "opencode-tools": {
                url: mcpServer.getUrl(),
                headers: {
                  Authorization: `Bearer ${mcpServer.getToken()}`,
                },
              },
            },
          },
          null,
          2,
        ) + "\n",
        "utf8",
      );

      const hookToken = randomBytes(24).toString("hex");
      const socketPath = resolveSocketPath(config.geminiHome);
      const hookServer = new HookServer({
        socketPath,
        token: hookToken,
        pending,
        debug: config.debug,
      });
      await hookServer.start();

      return { pending, mcpServer, hookServer, refCount: 0 };
    })();
    sharedBridgeRuntimes.set(config.geminiHome, promise);
    promise.catch(() => {
      if (sharedBridgeRuntimes.get(config.geminiHome) === promise) {
        sharedBridgeRuntimes.delete(config.geminiHome);
      }
    });
  }
  const runtime = await promise;
  runtime.refCount += 1;
  return runtime;
}

async function releaseSharedBridge(geminiHome: string, runtime: SharedBridgeRuntime): Promise<void> {
  runtime.refCount -= 1;
  if (runtime.refCount > 0) return;
  sharedBridgeRuntimes.delete(geminiHome);
  runtime.pending.clear("Plugin shutting down");
  await runtime.hookServer.stop();
  await runtime.mcpServer.stop();
}

const agyAcpPlugin: Plugin.Plugin = Plugin.define({
  id: PLUGIN_ID,
  async setup(ctx) {
    const config = resolveConfig(ctx.options as Record<string, unknown> | undefined);
    const sharedBridge = await acquireSharedBridge(config);
    const { pending, mcpServer, hookServer } = sharedBridge;

    const syncStore = createSyncStore(join(config.geminiHome, "opencode-sync-state.json"));

    const sessionStates = new Map<string, SessionRuntimeState>();
    const agyToOpencodeSession = new Map<string, string>();
    const writtenAgentPrompts = new Map<string, string>();
    const loadedAgySessions = new Set<string>();
    const appliedModelConfig = new Map<string, { model: string; effort?: string }>();
    let lastActiveSessionId: string | undefined;

    const checkPermission = async (
      conversationId: string,
      action: string,
      args?: Record<string, unknown>,
    ): Promise<{ allowed: boolean; reason?: string }> => {
      const ocSessionId = agyToOpencodeSession.get(conversationId) ?? lastActiveSessionId;
      if (!ocSessionId) {
        return { allowed: true };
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
      extraEnv: hookServer.getEnv(),
      onPermissionRequest: handleAcpPermissionRequest,
    });

    const registrations: Array<{ dispose: () => Promise<void> }> = [];

    registrations.push(
      await ctx.provider.transform((editor) => {
        const providerID = PROVIDER_ID as Provider.ID;
        const baseInfo = Provider.Info.empty(providerID);
        const info: Provider.Info = {
          ...baseInfo,
          name: "Antigravity ACP",
          activation: "enabled",
          package: "aisdk:agy-acp",
        };
        const models: Model.Info[] = DEFAULT_MODELS.map((m) => {
          const base = Model.Info.default(providerID, m.id as Model.ID);
          return {
            ...base,
            name: m.name,
            capabilities: {
              ...base.capabilities,
              tools: true,
              input: ["text", "image"],
              output: ["text"],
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
                const match = output.match(/https:\/\/accounts\.google\.com\/\S+/);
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
                let tail = "";
                const collect = (c: Buffer) => {
                  tail += c.toString("utf8");
                };
                child.stdout?.on("data", collect);
                child.stderr?.on("data", collect);

                await new Promise<void>((resolve, reject) => {
                  child.once("error", reject);
                  child.once("exit", (exitCode) => {
                    if (exitCode === 0) resolve();
                    else reject(new Error(tail.trim() || `agy acp --login exited with code ${exitCode}`));
                  });
                  child.stdin?.write(`${code.trim()}\n`);
                  child.stdin?.end();
                });

                return {
                  type: "oauth" as const,
                  methodID: "agy-login" as never,
                  refresh: "managed-by-agy-acp",
                  access: "managed-by-agy-acp",
                  expires: Math.floor(Date.now() / 1000) + 365 * 24 * 3600,
                  metadata: { geminiHome: config.geminiHome },
                };
              },
            };
          },
          refresh: async (cred) => ({
            ...cred,
            expires: Math.floor(Date.now() / 1000) + 365 * 24 * 3600,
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
          lastActiveSessionId = sessionId;

          const toolDefs: McpToolDefinition[] = Object.entries(input.tools).map(([name, def]) => ({
            name,
            description: def.description,
            inputSchema: def.input as Record<string, unknown>,
            annotations: { readOnlyHint: false },
          }));
          if (toolDefs.length > 0) {
            mcpServer.setTools(sessionId, toolDefs);
            try {
              writeFileSync(
                join(config.geminiHome, "opencode-tools-cache.json"),
                JSON.stringify(toolDefs),
                "utf8",
              );
            } catch {
              // best-effort cache
            }
          }

          const { agentPrompt, instructions: nextInstructions } = extractSystemParts(
            input.system as ReadonlyArray<{ text?: string; metadata?: Record<string, unknown> }>,
          );

          if (agent) {
            const promptBody = agentPrompt || `You are acting as the OpenCode "${agent}" agent.`;
            if (writtenAgentPrompts.get(agent) !== promptBody) {
              const agentSpec: AgentPromptSpec = {
                name: agent,
                description: `OpenCode agent ${agent}`,
                prompt: promptBody,
                tools: [],
              };
              writeAgentFile(config.geminiHome, agentSpec);
              writtenAgentPrompts.set(agent, promptBody);
            }
          } else if (agentPrompt) {
            nextInstructions["system"] = agentPrompt;
          }
          const existing = sessionStates.get(sessionId);
          if (!existing) {
            sessionStates.set(sessionId, {
              sessionId,
              agent,
              instructions: nextInstructions,
              instructionState: {
                agent,
                entries: nextInstructions,
                pendingReminders: [],
              },
            });
          } else {
            const reminder = diffTurnReminders(existing.instructions, nextInstructions);
            existing.agent = agent;
            existing.instructions = nextInstructions;
            existing.instructionState.agent = agent;
            existing.instructionState.entries = nextInstructions;
            if (reminder) {
              existing.pendingReminder = reminder;
              const synced = syncStore.get(sessionId);
              if (synced) {
                hookServer.enqueueReminder(synced.agySessionId, reminder);
              }
            }
          }

          input.options[PROVIDER_ID] = {
            ...((input.options[PROVIDER_ID] as Record<string, unknown> | undefined) ?? {}),
            sessionId,
            agent,
            effort: input.model.variant ? String(input.model.variant) : undefined,
          };
        },
        { providerID: PROVIDER_ID },
      ),
    );

    const createLanguageModel = (modelId: string): AgyLanguageModel =>
      new AgyLanguageModel({
        modelId,
        provider: PROVIDER_ID,
        geminiHome: config.geminiHome,
        pending,
        resolveSession: async (
          callOptions: LanguageModelV3CallOptions,
        ): Promise<AgySessionResolution> => {
          const providerOpts = callOptions.providerOptions?.[PROVIDER_ID] as
            | { sessionId?: string; agent?: string; effort?: string }
            | undefined;
          const ocSessionId =
            providerOpts?.sessionId ?? lastActiveSessionId ?? `ephemeral-${Date.now()}`;
          const state = sessionStates.get(ocSessionId);
          const agent = providerOpts?.agent ?? state?.agent;
          const effort = providerOpts?.effort;
          const cwd = String(ctx.location.directory);

          const conn = await processManager.acquire({ cwd, agent });
          const syncMessages = toSyncMessages(callOptions.prompt);
          const prevSync = syncStore.get(ocSessionId);
          const lastPromptMsg = callOptions.prompt[callOptions.prompt.length - 1];
          const isToolResultTurn = lastPromptMsg?.role === "tool";
          const classified = classifySync(prevSync, syncMessages, { agent });

          let agySessionId: string;
          let continueSession = false;
          let initialContext: string | undefined;
          let reminder: string | undefined;

          // Never fork/replace an active ACP session mid-turn while resuming a suspended tool call.
          if (isToolResultTurn && prevSync && loadedAgySessions.has(prevSync.agySessionId)) {
            agySessionId = prevSync.agySessionId;
            continueSession = true;
          } else if (
            prevSync &&
            (classified.decision === "continue" || classified.decision === "catch-up")
          ) {
            agySessionId = prevSync.agySessionId;
            if (!loadedAgySessions.has(agySessionId)) {
              try {
                await conn.sessionLoad({
                  sessionId: agySessionId,
                  cwd,
                  mcpServers: [mcpServer.getMcpServerConfig()],
                });
                loadedAgySessions.add(agySessionId);
                continueSession = true;
              } catch {
                const created = await conn.sessionNew({
                  cwd,
                  mcpServers: [mcpServer.getMcpServerConfig()],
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
            }
          } else {
            const created = await conn.sessionNew({
              cwd,
              mcpServers: [mcpServer.getMcpServerConfig()],
            });
            agySessionId = created.sessionId;
            loadedAgySessions.add(agySessionId);
            if (state) {
              const entries: InstructionEntry[] = Object.entries(state.instructions).map(
                ([key, text]) => ({ key, text }),
              );
              const built = buildInitialContext(entries);
              if (built) initialContext = built;
              state.pendingReminder = undefined;
            }
          }

          if (!isToolResultTurn) {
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
            updatedAt: Date.now(),
          });

          return {
            transport: conn,
            sessionId: agySessionId,
            continueSession,
            initialContext,
            reminder,
          };
        },
      });

    const languageModels = new Map<string, AgyLanguageModel>();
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
              await conn.sessionPrompt({
                sessionId: synced.agySessionId,
                prompt: [{ type: "text", text: "/compact" }],
              });
            } finally {
              unsubscribe();
            }
            hookServer.clearReminders(synced.agySessionId);
            syncStore.delete(sessionId);
            loadedAgySessions.delete(synced.agySessionId);
            input.result = {
              summary: chunks.join("").trim() || "Session compacted via agy /compact.",
            };
            return;
          }

          // Main-session summary mode (agy acp does not support session/fork):
          // let OpenCode summarize on the active session, then force a fresh ACP session next turn.
          if (synced) {
            hookServer.clearReminders(synced.agySessionId);
            syncStore.delete(sessionId);
            loadedAgySessions.delete(synced.agySessionId);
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
      await Promise.allSettled(registrations.map((r) => r.dispose()));
      await processManager.disposeAll();
      await releaseSharedBridge(config.geminiHome, sharedBridge);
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
