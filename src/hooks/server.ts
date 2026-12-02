import { timingSafeEqual } from "node:crypto";
import { chmod, mkdir, rm } from "node:fs/promises";
import { createServer, type Server, type Socket } from "node:net";
import { dirname } from "node:path";
import type {
  HookBridgeConfig,
  HookDecision,
  HookEventHandlers,
  HookInjectedStep,
  HookInvocationInput,
  HookPostToolUseInput,
  HookPreToolUseInput,
  PendingToolStore,
} from "../types.js";
import { MCP_SERVER_NAME, parseMcpToolName } from "../tools/server.js";

export interface HookServerOptions {
  socketPath: string;
  token?: string;
  debug?: boolean;
  serverName?: string;
  /** Client socket timeout exported via OPENCODE_AGY_HOOK_TIMEOUT_MS (default: 300000). */
  timeoutMs?: number;
  pending?: PendingToolStore;
  handlers?: HookEventHandlers;
}

interface RawHookPayload {
  hookEventName?: string;
  conversationId?: string;
  stepIdx?: number;
  cwd?: string;
  isError?: boolean;
  toolCall?: {
    id?: string;
    name?: string;
    args?: Record<string, unknown>;
    arguments?: Record<string, unknown>;
  };
}

interface HookEnvelope {
  __hookEnvelope: true;
  token?: string;
  event: RawHookPayload;
}

export class HookServer {
  private readonly socketPath: string;
  private readonly token: string | undefined;
  private readonly debug: boolean;
  private readonly serverName: string;
  private readonly timeoutMs: number;
  private readonly pending: PendingToolStore | undefined;
  private readonly handlers: HookEventHandlers;
  private readonly reminders = new Map<string, string[]>();
  private readonly sockets = new Set<Socket>();
  private server: Server | null = null;

  constructor(options: HookServerOptions | (HookBridgeConfig & { pending?: PendingToolStore; handlers?: HookEventHandlers; serverName?: string })) {
    this.socketPath = options.socketPath;
    this.token = options.token;
    this.debug = options.debug ?? false;
    this.serverName = options.serverName ?? MCP_SERVER_NAME;
    this.timeoutMs = options.timeoutMs ?? 300_000;
    this.pending = options.pending;
    this.handlers = options.handlers ?? {};
  }

  getEnv(): Record<string, string> {
    const env: Record<string, string> = {
      OPENCODE_AGY_HOOK_SOCK: this.socketPath,
      OPENCODE_AGY_HOOK_TIMEOUT_MS: String(this.timeoutMs),
    };
    if (this.token) {
      env.OPENCODE_AGY_HOOK_TOKEN = this.token;
    }
    return env;
  }

  /** Queues a mid-turn system reminder to be injected on the next PostInvocation/PreInvocation. */
  enqueueReminder(conversationId: string, text: string): void {
    const trimmed = text.trim();
    if (!trimmed) return;
    const list = this.reminders.get(conversationId);
    if (list) {
      list.push(trimmed);
    } else {
      this.reminders.set(conversationId, [trimmed]);
    }
  }

  clearReminders(conversationId?: string): void {
    if (conversationId === undefined) {
      this.reminders.clear();
    } else {
      this.reminders.delete(conversationId);
    }
  }

  async start(): Promise<void> {
    if (this.server) return;
    await mkdir(dirname(this.socketPath), { recursive: true });
    await rm(this.socketPath, { force: true });

    const server = createServer((socket) => {
      this.handleConnection(socket);
    });

    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(this.socketPath, () => {
        server.off("error", reject);
        resolve();
      });
    });

    await chmod(this.socketPath, 0o600).catch(() => {});
    this.server = server;
  }

  async stop(): Promise<void> {
    const server = this.server;
    if (!server) return;
    this.server = null;
    for (const socket of this.sockets) {
      socket.destroy();
    }
    this.sockets.clear();
    await new Promise<void>((resolve) => {
      server.close(() => resolve());
    });
    await rm(this.socketPath, { force: true }).catch(() => {});
  }

  private handleConnection(socket: Socket): void {
    this.sockets.add(socket);
    socket.on("close", () => {
      this.sockets.delete(socket);
    });
    let buffer = "";
    socket.setEncoding("utf8");

    socket.on("data", (chunk: string) => {
      buffer += chunk;
      let newlineIdx = buffer.indexOf("\n");
      while (newlineIdx !== -1) {
        const line = buffer.slice(0, newlineIdx).trim();
        buffer = buffer.slice(newlineIdx + 1);
        if (line) {
          void this.handleLine(socket, line);
        }
        newlineIdx = buffer.indexOf("\n");
      }
    });

    socket.on("end", () => {
      const remaining = buffer.trim();
      buffer = "";
      if (remaining) {
        void this.handleLine(socket, remaining);
      }
    });

    socket.on("error", (err) => {
      if (this.debug) {
        console.error(`[hook-server] socket error: ${err.message}`);
      }
    });
  }

  private async handleLine(socket: Socket, line: string): Promise<void> {
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch {
      this.writeLine(socket, {});
      return;
    }

    let event: RawHookPayload;
    if (isHookEnvelope(parsed)) {
      if (!this.verifyToken(parsed.token)) {
        const fallback =
          parsed.event?.hookEventName === "PreToolUse"
            ? { decision: "deny", reason: "Invalid hook token" }
            : {};
        this.writeLine(socket, fallback);
        return;
      }
      event = parsed.event;
    } else if (isRecord(parsed)) {
      if (this.token !== undefined) {
        const fallback =
          parsed.hookEventName === "PreToolUse"
            ? { decision: "deny", reason: "Missing hook token" }
            : {};
        this.writeLine(socket, fallback);
        return;
      }
      event = parsed as RawHookPayload;
    } else {
      this.writeLine(socket, {});
      return;
    }

    try {
      const response = await this.dispatch(event, socket);
      this.writeLine(socket, response);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      if (this.debug) {
        console.error(
          `[hook-server] handler error (${event.hookEventName ?? "unknown"}): ${message}`,
        );
      }
      // Fail closed on PreToolUse handler errors; other hooks return {}.
      const safe =
        event.hookEventName === "PreToolUse"
          ? { decision: "deny", reason: `Hook handler error: ${message}` }
          : {};
      this.writeLine(socket, safe);
    }
  }

  private async dispatch(
    event: RawHookPayload,
    socket: Socket,
  ): Promise<Record<string, unknown>> {
    const hookName = event.hookEventName;
    if (this.debug) {
      console.error(
        `[hook-server] ${hookName ?? "unknown"} conv=${event.conversationId ?? ""} step=${String(event.stepIdx ?? "")}`,
      );
    }

    switch (hookName) {
      case "PreToolUse":
        return this.handlePreToolUse(event);
      case "PostToolUse":
        return this.handlePostToolUse(event);
      case "PostInvocation":
        return this.handleInvocation(event, "post", socket);
      case "PreInvocation":
        return this.handleInvocation(event, "pre", socket);
      case "SessionStart":
        if (this.handlers.onSessionStart && event.conversationId) {
          await this.handlers.onSessionStart({
            conversationId: event.conversationId,
          });
        }
        return {};
      default:
        return {};
    }
  }

  private async handlePreToolUse(
    event: RawHookPayload,
  ): Promise<Record<string, unknown>> {
    const rawTool = event.toolCall;
    const toolId = rawTool?.id ?? "";
    const toolName = rawTool?.name ?? "";
    const args = isRecord(rawTool?.args)
      ? rawTool.args
      : isRecord(rawTool?.arguments)
        ? rawTool.arguments
        : {};
    const conversationId = event.conversationId ?? "";

    // MCP tools exposed by our bridge (eager mcp_<server>_<tool> or lazy call_mcp_tool)
    // are registered in PendingToolStore and allowed through.
    const eagerMcpToolName = parseMcpToolName(toolName, this.serverName);
    const lazyMcpToolName =
      toolName === "call_mcp_tool" &&
      args.ServerName === this.serverName &&
      typeof args.ToolName === "string"
        ? args.ToolName
        : null;
    const mcpToolName = eagerMcpToolName ?? lazyMcpToolName;
    if (mcpToolName !== null) {
      let mcpArgs: Record<string, unknown> = args;
      if (lazyMcpToolName !== null) {
        if (isRecord(args.Arguments)) {
          mcpArgs = args.Arguments;
        } else if (typeof args.Arguments === "string") {
          try {
            const parsed = JSON.parse(args.Arguments);
            mcpArgs = isRecord(parsed) ? parsed : {};
          } catch {
            mcpArgs = {};
          }
        } else {
          mcpArgs = {};
        }
      }
      this.pending?.before({
        conversationId: conversationId || undefined,
        stepIdx: event.stepIdx,
        toolCallId: toolId,
        toolName: mcpToolName,
        args: mcpArgs,
      });
      return { decision: "allow" };
    }

    // Native agy tools (read_file/view_file, run_command, etc.) go to the permission checker.
    if (!this.handlers.onPreToolUse) {
      return { decision: "allow" };
    }

    const input: HookPreToolUseInput = {
      conversationId,
      stepIdx: event.stepIdx,
      toolCall: {
        id: toolId,
        name: toolName,
        arguments: args,
      },
    };
    const decision = await this.handlers.onPreToolUse(input);
    return sanitizePreToolUseDecision(decision);
  }

  private async handlePostToolUse(
    event: RawHookPayload,
  ): Promise<Record<string, unknown>> {
    if (!this.handlers.onPostToolUse) {
      return {};
    }

    const rawTool = event.toolCall;
    const args = isRecord(rawTool?.args)
      ? rawTool.args
      : isRecord(rawTool?.arguments)
        ? rawTool.arguments
        : {};

    const input: HookPostToolUseInput = {
      conversationId: event.conversationId ?? "",
      stepIdx: event.stepIdx,
      toolCall: {
        id: rawTool?.id ?? "",
        name: rawTool?.name ?? "",
        arguments: args,
      },
      isError: event.isError,
    };

    const result = await this.handlers.onPostToolUse(input);
    // Strict Go protojson: PostToolUse accepts ONLY overwriteResult (or empty {}).
    if (result && typeof result.overwriteResult === "string") {
      return { overwriteResult: result.overwriteResult };
    }
    return {};
  }

  private async handleInvocation(
    event: RawHookPayload,
    phase: "pre" | "post",
    socket: Socket,
  ): Promise<Record<string, unknown>> {
    const conversationId = event.conversationId ?? "";
    const input: HookInvocationInput = {
      conversationId,
      stepIdx: event.stepIdx,
    };

    const handlerSteps: HookInjectedStep[] = [];
    const handler =
      phase === "post"
        ? this.handlers.onPostInvocation
        : this.handlers.onPreInvocation;
    if (handler) {
      const result = await handler(input);
      if (result?.injectSteps && Array.isArray(result.injectSteps)) {
        for (const step of result.injectSteps) {
          const msg = step?.systemMessage?.systemMessage;
          if (typeof msg === "string" && msg.length > 0) {
            handlerSteps.push({ systemMessage: { systemMessage: msg } });
          }
        }
      }
    }

    const steps: HookInjectedStep[] = [];
    if (phase === "post" && !socket.destroyed && socket.writable) {
      const queued = this.drainReminders(conversationId);
      for (const text of queued) {
        steps.push({ systemMessage: { systemMessage: text } });
      }
    }
    steps.push(...handlerSteps);

    if (steps.length === 0) {
      return {};
    }
    return { injectSteps: steps };
  }

  private drainReminders(conversationId: string): string[] {
    const collected: string[] = [];
    if (conversationId) {
      const specific = this.reminders.get(conversationId);
      if (specific && specific.length > 0) {
        collected.push(...specific);
        this.reminders.delete(conversationId);
      }
    }
    const wildcard = this.reminders.get("*");
    if (wildcard && wildcard.length > 0) {
      collected.push(...wildcard);
      this.reminders.delete("*");
    }
    return collected;
  }

  private verifyToken(candidate: unknown): boolean {
    if (this.token === undefined) return true;
    if (typeof candidate !== "string") return false;
    const a = Buffer.from(candidate);
    const b = Buffer.from(this.token);
    if (a.length !== b.length) return false;
    return timingSafeEqual(a, b);
  }

  private writeLine(socket: Socket, payload: Record<string, unknown>): void {
    if (socket.destroyed || !socket.writable) return;
    socket.write(`${JSON.stringify(payload)}\n`);
  }
}

function sanitizePreToolUseDecision(
  decision: HookDecision | undefined,
): Record<string, unknown> {
  if (!decision || decision.decision !== "deny") {
    return { decision: "allow" };
  }
  const out: Record<string, unknown> = { decision: "deny" };
  if (typeof decision.reason === "string" && decision.reason.length > 0) {
    out.reason = decision.reason;
  }
  return out;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isHookEnvelope(value: unknown): value is HookEnvelope {
  return (
    isRecord(value) &&
    value.__hookEnvelope === true &&
    isRecord(value.event)
  );
}
