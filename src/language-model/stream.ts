import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Content,
  LanguageModelV3FinishReason,
  LanguageModelV3GenerateResult,
  LanguageModelV3Prompt,
  LanguageModelV3StreamPart,
  LanguageModelV3StreamResult,
  LanguageModelV3ToolResultOutput,
  LanguageModelV3Usage,
} from "@ai-sdk/provider";
import type {
  AcpStreamEvent,
  AcpToolCallEvent,
  AcpUsage,
  PendingToolCall,
  PendingToolStore,
} from "../types.js";
import type {
  AcpPromptContent,
  AcpRawUsage,
  AcpSessionPromptParams,
  AcpSessionPromptResult,
  AcpSessionUpdateParams,
  AcpSessionUpdatePayload,
} from "../acp/connection.js";
import { mapAcpError } from "./errors.js";

export interface AcpStreamTransport {
  sessionPrompt(params: AcpSessionPromptParams): Promise<AcpSessionPromptResult>;
  sessionCancel(sessionId: string): Promise<void>;
  onSessionUpdate(listener: (params: AcpSessionUpdateParams) => void): () => void;
}

export interface AcpRecordedEvent {
  timestamp: number;
  sessionId: string;
  kind: "session_update" | "prompt_result" | "prompt_error" | "stream_event" | "cancel";
  payload: unknown;
}

export interface AgySessionResolution {
  transport: AcpStreamTransport;
  sessionId: string;
  /** True when reusing an already-warm ACP session (only send latest turn + reminder). */
  continueSession?: boolean;
  /** Initial session context prepended on fresh sessions. */
  initialContext?: string;
  /** Incremental reminder prepended on continuing turns. */
  reminder?: string;
  /** Optional _meta passed to session/prompt. */
  meta?: Record<string, unknown>;
  /** Optional cleanup invoked once when this turn finishes or is cancelled. */
  onTurnEnd?: () => void;
}

export interface AgyLanguageModelOptions {
  modelId: string;
  provider?: string;
  geminiHome?: string;
  /** Resolve or create the ACP transport + sessionId for a call. */
  resolveSession: (options: LanguageModelV3CallOptions) => Promise<AgySessionResolution> | AgySessionResolution;
  /** Optional callback invoked when a suspended turn resumes on a tool-result turn. */
  onResumeToolTurn?: (
    options: LanguageModelV3CallOptions,
    sessionId: string,
    trailingMessages?: string[],
  ) => void;
  /** Pending tool store shared with HTTP MCP server + PreToolUse hook. */
  pending?: PendingToolStore;
  /** Prefix used by agy for OpenCode MCP tools (default: "mcp_opencode-tools_"). */
  mcpToolPrefix?: string;
  /** Optional callback for native (non-MCP) tool events so OpenCode UI can record them. */
  onNativeToolEvent?: (event: AcpToolCallEvent) => void;
  /** Optional recording hook for replay-fixture testing. */
  onRecordEvent?: (event: AcpRecordedEvent) => void;
  /** Timeout in ms to drain remaining ACP updates after session/cancel (default: 2000). */
  cancelDrainTimeoutMs?: number;
}

export interface ExtractedToolResult {
  toolCallId: string;
  toolName: string;
  output: unknown;
  isError: boolean;
}

export interface TrailingTurnTail {
  toolResults: ExtractedToolResult[];
  /** Mid-turn system/user notices appended after the trailing tool result(s). */
  trailingMessages: string[];
}

export function emptyUsage(): LanguageModelV3Usage {
  return {
    inputTokens: {
      total: undefined,
      noCache: undefined,
      cacheRead: undefined,
      cacheWrite: undefined,
    },
    outputTokens: {
      total: undefined,
      text: undefined,
      reasoning: undefined,
    },
  };
}

export function toAcpUsage(raw?: AcpRawUsage): AcpUsage {
  const inputTokens = raw?.inputTokens ?? 0;
  const outputTokens = raw?.outputTokens ?? 0;
  return {
    inputTokens,
    outputTokens,
    cachedInputTokens: raw?.cachedReadTokens,
    reasoningTokens: raw?.thoughtTokens,
    totalTokens: raw?.totalTokens ?? inputTokens + outputTokens,
  };
}

export function toLanguageModelV3Usage(raw?: AcpRawUsage): LanguageModelV3Usage {
  if (!raw) return emptyUsage();
  const cacheRead = raw.cachedReadTokens;
  const cacheWrite = raw.cachedWriteTokens;
  const cacheSum = (cacheRead ?? 0) + (cacheWrite ?? 0);
  const outputTotal = raw.outputTokens;
  // agy acp reports disjoint non-cached inputTokens + cachedReadTokens + outputTokens = totalTokens.
  const inputIsNonCached =
    raw.inputTokens !== undefined &&
    cacheSum > 0 &&
    raw.totalTokens !== undefined &&
    raw.inputTokens + cacheSum + (outputTotal ?? 0) === raw.totalTokens;
  const inputTotal =
    raw.inputTokens !== undefined
      ? inputIsNonCached
        ? raw.inputTokens + cacheSum
        : raw.inputTokens
      : undefined;
  const noCache =
    raw.inputTokens !== undefined
      ? inputIsNonCached
        ? raw.inputTokens
        : Math.max(0, raw.inputTokens - cacheSum)
      : undefined;

  const reasoning = raw.thoughtTokens;
  const text =
    outputTotal !== undefined ? Math.max(0, outputTotal - (reasoning ?? 0)) : undefined;

  return {
    inputTokens: {
      total: inputTotal,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: outputTotal,
      text,
      reasoning,
    },
  };
}

export function toFinishReason(stopReason?: string): LanguageModelV3FinishReason {
  switch (stopReason) {
    case undefined:
    case "end_turn":
    case "stop":
      return { unified: "stop", raw: stopReason };
    case "max_tokens":
    case "length":
      return { unified: "length", raw: stopReason };
    case "tool_calls":
    case "tool_use":
      return { unified: "tool-calls", raw: stopReason };
    case "content_filter":
    case "safety":
    case "refusal":
      return { unified: "content-filter", raw: stopReason };
    case "error":
      return { unified: "error", raw: stopReason };
    default:
      return { unified: "other", raw: stopReason };
  }
}

function unwrapToolResultOutput(output: LanguageModelV3ToolResultOutput): {
  output: unknown;
  isError: boolean;
} {
  switch (output.type) {
    case "text":
      return { output: output.value, isError: false };
    case "json":
      return { output: output.value, isError: false };
    case "error-text":
      return { output: output.value, isError: true };
    case "error-json":
      return { output: output.value, isError: true };
    case "execution-denied":
      return { output: output.reason ?? "Tool execution denied", isError: true };
    case "content":
      return { output: output.value, isError: false };
    default:
      return { output, isError: false };
  }
}

/**
 * Extracts tool results from the tail of a prompt even when OpenCode appends
 * mid-turn system notices (e.g. instruction/catalog diffs) or queued user
 * messages after the trailing `role: "tool"` message(s).
 */
export function extractTrailingTurnTail(prompt: LanguageModelV3Prompt): TrailingTurnTail {
  const toolResults: ExtractedToolResult[] = [];
  const trailingMessages: string[] = [];
  let sawTool = false;

  for (let i = prompt.length - 1; i >= 0; i--) {
    const msg = prompt[i];
    if (!msg) continue;
    if (msg.role === "assistant") {
      break;
    }
    if (msg.role === "tool") {
      sawTool = true;
      const msgResults: ExtractedToolResult[] = [];
      for (const part of msg.content) {
        if (part.type === "tool-result") {
          const unwrapped = unwrapToolResultOutput(part.output);
          msgResults.push({
            toolCallId: part.toolCallId,
            toolName: part.toolName,
            output: unwrapped.output,
            isError: unwrapped.isError,
          });
        }
      }
      toolResults.unshift(...msgResults);
      continue;
    }
    if (!sawTool) {
      if (msg.role === "system") {
        const text = msg.content.trim();
        if (text) trailingMessages.unshift(`<system-notice>\n${text}\n</system-notice>`);
      } else if (msg.role === "user") {
        const extracted = extractUserParts(msg.content);
        if (extracted.text.trim()) {
          trailingMessages.unshift(`<user-update>\n${extracted.text.trim()}\n</user-update>`);
        }
      }
    }
  }

  return sawTool ? { toolResults, trailingMessages } : { toolResults: [], trailingMessages: [] };
}

export function extractToolResults(prompt: LanguageModelV3Prompt): ExtractedToolResult[] {
  return extractTrailingTurnTail(prompt).toolResults;
}

function toImageBase64(data: unknown): string | null {
  if (data instanceof Uint8Array) {
    return Buffer.from(data).toString("base64");
  }
  if (typeof data === "string") {
    const trimmed = data.trim();
    if (!trimmed) return null;
    const dataUrlMatch = /^data:[^;]+;base64,(.+)$/s.exec(trimmed);
    if (dataUrlMatch?.[1]) return dataUrlMatch[1];
    if (trimmed.startsWith("file://")) {
      try {
        return readFileSync(fileURLToPath(trimmed)).toString("base64");
      } catch {
        return null;
      }
    }
    return trimmed;
  }
  if (data instanceof URL) {
    if (data.protocol === "data:") {
      const idx = data.href.indexOf(",");
      return idx >= 0 ? data.href.slice(idx + 1) : null;
    }
    if (data.protocol === "file:") {
      try {
        return readFileSync(fileURLToPath(data)).toString("base64");
      } catch {
        return null;
      }
    }
  }
  return null;
}

function extractUserParts(
  content: ReadonlyArray<{ type: string; text?: string; data?: unknown; mediaType?: string }>,
): { text: string; images: AcpPromptContent[] } {
  const texts: string[] = [];
  const images: AcpPromptContent[] = [];
  for (const part of content) {
    if (part.type === "text" && typeof part.text === "string" && part.text) {
      texts.push(part.text);
    } else if (
      part.type === "file" &&
      typeof part.mediaType === "string" &&
      part.mediaType.startsWith("image/")
    ) {
      const b64 = toImageBase64(part.data);
      if (b64) {
        images.push({ type: "image", data: b64, mimeType: part.mediaType });
      }
    }
  }
  return { text: texts.join("\n"), images };
}

export function formatPromptToAcpContent(
  prompt: LanguageModelV3Prompt,
  opts: { initialContext?: string; reminder?: string; lastTurnOnly?: boolean } = {},
): AcpPromptContent[] {
  const blocks: string[] = [];
  const images: AcpPromptContent[] = [];

  if (opts.lastTurnOnly) {
    if (opts.reminder?.trim()) {
      blocks.push(opts.reminder.trim());
    }
    const trailingBlocks: string[] = [];
    for (let i = prompt.length - 1; i >= 0; i--) {
      const msg = prompt[i];
      if (!msg) continue;
      if (msg.role === "assistant" || msg.role === "tool") {
        if (trailingBlocks.length > 0 || images.length > 0) break;
        continue;
      }
      if (msg.role === "user") {
        const extracted = extractUserParts(msg.content);
        if (extracted.text) trailingBlocks.unshift(extracted.text);
        if (extracted.images.length > 0) images.unshift(...extracted.images);
      } else if (msg.role === "system" && msg.content.trim()) {
        trailingBlocks.unshift(msg.content.trim());
      }
    }
    blocks.push(...trailingBlocks);
  } else {
    const hasInitialContext = Boolean(opts.initialContext?.trim());
    if (hasInitialContext) {
      blocks.push(opts.initialContext!.trim());
    }
    for (const msg of prompt) {
      if (msg.role === "system") {
        // Avoid duplicating system instructions already injected via sanitized initialContext.
        if (!hasInitialContext && msg.content.trim()) blocks.push(msg.content.trim());
      } else if (msg.role === "user") {
        const extracted = extractUserParts(msg.content);
        if (extracted.text) blocks.push(extracted.text);
        images.push(...extracted.images);
      } else if (msg.role === "assistant") {
        const parts: string[] = [];
        for (const p of msg.content) {
          if (p.type === "text" && p.text) parts.push(p.text);
          else if (p.type === "tool-call") {
            const inputStr = typeof p.input === "string" ? p.input : JSON.stringify(p.input ?? {});
            parts.push(`[Tool call: ${p.toolName}(${inputStr.slice(0, 300)})]`);
          }
        }
        if (parts.length > 0) blocks.push(`[Assistant]\n${parts.join("\n")}`);
      } else if (msg.role === "tool") {
        const parts: string[] = [];
        for (const p of msg.content) {
          if (p.type === "tool-result") {
            const unwrapped = unwrapToolResultOutput(p.output);
            const raw =
              typeof unwrapped.output === "string"
                ? unwrapped.output
                : JSON.stringify(unwrapped.output ?? "");
            parts.push(`[Tool result: ${p.toolName}] ${raw.slice(0, 1000)}`);
          }
        }
        if (parts.length > 0) blocks.push(parts.join("\n"));
      }
    }
    if (opts.reminder?.trim()) {
      blocks.push(opts.reminder.trim());
    }
  }

  const combined = blocks.join("\n\n").trim();
  const result: AcpPromptContent[] = [];
  if (combined || images.length === 0) {
    result.push({ type: "text", text: combined });
  }
  result.push(...images);
  return result;
}

function extractChunkText(update: AcpSessionUpdatePayload): string {
  if (typeof update.text === "string") return update.text;
  if (typeof update.content === "string") return update.content;
  if (update.content && typeof update.content === "object" && typeof update.content.text === "string") {
    return update.content.text;
  }
  return "";
}

function extractUsageFromUpdate(update: AcpSessionUpdatePayload): AcpRawUsage | undefined {
  if (typeof update.used === "number" && Number.isFinite(update.used) && update.used > 0) {
    return {
      inputTokens: update.used,
      outputTokens: 0,
      totalTokens: update.used,
    };
  }
  return undefined;
}

function hasPositiveUsage(raw?: AcpRawUsage): boolean {
  if (!raw) return false;
  return (raw.inputTokens ?? 0) > 0 || (raw.outputTokens ?? 0) > 0 || (raw.totalTokens ?? 0) > 0;
}

interface ActiveTurn {
  sessionId: string;
  transport: AcpStreamTransport;
  unsubscribe: () => void;
  promptPromise: Promise<AcpSessionPromptResult>;
  promptSettled: boolean;
  promptResult?: AcpSessionPromptResult;
  promptError?: unknown;
  latestUsage?: AcpRawUsage;
  usageUpdateCount: number;
  controller: ReadableStreamDefaultController<LanguageModelV3StreamPart> | null;
  suspendedForToolCall: boolean;
  bufferedUpdates: AcpSessionUpdatePayload[];
  bufferedInterceptedTools: AcpToolCallEvent[];
  emittedToolCalls: Set<string>;
  injectedTrailingMessages: Set<string>;
  openBlock: { kind: "text" | "reasoning"; id: string } | null;
  blockSeq: number;
  cancelling: boolean;
  cleanupAbort: (() => void) | null;
  onTurnEnd?: () => void;
  turnEnded: boolean;
}

export class AgyLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3" as const;
  readonly provider: string;
  readonly modelId: string;
  readonly supportedUrls: Record<string, RegExp[]> = {};

  private readonly opts: AgyLanguageModelOptions;
  private readonly mcpToolPrefix: string;
  private readonly cancelDrainTimeoutMs: number;
  private readonly activeTurns = new Map<string, ActiveTurn>();
  private readonly lastSessionUsage = new Map<string, AcpRawUsage>();

  constructor(options: AgyLanguageModelOptions) {
    this.opts = options;
    this.modelId = options.modelId;
    this.provider = options.provider ?? "agy-acp";
    this.mcpToolPrefix = options.mcpToolPrefix ?? "mcp_opencode-tools_";
    this.cancelDrainTimeoutMs = options.cancelDrainTimeoutMs ?? 2000;
  }

  /**
   * Called by PendingToolStore / PreToolUse hook when an MCP tool call is intercepted.
   * Emits the tool-call part and suspends the current stream with finishReason "tool-calls".
   */
  notifyInterceptedToolCall(call: PendingToolCall | AcpToolCallEvent): void {
    const sessionId = call.conversationId;
    const turn = sessionId
      ? this.activeTurns.get(sessionId)
      : this.activeTurns.size === 1
        ? Array.from(this.activeTurns.values())[0]
        : undefined;
    if (!turn) return;

    const normalized: AcpToolCallEvent = {
      toolCallId: call.toolCallId,
      toolName: this.stripMcpPrefix(call.toolName),
      args: call.args ?? {},
      conversationId: call.conversationId ?? turn.sessionId,
      stepIdx: call.stepIdx,
      status: "pending",
    };

    if (
      turn.emittedToolCalls.has(normalized.toolCallId) ||
      turn.bufferedInterceptedTools.some((t) => t.toolCallId === normalized.toolCallId)
    ) {
      return;
    }

    if (turn.controller && !turn.suspendedForToolCall) {
      this.emitInterceptedToolCall(turn, normalized);
    } else {
      turn.bufferedInterceptedTools.push(normalized);
    }
  }

  /** Cancels any active/suspended turn for the given ACP sessionId. */
  async cancelSession(sessionId: string, reason = "superseded"): Promise<void> {
    const turn = this.activeTurns.get(sessionId);
    if (!turn) return;
    await this.cancelTurn(turn, reason);
  }

  private findSuspendedTurnForToolResults(
    toolResults: ReadonlyArray<ExtractedToolResult>,
  ): ActiveTurn | undefined {
    for (const tr of toolResults) {
      for (const turn of this.activeTurns.values()) {
        if (turn.suspendedForToolCall && turn.emittedToolCalls.has(tr.toolCallId)) {
          return turn;
        }
      }
    }
    return undefined;
  }

  private collectUnseenTrailingMessages(turn: ActiveTurn, messages: readonly string[]): string[] {
    const unseen: string[] = [];
    for (const msg of messages) {
      if (!turn.injectedTrailingMessages.has(msg)) {
        turn.injectedTrailingMessages.add(msg);
        unseen.push(msg);
      }
    }
    return unseen;
  }

  async doStream(options: LanguageModelV3CallOptions): Promise<LanguageModelV3StreamResult> {
    const { toolResults, trailingMessages } = extractTrailingTurnTail(options.prompt);
    const matchedTurn =
      toolResults.length > 0 ? this.findSuspendedTurnForToolResults(toolResults) : undefined;

    let turn: ActiveTurn;
    if (matchedTurn) {
      turn = matchedTurn;
      turn.suspendedForToolCall = false;
      const unseenTrailing = this.collectUnseenTrailingMessages(turn, trailingMessages);
      this.opts.onResumeToolTurn?.(options, turn.sessionId, unseenTrailing);
      for (const tr of toolResults) {
        this.opts.pending?.resolve({
          toolCallId: tr.toolCallId,
          output: tr.output,
          isError: tr.isError,
        });
      }
    } else {
      const resolved = await this.opts.resolveSession(options);
      const { transport, sessionId } = resolved;
      const existingTurn = this.activeTurns.get(sessionId);
      const isResumingTurn = Boolean(
        existingTurn && existingTurn.suspendedForToolCall && toolResults.length > 0,
      );

      if (isResumingTurn && existingTurn) {
        turn = existingTurn;
        turn.suspendedForToolCall = false;
        const unseenTrailing = this.collectUnseenTrailingMessages(turn, trailingMessages);
        this.opts.onResumeToolTurn?.(options, turn.sessionId, unseenTrailing);
        for (const tr of toolResults) {
          this.opts.pending?.resolve({
            toolCallId: tr.toolCallId,
            output: tr.output,
            isError: tr.isError,
          });
        }
      } else {
        if (existingTurn) {
          await this.cancelTurn(existingTurn, "superseded");
        }
        turn = this.startNewTurn(transport, sessionId, options, resolved);
      }
    }

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        turn.controller = controller;
        controller.enqueue({ type: "stream-start", warnings: [] });

        if (options.abortSignal) {
          if (options.abortSignal.aborted) {
            void this.handleAbort(turn);
            return;
          }
          const signal = options.abortSignal;
          const onAbort = () => {
            void this.handleAbort(turn);
          };
          signal.addEventListener("abort", onAbort, { once: true });
          turn.cleanupAbort = () => {
            signal.removeEventListener("abort", onAbort);
          };
        }

        // Flush any buffered updates or intercepted tool calls that arrived while detached.
        while (turn.bufferedUpdates.length > 0 && turn.controller && !turn.suspendedForToolCall) {
          const next = turn.bufferedUpdates.shift();
          if (next) this.processUpdate(turn, next);
        }
        while (turn.bufferedInterceptedTools.length > 0 && turn.controller && !turn.suspendedForToolCall) {
          const nextTool = turn.bufferedInterceptedTools.shift();
          if (nextTool) this.emitInterceptedToolCall(turn, nextTool);
        }

        if (turn.promptSettled && turn.controller && !turn.suspendedForToolCall) {
          this.finalizeTurn(turn);
        }
      },
      cancel: async () => {
        if (!turn.suspendedForToolCall && !turn.promptSettled) {
          await this.cancelTurn(turn, "stream cancelled");
        }
      },
    });

    return { stream };
  }

  async doGenerate(options: LanguageModelV3CallOptions): Promise<LanguageModelV3GenerateResult> {
    const { stream } = await this.doStream(options);
    const reader = stream.getReader();

    const content: LanguageModelV3Content[] = [];
    const textBuffers = new Map<string, string>();
    const reasoningBuffers = new Map<string, string>();
    let finishReason: LanguageModelV3FinishReason = { unified: "stop", raw: undefined };
    let usage: LanguageModelV3Usage = emptyUsage();
    let warnings: LanguageModelV3GenerateResult["warnings"] = [];

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        switch (value.type) {
          case "stream-start":
            warnings = value.warnings;
            break;
          case "text-start":
            textBuffers.set(value.id, "");
            break;
          case "text-delta":
            textBuffers.set(value.id, (textBuffers.get(value.id) ?? "") + value.delta);
            break;
          case "text-end": {
            const text = textBuffers.get(value.id) ?? "";
            textBuffers.delete(value.id);
            if (text) content.push({ type: "text", text });
            break;
          }
          case "reasoning-start":
            reasoningBuffers.set(value.id, "");
            break;
          case "reasoning-delta":
            reasoningBuffers.set(value.id, (reasoningBuffers.get(value.id) ?? "") + value.delta);
            break;
          case "reasoning-end": {
            const text = reasoningBuffers.get(value.id) ?? "";
            reasoningBuffers.delete(value.id);
            if (text) content.push({ type: "reasoning", text });
            break;
          }
          case "tool-call":
            content.push(value);
            break;
          case "finish":
            finishReason = value.finishReason;
            usage = value.usage;
            break;
          case "error":
            throw value.error;
          default:
            break;
        }
      }
    } finally {
      reader.releaseLock();
    }

    return {
      content,
      finishReason,
      usage,
      warnings,
    };
  }

  private startNewTurn(
    transport: AcpStreamTransport,
    sessionId: string,
    options: LanguageModelV3CallOptions,
    resolved: AgySessionResolution,
  ): ActiveTurn {
    const promptContent = formatPromptToAcpContent(options.prompt, {
      initialContext: resolved.initialContext,
      reminder: resolved.reminder,
      lastTurnOnly: resolved.continueSession,
    });

    const turn: ActiveTurn = {
      sessionId,
      transport,
      unsubscribe: () => {},
      promptPromise: Promise.resolve({}),
      promptSettled: false,
      latestUsage: resolved.continueSession ? this.lastSessionUsage.get(sessionId) : undefined,
      usageUpdateCount: 0,
      controller: null,
      suspendedForToolCall: false,
      bufferedUpdates: [],
      bufferedInterceptedTools: [],
      emittedToolCalls: new Set<string>(),
      injectedTrailingMessages: new Set<string>(),
      openBlock: null,
      blockSeq: 0,
      cancelling: false,
      cleanupAbort: null,
      onTurnEnd: resolved.onTurnEnd,
      turnEnded: false,
    };

    turn.unsubscribe = transport.onSessionUpdate((params) => {
      if (params.sessionId !== sessionId) return;
      this.record(sessionId, "session_update", params);
      if (turn.cancelling) return;
      if (turn.controller && !turn.suspendedForToolCall) {
        this.processUpdate(turn, params.update);
      } else {
        // Capture usage_update immediately so tool-call finishes always see the latest count.
        const kind = params.update.sessionUpdate ?? params.update.type;
        if (kind === "usage_update") {
          this.captureUsageUpdate(turn, params.update);
          return;
        }
        // Register MCP/lazy tool_call updates immediately even while suspended so they bind
        // to PendingToolStore (and alias/dedupe synthetic waiters) before resolve() cleans up.
        const mcpCall = this.extractMcpToolCall(turn, params.update);
        if (mcpCall) {
          this.handleMcpToolCallUpdate(turn, mcpCall);
        } else {
          turn.bufferedUpdates.push(params.update);
        }
      }
    });

    turn.promptPromise = transport
      .sessionPrompt({
        sessionId,
        prompt: promptContent,
        _meta: resolved.meta,
      })
      .then(
        (result) => {
          turn.promptSettled = true;
          turn.promptResult = result;
          this.record(sessionId, "prompt_result", result);
          if (turn.controller && !turn.suspendedForToolCall && !turn.cancelling) {
            this.finalizeTurn(turn);
          }
          return result;
        },
        (error) => {
          turn.promptSettled = true;
          turn.promptError = error;
          this.record(sessionId, "prompt_error", {
            message: error instanceof Error ? error.message : String(error),
          });
          if (turn.controller && !turn.suspendedForToolCall && !turn.cancelling) {
            this.finalizeTurn(turn);
          }
          return {};
        },
      );

    this.activeTurns.set(sessionId, turn);
    return turn;
  }

  private processUpdate(turn: ActiveTurn, update: AcpSessionUpdatePayload): void {
    const kind = update.sessionUpdate ?? update.type;
    switch (kind) {
      case "agent_message_chunk": {
        const delta = extractChunkText(update);
        if (!delta) return;
        this.emitTextDelta(turn, delta);
        break;
      }
      case "agent_thought_chunk": {
        const delta = extractChunkText(update);
        if (!delta) return;
        this.emitReasoningDelta(turn, delta);
        break;
      }
      case "tool_call": {
        const mcpCall = this.extractMcpToolCall(turn, update);
        if (mcpCall) {
          this.handleMcpToolCallUpdate(turn, mcpCall);
        } else {
          const rawName = update.name ?? update.title ?? "";
          const toolCallId = update.toolCallId ?? `tc_${++turn.blockSeq}`;
          const args = (update.args ?? update.rawInput ?? {}) as Record<string, unknown>;
          const ev: AcpToolCallEvent = {
            toolCallId,
            toolName: rawName,
            args,
            conversationId: turn.sessionId,
            status: (update.status as AcpToolCallEvent["status"]) ?? "in_progress",
          };
          this.recordStreamEvent(turn.sessionId, { type: "tool-call", call: ev });
          this.opts.onNativeToolEvent?.(ev);
        }
        break;
      }
      case "tool_call_update": {
        const rawName = update.name ?? update.title ?? "";
        const args = (update.args ?? update.rawInput ?? {}) as Record<string, unknown>;
        const isLazyBridgeTool =
          rawName === "call_mcp_tool" &&
          args.ServerName === this.mcpToolPrefix.replace(/^mcp_/, "").replace(/_$/, "");
        if (!this.isMcpTool(rawName) && !isLazyBridgeTool) {
          const ev: AcpToolCallEvent = {
            toolCallId: update.toolCallId ?? "",
            toolName: rawName,
            args,
            conversationId: turn.sessionId,
            status: (update.status as AcpToolCallEvent["status"]) ?? "completed",
            result: update.rawOutput ?? update.content,
            isError: update.isError,
          };
          this.recordStreamEvent(turn.sessionId, { type: "tool-call-update", call: ev });
          this.opts.onNativeToolEvent?.(ev);
        }
        break;
      }
      case "usage_update": {
        this.captureUsageUpdate(turn, update);
        break;
      }
      default:
        break;
    }
  }

  private captureUsageUpdate(turn: ActiveTurn, update: AcpSessionUpdatePayload): void {
    const captured = extractUsageFromUpdate(update);
    if (!captured) return;
    turn.latestUsage = captured;
    turn.usageUpdateCount += 1;
    this.lastSessionUsage.set(turn.sessionId, captured);
  }

  private extractMcpToolCall(
    turn: ActiveTurn,
    update: AcpSessionUpdatePayload,
  ): AcpToolCallEvent | null {
    const kind = update.sessionUpdate ?? update.type;
    if (kind !== "tool_call") return null;
    const rawName = update.name ?? update.title ?? "";
    const args = (update.args ?? update.rawInput ?? {}) as Record<string, unknown>;
    const lazyToolName =
      rawName === "call_mcp_tool" &&
      args.ServerName === this.mcpToolPrefix.replace(/^mcp_/, "").replace(/_$/, "") &&
      typeof args.ToolName === "string"
        ? args.ToolName
        : null;
    if (!this.isMcpTool(rawName) && lazyToolName === null) {
      return null;
    }

    const toolCallId = update.toolCallId ?? `tc_${++turn.blockSeq}`;
    const strippedName = lazyToolName ?? this.stripMcpPrefix(rawName);
    let unwrappedArgs: Record<string, unknown> = args;
    if (lazyToolName !== null) {
      const rawInner = args.Arguments;
      if (rawInner && typeof rawInner === "object" && !Array.isArray(rawInner)) {
        unwrappedArgs = rawInner as Record<string, unknown>;
      } else if (typeof rawInner === "string") {
        try {
          const parsed = JSON.parse(rawInner);
          unwrappedArgs =
            parsed && typeof parsed === "object" && !Array.isArray(parsed)
              ? (parsed as Record<string, unknown>)
              : {};
        } catch {
          unwrappedArgs = {};
        }
      } else {
        unwrappedArgs = {};
      }
    }

    return {
      toolCallId,
      toolName: strippedName,
      args: unwrappedArgs,
      conversationId: turn.sessionId,
      status: "pending",
    };
  }

  private handleMcpToolCallUpdate(turn: ActiveTurn, call: AcpToolCallEvent): void {
    // Register in PendingToolStore so MCP tools/call binds to this exact toolCallId
    // (or aliases to an existing synthetic waiter) even if PreToolUse did not arrive first.
    const registered = this.opts.pending?.before({
      toolCallId: call.toolCallId,
      toolName: call.toolName,
      args: call.args,
      conversationId: turn.sessionId,
    });
    const canonical: AcpToolCallEvent = {
      toolCallId: registered?.toolCallId ?? call.toolCallId,
      toolName: registered?.toolName ? this.stripMcpPrefix(registered.toolName) : call.toolName,
      args: registered?.args ?? call.args,
      conversationId: turn.sessionId,
      stepIdx: registered?.stepIdx ?? call.stepIdx,
      status: "pending",
    };
    if (
      turn.emittedToolCalls.has(canonical.toolCallId) ||
      turn.bufferedInterceptedTools.some((t) => t.toolCallId === canonical.toolCallId)
    ) {
      return;
    }
    if (turn.controller && !turn.suspendedForToolCall) {
      this.emitInterceptedToolCall(turn, canonical);
    } else {
      turn.bufferedInterceptedTools.push(canonical);
    }
  }

  private notifyTurnEnded(turn: ActiveTurn): void {
    if (turn.turnEnded) return;
    turn.turnEnded = true;
    turn.onTurnEnd?.();
  }

  private emitTextDelta(turn: ActiveTurn, delta: string): void {
    const controller = turn.controller;
    if (!controller) return;
    if (turn.openBlock?.kind !== "text") {
      this.closeOpenBlock(turn);
      const id = `text-${++turn.blockSeq}`;
      turn.openBlock = { kind: "text", id };
      controller.enqueue({ type: "text-start", id });
    }
    this.recordStreamEvent(turn.sessionId, { type: "text-delta", delta });
    controller.enqueue({ type: "text-delta", id: turn.openBlock.id, delta });
  }

  private emitReasoningDelta(turn: ActiveTurn, delta: string): void {
    const controller = turn.controller;
    if (!controller) return;
    if (turn.openBlock?.kind !== "reasoning") {
      this.closeOpenBlock(turn);
      const id = `reasoning-${++turn.blockSeq}`;
      turn.openBlock = { kind: "reasoning", id };
      controller.enqueue({ type: "reasoning-start", id });
    }
    this.recordStreamEvent(turn.sessionId, { type: "reasoning-delta", delta });
    controller.enqueue({ type: "reasoning-delta", id: turn.openBlock.id, delta });
  }

  private closeOpenBlock(turn: ActiveTurn): void {
    const controller = turn.controller;
    if (!controller || !turn.openBlock) return;
    if (turn.openBlock.kind === "text") {
      controller.enqueue({ type: "text-end", id: turn.openBlock.id });
    } else {
      controller.enqueue({ type: "reasoning-end", id: turn.openBlock.id });
    }
    turn.openBlock = null;
  }

  private emitInterceptedToolCall(turn: ActiveTurn, call: AcpToolCallEvent): void {
    if (turn.emittedToolCalls.has(call.toolCallId)) return;
    const controller = turn.controller;
    if (!controller) return;

    turn.emittedToolCalls.add(call.toolCallId);
    this.closeOpenBlock(turn);

    this.recordStreamEvent(turn.sessionId, { type: "tool-call", call });
    controller.enqueue({
      type: "tool-call",
      toolCallId: call.toolCallId,
      toolName: call.toolName,
      input: JSON.stringify(call.args ?? {}),
    });

    const rawUsage = turn.latestUsage;
    const usage = toLanguageModelV3Usage(rawUsage);
    const finishReason: LanguageModelV3FinishReason = {
      unified: "tool-calls",
      raw: "tool_calls",
    };
    this.recordStreamEvent(turn.sessionId, {
      type: "finish",
      finishReason,
      usage: rawUsage ? toAcpUsage(rawUsage) : undefined,
    });
    controller.enqueue({
      type: "finish",
      finishReason,
      usage,
    });

    turn.suspendedForToolCall = true;
    turn.cleanupAbort?.();
    turn.cleanupAbort = null;
    turn.controller = null;
    try {
      controller.close();
    } catch {
      // already closed
    }
  }

  private finalizeTurn(turn: ActiveTurn): void {
    const controller = turn.controller;
    turn.cleanupAbort?.();
    turn.cleanupAbort = null;
    if (controller) {
      this.closeOpenBlock(turn);
    }
    turn.controller = null;
    turn.unsubscribe();
    this.activeTurns.delete(turn.sessionId);
    this.notifyTurnEnded(turn);

    if (!controller) return;

    if (turn.promptError) {
      const mapped = mapAcpError(turn.promptError, { geminiHome: this.opts.geminiHome });
      this.recordStreamEvent(turn.sessionId, {
        type: "error",
        message: mapped.message,
      });
      controller.enqueue({ type: "error", error: mapped });
      try {
        controller.close();
      } catch {
        // already closed
      }
      return;
    }

    // promptResult.usage sums across all internal model calls in a multi-tool turn;
    // prefer the last usage_update so OpenCode measures context occupancy, not cumulative spend.
    const isMultiStep = turn.usageUpdateCount > 1 || turn.emittedToolCalls.size > 0;
    const rawUsage =
      isMultiStep && turn.latestUsage
        ? turn.latestUsage
        : hasPositiveUsage(turn.promptResult?.usage)
          ? turn.promptResult!.usage
          : (turn.latestUsage ?? turn.promptResult?.usage);
    if (rawUsage && hasPositiveUsage(rawUsage)) {
      this.lastSessionUsage.set(turn.sessionId, rawUsage);
    }
    const usage = toLanguageModelV3Usage(rawUsage);
    const finishReason = toFinishReason(turn.promptResult?.stopReason);
    if (rawUsage) {
      this.recordStreamEvent(turn.sessionId, {
        type: "usage",
        usage: toAcpUsage(rawUsage),
      });
    }
    this.recordStreamEvent(turn.sessionId, {
      type: "finish",
      finishReason,
      usage: rawUsage ? toAcpUsage(rawUsage) : undefined,
    });
    controller.enqueue({
      type: "finish",
      finishReason,
      usage,
    });
    try {
      controller.close();
    } catch {
      // already closed
    }
  }

  private async handleAbort(turn: ActiveTurn): Promise<void> {
    const controller = turn.controller;
    turn.controller = null;
    await this.cancelTurn(turn, "cancelled");
    if (controller) {
      const abortErr = new Error("ACP stream cancelled");
      abortErr.name = "AbortError";
      try {
        controller.enqueue({ type: "error", error: abortErr });
        controller.close();
      } catch {
        // stream already closed
      }
    }
  }

  /**
   * Enforces strict cancellation order:
   * 1. session/cancel
   * 2. drain remaining ACP updates until prompt settles (bounded timeout)
   * 3. pending.clear()
   */
  private async cancelTurn(turn: ActiveTurn, reason: string): Promise<void> {
    if (turn.cancelling) return;
    turn.cancelling = true;
    turn.suspendedForToolCall = false;
    this.record(turn.sessionId, "cancel", { reason });

    try {
      await turn.transport.sessionCancel(turn.sessionId);
    } catch {
      // ignore cancel send failure if process already exited
    }

    if (!turn.promptSettled) {
      await Promise.race([
        turn.promptPromise.catch(() => undefined),
        new Promise<void>((resolve) => {
          const t = setTimeout(resolve, this.cancelDrainTimeoutMs);
          t.unref?.();
        }),
      ]);
    }

    turn.unsubscribe();
    this.activeTurns.delete(turn.sessionId);
    this.lastSessionUsage.delete(turn.sessionId);
    this.notifyTurnEnded(turn);
    if (this.opts.pending?.clearConversation) {
      this.opts.pending.clearConversation(turn.sessionId, reason);
    } else {
      this.opts.pending?.clear(reason);
    }
  }

  private isMcpTool(name: string): boolean {
    return Boolean(this.mcpToolPrefix && name.startsWith(this.mcpToolPrefix));
  }

  private stripMcpPrefix(name: string): string {
    if (this.mcpToolPrefix && name.startsWith(this.mcpToolPrefix)) {
      return name.slice(this.mcpToolPrefix.length);
    }
    return name;
  }

  private record(sessionId: string, kind: AcpRecordedEvent["kind"], payload: unknown): void {
    this.opts.onRecordEvent?.({
      timestamp: Date.now(),
      sessionId,
      kind,
      payload,
    });
  }

  private recordStreamEvent(sessionId: string, event: AcpStreamEvent): void {
    this.record(sessionId, "stream_event", event);
  }
}
