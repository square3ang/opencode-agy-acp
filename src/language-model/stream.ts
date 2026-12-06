import { createHash } from "node:crypto";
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
  /**
   * Optional prompt index for catch-up continuation on a warm ACP session:
   * sends all messages from this index onward instead of only the final turn.
   */
  catchUpFromIndex?: number;
  /** Initial session context prepended on fresh sessions. */
  initialContext?: string;
  /** True when session instructions were already appended via ACP session _meta. */
  skipSystemMessages?: boolean;
  /** True when prior conversation history was already appended via ACP session _meta. */
  skipHistory?: boolean;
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
  /** Coalescing window in ms to batch parallel tool calls into one OpenCode step (default: 25). */
  toolBatchDelayMs?: number;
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
  /** Images from mid-turn user messages (hook reminders are text-only). */
  trailingImages: AcpPromptContent[];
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
  const rawOutput = raw.outputTokens;
  const reasoning = raw.thoughtTokens;
  // agy acp reports disjoint non-cached inputTokens + cachedReadTokens + outputTokens = totalTokens.
  const inputIsNonCached =
    raw.inputTokens !== undefined &&
    cacheSum > 0 &&
    ((raw.totalTokens !== undefined &&
      (raw.inputTokens + cacheSum + (rawOutput ?? 0) === raw.totalTokens ||
        raw.inputTokens + cacheSum + (rawOutput ?? 0) + (reasoning ?? 0) === raw.totalTokens)) ||
      raw.inputTokens < cacheSum);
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

  const outputExcludesThoughts =
    rawOutput !== undefined &&
    reasoning !== undefined &&
    reasoning > 0 &&
    (rawOutput < reasoning ||
      (inputTotal !== undefined &&
        raw.totalTokens !== undefined &&
        inputTotal + rawOutput + reasoning === raw.totalTokens));
  const outputTotal =
    rawOutput !== undefined
      ? outputExcludesThoughts
        ? rawOutput + (reasoning ?? 0)
        : rawOutput
      : reasoning;
  const text =
    rawOutput !== undefined
      ? outputExcludesThoughts
        ? rawOutput
        : Math.max(0, rawOutput - (reasoning ?? 0))
      : undefined;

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
  const trailingImages: AcpPromptContent[] = [];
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
        const imageNote =
          extracted.images.length > 0
            ? `[${extracted.images.length} image(s) attached to the latest tool result]`
            : "";
        const text = [extracted.text.trim(), imageNote].filter(Boolean).join("\n");
        if (text) {
          trailingMessages.unshift(`<user-update>\n${text}\n</user-update>`);
        }
        trailingImages.unshift(...extracted.images);
      }
    }
  }

  return sawTool
    ? { toolResults, trailingMessages, trailingImages }
    : { toolResults: [], trailingMessages: [], trailingImages: [] };
}

function appendImages(output: unknown, images: readonly AcpPromptContent[]): unknown {
  if (Array.isArray(output)) return [...output, ...images];
  if (output && typeof output === "object" && Array.isArray((output as { content?: unknown }).content)) {
    const rec = output as { content: unknown[] };
    return { ...rec, content: [...rec.content, ...images] };
  }
  const text = typeof output === "string" ? output : JSON.stringify(output ?? null);
  return [{ type: "text", text }, ...images];
}

export function extractToolResults(prompt: LanguageModelV3Prompt): ExtractedToolResult[] {
  return extractTrailingTurnTail(prompt).toolResults;
}

const DATA_URL_BASE64_RE = /^data:[^,]*;base64,(.+)$/s;

function toImageBase64(data: unknown): string | null {
  if (data instanceof Uint8Array) {
    return Buffer.from(data).toString("base64");
  }
  if (typeof data === "string") {
    const trimmed = data.trim();
    if (!trimmed) return null;
    if (/^https?:\/\//i.test(trimmed)) return null;
    if (/^data:/i.test(trimmed)) {
      const match = DATA_URL_BASE64_RE.exec(trimmed);
      return match?.[1] ?? null;
    }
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
      const match = DATA_URL_BASE64_RE.exec(data.href);
      return match?.[1] ?? null;
    }
    if (data.protocol === "file:") {
      try {
        return readFileSync(fileURLToPath(data)).toString("base64");
      } catch {
        return null;
      }
    }
    return null;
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

// Conservative cap below agy CLI <USER_REQUEST> tail-truncation threshold (~32KB-48KB).
const DEFAULT_REPLAY_MAX_BYTES = 24_000;
// Generous safety cap for replay history delivered via ACP _meta.antigravity.systemPrompt.append
// (well inside agy's 512K context window while avoiding <USER_REQUEST> ~32KB-48KB truncation).
const DEFAULT_SYSTEM_REPLAY_MAX_BYTES = 800_000;
const REPLAY_OMISSION_MARKER = "[... earlier conversation omitted ...]";
const REPLAY_CONTEXT_TRUNCATED_SUFFIX = "\n[... context truncated ...]";
const BLOCK_SEP = "\n\n";
const BLOCK_SEP_BYTES = 2;

function utf8Bytes(s: string): number {
  return Buffer.byteLength(s, "utf8");
}

function truncateUtf8(s: string, maxBytes: number): string {
  if (maxBytes <= 0) return "";
  if (utf8Bytes(s) <= maxBytes) return s;
  let lo = 0;
  let hi = s.length;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (utf8Bytes(s.slice(0, mid)) <= maxBytes) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  if (lo > 0) {
    const code = s.charCodeAt(lo - 1);
    if (code >= 0xd800 && code <= 0xdbff) lo--;
  }
  return s.slice(0, lo);
}

function findReplayTailStart(prompt: LanguageModelV3Prompt): number {
  let tailStart = prompt.length;
  let sawTailUser = false;
  for (let i = prompt.length - 1; i >= 0; i--) {
    const msg = prompt[i];
    if (!msg) continue;
    if (msg.role === "assistant" || msg.role === "tool") break;
    if (msg.role === "user") {
      sawTailUser = true;
      tailStart = i;
    } else if (msg.role === "system" && sawTailUser) {
      break;
    }
  }
  if (!sawTailUser && prompt.length > 0) {
    tailStart = prompt.length - 1;
  }
  return tailStart;
}

function formatReplayMessage(
  msg: LanguageModelV3Prompt[number],
  hasInitialContext: boolean,
  limits: { toolCallMaxChars?: number; toolResultMaxChars?: number } = {},
): { text: string; images: AcpPromptContent[] } {
  const toolCallMaxChars = limits.toolCallMaxChars ?? 300;
  const toolResultMaxChars = limits.toolResultMaxChars ?? 1000;
  if (msg.role === "system") {
    // Avoid duplicating system instructions already injected via sanitized initialContext.
    return { text: !hasInitialContext ? msg.content.trim() : "", images: [] };
  }
  if (msg.role === "user") {
    return extractUserParts(msg.content);
  }
  if (msg.role === "assistant") {
    const parts: string[] = [];
    for (const p of msg.content) {
      if (p.type === "text" && p.text) parts.push(p.text);
      else if (p.type === "tool-call") {
        const inputStr = typeof p.input === "string" ? p.input : JSON.stringify(p.input ?? {});
        parts.push(`[Tool call: ${p.toolName}(${inputStr.slice(0, toolCallMaxChars)})]`);
      }
    }
    return { text: parts.length > 0 ? `[Assistant]\n${parts.join("\n")}` : "", images: [] };
  }
  if (msg.role === "tool") {
    const parts: string[] = [];
    for (const p of msg.content) {
      if (p.type === "tool-result") {
        const unwrapped = unwrapToolResultOutput(p.output);
        const raw =
          typeof unwrapped.output === "string"
            ? unwrapped.output
            : JSON.stringify(unwrapped.output ?? "");
        parts.push(`[Tool result: ${p.toolName}] ${raw.slice(0, toolResultMaxChars)}`);
      }
    }
    return { text: parts.join("\n"), images: [] };
  }
  return { text: "", images: [] };
}

/**
 * Formats prior conversation turns (before the latest user turn) for injection via
 * ACP `session/new` `_meta.antigravity.systemPrompt.append`, preserving full context
 * without hitting `<USER_REQUEST>` ~32KB-48KB truncation.
 */
export function formatReplayHistoryForSystemPrompt(
  prompt: LanguageModelV3Prompt,
  opts: {
    maxBytes?: number;
    toolCallMaxChars?: number;
    toolResultMaxChars?: number;
  } = {},
): string | undefined {
  const tailStart = findReplayTailStart(prompt);
  if (tailStart <= 0) return undefined;

  const entries: string[] = [];
  const limits = {
    toolCallMaxChars: opts.toolCallMaxChars ?? 8_000,
    toolResultMaxChars: opts.toolResultMaxChars ?? 32_000,
  };
  for (let i = 0; i < tailStart; i++) {
    const msg = prompt[i];
    if (!msg || msg.role === "system") continue;
    const formatted = formatReplayMessage(msg, true, limits);
    if (formatted.text) entries.push(formatted.text);
  }
  if (entries.length === 0) return undefined;

  const openTag = "<conversation-history>\n";
  const closeTag = "\n</conversation-history>";
  const wrapperBytes = utf8Bytes(openTag) + utf8Bytes(closeTag);
  const maxBytes = opts.maxBytes ?? DEFAULT_SYSTEM_REPLAY_MAX_BYTES;
  const fullBody = entries.join(BLOCK_SEP);
  if (wrapperBytes + utf8Bytes(fullBody) <= maxBytes) {
    return `${openTag}${fullBody}${closeTag}`;
  }

  let remaining = maxBytes - wrapperBytes - utf8Bytes(REPLAY_OMISSION_MARKER);
  if (remaining <= 0) return undefined;

  const kept: string[] = [];
  for (let i = entries.length - 1; i >= 0; i--) {
    const text = entries[i]!;
    const cost = utf8Bytes(text) + BLOCK_SEP_BYTES;
    if (cost <= remaining) {
      kept.unshift(text);
      remaining -= cost;
    } else {
      break;
    }
  }
  if (kept.length === 0) return undefined;
  return `${openTag}${REPLAY_OMISSION_MARKER}${BLOCK_SEP}${kept.join(BLOCK_SEP)}${closeTag}`;
}

// Deltas sent to a warm/reloaded session (catch-up, crash-retry tool results) are new to agy;
// keep them near-complete instead of the 300/1000-char legacy replay truncation.
const LIVE_DELTA_LIMITS = { toolCallMaxChars: 8_000, toolResultMaxChars: 32_000 };

export function formatPromptToAcpContent(
  prompt: LanguageModelV3Prompt,
  opts: {
    initialContext?: string;
    skipSystemMessages?: boolean;
    skipHistory?: boolean;
    reminder?: string;
    lastTurnOnly?: boolean;
    catchUpFromIndex?: number;
    maxReplayBytes?: number;
  } = {},
): AcpPromptContent[] {
  const blocks: string[] = [];
  const images: AcpPromptContent[] = [];

  if (opts.lastTurnOnly) {
    if (opts.reminder?.trim()) {
      blocks.push(opts.reminder.trim());
    }
    if (
      opts.catchUpFromIndex !== undefined &&
      opts.catchUpFromIndex >= 0 &&
      opts.catchUpFromIndex < prompt.length
    ) {
      for (let i = opts.catchUpFromIndex; i < prompt.length; i++) {
        const msg = prompt[i];
        if (!msg) continue;
        if (msg.role === "system") continue;
        const formatted = formatReplayMessage(msg, true, LIVE_DELTA_LIMITS);
        if (formatted.text) blocks.push(formatted.text);
        if (formatted.images.length > 0) images.push(...formatted.images);
      }
    } else {
      const trailingBlocks: string[] = [];
      let sawUser = false;
      let sawTool = false;
      for (let i = prompt.length - 1; i >= 0; i--) {
        const msg = prompt[i];
        if (!msg) continue;
        if (msg.role === "assistant") break;
        if (msg.role === "tool") {
          if (sawUser) break;
          sawTool = true;
          const formatted = formatReplayMessage(msg, true, LIVE_DELTA_LIMITS);
          if (formatted.text) trailingBlocks.unshift(formatted.text);
          continue;
        }
        if (sawTool) break;
        if (msg.role === "user") {
          sawUser = true;
          const extracted = extractUserParts(msg.content);
          if (extracted.text) trailingBlocks.unshift(extracted.text);
          if (extracted.images.length > 0) images.unshift(...extracted.images);
        } else if (msg.role === "system") {
          if (sawUser) break;
          if (msg.content.trim()) trailingBlocks.unshift(msg.content.trim());
        }
      }
      blocks.push(...trailingBlocks);
    }
  } else {
    const rawContext = opts.initialContext?.trim() ?? "";
    const hasInitialContext = Boolean(rawContext);
    const suppressSystemMessages = hasInitialContext || opts.skipSystemMessages === true;
    const reminder = opts.reminder?.trim() ?? "";
    const maxBytes = opts.maxReplayBytes ?? DEFAULT_REPLAY_MAX_BYTES;
    const tailStart = findReplayTailStart(prompt);

    const historyEntries: Array<{ text: string; images: AcpPromptContent[] }> = [];
    const tailBlocks: string[] = [];
    const tailImages: AcpPromptContent[] = [];

    for (let i = 0; i < prompt.length; i++) {
      const msg = prompt[i];
      if (!msg) continue;
      if (i < tailStart) {
        if (opts.skipHistory) continue;
        const formatted = formatReplayMessage(msg, suppressSystemMessages);
        if (formatted.text || formatted.images.length > 0) {
          historyEntries.push(formatted);
        }
      } else {
        const formatted = formatReplayMessage(msg, suppressSystemMessages);
        if (formatted.text) tailBlocks.push(formatted.text);
        tailImages.push(...formatted.images);
      }
    }
    if (reminder) {
      tailBlocks.push(reminder);
    }

    const fullBlocks: string[] = [];
    if (hasInitialContext) fullBlocks.push(rawContext);
    for (const h of historyEntries) {
      if (h.text) fullBlocks.push(h.text);
    }
    fullBlocks.push(...tailBlocks);

    const fullCombined = fullBlocks.join(BLOCK_SEP).trim();
    if (utf8Bytes(fullCombined) <= maxBytes) {
      blocks.push(...fullBlocks);
      for (const h of historyEntries) images.push(...h.images);
      images.push(...tailImages);
    } else {
      const tailText = tailBlocks.join(BLOCK_SEP).trim();
      let remaining = maxBytes - utf8Bytes(tailText);

      // Cap initialContext share so it cannot starve the latest user turn.
      let keptContext = "";
      if (hasInitialContext && remaining > 0) {
        const sepCost = tailText ? BLOCK_SEP_BYTES : 0;
        const maxContextShare =
          historyEntries.length > 0 ? Math.floor(maxBytes * 0.5) : maxBytes;
        const contextBudget = Math.min(maxContextShare, remaining - sepCost);
        if (utf8Bytes(rawContext) <= contextBudget) {
          keptContext = rawContext;
          remaining -= utf8Bytes(keptContext) + sepCost;
        } else if (contextBudget > utf8Bytes(REPLAY_CONTEXT_TRUNCATED_SUFFIX) + 16) {
          const prefix = truncateUtf8(
            rawContext,
            contextBudget - utf8Bytes(REPLAY_CONTEXT_TRUNCATED_SUFFIX),
          ).trimEnd();
          if (prefix) {
            keptContext = `${prefix}${REPLAY_CONTEXT_TRUNCATED_SUFFIX}`;
            remaining -= utf8Bytes(keptContext) + sepCost;
          }
        }
      }

      // Fill conversation history newest-to-oldest until budget is reached.
      const historyWithText = historyEntries.filter((e) => e.text.length > 0);
      const keptHistory: Array<{ text: string; images: AcpPromptContent[] }> = [];
      let droppedHistory = false;
      const hasSurrounding = Boolean(keptContext || tailText);

      if (historyWithText.length > 0 && remaining > 0) {
        let allHistoryBytes = hasSurrounding ? BLOCK_SEP_BYTES : 0;
        for (let i = 0; i < historyWithText.length; i++) {
          if (i > 0) allHistoryBytes += BLOCK_SEP_BYTES;
          allHistoryBytes += utf8Bytes(historyWithText[i]!.text);
        }

        if (allHistoryBytes <= remaining) {
          keptHistory.push(...historyWithText);
          remaining -= allHistoryBytes;
        } else {
          const markerCost =
            utf8Bytes(REPLAY_OMISSION_MARKER) + (hasSurrounding ? BLOCK_SEP_BYTES : 0);
          if (markerCost <= remaining) {
            droppedHistory = true;
            remaining -= markerCost;
            for (let i = historyWithText.length - 1; i >= 0; i--) {
              const entry = historyWithText[i]!;
              const cost = utf8Bytes(entry.text) + BLOCK_SEP_BYTES;
              if (cost <= remaining) {
                keptHistory.unshift(entry);
                remaining -= cost;
              } else {
                break;
              }
            }
          }
        }
      }

      if (keptContext) blocks.push(keptContext);
      if (droppedHistory) blocks.push(REPLAY_OMISSION_MARKER);
      for (const h of keptHistory) {
        blocks.push(h.text);
        images.push(...h.images);
      }
      if (tailText) blocks.push(tailText);
      images.push(...tailImages);
    }
  }

  const combined = blocks.join(BLOCK_SEP).trim();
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

function extractUsedFromUpdate(update: AcpSessionUpdatePayload): number | undefined {
  if (typeof update.used === "number" && Number.isFinite(update.used) && update.used > 0) {
    return Math.round(update.used);
  }
  return undefined;
}

// shortcut: ACP usage_update only sends total `used` tokens; estimate warm-step cacheRead from
// prior step context prefix until agy acp includes per-step cachedReadTokens in usage_update.
function buildUpdateUsage(used: number, cachedPrefixTokens: number): AcpRawUsage {
  const canReusePrefix = cachedPrefixTokens > 0 && used >= cachedPrefixTokens * 0.8;
  const cacheRead = canReusePrefix ? Math.min(cachedPrefixTokens, used) : 0;
  const noCache = Math.max(0, used - cacheRead);
  return {
    inputTokens: noCache,
    ...(cacheRead > 0 ? { cachedReadTokens: cacheRead } : {}),
    outputTokens: 0,
    totalTokens: used,
  };
}

function scaleMultiStepUsage(latestUsed: number, promptUsage: AcpRawUsage): AcpRawUsage {
  const normalized = toLanguageModelV3Usage(promptUsage);
  const promptInputTotal = normalized.inputTokens.total ?? 0;
  const promptCacheRead = normalized.inputTokens.cacheRead ?? 0;
  const promptCacheWrite = normalized.inputTokens.cacheWrite ?? 0;
  let cacheRead = 0;
  let cacheWrite = 0;
  if (promptInputTotal > 0 && (promptCacheRead > 0 || promptCacheWrite > 0)) {
    cacheRead = Math.min(latestUsed, Math.round((latestUsed * promptCacheRead) / promptInputTotal));
    cacheWrite = Math.min(
      latestUsed - cacheRead,
      Math.round((latestUsed * promptCacheWrite) / promptInputTotal),
    );
  }
  const noCache = Math.max(0, latestUsed - cacheRead - cacheWrite);
  const outputTotal = normalized.outputTokens.total;
  const reasoning = normalized.outputTokens.reasoning;
  return {
    inputTokens: noCache,
    ...(cacheRead > 0 ? { cachedReadTokens: cacheRead } : {}),
    ...(cacheWrite > 0
      ? { cachedWriteTokens: cacheWrite }
      : promptUsage.cachedWriteTokens !== undefined
        ? { cachedWriteTokens: 0 }
        : {}),
    outputTokens: outputTotal,
    thoughtTokens: reasoning,
    totalTokens: noCache + cacheRead + cacheWrite + (outputTotal ?? 0),
  };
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
  latestUsed?: number;
  cachedPrefixTokens: number;
  usageUpdateCount: number;
  controller: ReadableStreamDefaultController<LanguageModelV3StreamPart> | null;
  suspendedForToolCall: boolean;
  toolBatchTimer: ReturnType<typeof setTimeout> | null;
  toolBatchStartedAt: number | null;
  bufferedUpdates: AcpSessionUpdatePayload[];
  bufferedInterceptedTools: AcpToolCallEvent[];
  emittedToolCalls: Set<string>;
  injectedTrailingMessages: Set<string>;
  openBlock: { kind: "text" | "reasoning"; id: string } | null;
  blockSeq: number;
  cancelling: boolean;
  cancelPromise?: Promise<void>;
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
  private readonly toolBatchDelayMs: number;
  private readonly activeTurns = new Map<string, ActiveTurn>();
  private readonly lastSessionUsage = new Map<string, AcpRawUsage>();

  constructor(options: AgyLanguageModelOptions) {
    this.opts = options;
    this.modelId = options.modelId;
    this.provider = options.provider ?? "agy-acp";
    this.mcpToolPrefix = options.mcpToolPrefix ?? "mcp_opencode-tools_";
    this.cancelDrainTimeoutMs = options.cancelDrainTimeoutMs ?? 2000;
    this.toolBatchDelayMs = options.toolBatchDelayMs ?? 25;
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
    if (!turn || turn.cancelling) return;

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

  private resolveToolResults(
    turn: ActiveTurn,
    toolResults: readonly ExtractedToolResult[],
    trailingImages: readonly AcpPromptContent[],
  ): void {
    // Hook reminders are text-only, so mid-turn (steer) images ride on the MCP tool result.
    const unseenImages = trailingImages.filter((img) => {
      const key = `img:${createHash("sha1").update(JSON.stringify(img)).digest("hex")}`;
      if (turn.injectedTrailingMessages.has(key)) return false;
      turn.injectedTrailingMessages.add(key);
      return true;
    });
    toolResults.forEach((tr, i) => {
      const isLast = i === toolResults.length - 1;
      this.opts.pending?.resolve({
        toolCallId: tr.toolCallId,
        output: isLast && unseenImages.length > 0 ? appendImages(tr.output, unseenImages) : tr.output,
        isError: tr.isError,
      });
    });
  }

  async doStream(options: LanguageModelV3CallOptions): Promise<LanguageModelV3StreamResult> {
    const { toolResults, trailingMessages, trailingImages } = extractTrailingTurnTail(
      options.prompt,
    );
    const matchedTurn =
      toolResults.length > 0 ? this.findSuspendedTurnForToolResults(toolResults) : undefined;

    let turn: ActiveTurn;
    if (matchedTurn) {
      turn = matchedTurn;
      turn.suspendedForToolCall = false;
      const unseenTrailing = this.collectUnseenTrailingMessages(turn, trailingMessages);
      this.opts.onResumeToolTurn?.(options, turn.sessionId, unseenTrailing);
      this.resolveToolResults(turn, toolResults, trailingImages);
    } else {
      const resolved = await this.opts.resolveSession(options);
      const { transport, sessionId } = resolved;
      const existingTurn = this.activeTurns.get(sessionId);
      const isResumingTurn = Boolean(
        existingTurn && existingTurn.suspendedForToolCall && toolResults.length > 0,
      );

      if (isResumingTurn && existingTurn) {
        resolved.onTurnEnd?.();
        turn = existingTurn;
        turn.suspendedForToolCall = false;
        const unseenTrailing = this.collectUnseenTrailingMessages(turn, trailingMessages);
        this.opts.onResumeToolTurn?.(options, turn.sessionId, unseenTrailing);
        this.resolveToolResults(turn, toolResults, trailingImages);
      } else {
        if (options.abortSignal?.aborted) {
          resolved.onTurnEnd?.();
          const abortErr = new Error("ACP stream cancelled");
          abortErr.name = "AbortError";
          const stream = new ReadableStream<LanguageModelV3StreamPart>({
            start(controller) {
              controller.enqueue({ type: "stream-start", warnings: [] });
              controller.enqueue({ type: "error", error: abortErr });
              controller.close();
            },
          });
          return { stream };
        }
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

        if (
          turn.promptSettled &&
          turn.controller &&
          !turn.suspendedForToolCall &&
          turn.toolBatchTimer === null
        ) {
          this.finalizeTurn(turn);
        }
      },
      cancel: async () => {
        this.clearToolBatchTimer(turn);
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
      skipSystemMessages: resolved.skipSystemMessages,
      skipHistory: resolved.skipHistory,
      reminder: resolved.reminder,
      lastTurnOnly: resolved.continueSession,
      catchUpFromIndex: resolved.catchUpFromIndex,
    });

    const prevUsage = resolved.continueSession ? this.lastSessionUsage.get(sessionId) : undefined;
    const cachedPrefixTokens = prevUsage
      ? (toLanguageModelV3Usage(prevUsage).inputTokens.total ?? 0)
      : 0;

    const turn: ActiveTurn = {
      sessionId,
      transport,
      unsubscribe: () => {},
      promptPromise: Promise.resolve({}),
      promptSettled: false,
      latestUsage:
        cachedPrefixTokens > 0
          ? {
              inputTokens: 0,
              cachedReadTokens: cachedPrefixTokens,
              outputTokens: 0,
              totalTokens: cachedPrefixTokens,
            }
          : undefined,
      latestUsed: undefined,
      cachedPrefixTokens,
      usageUpdateCount: 0,
      controller: null,
      suspendedForToolCall: false,
      toolBatchTimer: null,
      toolBatchStartedAt: null,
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
    // While coalescing a parallel tool-call batch, buffer text/reasoning chunks until resume
    // so they never interleave after tool-call parts before finish.
    if (
      turn.toolBatchTimer !== null &&
      (kind === "agent_message_chunk" || kind === "agent_thought_chunk")
    ) {
      turn.bufferedUpdates.push(update);
      return;
    }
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

  private setLastSessionUsage(sessionId: string, usage: AcpRawUsage): void {
    if (this.lastSessionUsage.has(sessionId)) {
      this.lastSessionUsage.delete(sessionId);
    }
    this.lastSessionUsage.set(sessionId, usage);
    if (this.lastSessionUsage.size > 200) {
      const oldest = this.lastSessionUsage.keys().next().value;
      if (oldest !== undefined) this.lastSessionUsage.delete(oldest);
    }
  }

  private captureUsageUpdate(turn: ActiveTurn, update: AcpSessionUpdatePayload): void {
    const used = extractUsedFromUpdate(update);
    if (!used) return;
    turn.latestUsed = used;
    const captured = buildUpdateUsage(used, turn.cachedPrefixTokens);
    turn.latestUsage = captured;
    turn.usageUpdateCount += 1;
    this.setLastSessionUsage(turn.sessionId, captured);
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

  private clearToolBatchTimer(turn: ActiveTurn): void {
    if (turn.toolBatchTimer !== null) {
      clearTimeout(turn.toolBatchTimer);
      turn.toolBatchTimer = null;
    }
    turn.toolBatchStartedAt = null;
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

    if (this.toolBatchDelayMs <= 0) {
      this.finishToolCallBatch(turn);
      return;
    }

    // Coalesce sibling parallel tool calls emitted within a bounded debounce window into
    // a single AI SDK stream finish so OpenCode executes them concurrently in one step.
    const now = Date.now();
    if (turn.toolBatchStartedAt === null) {
      turn.toolBatchStartedAt = now;
    }
    const maxBatchWindowMs = Math.max(this.toolBatchDelayMs * 3, 60);
    const remaining = Math.max(0, maxBatchWindowMs - (now - turn.toolBatchStartedAt));
    const delay = Math.min(this.toolBatchDelayMs, remaining);
    if (turn.toolBatchTimer !== null) {
      clearTimeout(turn.toolBatchTimer);
      turn.toolBatchTimer = null;
    }
    if (delay === 0) {
      this.finishToolCallBatch(turn);
      return;
    }
    turn.toolBatchTimer = setTimeout(() => {
      turn.toolBatchTimer = null;
      turn.toolBatchStartedAt = null;
      this.finishToolCallBatch(turn);
    }, delay);
    turn.toolBatchTimer.unref?.();
  }

  private finishToolCallBatch(turn: ActiveTurn): void {
    this.clearToolBatchTimer(turn);
    const controller = turn.controller;
    if (!controller || turn.cancelling || turn.suspendedForToolCall) return;

    const rawUsage = turn.latestUsage;
    if (turn.latestUsed !== undefined && turn.latestUsed > 0) {
      turn.cachedPrefixTokens = turn.latestUsed;
    }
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
    this.clearToolBatchTimer(turn);
    const controller = turn.controller;
    turn.cleanupAbort?.();
    turn.cleanupAbort = null;
    if (controller) {
      this.closeOpenBlock(turn);
    }
    turn.controller = null;
    turn.unsubscribe();
    if (this.activeTurns.get(turn.sessionId) === turn) {
      this.activeTurns.delete(turn.sessionId);
    }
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
    // scale its input cache split to latestUsed so OpenCode measures context occupancy
    // without losing cacheRead or output/reasoning counts.
    const promptUsage = hasPositiveUsage(turn.promptResult?.usage)
      ? turn.promptResult!.usage
      : undefined;
    const latestUsed = turn.latestUsed;
    const promptInputTotal = promptUsage
      ? (toLanguageModelV3Usage(promptUsage).inputTokens.total ?? 0)
      : 0;
    const isCumulativePromptUsage =
      Boolean(promptUsage && latestUsed && latestUsed > 0) &&
      (turn.emittedToolCalls.size > 0 ||
        promptInputTotal > Math.max(latestUsed! * 1.25, latestUsed! + 4096));
    const rawUsage = isCumulativePromptUsage
      ? scaleMultiStepUsage(latestUsed!, promptUsage!)
      : (promptUsage ?? turn.latestUsage ?? turn.promptResult?.usage);
    if (rawUsage && hasPositiveUsage(rawUsage)) {
      this.setLastSessionUsage(turn.sessionId, rawUsage);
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
  private cancelTurn(turn: ActiveTurn, reason: string): Promise<void> {
    if (turn.cancelling) return turn.cancelPromise ?? Promise.resolve();
    this.clearToolBatchTimer(turn);
    turn.cancelling = true;
    turn.suspendedForToolCall = false;
    turn.cleanupAbort?.();
    turn.cleanupAbort = null;
    const controller = turn.controller;
    turn.controller = null;
    if (controller) {
      try {
        controller.close();
      } catch {
        // stream already closed
      }
    }
    this.record(turn.sessionId, "cancel", { reason });

    turn.cancelPromise = (async () => {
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
      const isStillActive = this.activeTurns.get(turn.sessionId) === turn;
      if (isStillActive) {
        this.activeTurns.delete(turn.sessionId);
        this.lastSessionUsage.delete(turn.sessionId);
      }
      this.notifyTurnEnded(turn);
      if (isStillActive) {
        if (this.opts.pending?.clearConversation) {
          this.opts.pending.clearConversation(turn.sessionId, reason);
        } else {
          this.opts.pending?.clear(reason);
        }
      }
    })();

    return turn.cancelPromise;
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
