import { createHash, randomUUID } from "node:crypto";
import type {
  PendingToolCall,
  PendingToolResult,
  PendingToolStore,
} from "../types.js";

export interface WaitForResultKey {
  toolCallId?: string;
  conversationId?: string;
  stepIdx?: number;
  toolName?: string;
  args?: Record<string, unknown>;
  signal?: AbortSignal;
}

export type ToolCallListener = (call: PendingToolCall) => void;

interface PendingEntry {
  call: PendingToolCall;
  aliases: Set<string>;
  stepKey?: string;
  fallbackKey?: string;
  promise: Promise<PendingToolResult>;
  resolve: (result: PendingToolResult) => void;
  reject: (error: Error) => void;
  settled: boolean;
  claimed: boolean;
}

/** Recursively canonicalizes values with sorted object keys for stable hashing. */
export function stableStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value) ?? "null";
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => stableStringify(item)).join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  const entries = keys
    .filter((key) => obj[key] !== undefined)
    .map((key) => `${JSON.stringify(key)}:${stableStringify(obj[key])}`);
  return `{${entries.join(",")}}`;
}

export function hashArgs(args: Record<string, unknown> | undefined): string {
  const { toolSummary: _ignored, ...rest } = args ?? {};
  return createHash("sha256")
    .update(stableStringify(rest))
    .digest("hex");
}

function makeStepKey(conversationId: string, stepIdx: number): string {
  return `${conversationId}\0${stepIdx}`;
}

const MAX_SETTLED_UNCLAIMED = 64;

function hasNonEmptyArgs(args: Record<string, unknown> | undefined): boolean {
  if (!args) return false;
  for (const key of Object.keys(args)) {
    if (key !== "toolSummary" && args[key] !== undefined) return true;
  }
  return false;
}

function makeFallbackKey(
  conversationId: string | undefined,
  toolName: string,
  args: Record<string, unknown> | undefined,
): string {
  return `${conversationId ?? ""}\0${toolName}\0${hashArgs(args)}`;
}

export class DefaultPendingToolStore implements PendingToolStore {
  private readonly byId = new Map<string, PendingEntry>();
  private readonly byStep = new Map<string, string>();
  private readonly byFallback = new Map<string, string[]>();
  private readonly listeners = new Set<ToolCallListener>();

  onToolCall(listener: ToolCallListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  before(call: Omit<PendingToolCall, "createdAt">): PendingToolCall {
    const normalizedCallId =
      call.toolCallId ||
      `pre:${call.conversationId ?? ""}:${call.stepIdx ?? ""}:${randomUUID()}`;
    const existing = this.byId.get(normalizedCallId);
    if (existing) {
      // Backfill stepIdx when ACP tool_call registered first and PreToolUse arrives with stepIdx.
      if (
        call.stepIdx !== undefined &&
        existing.call.stepIdx === undefined
      ) {
        const convId = call.conversationId ?? existing.call.conversationId;
        existing.call.stepIdx = call.stepIdx;
        if (convId !== undefined) {
          existing.call.conversationId = convId;
          const backfilledKey = makeStepKey(convId, call.stepIdx);
          existing.stepKey = backfilledKey;
          this.byStep.set(backfilledKey, existing.call.toolCallId);
        }
      }
      return existing.call;
    }

    const fullCall: PendingToolCall = {
      ...call,
      toolCallId: normalizedCallId,
      createdAt: Date.now(),
    };

    // If a waiter already arrived for the same (conversationId, stepIdx), alias both IDs
    // to the same entry without re-emitting an already-emitted synthetic call.
    const stepKey =
      call.conversationId !== undefined && call.stepIdx !== undefined
        ? makeStepKey(call.conversationId, call.stepIdx)
        : undefined;

    if (stepKey !== undefined) {
      const existingId = this.byStep.get(stepKey);
      if (existingId !== undefined) {
        const waiterEntry = this.byId.get(existingId);
        if (waiterEntry && !waiterEntry.settled) {
          waiterEntry.aliases.add(fullCall.toolCallId);
          this.byId.set(fullCall.toolCallId, waiterEntry);
          return waiterEntry.call;
        }
      }
    } else if (fullCall.toolName) {
      // When ACP tool_call arrives without stepIdx after an MCP tools/call synthetic waiter
      // already claimed this tool call, alias to that synthetic waiter instead of duplicating.
      const fallbackKey = makeFallbackKey(
        fullCall.conversationId,
        fullCall.toolName,
        fullCall.args,
      );
      const queue = this.byFallback.get(fallbackKey);
      if (queue) {
        for (const existingId of queue) {
          const waiterEntry = this.byId.get(existingId);
          if (
            waiterEntry &&
            !waiterEntry.settled &&
            waiterEntry.claimed &&
            waiterEntry.aliases.size === 1 &&
            waiterEntry.call.toolCallId.startsWith("mcp:")
          ) {
            waiterEntry.aliases.add(fullCall.toolCallId);
            this.byId.set(fullCall.toolCallId, waiterEntry);
            return waiterEntry.call;
          }
        }
      }
      const incomingHash = hashArgs(fullCall.args);
      const incomingHasArgs = hasNonEmptyArgs(fullCall.args);
      const looseCandidates: PendingEntry[] = [];
      for (const waiterEntry of new Set(this.byId.values())) {
        if (
          !waiterEntry.settled &&
          waiterEntry.claimed &&
          waiterEntry.aliases.size === 1 &&
          waiterEntry.call.toolCallId.startsWith("mcp:") &&
          waiterEntry.call.toolName === fullCall.toolName &&
          (fullCall.conversationId === undefined ||
            waiterEntry.call.conversationId === undefined ||
            waiterEntry.call.conversationId === fullCall.conversationId)
        ) {
          if (hashArgs(waiterEntry.call.args) === incomingHash) {
            waiterEntry.aliases.add(fullCall.toolCallId);
            this.byId.set(fullCall.toolCallId, waiterEntry);
            return waiterEntry.call;
          }
          if (!incomingHasArgs || !hasNonEmptyArgs(waiterEntry.call.args)) {
            looseCandidates.push(waiterEntry);
          }
        }
      }
      if (looseCandidates.length === 1) {
        const waiterEntry = looseCandidates[0]!;
        waiterEntry.aliases.add(fullCall.toolCallId);
        this.byId.set(fullCall.toolCallId, waiterEntry);
        return waiterEntry.call;
      }
    }

    const entry = this.createEntry(fullCall);
    this.registerEntry(entry);
    this.emitToolCall(fullCall);
    return fullCall;
  }

  waitForResult(
    key: WaitForResultKey,
    signal?: AbortSignal,
  ): Promise<PendingToolResult> {
    const effectiveSignal = signal ?? key.signal;
    if (effectiveSignal?.aborted) {
      return Promise.reject(toAbortError(effectiveSignal.reason));
    }

    let entry = this.findEntry(key);

    if (!entry) {
      const syntheticCall: PendingToolCall = {
        toolCallId:
          key.toolCallId ??
          `mcp:${key.conversationId ?? ""}:${key.stepIdx ?? ""}:${randomUUID()}`,
        toolName: key.toolName ?? "",
        args: key.args ?? {},
        conversationId: key.conversationId,
        stepIdx: key.stepIdx,
        createdAt: Date.now(),
      };
      entry = this.createEntry(syntheticCall);
      this.registerEntry(entry);
      this.emitToolCall(syntheticCall);
    }

    entry.claimed = true;
    const promise = entry.promise;
    if (entry.settled) {
      this.cleanupEntry(entry);
    }

    if (!effectiveSignal) {
      return promise;
    }

    return new Promise<PendingToolResult>((resolve, reject) => {
      const onAbort = () => {
        const abortErr = toAbortError(effectiveSignal.reason);
        if (!entry.settled) {
          entry.settled = true;
          entry.reject(abortErr);
          this.cleanupEntry(entry);
        }
        reject(abortErr);
      };
      effectiveSignal.addEventListener("abort", onAbort, { once: true });

      promise.then(
        (res) => {
          effectiveSignal.removeEventListener("abort", onAbort);
          resolve(res);
        },
        (err) => {
          effectiveSignal.removeEventListener("abort", onAbort);
          reject(err);
        },
      );
    });
  }

  resolve(result: PendingToolResult): boolean;
  resolve(toolCallId: string, output: unknown, isError?: boolean): boolean;
  resolve(
    resultOrId: PendingToolResult | string,
    output?: unknown,
    isError?: boolean,
  ): boolean {
    const result: PendingToolResult =
      typeof resultOrId === "string"
        ? { toolCallId: resultOrId, output, isError }
        : resultOrId;

    const entry = this.byId.get(result.toolCallId);
    if (!entry || entry.settled) {
      return false;
    }

    entry.settled = true;
    entry.resolve(result);
    if (entry.claimed) {
      this.cleanupEntry(entry);
    } else if (this.byId.size > MAX_SETTLED_UNCLAIMED) {
      this.evictSettledUnclaimed();
    }
    return true;
  }

  resolveByStepIdx(
    conversationId: string,
    stepIdx: number,
    output: unknown,
    isError?: boolean,
  ): boolean {
    const stepKey = makeStepKey(conversationId, stepIdx);
    const toolCallId = this.byStep.get(stepKey);
    if (toolCallId === undefined) {
      return false;
    }
    return this.resolve({ toolCallId, output, isError });
  }

  reject(toolCallId: string, error: unknown): boolean {
    const entry = this.byId.get(toolCallId);
    if (!entry || entry.settled) {
      return false;
    }

    entry.settled = true;
    entry.reject(error instanceof Error ? error : new Error(String(error)));
    if (entry.claimed) {
      this.cleanupEntry(entry);
    } else if (this.byId.size > MAX_SETTLED_UNCLAIMED) {
      this.evictSettledUnclaimed();
    }
    return true;
  }

  clear(reason?: string): void {
    const err = new Error(reason ?? "Pending tool calls cleared");
    const uniqueEntries = new Set(this.byId.values());
    for (const entry of uniqueEntries) {
      if (!entry.settled) {
        entry.settled = true;
        entry.reject(err);
      }
    }
    this.byId.clear();
    this.byStep.clear();
    this.byFallback.clear();
  }

  clearConversation(conversationId: string, reason?: string): void {
    const err = new Error(reason ?? "Pending tool calls cleared");
    const toRemove: PendingEntry[] = [];
    const seen = new Set<PendingEntry>();
    for (const entry of this.byId.values()) {
      if (seen.has(entry)) continue;
      seen.add(entry);
      if (entry.call.conversationId === conversationId) {
        toRemove.push(entry);
      }
    }
    for (const entry of toRemove) {
      if (!entry.settled) {
        entry.settled = true;
        entry.reject(err);
      }
      this.cleanupEntry(entry);
    }
  }

  get(toolCallId: string): PendingToolCall | undefined {
    return this.byId.get(toolCallId)?.call;
  }

  hasPending(): boolean {
    for (const entry of new Set(this.byId.values())) {
      if (!entry.settled) return true;
    }
    return false;
  }

  size(): number {
    let count = 0;
    for (const entry of new Set(this.byId.values())) {
      if (!entry.settled) count += 1;
    }
    return count;
  }

  private createEntry(call: PendingToolCall): PendingEntry {
    let resolveFn!: (result: PendingToolResult) => void;
    let rejectFn!: (error: Error) => void;
    const promise = new Promise<PendingToolResult>((resolve, reject) => {
      resolveFn = resolve;
      rejectFn = reject;
    });
    // Prevent unhandled rejection when clear() or reject() fires before waitForResult() attaches.
    promise.catch(() => {});

    const stepKey =
      call.conversationId !== undefined && call.stepIdx !== undefined
        ? makeStepKey(call.conversationId, call.stepIdx)
        : undefined;
    const fallbackKey = call.toolName
      ? makeFallbackKey(call.conversationId, call.toolName, call.args)
      : undefined;

    return {
      call,
      aliases: new Set([call.toolCallId]),
      stepKey,
      fallbackKey,
      promise,
      resolve: resolveFn,
      reject: rejectFn,
      settled: false,
      claimed: false,
    };
  }

  private registerEntry(entry: PendingEntry): void {
    this.byId.set(entry.call.toolCallId, entry);
    if (entry.stepKey !== undefined) {
      this.byStep.set(entry.stepKey, entry.call.toolCallId);
    }
    if (entry.fallbackKey !== undefined) {
      const queue = this.byFallback.get(entry.fallbackKey);
      if (queue) {
        queue.push(entry.call.toolCallId);
      } else {
        this.byFallback.set(entry.fallbackKey, [entry.call.toolCallId]);
      }
    }
  }

  private findEntry(key: WaitForResultKey): PendingEntry | undefined {
    if (key.toolCallId !== undefined) {
      const direct = this.byId.get(key.toolCallId);
      if (direct) return direct;
    }

    if (key.conversationId !== undefined && key.stepIdx !== undefined) {
      const stepKey = makeStepKey(key.conversationId, key.stepIdx);
      const id = this.byStep.get(stepKey);
      if (id !== undefined) {
        const byStep = this.byId.get(id);
        if (byStep) return byStep;
      }
    }

    if (key.toolName !== undefined) {
      const fallbackKey = makeFallbackKey(
        key.conversationId,
        key.toolName,
        key.args,
      );
      const queue = this.byFallback.get(fallbackKey);
      if (queue) {
        for (let i = 0; i < queue.length; i++) {
          const id = queue[i]!;
          const entry = this.byId.get(id);
          if (!entry) {
            queue.splice(i, 1);
            i--;
            continue;
          }
          if (!entry.claimed) {
            queue.splice(i, 1);
            if (queue.length === 0) {
              this.byFallback.delete(fallbackKey);
            }
            return entry;
          }
        }
        if (queue.length === 0) {
          this.byFallback.delete(fallbackKey);
        }
      }

      // Secondary fallback: match by exact args hash across undefined conversationId, or
      // allow args-less matching only when at least one side lacks args and a single entry matches.
      const keyHash = hashArgs(key.args);
      const keyHasArgs = hasNonEmptyArgs(key.args);
      const looseCandidates: PendingEntry[] = [];
      for (const entry of new Set(this.byId.values())) {
        if (
          !entry.claimed &&
          entry.call.toolName === key.toolName &&
          (key.conversationId === undefined ||
            entry.call.conversationId === undefined ||
            entry.call.conversationId === key.conversationId)
        ) {
          if (hashArgs(entry.call.args) === keyHash) {
            return entry;
          }
          if (!keyHasArgs || !hasNonEmptyArgs(entry.call.args)) {
            looseCandidates.push(entry);
          }
        }
      }
      if (looseCandidates.length === 1) {
        return looseCandidates[0];
      }
    }

    return undefined;
  }

  private cleanupEntry(entry: PendingEntry): void {
    for (const alias of entry.aliases) {
      if (this.byId.get(alias) === entry) {
        this.byId.delete(alias);
      }
    }
    if (
      entry.stepKey !== undefined &&
      entry.aliases.has(this.byStep.get(entry.stepKey) ?? "")
    ) {
      this.byStep.delete(entry.stepKey);
    }
    if (entry.fallbackKey !== undefined) {
      const queue = this.byFallback.get(entry.fallbackKey);
      if (queue) {
        for (let i = queue.length - 1; i >= 0; i--) {
          if (entry.aliases.has(queue[i] ?? "")) {
            queue.splice(i, 1);
          }
        }
        if (queue.length === 0) {
          this.byFallback.delete(entry.fallbackKey);
        }
      }
    }
  }

  private evictSettledUnclaimed(): void {
    const settledUnclaimed: PendingEntry[] = [];
    const seen = new Set<PendingEntry>();
    for (const entry of this.byId.values()) {
      if (seen.has(entry)) continue;
      seen.add(entry);
      if (entry.settled && !entry.claimed) {
        settledUnclaimed.push(entry);
      }
    }
    const excess = settledUnclaimed.length - MAX_SETTLED_UNCLAIMED;
    for (let i = 0; i < excess; i++) {
      this.cleanupEntry(settledUnclaimed[i]!);
    }
  }

  private emitToolCall(call: PendingToolCall): void {
    for (const listener of this.listeners) {
      listener(call);
    }
  }
}

function toAbortError(reason: unknown): Error {
  if (reason instanceof Error) return reason;
  const err = new Error(reason ? String(reason) : "Tool call aborted");
  err.name = "AbortError";
  return err;
}

export function createPendingToolStore(): DefaultPendingToolStore {
  return new DefaultPendingToolStore();
}
