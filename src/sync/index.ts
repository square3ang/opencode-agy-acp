import { createHash, randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";
import type { SyncDecision, SyncMessage, SyncState } from "../types.js";

export interface ClassifySyncOptions {
  agent?: string;
  catchUpLimit?: number;
}

export interface ClassifySyncResult {
  decision: SyncDecision;
  deltaStartIndex: number;
  fingerprint: string;
  messageHashes: string[];
}

function canonicalize(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (value instanceof URL) {
    return JSON.stringify(value.href);
  }
  if (value instanceof Uint8Array) {
    return JSON.stringify(`bytes:${createHash("sha256").update(value).digest("hex")}`);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalize(item)).join(",")}]`;
  }
  const record = value as Record<string, unknown>;
  const keys = Object.keys(record).sort();
  const pairs: string[] = [];
  for (const key of keys) {
    const val = record[key];
    if (val === undefined) continue;
    pairs.push(`${JSON.stringify(key)}:${canonicalize(val)}`);
  }
  return `{${pairs.join(",")}}`;
}

function sha256(input: string): string {
  return createHash("sha256").update(input).digest("hex");
}

export function hashMessage(message: SyncMessage): string {
  return sha256(canonicalize({ role: message.role, content: message.content }));
}

export function fingerprintHistory(messages: readonly SyncMessage[]): {
  fingerprint: string;
  messageHashes: string[];
} {
  const messageHashes = messages.map(hashMessage);
  const fingerprint = sha256(messageHashes.join("\n"));
  return { fingerprint, messageHashes };
}

const PRUNED_TOOL_MARKER = "[Old tool result content cleared]";

function containsPrunedToolMarker(value: unknown): boolean {
  if (typeof value === "string") {
    return value.includes(PRUNED_TOOL_MARKER);
  }
  if (Array.isArray(value)) {
    return value.some(containsPrunedToolMarker);
  }
  if (value && typeof value === "object") {
    for (const v of Object.values(value as Record<string, unknown>)) {
      if (containsPrunedToolMarker(v)) return true;
    }
  }
  return false;
}

function isPrunedToolMessage(message: SyncMessage | undefined): boolean {
  return message?.role === "tool" && containsPrunedToolMarker(message.content);
}

function isContinuationTail(tail: readonly SyncMessage[]): boolean {
  if (tail.length === 0) return true;
  // resolveSession snapshots syncStore before the assistant replies, so the next turn's
  // tail starts with that single assistant reply before the new tool/user messages.
  const start = tail[0]?.role === "assistant" ? 1 : 0;
  if (start === tail.length) return true;
  // Allow tool results followed by one or more user messages (e.g. <background-result>
  // notifications or queued user messages) as a single continuation turn.
  let sawUser = false;
  for (let i = start; i < tail.length; i++) {
    const role = tail[i]?.role;
    if (role === "tool" && !sawUser) continue;
    if (role === "user") {
      sawUser = true;
      continue;
    }
    return false;
  }
  return true;
}

export function classifySync(
  prev: SyncState | undefined,
  nextMessages: readonly SyncMessage[],
  options: ClassifySyncOptions = {},
): ClassifySyncResult {
  const { fingerprint, messageHashes } = fingerprintHistory(nextMessages);

  if (!prev || prev.messageHashes.length === 0 || nextMessages.length === 0) {
    return { decision: "fresh", deltaStartIndex: 0, fingerprint, messageHashes };
  }

  if (options.agent && prev.agent && options.agent !== prev.agent) {
    return { decision: "changed", deltaStartIndex: 0, fingerprint, messageHashes };
  }

  const prevLen = prev.messageHashes.length;
  if (nextMessages.length < prevLen) {
    // A dramatically shorter history after compaction starts fresh; minor truncation is a divergence.
    const decision: SyncDecision = nextMessages.length <= 2 ? "fresh" : "changed";
    return { decision, deltaStartIndex: 0, fingerprint, messageHashes };
  }

  for (let i = 0; i < prevLen; i++) {
    if (prev.messageHashes[i] !== messageHashes[i]) {
      // OpenCode prunes old tool outputs to "[Old tool result content cleared]" in place;
      // tolerate pruned tool prefix entries instead of discarding the warm ACP session.
      if (isPrunedToolMessage(nextMessages[i])) {
        continue;
      }
      return { decision: "changed", deltaStartIndex: 0, fingerprint, messageHashes };
    }
  }

  const tail = nextMessages.slice(prevLen);
  if (isContinuationTail(tail)) {
    return { decision: "continue", deltaStartIndex: prevLen, fingerprint, messageHashes };
  }

  const catchUpLimit = options.catchUpLimit ?? 24;
  if (tail.length <= catchUpLimit) {
    return { decision: "catch-up", deltaStartIndex: prevLen, fingerprint, messageHashes };
  }

  return { decision: "changed", deltaStartIndex: 0, fingerprint, messageHashes };
}

const MAX_PERSISTED_ENTRIES = 500;

export class SyncStore {
  private readonly entries = new Map<string, SyncState>();
  private readonly dirtyKeys = new Set<string>();
  private readonly filePath?: string;

  constructor(filePath?: string) {
    this.filePath = filePath;
    if (filePath) {
      this.load();
    }
  }

  get(opencodeSessionId: string): SyncState | undefined {
    return this.entries.get(opencodeSessionId);
  }

  set(state: SyncState): void {
    this.entries.set(state.opencodeSessionId, {
      ...state,
      messageHashes: [...state.messageHashes],
    });
    this.dirtyKeys.add(state.opencodeSessionId);
    this.persist();
  }

  delete(opencodeSessionId: string): boolean {
    const removed = this.entries.delete(opencodeSessionId);
    if (removed) {
      this.dirtyKeys.add(opencodeSessionId);
      this.persist();
    }
    return removed;
  }

  /** Clean up a completed subagent/task session immediately. */
  releaseSubagent(sessionId: string): boolean {
    return this.delete(sessionId);
  }

  list(): SyncState[] {
    return Array.from(this.entries.values());
  }

  /**
   * Finds the longest matching persisted parent session whose history is an exact
   * continuation prefix of `nextMessages`, enabling ACP `session/fork` without replay.
   */
  findForkParent(
    nextMessages: readonly SyncMessage[],
    options: { excludeSessionId?: string; agent?: string } = {},
  ): SyncState | undefined {
    if (nextMessages.length < 2) return undefined;
    let best: SyncState | undefined;
    for (const candidate of this.entries.values()) {
      if (candidate.opencodeSessionId === options.excludeSessionId) continue;
      if (
        candidate.messageHashes.length === 0 ||
        candidate.messageHashes.length > nextMessages.length
      ) {
        continue;
      }
      const res = classifySync(candidate, nextMessages, { agent: options.agent });
      if (res.decision !== "continue") continue;
      if (
        !best ||
        candidate.messageHashes.length > best.messageHashes.length ||
        (candidate.messageHashes.length === best.messageHashes.length &&
          (candidate.updatedAt ?? 0) > (best.updatedAt ?? 0))
      ) {
        best = candidate;
      }
    }
    return best;
  }

  private load(): void {
    if (!this.filePath || !existsSync(this.filePath)) return;
    try {
      const raw = readFileSync(this.filePath, "utf8");
      const parsed = JSON.parse(raw) as Record<string, SyncState>;
      for (const [id, state] of Object.entries(parsed)) {
        if (state && typeof state.agySessionId === "string" && Array.isArray(state.messageHashes)) {
          this.entries.set(id, state);
        }
      }
    } catch {
      // Corrupt or unreadable state file starts clean; recovery falls back to fresh sessions.
    }
  }

  private persist(): void {
    if (!this.filePath) return;
    const dir = dirname(this.filePath);
    mkdirSync(dir, { recursive: true });
    let data: Record<string, SyncState> = {};
    // Merge only keys modified by this instance over on-disk entries from sibling workspaces.
    if (existsSync(this.filePath)) {
      try {
        const existing = JSON.parse(readFileSync(this.filePath, "utf8")) as Record<string, SyncState>;
        for (const [id, state] of Object.entries(existing)) {
          if (state && typeof state.agySessionId === "string" && Array.isArray(state.messageHashes)) {
            data[id] = state;
          }
        }
      } catch {
        // overwrite corrupt file
      }
    }
    for (const id of this.dirtyKeys) {
      const state = this.entries.get(id);
      if (state) {
        data[id] = state;
      } else {
        delete data[id];
      }
    }
    const items = Object.entries(data);
    if (items.length > MAX_PERSISTED_ENTRIES) {
      items.sort((a, b) => (b[1].updatedAt ?? 0) - (a[1].updatedAt ?? 0));
      data = Object.fromEntries(items.slice(0, MAX_PERSISTED_ENTRIES));
    }
    const tmpPath = `${this.filePath}.tmp.${process.pid}.${randomBytes(4).toString("hex")}`;
    writeFileSync(tmpPath, JSON.stringify(data), "utf8");
    renameSync(tmpPath, this.filePath);
    this.dirtyKeys.clear();
  }
}

export function createSyncStore(filePath?: string): SyncStore {
  return new SyncStore(filePath);
}
