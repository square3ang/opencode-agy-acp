import { afterEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  SyncStore,
  classifySync,
  createSyncStore,
  fingerprintHistory,
  hashMessage,
} from "../src/sync/index.js";
import type { SyncMessage, SyncState } from "../src/types.js";

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), "agy-sync-test-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

function makePrevState(
  messages: readonly SyncMessage[],
  overrides: Partial<SyncState> = {},
): SyncState {
  const { fingerprint, messageHashes } = fingerprintHistory(messages);
  return {
    opencodeSessionId: "oc-1",
    agySessionId: "agy-1",
    fingerprint,
    messageHashes,
    updatedAt: 1_700_000_000_000,
    ...overrides,
  };
}

describe("fingerprintHistory & hashMessage", () => {
  test("produces stable hashes regardless of object key order or undefined properties", () => {
    const m1: SyncMessage = {
      role: "assistant",
      content: { b: 2, a: 1, nested: { z: true, y: "ok", skip: undefined } },
    };
    const m2: SyncMessage = {
      role: "assistant",
      content: { nested: { y: "ok", z: true }, a: 1, b: 2 },
    };

    expect(hashMessage(m1)).toBe(hashMessage(m2));
    expect(fingerprintHistory([m1]).fingerprint).toBe(fingerprintHistory([m2]).fingerprint);
  });

  test("changes hash when role, content, or order changes", () => {
    const a: SyncMessage = { role: "user", content: "hello" };
    const b: SyncMessage = { role: "assistant", content: "hello" };
    const c: SyncMessage = { role: "user", content: "world" };

    expect(hashMessage(a)).not.toBe(hashMessage(b));
    expect(hashMessage(a)).not.toBe(hashMessage(c));
    expect(fingerprintHistory([a, c]).fingerprint).not.toBe(
      fingerprintHistory([c, a]).fingerprint,
    );
  });

  test("hashes URL and Uint8Array/Buffer media content distinctly", () => {
    const urlA: SyncMessage = { role: "user", content: [{ type: "file", data: new URL("https://example.com/a.png") }] };
    const urlB: SyncMessage = { role: "user", content: [{ type: "file", data: new URL("https://example.com/b.png") }] };
    const urlA2: SyncMessage = { role: "user", content: [{ type: "file", data: new URL("https://example.com/a.png") }] };

    expect(hashMessage(urlA)).toBe(hashMessage(urlA2));
    expect(hashMessage(urlA)).not.toBe(hashMessage(urlB));
    expect(fingerprintHistory([urlA]).fingerprint).not.toBe(fingerprintHistory([urlB]).fingerprint);

    const bytesA: SyncMessage = { role: "user", content: [{ type: "file", data: new Uint8Array([1, 2, 3, 4]) }] };
    const bytesB: SyncMessage = { role: "user", content: [{ type: "file", data: new Uint8Array([1, 2, 3, 5]) }] };
    const bufA: SyncMessage = { role: "user", content: [{ type: "file", data: Buffer.from([1, 2, 3, 4]) }] };

    expect(hashMessage(bytesA)).toBe(hashMessage(bufA));
    expect(hashMessage(bytesA)).not.toBe(hashMessage(bytesB));
    expect(fingerprintHistory([bytesA]).fingerprint).not.toBe(fingerprintHistory([bytesB]).fingerprint);
  });
});

describe("classifySync", () => {
  const base: SyncMessage[] = [
    { role: "user", content: "hi" },
    { role: "assistant", content: "hello" },
  ];

  test("returns fresh when prev is missing, empty, or next is empty", () => {
    expect(classifySync(undefined, base).decision).toBe("fresh");
    expect(classifySync(makePrevState([]), base).decision).toBe("fresh");
    expect(classifySync(makePrevState(base), []).decision).toBe("fresh");
  });

  test("returns fresh after compaction truncation (<= 2 messages)", () => {
    const longHistory: SyncMessage[] = [
      { role: "user", content: "m1" },
      { role: "assistant", content: "m2" },
      { role: "user", content: "m3" },
      { role: "assistant", content: "m4" },
    ];
    const compacted: SyncMessage[] = [
      { role: "user", content: "summary of prior conversation" },
      { role: "user", content: "next question" },
    ];
    const res = classifySync(makePrevState(longHistory), compacted);
    expect(res.decision).toBe("fresh");
    expect(res.deltaStartIndex).toBe(0);
  });

  test("returns continue for exact prefix + user, tool, or tool+user tail", () => {
    const prev = makePrevState(base);

    const nextUser = classifySync(prev, [...base, { role: "user", content: "next" }]);
    expect(nextUser.decision).toBe("continue");
    expect(nextUser.deltaStartIndex).toBe(2);

    const nextTool = classifySync(prev, [
      ...base,
      { role: "tool", content: { id: "t1", output: "ok" } },
    ]);
    expect(nextTool.decision).toBe("continue");
    expect(nextTool.deltaStartIndex).toBe(2);

    const nextMultiToolUser = classifySync(prev, [
      ...base,
      { role: "tool", content: { id: "t1", output: "1" } },
      { role: "tool", content: { id: "t2", output: "2" } },
      { role: "user", content: "follow up" },
    ]);
    expect(nextMultiToolUser.decision).toBe("continue");
    expect(nextMultiToolUser.deltaStartIndex).toBe(2);

    const identical = classifySync(prev, base);
    expect(identical.decision).toBe("continue");
    expect(identical.deltaStartIndex).toBe(2);

    // Pre-reply snapshot (ends with user) followed by [assistant, user] on the next turn.
    const preReply = makePrevState([{ role: "user", content: "hi" }]);
    const nextTurnAfterReply = classifySync(preReply, [
      { role: "user", content: "hi" },
      { role: "assistant", content: "hello" },
      { role: "user", content: "next" },
    ]);
    expect(nextTurnAfterReply.decision).toBe("continue");
    expect(nextTurnAfterReply.deltaStartIndex).toBe(1);
  });

  test("returns catch-up for multi-turn append within raised default catchUpLimit (24)", () => {
    const prev = makePrevState(base);
    const next: SyncMessage[] = [
      ...base,
      ...Array.from({ length: 6 }, (_, i) => [
        { role: "user" as const, content: `q${i + 2}` },
        { role: "assistant" as const, content: `a${i + 2}` },
      ]).flat(),
      { role: "user", content: "q-final" },
    ];
    const res = classifySync(prev, next);
    expect(res.decision).toBe("catch-up");
    expect(res.deltaStartIndex).toBe(2);
  });

  test("returns changed when append exceeds catchUpLimit, prefix diverges, or agent switches", () => {
    const prev = makePrevState(base, { agent: "build" });

    const tooMany: SyncMessage[] = [
      ...base,
      { role: "user", content: "u1" },
      { role: "assistant", content: "a1" },
      { role: "user", content: "u2" },
      { role: "assistant", content: "a2" },
    ];
    expect(classifySync(prev, tooMany, { catchUpLimit: 2 }).decision).toBe("changed");

    const edited: SyncMessage[] = [
      { role: "user", content: "EDITED" },
      { role: "assistant", content: "hello" },
      { role: "user", content: "next" },
    ];
    expect(classifySync(prev, edited).decision).toBe("changed");

    const switchedAgent = classifySync(prev, [...base, { role: "user", content: "next" }], {
      agent: "plan",
    });
    expect(switchedAgent.decision).toBe("changed");
    expect(switchedAgent.deltaStartIndex).toBe(0);

    // Minor truncation (> 2 messages remaining) is treated as divergence, not compaction.
    const longPrev = makePrevState([
      { role: "user", content: "1" },
      { role: "assistant", content: "2" },
      { role: "user", content: "3" },
      { role: "assistant", content: "4" },
    ]);
    const truncated = [
      { role: "user", content: "1" },
      { role: "assistant", content: "2" },
      { role: "user", content: "3" },
    ];
    expect(classifySync(longPrev, truncated).decision).toBe("changed");
  });
});

describe("SyncStore persistence & subagent cleanup", () => {
  test("persists session map to disk and recovers on restart", () => {
    const dir = makeTempDir();
    const storePath = join(dir, "state", "sync-map.json");
    const store1 = createSyncStore(storePath);

    const state = makePrevState([{ role: "user", content: "hello" }], {
      opencodeSessionId: "oc-main",
      agySessionId: "agy-main",
      agent: "build",
    });
    store1.set(state);

    // Re-open in a fresh SyncStore instance simulating process restart.
    const store2 = new SyncStore(storePath);
    const recovered = store2.get("oc-main");
    expect(recovered).toEqual(state);
    expect(store2.list()).toHaveLength(1);
  });

  test("starts clean if persisted JSON is corrupted", () => {
    const dir = makeTempDir();
    const storePath = join(dir, "corrupt.json");
    writeFileSync(storePath, "{not valid json", "utf8");

    const store = new SyncStore(storePath);
    expect(store.list()).toEqual([]);
  });

  test("releaseSubagent removes subagent entry and persists deletion", () => {
    const dir = makeTempDir();
    const storePath = join(dir, "sync.json");
    const store = new SyncStore(storePath);

    store.set(
      makePrevState([{ role: "user", content: "main" }], {
        opencodeSessionId: "main-1",
        agySessionId: "agy-main-1",
      }),
    );
    store.set(
      makePrevState([{ role: "user", content: "task" }], {
        opencodeSessionId: "sub-1",
        agySessionId: "agy-sub-1",
      }),
    );

    expect(store.releaseSubagent("sub-1")).toBe(true);
    expect(store.releaseSubagent("sub-1")).toBe(false);
    expect(store.get("sub-1")).toBeUndefined();
    expect(store.get("main-1")?.agySessionId).toBe("agy-main-1");

    const reloaded = new SyncStore(storePath);
    expect(reloaded.get("sub-1")).toBeUndefined();
    expect(reloaded.get("main-1")?.agySessionId).toBe("agy-main-1");
  });

  test("preserves sibling workspace sessions when two SyncStore instances persist concurrently", () => {
    const dir = makeTempDir();
    const storePath = join(dir, "shared-sync.json");
    const ws1 = new SyncStore(storePath);
    const ws2 = new SyncStore(storePath);

    ws1.set(
      makePrevState([{ role: "user", content: "from ws1" }], {
        opencodeSessionId: "oc-ws1",
        agySessionId: "agy-ws1",
      }),
    );
    ws2.set(
      makePrevState([{ role: "user", content: "from ws2" }], {
        opencodeSessionId: "oc-ws2",
        agySessionId: "agy-ws2",
      }),
    );

    const reloaded = new SyncStore(storePath);
    expect(reloaded.get("oc-ws1")?.agySessionId).toBe("agy-ws1");
    expect(reloaded.get("oc-ws2")?.agySessionId).toBe("agy-ws2");
  });

  test("does not clobber sibling updates or resurrect sibling deletions of pre-existing entries", () => {
    const dir = makeTempDir();
    const storePath = join(dir, "preexisting-sync.json");

    const ws1 = new SyncStore(storePath);
    ws1.set(
      makePrevState([{ role: "user", content: "v1" }], {
        opencodeSessionId: "oc-shared",
        agySessionId: "agy-v1",
      }),
    );
    ws1.set(
      makePrevState([{ role: "user", content: "to-delete" }], {
        opencodeSessionId: "oc-del",
        agySessionId: "agy-del",
      }),
    );

    // ws2 loads pre-existing oc-shared (v1) and oc-del into memory.
    const ws2 = new SyncStore(storePath);

    // ws1 updates oc-shared to v2 and deletes oc-del on disk.
    ws1.set(
      makePrevState([{ role: "user", content: "v2" }], {
        opencodeSessionId: "oc-shared",
        agySessionId: "agy-v2",
      }),
    );
    ws1.delete("oc-del");

    // ws2 persists an unrelated session; it must not overwrite oc-shared or resurrect oc-del.
    ws2.set(
      makePrevState([{ role: "user", content: "from ws2" }], {
        opencodeSessionId: "oc-ws2",
        agySessionId: "agy-ws2",
      }),
    );

    const reloaded = new SyncStore(storePath);
    expect(reloaded.get("oc-shared")?.agySessionId).toBe("agy-v2");
    expect(reloaded.get("oc-del")).toBeUndefined();
    expect(reloaded.get("oc-ws2")?.agySessionId).toBe("agy-ws2");
  });

  test("findForkParent selects longest matching continuation prefix for session/fork", () => {
    const store = createSyncStore();
    const sharedPrefix: SyncMessage[] = [
      { role: "user", content: "q1" },
      { role: "assistant", content: "a1" },
    ];
    const deeperPrefix: SyncMessage[] = [
      ...sharedPrefix,
      { role: "user", content: "q2" },
      { role: "assistant", content: "a2" },
    ];
    store.set(
      makePrevState(sharedPrefix, {
        opencodeSessionId: "oc-parent-short",
        agySessionId: "agy-short",
        agent: "build",
      }),
    );
    store.set(
      makePrevState(deeperPrefix, {
        opencodeSessionId: "oc-parent-deep",
        agySessionId: "agy-deep",
        agent: "build",
      }),
    );

    const forkedMessages: SyncMessage[] = [...deeperPrefix, { role: "user", content: "q3-fork" }];
    expect(
      store.findForkParent(forkedMessages, { excludeSessionId: "oc-fork-1", agent: "build" })
        ?.agySessionId,
    ).toBe("agy-deep");
    // Agent mismatch does not fork across incompatible agent prompts.
    expect(
      store.findForkParent(forkedMessages, { excludeSessionId: "oc-fork-1", agent: "plan" }),
    ).toBeUndefined();
    // Single-message new session never matches a fork parent.
    expect(
      store.findForkParent([{ role: "user", content: "q1" }], { excludeSessionId: "oc-new" }),
    ).toBeUndefined();
  });

  test("classifySync tolerates pruned old tool outputs and consecutive user/background-result tails", () => {
    const history: SyncMessage[] = [
      { role: "user", content: "check files" },
      { role: "assistant", content: [{ type: "tool-call", toolCallId: "t1", toolName: "read" }] },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "t1",
            toolName: "read",
            output: { type: "text", value: "large file body..." },
          },
        ],
      },
      { role: "assistant", content: "checked" },
      { role: "user", content: "next" },
    ];
    const prev = makePrevState(history);

    // OpenCode prunes old tool output in place + appends assistant reply + background-result + user message.
    const next: SyncMessage[] = [
      history[0]!,
      history[1]!,
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "t1",
            toolName: "read",
            output: { type: "text", value: "[Old tool result content cleared]" },
          },
        ],
      },
      history[3]!,
      history[4]!,
      { role: "assistant", content: "done" },
      { role: "user", content: "<background-result>subagent finished</background-result>" },
      { role: "user", content: "continue please" },
    ];
    const res = classifySync(prev, next);
    expect(res.decision).toBe("continue");
    expect(res.deltaStartIndex).toBe(5);

    // Non-pruned modification of a user message must still trigger "changed".
    const editedUser: SyncMessage[] = [
      { role: "user", content: "EDITED" },
      ...next.slice(1),
    ];
    expect(classifySync(prev, editedUser).decision).toBe("changed");
  });
});
