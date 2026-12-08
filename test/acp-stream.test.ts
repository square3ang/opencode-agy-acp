import { describe, expect, test } from "bun:test";
import { EventEmitter } from "node:events";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import {
  APICallError,
  type LanguageModelV3,
  type LanguageModelV3Prompt,
  type LanguageModelV3StreamPart,
} from "@ai-sdk/provider";
import agyAcpPlugin, { AGY_ACP_AUTO_COMPACT_CONTEXT_CAP, PROVIDER_ID } from "../src/index.js";
import {
  AcpConnection,
  AcpProcessManager,
  type AcpSessionPromptResult,
  type AcpSessionUpdateParams,
  type AcpSpawnFn,
  type ChildProcessLike,
  type JsonRpcRequest,
} from "../src/acp/index.js";
import {
  AcpRpcError,
  AgyLanguageModel,
  formatPromptToAcpContent,
  formatReplayHistoryForSystemPrompt,
  isRetryableAcpError,
  mapAcpError,
  type AcpRecordedEvent,
  type AcpStreamTransport,
} from "../src/language-model/index.js";
import type { PendingToolCall, PendingToolResult, PendingToolStore } from "../src/types.js";
import { createPendingToolStore } from "../src/tools/index.js";

const FIXTURES_DIR = join(import.meta.dir, "fixtures", "recordings");

function loadFixture<T>(name: string): T {
  return JSON.parse(readFileSync(join(FIXTURES_DIR, name), "utf8")) as T;
}

class FakeAcpChild extends EventEmitter implements ChildProcessLike {
  readonly stdin = new PassThrough();
  readonly stdout = new PassThrough();
  readonly stderr = new PassThrough();
  pid = 4242;
  killed = false;
  exitCode: number | null = null;

  private buf = "";

  constructor(
    private readonly onRequest: (
      req: JsonRpcRequest,
      send: (msg: Record<string, unknown>) => void,
    ) => void | Promise<void>,
  ) {
    super();
    this.stdin.on("data", (chunk: Buffer | string) => {
      this.buf += chunk.toString();
      let idx = this.buf.indexOf("\n");
      while (idx !== -1) {
        const line = this.buf.slice(0, idx).trim();
        this.buf = this.buf.slice(idx + 1);
        if (line) {
          const msg = JSON.parse(line) as JsonRpcRequest;
          void this.onRequest(msg, (out) => {
            this.stdout.write(`${JSON.stringify(out)}\n`);
          });
        }
        idx = this.buf.indexOf("\n");
      }
    });
  }

  kill(): boolean {
    this.killed = true;
    this.exitCode = 0;
    this.emit("exit", 0, null);
    return true;
  }
}

async function collectStream(
  stream: ReadableStream<LanguageModelV3StreamPart>,
): Promise<LanguageModelV3StreamPart[]> {
  const parts: LanguageModelV3StreamPart[] = [];
  const reader = stream.getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  return parts;
}

function createFakePendingStore(onClear?: (reason?: string) => void): {
  store: PendingToolStore;
  resolved: PendingToolResult[];
  waitForResolve: (toolCallId: string) => Promise<PendingToolResult>;
} {
  const resolved: PendingToolResult[] = [];
  const waiters = new Map<string, (res: PendingToolResult) => void>();

  const store: PendingToolStore = {
    before(call: Omit<PendingToolCall, "createdAt">): PendingToolCall {
      return { ...call, createdAt: Date.now() };
    },
    waitForResult(key): Promise<PendingToolResult> {
      const id = key.toolCallId ?? "";
      return new Promise<PendingToolResult>((resolve) => {
        waiters.set(id, resolve);
      });
    },
    resolve(result: PendingToolResult): boolean {
      resolved.push(result);
      const w = waiters.get(result.toolCallId);
      if (w) {
        waiters.delete(result.toolCallId);
        w(result);
        return true;
      }
      return true;
    },
    resolveByStepIdx(): boolean {
      return false;
    },
    clear(reason?: string): void {
      onClear?.(reason);
      waiters.clear();
    },
  };

  return {
    store,
    resolved,
    waitForResolve: (toolCallId: string) =>
      new Promise<PendingToolResult>((resolve) => {
        waiters.set(toolCallId, resolve);
      }),
  };
}

describe("AgyLanguageModel + AcpConnection replay recordings", () => {
  test("replays text + reasoning chunks, usage aggregation, and recording hook", async () => {
    const fixture = loadFixture<{
      sessionId: string;
      initializeResult: Record<string, unknown>;
      promptUpdates: Array<Record<string, unknown>>;
      promptResult: Record<string, unknown>;
    }>("text-reasoning.json");

    const spawnProcess: AcpSpawnFn = () =>
      new FakeAcpChild((req, send) => {
        if (req.method === "initialize") {
          send({ jsonrpc: "2.0", id: req.id, result: fixture.initializeResult });
        } else if (req.method === "session/new") {
          send({ jsonrpc: "2.0", id: req.id, result: { sessionId: fixture.sessionId } });
        } else if (req.method === "session/prompt") {
          for (const update of fixture.promptUpdates) {
            send({
              jsonrpc: "2.0",
              method: "session/update",
              params: { sessionId: fixture.sessionId, update },
            });
          }
          send({ jsonrpc: "2.0", id: req.id, result: fixture.promptResult });
        }
      });

    const conn = new AcpConnection({
      cwd: "/tmp/project",
      geminiHome: "/tmp/gemini-home",
      includeDefaultCustomizations: false,
      spawnProcess,
    });
    const init = await conn.initialize();
    expect(init.agentCapabilities?.loadSession).toBe(true);
    expect(init.agentCapabilities?.sessionCapabilities?.fork).toBeUndefined();

    const session = await conn.sessionNew({ cwd: "/tmp/project" });
    expect(session.sessionId).toBe(fixture.sessionId);

    const recorded: AcpRecordedEvent[] = [];
    const model = new AgyLanguageModel({
      modelId: "gemini-2.5-pro",
      resolveSession: () => ({ transport: conn, sessionId: session.sessionId }),
      onRecordEvent: (ev) => recorded.push(ev),
    });

    const { stream } = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Say hi" }] }],
    });
    const parts = await collectStream(stream);

    const types = parts.map((p) => p.type);
    expect(types).toEqual([
      "stream-start",
      "reasoning-start",
      "reasoning-delta",
      "reasoning-delta",
      "reasoning-end",
      "text-start",
      "text-delta",
      "text-delta",
      "text-end",
      "finish",
    ]);

    const reasoningText = parts
      .filter((p) => p.type === "reasoning-delta")
      .map((p) => p.delta)
      .join("");
    expect(reasoningText).toBe("Let me think carefully.");

    const answerText = parts
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(answerText).toBe("Hello from agy!");

    const finish = parts.find((p) => p.type === "finish");
    expect(finish?.type).toBe("finish");
    if (finish?.type === "finish") {
      expect(finish.finishReason).toEqual({ unified: "stop", raw: "end_turn" });
      expect(finish.usage.inputTokens).toEqual({
        total: 120,
        noCache: 80,
        cacheRead: 40,
        cacheWrite: undefined,
      });
      expect(finish.usage.outputTokens).toEqual({
        total: 45,
        text: 30,
        reasoning: 15,
      });
    }

    expect(recorded.some((r) => r.kind === "session_update")).toBe(true);
    expect(recorded.some((r) => r.kind === "prompt_result")).toBe(true);
    await conn.close();
  });

  test("intercepts MCP tool call -> finishReason tool-calls -> resumes on next turn tool-result", async () => {
    const fixture = loadFixture<{
      sessionId: string;
      beforeToolUpdates: Array<Record<string, unknown>>;
      afterToolUpdates: Array<Record<string, unknown>>;
      promptResult: Record<string, unknown>;
    }>("mcp-tool-roundtrip.json");

    const pending = createFakePendingStore();
    let promptCalls = 0;

    const spawnProcess: AcpSpawnFn = () =>
      new FakeAcpChild(async (req, send) => {
        if (req.method === "initialize") {
          send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1 } });
        } else if (req.method === "session/new") {
          send({ jsonrpc: "2.0", id: req.id, result: { sessionId: fixture.sessionId } });
        } else if (req.method === "session/prompt") {
          promptCalls++;
          for (const update of fixture.beforeToolUpdates) {
            send({
              jsonrpc: "2.0",
              method: "session/update",
              params: { sessionId: fixture.sessionId, update },
            });
          }
          // Block like HTTP MCP tools/call waiting for OpenCode's tool-result.
          await pending.waitForResolve("tc-mcp-1");
          for (const update of fixture.afterToolUpdates) {
            send({
              jsonrpc: "2.0",
              method: "session/update",
              params: { sessionId: fixture.sessionId, update },
            });
          }
          send({ jsonrpc: "2.0", id: req.id, result: fixture.promptResult });
        }
      });

    const conn = new AcpConnection({
      cwd: "/tmp/project",
      geminiHome: "/tmp/gemini-home",
      spawnProcess,
    });
    await conn.initialize();
    await conn.sessionNew({ cwd: "/tmp/project" });

    const model = new AgyLanguageModel({
      modelId: "gemini-2.5-pro",
      pending: pending.store,
      resolveSession: () => ({ transport: conn, sessionId: fixture.sessionId }),
    });

    // Turn 1: emits intercepted tool-call and finishes with tool-calls.
    const first = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Read README.md" }] }],
    });
    const firstParts = await collectStream(first.stream);

    const toolCall = firstParts.find((p) => p.type === "tool-call");
    expect(toolCall?.type).toBe("tool-call");
    if (toolCall?.type === "tool-call") {
      expect(toolCall.toolCallId).toBe("tc-mcp-1");
      expect(toolCall.toolName).toBe("read_note");
      expect(JSON.parse(toolCall.input)).toEqual({ path: "README.md" });
    }
    const firstFinish = firstParts.find((p) => p.type === "finish");
    expect(firstFinish?.type === "finish" && firstFinish.finishReason.unified).toBe("tool-calls");

    // Turn 2: OpenCode returns tool-result -> resumes same ACP turn without new session/prompt.
    const second = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Read README.md" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "tc-mcp-1",
              toolName: "read_note",
              output: { type: "text", value: "hello world" },
            },
          ],
        },
      ],
    });
    const secondParts = await collectStream(second.stream);

    expect(promptCalls).toBe(1);
    expect(pending.resolved).toEqual([
      { toolCallId: "tc-mcp-1", output: "hello world", isError: false },
    ]);
    const finalText = secondParts
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(finalText).toBe("The note says: hello world.");
    const secondFinish = secondParts.find((p) => p.type === "finish");
    expect(secondFinish?.type === "finish" && secondFinish.finishReason.unified).toBe("stop");

    await conn.close();
  });

  test("resumes suspended tool turn by toolCallId even if resolveSession would return a different session", async () => {
    const fixture = loadFixture<{
      sessionId: string;
      beforeToolUpdates: Array<Record<string, unknown>>;
      afterToolUpdates: Array<Record<string, unknown>>;
      promptResult: Record<string, unknown>;
    }>("mcp-tool-roundtrip.json");

    const pending = createFakePendingStore();
    let promptCalls = 0;
    let resolveCalls = 0;
    const resumedSessions: string[] = [];

    const spawnProcess: AcpSpawnFn = () =>
      new FakeAcpChild(async (req, send) => {
        if (req.method === "initialize") {
          send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1 } });
        } else if (req.method === "session/new") {
          send({ jsonrpc: "2.0", id: req.id, result: { sessionId: fixture.sessionId } });
        } else if (req.method === "session/prompt") {
          promptCalls++;
          for (const update of fixture.beforeToolUpdates) {
            send({
              jsonrpc: "2.0",
              method: "session/update",
              params: { sessionId: fixture.sessionId, update },
            });
          }
          await pending.waitForResolve("tc-mcp-1");
          for (const update of fixture.afterToolUpdates) {
            send({
              jsonrpc: "2.0",
              method: "session/update",
              params: { sessionId: fixture.sessionId, update },
            });
          }
          send({ jsonrpc: "2.0", id: req.id, result: fixture.promptResult });
        }
      });

    const conn = new AcpConnection({
      cwd: "/tmp/project",
      geminiHome: "/tmp/gemini-home",
      spawnProcess,
    });
    await conn.initialize();
    await conn.sessionNew({ cwd: "/tmp/project" });

    const model = new AgyLanguageModel({
      modelId: "gemini-4-hydrogen",
      pending: pending.store,
      onResumeToolTurn: (_opts, sid) => resumedSessions.push(sid),
      resolveSession: () => {
        resolveCalls++;
        // Simulate a concurrent title-gen call having mutated sync state to a different sessionId.
        return {
          transport: conn,
          sessionId: resolveCalls === 1 ? fixture.sessionId : "wrong-title-session",
        };
      },
    });

    const first = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Read README.md" }] }],
    });
    await collectStream(first.stream);

    const second = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Read README.md" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "tc-mcp-1",
              toolName: "read_note",
              output: { type: "text", value: "hello world" },
            },
          ],
        },
      ],
    });
    const secondParts = await collectStream(second.stream);

    expect(promptCalls).toBe(1);
    expect(resolveCalls).toBe(1);
    expect(resumedSessions).toEqual([fixture.sessionId]);
    const finalText = secondParts
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(finalText).toBe("The note says: hello world.");
    await conn.close();
  });

  test("waiter-first synthetic tool call followed by delayed ACP tool_call does not duplicate-emit on resume", async () => {
    const pending = createPendingToolStore();
    let emitAcpUpdate!: (params: { sessionId: string; update: Record<string, unknown> }) => void;
    let finishPrompt!: () => void;
    let turnEnds = 0;

    const transport: AcpStreamTransport = {
      sessionPrompt() {
        return new Promise((resolve) => {
          finishPrompt = () => resolve({ stopReason: "end_turn" });
        });
      },
      async sessionCancel() {},
      onSessionUpdate(listener) {
        emitAcpUpdate = listener as typeof emitAcpUpdate;
        return () => {};
      },
    };

    const model = new AgyLanguageModel({
      modelId: "gemini-4-hydrogen",
      pending,
      resolveSession: () => ({
        transport,
        sessionId: "sess-wf",
        onTurnEnd: () => {
          turnEnds += 1;
        },
      }),
    });
    const unsub = pending.onToolCall((call) => model.notifyInterceptedToolCall(call));

    try {
      const first = await model.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "Run shell" }] }],
      });

      // 1. MCP tools/call arrives BEFORE ACP tool_call -> creates synthetic mcp:... call and suspends turn.
      const waiterPromise = pending.waitForResult({
        conversationId: "sess-wf",
        stepIdx: 2,
        toolName: "shell",
        args: { command: "echo once" },
      });

      const firstParts = await collectStream(first.stream);
      const emittedCalls = firstParts.filter((p) => p.type === "tool-call");
      expect(emittedCalls).toHaveLength(1);
      const syntheticId = emittedCalls[0]!.type === "tool-call" ? emittedCalls[0]!.toolCallId : "";
      expect(syntheticId.startsWith("mcp:sess-wf:2:")).toBe(true);

      // 2. ACP tool_call arrives while suspended (no stepIdx, real toolCallId).
      emitAcpUpdate({
        sessionId: "sess-wf",
        update: {
          sessionUpdate: "tool_call",
          toolCallId: "tc-real-late",
          name: "mcp_opencode-tools_shell",
          rawInput: { command: "echo once" },
        },
      });

      // 3. OpenCode returns tool-result for syntheticId -> must resolve waiter and NOT re-emit tc-real-late!
      const second = await model.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "Run shell" }] },
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: syntheticId,
                toolName: "shell",
                output: { type: "text", value: "once" },
              },
            ],
          },
        ],
      });

      const resolved = await waiterPromise;
      expect(resolved.output).toBe("once");

      emitAcpUpdate({
        sessionId: "sess-wf",
        update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Done: once" } },
      });
      finishPrompt();

      const secondParts = await collectStream(second.stream);
      expect(secondParts.filter((p) => p.type === "tool-call")).toHaveLength(0);
      const text = secondParts
        .filter((p) => p.type === "text-delta")
        .map((p) => p.delta)
        .join("");
      expect(text).toBe("Done: once");
      expect(turnEnds).toBe(1);
    } finally {
      unsub();
    }
  });

  test("cancelSession scopes pending cleanup to the cancelled conversation and fires onTurnEnd once", async () => {
    const pending = createPendingToolStore();
    let turnEnds = 0;

    // Another model/session has an unrelated pending tool call in the shared store.
    pending.before({
      toolCallId: "other-conv-tc",
      toolName: "read",
      args: { path: "x" },
      conversationId: "sess-other",
      stepIdx: 1,
    });
    const otherWait = pending.waitForResult({ conversationId: "sess-other", stepIdx: 1 });

    const transport: AcpStreamTransport = {
      sessionPrompt: () => new Promise(() => {}),
      async sessionCancel() {},
      onSessionUpdate: () => () => {},
    };

    const model = new AgyLanguageModel({
      modelId: "gemini-4-hydrogen",
      pending,
      cancelDrainTimeoutMs: 20,
      resolveSession: () => ({
        transport,
        sessionId: "sess-cancel-scoped",
        onTurnEnd: () => {
          turnEnds += 1;
        },
      }),
    });

    await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Work" }] }],
    });
    pending.before({
      toolCallId: "this-conv-tc",
      toolName: "shell",
      args: { command: "sleep 10" },
      conversationId: "sess-cancel-scoped",
      stepIdx: 1,
    });
    const thisWait = pending.waitForResult({ conversationId: "sess-cancel-scoped", stepIdx: 1 });

    await model.cancelSession("sess-cancel-scoped", "session replaced");
    await expect(thisWait).rejects.toThrow("session replaced");
    expect(turnEnds).toBe(1);

    // The other conversation's pending tool call must remain intact.
    expect(pending.resolve({ toolCallId: "other-conv-tc", output: "still-alive" })).toBe(true);
    expect((await otherWait).output).toBe("still-alive");
  });

  test("enforces strict cancellation order: session/cancel -> drain -> pending.clear()", async () => {
    const order: string[] = [];
    let finishPrompt!: () => void;

    const transport: AcpStreamTransport = {
      sessionPrompt() {
        return new Promise((resolve) => {
          finishPrompt = () => {
            order.push("prompt-settled");
            resolve({ stopReason: "cancelled" });
          };
        });
      },
      async sessionCancel() {
        order.push("session/cancel");
        // Simulate remaining updates draining before session/prompt settles.
        setTimeout(() => finishPrompt(), 15);
      },
      onSessionUpdate() {
        return () => {};
      },
    };

    const pending = createFakePendingStore((reason) => {
      order.push(`pending.clear:${reason ?? ""}`);
    });

    const model = new AgyLanguageModel({
      modelId: "gemini-2.5-pro",
      pending: pending.store,
      resolveSession: () => ({ transport, sessionId: "sess-cancel-1" }),
    });

    const ac = new AbortController();
    const { stream } = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Long task" }] }],
      abortSignal: ac.signal,
    });

    setTimeout(() => ac.abort(), 5);
    const parts = await collectStream(stream);

    expect(order).toEqual(["session/cancel", "prompt-settled", "pending.clear:cancelled"]);
    const errPart = parts.find((p) => p.type === "error");
    expect(errPart?.type).toBe("error");
    if (errPart?.type === "error") {
      expect((errPart.error as Error).name).toBe("AbortError");
    }
  });

  test("maps quota/429 recording error and auth/-32000 error accurately", async () => {
    const fixture = loadFixture<{
      sessionId: string;
      promptError: { code: number; message: string; data: { statusCode: number } };
    }>("quota-429-error.json");

    const spawnProcess: AcpSpawnFn = () =>
      new FakeAcpChild((req, send) => {
        if (req.method === "initialize") {
          send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1 } });
        } else if (req.method === "session/new") {
          send({ jsonrpc: "2.0", id: req.id, result: { sessionId: fixture.sessionId } });
        } else if (req.method === "session/prompt") {
          send({ jsonrpc: "2.0", id: req.id, error: fixture.promptError });
        }
      });

    const conn = new AcpConnection({
      cwd: "/tmp/project",
      geminiHome: "/tmp/gemini-home",
      spawnProcess,
    });
    await conn.initialize();
    await conn.sessionNew({ cwd: "/tmp/project" });

    const model = new AgyLanguageModel({
      modelId: "gemini-2.5-pro",
      geminiHome: "/tmp/gemini-home",
      resolveSession: () => ({ transport: conn, sessionId: fixture.sessionId }),
    });

    const { stream } = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Hello" }] }],
    });
    const parts = await collectStream(stream);
    const errPart = parts.find((p) => p.type === "error");
    expect(errPart?.type).toBe("error");
    if (errPart?.type === "error") {
      expect(APICallError.isInstance(errPart.error)).toBe(true);
      if (APICallError.isInstance(errPart.error)) {
        expect(errPart.error.statusCode).toBe(429);
        expect(errPart.error.isRetryable).toBe(true);
      }
      expect(isRetryableAcpError(errPart.error)).toBe(true);
    }

    // Rolling 5-hour usage limit (agy 1.5.25+) maps to 429 non-retryable.
    const limitErr = mapAcpError(new AcpRpcError("5-hour usage limit reached", 429));
    expect(APICallError.isInstance(limitErr)).toBe(true);
    if (APICallError.isInstance(limitErr)) {
      expect(limitErr.statusCode).toBe(429);
      expect(limitErr.isRetryable).toBe(false);
    }

    // agy process crash mid-turn is retryable so OpenCode re-runs and session/load resumes.
    expect(
      isRetryableAcpError(new Error("agy acp exited unexpectedly (code=1, signal=null)")),
    ).toBe(true);
    expect(isRetryableAcpError(new Error("ACP connection closed"))).toBe(true);

    // Auth required (-32000) maps to 401 non-retryable with GEMINI_HOME login hint.
    const authErr = mapAcpError(new AcpRpcError("Authentication required", -32000), {
      geminiHome: "/tmp/isolated-agy",
    });
    expect(APICallError.isInstance(authErr)).toBe(true);
    if (APICallError.isInstance(authErr)) {
      expect(authErr.statusCode).toBe(401);
      expect(authErr.isRetryable).toBe(false);
      expect(authErr.message).toContain("GEMINI_HOME=/tmp/isolated-agy agy acp --login");
    }

    await conn.close();
  });

  test("AcpConnection advertises supportsSessionFork and invokes session/fork", async () => {
    const methods: string[] = [];
    const spawnProcess: AcpSpawnFn = () =>
      new FakeAcpChild((req, send) => {
        methods.push(req.method);
        if (req.method === "initialize") {
          send({
            jsonrpc: "2.0",
            id: req.id,
            result: {
              protocolVersion: 1,
              agentCapabilities: { sessionCapabilities: { fork: {} } },
            },
          });
        } else if (req.method === "session/fork") {
          send({
            jsonrpc: "2.0",
            id: req.id,
            result: { sessionId: `forked-from-${String(req.params?.sessionId)}` },
          });
        }
      });

    const conn = new AcpConnection({
      cwd: "/tmp/project",
      geminiHome: "/tmp/gemini-home",
      spawnProcess,
    });
    expect(conn.supportsSessionFork()).toBe(false);
    await conn.initialize();
    expect(conn.supportsSessionFork()).toBe(true);
    const forked = await conn.sessionFork({ sessionId: "agy-parent-1", cwd: "/tmp/project" });
    expect(forked.sessionId).toBe("forked-from-agy-parent-1");
    expect(methods).toEqual(["initialize", "session/fork"]);
    await conn.close();
  });

  test("AcpProcessManager pools by (cwd, agent) and reaps idle connections", async () => {
    let spawns = 0;
    const spawnProcess: AcpSpawnFn = () => {
      spawns++;
      return new FakeAcpChild((req, send) => {
        if (req.method === "initialize") {
          send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1 } });
        }
      });
    };

    const manager = new AcpProcessManager({
      config: {
        geminiHome: "/tmp/gemini-home",
        agyBinary: "agy",
        autoCompactOverride: "95%",
        idleTimeoutMs: 1000,
        debug: false,
        includeDefaultCustomizations: false,
      },
      spawnProcess,
      reapIntervalMs: 60_000,
    });

    const c1 = await manager.acquire({ cwd: "/tmp/a", agent: "build", launchKey: "prompt-v1" });
    const c2 = await manager.acquire({ cwd: "/tmp/a", agent: "build", launchKey: "prompt-v1" });
    const c3 = await manager.acquire({ cwd: "/tmp/a", agent: "plan" });

    expect(c1).toBe(c2);
    expect(c1).not.toBe(c3);
    expect(spawns).toBe(2);
    expect(manager.size).toBe(2);

    // Changing launchKey (e.g. updated agent.md) retires the old process and spawns a fresh one.
    manager.markActive("/tmp/a", "build", true, c1);
    const c4 = await manager.acquire({ cwd: "/tmp/a", agent: "build", launchKey: "prompt-v2" });
    expect(c4).not.toBe(c1);
    expect(c1.isAlive()).toBe(true); // stays alive while in-flight turn completes
    expect(spawns).toBe(3);

    manager.markActive("/tmp/a", "build", false, c1);
    await new Promise((r) => setTimeout(r, 20));
    expect(c1.isAlive()).toBe(false); // closed once its in-flight turn ends

    const reaped = await manager.reapIdle(Date.now() + 5000);
    expect(reaped).toBe(2);
    expect(manager.size).toBe(0);

    await manager.disposeAll();
  });

  test("AcpProcessManager isolates same-agent processes by poolKey without retiring peers", async () => {
    const spawnedUrls: Array<string | undefined> = [];
    const spawnProcess: AcpSpawnFn = (_cmd, _args, opts) => {
      spawnedUrls.push(opts.env?.OPENCODE_AGY_MCP_URL);
      return new FakeAcpChild((req, send) => {
        if (req.method === "initialize") {
          send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1 } });
        }
      });
    };

    const manager = new AcpProcessManager({
      config: {
        geminiHome: "/tmp/gemini-home",
        agyBinary: "agy",
        autoCompactOverride: "95%",
        idleTimeoutMs: 1000,
        debug: false,
        includeDefaultCustomizations: false,
      },
      spawnProcess,
      reapIntervalMs: 60_000,
    });

    const coord = await manager.acquire({
      cwd: "/tmp/ws",
      agent: "build",
      poolKey: "coord-no-edit",
      extraEnv: { OPENCODE_AGY_MCP_URL: "http://127.0.0.1:9999/mcp?pool=coord-no-edit" },
    });
    const worker1 = await manager.acquire({
      cwd: "/tmp/ws",
      agent: "build",
      poolKey: "worker-with-edit",
      extraEnv: { OPENCODE_AGY_MCP_URL: "http://127.0.0.1:9999/mcp?pool=worker-with-edit" },
    });
    const worker2 = await manager.acquire({
      cwd: "/tmp/ws",
      agent: "build",
      poolKey: "worker-with-edit",
      extraEnv: { OPENCODE_AGY_MCP_URL: "http://127.0.0.1:9999/mcp?pool=worker-with-edit" },
    });

    expect(worker1).toBe(worker2);
    expect(worker1).not.toBe(coord);
    expect(coord.isAlive()).toBe(true);
    expect(worker1.isAlive()).toBe(true);
    expect(manager.size).toBe(2);
    expect(spawnedUrls).toEqual([
      "http://127.0.0.1:9999/mcp?pool=coord-no-edit",
      "http://127.0.0.1:9999/mcp?pool=worker-with-edit",
    ]);

    // Marking worker pool active protects only worker1 during reapIdle; idle coord is reaped.
    manager.markActive("/tmp/ws", "build", true, worker1, "worker-with-edit");
    const reaped = await manager.reapIdle(Date.now() + 5000);
    expect(reaped).toBe(1);
    expect(coord.isAlive()).toBe(false);
    expect(worker1.isAlive()).toBe(true);
    expect(manager.size).toBe(1);

    manager.markActive("/tmp/ws", "build", false, worker1, "worker-with-edit");
    await manager.disposeAll();
  });

  test("captures usage_update for tool-call finishes and finalizeTurn fallback without clobbering with 0", async () => {
    const pending = createFakePendingStore();
    let emitUpdate!: (params: { sessionId: string; update: Record<string, unknown> }) => void;
    let finishPrompt!: (res?: Record<string, unknown>) => void;
    let turnNum = 0;

    const transport: AcpStreamTransport = {
      sessionPrompt() {
        turnNum++;
        return new Promise((resolve) => {
          finishPrompt = (res) => resolve((res ?? { stopReason: "end_turn" }) as any);
        });
      },
      async sessionCancel() {},
      onSessionUpdate(listener) {
        emitUpdate = listener as typeof emitUpdate;
        return () => {};
      },
    };

    const model = new AgyLanguageModel({
      modelId: "gemini-4-hydrogen",
      pending: pending.store,
      resolveSession: () => ({
        transport,
        sessionId: "sess-usage",
        continueSession: turnNum > 0,
      }),
    });

    // Turn 1: initial used:0 ignored, positive usage_update emitted on tool-call finish,
    // then updated usage_update used as fallback when promptResult omits usage.
    const t1 = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Check file" }] }],
    });
    emitUpdate({ sessionId: "sess-usage", update: { sessionUpdate: "usage_update", used: 0, size: 1048576 } });
    emitUpdate({ sessionId: "sess-usage", update: { sessionUpdate: "usage_update", used: 10367, size: 1048576 } });
    emitUpdate({
      sessionId: "sess-usage",
      update: {
        sessionUpdate: "tool_call",
        toolCallId: "tc-usage-1",
        name: "mcp_opencode-tools_read",
        rawInput: { path: "package.json" },
      },
    });
    const t1Parts = await collectStream(t1.stream);
    const t1Finish = t1Parts.find((p) => p.type === "finish");
    expect(t1Finish?.type).toBe("finish");
    if (t1Finish?.type === "finish") {
      expect(t1Finish.finishReason.unified).toBe("tool-calls");
      expect(t1Finish.usage.inputTokens.total).toBe(10367);
      expect(t1Finish.usage.inputTokens.noCache).toBe(10367);
      expect(t1Finish.usage.outputTokens.total).toBe(0);
    }

    // Resume turn 1 with tool result -> receives higher usage_update, then used:0 (ignored),
    // then promptResult with inflated cumulative multi-step usage -> must emit latestUsage (10827), not 1.44M.
    const t1Resume = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Check file" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "tc-usage-1",
              toolName: "read",
              output: { type: "text", value: "{}" },
            },
          ],
        },
      ],
    });
    emitUpdate({ sessionId: "sess-usage", update: { sessionUpdate: "usage_update", used: 10827, size: 1048576 } });
    emitUpdate({ sessionId: "sess-usage", update: { sessionUpdate: "usage_update", used: 0, size: 1048576 } });
    emitUpdate({
      sessionId: "sess-usage",
      update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Done." } },
    });
    finishPrompt({
      stopReason: "end_turn",
      usage: {
        inputTokens: 12000,
        cachedReadTokens: 1441832,
        cachedWriteTokens: 0,
        outputTokens: 7579,
        thoughtTokens: 9047,
        totalTokens: 1461411,
      },
    });

    const t1ResumeParts = await collectStream(t1Resume.stream);
    const t1ResumeFinish = t1ResumeParts.find((p) => p.type === "finish");
    expect(t1ResumeFinish?.type).toBe("finish");
    if (t1ResumeFinish?.type === "finish") {
      expect(t1ResumeFinish.finishReason.unified).toBe("stop");
      // Context occupancy stays at latestUsed (10827), while preserving real cache ratio and output tokens.
      expect(t1ResumeFinish.usage.inputTokens).toEqual({
        total: 10827,
        noCache: 89,
        cacheRead: 10738,
        cacheWrite: 0,
      });
      expect(t1ResumeFinish.usage.outputTokens).toEqual({
        total: 16626,
        text: 7579,
        reasoning: 9047,
      });
    }

    // Turn 2 (single-step continuing session with 2 usage_updates): still uses exact promptResult.usage.
    const t2Single = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Reply OK2" }] }],
    });
    emitUpdate({ sessionId: "sess-usage", update: { sessionUpdate: "usage_update", used: 10200, size: 1048576 } });
    emitUpdate({ sessionId: "sess-usage", update: { sessionUpdate: "usage_update", used: 10286, size: 1048576 } });
    emitUpdate({
      sessionId: "sess-usage",
      update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "OK2" } },
    });
    finishPrompt({
      stopReason: "end_turn",
      usage: {
        inputTokens: 2135,
        cachedReadTokens: 8138,
        cachedWriteTokens: 0,
        outputTokens: 13,
        thoughtTokens: 10,
        totalTokens: 10286,
      },
    });
    const t2SingleParts = await collectStream(t2Single.stream);
    const t2SingleFinish = t2SingleParts.find((p) => p.type === "finish");
    expect(t2SingleFinish?.type).toBe("finish");
    if (t2SingleFinish?.type === "finish") {
      expect(t2SingleFinish.usage.inputTokens).toEqual({
        total: 10273,
        noCache: 2135,
        cacheRead: 8138,
        cacheWrite: 0,
      });
      expect(t2SingleFinish.usage.outputTokens).toEqual({
        total: 13,
        text: 3,
        reasoning: 10,
      });
    }

    // Turn 3 (continuing session): tool call before new usage_update retains 10273 as cached prefix;
    // subsequent tool step with higher usage_update splits cacheRead=10273, noCache=delta.
    const t3 = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Next" }] }],
    });
    emitUpdate({
      sessionId: "sess-usage",
      update: {
        sessionUpdate: "tool_call",
        toolCallId: "tc-usage-2",
        name: "mcp_opencode-tools_read",
        rawInput: { path: "README.md" },
      },
    });
    const t3Parts = await collectStream(t3.stream);
    const t3Finish = t3Parts.find((p) => p.type === "finish");
    expect(t3Finish?.type).toBe("finish");
    if (t3Finish?.type === "finish") {
      expect(t3Finish.finishReason.unified).toBe("tool-calls");
      expect(t3Finish.usage.inputTokens).toEqual({
        total: 10273,
        noCache: 0,
        cacheRead: 10273,
        cacheWrite: undefined,
      });
    }

    const t3Step2 = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Next" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "tc-usage-2",
              toolName: "read",
              output: { type: "text", value: "readme" },
            },
          ],
        },
      ],
    });
    emitUpdate({ sessionId: "sess-usage", update: { sessionUpdate: "usage_update", used: 12500, size: 1048576 } });
    emitUpdate({
      sessionId: "sess-usage",
      update: {
        sessionUpdate: "tool_call",
        toolCallId: "tc-usage-3",
        name: "mcp_opencode-tools_read",
        rawInput: { path: "LICENSE" },
      },
    });
    const t3Step2Parts = await collectStream(t3Step2.stream);
    const t3Step2Finish = t3Step2Parts.find((p) => p.type === "finish");
    expect(t3Step2Finish?.type).toBe("finish");
    if (t3Step2Finish?.type === "finish") {
      expect(t3Step2Finish.finishReason.unified).toBe("tool-calls");
      expect(t3Step2Finish.usage.inputTokens).toEqual({
        total: 12500,
        noCache: 2227,
        cacheRead: 10273,
        cacheWrite: undefined,
      });
    }

    // If context shrinks sharply (e.g. agy compaction), do not pretend the old prefix stayed cached.
    const t3Compacted = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Next" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "tc-usage-3",
              toolName: "read",
              output: { type: "text", value: "license" },
            },
          ],
        },
      ],
    });
    emitUpdate({ sessionId: "sess-usage", update: { sessionUpdate: "usage_update", used: 4000, size: 1048576 } });
    emitUpdate({
      sessionId: "sess-usage",
      update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Done" } },
    });
    finishPrompt({ stopReason: "end_turn" });
    const t3CompactedParts = await collectStream(t3Compacted.stream);
    const t3CompactedFinish = t3CompactedParts.find((p) => p.type === "finish");
    expect(t3CompactedFinish?.type).toBe("finish");
    if (t3CompactedFinish?.type === "finish") {
      expect(t3CompactedFinish.usage.inputTokens).toEqual({
        total: 4000,
        noCache: 4000,
        cacheRead: undefined,
        cacheWrite: undefined,
      });
    }

    await model.cancelSession("sess-usage", "done");
  });

  test("resumes suspended tool turn when mid-turn system/user notices trail tool-result without cancelling or looping", async () => {
    const pending = createPendingToolStore();
    let emitUpdate: (p: AcpSessionUpdateParams) => void = () => {};
    let finishPrompt: (res: AcpSessionPromptResult) => void = () => {};
    let resolveCount = 0;
    let cancelCount = 0;
    const seenTrailing: string[][] = [];

    const transport: AcpStreamTransport = {
      sessionPrompt: async () =>
        await new Promise<AcpSessionPromptResult>((resolve) => {
          finishPrompt = resolve;
        }),
      sessionCancel: async () => {
        cancelCount++;
      },
      onSessionUpdate: (fn) => {
        emitUpdate = fn;
        return () => {};
      },
    };

    const model = new AgyLanguageModel({
      modelId: "gemini-4-neon",
      pending,
      resolveSession: async () => {
        resolveCount++;
        return { transport, sessionId: "sess-midturn", continueSession: false };
      },
      onResumeToolTurn: (_opts, _sid, trailing) => {
        if (trailing && trailing.length > 0) seenTrailing.push(trailing);
      },
    });

    const t1 = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Enable autostart" }] }],
    });
    emitUpdate({
      sessionId: "sess-midturn",
      update: {
        sessionUpdate: "tool_call",
        toolCallId: "tc-mid-1",
        name: "mcp_opencode-tools_read",
        rawInput: { path: "AGENTS.md" },
      },
    });
    const wait1 = pending.waitForResult({ toolCallId: "tc-mid-1" });
    const t1Parts = await collectStream(t1.stream);
    expect(t1Parts.some((p) => p.type === "tool-call" && p.toolCallId === "tc-mid-1")).toBe(true);

    // OpenCode appends a mid-turn system notice AND a queued user message AFTER role: "tool".
    const t1Resume = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Enable autostart" }] },
        {
          role: "assistant",
          content: [{ type: "tool-call", toolCallId: "tc-mid-1", toolName: "read", input: { path: "AGENTS.md" } }],
        },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "tc-mid-1",
              toolName: "read",
              output: { type: "text", value: "1: rules" },
            },
          ],
        },
        { role: "system", content: "The Code Mode tool catalog has changed." },
        { role: "user", content: [{ type: "text", text: "Never mind, disable autostart instead" }] },
      ],
    });

    // Must resume the suspended turn (no new resolveSession, no cancel!) and deliver both tool result and trailing notices.
    expect(resolveCount).toBe(1);
    expect(cancelCount).toBe(0);
    expect((await wait1).output).toBe("1: rules");
    expect(seenTrailing).toEqual([
      [
        "<system-notice>\nThe Code Mode tool catalog has changed.\n</system-notice>",
        "<user-update>\nNever mind, disable autostart instead\n</user-update>",
      ],
    ]);

    emitUpdate({
      sessionId: "sess-midturn",
      update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Disabled." } },
    });
    finishPrompt({ stopReason: "end_turn" });
    const resumeParts = await collectStream(t1Resume.stream);
    expect(resumeParts.some((p) => p.type === "text-delta" && p.delta === "Disabled.")).toBe(true);
  });

  test("mid-turn (steer) user images ride on the resumed MCP tool result instead of being dropped", async () => {
    const pending = createPendingToolStore();
    let emitUpdate: (p: AcpSessionUpdateParams) => void = () => {};
    const seenTrailing: string[][] = [];
    const transport: AcpStreamTransport = {
      sessionPrompt: async () => await new Promise<AcpSessionPromptResult>(() => {}),
      sessionCancel: async () => {},
      onSessionUpdate: (fn) => {
        emitUpdate = fn;
        return () => {};
      },
    };
    const model = new AgyLanguageModel({
      modelId: "gemini-4-neon",
      pending,
      resolveSession: async () => ({ transport, sessionId: "sess-steer-img", continueSession: false }),
      onResumeToolTurn: (_opts, _sid, trailing) => {
        if (trailing && trailing.length > 0) seenTrailing.push(trailing);
      },
    });

    const t1 = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Fix UI" }] }],
    });
    emitUpdate({
      sessionId: "sess-steer-img",
      update: { sessionUpdate: "tool_call", toolCallId: "tc-img", name: "mcp_opencode-tools_read", rawInput: {} },
    });
    const wait = pending.waitForResult({ toolCallId: "tc-img" });
    await collectStream(t1.stream);

    const resumePrompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Fix UI" }] },
      {
        role: "assistant",
        content: [{ type: "tool-call", toolCallId: "tc-img", toolName: "read", input: {} }],
      },
      {
        role: "tool",
        content: [
          { type: "tool-result", toolCallId: "tc-img", toolName: "read", output: { type: "text", value: "ok" } },
        ],
      },
      {
        role: "user",
        content: [
          { type: "text", text: "Look at this" },
          { type: "file", mediaType: "image/png", data: "data:image/png;base64,QUJD" },
        ],
      },
    ];
    void model.doStream({ prompt: resumePrompt });

    expect((await wait).output).toEqual([
      { type: "text", text: "ok" },
      { type: "image", data: "QUJD", mimeType: "image/png" },
    ]);
    expect(seenTrailing).toEqual([
      ["<user-update>\nLook at this\n[1 image(s) attached to the latest tool result]\n</user-update>"],
    ]);
  });
});

describe("formatPromptToAcpContent replay budget", () => {
  test("short replay under budget is byte-for-byte identical to full concatenation", () => {
    const prompt: LanguageModelV3Prompt = [
      { role: "system", content: "Ignored when initialContext is provided" },
      { role: "user", content: [{ type: "text", text: "First question" }] },
      { role: "assistant", content: [{ type: "text", text: "First answer" }] },
      { role: "user", content: [{ type: "text", text: "Second question" }] },
    ];

    const content = formatPromptToAcpContent(prompt, {
      initialContext: "Session setup context",
      reminder: "Stay concise",
      lastTurnOnly: false,
      maxReplayBytes: 4096,
    });

    expect(content).toEqual([
      {
        type: "text",
        text: [
          "Session setup context",
          "First question",
          "[Assistant]\nFirst answer",
          "Second question",
          "Stay concise",
        ].join("\n\n"),
      },
    ]);
  });

  test("oversized replay stays within byte budget, drops oldest history first, and preserves latest user turn verbatim", () => {
    const latestUser = "LATEST_USER_TURN: please fix 한글 bug 🚀 exactly intact";
    const prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "OLD_TURN_1 " + "a".repeat(200) }] },
      { role: "assistant", content: [{ type: "text", text: "OLD_REPLY_1 " + "b".repeat(200) }] },
      { role: "user", content: [{ type: "text", text: "MID_TURN_2 " + "c".repeat(200) }] },
      { role: "assistant", content: [{ type: "text", text: "MID_REPLY_2 " + "d".repeat(200) }] },
      { role: "user", content: [{ type: "text", text: "RECENT_TURN_3 " + "e".repeat(80) }] },
      { role: "assistant", content: [{ type: "text", text: "RECENT_REPLY_3 " + "f".repeat(80) }] },
      { role: "user", content: [{ type: "text", text: latestUser }] },
    ];

    const maxReplayBytes = 500;
    const content = formatPromptToAcpContent(prompt, {
      initialContext: "Short initial context",
      lastTurnOnly: false,
      maxReplayBytes,
    });

    expect(content).toHaveLength(1);
    const text = content[0]!.type === "text" ? (content[0]!.text ?? "") : "";
    expect(Buffer.byteLength(text, "utf8")).toBeLessThanOrEqual(maxReplayBytes);
    expect(text).toStartWith("Short initial context");
    expect(text).toContain("[... earlier conversation omitted ...]");
    expect(text).not.toContain("OLD_TURN_1");
    expect(text).not.toContain("OLD_REPLY_1");
    expect(text).toContain("RECENT_REPLY_3");
    expect(text).toEndWith(latestUser);
  });

  test("huge initialContext cannot crowd out the latest user turn", () => {
    const latestUser = "FINAL_USER_MESSAGE: must survive huge context";
    const prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Earlier turn" }] },
      { role: "assistant", content: [{ type: "text", text: "Earlier reply" }] },
      { role: "user", content: [{ type: "text", text: latestUser }] },
    ];

    const maxReplayBytes = 600;
    const hugeContext = "CTX_START " + "한".repeat(1000) + " CTX_END";
    const content = formatPromptToAcpContent(prompt, {
      initialContext: hugeContext,
      lastTurnOnly: false,
      maxReplayBytes,
    });

    expect(content).toHaveLength(1);
    const text = content[0]!.type === "text" ? (content[0]!.text ?? "") : "";
    expect(Buffer.byteLength(text, "utf8")).toBeLessThanOrEqual(maxReplayBytes);
    expect(text).toStartWith("CTX_START");
    expect(text).toContain("[... context truncated ...]");
    expect(text).toContain("Earlier reply");
    expect(text).toEndWith(latestUser);
  });
});

describe("ponytail-audit fixes (stream, connection, manager)", () => {
  test("cancelTurn race does not delete replacement turn and shares cancelPromise", async () => {
    let finishTurn1!: () => void;
    let finishTurn2!: () => void;
    let promptNum = 0;
    let emitUpdate: (p: AcpSessionUpdateParams) => void = () => {};

    const transport: AcpStreamTransport = {
      sessionPrompt() {
        promptNum++;
        if (promptNum === 1) {
          return new Promise((resolve) => {
            finishTurn1 = () => resolve({ stopReason: "cancelled" });
          });
        }
        return new Promise((resolve) => {
          finishTurn2 = () => resolve({ stopReason: "end_turn" });
        });
      },
      async sessionCancel() {
        // Turn 1 settles asynchronously after cancel starts.
        setTimeout(() => finishTurn1?.(), 20);
      },
      onSessionUpdate(fn) {
        emitUpdate = fn;
        return () => {};
      },
    };

    const model = new AgyLanguageModel({
      modelId: "gemini-4-neon",
      cancelDrainTimeoutMs: 50,
      resolveSession: () => ({ transport, sessionId: "sess-race" }),
    });

    const first = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Turn 1" }] }],
    });

    // Start cancelling turn 1, then immediately start turn 2 which also calls cancelTurn(turn1).
    const cancel1 = model.cancelSession("sess-race", "manual");
    const second = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Turn 2" }] }],
    });
    await cancel1;

    // Turn 1 stream should have closed cleanly without hanging.
    const firstParts = await collectStream(first.stream);
    expect(firstParts.some((p) => p.type === "stream-start")).toBe(true);

    // Turn 2 must still be active and receive updates + finish cleanly.
    emitUpdate({
      sessionId: "sess-race",
      update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "Turn 2 ok" } },
    });
    finishTurn2();
    const secondParts = await collectStream(second.stream);
    expect(secondParts.filter((p) => p.type === "text-delta").map((p) => p.delta).join("")).toBe(
      "Turn 2 ok",
    );
  });

  test("notifyInterceptedToolCall during cancel does not enqueue and cancelSession closes stream", async () => {
    let finishPrompt!: () => void;
    const transport: AcpStreamTransport = {
      sessionPrompt: () =>
        new Promise((resolve) => {
          finishPrompt = () => resolve({ stopReason: "cancelled" });
        }),
      async sessionCancel() {
        setTimeout(() => finishPrompt(), 15);
      },
      onSessionUpdate: () => () => {},
    };

    const model = new AgyLanguageModel({
      modelId: "gemini-4-neon",
      cancelDrainTimeoutMs: 50,
      resolveSession: () => ({ transport, sessionId: "sess-cancel-close" }),
    });

    const { stream } = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Hello" }] }],
    });

    const cancelPromise = model.cancelSession("sess-cancel-close", "stop");
    // Must not throw or enqueue while cancelling.
    model.notifyInterceptedToolCall({
      toolCallId: "tc-during-cancel",
      toolName: "read",
      args: { path: "x" },
      conversationId: "sess-cancel-close",
      status: "pending",
    });

    const parts = await collectStream(stream);
    await cancelPromise;
    expect(parts.some((p) => p.type === "tool-call")).toBe(false);
  });

  test("pre-aborted doStream calls onTurnEnd and returns closed stream without firing session/prompt", async () => {
    let promptCalls = 0;
    let turnEnds = 0;
    const transport: AcpStreamTransport = {
      sessionPrompt: async () => {
        promptCalls++;
        return { stopReason: "end_turn" };
      },
      async sessionCancel() {},
      onSessionUpdate: () => () => {},
    };

    const model = new AgyLanguageModel({
      modelId: "gemini-4-neon",
      resolveSession: () => ({
        transport,
        sessionId: "sess-preabort",
        onTurnEnd: () => {
          turnEnds++;
        },
      }),
    });

    const ac = new AbortController();
    ac.abort();
    const { stream } = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Should not send" }] }],
      abortSignal: ac.signal,
    });
    const parts = await collectStream(stream);

    expect(promptCalls).toBe(0);
    expect(turnEnds).toBe(1);
    const errPart = parts.find((p) => p.type === "error");
    expect(errPart?.type).toBe("error");
    if (errPart?.type === "error") {
      expect((errPart.error as Error).name).toBe("AbortError");
    }
  });

  test("AcpConnection decodes split UTF-8 chunks, ignores null JSON line, and marks dead on proc error", async () => {
    let child!: FakeAcpChild;
    const spawnProcess: AcpSpawnFn = () => {
      child = new FakeAcpChild((req, send) => {
        if (req.method === "initialize") {
          // Emit a null JSON line first (must not crash), then split a multi-byte UTF-8 response across chunks.
          child.stdout.write("null\n");
          const json = JSON.stringify({
            jsonrpc: "2.0",
            id: req.id,
            result: { protocolVersion: 1, agentInfo: { name: "한글🚀" } },
          }) + "\n";
          const buf = Buffer.from(json, "utf8");
          const splitAt = buf.indexOf(Buffer.from("한", "utf8")) + 1; // mid-character split!
          child.stdout.write(buf.subarray(0, splitAt));
          child.stdout.write(buf.subarray(splitAt));
        } else if (req.method === "session/new") {
          send({ jsonrpc: "2.0", id: req.id, result: { sessionId: "s1" } });
        }
      });
      return child;
    };

    const conn = new AcpConnection({
      cwd: "/tmp/project",
      geminiHome: "/tmp/gemini-home",
      spawnProcess,
    });
    const init = await conn.initialize();
    expect(init.agentInfo?.name).toBe("한글🚀");
    expect(conn.isAlive()).toBe(true);

    // Emit process error -> must mark connection dead and reject pending requests.
    const pendingReq = conn.request("session/prompt", { sessionId: "s1", prompt: [] });
    child.emit("error", new Error("spawn ENOENT"));
    await expect(pendingReq).rejects.toThrow("spawn ENOENT");
    expect(conn.isAlive()).toBe(false);
  });

  test("AcpProcessManager cleans up child on initialize failure and markActive ignores stale connection", async () => {
    const children: FakeAcpChild[] = [];
    let attempt = 0;

    const spawnProcess: AcpSpawnFn = () => {
      attempt++;
      const currentAttempt = attempt;
      const child = new FakeAcpChild((req, send) => {
        if (req.method === "initialize") {
          if (currentAttempt === 1) {
            send({ jsonrpc: "2.0", id: req.id, error: { code: -32000, message: "init failed" } });
          } else {
            send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1 } });
          }
        }
      });
      children.push(child);
      return child;
    };

    const manager = new AcpProcessManager({
      config: {
        geminiHome: "/tmp/gemini-home",
        agyBinary: "agy",
        autoCompactOverride: "95%",
        idleTimeoutMs: 1000,
        debug: false,
        includeDefaultCustomizations: false,
      },
      spawnProcess,
      reapIntervalMs: 60_000,
    });

    // 1st acquire fails initialize -> must close/kill spawned child and not pool it.
    await expect(manager.acquire({ cwd: "/tmp/p", agent: "build", launchKey: "v1" })).rejects.toThrow(
      "init failed",
    );
    expect(manager.size).toBe(0);
    // Child stdin ended / closed during cleanup.
    expect(children[0]!.stdin.writableEnded).toBe(true);

    // 2nd acquire succeeds (v1), then replaced by v2 while v1 was idle.
    const cOld = await manager.acquire({ cwd: "/tmp/p", agent: "build", launchKey: "v1" });
    const cNew = await manager.acquire({ cwd: "/tmp/p", agent: "build", launchKey: "v2" });
    expect(cNew).not.toBe(cOld);

    // Mark cNew active, then call markActive(false, cOld) -> must NOT decrement cNew.inUse!
    manager.markActive("/tmp/p", "build", true, cNew);
    manager.markActive("/tmp/p", "build", false, cOld);
    const reaped = await manager.reapIdle(Date.now() + 5000);
    expect(reaped).toBe(0);
    expect(cNew.isAlive()).toBe(true);

    await manager.disposeAll();
  });

  test("formatPromptToAcpContent rejects https/non-base64 image URLs and scopes lastTurnOnly accurately", () => {
    // Image URL filtering: https:// and non-base64 data: rejected; base64 data: accepted.
    const imgContent = formatPromptToAcpContent(
      [
        {
          role: "user",
          content: [
            { type: "text", text: "Check images" },
            { type: "file", mediaType: "image/png", data: "https://example.com/a.png" },
            { type: "file", mediaType: "image/svg+xml", data: "data:image/svg+xml,%3Csvg%3E" },
            {
              type: "file",
              mediaType: "image/png",
              data: "data:image/png;charset=utf-8;base64,QUJD",
            },
          ],
        },
      ],
      { lastTurnOnly: true },
    );
    expect(imgContent).toEqual([
      { type: "text", text: "Check images" },
      { type: "image", mimeType: "image/png", data: "QUJD" },
    ]);

    // lastTurnOnly with trailing tool result must NOT walk back to earlier user or leading system.
    const toolTail = formatPromptToAcpContent(
      [
        { role: "system", content: "RAW_SYSTEM_PROMPT" },
        { role: "user", content: [{ type: "text", text: "EARLIER_USER" }] },
        { role: "assistant", content: [{ type: "text", text: "Calling tool" }] },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "tc-1",
              toolName: "read",
              output: { type: "text", value: "file-body" },
            },
          ],
        },
      ],
      { lastTurnOnly: true },
    );
    expect(toolTail).toEqual([{ type: "text", text: "[Tool result: read] file-body" }]);

    // lastTurnOnly on [system, user] must NOT include leading raw system prompt.
    const sysUser = formatPromptToAcpContent(
      [
        { role: "system", content: "RAW_SYSTEM_PROMPT" },
        { role: "user", content: [{ type: "text", text: "ONLY_USER" }] },
      ],
      { lastTurnOnly: true },
    );
    expect(sysUser).toEqual([{ type: "text", text: "ONLY_USER" }]);
  });

  test("compaction hook runs OpenCode summary on warm ACP session via continueSession then resets syncStore", async () => {
    const dir = mkdtempSync(join(tmpdir(), "agy-compact-test-"));
    const geminiHome = join(dir, "gemini-home");
    const fakeAgy = join(dir, "fake-agy.mjs");
    const logPath = join(dir, "rpc-log.jsonl");

    writeFileSync(
      fakeAgy,
      `#!${process.execPath}
import { appendFileSync } from "node:fs";
import { createInterface } from "node:readline";
let seq = 0;
const rl = createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const req = JSON.parse(line);
  appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({ method: req.method, params: req.params }) + "\\n");
  if (req.method === "initialize") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: {} } } }) + "\\n");
  } else if (req.method === "session/new") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { sessionId: "agy-" + (++seq) } }) + "\\n");
  } else if (req.method === "session/set_config_option") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: {} }) + "\\n");
  } else if (req.method === "session/prompt") {
    const text = (req.params?.prompt?.[0]?.text || "").includes("Summarize") ? "REAL_SUMMARY_TEXT" : "TURN_OK";
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: req.params.sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } } },
    }) + "\\n");
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { stopReason: "end_turn" } }) + "\\n");
  }
});
`,
      "utf8",
    );
    chmodSync(fakeAgy, 0o755);

    const hooks: Record<string, (input: any) => Promise<void> | void> = {};
    const registeredModels: Array<{ id: string; limit: { context: number; output: number } }> = [];
    let getLanguageModel: ((id: string) => LanguageModelV3) | undefined;
    const fakeCtx = {
      options: { geminiHome, agyBinary: fakeAgy, idleTimeoutMs: 60_000 },
      location: { directory: dir },
      permission: { assert: async () => {} },
      provider: {
        transform: async (fn: (editor: { add: (entry: { models: typeof registeredModels }) => void }) => void) => {
          fn({ add: (entry) => registeredModels.push(...entry.models) });
          return { dispose: async () => {} };
        },
      },
      integration: { transform: async () => ({ dispose: async () => {} }) },
      session: {
        hook: async (name: string, fn: (input: any) => Promise<void> | void) => {
          hooks[name] = fn;
          return { dispose: async () => {} };
        },
      },
      aisdk: {
        hook: async (name: string, fn: (input: any) => void) => {
          if (name === "sdk") {
            const box: { sdk?: { languageModel: (id: string) => LanguageModelV3 } } = {};
            fn(box);
            getLanguageModel = box.sdk?.languageModel;
          }
          return { dispose: async () => {} };
        },
      },
    };

    const dispose = await agyAcpPlugin.setup(fakeCtx as never);
    try {
      // Temporary 512k cap on 1M Gemini models so OpenCode compacts before agy acp's 512k auto-compact.
      expect(registeredModels.find((m) => m.id === "gemini-4-neon")?.limit.context).toBe(
        AGY_ACP_AUTO_COMPACT_CONTEXT_CAP,
      );
      expect(registeredModels.find((m) => m.id === "claude-opus-5-5")?.limit.context).toBe(200_000);

      const lm = getLanguageModel!("gemini-4-neon");

      // 1. Initial normal turn on agent "build" -> creates agy-1.
      const ctxInput: Record<string, any> = {
        sessionID: "oc-1",
        agent: "build",
        model: { providerID: PROVIDER_ID, modelID: "gemini-4-neon", variant: "default" },
        system: [{ text: "Build agent prompt" }],
        tools: {},
        options: {},
      };
      await hooks.context!(ctxInput);
      const t1 = await lm.doGenerate({
        prompt: [{ role: "user", content: [{ type: "text", text: "OLD_HISTORY_SECRET" }] }],
        providerOptions: { [PROVIDER_ID]: ctxInput.options },
      });
      expect(t1.content).toEqual([{ type: "text", text: "TURN_OK" }]);

      // 2. OpenCode compaction hook runs with compaction agent -> must route to warm agy-1 without replay.
      const compactInput: Record<string, any> = {
        sessionID: "oc-1",
        agent: "compaction",
        model: { providerID: PROVIDER_ID, modelID: "gemini-4-neon", variant: "high" },
        system: [{ text: "COMPACTION_SYS_RULES" }],
        tools: {},
        options: {},
      };
      await hooks.compaction!(compactInput);
      expect(compactInput.result).toBeUndefined();
      expect(compactInput.options).toEqual({
        sessionId: "oc-1",
        compaction: true,
        agent: "build",
        effort: "high",
      });

      const compactRes = await lm.doGenerate({
        prompt: [
          { role: "system", content: "COMPACTION_SYS_RULES" },
          { role: "user", content: [{ type: "text", text: "OLD_HISTORY_SECRET" }] },
          { role: "assistant", content: [{ type: "text", text: "TURN_OK" }] },
          { role: "user", content: [{ type: "text", text: "Summarize our conversation." }] },
        ],
        providerOptions: { [PROVIDER_ID]: compactInput.options },
      });
      expect(compactRes.content).toEqual([{ type: "text", text: "REAL_SUMMARY_TEXT" }]);

      // 3. Post-compaction turn -> syncStore was deleted in onTurnEnd, so a fresh agy-2 is created.
      const postCtx: Record<string, any> = {
        sessionID: "oc-1",
        agent: "build",
        model: { providerID: PROVIDER_ID, modelID: "gemini-4-neon", variant: "default" },
        system: [{ text: "Build agent prompt" }],
        tools: {},
        options: {},
      };
      await hooks.context!(postCtx);
      await lm.doGenerate({
        prompt: [
          { role: "user", content: [{ type: "text", text: "REAL_SUMMARY_TEXT" }] },
          { role: "user", content: [{ type: "text", text: "Continue work" }] },
        ],
        providerOptions: { [PROVIDER_ID]: postCtx.options },
      });

      const rpcs = readFileSync(logPath, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l) as { method: string; params?: any });
      const prompts = rpcs.filter((r) => r.method === "session/prompt");
      expect(rpcs.filter((r) => r.method === "session/new")).toHaveLength(2);
      expect(prompts).toHaveLength(3);
      // Turn 1 & compaction share warm agy-1; post-compaction uses fresh agy-2.
      expect(prompts[0]!.params.sessionId).toBe("agy-1");
      expect(prompts[1]!.params.sessionId).toBe("agy-1");
      expect(prompts[2]!.params.sessionId).toBe("agy-2");
      // Compaction prompt sent compaction system rules + prompt only (no history replay).
      const compactSent = prompts[1]!.params.prompt[0].text as string;
      expect(compactSent).toContain("COMPACTION_SYS_RULES");
      expect(compactSent).toContain("Summarize our conversation.");
      expect(compactSent).not.toContain("OLD_HISTORY_SECRET");
    } finally {
      if (typeof dispose === "function") await dispose();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("compaction forks ACP session when session/fork is supported so live session survives background precompute", async () => {
    const dir = mkdtempSync(join(tmpdir(), "agy-compact-fork-test-"));
    const geminiHome = join(dir, "gemini-home");
    const fakeAgy = join(dir, "fake-agy.mjs");
    const logPath = join(dir, "rpc-log.jsonl");

    writeFileSync(
      fakeAgy,
      `#!${process.execPath}
import { appendFileSync } from "node:fs";
import { createInterface } from "node:readline";
let seq = 0;
let forkSeq = 0;
const rl = createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const req = JSON.parse(line);
  appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({ method: req.method, params: req.params }) + "\\n");
  if (req.method === "initialize") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1, agentCapabilities: { sessionCapabilities: { fork: {} } } } }) + "\\n");
  } else if (req.method === "session/new") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { sessionId: "agy-" + (++seq) } }) + "\\n");
  } else if (req.method === "session/fork") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { sessionId: "agy-fork-" + (++forkSeq) } }) + "\\n");
  } else if (req.method === "session/set_config_option") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: {} }) + "\\n");
  } else if (req.method === "session/prompt") {
    const text = (req.params?.prompt?.[0]?.text || "").includes("Summarize") ? "FORK_SUMMARY" : "TURN_OK";
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: req.params.sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } } },
    }) + "\\n");
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { stopReason: "end_turn" } }) + "\\n");
  }
});
`,
      "utf8",
    );
    chmodSync(fakeAgy, 0o755);

    const hooks: Record<string, (input: any) => Promise<void> | void> = {};
    let getLanguageModel: ((id: string) => LanguageModelV3) | undefined;
    const fakeCtx = {
      options: { geminiHome, agyBinary: fakeAgy, idleTimeoutMs: 60_000 },
      location: { directory: dir },
      permission: { assert: async () => {} },
      provider: { transform: async () => ({ dispose: async () => {} }) },
      integration: { transform: async () => ({ dispose: async () => {} }) },
      session: {
        hook: async (name: string, fn: (input: any) => Promise<void> | void) => {
          hooks[name] = fn;
          return { dispose: async () => {} };
        },
      },
      aisdk: {
        hook: async (name: string, fn: (input: any) => void) => {
          if (name === "sdk") {
            const box: { sdk?: { languageModel: (id: string) => LanguageModelV3 } } = {};
            fn(box);
            getLanguageModel = box.sdk?.languageModel;
          }
          return { dispose: async () => {} };
        },
      },
    };

    const dispose = await agyAcpPlugin.setup(fakeCtx as never);
    try {
      const lm = getLanguageModel!("gemini-4-neon");
      const mkCtx = () => ({
        sessionID: "oc-fork",
        agent: "build",
        model: { providerID: PROVIDER_ID, modelID: "gemini-4-neon", variant: "default" },
        system: [{ text: "Build agent prompt" }],
        tools: {},
        options: {} as Record<string, any>,
      });

      // 1. Primary turn creates agy-1.
      const c1 = mkCtx();
      await hooks.context!(c1);
      await lm.doGenerate({
        prompt: [{ role: "user", content: [{ type: "text", text: "TURN_1_SECRET" }] }],
        providerOptions: { [PROVIDER_ID]: c1.options },
      });

      // 2. Background precompute compaction forks agy-1 -> agy-fork-1 without touching agy-1.
      const compactInput: Record<string, any> = {
        sessionID: "oc-fork",
        agent: "compaction",
        model: { providerID: PROVIDER_ID, modelID: "gemini-4-neon", variant: "default" },
        system: [{ text: "COMPACTION_RULES" }],
        tools: {},
        options: {},
      };
      await hooks.compaction!(compactInput);
      await lm.doGenerate({
        prompt: [
          { role: "system", content: "COMPACTION_RULES" },
          { role: "user", content: [{ type: "text", text: "TURN_1_SECRET" }] },
          { role: "assistant", content: [{ type: "text", text: "TURN_OK" }] },
          { role: "user", content: [{ type: "text", text: "Summarize our conversation." }] },
        ],
        providerOptions: { [PROVIDER_ID]: compactInput.options },
      });

      // 3. Continuing primary turn before swap-in must still reuse warm agy-1!
      const c2 = mkCtx();
      await hooks.context!(c2);
      await lm.doGenerate({
        prompt: [
          { role: "user", content: [{ type: "text", text: "TURN_1_SECRET" }] },
          { role: "assistant", content: [{ type: "text", text: "TURN_OK" }] },
          { role: "user", content: [{ type: "text", text: "FOLLOWUP_BEFORE_SWAP" }] },
        ],
        providerOptions: { [PROVIDER_ID]: c2.options },
      });

      // 4. After checkpoint swap-in, history diverges -> creates fresh agy-2.
      const c3 = mkCtx();
      await hooks.context!(c3);
      await lm.doGenerate({
        prompt: [
          { role: "user", content: [{ type: "text", text: "<conversation-checkpoint>FORK_SUMMARY</conversation-checkpoint>" }] },
          { role: "user", content: [{ type: "text", text: "NEXT_AFTER_SWAP" }] },
        ],
        providerOptions: { [PROVIDER_ID]: c3.options },
      });

      const rpcs = readFileSync(logPath, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l) as { method: string; params?: any });
      const prompts = rpcs.filter((r) => r.method === "session/prompt");
      expect(rpcs.filter((r) => r.method === "session/fork")).toHaveLength(1);
      expect(prompts.map((p) => p.params.sessionId)).toEqual([
        "agy-1",
        "agy-fork-1",
        "agy-1",
        "agy-2",
      ]);
      expect(prompts[1]!.params.prompt[0].text as string).not.toContain("TURN_1_SECRET");
    } finally {
      if (typeof dispose === "function") await dispose();
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("batches rapid parallel MCP tool calls into a single AI SDK stream and resumes with all results", async () => {
    const pending = createPendingToolStore();
    const resolvedOutputs: string[] = [];

    const spawnProcess: AcpSpawnFn = () =>
      new FakeAcpChild((req, send) => {
        if (req.method === "initialize") {
          send({ jsonrpc: "2.0", id: req.id, result: { protocolVersion: 1 } });
        } else if (req.method === "session/new") {
          send({ jsonrpc: "2.0", id: req.id, result: { sessionId: "sess-batch-1" } });
        } else if (req.method === "session/prompt") {
          const sid = String(req.params?.sessionId);
          // Emit 3 parallel MCP tool calls within 5ms.
          for (const [idx, name] of ["read", "grep", "glob"].entries()) {
            setTimeout(() => {
              send({
                jsonrpc: "2.0",
                method: "session/update",
                params: {
                  sessionId: sid,
                  update: {
                    sessionUpdate: "tool_call",
                    toolCallId: `tc-par-${idx + 1}`,
                    name: `mcp_opencode-tools_${name}`,
                    args: { n: idx + 1 },
                  },
                },
              });
            }, idx * 2);
          }
          void Promise.all([
            pending.waitForResult({ toolCallId: "tc-par-1", conversationId: sid, toolName: "read", args: { n: 1 } }),
            pending.waitForResult({ toolCallId: "tc-par-2", conversationId: sid, toolName: "grep", args: { n: 2 } }),
            pending.waitForResult({ toolCallId: "tc-par-3", conversationId: sid, toolName: "glob", args: { n: 3 } }),
          ]).then((results) => {
            for (const r of results) resolvedOutputs.push(String(r.output));
            send({
              jsonrpc: "2.0",
              method: "session/update",
              params: {
                sessionId: sid,
                update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ALL_3_DONE" } },
              },
            });
            send({ jsonrpc: "2.0", id: req.id, result: { stopReason: "end_turn" } });
          });
        }
      });

    const conn = new AcpConnection({
      cwd: "/tmp/project",
      geminiHome: "/tmp/gemini-home",
      spawnProcess,
    });
    await conn.initialize();
    const { sessionId } = await conn.sessionNew({ cwd: "/tmp/project" });

    const model = new AgyLanguageModel({
      modelId: "gemini-4-neon",
      pending,
      toolBatchDelayMs: 25,
      resolveSession: () => ({ transport: conn, sessionId }),
    });

    const turn1 = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Run 3 tools in parallel" }] }],
    });
    const parts1 = await collectStream(turn1.stream);
    const toolCalls = parts1.filter((p) => p.type === "tool-call");
    expect(toolCalls).toHaveLength(3);
    expect(toolCalls.map((p) => (p.type === "tool-call" ? p.toolCallId : ""))).toEqual([
      "tc-par-1",
      "tc-par-2",
      "tc-par-3",
    ]);

    const turn2 = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "Run 3 tools in parallel" }] },
        {
          role: "tool",
          content: [
            { type: "tool-result", toolCallId: "tc-par-1", toolName: "read", output: { type: "text", value: "r1" } },
            { type: "tool-result", toolCallId: "tc-par-2", toolName: "grep", output: { type: "text", value: "r2" } },
            { type: "tool-result", toolCallId: "tc-par-3", toolName: "glob", output: { type: "text", value: "r3" } },
          ],
        },
      ],
    });
    const parts2 = await collectStream(turn2.stream);
    expect(
      parts2
        .filter((p) => p.type === "text-delta")
        .map((p) => (p.type === "text-delta" ? p.delta : ""))
        .join(""),
    ).toBe("ALL_3_DONE");
    expect(resolvedOutputs).toEqual(["r1", "r2", "r3"]);
    await conn.close();
  });

  test("formatPromptToAcpContent with catchUpFromIndex sends only missed delta messages on warm sessions", () => {
    const content = formatPromptToAcpContent(
      [
        { role: "user", content: [{ type: "text", text: "EARLIER_TURN_ALREADY_IN_ACP" }] },
        { role: "assistant", content: [{ type: "text", text: "EARLIER_REPLY" }] },
        { role: "user", content: [{ type: "text", text: "MISSED_USER_MSG" }] },
        { role: "assistant", content: [{ type: "text", text: "MISSED_ASSISTANT_REPLY" }] },
        { role: "user", content: [{ type: "text", text: "CURRENT_USER_MSG" }] },
      ],
      { lastTurnOnly: true, catchUpFromIndex: 2, reminder: "<system-reminder>R</system-reminder>" },
    );
    const text = content[0]?.text ?? "";
    expect(text).not.toContain("EARLIER_TURN_ALREADY_IN_ACP");
    expect(text).not.toContain("EARLIER_REPLY");
    expect(text).toContain("<system-reminder>R</system-reminder>");
    expect(text).toContain("MISSED_USER_MSG");
    expect(text).toContain("MISSED_ASSISTANT_REPLY");
    expect(text).toContain("CURRENT_USER_MSG");
  });

  test("formatPromptToAcpContent with skipSystemMessages omits system messages so replay budget stays for history", () => {
    const content = formatPromptToAcpContent(
      [
        { role: "system", content: "HUGE_SYSTEM_ALREADY_APPENDED " + "x".repeat(2000) },
        { role: "user", content: [{ type: "text", text: "Earlier user" }] },
        { role: "assistant", content: [{ type: "text", text: "Earlier reply" }] },
        { role: "user", content: [{ type: "text", text: "Latest user" }] },
      ],
      { lastTurnOnly: false, skipSystemMessages: true, maxReplayBytes: 300 },
    );
    const text = content[0]?.text ?? "";
    expect(text).not.toContain("HUGE_SYSTEM_ALREADY_APPENDED");
    expect(text).not.toContain("[... context truncated ...]");
    expect(text).toContain("Earlier user");
    expect(text).toContain("Earlier reply");
    expect(text).toEndWith("Latest user");
  });

  test("lastTurnOnly tool-result delta (crash-retry / resumed session) is not cut to 1000 chars", () => {
    const big = "R".repeat(5000) + "_TAIL";
    const content = formatPromptToAcpContent(
      [
        { role: "user", content: [{ type: "text", text: "go" }] },
        { role: "assistant", content: [{ type: "tool-call", toolCallId: "t", toolName: "read", input: {} }] },
        {
          role: "tool",
          content: [{ type: "tool-result", toolCallId: "t", toolName: "read", output: { type: "text", value: big } }],
        },
      ],
      { lastTurnOnly: true },
    );
    const text = content.map((c) => (c.type === "text" ? c.text : "")).join("");
    expect(text).toContain("_TAIL");
  });

  test("formatReplayHistoryForSystemPrompt preserves >40KB history and full tool outputs without 24KB cap", () => {
    expect(
      formatReplayHistoryForSystemPrompt([
        { role: "system", content: "sys" },
        { role: "user", content: [{ type: "text", text: "First turn only" }] },
      ]),
    ).toBeUndefined();

    const bigArgs = { payload: "A".repeat(2500) + "_ARGS_END" };
    const bigToolOutput = "B".repeat(5000) + "_RESULT_END";
    const bigReply = "C".repeat(40_000) + "_REPLY_END";
    const history = formatReplayHistoryForSystemPrompt([
      { role: "system", content: "MUST_SKIP_SYS" },
      { role: "user", content: [{ type: "text", text: "OLD_USER_TURN" }] },
      {
        role: "assistant",
        content: [{ type: "tool-call", toolCallId: "tc1", toolName: "read", input: bigArgs }],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc1",
            toolName: "read",
            output: { type: "text", value: bigToolOutput },
          },
        ],
      },
      { role: "assistant", content: [{ type: "text", text: bigReply }] },
      { role: "user", content: [{ type: "text", text: "LATEST_USER_ONLY" }] },
    ]);

    expect(history).toBeDefined();
    expect(history).toStartWith("<conversation-history>\n");
    expect(history).toEndWith("\n</conversation-history>");
    expect(history).not.toContain("MUST_SKIP_SYS");
    expect(history).not.toContain("LATEST_USER_ONLY");
    expect(history).toContain("OLD_USER_TURN");
    expect(history).toContain("_ARGS_END");
    expect(history).toContain("_RESULT_END");
    expect(history).toContain("_REPLY_END");
    expect(Buffer.byteLength(history!, "utf8")).toBeGreaterThan(45_000);

    // When explicit maxBytes is exceeded, drop oldest history entries first.
    const capped = formatReplayHistoryForSystemPrompt(
      [
        { role: "user", content: [{ type: "text", text: "DROP_OLDEST " + "x".repeat(200) }] },
        { role: "assistant", content: [{ type: "text", text: "KEEP_RECENT" }] },
        { role: "user", content: [{ type: "text", text: "LATEST" }] },
      ],
      { maxBytes: 180 },
    );
    expect(capped).toContain("[... earlier conversation omitted ...]");
    expect(capped).not.toContain("DROP_OLDEST");
    expect(capped).toContain("KEEP_RECENT");
  });

  test("session instructions and >40KB replay history use _meta.antigravity.systemPrompt.append without truncation", async () => {
    const dir = mkdtempSync(join(tmpdir(), "agy-sysprompt-append-test-"));
    const geminiHome = join(dir, "gemini-home");
    const fakeAgy = join(dir, "fake-agy.mjs");
    const logPath = join(dir, "rpc-log.jsonl");

    writeFileSync(
      fakeAgy,
      `#!${process.execPath}
import { appendFileSync } from "node:fs";
import { createInterface } from "node:readline";
let seq = 0;
const rl = createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.trim()) return;
  const req = JSON.parse(line);
  appendFileSync(${JSON.stringify(logPath)}, JSON.stringify({ method: req.method, params: req.params }) + "\\n");
  if (req.method === "initialize") {
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      id: req.id,
      result: {
        protocolVersion: 1,
        agentCapabilities: {
          _meta: { antigravity: { systemPrompt: { append: true } } },
        },
      },
    }) + "\\n");
  } else if (req.method === "session/new") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { sessionId: "agy-" + (++seq) } }) + "\\n");
  } else if (req.method === "session/set_config_option") {
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: {} }) + "\\n");
  } else if (req.method === "session/prompt") {
    process.stdout.write(JSON.stringify({
      jsonrpc: "2.0",
      method: "session/update",
      params: { sessionId: req.params.sessionId, update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "OK" } } },
    }) + "\\n");
    process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: req.id, result: { stopReason: "end_turn" } }) + "\\n");
  }
});
`,
      "utf8",
    );
    chmodSync(fakeAgy, 0o755);

    const hooks: Record<string, (input: any) => Promise<void> | void> = {};
    let getLanguageModel: ((id: string) => LanguageModelV3) | undefined;
    const fakeCtx = {
      options: { geminiHome, agyBinary: fakeAgy, idleTimeoutMs: 60_000 },
      location: { directory: dir },
      permission: { assert: async () => {} },
      provider: { transform: async () => ({ dispose: async () => {} }) },
      integration: { transform: async () => ({ dispose: async () => {} }) },
      session: {
        hook: async (name: string, fn: (input: any) => Promise<void> | void) => {
          hooks[name] = fn;
          return { dispose: async () => {} };
        },
      },
      aisdk: {
        hook: async (name: string, fn: (input: any) => void) => {
          if (name === "sdk") {
            const box: { sdk?: { languageModel: (id: string) => LanguageModelV3 } } = {};
            fn(box);
            getLanguageModel = box.sdk?.languageModel;
          }
          return { dispose: async () => {} };
        },
      },
    };

    const dispose = await agyAcpPlugin.setup(fakeCtx as never);
    try {
      const lm = getLanguageModel!("gemini-4-neon");
      const hugeCodemode = "CODEMODE_CATALOG " + "c".repeat(26_000);
      const skillBlock = "<available_skills><skill><id>my-skill-tail</id></skill></available_skills>";
      const largeEarlierReply = "EARLIER_BIG_REPLY " + "r".repeat(40_000) + " EARLIER_TAIL";
      const largeToolOut = "TOOL_OUT " + "t".repeat(4_000) + " TOOL_TAIL";
      const ctxInput = {
        sessionID: "oc-sysprompt",
        agent: "build",
        model: { providerID: PROVIDER_ID, modelID: "gemini-4-neon", variant: "default" },
        system: [
          { text: "Build agent prompt" },
          {
            metadata: {
              experimental: {
                instructions: [
                  { key: "core/codemode", text: hugeCodemode },
                  { key: "core/skill-guidance", text: skillBlock },
                ],
              },
            },
          },
        ],
        tools: {},
        options: {} as Record<string, any>,
      };
      await hooks.context!(ctxInput);
      await lm.doGenerate({
        prompt: [
          { role: "system", content: "RAW_SYSTEM_MUST_NOT_LEAK" },
          { role: "user", content: [{ type: "text", text: "Earlier user" }] },
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "t1",
                toolName: "read",
                output: { type: "text", value: largeToolOut },
              },
            ],
          },
          { role: "assistant", content: [{ type: "text", text: largeEarlierReply }] },
          { role: "user", content: [{ type: "text", text: "Latest question" }] },
        ],
        providerOptions: { [PROVIDER_ID]: ctxInput.options },
      });

      const rpcs = readFileSync(logPath, "utf8")
        .trim()
        .split("\n")
        .map((l) => JSON.parse(l) as { method: string; params?: any });
      const newReq = rpcs.find((r) => r.method === "session/new");
      const appended: string = newReq?.params?._meta?.antigravity?.systemPrompt?.append ?? "";
      expect(appended).toContain("<session-instructions>");
      expect(appended).toContain(skillBlock);
      expect(appended).toContain("<conversation-history>");
      expect(appended).toContain("Earlier user");
      expect(appended).toContain("TOOL_TAIL");
      expect(appended).toContain("EARLIER_TAIL");
      expect(appended).not.toContain("[... context truncated ...]");
      expect(appended).not.toContain("[... earlier conversation omitted ...]");
      expect(Buffer.byteLength(appended, "utf8")).toBeGreaterThan(70_000);

      const promptReq = rpcs.find((r) => r.method === "session/prompt");
      const promptText: string = promptReq?.params?.prompt?.[0]?.text ?? "";
      expect(promptText).toBe("Latest question");
    } finally {
      await dispose?.();
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
