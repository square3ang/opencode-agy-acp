import { describe, expect, test } from "bun:test";
import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { APICallError, type LanguageModelV3StreamPart } from "@ai-sdk/provider";
import {
  AcpConnection,
  AcpProcessManager,
  type AcpSpawnFn,
  type ChildProcessLike,
  type JsonRpcRequest,
} from "../src/acp/index.js";
import {
  AcpRpcError,
  AgyLanguageModel,
  isRetryableAcpError,
  mapAcpError,
  type AcpRecordedEvent,
  type AcpStreamTransport,
} from "../src/language-model/index.js";
import type { PendingToolCall, PendingToolResult, PendingToolStore } from "../src/types.js";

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

    const c1 = await manager.acquire({ cwd: "/tmp/a", agent: "build" });
    const c2 = await manager.acquire({ cwd: "/tmp/a", agent: "build" });
    const c3 = await manager.acquire({ cwd: "/tmp/a", agent: "plan" });

    expect(c1).toBe(c2);
    expect(c1).not.toBe(c3);
    expect(spawns).toBe(2);
    expect(manager.size).toBe(2);

    const reaped = await manager.reapIdle(Date.now() + 5000);
    expect(reaped).toBe(2);
    expect(manager.size).toBe(0);

    await manager.disposeAll();
  });
});
