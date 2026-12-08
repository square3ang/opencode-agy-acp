import { afterEach, describe, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  DefaultPendingToolStore,
  MCP_TOOL_PREFIX,
  McpToolServer,
  computeToolSetKey,
  createPendingToolStore,
  hashArgs,
  installMcpConfig,
  parseStepIdxFromProgressToken,
  resolveMcpProxyPath,
} from "../src/tools/index.js";
import {
  HOOK_PLUGIN_NAME,
  HookServer,
  NATIVE_PRE_TOOL_USE_MATCHER,
  installHooksPlugin,
  resolveHookClientPath,
} from "../src/hooks/index.js";
import {
  extractReadFilePath,
  formatBridgedToolOutput,
  isInternalMcpSchemaPath,
  isInternalStepOutputPath,
  isNativeReadFileAllowed,
  mapReadFileArgsToOpencodeRead,
} from "../src/index.js";

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), "agy-th-test-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

async function runHookClient(
  payload: Record<string, unknown>,
  env: Record<string, string>,
): Promise<Record<string, unknown>> {
  const clientPath = resolveHookClientPath();
  return await new Promise<Record<string, unknown>>((resolve, reject) => {
    const child = spawn(process.execPath, [clientPath], {
      env: { ...process.env, ...env },
      stdio: ["pipe", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk: string) => {
      stderr += chunk;
    });
    child.on("error", reject);
    child.on("close", (code) => {
      if (code !== 0) {
        reject(new Error(`client.mjs exited with ${code}: ${stderr}`));
        return;
      }
      try {
        resolve(JSON.parse(stdout.trim()) as Record<string, unknown>);
      } catch (err) {
        reject(err);
      }
    });
    child.stdin.end(JSON.stringify(payload));
  });
}

describe("PendingToolStore", () => {
  test("matches 1:1 via (conversationId, stepIdx) and notifies onToolCall", async () => {
    const store = createPendingToolStore();
    const seen: string[] = [];
    const unsub = store.onToolCall((call) => seen.push(call.toolCallId));

    store.before({
      toolCallId: "tc-1",
      toolName: "read_file",
      args: { path: "a.ts" },
      conversationId: "conv-1",
      stepIdx: 4,
    });
    expect(seen).toEqual(["tc-1"]);

    const waitPromise = store.waitForResult({
      conversationId: "conv-1",
      stepIdx: 4,
      toolName: "read_file",
      args: { path: "a.ts" },
    });

    expect(store.resolve({ toolCallId: "tc-1", output: "file-contents" })).toBe(true);
    const result = await waitPromise;
    expect(result).toEqual({ toolCallId: "tc-1", output: "file-contents", isError: undefined });
    unsub();
  });

  test("falls back to (conversationId, toolName, stableArgsHash) when stepIdx is absent", async () => {
    const store = new DefaultPendingToolStore();
    expect(hashArgs({ b: 2, a: 1 })).toBe(hashArgs({ a: 1, b: 2 }));

    store.before({
      toolCallId: "tc-fallback",
      toolName: "search",
      args: { query: "hello", limit: 5 },
      conversationId: "conv-2",
    });

    const waitPromise = store.waitForResult({
      conversationId: "conv-2",
      toolName: "search",
      args: { limit: 5, query: "hello" },
    });

    expect(store.resolve("tc-fallback", { hits: 2 })).toBe(true);
    const res = await waitPromise;
    expect(res.toolCallId).toBe("tc-fallback");
    expect(res.output).toEqual({ hits: 2 });
  });

  test("clear() rejects all pending waiters with cancellation reason", async () => {
    const store = createPendingToolStore();
    store.before({
      toolCallId: "tc-abort",
      toolName: "run_test",
      args: {},
      conversationId: "conv-3",
      stepIdx: 1,
    });

    const waitPromise = store.waitForResult({ conversationId: "conv-3", stepIdx: 1 });
    store.clear("user aborted");

    await expect(waitPromise).rejects.toThrow("user aborted");
    expect(store.hasPending()).toBe(false);
    expect(store.size()).toBe(0);
  });

  test("aliases synthetic waiter when before() arrives later without duplicate emit, and clearConversation isolates sessions", async () => {
    const store = createPendingToolStore();
    const emitted: string[] = [];
    store.onToolCall((c) => emitted.push(c.toolCallId));

    // Waiter arrives first -> creates synthetic mcp:... call and emits once.
    const wait1 = store.waitForResult({
      conversationId: "conv-a",
      stepIdx: 3,
      toolName: "shell",
      args: { command: "echo a" },
    });
    expect(emitted).toHaveLength(1);
    const syntheticId = emitted[0]!;
    expect(syntheticId.startsWith("mcp:conv-a:3:")).toBe(true);

    // PreToolUse arrives later with real toolCallId -> must NOT re-emit and must keep syntheticId resolvable.
    store.before({
      toolCallId: "call_real_1",
      conversationId: "conv-a",
      stepIdx: 3,
      toolName: "shell",
      args: { command: "echo a" },
    });
    expect(emitted).toHaveLength(1);

    // Another conversation in-flight concurrently.
    store.before({
      toolCallId: "call_conv_b",
      conversationId: "conv-b",
      stepIdx: 1,
      toolName: "read",
      args: { path: "b.txt" },
    });
    const waitB = store.waitForResult({ conversationId: "conv-b", stepIdx: 1 });

    // Cancelling conv-b must not affect conv-a.
    store.clearConversation("conv-b", "conv-b cancelled");
    await expect(waitB).rejects.toThrow("conv-b cancelled");

    expect(store.resolve({ toolCallId: syntheticId, output: "ok-a" })).toBe(true);
    const resA = await wait1;
    expect(resA.output).toBe("ok-a");
    expect(store.size()).toBe(0);
  });

  test("before() without stepIdx aliases already-claimed synthetic waiter via fallback without duplicate emit", async () => {
    const store = createPendingToolStore();
    const emitted: string[] = [];
    store.onToolCall((c) => emitted.push(c.toolCallId));

    // Waiter arrives first (creates synthetic mcp:... entry and emits once).
    const wait = store.waitForResult({
      conversationId: "conv-no-step",
      stepIdx: 7,
      toolName: "shell",
      args: { command: "echo hi" },
    });
    expect(emitted).toHaveLength(1);
    const syntheticId = emitted[0]!;

    // ACP tool_call arrives later WITHOUT stepIdx -> must alias to syntheticId and NOT re-emit.
    const registered = store.before({
      toolCallId: "tc-acp-7",
      conversationId: "conv-no-step",
      toolName: "shell",
      args: { command: "echo hi" },
    });
    expect(registered.toolCallId).toBe(syntheticId);
    expect(emitted).toHaveLength(1);

    // Resolving via either syntheticId or real alias resolves the waiter cleanly.
    expect(store.resolve({ toolCallId: syntheticId, output: "hi" })).toBe(true);
    expect((await wait).output).toBe("hi");
    expect(store.size()).toBe(0);
  });

  test("AbortSignal cleans up pending entry without leaking", async () => {
    const store = createPendingToolStore();
    store.before({
      toolCallId: "tc-sig",
      toolName: "shell",
      args: { command: "sleep 10" },
      conversationId: "conv-sig",
      stepIdx: 1,
    });
    const ac = new AbortController();
    const wait = store.waitForResult({ conversationId: "conv-sig", stepIdx: 1 }, ac.signal);
    expect(store.size()).toBe(1);

    ac.abort(new Error("cancelled by client"));
    await expect(wait).rejects.toThrow("cancelled by client");
    expect(store.size()).toBe(0);
    expect(store.hasPending()).toBe(false);
    expect(store.get("tc-sig")).toBeUndefined();
  });

  test("concurrent same-tool calls without stepIdx and different args do not mis-alias", async () => {
    const store = createPendingToolStore();
    const emitted: string[] = [];
    store.onToolCall((c) => emitted.push(c.toolCallId));

    // Waiter arrives first for a.ts, then before() arrives for b.ts (different args) -> must NOT alias.
    const waitA = store.waitForResult({
      conversationId: "conv-conc",
      toolName: "read",
      args: { path: "a.ts" },
    });
    expect(emitted).toHaveLength(1);
    const idA = emitted[0]!;

    const callB = store.before({
      toolCallId: "tc-b",
      conversationId: "conv-conc",
      toolName: "read",
      args: { path: "b.ts" },
    });
    expect(callB.toolCallId).toBe("tc-b");
    expect(emitted).toHaveLength(2);

    // Waiter for c.ts (different args from b.ts) must NOT claim unclaimed tc-b.
    const waitC = store.waitForResult({
      conversationId: "conv-conc",
      toolName: "read",
      args: { path: "c.ts" },
    });
    expect(emitted).toHaveLength(3);
    const idC = emitted[2]!;

    const waitB = store.waitForResult({
      conversationId: "conv-conc",
      toolName: "read",
      args: { path: "b.ts" },
    });
    expect(emitted).toHaveLength(3);

    expect(store.resolve({ toolCallId: idA, output: "out-a" })).toBe(true);
    expect(store.resolve({ toolCallId: "tc-b", output: "out-b" })).toBe(true);
    expect(store.resolve({ toolCallId: idC, output: "out-c" })).toBe(true);
    expect((await waitA).output).toBe("out-a");
    expect((await waitB).output).toBe("out-b");
    expect((await waitC).output).toBe("out-c");
    expect(store.size()).toBe(0);
  });

  test("duplicate before() on same (conversationId, stepIdx) aliases without double-emitting", async () => {
    const store = createPendingToolStore();
    const emitted: string[] = [];
    store.onToolCall((c) => emitted.push(c.toolCallId));

    const first = store.before({
      toolCallId: "tc-first",
      conversationId: "conv-dup",
      stepIdx: 5,
      toolName: "shell",
      args: { command: "ls" },
    });
    const second = store.before({
      toolCallId: "tc-second",
      conversationId: "conv-dup",
      stepIdx: 5,
      toolName: "shell",
      args: { command: "ls" },
    });

    expect(first.toolCallId).toBe("tc-first");
    expect(second.toolCallId).toBe("tc-first");
    expect(emitted).toEqual(["tc-first"]);

    const wait = store.waitForResult({ conversationId: "conv-dup", stepIdx: 5 });
    expect(store.resolve({ toolCallId: "tc-second", output: "ok" })).toBe(true);
    expect((await wait).output).toBe("ok");
    expect(store.size()).toBe(0);
  });
});

describe("McpToolServer", () => {
  test("enforces Bearer auth (401) and handles discover, initialize, tools/list, tools/call", async () => {
    const pending = createPendingToolStore();
    const server = new McpToolServer({ pending });
    await server.start();

    try {
      server.setTools("sess-1", [
        {
          name: "read_note",
          description: "Read a note",
          inputSchema: { type: "object", properties: { path: { type: "string" } } },
        },
      ]);

      const cfg = server.getMcpServerConfig();
      expect(cfg.type).toBe("http");
      expect(cfg.name).toBe("opencode-tools");
      expect(cfg.headers?.[0]?.name).toBe("Authorization");
      const authHeader = cfg.headers?.[0]?.value ?? "";
      expect(authHeader.startsWith("Bearer ")).toBe(true);

      // Missing Bearer token -> 401
      const unauth = await fetch(cfg.url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "server/discover" }),
      });
      expect(unauth.status).toBe(401);

      const post = async (body: Record<string, unknown>) => {
        const res = await fetch(cfg.url, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: authHeader,
          },
          body: JSON.stringify(body),
        });
        expect(res.status).toBe(200);
        return (await res.json()) as Record<string, unknown>;
      };

      const discover = await post({ jsonrpc: "2.0", id: 1, method: "server/discover" });
      expect((discover.result as Record<string, unknown>).name).toBe("opencode-tools");

      const init = await post({ jsonrpc: "2.0", id: 2, method: "initialize", params: {} });
      expect((init.result as Record<string, unknown>).protocolVersion).toBeDefined();

      const list = await post({ jsonrpc: "2.0", id: 3, method: "tools/list", params: {} });
      const tools = (list.result as { tools: Array<Record<string, unknown>> }).tools;
      expect(tools).toHaveLength(1);
      expect(tools[0]?.name).toBe("read_note");
      expect((tools[0]?.annotations as Record<string, unknown>)?.readOnlyHint).toBe(false);

      // Register PreToolUse call, then invoke MCP tools/call with _meta conversation_id + progressToken
      expect(parseStepIdxFromProgressToken("conv-99:7")).toBe(7);
      pending.before({
        toolCallId: "tc-99",
        toolName: "read_note",
        args: { path: "notes.md" },
        conversationId: "conv-99",
        stepIdx: 7,
      });

      const callPromise = post({
        jsonrpc: "2.0",
        id: 4,
        method: "tools/call",
        params: {
          name: "read_note",
          arguments: { path: "notes.md" },
          _meta: {
            "antigravity.google/conversation_id": "conv-99",
            progressToken: "conv-99:7",
          },
        },
      });

      // Resolve after a short tick so tools/call genuinely blocks on PendingToolStore.
      setTimeout(() => {
        pending.resolve({ toolCallId: "tc-99", output: "note content" });
      }, 15);

      const callRes = await callPromise;
      const resultObj = callRes.result as {
        content: Array<{ type: string; text: string }>;
        isError: boolean;
      };
      expect(resultObj.isError).toBe(false);
      expect(resultObj.content[0]?.text).toBe("note content");
    } finally {
      await server.stop();
    }
  });

  test("does not abort tools/call after POST body finishes reading (delayed resolution)", async () => {
    const pending = createPendingToolStore();
    const server = new McpToolServer({ pending });
    await server.start();

    try {
      const cfg = server.getMcpServerConfig();
      const authHeader = cfg.headers?.[0]?.value ?? "";

      pending.before({
        toolCallId: "tc-delayed",
        toolName: "shell",
        args: { command: "opencode --version" },
        conversationId: "conv-delay",
        stepIdx: 2,
      });

      const callPromise = fetch(cfg.url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: authHeader,
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 9,
          method: "tools/call",
          params: {
            name: "shell",
            arguments: { command: "opencode --version" },
            _meta: {
              "antigravity.google/conversation_id": "conv-delay",
              progressToken: "conv-delay:2",
            },
          },
        }),
      });

      // Delay >150ms so req 'end'/'close' have definitely fired in Bun/Node before resolution.
      await new Promise((r) => setTimeout(r, 150));
      expect(pending.resolve({ toolCallId: "tc-delayed", output: "opencode v2.4.3\n" })).toBe(true);

      const res = await callPromise;
      expect(res.status).toBe(200);
      const body = (await res.json()) as {
        result: { content: Array<{ text: string }>; isError: boolean };
      };
      expect(body.result.isError).toBe(false);
      expect(body.result.content[0]?.text).toBe("opencode v2.4.3\n");
    } finally {
      await server.stop();
    }
  });

  test("mcp-proxy.mjs routes concurrent stdio JSON-RPC calls to isolated McpToolServer via env", async () => {
    const dir = makeTempDir();
    const cfgPath = installMcpConfig(dir);
    const written = JSON.parse(readFileSync(cfgPath, "utf8")) as {
      mcpServers: { "opencode-tools": { command: string; args: string[] } };
    };
    expect(written.mcpServers["opencode-tools"].command).toBe("node");
    expect(written.mcpServers["opencode-tools"].args).toEqual([resolveMcpProxyPath()]);

    const pendingA = createPendingToolStore();
    const pendingB = createPendingToolStore();
    const serverA = new McpToolServer({ pending: pendingA });
    const serverB = new McpToolServer({ pending: pendingB });
    serverA.setTools("a", [{ name: "tool_a", description: "Tool A" }]);
    serverB.setTools("b", [{ name: "tool_b", description: "Tool B" }]);
    await serverA.start();
    await serverB.start();

    try {
      const child = spawn(process.execPath, [resolveMcpProxyPath()], {
        env: { ...process.env, ...serverA.getEnv() },
        stdio: ["pipe", "pipe", "pipe"],
      });
      const responses = new Map<number, Record<string, unknown>>();
      const waiters = new Map<number, (msg: Record<string, unknown>) => void>();
      let buf = "";
      child.stdout.setEncoding("utf8");
      child.stdout.on("data", (chunk: string) => {
        buf += chunk;
        let idx = buf.indexOf("\n");
        while (idx !== -1) {
          const line = buf.slice(0, idx).trim();
          buf = buf.slice(idx + 1);
          if (line) {
            const parsed = JSON.parse(line) as Record<string, unknown>;
            const id = Number(parsed.id);
            responses.set(id, parsed);
            const w = waiters.get(id);
            if (w) {
              waiters.delete(id);
              w(parsed);
            }
          }
          idx = buf.indexOf("\n");
        }
      });

      const waitId = (id: number) =>
        responses.has(id)
          ? Promise.resolve(responses.get(id)!)
          : new Promise<Record<string, unknown>>((resolve) => waiters.set(id, resolve));

      // Verify tools/list hits serverA (not serverB)
      child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} })}\n`);
      const listRes = await waitId(1);
      const listTools = (listRes.result as { tools: Array<{ name: string }> }).tools;
      expect(listTools.map((t) => t.name)).toEqual(["tool_a"]);

      // Verify two concurrent tools/call requests resolve out-of-order without blocking each other
      pendingA.before({ toolCallId: "c1", toolName: "tool_a", args: { n: 1 }, conversationId: "cv", stepIdx: 1 });
      pendingA.before({ toolCallId: "c2", toolName: "tool_a", args: { n: 2 }, conversationId: "cv", stepIdx: 2 });

      child.stdin.write(
        `${JSON.stringify({
          jsonrpc: "2.0",
          id: 2,
          method: "tools/call",
          params: { name: "tool_a", arguments: { n: 1 }, _meta: { "antigravity.google/conversation_id": "cv", progressToken: "cv:1" } },
        })}\n`,
      );
      child.stdin.write(
        `${JSON.stringify({
          jsonrpc: "2.0",
          id: 3,
          method: "tools/call",
          params: { name: "tool_a", arguments: { n: 2 }, _meta: { "antigravity.google/conversation_id": "cv", progressToken: "cv:2" } },
        })}\n`,
      );

      await new Promise((r) => setTimeout(r, 80));
      pendingA.resolve({ toolCallId: "c2", output: "second-first" });
      const res3 = await waitId(3);
      expect((res3.result as { content: Array<{ text: string }> }).content[0]?.text).toBe("second-first");

      pendingA.resolve({ toolCallId: "c1", output: "first-second" });
      const res2 = await waitId(2);
      expect((res2.result as { content: Array<{ text: string }> }).content[0]?.text).toBe("first-second");

      // Verify notifications/cancelled aborts an in-flight call without emitting a spurious error,
      // and subsequent calls on the same proxy continue working.
      pendingA.before({ toolCallId: "c3", toolName: "tool_a", args: { n: 3 }, conversationId: "cv", stepIdx: 3 });
      child.stdin.write(
        `${JSON.stringify({
          jsonrpc: "2.0",
          id: 4,
          method: "tools/call",
          params: { name: "tool_a", arguments: { n: 3 }, _meta: { "antigravity.google/conversation_id": "cv", progressToken: "cv:3" } },
        })}\n`,
      );
      await new Promise((r) => setTimeout(r, 40));
      child.stdin.write(
        `${JSON.stringify({ jsonrpc: "2.0", method: "notifications/cancelled", params: { requestId: 4 } })}\n`,
      );
      await new Promise((r) => setTimeout(r, 40));
      expect(responses.has(4)).toBe(false);
      expect(pendingA.size()).toBe(0);

      child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 5, method: "ping", params: {} })}\n`);
      const pingRes = await waitId(5);
      expect(pingRes.result).toEqual({});

      child.stdin.end();
      await new Promise<void>((resolve) => child.once("exit", () => resolve()));
    } finally {
      await serverA.stop();
      await serverB.stop();
    }
  });

  test("returns 400 Invalid Request on JSON null body without crashing or hanging", async () => {
    const pending = createPendingToolStore();
    const server = new McpToolServer({ pending });
    await server.start();
    try {
      const cfg = server.getMcpServerConfig();
      const authHeader = cfg.headers?.[0]?.value ?? "";

      const nullRes = await fetch(cfg.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: "null",
      });
      expect(nullRes.status).toBe(400);
      const nullBody = (await nullRes.json()) as { error?: { code?: number } };
      expect(nullBody.error?.code).toBe(-32600);

      // Server remains healthy for subsequent requests.
      const pingRes = await fetch(cfg.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: authHeader },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "ping" }),
      });
      expect(pingRes.status).toBe(200);
      expect(((await pingRes.json()) as { result?: unknown }).result).toEqual({});
    } finally {
      await server.stop();
    }
  });

  test("isolates tools/list per tool-set pool across direct HTTP and mcp-proxy.mjs", async () => {
    const workerTools = [
      { name: "read", description: "Read" },
      { name: "edit", description: "Edit" },
      { name: "write", description: "Write" },
    ];
    const coordTools = [{ name: "read", description: "Read" }];

    const workerKey = computeToolSetKey(workerTools);
    const workerKeyReordered = computeToolSetKey([...workerTools].reverse());
    const coordKey = computeToolSetKey(coordTools);
    expect(workerKey).toBe(workerKeyReordered);
    expect(workerKey).not.toBe(coordKey);
    expect(computeToolSetKey([])).toBe("");

    const pending = createPendingToolStore();
    const server = new McpToolServer({ pending });
    await server.start();
    try {
      server.setTools(workerKey, workerTools);
      // Subsequent read-only coordinator registration must NOT clobber worker pool's edit/write tools.
      server.setTools(coordKey, coordTools);

      const workerCfg = server.getMcpServerConfig(workerKey);
      const coordCfg = server.getMcpServerConfig(coordKey);
      expect(workerCfg.url).toContain(`?pool=${workerKey}`);
      expect(coordCfg.url).toContain(`?pool=${coordKey}`);
      const authHeader = workerCfg.headers?.[0]?.value ?? "";

      const listFor = async (url: string) => {
        const res = await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json", Authorization: authHeader },
          body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
        });
        expect(res.status).toBe(200);
        const body = (await res.json()) as { result: { tools: Array<{ name: string }> } };
        return body.result.tools.map((t) => t.name);
      };

      expect(await listFor(workerCfg.url)).toEqual(["read", "edit", "write"]);
      expect(await listFor(coordCfg.url)).toEqual(["read"]);

      // Verify mcp-proxy.mjs forwards ?pool= from OPENCODE_AGY_MCP_URL intact.
      const child = spawn(process.execPath, [resolveMcpProxyPath()], {
        env: { ...process.env, ...server.getEnv(workerKey) },
        stdio: ["pipe", "pipe", "pipe"],
      });
      const proxyRes = await new Promise<Record<string, unknown>>((resolve, reject) => {
        let buf = "";
        child.stdout.setEncoding("utf8");
        child.stdout.on("data", (chunk: string) => {
          buf += chunk;
          const idx = buf.indexOf("\n");
          if (idx !== -1) {
            resolve(JSON.parse(buf.slice(0, idx)) as Record<string, unknown>);
          }
        });
        child.on("error", reject);
        child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 7, method: "tools/list", params: {} })}\n`);
      });
      child.stdin.end();
      await new Promise<void>((resolve) => child.once("exit", () => resolve()));

      const proxyTools = (proxyRes.result as { tools: Array<{ name: string }> }).tools.map((t) => t.name);
      expect(proxyTools).toEqual(["read", "edit", "write"]);
    } finally {
      await server.stop();
    }
  });
});

describe("HookServer + client.mjs roundtrip & installHooksPlugin", () => {
  test("verifies strict protojson output for PreToolUse, PostToolUse, and PostInvocation", async () => {
    const dir = makeTempDir();
    const socketPath = join(dir, "hooks.sock");
    const pending = createPendingToolStore();
    const intercepted: string[] = [];
    pending.onToolCall((c) => intercepted.push(`${c.toolCallId}:${c.toolName}`));

    const server = new HookServer({
      socketPath,
      token: "secret-hook-token",
      pending,
      handlers: {
        onPreToolUse(input) {
          if (input.toolCall.name === "run_command") {
            return { decision: "deny", reason: "Blocked by policy" };
          }
          return { decision: "allow" };
        },
        onPostToolUse() {
          // Even if a handler returns extra unknown fields, HookServer must strip them for Go protojson!
          return {
            overwriteResult: "sanitized output",
            additional_context: "MUST_NOT_LEAK",
          } as unknown as { overwriteResult: string };
        },
      },
    });

    await server.start();
    try {
      const env = server.getEnv();

      // 1. PreToolUse for MCP tool -> registers in PendingToolStore and returns strict { decision: "allow" }
      const preMcp = await runHookClient(
        {
          hookEventName: "PreToolUse",
          conversationId: "conv-h1",
          stepIdx: 2,
          toolCall: {
            id: "tc-h1",
            name: `${MCP_TOOL_PREFIX}read_note`,
            args: { path: "a.md" },
          },
        },
        env,
      );
      expect(preMcp).toEqual({ decision: "allow" });
      expect(intercepted).toEqual(["tc-h1:read_note"]);

      // 2. PreToolUse for native tool -> routes to permission checker and always includes decision
      const preNativeDeny = await runHookClient(
        {
          hookEventName: "PreToolUse",
          conversationId: "conv-h1",
          stepIdx: 3,
          toolCall: { id: "tc-h2", name: "run_command", args: { cmd: "rm -rf /" } },
        },
        env,
      );
      expect(preNativeDeny).toEqual({ decision: "deny", reason: "Blocked by policy" });

      // 3. PostToolUse -> strict protojson: ONLY overwriteResult (NO unknown fields)
      const postTool = await runHookClient(
        {
          hookEventName: "PostToolUse",
          conversationId: "conv-h1",
          stepIdx: 3,
          toolCall: { id: "tc-h2", name: "view_file" },
        },
        env,
      );
      expect(Object.keys(postTool)).toEqual(["overwriteResult"]);
      expect(postTool).toEqual({ overwriteResult: "sanitized output" });

      // 4. PostInvocation -> emits injectSteps when reminder is queued, {} when empty
      server.enqueueReminder("conv-h1", "Use updated schema.");
      const postInv = await runHookClient(
        { hookEventName: "PostInvocation", conversationId: "conv-h1", stepIdx: 4 },
        env,
      );
      expect(postInv).toEqual({
        injectSteps: [{ systemMessage: { systemMessage: "Use updated schema." } }],
      });

      const postInvEmpty = await runHookClient(
        { hookEventName: "PostInvocation", conversationId: "conv-h1", stepIdx: 5 },
        env,
      );
      expect(postInvEmpty).toEqual({});
    } finally {
      await server.stop();
    }
  });

  test("client.mjs fails open only when OPENCODE_AGY_HOOK_SOCK is unset, and fails closed when configured bridge fails or times out", async () => {
    // Standalone agy (OPENCODE_AGY_HOOK_SOCK unset) -> fail open
    const unsetEnv = { OPENCODE_AGY_HOOK_SOCK: "" };
    expect(await runHookClient({ hookEventName: "PreToolUse" }, unsetEnv)).toEqual({ decision: "allow" });
    expect(await runHookClient({ hookEventName: "PostToolUse" }, unsetEnv)).toEqual({});

    // Configured bridge unreachable -> PreToolUse fails closed (deny), PostToolUse returns {}
    const missingEnv = { OPENCODE_AGY_HOOK_SOCK: join(makeTempDir(), "missing.sock") };
    const preUnreachable = await runHookClient({ hookEventName: "PreToolUse" }, missingEnv);
    expect(preUnreachable.decision).toBe("deny");
    expect(await runHookClient({ hookEventName: "PostToolUse" }, missingEnv)).toEqual({});

    // Configured bridge times out -> PreToolUse fails closed (deny)
    const dir = makeTempDir();
    const socketPath = join(dir, "slow-hooks.sock");
    const slowServer = new HookServer({
      socketPath,
      token: "tok",
      timeoutMs: 80,
      handlers: {
        async onPreToolUse() {
          await new Promise((r) => setTimeout(r, 400));
          return { decision: "allow" };
        },
      },
    });
    await slowServer.start();
    try {
      const preTimeout = await runHookClient(
        { hookEventName: "PreToolUse", toolCall: { id: "t1", name: "read_file" } },
        slowServer.getEnv(),
      );
      expect(preTimeout.decision).toBe("deny");
    } finally {
      await slowServer.stop();
    }
  });

  test("HookServer rejects invalid/missing tokens and denies PreToolUse when handler throws", async () => {
    const dir = makeTempDir();
    const socketPath = join(dir, "auth-hooks.sock");
    const server = new HookServer({
      socketPath,
      token: "expected-secret",
      handlers: {
        onPreToolUse() {
          throw new Error("boom");
        },
      },
    });
    await server.start();
    try {
      // Missing token
      const noToken = await runHookClient(
        { hookEventName: "PreToolUse", toolCall: { id: "t1", name: "run_command" } },
        { OPENCODE_AGY_HOOK_SOCK: socketPath, OPENCODE_AGY_HOOK_TOKEN: "" },
      );
      expect(noToken).toEqual({ decision: "deny", reason: "Missing hook token" });

      // Wrong token
      const badToken = await runHookClient(
        { hookEventName: "PreToolUse", toolCall: { id: "t2", name: "run_command" } },
        { OPENCODE_AGY_HOOK_SOCK: socketPath, OPENCODE_AGY_HOOK_TOKEN: "wrong-secret" },
      );
      expect(badToken).toEqual({ decision: "deny", reason: "Invalid hook token" });

      // Valid token but handler throws -> fail closed (deny)
      const threw = await runHookClient(
        { hookEventName: "PreToolUse", toolCall: { id: "t3", name: "run_command" } },
        server.getEnv(),
      );
      expect(threw.decision).toBe("deny");
      expect(String(threw.reason)).toContain("boom");
    } finally {
      await server.stop();
    }
  });

  test("client.mjs flushes >64 KB PostToolUse overwriteResult without truncation", async () => {
    const dir = makeTempDir();
    const socketPath = join(dir, "large-hooks.sock");
    const largeText = "x".repeat(128 * 1024);
    const server = new HookServer({
      socketPath,
      token: "large-tok",
      handlers: {
        onPostToolUse() {
          return { overwriteResult: largeText };
        },
      },
    });
    await server.start();
    try {
      const res = await runHookClient(
        { hookEventName: "PostToolUse", toolCall: { id: "t-lg", name: "read_file" } },
        server.getEnv(),
      );
      expect(res.overwriteResult).toBe(largeText);
    } finally {
      await server.stop();
    }
  });

  test("installHooksPlugin writes plugin.json and hooks.json in plugin root", async () => {
    const geminiHome = join(makeTempDir(), "gemini-home");
    const installed = await installHooksPlugin(geminiHome);

    expect(installed.pluginDir).toBe(join(geminiHome, "config", "plugins", HOOK_PLUGIN_NAME));
    expect(existsSync(installed.pluginJsonPath)).toBe(true);
    expect(existsSync(installed.hooksJsonPath)).toBe(true);

    const pluginJson = JSON.parse(readFileSync(installed.pluginJsonPath, "utf8")) as {
      name: string;
    };
    expect(pluginJson.name).toBe(HOOK_PLUGIN_NAME);

    const hooksJson = JSON.parse(readFileSync(installed.hooksJsonPath, "utf8")) as Record<
      string,
      Record<string, unknown>
    >;
    const pluginHooks = hooksJson[HOOK_PLUGIN_NAME];
    expect(pluginHooks?.PreToolUse).toEqual([
      expect.objectContaining({ matcher: NATIVE_PRE_TOOL_USE_MATCHER }),
    ]);
    expect(pluginHooks?.PostToolUse).toEqual([
      expect.objectContaining({ matcher: "read_file" }),
    ]);
    expect(pluginHooks?.PostInvocation).toBeDefined();
    expect(pluginHooks?.PreInvocation).toBeUndefined();
    expect(pluginHooks?.SessionStart).toBeUndefined();

    const mcpPath = installMcpConfig(geminiHome, { eagerTools: ["read", "shell"] });
    const mcpJson = JSON.parse(readFileSync(mcpPath, "utf8")) as {
      mcpServers: Record<string, { tools?: Record<string, { eager?: boolean }> }>;
    };
    expect(mcpJson.mcpServers["opencode-tools"]?.tools).toEqual({
      read: { eager: true },
      shell: { eager: true },
    });
  });

  test("installHooksPlugin POSIX single-quotes paths with spaces and $VAR", async () => {
    const geminiHome = join(makeTempDir(), "gemini-home");
    const installed = await installHooksPlugin(geminiHome, {
      nodeBinary: "/opt/my node/bin/node",
      clientPath: "/tmp/$HOME/it's/client.mjs",
    });
    const hooksJson = JSON.parse(readFileSync(installed.hooksJsonPath, "utf8")) as Record<
      string,
      { PostInvocation: Array<{ command: string }> }
    >;
    expect(hooksJson[HOOK_PLUGIN_NAME]?.PostInvocation[0]?.command).toBe(
      "'/opt/my node/bin/node' '/tmp/$HOME/it'\\''s/client.mjs'",
    );
  });

  test("media-only native read_file policy allows media + internal MCP schemas and denies code/text", () => {
    const geminiHome = "/tmp/isolated-agy";

    expect(extractReadFilePath({ Path: "/work/clip.mp4" })).toBe("/work/clip.mp4");
    expect(extractReadFilePath({ AbsolutePath: "/work/song.mp3" })).toBe("/work/song.mp3");
    expect(extractReadFilePath({ file_path: "/work/doc.pdf" })).toBe("/work/doc.pdf");
    expect(extractReadFilePath({})).toBeUndefined();

    // Media & Office/spreadsheet files allowed (case-insensitive)
    for (const p of [
      "/work/video.mp4",
      "/work/VIDEO.MOV",
      "/work/audio.wav",
      "/work/voice.m4a",
      "/work/spec.pdf",
      "/work/report.docx",
      "/work/budget.XLSX",
      "/work/slides.pptx",
      "/work/shot.png",
      "/work/photo.WEBP",
    ]) {
      expect(isNativeReadFileAllowed(p, geminiHome)).toBe(true);
      expect(isInternalMcpSchemaPath(p, geminiHome)).toBe(false);
    }

    // Internal opencode-tools MCP schema files allowed (no traversal escape)
    const schemaFile = join(geminiHome, "antigravity-cli", "mcp", "opencode-tools", "shell.json");
    expect(isInternalMcpSchemaPath(schemaFile, geminiHome)).toBe(true);
    expect(isNativeReadFileAllowed(schemaFile, geminiHome)).toBe(true);

    const traversal = join(
      geminiHome,
      "antigravity-cli",
      "mcp",
      "opencode-tools",
      "..",
      "..",
      "..",
      "secret.json",
    );
    expect(isInternalMcpSchemaPath(traversal, geminiHome)).toBe(false);
    expect(isNativeReadFileAllowed(traversal, geminiHome)).toBe(false);

    // Internal spilled step output files allowed (no traversal escape or transcript access)
    const stepOutput = join(
      geminiHome,
      "antigravity-cli",
      "brain",
      "conv-123",
      ".system_generated",
      "steps",
      "42",
      "output.txt",
    );
    expect(isInternalStepOutputPath(stepOutput, geminiHome)).toBe(true);
    expect(isNativeReadFileAllowed(stepOutput, geminiHome)).toBe(true);

    const transcriptFile = join(
      geminiHome,
      "antigravity-cli",
      "brain",
      "conv-123",
      ".system_generated",
      "logs",
      "transcript.jsonl",
    );
    expect(isInternalStepOutputPath(transcriptFile, geminiHome)).toBe(false);
    expect(isNativeReadFileAllowed(transcriptFile, geminiHome)).toBe(false);

    const stepTraversal = join(
      geminiHome,
      "antigravity-cli",
      "brain",
      "conv-123",
      ".system_generated",
      "steps",
      "..",
      "logs",
      "transcript.jsonl",
    );
    expect(isInternalStepOutputPath(stepTraversal, geminiHome)).toBe(false);

    // Text, code, config, SVG, and directories denied for direct native read (bridged via OpenCode read)
    for (const p of [
      "/work/src/index.ts",
      "/work/package.json",
      "/work/README.md",
      "/work/icon.svg",
      "/work/.env",
      "/work/src",
    ]) {
      expect(isNativeReadFileAllowed(p, geminiHome)).toBe(false);
    }

    // Argument mapping read_file -> OpenCode read
    expect(mapReadFileArgsToOpencodeRead("/work/a.ts", { Path: "/work/a.ts" })).toEqual({
      path: "/work/a.ts",
    });
    expect(
      mapReadFileArgsToOpencodeRead("/work/a.ts", { Path: "/work/a.ts", StartLine: 10, EndLine: 25 }),
    ).toEqual({
      path: "/work/a.ts",
      offset: 10,
      limit: 16,
    });
    expect(formatBridgedToolOutput("plain")).toBe("plain");
    expect(formatBridgedToolOutput([{ type: "text", text: "line 1" }])).toBe("line 1");
  });
});
