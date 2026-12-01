import { afterEach, describe, expect, test } from "bun:test";
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  DefaultPendingToolStore,
  MCP_TOOL_PREFIX,
  McpToolServer,
  createPendingToolStore,
  hashArgs,
  parseStepIdxFromProgressToken,
} from "../src/tools/index.js";
import {
  HOOK_PLUGIN_NAME,
  HookServer,
  installHooksPlugin,
  resolveHookClientPath,
} from "../src/hooks/index.js";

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

  test("client.mjs fails safe when socket is unreachable", async () => {
    const missingEnv = { OPENCODE_AGY_HOOK_SOCK: join(makeTempDir(), "missing.sock") };

    const pre = await runHookClient({ hookEventName: "PreToolUse" }, missingEnv);
    expect(pre).toEqual({ decision: "allow" });

    const post = await runHookClient({ hookEventName: "PostToolUse" }, missingEnv);
    expect(post).toEqual({});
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
    expect(pluginHooks?.PreToolUse).toBeDefined();
    expect(pluginHooks?.PostToolUse).toBeDefined();
    expect(pluginHooks?.PostInvocation).toBeDefined();
  });
});
