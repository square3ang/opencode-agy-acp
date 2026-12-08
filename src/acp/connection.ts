import { spawn, type ChildProcess } from "node:child_process";
import type { Readable, Writable } from "node:stream";
import { StringDecoder } from "node:string_decoder";
import type { AcpMcpServerConfig } from "../types.js";
import { AcpRpcError } from "../language-model/errors.js";
import pkg from "../../package.json";

export interface JsonRpcRequest {
  jsonrpc: "2.0";
  id: number | string;
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcNotification {
  jsonrpc: "2.0";
  method: string;
  params?: Record<string, unknown>;
}

export interface JsonRpcResponse {
  jsonrpc: "2.0";
  id: number | string;
  result?: unknown;
  error?: {
    code: number;
    message: string;
    data?: unknown;
  };
}

export interface AcpInitializeParams {
  protocolVersion: number;
  clientInfo?: { name: string; title?: string; version: string };
  clientCapabilities?: Record<string, unknown>;
}

export interface AcpAgentCapabilities {
  loadSession?: boolean;
  sessionCapabilities?: {
    resume?: Record<string, unknown> | boolean;
    close?: Record<string, unknown> | boolean;
    load?: Record<string, unknown> | boolean;
    list?: Record<string, unknown> | boolean;
    fork?: Record<string, unknown> | boolean;
    additionalDirectories?: Record<string, unknown> | boolean;
  };
  _meta?: {
    antigravity?: {
      systemPrompt?: {
        append?: boolean;
      };
      [key: string]: unknown;
    };
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface AcpInitializeResult {
  protocolVersion?: number;
  agentInfo?: { name?: string; version?: string };
  agentCapabilities?: AcpAgentCapabilities;
  authMethods?: Array<Record<string, unknown>>;
  [key: string]: unknown;
}

export interface AcpSessionNewParams {
  cwd: string;
  mcpServers?: AcpMcpServerConfig[];
  model?: string;
  _meta?: Record<string, unknown>;
}

export interface AcpSessionNewResult {
  sessionId: string;
  models?: unknown;
  modes?: unknown;
  configOptions?: unknown;
  [key: string]: unknown;
}

export interface AcpSessionLoadParams {
  sessionId: string;
  cwd: string;
  mcpServers?: AcpMcpServerConfig[];
  _meta?: Record<string, unknown>;
}

export interface AcpSessionForkParams {
  sessionId: string;
  cwd: string;
  mcpServers?: AcpMcpServerConfig[];
  _meta?: Record<string, unknown>;
}

export interface AcpPromptContent {
  type: "text" | "image" | "resource";
  text?: string;
  data?: string;
  mimeType?: string;
  uri?: string;
}

export interface AcpSessionPromptParams {
  sessionId: string;
  prompt: AcpPromptContent[];
  _meta?: Record<string, unknown>;
}

export interface AcpRawUsage {
  inputTokens?: number;
  outputTokens?: number;
  cachedReadTokens?: number;
  cachedWriteTokens?: number;
  thoughtTokens?: number;
  totalTokens?: number;
}

export interface AcpSessionPromptResult {
  stopReason?: string;
  usage?: AcpRawUsage;
  [key: string]: unknown;
}

export interface AcpPermissionOption {
  optionId: string;
  name?: string;
  kind?: string;
}

export interface AcpPermissionRequestParams {
  sessionId: string;
  toolCall?: {
    toolCallId?: string;
    title?: string;
    name?: string;
    kind?: string;
    rawInput?: Record<string, unknown>;
  };
  options?: AcpPermissionOption[];
  [key: string]: unknown;
}

export interface AcpPermissionResponse {
  outcome:
    | { outcome: "selected"; optionId: string }
    | { outcome: "cancelled" };
}

export interface AcpSessionUpdatePayload {
  sessionUpdate?: string;
  type?: string;
  content?: { type?: string; text?: string } | string;
  text?: string;
  toolCallId?: string;
  name?: string;
  title?: string;
  args?: Record<string, unknown>;
  rawInput?: Record<string, unknown>;
  status?: string;
  rawOutput?: unknown;
  isError?: boolean;
  currentModeId?: string;
  availableCommands?: unknown[];
  used?: number;
  size?: number;
  cost?: { amount?: number; currency?: string };
  [key: string]: unknown;
}

export interface AcpSessionUpdateParams {
  sessionId: string;
  update: AcpSessionUpdatePayload;
}

export interface ChildProcessLike {
  stdin: Writable | null;
  stdout: Readable | null;
  stderr: Readable | null;
  pid?: number;
  killed?: boolean;
  exitCode?: number | null;
  kill(signal?: NodeJS.Signals | number): boolean;
  on(event: "exit", listener: (code: number | null, signal: NodeJS.Signals | null) => void): this;
  on(event: "error", listener: (err: Error) => void): this;
}

export type AcpSpawnFn = (
  command: string,
  args: string[],
  options: { cwd: string; env: Record<string, string | undefined>; stdio: ["pipe", "pipe", "pipe"] },
) => ChildProcessLike;

export interface AcpConnectionOptions {
  cwd: string;
  geminiHome: string;
  agyBinary?: string;
  agent?: string;
  autoCompactOverride?: string;
  includeDefaultCustomizations?: boolean;
  extraEnv?: Record<string, string>;
  debug?: boolean;
  requestTimeoutMs?: number;
  onLog?: (message: string) => void;
  onPermissionRequest?: (
    params: AcpPermissionRequestParams,
  ) => Promise<AcpPermissionResponse> | AcpPermissionResponse;
  spawnProcess?: AcpSpawnFn;
}

interface PendingRpc {
  method: string;
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
  timer?: ReturnType<typeof setTimeout>;
}

export class AcpConnection {
  private readonly opts: AcpConnectionOptions;
  private proc: ChildProcessLike | null = null;
  private nextId = 1;
  private stdoutBuf = "";
  private stdoutDecoder = new StringDecoder("utf8");
  private readonly pending = new Map<number | string, PendingRpc>();
  private readonly updateListeners = new Set<(params: AcpSessionUpdateParams) => void>();
  private agentCapabilities?: AcpAgentCapabilities;
  private closed = false;

  constructor(options: AcpConnectionOptions) {
    this.opts = options;
  }

  isAlive(): boolean {
    return this.proc !== null && !this.closed && this.proc.exitCode === null && !this.proc.killed;
  }

  async start(): Promise<void> {
    if (this.proc) return;
    this.closed = false;
    this.stdoutBuf = "";
    this.stdoutDecoder = new StringDecoder("utf8");

    const binary = this.opts.agyBinary ?? "agy";
    // Native agy tools are disabled (tools: []); OpenCode enforces all tool permissions.
    const args = ["acp", "--dangerously-skip-permissions"];
    if (this.opts.geminiHome) {
      args.push("--gemini-dir", this.opts.geminiHome);
    }
    if (this.opts.agent) {
      args.push("--agent", this.opts.agent);
    }
    if (this.opts.includeDefaultCustomizations === false) {
      args.push("--include-default-customizations=false");
    }

    const env = buildAgyEnv(this.opts);
    const spawner: AcpSpawnFn =
      this.opts.spawnProcess ??
      ((cmd, spawnArgs, spawnOpts) =>
        spawn(cmd, spawnArgs, {
          cwd: spawnOpts.cwd,
          env: spawnOpts.env,
          stdio: spawnOpts.stdio,
        }) as ChildProcess);

    this.log(`spawning ${binary} ${args.join(" ")} (cwd=${this.opts.cwd}, GEMINI_HOME=${this.opts.geminiHome})`);
    const proc = spawner(binary, args, {
      cwd: this.opts.cwd,
      env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    this.proc = proc;

    proc.stdin?.on("error", (err) => {
      this.log(`stdin error: ${err.message}`);
    });

    proc.stdout?.on("data", (chunk: Buffer | string) => {
      const text = typeof chunk === "string" ? chunk : this.stdoutDecoder.write(chunk);
      if (text) this.onStdoutData(text);
    });

    proc.stdout?.on("end", () => {
      const tail = this.stdoutDecoder.end();
      if (tail) this.onStdoutData(tail);
    });

    proc.stderr?.on("data", (chunk: Buffer | string) => {
      const text = (typeof chunk === "string" ? chunk : chunk.toString("utf8")).trim();
      if (text) this.log(`[stderr] ${text}`);
    });

    proc.on("error", (err) => {
      this.log(`process error: ${err.message}`);
      this.closed = true;
      this.proc = null;
      this.failAllPending(err);
    });

    proc.on("exit", (code, signal) => {
      this.log(`process exited (code=${String(code)}, signal=${String(signal)})`);
      this.closed = true;
      this.proc = null;
      this.failAllPending(new Error(`agy acp exited unexpectedly (code=${String(code)}, signal=${String(signal)})`));
    });
  }

  async initialize(params?: Partial<AcpInitializeParams>): Promise<AcpInitializeResult> {
    await this.start();
    const result = await this.request<AcpInitializeResult>("initialize", {
      protocolVersion: params?.protocolVersion ?? 1,
      clientInfo: params?.clientInfo ?? {
        name: "agy-acp-opencode-provider",
        title: "Antigravity running with ACP in OpenCode with custom agent feature",
        version: pkg.version,
      },
      clientCapabilities: params?.clientCapabilities ?? {},
    });
    this.agentCapabilities = result.agentCapabilities;
    return result;
  }

  supportsSessionFork(): boolean {
    return Boolean(this.agentCapabilities?.sessionCapabilities?.fork);
  }

  supportsSystemPromptAppend(): boolean {
    return Boolean(this.agentCapabilities?._meta?.antigravity?.systemPrompt?.append);
  }

  async sessionNew(params: AcpSessionNewParams): Promise<AcpSessionNewResult> {
    return this.request<AcpSessionNewResult>("session/new", {
      cwd: params.cwd,
      mcpServers: params.mcpServers ?? [],
      ...(params.model ? { model: params.model } : {}),
      ...(params._meta ? { _meta: params._meta } : {}),
    });
  }

  async sessionLoad(params: AcpSessionLoadParams): Promise<unknown> {
    return this.request("session/load", {
      sessionId: params.sessionId,
      cwd: params.cwd,
      mcpServers: params.mcpServers ?? [],
      ...(params._meta ? { _meta: params._meta } : {}),
    });
  }

  async sessionFork(params: AcpSessionForkParams): Promise<AcpSessionNewResult> {
    return this.request<AcpSessionNewResult>("session/fork", {
      sessionId: params.sessionId,
      cwd: params.cwd,
      mcpServers: params.mcpServers ?? [],
      ...(params._meta ? { _meta: params._meta } : {}),
    });
  }

  async sessionPrompt(params: AcpSessionPromptParams): Promise<AcpSessionPromptResult> {
    return this.request<AcpSessionPromptResult>("session/prompt", {
      sessionId: params.sessionId,
      prompt: params.prompt,
      ...(params._meta ? { _meta: params._meta } : {}),
    });
  }

  async sessionCancel(sessionId: string): Promise<void> {
    this.notify("session/cancel", { sessionId });
  }

  async sessionSetConfigOption(
    sessionId: string,
    configId: string,
    value: string,
  ): Promise<unknown> {
    return this.request("session/set_config_option", { sessionId, configId, value });
  }

  onSessionUpdate(listener: (params: AcpSessionUpdateParams) => void): () => void {
    this.updateListeners.add(listener);
    return () => {
      this.updateListeners.delete(listener);
    };
  }

  request<T = unknown>(method: string, params?: Record<string, unknown>): Promise<T> {
    if (!this.proc || !this.proc.stdin || this.closed) {
      return Promise.reject(new Error(`ACP connection is not running (method=${method})`));
    }

    const id = this.nextId++;
    const payload: JsonRpcRequest = {
      jsonrpc: "2.0",
      id,
      method,
      ...(params !== undefined ? { params } : {}),
    };

    return new Promise<T>((resolve, reject) => {
      const entry: PendingRpc = {
        method,
        resolve: resolve as (v: unknown) => void,
        reject,
      };
      if (this.opts.requestTimeoutMs && this.opts.requestTimeoutMs > 0 && method !== "session/prompt") {
        entry.timer = setTimeout(() => {
          this.pending.delete(id);
          reject(new Error(`ACP request timed out after ${this.opts.requestTimeoutMs}ms: ${method}`));
        }, this.opts.requestTimeoutMs);
        entry.timer.unref?.();
      }
      this.pending.set(id, entry);
      try {
        this.writeMessage(payload);
      } catch (err) {
        this.pending.delete(id);
        if (entry.timer) clearTimeout(entry.timer);
        reject(err);
      }
    });
  }

  notify(method: string, params?: Record<string, unknown>): void {
    if (!this.proc || !this.proc.stdin || this.closed) return;
    const payload: JsonRpcNotification = {
      jsonrpc: "2.0",
      method,
      ...(params !== undefined ? { params } : {}),
    };
    this.writeMessage(payload);
  }

  async close(): Promise<void> {
    if (this.closed && !this.proc) return;
    this.closed = true;
    const proc = this.proc;
    this.proc = null;
    this.failAllPending(new Error("ACP connection closed"));

    if (!proc) return;

    await new Promise<void>((resolve) => {
      let settled = false;
      const done = () => {
        if (settled) return;
        settled = true;
        clearTimeout(termTimer);
        clearTimeout(killTimer);
        resolve();
      };

      proc.on("exit", done);
      try {
        proc.stdin?.end();
      } catch {
        // ignore stdin close errors
      }

      const termTimer = setTimeout(() => {
        try {
          proc.kill("SIGTERM");
        } catch {
          done();
        }
      }, 250);
      termTimer.unref?.();

      const killTimer = setTimeout(() => {
        try {
          proc.kill("SIGKILL");
        } catch {
          // ignore
        }
        done();
      }, 1500);
      killTimer.unref?.();

      if (proc.exitCode !== null || proc.killed) {
        done();
      }
    });
  }

  private writeMessage(msg: JsonRpcRequest | JsonRpcNotification | JsonRpcResponse): void {
    const line = JSON.stringify(msg);
    this.log(`--> ${line}`);
    this.proc?.stdin?.write(`${line}\n`);
  }

  private onStdoutData(chunk: string): void {
    this.stdoutBuf += chunk;
    let start = 0;
    let newlineIdx = this.stdoutBuf.indexOf("\n", start);
    while (newlineIdx !== -1) {
      const line = this.stdoutBuf.slice(start, newlineIdx).trim();
      start = newlineIdx + 1;
      if (line) {
        this.handleLine(line);
      }
      newlineIdx = this.stdoutBuf.indexOf("\n", start);
    }
    if (start > 0) {
      this.stdoutBuf = this.stdoutBuf.slice(start);
    }
  }

  private handleLine(line: string): void {
    this.log(`<-- ${line}`);
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch {
      this.log(`ignoring non-JSON stdout line: ${line}`);
      return;
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return;
    }
    const msg = parsed as Record<string, unknown>;

    const hasId = msg["id"] !== undefined && msg["id"] !== null;
    const method = typeof msg["method"] === "string" ? msg["method"] : undefined;

    if (method && hasId) {
      void this.handleServerRequest(msg["id"] as number | string, method, msg["params"] as Record<string, unknown> | undefined);
      return;
    }

    if (method && !hasId) {
      this.handleNotification(method, msg["params"] as Record<string, unknown> | undefined);
      return;
    }

    if (hasId) {
      this.handleResponse(msg as unknown as JsonRpcResponse);
    }
  }

  private handleResponse(res: JsonRpcResponse): void {
    const entry = this.pending.get(res.id);
    if (!entry) return;
    this.pending.delete(res.id);
    if (entry.timer) clearTimeout(entry.timer);

    if (res.error) {
      entry.reject(
        new AcpRpcError(res.error.message, res.error.code, res.error.data, entry.method),
      );
    } else {
      entry.resolve(res.result);
    }
  }

  private handleNotification(method: string, params?: Record<string, unknown>): void {
    if (method === "session/update" && params) {
      const updateParams = params as unknown as AcpSessionUpdateParams;
      for (const listener of this.updateListeners) {
        try {
          listener(updateParams);
        } catch (err) {
          this.log(`session/update listener error: ${err instanceof Error ? err.message : String(err)}`);
        }
      }
    }
  }

  private async handleServerRequest(
    id: number | string,
    method: string,
    params?: Record<string, unknown>,
  ): Promise<void> {
    if (method === "session/request_permission") {
      const reqParams = (params ?? {}) as AcpPermissionRequestParams;
      try {
        let result: AcpPermissionResponse;
        if (this.opts.onPermissionRequest) {
          result = await this.opts.onPermissionRequest(reqParams);
        } else {
          const allowOption =
            reqParams.options?.find((o) => o.kind?.includes("allow")) ?? reqParams.options?.[0];
          result = allowOption
            ? { outcome: { outcome: "selected", optionId: allowOption.optionId } }
            : { outcome: { outcome: "cancelled" } };
        }
        this.writeMessage({ jsonrpc: "2.0", id, result });
      } catch (err) {
        this.writeMessage({
          jsonrpc: "2.0",
          id,
          error: {
            code: -32000,
            message: err instanceof Error ? err.message : String(err),
          },
        });
      }
      return;
    }

    this.writeMessage({
      jsonrpc: "2.0",
      id,
      error: { code: -32601, message: `Method not found: ${method}` },
    });
  }

  private failAllPending(error: Error): void {
    for (const [id, entry] of this.pending) {
      if (entry.timer) clearTimeout(entry.timer);
      entry.reject(error);
      this.pending.delete(id);
    }
  }

  private log(message: string): void {
    if (!this.opts.debug && !this.opts.onLog) return;
    if (this.opts.onLog) {
      this.opts.onLog(message);
    } else if (this.opts.debug) {
      console.error(`[agy-acp] ${message}`);
    }
  }
}

export function buildAgyEnv(opts: Pick<AcpConnectionOptions, "geminiHome" | "autoCompactOverride" | "extraEnv">): Record<string, string | undefined> {
  const env: Record<string, string | undefined> = { ...process.env };
  delete env["SSH_CONNECTION"];
  delete env["SSH_CLIENT"];
  delete env["SSH_TTY"];
  env["GEMINI_HOME"] = opts.geminiHome;
  env["AGY_CLI_AUTO_COMPACT_OVERRIDE"] = opts.autoCompactOverride ?? "95%";
  if (opts.extraEnv) {
    for (const [k, v] of Object.entries(opts.extraEnv)) {
      env[k] = v;
    }
  }
  return env;
}

