import { createHash, randomBytes, timingSafeEqual } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import {
  createServer,
  type IncomingMessage,
  type Server,
  type ServerResponse,
} from "node:http";
import type { AddressInfo } from "node:net";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type {
  AcpMcpServerConfig,
  PendingToolResult,
  PendingToolStore,
} from "../types.js";
import type { WaitForResultKey } from "./pending.js";

export const MCP_SERVER_NAME = "opencode-tools";
export const MCP_TOOL_PREFIX = `mcp_${MCP_SERVER_NAME}_`;

export interface McpToolAnnotations {
  title?: string;
  readOnlyHint?: boolean;
  destructiveHint?: boolean;
  idempotentHint?: boolean;
  openWorldHint?: boolean;
}

export interface McpToolDefinition {
  name: string;
  description?: string;
  inputSchema?: Record<string, unknown>;
  annotations?: McpToolAnnotations;
}

export interface McpToolServerOptions {
  pending: PendingToolStore;
  serverName?: string;
  version?: string;
  token?: string;
  debug?: boolean;
}

interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
}

interface PendingStoreWithFallback extends PendingToolStore {
  waitForResult(
    key: WaitForResultKey,
    signal?: AbortSignal,
  ): Promise<PendingToolResult>;
}

export function resolveMcpProxyPath(): string {
  return fileURLToPath(new URL("./mcp-proxy.mjs", import.meta.url));
}

export const DEFAULT_EAGER_MCP_TOOLS = [
  "read",
  "edit",
  "write",
  "patch",
  "shell",
  "grep",
  "glob",
  "todo",
  "question",
  "subagent",
  "skill",
  "webfetch",
  "websearch",
  "execute",
] as const;

export interface InstallMcpConfigOptions {
  proxyPath?: string;
  nodeBinary?: string;
  serverName?: string;
  /** Tool names marked eager so agy exposes full JSON schemas instead of lazy call_mcp_tool. */
  eagerTools?: readonly string[];
}

/**
 * Installs a static `<geminiHome>/config/mcp_config.json` that launches `mcp-proxy.mjs`.
 * The proxy routes each `agy acp` process to its spawning plugin instance via
 * `OPENCODE_AGY_MCP_URL` / `OPENCODE_AGY_MCP_TOKEN`, preventing multi-workspace or
 * multi-process port clobbering and avoiding Go's 60s HTTP ResponseHeaderTimeout.
 */
export function installMcpConfig(
  geminiHome: string,
  options: InstallMcpConfigOptions = {},
): string {
  const proxyPath = options.proxyPath ?? resolveMcpProxyPath();
  const nodeBinary = options.nodeBinary ?? "node";
  const serverName = options.serverName ?? MCP_SERVER_NAME;
  const configPath = join(geminiHome, "config", "mcp_config.json");
  const eagerList = options.eagerTools ?? DEFAULT_EAGER_MCP_TOOLS;
  const toolsConfig: Record<string, { eager: true }> = {};
  for (const name of [...new Set(eagerList)].sort()) {
    if (name.trim()) toolsConfig[name] = { eager: true };
  }
  const serverEntry: Record<string, unknown> = {
    command: nodeBinary,
    args: [proxyPath],
  };
  if (Object.keys(toolsConfig).length > 0) {
    serverEntry.tools = toolsConfig;
  }
  const nextContent =
    JSON.stringify(
      {
        mcpServers: {
          [serverName]: serverEntry,
        },
      },
      null,
      2,
    ) + "\n";

  if (existsSync(configPath)) {
    try {
      if (readFileSync(configPath, "utf8") === nextContent) {
        return configPath;
      }
    } catch {
      // rewrite below
    }
  }

  mkdirSync(dirname(configPath), { recursive: true });
  const tmpPath = `${configPath}.tmp.${process.pid}.${randomBytes(4).toString("hex")}`;
  writeFileSync(tmpPath, nextContent, "utf8");
  renameSync(tmpPath, configPath);
  return configPath;
}

export function parseMcpToolName(
  name: string,
  serverName = MCP_SERVER_NAME,
): string | null {
  const prefix = `mcp_${serverName}_`;
  return name.startsWith(prefix) ? name.slice(prefix.length) : null;
}

export function parseStepIdxFromProgressToken(
  token: unknown,
): number | undefined {
  if (typeof token === "number" && Number.isInteger(token) && token >= 0) {
    return token;
  }
  if (typeof token !== "string") return undefined;
  const match = /:(\d+)$/.exec(token);
  if (!match || match[1] === undefined) return undefined;
  const parsed = Number.parseInt(match[1], 10);
  return Number.isNaN(parsed) ? undefined : parsed;
}

export function computeToolSetKey(tools: readonly { name: string }[]): string {
  const names = [...new Set(tools.map((t) => t.name.trim()).filter(Boolean))].sort();
  if (names.length === 0) return "";
  return createHash("sha256").update(names.join("\0")).digest("hex").slice(0, 16);
}

const MAX_TOOL_POOLS = 64;

export class McpToolServer {
  private readonly pending: PendingStoreWithFallback;
  private readonly serverName: string;
  private readonly version: string;
  private readonly token: string;
  private readonly debug: boolean;
  private readonly toolsByPool = new Map<string, McpToolDefinition[]>();
  private fallbackTools: McpToolDefinition[] = [];
  private server: Server | null = null;
  private port: number | null = null;

  constructor(options: McpToolServerOptions) {
    this.pending = options.pending as PendingStoreWithFallback;
    this.serverName = options.serverName ?? MCP_SERVER_NAME;
    this.version = options.version ?? "0.1.0";
    this.token = options.token ?? randomBytes(24).toString("hex");
    this.debug = options.debug ?? false;
  }

  setTools(poolKey: string, tools: McpToolDefinition[]): void {
    const key = poolKey.trim();
    if (key) {
      this.toolsByPool.delete(key);
      this.toolsByPool.set(key, tools);
      if (this.toolsByPool.size > MAX_TOOL_POOLS) {
        const oldest = this.toolsByPool.keys().next().value;
        if (oldest !== undefined) this.toolsByPool.delete(oldest);
      }
    }
    this.fallbackTools = tools;
  }

  getTools(poolKey?: string): McpToolDefinition[] {
    const key = poolKey?.trim();
    if (key) {
      const scoped = this.toolsByPool.get(key);
      if (scoped !== undefined) return scoped;
    }
    return this.fallbackTools;
  }

  clearTools(poolKey?: string): void {
    const key = poolKey?.trim();
    if (key) {
      this.toolsByPool.delete(key);
      return;
    }
    this.toolsByPool.clear();
    this.fallbackTools = [];
  }

  async start(): Promise<void> {
    if (this.server) return;
    const server = createServer((req, res) => {
      this.handleRequest(req, res).catch((err) => {
        if (this.debug) {
          console.error(
            `[mcp-tools] unhandled error: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        if (!res.headersSent && !res.writableEnded) {
          this.writeJson(res, 500, {
            jsonrpc: "2.0",
            id: null,
            error: { code: -32603, message: "Internal error" },
          });
        } else if (!res.writableEnded) {
          res.end();
        }
      });
    });
    // Long-running OpenCode tools or permission prompts must not hit Node/Bun HTTP timeouts.
    server.requestTimeout = 0;
    server.headersTimeout = 0;
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => {
        server.off("error", reject);
        resolve();
      });
    });
    const addr = server.address() as AddressInfo | null;
    if (!addr || typeof addr === "string") {
      server.close();
      throw new Error("Failed to bind MCP HTTP server");
    }
    this.server = server;
    this.port = addr.port;
  }

  async stop(): Promise<void> {
    const server = this.server;
    if (!server) return;
    this.server = null;
    this.port = null;
    const closePromise = new Promise<void>((resolve) => {
      server.close(() => resolve());
    });
    server.closeAllConnections?.();
    await closePromise;
  }

  getUrl(poolKey?: string): string {
    if (this.port === null) {
      throw new Error("McpToolServer is not started");
    }
    const base = `http://127.0.0.1:${this.port}/mcp`;
    const key = poolKey?.trim();
    return key ? `${base}?pool=${encodeURIComponent(key)}` : base;
  }

  getEnv(poolKey?: string): Record<string, string> {
    return {
      OPENCODE_AGY_MCP_URL: this.getUrl(poolKey),
      OPENCODE_AGY_MCP_TOKEN: this.token,
    };
  }

  getMcpServerConfig(poolKey?: string): AcpMcpServerConfig {
    return {
      type: "http",
      name: this.serverName,
      url: this.getUrl(poolKey),
      headers: [{ name: "Authorization", value: `Bearer ${this.token}` }],
    };
  }

  private isAuthorized(req: IncomingMessage): boolean {
    const header = req.headers.authorization;
    if (typeof header !== "string") return false;
    const expected = `Bearer ${this.token}`;
    const a = Buffer.from(header);
    const b = Buffer.from(expected);
    if (a.length !== b.length) return false;
    return timingSafeEqual(a, b);
  }

  private async handleRequest(
    req: IncomingMessage,
    res: ServerResponse,
  ): Promise<void> {
    if (!this.isAuthorized(req)) {
      this.writeJson(res, 401, { error: "Unauthorized" });
      return;
    }

    if (req.method !== "POST") {
      this.writeJson(res, 405, { error: "Method Not Allowed" });
      return;
    }

    let bodyText: string;
    try {
      bodyText = await readBody(req);
    } catch {
      this.writeJson(res, 400, {
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: "Failed to read request body" },
      });
      return;
    }

    let rawMsg: unknown;
    try {
      rawMsg = JSON.parse(bodyText);
    } catch {
      this.writeJson(res, 400, {
        jsonrpc: "2.0",
        id: null,
        error: { code: -32700, message: "Parse error" },
      });
      return;
    }

    if (!isRecord(rawMsg) || typeof rawMsg.method !== "string") {
      const reqId =
        isRecord(rawMsg) &&
        (typeof rawMsg.id === "string" || typeof rawMsg.id === "number")
          ? rawMsg.id
          : null;
      this.writeJson(res, 400, {
        jsonrpc: "2.0",
        id: reqId,
        error: { code: -32600, message: "Invalid Request" },
      });
      return;
    }

    const id =
      typeof rawMsg.id === "string" || typeof rawMsg.id === "number" || rawMsg.id === null
        ? rawMsg.id
        : undefined;
    const method = rawMsg.method;
    const params = isRecord(rawMsg.params) ? rawMsg.params : undefined;

    if (this.debug) {
      console.error(`[mcp-tools] ${method} id=${String(id ?? "notif")}`);
    }

    switch (method) {
      case "server/discover": {
        this.writeJson(res, 200, {
          jsonrpc: "2.0",
          id: id ?? null,
          result: {
            name: this.serverName,
            version: this.version,
            capabilities: { tools: { listChanged: true } },
          },
        });
        return;
      }

      case "initialize": {
        const protocolVersion =
          typeof params?.protocolVersion === "string"
            ? params.protocolVersion
            : "2024-11-05";
        this.writeJson(res, 200, {
          jsonrpc: "2.0",
          id: id ?? null,
          result: {
            protocolVersion,
            capabilities: { tools: { listChanged: true } },
            serverInfo: { name: this.serverName, version: this.version },
          },
        });
        return;
      }

      case "notifications/initialized":
      case "notifications/roots/list_changed": {
        if (id === undefined) {
          res.writeHead(202);
          res.end();
        } else {
          this.writeJson(res, 200, { jsonrpc: "2.0", id, result: {} });
        }
        return;
      }

      case "ping": {
        this.writeJson(res, 200, { jsonrpc: "2.0", id: id ?? null, result: {} });
        return;
      }

      case "tools/list": {
        const poolKey = extractPoolParam(req.url);
        const meta = extractMeta(params);
        const conversationId =
          typeof meta?.["antigravity.google/conversation_id"] === "string"
            ? meta["antigravity.google/conversation_id"]
            : undefined;
        const tools = this.getTools(poolKey ?? conversationId).map((tool) => ({
          name: tool.name,
          description: tool.description ?? "",
          inputSchema: tool.inputSchema ?? { type: "object", properties: {} },
          annotations: {
            readOnlyHint: false,
            ...tool.annotations,
          },
        }));
        this.writeJson(res, 200, {
          jsonrpc: "2.0",
          id: id ?? null,
          result: { tools },
        });
        return;
      }

      case "tools/call": {
        await this.handleToolsCall(req, res, id ?? null, params ?? {});
        return;
      }

      default: {
        if (id === undefined && method.startsWith("notifications/")) {
          res.writeHead(202);
          res.end();
          return;
        }
        this.writeJson(res, 200, {
          jsonrpc: "2.0",
          id: id ?? null,
          error: { code: -32601, message: `Method not found: ${method}` },
        });
      }
    }
  }

  private async handleToolsCall(
    req: IncomingMessage,
    res: ServerResponse,
    id: string | number | null,
    params: Record<string, unknown>,
  ): Promise<void> {
    const toolName = typeof params.name === "string" ? params.name : "";
    const args = isRecord(params.arguments) ? params.arguments : {};
    const meta = extractMeta(params);
    const conversationId =
      typeof meta?.["antigravity.google/conversation_id"] === "string"
        ? meta["antigravity.google/conversation_id"]
        : undefined;
    const stepIdx = parseStepIdxFromProgressToken(meta?.progressToken);

    const abortController = new AbortController();
    // Listen on `res` (not `req`): in Node 16+ and Bun, `req` emits "close" as soon as
    // the POST body finishes reading while the HTTP response is still waiting for the tool.
    const onClose = () => {
      if (!res.writableEnded && !res.writableFinished) {
        abortController.abort(new Error("MCP client disconnected"));
      }
    };
    res.on("close", onClose);

    try {
      const result = await this.pending.waitForResult(
        {
          conversationId,
          stepIdx,
          toolName,
          args,
        },
        abortController.signal,
      );
      if (res.writableEnded) return;
      this.writeJson(res, 200, {
        jsonrpc: "2.0",
        id,
        result: formatMcpToolResult(result),
      });
    } catch (err) {
      if (res.writableEnded || abortController.signal.aborted) return;
      const message = err instanceof Error ? err.message : String(err);
      this.writeJson(res, 200, {
        jsonrpc: "2.0",
        id,
        result: {
          content: [{ type: "text", text: message }],
          isError: true,
        },
      });
    } finally {
      res.off("close", onClose);
    }
  }

  private writeJson(
    res: ServerResponse,
    status: number,
    payload: unknown,
  ): void {
    const body = JSON.stringify(payload);
    res.writeHead(status, {
      "Content-Type": "application/json",
      "Content-Length": Buffer.byteLength(body),
    });
    res.end(body);
  }
}

function formatMcpToolResult(result: PendingToolResult): {
  content: Array<Record<string, unknown>>;
  isError: boolean;
} {
  const { output, isError } = result;
  if (typeof output === "string") {
    return {
      content: [{ type: "text", text: output }],
      isError: Boolean(isError),
    };
  }
  if (Array.isArray(output)) {
    const content: Array<Record<string, unknown>> = [];
    for (const part of output) {
      if (!isRecord(part)) continue;
      if (part.type === "text" && typeof part.text === "string") {
        content.push({ type: "text", text: part.text });
      } else if (
        (part.type === "media" || part.type === "image-data" || part.type === "file-data") &&
        typeof part.data === "string" &&
        typeof part.mediaType === "string" &&
        part.mediaType.startsWith("image/")
      ) {
        content.push({ type: "image", data: part.data, mimeType: part.mediaType });
      } else if (part.type === "image" && typeof part.data === "string") {
        content.push({
          type: "image",
          data: part.data,
          mimeType: typeof part.mimeType === "string" ? part.mimeType : "image/png",
        });
      }
    }
    if (content.length > 0) {
      return { content, isError: Boolean(isError) };
    }
  }
  if (isRecord(output) && Array.isArray(output.content)) {
    return {
      content: output.content as Array<Record<string, unknown>>,
      isError: Boolean(isError ?? output.isError),
    };
  }
  return {
    content: [{ type: "text", text: JSON.stringify(output ?? null) }],
    isError: Boolean(isError),
  };
}

function extractPoolParam(reqUrl: string | undefined): string | undefined {
  if (!reqUrl) return undefined;
  try {
    const pool = new URL(reqUrl, "http://127.0.0.1").searchParams.get("pool")?.trim();
    return pool || undefined;
  } catch {
    return undefined;
  }
}

function extractMeta(
  params: Record<string, unknown> | undefined,
): Record<string, unknown> | undefined {
  if (!params) return undefined;
  return isRecord(params._meta) ? params._meta : undefined;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer | string) => {
      chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
    });
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}
