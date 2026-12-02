#!/usr/bin/env node
import { request as httpRequest } from "node:http";
import { request as httpsRequest } from "node:https";
import { createInterface } from "node:readline";

const mcpUrl = process.env.OPENCODE_AGY_MCP_URL;
const mcpToken = process.env.OPENCODE_AGY_MCP_TOKEN;
const inflight = new Map();

function writeStdout(payload) {
  process.stdout.write(`${payload}\n`);
}

function writeError(id, message) {
  if (id === undefined) return;
  writeStdout(
    JSON.stringify({
      jsonrpc: "2.0",
      id,
      error: { code: -32000, message },
    }),
  );
}

function forwardLine(line) {
  let msg;
  try {
    msg = JSON.parse(line);
  } catch {
    return;
  }

  if (
    msg &&
    msg.method === "notifications/cancelled" &&
    msg.params &&
    msg.params.requestId !== undefined
  ) {
    const key = String(msg.params.requestId);
    const active = inflight.get(key);
    if (active) {
      inflight.delete(key);
      active.cancel();
    }
    return;
  }

  const hasId = msg && msg.id !== undefined && msg.id !== null;
  const reqKey = hasId ? String(msg.id) : null;

  if (!mcpUrl) {
    if (hasId) {
      writeError(msg.id, "OPENCODE_AGY_MCP_URL is not configured");
    }
    return;
  }

  let parsedUrl;
  try {
    parsedUrl = new URL(mcpUrl);
  } catch (err) {
    if (hasId) {
      writeError(msg.id, `Invalid OPENCODE_AGY_MCP_URL: ${err instanceof Error ? err.message : String(err)}`);
    }
    return;
  }

  const body = Buffer.from(line, "utf8");
  const headers = {
    "Content-Type": "application/json",
    "Content-Length": String(body.length),
  };
  if (mcpToken) {
    headers.Authorization = `Bearer ${mcpToken}`;
  }

  let cancelled = false;
  let responded = false;
  const finishError = (message) => {
    if (responded || cancelled) return;
    responded = true;
    if (reqKey !== null) inflight.delete(reqKey);
    if (hasId) {
      writeError(msg.id, message);
    }
  };

  const reqFn = parsedUrl.protocol === "https:" ? httpsRequest : httpRequest;
  const req = reqFn(
    {
      protocol: parsedUrl.protocol,
      hostname: parsedUrl.hostname,
      port: parsedUrl.port,
      path: `${parsedUrl.pathname}${parsedUrl.search}`,
      method: "POST",
      headers,
      // Tool calls can run for minutes or await user permission approval.
      timeout: 0,
    },
    (res) => {
      const chunks = [];
      res.on("data", (chunk) => {
        chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
      });
      res.on("end", () => {
        if (responded || cancelled) return;
        responded = true;
        if (reqKey !== null) inflight.delete(reqKey);
        const text = Buffer.concat(chunks).toString("utf8").trim();
        if (!text) {
          if (hasId) {
            writeError(msg.id, `Empty MCP bridge response (HTTP ${res.statusCode ?? 0})`);
          }
          return;
        }
        if (res.statusCode && res.statusCode >= 400) {
          if (hasId) {
            writeError(msg.id, `MCP bridge HTTP ${res.statusCode}: ${text}`);
          }
          return;
        }
        if (hasId) {
          writeStdout(text);
        }
      });
      res.on("error", (err) => {
        finishError(err instanceof Error ? err.message : String(err));
      });
      res.on("close", () => {
        if (!res.complete) {
          finishError("MCP bridge closed response prematurely");
        }
      });
    },
  );

  if (reqKey !== null) {
    inflight.set(reqKey, {
      cancel() {
        cancelled = true;
        req.destroy();
      },
    });
  }

  req.on("error", (err) => {
    finishError(err instanceof Error ? err.message : String(err));
  });

  req.end(body);
}

function shutdown() {
  for (const active of inflight.values()) {
    active.cancel();
  }
  inflight.clear();
  process.exit(0);
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  const trimmed = line.trim();
  if (trimmed) forwardLine(trimmed);
});
rl.on("close", shutdown);
process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
