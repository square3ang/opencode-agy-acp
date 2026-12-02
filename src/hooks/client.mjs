#!/usr/bin/env node
import { createConnection } from "node:net";

const chunks = [];
process.stdin.on("data", (chunk) => chunks.push(chunk));
process.stdin.on("end", () => {
  const raw = Buffer.concat(chunks).toString("utf8").trim();
  let event = {};
  try {
    if (raw) event = JSON.parse(raw);
  } catch {
    // Malformed stdin; fall through to fail-safe output.
  }

  const writeAndExit = (out) => {
    process.stdout.write(out, () => process.exit(0));
  };

  const failOpen = () => {
    const out =
      event && event.hookEventName === "PreToolUse"
        ? '{"decision":"allow"}\n'
        : "{}\n";
    writeAndExit(out);
  };

  const failClosed = () => {
    const out =
      event && event.hookEventName === "PreToolUse"
        ? '{"decision":"deny","reason":"OpenCode hook bridge timed out or failed"}\n'
        : "{}\n";
    writeAndExit(out);
  };

  const socketPath = process.env.OPENCODE_AGY_HOOK_SOCK;
  if (!socketPath) {
    failOpen();
    return;
  }

  const token = process.env.OPENCODE_AGY_HOOK_TOKEN;
  const timeoutMs = Number.parseInt(
    process.env.OPENCODE_AGY_HOOK_TIMEOUT_MS || "5000",
    10,
  );
  const wirePayload = token
    ? JSON.stringify({ __hookEnvelope: true, token, event })
    : JSON.stringify(event);

  let settled = false;
  let responseBuf = "";

  const finish = (text) => {
    if (settled) return;
    settled = true;
    socket.destroy();
    const trimmed = text.trim();
    if (!trimmed) {
      failClosed();
      return;
    }
    try {
      JSON.parse(trimmed);
      writeAndExit(`${trimmed}\n`);
    } catch {
      failClosed();
    }
  };

  const socket = createConnection(socketPath);
  socket.setEncoding("utf8");
  socket.setTimeout(Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 5000);

  socket.on("connect", () => {
    socket.write(`${wirePayload}\n`);
  });

  socket.on("data", (chunk) => {
    responseBuf += chunk;
    const idx = responseBuf.indexOf("\n");
    if (idx !== -1) {
      finish(responseBuf.slice(0, idx));
    }
  });

  socket.on("end", () => {
    finish(responseBuf);
  });

  socket.on("timeout", () => {
    if (!settled) {
      settled = true;
      socket.destroy();
      failClosed();
    }
  });

  socket.on("error", () => {
    if (!settled) {
      settled = true;
      socket.destroy();
      failClosed();
    }
  });
});
