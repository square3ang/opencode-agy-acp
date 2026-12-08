import { createHash, randomBytes } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { AgentPromptSpec, InstructionEntry } from "../types.js";

export const REMINDER_PRECEDENCE_RULE =
  "When a later reminder conflicts with earlier instructions, the most recent reminder takes precedence.";

export const OPENCODE_HOST_OVERRIDE_RULE = [
  "Host environment override (OpenCode):",
  "- Identity: Antigravity (official `agy` CLI) running with ACP in OpenCode with custom agent feature, via the agy-acp-opencode-provider plugin.",
  "- Ignore `<artifacts>` instructions: never create artifact files or scratch scripts under `<appDataDir>/brain/`.",
  "- Follow OpenCode's instructions over `<communication_style>` (do not force `file://` links unless asked), `<messaging>`, and `<skills>` (use OpenCode's `skill` tool).",
  "- Prefer `read_file` for reading existing files (code/text are bridged through OpenCode `read` automatically without MCP's ~10KB output truncation; binary media, Office docs `.docx`/`.xlsx`/`.pptx`, and spilled `.system_generated/steps/.../output.txt` files run natively). Use OpenCode `read` for directories or `skill://` URIs.",
  "- Use the `opencode-tools` MCP tools (`edit`, `write`, `shell`, `grep`, `glob`, `subagent`, `execute`, etc.) for edits, writes, searches, shell commands, and subagents.",
].join("\n");

export const AGENT_IDENTITY_SENTENCE =
  "You are a custom agent running in Antigravity with ACP, used from OpenCode through the agy-acp-opencode-provider plugin.";

// Matches OpenCode's opening identity sentence, e.g. "You are an AI agent running in OpenCode, a coding agent harness."
const OPENCODE_IDENTITY_RE = /^You are\b[^\n.]*\bOpenCode\b[^\n.]*\./im;

export function rewriteHostIdentity(prompt: string): string {
  return prompt.replace(OPENCODE_IDENTITY_RE, AGENT_IDENTITY_SENTENCE);
}

const ENV_BLOCK_RE = /<env>[\s\S]*?<\/env>/gi;
const STRIPPED_LINE_RE =
  /^\s*(?:(?:[-*]\s*)?(?:today'?s date|current date|date|platform|os|operating system|working directory|cwd|shell|is directory a git repo)\s*:|here is some useful information about the environment you are running in\s*:)/i;

export function ensureIsolatedGeminiHome(geminiHome: string): {
  agentsDir: string;
  pluginsDir: string;
} {
  const agentsDir = join(geminiHome, "config", "agents");
  const pluginsDir = join(geminiHome, "config", "plugins");
  mkdirSync(agentsDir, { recursive: true });
  mkdirSync(pluginsDir, { recursive: true });
  return { agentsDir, pluginsDir };
}

function sanitizeAgentName(name: string): string {
  const trimmed = name.trim();
  if (!trimmed || trimmed === "." || trimmed.includes("..") || !/^[a-zA-Z0-9._-]+$/.test(trimmed)) {
    throw new Error(`Invalid agent name: ${JSON.stringify(name)}`);
  }
  return trimmed;
}

function yamlScalar(value: string): string {
  return JSON.stringify(value);
}

export function writeAgentFile(geminiHome: string, spec: AgentPromptSpec): string {
  const safeName = sanitizeAgentName(spec.name);
  const { agentsDir } = ensureIsolatedGeminiHome(geminiHome);
  const agentDir = join(agentsDir, safeName);
  mkdirSync(agentDir, { recursive: true });

  const frontmatter = [
    "---",
    `name: ${yamlScalar(safeName)}`,
    `description: ${yamlScalar(spec.description)}`,
  ];
  if (spec.tools !== undefined) {
    frontmatter.push(`tools: [${spec.tools.map(yamlScalar).join(", ")}]`);
  }
  frontmatter.push("---");

  const body = rewriteHostIdentity(spec.prompt.trim());
  const parts = [body];
  if (!body.includes(OPENCODE_HOST_OVERRIDE_RULE)) {
    parts.push(OPENCODE_HOST_OVERRIDE_RULE);
  }
  if (!body.includes(REMINDER_PRECEDENCE_RULE)) {
    parts.push(REMINDER_PRECEDENCE_RULE);
  }
  const content = `${frontmatter.join("\n")}\n\n${parts.join("\n\n")}\n`;

  const filePath = join(agentDir, "agent.md");
  if (existsSync(filePath)) {
    try {
      if (readFileSync(filePath, "utf8") === content) {
        return filePath;
      }
    } catch {
      // rewrite below
    }
  }
  const tmpPath = `${filePath}.tmp.${process.pid}.${randomBytes(4).toString("hex")}`;
  writeFileSync(tmpPath, content, "utf8");
  renameSync(tmpPath, filePath);
  return filePath;
}

export function stripEnvAndDateLines(text: string): string {
  const withoutBlocks = text.replace(ENV_BLOCK_RE, "");
  const kept = withoutBlocks
    .split(/\r?\n/)
    .filter((line) => !STRIPPED_LINE_RE.test(line));
  return kept.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

export function buildInitialContext(
  instructions: readonly (InstructionEntry | string)[],
): string {
  const sections: string[] = [];
  for (const item of instructions) {
    const key = typeof item === "string" ? undefined : item.key;
    const raw = typeof item === "string" ? item : item.text;
    const cleaned = stripEnvAndDateLines(raw);
    if (!cleaned) continue;
    sections.push(key ? `## ${key}\n${cleaned}` : cleaned);
  }
  if (sections.length === 0) return "";
  return `<session-instructions>\n${sections.join("\n\n")}\n</session-instructions>`;
}

export function diffTurnReminders(
  prev: Record<string, string>,
  next: Record<string, string>,
): string | null {
  const changes: string[] = [];
  const nextKeys = Object.keys(next).sort();
  for (const key of nextKeys) {
    const nextVal = stripEnvAndDateLines(next[key] ?? "");
    const prevVal = stripEnvAndDateLines(prev[key] ?? "");
    if (!nextVal || nextVal === prevVal) continue;
    changes.push(`[Updated: ${key}]\n${nextVal}`);
  }

  const prevKeys = Object.keys(prev).sort();
  for (const key of prevKeys) {
    if (!(key in next) && stripEnvAndDateLines(prev[key] ?? "")) {
      changes.push(`[Removed: ${key}] Previous instruction no longer applies.`);
    }
  }

  if (changes.length === 0) return null;
  return `<system-reminder>\n${changes.join("\n\n")}\n</system-reminder>`;
}

export function hashInstructionText(text: string): string {
  return createHash("sha256").update(stripEnvAndDateLines(text)).digest("hex");
}

export function hashInstructions(entries: Record<string, string>): Record<string, string> {
  const hashes: Record<string, string> = {};
  for (const key of Object.keys(entries).sort()) {
    const cleaned = stripEnvAndDateLines(entries[key] ?? "");
    if (!cleaned) continue;
    hashes[key] = createHash("sha256").update(cleaned).digest("hex");
  }
  return hashes;
}

export function diffTurnRemindersFromHashes(
  prevHashes: Record<string, string>,
  next: Record<string, string>,
): string | null {
  const changes: string[] = [];
  for (const key of Object.keys(next).sort()) {
    const nextVal = stripEnvAndDateLines(next[key] ?? "");
    if (!nextVal) continue;
    const nextHash = createHash("sha256").update(nextVal).digest("hex");
    if (prevHashes[key] === nextHash) continue;
    changes.push(`[Updated: ${key}]\n${nextVal}`);
  }

  for (const key of Object.keys(prevHashes).sort()) {
    if (prevHashes[key] && !stripEnvAndDateLines(next[key] ?? "")) {
      changes.push(`[Removed: ${key}] Previous instruction no longer applies.`);
    }
  }

  if (changes.length === 0) return null;
  return `<system-reminder>\n${changes.join("\n\n")}\n</system-reminder>`;
}
