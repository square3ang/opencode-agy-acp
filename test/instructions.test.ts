import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  AGENT_IDENTITY_SENTENCE,
  REMINDER_PRECEDENCE_RULE,
  rewriteHostIdentity,
  buildInitialContext,
  diffTurnReminders,
  diffTurnRemindersFromHashes,
  ensureIsolatedGeminiHome,
  hashInstructions,
  writeAgentFile,
} from "../src/instructions/index.js";

const tempDirs: string[] = [];

function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), "agy-inst-test-"));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) rmSync(dir, { recursive: true, force: true });
  }
});

describe("ensureIsolatedGeminiHome & writeAgentFile", () => {
  test("creates isolated config/agents and config/plugins directories", () => {
    const geminiHome = join(makeTempDir(), "gemini-home");
    const { agentsDir, pluginsDir } = ensureIsolatedGeminiHome(geminiHome);

    expect(agentsDir).toBe(join(geminiHome, "config", "agents"));
    expect(pluginsDir).toBe(join(geminiHome, "config", "plugins"));
    expect(existsSync(agentsDir)).toBe(true);
    expect(existsSync(pluginsDir)).toBe(true);
  });

  test("generates agent.md with frontmatter, prompt, and recent-reminder precedence rule", () => {
    const geminiHome = join(makeTempDir(), "gemini-home");
    const filePath = writeAgentFile(geminiHome, {
      name: "opencode-build",
      description: "Primary build agent",
      prompt: "You are a concise coding agent.",
      tools: ["view_file", "run_command"],
    });

    expect(filePath).toBe(join(geminiHome, "config", "agents", "opencode-build", "agent.md"));
    const content = readFileSync(filePath, "utf8");
    expect(content).toContain('name: "opencode-build"');
    expect(content).toContain('description: "Primary build agent"');
    expect(content).toContain('tools: ["view_file", "run_command"]');
    expect(content).toContain("You are a concise coding agent.");
    expect(content).toContain(REMINDER_PRECEDENCE_RULE);
  });

  test("rewrites OpenCode's opening identity sentence to the Antigravity custom agent identity", () => {
    const geminiHome = join(makeTempDir(), "gemini-home");
    const filePath = writeAgentFile(geminiHome, {
      name: "build",
      description: "d",
      prompt:
        "You are an AI agent running in OpenCode, a coding agent harness. Help the user accomplish their goals.\n\nUse OpenCode tools.",
    });

    const content = readFileSync(filePath, "utf8");
    expect(content).toContain(`${AGENT_IDENTITY_SENTENCE} Help the user accomplish their goals.`);
    expect(content).not.toContain("You are an AI agent running in OpenCode");
    expect(content).toContain("Use OpenCode tools.");
    expect(rewriteHostIdentity("You are a concise coding agent.")).toBe("You are a concise coding agent.");
  });

  test("omits tools field when not specified and does not duplicate precedence rule", () => {
    const geminiHome = join(makeTempDir(), "gemini-home");
    const filePath = writeAgentFile(geminiHome, {
      name: "default-agent",
      description: "All tools",
      prompt: `Follow user instructions.\n\n${REMINDER_PRECEDENCE_RULE}`,
    });

    const content = readFileSync(filePath, "utf8");
    expect(content).not.toContain("tools:");
    const occurrences = content.split(REMINDER_PRECEDENCE_RULE).length - 1;
    expect(occurrences).toBe(1);
  });

  test("rejects path traversal or invalid agent names", () => {
    const geminiHome = join(makeTempDir(), "gemini-home");
    expect(() =>
      writeAgentFile(geminiHome, {
        name: "../escape",
        description: "bad",
        prompt: "nope",
      }),
    ).toThrow(/Invalid agent name/);

    expect(() =>
      writeAgentFile(geminiHome, {
        name: "bad name",
        description: "bad",
        prompt: "nope",
      }),
    ).toThrow(/Invalid agent name/);

    expect(() =>
      writeAgentFile(geminiHome, {
        name: ".",
        description: "bad",
        prompt: "nope",
      }),
    ).toThrow(/Invalid agent name/);

    expect(() =>
      writeAgentFile(geminiHome, {
        name: "..",
        description: "bad",
        prompt: "nope",
      }),
    ).toThrow(/Invalid agent name/);
  });
});

describe("buildInitialContext", () => {
  test("strips <env> blocks and date/env metadata lines while keeping AGENTS.md content", () => {
    const ctx = buildInitialContext([
      {
        key: "AGENTS.md",
        text: [
          "<env>",
          "Working directory: /tmp/project",
          "Platform: linux",
          "</env>",
          "Today's date: 2026-12-01",
          "- Current date: 2026-12-01",
          "OS: Linux 6.8",
          "Shell: /bin/bash",
          "Is directory a git repo: yes",
          "",
          "Always run bun test before finishing.",
          "Prefer strict TypeScript.",
        ].join("\n"),
      },
      "CWD: /tmp/project\nKeep diffs minimal.",
    ]);

    expect(ctx).toContain("<session-instructions>");
    expect(ctx).toContain("## AGENTS.md");
    expect(ctx).toContain("Always run bun test before finishing.");
    expect(ctx).toContain("Prefer strict TypeScript.");
    expect(ctx).toContain("Keep diffs minimal.");
    expect(ctx).not.toContain("<env>");
    expect(ctx).not.toContain("Today's date");
    expect(ctx).not.toContain("Current date");
    expect(ctx).not.toContain("Platform:");
    expect(ctx).not.toContain("Working directory:");
    expect(ctx).not.toContain("Is directory a git repo");
    expect(ctx).not.toContain("CWD:");
  });

  test("returns empty string when all instructions are stripped", () => {
    const ctx = buildInitialContext([
      { key: "env-only", text: "<env>\nOS: linux\n</env>\nDate: 2026-12-01" },
    ]);
    expect(ctx).toBe("");
  });
});

describe("diffTurnReminders", () => {
  test("returns null when instructions are unchanged or differ only by stripped env/date", () => {
    const prev = {
      "AGENTS.md": "Today's date: 2026-12-01\nUse bun.",
    };
    const next = {
      "AGENTS.md": "Today's date: 2026-12-02\nUse bun.",
    };
    expect(diffTurnReminders(prev, next)).toBeNull();
  });

  test("emits updated, added, and removed reminders", () => {
    const prev = {
      "AGENTS.md": "Use bun.",
      "old-rule": "Never touch foo.",
    };
    const next = {
      "AGENTS.md": "Date: 2026-12-02\nUse bun and strict tsc.",
      "new-rule": "Format with prettier.",
    };

    const diff = diffTurnReminders(prev, next);
    expect(diff).not.toBeNull();
    expect(diff).toContain("<system-reminder>");
    expect(diff).toContain("[Updated: AGENTS.md]\nUse bun and strict tsc.");
    expect(diff).toContain("[Updated: new-rule]\nFormat with prettier.");
    expect(diff).toContain("[Removed: old-rule]");
    expect(diff).not.toContain("Date: 2026-12-02");
  });

  test("diffTurnRemindersFromHashes detects system prompt and instruction drift across restarts", () => {
    const prevHashes = hashInstructions({
      system: "Today's date: 2026-12-01\nBase prompt v1.",
      "AGENTS.md": "Use bun.",
      "removed-plugin": "Old rule.",
    });

    expect(
      diffTurnRemindersFromHashes(prevHashes, {
        system: "Today's date: 2026-12-02\nBase prompt v1.",
        "AGENTS.md": "Use bun.",
        "removed-plugin": "Old rule.",
      }),
    ).toBeNull();

    const diff = diffTurnRemindersFromHashes(prevHashes, {
      system: "Base prompt v2.",
      "AGENTS.md": "Use bun.",
      "added-plugin": "New rule.",
    });
    expect(diff).not.toBeNull();
    expect(diff).toContain("[Updated: system]\nBase prompt v2.");
    expect(diff).toContain("[Updated: added-plugin]\nNew rule.");
    expect(diff).toContain("[Removed: removed-plugin]");
    expect(diff).not.toContain("AGENTS.md");
  });
});
