import type { LanguageModelV3FinishReason } from "@ai-sdk/provider";

export interface AgyProviderConfig {
  /** Isolated GEMINI_HOME directory (default: ~/.local/share/opencode/agy). */
  geminiHome: string;
  /** Path or binary name for agy CLI (default: "agy"). */
  agyBinary: string;
  /** Value for AGY_CLI_AUTO_COMPACT_OVERRIDE (default: "95%"). */
  autoCompactOverride: string;
  /** When true, delegate compaction to agy's `/compact` slash command instead of OpenCode summary. */
  compactDelegation: boolean;
  /** Idle timeout in milliseconds before reaping an inactive agy acp process. */
  idleTimeoutMs: number;
  /** Enable verbose debug logging. */
  debug: boolean;
  /** Whether to pass --include-default-customizations=true (default: false for isolation). */
  includeDefaultCustomizations: boolean;
}

export interface AcpMcpServerHeader {
  name: string;
  value: string;
}

export interface AcpMcpServerConfig {
  name: string;
  type: "http";
  url: string;
  headers?: AcpMcpServerHeader[];
}

export interface AcpSessionInfo {
  sessionId: string;
  cwd: string;
  agent?: string;
  model?: string;
  createdAt: number;
  lastUsedAt: number;
  capabilities?: {
    loadSession?: boolean;
    resume?: boolean;
    close?: boolean;
    list?: boolean;
    fork?: boolean;
  };
}

export interface AcpToolCallEvent {
  toolCallId: string;
  toolName: string;
  args: Record<string, unknown>;
  status?: "pending" | "in_progress" | "completed" | "failed";
  result?: unknown;
  isError?: boolean;
  stepIdx?: number;
  conversationId?: string;
}

export interface AcpUsage {
  inputTokens: number;
  outputTokens: number;
  cachedInputTokens?: number;
  reasoningTokens?: number;
  totalTokens?: number;
}

export type AcpStreamEvent =
  | { type: "text-delta"; delta: string }
  | { type: "reasoning-delta"; delta: string }
  | { type: "tool-call"; call: AcpToolCallEvent }
  | { type: "tool-call-update"; call: AcpToolCallEvent }
  | { type: "usage"; usage: AcpUsage }
  | { type: "finish"; finishReason: LanguageModelV3FinishReason; usage?: AcpUsage }
  | {
      type: "error";
      message: string;
      code?: number | string;
      statusCode?: number;
      retryable?: boolean;
    };

export interface PendingToolCall {
  toolCallId: string;
  toolName: string;
  args: Record<string, unknown>;
  conversationId?: string;
  stepIdx?: number;
  createdAt: number;
}

export interface PendingToolResult {
  toolCallId: string;
  output: unknown;
  isError?: boolean;
}

export interface PendingToolStore {
  /** Register a tool call before execution (e.g. from PreToolUse hook or ACP tool_call). */
  before(call: Omit<PendingToolCall, "createdAt">): PendingToolCall;
  /** Wait until OpenCode supplies the tool result for this toolCallId or stepIdx. */
  waitForResult(
    key: { toolCallId?: string; conversationId?: string; stepIdx?: number },
    signal?: AbortSignal,
  ): Promise<PendingToolResult>;
  /** Resolve a pending tool call by toolCallId when OpenCode returns its tool-result. */
  resolve(result: PendingToolResult): boolean;
  /** Resolve a pending tool call matched by (conversationId, stepIdx). */
  resolveByStepIdx(
    conversationId: string,
    stepIdx: number,
    output: unknown,
    isError?: boolean,
  ): boolean;
  /** Reject and clear all pending tool calls (used on abort/interrupt/teardown). */
  clear(reason?: string): void;
  /** Optional: reject and clear pending tool calls belonging to a single conversation. */
  clearConversation?(conversationId: string, reason?: string): void;
}

export interface HookBridgeConfig {
  /** Unix domain socket path used by agy hook scripts to talk to the provider. */
  socketPath: string;
  /** Isolated GEMINI_HOME where the agy hook plugin is installed. */
  geminiHome: string;
  /** Optional shared secret token verified on hook requests. */
  token?: string;
  /** Request timeout in milliseconds for hook RPC calls. */
  timeoutMs?: number;
  debug?: boolean;
}

export interface HookPreToolUseInput {
  conversationId: string;
  stepIdx?: number;
  toolCall: {
    id: string;
    name: string;
    arguments?: Record<string, unknown>;
  };
}

export interface HookPostToolUseInput {
  conversationId: string;
  stepIdx?: number;
  toolCall: {
    id: string;
    name: string;
    arguments?: Record<string, unknown>;
  };
  isError?: boolean;
}

export interface HookInvocationInput {
  conversationId: string;
  stepIdx?: number;
}

export interface HookDecision {
  /** PreToolUse MUST explicitly return "allow" or "deny" (empty {} is treated as deny by agy). */
  decision: "allow" | "deny";
  reason?: string;
}

export interface HookInjectedStep {
  systemMessage: {
    systemMessage: string;
  };
}

export interface HookPostResult {
  /** PostToolUse: replaces tool result seen by model and ACP tool_call_update. */
  overwriteResult?: string;
  /** PreInvocation/PostInvocation: injects mid-turn system reminders. */
  injectSteps?: HookInjectedStep[];
}

export interface HookEventHandlers {
  onPreToolUse?: (input: HookPreToolUseInput) => Promise<HookDecision> | HookDecision;
  onPostToolUse?: (input: HookPostToolUseInput) => Promise<HookPostResult | void> | HookPostResult | void;
  onPreInvocation?: (input: HookInvocationInput) => Promise<HookPostResult | void> | HookPostResult | void;
  onPostInvocation?: (input: HookInvocationInput) => Promise<HookPostResult | void> | HookPostResult | void;
  onSessionStart?: (input: { conversationId: string }) => Promise<void> | void;
}

export type SyncDecision = "continue" | "catch-up" | "changed" | "fresh";

export interface SyncMessage {
  role: string;
  content: unknown;
}

export interface SyncState {
  opencodeSessionId: string;
  agySessionId: string;
  /** Full SHA-256 fingerprint of the normalized message history. */
  fingerprint: string;
  /** Per-message SHA-256 hashes for prefix matching. */
  messageHashes: string[];
  agent?: string;
  /** SHA-256 hashes of normalized system/instruction entries last seen by this session. */
  instructionHashes?: Record<string, string>;
  updatedAt: number;
}

export interface InstructionEntry {
  key: string;
  text: string;
}

export interface InstructionState {
  agent?: string;
  /** Normalized instruction map (key -> text) last sent to the session. */
  entries: Record<string, string>;
  /** Pending mid-turn reminders queued for PreInvocation/PostInvocation injection. */
  pendingReminders: string[];
}

export interface AgentPromptSpec {
  name: string;
  description: string;
  prompt: string;
  /** Optional built-in tool allowlist. Omit to keep all tools + dynamic mcpServers. */
  tools?: string[];
}
