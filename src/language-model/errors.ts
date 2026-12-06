import { APICallError } from "@ai-sdk/provider";

export class AcpRpcError extends Error {
  readonly code: number;
  readonly data?: unknown;
  readonly method?: string;

  constructor(message: string, code: number, data?: unknown, method?: string) {
    super(message);
    this.name = "AcpRpcError";
    this.code = code;
    this.data = data;
    this.method = method;
  }
}

export interface MapAcpErrorContext {
  url?: string;
  requestBodyValues?: unknown;
  geminiHome?: string;
}

const NON_RETRYABLE_USAGE_LIMIT_RE =
  /5-hour usage limit|usage limit reached|rolling.*limit/i;
const QUOTA_OR_RATE_LIMIT_RE =
  /quota|rate[\s_-]?limit|resource[_\s-]?exhausted|too many requests|\b429\b/i;
const AUTH_REQUIRED_RE =
  /auth(?:entication)?\s*required|unauthenticated|not logged in|login required|unauthorized|\b401\b/i;
// agy process crash mid-turn is retryable: the retry respawns agy and session/load resumes it.
const TRANSIENT_RE =
  /overloaded|unavailable|service unavailable|bad gateway|gateway timeout|econnreset|etimedout|exited unexpectedly|ACP connection closed|\b50[234]\b/i;
const CANCELLED_RE = /\bcancell?ed\b|\babort(?:ed)?\b/i;

function extractErrorMeta(error: unknown): {
  message: string;
  code?: number | string;
  statusCode?: number;
  data?: unknown;
} {
  if (error instanceof AcpRpcError) {
    const dataObj = (error.data && typeof error.data === "object"
      ? error.data
      : undefined) as Record<string, unknown> | undefined;
    const statusCode =
      typeof dataObj?.["statusCode"] === "number"
        ? dataObj["statusCode"]
        : typeof dataObj?.["status"] === "number"
          ? dataObj["status"]
          : undefined;
    return {
      message: error.message,
      code: error.code,
      statusCode,
      data: error.data,
    };
  }
  if (error instanceof Error) {
    const rec = error as unknown as Record<string, unknown>;
    return {
      message: error.message,
      code:
        typeof rec["code"] === "number" || typeof rec["code"] === "string"
          ? rec["code"]
          : undefined,
      statusCode: typeof rec["statusCode"] === "number" ? rec["statusCode"] : undefined,
      data: rec["data"],
    };
  }
  if (error && typeof error === "object") {
    const rec = error as Record<string, unknown>;
    return {
      message: typeof rec["message"] === "string" ? rec["message"] : JSON.stringify(error),
      code:
        typeof rec["code"] === "number" || typeof rec["code"] === "string"
          ? rec["code"]
          : undefined,
      statusCode: typeof rec["statusCode"] === "number" ? rec["statusCode"] : undefined,
      data: rec["data"],
    };
  }
  return { message: String(error) };
}

export function mapAcpError(error: unknown, context: MapAcpErrorContext = {}): Error {
  if (APICallError.isInstance(error)) {
    return error;
  }

  const meta = extractErrorMeta(error);
  const url = context.url ?? "agy://acp";
  const requestBodyValues = context.requestBodyValues ?? {};

  if (
    (error instanceof Error && error.name === "AbortError") ||
    (meta.code === -32800) ||
    CANCELLED_RE.test(meta.message)
  ) {
    const abortErr = new Error(meta.message || "ACP request cancelled");
    abortErr.name = "AbortError";
    return abortErr;
  }

  if (NON_RETRYABLE_USAGE_LIMIT_RE.test(meta.message)) {
    return new APICallError({
      message: meta.message,
      url,
      requestBodyValues,
      statusCode: 429,
      isRetryable: false,
      cause: error,
      data: meta.data ?? { code: meta.code },
    });
  }

  if (
    meta.statusCode === 429 ||
    meta.code === 429 ||
    QUOTA_OR_RATE_LIMIT_RE.test(meta.message)
  ) {
    return new APICallError({
      message: meta.message,
      url,
      requestBodyValues,
      statusCode: 429,
      isRetryable: true,
      cause: error,
      data: meta.data ?? { code: meta.code },
    });
  }

  if (
    meta.code === -32000 ||
    meta.statusCode === 401 ||
    AUTH_REQUIRED_RE.test(meta.message)
  ) {
    const hint = context.geminiHome
      ? ` Run \`GEMINI_HOME=${context.geminiHome} agy acp --login\` to authenticate.`
      : " Run `agy acp --login` with the provider GEMINI_HOME to authenticate.";
    return new APICallError({
      message: meta.message.includes("agy acp --login")
        ? meta.message
        : `${meta.message}.${hint}`,
      url,
      requestBodyValues,
      statusCode: 401,
      isRetryable: false,
      cause: error,
      data: meta.data ?? { code: meta.code },
    });
  }

  if (
    meta.statusCode === 502 ||
    meta.statusCode === 503 ||
    meta.statusCode === 504 ||
    TRANSIENT_RE.test(meta.message)
  ) {
    return new APICallError({
      message: meta.message,
      url,
      requestBodyValues,
      statusCode: meta.statusCode ?? 503,
      isRetryable: true,
      cause: error,
      data: meta.data ?? { code: meta.code },
    });
  }

  return new APICallError({
    message: meta.message,
    url,
    requestBodyValues,
    statusCode: meta.statusCode ?? 500,
    isRetryable: false,
    cause: error,
    data: meta.data ?? (meta.code !== undefined ? { code: meta.code } : undefined),
  });
}

export function isRetryableAcpError(error: unknown): boolean {
  if (APICallError.isInstance(error)) {
    return error.isRetryable;
  }
  const mapped = mapAcpError(error);
  return APICallError.isInstance(mapped) && mapped.isRetryable;
}
