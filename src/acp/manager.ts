import type { AgyProviderConfig } from "../types.js";
import {
  AcpConnection,
  type AcpPermissionRequestParams,
  type AcpPermissionResponse,
  type AcpSpawnFn,
} from "./connection.js";

export interface AcpProcessManagerOptions {
  config: Pick<
    AgyProviderConfig,
    | "geminiHome"
    | "agyBinary"
    | "autoCompactOverride"
    | "idleTimeoutMs"
    | "debug"
    | "includeDefaultCustomizations"
  >;
  extraEnv?: Record<string, string>;
  onLog?: (message: string) => void;
  onPermissionRequest?: (
    params: AcpPermissionRequestParams,
  ) => Promise<AcpPermissionResponse> | AcpPermissionResponse;
  spawnProcess?: AcpSpawnFn;
  /** How often the idle reaper checks in ms (defaults to min(idleTimeoutMs/2, 30_000)). */
  reapIntervalMs?: number;
}

export interface AcquireConnectionOptions {
  cwd: string;
  agent?: string;
  /** Changing launchKey (e.g. agent.md prompt hash) retires the pooled process and spawns a fresh one. */
  launchKey?: string;
  extraEnv?: Record<string, string>;
}

interface PoolEntry {
  key: string;
  connection: AcpConnection;
  launchKey?: string;
  lastUsedAt: number;
  inUse: number;
}

export class AcpProcessManager {
  private readonly opts: AcpProcessManagerOptions;
  private readonly pool = new Map<string, PoolEntry>();
  private readonly retired = new Set<PoolEntry>();
  private readonly inflight = new Map<string, Promise<AcpConnection>>();
  private reapTimer: ReturnType<typeof setInterval> | null = null;
  private disposed = false;

  constructor(options: AcpProcessManagerOptions) {
    this.opts = options;
    const idleMs = options.config.idleTimeoutMs;
    if (idleMs > 0) {
      const interval = options.reapIntervalMs ?? Math.max(1_000, Math.min(Math.floor(idleMs / 2), 30_000));
      this.reapTimer = setInterval(() => {
        void this.reapIdle();
      }, interval);
      this.reapTimer.unref?.();
    }
  }

  get size(): number {
    return this.pool.size;
  }

  private makeKey(cwd: string, agent?: string): string {
    return `${cwd}\0${agent ?? ""}`;
  }

  async acquire(req: AcquireConnectionOptions): Promise<AcpConnection> {
    if (this.disposed) {
      throw new Error("AcpProcessManager has been disposed");
    }
    const key = this.makeKey(req.cwd, req.agent);
    const existing = this.pool.get(key);
    if (existing && existing.connection.isAlive()) {
      if (req.launchKey === undefined || existing.launchKey === req.launchKey) {
        existing.lastUsedAt = Date.now();
        return existing.connection;
      }
      // System prompt / launch config changed: retire old process so fresh sessions reload agent.md.
      this.pool.delete(key);
      if (existing.inUse === 0) {
        await existing.connection.close().catch(() => {});
      } else {
        this.retired.add(existing);
      }
    } else if (existing) {
      this.pool.delete(key);
    }

    const pending = this.inflight.get(key);
    if (pending) return pending;

    const creating = (async () => {
      const conn = new AcpConnection({
        cwd: req.cwd,
        agent: req.agent,
        geminiHome: this.opts.config.geminiHome,
        agyBinary: this.opts.config.agyBinary,
        autoCompactOverride: this.opts.config.autoCompactOverride,
        includeDefaultCustomizations: this.opts.config.includeDefaultCustomizations,
        debug: this.opts.config.debug,
        extraEnv: { ...this.opts.extraEnv, ...req.extraEnv },
        onLog: this.opts.onLog,
        onPermissionRequest: this.opts.onPermissionRequest,
        spawnProcess: this.opts.spawnProcess,
      });

      await conn.initialize();
      if (this.disposed) {
        await conn.close();
        throw new Error("AcpProcessManager was disposed during initialization");
      }
      this.pool.set(key, {
        key,
        connection: conn,
        launchKey: req.launchKey,
        lastUsedAt: Date.now(),
        inUse: 0,
      });
      return conn;
    })();

    this.inflight.set(key, creating);
    try {
      return await creating;
    } finally {
      this.inflight.delete(key);
    }
  }

  touch(cwd: string, agent?: string): void {
    const entry = this.pool.get(this.makeKey(cwd, agent));
    if (entry) {
      entry.lastUsedAt = Date.now();
    }
  }

  markActive(cwd: string, agent: string | undefined, active: boolean, connection?: AcpConnection): void {
    if (connection) {
      for (const retired of this.retired) {
        if (retired.connection !== connection) continue;
        retired.inUse = Math.max(0, retired.inUse + (active ? 1 : -1));
        retired.lastUsedAt = Date.now();
        if (retired.inUse === 0) {
          this.retired.delete(retired);
          void retired.connection.close().catch(() => {});
        }
        return;
      }
    }
    const entry = this.pool.get(this.makeKey(cwd, agent));
    if (!entry) return;
    entry.inUse = Math.max(0, entry.inUse + (active ? 1 : -1));
    entry.lastUsedAt = Date.now();
  }

  async release(cwd: string, agent?: string): Promise<void> {
    const key = this.makeKey(cwd, agent);
    const entry = this.pool.get(key);
    if (!entry) return;
    this.pool.delete(key);
    await entry.connection.close();
  }

  async reapIdle(now = Date.now()): Promise<number> {
    const idleMs = this.opts.config.idleTimeoutMs;
    if (idleMs <= 0) return 0;

    const toClose: PoolEntry[] = [];
    for (const entry of this.pool.values()) {
      if (!entry.connection.isAlive()) {
        this.pool.delete(entry.key);
        continue;
      }
      if (entry.inUse === 0 && now - entry.lastUsedAt >= idleMs) {
        this.pool.delete(entry.key);
        toClose.push(entry);
      }
    }
    for (const entry of this.retired) {
      if (!entry.connection.isAlive()) {
        this.retired.delete(entry);
        continue;
      }
      if (entry.inUse === 0 || now - entry.lastUsedAt >= idleMs) {
        this.retired.delete(entry);
        toClose.push(entry);
      }
    }

    await Promise.allSettled(toClose.map((entry) => entry.connection.close()));
    return toClose.length;
  }

  async disposeAll(): Promise<void> {
    this.disposed = true;
    if (this.reapTimer) {
      clearInterval(this.reapTimer);
      this.reapTimer = null;
    }
    const entries = [...this.pool.values(), ...this.retired];
    this.pool.clear();
    this.retired.clear();
    await Promise.allSettled(entries.map((entry) => entry.connection.close()));
  }
}
