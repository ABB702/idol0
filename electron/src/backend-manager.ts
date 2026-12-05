// backend-manager：启动 / 监控 / 停止后端 uvicorn 子进程。
//
// 要点（需求 1.1、1.2、1.4–1.7、1.9）：
// - 选空闲端口，crypto.randomBytes(32) 生成 token，经 IDOL0_API_TOKEN 环境变量传入；
// - 用 backend/.venv/Scripts/python.exe -m uvicorn app.main:app 启动（含 selector 事件循环工厂）；
// - 以不超过 1 秒间隔轮询 /health，30 秒未通过或通过前进程退出判启动失败
//   （类别：启动超时 / 进程异常退出）；
// - 终止时先 POST /internal/shutdown，5 秒内未退出则强制结束进程树；
// - 最后 200 行日志环形缓冲；"重试启动"重新计时；
// - 通过健康检查后意外退出，5 秒内感知并自动重启最多 3 次，超出后转启动失败。
//
// 时钟、进程创建、端口分配、健康检查与 HTTP 均可注入，便于测试（18.5）。

import { spawn, type ChildProcess } from "node:child_process";
import { randomBytes } from "node:crypto";
import { createServer } from "node:net";
import path from "node:path";

export type BackendPhase = "idle" | "starting" | "ready" | "startup_failed" | "disconnected";

export type StartupFailureCategory = "启动超时" | "进程异常退出";

export interface BackendStatusSnapshot {
  phase: BackendPhase;
  elapsedSeconds: number;
  failureCategory?: StartupFailureCategory;
  port?: number;
}

export interface BackendProcess {
  pid: number | undefined;
  kill(): void;
  onExit(cb: (code: number | null) => void): void;
  onLog(cb: (line: string) => void): void;
}

export interface BackendManagerDeps {
  repoRoot: string;
  /** 分配一个空闲端口。 */
  allocatePort?: () => Promise<number>;
  /** 生成随机 token。 */
  makeToken?: () => string;
  /** 创建后端进程（注入点）。 */
  spawnBackend?: (opts: { port: number; token: string; dsn: string; repoRoot: string }) => BackendProcess;
  /** 健康检查：true 表示 /health 已可响应。 */
  healthCheck?: (port: number, token: string) => Promise<boolean>;
  /** 优雅关闭请求：POST /internal/shutdown。 */
  requestShutdown?: (port: number, token: string) => Promise<void>;
  /** 强制结束进程树。 */
  killTree?: (pid: number) => void;
  /** 当前时间（毫秒），可注入假时钟。 */
  now?: () => number;
  /** 延时（毫秒），可注入。 */
  sleep?: (ms: number) => Promise<void>;
}

const STARTUP_TIMEOUT_MS = 30_000;
const HEALTH_INTERVAL_MS = 1_000;
const SHUTDOWN_WAIT_MS = 5_000;
const CRASH_DETECT_MS = 5_000;
const MAX_AUTO_RESTARTS = 3;
const LOG_RING_SIZE = 200;

function defaultAllocatePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = createServer();
    srv.once("error", reject);
    srv.listen(0, "127.0.0.1", () => {
      const addr = srv.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      srv.close(() => resolve(port));
    });
  });
}

function defaultSpawnBackend(opts: { port: number; token: string; dsn: string; repoRoot: string }): BackendProcess {
  const python = path.join(opts.repoRoot, "backend", ".venv", "Scripts", "python.exe");
  const child: ChildProcess = spawn(
    python,
    [
      "-m",
      "uvicorn",
      "app.main:app",
      "--host",
      "127.0.0.1",
      "--port",
      String(opts.port),
      "--loop",
      "app.main:selector_loop_factory",
    ],
    {
      cwd: path.join(opts.repoRoot, "backend"),
      env: {
        ...process.env,
        IDOL0_API_TOKEN: opts.token,
        IDOL0_DB_DSN: opts.dsn,
      },
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  const logCbs: ((line: string) => void)[] = [];
  const exitCbs: ((code: number | null) => void)[] = [];
  const emitLines = (buf: Buffer) => {
    for (const line of buf.toString("utf-8").split(/\r?\n/)) {
      if (line) logCbs.forEach((cb) => cb(line));
    }
  };
  child.stdout?.on("data", emitLines);
  child.stderr?.on("data", emitLines);
  child.on("exit", (code) => exitCbs.forEach((cb) => cb(code)));
  return {
    pid: child.pid,
    kill: () => child.kill(),
    onExit: (cb) => exitCbs.push(cb),
    onLog: (cb) => logCbs.push(cb),
  };
}

async function defaultHealthCheck(port: number, token: string): Promise<boolean> {
  try {
    const res = await fetch(`http://127.0.0.1:${port}/health`, {
      headers: { Authorization: `Bearer ${token}`, Host: `127.0.0.1:${port}` },
    });
    return res.ok;
  } catch {
    return false;
  }
}

async function defaultRequestShutdown(port: number, token: string): Promise<void> {
  try {
    await fetch(`http://127.0.0.1:${port}/internal/shutdown`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
    });
  } catch {
    /* 忽略：下面有强制结束兜底 */
  }
}

function defaultKillTree(pid: number): void {
  // Windows：结束整个进程树
  spawn("taskkill", ["/PID", String(pid), "/T", "/F"], { stdio: "ignore", shell: false });
}

const defaultSleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export class BackendManager {
  private readonly deps: Required<BackendManagerDeps>;
  private readonly dsnProvider: () => string;
  private proc: BackendProcess | null = null;
  private port = 0;
  private token = "";
  private startAt = 0;
  private phase: BackendPhase = "idle";
  private failureCategory?: StartupFailureCategory;
  private restarts = 0;
  private readonly logs: string[] = [];
  private statusCbs: ((s: BackendStatusSnapshot) => void)[] = [];
  private exited = false;

  constructor(deps: BackendManagerDeps, dsnProvider: () => string) {
    this.deps = {
      repoRoot: deps.repoRoot,
      allocatePort: deps.allocatePort ?? defaultAllocatePort,
      makeToken: deps.makeToken ?? (() => randomBytes(32).toString("hex")),
      spawnBackend: deps.spawnBackend ?? defaultSpawnBackend,
      healthCheck: deps.healthCheck ?? defaultHealthCheck,
      requestShutdown: deps.requestShutdown ?? defaultRequestShutdown,
      killTree: deps.killTree ?? defaultKillTree,
      now: deps.now ?? (() => Date.now()),
      sleep: deps.sleep ?? defaultSleep,
    };
    this.dsnProvider = dsnProvider;
  }

  onStatus(cb: (s: BackendStatusSnapshot) => void): () => void {
    this.statusCbs.push(cb);
    return () => {
      this.statusCbs = this.statusCbs.filter((c) => c !== cb);
    };
  }

  getConfig(): { baseUrl: string; token: string } {
    return { baseUrl: `http://127.0.0.1:${this.port}`, token: this.token };
  }

  getLogs(): string[] {
    return [...this.logs];
  }

  private pushLog(line: string): void {
    this.logs.push(line);
    if (this.logs.length > LOG_RING_SIZE) this.logs.shift();
  }

  private emit(): void {
    const elapsedSeconds = Math.floor((this.deps.now() - this.startAt) / 1000);
    const snapshot: BackendStatusSnapshot = {
      phase: this.phase,
      elapsedSeconds,
      failureCategory: this.failureCategory,
      port: this.port,
    };
    this.statusCbs.forEach((cb) => cb(snapshot));
  }

  private setPhase(phase: BackendPhase, category?: StartupFailureCategory): void {
    this.phase = phase;
    this.failureCategory = category;
    this.emit();
  }

  /** 启动后端并等待就绪。"重试启动"也调用此方法（重新计时）。 */
  async start(): Promise<void> {
    this.restarts = 0;
    await this.launchOnce();
  }

  async retry(): Promise<void> {
    await this.start();
  }

  private async launchOnce(): Promise<void> {
    this.port = await this.deps.allocatePort();
    this.token = this.deps.makeToken();
    this.startAt = this.deps.now();
    this.exited = false;
    this.setPhase("starting");

    const proc = this.deps.spawnBackend({
      port: this.port,
      token: this.token,
      dsn: this.dsnProvider(),
      repoRoot: this.deps.repoRoot,
    });
    this.proc = proc;
    proc.onLog((line) => this.pushLog(line));
    proc.onExit(() => {
      this.exited = true;
      this.onProcessExit();
    });

    await this.waitForReady();
  }

  private async waitForReady(): Promise<void> {
    while (this.deps.now() - this.startAt < STARTUP_TIMEOUT_MS) {
      if (this.exited) {
        this.setPhase("startup_failed", "进程异常退出");
        return;
      }
      if (await this.deps.healthCheck(this.port, this.token)) {
        this.restarts = 0;
        this.setPhase("ready");
        return;
      }
      await this.deps.sleep(HEALTH_INTERVAL_MS);
    }
    // 超时：强制结束并判启动失败
    this.forceKill();
    this.setPhase("startup_failed", "启动超时");
  }

  /** 进程退出的处理：运行期崩溃则 5 秒内自动重启（最多 3 次）。 */
  private onProcessExit(): void {
    if (this.phase === "ready") {
      // 运行期崩溃
      this.setPhase("disconnected");
      if (this.restarts < MAX_AUTO_RESTARTS) {
        this.restarts += 1;
        void this.deps.sleep(CRASH_DETECT_MS).then(() => {
          if (this.phase === "disconnected") void this.launchOnce();
        });
      } else {
        this.setPhase("startup_failed", "进程异常退出");
      }
    }
    // starting 阶段的退出由 waitForReady 处理
  }

  private forceKill(): void {
    const pid = this.proc?.pid;
    if (pid != null) this.deps.killTree(pid);
    else this.proc?.kill();
  }

  /** 优雅关闭：先请求 /internal/shutdown，5 秒内未退出则强制结束进程树。 */
  async stop(): Promise<void> {
    if (!this.proc) return;
    const proc = this.proc;
    this.proc = null;
    this.phase = "idle";
    await this.deps.requestShutdown(this.port, this.token);
    const deadline = this.deps.now() + SHUTDOWN_WAIT_MS;
    while (this.deps.now() < deadline) {
      if (this.exited) return;
      await this.deps.sleep(200);
    }
    if (proc.pid != null) this.deps.killTree(proc.pid);
    else proc.kill();
  }
}
