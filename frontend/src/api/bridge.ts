// Electron preload 注入到渲染进程的 window.idol0 桥接接口的类型与封装（任务 16.3）。
// 开发时（纯浏览器 vite dev）桥接可能不存在，这里提供回退：从环境变量或 localStorage 读取。

export interface BackendConfig {
  /** 后端基址，例如 http://127.0.0.1:<port> */
  baseUrl: string;
  /** 本次启动的随机 Bearer token */
  token: string;
}

export type BackendPhase = "starting" | "ready" | "startup_failed" | "disconnected";

export interface BackendStatus {
  phase: BackendPhase;
  /** 已耗时秒数（启动中 / 失败时展示） */
  elapsedSeconds: number;
  /** 启动失败类别：启动超时 / 进程异常退出 等 */
  failureCategory?: string;
  /** 数据库失败详情（不含密码） */
  db?: { ok: boolean; host: string | null; port: number | null; name: string | null; user: string | null };
}

export interface SaveFileResult {
  ok: boolean;
  path?: string;
  canceled?: boolean;
  reason?: string;
}

export interface OpenExternalResult {
  opened: boolean;
  reason?: string;
}

/** window.idol0：仅暴露 preload 白名单通道。 */
export interface Idol0Bridge {
  getConfig(): Promise<BackendConfig>;
  onBackendStatus(cb: (status: BackendStatus) => void): () => void;
  retryBackend(): Promise<void>;
  getBackendLogs(): Promise<string[]>;
  retryDb(): Promise<void>;
  openExternal(url: string): Promise<OpenExternalResult>;
  openLogDir(path: string): Promise<void>;
  saveFile(options: { defaultPath?: string; content: string }): Promise<SaveFileResult>;
}

declare global {
  interface Window {
    idol0?: Idol0Bridge;
  }
}

export function hasBridge(): boolean {
  return typeof window !== "undefined" && typeof window.idol0 !== "undefined";
}

export function getBridge(): Idol0Bridge | undefined {
  return typeof window !== "undefined" ? window.idol0 : undefined;
}

/** 纯浏览器开发回退：从 Vite 环境变量读取后端配置。 */
function devConfig(): BackendConfig {
  const env = import.meta.env as Record<string, string | undefined>;
  return {
    baseUrl: env.VITE_BACKEND_URL ?? "http://127.0.0.1:8000",
    token: env.VITE_API_TOKEN ?? "",
  };
}

let cached: BackendConfig | null = null;

/** 获取后端配置：优先走 Electron 桥接，否则走开发回退。 */
export async function resolveBackendConfig(): Promise<BackendConfig> {
  if (cached) return cached;
  const bridge = getBridge();
  cached = bridge ? await bridge.getConfig() : devConfig();
  return cached;
}

export function resetBackendConfigCache(): void {
  cached = null;
}
