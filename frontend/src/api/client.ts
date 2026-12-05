// HTTP 客户端：注入 Authorization: Bearer，统一错误映射，封装 SSE 流。
// 后端所有业务接口在 /api 前缀下；Host 头由浏览器 / Electron 自动带上 127.0.0.1:<port>。

import { resolveBackendConfig } from "./bridge";
import type { ApiErrorDetail } from "./types";
import { readSseStream, type SseEvent } from "./sse";

/** 后端返回的结构化错误（detail.code / detail.message / 额外字段）。 */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: ApiErrorDetail | null;

  constructor(status: number, detail: ApiErrorDetail | null, fallback?: string) {
    super(detail?.message ?? fallback ?? `请求失败（HTTP ${status}）`);
    this.name = "ApiError";
    this.status = status;
    this.code = detail?.code ?? "http_error";
    this.detail = detail;
  }
}

/** 网络 / 连接层错误（后端不可达、断网）。 */
export class NetworkError extends Error {
  constructor(message = "无法连接到后端") {
    super(message);
    this.name = "NetworkError";
  }
}

async function buildUrl(path: string): Promise<string> {
  const { baseUrl } = await resolveBackendConfig();
  const base = baseUrl.replace(/\/$/, "");
  const suffix = path.startsWith("/") ? path : `/${path}`;
  return `${base}/api${suffix}`;
}

async function authHeaders(extra?: HeadersInit): Promise<Headers> {
  const { token } = await resolveBackendConfig();
  const headers = new Headers(extra);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  return headers;
}

/** 把非 2xx 响应映射为 ApiError。 */
export async function toApiError(res: Response): Promise<ApiError> {
  let detail: ApiErrorDetail | null = null;
  try {
    const body = await res.json();
    detail = (body?.detail ?? body) as ApiErrorDetail;
  } catch {
    detail = null;
  }
  return new ApiError(res.status, detail);
}

interface RequestOptions {
  method?: string;
  body?: unknown;
  signal?: AbortSignal;
}

async function doFetch(path: string, opts: RequestOptions = {}): Promise<Response> {
  const url = await buildUrl(path);
  const headers = await authHeaders(
    opts.body !== undefined ? { "Content-Type": "application/json" } : undefined,
  );
  try {
    return await fetch(url, {
      method: opts.method ?? "GET",
      headers,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal: opts.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new NetworkError();
  }
}

/** 发起 JSON 请求，返回解析后的响应体；非 2xx 抛 ApiError。 */
export async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const res = await doFetch(path, opts);
  if (!res.ok) throw await toApiError(res);
  if (res.status === 204) return undefined as T;
  const text = await res.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

export const get = <T>(path: string, signal?: AbortSignal) => request<T>(path, { signal });
export const post = <T>(path: string, body?: unknown, signal?: AbortSignal) =>
  request<T>(path, { method: "POST", body, signal });
export const put = <T>(path: string, body?: unknown, signal?: AbortSignal) =>
  request<T>(path, { method: "PUT", body, signal });
export const patch = <T>(path: string, body?: unknown, signal?: AbortSignal) =>
  request<T>(path, { method: "PATCH", body, signal });
export const del = <T>(path: string, signal?: AbortSignal) =>
  request<T>(path, { method: "DELETE", signal });

/**
 * 打开一个 SSE 流（聊天、重试、全局事件）。
 * 返回异步事件迭代器；非 2xx 在建立前抛 ApiError（如 400 无 Key、401 鉴权、409）。
 */
export async function openSse(
  path: string,
  opts: { method?: string; body?: unknown; signal?: AbortSignal } = {},
): Promise<AsyncGenerator<SseEvent>> {
  const url = await buildUrl(path);
  const headers = await authHeaders({ Accept: "text/event-stream" });
  if (opts.body !== undefined) headers.set("Content-Type", "application/json");
  let res: Response;
  try {
    res = await fetch(url, {
      method: opts.method ?? "GET",
      headers,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal: opts.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new NetworkError();
  }
  if (!res.ok) throw await toApiError(res);
  if (!res.body) throw new NetworkError("响应没有可读的流");
  return readSseStream(res.body, opts.signal);
}
