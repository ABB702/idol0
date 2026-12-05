// 具体 API 端点封装，按后端路由分组。各 store / view 通过这里调用后端。

import { get, post, put, patch, del, openSse } from "./client";
import type {
  BuildStatus,
  Conversation,
  EvalStats,
  HealthResponse,
  InitialBuildSettings,
  KbOverview,
  LogDirResponse,
  LlmTestResult,
  Message,
  ModelActionResult,
  ModelKey,
  ModelSelftestResult,
  ModelStatus,
  ReportListResponse,
  Settings,
  StoredReport,
  TraceResponse,
  UpdateRun,
} from "./types";
import type { SseEvent } from "./sse";

// --------------------------------------------------------------------------- 健康

export const getHealth = () => get<HealthResponse>("/health");

// --------------------------------------------------------------------------- 设置与日志

export const getSettings = () => get<Settings>("/settings");
export const saveSettings = (body: Record<string, unknown>) => put<Settings>("/settings", body);
export const testLlm = (body: { api_key?: string; base_url?: string; model?: string }) =>
  post<LlmTestResult>("/settings/llm/test", body);
export const getLogDir = () => get<LogDirResponse>("/logs/dir");

// --------------------------------------------------------------------------- 本地模型

export const listModels = () => get<{ models: ModelStatus[] }>("/models");
export const modelDownload = (key: ModelKey, source?: string) =>
  post<ModelActionResult>(`/models/${key}/download`, source ? { source } : undefined);
export const modelPause = (key: ModelKey) => post<ModelActionResult>(`/models/${key}/pause`);
export const modelResume = (key: ModelKey, source?: string) =>
  post<ModelActionResult>(`/models/${key}/resume`, source ? { source } : undefined);
export const modelRedownload = (key: ModelKey, source?: string) =>
  post<ModelActionResult>(`/models/${key}/redownload`, source ? { source } : undefined);
export const modelReload = (key: ModelKey) => post<ModelActionResult>(`/models/${key}/reload`);
export const modelSelftest = (key: ModelKey) => post<ModelSelftestResult>(`/models/${key}/selftest`);

// --------------------------------------------------------------------------- 会话

export const listConversations = () => get<{ conversations: Conversation[] }>("/conversations");
export const createConversation = (title?: string) =>
  post<Conversation>("/conversations", title ? { title } : {});
export const renameConversation = (id: string, title: string) =>
  patch<Conversation>(`/conversations/${id}`, { title });
export const deleteConversation = (id: string) => del<void>(`/conversations/${id}`);
export const listMessages = (id: string) =>
  get<{ messages: Message[] }>(`/conversations/${id}/messages`);

// --------------------------------------------------------------------------- 聊天 SSE

export const sendMessage = (
  conversationId: string,
  content: string,
  forceRetrieval: boolean,
  signal?: AbortSignal,
): Promise<AsyncGenerator<SseEvent>> =>
  openSse(`/conversations/${conversationId}/messages`, {
    method: "POST",
    body: { content, force_retrieval: forceRetrieval },
    signal,
  });

export const retryMessage = (messageId: string, signal?: AbortSignal): Promise<AsyncGenerator<SseEvent>> =>
  openSse(`/messages/${messageId}/retry`, { method: "POST", signal });

export const stopMessage = (messageId: string) =>
  post<{ stopped: boolean }>(`/messages/${messageId}/stop`);

// --------------------------------------------------------------------------- 评测与轨迹

export const evaluateMessage = (messageId: string) =>
  post<{ state: string }>(`/messages/${messageId}/evaluate`);
export const getEvalStats = () => get<EvalStats>("/evaluations/stats");
export const getTrace = (messageId: string) => get<TraceResponse>(`/messages/${messageId}/trace`);

// --------------------------------------------------------------------------- 知识库与更新

export const getKbOverview = () => get<KbOverview>("/kb/overview");
export const getBuildStatus = () => get<BuildStatus>("/kb/build");
export const saveBuildConfig = (sites: Record<string, unknown>) =>
  put<{ config: InitialBuildSettings; sites: string[] }>("/kb/build", sites);
export const rebuildKb = () => post<{ run_id: string }>("/kb/build/rebuild");
export const listUpdates = (kind?: "daily" | "initial", limit = 50) => {
  const qs = new URLSearchParams();
  if (kind) qs.set("kind", kind);
  qs.set("limit", String(limit));
  return get<{ runs: UpdateRun[] }>(`/updates?${qs.toString()}`);
};
export const runUpdate = () => post<{ run: UpdateRun }>("/updates/run");

// --------------------------------------------------------------------------- 日报

export const listReports = (kind?: "daily" | "initial") =>
  get<ReportListResponse>(kind ? `/reports?kind=${kind}` : "/reports");
export const getReport = (date: string, kind?: "daily" | "initial") =>
  get<StoredReport>(kind ? `/reports/${date}?kind=${kind}` : `/reports/${date}`);
export const regenerateSummary = (date: string) =>
  post<StoredReport>(`/reports/${date}/regenerate-summary`);
export const exportReport = (date: string, path: string, kind?: "daily" | "initial") =>
  post<{ path: string; bytes: number }>(
    kind ? `/reports/${date}/export?kind=${kind}` : `/reports/${date}/export`,
    { path },
  );
export const markReportViewed = (date: string, kind?: "daily" | "initial") =>
  post<{ unviewed: number }>(kind ? `/reports/${date}/viewed?kind=${kind}` : `/reports/${date}/viewed`);
