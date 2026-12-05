// 与后端 FastAPI 对齐的 TypeScript 类型定义。
// 字段命名保持后端 JSON 原样（snake_case），不做转换。

// --------------------------------------------------------------------------- 通用

/** 后端统一错误响应体：HTTPException(detail={code, message, ...extra})。 */
export interface ApiErrorDetail {
  code: string;
  message: string;
  // 具体错误可能带的额外字段（如 409 的 completed_at、校验错误的 errors 列表等）
  [key: string]: unknown;
}

/** 逐字段校验错误（PUT /settings、PUT /kb/build 的 422）。 */
export interface FieldError {
  field: string;
  code: string; // required / too_long / too_many / out_of_range / invalid_type / invalid_format / relation / unknown_field
  message: string;
}

export interface ValidationErrorBody {
  code: "validation_failed";
  errors: FieldError[];
}

// --------------------------------------------------------------------------- 健康检查

export interface HealthResponse {
  status: "ok";
  db: { ok: boolean; host: string | null; port: number | null; name: string | null; user: string | null };
  pg_jieba: { ok: boolean };
  log_write_ok: boolean;
  version: string;
}

// --------------------------------------------------------------------------- 设置

export interface DeepSeekSettings {
  api_key: string; // 掩码显示
  api_key_configured: boolean;
  base_url: string;
  model: string;
}

export interface ChunkingSettings {
  parent_max: number;
  child_max: number;
  overlap: number;
}

export interface RetrievalSettings {
  top_n: number;
  top_k: number;
  rerank_threshold: number | null;
  context_char_budget: number;
}

export interface SiteBuildSettings {
  path_prefix: string;
  path_keywords: string[];
  max_depth: number;
  max_pages: number;
}

export interface InitialBuildSettings {
  sites: Record<string, SiteBuildSettings>;
}

export interface CleaningSettings {
  similarity_threshold: number;
  noise_phrases: string[];
  tracking_params: string[];
}

export interface ScheduleSettings {
  time: string; // HH:MM
}

export interface UiSettings {
  debug_display: boolean;
}

export interface Settings {
  deepseek: DeepSeekSettings;
  chunking: ChunkingSettings;
  retrieval: RetrievalSettings;
  initial_build: InitialBuildSettings;
  cleaning: CleaningSettings;
  schedule: ScheduleSettings;
  ui: UiSettings;
}

export interface LlmTestResult {
  ok: boolean;
  category?: string; // 失败原因类别
  message?: string;
  [key: string]: unknown;
}

// --------------------------------------------------------------------------- 本地模型

export type ModelKey = "bge-m3" | "bge-reranker-v2-m3";

/** 后端 LocalModelState 的取值（中文显示名）。 */
export type ModelState =
  | "未下载"
  | "下载中"
  | "下载已暂停"
  | "文件损坏"
  | "已下载未加载"
  | "加载中"
  | "已就绪"
  | "加载失败";

export type DownloadSource = "ModelScope" | "hf-mirror" | "Hugging Face 官方";

export interface ModelStatus {
  model: ModelKey;
  path: string;
  state: ModelState;
  queued: boolean;
  source: DownloadSource | null;
  phase: string | null;
  device: string | null;
  device_name: string | null;
  load_ms: number | null;
  gpu_failure: string | null;
  failure: { category: string; message: string } | null;
  corrupted_files: string[];
  disk_shortage: { required_mb: number; available_mb: number } | null;
  total_mb: number | null;
  pending_mb: number | null;
}

export interface ModelActionResult {
  accepted: boolean;
  model: ModelStatus;
}

export interface ModelSelftestResult {
  ok: boolean;
  category?: string;
  device?: string;
  load_ms?: number;
  message?: string;
  [key: string]: unknown;
}

// --------------------------------------------------------------------------- 会话与消息

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export type MessageRole = "user" | "assistant";
export type AnswerPath = "direct" | "kb" | null;
export type MessageStatus = "completed" | "interrupted" | "failed" | "generating" | null;
export type RetrievalStatus = "ok" | "empty" | "failed" | null;

export interface Citation {
  n: number;
  parent_chunk_id: string;
  title: string;
  site: string;
  url: string;
  content: string;
}

export interface EvaluationResultPayload {
  // 6 个维度分数（两位小数字符串）与各自理由
  correctness: string;
  correctness_reason: string;
  groundedness: string;
  groundedness_reason: string;
  relevance: string;
  relevance_reason: string;
  completeness: string;
  completeness_reason: string;
  unsupported_claim: string;
  unsupported_claim_reason: string;
  conflict_disclosure: string;
  conflict_disclosure_reason: string;
}

export type EvaluationState = "running" | "completed" | "failed" | "not_evaluated";
export type NotEvaluatedReason = "no_context" | "incomplete" | "pending";

export interface Evaluation {
  state: EvaluationState;
  reason?: NotEvaluatedReason;
  result?: EvaluationResultPayload;
}

export interface Message {
  id: string;
  seq: number;
  conversation_id: string;
  role: MessageRole;
  content: string;
  created_at: string;
  reply_to: string | null;
  status: MessageStatus;
  answer_path: AnswerPath;
  route_source: string | null;
  retrieval_status: RetrievalStatus;
  error_category: string | null;
  error_message: string | null;
  citations: Citation[];
  evaluation: Evaluation | null;
}

// --------------------------------------------------------------------------- 评测统计

export interface EvalWindowStats {
  days: number;
  count: number;
  averages: Record<string, string | null>;
}

export interface EvalStats {
  last_7_days: EvalWindowStats;
  last_30_days: EvalWindowStats;
}

// --------------------------------------------------------------------------- 执行轨迹

export interface TraceStep {
  idx: number;
  name: string;
  started_at: string;
  duration_ms: number;
  status: string; // success / failed / skipped
  error: string | null;
  detail: Record<string, unknown> | null;
}

export interface TraceResponse {
  message_id: string;
  trace: { id: string; created_at: string } | null;
  steps: TraceStep[];
}

// --------------------------------------------------------------------------- 知识库与更新

export interface KbTopicStats {
  documents: number;
  child_chunks: number;
}

export interface KbOverview {
  total_documents: number;
  total_child_chunks: number;
  by_topic: Record<string, KbTopicStats>;
  by_site: Record<string, number>;
}

export type BuildState = "not_started" | "waiting" | "running" | "completed";

export interface UpdateRun {
  id: string;
  kind: "daily" | "initial";
  trigger: string;
  run_date: string;
  status: string; // running / completed / partial / failed / interrupted
  started_at: string;
  ended_at: string | null;
  failure_reason: string | null;
  progress: Record<string, unknown>;
}

export interface BuildStatus {
  state: BuildState;
  embedding_ready: boolean;
  completed_at: string | null;
  run: UpdateRun | null;
  progress: Record<string, unknown> | null;
  config: InitialBuildSettings;
}

export type UpdateRunRejectCode =
  | "already_done_today"
  | "initial_not_done"
  | "embedding_not_ready"
  | "task_running";

// --------------------------------------------------------------------------- 日报

export interface ReportListItem {
  id: string;
  kind: "daily" | "initial";
  date: string;
  status: string;
  summary_status: string;
  total_docs: number;
  ended_at: string;
  viewed_at: string | null;
}

export interface ReportListResponse {
  unviewed: number;
  reports: ReportListItem[];
}

export interface StoredReport {
  id: string;
  viewed_at: string | null;
  created_at: string;
  report: Record<string, unknown>;
}

// --------------------------------------------------------------------------- 日志

export interface LogDirResponse {
  path: string;
  log_write_ok: boolean;
}
