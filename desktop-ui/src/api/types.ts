/**
 * Strict TypeScript contracts mirroring `core/src/scholardesk/local_api.py`,
 * `rag_schemas.py`, `schemas.py`, and `eval_runner.py`.
 *
 * Every field name and literal union matches the Pydantic v2 models verbatim.
 */

export type DocType =
  | "lecture"
  | "paper"
  | "textbook"
  | "assignment"
  | "notes"
  | "syllabus"
  | "other";

export type SafeOpType = "move" | "rename" | "archive";
export type LeanVerdict = "ALLOW" | "BLOCK";
export type FileOpStatus = "PENDING" | "COMMITTED" | "ROLLED_BACK" | "BLOCKED" | "FAILED";
export type TopicSourceStage = "deterministic" | "local_llm" | "fallback";
export type GroundingStatus = "GROUNDED" | "REFUSED";
export type QAMode = "strict" | "hybrid";
export type StudyMessageRole = "user" | "assistant" | "tool" | "compaction_summary";
export type GateVerdict = "GROUNDED" | "REFUSED" | "NA";

export interface ApiErrorPayload {
  ok: false;
  code: string;
  error: string;
  result?: FileOpResult;
}

/* ---------- GET /health ---------- */

export interface HealthResponse {
  ok: true;
  status: "ok" | "degraded";
  db_ready: boolean;
  lancedb_ready: boolean;
  vault_ready: boolean;
  llm_ready: boolean;
  llm_url: string;
  vault_root: string;
  db_path: string;
  lancedb_dir: string;
  inbox_dir?: string;
  indexing?: boolean;
  ask_running?: boolean;
  document_count?: number;
  chunk_count?: number;
  web_fetch_enabled?: boolean;
  web_fetch_unlimited?: boolean;
  max_web_fetches_per_session?: number | null;
}

/* ---------- GET /topics & GET /taxonomy ---------- */

export interface TopicsResponse {
  ok: true;
  topics: string[];
}

export interface TaxonomyTopicItem {
  slug: string;
  label_en: string;
  label_vi: string;
}

export interface TaxonomyDomainGroup {
  domain: string;
  label_en: string;
  label_vi: string;
  topics: TaxonomyTopicItem[];
}

export interface TaxonomyResponse {
  ok: true;
  version: string;
  total_topics: number;
  domains: TaxonomyDomainGroup[];
}

/* ---------- POST /index, GET /index/status, POST /index/cancel ---------- */

export interface IndexRequest {
  rel_path?: string | null;
  subject?: string | null;
  force?: boolean;
  async_mode?: boolean;
}

export interface SkippedFileError {
  path: string;
  reason: string;
}

export type IndexJobStatus = "idle" | "running" | "done" | "cancelled" | "error";

export interface IndexAsyncStartResponse {
  ok: true;
  job_id: string;
  status: "running";
  running: true;
  already_running?: boolean;
}

export interface IndexStatusResponse {
  ok: true;
  job_id: string | null;
  running: boolean;
  status: IndexJobStatus;
  processed_files: number;
  total_files: number;
  indexed_files: number;
  reindexed_files: number;
  skipped_files: number;
  empty_files: number;
  pruned_dirs_count: number;
  ignored_unsupported_count: number;
  chunks_created: number;
  total_chunks: number;
  subjects: string[];
  files_per_sec: number;
  current_file: string;
  skipped_errors: SkippedFileError[];
  elapsed_ms: number;
  error: string | null;
}

export interface IndexCancelResponse {
  ok: true;
  cancelling: boolean;
  status: IndexJobStatus;
  job_id: string | null;
}

export interface IndexResponse {
  ok: true;
  indexed_count: number;
  reindexed_count: number;
  skipped_count: number;
  empty_count: number;
  chunks_written: number;
  total_chunks: number;
  subjects: string[];
  elapsed_ms?: number;
  pruned_dirs_count?: number;
  ignored_unsupported_count?: number;
  cancelled?: boolean;
  job_id?: string;
  status?: IndexJobStatus;
  skipped_errors?: SkippedFileError[];
}

/* ---------- POST /search ---------- */

export interface SearchRequest {
  query: string;
  subject?: string | null;
  topic?: string | null;
  top_k?: number;
  doc_type?: DocType | null;
}

export interface RetrievalHit {
  chunk_id: string;
  file_sha256: string;
  rel_path: string;
  filename: string;
  subject: string;
  doc_type: DocType;
  page_number: number;
  page_start: number;
  page_end: number;
  text: string;
  vector_score: number;
  bm25_score: number;
  rrf_score: number;
  rerank_score: number | null;
}

export interface SearchResponse {
  ok: true;
  subject: string;
  hits: RetrievalHit[];
}

/* ---------- POST /ask ---------- */

export interface ConversationTurn {
  question: string;
  answer: string;
}

export interface AskRequest {
  question: string;
  subject?: string | null;
  topic?: string | null;
  top_k?: number;
  llm_url?: string | null;
  session_id?: string | null;
  save_session?: boolean;
  min_threshold_x1000?: number | null;
  agentic?: boolean;
  mode?: QAMode;
  history?: ConversationTurn[];
  async_mode?: boolean;
  auto_supplement?: boolean;
}

export type AskJobStatus = "queued" | "running" | "done" | "cancelled" | "error";
export type AskJobStage =
  | "queued"
  | "retrieving"
  | "synthesizing"
  | "supplementing"
  | "done"
  | "cancelled"
  | "error";

export interface AskAsyncStartResponse {
  ok: true;
  job_id: string;
  status: AskJobStatus;
  stage: AskJobStage;
  running: true;
  mode: QAMode;
  subject: string;
}

export interface AskJobStatusResponse {
  ok: true;
  job_id: string;
  status: AskJobStatus;
  stage: AskJobStage;
  running: boolean;
  question: string;
  subject: string;
  mode: QAMode;
  elapsed_ms: number;
  result: AskResponse | null;
  error: string | null;
  error_code: string | null;
}

export interface AskCancelResponse {
  ok: true;
  job_id: string;
  cancelling: boolean;
  status: AskJobStatus;
}

export interface Citation {
  chunk_id: string;
  filename: string;
  rel_path: string;
  page_number: number;
  page_start: number;
  page_end: number;
  quote_span: string;
}

export interface GroundedAnswer {
  answer_markdown: string;
  citations: Citation[];
  confidence: number;
  refusal_reason: string | null;
  status: GroundingStatus;
  subject: string;
}

export interface QATrace {
  events: string[];
  subject: string;
  retrieved_chunk_ids: string[];
  top_rrf_score: number;
  cycles_used: number;
  gate_verdict: GroundingStatus;
}

export type AgentStepType =
  | "route"
  | "decompose"
  | "retrieve"
  | "evaluate"
  | "rewrite"
  | "verify";
export type AgentMode = "fast" | "agentic";

export interface AgentStepTrace {
  step_type: AgentStepType;
  queries: string[];
  chunks_found: number;
  note: string;
  elapsed_ms: number;
}

export interface AgentTrace {
  mode: AgentMode;
  iterations: number;
  rewritten: boolean;
  steps: AgentStepTrace[];
}

export type Zone3Source = "none" | "web" | "local_offline_fallback";

export interface AskResponse {
  ok: true;
  answer: GroundedAnswer;
  retrieved_count: number;
  session_id: string | null;
  trace: QATrace;
  agent_trace?: AgentTrace | null;
  mode?: QAMode;
  missing_aspects?: string[];
  can_use_local_supplement?: boolean;
  can_use_web_supplement?: boolean;
  remaining_web_quota?: number | null;
  web_supplement?: WebSupplementResponse | null;
  local_supplement?: LocalSupplementResponse | null;
  zone3_source?: Zone3Source;
  zone3_fallback_reason?: string | null;
  cache_hit?: boolean;
  cached?: boolean;
  elapsed_ms?: number;
  raw_question?: string | null;
  normalized_question?: string | null;
  query_rewritten?: boolean;
  normalize_ms?: number;
  stage_timings?: Record<string, number> | null;
}

export interface AskStreamSourcesEvent {
  sources: Citation[];
  retrieved_count: number;
  raw_question: string;
  normalized_question: string;
  query_rewritten: boolean;
  search_keywords?: string[];
  retrieval_ms?: number;
  cached?: boolean;
}

export interface AskStreamTokenEvent {
  delta: string;
  zone?: "vault" | "web" | "local" | "refused" | "cached";
}

export interface AskStreamErrorEvent {
  ok: false;
  code: string;
  error: string;
}

/* ---------- Dual-Mode Local & One-Way Web Supplements ---------- */

export interface LocalSupplementRequest {
  question: string;
  missing_aspects: string[];
  grounded_summary?: string | null;
  llm_url?: string | null;
}

export interface LocalSupplementResponse {
  ok: true;
  label: "UNVERIFIED_LOCAL_AI";
  text: string;
  warning: string;
  elapsed_ms: number;
}

export interface WebSource {
  title: string;
  domain: string;
  url: string;
  snippet: string;
  content?: string | null;
  deep_fetched?: boolean;
}

export interface WebPreviewRequest {
  question: string;
  missing_aspects: string[];
  session_id?: string | null;
  local_satisfied?: boolean;
}

export interface WebPreviewResponse {
  ok: true;
  allowed: boolean;
  sanitized_query: string;
  target_domains: string[];
  remaining_quota: number | null;
  reason: string;
}

export interface WebSupplementRequest {
  sanitized_query: string;
  confirmed: boolean;
  session_id?: string | null;
  question: string;
  missing_aspects: string[];
  llm_url?: string | null;
}

export interface WebSupplementResponse {
  ok: true;
  label: "WEB_EXTERNAL_UNVERIFIED";
  sanitized_query: string;
  summary: string;
  sources: WebSource[];
  deep_fetched_count?: number;
  remaining_quota: number | null;
  warning: string;
  elapsed_ms: number;
  search_ms?: number | null;
  deep_fetch_ms?: number | null;
  llm_ms?: number | null;
}

/* ---------- GET /documents/page ---------- */

export interface DocumentPageResponse {
  ok: true;
  rel_path: string;
  filename: string;
  title: string;
  local_path: string;
  page: number;
  total_pages: number;
  text: string;
}

export interface SaveInboxNoteRequest {
  title: string;
  content: string;
  inbox_dir?: string | null;
}

export interface SaveInboxNoteResponse {
  ok: true;
  filename: string;
  saved_path: string;
  inbox_dir: string;
}

/* ---------- GET /sessions & GET /sessions/{id} ---------- */

export interface StudySessionRecord {
  session_id: string;
  subject: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface StudyMessageRecord {
  message_id: string;
  session_id: string;
  turn_index: number;
  role: StudyMessageRole;
  content: string;
  citations: Citation[];
  chunk_ids: string[];
  gate_verdict: GateVerdict;
  created_at: string;
}

export interface SessionsListResponse {
  ok: true;
  sessions: StudySessionRecord[];
}

export interface SessionDetailResponse {
  ok: true;
  session_id: string;
  session: StudySessionRecord;
  messages: StudyMessageRecord[];
}

export interface DeleteSessionResponse {
  ok: true;
  deleted: true;
  session_id: string;
}

/* ---------- GET /evals & GET /evals/latest ---------- */

export interface EvalMetricsRecord {
  run_id: string;
  git_commit: string;
  model_id: string;
  prompt_hash: string;
  dataset_version: string;
  total_cases: number;
  citation_rate: number;
  search_before_answer_rate: number;
  refusal_accuracy: number;
  approval_before_move_rate: number;
  json_accuracy: number;
  avg_latency_ms: number;
  tokens_per_sec: number;
  peak_vram_mb: number;
  false_pass_count: number;
  created_at: string;
}

export interface EvalsListResponse {
  ok: true;
  runs: EvalMetricsRecord[];
}

export interface LatestEvalResponse {
  ok: true;
  latest: EvalMetricsRecord | null;
}

/* ---------- POST /triage/preview & POST /triage/execute ---------- */

export type TriageJobStatus = "idle" | "running" | "done" | "cancelled" | "error";

export interface TriagePreviewRequest {
  mode?: "direct" | "course" | "topic";
  scope?: "inbox" | "vault" | "dir" | null;
  src_rel_path?: string | null;
  dst_rel_path?: string | null;
  file_sha256?: string | null;
  op_type?: SafeOpType;
  rename?: boolean;
  source_dir?: string | null;
  inbox_dir?: string | null;
  use_llm?: boolean;
  llm_url?: string | null;
  taxonomy?: Record<string, Record<string, number> | string[]> | null;
  max_files?: number;
  async_mode?: boolean;
}

export interface TriagePreviewAsyncStartResponse {
  ok: true;
  job_id: string;
  status: "running";
  running: true;
  already_running?: boolean;
}

export interface TriageStatusResponse {
  ok: true;
  job_id: string | null;
  running: boolean;
  status: TriageJobStatus;
  processed_files: number;
  total_files: number;
  llm_escalated_count: number;
  llm_cached_hits: number;
  llm_batches_done: number;
  llm_batches_total: number;
  current_file: string;
  result: TriageTopicPreviewResponse | null;
  error: string | null;
  elapsed_ms: number;
}

export interface TriageCancelResponse {
  ok: true;
  cancelling: boolean;
  status: TriageJobStatus;
  job_id: string | null;
}

export interface MoveDiff {
  before: string;
  after: string;
}

export interface MoveDiffPreview {
  collision: boolean;
  diff: MoveDiff | null;
  error: string | null;
  lean_verdict: LeanVerdict;
  requires_human_approval: boolean;
}

export interface TopicProposalItem {
  confidence: number;
  dst_rel_path: string;
  file_sha256: string;
  op_type: SafeOpType;
  preview: MoveDiffPreview;
  proposed_filename: string;
  reason: string;
  source_stage: TopicSourceStage;
  src_rel_path: string;
  topic_slug: string;
  topic_domain?: string;
  topic_label_en?: string;
  topic_label_vi?: string;
  external_source?: boolean;
  external_source_rel_path?: string;
  inbox_dir?: string;
}

export interface TriageTopicPreviewResponse {
  ok: true;
  mode: "topic";
  already_organized: number;
  rename: boolean;
  proposals: TopicProposalItem[];
  preview?: MoveDiffPreview;
  skipped_errors?: SkippedFileError[];
  warnings?: SkippedFileError[];
  total_candidates?: number;
  truncated?: boolean;
  pruned_dirs_count?: number;
  ignored_unsupported_count?: number;
  llm_escalated_count?: number;
  llm_cached_hits?: number;
  llm_batches_done?: number;
  llm_batches_total?: number;
  elapsed_ms?: number;
  cancelled?: boolean;
}

export interface TriageDirectPreviewResponse {
  ok: true;
  preview: MoveDiffPreview;
}

export interface TriageExecuteRequest {
  approval_token: string;
  src_rel_path: string;
  dst_rel_path: string;
  file_sha256: string;
  human_approved: boolean;
  op_type?: SafeOpType;
  mode?: "direct" | "course" | "topic";
  rename?: boolean;
  inbox_dir?: string | null;
}

export interface FileOpResult {
  code: string | null;
  error: string | null;
  op_id: string | null;
  restored_rel_path: string | null;
  rollback_ready: boolean | null;
  status: FileOpStatus;
}

export interface TriageExecuteResponse {
  ok: true;
  result: FileOpResult;
}

/* ---------- POST /triage/approve ---------- */

export interface TriageApproveRequest {
  src_rel_path: string;
  dst_rel_path: string;
  file_sha256?: string | null;
  op_type?: SafeOpType;
  human_confirmed: boolean;
  inbox_dir?: string | null;
  external_source_rel_path?: string | null;
}

export interface TriageApproveResponse {
  ok: true;
  approval_token: string;
  file_sha256: string;
  preview: MoveDiffPreview;
}

/* ---------- POST /triage/undo ---------- */

export interface TriageUndoRequest {
  op_id?: string | null;
}

export interface TriageUndoResponse {
  ok: true;
  result: FileOpResult;
}

/* ---------- GET /file-ops/history ---------- */

export interface FileOpHistoryEntry {
  op_id: string;
  file_sha256: string;
  op_type: SafeOpType | "rollback";
  src_rel_path: string;
  dst_rel_path: string;
  lean_verdict: LeanVerdict;
  human_approved: boolean;
  status: FileOpStatus;
  error_detail: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface FileOpsHistoryResponse {
  ok: true;
  operations: FileOpHistoryEntry[];
}

/* ---------- GET /models/catalog ---------- */

export type ModelPresetId = "qwen2.5-3b" | "qwen2.5-7b" | "qwen2.5-14b";

export interface HardwareProfile {
  ram_gb: number;
  gpu_detected: boolean;
  gpu_name: string | null;
  gpu_vram_gb: number | null;
}

export interface ModelPreset {
  id: ModelPresetId;
  name: string;
  quant: string;
  filename: string;
  size_gb: number;
  min_ram_gb: number;
  min_vram_gb: number;
  tier_label_en: string;
  tier_label_vi: string;
  hardware_note_en: string;
  hardware_note_vi: string;
  installed: boolean;
  active: boolean;
  recommended: boolean;
  local_path: string | null;
}

export interface ModelCatalogResponse {
  ok: true;
  hardware: HardwareProfile;
  recommended_model_id: ModelPresetId;
  active_model_path: string | null;
  models_dir: string;
  models: ModelPreset[];
}

/* ---------- /chat/sessions (Multi-Turn Chatbot Sessions) ---------- */

export interface ChatSessionRecord {
  id: string;
  title: string;
  subject: string;
  rolling_summary: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ChatMessageRecord {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  raw_question: string;
  normalized_question: string;
  response: AskResponse | null;
  created_at: string;
}

export interface ChatSessionsListResponse {
  ok: true;
  sessions: ChatSessionRecord[];
}

export interface ChatSessionCreateResponse {
  ok: true;
  session: ChatSessionRecord;
}

export interface ChatSessionDetailResponse {
  ok: true;
  session_id: string;
  session: ChatSessionRecord;
  messages: ChatMessageRecord[];
}

export interface ChatSessionRenameResponse {
  ok: true;
  session: ChatSessionRecord;
}

export interface ChatSessionDeleteResponse {
  ok: true;
  deleted: true;
  session_id: string;
}
