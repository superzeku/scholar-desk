/**
 * Local-LLM-aware loopback-only HTTP client for `sdesk serve`.
 *
 * Security & Runtime Contract:
 * - Strictly targets loopback (`127.0.0.1`, `localhost`, `[::1]`) or relative `/api` Vite dev proxy.
 * - Fast-fail timeout (3000ms) for `/health` and quick read queries.
 * - Long timeout (120000ms) for `/ask` and LLM-assisted triage operations.
 * - Supports `AbortController` cancellation for local `llama-server` (`-np 1`).
 * - Zero fake/mock runtime data; missing backend endpoints are exposed as typed stubs.
 */

import type {
  ApiErrorPayload,
  AskAsyncStartResponse,
  AskCancelResponse,
  AskJobStatusResponse,
  AskRequest,
  AskResponse,
  AskStreamErrorEvent,
  AskStreamSourcesEvent,
  AskStreamTokenEvent,
  ChatSessionCreateResponse,
  ChatSessionDeleteResponse,
  ChatSessionDetailResponse,
  ChatSessionRenameResponse,
  ChatSessionsListResponse,
  DeleteSessionResponse,
  DocumentPageResponse,
  EvalsListResponse,
  FileOpsHistoryResponse,
  HealthResponse,
  IndexAsyncStartResponse,
  IndexCancelResponse,
  IndexRequest,
  IndexResponse,
  IndexStatusResponse,
  LatestEvalResponse,
  LocalSupplementRequest,
  LocalSupplementResponse,
  ModelCatalogResponse,
  SaveInboxNoteRequest,
  SaveInboxNoteResponse,
  SearchRequest,
  SearchResponse,
  SessionDetailResponse,
  SessionsListResponse,
  TaxonomyResponse,
  TopicsResponse,
  TriageApproveRequest,
  TriageApproveResponse,
  TriageCancelResponse,
  TriageExecuteRequest,
  TriageExecuteResponse,
  TriagePreviewAsyncStartResponse,
  TriagePreviewRequest,
  TriageStatusResponse,
  TriageTopicPreviewResponse,
  TriageUndoRequest,
  TriageUndoResponse,
  WebPreviewRequest,
  WebPreviewResponse,
  WebSupplementRequest,
  WebSupplementResponse,
} from "./types";

export const DEFAULT_API_BASE = (import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8765").replace(
  /\/+$/,
  ""
);

export const HEALTH_TIMEOUT_MS = 3_000;
export const FAST_READ_TIMEOUT_MS = 10_000;
export const LLM_TIMEOUT_MS = 120_000;

export class ApiClientError extends Error {
  readonly code: string;
  readonly status: number | null;
  readonly userMessageVi: string;
  readonly isAborted: boolean;
  readonly isOffline: boolean;
  readonly isTimeout: boolean;

  constructor(params: {
    code: string;
    message: string;
    userMessageVi: string;
    status?: number | null;
    isAborted?: boolean;
    isOffline?: boolean;
    isTimeout?: boolean;
  }) {
    super(params.message);
    this.name = "ApiClientError";
    this.code = params.code;
    this.status = params.status ?? null;
    this.userMessageVi = params.userMessageVi;
    this.isAborted = params.isAborted ?? false;
    this.isOffline = params.isOffline ?? false;
    this.isTimeout = params.isTimeout ?? false;
  }
}

export function assertLoopbackApiBase(rawBase: string): string {
  const trimmed = rawBase.trim().replace(/\/+$/, "");
  if (!trimmed) {
    return DEFAULT_API_BASE;
  }
  // Allow relative `/api` proxy path during local Vite development.
  if (trimmed.startsWith("/")) {
    return trimmed;
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new ApiClientError({
      code: "INVALID_API_BASE",
      message: `Invalid API base URL: ${rawBase}`,
      userMessageVi: "Địa chỉ máy chủ cục bộ không hợp lệ. Chỉ chấp nhận 127.0.0.1 hoặc localhost.",
    });
  }
  const hostname = parsed.hostname.toLowerCase();
  const isLoopback = hostname === "127.0.0.1" || hostname === "localhost" || hostname === "::1";
  if ((parsed.protocol !== "http:" && parsed.protocol !== "https:") || !isLoopback) {
    throw new ApiClientError({
      code: "LOOPBACK_ONLY",
      message: `Blocked non-loopback URL: ${rawBase}`,
      userMessageVi:
        "ScholarDesk chỉ hoạt động 100% ngoại tuyến trên máy cục bộ (127.0.0.1 hoặc localhost).",
    });
  }
  return trimmed;
}

function mapServerErrorToVietnamese(code: string, fallback: string, status: number): string {
  switch (code) {
    case "SUBJECT_FILTER_REQUIRED":
      return "Vui lòng nhập chủ đề hoặc mã môn học trước khi tìm kiếm / hỏi đáp.";
    case "DB_NOT_INITIALIZED":
      return "Cơ sở dữ liệu SQLite chưa được khởi tạo. Hãy chạy lệnh `sdesk init` trước.";
    case "LOCAL_EMBEDDER_UNAVAILABLE":
      return "Dịch vụ tạo vector (embedder) cục bộ chưa sẵn sàng. Hãy kiểm tra lại máy chủ cục bộ.";
    case "APPROVAL_TOKEN_INVALID":
      return "Mã xác nhận Ring-4 chưa hợp lệ hoặc chưa được máy chủ cấp phát. Thao tác bị chặn an toàn.";
    case "VAULT_JAIL_VIOLATION":
      return "Đường dẫn nằm ngoài thư mục Vault được phép. Hệ thống đã chặn để bảo vệ dữ liệu.";
    case "SUBJECT_MISMATCH":
      return "Phiên học hiện tại đang gắn với một chủ đề khác. Hãy tạo phiên mới cho chủ đề này.";
    case "SESSION_NOT_FOUND":
      return "Không tìm thấy phiên học được yêu cầu trong cơ sở dữ liệu.";
    case "FILE_NOT_FOUND":
    case "DIR_NOT_FOUND":
      return "Không tìm thấy tệp hoặc thư mục trong Vault.";
    case "MOVE_BLOCKED":
      return `Thao tác di chuyển bị chặn bởi lớp bảo vệ: ${fallback}`;
    case "WEB_FETCH_DISABLED":
      return "Tra cứu Web 1 chiều đang tắt. Hãy bật tùy chọn này trong mục Hệ thống nếu muốn dùng.";
    case "WEB_CONFIRMATION_REQUIRED":
      return "Cần xác nhận từ khóa trước khi kéo dữ liệu Web.";
    case "JOB_NOT_FOUND":
      return "Không tìm thấy tác vụ hỏi đáp nền tương ứng (máy chủ có thể vừa khởi động lại).";
    case "USER_CANCELLED":
      return "Bạn đã dừng yêu cầu đang chạy.";
    case "UNSAFE_OUTBOUND_QUERY":
      return "Không thể trích xuất cụm từ khóa học thuật an toàn sau khi lọc thông tin cục bộ.";
    case "NO_INTERNET":
      return "Không có kết nối Internet hoặc không thể truy cập nguồn học thuật được phép.";
    case "LLM_UNAVAILABLE":
      return "Máy chủ AI cục bộ (llama-server) hiện không khả dụng. Hãy khởi động trong mục Hệ thống.";
    default:
      if (status >= 500) {
        return `Máy chủ cục bộ gặp sự cố (HTTP ${status}): ${fallback}`;
      }
      return fallback || `Yêu cầu không hợp lệ (HTTP ${status}).`;
  }
}

interface RequestOptions {
  apiBase?: string;
  method: "GET" | "POST" | "PATCH" | "DELETE";
  path: string;
  body?: unknown;
  timeoutMs: number;
  isLlmRequest?: boolean;
  signal?: AbortSignal;
}

async function requestJson<T>(opts: RequestOptions): Promise<T> {
  const base = assertLoopbackApiBase(opts.apiBase ?? DEFAULT_API_BASE);
  const url = `${base}${opts.path.startsWith("/") ? opts.path : `/${opts.path}`}`;

  const controller = new AbortController();
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, opts.timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (opts.signal) {
    if (opts.signal.aborted) {
      window.clearTimeout(timer);
      throw new ApiClientError({
        code: "USER_ABORTED",
        message: "Request cancelled by user.",
        userMessageVi: "Bạn đã dừng yêu cầu đang chạy.",
        isAborted: true,
      });
    }
    opts.signal.addEventListener("abort", onExternalAbort, { once: true });
  }

  try {
    const response = await fetch(url, {
      method: opts.method,
      headers: opts.body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
      signal: controller.signal,
    });

    const text = await response.text();
    let parsed: unknown = null;
    if (text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        throw new ApiClientError({
          code: "INVALID_RESPONSE_JSON",
          status: response.status,
          message: `Non-JSON response from ${url} (HTTP ${response.status})`,
          userMessageVi: `Máy chủ trả về dữ liệu không phải JSON (HTTP ${response.status}).`,
        });
      }
    }

    if (!response.ok) {
      const errObj = (parsed ?? {}) as Partial<ApiErrorPayload>;
      const code = typeof errObj.code === "string" ? errObj.code : `HTTP_${response.status}`;
      const detail = typeof errObj.error === "string" ? errObj.error : response.statusText;
      throw new ApiClientError({
        code,
        status: response.status,
        message: `${code}: ${detail}`,
        userMessageVi: mapServerErrorToVietnamese(code, detail, response.status),
      });
    }

    return parsed as T;
  } catch (err: unknown) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      if (timedOut) {
        const timeoutSeconds = Math.max(1, Math.round(opts.timeoutMs / 1000));
        throw new ApiClientError({
          code: "REQUEST_TIMEOUT",
          message: `Request timed out after ${opts.timeoutMs}ms`,
          userMessageVi: opts.isLlmRequest
            ? `Yêu cầu AI cục bộ quá thời gian chờ (${timeoutSeconds} giây). Hãy kiểm tra xem \`llama-server\` cục bộ có đang bận hoặc chưa khởi chạy không.`
            : `Yêu cầu tới máy chủ cục bộ \`sdesk serve\` quá thời gian chờ (${timeoutSeconds} giây). Hãy thử giảm phạm vi quét hoặc dùng lập chỉ mục nền.`,
          isTimeout: true,
        });
      }
      throw new ApiClientError({
        code: "USER_ABORTED",
        message: "Request cancelled by user.",
        userMessageVi: "Bạn đã dừng yêu cầu đang chạy.",
        isAborted: true,
      });
    }

    throw new ApiClientError({
      code: "BACKEND_UNREACHABLE",
      message: err instanceof Error ? err.message : "Network error",
      userMessageVi:
        "Không thể kết nối tới máy chủ cục bộ `sdesk serve` (127.0.0.1:8765). Hãy đảm bảo backend đang chạy (hoặc bật proxy `/api` khi dev nếu trình duyệt chặn CORS).",
      isOffline: true,
    });
  } finally {
    window.clearTimeout(timer);
    if (opts.signal) {
      opts.signal.removeEventListener("abort", onExternalAbort);
    }
  }
}

/* ---------- Verified Real Endpoints in `local_api.py` ---------- */

export function getHealth(apiBase?: string, signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>({
    apiBase,
    method: "GET",
    path: "/health",
    timeoutMs: HEALTH_TIMEOUT_MS,
    signal,
  });
}

function sleepMs(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve();
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve();
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/**
 * Poll `GET /health` with short backoff up to `maxWaitMs` (default 8s) so
 * freshly restarted `sdesk-server.exe` / `llama-server.exe` processes can finish booting
 * without flashing a false-positive connection error.
 */
export async function pollHealthUntilReady(
  apiBase?: string,
  options?: { maxWaitMs?: number; signal?: AbortSignal }
): Promise<HealthResponse> {
  const maxWaitMs = options?.maxWaitMs ?? 8_000;
  const signal = options?.signal;
  const deadline = Date.now() + maxWaitMs;
  const backoffStepsMs = [400, 600, 800, 1_000, 1_200];
  let attempt = 0;
  let lastError: unknown = null;

  while (true) {
    if (signal?.aborted) {
      throw new ApiClientError({
        code: "REQUEST_ABORTED",
        message: "Health polling aborted",
        userMessageVi: "Đã hủy kiểm tra dịch vụ nền.",
        isAborted: true,
      });
    }
    try {
      return await getHealth(apiBase, signal);
    } catch (err: unknown) {
      lastError = err;
      const remaining = deadline - Date.now();
      if (remaining <= 0) {
        throw lastError;
      }
      const delay = backoffStepsMs[Math.min(attempt, backoffStepsMs.length - 1)] ?? 1_200;
      attempt += 1;
      await sleepMs(Math.min(delay, remaining), signal);
    }
  }
}

export function postSearch(
  payload: SearchRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<SearchResponse> {
  return requestJson<SearchResponse>({
    apiBase,
    method: "POST",
    path: "/search",
    body: payload,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function postAsk(
  payload: AskRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<AskResponse> {
  return requestJson<AskResponse>({
    apiBase,
    method: "POST",
    path: "/ask",
    body: { ...payload, async_mode: false },
    timeoutMs: LLM_TIMEOUT_MS,
    isLlmRequest: true,
    signal,
  });
}

export function postAskAsync(
  payload: AskRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<AskAsyncStartResponse> {
  return requestJson<AskAsyncStartResponse>({
    apiBase,
    method: "POST",
    path: "/ask",
    body: { ...payload, async_mode: true },
    timeoutMs: FAST_READ_TIMEOUT_MS,
    isLlmRequest: false,
    signal,
  });
}

export function getAskStatus(
  jobId: string,
  apiBase?: string,
  signal?: AbortSignal
): Promise<AskJobStatusResponse> {
  return requestJson<AskJobStatusResponse>({
    apiBase,
    method: "GET",
    path: `/ask/status/${encodeURIComponent(jobId)}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    isLlmRequest: false,
    signal,
  });
}

export function postAskCancel(
  jobId: string,
  apiBase?: string,
  signal?: AbortSignal
): Promise<AskCancelResponse> {
  return requestJson<AskCancelResponse>({
    apiBase,
    method: "POST",
    path: `/ask/cancel/${encodeURIComponent(jobId)}`,
    body: {},
    timeoutMs: FAST_READ_TIMEOUT_MS,
    isLlmRequest: false,
    signal,
  });
}

export function postAskSupplementLocal(
  payload: LocalSupplementRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<LocalSupplementResponse> {
  return requestJson<LocalSupplementResponse>({
    apiBase,
    method: "POST",
    path: "/ask/supplement-local",
    body: payload,
    timeoutMs: LLM_TIMEOUT_MS,
    isLlmRequest: true,
    signal,
  });
}

export function postWebPreview(
  payload: WebPreviewRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<WebPreviewResponse> {
  return requestJson<WebPreviewResponse>({
    apiBase,
    method: "POST",
    path: "/web/preview",
    body: payload,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function postWebSupplement(
  payload: WebSupplementRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<WebSupplementResponse> {
  return requestJson<WebSupplementResponse>({
    apiBase,
    method: "POST",
    path: "/web/supplement",
    body: payload,
    timeoutMs: LLM_TIMEOUT_MS,
    isLlmRequest: true,
    signal,
  });
}

export function postSaveInboxNote(
  payload: SaveInboxNoteRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<SaveInboxNoteResponse> {
  return requestJson<SaveInboxNoteResponse>({
    apiBase,
    method: "POST",
    path: "/inbox/save-note",
    body: payload,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getSessions(
  params?: { limit?: number; subject?: string },
  apiBase?: string,
  signal?: AbortSignal
): Promise<SessionsListResponse> {
  const qs = new URLSearchParams();
  if (params?.limit !== undefined) {
    qs.set("limit", String(params.limit));
  }
  if (params?.subject && params.subject.trim()) {
    qs.set("subject", params.subject.trim());
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson<SessionsListResponse>({
    apiBase,
    method: "GET",
    path: `/sessions${suffix}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getSessionDetail(
  sessionId: string,
  apiBase?: string,
  signal?: AbortSignal
): Promise<SessionDetailResponse> {
  return requestJson<SessionDetailResponse>({
    apiBase,
    method: "GET",
    path: `/sessions/${encodeURIComponent(sessionId)}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function deleteSession(
  sessionId: string,
  apiBase?: string,
  signal?: AbortSignal
): Promise<DeleteSessionResponse> {
  return requestJson<DeleteSessionResponse>({
    apiBase,
    method: "DELETE",
    path: `/sessions/${encodeURIComponent(sessionId)}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getEvals(
  limit = 10,
  apiBase?: string,
  signal?: AbortSignal
): Promise<EvalsListResponse> {
  return requestJson<EvalsListResponse>({
    apiBase,
    method: "GET",
    path: `/evals?limit=${encodeURIComponent(String(limit))}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getLatestEval(
  apiBase?: string,
  signal?: AbortSignal
): Promise<LatestEvalResponse> {
  return requestJson<LatestEvalResponse>({
    apiBase,
    method: "GET",
    path: "/evals/latest",
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function postTriageTopicPreview(
  payload: Omit<TriagePreviewRequest, "mode">,
  apiBase?: string,
  signal?: AbortSignal
): Promise<TriagePreviewAsyncStartResponse | TriageTopicPreviewResponse> {
  const asyncMode = payload.async_mode ?? true;
  const usesLlm = Boolean(payload.use_llm);
  return requestJson<TriagePreviewAsyncStartResponse | TriageTopicPreviewResponse>({
    apiBase,
    method: "POST",
    path: "/triage/preview",
    body: { ...payload, mode: "topic", async_mode: asyncMode },
    timeoutMs: asyncMode ? FAST_READ_TIMEOUT_MS : usesLlm ? LLM_TIMEOUT_MS : 30_000,
    isLlmRequest: !asyncMode && usesLlm,
    signal,
  });
}

export function getTriageStatus(
  apiBase?: string,
  signal?: AbortSignal
): Promise<TriageStatusResponse> {
  return requestJson<TriageStatusResponse>({
    apiBase,
    method: "GET",
    path: "/triage/status",
    timeoutMs: FAST_READ_TIMEOUT_MS,
    isLlmRequest: false,
    signal,
  });
}

export function postTriageCancel(
  apiBase?: string,
  signal?: AbortSignal
): Promise<TriageCancelResponse> {
  return requestJson<TriageCancelResponse>({
    apiBase,
    method: "POST",
    path: "/triage/cancel",
    body: {},
    timeoutMs: FAST_READ_TIMEOUT_MS,
    isLlmRequest: false,
    signal,
  });
}

export function postTriageExecute(
  payload: TriageExecuteRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<TriageExecuteResponse> {
  return requestJson<TriageExecuteResponse>({
    apiBase,
    method: "POST",
    path: "/triage/execute",
    body: payload,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getTopics(apiBase?: string, signal?: AbortSignal): Promise<TopicsResponse> {
  return requestJson<TopicsResponse>({
    apiBase,
    method: "GET",
    path: "/topics",
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getTaxonomy(apiBase?: string, signal?: AbortSignal): Promise<TaxonomyResponse> {
  return requestJson<TaxonomyResponse>({
    apiBase,
    method: "GET",
    path: "/taxonomy",
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function postIndex(
  payload: IndexRequest = {},
  apiBase?: string,
  signal?: AbortSignal
): Promise<IndexAsyncStartResponse | IndexResponse> {
  const asyncMode = payload.async_mode ?? true;
  return requestJson<IndexAsyncStartResponse | IndexResponse>({
    apiBase,
    method: "POST",
    path: "/index",
    body: { ...payload, async_mode: asyncMode },
    timeoutMs: asyncMode ? FAST_READ_TIMEOUT_MS : LLM_TIMEOUT_MS,
    isLlmRequest: false,
    signal,
  });
}

export function getIndexStatus(
  apiBase?: string,
  signal?: AbortSignal
): Promise<IndexStatusResponse> {
  return requestJson<IndexStatusResponse>({
    apiBase,
    method: "GET",
    path: "/index/status",
    timeoutMs: FAST_READ_TIMEOUT_MS,
    isLlmRequest: false,
    signal,
  });
}

export function postIndexCancel(
  apiBase?: string,
  signal?: AbortSignal
): Promise<IndexCancelResponse> {
  return requestJson<IndexCancelResponse>({
    apiBase,
    method: "POST",
    path: "/index/cancel",
    body: {},
    timeoutMs: FAST_READ_TIMEOUT_MS,
    isLlmRequest: false,
    signal,
  });
}

export function postTriageApprove(
  payload: TriageApproveRequest,
  apiBase?: string,
  signal?: AbortSignal
): Promise<TriageApproveResponse> {
  return requestJson<TriageApproveResponse>({
    apiBase,
    method: "POST",
    path: "/triage/approve",
    body: payload,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function postTriageUndo(
  payload: TriageUndoRequest = {},
  apiBase?: string,
  signal?: AbortSignal
): Promise<TriageUndoResponse> {
  return requestJson<TriageUndoResponse>({
    apiBase,
    method: "POST",
    path: "/triage/undo",
    body: payload,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getFileOpsHistory(
  limit = 20,
  apiBase?: string,
  signal?: AbortSignal
): Promise<FileOpsHistoryResponse> {
  return requestJson<FileOpsHistoryResponse>({
    apiBase,
    method: "GET",
    path: `/file-ops/history?limit=${encodeURIComponent(String(limit))}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getDocumentPage(
  relPath: string,
  page: number,
  apiBase?: string,
  signal?: AbortSignal
): Promise<DocumentPageResponse> {
  const qs = new URLSearchParams({
    path: relPath,
    page: String(Math.max(1, Math.floor(page))),
  });
  return requestJson<DocumentPageResponse>({
    apiBase,
    method: "GET",
    path: `/documents/page?${qs.toString()}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getModelsCatalog(
  params?: { modelsDir?: string; activeModelPath?: string },
  apiBase?: string,
  signal?: AbortSignal
): Promise<ModelCatalogResponse> {
  const qs = new URLSearchParams();
  if (params?.modelsDir && params.modelsDir.trim()) {
    qs.set("models_dir", params.modelsDir.trim());
  }
  if (params?.activeModelPath && params.activeModelPath.trim()) {
    qs.set("active_model_path", params.activeModelPath.trim());
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson<ModelCatalogResponse>({
    apiBase,
    method: "GET",
    path: `/models/catalog${suffix}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getChatSessions(
  limit = 50,
  apiBase?: string,
  signal?: AbortSignal
): Promise<ChatSessionsListResponse> {
  return requestJson<ChatSessionsListResponse>({
    apiBase,
    method: "GET",
    path: `/chat/sessions?limit=${encodeURIComponent(String(limit))}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function createChatSession(
  payload: { title?: string; subject?: string } = {},
  apiBase?: string,
  signal?: AbortSignal
): Promise<ChatSessionCreateResponse> {
  return requestJson<ChatSessionCreateResponse>({
    apiBase,
    method: "POST",
    path: "/chat/sessions",
    body: payload,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function getChatSessionDetail(
  sessionId: string,
  apiBase?: string,
  signal?: AbortSignal
): Promise<ChatSessionDetailResponse> {
  return requestJson<ChatSessionDetailResponse>({
    apiBase,
    method: "GET",
    path: `/chat/sessions/${encodeURIComponent(sessionId)}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function renameChatSession(
  sessionId: string,
  title: string,
  apiBase?: string,
  signal?: AbortSignal
): Promise<ChatSessionRenameResponse> {
  return requestJson<ChatSessionRenameResponse>({
    apiBase,
    method: "PATCH",
    path: `/chat/sessions/${encodeURIComponent(sessionId)}`,
    body: { title },
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export function deleteChatSession(
  sessionId: string,
  apiBase?: string,
  signal?: AbortSignal
): Promise<ChatSessionDeleteResponse> {
  return requestJson<ChatSessionDeleteResponse>({
    apiBase,
    method: "DELETE",
    path: `/chat/sessions/${encodeURIComponent(sessionId)}`,
    timeoutMs: FAST_READ_TIMEOUT_MS,
    signal,
  });
}

export interface AskStreamCallbacks {
  onSources?: (payload: AskStreamSourcesEvent) => void;
  onToken?: (payload: AskStreamTokenEvent) => void;
  onDone?: (payload: AskResponse) => void;
  onError?: (payload: AskStreamErrorEvent) => void;
}

/**
 * End-to-end SSE streaming client for `POST /ask/stream`.
 *
 * Uses an idle-token watchdog (default 25s client-side guard matching server's 20s idle timeout)
 * rather than a rigid total wall-clock timeout so rich 2048-token tables never abort mid-generation.
 */
export async function postAskStream(
  payload: AskRequest,
  callbacks: AskStreamCallbacks,
  apiBase?: string,
  signal?: AbortSignal,
  idleTimeoutMs = 25_000
): Promise<AskResponse> {
  const base = assertLoopbackApiBase(apiBase ?? DEFAULT_API_BASE);
  const url = `${base}/ask/stream`;

  const controller = new AbortController();
  let idleTimedOut = false;
  let idleTimer: number | null = null;

  const resetIdleTimer = () => {
    if (idleTimer !== null) {
      window.clearTimeout(idleTimer);
    }
    idleTimer = window.setTimeout(() => {
      idleTimedOut = true;
      controller.abort();
    }, idleTimeoutMs);
  };

  const clearIdleTimer = () => {
    if (idleTimer !== null) {
      window.clearTimeout(idleTimer);
      idleTimer = null;
    }
  };

  const onExternalAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      throw new ApiClientError({
        code: "USER_ABORTED",
        message: "Stream cancelled by user.",
        userMessageVi: "Bạn đã dừng yêu cầu đang chạy.",
        isAborted: true,
      });
    }
    signal.addEventListener("abort", onExternalAbort, { once: true });
  }

  resetIdleTimer();

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    if (!response.ok) {
      const text = await response.text();
      let code = `HTTP_${response.status}`;
      let detail = response.statusText;
      try {
        const parsed = JSON.parse(text) as Partial<ApiErrorPayload>;
        if (typeof parsed.code === "string") {
          code = parsed.code;
        }
        if (typeof parsed.error === "string") {
          detail = parsed.error;
        }
      } catch {
        // ignore non-JSON error body
      }
      throw new ApiClientError({
        code,
        status: response.status,
        message: `${code}: ${detail}`,
        userMessageVi: mapServerErrorToVietnamese(code, detail, response.status),
      });
    }

    if (!response.body) {
      throw new ApiClientError({
        code: "STREAM_UNAVAILABLE",
        message: "ReadableStream not available on SSE response.",
        userMessageVi: "Trình duyệt không hỗ trợ đọc luồng SSE.",
      });
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalResponse: AskResponse | null = null;
    let streamError: AskStreamErrorEvent | null = null;

    const dispatchBlock = (rawBlock: string) => {
      const lines = rawBlock.split(/\r?\n/);
      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length === 0) {
        return;
      }
      const rawJson = dataLines.join("\n");
      let parsed: unknown;
      try {
        parsed = JSON.parse(rawJson);
      } catch {
        return;
      }
      if (eventName === "sources") {
        callbacks.onSources?.(parsed as AskStreamSourcesEvent);
      } else if (eventName === "token") {
        callbacks.onToken?.(parsed as AskStreamTokenEvent);
      } else if (eventName === "done") {
        finalResponse = parsed as AskResponse;
        callbacks.onDone?.(finalResponse);
      } else if (eventName === "error") {
        streamError = parsed as AskStreamErrorEvent;
        callbacks.onError?.(streamError);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      resetIdleTimer();
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";
      for (const block of parts) {
        if (block.trim()) {
          dispatchBlock(block);
        }
      }
    }

    const tail = buffer + decoder.decode();
    if (tail.trim()) {
      dispatchBlock(tail);
    }

    if (streamError !== null) {
      const errObj = streamError as AskStreamErrorEvent;
      throw new ApiClientError({
        code: errObj.code || "LLM_STREAM_ERROR",
        message: errObj.error || "SSE stream error.",
        userMessageVi: mapServerErrorToVietnamese(
          errObj.code || "LLM_STREAM_ERROR",
          errObj.error || "Luồng AI cục bộ gặp lỗi.",
          500
        ),
      });
    }

    if (finalResponse === null) {
      throw new ApiClientError({
        code: "STREAM_INCOMPLETE",
        message: "SSE stream closed before emitting a done event.",
        userMessageVi: "Luồng phản hồi bị ngắt trước khi hoàn tất.",
      });
    }

    return finalResponse;
  } catch (err: unknown) {
    if (err instanceof ApiClientError) {
      throw err;
    }
    if (err instanceof DOMException && err.name === "AbortError") {
      if (idleTimedOut) {
        throw new ApiClientError({
          code: "STREAM_IDLE_TIMEOUT",
          message: `SSE stream idle timeout (${idleTimeoutMs}ms without new tokens)`,
          userMessageVi:
            "Luồng AI cục bộ dừng phản hồi quá lâu (quá 20 giây không có token mới). Hãy thử lại.",
          isTimeout: true,
        });
      }
      throw new ApiClientError({
        code: "USER_ABORTED",
        message: "Stream cancelled by user.",
        userMessageVi: "Bạn đã dừng yêu cầu đang chạy.",
        isAborted: true,
      });
    }
    throw new ApiClientError({
      code: "BACKEND_UNREACHABLE",
      message: err instanceof Error ? err.message : "Network error",
      userMessageVi:
        "Không thể kết nối tới máy chủ cục bộ `sdesk serve` (127.0.0.1:8765).",
      isOffline: true,
    });
  } finally {
    clearIdleTimer();
    if (signal) {
      signal.removeEventListener("abort", onExternalAbort);
    }
  }
}
