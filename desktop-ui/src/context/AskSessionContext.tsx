import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import {
  ApiClientError,
  deleteSession,
  getAskStatus,
  getSessionDetail,
  getSessions,
  getTopics,
  postAskAsync,
  postAskCancel,
  postAskSupplementLocal,
  postSaveInboxNote,
  postWebPreview,
  postWebSupplement,
} from "../api/client";
import { isTauriRuntime, saveWebNoteToInbox } from "../api/tauriBridge";
import type {
  AskJobStage,
  AskResponse,
  ConversationTurn,
  LocalSupplementResponse,
  QAMode,
  StudyMessageRecord,
  StudySessionRecord,
  WebPreviewResponse,
  WebSupplementResponse,
} from "../api/types";
import {
  loadActiveAskJob,
  loadLastSessionId,
  loadPersistedAskTurns,
  loadSavedQaMode,
  saveActiveAskJob,
  saveLastSessionId,
  savePersistedAskTurns,
  saveQaMode,
  type PersistedAskJob,
} from "../utils/storage";

export const ALL_TOPICS_VALUE = "all";
const MAX_HISTORY_TURNS = 3;
const MAX_HISTORY_QUESTION_CHARS = 500;
const MAX_HISTORY_ANSWER_CHARS = 1200;
const ASK_POLL_INTERVAL_MS = 650;

export interface AskTurn {
  id: string;
  question: string;
  subjectLabel: string;
  elapsedMs: number;
  mode: QAMode;
  fromHistory?: boolean;
  // Async background job state (newest-first live card at top)
  pending?: boolean;
  jobId?: string;
  jobStage?: AskJobStage;
  startedAtMs?: number;
  response?: AskResponse;
  error?: string;
  // Zone 3 persisted supplement state (survives tab switches & reload)
  localSupplement?: LocalSupplementResponse;
  localSupplementLoading?: boolean;
  localSupplementError?: string | null;
  webPreview?: WebPreviewResponse | null;
  webPreviewLoading?: boolean;
  webPreviewError?: string | null;
  webSupplement?: WebSupplementResponse;
  webSupplementLoading?: boolean;
  webSupplementError?: string | null;
  webSavingNote?: boolean;
  webSavedFilename?: string | null;
  webSaveError?: string | null;
}

interface AskSessionContextValue {
  apiBase: string;
  qaMode: QAMode;
  setQaMode: (mode: QAMode) => void;
  webFetchEnabled: boolean;
  selectedTopic: string;
  setSelectedTopic: (topic: string) => void;
  availableTopics: string[];
  draftQuestion: string;
  setDraftQuestion: (value: string) => void;
  topK: number;
  setTopK: (value: number) => void;
  saveSession: boolean;
  setSaveSession: (value: boolean) => void;
  activeSessionId: string | null;
  turns: AskTurn[];
  inFlight: boolean;
  activeJobStage: AskJobStage | null;
  elapsedSec: number;
  highlightedChunkId: string | null;
  setHighlightedChunkId: (chunkId: string | null) => void;
  savedSessions: StudySessionRecord[];
  loadingSessions: boolean;
  sessionsError: string | null;
  loadingSessionId: string | null;
  deletingSessionId: string | null;
  refreshSessions: () => Promise<void>;
  refreshTopics: () => Promise<void>;
  openSavedSession: (sessionId: string) => Promise<void>;
  deleteSavedSession: (sessionId: string) => Promise<void>;
  submitQuestion: () => Promise<void>;
  requestLocalSupplement: (turnId: string) => Promise<void>;
  retryWebSupplement: (turnId: string) => Promise<void>;
  requestWebPreview: (turnId: string) => Promise<void>;
  cancelWebPreview: (turnId: string) => void;
  confirmWebSupplement: (turnId: string) => Promise<void>;
  saveWebSupplementNote: (turnId: string) => Promise<void>;
  stopRequest: () => void;
  resetSession: () => void;
}

const AskSessionContext = createContext<AskSessionContextValue | null>(null);

function formatSubjectLabel(subject: string): string {
  return !subject || subject.toLowerCase() === ALL_TOPICS_VALUE ? "Tất cả tài liệu" : subject;
}

/**
 * Turns are stored newest-first for rendering, so extract up to the newest 3 completed
 * turns and reverse them into chronological order for the LLM multi-turn history payload.
 */
function buildBoundedHistory(turns: AskTurn[]): ConversationTurn[] {
  return turns
    .filter(
      (t) =>
        !t.pending &&
        t.question.trim().length > 0 &&
        t.response !== undefined &&
        t.response.answer.answer_markdown.trim().length > 0
    )
    .slice(0, MAX_HISTORY_TURNS)
    .reverse()
    .map((t) => ({
      question: t.question.trim().slice(0, MAX_HISTORY_QUESTION_CHARS),
      answer: (t.response?.answer.answer_markdown ?? "")
        .trim()
        .slice(0, MAX_HISTORY_ANSWER_CHARS),
    }));
}

function buildWebNoteMarkdown(turn: AskTurn, web: WebSupplementResponse): string {
  const nowIso = new Date().toISOString();
  const sourceLines =
    web.sources.length > 0
      ? web.sources.map(
          (src, idx) =>
            `${idx + 1}. **${src.title}** (\`${src.domain}\`)\n   - URL: ${src.url}\n   - Trích đoạn: ${src.snippet}`
        )
      : ["- Không có nguồn chi tiết."];

  return [
    `# Ghi chú Web ngoài Vault: ${turn.question.trim()}`,
    "",
    `- **Thời gian lưu:** ${nowIso}`,
    `- **Nhãn xác minh:** \`${web.label}\` (Chưa kiểm chứng trong Vault)`,
    `- **Từ khóa tìm kiếm (ddgs):** \`${web.sanitized_query}\``,
    "",
    "## Tóm tắt (AI cục bộ tổng hợp)",
    "",
    web.summary.trim(),
    "",
    "## Nguồn tham khảo ngoài",
    "",
    ...sourceLines,
    "",
  ].join("\n");
}

function messagesToAskTurns(
  session: StudySessionRecord,
  messages: StudyMessageRecord[]
): AskTurn[] {
  const chronological: AskTurn[] = [];
  const subjectLabel = formatSubjectLabel(session.subject);
  let pendingUser: StudyMessageRecord | null = null;

  for (const msg of messages) {
    if (msg.role === "user") {
      if (pendingUser) {
        chronological.push({
          id: pendingUser.message_id,
          question: pendingUser.content,
          subjectLabel,
          elapsedMs: 0,
          mode: "strict",
          fromHistory: true,
        });
      }
      pendingUser = msg;
      continue;
    }

    if (msg.role === "assistant") {
      const status = msg.gate_verdict === "GROUNDED" ? "GROUNDED" : "REFUSED";
      const response: AskResponse = {
        ok: true,
        session_id: session.session_id,
        retrieved_count: msg.chunk_ids.length,
        answer: {
          answer_markdown: msg.content,
          citations: msg.citations,
          confidence: status === "GROUNDED" ? 1 : 0,
          refusal_reason:
            status === "REFUSED"
              ? "Câu trả lời trong phiên trước đã bị từ chối bởi cổng Fail-Closed."
              : null,
          status,
          subject: session.subject,
        },
        trace: {
          events: ["hybrid_search", "grounding_gate"],
          subject: session.subject,
          retrieved_chunk_ids: msg.chunk_ids,
          top_rrf_score: 0,
          cycles_used: 0,
          gate_verdict: status,
        },
        agent_trace: null,
        mode: "strict",
        missing_aspects: [],
        can_use_local_supplement: false,
        can_use_web_supplement: false,
      };

      chronological.push({
        id: msg.message_id,
        question: pendingUser ? pendingUser.content : session.title,
        subjectLabel,
        elapsedMs: 0,
        mode: "strict",
        fromHistory: true,
        response,
      });
      pendingUser = null;
    }
  }

  if (pendingUser) {
    chronological.push({
      id: pendingUser.message_id,
      question: pendingUser.content,
      subjectLabel,
      elapsedMs: 0,
      mode: "strict",
      fromHistory: true,
    });
  }

  // Render newest-first at the top.
  return chronological.reverse();
}

function sanitizeTurnsForStorage(turns: AskTurn[]): AskTurn[] {
  return turns.slice(0, 25).map((t) => ({
    ...t,
    localSupplementLoading: false,
    webPreviewLoading: false,
    webSupplementLoading: false,
    webSavingNote: false,
  }));
}

interface AskSessionProviderProps {
  apiBase: string;
  llmUrl: string;
  inboxDir: string;
  webFetchEnabled: boolean;
  vaultVersion: number;
  children: ReactNode;
}

export function AskSessionProvider({
  apiBase,
  llmUrl,
  inboxDir,
  webFetchEnabled,
  vaultVersion,
  children,
}: AskSessionProviderProps) {
  const [qaMode, setQaModeState] = useState<QAMode>(() => loadSavedQaMode());
  const [selectedTopic, setSelectedTopicState] = useState<string>(ALL_TOPICS_VALUE);
  const [availableTopics, setAvailableTopics] = useState<string[]>([]);
  const [draftQuestion, setDraftQuestion] = useState("");
  const [topK, setTopK] = useState(5);
  const [saveSession, setSaveSession] = useState(true);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const [activeJob, setActiveJob] = useState<PersistedAskJob | null>(() => loadActiveAskJob());
  const [activeJobStage, setActiveJobStage] = useState<AskJobStage | null>(() =>
    loadActiveAskJob() ? "retrieving" : null
  );

  const [turns, setTurns] = useState<AskTurn[]>(() => {
    const cached = loadPersistedAskTurns<AskTurn>();
    const savedJob = loadActiveAskJob();
    if (savedJob && !cached.some((t) => t.id === savedJob.turnId)) {
      return [
        {
          id: savedJob.turnId,
          question: savedJob.question,
          subjectLabel: savedJob.subjectLabel,
          elapsedMs: Math.max(0, Date.now() - savedJob.startedAtMs),
          mode: savedJob.mode,
          pending: true,
          jobId: savedJob.jobId,
          jobStage: "retrieving",
          startedAtMs: savedJob.startedAtMs,
        },
        ...cached,
      ];
    }
    return cached;
  });

  const inFlight = activeJob !== null;
  const [elapsedSec, setElapsedSec] = useState<number>(() => {
    const saved = loadActiveAskJob();
    return saved ? Math.max(0, Math.floor((Date.now() - saved.startedAtMs) / 1000)) : 0;
  });
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);

  const [savedSessions, setSavedSessions] = useState<StudySessionRecord[]>([]);
  const [loadingSessions, setLoadingSessions] = useState(false);
  const [sessionsError, setSessionsError] = useState<string | null>(null);
  const [loadingSessionId, setLoadingSessionId] = useState<string | null>(null);
  const [deletingSessionId, setDeletingSessionId] = useState<string | null>(null);

  const restoredOnBootRef = useRef(false);
  const pollInFlightRef = useRef(false);
  const activeJobRef = useRef<PersistedAskJob | null>(activeJob);
  activeJobRef.current = activeJob;

  const setQaMode = useCallback((mode: QAMode) => {
    setQaModeState(mode);
    saveQaMode(mode);
  }, []);

  // Persist Q&A history in localStorage whenever turns change (survives tab switch / reload / Chrome switch).
  useEffect(() => {
    savePersistedAskTurns(sanitizeTurnsForStorage(turns));
  }, [turns]);

  const updateTurn = useCallback((turnId: string, updater: (turn: AskTurn) => AskTurn) => {
    setTurns((prev) => prev.map((t) => (t.id === turnId ? updater(t) : t)));
  }, []);

  const setSelectedTopic = useCallback((topic: string) => {
    setSelectedTopicState(topic);
    setActiveSessionId((prev) => {
      if (prev) {
        saveLastSessionId(null);
        return null;
      }
      return prev;
    });
  }, []);

  const refreshTopics = useCallback(async () => {
    try {
      const res = await getTopics(apiBase);
      setAvailableTopics(res.topics);
    } catch {
      setAvailableTopics([]);
    }
  }, [apiBase]);

  const refreshSessions = useCallback(async () => {
    setLoadingSessions(true);
    setSessionsError(null);
    try {
      const res = await getSessions({ limit: 30 }, apiBase);
      setSavedSessions(res.sessions);
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setSessionsError(err.userMessageVi);
      } else {
        setSessionsError("Không thể tải danh sách phiên hỏi đáp.");
      }
    } finally {
      setLoadingSessions(false);
    }
  }, [apiBase]);

  const openSavedSession = useCallback(
    async (sessionId: string) => {
      if (inFlight || loadingSessionId) {
        return;
      }
      setLoadingSessionId(sessionId);
      setSessionsError(null);
      try {
        const detail = await getSessionDetail(sessionId, apiBase);
        const restoredTurns = messagesToAskTurns(detail.session, detail.messages);
        setActiveSessionId(detail.session.session_id);
        saveLastSessionId(detail.session.session_id);
        setSelectedTopicState(
          detail.session.subject.toLowerCase() === ALL_TOPICS_VALUE
            ? ALL_TOPICS_VALUE
            : detail.session.subject
        );
        setTurns(restoredTurns);
        setHighlightedChunkId(null);
      } catch (err: unknown) {
        if (err instanceof ApiClientError) {
          setSessionsError(err.userMessageVi);
        } else {
          setSessionsError("Không thể mở phiên hỏi đáp đã lưu.");
        }
      } finally {
        setLoadingSessionId(null);
      }
    },
    [apiBase, inFlight, loadingSessionId]
  );

  // Load real indexed topics from GET /topics.
  useEffect(() => {
    const controller = new AbortController();
    void getTopics(apiBase, controller.signal)
      .then((res) => setAvailableTopics(res.topics))
      .catch(() => setAvailableTopics([]));
    return () => controller.abort();
  }, [apiBase, vaultVersion]);

  // Load saved SQLite sessions and restore last open session on boot if local cache is empty.
  useEffect(() => {
    const controller = new AbortController();
    setLoadingSessions(true);
    setSessionsError(null);
    void getSessions({ limit: 30 }, apiBase, controller.signal)
      .then((res) => {
        setSavedSessions(res.sessions);
        if (
          !restoredOnBootRef.current &&
          turns.length === 0 &&
          activeSessionId === null &&
          activeJobRef.current === null
        ) {
          restoredOnBootRef.current = true;
          const lastId = loadLastSessionId();
          if (lastId && res.sessions.some((s) => s.session_id === lastId)) {
            void getSessionDetail(lastId, apiBase, controller.signal)
              .then((detail) => {
                setActiveSessionId(detail.session.session_id);
                setSelectedTopicState(
                  detail.session.subject.toLowerCase() === ALL_TOPICS_VALUE
                    ? ALL_TOPICS_VALUE
                    : detail.session.subject
                );
                setTurns(messagesToAskTurns(detail.session, detail.messages));
              })
              .catch(() => {
                saveLastSessionId(null);
              });
          }
        }
      })
      .catch(() => {
        // Backend may still be booting.
      })
      .finally(() => {
        setLoadingSessions(false);
      });
    return () => controller.abort();
  }, [apiBase]); // eslint-disable-line react-hooks/exhaustive-deps

  // Resilient poll of active background Q&A job (works across Chrome/app switching, tab switch, F5 reload).
  const pollActiveJobOnce = useCallback(async () => {
    const job = activeJobRef.current;
    if (!job || pollInFlightRef.current) {
      return;
    }
    pollInFlightRef.current = true;
    try {
      const snap = await getAskStatus(job.jobId, apiBase);
      // Verify the job wasn't cleared or superseded while polling.
      if (activeJobRef.current?.jobId !== job.jobId) {
        return;
      }

      setActiveJobStage(snap.stage);
      if (snap.status === "queued" || snap.status === "running") {
        setTurns((prev) =>
          prev.map((t) =>
            t.id === job.turnId
              ? {
                  ...t,
                  pending: true,
                  jobStage: snap.stage,
                  elapsedMs: snap.elapsed_ms,
                }
              : t
          )
        );
        return;
      }

      // Terminal state reached: done / cancelled / error
      saveActiveAskJob(null);
      setActiveJob(null);
      setActiveJobStage(null);

      if (snap.status === "done" && snap.result) {
        const res = snap.result;
        if (res.session_id) {
          setActiveSessionId(res.session_id);
          saveLastSessionId(res.session_id);
        }
        setTurns((prev) =>
          prev.map((t) =>
            t.id === job.turnId
              ? {
                  ...t,
                  pending: false,
                  jobStage: "done",
                  elapsedMs: res.elapsed_ms ?? snap.elapsed_ms,
                  response: res,
                  error: undefined,
                  webSupplement: res.web_supplement ?? undefined,
                  localSupplement: res.local_supplement ?? undefined,
                }
              : t
          )
        );
        if (job.saveSession) {
          void getSessions({ limit: 30 }, apiBase)
            .then((listRes) => setSavedSessions(listRes.sessions))
            .catch(() => {});
        }
      } else if (snap.status === "cancelled") {
        setTurns((prev) =>
          prev.map((t) =>
            t.id === job.turnId
              ? {
                  ...t,
                  pending: false,
                  jobStage: "cancelled",
                  elapsedMs: snap.elapsed_ms,
                  error: "Bạn đã dừng yêu cầu đang chạy.",
                }
              : t
          )
        );
      } else {
        setTurns((prev) =>
          prev.map((t) =>
            t.id === job.turnId
              ? {
                  ...t,
                  pending: false,
                  jobStage: "error",
                  elapsedMs: snap.elapsed_ms,
                  error: snap.error || "Yêu cầu hỏi đáp nền gặp lỗi.",
                }
              : t
          )
        );
      }
    } catch (err: unknown) {
      if (activeJobRef.current?.jobId !== job.jobId) {
        return;
      }
      // If job no longer exists on server (e.g. backend restarted), stop polling cleanly.
      if (err instanceof ApiClientError && err.code === "JOB_NOT_FOUND") {
        saveActiveAskJob(null);
        setActiveJob(null);
        setActiveJobStage(null);
        setTurns((prev) =>
          prev.map((t) =>
            t.id === job.turnId
              ? {
                  ...t,
                  pending: false,
                  jobStage: "error",
                  error: err.userMessageVi,
                }
              : t
          )
        );
      }
      // Transient network hiccup: keep activeJob and retry on next poll or visibility wakeup.
    } finally {
      pollInFlightRef.current = false;
    }
  }, [apiBase]);

  // Active polling loop + instant wakeup on visibilitychange / window focus (Chrome switch-back).
  useEffect(() => {
    if (!activeJob) {
      return;
    }

    const updateTimer = () => {
      setElapsedSec(Math.max(0, Math.floor((Date.now() - activeJob.startedAtMs) / 1000)));
    };
    updateTimer();
    void pollActiveJobOnce();

    const pollId = window.setInterval(() => {
      void pollActiveJobOnce();
    }, ASK_POLL_INTERVAL_MS);

    const tickId = window.setInterval(updateTimer, 500);

    const handleVisibilityOrFocus = () => {
      if (document.visibilityState === "visible") {
        updateTimer();
        void pollActiveJobOnce();
      }
    };
    const handleWindowFocus = () => {
      updateTimer();
      void pollActiveJobOnce();
    };

    document.addEventListener("visibilitychange", handleVisibilityOrFocus);
    window.addEventListener("focus", handleWindowFocus);

    return () => {
      window.clearInterval(pollId);
      window.clearInterval(tickId);
      document.removeEventListener("visibilitychange", handleVisibilityOrFocus);
      window.removeEventListener("focus", handleWindowFocus);
    };
  }, [activeJob, pollActiveJobOnce]);

  const stopRequest = useCallback(() => {
    const job = activeJobRef.current;
    if (!job) {
      return;
    }
    saveActiveAskJob(null);
    setActiveJob(null);
    setActiveJobStage(null);
    setTurns((prev) =>
      prev.map((t) =>
        t.id === job.turnId
          ? {
              ...t,
              pending: false,
              jobStage: "cancelled",
              error: "Bạn đã dừng yêu cầu đang chạy.",
            }
          : t
      )
    );
    void postAskCancel(job.jobId, apiBase).catch(() => {});
  }, [apiBase]);

  const resetSession = useCallback(() => {
    if (inFlight) {
      return;
    }
    setActiveSessionId(null);
    saveLastSessionId(null);
    setTurns([]);
    setHighlightedChunkId(null);
  }, [inFlight]);

  const deleteSavedSession = useCallback(
    async (sessionId: string) => {
      if (deletingSessionId) {
        return;
      }
      setDeletingSessionId(sessionId);
      setSessionsError(null);
      try {
        await deleteSession(sessionId, apiBase);
        setSavedSessions((prev) => prev.filter((s) => s.session_id !== sessionId));
        if (activeSessionId === sessionId) {
          setActiveSessionId(null);
          saveLastSessionId(null);
          setTurns([]);
          setHighlightedChunkId(null);
        }
      } catch (err: unknown) {
        if (err instanceof ApiClientError) {
          setSessionsError(err.userMessageVi);
        } else {
          setSessionsError("Không thể xóa phiên hỏi đáp.");
        }
      } finally {
        setDeletingSessionId(null);
      }
    },
    [activeSessionId, apiBase, deletingSessionId]
  );

  const submitQuestion = useCallback(async () => {
    if (activeJobRef.current !== null) {
      return;
    }
    const cleanQuestion = draftQuestion.trim();
    if (!cleanQuestion) {
      return;
    }

    const startedAtMs = Date.now();
    const turnId = `turn-${startedAtMs}`;
    const subjectLabel = formatSubjectLabel(selectedTopic);
    const boundedHistory = buildBoundedHistory(turns);
    const currentMode = qaMode;

    setHighlightedChunkId(null);
    setDraftQuestion("");

    // Prepend live pending card at the VERY TOP (newest-first) and scroll smoothly to top.
    setTurns((prev) => [
      {
        id: turnId,
        question: cleanQuestion,
        subjectLabel,
        elapsedMs: 0,
        mode: currentMode,
        pending: true,
        jobStage: "queued",
        startedAtMs,
      },
      ...prev,
    ]);
    const workspaceEl = document.querySelector(".workspace");
    if (workspaceEl && typeof workspaceEl.scrollTo === "function") {
      workspaceEl.scrollTo({ top: 0, behavior: "smooth" });
    }

    try {
      const started = await postAskAsync(
        {
          question: cleanQuestion,
          subject: selectedTopic === ALL_TOPICS_VALUE ? null : selectedTopic,
          top_k: topK,
          llm_url: llmUrl.trim() || null,
          session_id: saveSession ? activeSessionId : null,
          save_session: saveSession,
          mode: currentMode,
          history: boundedHistory,
          async_mode: true,
          auto_supplement: currentMode === "hybrid",
        },
        apiBase
      );

      const job: PersistedAskJob = {
        jobId: started.job_id,
        turnId,
        question: cleanQuestion,
        subjectLabel,
        mode: currentMode,
        startedAtMs,
        saveSession,
      };
      saveActiveAskJob(job);
      setActiveJob(job);
      setActiveJobStage(started.stage);
      setTurns((prev) =>
        prev.map((t) =>
          t.id === turnId
            ? {
                ...t,
                jobId: started.job_id,
                jobStage: started.stage,
              }
            : t
        )
      );
    } catch (err: unknown) {
      const message =
        err instanceof ApiClientError
          ? err.userMessageVi
          : "Đã xảy ra lỗi không xác định khi gửi câu hỏi.";
      setTurns((prev) =>
        prev.map((t) =>
          t.id === turnId
            ? {
                ...t,
                pending: false,
                jobStage: "error",
                elapsedMs: Date.now() - startedAtMs,
                error: message,
              }
            : t
        )
      );
    }
  }, [
    activeSessionId,
    apiBase,
    draftQuestion,
    llmUrl,
    qaMode,
    saveSession,
    selectedTopic,
    topK,
    turns,
  ]);

  const requestLocalSupplement = useCallback(
    async (turnId: string) => {
      const target = turns.find((t) => t.id === turnId);
      if (!target || target.localSupplementLoading) {
        return;
      }
      updateTurn(turnId, (t) => ({
        ...t,
        localSupplementLoading: true,
        localSupplementError: null,
      }));
      try {
        const res = await postAskSupplementLocal(
          {
            question: target.question,
            missing_aspects: target.response?.missing_aspects ?? [],
            grounded_summary:
              target.response?.answer.status === "GROUNDED"
                ? target.response.answer.answer_markdown
                : null,
            llm_url: llmUrl.trim() || null,
          },
          apiBase
        );
        updateTurn(turnId, (t) => ({
          ...t,
          localSupplement: res,
          localSupplementLoading: false,
          localSupplementError: null,
        }));
      } catch (err: unknown) {
        const message =
          err instanceof ApiClientError
            ? err.userMessageVi
            : "Không thể gọi AI cục bộ (Qwen) để giải thích bổ sung.";
        updateTurn(turnId, (t) => ({
          ...t,
          localSupplementLoading: false,
          localSupplementError: message,
        }));
      }
    },
    [apiBase, llmUrl, turns, updateTurn]
  );

  const retryWebSupplement = useCallback(
    async (turnId: string) => {
      const target = turns.find((t) => t.id === turnId);
      if (!target || target.webSupplementLoading) {
        return;
      }
      updateTurn(turnId, (t) => ({
        ...t,
        webSupplementLoading: true,
        webSupplementError: null,
        webPreviewError: null,
      }));
      try {
        const preview = await postWebPreview(
          {
            question: target.question,
            missing_aspects: target.response?.missing_aspects ?? [],
            session_id: activeSessionId,
            local_satisfied: false,
          },
          apiBase
        );
        if (!preview.allowed || !preview.sanitized_query) {
          updateTurn(turnId, (t) => ({
            ...t,
            webSupplementLoading: false,
            webSupplementError: preview.reason || "Không thể tra cứu Web cho câu hỏi này.",
          }));
          return;
        }
        const res = await postWebSupplement(
          {
            sanitized_query: preview.sanitized_query,
            confirmed: true,
            session_id: activeSessionId,
            question: target.question,
            missing_aspects: target.response?.missing_aspects ?? [],
            llm_url: llmUrl.trim() || null,
          },
          apiBase
        );
        updateTurn(turnId, (t) => ({
          ...t,
          webPreview: null,
          webSupplement: res,
          webSupplementLoading: false,
          webSupplementError: null,
          webSavedFilename: null,
          webSaveError: null,
        }));
      } catch (err: unknown) {
        const message =
          err instanceof ApiClientError
            ? err.userMessageVi
            : "Tra cứu Web thất bại (có thể đang mất kết nối mạng).";
        updateTurn(turnId, (t) => ({
          ...t,
          webSupplementLoading: false,
          webSupplementError: message,
        }));
      }
    },
    [activeSessionId, apiBase, llmUrl, turns, updateTurn]
  );

  const requestWebPreview = useCallback(
    async (turnId: string) => {
      const target = turns.find((t) => t.id === turnId);
      if (!target || target.webPreviewLoading) {
        return;
      }
      updateTurn(turnId, (t) => ({
        ...t,
        webPreviewLoading: true,
        webPreviewError: null,
        webSupplementError: null,
      }));
      try {
        const missing = target.response?.missing_aspects ?? [];
        const localSatisfied =
          target.response?.answer.status === "GROUNDED" &&
          missing.length === 0 &&
          (target.response?.answer.confidence ?? 0) >= 0.7;
        const preview = await postWebPreview(
          {
            question: target.question,
            missing_aspects: missing,
            session_id: activeSessionId,
            local_satisfied: localSatisfied,
          },
          apiBase
        );
        updateTurn(turnId, (t) => ({
          ...t,
          webPreview: preview,
          webPreviewLoading: false,
          webPreviewError: preview.allowed ? null : preview.reason,
        }));
      } catch (err: unknown) {
        const message =
          err instanceof ApiClientError
            ? err.userMessageVi
            : "Không thể tạo bản xem trước từ khóa tra cứu Web.";
        updateTurn(turnId, (t) => ({
          ...t,
          webPreview: null,
          webPreviewLoading: false,
          webPreviewError: message,
        }));
      }
    },
    [activeSessionId, apiBase, turns, updateTurn]
  );

  const cancelWebPreview = useCallback(
    (turnId: string) => {
      updateTurn(turnId, (t) => ({
        ...t,
        webPreview: null,
        webPreviewError: null,
      }));
    },
    [updateTurn]
  );

  const confirmWebSupplement = useCallback(
    async (turnId: string) => {
      const target = turns.find((t) => t.id === turnId);
      const preview = target?.webPreview;
      if (!target || !preview || !preview.allowed || target.webSupplementLoading) {
        return;
      }
      updateTurn(turnId, (t) => ({
        ...t,
        webSupplementLoading: true,
        webSupplementError: null,
      }));
      try {
        const res = await postWebSupplement(
          {
            sanitized_query: preview.sanitized_query,
            confirmed: true,
            session_id: activeSessionId,
            question: target.question,
            missing_aspects: target.response?.missing_aspects ?? [],
            llm_url: llmUrl.trim() || null,
          },
          apiBase
        );
        updateTurn(turnId, (t) => ({
          ...t,
          webPreview: null,
          webSupplement: res,
          webSupplementLoading: false,
          webSupplementError: null,
          webSavedFilename: null,
          webSaveError: null,
        }));
      } catch (err: unknown) {
        const message =
          err instanceof ApiClientError
            ? err.userMessageVi
            : "Tra cứu Web thất bại.";
        updateTurn(turnId, (t) => ({
          ...t,
          webSupplementLoading: false,
          webSupplementError: message,
        }));
      }
    },
    [activeSessionId, apiBase, llmUrl, turns, updateTurn]
  );

  const saveWebSupplementNote = useCallback(
    async (turnId: string) => {
      const target = turns.find((t) => t.id === turnId);
      const web = target?.webSupplement;
      if (!target || !web || target.webSavingNote) {
        return;
      }
      updateTurn(turnId, (t) => ({
        ...t,
        webSavingNote: true,
        webSaveError: null,
      }));
      const title = `web-${web.sanitized_query}`;
      const markdown = buildWebNoteMarkdown(target, web);
      try {
        let filename: string;
        if (isTauriRuntime() && inboxDir.trim()) {
          const saved = await saveWebNoteToInbox(inboxDir.trim(), title, markdown);
          filename = saved.filename;
        } else {
          const saved = await postSaveInboxNote(
            {
              title,
              content: markdown,
              inbox_dir: inboxDir.trim() || null,
            },
            apiBase
          );
          filename = saved.filename;
        }
        updateTurn(turnId, (t) => ({
          ...t,
          webSavingNote: false,
          webSavedFilename: filename,
          webSaveError: null,
        }));
      } catch (err: unknown) {
        const message =
          err instanceof ApiClientError
            ? err.userMessageVi
            : err instanceof Error
              ? err.message
              : "Không thể lưu tệp Markdown vào Inbox.";
        updateTurn(turnId, (t) => ({
          ...t,
          webSavingNote: false,
          webSaveError: message,
        }));
      }
    },
    [apiBase, inboxDir, turns, updateTurn]
  );

  return (
    <AskSessionContext.Provider
      value={{
        apiBase,
        qaMode,
        setQaMode,
        webFetchEnabled,
        selectedTopic,
        setSelectedTopic,
        availableTopics,
        draftQuestion,
        setDraftQuestion,
        topK,
        setTopK,
        saveSession,
        setSaveSession,
        activeSessionId,
        turns,
        inFlight,
        activeJobStage,
        elapsedSec,
        highlightedChunkId,
        setHighlightedChunkId,
        savedSessions,
        loadingSessions,
        sessionsError,
        loadingSessionId,
        deletingSessionId,
        refreshSessions,
        refreshTopics,
        openSavedSession,
        deleteSavedSession,
        submitQuestion,
        requestLocalSupplement,
        retryWebSupplement,
        requestWebPreview,
        cancelWebPreview,
        confirmWebSupplement,
        saveWebSupplementNote,
        stopRequest,
        resetSession,
      }}
    >
      {children}
    </AskSessionContext.Provider>
  );
}

export function useAskSession(): AskSessionContextValue {
  const ctx = useContext(AskSessionContext);
  if (!ctx) {
    throw new Error("useAskSession must be used inside <AskSessionProvider>.");
  }
  return ctx;
}
