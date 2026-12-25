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
  createChatSession,
  deleteChatSession,
  getAskStatus,
  getChatSessionDetail,
  getChatSessions,
  getTopics,
  postAskCancel,
  postAskStream,
  postAskSupplementLocal,
  postSaveInboxNote,
  postWebPreview,
  postWebSupplement,
  renameChatSession,
} from "../api/client";
import { isTauriRuntime, saveWebNoteToInbox } from "../api/tauriBridge";
import type {
  AskJobStage,
  AskResponse,
  ChatMessageRecord,
  ChatSessionRecord,
  Citation,
  ConversationTurn,
  LocalSupplementResponse,
  QAMode,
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
  // Async / SSE streaming state (chronological oldest -> newest)
  pending?: boolean;
  streaming?: boolean;
  streamingText?: string;
  streamingZone?: "vault" | "web" | "local" | "refused" | "cached";
  fastPathSources?: Citation[];
  fastPathNormalizedQuestion?: string;
  fastPathQueryRewritten?: boolean;
  fastPathRetrievedCount?: number;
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
  savedSessions: ChatSessionRecord[];
  loadingSessions: boolean;
  sessionsError: string | null;
  loadingSessionId: string | null;
  deletingSessionId: string | null;
  refreshSessions: () => Promise<void>;
  refreshTopics: () => Promise<void>;
  createNewChat: () => Promise<void>;
  openSavedSession: (sessionId: string) => Promise<void>;
  renameSavedSession: (sessionId: string, newTitle: string) => Promise<void>;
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

function extractEffectiveTurnAnswer(turn: AskTurn): string {
  const res = turn.response;
  if (!res) {
    return "";
  }
  const webSupp = turn.webSupplement ?? res.web_supplement;
  const localSupp = turn.localSupplement ?? res.local_supplement;
  if (res.answer.status === "GROUNDED" && res.answer.answer_markdown.trim()) {
    return webSupp?.summary?.trim()
      ? `${res.answer.answer_markdown.trim()}\n\n${webSupp.summary.trim()}`
      : res.answer.answer_markdown.trim();
  }
  if (webSupp?.summary?.trim()) {
    return webSupp.summary.trim();
  }
  if (localSupp?.text?.trim()) {
    return localSupp.text.trim();
  }
  return res.answer.answer_markdown.trim();
}

/**
 * Turns are stored chronologically (oldest -> newest). Extract up to the last 6 completed turns
 * for multi-turn continuity backup alongside SQLite per-session memory.
 */
function buildBoundedHistory(turns: AskTurn[]): ConversationTurn[] {
  return turns
    .filter((t) => !t.pending && t.question.trim().length > 0 && extractEffectiveTurnAnswer(t).length > 0)
    .slice(-MAX_HISTORY_TURNS)
    .map((t) => ({
      question: t.question.trim().slice(0, MAX_HISTORY_QUESTION_CHARS),
      answer: extractEffectiveTurnAnswer(t).slice(0, MAX_HISTORY_ANSWER_CHARS),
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

function chatMessagesToAskTurns(
  session: ChatSessionRecord,
  messages: ChatMessageRecord[]
): AskTurn[] {
  const chronological: AskTurn[] = [];
  const defaultSubjectLabel = formatSubjectLabel(session.subject);
  let pendingUser: ChatMessageRecord | null = null;

  for (const msg of messages) {
    if (msg.role === "user") {
      if (pendingUser) {
        chronological.push({
          id: pendingUser.id,
          question: pendingUser.raw_question || pendingUser.content,
          subjectLabel: defaultSubjectLabel,
          elapsedMs: 0,
          mode: "hybrid",
          fromHistory: true,
        });
      }
      pendingUser = msg;
      continue;
    }

    if (msg.role === "assistant") {
      const storedResp = msg.response;
      const questionText =
        pendingUser?.raw_question || pendingUser?.content || msg.raw_question || session.title;
      const mode: QAMode = storedResp?.mode ?? "hybrid";
      const subjectLabel = storedResp?.answer?.subject
        ? formatSubjectLabel(storedResp.answer.subject)
        : defaultSubjectLabel;

      const response: AskResponse = storedResp ?? {
        ok: true,
        session_id: session.id,
        retrieved_count: 0,
        answer: {
          answer_markdown: msg.content,
          citations: [],
          confidence: 0,
          refusal_reason: null,
          status: "REFUSED",
          subject: session.subject || ALL_TOPICS_VALUE,
        },
        trace: {
          events: ["hybrid_search", "grounding_gate"],
          subject: session.subject || ALL_TOPICS_VALUE,
          retrieved_chunk_ids: [],
          top_rrf_score: 0,
          cycles_used: 0,
          gate_verdict: "REFUSED",
        },
        mode,
        local_supplement: {
          ok: true,
          label: "UNVERIFIED_LOCAL_AI",
          text: msg.content,
          warning: "",
          elapsed_ms: 0,
        },
        zone3_source: "local_offline_fallback",
        raw_question: questionText,
        normalized_question: msg.normalized_question || questionText,
      };

      chronological.push({
        id: msg.id,
        question: questionText,
        subjectLabel,
        elapsedMs: response.elapsed_ms ?? 0,
        mode,
        fromHistory: true,
        response,
        webSupplement: response.web_supplement ?? undefined,
        localSupplement: response.local_supplement ?? undefined,
      });
      pendingUser = null;
    }
  }

  if (pendingUser) {
    chronological.push({
      id: pendingUser.id,
      question: pendingUser.raw_question || pendingUser.content,
      subjectLabel: defaultSubjectLabel,
      elapsedMs: 0,
      mode: "hybrid",
      fromHistory: true,
    });
  }

  // Keep chronological oldest -> newest order for chatbot UX.
  return chronological;
}

function sanitizeTurnsForStorage(turns: AskTurn[]): AskTurn[] {
  return turns.slice(-30).map((t) => ({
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
  const [activeSessionId, setActiveSessionId] = useState<string | null>(() => loadLastSessionId());

  const [activeJob, setActiveJob] = useState<PersistedAskJob | null>(() => loadActiveAskJob());
  const [activeJobStage, setActiveJobStage] = useState<AskJobStage | null>(() =>
    loadActiveAskJob() ? "retrieving" : null
  );
  const [streamingTurnId, setStreamingTurnId] = useState<string | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);
  const streamStartMsRef = useRef<number>(0);

  const [turns, setTurns] = useState<AskTurn[]>(() => {
    const cached = loadPersistedAskTurns<AskTurn>();
    const savedJob = loadActiveAskJob();
    if (savedJob && !cached.some((t) => t.id === savedJob.turnId)) {
      return [
        ...cached,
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
      ];
    }
    return cached;
  });

  const inFlight = activeJob !== null || streamingTurnId !== null;
  const [elapsedSec, setElapsedSec] = useState<number>(() => {
    const saved = loadActiveAskJob();
    return saved ? Math.max(0, Math.floor((Date.now() - saved.startedAtMs) / 1000)) : 0;
  });
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);

  const [savedSessions, setSavedSessions] = useState<ChatSessionRecord[]>([]);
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

  useEffect(() => {
    savePersistedAskTurns(sanitizeTurnsForStorage(turns));
  }, [turns]);

  const updateTurn = useCallback((turnId: string, updater: (turn: AskTurn) => AskTurn) => {
    setTurns((prev) => prev.map((t) => (t.id === turnId ? updater(t) : t)));
  }, []);

  const setSelectedTopic = useCallback((topic: string) => {
    setSelectedTopicState(topic);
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
      const res = await getChatSessions(50, apiBase);
      setSavedSessions(res.sessions);
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setSessionsError(err.userMessageVi);
      } else {
        setSessionsError("Không thể tải danh sách đoạn chat.");
      }
    } finally {
      setLoadingSessions(false);
    }
  }, [apiBase]);

  const createNewChat = useCallback(async () => {
    if (inFlight) {
      return;
    }
    setSessionsError(null);
    try {
      const created = await createChatSession(
        {
          subject: selectedTopic === ALL_TOPICS_VALUE ? ALL_TOPICS_VALUE : selectedTopic,
        },
        apiBase
      );
      setActiveSessionId(created.session.id);
      saveLastSessionId(created.session.id);
      setTurns([]);
      setHighlightedChunkId(null);
      setSavedSessions((prev) => [
        created.session,
        ...prev.filter((s) => s.id !== created.session.id),
      ]);
    } catch {
      // Fallback gracefully when backend is temporarily offline
      setActiveSessionId(null);
      saveLastSessionId(null);
      setTurns([]);
      setHighlightedChunkId(null);
    }
  }, [apiBase, inFlight, selectedTopic]);

  const openSavedSession = useCallback(
    async (sessionId: string) => {
      if (inFlight || loadingSessionId) {
        return;
      }
      setLoadingSessionId(sessionId);
      setSessionsError(null);
      try {
        const detail = await getChatSessionDetail(sessionId, apiBase);
        const restoredTurns = chatMessagesToAskTurns(detail.session, detail.messages);
        setActiveSessionId(detail.session.id);
        saveLastSessionId(detail.session.id);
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
          setSessionsError("Không thể mở đoạn chat đã lưu.");
        }
      } finally {
        setLoadingSessionId(null);
      }
    },
    [apiBase, inFlight, loadingSessionId]
  );

  const renameSavedSession = useCallback(
    async (sessionId: string, newTitle: string) => {
      const trimmed = newTitle.trim();
      if (!trimmed) {
        return;
      }
      setSessionsError(null);
      try {
        const res = await renameChatSession(sessionId, trimmed, apiBase);
        setSavedSessions((prev) =>
          prev.map((s) => (s.id === sessionId ? res.session : s))
        );
      } catch (err: unknown) {
        if (err instanceof ApiClientError) {
          setSessionsError(err.userMessageVi);
        } else {
          setSessionsError("Không thể đổi tên đoạn chat.");
        }
      }
    },
    [apiBase]
  );

  // Load real indexed topics from GET /topics.
  useEffect(() => {
    const controller = new AbortController();
    void getTopics(apiBase, controller.signal)
      .then((res) => setAvailableTopics(res.topics))
      .catch(() => setAvailableTopics([]));
    return () => controller.abort();
  }, [apiBase, vaultVersion]);

  // Load saved SQLite chat sessions and restore active session on boot.
  useEffect(() => {
    const controller = new AbortController();
    setLoadingSessions(true);
    setSessionsError(null);
    void getChatSessions(50, apiBase, controller.signal)
      .then((res) => {
        setSavedSessions(res.sessions);
        if (!restoredOnBootRef.current && activeJobRef.current === null) {
          restoredOnBootRef.current = true;
          const lastId = loadLastSessionId();
          const targetId =
            lastId && res.sessions.some((s) => s.id === lastId)
              ? lastId
              : turns.length === 0
                ? (res.sessions[0]?.id ?? null)
                : null;
          if (targetId) {
            void getChatSessionDetail(targetId, apiBase, controller.signal)
              .then((detail) => {
                setActiveSessionId(detail.session.id);
                saveLastSessionId(detail.session.id);
                setSelectedTopicState(
                  detail.session.subject.toLowerCase() === ALL_TOPICS_VALUE
                    ? ALL_TOPICS_VALUE
                    : detail.session.subject
                );
                setTurns(chatMessagesToAskTurns(detail.session, detail.messages));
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

  // Resilient poll of active background Q&A job.
  const pollActiveJobOnce = useCallback(async () => {
    const job = activeJobRef.current;
    if (!job || pollInFlightRef.current) {
      return;
    }
    pollInFlightRef.current = true;
    try {
      const snap = await getAskStatus(job.jobId, apiBase);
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
        void getChatSessions(50, apiBase)
          .then((listRes) => setSavedSessions(listRes.sessions))
          .catch(() => {});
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
    } finally {
      pollInFlightRef.current = false;
    }
  }, [apiBase]);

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

  useEffect(() => {
    if (!streamingTurnId) {
      return;
    }
    const updateTimer = () => {
      if (streamStartMsRef.current > 0) {
        setElapsedSec(Math.max(0, Math.floor((Date.now() - streamStartMsRef.current) / 1000)));
      }
    };
    updateTimer();
    const tickId = window.setInterval(updateTimer, 500);
    return () => window.clearInterval(tickId);
  }, [streamingTurnId]);

  const stopRequest = useCallback(() => {
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
      streamAbortRef.current = null;
      const tid = streamingTurnId;
      setStreamingTurnId(null);
      setActiveJobStage(null);
      if (tid) {
        setTurns((prev) =>
          prev.map((t) =>
            t.id === tid
              ? {
                  ...t,
                  pending: false,
                  streaming: false,
                  jobStage: "cancelled",
                  error: "Bạn đã dừng yêu cầu đang chạy.",
                }
              : t
          )
        );
      }
      return;
    }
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
  }, [apiBase, streamingTurnId]);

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
        await deleteChatSession(sessionId, apiBase);
        setSavedSessions((prev) => prev.filter((s) => s.id !== sessionId));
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
          setSessionsError("Không thể xóa đoạn chat.");
        }
      } finally {
        setDeletingSessionId(null);
      }
    },
    [activeSessionId, apiBase, deletingSessionId]
  );

  const submitQuestion = useCallback(async () => {
    if (activeJobRef.current !== null || streamAbortRef.current !== null) {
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
    setElapsedSec(0);
    streamStartMsRef.current = startedAtMs;
    setStreamingTurnId(turnId);
    setActiveJobStage("retrieving");

    const controller = new AbortController();
    streamAbortRef.current = controller;

    // Append pending streaming turn chronologically at the bottom (modern AI chat flow).
    setTurns((prev) => [
      ...prev,
      {
        id: turnId,
        question: cleanQuestion,
        subjectLabel,
        elapsedMs: 0,
        mode: currentMode,
        pending: true,
        streaming: true,
        streamingText: "",
        fastPathSources: [],
        jobStage: "retrieving",
        startedAtMs,
      },
    ]);

    try {
      const finalRes = await postAskStream(
        {
          question: cleanQuestion,
          subject: selectedTopic === ALL_TOPICS_VALUE ? null : selectedTopic,
          top_k: topK,
          llm_url: llmUrl.trim() || null,
          session_id: activeSessionId,
          save_session: saveSession,
          mode: currentMode,
          history: boundedHistory,
          auto_supplement: currentMode === "hybrid",
        },
        {
          onSources: (srcEv) => {
            setActiveJobStage("synthesizing");
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId
                  ? {
                      ...t,
                      jobStage: "synthesizing",
                      fastPathSources: srcEv.sources,
                      fastPathRetrievedCount: srcEv.retrieved_count,
                      fastPathNormalizedQuestion: srcEv.normalized_question,
                      fastPathQueryRewritten: srcEv.query_rewritten,
                    }
                  : t
              )
            );
          },
          onToken: (tokEv) => {
            if (tokEv.zone === "web" || tokEv.zone === "local") {
              setActiveJobStage("supplementing");
            }
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId
                  ? {
                      ...t,
                      streaming: true,
                      streamingZone: tokEv.zone,
                      streamingText: `${t.streamingText ?? ""}${tokEv.delta}`,
                      elapsedMs: Date.now() - startedAtMs,
                    }
                  : t
              )
            );
          },
        },
        apiBase,
        controller.signal
      );

      if (finalRes.session_id) {
        setActiveSessionId(finalRes.session_id);
        saveLastSessionId(finalRes.session_id);
      }
      setTurns((prev) =>
        prev.map((t) =>
          t.id === turnId
            ? {
                ...t,
                pending: false,
                streaming: false,
                jobStage: "done",
                elapsedMs: finalRes.elapsed_ms ?? Date.now() - startedAtMs,
                response: finalRes,
                error: undefined,
                webSupplement: finalRes.web_supplement ?? undefined,
                localSupplement: finalRes.local_supplement ?? undefined,
              }
            : t
        )
      );
      void getChatSessions(50, apiBase)
        .then((listRes) => setSavedSessions(listRes.sessions))
        .catch(() => {});
    } catch (err: unknown) {
      const isAborted = err instanceof ApiClientError && err.isAborted;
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
                streaming: false,
                jobStage: isAborted ? "cancelled" : "error",
                elapsedMs: Date.now() - startedAtMs,
                error: message,
              }
            : t
        )
      );
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      setStreamingTurnId((cur) => (cur === turnId ? null : cur));
      setActiveJobStage(null);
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
        createNewChat,
        openSavedSession,
        renameSavedSession,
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
