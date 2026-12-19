import { useEffect, useRef, useState } from "react";
import { ApiClientError, getTopics, postAsk } from "../api/client";
import type { AgentStepType, AskResponse } from "../api/types";
import { GroundingBadge } from "../components/Badge";
import { StopCircleIcon } from "../components/Icons";
import { SafeMarkdown } from "../components/SafeMarkdown";

interface AskTurn {
  id: string;
  question: string;
  subjectLabel: string;
  elapsedMs: number;
  response?: AskResponse;
  error?: string;
}

interface AskViewProps {
  apiBase: string;
  llmUrl: string;
}

const ALL_TOPICS_VALUE = "all";

const AGENT_STEP_LABELS_VI: Record<AgentStepType, string> = {
  route: "Phân luồng",
  decompose: "Phân tách truy vấn",
  retrieve: "Truy xuất",
  evaluate: "Đánh giá bằng chứng",
  rewrite: "Viết lại truy vấn",
  verify: "Kiểm chứng",
};

function formatPageRange(start: number, end: number): string {
  return start === end ? `Trang ${start}` : `Trang ${start}–${end}`;
}

export function AskView({ apiBase, llmUrl }: AskViewProps) {
  const [selectedTopic, setSelectedTopic] = useState<string>(ALL_TOPICS_VALUE);
  const [availableTopics, setAvailableTopics] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(5);
  const [saveSession, setSaveSession] = useState(true);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const [turns, setTurns] = useState<AskTurn[]>([]);
  const [inFlight, setInFlight] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [highlightedChunkId, setHighlightedChunkId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  // Load real indexed topics from GET /topics (never hardcoded fake topics).
  useEffect(() => {
    const controller = new AbortController();
    void getTopics(apiBase, controller.signal)
      .then((res) => setAvailableTopics(res.topics))
      .catch(() => setAvailableTopics([]));
    return () => controller.abort();
  }, [apiBase]);

  // Live elapsed timer while local LLM (`-np 1`) is generating.
  useEffect(() => {
    if (!inFlight) {
      return;
    }
    const startedAt = Date.now();
    setElapsedSec(0);
    const id = window.setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - startedAt) / 1000));
    }, 500);
    return () => window.clearInterval(id);
  }, [inFlight]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (inFlight) {
      return;
    }
    const cleanQuestion = question.trim();
    if (!cleanQuestion) {
      return;
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setInFlight(true);
    setHighlightedChunkId(null);

    const startedAt = performance.now();
    const turnId = `turn-${Date.now()}`;
    const subjectLabel =
      selectedTopic === ALL_TOPICS_VALUE ? "Tất cả tài liệu" : selectedTopic;

    try {
      const res = await postAsk(
        {
          question: cleanQuestion,
          subject: selectedTopic === ALL_TOPICS_VALUE ? null : selectedTopic,
          top_k: topK,
          llm_url: llmUrl.trim() || null,
          session_id: saveSession ? activeSessionId : null,
          save_session: saveSession,
        },
        apiBase,
        controller.signal
      );

      if (res.session_id) {
        setActiveSessionId(res.session_id);
      }

      setTurns((prev) => [
        ...prev,
        {
          id: turnId,
          question: cleanQuestion,
          subjectLabel,
          elapsedMs: Math.round(performance.now() - startedAt),
          response: res,
        },
      ]);
      setQuestion("");
    } catch (err: unknown) {
      const message =
        err instanceof ApiClientError
          ? err.userMessageVi
          : "Đã xảy ra lỗi không xác định khi gửi câu hỏi.";
      setTurns((prev) => [
        ...prev,
        {
          id: turnId,
          question: cleanQuestion,
          subjectLabel,
          elapsedMs: Math.round(performance.now() - startedAt),
          error: message,
        },
      ]);
    } finally {
      abortRef.current = null;
      setInFlight(false);
    }
  };

  const handleResetSession = () => {
    setActiveSessionId(null);
    setTurns([]);
    setHighlightedChunkId(null);
  };

  return (
    <div className="workspace-inner">
      <div className="page-header">
        <div>
          <h1 className="page-title">Hỏi đáp AI</h1>
          <p className="page-subtitle">
            Đặt câu hỏi trực tiếp trên toàn bộ tài liệu trong Vault hoặc lọc theo một chủ đề cụ thể.
            Mọi câu trả lời đều qua cổng kiểm chứng trích dẫn Lean 4.
          </p>
        </div>
        {turns.length > 0 && (
          <button
            type="button"
            className="btn btn-sm"
            onClick={handleResetSession}
            disabled={inFlight}
          >
            Phiên hỏi đáp mới
          </button>
        )}
      </div>

      <form className="card field-stack" onSubmit={(e) => void handleSubmit(e)}>
        <div className="field">
          <label htmlFor="ask-question">Câu hỏi của bạn</label>
          <textarea
            id="ask-question"
            className="textarea"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Nhập câu hỏi dựa trên tài liệu học tập của bạn và nhấn Gửi câu hỏi..."
            disabled={inFlight}
            required
          />
        </div>

        <div className="row-between">
          <div className="filter-bar">
            <label htmlFor="ask-topic-select" className="card-muted">
              Phạm vi:
            </label>
            <select
              id="ask-topic-select"
              className="select"
              value={selectedTopic}
              onChange={(e) => {
                setSelectedTopic(e.target.value);
                if (activeSessionId) {
                  setActiveSessionId(null);
                }
              }}
              disabled={inFlight}
            >
              <option value={ALL_TOPICS_VALUE}>Tất cả tài liệu</option>
              {availableTopics.map((topic) => (
                <option key={topic} value={topic}>
                  {topic}
                </option>
              ))}
            </select>

            <label htmlFor="ask-topk" className="card-muted">
              top_k:
            </label>
            <input
              id="ask-topk"
              type="number"
              min={1}
              max={50}
              className="input input-topk"
              value={topK}
              onChange={(e) => setTopK(Math.max(1, Math.min(50, Number(e.target.value) || 5)))}
              disabled={inFlight}
            />

            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={saveSession}
                onChange={(e) => setSaveSession(e.target.checked)}
                disabled={inFlight}
              />
              Lưu phiên
            </label>
          </div>

          <div className="row-gap">
            {inFlight && (
              <>
                <span className="card-muted mono">Đang xử lý cục bộ… {elapsedSec}s</span>
                <button type="button" className="btn btn-danger" onClick={handleStop}>
                  <StopCircleIcon size={15} />
                  Dừng
                </button>
              </>
            )}
            <button
              type="submit"
              className="btn btn-primary"
              disabled={inFlight || !question.trim()}
            >
              {inFlight ? "Đang trả lời..." : "Gửi câu hỏi"}
            </button>
          </div>
        </div>
      </form>

      {turns.length === 0 && !inFlight && (
        <div className="empty-state">
          Chưa có câu hỏi nào trong phiên này. Bạn có thể hỏi ngay trên{" "}
          <strong>Tất cả tài liệu</strong> mà không cần chọn chủ đề trước.
        </div>
      )}

      {turns.map((turn) => {
        const answer = turn.response?.answer;
        return (
          <div key={turn.id} className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="row-between" style={{ paddingBottom: 10, borderBottom: "1px solid var(--border-hairline)" }}>
              <div>
                <div style={{ fontWeight: 600 }}>{turn.question}</div>
                <div className="card-muted">
                  Phạm vi: <code className="mono">{turn.subjectLabel}</code> · Thời gian:{" "}
                  <code className="mono">{(turn.elapsedMs / 1000).toFixed(2)}s</code>
                  {turn.response && (
                    <>
                      {" "}
                      · Truy xuất: <code className="mono">{turn.response.retrieved_count}</code> đoạn
                    </>
                  )}
                </div>
              </div>

              {answer && (
                <div className="row-gap">
                  <span className="card-muted mono">
                    Độ tin cậy: {Math.round(answer.confidence * 100)}%
                  </span>
                  <GroundingBadge status={answer.status} />
                </div>
              )}
            </div>

            {turn.error && <div className="notice notice-error">{turn.error}</div>}

            {turn.response?.agent_trace && (
              <details className="agent-trace">
                <summary className="agent-trace-summary">
                  <span>
                    Quá trình truy xuất ·{" "}
                    {turn.response.agent_trace.mode === "agentic" ? "Agentic" : "Nhanh"} ·{" "}
                    {turn.response.agent_trace.steps.length} bước
                    {turn.response.agent_trace.rewritten ? " · Đã thử lại" : ""}
                  </span>
                  <span className="mono card-muted">
                    {turn.response.agent_trace.iterations} vòng
                  </span>
                </summary>
                <div className="agent-trace-steps">
                  {turn.response.agent_trace.steps.map((step, idx) => (
                    <div key={`${turn.id}-step-${idx}`} className="agent-trace-step">
                      <div className="agent-trace-step-head">
                        <span className="agent-trace-step-label">
                          {idx + 1}. {AGENT_STEP_LABELS_VI[step.step_type]}
                        </span>
                        <span className="agent-trace-step-meta mono">
                          {step.step_type === "retrieve" || step.step_type === "evaluate"
                            ? `${step.chunks_found} đoạn · `
                            : ""}
                          {step.elapsed_ms} ms
                        </span>
                      </div>
                      {step.note && <div className="agent-trace-note">{step.note}</div>}
                      {step.queries.length > 0 && (
                        <div className="agent-trace-queries">
                          {step.queries.map((q, qIdx) => (
                            <code key={`${turn.id}-q-${idx}-${qIdx}`} className="agent-trace-query">
                              {q}
                            </code>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </details>
            )}

            {answer && (
              <>
                {answer.status === "REFUSED" && answer.refusal_reason && (
                  <div className="notice notice-error">
                    <strong>Lý do từ chối (Fail-Closed):</strong> {answer.refusal_reason}
                  </div>
                )}

                <SafeMarkdown
                  markdown={answer.answer_markdown}
                  citations={answer.citations}
                  onSelectCitation={(chunkId) => setHighlightedChunkId(chunkId)}
                />

                {answer.citations.length > 0 && (
                  <div>
                    <div className="card-muted" style={{ fontWeight: 600, marginTop: 4 }}>
                      Nguồn trích dẫn đã xác minh ({answer.citations.length})
                    </div>
                    <div className="citations-grid">
                      {answer.citations.map((cit) => (
                        <div
                          key={cit.chunk_id}
                          className={`citation-card ${
                            highlightedChunkId === cit.chunk_id ? "highlighted" : ""
                          }`}
                        >
                          <div className="citation-path mono">{cit.rel_path}</div>
                          <div className="citation-meta">
                            <span>{formatPageRange(cit.page_start, cit.page_end)}</span>
                            <span className="mono">{cit.chunk_id}</span>
                          </div>
                          <blockquote className="citation-quote">{cit.quote_span}</blockquote>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        );
      })}
    </div>
  );
}
