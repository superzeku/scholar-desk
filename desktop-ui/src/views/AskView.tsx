import { useState } from "react";
import type { AgentStepType } from "../api/types";
import { GroundingBadge } from "../components/Badge";
import { HistoryIcon, RefreshIcon, StopCircleIcon, TrashIcon } from "../components/Icons";
import { SafeMarkdown } from "../components/SafeMarkdown";
import {
  ALL_TOPICS_VALUE,
  MAX_WEB_FETCHES_PER_SESSION,
  useAskSession,
} from "../context/AskSessionContext";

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

function formatSessionTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso.slice(0, 16);
  }
  return parsed.toLocaleString("vi-VN", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function AskView() {
  const {
    qaMode,
    setQaMode,
    webFetchEnabled,
    remainingWebQuota,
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
    elapsedSec,
    highlightedChunkId,
    setHighlightedChunkId,
    savedSessions,
    loadingSessions,
    sessionsError,
    loadingSessionId,
    deletingSessionId,
    refreshSessions,
    openSavedSession,
    deleteSavedSession,
    submitQuestion,
    requestLocalSupplement,
    requestWebPreview,
    cancelWebPreview,
    confirmWebSupplement,
    saveWebSupplementNote,
    stopRequest,
    resetSession,
  } = useAskSession();

  const [drawerOpen, setDrawerOpen] = useState(false);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void submitQuestion();
  };

  const handleTextareaKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key !== "Enter") {
      return;
    }
    // Vietnamese IME safety (Unikey / EVKey Telex & VNI): ignore Enter during active composition.
    if (e.nativeEvent.isComposing || e.keyCode === 229 || e.nativeEvent.keyCode === 229) {
      return;
    }
    if (e.shiftKey || e.ctrlKey || e.altKey || e.metaKey) {
      return;
    }
    e.preventDefault();
    if (!inFlight && draftQuestion.trim()) {
      void submitQuestion();
    }
  };

  const handleToggleDrawer = () => {
    const nextOpen = !drawerOpen;
    setDrawerOpen(nextOpen);
    if (nextOpen) {
      void refreshSessions();
    }
  };

  const topicOptions =
    selectedTopic !== ALL_TOPICS_VALUE && !availableTopics.includes(selectedTopic)
      ? [selectedTopic, ...availableTopics]
      : availableTopics;

  return (
    <div className="workspace-inner">
      <div className="page-header">
        <div>
          <h1 className="page-title">Hỏi đáp từ tài liệu của bạn</h1>
          <p className="page-subtitle">
            Đặt câu hỏi trực tiếp trên giáo trình, bài giảng và ghi chú của bạn. Mọi câu trả lời
            luôn ưu tiên trích dẫn nguồn cụ thể và kiểm chứng nội bộ trước.
          </p>
        </div>

        <div className="row-gap">
          <button
            type="button"
            className={`btn btn-sm ${drawerOpen ? "btn-active" : ""}`}
            onClick={handleToggleDrawer}
            aria-expanded={drawerOpen}
          >
            <HistoryIcon size={14} />
            <span>
              Lịch sử phiên{savedSessions.length > 0 ? ` (${savedSessions.length})` : ""}
            </span>
          </button>

          {(turns.length > 0 || activeSessionId !== null) && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={resetSession}
              disabled={inFlight}
            >
              Phiên hỏi đáp mới
            </button>
          )}
        </div>
      </div>

      {drawerOpen && (
        <section className="card session-drawer" aria-label="Lịch sử phiên hỏi đáp">
          <div className="row-between">
            <div>
              <div className="card-title">Các phiên hỏi đáp đã lưu (SQLite cục bộ)</div>
              <div className="card-muted">
                Chọn một phiên để tiếp tục hỏi đáp đa lượt với ngữ cảnh tối đa 3 lượt gần nhất.
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void refreshSessions()}
              disabled={loadingSessions}
            >
              <RefreshIcon size={14} />
              {loadingSessions ? "Đang tải..." : "Làm mới"}
            </button>
          </div>

          {sessionsError && <div className="notice notice-error">{sessionsError}</div>}

          {!loadingSessions && savedSessions.length === 0 && !sessionsError && (
            <div className="card-muted">
              Chưa có phiên nào được lưu. Bật tùy chọn <strong>Lưu phiên</strong> khi gửi câu hỏi
              để lưu lịch sử qua các lần khởi động lại.
            </div>
          )}

          {savedSessions.length > 0 && (
            <div className="session-list">
              {savedSessions.map((sess) => {
                const isActive = sess.session_id === activeSessionId;
                const isOpening = loadingSessionId === sess.session_id;
                const isDeleting = deletingSessionId === sess.session_id;
                return (
                  <div
                    key={sess.session_id}
                    className={`session-item ${isActive ? "active" : ""}`}
                  >
                    <button
                      type="button"
                      className="session-item-main"
                      disabled={inFlight || isOpening || isDeleting}
                      onClick={() => {
                        void openSavedSession(sess.session_id).then(() => setDrawerOpen(false));
                      }}
                    >
                      <div className="session-item-title">
                        {isOpening ? "Đang mở phiên..." : sess.title}
                      </div>
                      <div className="session-item-meta">
                        <span className="badge mono">
                          {sess.subject.toLowerCase() === ALL_TOPICS_VALUE
                            ? "Tất cả tài liệu"
                            : sess.subject}
                        </span>
                        <span className="mono">{formatSessionTimestamp(sess.updated_at)}</span>
                        {isActive && <span className="session-active-tag">Đang mở</span>}
                      </div>
                    </button>

                    <button
                      type="button"
                      className="btn btn-sm session-delete-btn"
                      title="Xóa phiên này khỏi lịch sử SQLite"
                      aria-label={`Xóa phiên ${sess.title}`}
                      disabled={isDeleting || isOpening}
                      onClick={() => void deleteSavedSession(sess.session_id)}
                    >
                      <TrashIcon size={14} />
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}

      <form className="card field-stack" onSubmit={handleSubmit}>
        <div className="row-between" style={{ gap: 10, flexWrap: "wrap" }}>
          <div className="mode-segmented" role="group" aria-label="Chế độ hỏi đáp">
            <button
              type="button"
              className={`mode-segment ${qaMode === "strict" ? "active" : ""}`}
              onClick={() => setQaMode("strict")}
              disabled={inFlight}
            >
              Chỉ từ tài liệu của bạn
            </button>
            <button
              type="button"
              className={`mode-segment ${qaMode === "hybrid" ? "active" : ""}`}
              onClick={() => setQaMode("hybrid")}
              disabled={inFlight}
            >
              Mở rộng (Có kiểm soát)
            </button>
          </div>

          <span className="card-muted" style={{ fontSize: 12 }}>
            {qaMode === "strict"
              ? "Chỉ trả lời từ tài liệu trong thư viện (kiểm chứng Lean 4), từ chối an toàn nếu thiếu bằng chứng."
              : "Luôn ưu tiên trích dẫn từ thư viện trước; cho phép chọn bổ sung bằng AI Local hoặc Web 1 chiều khi thiếu."}
          </span>
        </div>

        <div className="field">
          <label htmlFor="ask-question">Câu hỏi của bạn</label>
          <textarea
            id="ask-question"
            className="textarea"
            value={draftQuestion}
            onChange={(e) => setDraftQuestion(e.target.value)}
            onKeyDown={handleTextareaKeyDown}
            placeholder="Nhập câu hỏi về khái niệm, bài giảng, định lý, án lệ hoặc tài liệu học tập của bạn..."
            disabled={inFlight}
            required
          />
          <div className="input-hint">Enter để gửi · Shift + Enter để xuống dòng</div>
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
              onChange={(e) => setSelectedTopic(e.target.value)}
              disabled={inFlight}
            >
              <option value={ALL_TOPICS_VALUE}>Tất cả tài liệu</option>
              {topicOptions.map((topic) => (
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
                <button type="button" className="btn btn-danger" onClick={stopRequest}>
                  <StopCircleIcon size={15} />
                  Dừng
                </button>
              </>
            )}
            <button
              type="submit"
              className="btn btn-primary"
              disabled={inFlight || !draftQuestion.trim()}
            >
              {inFlight ? "Đang trả lời..." : "Gửi câu hỏi"}
            </button>
          </div>
        </div>
      </form>

      {turns.length === 0 && !inFlight && (
        <div className="empty-state">
          Chưa có câu hỏi nào trong phiên này. Bạn có thể hỏi ngay trên{" "}
          <strong>Tất cả tài liệu</strong> hoặc mở lại một phiên cũ trong{" "}
          <strong>Lịch sử phiên</strong>.
        </div>
      )}

      {turns.map((turn) => {
        const answer = turn.response?.answer;
        const missingAspects = turn.response?.missing_aspects ?? [];
        const isHybridTurn = (turn.response?.mode ?? turn.mode) === "hybrid";
        const highConfGrounded =
          answer?.status === "GROUNDED" &&
          missingAspects.length === 0 &&
          (answer.confidence ?? 0) >= 0.7;
        const canLocalSupplement =
          isHybridTurn &&
          Boolean(
            turn.response?.can_use_local_supplement ||
              answer?.status === "REFUSED" ||
              missingAspects.length > 0
          );
        const canWebSupplement =
          isHybridTurn &&
          webFetchEnabled &&
          remainingWebQuota > 0 &&
          !highConfGrounded &&
          Boolean(
            turn.response?.can_use_web_supplement ||
              answer?.status === "REFUSED" ||
              missingAspects.length > 0
          );

        const webDisabledTooltip = !webFetchEnabled
          ? "Tra cứu Web 1 chiều đang tắt. Bật trong mục Hệ thống để sử dụng."
          : remainingWebQuota <= 0
            ? `Đã dùng hết ${MAX_WEB_FETCHES_PER_SESSION}/${MAX_WEB_FETCHES_PER_SESSION} lượt tra cứu Web trong phiên này.`
            : highConfGrounded
              ? "Tài liệu trong Vault đã trả lời đủ với độ tin cậy cao (Ưu tiên dữ liệu cục bộ)."
              : "Tra cứu Web 1 chiều chỉ gửi tối đa 8 từ khóa học thuật qua HTTP GET sau khi bạn xác nhận.";

        const showZone3 =
          isHybridTurn &&
          Boolean(
            canLocalSupplement ||
              turn.localSupplement ||
              turn.webPreview ||
              turn.webSupplement ||
              turn.localSupplementError ||
              turn.webPreviewError ||
              turn.webSupplementError
          );

        return (
          <div key={turn.id} className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <div className="row-between" style={{ paddingBottom: 10, borderBottom: "1px solid var(--border-hairline)" }}>
              <div>
                <div style={{ fontWeight: 600 }}>{turn.question}</div>
                <div className="card-muted">
                  Phạm vi: <code className="mono">{turn.subjectLabel}</code>
                  {" · "}
                  <code className="mono">
                    {isHybridTurn ? "Mở rộng" : "Nghiêm ngặt"}
                  </code>
                  {turn.fromHistory ? (
                    <>
                      {" "}
                      · <code className="mono">Đã lưu</code>
                    </>
                  ) : (
                    <>
                      {" "}
                      · Thời gian: <code className="mono">{(turn.elapsedMs / 1000).toFixed(2)}s</code>
                    </>
                  )}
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
                  {!turn.fromHistory && (
                    <span className="card-muted mono">
                      Độ tin cậy: {Math.round(answer.confidence * 100)}%
                    </span>
                  )}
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

            {/* ZONE 1 — Đã xác minh (GROUNDED · Lean 4) */}
            {answer && (
              <section className="answer-zone zone-verified" aria-label="Phần đã xác minh từ Vault">
                <div className="zone-header">
                  <span className="zone-title">
                    Vùng 1 · Đã xác minh từ Vault (Lean 4)
                  </span>
                  <span className="badge mono">
                    {answer.status === "GROUNDED" ? "GROUNDED · Lean 4" : "REFUSED · Fail-Closed"}
                  </span>
                </div>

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
              </section>
            )}

            {/* ZONE 2 — Phần tài liệu còn thiếu (MISSING) */}
            {missingAspects.length > 0 && (
              <section className="answer-zone zone-missing" aria-label="Phần tài liệu còn thiếu">
                <div className="zone-header">
                  <span className="zone-title">Vùng 2 · Phần tài liệu còn thiếu trong Vault</span>
                  <span className="badge mono">MISSING</span>
                </div>
                <ul className="missing-list">
                  {missingAspects.map((item, idx) => (
                    <li key={`${turn.id}-missing-${idx}`}>{item}</li>
                  ))}
                </ul>
              </section>
            )}

            {/* ZONE 3 — Phần bổ sung (Opt-In Actions & Cards) */}
            {showZone3 && (
              <section className="answer-zone zone-supplement" aria-label="Phần bổ sung tùy chọn">
                <div className="zone-header">
                  <span className="zone-title">Vùng 3 · Phần bổ sung tùy chọn (Chưa xác minh Vault)</span>
                  <span className="card-muted mono" style={{ fontSize: 11.5 }}>
                    Web 1 chiều: còn {remainingWebQuota}/{MAX_WEB_FETCHES_PER_SESSION} lượt
                  </span>
                </div>

                <div className="row-gap" style={{ flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={Boolean(turn.localSupplementLoading) || !canLocalSupplement}
                    onClick={() => void requestLocalSupplement(turn.id)}
                  >
                    {turn.localSupplementLoading
                      ? "Đang gọi AI Local (Qwen)..."
                      : turn.localSupplement
                        ? "Tạo lại giải thích AI Local (Qwen · Offline)"
                        : "Giải thích bằng AI Local (Qwen · Offline)"}
                  </button>

                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={
                      Boolean(turn.webPreviewLoading) ||
                      Boolean(turn.webSupplementLoading) ||
                      !canWebSupplement
                    }
                    title={webDisabledTooltip}
                    onClick={() => void requestWebPreview(turn.id)}
                  >
                    {turn.webPreviewLoading
                      ? "Đang chuẩn bị từ khóa..."
                      : `Tra cứu Web 1 chiều (còn ${remainingWebQuota}/${MAX_WEB_FETCHES_PER_SESSION} lượt)`}
                  </button>
                </div>

                {turn.localSupplementError && (
                  <div className="notice notice-error">{turn.localSupplementError}</div>
                )}

                {turn.webPreviewError && (
                  <div className="notice notice-warn">{turn.webPreviewError}</div>
                )}

                {/* Inline Human-in-the-Loop Confirmation Box before ANY outbound HTTP GET */}
                {turn.webPreview && turn.webPreview.allowed && (
                  <div className="web-confirm-box" role="region" aria-label="Xác nhận từ khóa tra cứu Web">
                    <div className="row-between">
                      <strong>Xác nhận tra cứu Web 1 chiều (Human-in-the-Loop)</strong>
                      <span className="badge mono">HTTP GET ONLY</span>
                    </div>
                    <div style={{ fontSize: 13 }}>
                      Chỉ gửi duy nhất cụm từ khóa này:{" "}
                      <code className="mono web-keyword-pill">
                        [{turn.webPreview.sanitized_query}]
                      </code>
                    </div>
                    <div className="card-muted mono" style={{ fontSize: 12 }}>
                      Tên miền cho phép: {turn.webPreview.target_domains.join(", ")} · Còn{" "}
                      {turn.webPreview.remaining_quota}/{MAX_WEB_FETCHES_PER_SESSION} lượt
                    </div>
                    <div className="card-muted" style={{ fontSize: 12 }}>
                      Không gửi tệp, đường dẫn, đoạn trích Vault hay lịch sử trò chuyện.
                    </div>
                    <div className="row-gap">
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        disabled={Boolean(turn.webSupplementLoading)}
                        onClick={() => void confirmWebSupplement(turn.id)}
                      >
                        {turn.webSupplementLoading
                          ? "Đang kéo & tóm tắt cục bộ..."
                          : "Xác nhận kéo dữ liệu"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={Boolean(turn.webSupplementLoading)}
                        onClick={() => cancelWebPreview(turn.id)}
                      >
                        Hủy
                      </button>
                    </div>
                  </div>
                )}

                {turn.webSupplementError && (
                  <div className="notice notice-error">{turn.webSupplementError}</div>
                )}

                {/* Local Qwen Unverified Card */}
                {turn.localSupplement && (
                  <div className="supplement-card supplement-card-local">
                    <div className="row-between">
                      <span className="badge badge-warn mono">UNVERIFIED · AI Local (Qwen)</span>
                      <span className="card-muted mono" style={{ fontSize: 11.5 }}>
                        Offline · {(turn.localSupplement.elapsed_ms / 1000).toFixed(2)}s
                      </span>
                    </div>
                    <div className="notice notice-warn" style={{ padding: "8px 10px", fontSize: 12.5 }}>
                      {turn.localSupplement.warning}
                    </div>
                    <SafeMarkdown markdown={turn.localSupplement.text} citations={[]} />
                  </div>
                )}

                {/* External One-Way Web Card */}
                {turn.webSupplement && (
                  <div className="supplement-card supplement-card-web">
                    <div className="row-between" style={{ flexWrap: "wrap", gap: 8 }}>
                      <span className="badge mono">WEB · Nguồn ngoài (Chưa vào Vault)</span>
                      <div className="row-gap">
                        <span className="card-muted mono" style={{ fontSize: 11.5 }}>
                          Từ khóa: [{turn.webSupplement.sanitized_query}] ·{" "}
                          {(turn.webSupplement.elapsed_ms / 1000).toFixed(2)}s
                        </span>
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          disabled={Boolean(turn.webSavingNote)}
                          onClick={() => void saveWebSupplementNote(turn.id)}
                        >
                          {turn.webSavingNote
                            ? "Đang lưu..."
                            : "Lưu tóm tắt vào Inbox (.md)"}
                        </button>
                      </div>
                    </div>

                    <div className="notice" style={{ padding: "8px 10px", fontSize: 12.5 }}>
                      {turn.webSupplement.warning}
                    </div>

                    {turn.webSavedFilename && (
                      <div className="notice notice-ok" style={{ padding: "8px 10px", fontSize: 12.5 }}>
                        Đã lưu vào Inbox: <code className="mono">{turn.webSavedFilename}</code>.
                        Mở tab <strong>Sắp xếp file</strong> để tổ chức và lập chỉ mục vào Vault ngoại tuyến.
                      </div>
                    )}

                    {turn.webSaveError && (
                      <div className="notice notice-error">{turn.webSaveError}</div>
                    )}

                    <SafeMarkdown markdown={turn.webSupplement.summary} citations={[]} />

                    {turn.webSupplement.sources.length > 0 && (
                      <div className="web-sources-list">
                        <div className="card-muted" style={{ fontWeight: 600 }}>
                          Nguồn đã trích xuất ({turn.webSupplement.sources.length})
                        </div>
                        {turn.webSupplement.sources.map((src, sIdx) => (
                          <div key={`${turn.id}-websrc-${sIdx}`} className="web-source-item">
                            <div className="row-between" style={{ gap: 8 }}>
                              <strong style={{ fontSize: 13 }}>{src.title}</strong>
                              <span className="badge mono">{src.domain}</span>
                            </div>
                            <div className="card-muted mono" style={{ fontSize: 11.5, wordBreak: "break-all" }}>
                              {src.url}
                            </div>
                            <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>
                              {src.snippet}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </section>
            )}
          </div>
        );
      })}
    </div>
  );
}
