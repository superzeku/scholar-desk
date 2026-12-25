import { useEffect, useRef, useState } from "react";
import type { AgentStepType, AskJobStage, Citation } from "../api/types";
import { GroundingBadge } from "../components/Badge";
import {
  CitationDrawer,
  type CitationInspectorTarget,
} from "../components/CitationDrawer";
import {
  CheckIcon,
  EditIcon,
  PanelLeftIcon,
  PlusIcon,
  RefreshIcon,
  StopCircleIcon,
  TrashIcon,
} from "../components/Icons";
import { SafeMarkdown } from "../components/SafeMarkdown";
import { ALL_TOPICS_VALUE, useAskSession } from "../context/AskSessionContext";
import { useI18n } from "../i18n/I18nContext";

function formatPageRange(start: number, end: number, pageWord: string): string {
  return start === end ? `${pageWord} ${start}` : `${pageWord} ${start}–${end}`;
}

function formatSessionTimestamp(iso: string, locale: "en" | "vi"): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso.slice(0, 16);
  }
  const diffMs = Date.now() - parsed.getTime();
  const diffMin = Math.floor(diffMs / 60_000);
  if (diffMin >= 0 && diffMin < 1) {
    return locale === "vi" ? "Vừa xong" : "Just now";
  }
  if (diffMin >= 1 && diffMin < 60) {
    return locale === "vi" ? `${diffMin} phút` : `${diffMin}m ago`;
  }
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr >= 1 && diffHr < 24) {
    return locale === "vi" ? `${diffHr} giờ` : `${diffHr}h ago`;
  }
  return parsed.toLocaleString(locale === "vi" ? "vi-VN" : "en-US", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function summarizeDomains(domains: string[]): string {
  const unique: string[] = [];
  for (const d of domains) {
    if (d && !unique.includes(d)) {
      unique.push(d);
    }
  }
  if (unique.length <= 3) {
    return unique.join(", ");
  }
  return `${unique.slice(0, 3).join(", ")}…`;
}

export function AskView() {
  const { locale, t } = useI18n();
  const {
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
    createNewChat,
    openSavedSession,
    renameSavedSession,
    deleteSavedSession,
    submitQuestion,
    requestLocalSupplement,
    retryWebSupplement,
    saveWebSupplementNote,
    stopRequest,
  } = useAskSession();

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [renamingSessionId, setRenamingSessionId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [copiedUrlKey, setCopiedUrlKey] = useState<string | null>(null);
  const [inspectorTarget, setInspectorTarget] = useState<CitationInspectorTarget | null>(null);

  const threadEndRef = useRef<HTMLDivElement | null>(null);

  // Auto-scroll smoothly to the latest reply in chronological order
  useEffect(() => {
    if (turns.length === 0) {
      return;
    }
    const el = threadEndRef.current;
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "end" });
    }
  }, [turns.length, turns[turns.length - 1]?.pending]);

  const stageLabelMap: Record<AskJobStage, string> = {
    queued: t.ask.stageQueued,
    retrieving: t.ask.stageRetrieving,
    synthesizing: t.ask.stageSynthesizing,
    supplementing: t.ask.stageSupplementing,
    done: t.ask.stageDone,
    cancelled: t.ask.stageCancelled,
    error: t.ask.stageError,
  };

  const stepLabelMap: Record<AgentStepType, string> = {
    route: t.ask.stepRoute,
    decompose: t.ask.stepDecompose,
    retrieve: t.ask.stepRetrieve,
    evaluate: t.ask.stepEvaluate,
    rewrite: t.ask.stepRewrite,
    verify: t.ask.stepVerify,
  };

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

  const handleStartRename = (sessionId: string, currentTitle: string) => {
    setConfirmDeleteId(null);
    setRenamingSessionId(sessionId);
    setRenameDraft(currentTitle);
  };

  const handleCommitRename = async (sessionId: string) => {
    const trimmed = renameDraft.trim();
    setRenamingSessionId(null);
    if (trimmed) {
      await renameSavedSession(sessionId, trimmed);
    }
  };

  const handleCopyUrl = (key: string, url: string) => {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      void navigator.clipboard.writeText(url).then(() => {
        setCopiedUrlKey(key);
        window.setTimeout(() => {
          setCopiedUrlKey((prev) => (prev === key ? null : prev));
        }, 1800);
      });
    }
  };

  const handleInspectCitation = (citation: Citation, questionText: string) => {
    setHighlightedChunkId(citation.chunk_id);
    setInspectorTarget({
      relPath: citation.rel_path,
      filename: citation.filename,
      page: citation.page_start,
      quoteSpan: citation.quote_span,
      queryTerms: questionText,
    });
  };

  const topicOptions =
    selectedTopic !== ALL_TOPICS_VALUE && !availableTopics.includes(selectedTopic)
      ? [selectedTopic, ...availableTopics]
      : availableTopics;

  const canClickWebAction = webFetchEnabled || qaMode === "hybrid";

  return (
    <div className={`chat-workspace ${sidebarOpen ? "with-sidebar" : "sidebar-collapsed"}`}>
      {/* Collapsible Chat History Sidebar */}
      {sidebarOpen && (
        <aside className="chat-sidebar" aria-label={t.ask.chatHistoryTitle}>
          <div className="chat-sidebar-top">
            <button
              type="button"
              className="btn btn-primary chat-new-btn"
              onClick={() => void createNewChat()}
              disabled={inFlight}
            >
              <PlusIcon size={15} />
              <span>{t.ask.newChatBtn.replace(/^\+\s*/, "")}</span>
            </button>
          </div>

          <div className="chat-sidebar-header">
            <span className="chat-sidebar-heading">
              {t.ask.chatHistoryTitle}
              {savedSessions.length > 0 ? ` (${savedSessions.length})` : ""}
            </span>
            <button
              type="button"
              className="chat-icon-btn"
              title={t.ask.refresh}
              aria-label={t.ask.refresh}
              onClick={() => void refreshSessions()}
              disabled={loadingSessions}
            >
              <RefreshIcon size={13} />
            </button>
          </div>

          {sessionsError && (
            <div className="notice notice-error" style={{ margin: "0 10px 8px", fontSize: 12 }}>
              {sessionsError}
            </div>
          )}

          <div className="chat-sidebar-list">
            {!loadingSessions && savedSessions.length === 0 && !sessionsError && (
              <div className="chat-sidebar-empty">{t.ask.noSavedSessions}</div>
            )}

            {savedSessions.map((sess) => {
              const isActive = sess.id === activeSessionId;
              const isOpening = loadingSessionId === sess.id;
              const isDeleting = deletingSessionId === sess.id;
              const isRenaming = renamingSessionId === sess.id;
              const isConfirmingDelete = confirmDeleteId === sess.id;

              return (
                <div
                  key={sess.id}
                  className={`chat-session-row ${isActive ? "active" : ""}`}
                >
                  {isRenaming ? (
                    <form
                      className="chat-rename-form"
                      onSubmit={(e) => {
                        e.preventDefault();
                        void handleCommitRename(sess.id);
                      }}
                    >
                      <input
                        className="input chat-rename-input"
                        value={renameDraft}
                        onChange={(e) => setRenameDraft(e.target.value)}
                        autoFocus
                        maxLength={80}
                        onKeyDown={(e) => {
                          if (e.key === "Escape") {
                            setRenamingSessionId(null);
                          }
                        }}
                      />
                      <button
                        type="submit"
                        className="chat-icon-btn"
                        title={t.ask.saveRename}
                        aria-label={t.ask.saveRename}
                      >
                        <CheckIcon size={13} />
                      </button>
                    </form>
                  ) : isConfirmingDelete ? (
                    <div className="chat-confirm-delete">
                      <span className="chat-confirm-label">{t.ask.confirmDeletePrompt}</span>
                      <div className="row-gap" style={{ gap: 4 }}>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          style={{ padding: "3px 8px", fontSize: 11.5 }}
                          disabled={isDeleting}
                          onClick={() => {
                            setConfirmDeleteId(null);
                            void deleteSavedSession(sess.id);
                          }}
                        >
                          {t.ask.confirmDeleteYes}
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm"
                          style={{ padding: "3px 8px", fontSize: 11.5 }}
                          onClick={() => setConfirmDeleteId(null)}
                        >
                          {t.ask.confirmDeleteNo}
                        </button>
                      </div>
                    </div>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="chat-session-btn"
                        disabled={inFlight || isOpening || isDeleting}
                        onClick={() => void openSavedSession(sess.id)}
                      >
                        <div className="chat-session-title">
                          {isOpening ? t.ask.openingSession : sess.title}
                        </div>
                        <div className="chat-session-meta">
                          <span>{formatSessionTimestamp(sess.updated_at, locale)}</span>
                          {sess.message_count > 0 && (
                            <span className="mono">
                              · {sess.message_count} {t.ask.messagesUnit}
                            </span>
                          )}
                        </div>
                      </button>

                      <div className="chat-session-actions">
                        <button
                          type="button"
                          className="chat-icon-btn"
                          title={t.ask.renameChatTitle}
                          aria-label={`${t.ask.renameChatTitle}: ${sess.title}`}
                          disabled={inFlight || isOpening || isDeleting}
                          onClick={() => handleStartRename(sess.id, sess.title)}
                        >
                          <EditIcon size={13} />
                        </button>
                        <button
                          type="button"
                          className="chat-icon-btn chat-icon-danger"
                          title={t.ask.deleteSessionTitle}
                          aria-label={`${t.ask.deleteSessionTitle}: ${sess.title}`}
                          disabled={inFlight || isOpening || isDeleting}
                          onClick={() => {
                            setRenamingSessionId(null);
                            setConfirmDeleteId(sess.id);
                          }}
                        >
                          <TrashIcon size={13} />
                        </button>
                      </div>
                    </>
                  )}
                </div>
              );
            })}
          </div>
        </aside>
      )}

      {/* Main Conversation Column */}
      <div className="chat-main">
        {/* Compact Top Bar */}
        <header className="chat-topbar">
          <div className="chat-topbar-left">
            <button
              type="button"
              className={`btn btn-sm ${sidebarOpen ? "btn-active" : ""}`}
              title={t.ask.toggleSidebarTitle}
              aria-label={t.ask.toggleSidebarTitle}
              aria-expanded={sidebarOpen}
              onClick={() => setSidebarOpen((v) => !v)}
            >
              <PanelLeftIcon size={15} />
              <span>{t.ask.historyBtn}</span>
            </button>

            <div className="mode-segmented" role="group" aria-label={t.ask.modeGroupLabel}>
              <button
                type="button"
                className={`mode-segment ${qaMode === "hybrid" ? "active" : ""}`}
                onClick={() => setQaMode("hybrid")}
                disabled={inFlight}
              >
                {t.ask.modeHybrid}
              </button>
              <button
                type="button"
                className={`mode-segment ${qaMode === "strict" ? "active" : ""}`}
                onClick={() => setQaMode("strict")}
                disabled={inFlight}
              >
                {t.ask.modeStrict}
              </button>
            </div>
          </div>

          <div className="chat-topbar-right">
            <label htmlFor="ask-topic-select" className="card-muted" style={{ fontSize: 12 }}>
              {t.ask.scopeLabel}
            </label>
            <select
              id="ask-topic-select"
              className="select chat-scope-select"
              value={selectedTopic}
              onChange={(e) => setSelectedTopic(e.target.value)}
              disabled={inFlight}
            >
              <option value={ALL_TOPICS_VALUE}>{t.ask.allDocuments}</option>
              {topicOptions.map((topic) => (
                <option key={topic} value={topic}>
                  {topic}
                </option>
              ))}
            </select>
          </div>
        </header>

        {/* Scrollable Chronological Conversation Thread (Oldest -> Newest) */}
        <div className="chat-thread" aria-live="polite">
          <div className="chat-thread-inner">
            {turns.length === 0 && !inFlight && (
              <div className="chat-welcome">
                <h1 className="page-title">{t.ask.pageTitle}</h1>
                <p className="page-subtitle" style={{ maxWidth: 620 }}>
                  {qaMode === "strict" ? t.ask.modeStrictHint : t.ask.modeHybridHint}
                </p>
                <div className="empty-state" style={{ width: "100%", maxWidth: 680 }}>
                  {t.ask.emptyState}
                </div>
              </div>
            )}

            {turns.map((turn, turnIndex) => {
              const isLatest = turnIndex === turns.length - 1;
              const answer = turn.response?.answer;
              const missingAspects = turn.response?.missing_aspects ?? [];
              const isHybridTurn = (turn.response?.mode ?? turn.mode) === "hybrid";
              const webSupp = turn.webSupplement ?? turn.response?.web_supplement ?? undefined;
              const localSupp = turn.localSupplement ?? turn.response?.local_supplement ?? undefined;
              const hasZone3Answer = Boolean(webSupp || localSupp);
              const isGrounded = answer?.status === "GROUNDED";
              const isHybridRefusedWithZone3 =
                !turn.pending && isHybridTurn && answer?.status === "REFUSED" && hasZone3Answer;
              const isCachedHit = Boolean(turn.response?.cached || turn.response?.cache_hit);
              const fastSources = turn.fastPathSources ?? [];

              const displaySubject =
                turn.subjectLabel === "Tất cả tài liệu" ||
                turn.subjectLabel.toLowerCase() === "all"
                  ? t.ask.allDocuments
                  : turn.subjectLabel;
              const rawQuestionTitle = turn.response?.raw_question?.trim() || turn.question;
              const normalizedQuestion =
                turn.response?.normalized_question?.trim() ||
                turn.fastPathNormalizedQuestion?.trim() ||
                "";
              const showInterpretedCaption =
                Boolean(turn.response?.query_rewritten || turn.fastPathQueryRewritten) &&
                normalizedQuestion.length > 0 &&
                normalizedQuestion.toLowerCase() !== rawQuestionTitle.trim().toLowerCase();

              const renderRetrievalTraceBody = () =>
                turn.response?.agent_trace ? (
                  <div className="agent-trace-steps">
                    {turn.response.agent_trace.steps.map((step, idx) => (
                      <div key={`${turn.id}-step-${idx}`} className="agent-trace-step">
                        <div className="agent-trace-step-head">
                          <span className="agent-trace-step-label">
                            {idx + 1}. {stepLabelMap[step.step_type]}
                          </span>
                          <span className="agent-trace-step-meta mono">
                            {step.step_type === "retrieve" || step.step_type === "evaluate"
                              ? `${step.chunks_found} ${t.ask.chunksUnit} · `
                              : ""}
                            {step.elapsed_ms} ms
                          </span>
                        </div>
                        {step.note && <div className="agent-trace-note">{step.note}</div>}
                        {step.queries.length > 0 && (
                          <div className="agent-trace-queries">
                            {step.queries.map((q, qIdx) => (
                              <code
                                key={`${turn.id}-q-${idx}-${qIdx}`}
                                className="agent-trace-query"
                              >
                                {q}
                              </code>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : null;

              const renderWebSourcesDetails = () =>
                webSupp && webSupp.sources.length > 0 ? (
                  <details className="compact-details">
                    <summary className="compact-details-summary">
                      <span>
                        {t.ask.webSourcesLabel} ({webSupp.sources.length}) ·{" "}
                        <span className="mono">
                          {summarizeDomains(webSupp.sources.map((s) => s.domain))}
                        </span>
                      </span>
                    </summary>
                    <div className="compact-details-body">
                      {webSupp.sources.map((src, sIdx) => {
                        const copyKey = `${turn.id}-websrc-${sIdx}`;
                        return (
                          <div key={copyKey} className="web-source-item">
                            <div className="row-between" style={{ gap: 8 }}>
                              <strong className="web-source-title">
                                [{sIdx + 1}] {src.title}
                              </strong>
                              <div className="row-gap">
                                {src.deep_fetched && (
                                  <span className="badge badge-grounded mono">Full Read</span>
                                )}
                                <span className="badge mono">{src.domain}</span>
                                <button
                                  type="button"
                                  className="btn btn-sm"
                                  onClick={() => handleCopyUrl(copyKey, src.url)}
                                >
                                  {copiedUrlKey === copyKey ? t.ask.copiedUrl : t.ask.copyUrl}
                                </button>
                              </div>
                            </div>
                            <div className="card-muted mono web-source-url">{src.url}</div>
                            <div className="web-source-snippet">{src.snippet}</div>
                          </div>
                        );
                      })}
                    </div>
                  </details>
                ) : null;

              return (
                <article
                  key={turn.id}
                  className={`card ask-turn-card ${isLatest ? "ask-turn-latest" : ""}`}
                >
                  {/* User Question Header */}
                  <div className="ask-turn-header">
                    <div style={{ flex: "1 1 320px", minWidth: 0 }}>
                      <div className="turn-question-title">{rawQuestionTitle}</div>
                      {showInterpretedCaption && (
                        <div className="turn-interpreted-caption">
                          {t.ask.interpretedAsLabel} <span>{normalizedQuestion}</span>
                        </div>
                      )}
                      <div className="card-muted ask-turn-meta">
                        {t.ask.scopeMeta}: <code className="mono">{displaySubject}</code>
                        {" · "}
                        <code className="mono">
                          {isHybridTurn ? t.ask.modeHybridShort : t.ask.modeStrictShort}
                        </code>
                        {turn.pending ? (
                          <>
                            {" · "}
                            <code className="mono">
                              {t.ask.runningBg} ({elapsedSec}s)
                            </code>
                          </>
                        ) : turn.fromHistory && turn.elapsedMs <= 0 ? (
                          <>
                            {" · "}
                            <code className="mono">{t.ask.savedTag}</code>
                          </>
                        ) : (
                          <>
                            {" · "}
                            {t.ask.timeMeta}:{" "}
                            <code className="mono">
                              {turn.elapsedMs < 100
                                ? `${turn.elapsedMs} ms`
                                : `${(turn.elapsedMs / 1000).toFixed(2)}s`}
                            </code>
                          </>
                        )}
                        {turn.response && (
                          <>
                            {" · "}
                            {t.ask.retrievedMeta}:{" "}
                            <code className="mono">{turn.response.retrieved_count}</code>{" "}
                            {t.ask.chunksUnit}
                          </>
                        )}
                      </div>
                    </div>

                    <div className="row-gap">
                      {isCachedHit && (
                        <span className="badge badge-topic mono" title={t.ask.cacheBadgeTitle}>
                          {t.ask.cacheBadge}
                        </span>
                      )}
                      {turn.pending && (
                        <span className="badge badge-topic mono">{t.ask.runningBadge}</span>
                      )}
                      {answer && isGrounded && (
                        <>
                          {!turn.fromHistory && (
                            <span className="card-muted mono">
                              {t.ask.confidenceLabel}: {Math.round(answer.confidence * 100)}%
                            </span>
                          )}
                          <GroundingBadge status="GROUNDED" />
                        </>
                      )}
                      {answer && answer.status === "REFUSED" && !isHybridRefusedWithZone3 && (
                        <GroundingBadge status="REFUSED" />
                      )}
                    </div>
                  </div>

                  {/* Pending / Live SSE Streaming State with Fast-Path Vault Citations */}
                  {turn.pending && (
                    <div className="answer-primary-block">
                      <div className="ask-pending-banner" role="status">
                        <div className="row-between">
                          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                            <span className="ask-spinner" aria-hidden="true" />
                            <div>
                              <div style={{ fontWeight: 600, color: "var(--accent-ink)" }}>
                                {turn.streamingText
                                  ? t.ask.streamingLive
                                  : turn.jobStage
                                    ? stageLabelMap[turn.jobStage]
                                    : t.ask.pendingFallbackTitle}
                              </div>
                              <div className="card-muted">{t.ask.pendingSub}</div>
                            </div>
                          </div>
                          <button type="button" className="btn btn-sm btn-danger" onClick={stopRequest}>
                            <StopCircleIcon size={14} />
                            {t.ask.stop}
                          </button>
                        </div>
                      </div>

                      {turn.streamingText && turn.streamingText.length > 0 && (
                        <div className="streaming-markdown-live">
                          <SafeMarkdown
                            markdown={turn.streamingText}
                            citations={fastSources}
                            onSelectCitation={(cit) => handleInspectCitation(cit, turn.question)}
                          />
                          <span className="streaming-cursor" aria-hidden="true" />
                        </div>
                      )}

                      {fastSources.length > 0 && (
                        <div className="citations-section fast-path-citations">
                          <div className="row-between">
                            <span className="card-muted" style={{ fontWeight: 600 }}>
                              {t.ask.fastPathSourcesLabel} ({fastSources.length})
                            </span>
                            <span className="card-muted" style={{ fontSize: 12 }}>
                              {t.ask.clickToInspect}
                            </span>
                          </div>
                          <div className="citations-grid">
                            {fastSources.map((cit) => (
                              <button
                                key={cit.chunk_id}
                                type="button"
                                className={`citation-card citation-card-btn ${
                                  highlightedChunkId === cit.chunk_id ? "highlighted" : ""
                                }`}
                                onClick={() => handleInspectCitation(cit, turn.question)}
                              >
                                <div className="citation-path mono">{cit.rel_path}</div>
                                <div className="citation-meta">
                                  <span>
                                    {formatPageRange(cit.page_start, cit.page_end, t.citation.pageOf)}
                                  </span>
                                  <span className="mono">{cit.chunk_id}</span>
                                </div>
                                <blockquote className="citation-quote">{cit.quote_span}</blockquote>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {turn.error && <div className="notice notice-error">{turn.error}</div>}

                  {/* CASE A: GROUNDED Vault Answer */}
                  {!turn.pending && answer && isGrounded && (
                    <div className="answer-primary-block">
                      <SafeMarkdown
                        markdown={answer.answer_markdown}
                        citations={answer.citations}
                        onSelectCitation={(cit) => handleInspectCitation(cit, turn.question)}
                      />

                      {answer.citations.length > 0 && (
                        <div className="citations-section">
                          <div className="row-between">
                            <span className="card-muted" style={{ fontWeight: 600 }}>
                              {t.ask.verifiedCitations} ({answer.citations.length})
                            </span>
                            <span className="card-muted" style={{ fontSize: 12 }}>
                              {t.ask.clickToInspect}
                            </span>
                          </div>
                          <div className="citations-grid">
                            {answer.citations.map((cit) => (
                              <button
                                key={cit.chunk_id}
                                type="button"
                                className={`citation-card citation-card-btn ${
                                  highlightedChunkId === cit.chunk_id ? "highlighted" : ""
                                }`}
                                onClick={() => handleInspectCitation(cit, turn.question)}
                              >
                                <div className="citation-path mono">{cit.rel_path}</div>
                                <div className="citation-meta">
                                  <span>
                                    {formatPageRange(cit.page_start, cit.page_end, t.citation.pageOf)}
                                  </span>
                                  <span className="mono">{cit.chunk_id}</span>
                                </div>
                                <blockquote className="citation-quote">{cit.quote_span}</blockquote>
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      {isHybridTurn && webSupp && (
                        <div className="compact-supplement-block">
                          <div className="compact-meta-bar">
                            <div className="row-gap">
                              <span className="badge badge-topic mono">{t.ask.webMetaLabel}</span>
                              {typeof webSupp.deep_fetched_count === "number" &&
                                webSupp.deep_fetched_count > 0 && (
                                  <span className="card-muted mono">
                                    {webSupp.deep_fetched_count} {t.ask.pagesReadSuffix}
                                  </span>
                                )}
                              <span className="card-muted mono">{t.ask.unverifiedTag}</span>
                            </div>
                            <button
                              type="button"
                              className="btn btn-sm"
                              disabled={Boolean(turn.webSavingNote)}
                              onClick={() => void saveWebSupplementNote(turn.id)}
                            >
                              {turn.webSavingNote ? t.ask.savingNoteBtn : t.ask.saveNoteBtn}
                            </button>
                          </div>
                          <SafeMarkdown markdown={webSupp.summary} citations={[]} />
                          {renderWebSourcesDetails()}
                        </div>
                      )}

                      {turn.response?.agent_trace && (
                        <details className="compact-details">
                          <summary className="compact-details-summary">
                            <span>
                              {t.ask.retrievalTrace} ·{" "}
                              {turn.response.agent_trace.mode === "agentic"
                                ? t.ask.agenticMode
                                : t.ask.fastMode}{" "}
                              · {turn.response.agent_trace.steps.length} {t.ask.stepsUnit}
                            </span>
                            <span className="mono card-muted">
                              {turn.response.agent_trace.iterations} {t.ask.roundsUnit}
                            </span>
                          </summary>
                          {renderRetrievalTraceBody()}
                        </details>
                      )}
                    </div>
                  )}

                  {/* CASE B: REFUSED + Hybrid Zone 3 Answer */}
                  {isHybridRefusedWithZone3 && answer && (
                    <div className="answer-primary-block">
                      <div className="compact-meta-bar">
                        <div className="row-gap">
                          {webSupp ? (
                            <>
                              <span className="badge badge-topic mono">{t.ask.webMetaLabel}</span>
                              {typeof webSupp.deep_fetched_count === "number" &&
                                webSupp.deep_fetched_count > 0 && (
                                  <span className="card-muted mono">
                                    · {webSupp.deep_fetched_count} {t.ask.pagesReadSuffix}
                                  </span>
                                )}
                              <span className="card-muted mono">
                                · {(webSupp.elapsed_ms / 1000).toFixed(2)}s
                              </span>
                            </>
                          ) : (
                            <>
                              <span className="badge badge-warn mono">{t.ask.localMetaLabel}</span>
                              {localSupp && (
                                <span className="card-muted mono">
                                  · {(localSupp.elapsed_ms / 1000).toFixed(2)}s
                                </span>
                              )}
                            </>
                          )}
                          <span className="card-muted mono">· {t.ask.unverifiedTag}</span>
                        </div>

                        <div className="row-gap">
                          {webSupp && (
                            <button
                              type="button"
                              className="btn btn-sm btn-primary"
                              disabled={Boolean(turn.webSavingNote)}
                              onClick={() => void saveWebSupplementNote(turn.id)}
                            >
                              {turn.webSavingNote ? t.ask.savingNoteBtn : t.ask.saveNoteBtn}
                            </button>
                          )}
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={Boolean(turn.webSupplementLoading) || !canClickWebAction}
                            title={
                              canClickWebAction ? t.ask.webEnabledTitle : t.ask.webDisabledTitle
                            }
                            onClick={() => void retryWebSupplement(turn.id)}
                          >
                            {turn.webSupplementLoading ? t.ask.retryingWebBtn : t.ask.retryWebBtn}
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={Boolean(turn.localSupplementLoading)}
                            onClick={() => void requestLocalSupplement(turn.id)}
                          >
                            {turn.localSupplementLoading
                              ? t.ask.loadingLocalBtn
                              : localSupp
                                ? t.ask.regenLocalBtn
                                : t.ask.retryLocalBtn}
                          </button>
                        </div>
                      </div>

                      {turn.webSavedFilename && (
                        <div className="notice notice-ok">
                          {t.ask.savedNotePrefix}{" "}
                          <code className="mono">{turn.webSavedFilename}</code>.{" "}
                          {t.ask.savedNoteSuffix}
                        </div>
                      )}
                      {turn.webSaveError && (
                        <div className="notice notice-error">{turn.webSaveError}</div>
                      )}
                      {turn.webSupplementError && (
                        <div className="notice notice-error">{turn.webSupplementError}</div>
                      )}
                      {turn.localSupplementError && (
                        <div className="notice notice-error">{turn.localSupplementError}</div>
                      )}

                      {webSupp ? (
                        <SafeMarkdown markdown={webSupp.summary} citations={[]} />
                      ) : localSupp ? (
                        <SafeMarkdown markdown={localSupp.text} citations={[]} />
                      ) : null}

                      {webSupp && localSupp && (
                        <div className="compact-secondary-local">
                          <div className="compact-meta-bar">
                            <span className="badge badge-warn mono">{t.ask.localMetaLabel}</span>
                            <span className="card-muted mono">
                              {(localSupp.elapsed_ms / 1000).toFixed(2)}s
                            </span>
                          </div>
                          <SafeMarkdown markdown={localSupp.text} citations={[]} />
                        </div>
                      )}

                      {renderWebSourcesDetails()}

                      <details className="compact-details compact-details-audit">
                        <summary className="compact-details-summary">
                          <span>{t.ask.vaultAuditLabel}</span>
                          <span className="mono card-muted">
                            {turn.response?.retrieved_count ?? 0} {t.ask.chunksUnit}
                            {turn.response?.agent_trace
                              ? ` · ${turn.response.agent_trace.steps.length} ${t.ask.stepsUnit}`
                              : ""}
                          </span>
                        </summary>
                        <div className="compact-details-body">
                          {answer.refusal_reason && (
                            <div className="audit-row">
                              <strong>{t.ask.vaultRefusalReason}</strong>{" "}
                              <code className="mono">{answer.refusal_reason}</code>
                            </div>
                          )}
                          {missingAspects.length > 0 && (
                            <div className="audit-row">
                              <strong>{t.ask.vaultMissingGaps}</strong>
                              <ul className="missing-list">
                                {missingAspects.map((item, idx) => (
                                  <li key={`${turn.id}-missing-${idx}`}>{item}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                          {turn.response?.zone3_fallback_reason && !webSupp && (
                            <div className="audit-row card-muted">
                              {turn.response.zone3_fallback_reason}
                            </div>
                          )}
                          {renderRetrievalTraceBody()}
                        </div>
                      </details>
                    </div>
                  )}

                  {/* CASE C: REFUSED without Zone 3 */}
                  {!turn.pending &&
                    answer &&
                    answer.status === "REFUSED" &&
                    !isHybridRefusedWithZone3 && (
                      <div className="answer-primary-block">
                        {answer.refusal_reason && (
                          <div className="notice notice-error">
                            <strong>{t.ask.strictRefusalPrefix}</strong> {answer.refusal_reason}
                          </div>
                        )}
                        <SafeMarkdown markdown={answer.answer_markdown} citations={[]} />

                        {isHybridTurn && (
                          <div className="row-gap">
                            <button
                              type="button"
                              className="btn btn-sm"
                              disabled={Boolean(turn.webSupplementLoading) || !canClickWebAction}
                              title={
                                canClickWebAction ? t.ask.webEnabledTitle : t.ask.webDisabledTitle
                              }
                              onClick={() => void retryWebSupplement(turn.id)}
                            >
                              {turn.webSupplementLoading
                                ? t.ask.retryingWebBtn
                                : t.ask.retryWebBtn}
                            </button>
                            <button
                              type="button"
                              className="btn btn-sm"
                              disabled={Boolean(turn.localSupplementLoading)}
                              onClick={() => void requestLocalSupplement(turn.id)}
                            >
                              {turn.localSupplementLoading
                                ? t.ask.loadingLocalBtn
                                : t.ask.retryLocalBtn}
                            </button>
                          </div>
                        )}

                        {turn.webSupplementError && (
                          <div className="notice notice-error">{turn.webSupplementError}</div>
                        )}
                        {turn.localSupplementError && (
                          <div className="notice notice-error">{turn.localSupplementError}</div>
                        )}

                        {turn.response?.agent_trace && (
                          <details className="compact-details">
                            <summary className="compact-details-summary">
                              <span>
                                {t.ask.retrievalTrace} · {turn.response.agent_trace.steps.length}{" "}
                                {t.ask.stepsUnit}
                              </span>
                              <span className="mono card-muted">
                                {turn.response.agent_trace.iterations} {t.ask.roundsUnit}
                              </span>
                            </summary>
                            {renderRetrievalTraceBody()}
                          </details>
                        )}
                      </div>
                    )}
                </article>
              );
            })}

            <div ref={threadEndRef} />
          </div>
        </div>

        {/* Sticky Bottom Chat Composer */}
        <form className="chat-composer" onSubmit={handleSubmit}>
          <div className="chat-composer-inner">
            <textarea
              id="ask-question"
              className="textarea chat-composer-textarea"
              value={draftQuestion}
              onChange={(e) => setDraftQuestion(e.target.value)}
              onKeyDown={handleTextareaKeyDown}
              placeholder={t.ask.questionPlaceholder}
              disabled={inFlight}
              rows={2}
              required
            />

            <div className="chat-composer-footer">
              <div className="row-gap">
                <span className="input-hint">{t.ask.inputHint}</span>
                <label
                  htmlFor="ask-topk"
                  className="card-muted"
                  style={{ fontSize: 12, marginLeft: 4 }}
                >
                  top_k:
                </label>
                <input
                  id="ask-topk"
                  type="number"
                  min={1}
                  max={50}
                  className="input chat-topk-input"
                  value={topK}
                  onChange={(e) =>
                    setTopK(Math.max(1, Math.min(50, Number(e.target.value) || 5)))
                  }
                  disabled={inFlight}
                />
              </div>

              <div className="row-gap">
                {inFlight && (
                  <>
                    <span className="card-muted mono" style={{ fontSize: 12 }}>
                      {activeJobStage ? stageLabelMap[activeJobStage] : t.ask.pendingFallbackTitle}{" "}
                      {elapsedSec}s
                    </span>
                    <button type="button" className="btn btn-sm btn-danger" onClick={stopRequest}>
                      <StopCircleIcon size={14} />
                      {t.ask.stop}
                    </button>
                  </>
                )}
                <button
                  type="submit"
                  className="btn btn-primary btn-sm"
                  disabled={inFlight || !draftQuestion.trim()}
                >
                  {inFlight ? t.ask.sending : t.ask.send}
                </button>
              </div>
            </div>
          </div>
        </form>
      </div>

      {/* Stage 4: Click-to-Citation Exact Page Inspector Drawer */}
      <CitationDrawer
        apiBase={apiBase}
        target={inspectorTarget}
        onClose={() => setInspectorTarget(null)}
      />
    </div>
  );
}
