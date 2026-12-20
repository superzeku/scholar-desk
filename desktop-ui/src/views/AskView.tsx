import { useState } from "react";
import type { AgentStepType, AskJobStage, Citation } from "../api/types";
import { GroundingBadge } from "../components/Badge";
import {
  CitationDrawer,
  type CitationInspectorTarget,
} from "../components/CitationDrawer";
import { HistoryIcon, RefreshIcon, StopCircleIcon, TrashIcon } from "../components/Icons";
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
    openSavedSession,
    deleteSavedSession,
    submitQuestion,
    requestLocalSupplement,
    retryWebSupplement,
    saveWebSupplementNote,
    stopRequest,
    resetSession,
  } = useAskSession();

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [copiedUrlKey, setCopiedUrlKey] = useState<string | null>(null);
  const [inspectorTarget, setInspectorTarget] = useState<CitationInspectorTarget | null>(null);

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

  const handleToggleDrawer = () => {
    const nextOpen = !drawerOpen;
    setDrawerOpen(nextOpen);
    if (nextOpen) {
      void refreshSessions();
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
    <div className="workspace-inner">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t.ask.pageTitle}</h1>
          <p className="page-subtitle">{t.ask.pageSubtitle}</p>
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
              {t.ask.historyBtn}
              {savedSessions.length > 0 ? ` (${savedSessions.length})` : ""}
            </span>
          </button>

          {(turns.length > 0 || activeSessionId !== null) && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={resetSession}
              disabled={inFlight}
            >
              {t.ask.newSessionBtn}
            </button>
          )}
        </div>
      </div>

      {drawerOpen && (
        <section className="card session-drawer" aria-label={t.ask.savedSessionsTitle}>
          <div className="row-between">
            <div>
              <div className="card-title">{t.ask.savedSessionsTitle}</div>
              <div className="card-muted">{t.ask.savedSessionsSub}</div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void refreshSessions()}
              disabled={loadingSessions}
            >
              <RefreshIcon size={14} />
              {loadingSessions ? t.ask.loading : t.ask.refresh}
            </button>
          </div>

          {sessionsError && <div className="notice notice-error">{sessionsError}</div>}

          {!loadingSessions && savedSessions.length === 0 && !sessionsError && (
            <div className="card-muted">{t.ask.noSavedSessions}</div>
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
                        {isOpening ? t.ask.openingSession : sess.title}
                      </div>
                      <div className="session-item-meta">
                        <span className="badge mono">
                          {sess.subject.toLowerCase() === ALL_TOPICS_VALUE
                            ? t.ask.allDocuments
                            : sess.subject}
                        </span>
                        <span className="mono">{formatSessionTimestamp(sess.updated_at, locale)}</span>
                        {isActive && <span className="session-active-tag">{t.ask.activeTag}</span>}
                      </div>
                    </button>

                    <button
                      type="button"
                      className="btn btn-sm session-delete-btn"
                      title={t.ask.deleteSessionTitle}
                      aria-label={`${t.ask.deleteSessionTitle}: ${sess.title}`}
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

          <span className="card-muted">
            {qaMode === "strict" ? t.ask.modeStrictHint : t.ask.modeHybridHint}
          </span>
        </div>

        <div className="field">
          <label htmlFor="ask-question">{t.ask.questionLabel}</label>
          <textarea
            id="ask-question"
            className="textarea"
            value={draftQuestion}
            onChange={(e) => setDraftQuestion(e.target.value)}
            onKeyDown={handleTextareaKeyDown}
            placeholder={t.ask.questionPlaceholder}
            disabled={inFlight}
            required
          />
          <div className="input-hint">{t.ask.inputHint}</div>
        </div>

        <div className="row-between">
          <div className="filter-bar">
            <label htmlFor="ask-topic-select" className="card-muted">
              {t.ask.scopeLabel}
            </label>
            <select
              id="ask-topic-select"
              className="select"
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
              {t.ask.saveSession}
            </label>
          </div>

          <div className="row-gap">
            {inFlight && (
              <>
                <span className="card-muted mono">
                  {activeJobStage ? stageLabelMap[activeJobStage] : t.ask.pendingFallbackTitle}{" "}
                  {elapsedSec}s
                </span>
                <button type="button" className="btn btn-danger" onClick={stopRequest}>
                  <StopCircleIcon size={15} />
                  {t.ask.stop}
                </button>
              </>
            )}
            <button
              type="submit"
              className="btn btn-primary"
              disabled={inFlight || !draftQuestion.trim()}
            >
              {inFlight ? t.ask.sending : t.ask.send}
            </button>
          </div>
        </div>
      </form>

      {turns.length === 0 && !inFlight && (
        <div className="empty-state">{t.ask.emptyState}</div>
      )}

      {/* Newest-first Answer-First Compact Q&A cards */}
      <div className="ask-history-list" aria-live="polite">
        {turns.map((turn, turnIndex) => {
          const answer = turn.response?.answer;
          const missingAspects = turn.response?.missing_aspects ?? [];
          const isHybridTurn = (turn.response?.mode ?? turn.mode) === "hybrid";
          const webSupp = turn.webSupplement ?? turn.response?.web_supplement ?? undefined;
          const localSupp = turn.localSupplement ?? turn.response?.local_supplement ?? undefined;
          const hasZone3Answer = Boolean(webSupp || localSupp);
          const isGrounded = answer?.status === "GROUNDED";
          const isHybridRefusedWithZone3 =
            !turn.pending && isHybridTurn && answer?.status === "REFUSED" && hasZone3Answer;
          const isCachedHit = Boolean(turn.response?.cache_hit);

          const displaySubject =
            turn.subjectLabel === "Tất cả tài liệu" || turn.subjectLabel.toLowerCase() === "all"
              ? t.ask.allDocuments
              : turn.subjectLabel;
          const rawQuestionTitle = turn.response?.raw_question?.trim() || turn.question;
          const normalizedQuestion = turn.response?.normalized_question?.trim() || "";
          const showInterpretedCaption =
            Boolean(turn.response?.query_rewritten) &&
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
                          <code key={`${turn.id}-q-${idx}-${qIdx}`} className="agent-trace-query">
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
              className={`card ask-turn-card ${turnIndex === 0 ? "ask-turn-latest" : ""}`}
            >
              {/* Compact Question Header */}
              <div className="ask-turn-header">
                <div style={{ flex: "1 1 360px", minWidth: 0 }}>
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
                    ) : turn.fromHistory ? (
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
                  {turn.pending && <span className="badge badge-topic mono">{t.ask.runningBadge}</span>}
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

              {/* Pending State */}
              {turn.pending && (
                <div className="ask-pending-banner" role="status">
                  <div className="row-between">
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <span className="ask-spinner" aria-hidden="true" />
                      <div>
                        <div style={{ fontWeight: 600, color: "var(--accent-ink)" }}>
                          {turn.jobStage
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
              )}

              {turn.error && <div className="notice notice-error">{turn.error}</div>}

              {/* CASE A: GROUNDED Vault Answer — Answer FIRST at top + clickable citations */}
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

                  {/* Optional Hybrid supplement when GROUNDED was only partial */}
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

              {/* CASE B: REFUSED + Hybrid Zone 3 Answer — Answer-First Compact Card */}
              {isHybridRefusedWithZone3 && answer && (
                <div className="answer-primary-block">
                  {/* Single Compact Meta Bar right above the answer */}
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
                        title={canClickWebAction ? t.ask.webEnabledTitle : t.ask.webDisabledTitle}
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
                      {t.ask.savedNotePrefix} <code className="mono">{turn.webSavedFilename}</code>.{" "}
                      {t.ask.savedNoteSuffix}
                    </div>
                  )}
                  {turn.webSaveError && <div className="notice notice-error">{turn.webSaveError}</div>}
                  {turn.webSupplementError && (
                    <div className="notice notice-error">{turn.webSupplementError}</div>
                  )}
                  {turn.localSupplementError && (
                    <div className="notice notice-error">{turn.localSupplementError}</div>
                  )}

                  {/* Primary Direct Answer IMMEDIATELY at top */}
                  {webSupp ? (
                    <SafeMarkdown markdown={webSupp.summary} citations={[]} />
                  ) : localSupp ? (
                    <SafeMarkdown markdown={localSupp.text} citations={[]} />
                  ) : null}

                  {/* Secondary local supplement if user explicitly requested it alongside Web */}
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

                  {/* ONE Collapsed Web Sources Bar */}
                  {renderWebSourcesDetails()}

                  {/* ONE Collapsed Vault Audit Bar at the very bottom */}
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

              {/* CASE C: REFUSED without Zone 3 answer (Strict mode or both Web & Local offline) */}
              {!turn.pending && answer && answer.status === "REFUSED" && !isHybridRefusedWithZone3 && (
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
                        title={canClickWebAction ? t.ask.webEnabledTitle : t.ask.webDisabledTitle}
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
                        {turn.localSupplementLoading ? t.ask.loadingLocalBtn : t.ask.retryLocalBtn}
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
