import { Fragment, useEffect, useMemo, useState, type ReactNode } from "react";
import { ApiClientError, getDocumentPage } from "../api/client";
import { isTauriRuntime, openVaultFile } from "../api/tauriBridge";
import type { DocumentPageResponse } from "../api/types";
import { useI18n } from "../i18n/I18nContext";

export interface CitationInspectorTarget {
  relPath: string;
  filename: string;
  page: number;
  quoteSpan?: string;
  queryTerms?: string;
}

interface CitationDrawerProps {
  apiBase: string;
  target: CitationInspectorTarget | null;
  onClose: () => void;
}

const HIGHLIGHT_STOPWORDS = new Set([
  "with", "that", "this", "from", "into", "have", "been", "will", "were",
  "they", "them", "then", "than", "when", "what", "which", "where", "both",
  "each", "more", "only", "also", "such", "some", "most", "made", "make",
  "well", "always", "explain", "describe", "compare", "about", "there", "their",
  "trong", "những", "được", "không", "nhưng", "hoặc", "nhiều", "người", "chính",
]);

function extractHighlightTokens(query?: string, quoteSpan?: string): string[] {
  const raw = `${query ?? ""} ${(quoteSpan ?? "").slice(0, 120)}`;
  const matches = raw.match(/[0-9A-Za-zÀ-ỹ_+-]{4,}/g) ?? [];
  const seen = new Set<string>();
  const tokens: string[] = [];
  for (const tok of matches) {
    const key = tok.toLowerCase();
    if (seen.has(key) || HIGHLIGHT_STOPWORDS.has(key)) {
      continue;
    }
    seen.add(key);
    tokens.push(tok);
    if (tokens.length >= 10) {
      break;
    }
  }
  tokens.sort((a, b) => b.length - a.length);
  return tokens;
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function renderHighlightedText(text: string, tokens: string[]): ReactNode {
  if (!tokens.length || !text) {
    return text;
  }
  const regex = new RegExp(`(${tokens.map(escapeRegExp).join("|")})`, "gi");
  const parts = text.split(regex);
  const lowerSet = new Set(tokens.map((t) => t.toLowerCase()));
  return parts.map((part, idx) =>
    lowerSet.has(part.toLowerCase()) ? (
      <mark key={`hl-${idx}`} className="cite-highlight">
        {part}
      </mark>
    ) : (
      <Fragment key={`txt-${idx}`}>{part}</Fragment>
    )
  );
}

export function CitationDrawer({ apiBase, target, onClose }: CitationDrawerProps) {
  const { t } = useI18n();
  const tauriMode = isTauriRuntime();

  const [currentPage, setCurrentPage] = useState<number>(target?.page ?? 1);
  const [data, setData] = useState<DocumentPageResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [openingFile, setOpeningFile] = useState(false);
  const [openError, setOpenError] = useState<string | null>(null);
  const [copiedPath, setCopiedPath] = useState(false);

  useEffect(() => {
    if (target) {
      setCurrentPage(Math.max(1, target.page));
      setOpenError(null);
      setCopiedPath(false);
    }
  }, [target]);

  useEffect(() => {
    if (!target) {
      return;
    }
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [onClose, target]);

  useEffect(() => {
    if (!target) {
      setData(null);
      setError(null);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    void getDocumentPage(target.relPath, currentPage, apiBase, controller.signal)
      .then((res) => {
        setData(res);
      })
      .catch((err: unknown) => {
        if (err instanceof ApiClientError && err.isAborted) {
          return;
        }
        setData(null);
        setError(err instanceof ApiClientError ? err.userMessageVi : t.citation.loadError);
      })
      .finally(() => {
        setLoading(false);
      });
    return () => controller.abort();
  }, [apiBase, currentPage, t.citation.loadError, target]);

  const highlightTokens = useMemo(
    () => extractHighlightTokens(target?.queryTerms, target?.quoteSpan),
    [target?.queryTerms, target?.quoteSpan]
  );

  if (!target) {
    return null;
  }

  const totalPages = data?.total_pages ?? Math.max(currentPage, target.page);

  const handleOpenFile = async () => {
    if (openingFile) {
      return;
    }
    setOpenError(null);
    if (tauriMode) {
      setOpeningFile(true);
      try {
        await openVaultFile(target.relPath);
      } catch (err: unknown) {
        setOpenError(err instanceof Error ? err.message : String(err));
      } finally {
        setOpeningFile(false);
      }
      return;
    }
    const pathToCopy = data?.local_path || target.relPath;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(pathToCopy);
      setCopiedPath(true);
      window.setTimeout(() => setCopiedPath(false), 1800);
    }
  };

  return (
    <div
      className="citation-drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={t.citation.drawerTitle}
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <aside className="citation-drawer-panel">
        <div className="citation-drawer-header">
          <div style={{ minWidth: 0, flex: "1 1 auto" }}>
            <div className="citation-drawer-eyebrow">{t.citation.drawerTitle}</div>
            <h2 className="citation-drawer-title" title={target.filename}>
              {data?.filename ?? target.filename}
            </h2>
            <div className="citation-drawer-path mono" title={target.relPath}>
              {target.relPath}
            </div>
          </div>

          <button
            type="button"
            className="btn btn-sm"
            onClick={onClose}
            aria-label={t.citation.close}
          >
            ✕
          </button>
        </div>

        <div className="citation-drawer-toolbar">
          <div className="row-gap">
            <button
              type="button"
              className="btn btn-sm"
              disabled={loading || currentPage <= 1}
              onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
              title={t.citation.prevPage}
            >
              ‹
            </button>
            <span className="badge badge-topic mono">
              {t.citation.pageOf} {currentPage} / {totalPages}
            </span>
            <button
              type="button"
              className="btn btn-sm"
              disabled={loading || currentPage >= totalPages}
              onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
              title={t.citation.nextPage}
            >
              ›
            </button>
          </div>

          <button
            type="button"
            className="btn btn-sm btn-primary"
            disabled={openingFile}
            onClick={() => void handleOpenFile()}
          >
            {openingFile
              ? t.citation.opening
              : tauriMode
                ? t.citation.openFile
                : copiedPath
                  ? t.citation.copiedPath
                  : t.citation.openFile}
          </button>
        </div>

        {openError && <div className="notice notice-error">{openError}</div>}

        <div className="citation-drawer-body">
          {target.quoteSpan && (
            <div className="citation-drawer-quote-box">
              <div className="citation-drawer-section-label">{t.citation.quotedExcerpt}</div>
              <blockquote className="citation-quote">{target.quoteSpan}</blockquote>
            </div>
          )}

          <div className="citation-drawer-section-label">{t.citation.pageContent}</div>
          {loading && <div className="notice">{t.citation.loadingPage}</div>}
          {error && <div className="notice notice-error">{error}</div>}
          {!loading && !error && data && (
            <div className="citation-drawer-text">
              {data.text.trim()
                ? renderHighlightedText(data.text, highlightTokens)
                : t.citation.emptyPage}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
