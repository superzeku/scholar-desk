import { useEffect, useRef, useState } from "react";
import { ApiClientError, getTopics, postSearch } from "../api/client";
import type { DocType, RetrievalHit } from "../api/types";

interface SearchViewProps {
  apiBase: string;
}

const ALL_TOPICS_VALUE = "all";

const DOC_TYPES: Array<{ value: "" | DocType; label: string }> = [
  { value: "", label: "Tất cả loại tài liệu" },
  { value: "lecture", label: "Bài giảng (lecture)" },
  { value: "paper", label: "Bài báo (paper)" },
  { value: "textbook", label: "Giáo trình (textbook)" },
  { value: "assignment", label: "Bài tập (assignment)" },
  { value: "notes", label: "Ghi chú (notes)" },
  { value: "syllabus", label: "Đề cương (syllabus)" },
  { value: "other", label: "Khác (other)" },
];

export function SearchView({ apiBase }: SearchViewProps) {
  const [query, setQuery] = useState("");
  const [selectedTopic, setSelectedTopic] = useState<string>(ALL_TOPICS_VALUE);
  const [availableTopics, setAvailableTopics] = useState<string[]>([]);
  const [docType, setDocType] = useState<"" | DocType>("");
  const [topK, setTopK] = useState(8);

  const [hits, setHits] = useState<RetrievalHit[]>([]);
  const [searchedScope, setSearchedScope] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void getTopics(apiBase, controller.signal)
      .then((res) => setAvailableTopics(res.topics))
      .catch(() => setAvailableTopics([]));
    return () => controller.abort();
  }, [apiBase]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) {
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const res = await postSearch(
        {
          query: query.trim(),
          subject: selectedTopic === ALL_TOPICS_VALUE ? null : selectedTopic,
          top_k: topK,
          doc_type: docType || null,
        },
        apiBase,
        controller.signal
      );
      setHits(res.hits);
      setSearchedScope(res.subject === ALL_TOPICS_VALUE ? "Tất cả tài liệu" : res.subject);
    } catch (err: unknown) {
      setHits([]);
      setSearchedScope(null);
      if (err instanceof ApiClientError) {
        if (!err.isAborted) {
          setError(err.userMessageVi);
        }
      } else {
        setError("Lỗi không xác định khi tìm kiếm tài liệu.");
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="workspace-inner">
      <div className="page-header">
        <div>
          <h1 className="page-title">Tìm kiếm trong thư viện</h1>
          <p className="page-subtitle">
            Tra cứu nhanh khái niệm, đoạn trích, thuật ngữ hoặc số trang trên toàn bộ tài liệu học
            tập ngoại tuyến của bạn (Vector + BM25 cục bộ).
          </p>
        </div>
      </div>

      <form className="card field-stack" onSubmit={(e) => void handleSearch(e)}>
        <div className="field">
          <label htmlFor="search-query">Từ khóa hoặc câu truy vấn</label>
          <div className="input-inline-row">
            <input
              id="search-query"
              className="input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Nhập từ khóa, khái niệm, định lý, tác giả hoặc nội dung cần tìm..."
              required
            />
            <button
              type="submit"
              className="btn btn-primary"
              disabled={loading || !query.trim()}
            >
              {loading ? "Đang tìm..." : "Tìm kiếm"}
            </button>
          </div>
        </div>

        <div className="filter-bar">
          <label htmlFor="search-topic-select" className="card-muted">
            Chủ đề:
          </label>
          <select
            id="search-topic-select"
            className="select"
            value={selectedTopic}
            onChange={(e) => setSelectedTopic(e.target.value)}
          >
            <option value={ALL_TOPICS_VALUE}>Tất cả tài liệu</option>
            {availableTopics.map((topic) => (
              <option key={topic} value={topic}>
                {topic}
              </option>
            ))}
          </select>

          <label htmlFor="search-doctype" className="card-muted">
            Loại:
          </label>
          <select
            id="search-doctype"
            className="select"
            value={docType}
            onChange={(e) => setDocType(e.target.value as "" | DocType)}
          >
            {DOC_TYPES.map((opt) => (
              <option key={opt.value || "all"} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>

          <label htmlFor="search-topk" className="card-muted">
            top_k:
          </label>
          <input
            id="search-topk"
            type="number"
            min={1}
            max={50}
            className="input input-topk"
            value={topK}
            onChange={(e) => setTopK(Math.max(1, Math.min(50, Number(e.target.value) || 8)))}
          />
        </div>
      </form>

      {error && <div className="notice notice-error">{error}</div>}

      {searchedScope !== null && !error && (
        <div className="card-muted">
          Tìm thấy <strong>{hits.length}</strong> đoạn khớp trong phạm vi{" "}
          <code className="mono">{searchedScope}</code>.
        </div>
      )}

      {searchedScope !== null && hits.length === 0 && !loading && !error && (
        <div className="empty-state">
          Không tìm thấy đoạn văn bản nào khớp với truy vấn trong phạm vi này.
        </div>
      )}

      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        {hits.map((hit) => {
          const pageLabel =
            hit.page_start === hit.page_end
              ? `Trang/Slide ${hit.page_start}`
              : `Trang/Slide ${hit.page_start}–${hit.page_end}`;
          return (
            <div key={hit.chunk_id} className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="row-between">
                <div className="citation-path mono">{hit.rel_path}</div>
                <div className="row-gap">
                  <span className="badge mono">{hit.subject}</span>
                  <span className="badge">{pageLabel}</span>
                  <span className="badge">{hit.doc_type}</span>
                </div>
              </div>

              <p style={{ margin: 0, fontSize: 13.5, color: "var(--text-primary)", whiteSpace: "pre-wrap" }}>
                {hit.text}
              </p>

              <div className="citation-meta mono">
                <span>chunk: {hit.chunk_id}</span>
                <span>RRF: {hit.rrf_score.toFixed(4)}</span>
                {hit.rerank_score !== null && (
                  <span>Rerank: {(hit.rerank_score * 100).toFixed(1)}%</span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
