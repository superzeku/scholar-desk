import { useEffect, useRef, useState } from "react";
import { ApiClientError, getSessions, postSearch } from "../api/client";
import type { DocType, RetrievalHit } from "../api/types";

interface SearchViewProps {
  apiBase: string;
}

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
  const [subject, setSubject] = useState("");
  const [docType, setDocType] = useState<"" | DocType>("");
  const [topK, setTopK] = useState(8);
  const [discoveredSubjects, setDiscoveredSubjects] = useState<string[]>([]);

  const [hits, setHits] = useState<RetrievalHit[]>([]);
  const [searchedSubject, setSearchedSubject] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void getSessions({ limit: 50 }, apiBase, controller.signal)
      .then((res) => {
        setDiscoveredSubjects(
          Array.from(new Set(res.sessions.map((s) => s.subject).filter(Boolean)))
        );
      })
      .catch(() => setDiscoveredSubjects([]));
    return () => controller.abort();
  }, [apiBase]);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || !subject.trim()) {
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
          subject: subject.trim(),
          top_k: topK,
          doc_type: docType || null,
        },
        apiBase,
        controller.signal
      );
      setHits(res.hits);
      setSearchedSubject(res.subject);
    } catch (err: unknown) {
      setHits([]);
      setSearchedSubject(null);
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
          <h1 className="page-title">Tìm kiếm</h1>
          <p className="page-subtitle">
            Tìm kiếm lai (Vector + BM25 + RRF) cô lập nghiêm ngặt theo từng chủ đề trong LanceDB
            cục bộ.
          </p>
        </div>
      </div>

      <form className="card" onSubmit={(e) => void handleSearch(e)}>
        <div className="field-row" style={{ marginBottom: 12 }}>
          <div className="field" style={{ flex: "2 1 260px" }}>
            <label htmlFor="search-query">Từ khóa hoặc câu truy vấn</label>
            <input
              id="search-query"
              className="input"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Nhập khái niệm, định lý, công thức cần tìm..."
              required
            />
          </div>

          <div className="field">
            <label htmlFor="search-subject">Chủ đề / Mã môn học (bắt buộc)</label>
            <input
              id="search-subject"
              list="search-subjects-list"
              className="input"
              value={subject}
              onChange={(e) => setSubject(e.target.value)}
              placeholder="Ví dụ: CS101"
              required
            />
            {discoveredSubjects.length > 0 && (
              <datalist id="search-subjects-list">
                {discoveredSubjects.map((item) => (
                  <option key={item} value={item} />
                ))}
              </datalist>
            )}
          </div>
        </div>

        <div className="field-row">
          <div className="field">
            <label htmlFor="search-doctype">Loại tài liệu (tùy chọn)</label>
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
          </div>

          <div className="field field-compact">
            <label htmlFor="search-topk">Số kết quả (top_k)</label>
            <input
              id="search-topk"
              type="number"
              min={1}
              max={50}
              className="input"
              value={topK}
              onChange={(e) => setTopK(Math.max(1, Math.min(50, Number(e.target.value) || 8)))}
            />
          </div>

          <button
            type="submit"
            className="btn btn-primary"
            disabled={loading || !query.trim() || !subject.trim()}
          >
            {loading ? "Đang tìm..." : "Tìm kiếm"}
          </button>
        </div>
      </form>

      {error && <div className="notice notice-error">{error}</div>}

      {searchedSubject !== null && !error && (
        <div className="card-muted">
          Tìm thấy <strong>{hits.length}</strong> đoạn khớp trong chủ đề{" "}
          <code className="mono">{searchedSubject}</code>.
        </div>
      )}

      {searchedSubject !== null && hits.length === 0 && !loading && !error && (
        <div className="empty-state">
          Không tìm thấy đoạn văn bản nào khớp với truy vấn trong chủ đề này.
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
