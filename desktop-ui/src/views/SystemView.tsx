import { useCallback, useEffect, useState } from "react";
import {
  ApiClientError,
  getFileOpsHistory,
  getHealth,
  getLatestEval,
  getSessionDetail,
  getSessions,
  postIndex,
  postTriageUndo,
} from "../api/client";
import type {
  EvalMetricsRecord,
  FileOpHistoryEntry,
  HealthResponse,
  StudyMessageRecord,
  StudySessionRecord,
} from "../api/types";
import { GroundingBadge, LeanVerdictBadge, StatusBadge } from "../components/Badge";
import { RefreshIcon } from "../components/Icons";
import { DEFAULT_LOCAL_SETTINGS, type LocalSettings } from "../utils/storage";

interface SystemViewProps {
  settings: LocalSettings;
  onUpdateSettings: (next: LocalSettings) => void;
  onReopenOnboarding: () => void;
}

export function SystemView({
  settings,
  onUpdateSettings,
  onReopenOnboarding,
}: SystemViewProps) {
  const [draft, setDraft] = useState<LocalSettings>(settings);
  const [savedNotice, setSavedNotice] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [sessions, setSessions] = useState<StudySessionRecord[]>([]);
  const [fileOps, setFileOps] = useState<FileOpHistoryEntry[]>([]);
  const [latestEval, setLatestEval] = useState<EvalMetricsRecord | null>(null);
  const [loading, setLoading] = useState(false);

  const [indexing, setIndexing] = useState(false);
  const [indexNotice, setIndexNotice] = useState<string | null>(null);
  const [indexError, setIndexError] = useState<string | null>(null);
  const [undoingOpId, setUndoingOpId] = useState<string | null>(null);

  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [sessionMessages, setSessionMessages] = useState<StudyMessageRecord[]>([]);
  const [loadingMessages, setLoadingMessages] = useState(false);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  const refreshSystem = useCallback(async () => {
    setLoading(true);
    setHealthError(null);
    try {
      const h = await getHealth(settings.apiBase);
      setHealth(h);

      const [sessRes, evalRes, opsRes] = await Promise.all([
        getSessions({ limit: 20 }, settings.apiBase).catch(() => null),
        getLatestEval(settings.apiBase).catch(() => null),
        getFileOpsHistory(20, settings.apiBase).catch(() => null),
      ]);
      setSessions(sessRes ? sessRes.sessions : []);
      setLatestEval(evalRes ? evalRes.latest : null);
      setFileOps(opsRes ? opsRes.operations : []);
    } catch (err: unknown) {
      setHealth(null);
      setSessions([]);
      setLatestEval(null);
      setFileOps([]);
      if (err instanceof ApiClientError) {
        setHealthError(err.userMessageVi);
      } else {
        setHealthError("Không thể kết nối tới máy chủ cục bộ.");
      }
    } finally {
      setLoading(false);
    }
  }, [settings.apiBase]);

  useEffect(() => {
    void refreshSystem();
  }, [refreshSystem]);

  const handleReindex = async () => {
    if (indexing) {
      return;
    }
    setIndexing(true);
    setIndexNotice(null);
    setIndexError(null);
    try {
      const res = await postIndex({}, settings.apiBase);
      setIndexNotice(
        `Đã lập chỉ mục xong: ${res.indexed_count} mới, ${res.reindexed_count} cập nhật, ${res.skipped_count} không đổi (${res.total_chunks} đoạn trong LanceDB).`
      );
      await refreshSystem();
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setIndexError(err.userMessageVi);
      } else {
        setIndexError("Không thể lập chỉ mục lại Vault.");
      }
    } finally {
      setIndexing(false);
    }
  };

  const handleUndoOp = async (opId: string) => {
    if (undoingOpId) {
      return;
    }
    setUndoingOpId(opId);
    setIndexError(null);
    try {
      const res = await postTriageUndo({ op_id: opId }, settings.apiBase);
      setIndexNotice(
        `Đã hoàn tác ${opId} → ${res.result.restored_rel_path ?? "(đã khôi phục)"}.`
      );
      await refreshSystem();
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setIndexError(err.userMessageVi);
      } else {
        setIndexError("Hoàn tác thất bại.");
      }
    } finally {
      setUndoingOpId(null);
    }
  };

  const handleOpenSession = async (sessionId: string) => {
    if (selectedSessionId === sessionId) {
      setSelectedSessionId(null);
      setSessionMessages([]);
      return;
    }
    setSelectedSessionId(sessionId);
    setLoadingMessages(true);
    try {
      const detail = await getSessionDetail(sessionId, settings.apiBase);
      setSessionMessages(detail.messages);
    } catch {
      setSessionMessages([]);
    } finally {
      setLoadingMessages(false);
    }
  };

  const handleSaveSettings = (e: React.FormEvent) => {
    e.preventDefault();
    onUpdateSettings(draft);
    setSavedNotice(true);
    window.setTimeout(() => setSavedNotice(false), 2500);
  };

  return (
    <div className="workspace-inner">
      <div className="page-header">
        <div>
          <h1 className="page-title">Hệ thống</h1>
          <p className="page-subtitle">
            Trạng thái máy chủ cục bộ, lập chỉ mục Vault, lịch sử thao tác tệp và phiên học.
          </p>
        </div>

        <div className="row-gap">
          <button type="button" className="btn btn-sm" onClick={onReopenOnboarding}>
            Mở lại thiết lập lần đầu
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void refreshSystem()}
            disabled={loading}
          >
            <RefreshIcon size={14} />
            {loading ? "Đang tải..." : "Làm mới"}
          </button>
        </div>
      </div>

      {/* Live Enriched Health & Re-index */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">Trạng thái dịch vụ cục bộ</h2>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => void handleReindex()}
            disabled={indexing || !health}
          >
            <RefreshIcon size={14} />
            {indexing ? "Đang lập chỉ mục..." : "Lập chỉ mục lại Vault"}
          </button>
        </div>

        {healthError && <div className="notice notice-error">{healthError}</div>}
        {indexError && <div className="notice notice-error">{indexError}</div>}
        {indexNotice && <div className="notice notice-ok">{indexNotice}</div>}

        <div className="kv-grid">
          <div className="kv-item">
            <span className="kv-label">Máy chủ API (sdesk serve)</span>
            <div className="kv-value">
              <StatusBadge ok={Boolean(health)} okLabel="Đang chạy" failLabel="Ngoại tuyến" />
            </div>
          </div>
          <div className="kv-item">
            <span className="kv-label">SQLite WAL</span>
            <div className="kv-value">
              <StatusBadge
                ok={Boolean(health?.db_ready)}
                okLabel="Sẵn sàng"
                failLabel="Chưa sẵn sàng"
              />
            </div>
          </div>
          <div className="kv-item">
            <span className="kv-label">LanceDB (Vector)</span>
            <div className="kv-value">
              <StatusBadge
                ok={Boolean(health?.lancedb_ready)}
                okLabel="Sẵn sàng"
                failLabel="Chưa sẵn sàng"
              />
            </div>
          </div>
          <div className="kv-item">
            <span className="kv-label">AI cục bộ (llama-server)</span>
            <div className="kv-value">
              <StatusBadge
                ok={Boolean(health?.llm_ready)}
                okLabel="Đang chạy"
                failLabel="Chưa khởi chạy"
              />
            </div>
          </div>
        </div>

        {health && (
          <div className="diff-box mono">
            <div>
              <strong>Vault đang dùng:</strong> {health.vault_root}
            </div>
            <div>
              <strong>SQLite DB:</strong> {health.db_path}
            </div>
            <div>
              <strong>LanceDB:</strong> {health.lancedb_dir}
            </div>
            <div>
              <strong>LLM Endpoint:</strong> {health.llm_url}
            </div>
          </div>
        )}
      </div>

      {/* Configured Paths */}
      <form className="card field-stack" onSubmit={handleSaveSettings}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">Đường dẫn & Kết nối cục bộ</h2>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setDraft({ ...DEFAULT_LOCAL_SETTINGS })}
          >
            Khôi phục mặc định
          </button>
        </div>

        <div className="field-row">
          <div className="field">
            <label htmlFor="sys-api">Địa chỉ API cục bộ</label>
            <input
              id="sys-api"
              className="input mono"
              value={draft.apiBase}
              onChange={(e) => setDraft({ ...draft, apiBase: e.target.value })}
            />
          </div>
          <div className="field">
            <label htmlFor="sys-llm">Địa chỉ llama-server (loopback)</label>
            <input
              id="sys-llm"
              className="input mono"
              value={draft.llmUrl}
              onChange={(e) => setDraft({ ...draft, llmUrl: e.target.value })}
            />
          </div>
        </div>

        <div className="field-row">
          <div className="field">
            <label htmlFor="sys-vault">Thư mục Vault (dành cho Giai đoạn 4 Tauri)</label>
            <input
              id="sys-vault"
              className="input"
              value={draft.vaultPath}
              onChange={(e) => setDraft({ ...draft, vaultPath: e.target.value })}
              placeholder="Chưa cấu hình"
            />
          </div>
          <div className="field">
            <label htmlFor="sys-db">Tệp SQLite DB (dành cho Giai đoạn 4 Tauri)</label>
            <input
              id="sys-db"
              className="input"
              value={draft.dbPath}
              onChange={(e) => setDraft({ ...draft, dbPath: e.target.value })}
              placeholder="Chưa cấu hình"
            />
          </div>
        </div>

        <div className="field">
          <label htmlFor="sys-model">Tệp mô hình Qwen GGUF (dành cho Giai đoạn 4 Tauri)</label>
          <input
            id="sys-model"
            className="input"
            value={draft.modelPath}
            onChange={(e) => setDraft({ ...draft, modelPath: e.target.value })}
            placeholder="Chưa cấu hình"
          />
        </div>

        <div className="row-between">
          {savedNotice ? (
            <span style={{ color: "var(--badge-positive-text)", fontSize: 13 }}>
              Đã lưu cấu hình cục bộ.
            </span>
          ) : (
            <span className="card-muted">
              Chỉ lưu cục bộ trong thiết bị này (100% ngoại tuyến).
            </span>
          )}
          <button type="submit" className="btn btn-primary btn-sm">
            Lưu cấu hình
          </button>
        </div>
      </form>

      {/* File Operations Audit & Undo History (Real GET /file-ops/history & POST /triage/undo) */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">Lịch sử thao tác tệp (WAL Audit Log)</h2>
          <span className="card-muted">{fileOps.length} bản ghi gần nhất</span>
        </div>

        {fileOps.length === 0 ? (
          <div className="empty-state">Chưa có thao tác di chuyển tệp nào được ghi nhận.</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Loại</th>
                  <th>Nguồn → Đích</th>
                  <th>Lean 4</th>
                  <th>Trạng thái</th>
                  <th>Hoàn tác</th>
                </tr>
              </thead>
              <tbody>
                {fileOps.map((op) => {
                  const canUndo = op.status === "COMMITTED" && op.op_type !== "rollback";
                  return (
                    <tr key={op.op_id}>
                      <td className="mono">{op.op_type}</td>
                      <td className="mono" style={{ fontSize: 12 }}>
                        <div>{op.src_rel_path}</div>
                        <div className="card-muted">→ {op.dst_rel_path}</div>
                      </td>
                      <td>
                        <LeanVerdictBadge verdict={op.lean_verdict} />
                      </td>
                      <td className="mono">{op.status}</td>
                      <td>
                        {canUndo ? (
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={undoingOpId !== null}
                            onClick={() => void handleUndoOp(op.op_id)}
                          >
                            {undoingOpId === op.op_id ? "Đang hoàn tác..." : "Hoàn tác"}
                          </button>
                        ) : (
                          <span className="card-muted">—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Study Session History (Real GET /sessions & GET /sessions/{id}) */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">Lịch sử phiên học (SQLite)</h2>
          <span className="card-muted">{sessions.length} phiên gần nhất</span>
        </div>

        {sessions.length === 0 ? (
          <div className="empty-state">
            Chưa có phiên học nào được lưu trong cơ sở dữ liệu (hoặc máy chủ đang ngoại tuyến).
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Tiêu đề</th>
                  <th>Phạm vi</th>
                  <th>Cập nhật</th>
                  <th>Chi tiết</th>
                </tr>
              </thead>
              <tbody>
                {sessions.map((sess) => (
                  <tr key={sess.session_id}>
                    <td>{sess.title}</td>
                    <td>
                      <span className="badge mono">
                        {sess.subject === "all" ? "Tất cả tài liệu" : sess.subject}
                      </span>
                    </td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {sess.updated_at}
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => void handleOpenSession(sess.session_id)}
                      >
                        {selectedSessionId === sess.session_id ? "Ẩn" : "Xem tin nhắn"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {selectedSessionId && (
          <div className="diff-box">
            <div className="card-muted">
              Tin nhắn trong phiên <code className="mono">{selectedSessionId}</code>
            </div>
            {loadingMessages ? (
              <div className="card-muted">Đang tải...</div>
            ) : sessionMessages.length === 0 ? (
              <div className="card-muted">Không có tin nhắn nào.</div>
            ) : (
              sessionMessages.map((msg) => (
                <div
                  key={msg.message_id}
                  style={{
                    paddingTop: 6,
                    borderTop: "1px solid var(--border-hairline)",
                  }}
                >
                  <div className="row-between">
                    <strong className="mono">{msg.role}</strong>
                    {msg.gate_verdict !== "NA" && <GroundingBadge status={msg.gate_verdict} />}
                  </div>
                  <div style={{ whiteSpace: "pre-wrap", marginTop: 4 }}>{msg.content}</div>
                </div>
              ))
            )}
          </div>
        )}
      </div>

      {/* Latest Eval Summary (Real GET /evals/latest) */}
      {latestEval && (
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h2 className="card-title">Lần đánh giá chất lượng gần nhất (Eval Metrics)</h2>
            <span className="card-muted mono">{latestEval.dataset_version}</span>
          </div>
          <div className="kv-grid">
            <div className="kv-item">
              <span className="kv-label">Tỷ lệ trích dẫn</span>
              <span className="kv-value mono">{Math.round(latestEval.citation_rate * 100)}%</span>
            </div>
            <div className="kv-item">
              <span className="kv-label">Độ chính xác từ chối</span>
              <span className="kv-value mono">
                {Math.round(latestEval.refusal_accuracy * 100)}%
              </span>
            </div>
            <div className="kv-item">
              <span className="kv-label">False-Pass</span>
              <span className="kv-value mono">{latestEval.false_pass_count}</span>
            </div>
            <div className="kv-item">
              <span className="kv-label">VRAM đỉnh</span>
              <span className="kv-value mono">{latestEval.peak_vram_mb.toFixed(0)} MB</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
