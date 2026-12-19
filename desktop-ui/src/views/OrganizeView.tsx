import { useCallback, useEffect, useState } from "react";
import {
  ApiClientError,
  getFileOpsHistory,
  postTriageApprove,
  postTriageExecute,
  postTriageTopicPreview,
  postTriageUndo,
} from "../api/client";
import type { FileOpHistoryEntry, FileOpResult, TopicProposalItem } from "../api/types";
import { LeanVerdictBadge } from "../components/Badge";
import { RefreshIcon } from "../components/Icons";

interface OrganizeViewProps {
  apiBase: string;
  llmUrl: string;
}

export function OrganizeView({ apiBase, llmUrl }: OrganizeViewProps) {
  const [sourceDir, setSourceDir] = useState("");
  const [renameFiles, setRenameFiles] = useState(false);
  const [useLlm, setUseLlm] = useState(false);

  const [loadingPreview, setLoadingPreview] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [proposals, setProposals] = useState<TopicProposalItem[]>([]);
  const [alreadyOrganized, setAlreadyOrganized] = useState<number | null>(null);
  const [hasLoadedPreview, setHasLoadedPreview] = useState(false);

  // Ring-4 HITL Confirmation Modal state
  const [selectedItem, setSelectedItem] = useState<TopicProposalItem | null>(null);
  const [executing, setExecuting] = useState(false);
  const [execError, setExecError] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  // Real undo state backed by GET /file-ops/history & POST /triage/undo
  const [latestCommittedOp, setLatestCommittedOp] = useState<FileOpHistoryEntry | null>(null);
  const [undoing, setUndoing] = useState(false);

  const refreshLatestCommitted = useCallback(async () => {
    try {
      const hist = await getFileOpsHistory(10, apiBase);
      const committed =
        hist.operations.find((op) => op.status === "COMMITTED" && op.op_type !== "rollback") ??
        null;
      setLatestCommittedOp(committed);
    } catch {
      setLatestCommittedOp(null);
    }
  }, [apiBase]);

  useEffect(() => {
    void refreshLatestCommitted();
  }, [refreshLatestCommitted]);

  const handlePreview = async () => {
    setLoadingPreview(true);
    setPreviewError(null);
    setStatusNotice(null);
    try {
      const res = await postTriageTopicPreview(
        {
          source_dir: sourceDir.trim() || null,
          rename: renameFiles,
          use_llm: useLlm,
          llm_url: useLlm && llmUrl.trim() ? llmUrl.trim() : null,
        },
        apiBase
      );
      setProposals(res.proposals);
      setAlreadyOrganized(res.already_organized);
      setHasLoadedPreview(true);
    } catch (err: unknown) {
      setProposals([]);
      setAlreadyOrganized(null);
      if (err instanceof ApiClientError) {
        setPreviewError(err.userMessageVi);
      } else {
        setPreviewError("Không thể quét đề xuất sắp xếp tệp từ máy chủ cục bộ.");
      }
    } finally {
      setLoadingPreview(false);
    }
  };

  const openConfirmModal = (item: TopicProposalItem) => {
    setSelectedItem(item);
    setExecError(null);
  };

  const closeConfirmModal = () => {
    if (executing) {
      return;
    }
    setSelectedItem(null);
    setExecError(null);
  };

  const handleConfirmExecute = async () => {
    if (!selectedItem || executing) {
      return;
    }

    setExecuting(true);
    setExecError(null);
    try {
      // Step 1: Request single-use Ring-4 approval token bound to the exact verified diff.
      const approved = await postTriageApprove(
        {
          src_rel_path: selectedItem.src_rel_path,
          dst_rel_path: selectedItem.dst_rel_path,
          file_sha256: selectedItem.file_sha256,
          op_type: selectedItem.op_type,
          human_confirmed: true,
        },
        apiBase
      );

      // Step 2: Execute verified move with the server-issued single-use token.
      const res = await postTriageExecute(
        {
          approval_token: approved.approval_token,
          src_rel_path: selectedItem.src_rel_path,
          dst_rel_path: selectedItem.dst_rel_path,
          file_sha256: selectedItem.file_sha256,
          human_approved: true,
          op_type: selectedItem.op_type,
          mode: "topic",
          rename: renameFiles,
        },
        apiBase
      );
      const opResult: FileOpResult = res.result;
      setStatusNotice(
        `Đã thực thi (${opResult.status}): ${selectedItem.src_rel_path} → ${selectedItem.dst_rel_path}${
          opResult.op_id ? ` (op_id: ${opResult.op_id})` : ""
        }`
      );
      setProposals((prev) => prev.filter((p) => p.src_rel_path !== selectedItem.src_rel_path));
      setSelectedItem(null);
      await refreshLatestCommitted();
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setExecError(err.userMessageVi);
      } else {
        setExecError("Thực thi di chuyển tệp thất bại.");
      }
    } finally {
      setExecuting(false);
    }
  };

  const handleUndoLatest = async () => {
    if (!latestCommittedOp || undoing) {
      return;
    }
    setUndoing(true);
    setPreviewError(null);
    try {
      const res = await postTriageUndo({ op_id: latestCommittedOp.op_id }, apiBase);
      setStatusNotice(
        `Đã hoàn tác (${res.result.status}): khôi phục về ${
          res.result.restored_rel_path ?? latestCommittedOp.src_rel_path
        }.`
      );
      await refreshLatestCommitted();
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setPreviewError(err.userMessageVi);
      } else {
        setPreviewError("Không thể hoàn tác thao tác gần nhất.");
      }
    } finally {
      setUndoing(false);
    }
  };

  return (
    <div className="workspace-inner">
      <div className="page-header">
        <div>
          <h1 className="page-title">Sắp xếp file (HITL)</h1>
          <p className="page-subtitle">
            Xem trước thay đổi (Trước → Sau) được kiểm chứng bằng Lean 4 FileSafetyKernel. Không có
            tệp nào bị di chuyển cho tới khi bạn xác nhận rõ ràng.
          </p>
        </div>

        <button
          type="button"
          className="btn btn-sm"
          disabled={!latestCommittedOp || undoing}
          onClick={() => void handleUndoLatest()}
          title={
            latestCommittedOp
              ? `Hoàn tác: ${latestCommittedOp.dst_rel_path} → ${latestCommittedOp.src_rel_path}`
              : "Chưa có thao tác COMMITTED nào để hoàn tác"
          }
        >
          {undoing ? "Đang hoàn tác..." : "Hoàn tác gần nhất"}
        </button>
      </div>

      <div className="card field-stack">
        <div className="field">
          <label htmlFor="org-src-dir">Thư mục con trong Vault cần quét (để trống = toàn Vault)</label>
          <div className="input-inline-row">
            <input
              id="org-src-dir"
              className="input mono"
              value={sourceDir}
              onChange={(e) => setSourceDir(e.target.value)}
              placeholder="Ví dụ: inbox"
              disabled={loadingPreview}
            />
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void handlePreview()}
              disabled={loadingPreview}
            >
              <RefreshIcon size={15} />
              {loadingPreview ? "Đang quét Vault..." : "Quét & Xem trước"}
            </button>
          </div>
        </div>

        <div className="row-gap">
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={renameFiles}
              onChange={(e) => setRenameFiles(e.target.checked)}
              disabled={loadingPreview}
            />
            Đề xuất chuẩn hóa tên tệp (rename)
          </label>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={useLlm}
              onChange={(e) => setUseLlm(e.target.checked)}
              disabled={loadingPreview}
            />
            Dùng LLM cục bộ tinh chỉnh chủ đề (chậm hơn, cần llama-server)
          </label>
        </div>
      </div>

      {previewError && <div className="notice notice-error">{previewError}</div>}

      {statusNotice && <div className="notice notice-ok mono">{statusNotice}</div>}

      {hasLoadedPreview && !previewError && (
        <div className="row-between">
          <span className="card-muted">
            Tìm thấy <strong>{proposals.length}</strong> đề xuất di chuyển
            {alreadyOrganized !== null ? ` · ${alreadyOrganized} tệp đã đúng thư mục.` : "."}
          </span>
        </div>
      )}

      {!hasLoadedPreview && !loadingPreview && !previewError && (
        <div className="empty-state">
          Nhấn "Quét & Xem trước" để gọi <code className="mono">POST /triage/preview</code> và kiểm
          tra các tệp thực tế trong Vault của bạn.
        </div>
      )}

      {hasLoadedPreview && proposals.length === 0 && !loadingPreview && !previewError && (
        <div className="empty-state">
          Không có tệp nào cần di chuyển. Tất cả tệp trong phạm vi quét đều đã được sắp xếp.
        </div>
      )}

      {proposals.length > 0 && (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Trước (Nguồn)</th>
                <th>Sau (Đích đề xuất)</th>
                <th>Chủ đề</th>
                <th>Độ tin cậy</th>
                <th>Lean 4</th>
                <th>Hành động</th>
              </tr>
            </thead>
            <tbody>
              {proposals.map((item) => {
                const allowed = item.preview.lean_verdict === "ALLOW" && !item.preview.collision;
                return (
                  <tr key={`${item.src_rel_path}->${item.dst_rel_path}`}>
                    <td className="mono" style={{ fontSize: 12 }}>
                      <div>{item.src_rel_path}</div>
                      <div className="card-muted" style={{ fontSize: 11 }}>
                        SHA256: {item.file_sha256.slice(0, 12)} · {item.op_type}
                      </div>
                    </td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      <div>{item.dst_rel_path}</div>
                      {item.preview.error && (
                        <div style={{ color: "var(--badge-negative-text)", fontSize: 11.5 }}>
                          {item.preview.error}
                        </div>
                      )}
                    </td>
                    <td>
                      <span className="badge mono">{item.topic_slug}</span>
                    </td>
                    <td className="mono">{Math.round(item.confidence * 100)}%</td>
                    <td>
                      <LeanVerdictBadge verdict={item.preview.lean_verdict} />
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        disabled={!allowed}
                        onClick={() => openConfirmModal(item)}
                      >
                        Xác nhận
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {selectedItem && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="hitl-title">
          <div className="modal-card">
            <div className="row-between">
              <h2 id="hitl-title" className="card-title" style={{ fontSize: 16 }}>
                Xác nhận thao tác tệp (Ring-4 HITL)
              </h2>
              <LeanVerdictBadge verdict={selectedItem.preview.lean_verdict} />
            </div>

            <div className="diff-box mono">
              <div>
                <strong>Loại thao tác:</strong> {selectedItem.op_type}
              </div>
              <div>
                <strong>SHA-256:</strong> {selectedItem.file_sha256.slice(0, 16)}…
              </div>
              <div>
                <strong>Trước:</strong> {selectedItem.preview.diff?.before ?? selectedItem.src_rel_path}
              </div>
              <div>
                <strong>Sau:</strong> {selectedItem.preview.diff?.after ?? selectedItem.dst_rel_path}
              </div>
            </div>

            <div className="notice">
              Khi nhấn <strong>Xác nhận di chuyển</strong>, hệ thống sẽ xin mã phê duyệt đơn dụng
              Ring-4 (<code className="mono">POST /triage/approve</code>), ghi nhật ký WAL và thực
              thi di chuyển có thể hoàn tác qua <code className="mono">POST /triage/execute</code>.
            </div>

            {execError && <div className="notice notice-error">{execError}</div>}

            <div className="row-between">
              <button
                type="button"
                className="btn"
                onClick={closeConfirmModal}
                disabled={executing}
              >
                Hủy bỏ
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleConfirmExecute()}
                disabled={executing}
              >
                {executing ? "Đang xác nhận & di chuyển..." : "Xác nhận di chuyển"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
