import { useEffect, useState } from "react";
import { ApiClientError, getHealth } from "../api/client";
import type { HealthResponse } from "../api/types";
import { StatusBadge } from "../components/Badge";
import { RefreshIcon } from "../components/Icons";
import type { LocalSettings } from "../utils/storage";

interface OnboardingViewProps {
  settings: LocalSettings;
  onUpdateSettings: (next: LocalSettings) => void;
  onComplete: () => void;
}

export function OnboardingView({
  settings,
  onUpdateSettings,
  onComplete,
}: OnboardingViewProps) {
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [draft, setDraft] = useState<LocalSettings>(settings);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);

  const runHealthCheck = async (targetBase: string) => {
    setChecking(true);
    setHealthError(null);
    try {
      const res = await getHealth(targetBase);
      setHealth(res);
    } catch (err: unknown) {
      setHealth(null);
      if (err instanceof ApiClientError) {
        setHealthError(err.userMessageVi);
      } else {
        setHealthError("Không thể kiểm tra máy chủ cục bộ.");
      }
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    if (step === 2 || step === 3) {
      void runHealthCheck(draft.apiBase);
    }
  }, [step, draft.apiBase]);

  const handleSaveAndNext = (nextStep: 2 | 3) => {
    onUpdateSettings(draft);
    setStep(nextStep);
  };

  const handleFinish = () => {
    onUpdateSettings(draft);
    onComplete();
  };

  return (
    <div className="wizard-shell">
      <div className="wizard-card">
        <div>
          <div className="brand-title">
            <span className="brand-mark">S</span>
            <span>ScholarDesk — Thiết lập lần đầu</span>
          </div>
          <p className="page-subtitle">
            Cấu hình không gian học tập 100% ngoại tuyến trên máy tính của bạn. Bạn luôn có thể mở
            lại trình hướng dẫn này từ mục Hệ thống.
          </p>
        </div>

        <div className="step-tabs" role="tablist" aria-label="Các bước thiết lập">
          <button
            type="button"
            className={`step-tab ${step === 1 ? "active" : ""}`}
            onClick={() => setStep(1)}
          >
            1. Thư mục Vault & DB
          </button>
          <button
            type="button"
            className={`step-tab ${step === 2 ? "active" : ""}`}
            onClick={() => handleSaveAndNext(2)}
          >
            2. Kiểm tra Máy chủ & LanceDB
          </button>
          <button
            type="button"
            className={`step-tab ${step === 3 ? "active" : ""}`}
            onClick={() => handleSaveAndNext(3)}
          >
            3. Mô hình Qwen GGUF
          </button>
        </div>

        {step === 1 && (
          <div className="field-stack">
            <div className="field">
              <label htmlFor="ob-vault">Đường dẫn thư mục Vault (tài liệu học tập)</label>
              <div className="input-inline-row">
                <input
                  id="ob-vault"
                  className="input"
                  value={draft.vaultPath}
                  onChange={(e) => setDraft({ ...draft, vaultPath: e.target.value })}
                  placeholder="Ví dụ: D:\HocTap\ScholarDeskVault"
                />
                <button
                  type="button"
                  className="btn"
                  disabled
                  title="Hộp thoại chọn thư mục Windows sẽ được kích hoạt khi đóng gói Tauri v2 ở Giai đoạn 4."
                >
                  Chọn thư mục
                </button>
              </div>
            </div>

            <div className="field">
              <label htmlFor="ob-db">Đường dẫn cơ sở dữ liệu SQLite (WAL)</label>
              <div className="input-inline-row">
                <input
                  id="ob-db"
                  className="input"
                  value={draft.dbPath}
                  onChange={(e) => setDraft({ ...draft, dbPath: e.target.value })}
                  placeholder="Ví dụ: D:\HocTap\data\scholardesk.db"
                />
                <button
                  type="button"
                  className="btn"
                  disabled
                  title="Hộp thoại chọn tệp Windows sẽ được kích hoạt ở Giai đoạn 4 (Tauri v2)."
                >
                  Chọn tệp
                </button>
              </div>
            </div>

            <div className="field">
              <label htmlFor="ob-api">Địa chỉ API cục bộ (sdesk serve)</label>
              <input
                id="ob-api"
                className="input mono"
                value={draft.apiBase}
                onChange={(e) => setDraft({ ...draft, apiBase: e.target.value })}
                placeholder="http://127.0.0.1:8765"
              />
            </div>

            <div className="notice">
              Các đường dẫn này được lưu cục bộ trên máy và sẵn sàng nối với bộ chọn thư mục native
              của Tauri v2 ở Giai đoạn 4. Hiện tại <code className="mono">sdesk serve</code> dùng
              đường dẫn truyền vào khi khởi chạy.
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="field-stack">
            <div className="row-between">
              <span className="card-muted">
                Kiểm tra trực tiếp <code className="mono">GET /health</code> tại{" "}
                <code className="mono">{draft.apiBase}</code>
              </span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => void runHealthCheck(draft.apiBase)}
                disabled={checking}
              >
                <RefreshIcon size={14} />
                {checking ? "Đang kiểm tra..." : "Kiểm tra lại"}
              </button>
            </div>

            {healthError && <div className="notice notice-error">{healthError}</div>}

            {health && (
              <>
                <div className="kv-grid">
                  <div className="kv-item">
                    <span className="kv-label">Trạng thái tổng thể</span>
                    <div className="kv-value">
                      <StatusBadge
                        ok={health.status === "ok"}
                        okLabel="Sẵn sàng (OK)"
                        failLabel="Cần kiểm tra"
                      />
                    </div>
                  </div>
                  <div className="kv-item">
                    <span className="kv-label">Thư mục Vault</span>
                    <div className="kv-value">
                      <StatusBadge
                        ok={health.vault_ready}
                        okLabel="Sẵn sàng"
                        failLabel="Chưa tìm thấy"
                      />
                    </div>
                  </div>
                  <div className="kv-item">
                    <span className="kv-label">SQLite WAL</span>
                    <div className="kv-value">
                      <StatusBadge
                        ok={health.db_ready}
                        okLabel="Đọc ổn định"
                        failLabel="Chưa khởi tạo"
                      />
                    </div>
                  </div>
                  <div className="kv-item">
                    <span className="kv-label">Chỉ mục LanceDB</span>
                    <div className="kv-value">
                      <StatusBadge
                        ok={health.lancedb_ready}
                        okLabel="Đã sẵn sàng"
                        failLabel="Chưa lập chỉ mục"
                      />
                    </div>
                  </div>
                </div>

                <div className="diff-box mono">
                  <div>
                    <strong>Vault đang chạy:</strong> {health.vault_root}
                  </div>
                  <div>
                    <strong>SQLite DB:</strong> {health.db_path}
                  </div>
                  <div>
                    <strong>LanceDB:</strong> {health.lancedb_dir}
                  </div>
                </div>
              </>
            )}

            {!health && !checking && !healthError && (
              <div className="notice">Nhấn "Kiểm tra lại" để kết nối với `sdesk serve`.</div>
            )}
          </div>
        )}

        {step === 3 && (
          <div className="field-stack">
            <div className="field">
              <label htmlFor="ob-model">Đường dẫn tệp mô hình Qwen GGUF (Q6_K)</label>
              <div className="input-inline-row">
                <input
                  id="ob-model"
                  className="input"
                  value={draft.modelPath}
                  onChange={(e) => setDraft({ ...draft, modelPath: e.target.value })}
                  placeholder="Ví dụ: D:\Models\Qwen3-4B-Q6_K.gguf"
                />
                <button
                  type="button"
                  className="btn"
                  disabled
                  title="Trình chọn tệp GGUF và tự động khởi chạy llama-server sẽ có ở Giai đoạn 4."
                >
                  Chọn tệp
                </button>
              </div>
            </div>

            <div className="field">
              <label htmlFor="ob-llm-url">Địa chỉ llama-server cục bộ (loopback)</label>
              <input
                id="ob-llm-url"
                className="input mono"
                value={draft.llmUrl}
                onChange={(e) => setDraft({ ...draft, llmUrl: e.target.value })}
                placeholder="http://127.0.0.1:8080"
              />
            </div>

            <div className="row-between">
              <div className="row-gap">
                <span className="card-muted">Trạng thái llama-server hiện tại:</span>
                {health ? (
                  <StatusBadge
                    ok={health.llm_ready}
                    okLabel="Đang hoạt động"
                    failLabel="Chưa khởi chạy"
                  />
                ) : (
                  <span className="badge">Chưa kết nối backend</span>
                )}
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => void runHealthCheck(draft.apiBase)}
                disabled={checking}
              >
                <RefreshIcon size={14} />
                {checking ? "Đang kiểm tra..." : "Kiểm tra AI"}
              </button>
            </div>

            <div className="notice">
              Khi đóng gói Tauri v2 ở Giai đoạn 4, ứng dụng sẽ tự động khởi chạy{" "}
              <code className="mono">llama-server</code> cục bộ theo đường dẫn GGUF bạn đã chọn (và
              tự giải phóng VRAM sau 5 phút nhàn rỗi).
            </div>
          </div>
        )}

        <div className="row-between" style={{ paddingTop: 8, borderTop: "1px solid var(--border-hairline)" }}>
          <button
            type="button"
            className="btn"
            onClick={() => setStep(step === 3 ? 2 : 1)}
            disabled={step === 1}
          >
            Quay lại
          </button>

          <div className="row-gap">
            {step < 3 ? (
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => handleSaveAndNext(step === 1 ? 2 : 3)}
              >
                Tiếp tục
              </button>
            ) : (
              <button type="button" className="btn btn-primary" onClick={handleFinish}>
                Hoàn tất và bắt đầu
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
