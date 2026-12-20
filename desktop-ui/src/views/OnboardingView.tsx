import { useCallback, useEffect, useState } from "react";
import { ApiClientError, getHealth, pollHealthUntilReady } from "../api/client";
import {
  cancelModelDownload,
  downloadQwenModel,
  extractLoopbackPort,
  formatBytesMB,
  getRuntimeStatus,
  isTauriRuntime,
  onModelDownloadProgress,
  pickGgufModelFile,
  pickSqliteDbFile,
  pickVaultDirectory,
  startOrRestartServices,
  type ModelDownloadProgress,
  type RuntimeStatus,
  type TauriAppConfig,
} from "../api/tauriBridge";
import type { HealthResponse } from "../api/types";
import { StatusBadge } from "../components/Badge";
import { BrandLogoMark, RefreshIcon } from "../components/Icons";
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
  const tauriMode = isTauriRuntime();
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [draft, setDraft] = useState<LocalSettings>(settings);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checking, setChecking] = useState(false);

  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatus | null>(null);
  const [restarting, setRestarting] = useState(false);
  const [serviceNotice, setServiceNotice] = useState<string | null>(null);
  const [serviceError, setServiceError] = useState<string | null>(null);

  const [downloading, setDownloading] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<ModelDownloadProgress | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  const refreshRuntimeStatus = useCallback(async () => {
    if (!tauriMode) {
      return;
    }
    try {
      const status = await getRuntimeStatus();
      setRuntimeStatus(status);
    } catch {
      setRuntimeStatus(null);
    }
  }, [tauriMode]);

  useEffect(() => {
    void refreshRuntimeStatus();
  }, [refreshRuntimeStatus]);

  useEffect(() => {
    if (!tauriMode) {
      return;
    }
    let unlisten: (() => void) | null = null;
    void onModelDownloadProgress((progress) => {
      setDownloadProgress(progress);
      if (progress.status === "completed" || progress.status === "cancelled") {
        setDownloading(false);
      }
    }).then((fn) => {
      unlisten = fn;
    });
    return () => {
      if (unlisten) {
        unlisten();
      }
    };
  }, [tauriMode]);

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
      void refreshRuntimeStatus();
    }
  }, [step, draft.apiBase, refreshRuntimeStatus]);

  const toTauriConfig = (s: LocalSettings): TauriAppConfig => ({
    vault_path: s.vaultPath,
    db_path: s.dbPath,
    model_path: s.modelPath,
    inbox_path: s.inboxPath,
    allow_web_fetch: s.allowWebFetch,
    api_port: extractLoopbackPort(s.apiBase, 8765),
    llm_port: extractLoopbackPort(s.llmUrl, 8080),
  });

  const handlePickVault = async () => {
    const selected = await pickVaultDirectory(draft.vaultPath);
    if (selected) {
      setDraft((prev) => ({ ...prev, vaultPath: selected }));
    }
  };

  const handlePickDb = async () => {
    const selected = await pickSqliteDbFile(draft.dbPath);
    if (selected) {
      setDraft((prev) => ({ ...prev, dbPath: selected }));
    }
  };

  const handlePickModel = async () => {
    const selected = await pickGgufModelFile(draft.modelPath);
    if (selected) {
      setDraft((prev) => ({ ...prev, modelPath: selected }));
    }
  };

  const handleRestartServices = async (overrideSettings?: LocalSettings) => {
    if (!tauriMode || restarting) {
      return;
    }
    const target = overrideSettings ?? draft;
    setRestarting(true);
    setHealthError(null);
    setServiceError(null);
    setServiceNotice("Đang khởi động dịch vụ nền...");
    try {
      onUpdateSettings(target);
      const status = await startOrRestartServices(toTauriConfig(target));
      setRuntimeStatus(status);
      const targetApiBase = status.api_base_url || target.apiBase;
      try {
        const res = await pollHealthUntilReady(targetApiBase, { maxWaitMs: 8_000 });
        setHealth(res);
        setHealthError(null);
        await refreshRuntimeStatus();
        setServiceNotice("Đã khởi động lại dịch vụ nền thành công.");
      } catch (pollErr: unknown) {
        setHealth(null);
        setServiceNotice(null);
        if (pollErr instanceof ApiClientError) {
          setHealthError(pollErr.userMessageVi);
        } else {
          setHealthError("Dịch vụ nền vẫn chưa phản hồi sau khi khởi động lại. Hãy nhấn Kiểm tra lại.");
        }
      }
    } catch (err: unknown) {
      setServiceNotice(null);
      setServiceError(
        err instanceof Error ? err.message : "Không thể khởi động lại dịch vụ nền."
      );
    } finally {
      setRestarting(false);
    }
  };

  const handleDownloadModel = async () => {
    if (!tauriMode || downloading) {
      return;
    }
    setDownloading(true);
    setDownloadError(null);
    setDownloadProgress(null);
    try {
      const downloadedPath = await downloadQwenModel(runtimeStatus?.default_models_dir);
      const next: LocalSettings = { ...draft, modelPath: downloadedPath };
      setDraft(next);
      onUpdateSettings(next);
      setServiceNotice(`Đã tải xong mô hình vào: ${downloadedPath}`);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg !== "CANCELLED") {
        setDownloadError(`Tải mô hình thất bại: ${msg}`);
      }
    } finally {
      setDownloading(false);
    }
  };

  const handleCancelDownload = async () => {
    if (!tauriMode) {
      return;
    }
    try {
      await cancelModelDownload();
    } catch {
      // Ignore cancel errors.
    }
  };

  const handleSaveAndNext = (nextStep: 2 | 3) => {
    onUpdateSettings(draft);
    setStep(nextStep);
  };

  const handleFinish = () => {
    onUpdateSettings(draft);
    if (tauriMode) {
      void startOrRestartServices(toTauriConfig(draft)).catch(() => {
        // Non-blocking on finish.
      });
    }
    onComplete();
  };

  return (
    <div className="wizard-shell">
      <div className="wizard-card">
        <div>
          <div className="brand-title">
            <span className="brand-mark">
              <BrandLogoMark size={28} />
            </span>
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
                  disabled={!tauriMode}
                  onClick={() => void handlePickVault()}
                  title={
                    tauriMode
                      ? "Mở hộp thoại chọn thư mục Vault trên Windows"
                      : "Khả dụng trong ứng dụng desktop Tauri"
                  }
                >
                  Chọn thư mục Vault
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
                  disabled={!tauriMode}
                  onClick={() => void handlePickDb()}
                  title={
                    tauriMode
                      ? "Mở hộp thoại chọn tệp SQLite DB trên Windows"
                      : "Khả dụng trong ứng dụng desktop Tauri"
                  }
                >
                  Chọn tệp SQLite DB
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
              {tauriMode
                ? "Cấu hình được lưu vào %APPDATA%\\ScholarDesk\\config.json và dùng để tự khởi chạy máy chủ cục bộ chạy ngầm."
                : "Đang chạy ở chế độ trình duyệt dev. Các bộ chọn tệp native được kích hoạt khi chạy bằng ứng dụng desktop Tauri."}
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
              <div className="row-gap">
                {tauriMode && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => void handleRestartServices()}
                    disabled={restarting}
                  >
                    {restarting ? "Đang khởi động lại..." : "Khởi động lại dịch vụ nền"}
                  </button>
                )}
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
            </div>

            {serviceNotice && (
              <div className={restarting ? "notice" : "notice notice-ok"}>{serviceNotice}</div>
            )}
            {serviceError && <div className="notice notice-error">{serviceError}</div>}
            {!restarting && healthError && <div className="notice notice-error">{healthError}</div>}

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
              <div className="notice">Nhấn "Kiểm tra lại" để kết nối với máy chủ cục bộ.</div>
            )}
          </div>
        )}

        {step === 3 && (
          <div className="field-stack">
            {tauriMode && runtimeStatus && (
              <div className="kv-grid">
                <div className="kv-item">
                  <span className="kv-label">Phần cứng tăng tốc AI</span>
                  <div className="kv-value">
                    <StatusBadge
                      ok={runtimeStatus.gpu_detected}
                      okLabel={
                        runtimeStatus.gpu_name
                          ? `GPU: ${runtimeStatus.gpu_name}`
                          : "NVIDIA GPU (ngl 99)"
                      }
                      failLabel="CPU-only (ngl 0)"
                    />
                  </div>
                </div>
                <div className="kv-item">
                  <span className="kv-label">Tệp chạy llama-server</span>
                  <div className="kv-value">
                    <StatusBadge
                      ok={runtimeStatus.llama_binary_found}
                      okLabel={
                        runtimeStatus.llm_running ? "Đang chạy ngầm" : "Sẵn sàng khởi chạy"
                      }
                      failLabel="Chưa có llama-server.exe"
                    />
                  </div>
                </div>
              </div>
            )}

            <div className="field">
              <label htmlFor="ob-model">Đường dẫn tệp mô hình Qwen GGUF</label>
              <div className="input-inline-row">
                <input
                  id="ob-model"
                  className="input"
                  value={draft.modelPath}
                  onChange={(e) => setDraft({ ...draft, modelPath: e.target.value })}
                  placeholder="Ví dụ: D:\Models\qwen2.5-3b-instruct-q4_k_m.gguf"
                />
                <button
                  type="button"
                  className="btn"
                  disabled={!tauriMode}
                  onClick={() => void handlePickModel()}
                  title={
                    tauriMode
                      ? "Chọn tệp .gguf sẵn có trên máy"
                      : "Khả dụng trong ứng dụng desktop Tauri"
                  }
                >
                  Chọn tệp Model .gguf
                </button>
              </div>
            </div>

            {tauriMode && (
              <div className="field-stack">
                <div className="row-gap">
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={downloading}
                    onClick={() => void handleDownloadModel()}
                  >
                    {downloading
                      ? "Đang tải Qwen 2.5 3B..."
                      : "Tải mô hình Qwen 2.5 3B (~2.1 GB)"}
                  </button>
                  {downloading && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => void handleCancelDownload()}
                    >
                      Hủy tải
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={restarting}
                    onClick={() => void handleRestartServices()}
                  >
                    {restarting ? "Đang khởi động lại..." : "Khởi động lại dịch vụ nền"}
                  </button>
                </div>

                {downloadProgress && (
                  <div className="field-stack" style={{ gap: 6 }}>
                    <div className="row-between">
                      <span className="card-muted">{downloadProgress.message}</span>
                      <span className="mono" style={{ fontSize: 12 }}>
                        {formatBytesMB(downloadProgress.downloaded_bytes)}
                        {downloadProgress.total_bytes
                          ? ` / ${formatBytesMB(downloadProgress.total_bytes)} (${downloadProgress.percent.toFixed(1)}%)`
                          : ""}
                      </span>
                    </div>
                    <div className="progress-track" role="progressbar" aria-valuenow={Math.round(downloadProgress.percent)} aria-valuemin={0} aria-valuemax={100}>
                      <div
                        className="progress-fill"
                        style={{ width: `${Math.min(100, Math.max(0, downloadProgress.percent))}%` }}
                      />
                    </div>
                  </div>
                )}

                {downloadError && <div className="notice notice-error">{downloadError}</div>}
                {serviceNotice && (
                  <div className={restarting ? "notice" : "notice notice-ok"}>{serviceNotice}</div>
                )}
                {serviceError && <div className="notice notice-error">{serviceError}</div>}
              </div>
            )}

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
          </div>
        )}

        <div
          className="row-between"
          style={{ paddingTop: 8, borderTop: "1px solid var(--border-hairline)" }}
        >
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
