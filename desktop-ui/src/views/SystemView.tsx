import { useCallback, useEffect, useState } from "react";
import {
  ApiClientError,
  getFileOpsHistory,
  getHealth,
  getIndexStatus,
  getLatestEval,
  getModelsCatalog,
  getSessionDetail,
  getSessions,
  pollHealthUntilReady,
  postIndex,
  postTriageUndo,
} from "../api/client";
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
import type {
  EvalMetricsRecord,
  FileOpHistoryEntry,
  HealthResponse,
  ModelCatalogResponse,
  ModelPreset,
  ModelPresetId,
  StudyMessageRecord,
  StudySessionRecord,
} from "../api/types";
import { GroundingBadge, LeanVerdictBadge, StatusBadge } from "../components/Badge";
import { CheckIcon, DownloadIcon, RefreshIcon } from "../components/Icons";
import { useI18n } from "../i18n/I18nContext";
import { DEFAULT_LOCAL_SETTINGS, type LocalSettings } from "../utils/storage";

interface SystemViewProps {
  settings: LocalSettings;
  onUpdateSettings: (next: LocalSettings) => void;
  onReopenOnboarding: () => void;
  onVaultChanged?: () => void;
}

export function SystemView({
  settings,
  onUpdateSettings,
  onReopenOnboarding,
  onVaultChanged,
}: SystemViewProps) {
  const { locale, t } = useI18n();
  const tauriMode = isTauriRuntime();
  const [draft, setDraft] = useState<LocalSettings>(settings);
  const [savedNotice, setSavedNotice] = useState(false);

  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatus | null>(null);
  const [modelCatalog, setModelCatalog] = useState<ModelCatalogResponse | null>(null);
  const [restarting, setRestarting] = useState(false);
  const [switchingModelId, setSwitchingModelId] = useState<ModelPresetId | null>(null);
  const [downloadingModelId, setDownloadingModelId] = useState<ModelPresetId | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<ModelDownloadProgress | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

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

  const downloading = downloadingModelId !== null;

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  useEffect(() => {
    if (!tauriMode) {
      return;
    }
    let unlisten: (() => void) | null = null;
    void onModelDownloadProgress((progress) => {
      setDownloadProgress(progress);
      if (progress.status === "completed" || progress.status === "cancelled") {
        setDownloadingModelId(null);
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

  const refreshSystem = useCallback(
    async (overrideModelPath?: string) => {
      setLoading(true);
      setHealthError(null);
      let currentRuntime: RuntimeStatus | null = runtimeStatus;
      if (tauriMode) {
        try {
          currentRuntime = await getRuntimeStatus();
          setRuntimeStatus(currentRuntime);
        } catch {
          currentRuntime = null;
          setRuntimeStatus(null);
        }
      }
      try {
        const h = await getHealth(settings.apiBase);
        setHealth(h);

        const activePath = overrideModelPath ?? settings.modelPath;
        const [sessRes, evalRes, opsRes, catalogRes] = await Promise.all([
          getSessions({ limit: 20 }, settings.apiBase).catch(() => null),
          getLatestEval(settings.apiBase).catch(() => null),
          getFileOpsHistory(20, settings.apiBase).catch(() => null),
          getModelsCatalog(
            {
              modelsDir: currentRuntime?.default_models_dir,
              activeModelPath: activePath,
            },
            settings.apiBase
          ).catch(() => null),
        ]);
        setSessions(sessRes ? sessRes.sessions : []);
        setLatestEval(evalRes ? evalRes.latest : null);
        setFileOps(opsRes ? opsRes.operations : []);
        setModelCatalog(catalogRes);
      } catch (err: unknown) {
        setHealth(null);
        setSessions([]);
        setLatestEval(null);
        setFileOps([]);
        setModelCatalog(null);
        if (err instanceof ApiClientError) {
          setHealthError(err.userMessageVi);
        } else {
          setHealthError("Không thể kết nối tới máy chủ cục bộ.");
        }
      } finally {
        setLoading(false);
      }
    },
    [runtimeStatus, settings.apiBase, settings.modelPath, tauriMode]
  );

  useEffect(() => {
    void refreshSystem();
  }, [settings.apiBase, settings.modelPath, tauriMode]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleReindex = async () => {
    if (indexing) {
      return;
    }
    setIndexing(true);
    setIndexNotice("Đang khởi chạy lập chỉ mục Vault ở chế độ nền...");
    setIndexError(null);
    try {
      await postIndex({ async_mode: true }, settings.apiBase);
      while (true) {
        const st = await getIndexStatus(settings.apiBase);
        if (!st.running && st.status !== "running") {
          const elapsedPart = ` · ${(st.elapsed_ms / 1000).toFixed(2)}s`;
          if (st.status === "error") {
            setIndexNotice(null);
            setIndexError(
              st.error ? `Lập chỉ mục thất bại: ${st.error}` : "Không thể lập chỉ mục lại Vault."
            );
          } else if (st.status === "cancelled") {
            setIndexNotice(
              `Đã dừng lập chỉ mục (${st.processed_files}/${st.total_files} tệp · tổng ${st.total_chunks} đoạn${elapsedPart}).`
            );
          } else {
            setIndexNotice(
              `Đã lập chỉ mục xong: ${st.indexed_files} mới, ${st.reindexed_files} cập nhật, ${st.skipped_files} không đổi (${st.total_chunks} đoạn trong LanceDB${elapsedPart}).`
            );
          }
          onVaultChanged?.();
          await refreshSystem();
          break;
        }
        setIndexNotice(
          `Đang lập chỉ mục: ${st.processed_files} / ${st.total_files} tệp · ${st.files_per_sec.toFixed(1)} tệp/giây...`
        );
        await new Promise((resolve) => window.setTimeout(resolve, 1200));
      }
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

  const toTauriConfig = (s: LocalSettings): TauriAppConfig => ({
    vault_path: s.vaultPath,
    db_path: s.dbPath,
    model_path: s.modelPath,
    inbox_path: s.inboxPath,
    allow_web_fetch: s.allowWebFetch,
    config_version: 2,
    api_port: extractLoopbackPort(s.apiBase, 8765),
    llm_port: extractLoopbackPort(s.llmUrl, 8080),
  });

  const handleRestartServices = async (override?: LocalSettings) => {
    if (!tauriMode || restarting) {
      return;
    }
    const target = override ?? draft;
    setRestarting(true);
    setHealthError(null);
    setIndexError(null);
    setIndexNotice("Đang khởi động lại dịch vụ nền (sdesk-server & llama-server)...");
    try {
      onUpdateSettings(target);
      const status = await startOrRestartServices(toTauriConfig(target));
      setRuntimeStatus(status);
      const targetApiBase = status.api_base_url || target.apiBase;
      try {
        const h = await pollHealthUntilReady(targetApiBase, { maxWaitMs: 8_000 });
        setHealth(h);
        setHealthError(null);
        onVaultChanged?.();
        await refreshSystem(target.modelPath);
        setIndexNotice("Đã khởi động lại dịch vụ nền (sdesk-server & llama-server).");
      } catch (pollErr: unknown) {
        setHealth(null);
        setIndexNotice(null);
        if (pollErr instanceof ApiClientError) {
          setHealthError(pollErr.userMessageVi);
        } else {
          setHealthError(
            "Dịch vụ nền vẫn chưa phản hồi sau khi khởi động lại. Hãy nhấn Làm mới."
          );
        }
      }
    } catch (err: unknown) {
      setIndexNotice(null);
      setIndexError(
        err instanceof Error ? err.message : "Không thể khởi động lại dịch vụ nền."
      );
    } finally {
      setRestarting(false);
    }
  };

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

  const handleUseInstalledPreset = async (preset: ModelPreset) => {
    if (!preset.local_path || restarting || switchingModelId !== null) {
      return;
    }
    setSwitchingModelId(preset.id);
    setDownloadError(null);
    const next: LocalSettings = { ...draft, modelPath: preset.local_path };
    setDraft(next);
    onUpdateSettings(next);
    try {
      if (tauriMode) {
        await handleRestartServices(next);
      } else {
        await refreshSystem(preset.local_path);
        setIndexNotice(
          locale === "vi"
            ? `Đã chuyển cấu hình sang ${preset.name} (${preset.local_path}).`
            : `Switched model path to ${preset.name} (${preset.local_path}).`
        );
      }
    } finally {
      setSwitchingModelId(null);
    }
  };

  const handleDownloadPreset = async (preset: ModelPreset) => {
    if (!tauriMode || downloading || restarting) {
      return;
    }
    setDownloadingModelId(preset.id);
    setDownloadError(null);
    setDownloadProgress(null);
    try {
      const targetDir = runtimeStatus?.default_models_dir || modelCatalog?.models_dir;
      const downloadedPath = await downloadQwenModel(targetDir, preset.id);
      const next: LocalSettings = { ...draft, modelPath: downloadedPath };
      setDraft(next);
      onUpdateSettings(next);
      setIndexNotice(
        locale === "vi"
          ? `Đã tải xong ${preset.name} vào: ${downloadedPath}. Đang khởi động lại llama-server...`
          : `Downloaded ${preset.name} to: ${downloadedPath}. Reloading llama-server...`
      );
      await handleRestartServices(next);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg !== "CANCELLED") {
        setDownloadError(`Tải mô hình thất bại: ${msg}`);
      }
    } finally {
      setDownloadingModelId(null);
    }
  };

  const handleCancelDownload = async () => {
    if (!tauriMode) {
      return;
    }
    try {
      await cancelModelDownload();
    } catch {
      // Ignore cancellation errors.
    }
  };

  const handleSaveSettings = (e: React.FormEvent) => {
    e.preventDefault();
    const needsRestart =
      tauriMode &&
      (draft.allowWebFetch !== settings.allowWebFetch ||
        draft.vaultPath !== settings.vaultPath ||
        draft.dbPath !== settings.dbPath ||
        draft.inboxPath !== settings.inboxPath ||
        draft.modelPath !== settings.modelPath);
    onUpdateSettings(draft);
    setSavedNotice(true);
    window.setTimeout(() => setSavedNotice(false), 2500);
    if (needsRestart) {
      void handleRestartServices(draft);
    } else {
      void refreshSystem(draft.modelPath);
    }
  };

  const hw = modelCatalog?.hardware;
  const hwSummary = hw
    ? hw.gpu_detected && hw.gpu_name
      ? `RAM ${hw.ram_gb.toFixed(0)} GB · ${hw.gpu_name}${
          hw.gpu_vram_gb ? ` (${hw.gpu_vram_gb.toFixed(1)} GB VRAM)` : ""
        }`
      : `RAM ${hw.ram_gb.toFixed(0)} GB · ${t.system.cpuMode}`
    : null;

  return (
    <div className="workspace-inner">
      <div className="page-header">
        <div>
          <h1 className="page-title">{t.system.pageTitle}</h1>
          <p className="page-subtitle">{t.system.pageSubtitle}</p>
        </div>

        <div className="row-gap">
          <button type="button" className="btn btn-sm" onClick={onReopenOnboarding}>
            {t.system.reopenOnboarding}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => void refreshSystem()}
            disabled={loading}
          >
            <RefreshIcon size={14} />
            {loading ? t.system.loading : t.system.refresh}
          </button>
        </div>
      </div>

      {/* Live Enriched Health & Re-index */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">{t.system.servicesTitle}</h2>
          <div className="row-gap">
            {tauriMode && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => void handleRestartServices()}
                disabled={restarting}
              >
                {restarting ? t.system.restarting : t.system.restartServices}
              </button>
            )}
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => void handleReindex()}
              disabled={indexing || !health}
            >
              <RefreshIcon size={14} />
              {indexing ? t.system.indexing : t.system.reindexVault}
            </button>
          </div>
        </div>

        {!restarting && healthError && <div className="notice notice-error">{healthError}</div>}
        {indexError && <div className="notice notice-error">{indexError}</div>}
        {indexNotice && (
          <div className={restarting ? "notice" : "notice notice-ok"}>{indexNotice}</div>
        )}

        <div className="kv-grid">
          <div className="kv-item">
            <span className="kv-label">{t.system.apiServer}</span>
            <div className="kv-value">
              <StatusBadge
                ok={Boolean(health)}
                okLabel={t.system.running}
                failLabel={t.system.offline}
              />
            </div>
          </div>
          <div className="kv-item">
            <span className="kv-label">SQLite WAL</span>
            <div className="kv-value">
              <StatusBadge
                ok={Boolean(health?.db_ready)}
                okLabel={t.system.ready}
                failLabel={t.system.notReady}
              />
            </div>
          </div>
          <div className="kv-item">
            <span className="kv-label">LanceDB (Vector)</span>
            <div className="kv-value">
              <StatusBadge
                ok={Boolean(health?.lancedb_ready)}
                okLabel={t.system.ready}
                failLabel={t.system.notReady}
              />
            </div>
          </div>
          <div className="kv-item">
            <span className="kv-label">{t.system.localAi}</span>
            <div className="kv-value">
              <StatusBadge
                ok={Boolean(health?.llm_ready || runtimeStatus?.llm_running)}
                okLabel={t.system.running}
                failLabel={
                  runtimeStatus && !runtimeStatus.llama_binary_found
                    ? t.system.binaryMissing
                    : t.system.notStarted
                }
              />
            </div>
          </div>
          {(tauriMode && runtimeStatus) || hw ? (
            <div className="kv-item">
              <span className="kv-label">{t.system.aiHardware}</span>
              <div className="kv-value">
                <StatusBadge
                  ok={Boolean(runtimeStatus?.gpu_detected || hw?.gpu_detected)}
                  okLabel={
                    runtimeStatus?.gpu_name || hw?.gpu_name
                      ? `GPU: ${runtimeStatus?.gpu_name || hw?.gpu_name}`
                      : "NVIDIA GPU"
                  }
                  failLabel={t.system.cpuMode}
                />
              </div>
            </div>
          ) : null}
        </div>

        {health && (
          <div className="diff-box mono">
            <div>
              <strong>Vault:</strong> {health.vault_root}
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
            {health.inbox_dir && (
              <div>
                <strong>Inbox:</strong> {health.inbox_dir}
              </div>
            )}
            <div>
              <strong>Vault Index:</strong> {health.document_count ?? 0} docs ·{" "}
              {health.chunk_count ?? 0} chunks
            </div>
            <div>
              <strong>{t.system.webSearchStatusLabel}</strong>{" "}
              {health.web_fetch_enabled ? t.system.webSearchOn : t.system.webSearchOff}
            </div>
          </div>
        )}
      </div>

      {/* Hardware-Aware Multi-Model Selector & Downloader (3B / 7B / 14B) */}
      <section className="card field-stack" aria-label={t.system.modelPickerTitle}>
        <div className="row-between" style={{ alignItems: "flex-start" }}>
          <div>
            <h2 className="card-title">{t.system.modelPickerTitle}</h2>
            <div className="card-muted" style={{ marginTop: 2 }}>
              {t.system.modelPickerSub}
            </div>
          </div>
          {hwSummary && (
            <div className="hardware-pill mono">
              <span className="hardware-pill-label">{t.system.detectedHardwareLabel}</span>{" "}
              <strong>{hwSummary}</strong>
            </div>
          )}
        </div>

        {modelCatalog && modelCatalog.models.length > 0 && (
          <div className="model-preset-grid">
            {modelCatalog.models.map((preset) => {
              const isDownloadingThis = downloadingModelId === preset.id;
              const isSwitchingThis = switchingModelId === preset.id;
              const tierLabel = locale === "vi" ? preset.tier_label_vi : preset.tier_label_en;
              const hwNote = locale === "vi" ? preset.hardware_note_vi : preset.hardware_note_en;

              return (
                <div
                  key={preset.id}
                  className={`model-preset-card ${preset.recommended ? "recommended" : ""} ${
                    preset.active ? "active" : ""
                  }`}
                >
                  <div className="model-preset-head">
                    <div>
                      <div className="model-preset-name">{preset.name}</div>
                      <div className="model-preset-sub mono">
                        {preset.quant} · ~{preset.size_gb.toFixed(1)} GB · {tierLabel}
                      </div>
                    </div>
                  </div>

                  <div className="model-preset-badges">
                    {preset.recommended && (
                      <span className="badge badge-topic">{t.system.recommendedBadge}</span>
                    )}
                    {preset.active && (
                      <span className="badge badge-grounded">{t.system.activeModelBadge}</span>
                    )}
                    {preset.installed && !preset.active && (
                      <span className="badge">{t.system.installedBadge}</span>
                    )}
                  </div>

                  <div className="model-preset-hw">{hwNote}</div>

                  <div className="model-preset-actions">
                    {preset.installed ? (
                      <button
                        type="button"
                        className={`btn btn-sm ${preset.active ? "btn-active" : "btn-primary"}`}
                        disabled={preset.active || restarting || downloading || isSwitchingThis}
                        onClick={() => void handleUseInstalledPreset(preset)}
                        style={{ width: "100%" }}
                      >
                        <CheckIcon size={14} />
                        {isSwitchingThis
                          ? t.system.switchingModelBtn
                          : preset.active
                            ? t.system.activeModelBadge
                            : t.system.useThisModelBtn}
                      </button>
                    ) : (
                      <div className="row-gap" style={{ width: "100%" }}>
                        <button
                          type="button"
                          className={`btn btn-sm ${preset.recommended ? "btn-primary" : ""}`}
                          disabled={!tauriMode || downloading || restarting}
                          title={!tauriMode ? t.system.tauriOnlyDownloadHint : undefined}
                          onClick={() => void handleDownloadPreset(preset)}
                          style={{ flex: "1 1 auto" }}
                        >
                          <DownloadIcon size={14} />
                          {isDownloadingThis
                            ? t.system.downloadingPresetBtn
                            : `${t.system.downloadPresetBtn} (~${preset.size_gb.toFixed(1)} GB)`}
                        </button>
                        {isDownloadingThis && (
                          <button
                            type="button"
                            className="btn btn-sm btn-danger"
                            onClick={() => void handleCancelDownload()}
                          >
                            {t.system.cancelDownload}
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}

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
            <div
              className="progress-track"
              role="progressbar"
              aria-valuenow={Math.round(downloadProgress.percent)}
              aria-valuemin={0}
              aria-valuemax={100}
            >
              <div
                className="progress-fill"
                style={{ width: `${Math.min(100, Math.max(0, downloadProgress.percent))}%` }}
              />
            </div>
          </div>
        )}

        {downloadError && <div className="notice notice-error">{downloadError}</div>}
      </section>

      {/* Configured Paths */}
      <form className="card field-stack" onSubmit={handleSaveSettings}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">{t.system.pathsTitle}</h2>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setDraft({ ...DEFAULT_LOCAL_SETTINGS })}
          >
            {t.system.restoreDefaults}
          </button>
        </div>

        <div className="field-row">
          <div className="field">
            <label htmlFor="sys-api">{t.system.apiEndpoint}</label>
            <input
              id="sys-api"
              className="input mono"
              value={draft.apiBase}
              onChange={(e) => setDraft({ ...draft, apiBase: e.target.value })}
            />
          </div>
          <div className="field">
            <label htmlFor="sys-llm">{t.system.llmEndpoint}</label>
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
            <label htmlFor="sys-vault">{t.system.vaultFolder}</label>
            <div className="input-inline-row">
              <input
                id="sys-vault"
                className="input"
                value={draft.vaultPath}
                onChange={(e) => setDraft({ ...draft, vaultPath: e.target.value })}
                placeholder="..."
              />
              <button
                type="button"
                className="btn btn-sm"
                disabled={!tauriMode}
                onClick={() => void handlePickVault()}
              >
                {t.system.chooseVault}
              </button>
            </div>
          </div>
          <div className="field">
            <label htmlFor="sys-db">{t.system.sqliteDb}</label>
            <div className="input-inline-row">
              <input
                id="sys-db"
                className="input"
                value={draft.dbPath}
                onChange={(e) => setDraft({ ...draft, dbPath: e.target.value })}
                placeholder="..."
              />
              <button
                type="button"
                className="btn btn-sm"
                disabled={!tauriMode}
                onClick={() => void handlePickDb()}
              >
                {t.system.chooseDb}
              </button>
            </div>
          </div>
        </div>

        <div className="field">
          <label htmlFor="sys-model">{t.system.modelFile}</label>
          <div className="input-inline-row">
            <input
              id="sys-model"
              className="input"
              value={draft.modelPath}
              onChange={(e) => setDraft({ ...draft, modelPath: e.target.value })}
              placeholder="..."
            />
            <button
              type="button"
              className="btn btn-sm"
              disabled={!tauriMode}
              onClick={() => void handlePickModel()}
            >
              {t.system.chooseModel}
            </button>
          </div>
        </div>

        <div className="notice" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <label
            className="checkbox-label"
            style={{ color: "var(--text-primary)", fontWeight: 600 }}
          >
            <input
              type="checkbox"
              checked={draft.allowWebFetch}
              onChange={(e) => setDraft({ ...draft, allowWebFetch: e.target.checked })}
            />
            {t.system.enableWebToggle}
          </label>
          <span className="card-muted">{t.system.enableWebHint}</span>
        </div>

        <div className="row-between">
          {savedNotice ? (
            <span style={{ color: "var(--badge-positive-text)", fontSize: 13 }}>
              {t.system.savedNotice}
            </span>
          ) : (
            <span className="card-muted">{t.system.localOnlyNotice}</span>
          )}
          <button type="submit" className="btn btn-primary btn-sm">
            {t.system.saveSettings}
          </button>
        </div>
      </form>

      {/* File Operations Audit & Undo History (Real GET /file-ops/history & POST /triage/undo) */}
      <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">{t.system.auditTitle}</h2>
          <span className="card-muted">
            {fileOps.length} {t.system.recentRecords}
          </span>
        </div>

        {fileOps.length === 0 ? (
          <div className="empty-state">{t.system.noFileOps}</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>{t.system.colType}</th>
                  <th>{t.system.colSrcDst}</th>
                  <th>Lean 4</th>
                  <th>{t.system.colStatus}</th>
                  <th>{t.system.colUndo}</th>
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
                            {undoingOpId === op.op_id ? t.system.undoingBtn : t.system.undoBtn}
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
          <h2 className="card-title">{t.system.sessionsTitle}</h2>
          <span className="card-muted">
            {sessions.length} {t.system.recentSessions}
          </span>
        </div>

        {sessions.length === 0 ? (
          <div className="empty-state">{t.system.noSessions}</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>{t.system.colTitle}</th>
                  <th>{t.system.colScope}</th>
                  <th>{t.system.colUpdated}</th>
                  <th>{t.system.colDetails}</th>
                </tr>
              </thead>
              <tbody>
                {sessions.map((sess) => (
                  <tr key={sess.session_id}>
                    <td>{sess.title}</td>
                    <td>
                      <span className="badge mono">
                        {sess.subject === "all" ? t.ask.allDocuments : sess.subject}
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
                        {selectedSessionId === sess.session_id
                          ? t.system.hideMessages
                          : t.system.viewMessages}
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
                    padding: "6px 0",
                    borderTop: "1px solid var(--border-hairline)",
                  }}
                >
                  <div className="row-between">
                    <strong className="mono">
                      #{msg.turn_index} · {msg.role}
                    </strong>
                    {msg.gate_verdict !== "NA" && <GroundingBadge status={msg.gate_verdict} />}
                  </div>
                  <div style={{ whiteSpace: "pre-wrap", marginTop: 4 }}>{msg.content}</div>
                </div>
              ))
            )}
          </div>
        )}
      </div>

      {/* Latest Behavioral Eval Summary */}
      {latestEval && (
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h2 className="card-title">Behavioral Eval Summary (SQLite)</h2>
            <span className="mono card-muted">{latestEval.run_id}</span>
          </div>
          <div className="kv-grid">
            <div className="kv-item">
              <span className="kv-label">Citation Rate</span>
              <span className="kv-value mono">{(latestEval.citation_rate * 100).toFixed(1)}%</span>
            </div>
            <div className="kv-item">
              <span className="kv-label">Search Before Answer</span>
              <span className="kv-value mono">
                {(latestEval.search_before_answer_rate * 100).toFixed(1)}%
              </span>
            </div>
            <div className="kv-item">
              <span className="kv-label">Refusal Accuracy</span>
              <span className="kv-value mono">
                {(latestEval.refusal_accuracy * 100).toFixed(1)}%
              </span>
            </div>
            <div className="kv-item">
              <span className="kv-label">False Pass Count</span>
              <span className="kv-value mono">{latestEval.false_pass_count}</span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
