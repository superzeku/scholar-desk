import { useEffect, useState } from "react";
import { ApiClientError, getHealth } from "./api/client";
import {
  extractLoopbackPort,
  getAppConfig,
  getRuntimeStatus,
  isTauriRuntime,
  saveAppConfig,
  type TauriAppConfig,
} from "./api/tauriBridge";
import type { HealthResponse } from "./api/types";
import {
  FolderSyncIcon,
  MessageSquareIcon,
  SearchIcon,
  SettingsIcon,
} from "./components/Icons";
import { AskSessionProvider } from "./context/AskSessionContext";
import {
  isOnboardingCompleted,
  loadLocalSettings,
  saveLocalSettings,
  setOnboardingCompleted,
  type LocalSettings,
} from "./utils/storage";
import { AskView } from "./views/AskView";
import { OnboardingView } from "./views/OnboardingView";
import { OrganizeView } from "./views/OrganizeView";
import { SearchView } from "./views/SearchView";
import { SystemView } from "./views/SystemView";

type ActiveTab = "ask" | "search" | "organize" | "system";

export function App() {
  const [settings, setSettings] = useState<LocalSettings>(() => loadLocalSettings());
  const [showOnboarding, setShowOnboarding] = useState<boolean>(() => !isOnboardingCompleted());
  const [activeTab, setActiveTab] = useState<ActiveTab>("ask");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [vaultVersion, setVaultVersion] = useState(0);

  const handleVaultChanged = () => {
    setVaultVersion((v) => v + 1);
  };

  useEffect(() => {
    if (!isTauriRuntime()) {
      return;
    }
    let active = true;
    void Promise.all([getAppConfig(), getRuntimeStatus()])
      .then(([cfg, status]) => {
        if (!active) {
          return;
        }
        setSettings((prev) => {
          const merged: LocalSettings = {
            ...prev,
            apiBase: status.api_base_url || prev.apiBase,
            llmUrl: status.llm_base_url || prev.llmUrl,
            vaultPath: cfg.vault_path || prev.vaultPath,
            dbPath: cfg.db_path || prev.dbPath,
            modelPath: cfg.model_path || prev.modelPath,
            inboxPath: typeof cfg.inbox_path === "string" ? cfg.inbox_path : prev.inboxPath,
            allowWebFetch: Boolean(cfg.allow_web_fetch),
          };
          saveLocalSettings(merged);
          return merged;
        });
      })
      .catch(() => {
        // Keep local settings fallback if Tauri IPC is unavailable.
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void getHealth(settings.apiBase, controller.signal)
      .then((res) => setHealth(res))
      .catch((err: unknown) => {
        if (err instanceof ApiClientError && err.isAborted) {
          return;
        }
        setHealth(null);
      });
    return () => controller.abort();
  }, [settings.apiBase, activeTab, showOnboarding, vaultVersion]);

  const handleUpdateSettings = (next: LocalSettings) => {
    setSettings(next);
    saveLocalSettings(next);
    if (isTauriRuntime()) {
      const tauriCfg: TauriAppConfig = {
        vault_path: next.vaultPath,
        db_path: next.dbPath,
        model_path: next.modelPath,
        inbox_path: next.inboxPath,
        allow_web_fetch: next.allowWebFetch,
        api_port: extractLoopbackPort(next.apiBase, 8765),
        llm_port: extractLoopbackPort(next.llmUrl, 8080),
      };
      void saveAppConfig(tauriCfg).catch(() => {
        // Ignore persistence errors here; explicit save/restart surfaces them in UI.
      });
    }
  };

  const handleCompleteOnboarding = () => {
    setOnboardingCompleted(true);
    setShowOnboarding(false);
  };

  if (showOnboarding) {
    return (
      <OnboardingView
        settings={settings}
        onUpdateSettings={handleUpdateSettings}
        onComplete={handleCompleteOnboarding}
      />
    );
  }

  const statusClass = !health
    ? "offline"
    : health.status === "ok"
      ? "online"
      : "degraded";
  const statusLabel = !health
    ? "Backend ngoại tuyến"
    : health.indexing
      ? "Đang lập chỉ mục..."
      : health.status === "ok"
        ? "Cục bộ sẵn sàng"
        : "Cần kiểm tra Vault/DB";

  const effectiveVaultRoot = settings.vaultPath.trim() || health?.vault_root || "";
  const effectiveInboxDir =
    settings.inboxPath.trim() ||
    health?.inbox_dir ||
    (effectiveVaultRoot
      ? `${effectiveVaultRoot.replace(/[\\/]+$/, "")}${effectiveVaultRoot.includes("\\") ? "\\" : "/"}inbox`
      : "");
  const webFetchEnabled = health?.web_fetch_enabled ?? settings.allowWebFetch;

  return (
    <AskSessionProvider
      apiBase={settings.apiBase}
      llmUrl={settings.llmUrl}
      inboxDir={effectiveInboxDir}
      webFetchEnabled={webFetchEnabled}
      vaultVersion={vaultVersion}
    >
      <div className="app-shell">
        <aside className="sidebar" aria-label="Điều hướng chính">
          <div className="sidebar-top">
            <div className="brand">
              <div className="brand-title">
                <span className="brand-mark">S</span>
                <span>ScholarDesk</span>
              </div>
              <div className="brand-sub">100% Ngoại tuyến · Trợ lý Học tập</div>
            </div>

            <nav className="nav-list">
              <button
                type="button"
                className={`nav-item ${activeTab === "ask" ? "active" : ""}`}
                onClick={() => setActiveTab("ask")}
              >
                <MessageSquareIcon size={16} />
                <span>Hỏi đáp AI</span>
              </button>
              <button
                type="button"
                className={`nav-item ${activeTab === "search" ? "active" : ""}`}
                onClick={() => setActiveTab("search")}
              >
                <SearchIcon size={16} />
                <span>Tìm kiếm</span>
              </button>
              <button
                type="button"
                className={`nav-item ${activeTab === "organize" ? "active" : ""}`}
                onClick={() => setActiveTab("organize")}
              >
                <FolderSyncIcon size={16} />
                <span>Sắp xếp file</span>
              </button>
              <button
                type="button"
                className={`nav-item ${activeTab === "system" ? "active" : ""}`}
                onClick={() => setActiveTab("system")}
              >
                <SettingsIcon size={16} />
                <span>Hệ thống</span>
              </button>
            </nav>
          </div>

          <div className="sidebar-footer">
            <div className="status-pill" title={`API: ${settings.apiBase}`}>
              <span className={`status-dot ${statusClass}`} />
              <span>{statusLabel}</span>
            </div>
          </div>
        </aside>

        <main className="workspace">
          {activeTab === "ask" && <AskView />}
          {activeTab === "search" && <SearchView apiBase={settings.apiBase} />}
          {activeTab === "organize" && (
            <OrganizeView
              apiBase={settings.apiBase}
              llmUrl={settings.llmUrl}
              settings={settings}
              healthVaultRoot={health?.vault_root ?? ""}
              healthDocumentCount={health?.document_count ?? null}
              healthChunkCount={health?.chunk_count ?? null}
              onUpdateSettings={handleUpdateSettings}
              onVaultChanged={handleVaultChanged}
            />
          )}
          {activeTab === "system" && (
            <SystemView
              settings={settings}
              onUpdateSettings={handleUpdateSettings}
              onReopenOnboarding={() => setShowOnboarding(true)}
              onVaultChanged={handleVaultChanged}
            />
          )}
        </main>
      </div>
    </AskSessionProvider>
  );
}

export default App;
