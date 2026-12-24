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
  BrandLogoMark,
  FolderSyncIcon,
  MessageSquareIcon,
  SearchIcon,
  SettingsIcon,
} from "./components/Icons";
import { AskSessionProvider } from "./context/AskSessionContext";
import { useI18n } from "./i18n/I18nContext";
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

const ACTIVE_TAB_STORAGE_KEY = "scholardesk.active_tab";
const VALID_ACTIVE_TABS: readonly ActiveTab[] = ["ask", "search", "organize", "system"];

function parseActiveTab(raw: string | null | undefined): ActiveTab | null {
  if (!raw) {
    return null;
  }
  const normalized = raw.replace(/^#\/?/, "").trim().toLowerCase();
  return (VALID_ACTIVE_TABS as readonly string[]).includes(normalized)
    ? (normalized as ActiveTab)
    : null;
}

function resolveInitialActiveTab(): ActiveTab {
  if (typeof window !== "undefined") {
    const fromHash = parseActiveTab(window.location.hash);
    if (fromHash) {
      return fromHash;
    }
    try {
      const fromStorage = parseActiveTab(window.localStorage.getItem(ACTIVE_TAB_STORAGE_KEY));
      if (fromStorage) {
        return fromStorage;
      }
    } catch {
      // Ignore storage access errors in restricted contexts.
    }
  }
  return "ask";
}

export function App() {
  const { locale, setLocale, t } = useI18n();
  const [settings, setSettings] = useState<LocalSettings>(() => loadLocalSettings());
  const [showOnboarding, setShowOnboarding] = useState<boolean>(() => !isOnboardingCompleted());
  const [activeTab, setActiveTab] = useState<ActiveTab>(() => resolveInitialActiveTab());
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [vaultVersion, setVaultVersion] = useState(0);

  useEffect(() => {
    try {
      window.localStorage.setItem(ACTIVE_TAB_STORAGE_KEY, activeTab);
    } catch {
      // Ignore storage write errors.
    }
    const targetHash = `#${activeTab}`;
    if (window.location.hash !== targetHash) {
      try {
        window.history.replaceState(null, "", targetHash);
      } catch {
        window.location.hash = targetHash;
      }
    }
  }, [activeTab]);

  useEffect(() => {
    const handleHashChange = () => {
      const parsed = parseActiveTab(window.location.hash);
      if (parsed) {
        setActiveTab(parsed);
      }
    };
    window.addEventListener("hashchange", handleHashChange);
    return () => window.removeEventListener("hashchange", handleHashChange);
  }, []);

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
        config_version: 2,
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
    ? t.app.statusOffline
    : health.indexing
      ? t.app.statusIndexing
      : health.status === "ok"
        ? t.app.statusReady
        : t.app.statusCheckFolders;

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
        <aside className="sidebar" aria-label={t.app.navLabel}>
          <div className="sidebar-top">
            <div className="brand">
              <div className="brand-title">
                <span className="brand-mark">
                  <BrandLogoMark size={28} />
                </span>
                <span>ScholarDesk</span>
              </div>
              <div className="brand-sub">{t.app.brandSub}</div>
            </div>

            <nav className="nav-list">
              <button
                type="button"
                className={`nav-item ${activeTab === "ask" ? "active" : ""}`}
                onClick={() => setActiveTab("ask")}
              >
                <MessageSquareIcon size={16} />
                <span>{t.app.navAsk}</span>
              </button>
              <button
                type="button"
                className={`nav-item ${activeTab === "search" ? "active" : ""}`}
                onClick={() => setActiveTab("search")}
              >
                <SearchIcon size={16} />
                <span>{t.app.navSearch}</span>
              </button>
              <button
                type="button"
                className={`nav-item ${activeTab === "organize" ? "active" : ""}`}
                onClick={() => setActiveTab("organize")}
              >
                <FolderSyncIcon size={16} />
                <span>{t.app.navOrganize}</span>
              </button>
              <button
                type="button"
                className={`nav-item ${activeTab === "system" ? "active" : ""}`}
                onClick={() => setActiveTab("system")}
              >
                <SettingsIcon size={16} />
                <span>{t.app.navSystem}</span>
              </button>
            </nav>
          </div>

          <div className="sidebar-footer">
            <div className="lang-switcher" role="group" aria-label={t.app.languageLabel}>
              <button
                type="button"
                className={`lang-btn ${locale === "en" ? "active" : ""}`}
                onClick={() => setLocale("en")}
                aria-pressed={locale === "en"}
              >
                EN
              </button>
              <span className="lang-sep" aria-hidden="true">
                |
              </span>
              <button
                type="button"
                className={`lang-btn ${locale === "vi" ? "active" : ""}`}
                onClick={() => setLocale("vi")}
                aria-pressed={locale === "vi"}
              >
                VI
              </button>
            </div>
            <div className="status-pill" title={`API: ${settings.apiBase}`}>
              <span className={`status-dot ${statusClass}`} />
              <span>{statusLabel}</span>
            </div>
          </div>
        </aside>

        <main className={`workspace ${activeTab === "ask" ? "workspace-chat" : ""}`}>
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
