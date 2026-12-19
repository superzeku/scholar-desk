import { useEffect, useState } from "react";
import { getHealth } from "./api/client";
import type { HealthResponse } from "./api/types";
import {
  FolderSyncIcon,
  MessageSquareIcon,
  SearchIcon,
  SettingsIcon,
} from "./components/Icons";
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

  useEffect(() => {
    const controller = new AbortController();
    void getHealth(settings.apiBase, controller.signal)
      .then((res) => setHealth(res))
      .catch(() => setHealth(null));
    return () => controller.abort();
  }, [settings.apiBase, activeTab, showOnboarding]);

  const handleUpdateSettings = (next: LocalSettings) => {
    setSettings(next);
    saveLocalSettings(next);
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
    : health.status === "ok"
      ? "Cục bộ sẵn sàng"
      : "Cần kiểm tra Vault/DB";

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Điều hướng chính">
        <div>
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
        {activeTab === "ask" && <AskView apiBase={settings.apiBase} llmUrl={settings.llmUrl} />}
        {activeTab === "search" && <SearchView apiBase={settings.apiBase} />}
        {activeTab === "organize" && (
          <OrganizeView apiBase={settings.apiBase} llmUrl={settings.llmUrl} />
        )}
        {activeTab === "system" && (
          <SystemView
            settings={settings}
            onUpdateSettings={handleUpdateSettings}
            onReopenOnboarding={() => setShowOnboarding(true)}
          />
        )}
      </main>
    </div>
  );
}

export default App;
