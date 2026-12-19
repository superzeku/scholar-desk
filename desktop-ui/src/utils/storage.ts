/**
 * Local-only persistence for desktop UI preferences and Stage 4 Tauri path hooks.
 */

import { DEFAULT_API_BASE } from "../api/client";

export interface LocalSettings {
  apiBase: string;
  vaultPath: string;
  dbPath: string;
  modelPath: string;
  llmUrl: string;
}

const SETTINGS_KEY = "scholardesk.desktop.settings.v1";
const ONBOARDING_DONE_KEY = "scholardesk.desktop.onboarding_done.v1";

export const DEFAULT_LOCAL_SETTINGS: LocalSettings = {
  apiBase: DEFAULT_API_BASE,
  vaultPath: "",
  dbPath: "",
  modelPath: "",
  llmUrl: "http://127.0.0.1:8080",
};

export function loadLocalSettings(): LocalSettings {
  try {
    const raw = window.localStorage.getItem(SETTINGS_KEY);
    if (!raw) {
      return { ...DEFAULT_LOCAL_SETTINGS };
    }
    const parsed = JSON.parse(raw) as Partial<LocalSettings>;
    return {
      apiBase: typeof parsed.apiBase === "string" && parsed.apiBase.trim()
        ? parsed.apiBase.trim()
        : DEFAULT_LOCAL_SETTINGS.apiBase,
      vaultPath: typeof parsed.vaultPath === "string" ? parsed.vaultPath : "",
      dbPath: typeof parsed.dbPath === "string" ? parsed.dbPath : "",
      modelPath: typeof parsed.modelPath === "string" ? parsed.modelPath : "",
      llmUrl: typeof parsed.llmUrl === "string" && parsed.llmUrl.trim()
        ? parsed.llmUrl.trim()
        : DEFAULT_LOCAL_SETTINGS.llmUrl,
    };
  } catch {
    return { ...DEFAULT_LOCAL_SETTINGS };
  }
}

export function saveLocalSettings(settings: LocalSettings): void {
  try {
    window.localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // Ignore storage quota errors in restricted webviews.
  }
}

export function isOnboardingCompleted(): boolean {
  try {
    return window.localStorage.getItem(ONBOARDING_DONE_KEY) === "true";
  } catch {
    return false;
  }
}

export function setOnboardingCompleted(done: boolean): void {
  try {
    window.localStorage.setItem(ONBOARDING_DONE_KEY, done ? "true" : "false");
  } catch {
    // Ignore storage quota errors in restricted webviews.
  }
}
