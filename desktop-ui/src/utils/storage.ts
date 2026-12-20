/**
 * Local-only persistence for desktop UI preferences and Stage 4 Tauri path hooks.
 */

import { DEFAULT_API_BASE } from "../api/client";

export interface LocalSettings {
  apiBase: string;
  vaultPath: string;
  dbPath: string;
  modelPath: string;
  inboxPath: string;
  llmUrl: string;
  allowWebFetch: boolean;
  settingsVersion?: number;
}

const CURRENT_SETTINGS_VERSION = 2;

const SETTINGS_KEY = "scholardesk.desktop.settings.v1";
const ONBOARDING_DONE_KEY = "scholardesk.desktop.onboarding_done.v1";
const LAST_SESSION_ID_KEY = "scholardesk.desktop.last_session_id.v1";
const ACTIVE_ASK_JOB_KEY = "scholardesk.desktop.active_ask_job.v1";
const ASK_TURNS_CACHE_KEY = "scholardesk.desktop.ask_turns.v1";
const QA_MODE_KEY = "scholardesk.desktop.qa_mode.v1";

export interface PersistedAskJob {
  jobId: string;
  turnId: string;
  question: string;
  subjectLabel: string;
  mode: "strict" | "hybrid";
  startedAtMs: number;
  saveSession: boolean;
}

export const DEFAULT_LOCAL_SETTINGS: LocalSettings = {
  apiBase: DEFAULT_API_BASE,
  vaultPath: "",
  dbPath: "",
  modelPath: "",
  inboxPath: "",
  llmUrl: "http://127.0.0.1:8080",
  allowWebFetch: true,
  settingsVersion: CURRENT_SETTINGS_VERSION,
};

export function loadLocalSettings(): LocalSettings {
  try {
    const raw = window.localStorage.getItem(SETTINGS_KEY);
    if (!raw) {
      return { ...DEFAULT_LOCAL_SETTINGS };
    }
    const parsed = JSON.parse(raw) as Partial<LocalSettings>;
    const savedVersion =
      typeof parsed.settingsVersion === "number" ? parsed.settingsVersion : 1;
    // Upgrade legacy saved allowWebFetch=false from v1 so Hybrid Web Search works out of the box.
    const effectiveAllowWeb =
      savedVersion < CURRENT_SETTINGS_VERSION
        ? true
        : typeof parsed.allowWebFetch === "boolean"
          ? parsed.allowWebFetch
          : DEFAULT_LOCAL_SETTINGS.allowWebFetch;
    return {
      apiBase: typeof parsed.apiBase === "string" && parsed.apiBase.trim()
        ? parsed.apiBase.trim()
        : DEFAULT_LOCAL_SETTINGS.apiBase,
      vaultPath: typeof parsed.vaultPath === "string" ? parsed.vaultPath : "",
      dbPath: typeof parsed.dbPath === "string" ? parsed.dbPath : "",
      modelPath: typeof parsed.modelPath === "string" ? parsed.modelPath : "",
      inboxPath: typeof parsed.inboxPath === "string" ? parsed.inboxPath : "",
      llmUrl: typeof parsed.llmUrl === "string" && parsed.llmUrl.trim()
        ? parsed.llmUrl.trim()
        : DEFAULT_LOCAL_SETTINGS.llmUrl,
      allowWebFetch: effectiveAllowWeb,
      settingsVersion: CURRENT_SETTINGS_VERSION,
    };
  } catch {
    return { ...DEFAULT_LOCAL_SETTINGS };
  }
}

export function saveLocalSettings(settings: LocalSettings): void {
  try {
    window.localStorage.setItem(
      SETTINGS_KEY,
      JSON.stringify({ ...settings, settingsVersion: CURRENT_SETTINGS_VERSION })
    );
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

export function loadLastSessionId(): string | null {
  try {
    const raw = window.localStorage.getItem(LAST_SESSION_ID_KEY);
    return raw && raw.trim() ? raw.trim() : null;
  } catch {
    return null;
  }
}

export function saveLastSessionId(sessionId: string | null): void {
  try {
    if (sessionId && sessionId.trim()) {
      window.localStorage.setItem(LAST_SESSION_ID_KEY, sessionId.trim());
    } else {
      window.localStorage.removeItem(LAST_SESSION_ID_KEY);
    }
  } catch {
    // Ignore storage quota errors in restricted webviews.
  }
}

export function loadSavedQaMode(): "strict" | "hybrid" {
  try {
    const raw = window.localStorage.getItem(QA_MODE_KEY);
    return raw === "strict" ? "strict" : "hybrid";
  } catch {
    return "hybrid";
  }
}

export function saveQaMode(mode: "strict" | "hybrid"): void {
  try {
    window.localStorage.setItem(QA_MODE_KEY, mode);
  } catch {
    // Ignore storage quota errors in restricted webviews.
  }
}

export function loadActiveAskJob(): PersistedAskJob | null {
  try {
    const raw = window.localStorage.getItem(ACTIVE_ASK_JOB_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw) as Partial<PersistedAskJob>;
    if (
      typeof parsed.jobId !== "string" ||
      !parsed.jobId.trim() ||
      typeof parsed.turnId !== "string" ||
      typeof parsed.question !== "string"
    ) {
      return null;
    }
    return {
      jobId: parsed.jobId.trim(),
      turnId: parsed.turnId,
      question: parsed.question,
      subjectLabel: typeof parsed.subjectLabel === "string" ? parsed.subjectLabel : "Tất cả tài liệu",
      mode: parsed.mode === "strict" ? "strict" : "hybrid",
      startedAtMs: typeof parsed.startedAtMs === "number" ? parsed.startedAtMs : Date.now(),
      saveSession: Boolean(parsed.saveSession),
    };
  } catch {
    return null;
  }
}

export function saveActiveAskJob(job: PersistedAskJob | null): void {
  try {
    if (job) {
      window.localStorage.setItem(ACTIVE_ASK_JOB_KEY, JSON.stringify(job));
    } else {
      window.localStorage.removeItem(ACTIVE_ASK_JOB_KEY);
    }
  } catch {
    // Ignore storage quota errors in restricted webviews.
  }
}

export function loadPersistedAskTurns<T>(): T[] {
  try {
    const raw = window.localStorage.getItem(ASK_TURNS_CACHE_KEY);
    if (!raw) {
      return [];
    }
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed as T[]) : [];
  } catch {
    return [];
  }
}

export function savePersistedAskTurns<T>(turns: T[]): void {
  try {
    const capped = turns.slice(0, 25);
    window.localStorage.setItem(ASK_TURNS_CACHE_KEY, JSON.stringify(capped));
  } catch {
    // Ignore storage quota errors in restricted webviews.
  }
}
