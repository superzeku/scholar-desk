import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { en, type Translations } from "./en";
import { vi } from "./vi";

export type Locale = "en" | "vi";

const LOCALE_STORAGE_KEY = "scholardesk.desktop.locale.v1";

function detectInitialLocale(): Locale {
  if (typeof window !== "undefined") {
    try {
      const params = new URLSearchParams(window.location.search);
      const queryLang = params.get("lang")?.trim().toLowerCase();
      if (queryLang === "en" || queryLang === "vi") {
        return queryLang;
      }
      const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
      if (saved === "en" || saved === "vi") {
        return saved;
      }
    } catch {
      // Ignore storage errors in restricted webviews.
    }
    const navLang = (window.navigator?.language ?? "").toLowerCase();
    if (navLang.startsWith("vi")) {
      return "vi";
    }
  }
  return "en";
}

interface I18nContextValue {
  locale: Locale;
  setLocale: (next: Locale) => void;
  t: Translations;
}

const I18nContext = createContext<I18nContextValue | null>(null);

const DICTIONARIES: Record<Locale, Translations> = { en, vi };

export function I18nProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(() => detectInitialLocale());

  const setLocale = useCallback((next: Locale) => {
    setLocaleState(next);
    try {
      window.localStorage.setItem(LOCALE_STORAGE_KEY, next);
    } catch {
      // Ignore storage errors.
    }
  }, []);

  const t = DICTIONARIES[locale];

  useEffect(() => {
    if (typeof document !== "undefined") {
      document.documentElement.lang = locale;
      document.title = t.app.title;
    }
  }, [locale, t.app.title]);

  return (
    <I18nContext.Provider value={{ locale, setLocale, t }}>
      {children}
    </I18nContext.Provider>
  );
}

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (!ctx) {
    throw new Error("useI18n must be used inside <I18nProvider>.");
  }
  return ctx;
}
