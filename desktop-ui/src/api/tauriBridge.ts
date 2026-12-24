/**
 * Typed Tauri v2 IPC & native dialog bridge for ScholarDesk.
 *
 * Safely detects Tauri runtime (`window.__TAURI_INTERNALS__`) so the frontend
 * continues working in standalone browser dev mode while unlocking native
 * Windows file/folder pickers, GPU status, background process lifecycle, and
 * Rust-side optional GGUF model downloads inside the desktop installer.
 */

import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";

export interface TauriAppConfig {
  vault_path: string;
  db_path: string;
  model_path: string;
  inbox_path: string;
  allow_web_fetch: boolean;
  config_version?: number;
  api_port: number;
  llm_port: number;
}

export interface SavedWebNoteResult {
  filename: string;
  saved_path: string;
  inbox_dir: string;
}

export interface IngestSummary {
  added: number;
  skipped_duplicate: number;
  skipped_unsupported: number;
  errors: string[];
  added_files: string[];
}

export interface InboxFileEntry {
  name: string;
  path: string;
  size_bytes: number;
}

export interface InboxFilesListing {
  total_count: number;
  pruned_dirs_count: number;
  files: InboxFileEntry[];
}

export type WebviewDragDropEvent =
  | { type: "enter"; paths: string[] }
  | { type: "over" }
  | { type: "drop"; paths: string[] }
  | { type: "leave" };

export interface RuntimeStatus {
  backend_running: boolean;
  llm_running: boolean;
  llama_binary_found: boolean;
  gpu_detected: boolean;
  gpu_name: string | null;
  api_base_url: string;
  llm_base_url: string;
  default_models_dir: string;
  allow_web_fetch?: boolean;
}

export interface ModelDownloadProgress {
  model_id?: string;
  downloaded_bytes: number;
  total_bytes: number | null;
  percent: number;
  status: "starting" | "downloading" | "completed" | "cancelled" | string;
  message: string;
  file_path: string | null;
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function extractLoopbackPort(url: string, fallback: number): number {
  try {
    const parsed = new URL(url.trim());
    const portNum = Number(parsed.port);
    if (Number.isInteger(portNum) && portNum >= 1 && portNum <= 65535) {
      return portNum;
    }
  } catch {
    // Ignore parse error and fall back to default port.
  }
  return fallback;
}

export function formatBytesMB(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 MB";
  }
  const mb = bytes / (1024 * 1024);
  if (mb >= 1024) {
    return `${(mb / 1024).toFixed(2)} GB`;
  }
  return `${mb.toFixed(1)} MB`;
}

export async function getAppConfig(): Promise<TauriAppConfig> {
  return invoke<TauriAppConfig>("get_app_config");
}

export async function saveAppConfig(config: TauriAppConfig): Promise<TauriAppConfig> {
  return invoke<TauriAppConfig>("save_app_config", { config });
}

export async function getRuntimeStatus(): Promise<RuntimeStatus> {
  return invoke<RuntimeStatus>("get_runtime_status");
}

export async function startOrRestartServices(
  config?: TauriAppConfig
): Promise<RuntimeStatus> {
  return invoke<RuntimeStatus>("start_or_restart_services", {
    config: config ?? null,
  });
}

export async function downloadQwenModel(
  destDir?: string,
  modelId?: string
): Promise<string> {
  return invoke<string>("download_qwen_model", {
    destDir: destDir && destDir.trim() ? destDir.trim() : null,
    modelId: modelId && modelId.trim() ? modelId.trim() : null,
  });
}

export async function cancelModelDownload(): Promise<void> {
  return invoke<void>("cancel_model_download");
}

export async function onModelDownloadProgress(
  handler: (progress: ModelDownloadProgress) => void
): Promise<UnlistenFn> {
  return listen<ModelDownloadProgress>("model-download-progress", (event) => {
    handler(event.payload);
  });
}

export async function pickVaultDirectory(defaultPath?: string): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const selected = await open({
    directory: true,
    multiple: false,
    title: "Chọn thư mục Vault",
    defaultPath: defaultPath && defaultPath.trim() ? defaultPath.trim() : undefined,
  });
  return typeof selected === "string" ? selected : null;
}

export async function pickSqliteDbFile(defaultPath?: string): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const selected = await open({
    directory: false,
    multiple: false,
    title: "Chọn tệp SQLite DB",
    filters: [{ name: "SQLite Database", extensions: ["db", "sqlite", "sqlite3"] }],
    defaultPath: defaultPath && defaultPath.trim() ? defaultPath.trim() : undefined,
  });
  return typeof selected === "string" ? selected : null;
}

export async function pickGgufModelFile(defaultPath?: string): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const selected = await open({
    directory: false,
    multiple: false,
    title: "Chọn tệp Model .gguf",
    filters: [{ name: "GGUF Model", extensions: ["gguf"] }],
    defaultPath: defaultPath && defaultPath.trim() ? defaultPath.trim() : undefined,
  });
  return typeof selected === "string" ? selected : null;
}

export async function pickStudyFiles(): Promise<string[]> {
  if (!isTauriRuntime()) {
    return [];
  }
  const selected = await open({
    directory: false,
    multiple: true,
    title: "Chọn tài liệu để thêm vào Inbox",
    filters: [
      {
        name: "Tài liệu học tập",
        extensions: [
          "pdf",
          "doc",
          "docx",
          "ppt",
          "pptx",
          "txt",
          "md",
          "csv",
          "xlsx",
          "ipynb",
          "py",
          "c",
          "cpp",
          "java",
          "rs",
          "ts",
          "js",
          "html",
          "json",
        ],
      },
    ],
  });
  if (Array.isArray(selected)) {
    return selected.filter((item): item is string => typeof item === "string");
  }
  return typeof selected === "string" ? [selected] : [];
}

export async function pickStudyFolders(): Promise<string[]> {
  if (!isTauriRuntime()) {
    return [];
  }
  const selected = await open({
    directory: true,
    multiple: true,
    title: "Chọn thư mục tài liệu để thêm vào Inbox",
  });
  if (Array.isArray(selected)) {
    return selected.filter((item): item is string => typeof item === "string");
  }
  return typeof selected === "string" ? [selected] : [];
}

export async function pickInboxDirectory(defaultPath?: string): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const selected = await open({
    directory: true,
    multiple: false,
    title: "Chọn thư mục Inbox",
    defaultPath: defaultPath && defaultPath.trim() ? defaultPath.trim() : undefined,
  });
  return typeof selected === "string" ? selected : null;
}

export async function ingestToInbox(paths: string[], inboxDir: string): Promise<IngestSummary> {
  return invoke<IngestSummary>("ingest_to_inbox", {
    paths,
    inboxDir,
  });
}

export async function listInboxFiles(inboxDir: string): Promise<InboxFilesListing> {
  return invoke<InboxFilesListing>("list_inbox_files", {
    inboxDir,
  });
}

export async function saveWebNoteToInbox(
  inboxDir: string,
  title: string,
  content: string
): Promise<SavedWebNoteResult> {
  return invoke<SavedWebNoteResult>("save_web_note_to_inbox", {
    inboxDir,
    title,
    content,
  });
}

export async function openVaultFile(relPath: string): Promise<void> {
  return invoke<void>("open_vault_file", {
    relPath,
  });
}

export async function onWebviewDragDrop(
  handler: (event: WebviewDragDropEvent) => void
): Promise<UnlistenFn> {
  return getCurrentWebview().onDragDropEvent((event) => {
    const payload = event.payload;
    if (payload.type === "enter") {
      handler({ type: "enter", paths: payload.paths });
    } else if (payload.type === "over") {
      handler({ type: "over" });
    } else if (payload.type === "drop") {
      handler({ type: "drop", paths: payload.paths });
    } else {
      handler({ type: "leave" });
    }
  });
}
