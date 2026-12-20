mod config;
mod downloader;
mod inbox_ingest;
mod process_manager;

use config::{load_or_create_config, resolve_app_data_dir, save_config_to_disk, AppConfig};
use downloader::download_qwen_model_impl;
use inbox_ingest::{
    ingest_to_inbox_sync, list_inbox_files_sync, save_web_note_to_inbox_sync, InboxFilesListing,
    IngestSummary, SavedWebNoteResult,
};
use process_manager::{resolve_bundle_root, ProcessManager, RuntimeStatus};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Manager, RunEvent, State, WindowEvent};

struct AppState {
    manager: Mutex<ProcessManager>,
    download_cancel: Arc<AtomicBool>,
    download_active: Arc<AtomicBool>,
}

#[tauri::command]
fn get_app_config(state: State<'_, AppState>) -> Result<AppConfig, String> {
    let guard = state
        .manager
        .lock()
        .map_err(|_| "Failed to lock process manager.".to_string())?;
    Ok(guard.config())
}

#[tauri::command]
fn save_app_config(
    app: AppHandle,
    state: State<'_, AppState>,
    config: AppConfig,
) -> Result<AppConfig, String> {
    let saved = save_config_to_disk(&app, &config)?;
    let mut guard = state
        .manager
        .lock()
        .map_err(|_| "Failed to lock process manager.".to_string())?;
    guard.set_config(saved.clone());
    Ok(saved)
}

#[tauri::command]
fn get_runtime_status(state: State<'_, AppState>) -> Result<RuntimeStatus, String> {
    let mut guard = state
        .manager
        .lock()
        .map_err(|_| "Failed to lock process manager.".to_string())?;
    Ok(guard.status())
}

#[tauri::command]
fn start_or_restart_services(
    app: AppHandle,
    state: State<'_, AppState>,
    config: Option<AppConfig>,
) -> Result<RuntimeStatus, String> {
    let updated_cfg = if let Some(cfg) = config {
        Some(save_config_to_disk(&app, &cfg)?)
    } else {
        None
    };

    let mut guard = state
        .manager
        .lock()
        .map_err(|_| "Failed to lock process manager.".to_string())?;
    if let Some(cfg) = updated_cfg {
        guard.set_config(cfg);
    }
    guard.start_or_restart()
}

#[tauri::command]
async fn download_qwen_model(
    app: AppHandle,
    state: State<'_, AppState>,
    dest_dir: Option<String>,
) -> Result<String, String> {
    if state
        .download_active
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("Đang có một tiến trình tải mô hình chạy ngầm.".to_string());
    }

    let target_dir = match dest_dir {
        Some(raw) if !raw.trim().is_empty() => PathBuf::from(raw.trim()),
        _ => resolve_app_data_dir(&app).join("models"),
    };

    let cancel_flag = Arc::clone(&state.download_cancel);
    let active_flag = Arc::clone(&state.download_active);
    let result = download_qwen_model_impl(app, target_dir, cancel_flag).await;
    active_flag.store(false, Ordering::SeqCst);
    result
}

#[tauri::command]
fn cancel_model_download(state: State<'_, AppState>) -> Result<(), String> {
    state.download_cancel.store(true, Ordering::SeqCst);
    Ok(())
}

#[tauri::command]
async fn ingest_to_inbox(paths: Vec<String>, inbox_dir: String) -> Result<IngestSummary, String> {
    tokio::task::spawn_blocking(move || ingest_to_inbox_sync(paths, inbox_dir))
        .await
        .map_err(|e| format!("Lỗi tác vụ nhập tệp vào Inbox: {e}"))?
}

#[tauri::command]
async fn list_inbox_files(inbox_dir: String) -> Result<InboxFilesListing, String> {
    tokio::task::spawn_blocking(move || list_inbox_files_sync(inbox_dir))
        .await
        .map_err(|e| format!("Lỗi đọc danh sách tệp trong Inbox: {e}"))?
}

#[tauri::command]
async fn save_web_note_to_inbox(
    inbox_dir: String,
    title: String,
    content: String,
) -> Result<SavedWebNoteResult, String> {
    tokio::task::spawn_blocking(move || save_web_note_to_inbox_sync(inbox_dir, title, content))
        .await
        .map_err(|e| format!("Lỗi lưu ghi chú Web vào Inbox: {e}"))?
}

fn shutdown_background_services(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        state.download_cancel.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = state.manager.lock() {
            guard.stop_all();
        }
    }
}

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let handle = app.handle();
            let cfg = load_or_create_config(handle);
            let bundle_root = resolve_bundle_root(handle);
            let models_dir = resolve_app_data_dir(handle).join("models");

            let mut manager = ProcessManager::new(bundle_root, models_dir, cfg);
            // Best-effort start on launch; UI reflects exact status via get_runtime_status.
            let _ = manager.start_or_restart();

            app.manage(AppState {
                manager: Mutex::new(manager),
                download_cancel: Arc::new(AtomicBool::new(false)),
                download_active: Arc::new(AtomicBool::new(false)),
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { .. } = event {
                shutdown_background_services(window.app_handle());
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_app_config,
            save_app_config,
            get_runtime_status,
            start_or_restart_services,
            download_qwen_model,
            cancel_model_download,
            ingest_to_inbox,
            list_inbox_files,
            save_web_note_to_inbox,
        ])
        .build(tauri::generate_context!())
        .expect("error while building ScholarDesk Tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            shutdown_background_services(app_handle);
        }
    });
}
