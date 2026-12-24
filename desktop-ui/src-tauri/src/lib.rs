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
    model_id: Option<String>,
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
    let result = download_qwen_model_impl(app, target_dir, model_id, cancel_flag).await;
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

#[tauri::command]
fn open_vault_file(state: State<'_, AppState>, rel_path: String) -> Result<(), String> {
    let trimmed = rel_path.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err("Invalid relative path.".to_string());
    }
    let rel = std::path::Path::new(trimmed);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return Err("VAULT_JAIL_VIOLATION: Path traversal or absolute path is forbidden.".to_string());
    }

    let vault_root_str = {
        let guard = state
            .manager
            .lock()
            .map_err(|_| "Failed to lock process manager.".to_string())?;
        guard.config().vault_path
    };

    let vault_canonical = std::fs::canonicalize(&vault_root_str)
        .map_err(|e| format!("Failed to resolve Vault root: {e}"))?;
    let target_canonical = std::fs::canonicalize(vault_canonical.join(rel))
        .map_err(|e| format!("Vault file not found: {e}"))?;

    if !target_canonical.starts_with(&vault_canonical) || !target_canonical.is_file() {
        return Err("VAULT_JAIL_VIOLATION: Resolved file escapes Vault root.".to_string());
    }

    #[cfg(target_os = "windows")]
    {
        use std::ffi::c_void;
        use std::os::windows::ffi::OsStrExt;

        type ShellExecuteWFn = unsafe extern "system" fn(
            hwnd: *mut c_void,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> isize;

        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
        }

        let op_wide: Vec<u16> = std::ffi::OsStr::new("open")
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // Strip \\?\ extended-length prefix from canonicalize() so Windows shell handlers accept it cleanly.
        let clean_path_str = target_canonical
            .to_string_lossy()
            .trim_start_matches(r"\\?\")
            .to_string();
        let file_wide: Vec<u16> = std::ffi::OsStr::new(&clean_path_str)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();

        unsafe {
            let shell32 = LoadLibraryA(b"shell32.dll\0".as_ptr());
            if shell32.is_null() {
                return Err("Unable to load shell32.dll to open file.".to_string());
            }
            let proc_ptr = GetProcAddress(shell32, b"ShellExecuteW\0".as_ptr());
            if proc_ptr.is_null() {
                return Err("Unable to resolve ShellExecuteW.".to_string());
            }
            let shell_exec: ShellExecuteWFn = std::mem::transmute(proc_ptr);
            let res = shell_exec(
                std::ptr::null_mut(),
                op_wide.as_ptr(),
                file_wide.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                1, // SW_SHOWNORMAL
            );
            if res <= 32 {
                return Err(format!("Windows ShellExecuteW failed with code {res}."));
            }
        }
        return Ok(());
    }

    #[cfg(not(target_os = "windows"))]
    {
        let _ = target_canonical;
        Err("Native file open is supported on Windows desktop.".to_string())
    }
}

fn shutdown_background_services(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        state.download_cancel.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = state.manager.lock() {
            guard.stop_all();
        }
    }
}

#[cfg(target_os = "windows")]
fn apply_indigo_light_window_chrome(window: &tauri::WebviewWindow) {
    use std::ffi::c_void;

    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_BORDER_COLOR: u32 = 34;
    const DWMWA_CAPTION_COLOR: u32 = 35;
    const DWMWA_TEXT_COLOR: u32 = 36;

    // Windows COLORREF uses 0x00BBGGRR byte order:
    // Caption: #F6F7FB -> 0x00FBF7F6 | Text: #1E2235 -> 0x0035221E | Border: #C7D2FE -> 0x00FED2C7
    const CAPTION_COLOR_BGR: u32 = 0x00FB_F7F6;
    const TEXT_COLOR_BGR: u32 = 0x0035_221E;
    const BORDER_COLOR_BGR: u32 = 0x00FE_D2C7;
    const LIGHT_MODE_FLAG: i32 = 0;

    type DwmSetWindowAttributeFn = unsafe extern "system" fn(
        hwnd: *mut c_void,
        dw_attribute: u32,
        pv_attribute: *const c_void,
        cb_attribute: u32,
    ) -> i32;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lp_lib_file_name: *const u8) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const u8) -> *const c_void;
    }

    if let Ok(hwnd) = window.hwnd() {
        let raw_hwnd = hwnd.0 as *mut c_void;
        // Dynamically resolve DwmSetWindowAttribute from dwmapi.dll (zero extra link libs / crates)
        // and gracefully ignore unsupported attributes on older Windows 10 builds.
        unsafe {
            let dwmapi = LoadLibraryA(b"dwmapi.dll\0".as_ptr());
            if dwmapi.is_null() {
                return;
            }
            let proc_ptr = GetProcAddress(dwmapi, b"DwmSetWindowAttribute\0".as_ptr());
            if proc_ptr.is_null() {
                return;
            }
            let set_attr: DwmSetWindowAttributeFn = std::mem::transmute(proc_ptr);
            let _ = set_attr(
                raw_hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                &LIGHT_MODE_FLAG as *const i32 as *const c_void,
                std::mem::size_of::<i32>() as u32,
            );
            let _ = set_attr(
                raw_hwnd,
                DWMWA_CAPTION_COLOR,
                &CAPTION_COLOR_BGR as *const u32 as *const c_void,
                std::mem::size_of::<u32>() as u32,
            );
            let _ = set_attr(
                raw_hwnd,
                DWMWA_TEXT_COLOR,
                &TEXT_COLOR_BGR as *const u32 as *const c_void,
                std::mem::size_of::<u32>() as u32,
            );
            let _ = set_attr(
                raw_hwnd,
                DWMWA_BORDER_COLOR,
                &BORDER_COLOR_BGR as *const u32 as *const c_void,
                std::mem::size_of::<u32>() as u32,
            );
        }
    }
}

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            #[cfg(target_os = "windows")]
            if let Some(main_window) = app.get_webview_window("main") {
                apply_indigo_light_window_chrome(&main_window);
            }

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
            open_vault_file,
        ])
        .build(tauri::generate_context!())
        .expect("error while building ScholarDesk Tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            shutdown_background_services(app_handle);
        }
    });
}
