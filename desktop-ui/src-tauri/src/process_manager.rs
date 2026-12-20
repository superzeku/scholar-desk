use crate::config::AppConfig;
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(target_os = "windows")]
const NORMAL_PRIORITY_CLASS: u32 = 0x0000_0020;

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub detected: bool,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeStatus {
    pub backend_running: bool,
    pub llm_running: bool,
    pub llama_binary_found: bool,
    pub gpu_detected: bool,
    pub gpu_name: Option<String>,
    pub api_base_url: String,
    pub llm_base_url: String,
    pub default_models_dir: String,
    pub allow_web_fetch: bool,
}

fn apply_hidden_window(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        // Run hidden at NORMAL_PRIORITY_CLASS so Windows 11 EcoQoS never throttles
        // background Q&A or llama-server generation when switching to Chrome/other apps.
        cmd.creation_flags(CREATE_NO_WINDOW | NORMAL_PRIORITY_CLASS);
    }
}

const NVIDIA_SMI_PROBE_TIMEOUT_SECS: u64 = 5;

fn probe_nvidia_smi_binary(exe: &str) -> Option<GpuInfo> {
    let mut cmd = Command::new(exe);
    cmd.args(["--query-gpu=name", "--format=csv,noheader"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    apply_hidden_window(&mut cmd);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => return None,
    };

    let deadline = Instant::now() + Duration::from_secs(NVIDIA_SMI_PROBE_TIMEOUT_SECS);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return Some(GpuInfo {
                        detected: false,
                        name: None,
                    });
                }
                let output = child.wait_with_output().ok();
                let gpu_name = output.and_then(|out| {
                    let text = String::from_utf8_lossy(&out.stdout);
                    text.lines()
                        .map(str::trim)
                        .find(|line| !line.is_empty())
                        .map(ToOwned::to_owned)
                });
                return Some(GpuInfo {
                    detected: gpu_name.is_some(),
                    name: gpu_name,
                });
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Some(GpuInfo {
                        detected: false,
                        name: None,
                    });
                }
                thread::sleep(Duration::from_millis(50));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Some(GpuInfo {
                    detected: false,
                    name: None,
                });
            }
        }
    }
}

/// Hidden-console GPU probe via `nvidia-smi` (PATH first, then standard Windows NVSMI paths,
/// with a 5s timeout for cold NVIDIA Optimus laptop GPU wake-up).
pub fn detect_nvidia_gpu() -> GpuInfo {
    let candidates: &[&str] = if cfg!(target_os = "windows") {
        &[
            "nvidia-smi",
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ]
    } else {
        &["nvidia-smi"]
    };

    for candidate in candidates {
        if let Some(info) = probe_nvidia_smi_binary(candidate) {
            if info.detected {
                return info;
            }
        }
    }

    GpuInfo {
        detected: false,
        name: None,
    }
}

/// Locate bundled `backend-bundle/` in installed NSIS resource dir or dev repo fallback.
pub fn resolve_bundle_root(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(res_dir) = app.path().resource_dir() {
        let candidate = res_dir.join("backend-bundle");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            let direct = exe_dir.join("backend-bundle");
            if direct.is_dir() {
                return Some(direct);
            }
            // Dev mode: desktop-ui/src-tauri/target/debug/scholardesk-desktop.exe -> repo/dist/backend-bundle
            for ancestor in exe_dir.ancestors().take(6) {
                let dev_bundle = ancestor.join("dist").join("backend-bundle");
                if dev_bundle.is_dir() {
                    return Some(dev_bundle);
                }
            }
        }
    }

    None
}

fn find_llama_server(bin_dir: Option<&Path>) -> Option<PathBuf> {
    let exe_name = if cfg!(target_os = "windows") {
        "llama-server.exe"
    } else {
        "llama-server"
    };

    if let Some(dir) = bin_dir {
        let bundled = dir.join(exe_name);
        if bundled.is_file() {
            return Some(bundled);
        }
    }

    if let Some(path_var) = std::env::var_os("PATH") {
        for entry in std::env::split_paths(&path_var) {
            let candidate = entry.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

fn is_child_alive(slot: &mut Option<Child>) -> bool {
    let Some(child) = slot.as_mut() else {
        return false;
    };
    match child.try_wait() {
        Ok(None) => true,
        Ok(Some(_)) | Err(_) => {
            *slot = None;
            false
        }
    }
}

fn terminate_child(slot: &mut Option<Child>) {
    if let Some(mut child) = slot.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
}

pub struct ProcessManager {
    bundle_root: Option<PathBuf>,
    default_models_dir: PathBuf,
    gpu: GpuInfo,
    config: AppConfig,
    backend_child: Option<Child>,
    llama_child: Option<Child>,
}

impl ProcessManager {
    pub fn new(
        bundle_root: Option<PathBuf>,
        default_models_dir: PathBuf,
        config: AppConfig,
    ) -> Self {
        let gpu = detect_nvidia_gpu();
        Self {
            bundle_root,
            default_models_dir,
            gpu,
            config,
            backend_child: None,
            llama_child: None,
        }
    }

    pub fn config(&self) -> AppConfig {
        self.config.clone()
    }

    pub fn set_config(&mut self, config: AppConfig) {
        self.config = config;
    }

    fn bin_dir(&self) -> Option<PathBuf> {
        self.bundle_root.as_ref().map(|root| root.join("bin"))
    }

    fn server_exe(&self) -> Option<PathBuf> {
        let exe_name = if cfg!(target_os = "windows") {
            "sdesk-server.exe"
        } else {
            "sdesk-server"
        };
        self.bundle_root
            .as_ref()
            .map(|root| root.join("sdesk-server").join(exe_name))
            .filter(|p| p.is_file())
    }

    pub fn stop_all(&mut self) {
        terminate_child(&mut self.llama_child);
        terminate_child(&mut self.backend_child);
    }

    pub fn start_or_restart(&mut self) -> Result<RuntimeStatus, String> {
        self.stop_all();
        // Always re-probe GPU state on restart (never permanently cache gpu_detected = false
        // after a cold Optimus wake-up or driver reload).
        self.gpu = detect_nvidia_gpu();

        // Ensure configured Vault directory, Inbox directory, and SQLite DB parent directory exist
        let vault_path = PathBuf::from(&self.config.vault_path);
        let db_path = PathBuf::from(&self.config.db_path);
        let _ = fs::create_dir_all(&vault_path);
        let _ = fs::create_dir_all(vault_path.join("inbox"));
        if !self.config.inbox_path.trim().is_empty() {
            let _ = fs::create_dir_all(PathBuf::from(self.config.inbox_path.trim()));
        }
        if let Some(parent) = db_path.parent() {
            let _ = fs::create_dir_all(parent);
        }

        // 1. Start bundled sdesk-server.exe with hidden console
        if let Some(server_exe) = self.server_exe() {
            let mut cmd = Command::new(&server_exe);
            cmd.args([
                "--host",
                "127.0.0.1",
                "--port",
                &self.config.api_port.to_string(),
                "--vault",
                &self.config.vault_path,
                "--db",
                &self.config.db_path,
                "--llm-url",
                &self.config.llm_base_url(),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

            if !self.config.inbox_path.trim().is_empty() {
                cmd.args(["--inbox-dir", self.config.inbox_path.trim()]);
            }
            if self.config.allow_web_fetch {
                cmd.arg("--allow-web-fetch");
            } else {
                cmd.arg("--disable-web-fetch");
            }

            if let Some(bin_dir) = self.bin_dir() {
                cmd.env("SCHOLARDESK_BIN_DIR", &bin_dir);
            }
            if let Some(parent) = server_exe.parent() {
                cmd.current_dir(parent);
            }
            apply_hidden_window(&mut cmd);

            let child = cmd
                .spawn()
                .map_err(|e| format!("Failed to start sdesk-server.exe: {e}"))?;
            self.backend_child = Some(child);
        }

        // 2. Start llama-server.exe if binary is available and model_path exists
        let model_path = PathBuf::from(&self.config.model_path);
        if !self.config.model_path.is_empty() && model_path.is_file() {
            if let Some(llama_exe) = find_llama_server(self.bin_dir().as_deref()) {
                let mut cmd = Command::new(&llama_exe);
                cmd.args([
                    "-m",
                    &self.config.model_path,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &self.config.llm_port.to_string(),
                ]);

                if self.gpu.detected {
                    cmd.args([
                        "-ngl", "99", "-np", "1", "-c", "8192", "-fa", "on", "-ctk", "q8_0",
                        "-ctv", "q8_0",
                    ]);
                } else {
                    cmd.args(["-ngl", "0", "-np", "1", "-c", "4096"]);
                }

                cmd.stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null());
                if let Some(parent) = llama_exe.parent() {
                    cmd.current_dir(parent);
                }
                apply_hidden_window(&mut cmd);

                if let Ok(child) = cmd.spawn() {
                    self.llama_child = Some(child);
                }
            }
        }

        Ok(self.status())
    }

    pub fn status(&mut self) -> RuntimeStatus {
        let backend_running = is_child_alive(&mut self.backend_child);
        let llm_running = is_child_alive(&mut self.llama_child);
        let llama_binary_found = find_llama_server(self.bin_dir().as_deref()).is_some();

        RuntimeStatus {
            backend_running,
            llm_running,
            llama_binary_found,
            gpu_detected: self.gpu.detected,
            gpu_name: self.gpu.name.clone(),
            api_base_url: self.config.api_base_url(),
            llm_base_url: self.config.llm_base_url(),
            default_models_dir: self.default_models_dir.to_string_lossy().to_string(),
            allow_web_fetch: self.config.allow_web_fetch,
        }
    }
}

impl Drop for ProcessManager {
    fn drop(&mut self) {
        self.stop_all();
    }
}
