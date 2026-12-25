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
const LLAMA_DEVICE_PROBE_TIMEOUT_SECS: u64 = 3;
const MIN_SPECULATIVE_RAM_GB: u64 = 12;

#[cfg(target_os = "windows")]
#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[cfg(target_os = "windows")]
extern "system" {
    fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
}

/// Detect total installed system RAM in GiB (rounded down); returns 0 if unavailable.
pub fn detect_total_ram_gb() -> u64 {
    #[cfg(target_os = "windows")]
    {
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 && status.ull_total_phys > 0 {
            return status.ull_total_phys / (1024 * 1024 * 1024);
        }
    }
    0
}

/// Validate that a candidate draft model exists as a regular non-empty file with GGUF magic header.
pub fn is_valid_gguf_file(path: &Path) -> bool {
    use std::io::Read;
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() < 4 {
        return false;
    }
    let Ok(mut file) = fs::File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

/// Discover an optional local speculative decoding draft model (e.g. `Qwen2.5-0.5B-Instruct*.gguf`)
/// inside `models_dir`, validating its GGUF header and ensuring it differs from `main_model`.
pub fn discover_valid_draft_model(models_dir: &Path, main_model: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(models_dir).ok()?;
    let main_canon = fs::canonicalize(main_model).ok();
    let mut candidates: Vec<PathBuf> = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        if !lower.ends_with(".gguf") {
            continue;
        }
        let looks_like_draft =
            lower.contains("0.5b") || lower.contains("0_5b") || lower.contains("draft");
        if !looks_like_draft {
            continue;
        }
        if let (Some(ref mc), Ok(cc)) = (&main_canon, fs::canonicalize(&path)) {
            if &cc == mc {
                continue;
            }
        } else if path == main_model {
            continue;
        }
        if is_valid_gguf_file(&path) {
            candidates.push(path);
        }
    }

    candidates.sort();
    candidates.into_iter().next()
}

fn score_llama_device(device_id: &str, description: &str) -> Option<u32> {
    let id = device_id.trim();
    if id.is_empty() || id.chars().any(char::is_whitespace) {
        return None;
    }
    let id_lower = id.to_ascii_lowercase();
    let desc_lower = description.to_ascii_lowercase();

    // Ignore CPU / software rasterizer entries
    if id_lower == "cpu"
        || id_lower == "none"
        || id_lower.starts_with("blas")
        || desc_lower.contains("microsoft basic render")
        || desc_lower.contains("llvmpipe")
        || desc_lower.contains("lavapipe")
        || desc_lower.contains("swiftshader")
    {
        return None;
    }

    let is_nvidia = desc_lower.contains("nvidia")
        || desc_lower.contains("geforce")
        || desc_lower.contains("rtx")
        || desc_lower.contains("gtx")
        || desc_lower.contains("quadro")
        || desc_lower.contains("tesla");
    let is_amd = desc_lower.contains("amd") || desc_lower.contains("radeon");
    let is_amd_discrete = is_amd
        && (desc_lower.contains(" rx ")
            || desc_lower.contains("rx ")
            || desc_lower.contains(" pro ")
            || desc_lower.contains("radeon pro")
            || desc_lower.contains(" xt")
            || (!desc_lower.contains("integrated")
                && !desc_lower.contains("apu")
                && !desc_lower.ends_with("graphics")));
    let is_intel = desc_lower.contains("intel")
        || desc_lower.contains("uhd graphics")
        || desc_lower.contains("iris");

    // Precedence: CUDA* NVIDIA > Vulkan* NVIDIA/AMD discrete > Vulkan* Intel/integrated > other GPU
    if id_lower.starts_with("cuda") {
        return Some(if is_nvidia { 400 } else { 380 });
    }
    if id_lower.starts_with("vulkan") {
        if is_nvidia {
            return Some(300);
        }
        if is_amd_discrete {
            return Some(280);
        }
        if is_amd {
            return Some(240);
        }
        if is_intel {
            return Some(100);
        }
        return Some(120);
    }
    if id_lower.starts_with("rocm") || id_lower.starts_with("hip") {
        return Some(290);
    }
    if id_lower.starts_with("metal") || id_lower.starts_with("sycl") || id_lower.starts_with("opencl")
    {
        return Some(80);
    }

    None
}

/// Parse `llama-server --list-devices` output and select the highest-priority GPU device ID.
///
/// Precedence: `CUDA*` NVIDIA > `Vulkan*` NVIDIA/AMD discrete (`Vulkan1`) > `Vulkan*` Intel/integrated (`Vulkan0`) > `None`.
pub fn select_preferred_llama_device(list_devices_output: &str) -> Option<String> {
    let mut best: Option<(u32, String)> = None;

    for raw_line in list_devices_output.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((left, right)) = line.split_once(':') else {
            continue;
        };
        let id = left.trim();
        let desc = right.trim();
        // Skip header lines such as "Available devices:"
        if desc.is_empty() && id.eq_ignore_ascii_case("available devices") {
            continue;
        }
        let Some(score) = score_llama_device(id, desc) else {
            continue;
        };
        match &best {
            Some((best_score, _)) if score <= *best_score => {}
            _ => best = Some((score, id.to_string())),
        }
    }

    best.map(|(_, id)| id)
}

/// Probe `<llama-server> --list-devices` once with a hard 3s timeout and hidden console window.
pub fn probe_preferred_llama_device(llama_exe: &Path) -> Option<String> {
    let mut cmd = Command::new(llama_exe);
    cmd.arg("--list-devices")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(parent) = llama_exe.parent() {
        cmd.current_dir(parent);
    }
    apply_hidden_window(&mut cmd);

    let mut child = cmd.spawn().ok()?;
    let deadline = Instant::now() + Duration::from_secs(LLAMA_DEVICE_PROBE_TIMEOUT_SECS);
    loop {
        match child.try_wait() {
            Ok(Some(_status)) => {
                let output = child.wait_with_output().ok()?;
                let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
                if !output.stderr.is_empty() {
                    combined.push('\n');
                    combined.push_str(&String::from_utf8_lossy(&output.stderr));
                }
                return select_preferred_llama_device(&combined);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                thread::sleep(Duration::from_millis(40));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// Build CLI arguments for `llama-server`, optionally attaching `-md <draft_model.gguf>` for
/// speculative decoding ONLY when hardware is eligible (RAM >= 12 GB or discrete GPU active)
/// and the draft model file exists and passes GGUF magic validation.
pub fn build_llama_server_args_with_speculative(
    config: &AppConfig,
    gpu_detected: bool,
    preferred_device: Option<&str>,
    total_ram_gb: u64,
    draft_model_path: Option<&Path>,
) -> Vec<String> {
    let mut args = build_llama_server_args(config, gpu_detected, preferred_device);
    let hardware_eligible = gpu_detected || total_ram_gb >= MIN_SPECULATIVE_RAM_GB;
    if !hardware_eligible {
        return args;
    }
    let Some(draft_path) = draft_model_path else {
        return args;
    };
    let main_path = Path::new(config.model_path.trim());
    if draft_path == main_path || !is_valid_gguf_file(draft_path) {
        return args;
    }
    let draft_str = draft_path.to_string_lossy().trim().to_string();
    if !draft_str.is_empty() {
        args.push("-md".to_string());
        args.push(draft_str);
    }
    args
}

/// Build CLI arguments for `llama-server`, pinning `-dev <id>` when a GPU device is detected.
pub fn build_llama_server_args(
    config: &AppConfig,
    gpu_detected: bool,
    preferred_device: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "-m".to_string(),
        config.model_path.clone(),
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        config.llm_port.to_string(),
    ];

    if gpu_detected {
        if let Some(dev) = preferred_device.map(str::trim).filter(|s| !s.is_empty()) {
            args.push("-dev".to_string());
            args.push(dev.to_string());
        }
        args.extend([
            "-ngl".to_string(),
            "99".to_string(),
            "-np".to_string(),
            "1".to_string(),
            "-c".to_string(),
            "8192".to_string(),
            "-fa".to_string(),
            "on".to_string(),
            "-ctk".to_string(),
            "q8_0".to_string(),
            "-ctv".to_string(),
            "q8_0".to_string(),
        ]);
    } else {
        args.extend([
            "-ngl".to_string(),
            "0".to_string(),
            "-np".to_string(),
            "1".to_string(),
            "-c".to_string(),
            "4096".to_string(),
        ]);
    }

    args
}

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
    preferred_llama_device: Option<String>,
    device_probed: bool,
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
            preferred_llama_device: None,
            device_probed: false,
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
            cmd.env("SCHOLARDESK_MODELS_DIR", &self.default_models_dir);
            if !self.config.model_path.trim().is_empty() {
                cmd.env("SCHOLARDESK_ACTIVE_MODEL", self.config.model_path.trim());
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
                if !self.device_probed {
                    self.preferred_llama_device = probe_preferred_llama_device(&llama_exe);
                    self.device_probed = true;
                }
                let use_gpu = self.gpu.detected || self.preferred_llama_device.is_some();
                let total_ram_gb = detect_total_ram_gb();
                let explicit_draft = if !self.config.draft_model_path.trim().is_empty() {
                    Some(PathBuf::from(self.config.draft_model_path.trim()))
                } else {
                    None
                };
                let draft_model = explicit_draft
                    .filter(|p| is_valid_gguf_file(p))
                    .or_else(|| {
                        model_path
                            .parent()
                            .and_then(|dir| discover_valid_draft_model(dir, &model_path))
                    })
                    .or_else(|| discover_valid_draft_model(&self.default_models_dir, &model_path));
                let llama_args = build_llama_server_args_with_speculative(
                    &self.config,
                    use_gpu,
                    self.preferred_llama_device.as_deref(),
                    total_ram_gb,
                    draft_model.as_deref(),
                );
                let mut cmd = Command::new(&llama_exe);
                cmd.args(&llama_args);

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_preferred_llama_device_prefers_cuda_over_vulkan_discrete_over_intel() {
        let output = "\
Available devices:
  Vulkan0: Intel(R) Iris(R) Xe Graphics (8042 MiB, 7384 MiB free)
  Vulkan1: NVIDIA GeForce RTX 5060 Laptop GPU (7810 MiB, 7042 MiB free)
  CUDA0: NVIDIA GeForce RTX 5060 Laptop GPU (8188 MiB, 7200 MiB free)
";
        assert_eq!(
            select_preferred_llama_device(output),
            Some("CUDA0".to_string())
        );
    }

    #[test]
    fn select_preferred_llama_device_prefers_vulkan_nvidia_over_intel_igpu() {
        let output = "\
Available devices:
  Vulkan0: Intel(R) UHD Graphics (8042 MiB, 7384 MiB free)
  Vulkan1: NVIDIA GeForce RTX 5060 Laptop GPU (7810 MiB, 7042 MiB free)
";
        assert_eq!(
            select_preferred_llama_device(output),
            Some("Vulkan1".to_string())
        );
    }

    #[test]
    fn select_preferred_llama_device_prefers_vulkan_amd_discrete_over_intel_igpu() {
        let output = "\
Available devices:
  Vulkan0: Intel(R) UHD Graphics (4096 MiB, 3500 MiB free)
  Vulkan1: AMD Radeon RX 7700S (8192 MiB, 7800 MiB free)
";
        assert_eq!(
            select_preferred_llama_device(output),
            Some("Vulkan1".to_string())
        );
    }

    #[test]
    fn select_preferred_llama_device_falls_back_to_intel_vulkan_when_only_gpu() {
        let output = "\
Available devices:
  Vulkan0: Intel(R) UHD Graphics (8042 MiB, 7384 MiB free)
";
        assert_eq!(
            select_preferred_llama_device(output),
            Some("Vulkan0".to_string())
        );
    }

    #[test]
    fn select_preferred_llama_device_returns_none_when_empty_or_no_gpu() {
        assert_eq!(select_preferred_llama_device(""), None);
        assert_eq!(select_preferred_llama_device("Available devices:\n"), None);
        assert_eq!(
            select_preferred_llama_device("Available devices:\n  CPU: Intel Core i7\n"),
            None
        );
    }

    #[test]
    fn build_llama_server_args_includes_dev_flag_when_gpu_and_device_present() {
        let cfg = AppConfig::default_for_dir(Path::new(r"D:\StudyVault"));
        let args = build_llama_server_args(&cfg, true, Some("Vulkan1"));
        assert!(args.windows(2).any(|w| w == ["-dev", "Vulkan1"]));
        assert!(args.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(args.windows(2).any(|w| w == ["-fa", "on"]));
        assert!(args.windows(2).any(|w| w == ["-ctk", "q8_0"]));
        assert!(args.windows(2).any(|w| w == ["-ctv", "q8_0"]));

        let cpu_args = build_llama_server_args(&cfg, false, None);
        assert!(!cpu_args.iter().any(|a| a == "-dev"));
        assert!(cpu_args.windows(2).any(|w| w == ["-ngl", "0"]));
    }

    #[test]
    fn speculative_decoding_attaches_md_only_with_valid_draft_and_eligible_hardware() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sdesk_spec_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&tmp_dir);
        let main_model = tmp_dir.join("Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        let valid_draft = tmp_dir.join("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf");
        let invalid_draft = tmp_dir.join("Qwen2.5-0.5B-corrupt.gguf");
        fs::write(&main_model, b"GGUF\x03\x00\x00\x00main_model_bytes").unwrap();
        fs::write(&valid_draft, b"GGUF\x03\x00\x00\x00draft_model_bytes").unwrap();
        fs::write(&invalid_draft, b"NOT_GGUF_HEADER").unwrap();

        let mut cfg = AppConfig::default_for_dir(&tmp_dir);
        cfg.model_path = main_model.to_string_lossy().to_string();

        // 1. Eligible hardware (16 GB RAM or discrete GPU) + valid draft model -> attaches `-md`
        let gpu_args = build_llama_server_args_with_speculative(
            &cfg,
            true,
            Some("Vulkan1"),
            16,
            Some(&valid_draft),
        );
        assert!(gpu_args
            .windows(2)
            .any(|w| w[0] == "-md" && w[1] == valid_draft.to_string_lossy()));

        // 2. Eligible RAM (>= 12 GB) CPU-only + valid draft -> attaches `-md`
        let high_ram_cpu_args = build_llama_server_args_with_speculative(
            &cfg,
            false,
            None,
            16,
            Some(&valid_draft),
        );
        assert!(high_ram_cpu_args
            .windows(2)
            .any(|w| w[0] == "-md" && w[1] == valid_draft.to_string_lossy()));

        // 3. Low-RAM (8 GB) CPU-only laptop -> MUST omit `-md`
        let low_ram_cpu_args = build_llama_server_args_with_speculative(
            &cfg,
            false,
            None,
            8,
            Some(&valid_draft),
        );
        assert!(!low_ram_cpu_args.iter().any(|a| a == "-md"));

        // 4. Missing draft model -> MUST omit `-md`
        let missing_args = build_llama_server_args_with_speculative(
            &cfg,
            true,
            Some("Vulkan1"),
            16,
            None,
        );
        assert!(!missing_args.iter().any(|a| a == "-md"));

        // 5. Invalid non-GGUF draft model -> MUST omit `-md`
        let invalid_args = build_llama_server_args_with_speculative(
            &cfg,
            true,
            Some("Vulkan1"),
            16,
            Some(&invalid_draft),
        );
        assert!(!invalid_args.iter().any(|a| a == "-md"));

        // 6. Auto-discovery finds valid Qwen2.5-0.5B draft in models dir and skips invalid ones
        let discovered = discover_valid_draft_model(&tmp_dir, &main_model);
        assert_eq!(discovered.as_deref(), Some(valid_draft.as_path()));

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
