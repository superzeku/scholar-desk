use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use tauri::{AppHandle, Manager};

pub const DEFAULT_API_PORT: u16 = 8765;
pub const DEFAULT_LLM_PORT: u16 = 8080;
pub const CURRENT_CONFIG_VERSION: u32 = 2;

fn default_allow_web_fetch() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub vault_path: String,
    pub db_path: String,
    pub model_path: String,
    #[serde(default)]
    pub draft_model_path: String,
    #[serde(default)]
    pub inbox_path: String,
    #[serde(default = "default_allow_web_fetch")]
    pub allow_web_fetch: bool,
    #[serde(default)]
    pub config_version: u32,
    pub api_port: u16,
    pub llm_port: u16,
}

impl AppConfig {
    pub fn default_for_dir(app_dir: &Path) -> Self {
        let vault_dir = app_dir.join("Vault");
        let db_file = app_dir.join("data").join("scholardesk.db");
        Self {
            vault_path: vault_dir.to_string_lossy().to_string(),
            db_path: db_file.to_string_lossy().to_string(),
            model_path: String::new(),
            draft_model_path: String::new(),
            inbox_path: String::new(),
            allow_web_fetch: true,
            config_version: CURRENT_CONFIG_VERSION,
            api_port: DEFAULT_API_PORT,
            llm_port: DEFAULT_LLM_PORT,
        }
    }

    pub fn sanitized(mut self, app_dir: &Path) -> Self {
        let defaults = Self::default_for_dir(app_dir);
        if self.vault_path.trim().is_empty() {
            self.vault_path = defaults.vault_path;
        } else {
            self.vault_path = self.vault_path.trim().to_string();
        }
        if self.db_path.trim().is_empty() {
            self.db_path = defaults.db_path;
        } else {
            self.db_path = self.db_path.trim().to_string();
        }
        self.model_path = self.model_path.trim().to_string();
        self.draft_model_path = self.draft_model_path.trim().to_string();
        self.inbox_path = self.inbox_path.trim().to_string();
        // Upgrade legacy pre-v2 saved configs (where allow_web_fetch defaulted to false)
        // so Hybrid Web Search works immediately out of the box.
        if self.config_version < CURRENT_CONFIG_VERSION {
            self.allow_web_fetch = true;
            self.config_version = CURRENT_CONFIG_VERSION;
        }
        if self.api_port == 0 {
            self.api_port = DEFAULT_API_PORT;
        }
        if self.llm_port == 0 {
            self.llm_port = DEFAULT_LLM_PORT;
        }
        self
    }

    pub fn api_base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.api_port)
    }

    pub fn llm_base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.llm_port)
    }
}

/// Resolve `%APPDATA%\ScholarDesk` on Windows (falling back to Tauri `app_config_dir`).
pub fn resolve_app_data_dir(app: &AppHandle) -> PathBuf {
    #[cfg(target_os = "windows")]
    if let Some(appdata) = std::env::var_os("APPDATA") {
        let dir = PathBuf::from(appdata).join("ScholarDesk");
        if fs::create_dir_all(&dir).is_ok() {
            return dir;
        }
    }

    let fallback = app
        .path()
        .app_config_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("ScholarDesk"));
    let _ = fs::create_dir_all(&fallback);
    fallback
}

pub fn load_or_create_config(app: &AppHandle) -> AppConfig {
    let app_dir = resolve_app_data_dir(app);
    let path = app_dir.join("config.json");

    if let Ok(raw) = fs::read_to_string(&path) {
        if let Ok(parsed) = serde_json::from_str::<AppConfig>(&raw) {
            return parsed.sanitized(&app_dir);
        }
    }

    let cfg = AppConfig::default_for_dir(&app_dir);
    let _ = save_config_to_disk(app, &cfg);
    cfg
}

pub fn save_config_to_disk(app: &AppHandle, config: &AppConfig) -> Result<AppConfig, String> {
    let app_dir = resolve_app_data_dir(app);
    let clean = config.clone().sanitized(&app_dir);
    fs::create_dir_all(&app_dir).map_err(|e| format!("Failed to create config dir: {e}"))?;

    let path = app_dir.join("config.json");
    let json = serde_json::to_string_pretty(&clean)
        .map_err(|e| format!("Failed to serialize config: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("Failed to write config.json: {e}"))?;
    Ok(clean)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_legacy_config_json_defaults_allow_web_fetch_true() {
        let legacy_json = r#"{
            "vault_path": "D:\\ScholarDesk\\Vault",
            "db_path": "D:\\ScholarDesk\\data\\scholardesk.db",
            "model_path": "",
            "api_port": 8765,
            "llm_port": 8080
        }"#;

        let parsed: AppConfig =
            serde_json::from_str(legacy_json).expect("legacy config.json must deserialize");
        assert!(parsed.allow_web_fetch);
        assert!(parsed.inbox_path.is_empty());
        assert_eq!(parsed.api_port, 8765);
        assert_eq!(parsed.llm_port, 8080);
    }

    #[test]
    fn test_default_config_enables_hybrid_web_fetch() {
        let cfg = AppConfig::default_for_dir(Path::new("C:\\Temp\\ScholarDesk"));
        assert!(cfg.allow_web_fetch);
        assert_eq!(cfg.config_version, CURRENT_CONFIG_VERSION);
        let roundtrip: AppConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert!(roundtrip.allow_web_fetch);
    }

    #[test]
    fn test_legacy_saved_false_upgrades_to_enabled_while_v2_opt_out_is_preserved() {
        let legacy_false = r#"{
            "vault_path": "D:\\ScholarDesk\\Vault",
            "db_path": "D:\\ScholarDesk\\data\\scholardesk.db",
            "model_path": "",
            "allow_web_fetch": false,
            "api_port": 8765,
            "llm_port": 8080
        }"#;
        let upgraded = serde_json::from_str::<AppConfig>(legacy_false)
            .unwrap()
            .sanitized(Path::new("C:\\Temp\\ScholarDesk"));
        assert!(upgraded.allow_web_fetch);
        assert_eq!(upgraded.config_version, CURRENT_CONFIG_VERSION);

        let explicit_v2_off = r#"{
            "vault_path": "D:\\ScholarDesk\\Vault",
            "db_path": "D:\\ScholarDesk\\data\\scholardesk.db",
            "model_path": "",
            "allow_web_fetch": false,
            "config_version": 2,
            "api_port": 8765,
            "llm_port": 8080
        }"#;
        let preserved = serde_json::from_str::<AppConfig>(explicit_v2_off)
            .unwrap()
            .sanitized(Path::new("C:\\Temp\\ScholarDesk"));
        assert!(!preserved.allow_web_fetch);
        assert_eq!(preserved.config_version, CURRENT_CONFIG_VERSION);
    }
}
