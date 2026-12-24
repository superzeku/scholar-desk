use futures_util::StreamExt;
use reqwest::header::RANGE;
use serde::Serialize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tauri::{AppHandle, Emitter};
use tokio::fs::{self, OpenOptions};
use tokio::io::AsyncWriteExt;

pub const DEFAULT_MODEL_ID: &str = "qwen2.5-3b";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelDownloadSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
}

const MODEL_DOWNLOAD_CATALOG: &[ModelDownloadSpec] = &[
    ModelDownloadSpec {
        id: "qwen2.5-3b",
        display_name: "Qwen 2.5 3B Instruct",
        filename: "qwen2.5-3b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
    },
    ModelDownloadSpec {
        id: "qwen2.5-7b",
        display_name: "Qwen 2.5 7B Instruct",
        filename: "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    },
    ModelDownloadSpec {
        id: "qwen2.5-14b",
        display_name: "Qwen 2.5 14B Instruct",
        filename: "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        url: "https://huggingface.co/bartowski/Qwen2.5-14B-Instruct-GGUF/resolve/main/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
    },
];

pub fn resolve_model_spec(model_id: Option<&str>) -> Result<ModelDownloadSpec, String> {
    let normalized = model_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_MODEL_ID)
        .to_ascii_lowercase();

    MODEL_DOWNLOAD_CATALOG
        .iter()
        .copied()
        .find(|spec| spec.id == normalized)
        .ok_or_else(|| format!("Mã mô hình không hợp lệ hoặc không được hỗ trợ: {normalized}"))
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelDownloadProgress {
    pub model_id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub percent: f64,
    pub status: String,
    pub message: String,
    pub file_path: Option<String>,
}

fn emit_progress(app: &AppHandle, payload: ModelDownloadProgress) {
    let _ = app.emit("model-download-progress", payload);
}

/// Optional, strictly user-triggered streaming download of an allowlisted Qwen 2.5 Q4_K_M GGUF.
/// Supports HTTP Range resume, atomic `.part` -> `.gguf` rename, and clean cancellation.
pub async fn download_qwen_model_impl(
    app: AppHandle,
    dest_dir: PathBuf,
    model_id: Option<String>,
    cancel_flag: Arc<AtomicBool>,
) -> Result<String, String> {
    let spec = resolve_model_spec(model_id.as_deref())?;
    cancel_flag.store(false, Ordering::SeqCst);

    fs::create_dir_all(&dest_dir)
        .await
        .map_err(|e| format!("Không thể tạo thư mục lưu mô hình: {e}"))?;

    let final_path = dest_dir.join(spec.filename);
    if final_path.is_file() {
        let size = fs::metadata(&final_path).await.map(|m| m.len()).unwrap_or(0);
        let path_str = final_path.to_string_lossy().to_string();
        emit_progress(
            &app,
            ModelDownloadProgress {
                model_id: spec.id.to_string(),
                downloaded_bytes: size,
                total_bytes: Some(size),
                percent: 100.0,
                status: "completed".to_string(),
                message: format!("Tệp {} đã tồn tại sẵn trên máy.", spec.display_name),
                file_path: Some(path_str.clone()),
            },
        );
        return Ok(path_str);
    }

    let part_path = dest_dir.join(format!("{}.part", spec.filename));
    let existing_len = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);

    emit_progress(
        &app,
        ModelDownloadProgress {
            model_id: spec.id.to_string(),
            downloaded_bytes: existing_len,
            total_bytes: None,
            percent: 0.0,
            status: "starting".to_string(),
            message: format!("Đang kết nối máy chủ tải mô hình {}...", spec.display_name),
            file_path: None,
        },
    );

    let client = reqwest::Client::builder()
        .user_agent("ScholarDesk/0.1.0")
        .build()
        .map_err(|e| format!("Không thể khởi tạo HTTP client: {e}"))?;

    let mut req = client.get(spec.url);
    if existing_len > 0 {
        req = req.header(RANGE, format!("bytes={existing_len}-"));
    }

    let response = req
        .send()
        .await
        .map_err(|e| format!("Không thể kết nối tải mô hình: {e}"))?;

    let status = response.status();
    if !status.is_success() && status.as_u16() != 206 {
        return Err(format!("Máy chủ trả về lỗi HTTP {}", status.as_u16()));
    }

    let resuming = status.as_u16() == 206 && existing_len > 0;
    let mut downloaded: u64 = if resuming { existing_len } else { 0 };
    let total_bytes: Option<u64> = response
        .content_length()
        .map(|len| if resuming { existing_len + len } else { len });

    let mut file = if resuming {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .await
            .map_err(|e| format!("Không thể mở tệp tạm để tiếp tục tải: {e}"))?
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&part_path)
            .await
            .map_err(|e| format!("Không thể tạo tệp tạm để tải mô hình: {e}"))?
    };

    let mut stream = response.bytes_stream();
    let mut last_emit = Instant::now();

    while let Some(chunk_res) = stream.next().await {
        if cancel_flag.load(Ordering::SeqCst) {
            let _ = file.flush().await;
            drop(file);
            emit_progress(
                &app,
                ModelDownloadProgress {
                    model_id: spec.id.to_string(),
                    downloaded_bytes: downloaded,
                    total_bytes,
                    percent: compute_percent(downloaded, total_bytes),
                    status: "cancelled".to_string(),
                    message: "Đã hủy tải mô hình theo yêu cầu của bạn.".to_string(),
                    file_path: None,
                },
            );
            return Err("CANCELLED".to_string());
        }

        let chunk = chunk_res.map_err(|e| format!("Lỗi đọc luồng tải xuống: {e}"))?;
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("Lỗi ghi dữ liệu xuống ổ đĩa: {e}"))?;
        downloaded += chunk.len() as u64;

        if last_emit.elapsed().as_millis() >= 250 {
            last_emit = Instant::now();
            emit_progress(
                &app,
                ModelDownloadProgress {
                    model_id: spec.id.to_string(),
                    downloaded_bytes: downloaded,
                    total_bytes,
                    percent: compute_percent(downloaded, total_bytes),
                    status: "downloading".to_string(),
                    message: format!("Đang tải {}...", spec.filename),
                    file_path: None,
                },
            );
        }
    }

    file.flush()
        .await
        .map_err(|e| format!("Lỗi đồng bộ tệp tạm xuống ổ đĩa: {e}"))?;
    drop(file);

    fs::rename(&part_path, &final_path)
        .await
        .map_err(|e| format!("Lỗi đổi tên tệp mô hình hoàn tất: {e}"))?;

    let path_str = final_path.to_string_lossy().to_string();
    emit_progress(
        &app,
        ModelDownloadProgress {
            model_id: spec.id.to_string(),
            downloaded_bytes: downloaded,
            total_bytes: total_bytes.or(Some(downloaded)),
            percent: 100.0,
            status: "completed".to_string(),
            message: format!("Đã tải xong mô hình {}.", spec.display_name),
            file_path: Some(path_str.clone()),
        },
    );
    Ok(path_str)
}

fn compute_percent(downloaded: u64, total: Option<u64>) -> f64 {
    match total {
        Some(t) if t > 0 => ((downloaded as f64 / t as f64) * 100.0).min(100.0),
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_model_spec_supports_all_three_qwen25_presets_and_rejects_unknown() {
        let m3 = resolve_model_spec(None).expect("default preset should resolve to 3B");
        assert_eq!(m3.id, "qwen2.5-3b");
        assert_eq!(m3.filename, "qwen2.5-3b-instruct-q4_k_m.gguf");

        let m7 = resolve_model_spec(Some("qwen2.5-7b")).expect("7B preset should resolve");
        assert_eq!(m7.id, "qwen2.5-7b");
        assert_eq!(m7.filename, "Qwen2.5-7B-Instruct-Q4_K_M.gguf");
        assert!(m7.url.starts_with("https://huggingface.co/"));

        let m14 = resolve_model_spec(Some("qwen2.5-14b")).expect("14B preset should resolve");
        assert_eq!(m14.id, "qwen2.5-14b");
        assert_eq!(m14.filename, "Qwen2.5-14B-Instruct-Q4_K_M.gguf");
        assert!(m14.url.starts_with("https://huggingface.co/"));

        assert!(resolve_model_spec(Some("https://evil.example/model.gguf")).is_err());
        assert!(resolve_model_spec(Some("unknown-model")).is_err());
    }
}
