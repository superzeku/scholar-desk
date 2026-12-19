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

pub const QWEN_MODEL_FILENAME: &str = "qwen2.5-3b-instruct-q4_k_m.gguf";
const QWEN_MODEL_URL: &str = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf";

#[derive(Debug, Clone, Serialize)]
pub struct ModelDownloadProgress {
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

/// Optional, strictly user-triggered streaming download of Qwen 2.5 3B Q4_K_M GGUF.
/// Supports HTTP Range resume, atomic `.part` -> `.gguf` rename, and clean cancellation.
pub async fn download_qwen_model_impl(
    app: AppHandle,
    dest_dir: PathBuf,
    cancel_flag: Arc<AtomicBool>,
) -> Result<String, String> {
    cancel_flag.store(false, Ordering::SeqCst);

    fs::create_dir_all(&dest_dir)
        .await
        .map_err(|e| format!("Không thể tạo thư mục lưu mô hình: {e}"))?;

    let final_path = dest_dir.join(QWEN_MODEL_FILENAME);
    if final_path.is_file() {
        let size = fs::metadata(&final_path).await.map(|m| m.len()).unwrap_or(0);
        let path_str = final_path.to_string_lossy().to_string();
        emit_progress(
            &app,
            ModelDownloadProgress {
                downloaded_bytes: size,
                total_bytes: Some(size),
                percent: 100.0,
                status: "completed".to_string(),
                message: "Tệp mô hình đã tồn tại sẵn trên máy.".to_string(),
                file_path: Some(path_str.clone()),
            },
        );
        return Ok(path_str);
    }

    let part_path = dest_dir.join(format!("{QWEN_MODEL_FILENAME}.part"));
    let existing_len = fs::metadata(&part_path).await.map(|m| m.len()).unwrap_or(0);

    emit_progress(
        &app,
        ModelDownloadProgress {
            downloaded_bytes: existing_len,
            total_bytes: None,
            percent: 0.0,
            status: "starting".to_string(),
            message: "Đang kết nối máy chủ tải mô hình Qwen 2.5 3B...".to_string(),
            file_path: None,
        },
    );

    let client = reqwest::Client::builder()
        .user_agent("ScholarDesk/0.1.0")
        .build()
        .map_err(|e| format!("Không thể khởi tạo HTTP client: {e}"))?;

    let mut req = client.get(QWEN_MODEL_URL);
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
                    downloaded_bytes: downloaded,
                    total_bytes,
                    percent: compute_percent(downloaded, total_bytes),
                    status: "downloading".to_string(),
                    message: format!("Đang tải {QWEN_MODEL_FILENAME}..."),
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
            downloaded_bytes: downloaded,
            total_bytes: total_bytes.or(Some(downloaded)),
            percent: 100.0,
            status: "completed".to_string(),
            message: "Đã tải xong mô hình Qwen 2.5 3B.".to_string(),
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
