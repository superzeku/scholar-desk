use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

pub const MAX_WALK_DEPTH: usize = 12;
const HASH_BUF_BYTES: usize = 65_536;
pub const MAX_LIST_FILES: usize = 200;

const PRUNED_DIR_NAMES: &[&str] = &[
    "node_modules",
    ".git",
    ".venv",
    "venv",
    "env",
    "__pycache__",
    "site-packages",
    "target",
    "dist",
    "build",
    ".next",
    ".nuxt",
    ".cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "bin",
    "obj",
    "coverage",
    ".gradle",
];

const SUPPORTED_EXTENSIONS: &[&str] = &[
    "pdf", "doc", "docx", "ppt", "pptx", "txt", "md", "csv", "xlsx", "ipynb", "py", "c", "cpp",
    "java", "rs", "ts", "js", "html", "json",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IngestSummary {
    pub added: usize,
    pub skipped_duplicate: usize,
    pub skipped_unsupported: usize,
    pub errors: Vec<String>,
    pub added_files: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InboxFileEntry {
    pub name: String,
    pub path: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct InboxFilesListing {
    pub total_count: usize,
    pub pruned_dirs_count: usize,
    pub files: Vec<InboxFileEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SavedWebNoteResult {
    pub filename: String,
    pub saved_path: String,
    pub inbox_dir: String,
}

/* ---------- Pure-Rust FIPS 180-4 SHA-256 (zero external crates, 100% offline) ---------- */

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_bits: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            buffer: [0u8; 64],
            buffer_len: 0,
            total_bits: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        let mut offset = 0;

        if self.buffer_len > 0 {
            let need = 64 - self.buffer_len;
            let take = need.min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            offset += take;
            if self.buffer_len == 64 {
                let block = self.buffer;
                Self::compress(&mut self.state, &block);
                self.buffer_len = 0;
            }
        }

        while offset + 64 <= data.len() {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[offset..offset + 64]);
            Self::compress(&mut self.state, &block);
            offset += 64;
        }

        let rem = data.len() - offset;
        if rem > 0 {
            self.buffer[..rem].copy_from_slice(&data[offset..]);
            self.buffer_len = rem;
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;

        if self.buffer_len > 56 {
            for b in &mut self.buffer[self.buffer_len..64] {
                *b = 0;
            }
            let block = self.buffer;
            Self::compress(&mut self.state, &block);
            self.buffer_len = 0;
        }

        for b in &mut self.buffer[self.buffer_len..56] {
            *b = 0;
        }
        self.buffer[56..64].copy_from_slice(&self.total_bits.to_be_bytes());
        let final_block = self.buffer;
        Self::compress(&mut self.state, &final_block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

pub fn sha256_file(path: &Path) -> io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_BUF_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

/* ---------- Filtering, Deduplication & Safe Copy Ingestion ---------- */

pub fn is_pruned_dir(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.starts_with('.') {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    PRUNED_DIR_NAMES.contains(&lower.as_str())
}

pub fn is_ignored_temp_or_hidden(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return true;
    }
    if trimmed.starts_with('.') || trimmed.starts_with("~$") {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    matches!(lower.as_str(), ".ds_store" | "thumbs.db" | "desktop.ini")
        || lower.ends_with(".tmp")
        || lower.ends_with(".part")
        || lower.ends_with(".crdownload")
}

pub fn is_supported_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    SUPPORTED_EXTENSIONS.contains(&lower.as_str())
}

fn collect_existing_hashes(dir: &Path, depth: usize, hashes: &mut HashSet<[u8; 32]>) {
    if depth > MAX_WALK_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let path = entry.path();
        if file_type.is_dir() {
            if is_pruned_dir(&name) {
                continue;
            }
            collect_existing_hashes(&path, depth + 1, hashes);
        } else if file_type.is_file() {
            if is_ignored_temp_or_hidden(&name) || !is_supported_extension(&path) {
                continue;
            }
            if let Ok(digest) = sha256_file(&path) {
                hashes.insert(digest);
            }
        }
    }
}

fn resolve_non_colliding_destination(inbox_path: &Path, file_name: &str) -> (PathBuf, String) {
    let direct = inbox_path.join(file_name);
    if !direct.exists() {
        return (direct, file_name.to_string());
    }

    let name_path = Path::new(file_name);
    let stem = name_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(file_name);
    let ext = name_path.extension().and_then(|e| e.to_str());

    let mut counter: usize = 1;
    loop {
        let candidate_name = match ext {
            Some(e) if !e.is_empty() => format!("{stem} ({counter}).{e}"),
            _ => format!("{stem} ({counter})"),
        };
        let candidate_path = inbox_path.join(&candidate_name);
        if !candidate_path.exists() {
            return (candidate_path, candidate_name);
        }
        counter += 1;
    }
}

fn ingest_single_file(
    src: &Path,
    inbox_path: &Path,
    canonical_inbox: Option<&Path>,
    existing_hashes: &mut HashSet<[u8; 32]>,
    summary: &mut IngestSummary,
) {
    let Some(file_name_os) = src.file_name() else {
        summary.skipped_unsupported += 1;
        return;
    };
    let file_name = file_name_os.to_string_lossy().to_string();

    if is_ignored_temp_or_hidden(&file_name) {
        summary.skipped_unsupported += 1;
        return;
    }

    if let (Some(canon_inbox), Ok(canon_src)) = (canonical_inbox, fs::canonicalize(src)) {
        if canon_src.starts_with(canon_inbox) {
            summary.skipped_duplicate += 1;
            return;
        }
    }

    if !is_supported_extension(src) {
        summary.skipped_unsupported += 1;
        return;
    }

    let digest = match sha256_file(src) {
        Ok(d) => d,
        Err(err) => {
            summary
                .errors
                .push(format!("{}: không thể đọc/băm SHA-256 ({err})", src.display()));
            return;
        }
    };

    if existing_hashes.contains(&digest) {
        summary.skipped_duplicate += 1;
        return;
    }

    let (dst_path, final_name) = resolve_non_colliding_destination(inbox_path, &file_name);
    if let Err(err) = fs::copy(src, &dst_path) {
        summary
            .errors
            .push(format!("{}: sao chép thất bại ({err})", src.display()));
        return;
    }

    existing_hashes.insert(digest);
    summary.added += 1;
    summary.added_files.push(final_name);
}

fn walk_and_ingest_dir(
    dir: &Path,
    depth: usize,
    inbox_path: &Path,
    canonical_inbox: Option<&Path>,
    existing_hashes: &mut HashSet<[u8; 32]>,
    summary: &mut IngestSummary,
) {
    if depth > MAX_WALK_DEPTH {
        return;
    }

    if let (Some(canon_inbox), Ok(canon_dir)) = (canonical_inbox, fs::canonicalize(dir)) {
        if canon_dir == canon_inbox || canon_dir.starts_with(canon_inbox) {
            return;
        }
    }

    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(err) => {
            summary
                .errors
                .push(format!("{}: không thể đọc thư mục ({err})", dir.display()));
            return;
        }
    };

    let mut child_paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    child_paths.sort();

    for path in child_paths {
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            summary.skipped_unsupported += 1;
            continue;
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();

        if meta.is_dir() {
            // Prune non-study/system/environment directories before descending into children.
            if is_pruned_dir(&name) {
                continue;
            }
            walk_and_ingest_dir(
                &path,
                depth + 1,
                inbox_path,
                canonical_inbox,
                existing_hashes,
                summary,
            );
        } else if meta.is_file() {
            ingest_single_file(&path, inbox_path, canonical_inbox, existing_hashes, summary);
        }
    }
}

pub fn ingest_to_inbox_sync(paths: Vec<String>, inbox_dir: String) -> Result<IngestSummary, String> {
    let trimmed_inbox = inbox_dir.trim();
    if trimmed_inbox.is_empty() {
        return Err("Đường dẫn thư mục Inbox không được để trống.".to_string());
    }

    let inbox_path = PathBuf::from(trimmed_inbox);
    fs::create_dir_all(&inbox_path)
        .map_err(|e| format!("Không thể tạo thư mục Inbox '{}': {e}", inbox_path.display()))?;

    let canonical_inbox = fs::canonicalize(&inbox_path).ok();
    let mut existing_hashes: HashSet<[u8; 32]> = HashSet::new();
    collect_existing_hashes(&inbox_path, 0, &mut existing_hashes);

    let mut summary = IngestSummary {
        added: 0,
        skipped_duplicate: 0,
        skipped_unsupported: 0,
        errors: Vec::new(),
        added_files: Vec::new(),
    };

    for raw in paths {
        let cleaned = raw.trim();
        if cleaned.is_empty() {
            continue;
        }
        let src = PathBuf::from(cleaned);
        let meta = match fs::symlink_metadata(&src) {
            Ok(m) => m,
            Err(err) => {
                summary
                    .errors
                    .push(format!("{cleaned}: đường dẫn không tồn tại ({err})"));
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            summary.skipped_unsupported += 1;
            continue;
        }
        if meta.is_dir() {
            walk_and_ingest_dir(
                &src,
                0,
                &inbox_path,
                canonical_inbox.as_deref(),
                &mut existing_hashes,
                &mut summary,
            );
        } else if meta.is_file() {
            ingest_single_file(
                &src,
                &inbox_path,
                canonical_inbox.as_deref(),
                &mut existing_hashes,
                &mut summary,
            );
        }
    }

    Ok(summary)
}

fn walk_list_inbox_dir(
    dir: &Path,
    rel_prefix: &str,
    depth: usize,
    total_count: &mut usize,
    pruned_dirs_count: &mut usize,
    entries: &mut Vec<InboxFileEntry>,
) {
    if depth > MAX_WALK_DEPTH {
        return;
    }
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };

    let mut subdirs: Vec<(PathBuf, String)> = Vec::new();
    let mut local_files: Vec<(String, PathBuf, u64)> = Vec::new();

    for item in read_dir.flatten() {
        let Ok(file_type) = item.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        let name = item.file_name().to_string_lossy().to_string();
        let path = item.path();

        if file_type.is_dir() {
            if is_pruned_dir(&name) {
                *pruned_dirs_count += 1;
                continue;
            }
            let child_rel = if rel_prefix.is_empty() {
                name
            } else {
                format!("{rel_prefix}/{name}")
            };
            subdirs.push((path, child_rel));
            continue;
        }

        if !file_type.is_file() {
            continue;
        }
        if is_ignored_temp_or_hidden(&name) || !is_supported_extension(&path) {
            continue;
        }

        *total_count += 1;
        if entries.len() < MAX_LIST_FILES {
            let size_bytes = item.metadata().map(|m| m.len()).unwrap_or(0);
            let display_name = if rel_prefix.is_empty() {
                name
            } else {
                format!("{rel_prefix}/{name}")
            };
            local_files.push((display_name, path, size_bytes));
        }
    }

    local_files.sort_by(|a, b| a.0.to_ascii_lowercase().cmp(&b.0.to_ascii_lowercase()));
    for (display_name, path, size_bytes) in local_files {
        if entries.len() >= MAX_LIST_FILES {
            break;
        }
        entries.push(InboxFileEntry {
            name: display_name,
            path: path.to_string_lossy().to_string(),
            size_bytes,
        });
    }

    subdirs.sort_by(|a, b| a.1.to_ascii_lowercase().cmp(&b.1.to_ascii_lowercase()));
    for (subdir, child_rel) in subdirs {
        walk_list_inbox_dir(
            &subdir,
            &child_rel,
            depth + 1,
            total_count,
            pruned_dirs_count,
            entries,
        );
    }
}

pub fn list_inbox_files_sync(inbox_dir: String) -> Result<InboxFilesListing, String> {
    let trimmed = inbox_dir.trim();
    if trimmed.is_empty() {
        return Ok(InboxFilesListing {
            total_count: 0,
            pruned_dirs_count: 0,
            files: Vec::new(),
        });
    }
    let inbox_path = PathBuf::from(trimmed);
    if !inbox_path.is_dir() {
        return Ok(InboxFilesListing {
            total_count: 0,
            pruned_dirs_count: 0,
            files: Vec::new(),
        });
    }

    // Verify top-level inbox directory is readable before walking.
    fs::read_dir(&inbox_path)
        .map_err(|e| format!("Không thể đọc thư mục Inbox '{}': {e}", inbox_path.display()))?;

    let mut total_count: usize = 0;
    let mut pruned_dirs_count: usize = 0;
    let mut files: Vec<InboxFileEntry> = Vec::new();
    walk_list_inbox_dir(
        &inbox_path,
        "",
        0,
        &mut total_count,
        &mut pruned_dirs_count,
        &mut files,
    );
    files.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    files.truncate(MAX_LIST_FILES);

    Ok(InboxFilesListing {
        total_count,
        pruned_dirs_count,
        files,
    })
}

fn sanitize_markdown_stem(raw_title: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in raw_title.trim().chars() {
        let invalid = matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
            || ch.is_control();
        if invalid || ch.is_whitespace() {
            if !out.is_empty() && !last_dash {
                out.push('-');
                last_dash = true;
            }
            continue;
        }
        if ch == '.' && out.is_empty() {
            continue;
        }
        out.push(ch);
        last_dash = ch == '-';
        if out.chars().count() >= 64 {
            break;
        }
    }
    let cleaned = out.trim_matches(|c| c == '-' || c == '_' || c == '.').to_string();
    let upper = cleaned.to_ascii_uppercase();
    let is_reserved = matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    );
    if cleaned.is_empty() || is_reserved {
        "web-note".to_string()
    } else {
        cleaned
    }
}

pub fn save_web_note_to_inbox_sync(
    inbox_dir: String,
    title: String,
    content: String,
) -> Result<SavedWebNoteResult, String> {
    let trimmed_inbox = inbox_dir.trim();
    if trimmed_inbox.is_empty() {
        return Err("Đường dẫn thư mục Inbox không được để trống.".to_string());
    }
    if content.trim().is_empty() {
        return Err("Nội dung ghi chú không được để trống.".to_string());
    }

    let inbox_path = PathBuf::from(trimmed_inbox);
    fs::create_dir_all(&inbox_path)
        .map_err(|e| format!("Không thể tạo thư mục Inbox '{}': {e}", inbox_path.display()))?;

    let stem = sanitize_markdown_stem(&title);
    let base_filename = format!("{stem}.md");

    // Atomic create_new loop guarantees zero overwrites even under concurrent saves.
    let mut attempt: usize = 0;
    loop {
        let candidate_name = if attempt == 0 {
            base_filename.clone()
        } else {
            format!("{stem} ({attempt}).md")
        };
        let candidate_path = inbox_path.join(&candidate_name);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate_path)
        {
            Ok(mut file) => {
                file.write_all(content.as_bytes()).map_err(|e| {
                    format!(
                        "Không thể ghi tệp ghi chú '{}': {e}",
                        candidate_path.display()
                    )
                })?;
                return Ok(SavedWebNoteResult {
                    filename: candidate_name,
                    saved_path: candidate_path.to_string_lossy().to_string(),
                    inbox_dir: inbox_path.to_string_lossy().to_string(),
                });
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                attempt += 1;
            }
            Err(err) => {
                return Err(format!(
                    "Không thể tạo tệp ghi chú '{}': {err}",
                    candidate_path.display()
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "scholardesk_inbox_test_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn hex_digest(bytes: &[u8]) -> String {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    }

    #[test]
    fn test_sha256_matches_nist_vectors() {
        assert_eq!(
            hex_digest(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_digest(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_digest(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_ingest_skips_sha256_duplicates_and_preserves_originals() {
        let root = make_temp_test_dir("dup");
        let src_dir = root.join("src");
        let inbox_dir = root.join("inbox");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&inbox_dir).unwrap();

        let existing = inbox_dir.join("existing.txt");
        fs::write(&existing, b"Dijkstra shortest path lecture notes").unwrap();

        // Exact same content under a different filename -> must be skipped as duplicate
        let dup_other_name = src_dir.join("copy_of_notes.txt");
        fs::write(&dup_other_name, b"Dijkstra shortest path lecture notes").unwrap();

        // Unique file + second copy of that same unique file in the same batch
        let fresh1 = src_dir.join("graph_theory.md");
        let fresh2 = src_dir.join("graph_theory_dup.md");
        fs::write(&fresh1, b"Bellman-Ford detects negative weight cycles").unwrap();
        fs::write(&fresh2, b"Bellman-Ford detects negative weight cycles").unwrap();

        let summary = ingest_to_inbox_sync(
            vec![
                dup_other_name.to_string_lossy().to_string(),
                fresh1.to_string_lossy().to_string(),
                fresh2.to_string_lossy().to_string(),
            ],
            inbox_dir.to_string_lossy().to_string(),
        )
        .expect("ingest should succeed");

        assert_eq!(summary.added, 1);
        assert_eq!(summary.skipped_duplicate, 2);
        assert_eq!(summary.skipped_unsupported, 0);
        assert!(summary.errors.is_empty());
        assert_eq!(summary.added_files, vec!["graph_theory.md".to_string()]);

        // Originals must NEVER be deleted
        assert!(dup_other_name.is_file());
        assert!(fresh1.is_file());
        assert!(fresh2.is_file());
        assert!(inbox_dir.join("graph_theory.md").is_file());
        assert!(!inbox_dir.join("copy_of_notes.txt").exists());
        assert!(!inbox_dir.join("graph_theory_dup.md").exists());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_ingest_collision_auto_renames_same_name_different_content() {
        let root = make_temp_test_dir("collision");
        let src_a = root.join("a");
        let src_b = root.join("b");
        let inbox_dir = root.join("inbox");
        fs::create_dir_all(&src_a).unwrap();
        fs::create_dir_all(&src_b).unwrap();
        fs::create_dir_all(&inbox_dir).unwrap();

        fs::write(inbox_dir.join("lecture.pdf"), b"%PDF-1.4 version 0").unwrap();
        let file_a = src_a.join("lecture.pdf");
        let file_b = src_b.join("lecture.pdf");
        fs::write(&file_a, b"%PDF-1.4 version 1").unwrap();
        fs::write(&file_b, b"%PDF-1.4 version 2").unwrap();

        let summary = ingest_to_inbox_sync(
            vec![
                file_a.to_string_lossy().to_string(),
                file_b.to_string_lossy().to_string(),
            ],
            inbox_dir.to_string_lossy().to_string(),
        )
        .expect("ingest should succeed");

        assert_eq!(summary.added, 2);
        assert_eq!(summary.skipped_duplicate, 0);
        assert!(summary.errors.is_empty());
        assert_eq!(
            summary.added_files,
            vec!["lecture (1).pdf".to_string(), "lecture (2).pdf".to_string()]
        );

        // Existing inbox file must remain untouched
        assert_eq!(fs::read(inbox_dir.join("lecture.pdf")).unwrap(), b"%PDF-1.4 version 0");
        assert_eq!(
            fs::read(inbox_dir.join("lecture (1).pdf")).unwrap(),
            b"%PDF-1.4 version 1"
        );
        assert_eq!(
            fs::read(inbox_dir.join("lecture (2).pdf")).unwrap(),
            b"%PDF-1.4 version 2"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_ingest_filters_temp_hidden_and_unsupported_files_recursively() {
        let root = make_temp_test_dir("filter");
        let drop_folder = root.join("course_dump");
        let sub_folder = drop_folder.join("week02");
        let git_folder = drop_folder.join(".git");
        let inbox_dir = root.join("inbox");
        fs::create_dir_all(&sub_folder).unwrap();
        fs::create_dir_all(&git_folder).unwrap();
        fs::create_dir_all(&inbox_dir).unwrap();

        // Ignored temp/hidden/unsupported files
        fs::write(drop_folder.join("~$temp_word.docx"), b"lock").unwrap();
        fs::write(drop_folder.join(".DS_Store"), b"mac").unwrap();
        fs::write(drop_folder.join("Thumbs.db"), b"win").unwrap();
        fs::write(drop_folder.join("archive.zip"), b"PK").unwrap();
        fs::write(git_folder.join("notes.txt"), b"should not recurse into .git").unwrap();

        // Valid supported files across root + nested folder
        fs::write(drop_folder.join("main.py"), b"print('hello')").unwrap();
        fs::write(sub_folder.join("slides.pptx"), b"pptx-bytes").unwrap();

        let summary = ingest_to_inbox_sync(
            vec![drop_folder.to_string_lossy().to_string()],
            inbox_dir.to_string_lossy().to_string(),
        )
        .expect("ingest should succeed");

        assert_eq!(summary.added, 2);
        assert_eq!(summary.skipped_duplicate, 0);
        assert_eq!(summary.skipped_unsupported, 4);
        assert!(summary.errors.is_empty());
        assert_eq!(
            summary.added_files,
            vec!["main.py".to_string(), "slides.pptx".to_string()]
        );

        assert!(!inbox_dir.join("~$temp_word.docx").exists());
        assert!(!inbox_dir.join(".DS_Store").exists());
        assert!(!inbox_dir.join("Thumbs.db").exists());
        assert!(!inbox_dir.join("archive.zip").exists());
        assert!(!inbox_dir.join("notes.txt").exists());

        let listed = list_inbox_files_sync(inbox_dir.to_string_lossy().to_string()).unwrap();
        assert_eq!(listed.total_count, 2);
        assert_eq!(listed.files.len(), 2);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_list_inbox_files_recursively_discovers_nested_and_prunes_system_dirs() {
        let root = make_temp_test_dir("recursive_list");
        let inbox_dir = root.join("inbox");
        let nested_course = inbox_dir.join("semester_1").join("algorithms");
        let node_mods = inbox_dir.join("project").join("node_modules").join("pkg");
        let git_dir = inbox_dir.join(".git").join("objects");
        let venv_dir = inbox_dir.join(".venv").join("lib").join("site-packages");
        let target_dir = inbox_dir.join("rust_app").join("target").join("debug");

        fs::create_dir_all(&nested_course).unwrap();
        fs::create_dir_all(&node_mods).unwrap();
        fs::create_dir_all(&git_dir).unwrap();
        fs::create_dir_all(&venv_dir).unwrap();
        fs::create_dir_all(&target_dir).unwrap();

        // Valid nested study files
        fs::write(inbox_dir.join("root_syllabus.md"), b"# Syllabus").unwrap();
        fs::write(nested_course.join("dp_lecture.pdf"), b"%PDF-1.4 fake").unwrap();
        fs::write(inbox_dir.join("project").join("notes.txt"), b"study notes").unwrap();

        // Ignored temp/hidden/unsupported files
        fs::write(inbox_dir.join("~$lock.docx"), b"temp").unwrap();
        fs::write(inbox_dir.join("Thumbs.db"), b"win").unwrap();
        fs::write(nested_course.join("diagram.png"), b"png").unwrap();
        fs::write(nested_course.join("installer.exe"), b"mz").unwrap();

        // Study-looking files hidden inside pruned system/build directories (MUST NOT be listed)
        fs::write(node_mods.join("README.md"), b"npm readme").unwrap();
        fs::write(git_dir.join("commit.txt"), b"git obj").unwrap();
        fs::write(venv_dir.join("helper.py"), b"venv file").unwrap();
        fs::write(target_dir.join("build.rs"), b"target build").unwrap();

        let listing = list_inbox_files_sync(inbox_dir.to_string_lossy().to_string())
            .expect("recursive inbox listing should succeed");

        assert_eq!(listing.total_count, 3);
        assert_eq!(listing.pruned_dirs_count, 4);
        assert_eq!(listing.files.len(), 3);

        let names: Vec<String> = listing.files.iter().map(|f| f.name.clone()).collect();
        assert_eq!(
            names,
            vec![
                "project/notes.txt".to_string(),
                "root_syllabus.md".to_string(),
                "semester_1/algorithms/dp_lecture.pdf".to_string(),
            ]
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_save_web_note_to_inbox_collision_free_and_sanitizes_title() {
        let root = make_temp_test_dir("web_note");
        let inbox_dir = root.join("inbox");
        let inbox_str = inbox_dir.to_string_lossy().to_string();

        let first = save_web_note_to_inbox_sync(
            inbox_str.clone(),
            "Dijkstra: Shortest/Path? *Algorithm*".to_string(),
            "# Note 1\nContent A".to_string(),
        )
        .expect("first save should succeed");
        assert!(first.filename.ends_with(".md"));
        assert!(!first.filename.contains(':'));
        assert!(!first.filename.contains('*'));
        assert!(!first.filename.contains('/'));

        let second = save_web_note_to_inbox_sync(
            inbox_str.clone(),
            "Dijkstra: Shortest/Path? *Algorithm*".to_string(),
            "# Note 2\nContent B".to_string(),
        )
        .expect("second save should auto-suffix without overwriting");
        assert_ne!(first.filename, second.filename);
        assert!(second.filename.ends_with(" (1).md"));

        // Verify original file was never overwritten
        assert_eq!(
            fs::read_to_string(&first.saved_path).unwrap(),
            "# Note 1\nContent A"
        );
        assert_eq!(
            fs::read_to_string(&second.saved_path).unwrap(),
            "# Note 2\nContent B"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
