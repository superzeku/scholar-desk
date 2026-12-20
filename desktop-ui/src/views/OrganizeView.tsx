import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiClientError,
  getFileOpsHistory,
  getIndexStatus,
  getTriageStatus,
  postIndex,
  postIndexCancel,
  postTriageApprove,
  postTriageCancel,
  postTriageExecute,
  postTriageTopicPreview,
  postTriageUndo,
} from "../api/client";
import {
  ingestToInbox,
  isTauriRuntime,
  listInboxFiles,
  onWebviewDragDrop,
  pickInboxDirectory,
  pickStudyFiles,
  pickStudyFolders,
  type InboxFileEntry,
  type IngestSummary,
} from "../api/tauriBridge";
import type {
  FileOpHistoryEntry,
  FileOpResult,
  IndexStatusResponse,
  SkippedFileError,
  TopicProposalItem,
  TriageStatusResponse,
  TriageTopicPreviewResponse,
} from "../api/types";
import { LeanVerdictBadge } from "../components/Badge";
import {
  FilePlusIcon,
  FolderOpenIcon,
  FolderPlusIcon,
  RefreshIcon,
  StopCircleIcon,
  UploadCloudIcon,
} from "../components/Icons";
import type { LocalSettings } from "../utils/storage";

interface OrganizeViewProps {
  apiBase: string;
  llmUrl: string;
  settings: LocalSettings;
  healthVaultRoot: string;
  healthDocumentCount?: number | null;
  healthChunkCount?: number | null;
  onUpdateSettings: (next: LocalSettings) => void;
  onVaultChanged?: () => void;
}

function joinFsPath(base: string, leaf: string): string {
  const clean = base.replace(/[\\/]+$/, "");
  if (!clean) {
    return leaf;
  }
  const sep = clean.includes("\\") ? "\\" : "/";
  return `${clean}${sep}${leaf}`;
}

function computeVaultRelativePath(vaultRoot: string, targetDir: string): string | null {
  const normVault = vaultRoot.trim().replace(/\\/g, "/").replace(/\/+$/, "");
  const normTarget = targetDir.trim().replace(/\\/g, "/").replace(/\/+$/, "");
  if (!normVault || !normTarget) {
    return null;
  }
  const lowerVault = normVault.toLowerCase();
  const lowerTarget = normTarget.toLowerCase();
  if (lowerTarget === lowerVault) {
    return "";
  }
  if (lowerTarget.startsWith(`${lowerVault}/`)) {
    return normTarget.slice(normVault.length + 1);
  }
  return null;
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function OrganizeView({
  apiBase,
  llmUrl,
  settings,
  healthVaultRoot,
  healthDocumentCount = null,
  healthChunkCount = null,
  onUpdateSettings,
  onVaultChanged,
}: OrganizeViewProps) {
  const tauriMode = isTauriRuntime();
  const effectiveVaultRoot = settings.vaultPath.trim() || healthVaultRoot.trim();
  const defaultInboxDir = useMemo(
    () => (effectiveVaultRoot ? joinFsPath(effectiveVaultRoot, "inbox") : ""),
    [effectiveVaultRoot]
  );
  const effectiveInboxDir = settings.inboxPath.trim() || defaultInboxDir;
  const isCustomInbox = Boolean(settings.inboxPath.trim());
  const inboxVaultRelPath = useMemo(
    () => computeVaultRelativePath(effectiveVaultRoot, effectiveInboxDir),
    [effectiveInboxDir, effectiveVaultRoot]
  );

  const [sourceDir, setSourceDir] = useState<string>(() => inboxVaultRelPath ?? "inbox");
  const [scanInboxMode, setScanInboxMode] = useState<boolean>(true);
  const [renameFiles, setRenameFiles] = useState(false);
  const [useLlm, setUseLlm] = useState(false);
  const [autoIndexAfterCommit, setAutoIndexAfterCommit] = useState(true);

  const [loadingPreview, setLoadingPreview] = useState(false);
  const [cancellingPreview, setCancellingPreview] = useState(false);
  const [triageStatus, setTriageStatus] = useState<TriageStatusResponse | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [previewWarnings, setPreviewWarnings] = useState<SkippedFileError[]>([]);
  const [proposals, setProposals] = useState<TopicProposalItem[]>([]);
  const [alreadyOrganized, setAlreadyOrganized] = useState<number | null>(null);
  const [previewTotalCandidates, setPreviewTotalCandidates] = useState<number | null>(null);
  const [previewTruncated, setPreviewTruncated] = useState(false);
  const [previewPrunedDirs, setPreviewPrunedDirs] = useState<number>(0);
  const [hasLoadedPreview, setHasLoadedPreview] = useState(false);
  const lastHandledTriageJobKeyRef = useRef<string | null>(null);

  // Inbox drag-and-drop & ingestion state
  const [isDragging, setIsDragging] = useState(false);
  const [ingesting, setIngesting] = useState(false);
  const [ingestSummary, setIngestSummary] = useState<IngestSummary | null>(null);
  const [ingestError, setIngestError] = useState<string | null>(null);
  const [inboxFiles, setInboxFiles] = useState<InboxFileEntry[]>([]);
  const [inboxTotalCount, setInboxTotalCount] = useState<number>(0);
  const [inboxPrunedDirsCount, setInboxPrunedDirsCount] = useState<number>(0);
  const [loadingInboxFiles, setLoadingInboxFiles] = useState(false);

  // Ring-4 HITL Confirmation Modal state (single or batch)
  const [pendingCommitItems, setPendingCommitItems] = useState<TopicProposalItem[]>([]);
  const [executing, setExecuting] = useState(false);
  const [execError, setExecError] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  // Non-blocking Vault Indexing state (POST /index + GET /index/status + POST /index/cancel)
  const [indexing, setIndexing] = useState(false);
  const [cancellingIndex, setCancellingIndex] = useState(false);
  const [indexStatus, setIndexStatus] = useState<IndexStatusResponse | null>(null);
  const [indexNotice, setIndexNotice] = useState<string | null>(null);
  const [indexError, setIndexError] = useState<string | null>(null);
  const lastHandledJobKeyRef = useRef<string | null>(null);

  // Real undo state backed by GET /file-ops/history & POST /triage/undo
  const [latestCommittedOp, setLatestCommittedOp] = useState<FileOpHistoryEntry | null>(null);
  const [undoing, setUndoing] = useState(false);

  // Keep sourceDir synchronized when inbox path changes.
  useEffect(() => {
    if (inboxVaultRelPath !== null) {
      setSourceDir(inboxVaultRelPath || "inbox");
    }
  }, [inboxVaultRelPath]);

  const refreshLatestCommitted = useCallback(async () => {
    try {
      const hist = await getFileOpsHistory(10, apiBase);
      const committed =
        hist.operations.find((op) => op.status === "COMMITTED" && op.op_type !== "rollback") ??
        null;
      setLatestCommittedOp(committed);
    } catch {
      setLatestCommittedOp(null);
    }
  }, [apiBase]);

  const refreshInboxFiles = useCallback(async () => {
    if (!tauriMode || !effectiveInboxDir) {
      setInboxFiles([]);
      setInboxTotalCount(0);
      setInboxPrunedDirsCount(0);
      return;
    }
    setLoadingInboxFiles(true);
    try {
      const listing = await listInboxFiles(effectiveInboxDir);
      setInboxFiles(listing.files);
      setInboxTotalCount(listing.total_count);
      setInboxPrunedDirsCount(listing.pruned_dirs_count);
    } catch {
      setInboxFiles([]);
      setInboxTotalCount(0);
      setInboxPrunedDirsCount(0);
    } finally {
      setLoadingInboxFiles(false);
    }
  }, [effectiveInboxDir, tauriMode]);

  useEffect(() => {
    void refreshLatestCommitted();
  }, [refreshLatestCommitted]);

  useEffect(() => {
    void refreshInboxFiles();
  }, [refreshInboxFiles]);

  const applyIndexStatusSnapshot = useCallback(
    (snap: IndexStatusResponse, notifyTerminal: boolean) => {
      setIndexStatus(snap);
      if (snap.running || snap.status === "running") {
        setIndexing(true);
        return;
      }

      setIndexing(false);
      setCancellingIndex(false);

      const terminalKey = `${snap.job_id ?? "none"}:${snap.status}`;
      if (!notifyTerminal || lastHandledJobKeyRef.current === terminalKey) {
        return;
      }
      lastHandledJobKeyRef.current = terminalKey;

      const elapsedSec = (snap.elapsed_ms / 1000).toFixed(2);
      const prunedSuffix =
        snap.pruned_dirs_count > 0
          ? ` · Đã bỏ qua ${snap.pruned_dirs_count} thư mục hệ thống`
          : "";

      if (snap.status === "done") {
        setIndexError(null);
        setIndexNotice(
          `Lập chỉ mục Vault hoàn tất trong ${elapsedSec}s: ${snap.indexed_files} tài liệu mới, ` +
            `${snap.reindexed_files} cập nhật, ${snap.skipped_files} không đổi · ` +
            `+${snap.chunks_created} đoạn mới (tổng ${snap.total_chunks} đoạn sẵn sàng hỏi đáp${prunedSuffix}).`
        );
        onVaultChanged?.();
      } else if (snap.status === "cancelled") {
        setIndexError(null);
        setIndexNotice(
          `Đã dừng lập chỉ mục theo yêu cầu sau ${elapsedSec}s (${snap.processed_files}/${snap.total_files} tệp · ` +
            `${snap.indexed_files} mới, ${snap.skipped_files} không đổi · tổng ${snap.total_chunks} đoạn).`
        );
        onVaultChanged?.();
      } else if (snap.status === "error") {
        setIndexNotice(null);
        setIndexError(
          snap.error
            ? `Lập chỉ mục thất bại: ${snap.error}`
            : "Lập chỉ mục Vault gặp sự cố trên máy chủ cục bộ."
        );
      }
    },
    [onVaultChanged]
  );

  // Auto-resume polling if a background indexing job is already running when returning to this tab.
  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    void getIndexStatus(apiBase, controller.signal)
      .then((snap) => {
        if (!active) {
          return;
        }
        applyIndexStatusSnapshot(snap, false);
      })
      .catch(() => {
        // Ignore initial status probe failure if backend is still starting.
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [apiBase, applyIndexStatusSnapshot]);

  // Poll GET /index/status every 1.5s while background indexing is active.
  useEffect(() => {
    if (!indexing) {
      return;
    }
    let active = true;
    let inFlight = false;
    const poll = async () => {
      if (!active || inFlight) {
        return;
      }
      inFlight = true;
      try {
        const snap = await getIndexStatus(apiBase);
        if (!active) {
          return;
        }
        applyIndexStatusSnapshot(snap, true);
      } catch (err: unknown) {
        if (!active) {
          return;
        }
        if (err instanceof ApiClientError && err.isOffline) {
          setIndexing(false);
          setCancellingIndex(false);
          setIndexError(err.userMessageVi);
        }
      } finally {
        inFlight = false;
      }
    };

    const intervalId = window.setInterval(() => {
      void poll();
    }, 1500);

    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, [apiBase, applyIndexStatusSnapshot, indexing]);

  const runVaultIndex = useCallback(
    async (force = false) => {
      if (indexing) {
        return;
      }
      setIndexing(true);
      setCancellingIndex(false);
      setIndexError(null);
      setIndexNotice(null);
      lastHandledJobKeyRef.current = null;
      try {
        await postIndex({ force, async_mode: true }, apiBase);
        const snap = await getIndexStatus(apiBase);
        applyIndexStatusSnapshot(snap, true);
      } catch (err: unknown) {
        setIndexing(false);
        if (err instanceof ApiClientError) {
          setIndexError(err.userMessageVi);
        } else {
          setIndexError("Không thể khởi chạy lập chỉ mục Vault từ máy chủ cục bộ.");
        }
      }
    },
    [apiBase, applyIndexStatusSnapshot, indexing]
  );

  const handleCancelIndex = useCallback(async () => {
    if (!indexing || cancellingIndex) {
      return;
    }
    setCancellingIndex(true);
    try {
      await postIndexCancel(apiBase);
    } catch {
      setCancellingIndex(false);
    }
  }, [apiBase, cancellingIndex, indexing]);

  const applyTriagePreviewResult = useCallback((res: TriageTopicPreviewResponse) => {
    setProposals(res.proposals);
    setAlreadyOrganized(res.already_organized);
    setPreviewTotalCandidates(
      typeof res.total_candidates === "number" ? res.total_candidates : res.proposals.length
    );
    setPreviewTruncated(Boolean(res.truncated));
    setPreviewPrunedDirs(typeof res.pruned_dirs_count === "number" ? res.pruned_dirs_count : 0);
    const combinedWarnings: SkippedFileError[] = [];
    const seenWarnPaths = new Set<string>();
    for (const item of [...(res.skipped_errors ?? []), ...(res.warnings ?? [])]) {
      const warnKey = `${item.path}:${item.reason}`;
      if (!seenWarnPaths.has(warnKey)) {
        seenWarnPaths.add(warnKey);
        combinedWarnings.push(item);
      }
    }
    setPreviewWarnings(combinedWarnings);
    setHasLoadedPreview(true);
  }, []);

  const applyTriageStatusSnapshot = useCallback(
    (snap: TriageStatusResponse, notifyTerminal: boolean) => {
      setTriageStatus(snap);
      if (snap.running || snap.status === "running") {
        setLoadingPreview(true);
        return;
      }

      setLoadingPreview(false);
      setCancellingPreview(false);

      const terminalKey = `${snap.job_id ?? "none"}:${snap.status}`;
      if (!notifyTerminal) {
        if (snap.status === "done" && snap.result && !hasLoadedPreview) {
          applyTriagePreviewResult(snap.result);
        }
        return;
      }
      if (lastHandledTriageJobKeyRef.current === terminalKey) {
        return;
      }
      lastHandledTriageJobKeyRef.current = terminalKey;

      if (snap.status === "done" && snap.result) {
        setPreviewError(null);
        applyTriagePreviewResult(snap.result);
      } else if (snap.status === "cancelled") {
        setPreviewError(null);
        if (snap.result) {
          applyTriagePreviewResult(snap.result);
        }
        setStatusNotice(
          `Đã dừng quét Dry-Run sau ${(snap.elapsed_ms / 1000).toFixed(2)}s (${snap.processed_files}/${snap.total_files} tệp).`
        );
      } else if (snap.status === "error") {
        setProposals([]);
        setAlreadyOrganized(null);
        setPreviewError(
          snap.error
            ? `Quét Dry-Run thất bại: ${snap.error}`
            : "Không thể quét đề xuất sắp xếp tệp từ máy chủ cục bộ."
        );
      }
    },
    [applyTriagePreviewResult, hasLoadedPreview]
  );

  // Auto-resume polling if a background Dry-Run preview job is active when returning to this tab.
  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    void getTriageStatus(apiBase, controller.signal)
      .then((snap) => {
        if (!active) {
          return;
        }
        applyTriageStatusSnapshot(snap, false);
      })
      .catch(() => {
        // Ignore initial status probe failure if backend is still starting.
      });
    return () => {
      active = false;
      controller.abort();
    };
  }, [apiBase, applyTriageStatusSnapshot]);

  // Poll GET /triage/status every 1s while async Dry-Run preview is active.
  useEffect(() => {
    if (!loadingPreview) {
      return;
    }
    let active = true;
    let inFlight = false;
    const poll = async () => {
      if (!active || inFlight) {
        return;
      }
      inFlight = true;
      try {
        const snap = await getTriageStatus(apiBase);
        if (!active) {
          return;
        }
        applyTriageStatusSnapshot(snap, true);
      } catch (err: unknown) {
        if (!active) {
          return;
        }
        if (err instanceof ApiClientError && err.isOffline) {
          setLoadingPreview(false);
          setCancellingPreview(false);
          setPreviewError(err.userMessageVi);
        }
      } finally {
        inFlight = false;
      }
    };

    const intervalId = window.setInterval(() => {
      void poll();
    }, 1000);

    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, [apiBase, applyTriageStatusSnapshot, loadingPreview]);

  const handleCancelPreview = useCallback(async () => {
    if (!loadingPreview || cancellingPreview) {
      return;
    }
    setCancellingPreview(true);
    try {
      await postTriageCancel(apiBase);
    } catch {
      setCancellingPreview(false);
    }
  }, [apiBase, cancellingPreview, loadingPreview]);

  const runPreview = useCallback(
    async (opts?: { overrideSourceDir?: string; overrideInboxDir?: string; useInbox?: boolean }) => {
      if (loadingPreview) {
        return;
      }
      const useInbox = opts?.useInbox !== undefined ? opts.useInbox : scanInboxMode;
      const activeInboxDir =
        opts?.overrideInboxDir !== undefined ? opts.overrideInboxDir : effectiveInboxDir;
      const activeSourceDir =
        opts?.overrideSourceDir !== undefined ? opts.overrideSourceDir : sourceDir;

      setLoadingPreview(true);
      setCancellingPreview(false);
      setPreviewError(null);
      setPreviewWarnings([]);
      setStatusNotice(null);
      lastHandledTriageJobKeyRef.current = null;
      try {
        const payload: {
          scope?: "inbox" | "vault" | "dir";
          source_dir?: string | null;
          inbox_dir?: string | null;
          rename: boolean;
          use_llm: boolean;
          llm_url: string | null;
          max_files: number;
          async_mode: boolean;
        } = {
          rename: renameFiles,
          use_llm: useLlm,
          llm_url: useLlm && llmUrl.trim() ? llmUrl.trim() : null,
          max_files: 200,
          async_mode: true,
        };

        if (useInbox && activeInboxDir.trim()) {
          payload.scope = "inbox";
          payload.inbox_dir = activeInboxDir.trim();
        } else {
          payload.source_dir = activeSourceDir.trim() || null;
        }

        const startRes = await postTriageTopicPreview(payload, apiBase);
        if ("proposals" in startRes) {
          applyTriagePreviewResult(startRes);
          setLoadingPreview(false);
          return;
        }
        const snap = await getTriageStatus(apiBase);
        applyTriageStatusSnapshot(snap, true);
      } catch (err: unknown) {
        setLoadingPreview(false);
        setCancellingPreview(false);
        setProposals([]);
        setAlreadyOrganized(null);
        if (err instanceof ApiClientError) {
          setPreviewError(err.userMessageVi);
        } else {
          setPreviewError("Không thể quét đề xuất sắp xếp tệp từ máy chủ cục bộ.");
        }
      }
    },
    [
      apiBase,
      applyTriagePreviewResult,
      applyTriageStatusSnapshot,
      effectiveInboxDir,
      llmUrl,
      loadingPreview,
      renameFiles,
      scanInboxMode,
      sourceDir,
      useLlm,
    ]
  );

  const runIngest = useCallback(
    async (paths: string[]) => {
      const cleaned = paths.map((p) => p.trim()).filter(Boolean);
      if (cleaned.length === 0 || ingesting) {
        return;
      }
      if (!tauriMode) {
        setIngestError(
          "Tính năng sao chép tệp/thư mục vào Inbox cần chạy trong ứng dụng desktop Tauri."
        );
        return;
      }
      if (!effectiveInboxDir) {
        setIngestError(
          "Chưa xác định được thư mục Inbox. Hãy chọn thư mục Inbox hoặc cấu hình Vault trong tab Hệ thống."
        );
        return;
      }

      setIngesting(true);
      setIngestError(null);
      setIngestSummary(null);
      try {
        const summary = await ingestToInbox(cleaned, effectiveInboxDir);
        setIngestSummary(summary);
        await refreshInboxFiles();
        setScanInboxMode(true);
        await runPreview({ overrideInboxDir: effectiveInboxDir, useInbox: true });
      } catch (err: unknown) {
        setIngestError(
          err instanceof Error
            ? err.message
            : "Không thể sao chép tệp vào thư mục Inbox."
        );
      } finally {
        setIngesting(false);
      }
    },
    [effectiveInboxDir, ingesting, refreshInboxFiles, runPreview, tauriMode]
  );

  const runIngestRef = useRef(runIngest);
  runIngestRef.current = runIngest;

  // Native Tauri v2 drag-and-drop listener (`enter` / `over` / `drop` / `leave`).
  useEffect(() => {
    if (!tauriMode) {
      return;
    }
    let active = true;
    let unlisten: (() => void) | null = null;
    void onWebviewDragDrop((event) => {
      if (!active) {
        return;
      }
      if (event.type === "enter" || event.type === "over") {
        setIsDragging(true);
      } else if (event.type === "leave") {
        setIsDragging(false);
      } else if (event.type === "drop") {
        setIsDragging(false);
        void runIngestRef.current(event.paths);
      }
    })
      .then((fn) => {
        if (active) {
          unlisten = fn;
        } else {
          fn();
        }
      })
      .catch(() => {
        // Ignore listener errors if webview event API is unavailable.
      });

    return () => {
      active = false;
      if (unlisten) {
        unlisten();
      }
    };
  }, [tauriMode]);

  const handlePickFiles = async () => {
    const selected = await pickStudyFiles();
    if (selected.length > 0) {
      await runIngest(selected);
    }
  };

  const handlePickFolders = async () => {
    const selected = await pickStudyFolders();
    if (selected.length > 0) {
      await runIngest(selected);
    }
  };

  const handleChangeInboxDir = async () => {
    const selected = await pickInboxDirectory(effectiveInboxDir);
    if (!selected) {
      return;
    }
    onUpdateSettings({ ...settings, inboxPath: selected });
    setScanInboxMode(true);
    const rel = computeVaultRelativePath(effectiveVaultRoot, selected);
    if (rel !== null) {
      setSourceDir(rel);
    }
    setIngestSummary(null);
    setIngestError(null);
    await runPreview({ overrideInboxDir: selected, useInbox: true });
  };

  const handleResetInboxDir = () => {
    onUpdateSettings({ ...settings, inboxPath: "" });
    setScanInboxMode(true);
    setSourceDir("inbox");
    setIngestSummary(null);
    setIngestError(null);
  };

  // Safe browser fallback drag handlers when running outside Tauri desktop runtime.
  const handleBrowserDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    if (tauriMode) {
      return;
    }
    e.preventDefault();
    setIsDragging(true);
  };

  const handleBrowserDragLeave = () => {
    if (tauriMode) {
      return;
    }
    setIsDragging(false);
  };

  const handleBrowserDrop = (e: React.DragEvent<HTMLDivElement>) => {
    if (tauriMode) {
      return;
    }
    e.preventDefault();
    setIsDragging(false);
    setIngestError(
      "Trình duyệt web không cung cấp đường dẫn tệp gốc để sao chép cục bộ. Hãy dùng ứng dụng desktop ScholarDesk (Tauri) để kéo-thả trực tiếp."
    );
  };

  const allowedProposals = useMemo(
    () => proposals.filter((p) => p.preview.lean_verdict === "ALLOW" && !p.preview.collision),
    [proposals]
  );

  const openConfirmModal = (items: TopicProposalItem[]) => {
    if (items.length === 0) {
      return;
    }
    setPendingCommitItems(items);
    setExecError(null);
  };

  const closeConfirmModal = () => {
    if (executing) {
      return;
    }
    setPendingCommitItems([]);
    setExecError(null);
  };

  const handleConfirmExecute = async () => {
    if (pendingCommitItems.length === 0 || executing) {
      return;
    }

    setExecuting(true);
    setExecError(null);
    const succeededSrcs = new Set<string>();
    const committedSummaries: string[] = [];

    try {
      for (const item of pendingCommitItems) {
        const activeItemInbox = item.inbox_dir || (scanInboxMode && effectiveInboxDir ? effectiveInboxDir : null);
        // Step 1: Request single-use Ring-4 approval token bound to the exact verified diff
        // (SHA-256 is computed/verified strictly at Commit/staging time).
        const approved = await postTriageApprove(
          {
            src_rel_path: item.src_rel_path,
            dst_rel_path: item.dst_rel_path,
            file_sha256: item.file_sha256 || null,
            op_type: item.op_type,
            human_confirmed: true,
            inbox_dir: activeItemInbox,
            external_source_rel_path: item.external_source_rel_path ?? null,
          },
          apiBase
        );
        const verifiedSha256 = approved.file_sha256 || item.file_sha256;

        // Step 2: Execute verified move with the server-issued single-use token.
        const res = await postTriageExecute(
          {
            approval_token: approved.approval_token,
            src_rel_path: item.src_rel_path,
            dst_rel_path: item.dst_rel_path,
            file_sha256: verifiedSha256,
            human_approved: true,
            op_type: item.op_type,
            mode: "topic",
            rename: renameFiles,
            inbox_dir: activeItemInbox,
          },
          apiBase
        );
        const opResult: FileOpResult = res.result;
        succeededSrcs.add(item.src_rel_path);
        committedSummaries.push(
          `${item.src_rel_path} → ${item.dst_rel_path}${opResult.op_id ? ` (${opResult.op_id})` : ""}`
        );
      }

      setStatusNotice(
        committedSummaries.length === 1
          ? `Đã thực thi (COMMITTED): ${committedSummaries[0]}`
          : `Đã thực thi thành công ${committedSummaries.length} tệp (COMMITTED · Lean 4 ALLOW).`
      );
      setProposals((prev) => prev.filter((p) => !succeededSrcs.has(p.src_rel_path)));
      setPendingCommitItems([]);
      await Promise.all([refreshLatestCommitted(), refreshInboxFiles()]);
      onVaultChanged?.();

      if (autoIndexAfterCommit && succeededSrcs.size > 0) {
        await runVaultIndex(false);
      }
    } catch (err: unknown) {
      if (succeededSrcs.size > 0) {
        setProposals((prev) => prev.filter((p) => !succeededSrcs.has(p.src_rel_path)));
        await Promise.all([refreshLatestCommitted(), refreshInboxFiles()]);
      }
      if (err instanceof ApiClientError) {
        setExecError(err.userMessageVi);
      } else {
        setExecError("Thực thi di chuyển tệp thất bại.");
      }
    } finally {
      setExecuting(false);
    }
  };

  const handleUndoLatest = async () => {
    if (!latestCommittedOp || undoing) {
      return;
    }
    setUndoing(true);
    setPreviewError(null);
    try {
      const res = await postTriageUndo({ op_id: latestCommittedOp.op_id }, apiBase);
      setStatusNotice(
        `Đã hoàn tác (${res.result.status}): khôi phục về ${
          res.result.restored_rel_path ?? latestCommittedOp.src_rel_path
        }.`
      );
      await Promise.all([refreshLatestCommitted(), refreshInboxFiles()]);
      onVaultChanged?.();
    } catch (err: unknown) {
      if (err instanceof ApiClientError) {
        setPreviewError(err.userMessageVi);
      } else {
        setPreviewError("Không thể hoàn tác thao tác gần nhất.");
      }
    } finally {
      setUndoing(false);
    }
  };

  return (
    <div className="workspace-inner">
      <div className="page-header">
        <div>
          <h1 className="page-title">Sắp xếp thư viện & Cập nhật chỉ mục</h1>
          <p className="page-subtitle">
            Thêm tài liệu vào Inbox, xem trước kế hoạch phân loại gọn gàng vào{" "}
            <code className="mono">vault/organized/&lt;chủ-đề&gt;/</code> theo ~200 chuyên ngành đại
            học, áp dụng sắp xếp an toàn (kiểm chứng Lean 4) và cập nhật thư viện cho Hỏi đáp AI.
          </p>
        </div>

        <button
          type="button"
          className="btn btn-sm"
          disabled={!latestCommittedOp || undoing}
          onClick={() => void handleUndoLatest()}
          title={
            latestCommittedOp
              ? `Hoàn tác: ${latestCommittedOp.dst_rel_path} → ${latestCommittedOp.src_rel_path}`
              : "Chưa có thao tác COMMITTED nào để hoàn tác"
          }
        >
          {undoing ? "Đang hoàn tác..." : "Hoàn tác gần nhất"}
        </button>
      </div>

      {/* Vault Indexing Control Card (Non-blocking background job + live progress & cancel) */}
      <section className="card field-stack" aria-label="Lập chỉ mục Vault">
        <div className="row-between" style={{ flexWrap: "wrap", gap: 10 }}>
          <div>
            <div className="card-title">Cập nhật thư viện tài liệu</div>
            <div className="card-muted mono">
              {indexStatus && indexStatus.status !== "idle"
                ? `Tổng ${indexStatus.total_chunks} đoạn · Chủ đề: ${
                    indexStatus.subjects.join(", ") || "chưa có"
                  }`
                : healthDocumentCount !== null || healthChunkCount !== null
                  ? `Hiện có ${healthDocumentCount ?? 0} tài liệu · ${healthChunkCount ?? 0} đoạn đã sẵn sàng (SQLite + LanceDB)`
                  : "Nhấn Cập nhật thư viện để đồng bộ tài liệu mới cho Hỏi đáp & Tìm kiếm."}
            </div>
          </div>

          <div className="row-gap">
            {indexing ? (
              <button
                type="button"
                className="btn btn-sm btn-danger"
                disabled={cancellingIndex}
                onClick={() => void handleCancelIndex()}
              >
                <StopCircleIcon size={14} />
                {cancellingIndex ? "Đang dừng..." : "Dừng lập chỉ mục"}
              </button>
            ) : (
              <>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={executing}
                  onClick={() => void runVaultIndex(false)}
                >
                  <RefreshIcon size={14} />
                  Cập nhật thư viện
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={executing}
                  onClick={() => void runVaultIndex(true)}
                  title="Đọc và lập chỉ mục lại toàn bộ tài liệu trong thư viện"
                >
                  Quét lại toàn bộ (Force)
                </button>
              </>
            )}
          </div>
        </div>

        {indexing && (
          <div className="field-stack" style={{ gap: 6 }} role="status" aria-live="polite">
            <div className="row-between" style={{ flexWrap: "wrap", gap: 6 }}>
              <span className="mono" style={{ fontSize: 12.5 }}>
                Đang lập chỉ mục:{" "}
                <strong>
                  {indexStatus?.processed_files ?? 0} / {indexStatus?.total_files ?? 0} tệp
                </strong>
                {" · "}
                {(indexStatus?.files_per_sec ?? 0).toFixed(1)} tệp/giây
                {" · "}
                Đã bỏ qua {indexStatus?.pruned_dirs_count ?? 0} thư mục hệ thống
              </span>
              <span className="card-muted mono">
                {indexStatus && indexStatus.total_files > 0
                  ? `${Math.min(
                      100,
                      Math.round((indexStatus.processed_files / indexStatus.total_files) * 100)
                    )}%`
                  : "Đang quét..."}
              </span>
            </div>
            <div className="progress-track" aria-hidden="true">
              <div
                className="progress-fill"
                style={{
                  width:
                    indexStatus && indexStatus.total_files > 0
                      ? `${Math.min(
                          100,
                          Math.max(
                            3,
                            Math.round((indexStatus.processed_files / indexStatus.total_files) * 100)
                          )
                        )}%`
                      : "12%",
                }}
              />
            </div>
            {indexStatus?.current_file && (
              <div
                className="card-muted mono"
                style={{
                  fontSize: 11.5,
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
                title={indexStatus.current_file}
              >
                Tệp hiện tại: {indexStatus.current_file}
              </div>
            )}
          </div>
        )}

        {indexError && <div className="notice notice-error">{indexError}</div>}
        {indexNotice && <div className="notice notice-ok">{indexNotice}</div>}
        {indexStatus?.skipped_errors && indexStatus.skipped_errors.length > 0 && !indexing && (
          <div className="notice notice-warn" role="status">
            <div>
              <strong>
                Cảnh báo: Đã bỏ qua {indexStatus.skipped_errors.length} tệp bị lỗi hoặc không thể
                đọc nội dung
              </strong>{" "}
              (các tệp hợp lệ khác vẫn được lập chỉ mục bình thường):
            </div>
            <ul style={{ margin: "6px 0 0 18px", padding: 0, display: "grid", gap: 4 }}>
              {indexStatus.skipped_errors.slice(0, 20).map((errItem) => (
                <li key={`${errItem.path}:${errItem.reason}`} style={{ fontSize: 12.5 }}>
                  <code className="mono">{errItem.path}</code>
                  {" — "}
                  <span>{errItem.reason}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {/* Native Tauri v2 Inbox Dropzone & File/Folder Pickers */}
      <section className="card field-stack" aria-label="Nhập tệp vào Inbox">
        <div className="row-between">
          <div>
            <div className="card-title">Nhập tài liệu vào Inbox</div>
            <div className="card-muted mono" style={{ wordBreak: "break-all" }}>
              Inbox: {effectiveInboxDir || "(chưa cấu hình Vault)"}
              {isCustomInbox ? " · Tùy chỉnh" : " · Mặc định"}
            </div>
          </div>

          <div className="row-gap">
            {isCustomInbox && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={handleResetInboxDir}
                disabled={ingesting}
              >
                Dùng mặc định
              </button>
            )}
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void handleChangeInboxDir()}
              disabled={!tauriMode || ingesting}
              title={
                tauriMode
                  ? "Chọn thư mục Inbox tùy chỉnh (lưu trong AppConfig)"
                  : "Chỉ khả dụng trong ứng dụng desktop Tauri"
              }
            >
              <FolderOpenIcon size={14} />
              Đổi thư mục Inbox...
            </button>
          </div>
        </div>

        <div
          className={`dropzone ${isDragging ? "is-dragging" : ""}`}
          onDragOver={handleBrowserDragOver}
          onDragLeave={handleBrowserDragLeave}
          onDrop={handleBrowserDrop}
        >
          <div className="dropzone-icon">
            <UploadCloudIcon size={22} />
          </div>
          <div className="dropzone-title">
            {ingesting
              ? "Đang sao chép an toàn & kiểm tra trùng lặp SHA-256..."
              : isDragging
                ? "Thả tệp hoặc thư mục vào đây để sao chép vào Inbox"
                : "Kéo-thả tệp hoặc thư mục học tập vào đây"}
          </div>
          <div className="dropzone-sub">
            Hỗ trợ PDF, Word, PowerPoint, Excel, Markdown, TXT, Notebook, mã nguồn · Tự bỏ qua tệp
            tạm & trùng SHA-256 · Giữ nguyên tệp gốc
          </div>

          <div className="row-gap" style={{ justifyContent: "center", marginTop: 6 }}>
            <button
              type="button"
              className="btn btn-sm btn-primary"
              onClick={() => void handlePickFiles()}
              disabled={!tauriMode || ingesting}
            >
              <FilePlusIcon size={14} />
              Chọn tệp...
            </button>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void handlePickFolders()}
              disabled={!tauriMode || ingesting}
            >
              <FolderPlusIcon size={14} />
              Chọn thư mục...
            </button>
          </div>
        </div>

        {isCustomInbox && inboxVaultRelPath === null && effectiveVaultRoot && (
          <div className="notice">
            Inbox tùy chỉnh đang nằm ngoài Vault (<code className="mono">{effectiveInboxDir}</code>).
            Khi bạn xác nhận Commit, hệ thống sẽ sao chép an toàn theo SHA-256 vào Vault rồi kiểm
            chứng bằng Lean 4 FileSafetyKernel mà không xóa tệp gốc.
          </div>
        )}

        {ingestError && <div className="notice notice-error">{ingestError}</div>}

        {ingestSummary && (
          <div
            className={`notice ${
              ingestSummary.errors.length > 0
                ? "notice-warn"
                : ingestSummary.added > 0
                  ? "notice-ok"
                  : ""
            }`}
          >
            <div>
              <strong>Kết quả nhập Inbox:</strong> Đã thêm <strong>{ingestSummary.added}</strong>{" "}
              tệp · Bỏ qua <strong>{ingestSummary.skipped_duplicate}</strong> tệp trùng lặp (SHA-256)
              · Bỏ qua <strong>{ingestSummary.skipped_unsupported}</strong> tệp tạm/không hỗ trợ.
            </div>
            {ingestSummary.added_files.length > 0 && (
              <div className="card-muted mono" style={{ marginTop: 4 }}>
                Tệp mới: {ingestSummary.added_files.slice(0, 8).join(", ")}
                {ingestSummary.added_files.length > 8
                  ? ` (+${ingestSummary.added_files.length - 8} tệp khác)`
                  : ""}
              </div>
            )}
            {ingestSummary.errors.length > 0 && (
              <div style={{ marginTop: 6, color: "var(--badge-negative-text)" }}>
                Lỗi ({ingestSummary.errors.length}): {ingestSummary.errors.slice(0, 3).join(" | ")}
              </div>
            )}
          </div>
        )}

        {tauriMode && (
          <div className="inbox-files-strip">
            <div className="row-between">
              <span className="card-muted">
                Tệp học tập trong Inbox (đệ quy):{" "}
                <strong className="mono">{inboxTotalCount}</strong>
                {inboxPrunedDirsCount > 0
                  ? ` · Đã bỏ qua ${inboxPrunedDirsCount} thư mục hệ thống`
                  : ""}
                {loadingInboxFiles ? " (đang cập nhật...)" : ""}
              </span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => void refreshInboxFiles()}
                disabled={loadingInboxFiles || ingesting}
              >
                <RefreshIcon size={13} />
                Cập nhật Inbox
              </button>
            </div>
            {inboxFiles.length > 0 && (
              <div className="inbox-files-pills">
                {inboxFiles.slice(0, 12).map((file) => (
                  <span key={file.path} className="inbox-file-pill mono" title={file.path}>
                    {file.name} <span className="card-muted">({formatFileSize(file.size_bytes)})</span>
                  </span>
                ))}
                {inboxTotalCount > 12 && (
                  <span className="card-muted mono">+{inboxTotalCount - 12} tệp khác</span>
                )}
              </div>
            )}
          </div>
        )}
      </section>

      <div className="card field-stack">
        <div className="row-between" style={{ flexWrap: "wrap", gap: 8 }}>
          <div className="mode-segmented" role="group" aria-label="Nguồn quét sắp xếp">
            <button
              type="button"
              className={`mode-segment ${scanInboxMode ? "active" : ""}`}
              onClick={() => setScanInboxMode(true)}
              disabled={loadingPreview}
            >
              Quét thư mục Inbox hiện tại
            </button>
            <button
              type="button"
              className={`mode-segment ${!scanInboxMode ? "active" : ""}`}
              onClick={() => setScanInboxMode(false)}
              disabled={loadingPreview}
            >
              Quét thư mục con trong Vault
            </button>
          </div>

          {loadingPreview ? (
            <button
              type="button"
              className="btn btn-danger"
              disabled={cancellingPreview}
              onClick={() => void handleCancelPreview()}
            >
              <StopCircleIcon size={15} />
              {cancellingPreview ? "Đang dừng quét..." : "Dừng quét"}
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => void runPreview()}
              disabled={executing}
            >
              <RefreshIcon size={15} />
              Xem trước kế hoạch sắp xếp
            </button>
          )}
        </div>

        {loadingPreview && (
          <div className="field-stack" style={{ gap: 6 }} role="status" aria-live="polite">
            <div className="row-between" style={{ flexWrap: "wrap", gap: 6 }}>
              <span className="mono" style={{ fontSize: 12.5 }}>
                Đang quét Dry-Run:{" "}
                <strong>
                  {triageStatus?.processed_files ?? 0} / {triageStatus?.total_files ?? 0} tệp
                </strong>
                {triageStatus && (triageStatus.llm_batches_total > 0 || triageStatus.llm_escalated_count > 0)
                  ? ` · LLM tinh chỉnh: batch ${triageStatus.llm_batches_done}/${triageStatus.llm_batches_total} (${triageStatus.llm_escalated_count} tệp mơ hồ, ${triageStatus.llm_cached_hits} cache hit)`
                  : ""}
              </span>
              <span className="card-muted mono">
                {triageStatus && triageStatus.total_files > 0
                  ? `${Math.min(
                      100,
                      Math.round((triageStatus.processed_files / triageStatus.total_files) * 100)
                    )}%`
                  : "Đang quét..."}
              </span>
            </div>
            <div className="progress-track" aria-hidden="true">
              <div
                className="progress-fill"
                style={{
                  width:
                    triageStatus && triageStatus.total_files > 0
                      ? `${Math.min(
                          100,
                          Math.max(
                            5,
                            Math.round(
                              (triageStatus.processed_files / triageStatus.total_files) * 100
                            )
                          )
                        )}%`
                      : "15%",
                }}
              />
            </div>
            {triageStatus?.current_file && (
              <div
                className="card-muted mono"
                style={{
                  fontSize: 11.5,
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
                title={triageStatus.current_file}
              >
                Tệp hiện tại: {triageStatus.current_file}
              </div>
            )}
          </div>
        )}

        {!scanInboxMode && (
          <div className="field">
            <label htmlFor="org-src-dir">
              Thư mục con trong Vault cần quét (để trống = toàn Vault)
            </label>
            <input
              id="org-src-dir"
              className="input mono"
              value={sourceDir}
              onChange={(e) => setSourceDir(e.target.value)}
              placeholder="Ví dụ: inbox"
              disabled={loadingPreview}
            />
          </div>
        )}

        <div className="row-gap" style={{ flexWrap: "wrap" }}>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={renameFiles}
              onChange={(e) => setRenameFiles(e.target.checked)}
              disabled={loadingPreview}
            />
            Đề xuất chuẩn hóa & đặt lại tên thông minh theo tiêu đề tài liệu (rename)
          </label>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={useLlm}
              onChange={(e) => setUseLlm(e.target.checked)}
              disabled={loadingPreview}
            />
            Dùng LLM cục bộ tinh chỉnh chủ đề (chậm hơn, cần llama-server)
          </label>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={autoIndexAfterCommit}
              onChange={(e) => setAutoIndexAfterCommit(e.target.checked)}
              disabled={loadingPreview || executing}
            />
            Tự động lập chỉ mục Vault sau khi sắp xếp (Commit)
          </label>
        </div>
      </div>

      {previewError && <div className="notice notice-error">{previewError}</div>}

      {previewWarnings.length > 0 && (
        <div className="notice notice-warn" role="status">
          <div>
            <strong>
              Cảnh báo: {previewWarnings.length} tệp bị lỗi hoặc không thể đọc nội dung khi quét
              Dry-Run:
            </strong>
          </div>
          <ul style={{ margin: "6px 0 0 18px", padding: 0, display: "grid", gap: 4 }}>
            {previewWarnings.map((warnItem) => (
              <li key={`preview-warn:${warnItem.path}:${warnItem.reason}`} style={{ fontSize: 12.5 }}>
                <code className="mono">{warnItem.path}</code>
                {" — "}
                <span>{warnItem.reason}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {statusNotice && <div className="notice notice-ok mono">{statusNotice}</div>}

      {hasLoadedPreview && !previewError && (
        <div className="row-between" style={{ flexWrap: "wrap", gap: 8 }}>
          <span className="card-muted">
            Tìm thấy <strong>{proposals.length}</strong> đề xuất di chuyển
            {alreadyOrganized !== null ? ` · ${alreadyOrganized} tệp đã đúng thư mục` : ""}
            {previewPrunedDirs > 0 ? ` · Đã bỏ qua ${previewPrunedDirs} thư mục hệ thống` : ""}
            {previewTruncated && previewTotalCandidates !== null
              ? ` · Đang hiển thị đợt đầu (${proposals.length + (alreadyOrganized ?? 0)} / ${previewTotalCandidates} tệp ứng viên).`
              : "."}
          </span>
          {allowedProposals.length > 0 && (
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={executing}
              onClick={() => openConfirmModal(allowedProposals)}
            >
              Áp dụng sắp xếp tất cả ({allowedProposals.length} tệp)
            </button>
          )}
        </div>
      )}

      {!hasLoadedPreview && !loadingPreview && !previewError && (
        <div className="empty-state">
          Kéo-thả tài liệu vào Inbox ở trên hoặc nhấn{" "}
          <strong>"Xem trước kế hoạch sắp xếp"</strong> để phân loại tự động theo chuyên ngành mà
          chưa di chuyển bất kỳ tệp nào (kiểm chứng an toàn qua Lean 4).
        </div>
      )}

      {hasLoadedPreview && proposals.length === 0 && !loadingPreview && !previewError && (
        <div className="empty-state">
          Không có tệp nào cần di chuyển. Tất cả tệp trong phạm vi quét đều đã được sắp xếp.
        </div>
      )}

      {proposals.length > 0 && (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Trước (Nguồn)</th>
                <th>Sau (Đích đề xuất)</th>
                <th>Chủ đề</th>
                <th>Độ tin cậy</th>
                <th>Lean 4</th>
                <th>Hành động</th>
              </tr>
            </thead>
            <tbody>
              {proposals.map((item) => {
                const allowed = item.preview.lean_verdict === "ALLOW" && !item.preview.collision;
                return (
                  <tr key={`${item.src_rel_path}->${item.dst_rel_path}`}>
                    <td className="mono" style={{ fontSize: 12 }}>
                      <div>{item.src_rel_path}</div>
                      <div className="card-muted" style={{ fontSize: 11 }}>
                        {item.file_sha256
                          ? `SHA256: ${item.file_sha256.slice(0, 12)}`
                          : "SHA256: tính khi Commit"}{" "}
                        · {item.op_type}
                        {item.external_source ? " · Inbox ngoài Vault" : ""}
                      </div>
                    </td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {(() => {
                        const lastSlash = item.dst_rel_path.lastIndexOf("/");
                        if (lastSlash > 0) {
                          const dirPart = item.dst_rel_path.slice(0, lastSlash + 1);
                          const filePart = item.dst_rel_path.slice(lastSlash + 1);
                          return (
                            <div>
                              <span className="dest-path-dir">{dirPart}</span>
                              <span className="dest-path-file">{filePart}</span>
                            </div>
                          );
                        }
                        return <div>{item.dst_rel_path}</div>;
                      })()}
                      {item.preview.error && (
                        <div style={{ color: "var(--badge-negative-text)", fontSize: 11.5 }}>
                          {item.preview.error}
                        </div>
                      )}
                    </td>
                    <td>
                      <div className="topic-cell">
                        <span
                          className="badge badge-topic"
                          title={
                            item.topic_label_en
                              ? `${item.topic_label_en}${item.topic_domain ? ` · ${item.topic_domain}` : ""}`
                              : item.topic_slug
                          }
                        >
                          {item.topic_label_vi ?? item.topic_slug}
                        </span>
                        <span className="mono topic-slug-sub">{item.topic_slug}</span>
                      </div>
                    </td>
                    <td className="mono">{Math.round(item.confidence * 100)}%</td>
                    <td>
                      <LeanVerdictBadge verdict={item.preview.lean_verdict} />
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        disabled={!allowed || executing}
                        onClick={() => openConfirmModal([item])}
                      >
                        Áp dụng sắp xếp
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {pendingCommitItems.length > 0 && (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="hitl-title">
          <div className="modal-card">
            <div className="row-between">
              <h2 id="hitl-title" className="card-title" style={{ fontSize: 16 }}>
                Xác nhận áp dụng sắp xếp ({pendingCommitItems.length} tệp)
              </h2>
              <LeanVerdictBadge verdict="ALLOW" />
            </div>

            <div
              className="diff-box mono"
              style={{ maxHeight: 240, overflowY: "auto", display: "flex", flexDirection: "column", gap: 8 }}
            >
              {pendingCommitItems.map((item) => (
                <div
                  key={`modal-${item.src_rel_path}-${item.dst_rel_path}`}
                  style={{ paddingBottom: 6, borderBottom: "1px solid var(--border-hairline)" }}
                >
                  <div>
                    <strong>Loại:</strong> {item.op_type} · <strong>SHA-256:</strong>{" "}
                    {item.file_sha256
                      ? `${item.file_sha256.slice(0, 16)}…`
                      : "tính & kiểm chứng khi Commit"}
                  </div>
                  <div>
                    <strong>Trước:</strong> {item.preview.diff?.before ?? item.src_rel_path}
                  </div>
                  <div>
                    <strong>Sau:</strong> {item.preview.diff?.after ?? item.dst_rel_path}
                  </div>
                </div>
              ))}
            </div>

            <div className="notice">
              Khi nhấn <strong>Xác nhận Commit</strong>, từng tệp sẽ xin mã phê duyệt đơn dụng
              Ring-4 (<code className="mono">POST /triage/approve</code>), ghi nhật ký WAL và di
              chuyển an toàn qua <code className="mono">POST /triage/execute</code> (có thể hoàn tác).
              {autoIndexAfterCommit ? " Sau đó Vault sẽ tự động lập chỉ mục." : ""}
            </div>

            {execError && <div className="notice notice-error">{execError}</div>}

            <div className="row-between">
              <button
                type="button"
                className="btn"
                onClick={closeConfirmModal}
                disabled={executing}
              >
                Hủy bỏ
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleConfirmExecute()}
                disabled={executing}
              >
                {executing ? "Đang xác nhận & di chuyển..." : "Xác nhận áp dụng"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
