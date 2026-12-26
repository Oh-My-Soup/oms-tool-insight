//! Brokered (`HostCapProxy`) and handle-confined (`ConfinedRoot`) workspace reading with strict
//! eligibility filtering, symlink refusal, and `CS-37` resource caps.

use std::{collections::BTreeMap, path::Path};

use oms_contracts::{RelativeResourcePath, ResourceHandleId, ToolInvocation};
use oms_platform_fs_safe::{ConfinedRoot, EntryKind, WalkConfig, walk_confined};
use oms_sdk::{
    EpochSnapshot, HostFsListRequest, HostFsReadRequest, SdkError, ToolExecutionContext,
};
use sha2::{Digest, Sha256};

use crate::{
    caps::{require_fs_list, require_fs_read},
    error::InsightError,
    limits::{DEFAULT_BROKER_READ_CHUNK_BYTES, InsightLimits, MAX_LIST_ENTRIES_PER_DIR},
};

/// Build, vendor, and VCS directories excluded from code indexing and search.
const DENIED_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    ".terraform",
    ".venv",
    "venv",
    ".tox",
    ".next",
    ".nuxt",
    ".turbo",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".parcel-cache",
    ".idea",
    ".vscode",
    ".gradle",
    "node_modules",
    "target",
    "dist",
    "build",
    "out",
    "coverage",
    "vendor",
    "__pycache__",
];

/// Lockfiles and OS metadata files excluded from semantic search and source indexing.
const DENIED_FILES: &[&str] = &[
    "Cargo.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "bun.lock",
    "bun.lockb",
    "poetry.lock",
    "Pipfile.lock",
    "composer.lock",
    "Gemfile.lock",
    "go.sum",
    "flake.lock",
    ".DS_Store",
    "Thumbs.db",
];

/// Known binary/archive/media file extensions excluded from text indexing.
const BINARY_EXTENSIONS: &[&str] = &[
    "png",
    "jpg",
    "jpeg",
    "gif",
    "webp",
    "avif",
    "ico",
    "bmp",
    "tiff",
    "psd",
    "svg",
    "woff",
    "woff2",
    "ttf",
    "otf",
    "eot",
    "zip",
    "gz",
    "tgz",
    "tar",
    "bz2",
    "xz",
    "zst",
    "7z",
    "rar",
    "pdf",
    "mp3",
    "mp4",
    "mov",
    "avi",
    "mkv",
    "wav",
    "ogg",
    "flac",
    "wasm",
    "so",
    "dylib",
    "dll",
    "exe",
    "o",
    "a",
    "class",
    "jar",
    "pyc",
    "pyo",
    "bin",
    "dat",
    "db",
    "sqlite",
    "sqlite3",
    "map",
    "snap",
    "pb",
    "onnx",
    "safetensors",
    "parquet",
    "arrow",
];

/// Sensitive credential/secret filenames refused from code indexing (`CS-54`, `R19`).
const CREDENTIAL_PATTERNS: &[&str] = &[
    ".env",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "credentials",
    "secrets",
    "client_secret",
    "service_account",
];

/// One regular file discovered beneath a workspace root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceFileEntry {
    /// Validated workspace-relative path (`/`-separated).
    pub relative_path: RelativeResourcePath,
    /// File size in bytes as reported by listing/stat.
    pub byte_size: u64,
}

/// Loaded UTF-8 workspace file normalized to LF line endings with SHA-256 content digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedWorkspaceFile {
    /// Validated workspace-relative path.
    pub relative_path: RelativeResourcePath,
    /// LF-normalized UTF-8 text.
    pub text: String,
    /// Lowercase hex SHA-256 digest of the normalized text.
    pub digest: String,
    /// Original byte size reported before truncation checks.
    pub byte_size: u64,
    /// `true` when path heuristics classify this file as a test file.
    pub is_test: bool,
}

/// Bounded workspace file snapshot returned by [`BrokeredWorkspaceReader`] or [`ConfinedRootReader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceSnapshot {
    /// Loaded files keyed by canonical relative path string.
    pub files: BTreeMap<String, LoadedWorkspaceFile>,
    /// Non-fatal coverage gaps encountered (caps reached, binary/unreadable files skipped).
    pub gaps: Vec<String>,
    /// Deterministic SHA-256 revision over loaded paths, digests, and gaps.
    pub revision: String,
    /// `true` whenever any file or directory could not be included completely.
    pub revision_incomplete: bool,
}

/// Normalize CRLF/CR line endings to LF and strip a leading UTF-8 BOM if present.
pub fn normalize_lf(raw: &str) -> String {
    let without_bom = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    without_bom.replace("\r\n", "\n").replace('\r', "\n")
}

/// Compute lowercase hex SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let high = byte >> 4;
        let low = byte & 0x0f;
        hex.push(hex_nibble(high));
        hex.push(hex_nibble(low));
    }
    hex
}

const fn hex_nibble(nibble: u8) -> char {
    match nibble {
        0 => '0',
        1 => '1',
        2 => '2',
        3 => '3',
        4 => '4',
        5 => '5',
        6 => '6',
        7 => '7',
        8 => '8',
        9 => '9',
        10 => 'a',
        11 => 'b',
        12 => 'c',
        13 => 'd',
        14 => 'e',
        _ => 'f',
    }
}

/// Return `true` when `rel_path` contains a sensitive credential or private key filename.
pub fn is_sensitive_or_credential_path(rel_path: &str) -> bool {
    for segment in rel_path.split('/') {
        let lower = segment.to_ascii_lowercase();
        let has_secret_ext = Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pem") || ext.eq_ignore_ascii_case("key"));
        if lower == ".env" || lower.starts_with(".env.") || has_secret_ext {
            return true;
        }
        if CREDENTIAL_PATTERNS
            .iter()
            .any(|pattern| lower == *pattern || lower.starts_with(&format!("{pattern}.")))
        {
            return true;
        }
    }
    false
}

/// Return `true` when `file_name` ends with a known binary or archive extension.
pub fn is_binary_extension(file_name: &str) -> bool {
    let lower = file_name.to_ascii_lowercase();
    if lower.ends_with(".min.js") || lower.ends_with(".min.css") {
        return true;
    }
    Path::new(&lower)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| BINARY_EXTENSIONS.contains(&ext))
}

/// Return `true` when `rel_path` matches common test directory or filename conventions.
pub fn is_test_path(rel_path: &str) -> bool {
    let lower = rel_path.to_ascii_lowercase();
    for segment in lower.split('/') {
        if matches!(segment, "tests" | "test" | "__tests__" | "spec" | "specs") {
            return true;
        }
    }
    let file_name = lower.rsplit('/').next().unwrap_or("");
    file_name.starts_with("test_")
        || file_name.contains(".test.")
        || file_name.contains("_test.")
        || file_name.contains(".spec.")
        || file_name.contains("_spec.")
}

/// Return `true` when `rel_path` is an eligible text file for indexing or `jfind`.
pub fn is_eligible_workspace_path(rel_path: &str, include_hidden: bool) -> bool {
    if rel_path.is_empty() || is_sensitive_or_credential_path(rel_path) {
        return false;
    }
    let segments: Vec<&str> = rel_path.split('/').collect();
    let Some((file_name, parent_dirs)) = segments.split_last() else {
        return false;
    };
    for dir in parent_dirs {
        if DENIED_DIRS.contains(dir) || (!include_hidden && dir.starts_with('.')) {
            return false;
        }
    }
    if !include_hidden && file_name.starts_with('.') {
        return false;
    }
    !DENIED_FILES.contains(file_name) && !is_binary_extension(file_name)
}

/// Return `true` when `rel_path` is a supported source code or project manifest file.
pub fn is_indexed_source_or_manifest(rel_path: &str) -> bool {
    if !is_eligible_workspace_path(rel_path, false) {
        return false;
    }
    let file_name = rel_path.rsplit('/').next().unwrap_or("");
    if matches!(
        file_name,
        "Cargo.toml" | "package.json" | "tsconfig.json" | "pyproject.toml" | "go.mod"
    ) {
        return true;
    }
    Path::new(file_name)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "rs" | "ts"
                    | "tsx"
                    | "mts"
                    | "cts"
                    | "js"
                    | "jsx"
                    | "mjs"
                    | "cjs"
                    | "py"
                    | "pyi"
                    | "go"
            )
        })
}

/// Compute a deterministic SHA-256 revision digest over loaded files and coverage gaps.
pub fn compute_workspace_revision(
    files: &BTreeMap<String, LoadedWorkspaceFile>,
    gaps: &[String],
) -> String {
    let mut hasher = Sha256::new();
    for (rel_path, file) in files {
        hasher.update(rel_path.as_bytes());
        hasher.update(b"\0");
        hasher.update(file.digest.as_bytes());
        hasher.update(b"\n");
    }
    hasher.update(b"--gaps--\n");
    for gap in gaps {
        hasher.update(gap.as_bytes());
        hasher.update(b"\n");
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push(hex_nibble(byte >> 4));
        hex.push(hex_nibble(byte & 0x0f));
    }
    hex
}

/// Brokered workspace reader strictly routing every directory list and file read through
/// [`oms_sdk::HostCapProxy`] with fail-closed `FsRead` capability checks.
pub struct BrokeredWorkspaceReader<'call> {
    invocation: &'call ToolInvocation,
    ctx: &'call ToolExecutionContext,
    root_handle: &'call ResourceHandleId,
    epochs: EpochSnapshot,
    limits: InsightLimits,
}

impl<'call> BrokeredWorkspaceReader<'call> {
    /// Create a brokered reader bound to `invocation`, `ctx`, `root_handle`, and clamped `limits`.
    pub fn new(
        invocation: &'call ToolInvocation,
        ctx: &'call ToolExecutionContext,
        root_handle: &'call ResourceHandleId,
        limits: &InsightLimits,
    ) -> Self {
        Self {
            invocation,
            ctx,
            root_handle,
            epochs: EpochSnapshot::from_invocation(invocation),
            limits: limits.clamped(),
        }
    }

    /// Read one regular UTF-8 file strictly through `HostCapProxy::fs_read` up to `max_bytes`.
    pub async fn read_utf8_file(
        &self,
        relative_path: &RelativeResourcePath,
        max_bytes: usize,
    ) -> Result<LoadedWorkspaceFile, SdkError> {
        let cap_bytes = max_bytes.min(self.limits.max_file_bytes);
        let max_u64 = u64::try_from(cap_bytes).unwrap_or(u64::MAX);
        require_fs_read(self.invocation, self.root_handle, relative_path, max_u64)?;

        let mut buffer = Vec::new();
        let mut offset = 0u64;
        let mut reported_total = 0u64;

        loop {
            if self.ctx.cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "brokered file read cancelled".to_owned(),
                ));
            }
            let remaining = cap_bytes.saturating_sub(buffer.len());
            if remaining == 0 {
                break;
            }
            let chunk_limit = u32::try_from(remaining)
                .unwrap_or(DEFAULT_BROKER_READ_CHUNK_BYTES)
                .min(DEFAULT_BROKER_READ_CHUNK_BYTES);
            let chunk_limit_u64 = u64::from(chunk_limit);
            require_fs_read(
                self.invocation,
                self.root_handle,
                relative_path,
                chunk_limit_u64,
            )?;

            let response = self
                .ctx
                .host_caps
                .fs_read(HostFsReadRequest {
                    root_handle: self.root_handle.clone(),
                    relative_path: relative_path.clone(),
                    offset,
                    max_bytes: chunk_limit,
                    lease_epoch: self.epochs.lease_epoch,
                    policy_epoch: self.epochs.policy_epoch,
                    capability_epoch: self.epochs.capability_epoch,
                })
                .await?;
            reported_total = response.total_size;
            if response.content.is_empty() {
                break;
            }
            let take = response.content.len().min(remaining);
            if let Some(slice) = response.content.get(..take) {
                buffer.extend_from_slice(slice);
            }
            offset = offset.saturating_add(u64::try_from(take).unwrap_or(u64::MAX));
            if response.eof || buffer.len() >= cap_bytes {
                break;
            }
        }

        if buffer.contains(&0) {
            return Err(SdkError::InvalidArgument(format!(
                "file `{}` contains NUL bytes and is not UTF-8 text",
                relative_path.as_str()
            )));
        }
        let raw_text = String::from_utf8(buffer).map_err(|_| {
            SdkError::InvalidArgument(format!(
                "file `{}` is not valid UTF-8 text",
                relative_path.as_str()
            ))
        })?;
        let text = normalize_lf(&raw_text);
        let digest = sha256_hex(text.as_bytes());
        let is_test = is_test_path(relative_path.as_str());
        Ok(LoadedWorkspaceFile {
            relative_path: relative_path.clone(),
            text,
            digest,
            byte_size: reported_total,
            is_test,
        })
    }

    /// Recursively list eligible workspace files under `anchor` via `HostCapProxy::fs_list`.
    pub async fn list_eligible_files(
        &self,
        anchor: &RelativeResourcePath,
        include_hidden: bool,
        source_only: bool,
    ) -> Result<(Vec<WorkspaceFileEntry>, Vec<String>), SdkError> {
        require_fs_list(self.invocation, self.root_handle, anchor)?;
        let mut stack: Vec<(RelativeResourcePath, usize)> = vec![(anchor.clone(), 0)];
        let mut entries = Vec::new();
        let mut gaps = Vec::new();
        let mut depth_capped = false;

        while let Some((dir_path, depth)) = stack.pop() {
            if self.ctx.cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "workspace listing cancelled".to_owned(),
                ));
            }
            require_fs_list(self.invocation, self.root_handle, &dir_path)?;
            let listing = self
                .ctx
                .host_caps
                .fs_list(HostFsListRequest {
                    root_handle: self.root_handle.clone(),
                    relative_path: dir_path.clone(),
                    max_entries: MAX_LIST_ENTRIES_PER_DIR,
                    lease_epoch: self.epochs.lease_epoch,
                    policy_epoch: self.epochs.policy_epoch,
                    capability_epoch: self.epochs.capability_epoch,
                })
                .await?;
            if listing.truncated {
                gaps.push(format!(
                    "directory listing truncated at `{}`",
                    dir_path.as_str()
                ));
            }
            let mut subdirs = Vec::new();
            for item in listing.entries {
                if !include_hidden && item.name.starts_with('.') {
                    continue;
                }
                if item.is_dir && DENIED_DIRS.contains(&item.name.as_str()) {
                    continue;
                }
                let joined = if dir_path.is_root() {
                    item.name.clone()
                } else {
                    format!("{}/{}", dir_path.as_str(), item.name)
                };
                let Ok(rel_path) = RelativeResourcePath::parse(&joined) else {
                    continue;
                };
                if item.is_dir {
                    let next_depth = depth.saturating_add(1);
                    if next_depth > self.limits.max_walk_depth {
                        depth_capped = true;
                    } else {
                        subdirs.push((rel_path, next_depth));
                    }
                    continue;
                }
                let eligible = if source_only {
                    is_indexed_source_or_manifest(rel_path.as_str())
                } else {
                    is_eligible_workspace_path(rel_path.as_str(), include_hidden)
                };
                if !eligible {
                    continue;
                }
                if entries.len() >= self.limits.max_files {
                    gaps.push(format!(
                        "workspace file cap reached at {}",
                        self.limits.max_files
                    ));
                    stack.clear();
                    break;
                }
                entries.push(WorkspaceFileEntry {
                    relative_path: rel_path,
                    byte_size: item.byte_size,
                });
            }
            // Push subdirectories in reverse so popping traverses lexically.
            subdirs.sort_by(|left, right| right.0.as_str().cmp(left.0.as_str()));
            stack.extend(subdirs);
        }

        if depth_capped {
            gaps.push(format!(
                "workspace traversal capped at depth {}",
                self.limits.max_walk_depth
            ));
        }
        entries.sort_by(|left, right| {
            left.relative_path
                .as_str()
                .cmp(right.relative_path.as_str())
        });
        Ok((entries, gaps))
    }

    /// Load a bounded [`WorkspaceSnapshot`] of source files under `anchor` via `HostCapProxy`.
    pub async fn load_snapshot(
        &self,
        anchor: &RelativeResourcePath,
        include_hidden: bool,
        source_only: bool,
    ) -> Result<WorkspaceSnapshot, SdkError> {
        let (entries, mut gaps) = self
            .list_eligible_files(anchor, include_hidden, source_only)
            .await?;
        let mut files = BTreeMap::new();
        let mut total_bytes = 0usize;
        let mut oversized = 0usize;
        let mut skipped = 0usize;
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).unwrap_or(u64::MAX);

        for entry in entries {
            if entry.byte_size > max_file_u64 {
                oversized = oversized.saturating_add(1);
                continue;
            }
            let next_total = total_bytes.saturating_add(
                usize::try_from(entry.byte_size).unwrap_or(self.limits.max_file_bytes),
            );
            if next_total > self.limits.max_total_bytes {
                gaps.push(format!(
                    "workspace byte budget reached at {} bytes",
                    self.limits.max_total_bytes
                ));
                break;
            }
            match self
                .read_utf8_file(&entry.relative_path, self.limits.max_file_bytes)
                .await
            {
                Ok(loaded) => {
                    total_bytes = total_bytes.saturating_add(loaded.text.len());
                    files.insert(loaded.relative_path.as_str().to_owned(), loaded);
                }
                Err(SdkError::CapabilityDenied(reason)) => {
                    return Err(SdkError::CapabilityDenied(reason));
                }
                Err(SdkError::Cancelled(reason)) => {
                    return Err(SdkError::Cancelled(reason));
                }
                Err(_) => {
                    skipped = skipped.saturating_add(1);
                }
            }
        }

        if oversized > 0 {
            gaps.push(format!("{oversized} oversized file(s) omitted"));
        }
        if skipped > 0 {
            gaps.push(format!("{skipped} binary or unreadable file(s) omitted"));
        }
        let revision_incomplete = !gaps.is_empty();
        let revision = compute_workspace_revision(&files, &gaps);
        Ok(WorkspaceSnapshot {
            files,
            gaps,
            revision,
            revision_incomplete,
        })
    }
}

/// Host-side handle-confined workspace reader strictly backed by [`ConfinedRoot`].
///
/// Resolves every component relative to the open directory handle without following symlinks.
pub struct ConfinedRootReader {
    root: ConfinedRoot,
    limits: InsightLimits,
}

impl ConfinedRootReader {
    /// Open `workspace_dir` as a handle-confined [`ConfinedRoot`].
    pub fn open(workspace_dir: &Path, limits: &InsightLimits) -> Result<Self, InsightError> {
        let root = ConfinedRoot::open(workspace_dir)?;
        Ok(Self {
            root,
            limits: limits.clamped(),
        })
    }

    /// Borrow the underlying [`ConfinedRoot`].
    pub const fn root(&self) -> &ConfinedRoot {
        &self.root
    }

    /// Read a regular UTF-8 file beneath the confined root without following symlinks.
    pub fn read_utf8_file(&self, rel: &str) -> Result<LoadedWorkspaceFile, InsightError> {
        let relative_path = RelativeResourcePath::parse(rel)?;
        let stat = self.root.stat_entry(relative_path.as_str())?;
        if stat.kind == EntryKind::Symlink {
            return Err(InsightError::workspace_escape(format!(
                "refused symlink `{}` beneath confined root",
                relative_path.as_str()
            )));
        }
        if stat.kind != EntryKind::File {
            return Err(InsightError::invalid_argument(
                "path",
                format!("`{}` is not a regular file", relative_path.as_str()),
            ));
        }
        let read = self
            .root
            .read_file_bounded(relative_path.as_str(), self.limits.max_file_bytes)?;
        if read.truncated {
            return Err(InsightError::LimitExceeded {
                limit_name: "max_file_bytes",
                limit: self.limits.max_file_bytes,
                observed: usize::try_from(read.total_size_bytes).unwrap_or(usize::MAX),
            });
        }
        if read.bytes.contains(&0) {
            return Err(InsightError::invalid_argument(
                "path",
                format!("`{}` is binary", relative_path.as_str()),
            ));
        }
        let raw = String::from_utf8(read.bytes).map_err(|_| {
            InsightError::invalid_argument(
                "path",
                format!("`{}` is not valid UTF-8", relative_path.as_str()),
            )
        })?;
        let text = normalize_lf(&raw);
        let digest = sha256_hex(text.as_bytes());
        let is_test = is_test_path(relative_path.as_str());
        Ok(LoadedWorkspaceFile {
            relative_path,
            text,
            digest,
            byte_size: read.total_size_bytes,
            is_test,
        })
    }

    /// Walk all regular non-symlink files beneath the confined root up to configured limits.
    pub fn list_files(
        &self,
        include_hidden: bool,
    ) -> Result<(Vec<WorkspaceFileEntry>, Vec<String>), InsightError> {
        let report = walk_confined(
            &self.root,
            &WalkConfig {
                max_depth: self.limits.max_walk_depth,
                max_entries: self.limits.max_files.saturating_mul(2),
                include_hidden,
                ..WalkConfig::default()
            },
        )?;
        let mut entries = Vec::new();
        let mut gaps = Vec::new();
        if let Some(reason) = report.limit_reason {
            gaps.push(format!("confined walk limited: {reason:?}"));
        }
        if !report.problems.is_empty() {
            gaps.push(format!(
                "{} confined walk problem(s) skipped",
                report.problems.len()
            ));
        }
        for entry in report.entries {
            if entry.file_type != EntryKind::File {
                continue;
            }
            if !is_eligible_workspace_path(&entry.rel_path, include_hidden) {
                continue;
            }
            let Ok(relative_path) = RelativeResourcePath::parse(&entry.rel_path) else {
                continue;
            };
            if entries.len() >= self.limits.max_files {
                gaps.push(format!(
                    "workspace file cap reached at {}",
                    self.limits.max_files
                ));
                break;
            }
            entries.push(WorkspaceFileEntry {
                relative_path,
                byte_size: entry.byte_len,
            });
        }
        entries.sort_by(|left, right| {
            left.relative_path
                .as_str()
                .cmp(right.relative_path.as_str())
        });
        Ok((entries, gaps))
    }
}
