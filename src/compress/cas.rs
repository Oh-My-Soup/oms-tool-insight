//! Atomic content compare-and-swap (CAS) brokered write port and handle-confined
//! [`oms_platform_fs_safe::ConfinedRoot`] implementation for `compress`.
//!
//! Eliminates the digest-re-read-to-write TOCTOU window by bundling expected source and
//! destination content preconditions directly into the brokered write request and enforcing
//! verification + commit inside a single serialized critical section.

use std::{
    collections::BTreeMap,
    io::{Read as _, Seek as _, SeekFrom},
    path::PathBuf,
    sync::{Arc, Mutex, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
};
use oms_platform_fs_safe::{ConfinedRoot, EntryKind, FsSafeError};
use oms_sdk::{
    EpochSnapshot, HostCapProxy, HostFsDirEntry, HostFsListRequest, HostFsListResponse,
    HostFsReadRequest, HostFsReadResponse, HostFsRemoveRequest, HostFsRenameRequest,
    HostFsWriteRequest, HostFsWriteResponse, SdkError,
};
use serde::{Deserialize, Serialize};

use crate::{
    error::InsightError,
    limits::{MAX_COMPRESS_DOCUMENT_BYTES, MAX_LIST_ENTRIES_PER_DIR},
    workspace_fs::sha256_hex,
};

/// Expected raw source state verified atomically at publication time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceCasPrecondition {
    /// Workspace-relative source file path read prior to compression.
    pub source_path: RelativeResourcePath,
    /// Expected lowercase hex SHA-256 digest of the raw source file bytes.
    pub expected_sha256: String,
    /// Expected exact raw byte length of the source file.
    pub expected_bytes: u64,
}

/// Expected destination file state verified atomically at publication time.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DestinationCasPrecondition {
    /// In-place replacement of the source file (`destination_path == source_path`).
    SameAsSource,
    /// Destination must not exist yet (atomic create-new without clobbering concurrent writes).
    MustNotExist,
    /// Existing distinct destination must still match this exact SHA-256 digest and byte length.
    MustMatchDigest {
        /// Expected lowercase hex SHA-256 digest of existing raw destination bytes.
        expected_sha256: String,
        /// Expected exact raw byte length of existing destination.
        expected_bytes: u64,
    },
}

/// Combined source and destination preconditions checked atomically before committing
/// approved compression output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentCasPrecondition {
    /// Source file content precondition.
    pub source: SourceCasPrecondition,
    /// Destination file content/existence precondition.
    pub destination: DestinationCasPrecondition,
}

/// Atomic compare-and-swap brokered file write request carrying fencing epochs and a
/// [`ContentCasPrecondition`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrokeredCasWriteRequest {
    /// Authorized workspace root handle.
    pub root_handle: ResourceHandleId,
    /// Workspace-relative destination path to write atomically.
    pub relative_path: RelativeResourcePath,
    /// Exact approved output bytes to persist verbatim.
    pub content: Vec<u8>,
    /// Whether missing parent directories may be created.
    pub create_parents: bool,
    /// Whether replacing an existing destination is permitted (subject to [`Self::precondition`]).
    pub overwrite: bool,
    /// Expected source and destination content preconditions enforced atomically with the write.
    pub precondition: ContentCasPrecondition,
    /// Fencing lease epoch revalidated atomically inside the broker.
    pub lease_epoch: LeaseEpoch,
    /// Fencing policy epoch revalidated atomically inside the broker.
    pub policy_epoch: PolicyEpoch,
    /// Fencing capability epoch revalidated atomically inside the broker.
    pub capability_epoch: CapabilityEpoch,
}

/// Host-brokered atomic compare-and-swap file write port for [`super::CompressWorkflow`].
///
/// Implementations MUST validate fencing epochs, verify `req.precondition` against the live
/// source (and destination, when distinct), and commit `req.content` within a single serialized
/// critical section — returning [`SdkError::FenceConflict`] without mutating the destination
/// whenever the precondition no longer holds.
#[async_trait]
pub trait BrokeredCasWritePort: Send + Sync {
    /// Atomically verify `req.precondition` and persist `req.content` to `req.relative_path`.
    async fn fs_write_cas(
        &self,
        req: BrokeredCasWriteRequest,
    ) -> Result<HostFsWriteResponse, SdkError>;
}

/// Configuration for registering one handle-confined workspace root in [`ConfinedRootCasWriter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedCasRootConfig {
    /// Host directory opened via [`ConfinedRoot::open`] (symlinks never followed).
    pub root_dir: PathBuf,
    /// Whether mutations (`fs_write`, `fs_write_cas`, `fs_remove`, `fs_rename`) are permitted.
    pub writable: bool,
    /// Maximum file bytes permitted per read/CAS verification.
    pub max_read_bytes: usize,
    /// Maximum file bytes permitted per atomic write.
    pub max_write_bytes: usize,
    /// Maximum directory entries returned per `fs_list` page.
    pub max_list_entries: usize,
}

impl ConfinedCasRootConfig {
    /// Construct a writable root configuration with safe default byte/entry limits.
    pub fn writable(root_dir: impl Into<PathBuf>) -> Self {
        Self {
            root_dir: root_dir.into(),
            writable: true,
            max_read_bytes: MAX_COMPRESS_DOCUMENT_BYTES,
            max_write_bytes: MAX_COMPRESS_DOCUMENT_BYTES,
            max_list_entries: usize::try_from(MAX_LIST_ENTRIES_PER_DIR).unwrap_or(4096),
        }
    }
}

#[derive(Debug)]
struct ConfinedCasRootEntry {
    confined_root: ConfinedRoot,
    writable: bool,
    max_read_bytes: usize,
    max_write_bytes: usize,
    max_list_entries: usize,
    mutation_lock: Mutex<()>,
}

/// Handle-confined [`BrokeredCasWritePort`] and [`HostCapProxy`] backed by
/// [`oms_platform_fs_safe::ConfinedRoot`].
///
/// Serializes all brokered mutations (`fs_write_cas`, `fs_write`, `fs_remove`, `fs_rename`) per
/// root handle under one exclusive mutex so digest verification and atomic replacement execute
/// in one indivisible broker critical section with handle-verified reads (`O_NOFOLLOW` /
/// `RESOLVE_BENEATH` / `NtCreateFile`).
#[derive(Debug, Clone)]
pub struct ConfinedRootCasWriter {
    roots: BTreeMap<ResourceHandleId, Arc<ConfinedCasRootEntry>>,
    expected_epochs: Option<Arc<RwLock<EpochSnapshot>>>,
}

impl ConfinedRootCasWriter {
    /// Open a single handle-confined workspace root under `root_handle`.
    pub fn open_single(
        root_handle: ResourceHandleId,
        config: &ConfinedCasRootConfig,
    ) -> Result<Self, InsightError> {
        let confined_root = ConfinedRoot::open(&config.root_dir)?;
        let entry = Arc::new(ConfinedCasRootEntry {
            confined_root,
            writable: config.writable,
            max_read_bytes: config.max_read_bytes.max(1),
            max_write_bytes: config.max_write_bytes.max(1),
            max_list_entries: config.max_list_entries.max(1),
            mutation_lock: Mutex::new(()),
        });
        let mut roots = BTreeMap::new();
        roots.insert(root_handle, entry);
        Ok(Self {
            roots,
            expected_epochs: None,
        })
    }

    /// Enforce live fencing epoch checks (`lease_epoch`, `policy_epoch`, `capability_epoch`) on
    /// every broker operation, failing closed with [`SdkError::StaleEpoch`] when epochs advance.
    pub fn with_expected_epochs(mut self, epochs: EpochSnapshot) -> Self {
        self.expected_epochs = Some(Arc::new(RwLock::new(epochs)));
        self
    }

    /// Update the active fencing epochs (invalidating any in-flight request bound to older epochs).
    pub fn update_expected_epochs(&self, epochs: EpochSnapshot) {
        if let Some(lock) = &self.expected_epochs {
            let mut guard = lock
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = epochs;
        }
    }

    fn resolve_root(
        &self,
        root_handle: &ResourceHandleId,
    ) -> Result<Arc<ConfinedCasRootEntry>, SdkError> {
        self.roots.get(root_handle).cloned().ok_or_else(|| {
            SdkError::CapabilityDenied(format!(
                "unknown or unauthorized root handle `{root_handle}`"
            ))
        })
    }

    fn validate_epochs(
        expected: Option<&Arc<RwLock<EpochSnapshot>>>,
        lease: LeaseEpoch,
        policy: PolicyEpoch,
        capability: CapabilityEpoch,
    ) -> Result<(), SdkError> {
        let Some(lock) = expected else {
            return Ok(());
        };
        let active = *lock
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if active.lease_epoch != lease
            || active.policy_epoch != policy
            || active.capability_epoch != capability
        {
            return Err(SdkError::StaleEpoch(format!(
                "fencing epoch mismatch (expected lease={}/policy={}/cap={}, observed {}/{}/{})",
                active.lease_epoch.as_u64(),
                active.policy_epoch.as_u64(),
                active.capability_epoch.as_u64(),
                lease.as_u64(),
                policy.as_u64(),
                capability.as_u64()
            )));
        }
        Ok(())
    }
}

#[async_trait]
impl BrokeredCasWritePort for ConfinedRootCasWriter {
    async fn fs_write_cas(
        &self,
        req: BrokeredCasWriteRequest,
    ) -> Result<HostFsWriteResponse, SdkError> {
        let entry = self.resolve_root(&req.root_handle)?;
        let expected_epochs = self.expected_epochs.clone();

        tokio::task::spawn_blocking(move || {
            let _guard = entry
                .mutation_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Self::validate_epochs(
                expected_epochs.as_ref(),
                req.lease_epoch,
                req.policy_epoch,
                req.capability_epoch,
            )?;

            if !entry.writable {
                return Err(SdkError::CapabilityDenied(format!(
                    "root handle `{}` is read-only",
                    req.root_handle
                )));
            }
            if req.relative_path.is_root() || req.precondition.source.source_path.is_root() {
                return Err(SdkError::InvalidArgument(
                    "fs_write_cas requires non-empty relative source and destination paths"
                        .to_owned(),
                ));
            }
            if req.content.len() > entry.max_write_bytes {
                return Err(SdkError::CapabilityDenied(format!(
                    "fs_write_cas payload ({} bytes) exceeds broker limit ({} bytes)",
                    req.content.len(),
                    entry.max_write_bytes
                )));
            }

            // Step 1: Verify exact source bytes via handle-confined open + bounded read.
            verify_confined_file_digest(
                &entry.confined_root,
                req.precondition.source.source_path.as_str(),
                entry.max_read_bytes,
                &req.precondition.source.expected_sha256,
                req.precondition.source.expected_bytes,
                "source",
            )?;

            // Step 2: Verify destination precondition inside the same critical section.
            let effective_overwrite = match &req.precondition.destination {
                DestinationCasPrecondition::SameAsSource => {
                    if req.relative_path != req.precondition.source.source_path {
                        return Err(SdkError::InvalidArgument(
                            "SameAsSource precondition requires destination_path == source_path"
                                .to_owned(),
                        ));
                    }
                    if !req.overwrite {
                        return Err(SdkError::InvalidArgument(
                            "in-place CAS write requires `overwrite: true`".to_owned(),
                        ));
                    }
                    true
                }
                DestinationCasPrecondition::MustNotExist => {
                    match entry.confined_root.stat_entry(req.relative_path.as_str()) {
                        Err(FsSafeError::NotFound { .. }) => false,
                        Ok(existing) if existing.kind == EntryKind::Symlink => {
                            return Err(SdkError::CapabilityDenied(format!(
                                "refused symlink destination `{}`",
                                req.relative_path.as_str()
                            )));
                        }
                        Ok(_) => {
                            return Err(SdkError::FenceConflict(format!(
                                "destination `{}` already exists (MustNotExist precondition failed)",
                                req.relative_path.as_str()
                            )));
                        }
                        Err(err) => return Err(map_fs_safe_error(err)),
                    }
                }
                DestinationCasPrecondition::MustMatchDigest {
                    expected_sha256,
                    expected_bytes,
                } => {
                    if !req.overwrite {
                        return Err(SdkError::InvalidArgument(
                            "MustMatchDigest CAS overwrite requires `overwrite: true`".to_owned(),
                        ));
                    }
                    verify_confined_file_digest(
                        &entry.confined_root,
                        req.relative_path.as_str(),
                        entry.max_read_bytes,
                        expected_sha256,
                        *expected_bytes,
                        "destination",
                    )?;
                    true
                }
            };

            // Step 3: Commit atomically under the same lock without holding any open file handle
            // (required for Windows rename semantics).
            entry
                .confined_root
                .write_file_atomic(
                    req.relative_path.as_str(),
                    &req.content,
                    req.create_parents,
                    effective_overwrite,
                )
                .map_err(|err| match err {
                    FsSafeError::AlreadyExists { path } => SdkError::FenceConflict(format!(
                        "destination `{path}` was concurrently created before atomic commit"
                    )),
                    other => map_fs_safe_error(other),
                })?;

            let bytes_written = u64::try_from(req.content.len()).unwrap_or(u64::MAX);
            Ok(HostFsWriteResponse { bytes_written })
        })
        .await
        .map_err(|err| SdkError::Internal(format!("CAS write task join failure: {err}")))?
    }
}

#[async_trait]
impl HostCapProxy for ConfinedRootCasWriter {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        let entry = self.resolve_root(&req.root_handle)?;
        let expected_epochs = self.expected_epochs.clone();

        tokio::task::spawn_blocking(move || {
            Self::validate_epochs(
                expected_epochs.as_ref(),
                req.lease_epoch,
                req.policy_epoch,
                req.capability_epoch,
            )?;
            if req.relative_path.is_root() {
                return Err(SdkError::InvalidArgument(
                    "fs_read requires a non-empty relative file path".to_owned(),
                ));
            }
            let mut file = entry
                .confined_root
                .open_file_readonly(req.relative_path.as_str())
                .map_err(map_fs_safe_error)?;
            let total_size = file
                .metadata()
                .map_err(|err| SdkError::Internal(format!("stat opened file failed: {err}")))?
                .len();
            if req.offset >= total_size {
                return Ok(HostFsReadResponse {
                    content: Vec::new(),
                    eof: true,
                    total_size,
                });
            }
            file.seek(SeekFrom::Start(req.offset))
                .map_err(|err| SdkError::Internal(format!("seek opened file failed: {err}")))?;
            let requested = usize::try_from(req.max_bytes).unwrap_or(entry.max_read_bytes);
            let read_cap = requested.min(entry.max_read_bytes);
            let mut content = Vec::new();
            file.take(u64::try_from(read_cap).unwrap_or(u64::MAX))
                .read_to_end(&mut content)
                .map_err(|err| SdkError::Internal(format!("read opened file failed: {err}")))?;
            let new_offset = req
                .offset
                .saturating_add(u64::try_from(content.len()).unwrap_or(u64::MAX));
            Ok(HostFsReadResponse {
                content,
                eof: new_offset >= total_size,
                total_size,
            })
        })
        .await
        .map_err(|err| SdkError::Internal(format!("fs_read task join failure: {err}")))?
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        let entry = self.resolve_root(&req.root_handle)?;
        let expected_epochs = self.expected_epochs.clone();

        tokio::task::spawn_blocking(move || {
            Self::validate_epochs(
                expected_epochs.as_ref(),
                req.lease_epoch,
                req.policy_epoch,
                req.capability_epoch,
            )?;
            let max_entries = usize::try_from(req.max_entries)
                .unwrap_or(entry.max_list_entries)
                .min(entry.max_list_entries);
            let listing = entry
                .confined_root
                .list_dir_page_bounded(req.relative_path.as_str(), max_entries)
                .map_err(map_fs_safe_error)?;
            let entries = listing
                .entries
                .into_iter()
                .map(|item| HostFsDirEntry {
                    name: item.name,
                    is_dir: item.kind == EntryKind::Directory,
                    byte_size: item.size_bytes.unwrap_or(0),
                })
                .collect();
            Ok(HostFsListResponse {
                entries,
                truncated: listing.truncated,
            })
        })
        .await
        .map_err(|err| SdkError::Internal(format!("fs_list task join failure: {err}")))?
    }

    async fn fs_write(&self, req: HostFsWriteRequest) -> Result<HostFsWriteResponse, SdkError> {
        let entry = self.resolve_root(&req.root_handle)?;
        let expected_epochs = self.expected_epochs.clone();

        tokio::task::spawn_blocking(move || {
            let _guard = entry
                .mutation_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Self::validate_epochs(
                expected_epochs.as_ref(),
                req.lease_epoch,
                req.policy_epoch,
                req.capability_epoch,
            )?;
            if !entry.writable {
                return Err(SdkError::CapabilityDenied(format!(
                    "root handle `{}` is read-only",
                    req.root_handle
                )));
            }
            if req.relative_path.is_root() {
                return Err(SdkError::InvalidArgument(
                    "fs_write requires a non-empty relative file path".to_owned(),
                ));
            }
            if req.content.len() > entry.max_write_bytes {
                return Err(SdkError::CapabilityDenied(format!(
                    "fs_write payload ({} bytes) exceeds broker limit ({} bytes)",
                    req.content.len(),
                    entry.max_write_bytes
                )));
            }
            entry
                .confined_root
                .write_file_atomic(
                    req.relative_path.as_str(),
                    &req.content,
                    req.create_parents,
                    req.overwrite,
                )
                .map_err(map_fs_safe_error)?;
            Ok(HostFsWriteResponse {
                bytes_written: u64::try_from(req.content.len()).unwrap_or(u64::MAX),
            })
        })
        .await
        .map_err(|err| SdkError::Internal(format!("fs_write task join failure: {err}")))?
    }

    async fn fs_remove(&self, req: HostFsRemoveRequest) -> Result<(), SdkError> {
        let entry = self.resolve_root(&req.root_handle)?;
        let expected_epochs = self.expected_epochs.clone();

        tokio::task::spawn_blocking(move || {
            let _guard = entry
                .mutation_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Self::validate_epochs(
                expected_epochs.as_ref(),
                req.lease_epoch,
                req.policy_epoch,
                req.capability_epoch,
            )?;
            if !entry.writable {
                return Err(SdkError::CapabilityDenied(format!(
                    "root handle `{}` is read-only",
                    req.root_handle
                )));
            }
            if req.relative_path.is_root() {
                return Err(SdkError::InvalidArgument(
                    "fs_remove requires a non-empty relative file path".to_owned(),
                ));
            }
            entry
                .confined_root
                .remove_file(req.relative_path.as_str())
                .map_err(map_fs_safe_error)
        })
        .await
        .map_err(|err| SdkError::Internal(format!("fs_remove task join failure: {err}")))?
    }

    async fn fs_rename(&self, req: HostFsRenameRequest) -> Result<(), SdkError> {
        let entry = self.resolve_root(&req.root_handle)?;
        let expected_epochs = self.expected_epochs.clone();

        tokio::task::spawn_blocking(move || {
            let _guard = entry
                .mutation_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Self::validate_epochs(
                expected_epochs.as_ref(),
                req.lease_epoch,
                req.policy_epoch,
                req.capability_epoch,
            )?;
            if !entry.writable {
                return Err(SdkError::CapabilityDenied(format!(
                    "root handle `{}` is read-only",
                    req.root_handle
                )));
            }
            if req.from_path.is_root() || req.to_path.is_root() {
                return Err(SdkError::InvalidArgument(
                    "fs_rename requires non-empty relative paths".to_owned(),
                ));
            }
            entry
                .confined_root
                .rename_file(
                    req.from_path.as_str(),
                    req.to_path.as_str(),
                    req.create_parents,
                    req.overwrite,
                )
                .map_err(map_fs_safe_error)
        })
        .await
        .map_err(|err| SdkError::Internal(format!("fs_rename task join failure: {err}")))?
    }
}

fn verify_confined_file_digest(
    root: &ConfinedRoot,
    rel: &str,
    max_bytes: usize,
    expected_sha256: &str,
    expected_bytes: u64,
    role: &str,
) -> Result<(), SdkError> {
    if !is_sha256_hex(expected_sha256) {
        return Err(SdkError::InvalidArgument(format!(
            "invalid {role} expected_sha256 digest"
        )));
    }
    let stat = match root.stat_entry(rel) {
        Ok(info) => info,
        Err(FsSafeError::NotFound { .. }) => {
            return Err(SdkError::FenceConflict(format!(
                "{role} `{rel}` disappeared prior to atomic CAS commit"
            )));
        }
        Err(err) => return Err(map_fs_safe_error(err)),
    };
    if stat.kind == EntryKind::Symlink {
        return Err(SdkError::CapabilityDenied(format!(
            "refused symlink {role} `{rel}` during atomic CAS check"
        )));
    }
    if stat.kind != EntryKind::File {
        return Err(SdkError::FenceConflict(format!(
            "{role} `{rel}` is no longer a regular file"
        )));
    }

    let file = root.open_file_readonly(rel).map_err(map_fs_safe_error)?;
    let handle_len = file
        .metadata()
        .map_err(|err| SdkError::Internal(format!("stat opened {role} `{rel}` failed: {err}")))?
        .len();
    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if handle_len > max_u64 {
        return Err(SdkError::FenceConflict(format!(
            "{role} `{rel}` grew beyond maximum readable size ({max_bytes} bytes, observed {handle_len} bytes)"
        )));
    }
    let mut bytes = Vec::new();
    file.take(max_u64.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|err| SdkError::Internal(format!("read opened {role} `{rel}` failed: {err}")))?;
    // Release the read handle immediately before atomic rename (required on Windows).
    let observed_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if bytes.len() > max_bytes || observed_len != handle_len {
        return Err(SdkError::FenceConflict(format!(
            "{role} `{rel}` changed concurrently during handle-verified CAS read (handle={handle_len}, observed={observed_len})"
        )));
    }
    if stat
        .size_bytes
        .is_some_and(|stat_len| stat_len != observed_len)
    {
        return Err(SdkError::FenceConflict(format!(
            "{role} `{rel}` changed size between stat and handle read"
        )));
    }
    let observed_sha256 = sha256_hex(&bytes);
    if observed_len != expected_bytes || observed_sha256 != expected_sha256 {
        return Err(SdkError::FenceConflict(format!(
            "{role} `{rel}` changed concurrently before commit (expected sha256={expected_sha256} len={expected_bytes}, observed sha256={observed_sha256} len={observed_len})"
        )));
    }
    Ok(())
}

fn is_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn map_fs_safe_error(err: FsSafeError) -> SdkError {
    match err {
        FsSafeError::NotFound { path } => SdkError::NotFound(path),
        FsSafeError::AlreadyExists { path } => {
            SdkError::InvalidArgument(format!("file already exists: `{path}`"))
        }
        FsSafeError::InvalidPath { .. }
        | FsSafeError::NotARegularFile { .. }
        | FsSafeError::NotADirectory { .. } => SdkError::InvalidArgument(err.to_string()),
        FsSafeError::AbsolutePathNotAllowed { .. }
        | FsSafeError::PathTraversal { .. }
        | FsSafeError::SymlinkBlocked { .. }
        | FsSafeError::ReservedMetadataPath { .. }
        | FsSafeError::PathEscape { .. }
        | FsSafeError::PermissionDenied { .. } => SdkError::CapabilityDenied(err.to_string()),
        other => SdkError::Internal(other.to_string()),
    }
}
