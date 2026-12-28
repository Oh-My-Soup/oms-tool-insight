//! Atomic content compare-and-swap (CAS) brokered write port and handle-confined
//! [`oms_platform_fs_safe::ConfinedRoot`] implementation for `compress`.
//!
//! Enforces atomic publication preconditions rather than check-then-unconditional-replace:
//! - [`BrokeredCasWritePort`] requires implementations to enforce [`ContentCasPrecondition`]
//!   atomically at publication time or fail closed with [`SdkError::CapabilityDenied`].
//! - [`ConfinedRootCasWriter`] serializes mutations across all instances targeting the same
//!   canonical root (process-wide canonical-root lock plus OS-level `flock` on the confined root
//!   directory handle on Unix), enforces kernel-atomic create-new publication
//!   (`RENAME_NOREPLACE` / `RENAME_EXCL` / non-replacing Windows rename) for
//!   [`DestinationCasPrecondition::MustNotExist`], and **fails closed** with
//!   [`SdkError::CapabilityDenied`] for [`DestinationCasPrecondition::SameAsSource`] and
//!   [`DestinationCasPrecondition::MustMatchDigest`] because raw local filesystems provide no
//!   atomic conditional-replace primitive against external editors or concurrent processes.

mod root_lock;

#[cfg(test)]
use std::sync::Mutex;
use std::{
    collections::BTreeMap,
    io::{Read as _, Seek as _, SeekFrom},
    path::PathBuf,
    sync::{Arc, PoisonError, RwLock},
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

use self::root_lock::{CrossInstanceRootLock, open_confined_root_with_lock};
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
/// Implementations MUST validate fencing epochs, enforce `req.precondition` **atomically at
/// publication time** (with no verify-then-unconditional-replace gap against external editors,
/// concurrent processes, or independent writer instances), and return [`SdkError::FenceConflict`]
/// without mutating the destination whenever the precondition no longer holds.
///
/// Backends whose underlying storage cannot atomically enforce a content-version precondition when
/// replacing an existing file ([`DestinationCasPrecondition::SameAsSource`] or
/// [`DestinationCasPrecondition::MustMatchDigest`]) MUST return `false` from
/// [`Self::supports_atomic_replace`] and fail closed with [`SdkError::CapabilityDenied`] inside
/// [`Self::fs_write_cas`].
#[async_trait]
pub trait BrokeredCasWritePort: Send + Sync {
    /// Whether this broker can atomically enforce content-version preconditions when replacing an
    /// existing file ([`DestinationCasPrecondition::SameAsSource`] or
    /// [`DestinationCasPrecondition::MustMatchDigest`]).
    ///
    /// Raw local filesystem writers that cannot prevent concurrent external writers from being
    /// overwritten in a verify-to-rename window MUST return `false` and fail closed.
    fn supports_atomic_replace(&self) -> bool {
        true
    }

    /// Atomically enforce `req.precondition` and persist `req.content` to `req.relative_path`.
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

#[cfg(test)]
type BeforePublishHook = Arc<dyn Fn() + Send + Sync>;

struct ConfinedCasRootEntry {
    confined_root: ConfinedRoot,
    writable: bool,
    max_read_bytes: usize,
    max_write_bytes: usize,
    max_list_entries: usize,
    root_lock: CrossInstanceRootLock,
    #[cfg(test)]
    before_publish_hook: Mutex<Option<BeforePublishHook>>,
}

impl std::fmt::Debug for ConfinedCasRootEntry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConfinedCasRootEntry")
            .field("confined_root", &self.confined_root)
            .field("writable", &self.writable)
            .field("max_read_bytes", &self.max_read_bytes)
            .field("max_write_bytes", &self.max_write_bytes)
            .field("max_list_entries", &self.max_list_entries)
            .field("root_lock", &self.root_lock)
            .finish_non_exhaustive()
    }
}

/// Handle-confined [`BrokeredCasWritePort`] and [`HostCapProxy`] backed by
/// [`oms_platform_fs_safe::ConfinedRoot`].
///
/// Security invariants:
/// - Serializes all brokered mutations (`fs_write_cas`, `fs_write`, `fs_remove`, `fs_rename`)
///   across every [`ConfinedRootCasWriter`] instance targeting the same canonical root via a
///   process-wide canonical-root lock plus an exclusive OS `flock` on the confined root directory
///   handle on Unix.
/// - For [`DestinationCasPrecondition::MustNotExist`], publishes strictly through kernel-atomic
///   non-replacing rename (`overwrite = false`: `renameat2(RENAME_NOREPLACE)` on Linux,
///   `renameatx_np(RENAME_EXCL)` on macOS, non-replacing `FileRenameInformationEx` on Windows),
///   mapping concurrent creation to [`SdkError::FenceConflict`] without overwriting any file.
/// - For [`DestinationCasPrecondition::SameAsSource`] and
///   [`DestinationCasPrecondition::MustMatchDigest`], **fails closed** with
///   [`SdkError::CapabilityDenied`] (`supports_atomic_replace() == false`) because raw local OS
///   filesystems lack a kernel-atomic conditional-replace primitive that can enforce a
///   content-version precondition against external editors or concurrent processes. Replacing an
///   existing file requires an authoritative content-versioned [`BrokeredCasWritePort`] backend.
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
        let (confined_root, root_lock) = open_confined_root_with_lock(&config.root_dir)?;
        let entry = Arc::new(ConfinedCasRootEntry {
            confined_root,
            writable: config.writable,
            max_read_bytes: config.max_read_bytes.max(1),
            max_write_bytes: config.max_write_bytes.max(1),
            max_list_entries: config.max_list_entries.max(1),
            root_lock,
            #[cfg(test)]
            before_publish_hook: Mutex::new(None),
        });
        let mut roots = BTreeMap::new();
        roots.insert(root_handle, entry);
        Ok(Self {
            roots,
            expected_epochs: None,
        })
    }

    #[cfg(test)]
    fn set_before_publish_hook(
        &self,
        root_handle: &ResourceHandleId,
        hook: Option<BeforePublishHook>,
    ) {
        if let Some(entry) = self.roots.get(root_handle) {
            let mut guard = entry
                .before_publish_hook
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *guard = hook;
        }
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
            let mut guard = lock.write().unwrap_or_else(PoisonError::into_inner);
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
        let active = *lock.read().unwrap_or_else(PoisonError::into_inner);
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
    fn supports_atomic_replace(&self) -> bool {
        false
    }

    async fn fs_write_cas(
        &self,
        req: BrokeredCasWriteRequest,
    ) -> Result<HostFsWriteResponse, SdkError> {
        let entry = self.resolve_root(&req.root_handle)?;
        let expected_epochs = self.expected_epochs.clone();

        tokio::task::spawn_blocking(move || {
            let _guard = entry.root_lock.lock()?;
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
            if !is_sha256_hex(&req.precondition.source.expected_sha256) {
                return Err(SdkError::InvalidArgument(
                    "invalid source expected_sha256 digest".to_owned(),
                ));
            }

            // Enforce atomic publication preconditions fail-closed. Raw local OS filesystems do
            // not provide a kernel-atomic conditional-replace syscall for overwriting existing
            // files against external editors or concurrent processes; only exclusive create-new
            // publication (`MustNotExist`, `overwrite = false`) is kernel-atomic.
            match &req.precondition.destination {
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
                    return Err(SdkError::CapabilityDenied(
                        "in-place CAS replacement (`SameAsSource`) is refused by raw local filesystem ConfinedRootCasWriter: local OS rename cannot atomically enforce a content-version precondition against external editors or concurrent processes; publish to a new path (`MustNotExist`) or use a content-versioned atomic BrokeredCasWritePort backend"
                            .to_owned(),
                    ));
                }
                DestinationCasPrecondition::MustMatchDigest {
                    expected_sha256, ..
                } => {
                    if !req.overwrite {
                        return Err(SdkError::InvalidArgument(
                            "MustMatchDigest CAS overwrite requires `overwrite: true`".to_owned(),
                        ));
                    }
                    if !is_sha256_hex(expected_sha256) {
                        return Err(SdkError::InvalidArgument(
                            "invalid destination expected_sha256 digest".to_owned(),
                        ));
                    }
                    return Err(SdkError::CapabilityDenied(
                        "existing-file CAS replacement (`MustMatchDigest`) is refused by raw local filesystem ConfinedRootCasWriter: local OS rename cannot atomically enforce a content-version precondition against external editors or concurrent processes; publish to a new path (`MustNotExist`) or use a content-versioned atomic BrokeredCasWritePort backend"
                            .to_owned(),
                    ));
                }
                DestinationCasPrecondition::MustNotExist => {
                    if req.relative_path == req.precondition.source.source_path {
                        return Err(SdkError::InvalidArgument(
                            "MustNotExist precondition requires destination_path != source_path"
                                .to_owned(),
                        ));
                    }
                }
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

            // Step 2: Reject symlinks and pre-existing destinations before allocating a temp file.
            match entry.confined_root.stat_entry(req.relative_path.as_str()) {
                Err(FsSafeError::NotFound { .. }) => {}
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

            #[cfg(test)]
            {
                let hook = entry
                    .before_publish_hook
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone();
                if let Some(callback) = hook {
                    callback();
                }
            }

            // Step 3: Publish strictly via kernel-atomic non-replacing rename (`overwrite = false`:
            // `RENAME_NOREPLACE` on Linux, `RENAME_EXCL` on macOS, non-replacing
            // `FileRenameInformationEx` on Windows). Any external writer or process creating the
            // destination even inside the verify->rename gap triggers `AlreadyExists` ->
            // `FenceConflict` without ever being overwritten.
            entry
                .confined_root
                .write_file_atomic(
                    req.relative_path.as_str(),
                    &req.content,
                    req.create_parents,
                    false,
                )
                .map_err(|err| match err {
                    FsSafeError::AlreadyExists { path } => SdkError::FenceConflict(format!(
                        "destination `{path}` was concurrently created before atomic exclusive publication"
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
            let _guard = entry.root_lock.lock()?;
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
            let _guard = entry.root_lock.lock()?;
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
            let _guard = entry.root_lock.lock()?;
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

    let file = root.open_file_readonly(rel).map_err(|err| match err {
        FsSafeError::NotFound { .. } => SdkError::FenceConflict(format!(
            "{role} `{rel}` disappeared prior to atomic CAS commit"
        )),
        other => map_fs_safe_error(other),
    })?;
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

#[cfg(test)]
mod tests;
