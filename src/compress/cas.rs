//! Atomic content compare-and-swap (CAS) brokered write port and handle-confined
//! [`oms_platform_fs_safe::ConfinedRoot`] implementation for `compress`.
//!
//! [`BrokeredCasWritePort`] declares which cross-file atomic publication capabilities its storage
//! actually provides. [`ConfinedRootCasWriter`] keeps its broader cross-instance mutation lock,
//! but advertises no CAS publication capability: raw local filesystems cannot atomically bind an
//! exact source content version to either destination creation or replacement against arbitrary
//! external writers. It therefore fails closed for every [`ContentCasPrecondition`].

mod root_lock;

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

/// Atomic publication capability required by a [`ContentCasPrecondition`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CasPublicationCapability {
    /// Atomically bind the expected source content version to creation of a still-absent
    /// destination.
    SourceConditionedCreate,
    /// Atomically bind the expected source and destination content versions to replacement.
    ContentConditionedReplace,
}

impl DestinationCasPrecondition {
    const fn required_capability(&self) -> CasPublicationCapability {
        match self {
            Self::MustNotExist => CasPublicationCapability::SourceConditionedCreate,
            Self::SameAsSource | Self::MustMatchDigest { .. } => {
                CasPublicationCapability::ContentConditionedReplace
            }
        }
    }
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
/// Implementations MUST validate fencing epochs and enforce the complete `req.precondition`
/// atomically at publication time, with no source-verification-to-publication gap against external
/// processes or independent writer instances. If storage cannot provide the required
/// [`CasPublicationCapability`], the implementation MUST advertise that fact and fail closed with
/// [`SdkError::CapabilityDenied`] without mutating either path.
#[async_trait]
pub trait BrokeredCasWritePort: Send + Sync {
    /// Whether this broker atomically provides `capability` against arbitrary external writers.
    ///
    /// Process-local mutexes, advisory locks, and a final re-read do not satisfy this contract.
    fn supports_cas_capability(&self, capability: CasPublicationCapability) -> bool;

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

struct ConfinedCasRootEntry {
    confined_root: ConfinedRoot,
    writable: bool,
    max_read_bytes: usize,
    max_write_bytes: usize,
    max_list_entries: usize,
    root_lock: CrossInstanceRootLock,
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
/// The cross-instance root lock serializes broker-mediated mutations, including cooperating Unix
/// processes that take the same advisory `flock`. It does not exclude arbitrary external editors,
/// so this raw filesystem adapter advertises neither
/// [`CasPublicationCapability::SourceConditionedCreate`] nor
/// [`CasPublicationCapability::ContentConditionedReplace`] and fails closed for CAS publication.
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

    /// Update the active fencing epochs after serializing behind every affected root mutation lock.
    ///
    /// Locks are acquired in resource-handle order (the deterministic [`BTreeMap`] iteration
    /// order), so this update cannot return between a mutation's epoch validation and effect.
    pub fn update_expected_epochs(&self, epochs: EpochSnapshot) -> Result<(), SdkError> {
        let mut root_guards = Vec::with_capacity(self.roots.len());
        for entry in self.roots.values() {
            root_guards.push(entry.root_lock.lock()?);
        }
        if let Some(lock) = &self.expected_epochs {
            let mut guard = lock.write().unwrap_or_else(PoisonError::into_inner);
            *guard = epochs;
        }
        drop(root_guards);
        Ok(())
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
    fn supports_cas_capability(&self, _capability: CasPublicationCapability) -> bool {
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

            let capability = req.precondition.destination.required_capability();
            Err(SdkError::CapabilityDenied(format!(
                "ConfinedRootCasWriter cannot provide {capability:?} atomically against arbitrary external writers; use an authoritative content-versioned BrokeredCasWritePort"
            )))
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
