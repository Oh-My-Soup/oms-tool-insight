//! Fail-closed capability grant validation (`R13`, `CS-34`) for all tools and workflows in
//! `oms-tool-insight`.
//!
//! Every entry point enforces two invariants prior to any I/O or subprocess launch:
//! 1. An empty `granted_capabilities` slice ALWAYS fails closed with
//!    [`SdkError::CapabilityDenied`].
//! 2. Every filesystem read, directory list, filesystem write, and process spawn requires an
//!    explicit matching [`CapabilitySpec`] grant covering the target handle, path prefix, and
//!    byte/network constraints.

use oms_contracts::{
    CapabilitySpec, ConflictFootprint, FsConstraints, RelativeResourcePath, ResourceHandleId,
    ToolInvocation,
};
use oms_sdk::{
    SdkError,
    fs_grant::{authorize_fs_list, authorize_fs_read},
};

/// Default workspace root resource handle advertised in static descriptors and manifests.
pub const DEFAULT_ROOT_HANDLE: &str = "workspace-root";

/// Program handle for workspace verification checkers (`verify` and `cleanse`).
pub const CHECKER_PROGRAM_HANDLE: &str = "workspace-checker";

/// Program handle for workspace benchmark/probe executions (`bench` and `probe`).
pub const BENCH_PROGRAM_HANDLE: &str = "workspace-bench";

/// Program handle for read-only toolchain version probes (`environment`).
pub const TOOLCHAIN_PROGRAM_HANDLE: &str = "toolchain-probe";

/// Enforce that `invocation.granted_capabilities` is non-empty, failing closed with
/// [`SdkError::CapabilityDenied`] whenever no capability grant was issued.
pub fn require_non_empty_grants(invocation: &ToolInvocation) -> Result<(), SdkError> {
    if invocation.granted_capabilities.is_empty() {
        return Err(SdkError::CapabilityDenied(format!(
            "tool `{}` denied: granted_capabilities is empty (fail-closed)",
            invocation.tool_id
        )));
    }
    Ok(())
}

/// Fail-closed check authorizing a brokered file read of up to `max_bytes` bytes.
pub fn require_fs_read(
    invocation: &ToolInvocation,
    root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
    max_bytes: u64,
) -> Result<(), SdkError> {
    require_non_empty_grants(invocation)?;
    if !authorize_fs_read(
        &invocation.granted_capabilities,
        root_handle,
        relative_path,
        max_bytes,
    ) {
        return Err(SdkError::CapabilityDenied(format!(
            "tool `{}` denied fs_read of `{}` under root `{root_handle}` (max_bytes={max_bytes})",
            invocation.tool_id,
            relative_path.as_str()
        )));
    }
    Ok(())
}

/// Fail-closed check authorizing a brokered directory listing at `relative_path`.
pub fn require_fs_list(
    invocation: &ToolInvocation,
    root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
) -> Result<(), SdkError> {
    require_non_empty_grants(invocation)?;
    if !authorize_fs_list(&invocation.granted_capabilities, root_handle, relative_path) {
        return Err(SdkError::CapabilityDenied(format!(
            "tool `{}` denied fs_list of `{}` under root `{root_handle}`",
            invocation.tool_id,
            relative_path.as_str()
        )));
    }
    Ok(())
}

/// Fail-closed check authorizing an atomic file write of `byte_len` bytes to `relative_path`.
pub fn require_fs_write(
    invocation: &ToolInvocation,
    root_handle: &ResourceHandleId,
    relative_path: &RelativeResourcePath,
    byte_len: u64,
) -> Result<(), SdkError> {
    require_non_empty_grants(invocation)?;
    if !authorize_fs_write(
        &invocation.granted_capabilities,
        root_handle,
        relative_path,
        byte_len,
    ) {
        return Err(SdkError::CapabilityDenied(format!(
            "tool `{}` denied fs_write of `{}` under root `{root_handle}` (bytes={byte_len})",
            invocation.tool_id,
            relative_path.as_str()
        )));
    }
    Ok(())
}

/// Evaluate whether `granted_capabilities` explicitly authorizes writing `byte_len` bytes at
/// `req_path` beneath `req_root`.
pub fn authorize_fs_write(
    granted_capabilities: &[CapabilitySpec],
    req_root: &ResourceHandleId,
    req_path: &RelativeResourcePath,
    byte_len: u64,
) -> bool {
    if granted_capabilities.is_empty() || req_path.is_root() {
        return false;
    }
    for cap in granted_capabilities {
        let CapabilitySpec::FsWrite {
            root_handle,
            subpath,
            max_write_bytes,
        } = cap
        else {
            continue;
        };
        if root_handle != req_root {
            continue;
        }
        if !path_within_subpath(subpath.as_ref(), req_path) {
            continue;
        }
        if let Some(limit) = max_write_bytes {
            if byte_len > *limit {
                continue;
            }
        }
        return true;
    }
    false
}

/// Fail-closed check authorizing a confined subprocess spawn for `program_handle`.
pub fn require_process_spawn(
    invocation: &ToolInvocation,
    program_handle: &ResourceHandleId,
    needs_network: bool,
) -> Result<(), SdkError> {
    require_non_empty_grants(invocation)?;
    for cap in &invocation.granted_capabilities {
        let CapabilitySpec::ProcessSpawn {
            allowed_program_handles,
            allow_network,
        } = cap
        else {
            continue;
        };
        if needs_network && !allow_network {
            continue;
        }
        if allowed_program_handles.contains(program_handle) {
            return Ok(());
        }
    }
    Err(SdkError::CapabilityDenied(format!(
        "tool `{}` denied process_spawn for program handle `{program_handle}`",
        invocation.tool_id
    )))
}

/// Resolve an optional caller-supplied `root_handle`, defaulting to `default_handle`.
pub fn resolve_root_handle(
    raw: Option<&str>,
    default_handle: &str,
) -> Result<ResourceHandleId, SdkError> {
    let selected = raw.unwrap_or(default_handle);
    Ok(ResourceHandleId::new(selected)?)
}

/// Build the standard read-only workspace [`CapabilitySpec::FsRead`] requirement for descriptors.
pub fn fs_read_capability(
    root_handle: &str,
    allow_list_dir: bool,
    max_read_bytes: Option<u64>,
) -> Vec<CapabilitySpec> {
    ResourceHandleId::new(root_handle)
        .ok()
        .map(|handle| CapabilitySpec::FsRead {
            root_handle: handle,
            subpath: None,
            constraints: FsConstraints {
                max_read_bytes,
                allow_list_dir,
                allow_subdirectories: true,
                allowed_extensions: Vec::new(),
            },
        })
        .into_iter()
        .collect()
}

/// Build a non-network [`CapabilitySpec::ProcessSpawn`] requirement for descriptors.
pub fn process_spawn_capability(program_handle: &str) -> Vec<CapabilitySpec> {
    ResourceHandleId::new(program_handle)
        .ok()
        .map(|handle| CapabilitySpec::ProcessSpawn {
            allowed_program_handles: vec![handle],
            allow_network: false,
        })
        .into_iter()
        .collect()
}

/// Build a read-only [`ConflictFootprint`] for tools reading `root_handle`.
pub fn workspace_read_footprint(root_handle: &str) -> Option<ConflictFootprint> {
    ResourceHandleId::new(root_handle)
        .ok()
        .map(|handle| ConflictFootprint {
            read_resources: vec![handle],
            ..ConflictFootprint::default()
        })
}

/// Build a write [`ConflictFootprint`] for tools mutating `root_handle`.
pub fn workspace_write_footprint(root_handle: &str) -> Option<ConflictFootprint> {
    ResourceHandleId::new(root_handle)
        .ok()
        .map(|handle| ConflictFootprint {
            read_resources: vec![handle.clone()],
            write_resources: vec![handle],
            ..ConflictFootprint::default()
        })
}

fn path_within_subpath(
    subpath: Option<&RelativeResourcePath>,
    req_path: &RelativeResourcePath,
) -> bool {
    match subpath {
        None => true,
        Some(prefix) if prefix.is_root() => true,
        Some(prefix) => {
            let req = req_path.as_str();
            let pref = prefix.as_str();
            req == pref
                || req
                    .strip_prefix(pref)
                    .is_some_and(|rest| rest.starts_with('/'))
        }
    }
}
