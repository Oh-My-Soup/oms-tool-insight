//! Fail-closed capability grant validation (`R13`, `CS-34`) for all tools and workflows in
//! `oms-tool-insight`.
//!
//! Every entry point enforces two invariants prior to any I/O or subprocess launch:
//! 1. An empty `granted_capabilities` slice ALWAYS fails closed with
//!    [`SdkError::CapabilityDenied`].
//! 2. Every filesystem read, directory list, filesystem write, and process spawn requires an
//!    explicit matching [`CapabilitySpec`] grant covering the target handle, path prefix, and
//!    byte/network constraints.

use std::path::Path;

use oms_contracts::{
    CapabilitySpec, ConflictFootprint, FsConstraints, NetworkProtocol, RedirectPolicy,
    RelativeResourcePath, ResourceHandleId, SecretHandleId, ToolInvocation,
};
use oms_sdk::{
    SdkError,
    fs_grant::{authorize_fs_list, authorize_fs_read},
};

use crate::confined_exec::ProgramAllowlist;

/// Default workspace root resource handle advertised in static descriptors and manifests.
pub const DEFAULT_ROOT_HANDLE: &str = "workspace-root";

/// Program handle for workspace verification checkers (`verify` and `cleanse`).
pub const CHECKER_PROGRAM_HANDLE: &str = "workspace-checker";

/// Specific host-controlled program handle for Cargo checks.
pub const CHECKER_CARGO_HANDLE: &str = "checker-cargo";

/// Specific host-controlled program handle for Go checks.
pub const CHECKER_GO_HANDLE: &str = "checker-go";

/// Specific host-controlled program handle for Ruff checks.
pub const CHECKER_RUFF_HANDLE: &str = "checker-ruff";

/// Specific host-controlled program handle for Biome checks.
pub const CHECKER_BIOME_HANDLE: &str = "checker-biome";

/// Specific host-controlled program handle for `ESLint` checks.
pub const CHECKER_ESLINT_HANDLE: &str = "checker-eslint";

/// Specific host-controlled program handle for `ShellCheck` checks.
pub const CHECKER_SHELLCHECK_HANDLE: &str = "checker-shellcheck";

/// Specific host-controlled program handle for Pyright checks.
pub const CHECKER_PYRIGHT_HANDLE: &str = "checker-pyright";

/// Specific host-controlled program handle for Mypy checks.
pub const CHECKER_MYPY_HANDLE: &str = "checker-mypy";

/// Specific host-controlled program handle for TypeScript (`tsc`) checks.
pub const CHECKER_TSC_HANDLE: &str = "checker-tsc";

/// Program handle for host-allowlisted workspace benchmark/probe executions (`bench` and `probe`).
pub const BENCH_PROGRAM_HANDLE: &str = "workspace-bench";

/// Program handle for read-only `--version` toolchain probes (`environment`).
pub const TOOLCHAIN_PROGRAM_HANDLE: &str = "toolchain-probe";

/// Canonical `CapabilitySpec::SecretUse` operation identifier for brokered `jfind` judges.
pub const JUDGE_SECRET_OPERATION: &str = "jfind_judge";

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

/// Fail-closed check authorizing `(program, args)` strictly through a granted
/// [`CapabilitySpec::ProcessSpawn`] handle that is bound in the host-controlled
/// [`ProgramAllowlist`].
///
/// Returns the exact authorized [`ResourceHandleId`] to pass to [`crate::ConfinedCommandRequest`].
pub fn require_authorized_program_spawn(
    invocation: &ToolInvocation,
    candidate_handles: &[ResourceHandleId],
    program: &str,
    args: &[String],
    working_dir: &Path,
    allowlist: &ProgramAllowlist,
    needs_network: bool,
) -> Result<ResourceHandleId, SdkError> {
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
        for granted_handle in allowed_program_handles {
            if !candidate_handles.is_empty() && !candidate_handles.contains(granted_handle) {
                continue;
            }
            if allowlist
                .authorize_request(granted_handle, program, args, working_dir)
                .is_ok()
            {
                return Ok(granted_handle.clone());
            }
        }
    }
    Err(SdkError::CapabilityDenied(format!(
        "tool `{}` denied process_spawn for executable `{program}`: no granted handle authorizes it in the host allowlist",
        invocation.tool_id
    )))
}

/// Fail-closed check authorizing outbound network egress strictly to `expected_origin` with the
/// required transport `protocol` and `required_redirect_policy`.
pub fn require_network_connect(
    invocation: &ToolInvocation,
    expected_origin: &str,
    protocol: NetworkProtocol,
    required_redirect_policy: &RedirectPolicy,
) -> Result<(), SdkError> {
    require_non_empty_grants(invocation)?;
    let Some(canonical_expected) = normalize_https_origin(expected_origin) else {
        return Err(SdkError::CapabilityDenied(format!(
            "tool `{}` denied network_connect: invalid target origin `{expected_origin}`",
            invocation.tool_id
        )));
    };
    for cap in &invocation.granted_capabilities {
        let CapabilitySpec::NetworkConnect {
            origin,
            protocol: granted_protocol,
            redirect_policy,
        } = cap
        else {
            continue;
        };
        if *granted_protocol != protocol || redirect_policy != required_redirect_policy {
            continue;
        }
        if normalize_https_origin(origin).as_deref() == Some(canonical_expected.as_str()) {
            return Ok(());
        }
    }
    Err(SdkError::CapabilityDenied(format!(
        "tool `{}` denied network_connect to `{canonical_expected}` (protocol={protocol:?}, redirect_policy={required_redirect_policy:?})",
        invocation.tool_id
    )))
}

/// Fail-closed check authorizing use of `secret_handle` strictly for `expected_origin` and
/// `operation`.
pub fn require_secret_use(
    invocation: &ToolInvocation,
    secret_handle: &SecretHandleId,
    expected_origin: &str,
    operation: &str,
) -> Result<(), SdkError> {
    require_non_empty_grants(invocation)?;
    let Some(canonical_expected) = normalize_https_origin(expected_origin) else {
        return Err(SdkError::CapabilityDenied(format!(
            "tool `{}` denied secret_use: invalid destination origin `{expected_origin}`",
            invocation.tool_id
        )));
    };
    for cap in &invocation.granted_capabilities {
        let CapabilitySpec::SecretUse {
            secret_handle: granted_secret,
            destination_origin,
            operation: granted_operation,
        } = cap
        else {
            continue;
        };
        if granted_secret != secret_handle || granted_operation != operation {
            continue;
        }
        if normalize_https_origin(destination_origin).as_deref()
            == Some(canonical_expected.as_str())
        {
            return Ok(());
        }
    }
    Err(SdkError::CapabilityDenied(format!(
        "tool `{}` denied secret_use for `{secret_handle}` targeting `{canonical_expected}` (operation `{operation}`)",
        invocation.tool_id
    )))
}

/// Normalize a strict HTTPS origin (`https://host[:port]`, no path/query/fragment/userinfo) to
/// lowercase with default port `:443` elided.
pub fn normalize_https_origin(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains(['/', '?', '#', '@'].as_slice()) && !trimmed.starts_with("https://")
    {
        return None;
    }
    let rest = trimmed.strip_prefix("https://")?;
    if rest.is_empty()
        || rest.contains(['/', '?', '#', '@'])
        || rest.chars().any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return None;
    }
    let (host, port) = if let Some(bracket_rest) = rest.strip_prefix('[') {
        let (ipv6_str, after) = bracket_rest.split_once(']')?;
        let ipv6 = ipv6_str.parse::<std::net::Ipv6Addr>().ok()?;
        let port = if after.is_empty() {
            443
        } else {
            let port_val = after.strip_prefix(':')?.parse::<u16>().ok()?;
            if port_val == 0 {
                return None;
            }
            port_val
        };
        (format!("[{ipv6}]"), port)
    } else if let Some((host_part, port_str)) = rest.rsplit_once(':') {
        if host_part.contains(':') {
            return None;
        }
        let port_val = port_str.parse::<u16>().ok()?;
        if port_val == 0 {
            return None;
        }
        (
            host_part.trim_end_matches('.').to_ascii_lowercase(),
            port_val,
        )
    } else {
        (rest.trim_end_matches('.').to_ascii_lowercase(), 443)
    };
    if host.is_empty() {
        return None;
    }
    if port == 443 {
        Some(format!("https://{host}"))
    } else {
        Some(format!("https://{host}:{port}"))
    }
}

/// Build an explicit HTTPS [`CapabilitySpec::NetworkConnect`] with [`RedirectPolicy::DenyAll`].
pub fn network_connect_capability(origin: &str) -> CapabilitySpec {
    CapabilitySpec::NetworkConnect {
        origin: normalize_https_origin(origin).unwrap_or_else(|| origin.to_owned()),
        protocol: NetworkProtocol::Https,
        redirect_policy: RedirectPolicy::DenyAll,
    }
}

/// Build an explicit destination-bound [`CapabilitySpec::SecretUse`] capability requirement.
pub fn secret_use_capability(
    secret_handle: SecretHandleId,
    destination_origin: &str,
    operation: &str,
) -> CapabilitySpec {
    CapabilitySpec::SecretUse {
        secret_handle,
        destination_origin: normalize_https_origin(destination_origin)
            .unwrap_or_else(|| destination_origin.to_owned()),
        operation: operation.to_owned(),
    }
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
