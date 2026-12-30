//! `oms-tool-insight` — Opt-in confined codebase insight 11-tool suite, semantic judge-guided
//! `jfind` search, parallel project diagnostics repair (`cleanse`), and multi-round prose
//! compression (`compress`) for OMS (RFC-0001 / RFC-0002).
//!
//! # Security Architecture
//! - `#![forbid(unsafe_code)]` across the entire library and binary crate.
//! - **Fail-Closed Capability Enforcement**: Every tool invocation immediately fails closed with
//!   [`oms_sdk::SdkError::CapabilityDenied`] whenever `granted_capabilities` is empty or does
//!   not explicitly authorize the requested handle, relative path, or program handle.
//! - **Strict Read/Exec/Write Separation**: Read-only tools (`slice`, `impact`, `context`,
//!   `contract`, `digest`, `survey`, `changes`, `jfind`) hold only `FsRead` via
//!   [`oms_sdk::HostCapProxy`] / [`oms_platform_fs_safe::ConfinedRoot`] without following escaping
//!   symlinks. Execution surfaces (`verify`, `probe`, `bench`, `environment`, `cleanse`) run
//!   strictly under [`oms_confinement`] (`SchedulingClass::Exec`, `allow_network = false`, clean
//!   allowlisted environment, disposable temp directories). `compress` writes ONLY explicitly
//!   reviewed and approved drafts via atomic content-CAS [`compress::BrokeredCasWritePort`].
//! - **Bounded Resources & Secret Redaction (`CS-37`, `CS-55`)**: Hard ceilings on indexed file
//!   counts, per-file byte limits, verified passage counts, parallel cleanse workers, output
//!   bytes, and timeouts, with automatic credential scrubbing across diagnostics and evidence.

#![forbid(unsafe_code)]

pub mod caps;
pub mod cleanse;
pub mod compress;
pub mod confined_exec;
pub mod error;
pub mod insight;
pub mod jfind;
pub mod limits;
pub mod workspace_fs;

use std::sync::Arc;

pub use caps::{
    BENCH_PROGRAM_HANDLE, CHECKER_BIOME_HANDLE, CHECKER_CARGO_HANDLE, CHECKER_ESLINT_HANDLE,
    CHECKER_GO_HANDLE, CHECKER_MYPY_HANDLE, CHECKER_PROGRAM_HANDLE, CHECKER_PYRIGHT_HANDLE,
    CHECKER_RUFF_HANDLE, CHECKER_SHELLCHECK_HANDLE, CHECKER_TSC_HANDLE, DEFAULT_ROOT_HANDLE,
    JUDGE_SECRET_OPERATION, TOOLCHAIN_PROGRAM_HANDLE, network_connect_capability,
    secret_use_capability,
};
pub use confined_exec::{
    BrokeredExecutable, CapturedStreamIdentity, ConfinedCommandRequest, ConfinedCommandResult,
    ConfinedExecPort, ExecutableArgPolicy, OmsConfinedExecutor, ProgramAllowlist,
    confined_resource_limits, is_forbidden_extra_env_key, resolve_executable_outside_workspace,
    validate_direct_executable, validate_finite_rlimits,
};
pub use error::{
    InsightError, REDACTED_MARKER, sanitize_json_value, sanitize_output_text, scrub_secrets,
    truncate_utf8_bytes,
};
pub use insight::{
    BenchTool, BrokeredCheckSpec, ChangesTool, ContextDeltaTool, ContractTool, DigestTool,
    EnvironmentTool, EvidenceLedger, ImpactTool, InsightPack, InsightPackConfig, ProbeTool,
    SliceTool, SurveyTool, VerificationEvidenceKind, VerifyTool,
};
pub use jfind::{
    BrokeredHttpJudge, BrokeredHttpJudgeConfig, JfindConfig, JfindHit, JfindResult, JfindTool,
    JudgeDnsResolver, JudgeEgressAuthority, LexicalFallbackJudge, LexicalPriorRanker,
    PassageJudgePort, StaticJudgeDnsResolver, TokioJudgeDnsResolver, canonical_https_origin,
    is_forbidden_ip, validate_judge_endpoint_url,
};
pub use limits::{
    DEFAULT_MAX_CLEANSE_WORKERS, DEFAULT_MAX_COMPRESS_ROUNDS, DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_FILES, HARD_MAX_CLEANSE_WORKERS, HARD_MAX_COMPRESS_ROUNDS, HARD_MAX_FILE_BYTES,
    HARD_MAX_FILES, HARD_MAX_VERIFIED_PASSAGES, InsightLimits, MAX_PASSAGES_PER_FILE,
};
use oms_contracts::{ContractSlot, TrustClass};
use oms_sdk::{RpcToolServer, default_handshake_info};
use oms_wire::{WireLimits, proto::HandshakeInfo};
pub use workspace_fs::{
    BrokeredWorkspaceReader, ConfinedRootReader, LoadedWorkspaceFile, VerificationInputSnapshot,
    WorkspaceFileEntry, WorkspaceSnapshot, compute_verification_revision,
    is_verification_input_file,
};

/// Canonical OMS module identifier advertised in `oms-module.toml` and RPC `Hello`.
pub const MODULE_ID: &str = "oms/tool-insight";

/// Canonical OMS publisher identifier advertised in `oms-module.toml`.
pub const PUBLISHER_ID: &str = "oms-dev";

/// Semantic package version of `oms-tool-insight`.
pub const MODULE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Embedded `oms-module.toml` manifest for this confined native module.
pub fn module_manifest_toml() -> &'static str {
    include_str!("../oms-module.toml")
}

/// Build the RPC [`HandshakeInfo`] advertised by `oms-tool-insight`.
pub fn handshake_info(limits: &WireLimits) -> HandshakeInfo {
    default_handshake_info(
        MODULE_ID,
        MODULE_VERSION,
        TrustClass::ConfinedNative,
        &[ContractSlot::Tool],
        limits,
    )
}

/// Build a ready-to-serve [`RpcToolServer`] hosting all 11 [`InsightPack`] tools plus
/// [`JfindTool`].
pub fn build_rpc_server(config: InsightPackConfig) -> RpcToolServer {
    let limits = WireLimits::default();
    let jfind_cfg = JfindConfig {
        default_root_handle: config.default_root_handle.clone(),
        limits: config.limits.clamped(),
        ..JfindConfig::default()
    };
    let pack = InsightPack::new(config);
    let server = RpcToolServer::new(handshake_info(&limits)).with_limits(limits);
    pack.register_into(server)
        .with_tool(Arc::new(JfindTool::with_lexical_fallback(jfind_cfg)))
}
