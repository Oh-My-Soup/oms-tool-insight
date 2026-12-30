//! Fail-closed subprocess execution strictly backed by [`oms_confinement`] and a host-controlled
//! handle-to-executable [`ProgramAllowlist`].
//!
//! Every command launched by `verify`, `probe`, `bench`, `environment`, and `cleanse` runs under
//! an explicit [`oms_confinement::ConfinementPolicy`] with:
//! - Host-controlled handle-to-executable allowlist resolution (no arbitrary `argv[0]` PATH lookup)
//! - `allow_network = false`, `allow_unix_sockets = false`
//! - `disable_core_dumps = true` and finite fail-closed rlimits (`RLIMIT_NOFILE`, `RLIMIT_FSIZE`,
//!   `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_NPROC`)
//! - Clean allowlisted environment (zero ambient secret propagation)
//! - Explicit read-only / read-write path grants (or disposable private temp directory)
//! - Hard capture byte ceiling and wall-clock deadline with whole process-tree kill on timeout
//!   or cancellation.

mod allowlist;

use std::{
    env,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

use allowlist::validate_program_syntax;
pub use allowlist::{
    BrokeredExecutable, ExecutableArgPolicy, ProgramAllowlist,
    resolve_executable_outside_workspace, validate_direct_executable,
};
use async_trait::async_trait;
use oms_confinement::{
    AppliedConfinement, CHILD_LOCALE, CaptureEnd, ConfinementPolicy, Guarantee, GuaranteeStatus,
    ResourceLimits, StdioConfig, capture_output, spawn_confined_with_stdio,
};
use oms_contracts::ResourceHandleId;
use oms_sdk::CancelSignal;
use tempfile::TempDir;

use crate::{
    error::{InsightError, sanitize_output_text, scrub_secrets},
    limits::{
        CONFINED_SINGLE_MAX_ADDRESS_SPACE_BYTES, CONFINED_SINGLE_MAX_FILE_SIZE_BYTES,
        CONFINED_SINGLE_MAX_OPEN_FILES, CONFINED_SINGLE_MAX_PROCESSES,
        CONFINED_SUBPROCESS_MAX_ADDRESS_SPACE_BYTES, CONFINED_SUBPROCESS_MAX_FILE_SIZE_BYTES,
        CONFINED_SUBPROCESS_MAX_OPEN_FILES, CONFINED_SUBPROCESS_MAX_PROCESSES,
        DEFAULT_CAPTURE_BYTES, DEFAULT_COMMAND_TIMEOUT, HARD_MAX_CAPTURE_BYTES,
        HARD_MAX_COMMAND_TIMEOUT, HARD_MAX_SUBPROCESS_CPU_SECONDS,
    },
};

/// Environment variable names blocked from caller-supplied `extra_env` overrides (`CS-54`, `R13`).
const FORBIDDEN_EXTRA_ENV_KEYS: &[&str] = &[
    "PATH",
    "PATHEXT",
    "HOME",
    "USERPROFILE",
    "TMPDIR",
    "TMP",
    "TEMP",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "LD_CONFIG",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PYTHONHOME",
    "NODE_OPTIONS",
    "NODE_PATH",
    "RUBYOPT",
    "PERL5OPT",
    "RUSTC_WRAPPER",
    "RUSTC_WORKSPACE_WRAPPER",
    "CARGO_TARGET_RUNNER",
    "BASH_ENV",
    "ENV",
    "IFS",
    "ZDOTDIR",
    "GCONV_PATH",
    "LOCPATH",
    "HOSTALIASES",
    "GIT_SSH_COMMAND",
    "GIT_EXEC_PATH",
    "GIT_EXTERNAL_DIFF",
];

/// Non-secret host environment variables optionally forwarded when resolving toolchains.
const SAFE_ENV_KEYS: &[&str] = &["HOME", "USERPROFILE", "RUSTUP_HOME", "CARGO_HOME"];

/// Specification of one confined subprocess execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedCommandRequest {
    /// Authorized program handle bound in the host [`ProgramAllowlist`] (`None` fails closed).
    pub program_handle: Option<ResourceHandleId>,
    /// Allowlisted executable name or host-pinned absolute path.
    pub program: String,
    /// Ordered CLI arguments (never shell-interpolated).
    pub args: Vec<String>,
    /// Confined working directory (must be an existing directory).
    pub working_dir: PathBuf,
    /// Additional read-only directories authorized inside the sandbox.
    pub read_only_paths: Vec<PathBuf>,
    /// Additional read-write directories authorized inside the sandbox.
    pub read_write_paths: Vec<PathBuf>,
    /// Whether child processes are allowed to spawn sub-commands (e.g. `cargo`, `go`).
    pub allow_subprocess: bool,
    /// Explicit environment variable overrides merged onto the clean allowlist.
    pub extra_env: Vec<(String, String)>,
    /// Authorization domain identifier preventing cross-domain reuse.
    pub authorization_domain_id: String,
    /// Execution timeout (clamped to [`HARD_MAX_COMMAND_TIMEOUT`]).
    pub timeout: Duration,
    /// Combined stdout+stderr byte capture limit (clamped to [`HARD_MAX_CAPTURE_BYTES`]).
    pub max_capture_bytes: usize,
}

impl ConfinedCommandRequest {
    /// Construct a read-only, no-network confined command request with safe defaults.
    ///
    /// Callers MUST attach an authorized [`ResourceHandleId`] via [`Self::with_program_handle`]
    /// before executing on [`OmsConfinedExecutor`], which fails closed when `program_handle` is
    /// absent.
    pub fn new(
        program: impl Into<String>,
        args: Vec<String>,
        working_dir: PathBuf,
        authorization_domain_id: impl Into<String>,
    ) -> Self {
        Self {
            program_handle: None,
            program: program.into(),
            args,
            working_dir,
            read_only_paths: Vec::new(),
            read_write_paths: Vec::new(),
            allow_subprocess: false,
            extra_env: Vec::new(),
            authorization_domain_id: authorization_domain_id.into(),
            timeout: DEFAULT_COMMAND_TIMEOUT,
            max_capture_bytes: DEFAULT_CAPTURE_BYTES,
        }
    }

    /// Bind this command request to an explicitly authorized program handle.
    pub fn with_program_handle(mut self, handle: ResourceHandleId) -> Self {
        self.program_handle = Some(handle);
        self
    }
}

/// Non-reversible identity of one raw captured byte stream, computed before UTF-8 conversion or
/// output sanitization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedStreamIdentity {
    /// Lowercase SHA-256 digest of the complete captured raw bytes.
    pub sha256: String,
    /// Number of raw bytes represented by `sha256`.
    pub byte_len: u64,
}

impl CapturedStreamIdentity {
    /// Compute an identity without retaining or exposing the raw stream.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            sha256: crate::workspace_fs::sha256_hex(bytes),
            byte_len: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
        }
    }
}

/// Captured result from one confined subprocess execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedCommandResult {
    /// Process exit code (`None` when terminated by signal, timeout, or cancellation).
    pub exit_code: Option<i32>,
    /// Redacted UTF-8 stdout text.
    pub stdout: String,
    /// Redacted UTF-8 stderr text.
    pub stderr: String,
    /// Identity of raw stdout before UTF-8 conversion and sanitization.
    pub stdout_identity: Option<CapturedStreamIdentity>,
    /// Identity of raw stderr before UTF-8 conversion and sanitization.
    pub stderr_identity: Option<CapturedStreamIdentity>,
    /// `true` when output exceeded `max_capture_bytes`.
    pub truncated: bool,
    /// `true` when execution hit its wall-clock deadline.
    pub timed_out: bool,
    /// `true` when execution stopped due to cooperative cancellation.
    pub cancelled: bool,
    /// Measured wall-clock duration in milliseconds.
    pub duration_ms: u64,
}

impl ConfinedCommandResult {
    /// Returns `true` iff the process exited cleanly with status `0` and was neither timed out
    /// nor cancelled.
    pub const fn succeeded(&self) -> bool {
        matches!(self.exit_code, Some(0)) && !self.timed_out && !self.cancelled
    }
}

/// Async port for executing commands strictly under `oms-confinement` (enabling deterministic
/// offline unit testing alongside the production [`OmsConfinedExecutor`]).
#[async_trait]
pub trait ConfinedExecPort: Send + Sync + std::fmt::Debug {
    /// Execute `request` under OS confinement until exit, timeout, or `cancel`.
    async fn execute(
        &self,
        request: ConfinedCommandRequest,
        cancel: CancelSignal,
    ) -> Result<ConfinedCommandResult, InsightError>;
}

/// Production [`ConfinedExecPort`] backed by [`oms_confinement::spawn_confined_with_stdio`],
/// [`oms_confinement::capture_output`], a host-controlled [`ProgramAllowlist`], and finite
/// fail-closed kernel resource limits.
#[derive(Debug, Clone)]
pub struct OmsConfinedExecutor {
    allowlist: Arc<ProgramAllowlist>,
}

impl Default for OmsConfinedExecutor {
    fn default() -> Self {
        Self {
            allowlist: Arc::new(ProgramAllowlist::default()),
        }
    }
}

impl OmsConfinedExecutor {
    /// Construct an [`OmsConfinedExecutor`] using the default host checker/toolchain allowlist.
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct an [`OmsConfinedExecutor`] enforcing a custom host-controlled [`ProgramAllowlist`].
    pub fn with_allowlist(allowlist: Arc<ProgramAllowlist>) -> Self {
        Self { allowlist }
    }

    /// Borrow the active host-controlled [`ProgramAllowlist`].
    pub fn allowlist(&self) -> &ProgramAllowlist {
        &self.allowlist
    }

    /// Resolve the allowlisted binary and build the validated [`ConfinementPolicy`] (with finite
    /// fail-closed rlimits) that [`Self::execute`] will apply prior to spawning.
    pub fn build_policy(
        &self,
        request: &ConfinedCommandRequest,
        private_tmp_path: &Path,
    ) -> Result<ConfinementPolicy, InsightError> {
        validate_program_syntax(&request.program)?;
        let Some(ref handle) = request.program_handle else {
            return Err(InsightError::capability_denied(format!(
                "confined execution of `{}` refused: missing authorized program_handle",
                request.program
            )));
        };

        let (exec_path, search_path) = self.allowlist.resolve_for_handle(
            handle,
            &request.program,
            &request.args,
            &request.working_dir,
        )?;

        let timeout = request
            .timeout
            .clamp(Duration::from_millis(50), HARD_MAX_COMMAND_TIMEOUT);
        let rlimits = confined_resource_limits(request.allow_subprocess, timeout);
        validate_finite_rlimits(&rlimits)?;

        let env_pairs = build_clean_env(&search_path, private_tmp_path, &request.extra_env);
        let mut policy =
            ConfinementPolicy::new(&exec_path, request.authorization_domain_id.clone())
                .with_working_dir(&request.working_dir)
                .with_read_only_path(&request.working_dir)
                .with_read_only_paths(request.read_only_paths.clone())
                .with_read_write_path(private_tmp_path)
                .with_read_write_paths(request.read_write_paths.clone())
                .with_allowed_env(env_pairs)
                .with_allow_network(false)
                .with_allow_unix_sockets(false)
                .with_allow_subprocess(request.allow_subprocess)
                .with_allow_standard_devices(true)
                .with_rlimits(rlimits);

        if let Some(exec_dir) = exec_path.parent() {
            policy = policy.with_executable_paths([exec_dir.to_path_buf()]);
        }

        policy
            .validate()
            .map_err(|error| InsightError::Confinement {
                reason: scrub_secrets(&error.to_string()),
            })?;
        Ok(policy)
    }
}

#[async_trait]
impl ConfinedExecPort for OmsConfinedExecutor {
    async fn execute(
        &self,
        request: ConfinedCommandRequest,
        mut cancel: CancelSignal,
    ) -> Result<ConfinedCommandResult, InsightError> {
        if cancel.is_cancelled() {
            return Err(InsightError::Cancelled {
                context: request.program,
            });
        }
        let private_tmp = create_private_temp_dir()?;
        let policy = self.build_policy(&request, private_tmp.path())?;

        let timeout = request
            .timeout
            .clamp(Duration::from_millis(50), HARD_MAX_COMMAND_TIMEOUT);
        let max_capture = request
            .max_capture_bytes
            .clamp(1024, HARD_MAX_CAPTURE_BYTES);

        let started = Instant::now();
        let mut child =
            spawn_confined_with_stdio(&policy, &request.args, StdioConfig::NullStdinPipedOutputs)
                .map_err(|error| InsightError::Confinement {
                reason: scrub_secrets(&error.to_string()),
            })?;

        if let Err(error) =
            verify_applied_confinement(child.applied_confinement(), request.allow_subprocess)
        {
            let _kill_res = child.kill_tree().await;
            return Err(error);
        }

        let captured = capture_output(child, timeout, max_capture, cancel.cancelled())
            .await
            .map_err(|error| InsightError::io("capturing confined command output", &error))?;

        let stdout_identity = CapturedStreamIdentity::from_bytes(&captured.stdout);
        let stderr_identity = CapturedStreamIdentity::from_bytes(&captured.stderr);
        let stdout = sanitize_output_text(&String::from_utf8_lossy(&captured.stdout));
        let stderr = sanitize_output_text(&String::from_utf8_lossy(&captured.stderr));

        let (exit_code, timed_out, cancelled) = match captured.end {
            CaptureEnd::Exited { status, .. } => (status.code(), false, false),
            CaptureEnd::TimedOut => (None, true, false),
            CaptureEnd::Cancelled => (None, false, true),
        };
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        Ok(ConfinedCommandResult {
            exit_code,
            stdout,
            stderr,
            stdout_identity: Some(stdout_identity),
            stderr_identity: Some(stderr_identity),
            truncated: captured.truncated,
            timed_out,
            cancelled,
            duration_ms,
        })
    }
}

/// Create a private (`0o700` on Unix) disposable temporary directory for confined tool runs.
pub fn create_private_temp_dir() -> Result<TempDir, InsightError> {
    let mut builder = tempfile::Builder::new();
    builder.prefix("oms-insight-");
    #[cfg(unix)]
    {
        use std::{fs::Permissions, os::unix::fs::PermissionsExt};
        builder.permissions(Permissions::from_mode(0o700));
    }
    builder
        .tempdir()
        .map_err(|error| InsightError::io("creating private temp dir", &error))
}

/// Return `true` when `key` is a dangerous loader, interpreter, or path override key refused in
/// confined subprocess `extra_env`.
pub fn is_forbidden_extra_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.starts_with("LD_")
        || upper.starts_with("DYLD_")
        || FORBIDDEN_EXTRA_ENV_KEYS.contains(&upper.as_str())
}

/// Compute finite, fail-closed kernel resource limits (`RLIMIT_NOFILE`, `RLIMIT_FSIZE`,
/// `RLIMIT_AS`, `RLIMIT_CPU`, `RLIMIT_NPROC`, `RLIMIT_CORE=0`) for a confined execution.
pub fn confined_resource_limits(allow_subprocess: bool, timeout: Duration) -> ResourceLimits {
    let clamped_secs = timeout
        .clamp(Duration::from_millis(50), HARD_MAX_COMMAND_TIMEOUT)
        .as_secs()
        .max(1);
    if allow_subprocess {
        ResourceLimits {
            max_open_files: Some(CONFINED_SUBPROCESS_MAX_OPEN_FILES),
            max_file_size_bytes: Some(CONFINED_SUBPROCESS_MAX_FILE_SIZE_BYTES),
            max_address_space_bytes: Some(CONFINED_SUBPROCESS_MAX_ADDRESS_SPACE_BYTES),
            disable_core_dumps: true,
            max_cpu_seconds: Some(
                clamped_secs
                    .saturating_mul(4)
                    .min(HARD_MAX_SUBPROCESS_CPU_SECONDS),
            ),
            max_processes: Some(CONFINED_SUBPROCESS_MAX_PROCESSES),
        }
    } else {
        ResourceLimits {
            max_open_files: Some(CONFINED_SINGLE_MAX_OPEN_FILES),
            max_file_size_bytes: Some(CONFINED_SINGLE_MAX_FILE_SIZE_BYTES),
            max_address_space_bytes: Some(CONFINED_SINGLE_MAX_ADDRESS_SPACE_BYTES),
            disable_core_dumps: true,
            max_cpu_seconds: Some(clamped_secs),
            max_processes: Some(CONFINED_SINGLE_MAX_PROCESSES),
        }
    }
}

/// Verify fail-closed that `limits` specifies finite non-zero bounds for open files, file size,
/// address space, CPU time, and process count, with core dumps disabled.
pub fn validate_finite_rlimits(limits: &ResourceLimits) -> Result<(), InsightError> {
    if !limits.disable_core_dumps {
        return Err(InsightError::Confinement {
            reason: "disable_core_dumps must be true".to_owned(),
        });
    }
    let checks = [
        ("max_open_files", limits.max_open_files),
        ("max_file_size_bytes", limits.max_file_size_bytes),
        ("max_address_space_bytes", limits.max_address_space_bytes),
        ("max_cpu_seconds", limits.max_cpu_seconds),
        ("max_processes", limits.max_processes),
    ];
    for (name, value) in checks {
        match value {
            Some(bound) if bound > 0 => {}
            _ => {
                return Err(InsightError::Confinement {
                    reason: format!("finite non-zero rlimit `{name}` is required (fail-closed)"),
                });
            }
        }
    }
    if limits.max_open_files.unwrap_or(0) < oms_confinement::MIN_OPEN_FILES {
        return Err(InsightError::Confinement {
            reason: format!(
                "max_open_files must be at least {}",
                oms_confinement::MIN_OPEN_FILES
            ),
        });
    }
    Ok(())
}

/// Verify fail-closed that the OS confinement backend actually applied every required guarantee.
fn verify_applied_confinement(
    applied: &AppliedConfinement,
    allow_subprocess: bool,
) -> Result<(), InsightError> {
    let mut required = vec![
        Guarantee::NetworkDenied,
        Guarantee::CpuTimeLimit,
        Guarantee::ProcessCountLimit,
        Guarantee::CoreDumpsDisabled,
    ];
    if !allow_subprocess {
        required.push(Guarantee::SubprocessesDenied);
    }
    #[cfg(not(target_os = "macos"))]
    {
        required.push(Guarantee::MemoryLimit);
    }
    #[cfg(not(windows))]
    {
        required.push(Guarantee::FileSizeLimit);
        required.push(Guarantee::OpenFilesLimit);
    }

    for guarantee in required {
        if applied.guarantees.get(&guarantee) != Some(&GuaranteeStatus::Enforced) {
            return Err(InsightError::Confinement {
                reason: format!(
                    "required confinement guarantee `{guarantee:?}` was not enforced by backend {}",
                    applied.backend
                ),
            });
        }
    }
    Ok(())
}

fn build_clean_env(
    search_path: &str,
    temp_dir: &Path,
    extra_env: &[(String, String)],
) -> Vec<(String, String)> {
    let temp_str = temp_dir.to_string_lossy().into_owned();
    let mut pairs = vec![
        ("PATH".to_owned(), search_path.to_owned()),
        ("LANG".to_owned(), CHILD_LOCALE.to_owned()),
        ("LC_ALL".to_owned(), CHILD_LOCALE.to_owned()),
        ("NO_COLOR".to_owned(), "1".to_owned()),
        ("TMPDIR".to_owned(), temp_str.clone()),
        ("TMP".to_owned(), temp_str.clone()),
        ("TEMP".to_owned(), temp_str),
        ("RUSTUP_AUTO_INSTALL".to_owned(), "0".to_owned()),
    ];
    for key in SAFE_ENV_KEYS {
        if let Ok(value) = env::var(key) {
            pairs.push(((*key).to_owned(), value));
        }
    }
    for (key, value) in extra_env {
        if key.is_empty()
            || key.contains('=')
            || key.contains('\0')
            || value.contains('\0')
            || is_forbidden_extra_env_key(key)
        {
            continue;
        }
        pairs.retain(|(existing, _)| !existing.eq_ignore_ascii_case(key));
        pairs.push((key.clone(), value.clone()));
    }
    pairs
}
