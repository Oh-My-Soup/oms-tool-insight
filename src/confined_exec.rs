//! Fail-closed subprocess execution strictly backed by [`oms_confinement`].
//!
//! Every command launched by `verify`, `probe`, `bench`, `environment`, and `cleanse` runs under
//! an explicit [`oms_confinement::ConfinementPolicy`] with:
//! - `allow_network = false`
//! - `disable_core_dumps = true`
//! - Clean allowlisted environment (zero ambient secret propagation)
//! - Explicit read-only / read-write path grants (or disposable private temp directory)
//! - Hard capture byte ceiling and wall-clock deadline with whole process-tree kill on timeout
//!   or cancellation.

use std::{
    env,
    ffi::OsString,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_confinement::{
    CHILD_LOCALE, CaptureEnd, ConfinementPolicy, ResourceLimits, StdioConfig, capture_output,
    default_search_path, spawn_confined_with_stdio,
};
use oms_platform_user::canonicalize;
use oms_sdk::CancelSignal;
use tempfile::TempDir;

use crate::{
    error::{InsightError, sanitize_output_text, scrub_secrets},
    limits::{
        DEFAULT_CAPTURE_BYTES, DEFAULT_COMMAND_TIMEOUT, HARD_MAX_CAPTURE_BYTES,
        HARD_MAX_COMMAND_TIMEOUT,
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

/// Shell, launcher, and VCS executable names forbidden for direct-argv benchmarks (`bench`).
const FORBIDDEN_DIRECT_EXECUTABLES: &[&str] = &[
    "sh",
    "bash",
    "dash",
    "zsh",
    "ksh",
    "fish",
    "csh",
    "tcsh",
    "nu",
    "cmd",
    "powershell",
    "pwsh",
    "sudo",
    "su",
    "env",
    "busybox",
    "xargs",
    "nohup",
    "timeout",
    "nice",
    "git",
    "jj",
];

/// Non-secret host environment variables optionally forwarded when resolving toolchains.
const SAFE_ENV_KEYS: &[&str] = &["HOME", "USERPROFILE", "RUSTUP_HOME", "CARGO_HOME"];

/// Specification of one confined subprocess execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfinedCommandRequest {
    /// Executable name or absolute path.
    pub program: String,
    /// Ordered CLI arguments (never shell-interpolated).
    pub args: Vec<String>,
    /// Confined working directory (must be an existing directory).
    pub working_dir: PathBuf,
    /// Additional read-only directories authorized inside the sandbox.
    pub read_only_paths: Vec<PathBuf>,
    /// Additional read-write directories authorized inside the sandbox.
    pub read_write_paths: Vec<PathBuf>,
    /// Whether child processes are allowed to spawn sub-commands (e.g. `cargo`, `pytest`).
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
    pub fn new(
        program: impl Into<String>,
        args: Vec<String>,
        working_dir: PathBuf,
        authorization_domain_id: impl Into<String>,
    ) -> Self {
        Self {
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

/// Production [`ConfinedExecPort`] backed by [`oms_confinement::spawn_confined_with_stdio`] and
/// [`oms_confinement::capture_output`].
#[derive(Debug, Default, Clone, Copy)]
pub struct OmsConfinedExecutor;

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
        if request.program.trim().is_empty()
            || request.program.contains('\0')
            || request.program.contains('\n')
            || request.program.contains('\r')
        {
            return Err(InsightError::invalid_argument(
                "program",
                "program must be a non-empty single-line executable name or path",
            ));
        }

        let private_tmp = create_private_temp_dir()?;
        let (exec_path, search_path) =
            resolve_executable_outside_workspace(&request.program, &request.working_dir)?;

        let timeout = request
            .timeout
            .clamp(Duration::from_millis(50), HARD_MAX_COMMAND_TIMEOUT);
        let max_capture = request
            .max_capture_bytes
            .clamp(1024, HARD_MAX_CAPTURE_BYTES);

        let env_pairs = build_clean_env(&search_path, private_tmp.path(), &request.extra_env);
        let mut policy = ConfinementPolicy::new(&exec_path, request.authorization_domain_id)
            .with_working_dir(&request.working_dir)
            .with_read_only_path(&request.working_dir)
            .with_read_only_paths(request.read_only_paths)
            .with_read_write_path(private_tmp.path())
            .with_read_write_paths(request.read_write_paths)
            .with_allowed_env(env_pairs)
            .with_allow_network(false)
            .with_allow_unix_sockets(false)
            .with_allow_subprocess(request.allow_subprocess)
            .with_allow_standard_devices(true)
            .with_rlimits(confined_resource_limits(request.allow_subprocess));

        if let Some(exec_dir) = exec_path.parent() {
            policy = policy.with_executable_paths([exec_dir.to_path_buf()]);
        }

        let started = Instant::now();
        let child =
            spawn_confined_with_stdio(&policy, &request.args, StdioConfig::NullStdinPipedOutputs)
                .map_err(|error| InsightError::Confinement {
                reason: scrub_secrets(&error.to_string()),
            })?;

        let captured = capture_output(child, timeout, max_capture, cancel.cancelled())
            .await
            .map_err(|error| InsightError::io("capturing confined command output", &error))?;

        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let stdout = sanitize_output_text(&String::from_utf8_lossy(&captured.stdout));
        let stderr = sanitize_output_text(&String::from_utf8_lossy(&captured.stderr));

        let (exit_code, timed_out, cancelled) = match captured.end {
            CaptureEnd::Exited { status, .. } => (status.code(), false, false),
            CaptureEnd::TimedOut => (None, true, false),
            CaptureEnd::Cancelled => (None, false, true),
        };

        Ok(ConfinedCommandResult {
            exit_code,
            stdout,
            stderr,
            truncated: captured.truncated,
            timed_out,
            cancelled,
            duration_ms,
        })
    }
}

/// Validate that a benchmark executable is a direct binary and not a shell, launcher, or VCS tool.
pub fn validate_direct_executable(program: &str) -> Result<String, InsightError> {
    if program.trim().is_empty()
        || program.contains('\0')
        || program.contains('\n')
        || program.contains('\r')
    {
        return Err(InsightError::invalid_argument(
            "argv[0]",
            "executable must be non-empty without control characters",
        ));
    }
    let file_name = Path::new(program)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(program)
        .to_ascii_lowercase();
    let stem = file_name.strip_suffix(".exe").unwrap_or(&file_name);
    let has_batch_ext = Path::new(&file_name)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cmd") || ext.eq_ignore_ascii_case("bat"));
    if has_batch_ext || FORBIDDEN_DIRECT_EXECUTABLES.contains(&stem) || stem.starts_with("git-") {
        return Err(InsightError::invalid_argument(
            "argv[0]",
            format!("direct executable required; shell/launcher/VCS `{program}` is forbidden"),
        ));
    }
    Ok(stem.to_owned())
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

/// Resolve a bare executable strictly from absolute `PATH` directories outside `workspace_dir`.
pub fn resolve_executable_outside_workspace(
    program: &str,
    workspace_dir: &Path,
) -> Result<(PathBuf, String), InsightError> {
    let canonical_workspace = canonicalize(workspace_dir).ok();
    let outside_workspace = |candidate: &Path| {
        let Some(ref real_workspace) = canonical_workspace else {
            return !candidate.starts_with(workspace_dir);
        };
        canonicalize(candidate).map_or_else(
            |_| !candidate.starts_with(workspace_dir),
            |real| !real.starts_with(real_workspace),
        )
    };

    let host_path = env::var_os("PATH").unwrap_or_else(|| OsString::from(default_search_path()));
    let safe_dirs: Vec<PathBuf> = env::split_paths(&host_path)
        .filter(|dir| dir.is_absolute() && outside_workspace(dir))
        .collect();
    let search_path = env::join_paths(&safe_dirs)
        .ok()
        .and_then(|joined| joined.into_string().ok())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(default_search_path);

    let raw_path = Path::new(program);
    if raw_path.is_absolute() || program.contains('/') || program.contains('\\') {
        if !raw_path.is_absolute() {
            return Err(InsightError::workspace_escape(format!(
                "relative executable path `{program}` is forbidden; use a bare name or absolute system binary outside workspace"
            )));
        }
        let canonical_exec = canonicalize(raw_path)
            .map_err(|_| InsightError::not_found(format!("executable `{program}` not found")))?;
        if !canonical_exec.is_file() {
            return Err(InsightError::not_found(format!(
                "executable `{program}` is not a regular file"
            )));
        }
        if !outside_workspace(&canonical_exec) {
            return Err(InsightError::workspace_escape(format!(
                "executable `{program}` resolves inside untrusted workspace and is forbidden"
            )));
        }
        return Ok((canonical_exec, search_path));
    }

    let names: Vec<String> = if cfg!(windows) && !program.to_ascii_lowercase().ends_with(".exe") {
        vec![format!("{program}.exe"), program.to_owned()]
    } else {
        vec![program.to_owned()]
    };

    for dir in safe_dirs
        .iter()
        .cloned()
        .chain(env::split_paths(&default_search_path()))
    {
        for candidate_name in &names {
            let candidate = dir.join(candidate_name);
            if candidate.is_file() {
                let Ok(canonical_candidate) = canonicalize(&candidate) else {
                    continue;
                };
                if canonical_candidate.is_file() && outside_workspace(&canonical_candidate) {
                    return Ok((canonical_candidate, search_path));
                }
            }
        }
    }

    Err(InsightError::not_found(format!(
        "executable `{program}` not found on safe PATH"
    )))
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

/// Return `true` when `key` is a dangerous loader, interpreter, or path override key refused in
/// confined subprocess `extra_env`.
pub fn is_forbidden_extra_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.starts_with("LD_")
        || upper.starts_with("DYLD_")
        || FORBIDDEN_EXTRA_ENV_KEYS.contains(&upper.as_str())
}

const fn confined_resource_limits(allow_subprocess: bool) -> ResourceLimits {
    if allow_subprocess {
        ResourceLimits {
            max_open_files: Some(256),
            max_file_size_bytes: Some(64 * 1024 * 1024),
            max_address_space_bytes: None,
            disable_core_dumps: true,
            max_cpu_seconds: None,
            max_processes: None,
        }
    } else {
        ResourceLimits {
            max_open_files: Some(64),
            max_file_size_bytes: Some(16 * 1024 * 1024),
            max_address_space_bytes: Some(512 * 1024 * 1024),
            disable_core_dumps: true,
            max_cpu_seconds: None,
            max_processes: None,
        }
    }
}
