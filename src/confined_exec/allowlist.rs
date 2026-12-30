//! Host-controlled handle-to-executable [`ProgramAllowlist`], direct-binary policy validation,
//! and safe PATH resolution outside untrusted workspaces (`R13`, `CS-34`).

use std::{
    collections::BTreeMap,
    env,
    ffi::OsString,
    path::{Path, PathBuf},
};

use oms_confinement::default_search_path;
use oms_contracts::ResourceHandleId;
use oms_platform_user::canonicalize;

use crate::{
    caps::{
        CHECKER_BIOME_HANDLE, CHECKER_CARGO_HANDLE, CHECKER_ESLINT_HANDLE, CHECKER_GO_HANDLE,
        CHECKER_MYPY_HANDLE, CHECKER_PROGRAM_HANDLE, CHECKER_PYRIGHT_HANDLE, CHECKER_RUFF_HANDLE,
        CHECKER_SHELLCHECK_HANDLE, CHECKER_TSC_HANDLE, TOOLCHAIN_PROGRAM_HANDLE,
    },
    error::InsightError,
};

/// Shell, launcher, interpreter, network-exfil, and VCS executable names forbidden as direct
/// caller-selected binaries (`bench`, `probe`, `verify`).
const FORBIDDEN_DIRECT_EXECUTABLES: &[&str] = &[
    // Shells
    "sh",
    "bash",
    "dash",
    "zsh",
    "ksh",
    "fish",
    "csh",
    "tcsh",
    "nu",
    "ash",
    "cmd",
    "powershell",
    "pwsh",
    "wsl",
    // Launchers and privilege/process wrappers
    "sudo",
    "su",
    "doas",
    "env",
    "busybox",
    "xargs",
    "nohup",
    "timeout",
    "nice",
    "ionice",
    "stdbuf",
    "setsid",
    "chroot",
    "strace",
    "ltrace",
    "gdb",
    "lldb",
    "script",
    // VCS
    "git",
    "jj",
    "hg",
    "svn",
    // Scripting interpreters and arbitrary-code runtimes
    "python",
    "python2",
    "python3",
    "pypy",
    "pypy3",
    "node",
    "nodejs",
    "deno",
    "bun",
    "ts-node",
    "tsx",
    "npx",
    "npm",
    "yarn",
    "pnpm",
    "perl",
    "perl5",
    "ruby",
    "irb",
    "php",
    "lua",
    "luajit",
    "tclsh",
    "wish",
    "awk",
    "gawk",
    "mawk",
    "nawk",
    "sed",
    "osascript",
    "cscript",
    "wscript",
    "mshta",
    "rundll32",
    "regsvr32",
    "msbuild",
    "dotnet",
    "java",
    "javac",
    "jshell",
    "rscript",
    "julia",
    "erl",
    "elixir",
    "iex",
    "guile",
    "racket",
    "sbcl",
    // Network / exfiltration / trivial bypass tools
    "curl",
    "wget",
    "nc",
    "ncat",
    "netcat",
    "socat",
    "ssh",
    "scp",
    "sftp",
    "ftp",
    "telnet",
    "rsync",
    "true",
    "false",
];

/// Script and batch extensions forbidden as direct executables.
const FORBIDDEN_DIRECT_EXTENSIONS: &[&str] = &[
    "cmd", "bat", "ps1", "vbs", "js", "mjs", "cjs", "py", "sh", "rb", "pl", "php",
];

/// Argument policy enforced on a host-controlled [`BrokeredExecutable`] allowlist entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutableArgPolicy {
    /// Permit any non-NUL CLI arguments.
    AnyArgs,
    /// Require the first CLI argument (`args[0]`) to match one of the listed subcommands.
    AllowedSubcommands(Vec<String>),
    /// Require the complete CLI argument vector to equal this exact sequence.
    ExactArgs(Vec<String>),
}

/// Host-controlled executable binding stored inside [`ProgramAllowlist`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokeredExecutable {
    /// Canonical bare executable name (e.g. `"cargo"`, `"ruff"`).
    pub logical_name: String,
    /// Optional host-pinned canonical executable path strictly outside the workspace.
    pub pinned_path: Option<PathBuf>,
    /// Argument validation rule enforced before spawning.
    pub arg_policy: ExecutableArgPolicy,
    /// When `true`, `validate_direct_executable` is enforced on `logical_name`.
    pub enforce_direct_binary_policy: bool,
}

impl BrokeredExecutable {
    /// Construct a direct binary entry enforcing [`validate_direct_executable`].
    pub fn direct(
        logical_name: impl Into<String>,
        pinned_path: Option<PathBuf>,
        arg_policy: ExecutableArgPolicy,
    ) -> Result<Self, InsightError> {
        let name = logical_name.into();
        let canonical_name = validate_bare_logical_name(&name)?;
        let _direct = validate_direct_executable(&canonical_name)?;
        if let Some(ref path) = pinned_path {
            if !path.is_absolute() {
                return Err(InsightError::workspace_escape(format!(
                    "pinned executable path `{}` must be absolute",
                    path.display()
                )));
            }
        }
        Ok(Self {
            logical_name: canonical_name,
            pinned_path,
            arg_policy,
            enforce_direct_binary_policy: true,
        })
    }

    /// Construct a fixed read-only `--version` probe entry for [`crate::EnvironmentTool`].
    pub fn version_probe(logical_name: impl Into<String>) -> Result<Self, InsightError> {
        let name = logical_name.into();
        let canonical_name = validate_bare_logical_name(&name)?;
        Ok(Self {
            logical_name: canonical_name,
            pinned_path: None,
            arg_policy: ExecutableArgPolicy::ExactArgs(vec!["--version".to_owned()]),
            enforce_direct_binary_policy: false,
        })
    }

    fn matches_args(&self, args: &[String]) -> bool {
        match &self.arg_policy {
            ExecutableArgPolicy::AnyArgs => true,
            ExecutableArgPolicy::AllowedSubcommands(allowed) => {
                args.first().is_some_and(|first| allowed.contains(first))
            }
            ExecutableArgPolicy::ExactArgs(expected) => args == expected.as_slice(),
        }
    }
}

/// Host-controlled map from authorized [`ResourceHandleId`] program handles to allowlisted
/// [`BrokeredExecutable`] definitions.
///
/// Default construction populates ONLY known project checkers (under `CHECKER_PROGRAM_HANDLE` and
/// per-checker handles) and fixed `--version` toolchain probes (under `TOOLCHAIN_PROGRAM_HANDLE`).
/// Benchmark/probe handles (`BENCH_PROGRAM_HANDLE`) are intentionally empty by default and fail
/// closed until the host explicitly registers approved executables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramAllowlist {
    entries: BTreeMap<ResourceHandleId, Vec<BrokeredExecutable>>,
}

impl Default for ProgramAllowlist {
    fn default() -> Self {
        let mut allowlist = Self::empty();
        let checker_specs: &[(&str, &str, &[&str])] = &[
            (
                CHECKER_CARGO_HANDLE,
                "cargo",
                &["check", "clippy", "test", "fmt", "doc", "build"],
            ),
            (CHECKER_GO_HANDLE, "go", &["vet", "test", "build"]),
            (CHECKER_RUFF_HANDLE, "ruff", &["check"]),
            (CHECKER_BIOME_HANDLE, "biome", &["check", "lint"]),
            (CHECKER_ESLINT_HANDLE, "eslint", &[]),
            (CHECKER_SHELLCHECK_HANDLE, "shellcheck", &[]),
            (CHECKER_PYRIGHT_HANDLE, "pyright", &[]),
            (CHECKER_MYPY_HANDLE, "mypy", &[]),
            (CHECKER_TSC_HANDLE, "tsc", &[]),
        ];

        let generic_checker = ResourceHandleId::new(CHECKER_PROGRAM_HANDLE).ok();
        for &(specific_handle, binary, subcommands) in checker_specs {
            let policy = if subcommands.is_empty() {
                ExecutableArgPolicy::AnyArgs
            } else {
                ExecutableArgPolicy::AllowedSubcommands(
                    subcommands.iter().map(|item| (*item).to_owned()).collect(),
                )
            };
            if let Ok(entry) = BrokeredExecutable::direct(binary, None, policy) {
                if let Ok(handle) = ResourceHandleId::new(specific_handle) {
                    allowlist.push_unchecked(handle, entry.clone());
                }
                if let Some(ref shared) = generic_checker {
                    allowlist.push_unchecked(shared.clone(), entry);
                }
            }
        }

        if let Ok(probe_handle) = ResourceHandleId::new(TOOLCHAIN_PROGRAM_HANDLE) {
            for binary in ["rustc", "cargo", "node", "python3", "go", "cc", "zig"] {
                if let Ok(entry) = BrokeredExecutable::version_probe(binary) {
                    allowlist.push_unchecked(probe_handle.clone(), entry);
                }
            }
        }

        allowlist
    }
}

impl ProgramAllowlist {
    /// Construct an empty fail-closed [`ProgramAllowlist`] authorizing zero executables.
    pub fn empty() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    fn push_unchecked(&mut self, handle: ResourceHandleId, entry: BrokeredExecutable) {
        self.entries.entry(handle).or_default().push(entry);
    }

    /// Register a direct executable (`logical_name`, optional host `pinned_path`) under `handle`,
    /// refusing shells, launchers, VCS tools, and scripting interpreters.
    pub fn allow_direct_executable(
        &mut self,
        handle: ResourceHandleId,
        logical_name: impl Into<String>,
        pinned_path: Option<PathBuf>,
    ) -> Result<(), InsightError> {
        let entry =
            BrokeredExecutable::direct(logical_name, pinned_path, ExecutableArgPolicy::AnyArgs)?;
        self.allow_entry(handle, entry)
    }

    /// Register a validated [`BrokeredExecutable`] entry under `handle`.
    pub fn allow_entry(
        &mut self,
        handle: ResourceHandleId,
        entry: BrokeredExecutable,
    ) -> Result<(), InsightError> {
        let _name = validate_bare_logical_name(&entry.logical_name)?;
        if entry.enforce_direct_binary_policy {
            let _direct = validate_direct_executable(&entry.logical_name)?;
        }
        if let Some(ref pinned) = entry.pinned_path {
            if !pinned.is_absolute() {
                return Err(InsightError::workspace_escape(format!(
                    "pinned executable path `{}` must be absolute",
                    pinned.display()
                )));
            }
        }
        self.entries.entry(handle).or_default().push(entry);
        Ok(())
    }

    /// Return all registered handles in this allowlist.
    pub fn handles(&self) -> Vec<ResourceHandleId> {
        self.entries.keys().cloned().collect()
    }

    /// Verify that `handle` explicitly authorizes `(program, args)` under host policy without
    /// requiring the binary to be installed on the current test host when `program` is a bare
    /// logical name.
    pub fn authorize_request(
        &self,
        handle: &ResourceHandleId,
        program: &str,
        args: &[String],
        working_dir: &Path,
    ) -> Result<&BrokeredExecutable, InsightError> {
        validate_program_syntax(program)?;
        let Some(allowed) = self.entries.get(handle) else {
            return Err(InsightError::capability_denied(format!(
                "program handle `{handle}` has no host-controlled executable allowlist"
            )));
        };

        let raw_path = Path::new(program);
        let has_separator = program.contains('/') || program.contains('\\');
        if has_separator && !raw_path.is_absolute() {
            return Err(InsightError::workspace_escape(format!(
                "relative executable path `{program}` is forbidden"
            )));
        }

        for entry in allowed {
            if !entry.matches_args(args) {
                continue;
            }
            if entry.enforce_direct_binary_policy && validate_direct_executable(program).is_err() {
                continue;
            }
            if !has_separator {
                if logical_name_matches(program, &entry.logical_name) {
                    return Ok(entry);
                }
                continue;
            }

            let Ok(canonical_program) = canonicalize(raw_path) else {
                continue;
            };
            if !canonical_program.is_file()
                || !is_path_outside_workspace(&canonical_program, working_dir)
            {
                continue;
            }
            if let Some(ref pinned) = entry.pinned_path {
                if canonicalize(pinned).ok().as_ref() == Some(&canonical_program) {
                    return Ok(entry);
                }
            } else if let Ok((host_resolved, _)) =
                resolve_executable_outside_workspace(&entry.logical_name, working_dir)
            {
                if host_resolved == canonical_program {
                    return Ok(entry);
                }
            }
        }

        Err(InsightError::capability_denied(format!(
            "executable `{program}` with supplied arguments is not allowlisted for program handle `{handle}`"
        )))
    }

    /// Authorize `(program, args)` against `handle` and resolve the exact canonical host executable
    /// strictly outside `working_dir` together with the sanitized search `PATH`.
    pub fn resolve_for_handle(
        &self,
        handle: &ResourceHandleId,
        program: &str,
        args: &[String],
        working_dir: &Path,
    ) -> Result<(PathBuf, String), InsightError> {
        let entry = self.authorize_request(handle, program, args, working_dir)?;
        let search_path = safe_host_search_path(working_dir);
        if let Some(ref pinned) = entry.pinned_path {
            let canonical_pinned = canonicalize(pinned).map_err(|_| {
                InsightError::not_found(format!(
                    "pinned executable `{}` for handle `{handle}` not found",
                    pinned.display()
                ))
            })?;
            if !canonical_pinned.is_file() {
                return Err(InsightError::not_found(format!(
                    "pinned executable `{}` is not a regular file",
                    pinned.display()
                )));
            }
            if !is_path_outside_workspace(&canonical_pinned, working_dir) {
                return Err(InsightError::workspace_escape(format!(
                    "pinned executable `{}` resolves inside untrusted workspace",
                    pinned.display()
                )));
            }
            return Ok((canonical_pinned, search_path));
        }

        let (resolved, safe_path) =
            resolve_executable_outside_workspace(&entry.logical_name, working_dir)?;
        let raw_path = Path::new(program);
        if raw_path.is_absolute() {
            let canonical_program = canonicalize(raw_path).map_err(|_| {
                InsightError::not_found(format!("executable `{program}` not found"))
            })?;
            if canonical_program != resolved {
                return Err(InsightError::capability_denied(format!(
                    "executable `{program}` does not match host-allowlisted `{}`",
                    entry.logical_name
                )));
            }
        }
        Ok((resolved, safe_path))
    }
}

/// Validate that a caller-supplied direct executable is not a shell, launcher, VCS tool, network
/// transfer binary, or scripting interpreter (`python`, `node`, `perl`, `ruby`, etc.).
pub fn validate_direct_executable(program: &str) -> Result<String, InsightError> {
    validate_program_syntax(program)?;
    let file_name = Path::new(program)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(program)
        .to_ascii_lowercase();
    let stem = file_name.strip_suffix(".exe").unwrap_or(&file_name);
    let has_forbidden_ext = Path::new(&file_name)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            FORBIDDEN_DIRECT_EXTENSIONS
                .iter()
                .any(|blocked| ext.eq_ignore_ascii_case(blocked))
        });
    let is_versioned_interpreter = stem.starts_with("python2.")
        || stem.starts_with("python3.")
        || stem.starts_with("perl5.")
        || stem.strip_prefix("ruby").is_some_and(|rest| {
            !rest.is_empty() && rest.chars().all(|ch| ch.is_ascii_digit() || ch == '.')
        })
        || stem.strip_prefix("php").is_some_and(|rest| {
            !rest.is_empty() && rest.chars().all(|ch| ch.is_ascii_digit() || ch == '.')
        })
        || stem.strip_prefix("lua").is_some_and(|rest| {
            !rest.is_empty() && rest.chars().all(|ch| ch.is_ascii_digit() || ch == '.')
        });
    if has_forbidden_ext
        || FORBIDDEN_DIRECT_EXECUTABLES.contains(&stem)
        || stem.starts_with("git-")
        || is_versioned_interpreter
    {
        return Err(InsightError::invalid_argument(
            "argv[0]",
            format!(
                "direct allowlisted binary required; shell/launcher/interpreter/VCS `{program}` is forbidden"
            ),
        ));
    }
    Ok(stem.to_owned())
}

/// Resolve a bare executable strictly from absolute `PATH` directories outside `workspace_dir`.
pub fn resolve_executable_outside_workspace(
    program: &str,
    workspace_dir: &Path,
) -> Result<(PathBuf, String), InsightError> {
    validate_program_syntax(program)?;
    let safe_dirs = safe_host_path_dirs(workspace_dir);
    let search_path = safe_host_search_path(workspace_dir);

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
        if !is_path_outside_workspace(&canonical_exec, workspace_dir) {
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
                if canonical_candidate.is_file()
                    && is_path_outside_workspace(&canonical_candidate, workspace_dir)
                {
                    return Ok((canonical_candidate, search_path));
                }
            }
        }
    }

    Err(InsightError::not_found(format!(
        "executable `{program}` not found on safe PATH"
    )))
}

pub(super) fn validate_program_syntax(program: &str) -> Result<(), InsightError> {
    if program.trim().is_empty()
        || program.contains('\0')
        || program.contains('\n')
        || program.contains('\r')
    {
        return Err(InsightError::invalid_argument(
            "program",
            "program must be a non-empty single-line executable name or path",
        ));
    }
    Ok(())
}

fn validate_bare_logical_name(name: &str) -> Result<String, InsightError> {
    validate_program_syntax(name)?;
    let trimmed = name.trim();
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed == "." || trimmed == ".." {
        return Err(InsightError::invalid_argument(
            "logical_name",
            format!("logical executable name `{name}` must be a bare binary name"),
        ));
    }
    Ok(trimmed.to_owned())
}

fn logical_name_matches(program: &str, logical_name: &str) -> bool {
    let left = program
        .strip_suffix(".exe")
        .or_else(|| program.strip_suffix(".EXE"))
        .unwrap_or(program);
    let right = logical_name
        .strip_suffix(".exe")
        .or_else(|| logical_name.strip_suffix(".EXE"))
        .unwrap_or(logical_name);
    if cfg!(windows) {
        left.eq_ignore_ascii_case(right)
    } else {
        left == right
    }
}

fn is_path_outside_workspace(candidate: &Path, workspace_dir: &Path) -> bool {
    let canonical_workspace = canonicalize(workspace_dir).ok();
    let Some(ref real_workspace) = canonical_workspace else {
        return !candidate.starts_with(workspace_dir);
    };
    canonicalize(candidate).map_or_else(
        |_| !candidate.starts_with(workspace_dir),
        |real| !real.starts_with(real_workspace),
    )
}

fn safe_host_path_dirs(workspace_dir: &Path) -> Vec<PathBuf> {
    let host_path = env::var_os("PATH").unwrap_or_else(|| OsString::from(default_search_path()));
    env::split_paths(&host_path)
        .filter(|dir| dir.is_absolute() && is_path_outside_workspace(dir, workspace_dir))
        .collect()
}

fn safe_host_search_path(workspace_dir: &Path) -> String {
    let safe_dirs = safe_host_path_dirs(workspace_dir);
    env::join_paths(&safe_dirs)
        .ok()
        .and_then(|joined| joined.into_string().ok())
        .filter(|text| !text.is_empty())
        .unwrap_or_else(default_search_path)
}
