//! Confined checker discovery and execution for `cleanse`.
//!
//! Discovers project language checkers strictly through [`oms_platform_fs_safe::ConfinedRoot`]
//! (never following escaping symlinks) and executes every checker through [`ConfinedExecPort`]
//! (`oms-confinement`, `allow_network = false`).

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
    sync::Arc,
};

use oms_contracts::RelativeResourcePath;
use oms_platform_fs_safe::{ConfinedRoot, EntryKind, WorkspaceBoundary};
use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};

use crate::{
    cleanse::parser::{CleanseDiagnostic, DiagnosticParseInput, DiagnosticParser, ParserKind},
    confined_exec::{
        ConfinedCommandRequest, ConfinedExecPort, resolve_executable_outside_workspace,
    },
    error::InsightError,
    limits::InsightLimits,
    workspace_fs::ConfinedRootReader,
};

/// Options controlling checker discovery.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiscoveryOptions {
    /// Include test runners alongside static linters and type-checkers.
    pub include_tests: bool,
    /// Optional explicit allowlist of checker IDs to retain.
    pub only_ids: Vec<String>,
}

/// Discovered runnable project checker plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckerPlan {
    /// Stable checker identifier (e.g. `"rust-clippy"`, `"python-ruff"`).
    pub id: String,
    /// Human-readable display label.
    pub label: String,
    /// Target language ecosystem.
    pub language: String,
    /// Project-relative working directory (`"."` for project root).
    pub relative_cwd: String,
    /// Executable program name or resolved path outside the workspace.
    pub executable: String,
    /// Ordered CLI arguments.
    pub args: Vec<String>,
    /// Output format parser for this checker.
    pub parser: ParserKind,
    /// Whether this checker may mutate files on disk (serialized before read-only checkers).
    pub mutates: bool,
}

/// Outcome of running a single discovered checker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanseCheckResult {
    /// Checker identifier.
    pub id: String,
    /// Display label.
    pub label: String,
    /// Target language.
    pub language: String,
    /// Project-relative working directory.
    pub cwd: String,
    /// Rendered command string.
    pub command: String,
    /// Process exit code (`None` on timeout/cancellation/signal).
    pub exit_code: Option<i32>,
    /// Normalized diagnostics parsed from checker output.
    pub diagnostics: Vec<CleanseDiagnostic>,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
}

/// Checker discovered in the project but skipped because its executable was unavailable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedCheck {
    /// Display label.
    pub label: String,
    /// Target language.
    pub language: String,
    /// Reason the checker was skipped.
    pub reason: String,
}

/// Aggregate diagnostics across all executed project checkers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanseDiagnosticReport {
    /// Individual checker execution outcomes.
    pub checks: Vec<CleanseCheckResult>,
    /// Deduplicated diagnostics merged across all checks.
    pub diagnostics: Vec<CleanseDiagnostic>,
    /// Checkers omitted because their binaries were unavailable.
    pub skipped: Vec<SkippedCheck>,
}

/// Confined project checker discovery and runner.
#[derive(Debug, Clone)]
pub struct CheckerDiscovery {
    project_root: PathBuf,
    limits: InsightLimits,
    executor: Arc<dyn ConfinedExecPort>,
}

impl CheckerDiscovery {
    /// Create a [`CheckerDiscovery`] scoped to `project_root` using `executor` under
    /// `oms-confinement`.
    pub fn new(
        project_root: impl Into<PathBuf>,
        limits: InsightLimits,
        executor: Arc<dyn ConfinedExecPort>,
    ) -> Self {
        Self {
            project_root: project_root.into(),
            limits: limits.clamped(),
            executor,
        }
    }

    /// Inspect `project_root` through a handle-confined [`oms_platform_fs_safe::ConfinedRoot`]
    /// without following symlinks and return discovered runnable checkers plus skipped tools.
    pub fn discover(
        &self,
        options: &DiscoveryOptions,
    ) -> Result<(Vec<CheckerPlan>, Vec<SkippedCheck>), InsightError> {
        let reader = ConfinedRootReader::open(&self.project_root, &self.limits)?;
        let (entries, _gaps) = reader.list_files(false)?;
        let paths: BTreeSet<String> = entries
            .into_iter()
            .map(|entry| entry.relative_path.as_str().to_owned())
            .collect();

        let mut plans = Vec::new();
        let mut skipped = Vec::new();

        // Rust / Cargo
        if paths.contains("Cargo.toml") {
            self.try_add_plan(
                &mut plans,
                &mut skipped,
                CandidateSpec {
                    id: "rust-clippy",
                    label: "Cargo Clippy",
                    language: "Rust",
                    relative_cwd: ".",
                    binary: "cargo",
                    args: vec![
                        "clippy".to_owned(),
                        "--all-targets".to_owned(),
                        "--message-format=json".to_owned(),
                    ],
                    parser: ParserKind::RustJson,
                    mutates: false,
                },
            );
            if options.include_tests {
                self.try_add_plan(
                    &mut plans,
                    &mut skipped,
                    CandidateSpec {
                        id: "rust-test",
                        label: "Cargo Test",
                        language: "Rust",
                        relative_cwd: ".",
                        binary: "cargo",
                        args: vec!["test".to_owned(), "--no-fail-fast".to_owned()],
                        parser: ParserKind::RustTest,
                        mutates: false,
                    },
                );
            }
        }

        // Go
        if paths.contains("go.mod") {
            self.try_add_plan(
                &mut plans,
                &mut skipped,
                CandidateSpec {
                    id: "go-vet",
                    label: "Go Vet",
                    language: "Go",
                    relative_cwd: ".",
                    binary: "go",
                    args: vec!["vet".to_owned(), "./...".to_owned()],
                    parser: ParserKind::Go,
                    mutates: false,
                },
            );
        }

        // Python
        let has_python = paths.contains("pyproject.toml")
            || paths.contains("ruff.toml")
            || paths.iter().any(|path| {
                Path::new(path)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
            });
        if has_python {
            self.try_add_plan(
                &mut plans,
                &mut skipped,
                CandidateSpec {
                    id: "python-ruff",
                    label: "Ruff",
                    language: "Python",
                    relative_cwd: ".",
                    binary: "ruff",
                    args: vec![
                        "check".to_owned(),
                        "--output-format=json".to_owned(),
                        ".".to_owned(),
                    ],
                    parser: ParserKind::RuffJson,
                    mutates: false,
                },
            );
        }

        // JavaScript / TypeScript
        if paths.contains("package.json") || paths.contains("tsconfig.json") {
            if paths.contains("biome.json") {
                self.try_add_plan(
                    &mut plans,
                    &mut skipped,
                    CandidateSpec {
                        id: "js-biome",
                        label: "Biome",
                        language: "TypeScript",
                        relative_cwd: ".",
                        binary: "biome",
                        args: vec![
                            "check".to_owned(),
                            "--reporter=json".to_owned(),
                            ".".to_owned(),
                        ],
                        parser: ParserKind::BiomeJson,
                        mutates: false,
                    },
                );
            } else {
                self.try_add_plan(
                    &mut plans,
                    &mut skipped,
                    CandidateSpec {
                        id: "js-eslint",
                        label: "ESLint",
                        language: "TypeScript",
                        relative_cwd: ".",
                        binary: "eslint",
                        args: vec!["--format=json".to_owned(), ".".to_owned()],
                        parser: ParserKind::EslintJson,
                        mutates: false,
                    },
                );
            }
        }

        // Shell scripts
        let shell_files: Vec<String> = paths
            .iter()
            .filter(|path| {
                Path::new(path)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("sh"))
            })
            .take(200)
            .cloned()
            .collect();
        if !shell_files.is_empty() {
            let mut args = vec!["--format=json".to_owned(), "--".to_owned()];
            args.extend(shell_files);
            self.try_add_plan(
                &mut plans,
                &mut skipped,
                CandidateSpec {
                    id: "shell-shellcheck",
                    label: "ShellCheck",
                    language: "Shell",
                    relative_cwd: ".",
                    binary: "shellcheck",
                    args,
                    parser: ParserKind::ShellcheckJson,
                    mutates: false,
                },
            );
        }

        if !options.only_ids.is_empty() {
            let allowed: BTreeSet<&str> = options.only_ids.iter().map(String::as_str).collect();
            plans.retain(|plan| allowed.contains(plan.id.as_str()));
        }

        Ok((plans, skipped))
    }

    /// Execute `plans` strictly through [`ConfinedExecPort`] (`oms-confinement`) and return the
    /// normalized, deduplicated [`CleanseDiagnosticReport`].
    pub async fn run_plans(
        &self,
        plans: &[CheckerPlan],
        skipped: Vec<SkippedCheck>,
        authorization_domain_id: &str,
        cancel: CancelSignal,
    ) -> Result<CleanseDiagnosticReport, InsightError> {
        let mut checks = Vec::with_capacity(plans.len());
        let mut all_diagnostics = Vec::new();

        let boundary = WorkspaceBoundary::new(&self.project_root)?;
        let confined_root = ConfinedRoot::open(&self.project_root)?;

        // Execute mutating checkers sequentially first so non-mutating checkers observe settled files.
        for is_mutating_pass in [true, false] {
            for plan in plans.iter().filter(|item| item.mutates == is_mutating_pass) {
                if cancel.is_cancelled() {
                    return Err(InsightError::Cancelled {
                        context: format!("cleanse checker `{}`", plan.id),
                    });
                }
                let checker_cwd =
                    resolve_confined_checker_cwd(&boundary, &confined_root, &plan.relative_cwd)?;
                let mut req = ConfinedCommandRequest::new(
                    plan.executable.clone(),
                    plan.args.clone(),
                    checker_cwd.clone(),
                    authorization_domain_id,
                );
                req.allow_subprocess = true;
                req.timeout = self.limits.command_timeout;
                req.max_capture_bytes = self.limits.max_capture_bytes;

                let outcome = self.executor.execute(req, cancel.clone()).await?;
                let parsed = DiagnosticParser::parse(
                    plan.parser,
                    &DiagnosticParseInput {
                        checker: &plan.id,
                        project_root: &self.project_root,
                        checker_cwd: &checker_cwd,
                        stdout: &outcome.stdout,
                        stderr: &outcome.stderr,
                    },
                );
                all_diagnostics.extend(parsed.iter().cloned());
                let command = format!("{} {}", plan.executable, plan.args.join(" "));
                checks.push(CleanseCheckResult {
                    id: plan.id.clone(),
                    label: plan.label.clone(),
                    language: plan.language.clone(),
                    cwd: plan.relative_cwd.clone(),
                    command,
                    exit_code: outcome.exit_code,
                    diagnostics: parsed,
                    duration_ms: outcome.duration_ms,
                });
            }
        }

        let diagnostics = DiagnosticParser::deduplicate(all_diagnostics);
        Ok(CleanseDiagnosticReport {
            checks,
            diagnostics,
            skipped,
        })
    }

    fn try_add_plan(
        &self,
        plans: &mut Vec<CheckerPlan>,
        skipped: &mut Vec<SkippedCheck>,
        spec: CandidateSpec<'_>,
    ) {
        match resolve_executable_outside_workspace(spec.binary, &self.project_root) {
            Ok((resolved, _search_path)) => {
                plans.push(CheckerPlan {
                    id: spec.id.to_owned(),
                    label: spec.label.to_owned(),
                    language: spec.language.to_owned(),
                    relative_cwd: spec.relative_cwd.to_owned(),
                    executable: resolved.to_string_lossy().into_owned(),
                    args: spec.args,
                    parser: spec.parser,
                    mutates: spec.mutates,
                });
            }
            Err(_) => {
                skipped.push(SkippedCheck {
                    label: spec.label.to_owned(),
                    language: spec.language.to_owned(),
                    reason: format!("executable `{}` not found outside workspace", spec.binary),
                });
            }
        }
    }

    /// Return the configured project root path.
    pub fn project_root(&self) -> &Path {
        &self.project_root
    }
}

struct CandidateSpec<'spec> {
    id: &'spec str,
    label: &'spec str,
    language: &'spec str,
    relative_cwd: &'spec str,
    binary: &'spec str,
    args: Vec<String>,
    parser: ParserKind,
    mutates: bool,
}

fn resolve_confined_checker_cwd(
    boundary: &WorkspaceBoundary,
    confined_root: &ConfinedRoot,
    raw_relative_cwd: &str,
) -> Result<PathBuf, InsightError> {
    let trimmed = raw_relative_cwd.trim();
    if trimmed.is_empty() || trimmed == "." {
        return Ok(boundary.as_path().to_path_buf());
    }
    let rel = RelativeResourcePath::parse(trimmed).map_err(|error| {
        InsightError::workspace_escape(format!(
            "invalid checker relative_cwd `{raw_relative_cwd}`: {error}"
        ))
    })?;
    if rel.is_root() {
        return Ok(boundary.as_path().to_path_buf());
    }
    let stat = confined_root.stat_entry(rel.as_str())?;
    if stat.kind == EntryKind::Symlink {
        return Err(InsightError::workspace_escape(format!(
            "checker relative_cwd `{}` is a symlink",
            rel.as_str()
        )));
    }
    if stat.kind != EntryKind::Directory {
        return Err(InsightError::invalid_argument(
            "relative_cwd",
            format!(
                "checker working directory `{}` is not a directory",
                rel.as_str()
            ),
        ));
    }
    let contained = boundary.resolve(Path::new(rel.as_str()))?;
    Ok(contained.absolute)
}
