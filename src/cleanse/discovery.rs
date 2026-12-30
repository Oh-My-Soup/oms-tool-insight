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

use oms_contracts::{RelativeResourcePath, ResourceHandleId};
use oms_platform_fs_safe::{ConfinedRoot, EntryKind, WorkspaceBoundary};
use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};

use crate::{
    caps::CHECKER_PROGRAM_HANDLE,
    cleanse::parser::{CleanseDiagnostic, DiagnosticParseInput, DiagnosticParser, ParserKind},
    confined_exec::{
        ConfinedCommandRequest, ConfinedExecPort, ProgramAllowlist, create_private_temp_dir,
    },
    error::{InsightError, sanitize_output_text},
    limits::InsightLimits,
    workspace_fs::ConfinedRootReader,
};

const MAX_SHELLCHECK_BATCH_FILES: usize = 128;
const MAX_SHELLCHECK_ARGV_BYTES: usize = 16 * 1024;

type DiscoveryResult = (Vec<CheckerPlan>, Vec<SkippedCheck>, Vec<String>);

/// Deterministically partition shell paths into complete `ShellCheck` batches bounded by both
/// file count and aggregate argv bytes. Paths too large to fit are reported as explicit gaps.
pub(crate) fn shellcheck_batches<I>(paths: I) -> (Vec<Vec<String>>, Vec<String>)
where
    I: IntoIterator<Item = String>,
{
    let mut ordered: Vec<String> = paths.into_iter().collect();
    ordered.sort();
    ordered.dedup();
    let prefix_bytes = "--format=json".len().saturating_add(1).saturating_add(3);
    let mut batches = Vec::new();
    let mut current = Vec::new();
    let mut current_bytes = prefix_bytes;
    let mut gaps = Vec::new();
    for path in ordered {
        let item_bytes = path.len().saturating_add(1);
        if prefix_bytes.saturating_add(item_bytes) > MAX_SHELLCHECK_ARGV_BYTES {
            gaps.push(format!(
                "ShellCheck path omitted because argv item exceeds {MAX_SHELLCHECK_ARGV_BYTES} bytes"
            ));
            continue;
        }
        if current.len() >= MAX_SHELLCHECK_BATCH_FILES
            || current_bytes.saturating_add(item_bytes) > MAX_SHELLCHECK_ARGV_BYTES
        {
            batches.push(std::mem::take(&mut current));
            current_bytes = prefix_bytes;
        }
        current_bytes = current_bytes.saturating_add(item_bytes);
        current.push(path);
    }
    if !current.is_empty() {
        batches.push(current);
    }
    (batches, gaps)
}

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

/// Terminal execution state of a single checker subprocess.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckerExecutionState {
    /// Subprocess ran to exit or signal termination (`exit_code` records the status).
    #[default]
    Exited,
    /// Subprocess exceeded its wall-clock deadline and was terminated.
    TimedOut,
    /// Subprocess stopped due to cooperative cancellation.
    Cancelled,
}

/// Outcome of running a single discovered checker, preserving execution integrity state
/// (`exit_code`, `execution_state`, `truncated`, `parse_incomplete`) so failures never
/// collapse into a false `Clean` verdict.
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
    /// Terminal execution state distinguishing normal exit, timeout, and cancellation.
    #[serde(default)]
    pub execution_state: CheckerExecutionState,
    /// `true` when checker output exceeded the capture ceiling.
    #[serde(default)]
    pub truncated: bool,
    /// `true` when structured diagnostic parsing was incomplete or diagnostics were capped.
    #[serde(default)]
    pub parse_incomplete: bool,
    /// Optional reason why execution or parsing was incomplete.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub incomplete_reason: Option<String>,
    /// Normalized diagnostics parsed from checker output.
    pub diagnostics: Vec<CleanseDiagnostic>,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
}

impl CleanseCheckResult {
    /// Return `true` iff this checker timed out.
    pub const fn timed_out(&self) -> bool {
        matches!(self.execution_state, CheckerExecutionState::TimedOut)
    }

    /// Return `true` iff this checker stopped due to cooperative cancellation.
    pub const fn cancelled(&self) -> bool {
        matches!(self.execution_state, CheckerExecutionState::Cancelled)
    }

    /// Return `true` iff this checker exited cleanly with status `0` without timeout,
    /// cancellation, output truncation, or parser incompleteness.
    pub const fn is_complete_clean_exit(&self) -> bool {
        matches!(self.execution_state, CheckerExecutionState::Exited)
            && matches!(self.exit_code, Some(0))
            && !self.truncated
            && !self.parse_incomplete
    }
}

/// Checker discovered in the project but skipped because its executable was unavailable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedCheck {
    /// Stable checker identifier (e.g. `"python-ruff"`, `"go-vet"`).
    #[serde(default)]
    pub id: String,
    /// Display label.
    pub label: String,
    /// Target language.
    pub language: String,
    /// Reason the checker was skipped.
    pub reason: String,
}

impl SkippedCheck {
    /// Canonical identifier used for required-checker coverage and incompleteness reporting.
    pub fn effective_id(&self) -> &str {
        if self.id.is_empty() {
            self.label.as_str()
        } else {
            self.id.as_str()
        }
    }

    /// Sanitized report-level incompleteness reason describing this skipped required checker.
    pub fn incomplete_reason(&self) -> String {
        sanitize_output_text(&format!(
            "{}: required checker skipped ({})",
            self.effective_id(),
            self.reason
        ))
    }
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
    /// Execution or parser incompleteness reasons preventing a `Clean` verdict.
    #[serde(default)]
    pub incomplete_reasons: Vec<String>,
}

impl CleanseDiagnosticReport {
    /// Return `true` when any executed checker reported cooperative cancellation.
    pub fn any_cancelled(&self) -> bool {
        self.checks.iter().any(CleanseCheckResult::cancelled)
    }

    /// Ensure every skipped required checker is explicitly reflected in [`Self::incomplete_reasons`].
    pub fn ensure_skipped_reasons_recorded(&mut self) {
        for skip in &self.skipped {
            let reason = skip.incomplete_reason();
            if !self.incomplete_reasons.contains(&reason) {
                self.incomplete_reasons.push(reason);
            }
        }
    }

    /// Return `true` when one or more required checkers were skipped while every executed checker
    /// (if any) exited cleanly with zero remaining diagnostics and no other incompleteness reasons.
    pub fn is_unsupported_due_to_skips(&self) -> bool {
        if self.skipped.is_empty()
            || !self.diagnostics.is_empty()
            || !self
                .checks
                .iter()
                .all(CleanseCheckResult::is_complete_clean_exit)
        {
            return false;
        }
        let skip_reasons: BTreeSet<String> = self
            .skipped
            .iter()
            .map(SkippedCheck::incomplete_reason)
            .collect();
        self.incomplete_reasons
            .iter()
            .all(|reason| skip_reasons.contains(reason))
    }

    /// Return `true` iff at least one required checker executed, zero required checkers were
    /// skipped, every checker exited cleanly with status `0` without timeout/cancellation/
    /// truncation/parser incompleteness, no report-level incompleteness reasons exist, and zero
    /// diagnostics remain.
    pub fn is_verified_clean(&self) -> bool {
        !self.checks.is_empty()
            && self.diagnostics.is_empty()
            && self.skipped.is_empty()
            && self.incomplete_reasons.is_empty()
            && self
                .checks
                .iter()
                .all(CleanseCheckResult::is_complete_clean_exit)
    }
}

/// Confined project checker discovery and runner.
#[derive(Debug, Clone)]
pub struct CheckerDiscovery {
    project_root: PathBuf,
    limits: InsightLimits,
    executor: Arc<dyn ConfinedExecPort>,
    allowlist: Arc<ProgramAllowlist>,
}

impl CheckerDiscovery {
    /// Create a [`CheckerDiscovery`] scoped to `project_root` using `executor` under
    /// `oms-confinement` and the default host-controlled checker [`ProgramAllowlist`].
    pub fn new(
        project_root: impl Into<PathBuf>,
        limits: InsightLimits,
        executor: Arc<dyn ConfinedExecPort>,
    ) -> Self {
        Self {
            project_root: project_root.into(),
            limits: limits.clamped(),
            executor,
            allowlist: Arc::new(ProgramAllowlist::default()),
        }
    }

    /// Override the host-controlled [`ProgramAllowlist`] used for checker discovery and execution.
    pub fn with_allowlist(mut self, allowlist: Arc<ProgramAllowlist>) -> Self {
        self.allowlist = allowlist;
        self
    }

    /// Inspect `project_root` through a handle-confined [`oms_platform_fs_safe::ConfinedRoot`].
    /// Discover runnable plans while retaining every bounded traversal and batching gap.
    pub(crate) fn discover_with_gaps(
        &self,
        options: &DiscoveryOptions,
    ) -> Result<DiscoveryResult, InsightError> {
        let reader = ConfinedRootReader::open(&self.project_root, &self.limits)?;
        let (entries, mut gaps) = reader.list_files(false)?;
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
                        "--locked".to_owned(),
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
                        args: vec![
                            "test".to_owned(),
                            "--locked".to_owned(),
                            "--no-fail-fast".to_owned(),
                        ],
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

        let shell_paths = paths
            .iter()
            .filter(|path| {
                Path::new(path)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("sh"))
            })
            .cloned();
        let (shell_batches, mut shell_gaps) = shellcheck_batches(shell_paths);
        gaps.append(&mut shell_gaps);
        for shell_files in shell_batches {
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
            skipped.retain(|skip| allowed.contains(skip.id.as_str()));
        }

        Ok((plans, skipped, gaps))
    }

    /// Inspect `project_root` and return runnable checkers plus unavailable checker records.
    pub fn discover(
        &self,
        options: &DiscoveryOptions,
    ) -> Result<(Vec<CheckerPlan>, Vec<SkippedCheck>), InsightError> {
        let (plans, skipped, _gaps) = self.discover_with_gaps(options)?;
        Ok((plans, skipped))
    }

    /// Execute `plans` strictly through [`ConfinedExecPort`] (`oms-confinement`) and the
    /// host-controlled [`ProgramAllowlist`], preserving every timeout, cancellation, truncation,
    /// non-zero exit, and parser-incompleteness signal in the returned [`CleanseDiagnosticReport`].
    pub async fn run_plans(
        &self,
        plans: &[CheckerPlan],
        skipped: Vec<SkippedCheck>,
        authorization_domain_id: &str,
        cancel: CancelSignal,
    ) -> Result<CleanseDiagnosticReport, InsightError> {
        let mut checks = Vec::with_capacity(plans.len());
        let mut all_diagnostics = Vec::new();
        let mut incomplete_reasons = Vec::new();

        let boundary = WorkspaceBoundary::new(&self.project_root)?;
        let confined_root = ConfinedRoot::open(&self.project_root)?;
        let checker_handle = ResourceHandleId::new(CHECKER_PROGRAM_HANDLE)?;
        let cargo_target = create_private_temp_dir()?;

        // Execute mutating checkers sequentially first so non-mutating checkers observe settled files.
        'passes: for is_mutating_pass in [true, false] {
            for plan in plans.iter().filter(|item| item.mutates == is_mutating_pass) {
                if cancel.is_cancelled() {
                    return Err(InsightError::Cancelled {
                        context: format!("cleanse checker `{}`", plan.id),
                    });
                }
                let checker_cwd =
                    resolve_confined_checker_cwd(&boundary, &confined_root, &plan.relative_cwd)?;
                let _allowed = self.allowlist.authorize_request(
                    &checker_handle,
                    &plan.executable,
                    &plan.args,
                    &self.project_root,
                )?;
                let mut req = ConfinedCommandRequest::new(
                    plan.executable.clone(),
                    plan.args.clone(),
                    checker_cwd.clone(),
                    authorization_domain_id,
                )
                .with_program_handle(checker_handle.clone());
                req.allow_subprocess = true;
                req.timeout = self.limits.command_timeout;
                req.max_capture_bytes = self.limits.max_capture_bytes;
                if Path::new(&plan.executable)
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .is_some_and(|stem| stem.eq_ignore_ascii_case("cargo"))
                {
                    if !req.args.iter().any(|arg| arg == "--locked") {
                        req.args.push("--locked".to_owned());
                    }
                    req.extra_env.push((
                        "CARGO_TARGET_DIR".to_owned(),
                        cargo_target.path().to_string_lossy().into_owned(),
                    ));
                    req.read_write_paths.push(cargo_target.path().to_path_buf());
                }

                let outcome = self.executor.execute(req, cancel.clone()).await?;
                let parse_outcome = DiagnosticParser::parse_checked(
                    plan.parser,
                    &DiagnosticParseInput {
                        checker: &plan.id,
                        project_root: &self.project_root,
                        checker_cwd: &checker_cwd,
                        stdout: &outcome.stdout,
                        stderr: &outcome.stderr,
                    },
                );

                let mut reasons = Vec::new();
                if outcome.timed_out {
                    reasons.push("timed out".to_owned());
                }
                if outcome.cancelled {
                    reasons.push("cancelled".to_owned());
                }
                if outcome.truncated {
                    reasons.push("output truncated".to_owned());
                }
                if parse_outcome.incomplete {
                    reasons.push(
                        parse_outcome
                            .reason
                            .clone()
                            .unwrap_or_else(|| "parser incomplete".to_owned()),
                    );
                }
                if !outcome.timed_out && !outcome.cancelled && outcome.exit_code != Some(0) {
                    match outcome.exit_code {
                        Some(code) => reasons.push(format!("exited with status {code}")),
                        None => reasons.push("terminated by signal".to_owned()),
                    }
                }
                let incomplete_reason =
                    (!reasons.is_empty()).then(|| sanitize_output_text(&reasons.join("; ")));
                if let Some(ref detail) = incomplete_reason {
                    incomplete_reasons
                        .push(sanitize_output_text(&format!("{}: {detail}", plan.id)));
                }

                let execution_state = if outcome.cancelled {
                    CheckerExecutionState::Cancelled
                } else if outcome.timed_out {
                    CheckerExecutionState::TimedOut
                } else {
                    CheckerExecutionState::Exited
                };
                all_diagnostics.extend(parse_outcome.diagnostics.iter().cloned());
                let command =
                    sanitize_output_text(&format!("{} {}", plan.executable, plan.args.join(" ")));
                let was_cancelled = outcome.cancelled;
                checks.push(CleanseCheckResult {
                    id: plan.id.clone(),
                    label: plan.label.clone(),
                    language: plan.language.clone(),
                    cwd: plan.relative_cwd.clone(),
                    command,
                    exit_code: outcome.exit_code,
                    execution_state,
                    truncated: outcome.truncated,
                    parse_incomplete: parse_outcome.incomplete,
                    incomplete_reason,
                    diagnostics: parse_outcome.diagnostics,
                    duration_ms: outcome.duration_ms,
                });
                if was_cancelled {
                    break 'passes;
                }
            }
        }

        let (diagnostics, cap_hit) = DiagnosticParser::deduplicate_checked(all_diagnostics);
        if cap_hit {
            incomplete_reasons.push("aggregated diagnostics exceeded hard cap".to_owned());
        }
        let mut report = CleanseDiagnosticReport {
            checks,
            diagnostics,
            skipped,
            incomplete_reasons,
        };
        report.ensure_skipped_reasons_recorded();
        Ok(report)
    }

    fn try_add_plan(
        &self,
        plans: &mut Vec<CheckerPlan>,
        skipped: &mut Vec<SkippedCheck>,
        spec: CandidateSpec<'_>,
    ) {
        let Ok(checker_handle) = ResourceHandleId::new(CHECKER_PROGRAM_HANDLE) else {
            return;
        };
        match self.allowlist.resolve_for_handle(
            &checker_handle,
            spec.binary,
            &spec.args,
            &self.project_root,
        ) {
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
                    id: spec.id.to_owned(),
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

#[cfg(test)]
mod discovery_regression_tests {
    use super::*;

    #[test]
    fn cleanse_discovery_gaps_prevent_clean() {
        let report = CleanseDiagnosticReport {
            checks: vec![CleanseCheckResult {
                id: "shell-shellcheck".to_owned(),
                label: "ShellCheck".to_owned(),
                language: "Shell".to_owned(),
                cwd: ".".to_owned(),
                command: "shellcheck -- a.sh".to_owned(),
                exit_code: Some(0),
                execution_state: CheckerExecutionState::Exited,
                truncated: false,
                parse_incomplete: false,
                incomplete_reason: None,
                diagnostics: Vec::new(),
                duration_ms: 1,
            }],
            diagnostics: Vec::new(),
            skipped: Vec::new(),
            incomplete_reasons: vec!["confined walk limited: MaxEntries".to_owned()],
        };
        assert!(!report.is_verified_clean());
    }

    #[test]
    fn cleanse_shell_batches_cover_every_discovered_script() {
        let paths: Vec<String> = (0..350)
            .map(|idx| format!("scripts/check-{idx:03}.sh"))
            .collect();
        let (batches, gaps) = shellcheck_batches(paths.clone());
        assert_eq!(gaps.len(), 0);
        assert!(batches.len() > 1);
        let flattened: Vec<String> = batches.into_iter().flatten().collect();
        assert_eq!(flattened, paths);
    }
}
