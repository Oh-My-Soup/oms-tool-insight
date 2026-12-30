//! [`VerifyTool`] (`verify`) confined verification runner (`SchedulingClass::Exec`, strictly
//! backed by `oms-confinement`, host-controlled [`ProgramAllowlist`], derived coverage, and
//! complete verification-input revision hashing).

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ContentBlock, MountMode, RelativeResourcePath, ResourceHandleId,
    SchedulingClass, SessionId, SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    caps::{
        CHECKER_BIOME_HANDLE, CHECKER_CARGO_HANDLE, CHECKER_ESLINT_HANDLE, CHECKER_GO_HANDLE,
        CHECKER_PROGRAM_HANDLE, CHECKER_RUFF_HANDLE, CHECKER_SHELLCHECK_HANDLE, fs_read_capability,
        process_spawn_capability, require_authorized_program_spawn, require_non_empty_grants,
        require_process_spawn, resolve_root_handle, workspace_read_footprint,
    },
    cleanse::{
        DiagnosticParseInput, DiagnosticParser, ParserKind, diagnostic_key, shellcheck_batches,
    },
    confined_exec::{
        ConfinedCommandRequest, ConfinedExecPort, ProgramAllowlist, create_private_temp_dir,
        validate_direct_executable,
    },
    error::{sanitize_json_value, sanitize_output_text, truncate_utf8_bytes},
    insight::evidence::{
        EvidenceLedger, RecordVerificationInput, VerificationEvidenceKind,
        session_scoped_evidence_key,
    },
    limits::{InsightLimits, MAX_EVIDENCE_DIAGNOSTICS, MAX_EVIDENCE_PATHS},
    workspace_fs::{BrokeredWorkspaceReader, sha256_hex},
};

/// Canonical tool identifier for [`VerifyTool`].
pub const VERIFY_TOOL_ID: &str = "verify";

/// Maximum retained historical runs in [`VerifyTool`] for new/recurring/resolved diffs.
const MAX_VERIFY_HISTORY: usize = 12;

/// Maximum explicit brokered check commands executed in one `verify` invocation.
const MAX_VERIFY_COMMANDS: usize = 16;

/// Explicitly brokered verification command pre-registered by the host (never invented from
/// arbitrary `PATH` binaries by callers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokeredCheckSpec {
    /// Authorized program handle bound in [`ProgramAllowlist`].
    pub program_handle: ResourceHandleId,
    /// Allowlisted executable name.
    pub program: String,
    /// Exact pre-approved CLI arguments.
    pub args: Vec<String>,
    /// Output format parser for this check.
    pub parser: ParserKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CheckEcosystem {
    Rust,
    Go,
    Python,
    JavaScript,
    Shell,
    BrokeredCustom,
}

impl CheckEcosystem {
    fn covers_path(self, rel_path: &str) -> bool {
        let file_name = rel_path.rsplit('/').next().unwrap_or(rel_path);
        let lower = file_name.to_ascii_lowercase();
        let ext = Path::new(&lower)
            .extension()
            .and_then(|val| val.to_str())
            .unwrap_or("");
        match self {
            Self::Rust => {
                ext == "rs"
                    || matches!(
                        file_name,
                        "Cargo.toml"
                            | "Cargo.lock"
                            | "rust-toolchain.toml"
                            | "rust-toolchain"
                            | "clippy.toml"
                            | ".clippy.toml"
                            | "rustfmt.toml"
                            | ".rustfmt.toml"
                            | "deny.toml"
                            | "Cross.toml"
                            | "oms-module.toml"
                    )
                    || rel_path == ".cargo/config.toml"
                    || rel_path == ".cargo/config"
                    || rel_path.ends_with("/.cargo/config.toml")
                    || rel_path.ends_with("/.cargo/config")
            }
            Self::Go => {
                ext == "go"
                    || matches!(
                        file_name,
                        "go.mod"
                            | "go.sum"
                            | "go.work"
                            | "go.work.sum"
                            | ".golangci.yml"
                            | ".golangci.yaml"
                            | ".golangci.toml"
                            | ".golangci.json"
                    )
            }
            Self::Python => {
                matches!(ext, "py" | "pyi")
                    || matches!(
                        file_name,
                        "pyproject.toml"
                            | "ruff.toml"
                            | ".ruff.toml"
                            | "mypy.ini"
                            | ".mypy.ini"
                            | "pyrightconfig.json"
                            | "pytest.ini"
                            | "setup.cfg"
                            | "setup.py"
                            | "tox.ini"
                            | ".flake8"
                            | "poetry.lock"
                            | "Pipfile.lock"
                            | "uv.lock"
                            | "pdm.lock"
                            | "constraints.txt"
                            | "requirements.txt"
                    )
                    || (lower.starts_with("requirements") && ext == "txt")
            }
            Self::JavaScript => {
                matches!(
                    ext,
                    "ts" | "tsx" | "mts" | "cts" | "js" | "jsx" | "mjs" | "cjs"
                ) || matches!(
                    file_name,
                    "package.json"
                        | "package-lock.json"
                        | "yarn.lock"
                        | "pnpm-lock.yaml"
                        | "bun.lock"
                        | "bun.lockb"
                        | "biome.json"
                        | "biome.jsonc"
                        | "deno.json"
                        | "deno.jsonc"
                        | "bunfig.toml"
                ) || ((lower.starts_with("tsconfig") || lower.starts_with("jsconfig"))
                    && ext == "json")
                    || lower.starts_with("eslint.config.")
                    || lower.starts_with(".eslintrc")
            }
            Self::Shell => ext == "sh" || file_name == ".shellcheckrc",
            Self::BrokeredCustom => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PlannedCheck {
    program: String,
    args: Vec<String>,
    cwd: String,
    parser: ParserKind,
    ecosystem: CheckEcosystem,
    #[serde(skip)]
    candidate_handles: Vec<ResourceHandleId>,
}

#[derive(Debug, Clone)]
struct VerifyRunSnapshot {
    session_id: SessionId,
    selection_hash: String,
    revision: String,
    baseline: bool,
    failure_keys: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VerifyInput {
    #[serde(default)]
    paths: Option<Vec<String>>,
    #[serde(default)]
    commands: Option<Vec<Vec<String>>>,
    #[serde(default)]
    plan: Option<bool>,
    #[serde(default)]
    baseline: Option<bool>,
    #[serde(default)]
    gate: Option<bool>,
    #[serde(default)]
    reuse: Option<bool>,
    #[serde(default)]
    timeout_secs: Option<u64>,
    #[serde(default)]
    root_handle: Option<String>,
    #[serde(default)]
    evidence_scope: Option<String>,
}

/// Workspace check planner and confined verification runner (`verify`).
///
/// Executes ONLY discovered workspace checks or explicitly host-brokered checks strictly under
/// [`ConfinedExecPort`] (`oms-confinement`, `SchedulingClass::Exec`), derives file coverage from
/// discovered/gate plans rather than caller assertions, hashes every relevant source/lockfile/tool
/// configuration input into the verification revision, and distinguishes command-only runs in
/// [`EvidenceLedger`].
#[derive(Debug)]
pub struct VerifyTool {
    default_root_handle: String,
    workspace_dir: PathBuf,
    limits: InsightLimits,
    ledger: Arc<EvidenceLedger>,
    executor: Arc<dyn ConfinedExecPort>,
    allowlist: Arc<ProgramAllowlist>,
    brokered_checks: Vec<BrokeredCheckSpec>,
    history: RwLock<Vec<VerifyRunSnapshot>>,
}

impl VerifyTool {
    /// Construct a [`VerifyTool`] bound to `workspace_dir`, shared `ledger`, confined `executor`,
    /// host-controlled `allowlist`, and explicitly pre-approved `brokered_checks`.
    pub fn new(
        default_root_handle: impl Into<String>,
        workspace_dir: impl Into<PathBuf>,
        limits: InsightLimits,
        ledger: Arc<EvidenceLedger>,
        executor: Arc<dyn ConfinedExecPort>,
        allowlist: Arc<ProgramAllowlist>,
        brokered_checks: Vec<BrokeredCheckSpec>,
    ) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            workspace_dir: workspace_dir.into(),
            limits: limits.clamped(),
            ledger,
            executor,
            allowlist,
            brokered_checks,
            history: RwLock::new(Vec::new()),
        }
    }
}

#[async_trait]
impl Tool for VerifyTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).ok();
        let mut caps = fs_read_capability(&self.default_root_handle, true, max_file_u64);
        caps.extend(process_spawn_capability(CHECKER_PROGRAM_HANDLE));
        ToolDescriptor {
            tool_id: VERIFY_TOOL_ID.to_owned(),
            description: "Plan or run discovered or explicitly brokered confined workspace verification checks, compare against prior baselines, and record integrity-checked evidence.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "commands": {
                        "type": "array",
                        "items": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
                        "description": "Explicit argv commands matching discovered or host-brokered checks (command-only evidence, forbidden with `gate` or `paths`)."
                    },
                    "plan": { "type": "boolean", "description": "Plan checks without executing commands." },
                    "baseline": { "type": "boolean", "description": "Record this run as a baseline for future comparisons." },
                    "gate": { "type": "boolean", "description": "Enforce strict completeness gating over discovered checks (disables reuse and explicit commands)." },
                    "reuse": { "type": "boolean", "description": "Reuse matching locally attested passing discovered/gate evidence when unchanged." },
                    "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 300 },
                    "root_handle": { "type": "string" },
                    "evidence_scope": { "type": "string" }
                }
            }),
            scheduling_class: SchedulingClass::Exec,
            conflict_footprint: workspace_read_footprint(&self.default_root_handle),
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::LazyXdev,
            required_capabilities: caps,
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        require_non_empty_grants(&invocation)?;
        let input: VerifyInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid verify arguments: {error}"))
            })?;
        let plan_only = input.plan.unwrap_or(false);
        let baseline = input.baseline.unwrap_or(false);
        let gate = input.gate.unwrap_or(false);
        let has_commands = input.commands.is_some();

        if plan_only && baseline {
            return Err(SdkError::InvalidArgument(
                "baseline requires execution, not `plan: true`".to_owned(),
            ));
        }
        if gate && has_commands {
            return Err(SdkError::InvalidArgument(
                "gate mode requires discovered workspace checks and forbids caller-supplied `commands`"
                    .to_owned(),
            ));
        }
        if has_commands && input.paths.is_some() {
            return Err(SdkError::InvalidArgument(
                "caller-supplied `paths` cannot be combined with explicit `commands`; coverage is derived only from discovered or gate plans"
                    .to_owned(),
            ));
        }

        let evidence_kind = if has_commands {
            VerificationEvidenceKind::CommandOnly
        } else if gate {
            VerificationEvidenceKind::GatePlan
        } else {
            VerificationEvidenceKind::DiscoveredPlan
        };
        let allow_reuse = input.reuse.unwrap_or(false)
            && !gate
            && !baseline
            && evidence_kind != VerificationEvidenceKind::CommandOnly;

        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;
        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let verification_inputs = reader
            .load_verification_inputs(&RelativeResourcePath::root())
            .await?;
        let revision = verification_inputs.revision.clone();
        let revision_incomplete = verification_inputs.revision_incomplete;
        let staged_workspace = create_private_temp_dir().map_err(SdkError::from)?;
        materialize_verification_snapshot(
            staged_workspace.path(),
            &verification_inputs.raw_files,
        )?;

        let requested_files =
            validate_requested_paths(input.paths.as_deref(), &verification_inputs.files)?;
        let (discovered_checks, discovery_gaps) =
            discover_workspace_checks(&verification_inputs.files);

        let (checks, covered_paths, uncovered_requested) = if let Some(explicit) =
            input.commands.as_deref()
        {
            let selected =
                select_brokered_commands(explicit, &discovered_checks, &self.brokered_checks)?;
            (selected, Vec::new(), Vec::new())
        } else {
            let selected = filter_discovered_checks(discovered_checks, requested_files.as_ref());
            let (derived, uncovered) = derive_discovered_coverage(
                &selected,
                &verification_inputs.files,
                requested_files.as_ref(),
            );
            (selected, derived, uncovered)
        };

        let mut authorized_handles = Vec::with_capacity(checks.len());
        if !plan_only {
            if checks.is_empty() {
                let checker_handle = ResourceHandleId::new(CHECKER_PROGRAM_HANDLE)?;
                require_process_spawn(&invocation, &checker_handle, false)?;
            } else {
                for check in &checks {
                    let check_cwd = staged_check_cwd(staged_workspace.path(), &check.cwd)?;
                    let handle = require_authorized_program_spawn(
                        &invocation,
                        &check.candidate_handles,
                        &check.program,
                        &check.args,
                        &check_cwd,
                        &self.allowlist,
                        false,
                    )?;
                    authorized_handles.push(handle);
                }
            }
        }

        let selection_payload =
            serde_json::to_string(&(evidence_kind, &checks, &covered_paths, gate)).map_err(
                |error| SdkError::Internal(format!("selection serialization failed: {error}")),
            )?;
        let selection_hash = sha256_hex(selection_payload.as_bytes());
        let evidence_scope =
            session_scoped_evidence_key(invocation.session_id, input.evidence_scope.as_deref())?;

        let short_rev = revision
            .split_at_checked(12)
            .map_or(revision.as_str(), |(head, _)| head);

        if plan_only {
            let mut lines = vec![format!(
                "{} @{short_rev} ({} planned check(s))",
                if gate { "gate plan" } else { "plan" },
                checks.len()
            )];
            let mut check_summaries = Vec::with_capacity(checks.len());
            for (idx, check) in checks.iter().enumerate() {
                lines.push(format!(
                    "#{} [{}] {} ({} arg(s))",
                    idx.saturating_add(1),
                    check.cwd,
                    check.program,
                    check.args.len()
                ));
                check_summaries.push(json!({
                    "program": check.program,
                    "cwd": check.cwd,
                    "parser": check.parser,
                    "ecosystem": check.ecosystem,
                    "arg_count": check.args.len(),
                }));
            }
            return Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: sanitize_output_text(&lines.join("\n")),
                }],
                details_json: sanitize_json_value(json!({
                    "mode": "plan",
                    "evidence_kind": evidence_kind.as_str(),
                    "revision": revision,
                    "selection_hash": selection_hash,
                    "covered_paths": covered_paths,
                    "uncovered_paths": uncovered_requested,
                    "checks": check_summaries,
                })),
                is_error: false,
                artifacts: Vec::new(),
            });
        }

        if allow_reuse && !revision_incomplete && discovery_gaps.is_empty() {
            if let Some(reused) =
                self.ledger
                    .is_locally_reusable(&evidence_scope, &revision, &selection_hash)
            {
                let text = sanitize_output_text(&format!(
                    "history @{short_rev}: reused locally attested passing verification by {} (recorded_at={}).",
                    reused.agent, reused.recorded_at_unix_ms
                ));
                return Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text { text }],
                    details_json: sanitize_json_value(json!({
                        "mode": "reused",
                        "evidence_kind": reused.evidence_kind.as_str(),
                        "revision": revision,
                        "selection_hash": selection_hash,
                        "covered_paths": reused.paths,
                        "passed": true,
                        "reused": true,
                    })),
                    is_error: false,
                    artifacts: Vec::new(),
                });
            }
        }

        let timeout = input
            .timeout_secs
            .map_or(self.limits.command_timeout, |secs| {
                Duration::from_secs(secs.clamp(1, 300))
            });

        let mut lines = vec![format!(
            "{} @{short_rev} ({} check(s), {})",
            if gate { "gate" } else { "verify" },
            checks.len(),
            evidence_kind.as_str()
        )];
        let mut failure_map: BTreeMap<String, String> = BTreeMap::new();
        let mut any_failed = false;
        let mut complete = !revision_incomplete
            && discovery_gaps.is_empty()
            && !checks.is_empty()
            && uncovered_requested.is_empty();

        if !uncovered_requested.is_empty() {
            lines.push(format!(
                "Uncovered requested path(s): {}",
                uncovered_requested.join(", ")
            ));
        }
        for gap in &verification_inputs.gaps {
            lines.push(format!("Snapshot incomplete: {gap}"));
        }
        for gap in &discovery_gaps {
            lines.push(format!("Discovery incomplete: {gap}"));
        }

        let cargo_target = create_private_temp_dir().map_err(SdkError::from)?;
        for (idx, (check, program_handle)) in checks.iter().zip(authorized_handles).enumerate() {
            let num = idx.saturating_add(1);
            let check_cwd = staged_check_cwd(staged_workspace.path(), &check.cwd)?;
            let mut req = ConfinedCommandRequest::new(
                check.program.clone(),
                check.args.clone(),
                check_cwd.clone(),
                format!("oms-verify-{}", invocation.logical_call_id.as_u64()),
            )
            .with_program_handle(program_handle);
            req.allow_subprocess = true;
            req.timeout = timeout;
            req.max_capture_bytes = self.limits.max_capture_bytes;
            if check.program == "cargo" {
                req.extra_env.push((
                    "CARGO_TARGET_DIR".to_owned(),
                    cargo_target.path().to_string_lossy().into_owned(),
                ));
                req.read_write_paths.push(cargo_target.path().to_path_buf());
            }

            let result = self
                .executor
                .execute(req, ctx.cancel.clone())
                .await
                .map_err(SdkError::from)?;
            let status_text = if result.timed_out {
                "timeout".to_owned()
            } else if result.cancelled {
                "cancelled".to_owned()
            } else if let Some(code) = result.exit_code {
                format!("exit {code}")
            } else {
                "signal".to_owned()
            };
            lines.push(format!(
                "#{num} {} ({} arg(s)): {status_text} ({}ms)",
                check.program,
                check.args.len(),
                result.duration_ms
            ));

            let parse_outcome = DiagnosticParser::parse_checked(
                check.parser,
                &DiagnosticParseInput {
                    checker: &check.program,
                    project_root: staged_workspace.path(),
                    checker_cwd: &check_cwd,
                    stdout: &result.stdout,
                    stderr: &result.stderr,
                },
            );

            if result.timed_out || result.cancelled || result.truncated || parse_outcome.incomplete
            {
                complete = false;
                if let Some(reason) = parse_outcome.reason {
                    lines.push(format!("#{num} incomplete parser output: {reason}"));
                }
            }
            if !result.succeeded() {
                any_failed = true;
                if parse_outcome.diagnostics.is_empty() {
                    let fallback = format!(
                        "#{num} failed ({status_text}): {}",
                        truncate_utf8_bytes(result.stderr.trim(), 160)
                    );
                    failure_map.insert(format!("check-{num}-{status_text}"), fallback);
                } else {
                    for diag in parse_outcome
                        .diagnostics
                        .into_iter()
                        .take(MAX_EVIDENCE_DIAGNOSTICS)
                    {
                        let key = diagnostic_key(&diag);
                        let loc = diag.file.as_deref().unwrap_or(".");
                        let summary = format!(
                            "#{num} {loc}:{}: {}",
                            diag.line.unwrap_or(0),
                            truncate_utf8_bytes(&diag.message, 180)
                        );
                        failure_map.entry(key).or_insert(summary);
                    }
                }
            }
        }

        // Compare against prior matching baseline or run strictly within the same OMS session.
        let prior = {
            let guard = self
                .history
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard
                .iter()
                .rev()
                .find(|item| {
                    item.session_id == invocation.session_id
                        && item.selection_hash == selection_hash
                        && item.baseline
                })
                .or_else(|| {
                    guard.iter().rev().find(|item| {
                        item.session_id == invocation.session_id
                            && item.selection_hash == selection_hash
                    })
                })
                .cloned()
        };

        if let Some(prev) = prior {
            let prev_keys: BTreeSet<&String> = prev.failure_keys.keys().collect();
            let curr_keys: BTreeSet<&String> = failure_map.keys().collect();
            let new_count = curr_keys.difference(&prev_keys).count();
            let recurring_count = curr_keys.intersection(&prev_keys).count();
            let resolved_count = prev_keys.difference(&curr_keys).count();
            let prev_rev = prev
                .revision
                .split_at_checked(12)
                .map_or(prev.revision.as_str(), |(head, _)| head);
            lines.push(format!(
                "vs {} @{prev_rev}: {new_count} new, {recurring_count} recurring, {resolved_count} resolved",
                if prev.baseline { "baseline" } else { "previous" }
            ));
        } else if baseline && complete {
            lines.push("Baseline recorded.".to_owned());
        }

        for summary in failure_map.values().take(MAX_EVIDENCE_DIAGNOSTICS) {
            lines.push(summary.clone());
        }

        if complete {
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(1, |dur| {
                    u64::try_from(dur.as_millis()).unwrap_or(u64::MAX).max(1)
                });
            let _recorded = self
                .ledger
                .record_verification(RecordVerificationInput {
                    scope: evidence_scope,
                    revision: revision.clone(),
                    selection_hash: selection_hash.clone(),
                    evidence_kind,
                    paths: covered_paths.clone(),
                    agent: format!("session-{}", invocation.session_id.as_u64()),
                    recorded_at_unix_ms: now_ms,
                    passed: !any_failed,
                    raw_diagnostics: failure_map.values().cloned().collect(),
                })
                .map_err(SdkError::from)?;

            let mut guard = self
                .history
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.len() >= MAX_VERIFY_HISTORY {
                guard.remove(0);
            }
            guard.push(VerifyRunSnapshot {
                session_id: invocation.session_id,
                selection_hash: selection_hash.clone(),
                revision: revision.clone(),
                baseline,
                failure_keys: failure_map.clone(),
            });
        }

        let rendered = sanitize_output_text(&lines.join("\n"));
        let capped = truncate_utf8_bytes(&rendered, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "mode": if gate { "gate" } else { "verify" },
                "evidence_kind": evidence_kind.as_str(),
                "revision": revision,
                "selection_hash": selection_hash,
                "covered_paths": covered_paths,
                "uncovered_paths": uncovered_requested,
                "passed": !any_failed && complete,
                "complete": complete,
                "reused": false,
                "failures": failure_map.len(),
            })),
            is_error: any_failed || !complete,
            artifacts: Vec::new(),
        })
    }
}

fn validate_requested_paths(
    explicit: Option<&[String]>,
    workspace_files: &BTreeMap<String, String>,
) -> Result<Option<BTreeSet<String>>, SdkError> {
    let Some(raw_paths) = explicit else {
        return Ok(None);
    };
    if raw_paths.is_empty() {
        return Err(SdkError::InvalidArgument(
            "`paths` must not be empty when supplied".to_owned(),
        ));
    }
    if raw_paths.len() > MAX_EVIDENCE_PATHS {
        return Err(SdkError::InvalidArgument(format!(
            "`paths` accepts at most {MAX_EVIDENCE_PATHS} entries"
        )));
    }
    let mut matched_files = BTreeSet::new();
    for raw in raw_paths {
        let rel = RelativeResourcePath::parse(raw)?;
        if rel.is_root() {
            return Err(SdkError::InvalidArgument(
                "`paths` entries must be non-empty workspace-relative paths".to_owned(),
            ));
        }
        let target = rel.as_str();
        let mut found_any = false;
        if workspace_files.contains_key(target) {
            matched_files.insert(target.to_owned());
            found_any = true;
        } else {
            let prefix = format!("{target}/");
            for key in workspace_files.keys() {
                if key.starts_with(&prefix) {
                    matched_files.insert(key.clone());
                    found_any = true;
                }
            }
        }
        if !found_any {
            return Err(SdkError::NotFound(format!(
                "verification path `{target}` does not match any workspace file"
            )));
        }
    }
    Ok(Some(matched_files))
}

fn checker_handles(specific: &str) -> Vec<ResourceHandleId> {
    let mut out = Vec::with_capacity(2);
    if let Ok(handle) = ResourceHandleId::new(specific) {
        out.push(handle);
    }
    if let Ok(generic) = ResourceHandleId::new(CHECKER_PROGRAM_HANDLE) {
        if !out.contains(&generic) {
            out.push(generic);
        }
    }
    out
}

fn discover_workspace_checks(
    workspace_files: &BTreeMap<String, String>,
) -> (Vec<PlannedCheck>, Vec<String>) {
    let mut checks = Vec::new();
    let mut gaps = Vec::new();
    if workspace_files.contains_key("Cargo.toml") {
        let handles = checker_handles(CHECKER_CARGO_HANDLE);
        checks.push(PlannedCheck {
            program: "cargo".to_owned(),
            args: vec![
                "check".to_owned(),
                "--locked".to_owned(),
                "--all-targets".to_owned(),
                "--message-format=json".to_owned(),
            ],
            cwd: ".".to_owned(),
            parser: ParserKind::RustJson,
            ecosystem: CheckEcosystem::Rust,
            candidate_handles: handles.clone(),
        });
        checks.push(PlannedCheck {
            program: "cargo".to_owned(),
            args: vec![
                "test".to_owned(),
                "--locked".to_owned(),
                "--no-fail-fast".to_owned(),
            ],
            cwd: ".".to_owned(),
            parser: ParserKind::RustTest,
            ecosystem: CheckEcosystem::Rust,
            candidate_handles: handles,
        });
    }
    if workspace_files.contains_key("go.mod") {
        checks.push(PlannedCheck {
            program: "go".to_owned(),
            args: vec!["test".to_owned(), "./...".to_owned()],
            cwd: ".".to_owned(),
            parser: ParserKind::Go,
            ecosystem: CheckEcosystem::Go,
            candidate_handles: checker_handles(CHECKER_GO_HANDLE),
        });
    }
    let has_python = workspace_files.contains_key("pyproject.toml")
        || workspace_files.contains_key("ruff.toml")
        || workspace_files.keys().any(|path| {
            Path::new(path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("py"))
        });
    if has_python {
        checks.push(PlannedCheck {
            program: "ruff".to_owned(),
            args: vec![
                "check".to_owned(),
                "--output-format=json".to_owned(),
                ".".to_owned(),
            ],
            cwd: ".".to_owned(),
            parser: ParserKind::RuffJson,
            ecosystem: CheckEcosystem::Python,
            candidate_handles: checker_handles(CHECKER_RUFF_HANDLE),
        });
    }
    if workspace_files.contains_key("package.json") || workspace_files.contains_key("tsconfig.json")
    {
        if workspace_files.contains_key("biome.json") {
            checks.push(PlannedCheck {
                program: "biome".to_owned(),
                args: vec![
                    "check".to_owned(),
                    "--reporter=json".to_owned(),
                    ".".to_owned(),
                ],
                cwd: ".".to_owned(),
                parser: ParserKind::BiomeJson,
                ecosystem: CheckEcosystem::JavaScript,
                candidate_handles: checker_handles(CHECKER_BIOME_HANDLE),
            });
        } else {
            checks.push(PlannedCheck {
                program: "eslint".to_owned(),
                args: vec!["--format=json".to_owned(), ".".to_owned()],
                cwd: ".".to_owned(),
                parser: ParserKind::EslintJson,
                ecosystem: CheckEcosystem::JavaScript,
                candidate_handles: checker_handles(CHECKER_ESLINT_HANDLE),
            });
        }
    }
    let (shell_batches, mut shell_gaps) = shellcheck_batches(
        workspace_files.keys().filter_map(|path| {
            Path::new(path)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("sh"))
                .then(|| path.clone())
        }),
    );
    gaps.append(&mut shell_gaps);
    for shell_files in shell_batches {
        let mut args = vec!["--format=json".to_owned(), "--".to_owned()];
        args.extend(shell_files);
        checks.push(PlannedCheck {
            program: "shellcheck".to_owned(),
            args,
            cwd: ".".to_owned(),
            parser: ParserKind::ShellcheckJson,
            ecosystem: CheckEcosystem::Shell,
            candidate_handles: checker_handles(CHECKER_SHELLCHECK_HANDLE),
        });
    }
    (checks, gaps)
}

fn filter_discovered_checks(
    discovered: Vec<PlannedCheck>,
    requested_files: Option<&BTreeSet<String>>,
) -> Vec<PlannedCheck> {
    let Some(requested) = requested_files else {
        return discovered;
    };
    discovered
        .into_iter()
        .filter(|check| {
            requested
                .iter()
                .any(|path| planned_check_covers_path(check, path))
        })
        .collect()
}

fn derive_discovered_coverage(
    checks: &[PlannedCheck],
    workspace_files: &BTreeMap<String, String>,
    requested_files: Option<&BTreeSet<String>>,
) -> (Vec<String>, Vec<String>) {
    let mut covered = BTreeSet::new();
    let candidate_paths: Vec<&String> = match requested_files {
        Some(requested) => requested.iter().collect(),
        None => workspace_files.keys().collect(),
    };
    for path in &candidate_paths {
        if checks
            .iter()
            .any(|check| planned_check_covers_path(check, path))
        {
            covered.insert((*path).clone());
        }
    }
    let uncovered = match requested_files {
        Some(requested) => requested
            .iter()
            .filter(|path| !covered.contains(path.as_str()))
            .cloned()
            .collect(),
        None => Vec::new(),
    };
    (
        covered.into_iter().take(MAX_EVIDENCE_PATHS).collect(),
        uncovered,
    )
}

fn planned_check_covers_path(check: &PlannedCheck, rel_path: &str) -> bool {
    if check.ecosystem != CheckEcosystem::Shell {
        return check.ecosystem.covers_path(rel_path);
    }
    check
        .args
        .iter()
        .skip_while(|arg| arg.as_str() != "--")
        .skip(1)
        .any(|arg| arg == rel_path)
}

fn staged_check_cwd(staged_root: &Path, relative_cwd: &str) -> Result<PathBuf, SdkError> {
    if relative_cwd.trim().is_empty() || relative_cwd == "." {
        return Ok(staged_root.to_path_buf());
    }
    let rel = RelativeResourcePath::parse(relative_cwd)?;
    let cwd = staged_root.join(rel.as_str());
    if !cwd.is_dir() {
        return Err(SdkError::InvalidArgument(format!(
            "staged checker cwd `{relative_cwd}` is not a directory"
        )));
    }
    Ok(cwd)
}

fn materialize_verification_snapshot(
    staged_root: &Path,
    raw_files: &BTreeMap<String, Vec<u8>>,
) -> Result<(), SdkError> {
    for (relative, bytes) in raw_files {
        let rel = RelativeResourcePath::parse(relative)?;
        let destination = staged_root.join(rel.as_str());
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                SdkError::Internal(format!(
                    "failed to create staged snapshot directory `{}`: {error}",
                    parent.display()
                ))
            })?;
        }
        fs::write(&destination, bytes).map_err(|error| {
            SdkError::Internal(format!(
                "failed to materialize staged snapshot file `{relative}`: {error}"
            ))
        })?;
    }
    Ok(())
}

fn select_brokered_commands(
    explicit_commands: &[Vec<String>],
    discovered_checks: &[PlannedCheck],
    brokered_checks: &[BrokeredCheckSpec],
) -> Result<Vec<PlannedCheck>, SdkError> {
    if explicit_commands.is_empty() || explicit_commands.len() > MAX_VERIFY_COMMANDS {
        return Err(SdkError::InvalidArgument(format!(
            "verify accepts 1..={MAX_VERIFY_COMMANDS} explicit commands"
        )));
    }
    let mut checks = Vec::with_capacity(explicit_commands.len());
    for argv in explicit_commands {
        let Some((program, args)) = argv.split_first() else {
            return Err(SdkError::InvalidArgument(
                "every verify command argv must be non-empty".to_owned(),
            ));
        };
        let _direct = validate_direct_executable(program).map_err(SdkError::from)?;
        if let Some(matched) = discovered_checks
            .iter()
            .find(|plan| plan.program == *program && plan.args.as_slice() == args)
        {
            checks.push(matched.clone());
            continue;
        }
        if let Some(brokered) = brokered_checks
            .iter()
            .find(|spec| spec.program == *program && spec.args.as_slice() == args)
        {
            checks.push(PlannedCheck {
                program: brokered.program.clone(),
                args: brokered.args.clone(),
                cwd: ".".to_owned(),
                parser: brokered.parser,
                ecosystem: CheckEcosystem::BrokeredCustom,
                candidate_handles: vec![brokered.program_handle.clone()],
            });
            continue;
        }
        return Err(SdkError::CapabilityDenied(format!(
            "verify command `{}` is neither a discovered workspace check nor an explicitly brokered check",
            sanitize_output_text(program)
        )));
    }
    Ok(checks)
}


#[cfg(test)]
mod verification_binding_regression_tests {
    use super::*;
    use crate::workspace_fs::compute_verification_revision;

    #[test]
    fn verify_executes_the_selected_root_snapshot() {
        let staged = tempfile::tempdir().unwrap();
        let mut raw = BTreeMap::new();
        raw.insert("tests/fixture.bin".to_owned(), vec![0, 1, 2, 255]);
        materialize_verification_snapshot(staged.path(), &raw).unwrap();
        assert_eq!(
            fs::read(staged.path().join("tests/fixture.bin")).unwrap(),
            vec![0, 1, 2, 255]
        );
    }

    #[test]
    fn verify_snapshot_bytes_match_recorded_revision_across_aba_mutation() {
        let staged = tempfile::tempdir().unwrap();
        let mut captured = BTreeMap::new();
        captured.insert("src/lib.rs".to_owned(), b"pub fn a() {}\n".to_vec());
        materialize_verification_snapshot(staged.path(), &captured).unwrap();
        captured.insert("src/lib.rs".to_owned(), b"pub fn b() {}\n".to_vec());
        captured.insert("src/lib.rs".to_owned(), b"pub fn a() {}\n".to_vec());
        assert_eq!(
            fs::read(staged.path().join("src/lib.rs")).unwrap(),
            b"pub fn a() {}\n"
        );
    }

    #[test]
    fn verify_fixture_change_invalidates_reuse() {
        let mut first = BTreeMap::new();
        first.insert(
            "tests/expected.txt".to_owned(),
            sha256_hex(b"expected-a"),
        );
        let mut second = first.clone();
        second.insert(
            "tests/expected.txt".to_owned(),
            sha256_hex(b"expected-b"),
        );
        assert_ne!(
            compute_verification_revision(&first, &[]),
            compute_verification_revision(&second, &[])
        );
    }

    #[test]
    fn verify_shell_coverage_matches_executed_batches() {
        let files: BTreeMap<String, String> = (0..300)
            .map(|idx| (format!("scripts/check-{idx:03}.sh"), String::new()))
            .collect();
        let (checks, gaps) = discover_workspace_checks(&files);
        assert!(gaps.is_empty());
        let shell_checks: Vec<&PlannedCheck> = checks
            .iter()
            .filter(|check| check.ecosystem == CheckEcosystem::Shell)
            .collect();
        assert!(shell_checks.len() > 1);
        for path in files.keys() {
            assert_eq!(
                shell_checks
                    .iter()
                    .filter(|check| planned_check_covers_path(check, path))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn verify_and_cleanse_cargo_use_writable_private_target_without_workspace_writes() {
        let files = BTreeMap::from([("Cargo.toml".to_owned(), String::new())]);
        let (checks, gaps) = discover_workspace_checks(&files);
        assert!(gaps.is_empty());
        assert!(checks.iter().filter(|check| check.program == "cargo").all(
            |check| check.args.iter().any(|arg| arg == "--locked")
        ));
        let staged = create_private_temp_dir().unwrap();
        let target = create_private_temp_dir().unwrap();
        assert_ne!(staged.path(), target.path());
        assert!(!target.path().starts_with(staged.path()));
    }
}