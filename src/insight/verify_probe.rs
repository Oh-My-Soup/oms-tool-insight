//! [`VerifyTool`] (`verify`) and [`ProbeTool`] (`probe`) confined execution tools
//! (`SchedulingClass::Exec`, strictly backed by `oms-confinement`).

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{Arc, RwLock},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ContentBlock, MountMode, RelativeResourcePath, ResourceHandleId,
    SchedulingClass, SessionId, SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_platform_fs_safe::ConfinedRoot;
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    caps::{
        BENCH_PROGRAM_HANDLE, CHECKER_PROGRAM_HANDLE, fs_read_capability, process_spawn_capability,
        require_non_empty_grants, require_process_spawn, resolve_root_handle,
        workspace_read_footprint,
    },
    cleanse::{DiagnosticParseInput, DiagnosticParser, ParserKind, diagnostic_key},
    confined_exec::{
        ConfinedCommandRequest, ConfinedExecPort, create_private_temp_dir,
        validate_direct_executable,
    },
    error::{estimate_tokens, sanitize_output_text, truncate_utf8_bytes},
    insight::{
        evidence::{EvidenceLedger, RecordVerificationInput, session_scoped_evidence_key},
        graph::SourceGraph,
    },
    limits::{
        InsightLimits, MAX_EVIDENCE_DIAGNOSTICS, MAX_PROBE_FILES, MAX_PROBE_OUTPUT_BYTES,
        MAX_PROBE_STEPS,
    },
    workspace_fs::{BrokeredWorkspaceReader, sha256_hex},
};

/// Canonical tool identifier for [`VerifyTool`].
pub const VERIFY_TOOL_ID: &str = "verify";

/// Canonical tool identifier for [`ProbeTool`].
pub const PROBE_TOOL_ID: &str = "probe";

/// Maximum retained historical runs in [`VerifyTool`] for new/recurring/resolved diffs.
const MAX_VERIFY_HISTORY: usize = 12;

/// Maximum explicit check commands executed in one `verify` invocation.
const MAX_VERIFY_COMMANDS: usize = 16;

/// Maximum per-file fixture bytes staged by `ProbeTool` (`CS-37`, 256 KiB).
const MAX_PROBE_FILE_BYTES: usize = 256 * 1024;

/// Maximum aggregate fixture bytes written across `input.files` and `ProbeStep::Edit` (`CS-37`, 1 MiB).
const MAX_PROBE_TOTAL_FIXTURE_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PlannedCheck {
    program: String,
    args: Vec<String>,
    cwd: String,
    parser: ParserKind,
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
/// Executes checks strictly under [`ConfinedExecPort`] (`oms-confinement`, `SchedulingClass::Exec`),
/// parses normalized diagnostics, compares failures against prior baselines, and seals redacted
/// verification evidence in [`EvidenceLedger`].
#[derive(Debug)]
pub struct VerifyTool {
    default_root_handle: String,
    workspace_dir: PathBuf,
    limits: InsightLimits,
    ledger: Arc<EvidenceLedger>,
    executor: Arc<dyn ConfinedExecPort>,
    history: RwLock<Vec<VerifyRunSnapshot>>,
}

impl VerifyTool {
    /// Construct a [`VerifyTool`] bound to `workspace_dir`, shared `ledger`, and confined `executor`.
    pub fn new(
        default_root_handle: impl Into<String>,
        workspace_dir: impl Into<PathBuf>,
        limits: InsightLimits,
        ledger: Arc<EvidenceLedger>,
        executor: Arc<dyn ConfinedExecPort>,
    ) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            workspace_dir: workspace_dir.into(),
            limits: limits.clamped(),
            ledger,
            executor,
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
            description: "Plan or run confined workspace verification checks, compare against prior baselines, and record integrity-checked evidence.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "commands": {
                        "type": "array",
                        "items": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
                        "description": "Explicit argv check commands executed under oms-confinement."
                    },
                    "plan": { "type": "boolean", "description": "Plan checks without executing commands." },
                    "baseline": { "type": "boolean", "description": "Record this run as a baseline for future comparisons." },
                    "gate": { "type": "boolean", "description": "Enforce strict completeness gating (disables reuse)." },
                    "reuse": { "type": "boolean", "description": "Reuse matching locally attested passing evidence when unchanged." },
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
        let allow_reuse = input.reuse.unwrap_or(false) && !gate && !baseline;
        if plan_only && baseline {
            return Err(SdkError::InvalidArgument(
                "baseline requires execution, not `plan: true`".to_owned(),
            ));
        }

        if !plan_only {
            let checker_handle = ResourceHandleId::new(CHECKER_PROGRAM_HANDLE)?;
            require_process_spawn(&invocation, &checker_handle, false)?;
        }

        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;
        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let snapshot = reader
            .load_snapshot(&RelativeResourcePath::root(), false, true)
            .await?;
        let graph = SourceGraph::from_snapshot(&snapshot);

        let checks = plan_verification_checks(&graph, input.commands.as_deref())?;
        let covered_paths: Vec<String> = match &input.paths {
            Some(explicit) => {
                let mut validated = Vec::with_capacity(explicit.len());
                for raw in explicit {
                    let rel = RelativeResourcePath::parse(raw)?;
                    if !rel.is_root() {
                        validated.push(rel.as_str().to_owned());
                    }
                }
                validated
            }
            None => graph.files.keys().take(128).cloned().collect(),
        };

        let selection_payload =
            serde_json::to_string(&(&checks, &covered_paths, gate)).map_err(|error| {
                SdkError::Internal(format!("selection serialization failed: {error}"))
            })?;
        let selection_hash = sha256_hex(selection_payload.as_bytes());
        let evidence_scope =
            session_scoped_evidence_key(invocation.session_id, input.evidence_scope.as_deref())?;

        let short_rev = graph
            .revision
            .split_at_checked(12)
            .map_or(graph.revision.as_str(), |(head, _)| head);

        if plan_only {
            let mut lines = vec![format!(
                "{} @{short_rev} ({} planned check(s))",
                if gate { "gate plan" } else { "plan" },
                checks.len()
            )];
            for (idx, check) in checks.iter().enumerate() {
                lines.push(format!(
                    "#{} [{}] {} {}",
                    idx.saturating_add(1),
                    check.cwd,
                    check.program,
                    check.args.join(" ")
                ));
            }
            return Ok(ToolOutput {
                content_blocks: vec![ContentBlock::Text {
                    text: sanitize_output_text(&lines.join("\n")),
                }],
                details_json: json!({
                    "mode": "plan",
                    "revision": graph.revision,
                    "selection_hash": selection_hash,
                    "checks": checks,
                }),
                is_error: false,
                artifacts: Vec::new(),
            });
        }

        if allow_reuse {
            if let Some(reused) =
                self.ledger
                    .is_locally_reusable(&evidence_scope, &graph.revision, &selection_hash)
            {
                let text = sanitize_output_text(&format!(
                    "history @{short_rev}: reused locally attested passing verification by {} (recorded_at={}).",
                    reused.agent, reused.recorded_at_unix_ms
                ));
                return Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text { text }],
                    details_json: json!({
                        "mode": "reused",
                        "revision": graph.revision,
                        "selection_hash": selection_hash,
                        "passed": true,
                        "reused": true,
                    }),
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
            "{} @{short_rev} ({} check(s))",
            if gate { "gate" } else { "verify" },
            checks.len()
        )];
        let mut failure_map: BTreeMap<String, String> = BTreeMap::new();
        let mut any_failed = false;
        let mut complete = !graph.revision_incomplete && !checks.is_empty();

        for (idx, check) in checks.iter().enumerate() {
            let num = idx.saturating_add(1);
            let mut req = ConfinedCommandRequest::new(
                check.program.clone(),
                check.args.clone(),
                self.workspace_dir.clone(),
                format!("oms-verify-{}", invocation.logical_call_id.as_u64()),
            );
            req.allow_subprocess = true;
            req.timeout = timeout;
            req.max_capture_bytes = self.limits.max_capture_bytes;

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
                "#{num} {} {}: {status_text} ({}ms)",
                check.program,
                check.args.join(" "),
                result.duration_ms
            ));

            if result.timed_out || result.cancelled || result.truncated {
                complete = false;
            }
            if !result.succeeded() {
                any_failed = true;
                let parsed = DiagnosticParser::parse(
                    check.parser,
                    &DiagnosticParseInput {
                        checker: &check.program,
                        project_root: &self.workspace_dir,
                        checker_cwd: &self.workspace_dir,
                        stdout: &result.stdout,
                        stderr: &result.stderr,
                    },
                );
                if parsed.is_empty() {
                    let fallback = format!(
                        "#{num} failed ({status_text}): {}",
                        truncate_utf8_bytes(result.stderr.trim(), 160)
                    );
                    failure_map.insert(format!("check-{num}-{status_text}"), fallback);
                } else {
                    for diag in parsed.into_iter().take(MAX_EVIDENCE_DIAGNOSTICS) {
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
                    revision: graph.revision.clone(),
                    selection_hash: selection_hash.clone(),
                    paths: covered_paths,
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
                revision: graph.revision.clone(),
                baseline,
                failure_keys: failure_map.clone(),
            });
        }

        let rendered = sanitize_output_text(&lines.join("\n"));
        let capped = truncate_utf8_bytes(&rendered, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: json!({
                "mode": if gate { "gate" } else { "verify" },
                "revision": graph.revision,
                "selection_hash": selection_hash,
                "passed": !any_failed && complete,
                "complete": complete,
                "failures": failure_map.len(),
            }),
            is_error: any_failed || !complete,
            artifacts: Vec::new(),
        })
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeExpectation {
    #[serde(default)]
    contains: Vec<String>,
    #[serde(default)]
    absent: Vec<String>,
    #[serde(default)]
    error: Option<bool>,
    #[serde(default)]
    max_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ProbeStep {
    /// Write or overwrite a fixture file strictly inside the disposable temp directory.
    Edit { path: String, content: String },
    /// Execute a confined command against the disposable fixture directory and assert expectations.
    Command {
        argv: Vec<String>,
        #[serde(default)]
        expect: ProbeExpectation,
    },
    /// Assert contents of a fixture file inside the disposable temp directory.
    ReadCheck {
        path: String,
        #[serde(default)]
        expect: ProbeExpectation,
    },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProbeInput {
    #[serde(default)]
    files: BTreeMap<String, String>,
    steps: Vec<ProbeStep>,
}

/// Disposable fixture replay and assertion tool (`probe`, `SchedulingClass::Exec`).
///
/// Stages files strictly inside a private (`0o700`) disposable `TempDir` opened via
/// [`ConfinedRoot`], runs commands strictly under [`ConfinedExecPort`] (`oms-confinement`),
/// verifies text/error/token expectations, and removes the disposable directory on exit.
#[derive(Debug)]
pub struct ProbeTool {
    limits: InsightLimits,
    executor: Arc<dyn ConfinedExecPort>,
}

impl ProbeTool {
    /// Construct a [`ProbeTool`] backed by confined `executor` and clamped `limits`.
    pub fn new(limits: InsightLimits, executor: Arc<dyn ConfinedExecPort>) -> Self {
        Self {
            limits: limits.clamped(),
            executor,
        }
    }
}

#[async_trait]
impl Tool for ProbeTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: PROBE_TOOL_ID.to_owned(),
            description: "Replay confined commands and file assertions on a disposable temporary fixture directory.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "files": {
                        "type": "object",
                        "additionalProperties": { "type": "string" },
                        "description": "Initial fixture files staged in the disposable directory (max 48)."
                    },
                    "steps": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_PROBE_STEPS,
                        "items": { "type": "object" }
                    }
                },
                "required": ["steps"]
            }),
            scheduling_class: SchedulingClass::Exec,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Medium,
            speculation_class: SpeculationClass::Isolated,
            mount_mode: MountMode::LazyXdev,
            required_capabilities: process_spawn_capability(BENCH_PROGRAM_HANDLE),
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        require_non_empty_grants(&invocation)?;
        let bench_handle = ResourceHandleId::new(BENCH_PROGRAM_HANDLE)?;
        require_process_spawn(&invocation, &bench_handle, false)?;

        let input: ProbeInput =
            serde_json::from_value(invocation.arguments_json.clone()).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid probe arguments: {error}"))
            })?;
        if input.steps.is_empty() || input.steps.len() > MAX_PROBE_STEPS {
            return Err(SdkError::InvalidArgument(format!(
                "probe requires 1..={MAX_PROBE_STEPS} steps"
            )));
        }
        if input.files.len() > MAX_PROBE_FILES {
            return Err(SdkError::InvalidArgument(format!(
                "probe accepts at most {MAX_PROBE_FILES} initial fixture files"
            )));
        }

        let temp_dir = create_private_temp_dir().map_err(SdkError::from)?;
        let confined = ConfinedRoot::open(temp_dir.path())
            .map_err(|error| SdkError::CapabilityDenied(error.to_string()))?;

        let per_file_cap = self.limits.max_file_bytes.min(MAX_PROBE_FILE_BYTES);
        let mut fixture_written_bytes = 0usize;

        for (rel_str, content) in &input.files {
            let rel = RelativeResourcePath::parse(rel_str)?;
            if rel.is_root() {
                return Err(SdkError::InvalidArgument(
                    "fixture file path must not be empty".to_owned(),
                ));
            }
            if content.len() > per_file_cap {
                return Err(SdkError::InvalidArgument(format!(
                    "fixture file `{}` exceeds max fixture file size ({per_file_cap} bytes)",
                    rel.as_str()
                )));
            }
            fixture_written_bytes = fixture_written_bytes.saturating_add(content.len());
            if fixture_written_bytes > MAX_PROBE_TOTAL_FIXTURE_BYTES {
                return Err(SdkError::InvalidArgument(format!(
                    "aggregate probe fixture writes exceed {MAX_PROBE_TOTAL_FIXTURE_BYTES} bytes"
                )));
            }
            confined
                .write_file_atomic(rel.as_str(), content.as_bytes(), true, true)
                .map_err(|error| SdkError::CapabilityDenied(error.to_string()))?;
        }

        let mut rows = Vec::new();
        let mut total_tokens = 0usize;
        let mut total_bytes = 0usize;
        let mut failed_steps = 0usize;

        for (idx, step) in input.steps.iter().enumerate() {
            let step_no = idx.saturating_add(1);
            if ctx.cancel.is_cancelled() {
                return Err(SdkError::Cancelled("probe cancelled".to_owned()));
            }
            match step {
                ProbeStep::Edit { path, content } => {
                    let rel = RelativeResourcePath::parse(path)?;
                    if rel.is_root() {
                        return Err(SdkError::InvalidArgument(
                            "probe edit path must not be empty root".to_owned(),
                        ));
                    }
                    if content.len() > per_file_cap {
                        return Err(SdkError::InvalidArgument(format!(
                            "probe edit `{}` exceeds max fixture file size ({per_file_cap} bytes)",
                            rel.as_str()
                        )));
                    }
                    fixture_written_bytes = fixture_written_bytes.saturating_add(content.len());
                    if fixture_written_bytes > MAX_PROBE_TOTAL_FIXTURE_BYTES {
                        return Err(SdkError::InvalidArgument(format!(
                            "aggregate probe fixture writes exceed {MAX_PROBE_TOTAL_FIXTURE_BYTES} bytes"
                        )));
                    }
                    confined
                        .write_file_atomic(rel.as_str(), content.as_bytes(), true, true)
                        .map_err(|error| SdkError::CapabilityDenied(error.to_string()))?;
                    rows.push(format!("{step_no} edit {} 0t ok", rel.as_str()));
                }
                ProbeStep::ReadCheck { path, expect } => {
                    let rel = RelativeResourcePath::parse(path)?;
                    if rel.is_root() {
                        return Err(SdkError::InvalidArgument(
                            "probe read_check path must not be empty root".to_owned(),
                        ));
                    }
                    let read_res =
                        confined.read_file_bounded(rel.as_str(), self.limits.max_file_bytes);
                    let (text, is_err) = match read_res {
                        Ok(bounded) => (
                            sanitize_output_text(&String::from_utf8_lossy(&bounded.bytes)),
                            false,
                        ),
                        Err(error) => (sanitize_output_text(&error.to_string()), true),
                    };
                    let tokens = estimate_tokens(&text);
                    total_tokens = total_tokens.saturating_add(tokens);
                    total_bytes = total_bytes.saturating_add(text.len());
                    if total_bytes > MAX_PROBE_OUTPUT_BYTES {
                        failed_steps = failed_steps.saturating_add(1);
                        rows.push(format!("{step_no} FAIL: probe output exceeded 4 MiB cap"));
                        break;
                    }
                    let problems = check_probe_expectations(&text, is_err, tokens, expect);
                    if !problems.is_empty() {
                        failed_steps = failed_steps.saturating_add(1);
                    }
                    let status = if problems.is_empty() {
                        if is_err { "expected error" } else { "ok" }.to_owned()
                    } else {
                        format!("FAIL: {}", problems.join(", "))
                    };
                    rows.push(format!(
                        "{step_no} read_check {} {tokens}t {status}",
                        rel.as_str()
                    ));
                }
                ProbeStep::Command { argv, expect } => {
                    let Some((program, args)) = argv.split_first() else {
                        return Err(SdkError::InvalidArgument(
                            "probe command step requires non-empty `argv`".to_owned(),
                        ));
                    };
                    let _direct = validate_direct_executable(program).map_err(SdkError::from)?;
                    let mut req = ConfinedCommandRequest::new(
                        program.clone(),
                        args.to_vec(),
                        temp_dir.path().to_path_buf(),
                        format!("oms-probe-{}", invocation.logical_call_id.as_u64()),
                    );
                    req.read_write_paths.push(temp_dir.path().to_path_buf());
                    req.timeout = self.limits.command_timeout.min(Duration::from_secs(30));
                    req.max_capture_bytes = self.limits.max_capture_bytes;

                    let outcome = self
                        .executor
                        .execute(req, ctx.cancel.clone())
                        .await
                        .map_err(SdkError::from)?;
                    let is_err = !outcome.succeeded();
                    let combined = if outcome.stderr.is_empty() {
                        outcome.stdout
                    } else if outcome.stdout.is_empty() {
                        outcome.stderr
                    } else {
                        format!("{}\n{}", outcome.stdout, outcome.stderr)
                    };
                    let tokens = estimate_tokens(&combined);
                    total_tokens = total_tokens.saturating_add(tokens);
                    total_bytes = total_bytes.saturating_add(combined.len());
                    if total_bytes > MAX_PROBE_OUTPUT_BYTES {
                        failed_steps = failed_steps.saturating_add(1);
                        rows.push(format!("{step_no} FAIL: probe output exceeded 4 MiB cap"));
                        break;
                    }
                    let problems = check_probe_expectations(&combined, is_err, tokens, expect);
                    if !problems.is_empty() {
                        failed_steps = failed_steps.saturating_add(1);
                    }
                    let status = if problems.is_empty() {
                        if is_err { "expected error" } else { "ok" }.to_owned()
                    } else {
                        format!("FAIL: {}", problems.join(", "))
                    };
                    rows.push(format!("{step_no} command {program} {tokens}t {status}"));
                }
            }
        }

        // TempDir drops automatically here, cleaning up the disposable fixture directory.
        drop(temp_dir);

        rows.push(format!("{total_tokens}t total; {failed_steps} failed"));
        let rendered = sanitize_output_text(&rows.join("\n"));
        let capped = truncate_utf8_bytes(&rendered, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: json!({
                "steps": input.steps.len(),
                "total_tokens": total_tokens,
                "failed": failed_steps,
            }),
            is_error: failed_steps > 0,
            artifacts: Vec::new(),
        })
    }
}

fn plan_verification_checks(
    graph: &SourceGraph,
    explicit_commands: Option<&[Vec<String>]>,
) -> Result<Vec<PlannedCheck>, SdkError> {
    if let Some(commands) = explicit_commands {
        if commands.len() > MAX_VERIFY_COMMANDS {
            return Err(SdkError::InvalidArgument(format!(
                "verify accepts at most {MAX_VERIFY_COMMANDS} explicit commands"
            )));
        }
        let mut checks = Vec::with_capacity(commands.len());
        for argv in commands {
            let Some((program, args)) = argv.split_first() else {
                return Err(SdkError::InvalidArgument(
                    "every verify command argv must be non-empty".to_owned(),
                ));
            };
            let _direct = validate_direct_executable(program).map_err(SdkError::from)?;
            let full = format!("{program} {}", args.join(" "));
            checks.push(PlannedCheck {
                program: program.clone(),
                args: args.to_vec(),
                cwd: ".".to_owned(),
                parser: ParserKind::infer_from_command(&full),
            });
        }
        return Ok(checks);
    }

    let mut checks = Vec::new();
    if graph.files.contains_key("Cargo.toml") {
        checks.push(PlannedCheck {
            program: "cargo".to_owned(),
            args: vec![
                "check".to_owned(),
                "--all-targets".to_owned(),
                "--message-format=json".to_owned(),
            ],
            cwd: ".".to_owned(),
            parser: ParserKind::RustJson,
        });
        checks.push(PlannedCheck {
            program: "cargo".to_owned(),
            args: vec!["test".to_owned(), "--no-fail-fast".to_owned()],
            cwd: ".".to_owned(),
            parser: ParserKind::RustTest,
        });
    }
    if graph.files.contains_key("go.mod") {
        checks.push(PlannedCheck {
            program: "go".to_owned(),
            args: vec!["test".to_owned(), "./...".to_owned()],
            cwd: ".".to_owned(),
            parser: ParserKind::Go,
        });
    }
    if graph.files.contains_key("pyproject.toml") {
        checks.push(PlannedCheck {
            program: "ruff".to_owned(),
            args: vec![
                "check".to_owned(),
                "--output-format=json".to_owned(),
                ".".to_owned(),
            ],
            cwd: ".".to_owned(),
            parser: ParserKind::RuffJson,
        });
    }
    Ok(checks)
}

fn check_probe_expectations(
    text: &str,
    is_error: bool,
    tokens: usize,
    expect: &ProbeExpectation,
) -> Vec<String> {
    let mut problems = Vec::new();
    let expected_err = expect.error.unwrap_or(false);
    if is_error != expected_err {
        problems.push(if is_error {
            "unexpected error".to_owned()
        } else {
            "expected error".to_owned()
        });
    }
    for (idx, needle) in expect.contains.iter().enumerate() {
        if !text.contains(needle.as_str()) {
            problems.push(format!("contains[{idx}] missing"));
        }
    }
    for (idx, needle) in expect.absent.iter().enumerate() {
        if text.contains(needle.as_str()) {
            problems.push(format!("absent[{idx}] present"));
        }
    }
    if let Some(max_tok) = expect.max_tokens {
        if tokens > max_tok {
            problems.push(format!("over {max_tok}t ({tokens}t)"));
        }
    }
    problems
}
