//! [`ProbeTool`] (`probe`) disposable fixture replay and assertion tool (`SchedulingClass::Exec`,
//! strictly backed by `oms-confinement` and host-controlled [`ProgramAllowlist`]).

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ContentBlock, MountMode, RelativeResourcePath, ResourceHandleId,
    SchedulingClass, SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_platform_fs_safe::ConfinedRoot;
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;
use serde_json::json;

use crate::{
    caps::{
        BENCH_PROGRAM_HANDLE, process_spawn_capability, require_authorized_program_spawn,
        require_non_empty_grants, require_process_spawn,
    },
    confined_exec::{
        ConfinedCommandRequest, ConfinedExecPort, ProgramAllowlist, create_private_temp_dir,
        validate_direct_executable,
    },
    error::{estimate_tokens, sanitize_json_value, sanitize_output_text, truncate_utf8_bytes},
    limits::{InsightLimits, MAX_PROBE_FILES, MAX_PROBE_OUTPUT_BYTES, MAX_PROBE_STEPS},
};

/// Canonical tool identifier for [`ProbeTool`].
pub const PROBE_TOOL_ID: &str = "probe";

/// Maximum per-file fixture bytes staged by `ProbeTool` (`CS-37`, 256 KiB).
const MAX_PROBE_FILE_BYTES: usize = 256 * 1024;

/// Maximum aggregate fixture bytes written across `input.files` and `ProbeStep::Edit` (`CS-37`, 1 MiB).
const MAX_PROBE_TOTAL_FIXTURE_BYTES: usize = 1024 * 1024;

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
    /// Execute a host-allowlisted confined command against the disposable fixture directory.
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
/// [`ConfinedRoot`], runs host-allowlisted commands strictly under [`ConfinedExecPort`]
/// (`oms-confinement`), verifies text/error/token expectations, and removes the disposable
/// directory on exit.
#[derive(Debug)]
pub struct ProbeTool {
    limits: InsightLimits,
    executor: Arc<dyn ConfinedExecPort>,
    allowlist: Arc<ProgramAllowlist>,
}

impl ProbeTool {
    /// Construct a [`ProbeTool`] backed by confined `executor`, host-controlled `allowlist`, and
    /// clamped `limits`.
    pub fn new(
        limits: InsightLimits,
        executor: Arc<dyn ConfinedExecPort>,
        allowlist: Arc<ProgramAllowlist>,
    ) -> Self {
        Self {
            limits: limits.clamped(),
            executor,
            allowlist,
        }
    }
}

#[async_trait]
impl Tool for ProbeTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: PROBE_TOOL_ID.to_owned(),
            description: "Replay host-allowlisted confined commands and file assertions on a disposable temporary fixture directory.".to_owned(),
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

        let has_command_steps = input
            .steps
            .iter()
            .any(|step| matches!(step, ProbeStep::Command { .. }));
        if !has_command_steps {
            let bench_handle = ResourceHandleId::new(BENCH_PROGRAM_HANDLE)?;
            require_process_spawn(&invocation, &bench_handle, false)?;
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
                        Ok(bounded) if bounded.truncated => (
                            format!(
                                "file `{}` exceeded max readable size ({} bytes)",
                                rel.as_str(),
                                self.limits.max_file_bytes
                            ),
                            true,
                        ),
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
                    let authorized_handle = require_authorized_program_spawn(
                        &invocation,
                        &[],
                        program,
                        args,
                        temp_dir.path(),
                        &self.allowlist,
                        false,
                    )?;
                    let mut req = ConfinedCommandRequest::new(
                        program.clone(),
                        args.to_vec(),
                        temp_dir.path().to_path_buf(),
                        format!("oms-probe-{}", invocation.logical_call_id.as_u64()),
                    )
                    .with_program_handle(authorized_handle);
                    req.read_write_paths.push(temp_dir.path().to_path_buf());
                    req.timeout = self.limits.command_timeout.min(Duration::from_secs(30));
                    req.max_capture_bytes = self.limits.max_capture_bytes;

                    let outcome = self
                        .executor
                        .execute(req, ctx.cancel.clone())
                        .await
                        .map_err(SdkError::from)?;
                    let is_err = !outcome.succeeded();
                    let capture_truncated = outcome.truncated;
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
                    let mut problems =
                        check_probe_expectations(&combined, is_err, tokens, expect);
                    if capture_truncated {
                        problems.insert(0, "output truncated; observation incomplete".to_owned());
                    }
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

        drop(temp_dir);

        rows.push(format!("{total_tokens}t total; {failed_steps} failed"));
        let rendered = sanitize_output_text(&rows.join("\n"));
        let capped = truncate_utf8_bytes(&rendered, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "steps": input.steps.len(),
                "total_tokens": total_tokens,
                "failed": failed_steps,
            })),
            is_error: failed_steps > 0,
            artifacts: Vec::new(),
        })
    }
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
