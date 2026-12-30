//! [`BenchTool`] (`bench`) and [`EnvironmentTool`] (`environment`) confined execution tools
//! (`SchedulingClass::Exec`, strictly backed by `oms-confinement`).

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ContentBlock, MountMode, ResourceHandleId, SchedulingClass, SpeculationClass,
    ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    caps::{
        BENCH_PROGRAM_HANDLE, TOOLCHAIN_PROGRAM_HANDLE, process_spawn_capability,
        require_authorized_program_spawn, require_non_empty_grants, require_process_spawn,
        workspace_read_footprint,
    },
    confined_exec::{
        CapturedStreamIdentity, ConfinedCommandRequest, ConfinedExecPort, ProgramAllowlist,
        validate_direct_executable,
    },
    error::{
        bounded_u64_to_f64, bounded_usize_to_f64, sanitize_json_value, sanitize_output_text,
        truncate_utf8_bytes,
    },
    limits::{InsightLimits, MAX_BENCH_ARGV_BYTES, MAX_BENCH_LAUNCHES},
};

/// Canonical tool identifier for [`BenchTool`].
pub const BENCH_TOOL_ID: &str = "bench";

/// Canonical tool identifier for [`EnvironmentTool`].
pub const ENVIRONMENT_TOOL_ID: &str = "environment";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchVariant {
    name: String,
    argv: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum BenchMode {
    Bench,
    Compare,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchInput {
    variants: Vec<BenchVariant>,
    #[serde(default)]
    mode: Option<BenchMode>,
    #[serde(default)]
    inputs: Option<Vec<String>>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    warmups: Option<usize>,
    #[serde(default)]
    samples: Option<usize>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

/// Interleaved direct-argv micro-benchmark and output equivalence tool (`bench`).
///
/// Refuses shells, launchers, scripting interpreters, and VCS binaries (`validate_direct_executable`),
/// requires every variant binary to be authorized in the host-controlled [`ProgramAllowlist`],
/// bounds total launches at [`MAX_BENCH_LAUNCHES`], and executes every run strictly under
/// [`ConfinedExecPort`] (`oms-confinement`, `allow_network = false`).
#[derive(Debug)]
pub struct BenchTool {
    default_root_handle: String,
    workspace_dir: PathBuf,
    limits: InsightLimits,
    executor: Arc<dyn ConfinedExecPort>,
    allowlist: Arc<ProgramAllowlist>,
}

impl BenchTool {
    /// Construct a [`BenchTool`] bound to `workspace_dir`, confined `executor`, and host-controlled
    /// `allowlist`.
    pub fn new(
        default_root_handle: impl Into<String>,
        workspace_dir: impl Into<PathBuf>,
        limits: InsightLimits,
        executor: Arc<dyn ConfinedExecPort>,
        allowlist: Arc<ProgramAllowlist>,
    ) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            workspace_dir: workspace_dir.into(),
            limits: limits.clamped(),
            executor,
            allowlist,
        }
    }
}

#[async_trait]
impl Tool for BenchTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: BENCH_TOOL_ID.to_owned(),
            description: "Benchmark interleaved direct-argv variants or compare exact outputs across seeded inputs under oms-confinement.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "variants": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 6,
                        "items": {
                            "type": "object",
                            "additionalProperties": false,
                            "properties": {
                                "name": { "type": "string" },
                                "argv": { "type": "array", "minItems": 1, "maxItems": 64, "items": { "type": "string" } }
                            },
                            "required": ["name", "argv"]
                        }
                    },
                    "mode": { "type": "string", "enum": ["bench", "compare"] },
                    "inputs": { "type": "array", "minItems": 1, "maxItems": 16, "items": { "type": "string" } },
                    "seed": { "type": "integer", "minimum": 0 },
                    "warmups": { "type": "integer", "minimum": 0, "maximum": 5 },
                    "samples": { "type": "integer", "minimum": 1, "maximum": 32 },
                    "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 300 }
                },
                "required": ["variants"]
            }),
            scheduling_class: SchedulingClass::Exec,
            conflict_footprint: workspace_read_footprint(&self.default_root_handle),
            approval_severity: ApprovalSeverity::High,
            speculation_class: SpeculationClass::None,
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

        let input: BenchInput =
            serde_json::from_value(invocation.arguments_json.clone()).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid bench arguments: {error}"))
            })?;
        if !(2..=6).contains(&input.variants.len()) {
            return Err(SdkError::InvalidArgument(
                "bench requires between 2 and 6 variants".to_owned(),
            ));
        }

        if input
            .variants
            .iter()
            .any(|variant| variant.argv.is_empty() || variant.argv.len() > 64)
        {
            return Err(SdkError::InvalidArgument(
                "each benchmark variant requires 1..=64 argv items".to_owned(),
            ));
        }
        let mut unique_names = BTreeSet::new();
        let mut safe_names = Vec::with_capacity(input.variants.len());
        let mut variant_handles = Vec::with_capacity(input.variants.len());
        for variant in &input.variants {
            let safe_name = sanitize_output_text(&variant.name);
            if variant.name.trim().is_empty()
                || variant.name.len() > 48
                || safe_name.trim().is_empty()
            {
                return Err(SdkError::InvalidArgument(
                    "variant name must be 1..=48 printable characters".to_owned(),
                ));
            }
            if !unique_names.insert(safe_name.clone()) {
                return Err(SdkError::InvalidArgument(format!(
                    "duplicate variant name `{safe_name}`"
                )));
            }
            let Some((program, args)) = variant.argv.split_first() else {
                return Err(SdkError::InvalidArgument(format!(
                    "variant `{safe_name}` must provide a non-empty argv"
                )));
            };
            if program.contains("{input}") || program.contains("{seed}") {
                return Err(SdkError::InvalidArgument(
                    "benchmark executable argv[0] must be fixed (no placeholders)".to_owned(),
                ));
            }
            let _validated = validate_direct_executable(program).map_err(SdkError::from)?;
            let authorized = require_authorized_program_spawn(
                &invocation,
                &[],
                program,
                args,
                &self.workspace_dir,
                &self.allowlist,
                false,
            )?;
            safe_names.push(safe_name);
            variant_handles.push(authorized);
        }

        let mode = input.mode.unwrap_or(BenchMode::Bench);
        let compare_mode = mode == BenchMode::Compare;
        let samples = input
            .samples
            .unwrap_or(if compare_mode { 1 } else { 5 })
            .clamp(1, 32);
        let warmups = input
            .warmups
            .unwrap_or_else(|| usize::from(!compare_mode))
            .min(5);
        if compare_mode && warmups > 0 {
            return Err(SdkError::InvalidArgument(
                "compare mode runs without warmups".to_owned(),
            ));
        }

        let cases: Vec<Option<String>> = match input.inputs {
            Some(list) if !list.is_empty() && list.len() <= 16 => {
                list.into_iter().map(Some).collect()
            }
            Some(_) => {
                return Err(SdkError::InvalidArgument(
                    "`inputs` must contain 1..=16 entries".to_owned(),
                ));
            }
            None => vec![None],
        };

        let launches = input
            .variants
            .len()
            .saturating_mul(cases.len())
            .saturating_mul(samples.saturating_add(warmups));
        if launches > MAX_BENCH_LAUNCHES {
            return Err(SdkError::InvalidArgument(format!(
                "bench permits at most {MAX_BENCH_LAUNCHES} total launches (requested {launches})"
            )));
        }

        let seed = input.seed.unwrap_or(0);
        let per_run_timeout = input
            .timeout_secs
            .map_or(self.limits.command_timeout, |secs| {
                Duration::from_secs(secs.clamp(1, 300))
            });

        let mut timings: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        let mut compare_mismatches = Vec::new();
        let mut compare_incomplete = false;
        let mut failed = false;
        let mut rng_state = seed ^ 0x9e37_79b9_7f4a_7c15;

        for (case_idx, case_input) in cases.iter().enumerate() {
            let mut baseline_capture: Option<(
                Option<i32>,
                CapturedStreamIdentity,
                CapturedStreamIdentity,
            )> = None;

            for round in 0..warmups.saturating_add(samples) {
                let is_warmup = round < warmups;
                let mut order: Vec<usize> = (0..input.variants.len()).collect();
                deterministic_shuffle(&mut order, &mut rng_state);

                for variant_idx in order {
                    if ctx.cancel.is_cancelled() {
                        return Err(SdkError::Cancelled("bench cancelled".to_owned()));
                    }
                    let Some(variant) = input.variants.get(variant_idx) else {
                        continue;
                    };
                    let expanded = expand_bench_argv(&variant.argv, case_input.as_deref(), seed)?;
                    let Some((program, args)) = expanded.split_first() else {
                        continue;
                    };
                    let Some(program_handle) = variant_handles.get(variant_idx).cloned() else {
                        continue;
                    };
                    let mut req = ConfinedCommandRequest::new(
                        program.clone(),
                        args.to_vec(),
                        self.workspace_dir.clone(),
                        format!("oms-bench-{}", invocation.logical_call_id.as_u64()),
                    )
                    .with_program_handle(program_handle);
                    req.timeout = per_run_timeout;
                    req.max_capture_bytes = self.limits.max_capture_bytes;

                    let outcome = self
                        .executor
                        .execute(req, ctx.cancel.clone())
                        .await
                        .map_err(SdkError::from)?;
                    if !outcome.succeeded() {
                        failed = true;
                    }
                    let Some(safe_name) = safe_names.get(variant_idx) else {
                        continue;
                    };
                    if !is_warmup {
                        timings
                            .entry(safe_name.clone())
                            .or_default()
                            .push(outcome.duration_ms);
                        if compare_mode {
                            if outcome.truncated {
                                failed = true;
                                compare_incomplete = true;
                                compare_mismatches.push(format!(
                                    "input[{case_idx}] variant `{safe_name}` capture was truncated; comparison incomplete"
                                ));
                                continue;
                            }
                            let (Some(stdout_identity), Some(stderr_identity)) =
                                (outcome.stdout_identity, outcome.stderr_identity)
                            else {
                                failed = true;
                                compare_incomplete = true;
                                compare_mismatches.push(format!(
                                    "input[{case_idx}] variant `{safe_name}` lacks raw stream identity; comparison incomplete"
                                ));
                                continue;
                            };
                            let tuple = (outcome.exit_code, stdout_identity, stderr_identity);
                            match &baseline_capture {
                                None => baseline_capture = Some(tuple),
                                Some(expected) if expected != &tuple => {
                                    failed = true;
                                    compare_mismatches.push(format!(
                                        "input[{case_idx}] variant `{safe_name}` differed from baseline"
                                    ));
                                }
                                Some(_) => {}
                            }
                        }
                    }
                }
            }
        }

        let variant_names: Vec<&str> = safe_names.iter().map(String::as_str).collect();
        let mut lines = vec![format!(
            "{}: {} | {} input(s) x {} sample(s) + {} warmup(s) | seed {seed}",
            if compare_mode { "compare" } else { "bench" },
            variant_names.join(" vs "),
            cases.len(),
            samples,
            warmups
        )];

        let mut summary_map = BTreeMap::new();
        for safe_name in &safe_names {
            let mut series = timings.remove(safe_name).unwrap_or_default();
            series.sort_unstable();
            let min_ms = series.first().copied().unwrap_or(0);
            let max_ms = series.last().copied().unwrap_or(0);
            let median_ms = series.get(series.len() / 2).copied().unwrap_or(0);
            let total_ms = series
                .iter()
                .fold(0u64, |acc, &val| acc.saturating_add(val));
            let mean_ms = if series.is_empty() {
                0.0
            } else {
                bounded_u64_to_f64(total_ms) / bounded_usize_to_f64(series.len())
            };
            lines.push(format!(
                "  {safe_name}: min={min_ms}ms median={median_ms}ms mean={mean_ms:.1}ms max={max_ms}ms (n={})",
                series.len()
            ));
            summary_map.insert(
                safe_name.clone(),
                json!({
                    "min_ms": min_ms,
                    "median_ms": median_ms,
                    "mean_ms": mean_ms,
                    "max_ms": max_ms,
                    "samples": series.len(),
                }),
            );
        }

        if compare_mode {
            if compare_mismatches.is_empty() && !compare_incomplete {
                lines.push(
                    "All variants produced identical exit codes and complete raw outputs."
                        .to_owned(),
                );
            } else {
                lines.extend(compare_mismatches.iter().cloned());
            }
        }

        let rendered = sanitize_output_text(&lines.join("\n"));
        let capped = truncate_utf8_bytes(&rendered, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "mode": if compare_mode { "compare" } else { "bench" },
                "seed": seed,
                "launches": launches,
                "variants": summary_map,
                "mismatches": compare_mismatches,
                "complete": !compare_incomplete,
            })),
            is_error: failed,
            artifacts: Vec::new(),
        })
    }
}

/// Supported local toolchains inspectable by [`EnvironmentTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolchainKind {
    /// Rust (`rustc`, `cargo`).
    Rust,
    /// Node.js / JavaScript (`node`).
    Node,
    /// Python (`python3`).
    Python,
    /// Go (`go`).
    Go,
    /// C/C++ (`cc`).
    #[serde(rename = "c")]
    Cc,
    /// Zig (`zig`).
    Zig,
}

impl ToolchainKind {
    /// Canonical handle name (`env://<name>`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Node => "node",
            Self::Python => "python",
            Self::Go => "go",
            Self::Cc => "c",
            Self::Zig => "zig",
        }
    }

    const fn required_binaries(self) -> &'static [&'static str] {
        match self {
            Self::Rust => &["rustc", "cargo"],
            Self::Node => &["node"],
            Self::Python => &["python3"],
            Self::Go => &["go"],
            Self::Cc => &["cc"],
            Self::Zig => &["zig"],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum EnvironmentAction {
    Inspect,
    Resolve,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EnvironmentInput {
    action: EnvironmentAction,
    toolchain: ToolchainKind,
}

/// Confined local toolchain inspector and `env://` handle resolver (`environment`).
///
/// Resolves executables strictly outside the untrusted workspace through the host-controlled
/// [`ProgramAllowlist`] and probes versions through [`ConfinedExecPort`] (`oms-confinement`,
/// 1 KiB output cap, short deadline).
#[derive(Debug)]
pub struct EnvironmentTool {
    workspace_dir: PathBuf,
    limits: InsightLimits,
    executor: Arc<dyn ConfinedExecPort>,
    allowlist: Arc<ProgramAllowlist>,
}

impl EnvironmentTool {
    /// Construct an [`EnvironmentTool`] scoped to `workspace_dir`, confined `executor`, and
    /// host-controlled `allowlist`.
    pub fn new(
        workspace_dir: impl Into<PathBuf>,
        limits: InsightLimits,
        executor: Arc<dyn ConfinedExecPort>,
        allowlist: Arc<ProgramAllowlist>,
    ) -> Self {
        Self {
            workspace_dir: workspace_dir.into(),
            limits: limits.clamped(),
            executor,
            allowlist,
        }
    }
}

#[async_trait]
impl Tool for EnvironmentTool {
    fn descriptor(&self) -> ToolDescriptor {
        ToolDescriptor {
            tool_id: ENVIRONMENT_TOOL_ID.to_owned(),
            description: "Inspect host toolchains outside the workspace via confined version probes and resolve reusable env:// handles.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "action": { "type": "string", "enum": ["inspect", "resolve"] },
                    "toolchain": { "type": "string", "enum": ["rust", "node", "python", "go", "c", "zig"] }
                },
                "required": ["action", "toolchain"]
            }),
            scheduling_class: SchedulingClass::Exec,
            conflict_footprint: None,
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::None,
            mount_mode: MountMode::LazyXdev,
            required_capabilities: process_spawn_capability(TOOLCHAIN_PROGRAM_HANDLE),
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        require_non_empty_grants(&invocation)?;
        let probe_handle = ResourceHandleId::new(TOOLCHAIN_PROGRAM_HANDLE)?;
        require_process_spawn(&invocation, &probe_handle, false)?;

        let input: EnvironmentInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid environment arguments: {error}"))
            })?;

        let mut discovered = BTreeMap::new();
        let mut missing = Vec::new();
        let mut lines = vec![format!(
            "{} ({}-{})",
            input.toolchain.as_str(),
            std::env::consts::OS,
            std::env::consts::ARCH
        )];

        let version_args = vec!["--version".to_owned()];
        for &binary in input.toolchain.required_binaries() {
            if ctx.cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "environment probe cancelled".to_owned(),
                ));
            }
            match self.allowlist.resolve_for_handle(
                &probe_handle,
                binary,
                &version_args,
                &self.workspace_dir,
            ) {
                Ok((resolved_path, _search_path)) => {
                    let mut req = ConfinedCommandRequest::new(
                        binary.to_owned(),
                        version_args.clone(),
                        self.workspace_dir.clone(),
                        format!("oms-env-probe-{}", invocation.logical_call_id.as_u64()),
                    )
                    .with_program_handle(probe_handle.clone());
                    req.timeout = Duration::from_millis(2_500);
                    req.max_capture_bytes = 1024;
                    let version = self
                        .executor
                        .execute(req, ctx.cancel.clone())
                        .await
                        .ok()
                        .and_then(|res| extract_version_number(&res.stdout));
                    let path_display = resolved_path.to_string_lossy().into_owned();
                    match &version {
                        Some(ver) => lines.push(format!("{binary} {ver}: {path_display}")),
                        None => lines.push(format!("{binary}: {path_display}")),
                    }
                    discovered.insert(
                        binary.to_owned(),
                        json!({
                            "path": path_display,
                            "version": version,
                        }),
                    );
                }
                Err(_) => {
                    missing.push(binary.to_owned());
                }
            }
        }

        let env_handle = if missing.is_empty() && input.action == EnvironmentAction::Resolve {
            let handle = format!("env://{}", input.toolchain.as_str());
            lines.push(handle.clone());
            Some(handle)
        } else {
            if !missing.is_empty() {
                lines.push(format!("Missing: {}", missing.join(", ")));
            }
            None
        };

        let is_error = input.action == EnvironmentAction::Resolve && !missing.is_empty();
        let rendered = sanitize_output_text(&lines.join("\n"));
        let capped = truncate_utf8_bytes(&rendered, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "toolchain": input.toolchain.as_str(),
                "handle": env_handle,
                "tools": discovered,
                "missing": missing,
            })),
            is_error,
            artifacts: Vec::new(),
        })
    }
}

fn expand_bench_argv(
    argv: &[String],
    input: Option<&str>,
    seed: u64,
) -> Result<Vec<String>, SdkError> {
    if argv.is_empty() || argv.len() > 64 {
        return Err(SdkError::InvalidArgument(
            "benchmark argv requires 1..=64 items".to_owned(),
        ));
    }
    let seed_str = seed.to_string();
    let mut expanded = Vec::with_capacity(argv.len());
    let mut total_bytes = 0usize;
    for (idx, raw) in argv.iter().enumerate() {
        let input_count = raw.match_indices("{input}").count();
        let seed_count = raw.match_indices("{seed}").count();
        if idx == 0 && (input_count > 0 || seed_count > 0) {
            return Err(SdkError::InvalidArgument(
                "benchmark executable argv[0] cannot contain placeholders".to_owned(),
            ));
        }
        let input_value = if input_count > 0 {
            Some(input.ok_or_else(|| {
                SdkError::InvalidArgument("`{input}` placeholder requires `inputs`".to_owned())
            })?)
        } else {
            None
        };
        let removed = input_count
            .checked_mul("{input}".len())
            .and_then(|bytes| {
                seed_count
                    .checked_mul("{seed}".len())
                    .and_then(|seed_bytes| bytes.checked_add(seed_bytes))
            })
            .ok_or_else(|| SdkError::InvalidArgument("benchmark argv size overflow".to_owned()))?;
        let inserted = input_count
            .checked_mul(input_value.map_or(0, str::len))
            .and_then(|bytes| {
                seed_count
                    .checked_mul(seed_str.len())
                    .and_then(|seed_bytes| bytes.checked_add(seed_bytes))
            })
            .ok_or_else(|| SdkError::InvalidArgument("benchmark argv size overflow".to_owned()))?;
        let projected = raw
            .len()
            .checked_sub(removed)
            .and_then(|bytes| bytes.checked_add(inserted))
            .ok_or_else(|| SdkError::InvalidArgument("benchmark argv size overflow".to_owned()))?;
        let projected_total = total_bytes
            .checked_add(projected)
            .and_then(|bytes| bytes.checked_add(1))
            .ok_or_else(|| SdkError::InvalidArgument("benchmark argv size overflow".to_owned()))?;
        if projected_total > MAX_BENCH_ARGV_BYTES {
            return Err(SdkError::InvalidArgument(format!(
                "expanded argv exceeds {MAX_BENCH_ARGV_BYTES} bytes"
            )));
        }

        let mut current = String::with_capacity(projected);
        let mut cursor = 0usize;
        while cursor < raw.len() {
            let tail = raw.get(cursor..).unwrap_or_default();
            let next_input = tail.find("{input}").map(|offset| (offset, true));
            let next_seed = tail.find("{seed}").map(|offset| (offset, false));
            let next = match (next_input, next_seed) {
                (Some(left), Some(right)) => Some(if left.0 <= right.0 { left } else { right }),
                (Some(found), None) | (None, Some(found)) => Some(found),
                (None, None) => None,
            };
            let Some((offset, is_input)) = next else {
                current.push_str(tail);
                break;
            };
            current.push_str(tail.get(..offset).unwrap_or_default());
            if is_input {
                current.push_str(input_value.unwrap_or_default());
                cursor = cursor
                    .saturating_add(offset)
                    .saturating_add("{input}".len());
            } else {
                current.push_str(&seed_str);
                cursor = cursor.saturating_add(offset).saturating_add("{seed}".len());
            }
        }
        if current.contains('\0') {
            return Err(SdkError::InvalidArgument(
                "expanded benchmark argument contains NUL byte".to_owned(),
            ));
        }
        total_bytes = projected_total;
        expanded.push(current);
    }
    Ok(expanded)
}

fn deterministic_shuffle(items: &mut [usize], state: &mut u64) {
    let len = items.len();
    if len <= 1 {
        return;
    }
    for idx in (1..len).rev() {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let span = u64::try_from(idx.saturating_add(1)).unwrap_or(1);
        let swap_idx = usize::try_from(*state % span).unwrap_or(0);
        items.swap(idx, swap_idx);
    }
}

fn extract_version_number(output: &str) -> Option<String> {
    static VERSION_RE: OnceLock<Option<Regex>> = OnceLock::new();
    let regex = VERSION_RE
        .get_or_init(|| Regex::new(r"\bv?(\d{1,5}(?:\.\d{1,8}){1,4})\b").ok())
        .as_ref()?;
    regex
        .captures(output)
        .and_then(|caps| caps.get(1))
        .map(|matched| matched.as_str().to_owned())
}

#[cfg(test)]
mod bench_regression_tests {
    use super::*;

    #[test]
    fn bench_expansion_rejects_projected_input_and_seed_size_before_replace() {
        let repeated = "{input}".repeat(4_096);
        let argv = vec!["tool".to_owned(), repeated];
        let error = expand_bench_argv(&argv, Some("0123456789"), u64::MAX).unwrap_err();
        assert!(error.to_string().contains("expanded argv exceeds"));

        let too_many = vec!["arg".to_owned(); 65];
        assert!(expand_bench_argv(&too_many, None, 0).is_err());
    }
}
