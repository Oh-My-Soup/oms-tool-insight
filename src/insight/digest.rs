//! [`DigestTool`] (`digest`) read-only log and output grouping tool (`oms_sdk::Tool`).

use std::{collections::BTreeMap, sync::OnceLock};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ContentBlock, MountMode, RelativeResourcePath, SchedulingClass,
    SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use regex::Regex;
use serde::Deserialize;
use serde_json::json;

use crate::{
    caps::{
        fs_read_capability, require_non_empty_grants, resolve_root_handle, workspace_read_footprint,
    },
    error::{sanitize_json_value, sanitize_output_text, truncate_utf8_bytes},
    insight::graph::fit_budget_rows,
    limits::InsightLimits,
    workspace_fs::BrokeredWorkspaceReader,
};

/// Canonical tool identifier for [`DigestTool`].
pub const DIGEST_TOOL_ID: &str = "digest";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum DigestMode {
    Auto,
    Errors,
    Patterns,
    Delta,
    Stats,
    Expand,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DigestInput {
    source: String,
    #[serde(default)]
    mode: Option<DigestMode>,
    #[serde(default)]
    budget: Option<usize>,
    #[serde(default)]
    compare: Option<String>,
    #[serde(default)]
    group: Option<usize>,
    #[serde(default)]
    offset: Option<usize>,
    #[serde(default)]
    root_handle: Option<String>,
}

#[derive(Debug, Clone)]
struct DigestGroup {
    pattern: String,
    occurrences: Vec<(usize, String)>,
    is_error: bool,
}

/// Read-only log and output grouping tool (`digest`) supporting pattern clustering, baseline
/// delta comparison, error isolation, statistics, and paged occurrence expansion.
#[derive(Debug, Clone)]
pub struct DigestTool {
    default_root_handle: String,
    limits: InsightLimits,
}

impl DigestTool {
    /// Construct a [`DigestTool`] scoped to `default_root_handle` and clamped `limits`.
    pub fn new(default_root_handle: impl Into<String>, limits: InsightLimits) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            limits: limits.clamped(),
        }
    }
}

#[async_trait]
impl Tool for DigestTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).ok();
        ToolDescriptor {
            tool_id: DIGEST_TOOL_ID.to_owned(),
            description: "Group saved log or artifact output into recurring patterns, compute deltas against a baseline, or expand individual groups.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "source": { "type": "string", "description": "Workspace-relative log or output artifact path." },
                    "mode": { "type": "string", "enum": ["auto", "errors", "patterns", "delta", "stats", "expand"] },
                    "budget": { "type": "integer", "minimum": 64, "maximum": 16000 },
                    "compare": { "type": "string", "description": "Baseline artifact path for delta mode." },
                    "group": { "type": "integer", "minimum": 1, "description": "1-based group number for expand mode." },
                    "offset": { "type": "integer", "minimum": 0, "description": "Occurrences to skip in expand mode." },
                    "root_handle": { "type": "string" }
                },
                "required": ["source"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: workspace_read_footprint(&self.default_root_handle),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::Pure,
            mount_mode: MountMode::LazyXdev,
            required_capabilities: fs_read_capability(
                &self.default_root_handle,
                false,
                max_file_u64,
            ),
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        require_non_empty_grants(&invocation)?;
        let input: DigestInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid digest arguments: {error}"))
            })?;
        let mut mode = input.mode.unwrap_or(DigestMode::Auto);
        if input.compare.is_some() && mode == DigestMode::Auto {
            mode = DigestMode::Delta;
        }
        if (mode == DigestMode::Delta) != input.compare.is_some() {
            return Err(SdkError::InvalidArgument(
                "delta mode requires `compare`; omit `compare` for other modes".to_owned(),
            ));
        }
        if (mode == DigestMode::Expand) != input.group.is_some()
            || (mode != DigestMode::Expand && input.offset.is_some())
        {
            return Err(SdkError::InvalidArgument(
                "`mode: expand` requires `group` (and optional `offset`); omit both otherwise"
                    .to_owned(),
            ));
        }

        let budget = input.budget.unwrap_or(1_200).clamp(64, 16_000);
        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;
        let source_path = RelativeResourcePath::parse(&input.source)?;
        if source_path.is_root() {
            return Err(SdkError::InvalidArgument(
                "`source` must be a workspace-relative file path".to_owned(),
            ));
        }

        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let source_file = reader
            .read_utf8_file(&source_path, self.limits.max_file_bytes)
            .await?;
        let groups = cluster_log_lines(&source_file.text);
        let total_lines = source_file.text.lines().count();
        let error_groups = groups.iter().filter(|group| group.is_error).count();

        let mut rows = Vec::new();
        let mut omitted = 0usize;

        match mode {
            DigestMode::Stats => {
                rows.push(format!(
                    "stats {}: {} lines, {} groups ({} error groups)",
                    source_path.as_str(),
                    total_lines,
                    groups.len(),
                    error_groups
                ));
                for (index, group) in groups.iter().take(12).enumerate() {
                    rows.push(format!(
                        "#{} (x{}{}) {}",
                        index.saturating_add(1),
                        group.occurrences.len(),
                        if group.is_error { ", error" } else { "" },
                        truncate_utf8_bytes(&group.pattern, 140)
                    ));
                }
            }
            DigestMode::Errors => {
                rows.push(format!(
                    "errors {}: {} error group(s) out of {}",
                    source_path.as_str(),
                    error_groups,
                    groups.len()
                ));
                for (index, group) in groups.iter().enumerate() {
                    if !group.is_error {
                        continue;
                    }
                    let sample = group
                        .occurrences
                        .first()
                        .map_or("", |(_, line)| line.as_str());
                    rows.push(format!(
                        "#{} (x{}) {}",
                        index.saturating_add(1),
                        group.occurrences.len(),
                        truncate_utf8_bytes(sample, 180)
                    ));
                }
            }
            DigestMode::Auto | DigestMode::Patterns => {
                rows.push(format!(
                    "digest {}: {} lines -> {} groups ({} error groups)",
                    source_path.as_str(),
                    total_lines,
                    groups.len(),
                    error_groups
                ));
                for (index, group) in groups.iter().enumerate() {
                    let sample = group
                        .occurrences
                        .first()
                        .map_or("", |(_, line)| line.as_str());
                    rows.push(format!(
                        "#{} (x{}{}) {}",
                        index.saturating_add(1),
                        group.occurrences.len(),
                        if group.is_error { ", err" } else { "" },
                        truncate_utf8_bytes(sample, 180)
                    ));
                }
            }
            DigestMode::Delta => {
                let compare_raw = input.compare.as_deref().unwrap_or("");
                let compare_path = RelativeResourcePath::parse(compare_raw)?;
                let baseline_file = reader
                    .read_utf8_file(&compare_path, self.limits.max_file_bytes)
                    .await?;
                let baseline_groups = cluster_log_lines(&baseline_file.text);
                let baseline_counts: BTreeMap<&str, usize> = baseline_groups
                    .iter()
                    .map(|group| (group.pattern.as_str(), group.occurrences.len()))
                    .collect();
                let current_counts: BTreeMap<&str, usize> = groups
                    .iter()
                    .map(|group| (group.pattern.as_str(), group.occurrences.len()))
                    .collect();

                let mut added = Vec::new();
                let mut changed = Vec::new();
                let mut resolved = Vec::new();
                for (index, group) in groups.iter().enumerate() {
                    match baseline_counts.get(group.pattern.as_str()).copied() {
                        None => added.push(format!(
                            "new #{} (x{}) {}",
                            index.saturating_add(1),
                            group.occurrences.len(),
                            truncate_utf8_bytes(&group.pattern, 160)
                        )),
                        Some(prev) if prev != group.occurrences.len() => changed.push(format!(
                            "changed #{} ({prev} -> {}) {}",
                            index.saturating_add(1),
                            group.occurrences.len(),
                            truncate_utf8_bytes(&group.pattern, 150)
                        )),
                        Some(_) => {}
                    }
                }
                for group in &baseline_groups {
                    if !current_counts.contains_key(group.pattern.as_str()) {
                        resolved.push(format!(
                            "resolved (was x{}) {}",
                            group.occurrences.len(),
                            truncate_utf8_bytes(&group.pattern, 160)
                        ));
                    }
                }
                rows.push(format!(
                    "delta {} vs {}: {} new, {} changed, {} resolved",
                    source_path.as_str(),
                    compare_path.as_str(),
                    added.len(),
                    changed.len(),
                    resolved.len()
                ));
                rows.extend(added);
                rows.extend(changed);
                rows.extend(resolved);
            }
            DigestMode::Expand => {
                let group_num = input.group.unwrap_or(1);
                let offset = input.offset.unwrap_or(0);
                let Some(selected) = groups.get(group_num.saturating_sub(1)) else {
                    return Err(SdkError::NotFound(format!(
                        "digest group #{group_num} not found (total groups: {})",
                        groups.len()
                    )));
                };
                let slice_end = offset.saturating_add(25).min(selected.occurrences.len());
                omitted = selected.occurrences.len().saturating_sub(slice_end);
                rows.push(format!(
                    "expand #{group_num} (showing {}..{} of {}): {}",
                    offset,
                    slice_end,
                    selected.occurrences.len(),
                    truncate_utf8_bytes(&selected.pattern, 160)
                ));
                for (line_no, raw_line) in selected.occurrences.iter().skip(offset).take(25) {
                    rows.push(format!(
                        "  L{line_no}: {}",
                        truncate_utf8_bytes(raw_line, 240)
                    ));
                }
            }
        }

        let packed = sanitize_output_text(&fit_budget_rows(&rows, budget));
        let capped = truncate_utf8_bytes(&packed, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "source": source_path.as_str(),
                "groups": groups.len(),
                "error_groups": error_groups,
                "omitted": omitted,
            })),
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

fn cluster_log_lines(text: &str) -> Vec<DigestGroup> {
    let mut index_by_pattern: BTreeMap<String, usize> = BTreeMap::new();
    let mut groups: Vec<DigestGroup> = Vec::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let scrubbed = sanitize_output_text(trimmed);
        let pattern = normalize_log_pattern(&scrubbed);
        let line_no = idx.saturating_add(1);
        let is_error = looks_like_error_line(&scrubbed);

        if let Some(&slot) = index_by_pattern.get(&pattern) {
            if let Some(group) = groups.get_mut(slot) {
                group.occurrences.push((line_no, scrubbed));
                group.is_error |= is_error;
            }
        } else {
            let slot = groups.len();
            index_by_pattern.insert(pattern.clone(), slot);
            groups.push(DigestGroup {
                pattern,
                occurrences: vec![(line_no, scrubbed)],
                is_error,
            });
        }
    }

    groups.sort_by(|left, right| {
        right
            .is_error
            .cmp(&left.is_error)
            .then_with(|| right.occurrences.len().cmp(&left.occurrences.len()))
            .then_with(|| left.pattern.cmp(&right.pattern))
    });
    groups
}

fn normalize_log_pattern(line: &str) -> String {
    static NORMALIZERS: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let rules = NORMALIZERS.get_or_init(|| {
        [
            (
                r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b",
                "<TS>",
            ),
            (
                r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
                "<UUID>",
            ),
            (r"\b0x[0-9a-fA-F]{4,}\b", "<HEX>"),
            (r"\b[0-9a-f]{16,64}\b", "<HASH>"),
            (r"\b\d+(?:\.\d+)?\s?(?:ms|ns|us|µs|s)\b", "<DUR>"),
            (r"\b\d+\b", "<N>"),
        ]
        .into_iter()
        .filter_map(|(pat, rep)| Regex::new(pat).ok().map(|re| (re, rep)))
        .collect()
    });
    let mut normalized = line.to_owned();
    for (regex, replacement) in rules {
        normalized = regex.replace_all(&normalized, *replacement).into_owned();
    }
    normalized
}

fn looks_like_error_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("error")
        || lower.contains("failed")
        || lower.contains("panic")
        || lower.contains("exception")
        || lower.contains("fatal")
}
