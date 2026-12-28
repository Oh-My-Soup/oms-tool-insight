//! [`ContextDeltaTool`] (`context`) and [`ContractTool`] (`contract`) read-only insight tools.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::RwLock,
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ContentBlock, MountMode, RelativeResourcePath, ResourceHandleId,
    SchedulingClass, SessionId, SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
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
    insight::graph::{SymbolDeclaration, extract_line_range, scan_declarations},
    limits::InsightLimits,
    workspace_fs::BrokeredWorkspaceReader,
};

/// Canonical tool identifier for [`ContextDeltaTool`].
pub const CONTEXT_TOOL_ID: &str = "context";

/// Canonical tool identifier for [`ContractTool`].
pub const CONTRACT_TOOL_ID: &str = "contract";

/// Maximum displayed lines per `context` response.
const MAX_CONTEXT_ROWS: usize = 200;

/// Maximum text bytes emitted in a single `context` response (16 KiB).
const MAX_CONTEXT_BYTES: usize = 16 * 1024;

/// Maximum regex matches collected in one `context` invocation.
const MAX_CONTEXT_MATCHES: usize = 100;

/// Maximum tracked file snapshots retained in [`ContextDeltaTool`] memory.
const MAX_TRACKED_SNAPSHOTS: usize = 128;

#[derive(Debug, Clone)]
struct VisibleFileSnapshot {
    tag: String,
    lines: Vec<String>,
    trailing_newline: bool,
    visible_lines: BTreeSet<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContextInput {
    path: String,
    #[serde(default)]
    pattern: Option<String>,
    #[serde(default)]
    fresh: Option<bool>,
    #[serde(default)]
    root_handle: Option<String>,
}

type SnapshotKey = (SessionId, ResourceHandleId, String);

/// Incremental file reader (`context`) that suppresses lines already visible from prior reads and
/// highlights newly added, modified, or deleted ranges.
#[derive(Debug)]
pub struct ContextDeltaTool {
    default_root_handle: String,
    limits: InsightLimits,
    snapshots: RwLock<BTreeMap<SnapshotKey, VisibleFileSnapshot>>,
}

impl ContextDeltaTool {
    /// Construct a [`ContextDeltaTool`] scoped to `default_root_handle` and clamped `limits`.
    pub fn new(default_root_handle: impl Into<String>, limits: InsightLimits) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            limits: limits.clamped(),
            snapshots: RwLock::new(BTreeMap::new()),
        }
    }
}

#[async_trait]
impl Tool for ContextDeltaTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).ok();
        ToolDescriptor {
            tool_id: CONTEXT_TOOL_ID.to_owned(),
            description: "Refresh a workspace file or regex search without repeating unchanged lines already visible in context.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative file path." },
                    "pattern": { "type": "string", "description": "Optional case-sensitive line regex with +/-1 line context." },
                    "fresh": { "type": "boolean", "description": "Repeat lines even if already shown." },
                    "root_handle": { "type": "string" }
                },
                "required": ["path"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: workspace_read_footprint(&self.default_root_handle),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::SnapshotRead,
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
        let input: ContextInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid context arguments: {error}"))
            })?;
        let rel_path = RelativeResourcePath::parse(&input.path)?;
        if rel_path.is_root() {
            return Err(SdkError::InvalidArgument(
                "`path` must point to a file inside the workspace".to_owned(),
            ));
        }
        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;
        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let loaded = reader
            .read_utf8_file(&rel_path, self.limits.max_file_bytes)
            .await?;

        let lines: Vec<String> = loaded.text.lines().map(ToOwned::to_owned).collect();
        let trailing_newline = loaded.text.ends_with('\n');
        let tag = loaded
            .digest
            .split_at_checked(8)
            .map_or("00000000", |(head, _)| head)
            .to_owned();

        let mut notices = Vec::new();
        let mut selection: Option<BTreeSet<usize>> = None;
        if let Some(raw_pattern) = &input.pattern {
            if raw_pattern.trim().is_empty() {
                return Err(SdkError::InvalidArgument(
                    "`pattern` must not be empty".to_owned(),
                ));
            }
            let regex = Regex::new(raw_pattern).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid context regex `{raw_pattern}`: {error}"))
            })?;
            let mut matched_lines = Vec::new();
            for (idx, line) in lines.iter().enumerate() {
                if regex.is_match(line) {
                    matched_lines.push(idx.saturating_add(1));
                    if matched_lines.len() > MAX_CONTEXT_MATCHES {
                        break;
                    }
                }
            }
            let truncated_matches = matched_lines.len() > MAX_CONTEXT_MATCHES;
            matched_lines.truncate(MAX_CONTEXT_MATCHES);
            if matched_lines.is_empty() {
                notices.push("No matches.".to_owned());
            } else {
                let joined = matched_lines
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                notices.push(format!("Matches: {joined}"));
                if truncated_matches {
                    notices.push(format!(
                        "First {MAX_CONTEXT_MATCHES} matches; narrow pattern."
                    ));
                }
            }
            let mut selected_set = BTreeSet::new();
            for line_no in matched_lines {
                let start = line_no.saturating_sub(1).max(1);
                let end = line_no.saturating_add(1).min(lines.len());
                for current in start..=end {
                    selected_set.insert(current);
                }
            }
            selection = Some(selected_set);
        }

        let snapshot_key: SnapshotKey = (
            invocation.session_id,
            root_handle.clone(),
            rel_path.as_str().to_owned(),
        );
        let fresh = input.fresh.unwrap_or(false);
        let prior = if fresh {
            None
        } else {
            self.snapshots
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&snapshot_key)
                .cloned()
        };

        let mut seen = BTreeSet::new();
        let mut changed = BTreeSet::new();
        let mut deleted_count = 0usize;
        if let Some(prev) = &prior {
            if prev.tag == tag {
                seen.extend(prev.visible_lines.iter().copied());
            } else {
                notices.push(format!("Changed since #{}.", prev.tag));
                if prev.trailing_newline != trailing_newline {
                    notices.push(if trailing_newline {
                        "Added final newline at EOF.".to_owned()
                    } else {
                        "Removed final newline at EOF.".to_owned()
                    });
                }
                for (idx, current_line) in lines.iter().enumerate() {
                    let line_no = idx.saturating_add(1);
                    if prev.lines.get(idx) == Some(current_line)
                        && prev.visible_lines.contains(&line_no)
                    {
                        seen.insert(line_no);
                    } else if prev.lines.get(idx) != Some(current_line) {
                        changed.insert(line_no);
                    }
                }
                if prev.lines.len() > lines.len() {
                    deleted_count = prev.lines.len().saturating_sub(lines.len());
                    notices.push(format!(
                        "Deleted {deleted_count} trailing line(s) from prior version."
                    ));
                }
            }
        }

        let mut shown = Vec::new();
        let mut emitted_bytes = 0usize;
        let mut omitted_from: Option<usize> = None;

        // Prioritize changed lines before unread lines.
        let mut ordered_candidates = Vec::new();
        for &line_no in &changed {
            ordered_candidates.push(line_no);
        }
        for line_no in 1..=lines.len() {
            if !changed.contains(&line_no) && !seen.contains(&line_no) {
                ordered_candidates.push(line_no);
            }
        }

        for line_no in ordered_candidates {
            if let Some(ref sel) = selection {
                if !sel.contains(&line_no) {
                    continue;
                }
            }
            let Some(text_line) = lines.get(line_no.saturating_sub(1)) else {
                continue;
            };
            let row_cost = text_line.len().saturating_add(16);
            if shown.len() >= MAX_CONTEXT_ROWS
                || emitted_bytes.saturating_add(row_cost) > MAX_CONTEXT_BYTES
            {
                omitted_from.get_or_insert(line_no);
                continue;
            }
            emitted_bytes = emitted_bytes.saturating_add(row_cost);
            shown.push(line_no);
        }

        shown.sort_unstable();
        if let Some(first_omitted) = omitted_from {
            notices.push(format!(
                "Output capped; continue from {}:{first_omitted}- or narrow pattern.",
                rel_path.as_str()
            ));
        } else if lines.is_empty() {
            notices.push("Empty file.".to_owned());
        } else if shown.is_empty() && deleted_count == 0 {
            notices.push(if selection.is_some() {
                "Matches already visible.".to_owned()
            } else {
                format!("Unchanged; lines 1-{} already visible.", lines.len())
            });
        }

        let mut output_rows = vec![format!("[{}#{tag}]", rel_path.as_str())];
        output_rows.extend(notices.iter().cloned());
        let mut previous_line = 0usize;
        for &line_no in &shown {
            if previous_line > 0 && line_no != previous_line.saturating_add(1) {
                output_rows.push("...".to_owned());
            }
            if let Some(text_line) = lines.get(line_no.saturating_sub(1)) {
                output_rows.push(format!("{line_no}: {text_line}"));
            }
            previous_line = line_no;
        }

        // Update tracked visible snapshot for subsequent delta calls.
        let mut next_visible = seen;
        next_visible.extend(shown.iter().copied());
        {
            let mut guard = self
                .snapshots
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard.len() >= MAX_TRACKED_SNAPSHOTS && !guard.contains_key(&snapshot_key) {
                if let Some(oldest_key) = guard.keys().next().cloned() {
                    guard.remove(&oldest_key);
                }
            }
            guard.insert(
                snapshot_key,
                VisibleFileSnapshot {
                    tag: tag.clone(),
                    lines,
                    trailing_newline,
                    visible_lines: next_visible,
                },
            );
        }

        let rendered = sanitize_output_text(&output_rows.join("\n"));
        let capped = truncate_utf8_bytes(&rendered, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "path": rel_path.as_str(),
                "tag": tag,
                "shown_lines": shown.len(),
                "changed_lines": changed.len(),
                "deleted_lines": deleted_count,
                "notices": notices,
            })),
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractInput {
    path: String,
    #[serde(default)]
    symbols: Option<Vec<String>>,
    #[serde(default)]
    implementation: Option<String>,
    #[serde(default)]
    revision: Option<String>,
    #[serde(default)]
    root_handle: Option<String>,
}

/// Read-only interface contract inspector and compatibility verifier (`contract`).
///
/// Extracts exported declarations by 24-hex SHA-256 revision and structurally verifies an
/// implementation file against every selected contract export.
#[derive(Debug, Clone)]
pub struct ContractTool {
    default_root_handle: String,
    limits: InsightLimits,
}

impl ContractTool {
    /// Construct a [`ContractTool`] scoped to `default_root_handle` and clamped `limits`.
    pub fn new(default_root_handle: impl Into<String>, limits: InsightLimits) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            limits: limits.clamped(),
        }
    }
}

#[async_trait]
impl Tool for ContractTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).ok();
        ToolDescriptor {
            tool_id: CONTRACT_TOOL_ID.to_owned(),
            description: "Read exported contract signatures by revision or structurally verify an implementation against contract exports.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative contract source file." },
                    "symbols": { "type": "array", "items": { "type": "string" }, "description": "Optional explicit export names to inspect or check." },
                    "implementation": { "type": "string", "description": "Optional implementation file to check against the contract." },
                    "revision": { "type": "string", "description": "Optional 24-hex revision guard; fails with STALE on mismatch." },
                    "root_handle": { "type": "string" }
                },
                "required": ["path"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: workspace_read_footprint(&self.default_root_handle),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::SnapshotRead,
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
        let input: ContractInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid contract arguments: {error}"))
            })?;
        let contract_path = RelativeResourcePath::parse(&input.path)?;
        if contract_path.is_root() {
            return Err(SdkError::InvalidArgument(
                "`path` must be a workspace-relative source file".to_owned(),
            ));
        }
        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;
        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let contract_file = reader
            .read_utf8_file(&contract_path, self.limits.max_file_bytes)
            .await?;

        let revision = contract_file
            .digest
            .split_at_checked(24)
            .map_or(contract_file.digest.as_str(), |(head, _)| head)
            .to_owned();
        let mut lines = vec![format!("{} revision {revision}", contract_path.as_str())];

        if let Some(expected_rev) = &input.revision {
            if expected_rev != &revision {
                lines.push("STALE: contract changed; reread without revision.".to_owned());
                return Ok(ToolOutput {
                    content_blocks: vec![ContentBlock::Text {
                        text: sanitize_output_text(&lines.join("\n")),
                    }],
                    details_json: sanitize_json_value(json!({
                        "path": contract_path.as_str(),
                        "revision": revision,
                        "stale": true,
                    })),
                    is_error: true,
                    artifacts: Vec::new(),
                });
            }
        }

        let all_decls = scan_declarations(contract_path.as_str(), &contract_file.text);
        let exports: BTreeMap<String, SymbolDeclaration> = all_decls
            .into_iter()
            .filter(|decl| decl.is_public)
            .map(|decl| (decl.name.clone(), decl))
            .collect();

        let requested: Vec<String> = match &input.symbols {
            Some(list) => list.clone(),
            None => exports.keys().cloned().collect(),
        };
        if requested.is_empty() {
            return Err(SdkError::InvalidArgument(
                "contract contains no public exports and no symbols were specified".to_owned(),
            ));
        }

        let mut selected = Vec::new();
        let mut gaps = Vec::new();
        for name in &requested {
            if let Some(decl) = exports.get(name) {
                selected.push(decl.clone());
            } else {
                gaps.push(format!("missing contract export `{name}`"));
            }
        }

        let mut failures = Vec::new();
        if let Some(impl_raw) = &input.implementation {
            let impl_path = RelativeResourcePath::parse(impl_raw)?;
            if impl_path == contract_path {
                return Err(SdkError::InvalidArgument(
                    "`implementation` must differ from contract `path`".to_owned(),
                ));
            }
            let impl_file = reader
                .read_utf8_file(&impl_path, self.limits.max_file_bytes)
                .await?;
            let impl_exports: BTreeMap<String, SymbolDeclaration> =
                scan_declarations(impl_path.as_str(), &impl_file.text)
                    .into_iter()
                    .filter(|decl| decl.is_public)
                    .map(|decl| (decl.name.clone(), decl))
                    .collect();

            for expected in &selected {
                match impl_exports.get(&expected.name) {
                    None => failures.push(format!(
                        "missing export `{}` ({}) in {}",
                        expected.name,
                        expected.kind.as_str(),
                        impl_path.as_str()
                    )),
                    Some(actual) if actual.kind != expected.kind => failures.push(format!(
                        "kind mismatch for `{}`: contract expects {}, implementation defines {}",
                        expected.name,
                        expected.kind.as_str(),
                        actual.kind.as_str()
                    )),
                    Some(_) => {}
                }
            }
            if failures.is_empty() && gaps.is_empty() {
                lines.push(format!(
                    "Compatible: {} ({} export(s) verified)",
                    impl_path.as_str(),
                    selected.len()
                ));
            } else {
                lines.extend(failures.iter().cloned());
            }
        } else {
            for decl in &selected {
                let sig = extract_line_range(
                    &contract_file.text,
                    decl.start_line,
                    decl.signature_end_line,
                );
                lines.push(sig);
            }
        }

        if !gaps.is_empty() {
            lines.push(format!("Incomplete: {}", gaps.join("; ")));
        }

        let rendered = sanitize_output_text(&lines.join("\n"));
        let max_chars = if input.implementation.is_some() {
            4_000
        } else {
            16_000
        }
        .min(self.limits.max_output_bytes);
        let is_truncated = rendered.len() > max_chars;
        let text = if is_truncated {
            format!(
                "{}\nIncomplete: narrow symbols.",
                truncate_utf8_bytes(&rendered, max_chars)
            )
        } else {
            rendered
        };

        let is_error = !failures.is_empty() || !gaps.is_empty() || is_truncated;
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json: sanitize_json_value(json!({
                "path": contract_path.as_str(),
                "revision": revision,
                "exports_checked": selected.len(),
                "failures": failures,
                "gaps": gaps,
            })),
            is_error,
            artifacts: Vec::new(),
        })
    }
}
