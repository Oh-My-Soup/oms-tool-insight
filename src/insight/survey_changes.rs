//! [`SurveyTool`] (`survey`) and [`ChangesTool`] (`changes`) read-only codebase insight tools
//! (`oms_sdk::Tool`).

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, RwLock},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ContentBlock, MountMode, RelativeResourcePath, SchedulingClass,
    SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    caps::{
        fs_read_capability, require_non_empty_grants, resolve_root_handle, workspace_read_footprint,
    },
    error::{sanitize_json_value, sanitize_output_text, truncate_utf8_bytes},
    insight::{
        evidence::{EvidenceLedger, VerificationEvidenceKind, session_scoped_evidence_key},
        graph::{SourceGraph, SymbolKind, fit_budget_rows},
    },
    limits::InsightLimits,
    workspace_fs::BrokeredWorkspaceReader,
};

/// Canonical tool identifier for [`SurveyTool`].
pub const SURVEY_TOOL_ID: &str = "survey";

/// Canonical tool identifier for [`ChangesTool`].
pub const CHANGES_TOOL_ID: &str = "changes";

/// Maximum rows emitted per architectural role in `survey`.
const MAX_ROWS_PER_ROLE: usize = 16;

/// Maximum tracked change journal records in [`ChangesTool`].
const MAX_CHANGE_RECORDS: usize = 2_048;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SurveyInput {
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    budget: Option<usize>,
    #[serde(default)]
    root_handle: Option<String>,
}

/// Read-only subsystem architecture mapper (`survey`) summarizing entry points, public APIs, state
/// owners, lifecycle hooks, dependency hubs, affected tests, and recommended reading order.
#[derive(Debug, Clone)]
pub struct SurveyTool {
    default_root_handle: String,
    limits: InsightLimits,
}

impl SurveyTool {
    /// Construct a [`SurveyTool`] scoped to `default_root_handle` and clamped `limits`.
    pub fn new(default_root_handle: impl Into<String>, limits: InsightLimits) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            limits: limits.clamped(),
        }
    }
}

#[async_trait]
impl Tool for SurveyTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).ok();
        ToolDescriptor {
            tool_id: SURVEY_TOOL_ID.to_owned(),
            description: "Map subsystem entry points, public exports, state owners, lifecycle functions, dependency hubs, tests, and reading order.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "path": { "type": "string", "description": "Workspace-relative file or directory scope (default root)." },
                    "budget": { "type": "integer", "minimum": 64, "maximum": 8192 },
                    "root_handle": { "type": "string" }
                }
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: workspace_read_footprint(&self.default_root_handle),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::SnapshotRead,
            mount_mode: MountMode::LazyXdev,
            required_capabilities: fs_read_capability(
                &self.default_root_handle,
                true,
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
        let input: SurveyInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid survey arguments: {error}"))
            })?;
        let budget = input.budget.unwrap_or(1_200).clamp(64, 8_192);
        let scope = match input.path.as_deref() {
            None | Some("" | ".") => ".".to_owned(),
            Some(raw) => RelativeResourcePath::parse(raw)?.as_str().to_owned(),
        };
        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;

        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let snapshot = reader
            .load_snapshot(&RelativeResourcePath::root(), false, true)
            .await?;
        let graph = SourceGraph::from_snapshot(&snapshot);

        let inside = |candidate: &str| {
            scope == "."
                || candidate == scope
                || candidate
                    .strip_prefix(&scope)
                    .is_some_and(|rest| rest.starts_with('/'))
        };

        let mut scoped_files: Vec<(&String, usize, usize, bool)> = Vec::new();
        let mut test_count = 0usize;
        let mut internal_edges = 0usize;
        let mut outgoing_edges = 0usize;
        let mut incoming_edges = 0usize;

        for (path, file) in &graph.files {
            let is_config_ext = std::path::Path::new(path).extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("json") || ext.eq_ignore_ascii_case("toml")
            });
            if !inside(path) || is_config_ext {
                continue;
            }
            if file.is_test {
                test_count = test_count.saturating_add(1);
            }
            for target in &file.imports {
                if inside(target) {
                    internal_edges = internal_edges.saturating_add(1);
                } else {
                    outgoing_edges = outgoing_edges.saturating_add(1);
                }
            }
            let consumers = graph.consumers.get(path).map_or(0, Vec::len);
            let mut has_external_consumer = false;
            if let Some(list) = graph.consumers.get(path) {
                for consumer in list {
                    if !inside(consumer) {
                        incoming_edges = incoming_edges.saturating_add(1);
                        if !graph.files.get(consumer).is_some_and(|item| item.is_test) {
                            has_external_consumer = true;
                        }
                    }
                }
            }
            let is_entry = !file.is_test
                && (has_external_consumer
                    || is_entry_filename(path)
                    || file.text.starts_with("#!"));
            let degree = consumers.saturating_add(file.imports.len());
            scoped_files.push((path, consumers, degree, is_entry));
        }

        if scoped_files.is_empty() {
            return Err(SdkError::NotFound(format!(
                "no indexed source files found under `{scope}`"
            )));
        }

        scoped_files.sort_by(|left, right| {
            let left_test = graph.files.get(left.0).is_some_and(|file| file.is_test);
            let right_test = graph.files.get(right.0).is_some_and(|file| file.is_test);
            left_test
                .cmp(&right_test)
                .then_with(|| right.2.cmp(&left.2))
                .then_with(|| left.0.cmp(right.0))
        });

        let mut roles: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
        for (path, consumers, degree, is_entry) in &scoped_files {
            let Some(file) = graph.files.get(*path) else {
                continue;
            };
            if *is_entry {
                push_role(&mut roles, "Entry", format!("{path}:1"));
            }
            if !file.is_test && *degree >= 2 {
                push_role(
                    &mut roles,
                    "Hub",
                    format!("{path}:1 ({consumers} in, {} out)", file.imports.len()),
                );
            }
            for decl in &file.declarations {
                if decl.is_public {
                    push_role(
                        &mut roles,
                        "Public",
                        format!("{path}:{} {}", decl.start_line, decl.name),
                    );
                }
                if decl.kind == SymbolKind::Function && is_lifecycle_name(&decl.name) {
                    push_role(
                        &mut roles,
                        "Lifecycle",
                        format!("{path}:{} {}", decl.start_line, decl.name),
                    );
                } else if is_state_owner_name(&decl.name) {
                    push_role(
                        &mut roles,
                        "State owner",
                        format!("{path}:{} {}", decl.start_line, decl.name),
                    );
                }
            }
            for target in &file.imports {
                let role = if file.is_test {
                    "Test"
                } else if inside(target) {
                    "Internal"
                } else {
                    "Outgoing"
                };
                push_role(&mut roles, role, format!("{path} -> {target}"));
            }
            if let Some(list) = graph.consumers.get(*path) {
                for consumer in list {
                    if !inside(consumer)
                        && !graph.files.get(consumer).is_some_and(|item| item.is_test)
                    {
                        push_role(&mut roles, "Consumer", format!("{consumer} -> {path}"));
                    }
                }
            }
        }

        let mut rows = Vec::new();
        rows.push(format!(
            "{scope}: {} files ({test_count} tests); static imports: {internal_edges} internal, {outgoing_edges} outgoing, {incoming_edges} incoming.",
            scoped_files.len()
        ));
        for (idx, (path, _, _, _)) in scoped_files.iter().take(4).enumerate() {
            rows.push(format!("Read {}: {path}:1", idx.saturating_add(1)));
        }
        for gap in &graph.gaps {
            rows.push(format!("Partial: {gap}"));
        }

        let role_order = [
            "Entry",
            "Public",
            "State owner",
            "Lifecycle",
            "Internal",
            "Outgoing",
            "Consumer",
            "Test",
            "Hub",
        ];
        for slot in 0..MAX_ROWS_PER_ROLE {
            for role in role_order {
                if let Some(entry) = roles.get(role).and_then(|list| list.get(slot)) {
                    rows.push(format!("{role}: {entry}"));
                }
            }
        }

        let packed = sanitize_output_text(&fit_budget_rows(&rows, budget));
        let capped = truncate_utf8_bytes(&packed, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "scope": scope,
                "files": scoped_files.len(),
                "tests": test_count,
                "internal_edges": internal_edges,
                "outgoing_edges": outgoing_edges,
                "incoming_edges": incoming_edges,
                "revision": graph.revision,
            })),
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

/// One recorded file change tracked by [`ChangesTool`] for per-actor conflict and freshness checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackedChangeRecord {
    /// Workspace-relative file path.
    pub path: String,
    /// Actor or agent identifier that made the edit.
    pub actor: String,
    /// Tool that performed the edit (e.g. `"edit"`, `"write"`, `"ast_edit"`).
    pub tool: String,
    /// 1-based start line of the modified span.
    pub start_line: usize,
    /// 1-based end line of the modified span.
    pub end_line: usize,
    /// Lines added in this edit.
    pub added_lines: usize,
    /// Lines removed in this edit.
    pub removed_lines: usize,
    /// Whether the file was staged.
    #[serde(default)]
    pub staged: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChangesInput {
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    group: Option<String>,
    #[serde(default)]
    include: Option<Vec<String>>,
    #[serde(default)]
    budget: Option<usize>,
    #[serde(default)]
    root_handle: Option<String>,
    #[serde(default)]
    evidence_scope: Option<String>,
}

/// Read-only uncommitted change and overlap inspector (`changes`) checking per-actor attribution,
/// overlapping hunks, changed symbols, and verification freshness against [`EvidenceLedger`].
#[derive(Debug)]
pub struct ChangesTool {
    default_root_handle: String,
    limits: InsightLimits,
    ledger: Arc<EvidenceLedger>,
    records: RwLock<Vec<TrackedChangeRecord>>,
}

impl ChangesTool {
    /// Construct a [`ChangesTool`] wired to a shared [`EvidenceLedger`].
    pub fn new(
        default_root_handle: impl Into<String>,
        limits: InsightLimits,
        ledger: Arc<EvidenceLedger>,
    ) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            limits: limits.clamped(),
            ledger,
            records: RwLock::new(Vec::new()),
        }
    }

    /// Record an edit attribution entry (bounded by `MAX_CHANGE_RECORDS`).
    pub fn record_change(&self, entry: TrackedChangeRecord) {
        let mut guard = self
            .records
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.len() >= MAX_CHANGE_RECORDS {
            guard.remove(0);
        }
        guard.push(entry);
    }
}

#[async_trait]
impl Tool for ChangesTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).ok();
        ToolDescriptor {
            tool_id: CHANGES_TOOL_ID.to_owned(),
            description: "Inspect tracked changes grouped by file or agent, overlapping edits, affected symbols, and verification freshness.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "scope": { "type": "string", "enum": ["session", "workspace"] },
                    "group": { "type": "string", "enum": ["file", "agent"] },
                    "include": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["symbols", "conflicts", "verification"] }
                    },
                    "budget": { "type": "integer", "minimum": 64, "maximum": 8192 },
                    "root_handle": { "type": "string" },
                    "evidence_scope": { "type": "string" }
                }
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: workspace_read_footprint(&self.default_root_handle),
            approval_severity: ApprovalSeverity::Low,
            speculation_class: SpeculationClass::SnapshotRead,
            mount_mode: MountMode::LazyXdev,
            required_capabilities: fs_read_capability(
                &self.default_root_handle,
                true,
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
        let input: ChangesInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid changes arguments: {error}"))
            })?;
        let scope = input.scope.as_deref().unwrap_or("session");
        let group_by = input.group.as_deref().unwrap_or("file");
        let budget = input.budget.unwrap_or(1_600).clamp(64, 8_192);
        let include: BTreeSet<String> = input.include.map_or_else(
            || {
                ["symbols", "conflicts", "verification"]
                    .into_iter()
                    .map(ToOwned::to_owned)
                    .collect()
            },
            |list| list.into_iter().collect(),
        );
        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;

        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let snapshot = reader
            .load_snapshot(&RelativeResourcePath::root(), false, true)
            .await?;
        let verification_inputs = reader
            .load_verification_inputs(&RelativeResourcePath::root())
            .await?;
        let graph = SourceGraph::from_snapshot(&snapshot);
        let verification_revision = verification_inputs.revision;

        let recorded = self
            .records
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();

        let mut by_file: BTreeMap<String, Vec<TrackedChangeRecord>> = BTreeMap::new();
        for entry in recorded {
            by_file.entry(entry.path.clone()).or_default().push(entry);
        }

        let mut rows = vec![format!(
            "{scope}: {} changed file(s) tracked (revision {})",
            by_file.len(),
            verification_revision
                .split_at_checked(12)
                .map_or(verification_revision.as_str(), |(head, _)| head)
        )];

        let evidence_scope =
            session_scoped_evidence_key(invocation.session_id, input.evidence_scope.as_deref())?;
        let mut verification_status = "missing".to_owned();
        if include.contains("verification") {
            match self.ledger.latest(&evidence_scope) {
                None => {
                    rows.push("Verification: missing; no prior run recorded.".to_owned());
                }
                Some(evidence) => {
                    let stale = evidence.revision != verification_revision;
                    let covered: BTreeSet<&str> =
                        evidence.paths.iter().map(String::as_str).collect();
                    let uncovered: Vec<&String> = by_file
                        .keys()
                        .filter(|path| !covered.contains(path.as_str()))
                        .collect();
                    verification_status = if stale {
                        "stale".to_owned()
                    } else if evidence.evidence_kind == VerificationEvidenceKind::CommandOnly {
                        "command_only".to_owned()
                    } else if !uncovered.is_empty() {
                        "incomplete".to_owned()
                    } else if evidence.passed {
                        "current_passed".to_owned()
                    } else {
                        "current_failed".to_owned()
                    };
                    rows.push(format!(
                        "Verification: {verification_status} ({}); prior run {} by {} @{} ({} uncovered file(s))",
                        evidence.evidence_kind.as_str(),
                        if evidence.passed { "passed" } else { "failed" },
                        evidence.agent,
                        evidence
                            .revision
                            .split_at_checked(12)
                            .map_or(evidence.revision.as_str(), |(head, _)| head),
                        uncovered.len()
                    ));
                }
            }
        }

        let mut conflict_count = 0usize;
        if group_by == "agent" {
            let mut by_agent: BTreeMap<String, Vec<TrackedChangeRecord>> = BTreeMap::new();
            for list in by_file.values() {
                for entry in list {
                    by_agent
                        .entry(entry.actor.clone())
                        .or_default()
                        .push(entry.clone());
                }
            }
            for (actor, edits) in by_agent {
                rows.push(format!("agent {actor}:"));
                for edit in edits {
                    rows.push(format!(
                        "  {} :{}-{} +{} -{} ({})",
                        edit.path,
                        edit.start_line,
                        edit.end_line,
                        edit.added_lines,
                        edit.removed_lines,
                        edit.tool
                    ));
                }
            }
        } else {
            for (path, edits) in &by_file {
                let staged = edits.iter().any(|item| item.staged);
                rows.push(format!("M {path}{}", if staged { " (staged)" } else { "" }));
                for edit in edits {
                    rows.push(format!(
                        "  :{}-{} +{} -{} {} ({})",
                        edit.start_line,
                        edit.end_line,
                        edit.added_lines,
                        edit.removed_lines,
                        edit.actor,
                        edit.tool
                    ));
                }
                if include.contains("conflicts") {
                    let overlaps = detect_actor_overlaps(edits);
                    conflict_count = conflict_count.saturating_add(overlaps.count);
                    for overlap in overlaps.rows {
                        rows.push(format!("  conflict: {overlap}"));
                    }
                }
                if include.contains("symbols") {
                    if let Some(file) = graph.files.get(path) {
                        for decl in &file.declarations {
                            let touched = edits.iter().any(|edit| {
                                edit.start_line <= decl.end_line && edit.end_line >= decl.start_line
                            });
                            if touched {
                                rows.push(format!(
                                    "  symbol: {} {} ({}:{})",
                                    decl.kind.as_str(),
                                    decl.name,
                                    decl.start_line,
                                    decl.end_line
                                ));
                            }
                        }
                    }
                }
            }
        }

        let packed = sanitize_output_text(&fit_budget_rows(&rows, budget));
        let capped = truncate_utf8_bytes(&packed, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "scope": scope,
                "changed_files": by_file.len(),
                "conflicts": conflict_count,
                "verification_status": verification_status,
                "revision": verification_revision,
            })),
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

fn push_role(roles: &mut BTreeMap<&'static str, Vec<String>>, role: &'static str, item: String) {
    let list = roles.entry(role).or_default();
    if list.len() < MAX_ROWS_PER_ROLE && !list.contains(&item) {
        list.push(item);
    }
}

fn is_entry_filename(path: &str) -> bool {
    let file_name = path.rsplit('/').next().unwrap_or(path);
    let stem = file_name.split('.').next().unwrap_or("");
    matches!(
        stem,
        "lib" | "main" | "index" | "cli" | "app" | "server" | "__init__" | "__main__"
    )
}

fn is_lifecycle_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "new", "main", "init", "setup", "start", "run", "open", "connect", "register", "mount",
        "listen", "stop", "shutdown", "close", "dispose", "teardown",
    ]
    .iter()
    .any(|prefix| lower == *prefix || lower.starts_with(&format!("{prefix}_")))
}

fn is_state_owner_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "state",
        "cache",
        "store",
        "registry",
        "queue",
        "session",
        "pool",
        "context",
        "manager",
        "controller",
        "ledger",
        "config",
    ]
    .iter()
    .any(|suffix| lower.ends_with(suffix))
}

const MAX_RETAINED_OVERLAP_ROWS: usize = 64;

struct ActorOverlapReport {
    count: usize,
    rows: Vec<String>,
}

fn detect_actor_overlaps(edits: &[TrackedChangeRecord]) -> ActorOverlapReport {
    let mut actor_ids = BTreeMap::<&str, usize>::new();
    for edit in edits {
        let next_id = actor_ids.len();
        actor_ids.entry(edit.actor.as_str()).or_insert(next_id);
    }
    let mut ordered: Vec<&TrackedChangeRecord> = edits.iter().collect();
    ordered.sort_by_key(|edit| (edit.start_line, edit.end_line));

    let mut unique = BTreeSet::new();
    let mut rows = Vec::new();
    for (left_idx, left) in ordered.iter().enumerate() {
        for right in ordered.iter().skip(left_idx.saturating_add(1)) {
            if right.start_line > left.end_line {
                break;
            }
            if left.actor == right.actor || right.end_line < left.start_line {
                continue;
            }
            let left_actor = actor_ids.get(left.actor.as_str()).copied().unwrap_or(0);
            let right_actor = actor_ids.get(right.actor.as_str()).copied().unwrap_or(0);
            let actor_pair = if left_actor <= right_actor {
                (left_actor, right_actor)
            } else {
                (right_actor, left_actor)
            };
            let overlap_start = left.start_line.max(right.start_line);
            let overlap_end = left.end_line.min(right.end_line);
            if unique.insert((
                overlap_start,
                overlap_end,
                actor_pair.0,
                actor_pair.1,
            )) && rows.len() < MAX_RETAINED_OVERLAP_ROWS
            {
                rows.push(format!(
                    "overlapping lines {overlap_start}-{overlap_end} between `{}` and `{}`",
                    left.actor, right.actor
                ));
            }
        }
    }
    ActorOverlapReport {
        count: unique.len(),
        rows,
    }
}

#[cfg(test)]
mod changes_regression_tests {
    use super::*;

    #[test]
    fn changes_overlap_dedup_is_indexed_and_report_rows_are_bounded() {
        let edits: Vec<TrackedChangeRecord> = (0..100)
            .map(|idx| TrackedChangeRecord {
                path: "src/lib.rs".to_owned(),
                actor: format!("actor-{idx}"),
                tool: "edit".to_owned(),
                start_line: 10,
                end_line: 20,
                added_lines: 1,
                removed_lines: 1,
                staged: false,
            })
            .collect();
        let report = detect_actor_overlaps(&edits);
        assert_eq!(report.count, 4_950);
        assert_eq!(report.rows.len(), MAX_RETAINED_OVERLAP_ROWS);
    }
}
