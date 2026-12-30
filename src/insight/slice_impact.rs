//! [`SliceTool`] and [`ImpactTool`] read-only codebase inspection tools (`oms_sdk::Tool`).

use std::collections::{BTreeMap, BTreeSet};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ContentBlock, MountMode, RelativeResourcePath, SchedulingClass,
    SpeculationClass, ToolDescriptor, ToolInvocation, ToolOutput,
};
use oms_sdk::{SdkError, Tool, ToolExecutionContext};
use serde::Deserialize;
use serde_json::json;

use crate::{
    caps::{
        fs_read_capability, require_non_empty_grants, resolve_root_handle, workspace_read_footprint,
    },
    error::{sanitize_json_value, sanitize_output_text, truncate_utf8_bytes},
    insight::graph::{SourceGraph, SymbolDeclaration, SymbolKind, fit_budget_rows},
    limits::InsightLimits,
    workspace_fs::BrokeredWorkspaceReader,
};

/// Canonical tool identifier for [`SliceTool`].
pub const SLICE_TOOL_ID: &str = "slice";

/// Canonical tool identifier for [`ImpactTool`].
pub const IMPACT_TOOL_ID: &str = "impact";

/// Hard upper bound on dependency declarations traversed by `slice`.
const MAX_SLICE_DEPENDENCIES: usize = 256;

/// Hard upper bound on caller reference lines inspected by `slice` and `impact`.
const MAX_REFERENCE_HITS: usize = 256;

/// Hard upper bound on explicit inspect ranges accepted by one slice request.
const MAX_SLICE_RANGES: usize = 32;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SliceInput {
    target: String,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    line: Option<usize>,
    #[serde(default)]
    depth: Option<usize>,
    #[serde(default)]
    budget: Option<usize>,
    #[serde(default)]
    include: Option<Vec<String>>,
    #[serde(default)]
    inspect: Option<bool>,
    #[serde(default)]
    ranges: Option<Vec<String>>,
    #[serde(default)]
    callers: Option<Vec<String>>,
    #[serde(default)]
    root_handle: Option<String>,
}

/// Read-only symbol/file slicer (`slice`) returning editable numbered source excerpts alongside
/// transitive dependencies and caller evidence within a token budget.
#[derive(Debug, Clone)]
pub struct SliceTool {
    default_root_handle: String,
    limits: InsightLimits,
}

impl SliceTool {
    /// Construct a [`SliceTool`] scoped to `default_root_handle` and clamped `limits`.
    pub fn new(default_root_handle: impl Into<String>, limits: InsightLimits) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            limits: limits.clamped(),
        }
    }
}

#[async_trait]
impl Tool for SliceTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).ok();
        ToolDescriptor {
            tool_id: SLICE_TOOL_ID.to_owned(),
            description: "Read a target symbol or file with its bounded dependency declarations and caller evidence.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "target": { "type": "string", "description": "Symbol name or workspace-relative file path." },
                    "file": { "type": "string", "description": "Optional defining file for disambiguating a symbol." },
                    "line": { "type": "integer", "minimum": 1, "description": "Optional 1-based declaration line." },
                    "depth": { "type": "integer", "minimum": 0, "maximum": 4, "description": "Dependency hop depth (default 1)." },
                    "budget": { "type": "integer", "minimum": 64, "maximum": 16000, "description": "Token budget (default 3000)." },
                    "include": {
                        "type": "array",
                        "items": { "type": "string", "enum": ["types", "constants", "dependencies", "callers"] }
                    },
                    "inspect": { "type": "boolean" },
                    "ranges": { "type": "array", "maxItems": MAX_SLICE_RANGES, "items": { "type": "string" } },
                    "callers": { "type": "array", "items": { "type": "string" } },
                    "root_handle": { "type": "string" }
                },
                "required": ["target"]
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
        let input: SliceInput =
            serde_json::from_value(invocation.arguments_json.clone()).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid slice arguments: {error}"))
            })?;
        let inspect = input.inspect.unwrap_or(false);
        if !inspect && (input.ranges.is_some() || input.callers.is_some()) {
            return Err(SdkError::InvalidArgument(
                "`ranges` and `callers` require `inspect: true`".to_owned(),
            ));
        }
        if input
            .ranges
            .as_ref()
            .is_some_and(|ranges| ranges.len() > MAX_SLICE_RANGES)
        {
            return Err(SdkError::InvalidArgument(format!(
                "`ranges` accepts at most {MAX_SLICE_RANGES} entries"
            )));
        }

        let budget = input.budget.unwrap_or(3_000).clamp(64, 16_000);
        let depth = input.depth.unwrap_or(1).min(4);
        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;
        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let snapshot = reader
            .load_snapshot(&RelativeResourcePath::root(), false, true)
            .await?;
        let graph = SourceGraph::from_snapshot(&snapshot);
        let target = graph.resolve_target(&input.target, input.file.as_deref(), input.line)?;

        let categories: BTreeSet<String> = input.include.map_or_else(
            || {
                ["types", "constants", "dependencies", "callers"]
                    .into_iter()
                    .map(ToOwned::to_owned)
                    .collect()
            },
            |items| items.into_iter().collect(),
        );

        let mut rows = Vec::new();
        let mut gaps = graph.gaps.clone();
        let mut retained_excerpt_bytes = 0usize;
        let excerpt_byte_cap = self.limits.max_output_bytes.min(budget.saturating_mul(8));

        // Target excerpt
        if let Some(file) = graph.files.get(&target.file) {
            let short_tag = file
                .digest
                .split_at_checked(8)
                .map_or("00000000", |(head, _)| head);
            rows.push(format!("[{}#{}]", file.path, short_tag));
            append_numbered_excerpt(
                &mut rows,
                &file.text,
                target.start_line,
                target.end_line,
                None,
            );
        }

        // Optional explicit inspect ranges (`path:start-end`)
        if let Some(ranges) = &input.ranges {
            for spec in ranges {
                let Some((rel_raw, span_raw)) = spec.rsplit_once(':') else {
                    return Err(SdkError::InvalidArgument(format!(
                        "invalid range `{spec}`; expected path:start-end"
                    )));
                };
                let Some((start_str, end_str)) = span_raw.split_once('-') else {
                    return Err(SdkError::InvalidArgument(format!(
                        "invalid range `{spec}`; expected path:start-end"
                    )));
                };
                let start_line: usize = start_str.parse().map_err(|_| {
                    SdkError::InvalidArgument(format!("invalid start line in `{spec}`"))
                })?;
                let end_line: usize = end_str.parse().map_err(|_| {
                    SdkError::InvalidArgument(format!("invalid end line in `{spec}`"))
                })?;
                let Some(file) = graph.files.get(rel_raw) else {
                    return Err(SdkError::NotFound(format!(
                        "range file `{rel_raw}` not found in indexed workspace"
                    )));
                };
                if start_line == 0 || end_line < start_line {
                    return Err(SdkError::InvalidArgument(format!(
                        "invalid range bounds in `{spec}`"
                    )));
                }
                let heading = format!("range {rel_raw}:{start_line}-{end_line}");
                let heading_bytes = heading.len().saturating_add(1);
                if retained_excerpt_bytes.saturating_add(heading_bytes) > excerpt_byte_cap {
                    gaps.push("explicit range excerpt byte budget reached".to_owned());
                    break;
                }
                retained_excerpt_bytes = retained_excerpt_bytes.saturating_add(heading_bytes);
                rows.push(heading);
                if append_numbered_excerpt_bounded(
                    &mut rows,
                    &file.text,
                    start_line,
                    end_line,
                    &mut retained_excerpt_bytes,
                    excerpt_byte_cap,
                ) {
                    gaps.push("explicit range excerpt byte budget reached".to_owned());
                    break;
                }
            }
        }

        // Transitive dependency collection up to `depth`
        let deps = collect_bounded_dependencies(&graph, &target, depth, &categories, &mut gaps);
        for dep in &deps {
            if let Some(file) = graph.files.get(&dep.file) {
                rows.push(format!(
                    "{} {} ({}:{}-{})",
                    dep.kind.as_str(),
                    dep.name,
                    dep.file,
                    dep.start_line,
                    dep.end_line
                ));
                let stop = if dep.kind == SymbolKind::Function {
                    dep.signature_end_line
                } else {
                    dep.end_line
                };
                append_numbered_excerpt(&mut rows, &file.text, dep.start_line, stop, None);
            }
        }

        // Caller evidence
        let mut caller_count = 0usize;
        if categories.contains("callers") && !target.name.is_empty() {
            let restrict: Option<BTreeSet<String>> = input
                .callers
                .as_ref()
                .map(|list| list.iter().cloned().collect());
            if restrict.as_ref().is_none_or(|set| !set.is_empty()) {
                let refs = graph.find_references(&target, restrict.as_ref(), MAX_REFERENCE_HITS);
                caller_count = refs.len();
                for (ref_file, ref_line, snippet) in refs {
                    rows.push(format!(
                        "caller? {ref_file}:{ref_line} {}",
                        truncate_utf8_bytes(&snippet, 160)
                    ));
                }
            }
        }

        if !gaps.is_empty() {
            rows.push(format!("gaps: {}", gaps.join("; ")));
        }

        let packed = sanitize_output_text(&fit_budget_rows(&rows, budget));
        let capped = truncate_utf8_bytes(&packed, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "target": target,
                "dependencies_count": deps.len(),
                "callers_count": caller_count,
                "revision": graph.revision,
                "gaps": gaps,
            })),
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImpactInput {
    target: String,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    line: Option<usize>,
    #[serde(default)]
    depth: Option<usize>,
    #[serde(default)]
    budget: Option<usize>,
    #[serde(default)]
    root_handle: Option<String>,
}

/// Read-only impact analyzer (`impact`) tracing reverse import consumers, affected tests,
/// reference sites, and contract boundaries (RPC, persistence, native/FFI, wire format, public API).
#[derive(Debug, Clone)]
pub struct ImpactTool {
    default_root_handle: String,
    limits: InsightLimits,
}

impl ImpactTool {
    /// Construct an [`ImpactTool`] scoped to `default_root_handle` and clamped `limits`.
    pub fn new(default_root_handle: impl Into<String>, limits: InsightLimits) -> Self {
        Self {
            default_root_handle: default_root_handle.into(),
            limits: limits.clamped(),
        }
    }
}

#[async_trait]
impl Tool for ImpactTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).ok();
        ToolDescriptor {
            tool_id: IMPACT_TOOL_ID.to_owned(),
            description: "Trace direct and transitive consumers, affected tests, references, and contract boundaries before editing code.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "target": { "type": "string", "description": "Symbol name or workspace-relative file path." },
                    "file": { "type": "string" },
                    "line": { "type": "integer", "minimum": 1 },
                    "depth": { "type": "integer", "minimum": 0, "maximum": 8, "description": "Reverse import hops (default 3)." },
                    "budget": { "type": "integer", "minimum": 64, "maximum": 8192, "description": "Token budget (default 1200)." },
                    "root_handle": { "type": "string" }
                },
                "required": ["target"]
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
        let input: ImpactInput = serde_json::from_value(invocation.arguments_json.clone())
            .map_err(|error| {
                SdkError::InvalidArgument(format!("invalid impact arguments: {error}"))
            })?;
        let depth = input.depth.unwrap_or(3).min(8);
        let budget = input.budget.unwrap_or(1_200).clamp(64, 8_192);
        let root_handle =
            resolve_root_handle(input.root_handle.as_deref(), &self.default_root_handle)?;

        let reader = BrokeredWorkspaceReader::new(&invocation, &ctx, &root_handle, &self.limits);
        let snapshot = reader
            .load_snapshot(&RelativeResourcePath::root(), false, true)
            .await?;
        let graph = SourceGraph::from_snapshot(&snapshot);
        let decl = graph.resolve_target(&input.target, input.file.as_deref(), input.line)?;
        let distances = graph.affected(std::slice::from_ref(&decl.file), depth);

        let refs = graph.find_references(&decl, None, MAX_REFERENCE_HITS);
        let mut refs_in_scope: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
        let mut outside_scope_refs = 0usize;
        for (ref_file, ref_line, snippet) in refs {
            if distances.contains_key(&ref_file) {
                refs_in_scope
                    .entry(ref_file)
                    .or_default()
                    .push((ref_line, snippet));
            } else {
                outside_scope_refs = outside_scope_refs.saturating_add(1);
            }
        }

        let mut direct_consumers = 0usize;
        let mut transitive_consumers = 0usize;
        let mut affected_tests = 0usize;
        let mut deeper_omitted = false;
        for (path, &hop) in &distances {
            if hop == 1 {
                direct_consumers = direct_consumers.saturating_add(1);
            } else if hop > 1 {
                transitive_consumers = transitive_consumers.saturating_add(1);
            }
            if graph.files.get(path).is_some_and(|file| file.is_test) {
                affected_tests = affected_tests.saturating_add(1);
            }
            if hop == depth
                && graph
                    .consumers
                    .get(path)
                    .is_some_and(|next| next.iter().any(|item| !distances.contains_key(item)))
            {
                deeper_omitted = true;
            }
        }

        let mut gaps = graph.gaps.clone();
        if outside_scope_refs > 0 {
            gaps.push(format!(
                "{outside_scope_refs} reference(s) outside static import scope"
            ));
        }
        if deeper_omitted {
            gaps.push("deeper consumers exist beyond requested depth".to_owned());
        }

        let mut rows = Vec::new();
        let ref_count: usize = refs_in_scope.values().map(Vec::len).sum();
        let label = if decl.name.is_empty() {
            decl.file.clone()
        } else {
            format!("{} ({})", decl.name, decl.file)
        };
        rows.push(format!(
            "{label}: {ref_count} reference(s); {direct_consumers} direct, {transitive_consumers} transitive consumers; affected tests: {affected_tests} (depth {depth})"
        ));
        rows.push(
            "Consumers, tests, and boundaries inferred statically; dynamic uses may be missing."
                .to_owned(),
        );
        for gap in &gaps {
            rows.push(format!("Partial: {gap}"));
        }

        let mut ordered: Vec<(&String, usize)> =
            distances.iter().map(|(path, &hop)| (path, hop)).collect();
        ordered.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(right.0)));

        let mut detected_boundaries = BTreeSet::new();
        for (path, hop) in ordered {
            let Some(file) = graph.files.get(path) else {
                continue;
            };
            let role = match hop {
                0 => "target".to_owned(),
                1 => "direct".to_owned(),
                other => format!("transitive {other}"),
            };
            let test_tag = if file.is_test { " test" } else { "" };
            let boundaries = detect_contract_boundaries(&file.path, &file.text, file.is_test);
            for boundary in &boundaries {
                detected_boundaries.insert((*boundary).to_owned());
            }
            let boundary_suffix = if boundaries.is_empty() {
                String::new()
            } else {
                format!(" [{}]", boundaries.join(", "))
            };
            rows.push(format!("{role}{test_tag} {path}{boundary_suffix}"));
            if let Some(file_refs) = refs_in_scope.get(path) {
                for (ref_line, snippet) in file_refs.iter().take(6) {
                    rows.push(format!(
                        "  :{ref_line} [ref] {}",
                        truncate_utf8_bytes(snippet, 140)
                    ));
                }
            }
        }

        let packed = sanitize_output_text(&fit_budget_rows(&rows, budget));
        let capped = truncate_utf8_bytes(&packed, self.limits.max_output_bytes).to_owned();
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text: capped }],
            details_json: sanitize_json_value(json!({
                "target": decl,
                "direct_consumers": direct_consumers,
                "transitive_consumers": transitive_consumers,
                "affected_tests": affected_tests,
                "references_in_scope": ref_count,
                "boundaries": detected_boundaries.into_iter().collect::<Vec<_>>(),
                "revision": graph.revision,
                "gaps": gaps,
            })),
            is_error: false,
            artifacts: Vec::new(),
        })
    }
}

fn collect_bounded_dependencies(
    graph: &SourceGraph,
    target: &SymbolDeclaration,
    depth: usize,
    categories: &BTreeSet<String>,
    gaps: &mut Vec<String>,
) -> Vec<SymbolDeclaration> {
    if depth == 0
        || (!categories.contains("types")
            && !categories.contains("constants")
            && !categories.contains("dependencies"))
    {
        return Vec::new();
    }
    let mut seen = BTreeSet::new();
    seen.insert((target.file.clone(), target.start_line, target.name.clone()));
    let mut selected = Vec::new();
    let mut frontier = vec![target.clone()];

    for _hop in 0..depth {
        if frontier.is_empty() {
            break;
        }
        let mut next = Vec::new();
        for source in &frontier {
            for dep in graph.symbol_dependencies(source) {
                let key = (dep.file.clone(), dep.start_line, dep.name.clone());
                if !seen.insert(key) {
                    continue;
                }
                if seen.len() > MAX_SLICE_DEPENDENCIES {
                    gaps.push(format!(
                        "dependency traversal capped at {MAX_SLICE_DEPENDENCIES}"
                    ));
                    return selected;
                }
                let category = match dep.kind {
                    SymbolKind::Type => "types",
                    SymbolKind::Constant => "constants",
                    SymbolKind::Function | SymbolKind::File => "dependencies",
                };
                if categories.contains(category) {
                    selected.push(dep.clone());
                }
                next.push(dep);
            }
        }
        frontier = next;
    }
    selected
}

fn append_numbered_excerpt(
    rows: &mut Vec<String>,
    text: &str,
    start_line: usize,
    end_line: usize,
    max_lines: Option<usize>,
) {
    let mut emitted = 0usize;
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx.saturating_add(1);
        if line_no < start_line || line_no > end_line {
            continue;
        }
        rows.push(format!("{line_no}: {line}"));
        emitted = emitted.saturating_add(1);
        if let Some(limit) = max_lines {
            if emitted >= limit {
                break;
            }
        }
    }
}

fn append_numbered_excerpt_bounded(
    rows: &mut Vec<String>,
    text: &str,
    start_line: usize,
    end_line: usize,
    retained_bytes: &mut usize,
    byte_cap: usize,
) -> bool {
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx.saturating_add(1);
        if line_no < start_line || line_no > end_line {
            continue;
        }
        let projected = line_no
            .to_string()
            .len()
            .saturating_add(2)
            .saturating_add(line.len())
            .saturating_add(1);
        if retained_bytes.saturating_add(projected) > byte_cap {
            return true;
        }
        *retained_bytes = retained_bytes.saturating_add(projected);
        rows.push(format!("{line_no}: {line}"));
    }
    false
}

fn detect_contract_boundaries(path: &str, text: &str, is_test: bool) -> Vec<&'static str> {
    if is_test {
        return Vec::new();
    }
    let combined = format!("{path}\n{text}").to_ascii_lowercase();
    let mut tags = Vec::new();
    if combined.contains("rpc") || combined.contains("grpc") || combined.contains("ipc") {
        tags.push("RPC");
    }
    if combined.contains("sqlite")
        || combined.contains("persistence")
        || combined.contains("migration")
    {
        tags.push("persistence");
    }
    if combined.contains("ffi") || combined.contains("wasm") || combined.contains("dlopen") {
        tags.push("native");
    }
    if combined.contains("protobuf") || combined.contains("serde") || combined.contains("schema") {
        tags.push("wire format");
    }
    if text.lines().any(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with("pub ") || trimmed.starts_with("export ")
    }) {
        tags.push("public API");
    }
    tags
}

#[cfg(test)]
mod slice_regression_tests {
    use super::*;

    #[test]
    fn slice_repeated_ranges_are_bounded_before_row_allocation() {
        let text = "0123456789abcdef\n".repeat(1_000);
        let mut rows = Vec::new();
        let mut retained = 0usize;
        let truncated = append_numbered_excerpt_bounded(
            &mut rows,
            &text,
            1,
            usize::MAX,
            &mut retained,
            256,
        );
        assert!(truncated);
        assert!(retained <= 256);
        assert!(rows.len() < 1_000);
    }
}
