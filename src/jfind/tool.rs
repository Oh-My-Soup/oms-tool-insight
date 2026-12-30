//! [`JfindTool`] implementing [`oms_sdk::Tool`] for judge-guided semantic code search with
//! fail-closed `FsRead` enforcement, bounded passage verification, and lexical fallback.

use std::{collections::BTreeMap, sync::Arc};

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
        DEFAULT_ROOT_HANDLE, fs_read_capability, network_connect_capability,
        require_network_connect, require_non_empty_grants, require_secret_use, resolve_root_handle,
        secret_use_capability, workspace_read_footprint,
    },
    error::{InsightError, sanitize_json_value, sanitize_output_text, truncate_utf8_bytes},
    jfind::{
        judge::{JudgeFilenameCandidate, JudgeSketchCard, LexicalFallbackJudge, PassageJudgePort},
        lexical::{HeatRange, LexicalPriorRanker, Passage},
    },
    limits::{
        HARD_MAX_JFIND_FILES_READ, HARD_MAX_VERIFIED_PASSAGES, InsightLimits, MAX_PASSAGE_BYTES,
        MAX_PASSAGES_PER_FILE, MAX_SKETCH_BYTES,
    },
    workspace_fs::BrokeredWorkspaceReader,
};

/// Canonical tool identifier advertised by [`JfindTool`].
pub const JFIND_TOOL_ID: &str = "jfind";

/// Default verified-passage probability threshold above which a file counts as a hit.
const DEFAULT_HIT_THRESHOLD: f64 = 0.2;

/// Minimum sketch score required to advance a passage to full verification.
const SKETCH_ROUTING_CUTOFF: f64 = 0.45;

/// Maximum top lexically ranked files submitted to filename judgment.
const MAX_FILENAME_CANDIDATES: usize = 128;

/// Maximum unranked literal fallback rows returned when the judge is unavailable.
const MAX_LEXICAL_FALLBACK_ROWS: usize = 20;

/// Maximum verified heat ranges displayed per hit file in rendered text.
const DISPLAYED_RANGES_PER_HIT: usize = 3;

/// Coverage status of a `jfind` cascade execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JfindCoverage {
    /// All scheduled judge stages answered without failures.
    Complete,
    /// At least one judge batch failed or hit a resource cap; unjudged files may still match.
    Partial,
    /// Every judge request failed; `lexical_fallback` surfaces literal matches instead.
    Unavailable,
}

/// One semantically verified file hit returned in [`JfindResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JfindHit {
    /// Workspace-relative file path.
    pub rel_path: String,
    /// Optional filename-stage relevance score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name_score: Option<f64>,
    /// Maximum verified passage probability across this file.
    pub content_score: f64,
    /// Merged positive line ranges ordered strongest first.
    pub ranges: Vec<HeatRange>,
    /// Total source lines judged in this file.
    pub lines_seen: usize,
    /// `true` if only a subset of passages in the file were verified.
    pub truncated: bool,
}

/// Literal keyword match surfaced when semantic judgment is unavailable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LexicalFallbackMatch {
    /// Workspace-relative file path.
    pub rel_path: String,
    /// 1-based line number.
    pub line: usize,
    /// Clipped single-line source preview.
    pub snippet: String,
}

/// Accounting metrics for a [`JfindResult`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JfindStats {
    /// Eligible workspace files discovered.
    pub files_listed: usize,
    /// Filenames scored by the judge.
    pub filenames_judged: usize,
    /// Files read and split into passages.
    pub files_read: usize,
    /// Distinct files with at least one verified passage.
    pub files_verified: usize,
    /// Sketch cards scored during routing.
    pub sketches_scored: usize,
    /// Complete passages verified during final scoring.
    pub passages_verified: usize,
    /// Passages pruned before verification.
    pub passages_pruned: usize,
    /// Judge batch requests issued.
    pub judge_requests: usize,
    /// Judge batch requests that returned an error.
    pub judge_failures: usize,
    /// Total judge input tokens reported.
    pub input_tokens: u64,
    /// Total judge output tokens reported.
    pub output_tokens: u64,
    /// Non-fatal failure messages (capped and scrubbed).
    pub failure_messages: Vec<String>,
}

/// Structured output returned by [`JfindTool`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JfindResult {
    /// Caller's natural-language behavioral query.
    pub query: String,
    /// Extracted and stemmed keywords used for the lexical prior.
    pub keywords: Vec<String>,
    /// Verified probability threshold applied to hits.
    pub threshold: f64,
    /// Semantically verified file hits ordered strongest first.
    pub hits: Vec<JfindHit>,
    /// Literal keyword matches surfaced when semantic judgment was unavailable.
    pub lexical_fallback: Vec<LexicalFallbackMatch>,
    /// Coverage classification.
    pub coverage: JfindCoverage,
    /// Execution metrics and bounded diagnostics.
    pub stats: JfindStats,
    /// Non-fatal workspace indexing gaps.
    pub gaps: Vec<String>,
}

/// Configuration for [`JfindTool`].
#[derive(Debug, Clone)]
pub struct JfindConfig {
    /// Default workspace root handle when omitted by callers.
    pub default_root_handle: String,
    /// Clamped resource caps (`max_files`, `max_file_bytes`, `max_verified_passages`).
    pub limits: InsightLimits,
    /// Verified passage hit probability threshold in `(0.0, 1.0]`.
    pub hit_threshold: f64,
    /// Sketch routing cutoff in `[0.0, 1.0]`.
    pub sketch_cutoff: f64,
}

impl Default for JfindConfig {
    fn default() -> Self {
        Self {
            default_root_handle: DEFAULT_ROOT_HANDLE.to_owned(),
            limits: InsightLimits::default(),
            hit_threshold: DEFAULT_HIT_THRESHOLD,
            sketch_cutoff: SKETCH_ROUTING_CUTOFF,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JfindInput {
    query: String,
    #[serde(default)]
    grep_keywords: Vec<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    root_handle: Option<String>,
    #[serde(default)]
    threshold: Option<f64>,
}

/// Read-only semantic judge-guided workspace search tool (`oms_sdk::Tool`).
pub struct JfindTool {
    config: JfindConfig,
    judge: Arc<dyn PassageJudgePort>,
}

impl JfindTool {
    /// Construct a [`JfindTool`] using the deterministic offline [`LexicalFallbackJudge`].
    pub fn with_lexical_fallback(config: JfindConfig) -> Self {
        Self::new(config, Arc::new(LexicalFallbackJudge))
    }

    /// Construct a [`JfindTool`] backed by a custom [`PassageJudgePort`].
    pub fn new(config: JfindConfig, judge: Arc<dyn PassageJudgePort>) -> Self {
        Self { config, judge }
    }

    /// Execute the 3-stage semantic search cascade and return the structured [`JfindResult`].
    pub async fn search(
        &self,
        invocation: &ToolInvocation,
        ctx: &ToolExecutionContext,
    ) -> Result<JfindResult, SdkError> {
        require_non_empty_grants(invocation)?;
        if let Some(egress) = self.judge.egress_authority() {
            require_network_connect(
                invocation,
                &egress.origin,
                egress.protocol,
                &egress.redirect_policy,
            )?;
            if let Some(ref secret_handle) = egress.secret_handle {
                require_secret_use(
                    invocation,
                    secret_handle,
                    &egress.origin,
                    &egress.secret_operation,
                )?;
            }
        }
        if ctx.cancel.is_cancelled() {
            return Err(SdkError::Cancelled(
                "jfind cancelled before start".to_owned(),
            ));
        }

        let input: JfindInput =
            serde_json::from_value(invocation.arguments_json.clone()).map_err(|error| {
                SdkError::InvalidArgument(format!("invalid jfind arguments: {error}"))
            })?;
        let query = input.query.trim().to_owned();
        if query.is_empty() {
            return Err(SdkError::InvalidArgument(
                "jfind `query` must be a non-empty description".to_owned(),
            ));
        }

        let threshold = input
            .threshold
            .unwrap_or(self.config.hit_threshold)
            .clamp(0.01, 1.0);
        let root_handle = resolve_root_handle(
            input.root_handle.as_deref(),
            &self.config.default_root_handle,
        )?;
        let anchor = match input.path.as_deref() {
            None | Some("" | ".") => RelativeResourcePath::root(),
            Some(raw) => RelativeResourcePath::parse(raw)?,
        };

        let limits = self.config.limits.clamped();
        let reader = BrokeredWorkspaceReader::new(invocation, ctx, &root_handle, &limits);
        let snapshot = reader.load_snapshot(&anchor, false, false).await?;

        let keywords = LexicalPriorRanker::extract_keywords(&query, &input.grep_keywords);
        let (idf_weights, ranked) = LexicalPriorRanker::rank_files(&snapshot.files, &keywords);

        let mut stats = JfindStats {
            files_listed: snapshot.files.len(),
            ..JfindStats::default()
        };

        // Stage 1: Filename judgment over the top lexical shortlist.
        let shortlist_len = ranked.len().min(MAX_FILENAME_CANDIDATES);
        let shortlist = ranked.get(..shortlist_len).unwrap_or(&[]);
        let mut name_scores: BTreeMap<String, f64> = BTreeMap::new();

        if !shortlist.is_empty() {
            if ctx.cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "jfind cancelled before filename scoring".to_owned(),
                ));
            }
            let candidates: Vec<JudgeFilenameCandidate> = shortlist
                .iter()
                .enumerate()
                .map(|(index, item)| JudgeFilenameCandidate {
                    key: format!("e{index}"),
                    rel_path: item.rel_path.clone(),
                    byte_size: item.byte_size,
                    lexical_score: item.lexical_score,
                })
                .collect();
            stats.judge_requests = stats.judge_requests.saturating_add(1);
            match self
                .judge
                .score_filenames(&query, &candidates, ctx.cancel.clone())
                .await
            {
                Ok(scores) => {
                    stats.input_tokens =
                        stats.input_tokens.saturating_add(scores.usage.input_tokens);
                    stats.output_tokens = stats
                        .output_tokens
                        .saturating_add(scores.usage.output_tokens);
                    for candidate in &candidates {
                        if let Some(&prob) = scores.probabilities.get(&candidate.key) {
                            name_scores.insert(candidate.rel_path.clone(), prob);
                            stats.filenames_judged = stats.filenames_judged.saturating_add(1);
                        }
                    }
                }
                Err(InsightError::Cancelled { context }) => {
                    return Err(SdkError::Cancelled(context));
                }
                Err(InsightError::CapabilityDenied { reason }) => {
                    return Err(SdkError::CapabilityDenied(reason));
                }
                Err(error) => {
                    stats.judge_failures = stats.judge_failures.saturating_add(1);
                    record_failure(&mut stats.failure_messages, "filenames", &error.to_string());
                }
            }
        }

        // Select up to HARD_MAX_JFIND_FILES_READ files: keep top 2 lexical leaders unconditionally,
        // then rank remaining candidates by filename score and lexical score.
        let mut selected_paths: Vec<String> = shortlist
            .iter()
            .take(2.min(HARD_MAX_JFIND_FILES_READ))
            .map(|item| item.rel_path.clone())
            .collect();
        let mut rest: Vec<&crate::jfind::lexical::RankedFile> = shortlist.iter().collect();
        rest.sort_by(|left, right| {
            let left_name = name_scores.get(&left.rel_path).copied().unwrap_or(0.0);
            let right_name = name_scores.get(&right.rel_path).copied().unwrap_or(0.0);
            right_name
                .total_cmp(&left_name)
                .then_with(|| right.lexical_score.total_cmp(&left.lexical_score))
                .then_with(|| left.rel_path.cmp(&right.rel_path))
        });
        for candidate in rest {
            if selected_paths.len() >= HARD_MAX_JFIND_FILES_READ {
                break;
            }
            if !selected_paths.contains(&candidate.rel_path) {
                selected_paths.push(candidate.rel_path.clone());
            }
        }

        // Build byte-bounded passage windows for each selected file.
        let mut file_passages: Vec<(String, usize, Vec<Passage>)> = Vec::new();
        for rel_path in &selected_paths {
            let Some(loaded) = snapshot.files.get(rel_path) else {
                continue;
            };
            let total_lines = loaded.text.lines().count();
            let all_passages = LexicalPriorRanker::build_passages(
                &loaded.text,
                MAX_PASSAGE_BYTES,
                &keywords,
                &idf_weights,
            );
            let chosen = LexicalPriorRanker::select_passages(all_passages, MAX_PASSAGES_PER_FILE);
            if !chosen.is_empty() {
                file_passages.push((rel_path.clone(), total_lines, chosen));
            }
        }
        stats.files_read = file_passages.len();

        // Stage 2: Verbatim sketch routing across all candidate passages.
        let mut sketch_cards = Vec::new();
        let mut card_index_map: Vec<(usize, usize)> = Vec::new();
        for (file_idx, (rel_path, _total_lines, passages)) in file_passages.iter().enumerate() {
            for (passage_idx, passage) in passages.iter().enumerate() {
                let key = format!("s{file_idx}_{passage_idx}");
                let sketch_text = LexicalPriorRanker::build_sketch(
                    passage,
                    &keywords,
                    &idf_weights,
                    MAX_SKETCH_BYTES,
                );
                sketch_cards.push(JudgeSketchCard {
                    key,
                    rel_path: rel_path.clone(),
                    sketch: sketch_text,
                    lexical_score: passage.lexical_score,
                });
                card_index_map.push((file_idx, passage_idx));
            }
        }

        let mut sketch_scores: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        if !sketch_cards.is_empty() {
            if ctx.cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "jfind cancelled before sketch scoring".to_owned(),
                ));
            }
            stats.sketches_scored = sketch_cards.len();
            stats.judge_requests = stats.judge_requests.saturating_add(1);
            match self
                .judge
                .score_sketches(&query, &sketch_cards, ctx.cancel.clone())
                .await
            {
                Ok(scores) => {
                    stats.input_tokens =
                        stats.input_tokens.saturating_add(scores.usage.input_tokens);
                    stats.output_tokens = stats
                        .output_tokens
                        .saturating_add(scores.usage.output_tokens);
                    for (card, &(file_idx, passage_idx)) in
                        sketch_cards.iter().zip(card_index_map.iter())
                    {
                        let prob = scores
                            .probabilities
                            .get(&card.key)
                            .copied()
                            .unwrap_or(self.config.sketch_cutoff);
                        sketch_scores.insert((file_idx, passage_idx), prob);
                    }
                }
                Err(InsightError::Cancelled { context }) => {
                    return Err(SdkError::Cancelled(context));
                }
                Err(InsightError::CapabilityDenied { reason }) => {
                    return Err(SdkError::CapabilityDenied(reason));
                }
                Err(error) => {
                    stats.judge_failures = stats.judge_failures.saturating_add(1);
                    record_failure(&mut stats.failure_messages, "sketches", &error.to_string());
                    for &(file_idx, passage_idx) in &card_index_map {
                        sketch_scores.insert((file_idx, passage_idx), self.config.sketch_cutoff);
                    }
                }
            }
        }

        // Select top surviving passages up to the hard passage verification cap.
        let mut ranked_passages: Vec<(usize, usize, f64, f64)> = card_index_map
            .iter()
            .filter_map(|&(file_idx, passage_idx)| {
                let sketch_prob = sketch_scores
                    .get(&(file_idx, passage_idx))
                    .copied()
                    .unwrap_or(0.0);
                let lex_score = file_passages
                    .get(file_idx)
                    .and_then(|(_, _, list)| list.get(passage_idx))
                    .map_or(0.0, |passage| passage.lexical_score);
                (sketch_prob >= self.config.sketch_cutoff || lex_score > 0.0).then_some((
                    file_idx,
                    passage_idx,
                    sketch_prob,
                    lex_score,
                ))
            })
            .collect();
        ranked_passages.sort_by(|left, right| {
            right
                .2
                .total_cmp(&left.2)
                .then_with(|| right.3.total_cmp(&left.3))
                .then_with(|| left.0.cmp(&right.0))
                .then_with(|| left.1.cmp(&right.1))
        });

        let verify_cap = limits.max_verified_passages.min(HARD_MAX_VERIFIED_PASSAGES);
        let total_candidates = card_index_map.len();
        ranked_passages.truncate(verify_cap);
        stats.passages_pruned = total_candidates.saturating_sub(ranked_passages.len());

        // Group surviving passages by file for full passage verification.
        let mut per_file_verify: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (file_idx, passage_idx, _, _) in ranked_passages {
            per_file_verify
                .entry(file_idx)
                .or_default()
                .push(passage_idx);
        }

        let mut hits = Vec::new();
        for (file_idx, mut passage_indices) in per_file_verify {
            passage_indices.sort_unstable();
            let Some((rel_path, total_lines, passages)) = file_passages.get(file_idx) else {
                continue;
            };
            let batch: Vec<Passage> = passage_indices
                .iter()
                .filter_map(|&idx| passages.get(idx).cloned())
                .collect();
            if batch.is_empty() {
                continue;
            }

            if ctx.cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "jfind cancelled before passage verification".to_owned(),
                ));
            }
            stats.judge_requests = stats.judge_requests.saturating_add(1);
            match self
                .judge
                .verify_passages(&query, rel_path, &batch, ctx.cancel.clone())
                .await
            {
                Ok(scores) => {
                    stats.input_tokens =
                        stats.input_tokens.saturating_add(scores.usage.input_tokens);
                    stats.output_tokens = stats
                        .output_tokens
                        .saturating_add(scores.usage.output_tokens);
                    let mut best_score = 0.0f64;
                    let mut heat = Vec::new();
                    let mut lines_seen = 0usize;
                    let mut any_truncated = false;

                    for (slot, passage) in batch.iter().enumerate() {
                        let key = format!("p{slot}");
                        let Some(&prob) = scores.probabilities.get(&key) else {
                            continue;
                        };
                        stats.passages_verified = stats.passages_verified.saturating_add(1);
                        best_score = best_score.max(prob);
                        any_truncated |= passage.truncated;
                        let span_lines = passage
                            .end_line
                            .saturating_sub(passage.start_line)
                            .saturating_add(1);
                        lines_seen = lines_seen.saturating_add(span_lines);
                        let snippet_raw = passage
                            .plain_lines
                            .iter()
                            .find(|line| !line.trim().is_empty())
                            .map_or("", |line| line.trim());
                        let sanitized_snippet = sanitize_output_text(snippet_raw);
                        heat.push(HeatRange {
                            start_line: passage.start_line,
                            end_line: passage.end_line,
                            probability: prob,
                            snippet: truncate_utf8_bytes(&sanitized_snippet, 100).to_owned(),
                        });
                    }
                    if !heat.is_empty() {
                        stats.files_verified = stats.files_verified.saturating_add(1);
                    }
                    if best_score >= threshold {
                        hits.push(JfindHit {
                            rel_path: rel_path.clone(),
                            name_score: name_scores.get(rel_path).copied(),
                            content_score: best_score,
                            ranges: LexicalPriorRanker::merge_heat_ranges(&heat, threshold),
                            lines_seen,
                            truncated: any_truncated || lines_seen < *total_lines,
                        });
                    }
                }
                Err(InsightError::Cancelled { context }) => {
                    return Err(SdkError::Cancelled(context));
                }
                Err(InsightError::CapabilityDenied { reason }) => {
                    return Err(SdkError::CapabilityDenied(reason));
                }
                Err(error) => {
                    stats.judge_failures = stats.judge_failures.saturating_add(1);
                    record_failure(
                        &mut stats.failure_messages,
                        "verification",
                        &error.to_string(),
                    );
                }
            }
        }

        hits.sort_by(|left, right| {
            right
                .content_score
                .total_cmp(&left.content_score)
                .then_with(|| left.rel_path.cmp(&right.rel_path))
        });

        let coverage = if stats.judge_failures > 0 && stats.judge_failures >= stats.judge_requests {
            JfindCoverage::Unavailable
        } else if stats.judge_failures > 0 || !snapshot.gaps.is_empty() {
            JfindCoverage::Partial
        } else {
            JfindCoverage::Complete
        };

        let lexical_fallback = if coverage == JfindCoverage::Unavailable {
            collect_lexical_fallback(&file_passages, &keywords)
        } else {
            Vec::new()
        };

        let sanitized_gaps = snapshot
            .gaps
            .into_iter()
            .map(|gap| sanitize_output_text(&gap))
            .collect();

        Ok(JfindResult {
            query: sanitize_output_text(&query),
            keywords,
            threshold,
            hits,
            lexical_fallback,
            coverage,
            stats,
            gaps: sanitized_gaps,
        })
    }
}

#[async_trait]
impl Tool for JfindTool {
    fn descriptor(&self) -> ToolDescriptor {
        let max_file_u64 = u64::try_from(self.config.limits.clamped().max_file_bytes).ok();
        let mut required_capabilities =
            fs_read_capability(&self.config.default_root_handle, true, max_file_u64);
        let egress = self.judge.egress_authority();
        let (approval_severity, speculation_class) = if let Some(egress_auth) = egress {
            required_capabilities.push(network_connect_capability(&egress_auth.origin));
            if let Some(secret_handle) = egress_auth.secret_handle {
                required_capabilities.push(secret_use_capability(
                    secret_handle,
                    &egress_auth.origin,
                    &egress_auth.secret_operation,
                ));
            }
            (ApprovalSeverity::High, SpeculationClass::None)
        } else {
            (ApprovalSeverity::Low, SpeculationClass::SnapshotRead)
        };
        ToolDescriptor {
            tool_id: JFIND_TOOL_ID.to_owned(),
            description: "Semantic judge-guided code search with lexical prior ranking and byte-bounded verbatim passage verification.".to_owned(),
            input_schema_json: json!({
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural-language description of the target behavior."
                    },
                    "grep_keywords": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional literal keywords to reinforce the lexical prior."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional workspace-relative subdirectory scope."
                    },
                    "root_handle": {
                        "type": "string",
                        "description": "Optional workspace root handle (defaults to workspace-root)."
                    },
                    "threshold": {
                        "type": "number",
                        "minimum": 0.01,
                        "maximum": 1.0,
                        "description": "Optional minimum hit probability threshold."
                    }
                },
                "required": ["query"]
            }),
            scheduling_class: SchedulingClass::Read,
            conflict_footprint: workspace_read_footprint(&self.config.default_root_handle),
            approval_severity,
            speculation_class,
            mount_mode: MountMode::TopLevel,
            required_capabilities,
        }
    }

    async fn execute(
        &self,
        invocation: ToolInvocation,
        ctx: ToolExecutionContext,
    ) -> Result<ToolOutput, SdkError> {
        let result = self.search(&invocation, &ctx).await?;
        let text = render_jfind_report(&result, self.config.limits.clamped().max_output_bytes);
        let details_json = sanitize_json_value(serde_json::to_value(&result).map_err(|error| {
            SdkError::Internal(format!("failed to serialize jfind result: {error}"))
        })?);
        Ok(ToolOutput {
            content_blocks: vec![ContentBlock::Text { text }],
            details_json,
            is_error: result.coverage == JfindCoverage::Unavailable,
            artifacts: Vec::new(),
        })
    }
}

fn collect_lexical_fallback(
    file_passages: &[(String, usize, Vec<Passage>)],
    keywords: &[String],
) -> Vec<LexicalFallbackMatch> {
    if keywords.is_empty() {
        return Vec::new();
    }
    let mut per_file: Vec<Vec<LexicalFallbackMatch>> = Vec::new();
    for (rel_path, _total_lines, passages) in file_passages {
        let mut rows = Vec::new();
        for passage in passages {
            if passage.lexical_score <= 0.0 || rows.len() >= MAX_LEXICAL_FALLBACK_ROWS {
                continue;
            }
            for (offset, raw_line) in passage.plain_lines.iter().enumerate() {
                if rows.len() >= MAX_LEXICAL_FALLBACK_ROWS {
                    break;
                }
                let lower = raw_line.to_ascii_lowercase();
                if keywords
                    .iter()
                    .any(|keyword| lower.contains(keyword.as_str()))
                {
                    let sanitized_snippet = sanitize_output_text(raw_line.trim());
                    rows.push(LexicalFallbackMatch {
                        rel_path: rel_path.clone(),
                        line: passage.start_line.saturating_add(offset),
                        snippet: truncate_utf8_bytes(&sanitized_snippet, 160).to_owned(),
                    });
                }
            }
        }
        if !rows.is_empty() {
            per_file.push(rows);
        }
    }

    let mut out = Vec::new();
    let mut round = 0usize;
    while out.len() < MAX_LEXICAL_FALLBACK_ROWS {
        let mut added = false;
        for rows in &per_file {
            if out.len() >= MAX_LEXICAL_FALLBACK_ROWS {
                break;
            }
            if let Some(item) = rows.get(round) {
                out.push(item.clone());
                added = true;
            }
        }
        if !added {
            break;
        }
        round = round.saturating_add(1);
    }
    out
}

fn record_failure(messages: &mut Vec<String>, stage: &str, detail: &str) {
    if messages.len() >= 5 {
        return;
    }
    let entry = format!("{stage}: {}", sanitize_output_text(detail));
    if !messages.contains(&entry) {
        messages.push(entry);
    }
}

fn render_jfind_report(result: &JfindResult, max_bytes: usize) -> String {
    let mut lines = Vec::new();
    match result.coverage {
        JfindCoverage::Unavailable => {
            lines.push(format!(
                "jfind unavailable for \"{}\": all {} judge request(s) failed; surfacing literal fallback.",
                result.query, result.stats.judge_requests
            ));
        }
        JfindCoverage::Partial | JfindCoverage::Complete => {
            if result.hits.is_empty() {
                lines.push(format!(
                    "no hits for \"{}\" (threshold {:.2})",
                    result.query, result.threshold
                ));
            } else {
                lines.push(format!(
                    "{} hit(s) for \"{}\" (threshold {:.2}), strongest first",
                    result.hits.len(),
                    result.query,
                    result.threshold
                ));
            }
        }
    }

    for hit in &result.hits {
        lines.push(format!(
            "{}  {:.2}  {} lines judged{}",
            hit.rel_path,
            hit.content_score,
            hit.lines_seen,
            if hit.truncated { " (partial)" } else { "" }
        ));
        for range in LexicalPriorRanker::top_heat_ranges(&hit.ranges, DISPLAYED_RANGES_PER_HIT) {
            let span = if range.start_line == range.end_line {
                format!("{}", range.start_line)
            } else {
                format!("{}-{}", range.start_line, range.end_line)
            };
            lines.push(format!(
                "  {}:{}  {:.2}  {}",
                hit.rel_path, span, range.probability, range.snippet
            ));
        }
    }

    if !result.lexical_fallback.is_empty() {
        lines.push("unranked literal keyword matches:".to_owned());
        for item in &result.lexical_fallback {
            lines.push(format!(
                "  {}:{}  {}",
                item.rel_path, item.line, item.snippet
            ));
        }
    }

    lines.push(format!(
        "listed {} | judged {} filenames | read {} files | verified {} passages | pruned {}",
        result.stats.files_listed,
        result.stats.filenames_judged,
        result.stats.files_read,
        result.stats.passages_verified,
        result.stats.passages_pruned
    ));

    let joined = sanitize_output_text(&lines.join("\n"));
    truncate_utf8_bytes(&joined, max_bytes).to_owned()
}
