//! Severity-weighted, strictly file-disjoint diagnostic partitioner for parallel `cleanse`
//! workers.
//!
//! Guarantees that no two concurrent workers ever receive diagnostics belonging to the same file
//! path, avoiding write races and conflicting patches across parallel repair workers.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{
    cleanse::parser::{CleanseDiagnostic, CleanseSeverity},
    limits::HARD_MAX_CLEANSE_WORKERS,
};

/// All diagnostics belonging to a single file (or project-level `None`), kept atomic across
/// worker scheduling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIssueGroup {
    /// Workspace-relative file path (`None` for project-wide diagnostics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// Ordered diagnostics attached to this file.
    pub diagnostics: Vec<CleanseDiagnostic>,
    /// Aggregate repair burden score used to balance worker loads.
    pub weight: u64,
}

/// One balanced, file-disjoint repair workload assigned to a single worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanseAssignment {
    /// Zero-based assignment slot index.
    pub index: usize,
    /// File groups exclusively owned by this assignment.
    pub groups: Vec<FileIssueGroup>,
    /// Total weight across all assigned [`Self::groups`].
    pub weight: u64,
}

impl CleanseAssignment {
    /// Collect all non-empty file keys owned by this assignment.
    pub fn owned_file_keys(&self) -> Vec<String> {
        self.groups
            .iter()
            .map(|group| group.file.clone().unwrap_or_default())
            .collect()
    }
}

/// Compute the heuristic repair burden weight of a single diagnostic.
pub const fn diagnostic_weight(diagnostic: &CleanseDiagnostic) -> u64 {
    let base = match diagnostic.severity {
        CleanseSeverity::Error => 5,
        CleanseSeverity::Warning => 3,
        CleanseSeverity::Info => 1,
    };
    let no_line = if diagnostic.line.is_none() { 2 } else { 0 };
    let no_code = if diagnostic.code.is_none() { 1 } else { 0 };
    let no_suggestion = if diagnostic.suggestion.is_none() {
        1
    } else {
        0
    };
    base + no_line + no_code + no_suggestion
}

/// Groups diagnostics by file and balances them into strictly file-disjoint worker assignments.
#[derive(Debug, Default, Clone, Copy)]
pub struct DisjointFilePartitioner;

impl DisjointFilePartitioner {
    /// Group diagnostics by file (`None` grouped together as project-level issues), sorted by
    /// descending weight then ascending file path.
    pub fn group_by_file(diagnostics: &[CleanseDiagnostic]) -> Vec<FileIssueGroup> {
        let mut grouped: BTreeMap<String, Vec<CleanseDiagnostic>> = BTreeMap::new();
        for diag in diagnostics {
            let key = diag.file.clone().unwrap_or_default();
            grouped.entry(key).or_default().push(diag.clone());
        }
        let mut groups: Vec<FileIssueGroup> = grouped
            .into_iter()
            .map(|(file_key, mut entries)| {
                entries.sort_by(|left, right| {
                    left.line
                        .unwrap_or(0)
                        .cmp(&right.line.unwrap_or(0))
                        .then_with(|| left.column.unwrap_or(0).cmp(&right.column.unwrap_or(0)))
                        .then_with(|| left.checker.cmp(&right.checker))
                        .then_with(|| left.message.cmp(&right.message))
                });
                let weight = entries.iter().fold(0u64, |acc, item| {
                    acc.saturating_add(diagnostic_weight(item))
                });
                FileIssueGroup {
                    file: (!file_key.is_empty()).then_some(file_key),
                    diagnostics: entries,
                    weight,
                }
            })
            .collect();
        groups.sort_by(|left, right| {
            right
                .weight
                .cmp(&left.weight)
                .then_with(|| left.file.cmp(&right.file))
        });
        groups
    }

    /// Partition `diagnostics` across at most `max_workers.clamp(1, HARD_MAX_CLEANSE_WORKERS)`
    /// workers using longest-processing-time-first balancing while guaranteeing zero file overlap.
    pub fn partition(
        diagnostics: &[CleanseDiagnostic],
        max_workers: usize,
    ) -> Vec<CleanseAssignment> {
        let groups = Self::group_by_file(diagnostics);
        if groups.is_empty() {
            return Vec::new();
        }
        let worker_count = max_workers
            .clamp(1, HARD_MAX_CLEANSE_WORKERS)
            .min(groups.len());

        let mut assignments: Vec<CleanseAssignment> = (0..worker_count)
            .map(|index| CleanseAssignment {
                index,
                groups: Vec::new(),
                weight: 0,
            })
            .collect();

        for group in groups {
            if let Some(lightest) = assignments.iter_mut().min_by(|left, right| {
                left.weight
                    .cmp(&right.weight)
                    .then_with(|| left.index.cmp(&right.index))
            }) {
                lightest.weight = lightest.weight.saturating_add(group.weight);
                lightest.groups.push(group);
            }
        }

        assignments.retain(|assignment| !assignment.groups.is_empty());
        for (slot, assignment) in assignments.iter_mut().enumerate() {
            assignment.index = slot;
        }
        assignments
    }

    /// Extract one balanced streaming batch from `pending` (keyed by file key), ensuring a single
    /// idle worker takes roughly `1 / max_workers` of the queued burden rather than draining the
    /// entire backlog.
    pub fn take_streaming_batch(
        pending: &mut BTreeMap<String, Vec<CleanseDiagnostic>>,
        max_workers: usize,
    ) -> Vec<FileIssueGroup> {
        let all: Vec<CleanseDiagnostic> = pending.values().flatten().cloned().collect();
        let groups = Self::group_by_file(&all);
        if groups.is_empty() {
            return Vec::new();
        }
        let total_weight = groups
            .iter()
            .fold(0u64, |acc, group| acc.saturating_add(group.weight));
        let divisor = u64::try_from(max_workers.clamp(1, HARD_MAX_CLEANSE_WORKERS)).unwrap_or(1);
        let target_budget = total_weight.div_ceil(divisor).max(1);

        let mut batch = Vec::new();
        let mut batch_weight = 0u64;
        for group in groups {
            if !batch.is_empty() && batch_weight >= target_budget {
                break;
            }
            let key = group.file.clone().unwrap_or_default();
            pending.remove(&key);
            batch_weight = batch_weight.saturating_add(group.weight);
            batch.push(group);
        }
        batch
    }
}
