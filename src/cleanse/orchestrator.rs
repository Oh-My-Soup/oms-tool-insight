//! Bounded parallel repair orchestrator (`cleanse`) with strict file-disjoint ownership,
//! late-diagnostic follow-up steering, and post-repair verification.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use async_trait::async_trait;
use oms_sdk::CancelSignal;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, Semaphore};

use crate::{
    cleanse::{
        discovery::{CheckerDiscovery, CheckerPlan, CleanseDiagnosticReport, DiscoveryOptions},
        parser::{CleanseDiagnostic, diagnostic_key},
        partitioner::{CleanseAssignment, DisjointFilePartitioner},
    },
    error::InsightError,
    limits::{DEFAULT_MAX_CLEANSE_WORKERS, HARD_MAX_CLEANSE_WORKERS, MAX_CLEANSE_DIAGNOSTICS},
};

/// Terminal status of one `cleanse` run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanseRunStatus {
    /// Final verification pass executed every required checker cleanly with zero skipped checkers
    /// and zero remaining diagnostics.
    Clean,
    /// Diagnostics remained or a required checker failed/timed out/truncated after repairs settled.
    Stalled,
    /// One or more required project checkers were unavailable/skipped on this host.
    Unsupported,
    /// Run stopped due to cooperative cancellation.
    Cancelled,
}

/// Settled outcome returned by one repair worker invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairWorkerOutcome {
    /// Worker identifier (e.g. `"CleanseA1"`).
    pub worker_name: String,
    /// Assignment slot handled by this worker.
    pub assignment_index: usize,
    /// Files owned by this worker during its repair run.
    pub owned_files: Vec<String>,
    /// Whether the worker completed repairs cleanly.
    pub success: bool,
    /// Summary output reported by the worker.
    pub output: String,
    /// Optional scrubbed failure message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Final summary returned by [`CleanseOrchestrator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanseLoopResult {
    /// Terminal run status determined by the final verification pass.
    pub status: CleanseRunStatus,
    /// Total repair workers dispatched across the run.
    pub workers_dispatched: usize,
    /// Final verification diagnostic report.
    pub report: CleanseDiagnosticReport,
    /// Outcomes collected from every dispatched repair worker.
    pub outcomes: Vec<RepairWorkerOutcome>,
}

/// Configuration for [`CleanseOrchestrator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanseConfig {
    /// Maximum concurrent repair workers (clamped strictly to `1..=HARD_MAX_CLEANSE_WORKERS`).
    pub max_workers: usize,
    /// Maximum deduplicated diagnostics queued in one run (clamped to `MAX_CLEANSE_DIAGNOSTICS`).
    pub max_diagnostics: usize,
    /// Authorization domain identifier passed to confined checker runs.
    pub authorization_domain_id: String,
}

impl Default for CleanseConfig {
    fn default() -> Self {
        Self {
            max_workers: DEFAULT_MAX_CLEANSE_WORKERS,
            max_diagnostics: MAX_CLEANSE_DIAGNOSTICS,
            authorization_domain_id: "oms-tool-insight-cleanse".to_owned(),
        }
    }
}

impl CleanseConfig {
    /// Return effective concurrency clamped strictly to `1..=HARD_MAX_CLEANSE_WORKERS`.
    pub fn effective_max_workers(&self) -> usize {
        self.max_workers.clamp(1, HARD_MAX_CLEANSE_WORKERS)
    }

    /// Return effective diagnostic cap clamped strictly to `1..=MAX_CLEANSE_DIAGNOSTICS`.
    pub fn effective_max_diagnostics(&self) -> usize {
        self.max_diagnostics.clamp(1, MAX_CLEANSE_DIAGNOSTICS)
    }
}

/// Async port for dispatching a file-disjoint [`CleanseAssignment`] to a repair worker.
#[async_trait]
pub trait RepairWorkerPort: Send + Sync {
    /// Repair every diagnostic in `assignment`; `peers` lists concurrent peer assignments so
    /// workers stay within their own disjoint file set.
    async fn repair(
        &self,
        assignment: CleanseAssignment,
        worker_id: usize,
        peers: Vec<CleanseAssignment>,
        cancel: CancelSignal,
    ) -> Result<RepairWorkerOutcome, InsightError>;

    /// Optionally steer late diagnostics for an already-owned file into the running worker.
    /// Returning `Ok(false)` requeues those diagnostics for a fresh worker after the owner exits.
    async fn follow_up(
        &self,
        _worker_id: usize,
        _late_diagnostics: Vec<CleanseDiagnostic>,
    ) -> Result<bool, InsightError> {
        Ok(false)
    }
}

/// Bounded parallel diagnostics-and-repair orchestrator.
///
/// Guarantees:
/// - Concurrency never exceeds `max_workers.clamp(1, HARD_MAX_CLEANSE_WORKERS)` (`CS-37`).
/// - Two concurrent workers NEVER edit the same file (`DisjointFilePartitioner` + sticky ownership).
/// - A post-repair verification pass decides [`CleanseRunStatus::Clean`] without dispatching more
///   workers.
pub struct CleanseOrchestrator {
    config: CleanseConfig,
    worker_port: Arc<dyn RepairWorkerPort>,
}

impl CleanseOrchestrator {
    /// Create a [`CleanseOrchestrator`] with bounded concurrency and a [`RepairWorkerPort`].
    pub fn new(config: CleanseConfig, worker_port: Arc<dyn RepairWorkerPort>) -> Self {
        Self {
            config,
            worker_port,
        }
    }

    /// Discover checkers via `discovery`, execute an initial diagnostic pass, dispatch bounded
    /// file-disjoint repair workers, and execute a final verification pass.
    pub async fn run_with_discovery(
        &self,
        discovery: &CheckerDiscovery,
        options: &DiscoveryOptions,
        cancel: CancelSignal,
    ) -> Result<CleanseLoopResult, InsightError> {
        if cancel.is_cancelled() {
            return Ok(CleanseLoopResult {
                status: CleanseRunStatus::Cancelled,
                workers_dispatched: 0,
                report: CleanseDiagnosticReport::default(),
                outcomes: Vec::new(),
            });
        }
        let (plans, skipped, discovery_gaps) = discovery.discover_with_gaps(options)?;
        if plans.is_empty() {
            let mut report = CleanseDiagnosticReport {
                checks: Vec::new(),
                diagnostics: Vec::new(),
                skipped,
                incomplete_reasons: discovery_gaps,
            };
            report.ensure_skipped_reasons_recorded();
            return Ok(CleanseLoopResult {
                status: CleanseRunStatus::Unsupported,
                workers_dispatched: 0,
                report,
                outcomes: Vec::new(),
            });
        }
        let mut result = self.run_plans(discovery, &plans, skipped, cancel).await?;
        for gap in discovery_gaps {
            if !result.report.incomplete_reasons.contains(&gap) {
                result.report.incomplete_reasons.push(gap);
            }
        }
        if result.status == CleanseRunStatus::Clean
            && !result.report.incomplete_reasons.is_empty()
        {
            result.status = CleanseRunStatus::Stalled;
        }
        Ok(result)
    }

    /// Execute explicit checker `plans`, repair findings in parallel across disjoint files, and
    /// run a verification pass requiring every required checker (both runnable `plans` and any
    /// required `skipped` checkers) to exit zero cleanly before declaring [`CleanseRunStatus::Clean`].
    pub async fn run_plans(
        &self,
        discovery: &CheckerDiscovery,
        plans: &[CheckerPlan],
        skipped: Vec<crate::cleanse::discovery::SkippedCheck>,
        cancel: CancelSignal,
    ) -> Result<CleanseLoopResult, InsightError> {
        if cancel.is_cancelled() {
            return Ok(CleanseLoopResult {
                status: CleanseRunStatus::Cancelled,
                workers_dispatched: 0,
                report: CleanseDiagnosticReport::default(),
                outcomes: Vec::new(),
            });
        }
        if plans.is_empty() {
            let mut report = CleanseDiagnosticReport {
                checks: Vec::new(),
                diagnostics: Vec::new(),
                skipped,
                incomplete_reasons: Vec::new(),
            };
            report.ensure_skipped_reasons_recorded();
            return Ok(CleanseLoopResult {
                status: CleanseRunStatus::Unsupported,
                workers_dispatched: 0,
                report,
                outcomes: Vec::new(),
            });
        }
        let mut required_ids: Vec<String> = plans.iter().map(|plan| plan.id.clone()).collect();
        let mut skipped_required_ids = BTreeSet::new();
        for skip in &skipped {
            let req_id = skip.effective_id().to_owned();
            skipped_required_ids.insert(req_id.clone());
            if !required_ids.contains(&req_id) {
                required_ids.push(req_id);
            }
        }
        let initial_report = discovery
            .run_plans(
                plans,
                skipped.clone(),
                &self.config.authorization_domain_id,
                cancel.clone(),
            )
            .await?;
        let verify_cancel = cancel.clone();
        let domain = self.config.authorization_domain_id.clone();
        let mut result = self
            .run_from_report(initial_report, cancel, || async move {
                discovery
                    .run_plans(plans, skipped, &domain, verify_cancel)
                    .await
            })
            .await?;
        if result.status == CleanseRunStatus::Clean {
            let ran_ids: BTreeSet<&str> = result
                .report
                .checks
                .iter()
                .filter(|check| check.is_complete_clean_exit())
                .map(|check| check.id.as_str())
                .collect();
            let missing: Vec<String> = required_ids
                .into_iter()
                .filter(|req_id| !ran_ids.contains(req_id.as_str()))
                .collect();
            if !missing.is_empty() {
                let all_missing_were_skipped = missing
                    .iter()
                    .all(|req_id| skipped_required_ids.contains(req_id));
                result.report.incomplete_reasons.push(format!(
                    "required checker(s) did not complete cleanly: {}",
                    missing.join(", ")
                ));
                result.status = if all_missing_were_skipped {
                    CleanseRunStatus::Unsupported
                } else {
                    CleanseRunStatus::Stalled
                };
            }
        }
        Ok(result)
    }

    /// Orchestrate bounded file-disjoint repairs from an already-collected diagnostic report and
    /// run `verify_fn` afterward to determine final [`CleanseRunStatus`].
    pub async fn run_from_report<VerifyFn, VerifyFut>(
        &self,
        mut initial_report: CleanseDiagnosticReport,
        cancel: CancelSignal,
        verify_fn: VerifyFn,
    ) -> Result<CleanseLoopResult, InsightError>
    where
        VerifyFn: FnOnce() -> VerifyFut,
        VerifyFut: std::future::Future<Output = Result<CleanseDiagnosticReport, InsightError>>,
    {
        initial_report.ensure_skipped_reasons_recorded();
        if cancel.is_cancelled() || initial_report.any_cancelled() {
            return Ok(CleanseLoopResult {
                status: CleanseRunStatus::Cancelled,
                workers_dispatched: 0,
                report: initial_report,
                outcomes: Vec::new(),
            });
        }
        if initial_report.is_verified_clean() {
            return Ok(CleanseLoopResult {
                status: CleanseRunStatus::Clean,
                workers_dispatched: 0,
                report: initial_report,
                outcomes: Vec::new(),
            });
        }
        if initial_report.diagnostics.is_empty() {
            let status = if initial_report.is_unsupported_due_to_skips()
                || (initial_report.checks.is_empty()
                    && initial_report.incomplete_reasons.is_empty())
            {
                CleanseRunStatus::Unsupported
            } else {
                CleanseRunStatus::Stalled
            };
            return Ok(CleanseLoopResult {
                status,
                workers_dispatched: 0,
                report: initial_report,
                outcomes: Vec::new(),
            });
        }

        let max_workers = self.config.effective_max_workers();
        let max_diags = self.config.effective_max_diagnostics();
        let mut seen = BTreeSet::new();
        let mut bounded_diags = Vec::new();
        for diag in &initial_report.diagnostics {
            if bounded_diags.len() >= max_diags {
                break;
            }
            if seen.insert(diagnostic_key(diag)) {
                bounded_diags.push(diag.clone());
            }
        }

        let assignments = DisjointFilePartitioner::partition(&bounded_diags, max_workers);
        if assignments.is_empty() {
            return Ok(CleanseLoopResult {
                status: CleanseRunStatus::Stalled,
                workers_dispatched: 0,
                report: initial_report,
                outcomes: Vec::new(),
            });
        }

        let semaphore = Arc::new(Semaphore::new(max_workers));
        let active_files = Arc::new(Mutex::new(BTreeMap::<String, usize>::new()));
        let mut handles = Vec::with_capacity(assignments.len());

        for (offset, assignment) in assignments.iter().enumerate() {
            let worker_id = offset.saturating_add(1);
            let peers: Vec<CleanseAssignment> = assignments
                .iter()
                .filter(|other| other.index != assignment.index)
                .cloned()
                .collect();
            let permit = semaphore
                .clone()
                .acquire_owned()
                .await
                .map_err(|error| InsightError::io("acquiring cleanse worker slot", &error))?;
            let owned_keys = assignment.owned_file_keys();
            {
                let mut guard = active_files.lock().await;
                for file_key in &owned_keys {
                    if guard.contains_key(file_key) {
                        return Err(InsightError::protocol_violation(format!(
                            "disjoint file invariant violated for `{file_key}`"
                        )));
                    }
                    guard.insert(file_key.clone(), worker_id);
                }
            }

            let port = Arc::clone(&self.worker_port);
            let assignment_clone = assignment.clone();
            let cancel_clone = cancel.clone();
            let active_clone = Arc::clone(&active_files);
            handles.push(tokio::spawn(async move {
                let _permit = permit;
                let result = port
                    .repair(assignment_clone, worker_id, peers, cancel_clone)
                    .await;
                let mut guard = active_clone.lock().await;
                for file_key in &owned_keys {
                    guard.remove(file_key);
                }
                (worker_id, owned_keys, result)
            }));
        }

        let mut outcomes = Vec::with_capacity(handles.len());
        let mut workers_dispatched = 0usize;
        for handle in handles {
            workers_dispatched = workers_dispatched.saturating_add(1);
            match handle.await {
                Ok((_worker_id, _owned_keys, Ok(outcome))) => outcomes.push(outcome),
                Ok((worker_id, owned_keys, Err(error))) => {
                    outcomes.push(RepairWorkerOutcome {
                        worker_name: format!("CleanseA{worker_id}"),
                        assignment_index: worker_id.saturating_sub(1),
                        owned_files: owned_keys,
                        success: false,
                        output: String::new(),
                        error: Some(error.to_string()),
                    });
                }
                Err(join_error) => {
                    outcomes.push(RepairWorkerOutcome {
                        worker_name: format!("CleanseA{workers_dispatched}"),
                        assignment_index: workers_dispatched.saturating_sub(1),
                        owned_files: Vec::new(),
                        success: false,
                        output: String::new(),
                        error: Some(join_error.to_string()),
                    });
                }
            }
        }

        if cancel.is_cancelled() {
            return Ok(CleanseLoopResult {
                status: CleanseRunStatus::Cancelled,
                workers_dispatched,
                report: initial_report,
                outcomes,
            });
        }

        let mut verified = verify_fn().await?;
        verified.ensure_skipped_reasons_recorded();
        let status = if cancel.is_cancelled() || verified.any_cancelled() {
            CleanseRunStatus::Cancelled
        } else if verified.is_verified_clean() {
            CleanseRunStatus::Clean
        } else if verified.is_unsupported_due_to_skips() {
            CleanseRunStatus::Unsupported
        } else {
            CleanseRunStatus::Stalled
        };

        Ok(CleanseLoopResult {
            status,
            workers_dispatched,
            report: verified,
            outcomes,
        })
    }

    /// Borrow the active [`CleanseConfig`].
    pub const fn config(&self) -> &CleanseConfig {
        &self.config
    }
}
