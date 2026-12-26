//! Multi-round compression workflow enforcing review-before-approve and writing ONLY approved
//! drafts strictly through [`oms_sdk::HostCapProxy::fs_write`].

use std::sync::Arc;

use async_trait::async_trait;
use oms_contracts::{RelativeResourcePath, ResourceHandleId, ToolInvocation};
use oms_sdk::{EpochSnapshot, HostFsWriteRequest, ToolExecutionContext};
use serde::{Deserialize, Serialize};

use crate::{
    caps::{require_fs_read, require_fs_write, require_non_empty_grants},
    compress::model::{CompressProtocolLedger, CompressRound, CompressStatus, LossManifest},
    error::InsightError,
    limits::{
        DEFAULT_MAX_COMPRESS_ROUNDS, HARD_MAX_COMPRESS_ROUNDS, InsightLimits,
        MAX_COMPRESS_DOCUMENT_BYTES,
    },
    workspace_fs::{BrokeredWorkspaceReader, sha256_hex},
};

/// Context presented to [`DraftReviewerPort::review_round`] after each submitted draft.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewPromptContext {
    /// Workspace-relative source path.
    pub source_path: String,
    /// Per-run delimiter nonce guarding inert data blocks.
    pub nonce: String,
    /// Submitted round being reviewed (includes text, [`LossManifest`], and measured metrics).
    pub round: CompressRound,
    /// Configured round ceiling for this run.
    pub max_rounds: u32,
    /// `true` when this review covers the final permitted round.
    pub is_final_round: bool,
}

/// Decision produced by a [`DraftReviewerPort`] during initial generation or review.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ReviewerAction {
    /// Submit a complete compressed draft and every deliberately dropped item.
    Rewrite {
        /// Complete compressed document text.
        text: String,
        /// Explicit [`LossManifest`] accounting for omitted source material.
        losses: LossManifest,
    },
    /// Accept the latest reviewed draft as final output.
    Approve {
        /// Explanation why the latest reviewed draft is acceptable.
        verdict: String,
    },
    /// Stop without submitting or approving a draft (never writes output).
    Stall {
        /// Reason the reviewer halted.
        reason: String,
    },
}

/// Async port driving rewrite and review turns for [`CompressWorkflow`].
#[async_trait]
pub trait DraftReviewerPort: Send + Sync {
    /// Produce the initial compressed draft for `source_text`.
    async fn initial_draft(
        &self,
        source_path: &str,
        source_text: &str,
        nonce: &str,
        cancel: oms_sdk::CancelSignal,
    ) -> Result<ReviewerAction, InsightError>;

    /// Review a submitted draft alongside its measured metrics and declared [`LossManifest`],
    /// returning either [`ReviewerAction::Approve`], a replacement [`ReviewerAction::Rewrite`],
    /// or [`ReviewerAction::Stall`].
    async fn review_round(
        &self,
        context: &ReviewPromptContext,
        cancel: oms_sdk::CancelSignal,
    ) -> Result<ReviewerAction, InsightError>;
}

/// Configuration for [`CompressWorkflow`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressConfig {
    /// Maximum rewrite rounds permitted before giving up unapproved (clamped to
    /// `1..=HARD_MAX_COMPRESS_ROUNDS`).
    pub max_rounds: u32,
    /// Workspace reading limits.
    pub limits: InsightLimits,
}

impl Default for CompressConfig {
    fn default() -> Self {
        Self {
            max_rounds: DEFAULT_MAX_COMPRESS_ROUNDS,
            limits: InsightLimits::default(),
        }
    }
}

impl CompressConfig {
    /// Return effective round ceiling clamped strictly to `1..=HARD_MAX_COMPRESS_ROUNDS`.
    pub fn effective_max_rounds(&self) -> u32 {
        self.max_rounds.clamp(1, HARD_MAX_COMPRESS_ROUNDS)
    }
}

/// One compression request targeting a brokered workspace file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressRequest {
    /// Workspace root resource handle.
    pub root_handle: ResourceHandleId,
    /// Workspace-relative source file path read via `HostCapProxy::fs_read`.
    pub source_path: RelativeResourcePath,
    /// Optional workspace-relative output path written via `HostCapProxy::fs_write` ONLY on
    /// explicit approval (`None` returns approved text without writing).
    pub output_path: Option<RelativeResourcePath>,
    /// Allow overwriting an existing output file (e.g. in-place compression).
    pub overwrite: bool,
}

/// Final outcome returned by [`CompressWorkflow::run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompressOutcome {
    /// Source file path.
    pub source_path: String,
    /// Terminal compression status.
    pub status: CompressStatus,
    /// Complete chronological list of submitted rounds.
    pub rounds: Vec<CompressRound>,
    /// Final approved draft text when `status == CompressStatus::Approved`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_text: Option<String>,
    /// Destination path written via `HostCapProxy::fs_write` (ONLY set on approval).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub written_path: Option<String>,
    /// Number of bytes written via `HostCapProxy::fs_write` (`0` unless approved and written).
    pub bytes_written: u64,
    /// Reviewer approval verdict when approved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
}

/// Multi-round prose/prompt compression orchestrator enforcing fail-closed capability checks and
/// approved-only brokered writes.
pub struct CompressWorkflow {
    config: CompressConfig,
    reviewer: Arc<dyn DraftReviewerPort>,
}

impl CompressWorkflow {
    /// Construct a [`CompressWorkflow`] backed by `reviewer`.
    pub fn new(config: CompressConfig, reviewer: Arc<dyn DraftReviewerPort>) -> Self {
        Self { config, reviewer }
    }

    /// Execute the full read -> rewrite -> review -> approve -> brokered write workflow.
    ///
    /// Security invariants:
    /// - Fails closed with [`InsightError::Sdk`] wrapping [`oms_sdk::SdkError::CapabilityDenied`]
    ///   whenever `invocation.granted_capabilities` is empty or lacks matching `FsRead` (and
    ///   `FsWrite` when writing an approved output).
    /// - Never calls `HostCapProxy::fs_write` unless the latest draft passed a review turn and
    ///   received an explicit [`ReviewerAction::Approve`].
    pub async fn run(
        &self,
        request: &CompressRequest,
        invocation: &ToolInvocation,
        ctx: &ToolExecutionContext,
    ) -> Result<CompressOutcome, InsightError> {
        require_non_empty_grants(invocation)?;
        if ctx.cancel.is_cancelled() {
            return Ok(CompressOutcome {
                source_path: request.source_path.as_str().to_owned(),
                status: CompressStatus::Cancelled,
                rounds: Vec::new(),
                approved_text: None,
                written_path: None,
                bytes_written: 0,
                verdict: None,
            });
        }

        let max_doc_bytes_u64 = u64::try_from(MAX_COMPRESS_DOCUMENT_BYTES).unwrap_or(u64::MAX);
        require_fs_read(
            invocation,
            &request.root_handle,
            &request.source_path,
            max_doc_bytes_u64,
        )?;

        let reader = BrokeredWorkspaceReader::new(
            invocation,
            ctx,
            &request.root_handle,
            &self.config.limits,
        );
        let loaded = reader
            .read_utf8_file(&request.source_path, MAX_COMPRESS_DOCUMENT_BYTES)
            .await?;
        let mut ledger = CompressProtocolLedger::new(&loaded.text)?;
        let nonce_hash = sha256_hex(
            format!(
                "{}:{}:{}",
                invocation.logical_call_id.as_u64(),
                request.source_path.as_str(),
                loaded.digest
            )
            .as_bytes(),
        );
        let nonce = nonce_hash
            .split_at_checked(16)
            .map_or("compress", |(head, _)| head)
            .to_owned();

        let max_rounds = self.config.effective_max_rounds();

        // Turn 1: initial draft generation. Cannot self-approve before a review turn.
        match self
            .reviewer
            .initial_draft(
                request.source_path.as_str(),
                &loaded.text,
                &nonce,
                ctx.cancel.clone(),
            )
            .await?
        {
            ReviewerAction::Rewrite { text, losses } => {
                let _round = ledger.submit_draft(text, losses)?;
            }
            ReviewerAction::Approve { .. } => {
                return Err(InsightError::protocol_violation(
                    "reviewer attempted to approve before submitting and reviewing a draft",
                ));
            }
            ReviewerAction::Stall { .. } => {
                return Ok(CompressOutcome {
                    source_path: request.source_path.as_str().to_owned(),
                    status: CompressStatus::Stalled,
                    rounds: ledger.rounds().to_vec(),
                    approved_text: None,
                    written_path: None,
                    bytes_written: 0,
                    verdict: None,
                });
            }
        }

        let mut reviewed_count = 0u32;
        while !ledger.is_approved() {
            if ctx.cancel.is_cancelled() {
                return Ok(CompressOutcome {
                    source_path: request.source_path.as_str().to_owned(),
                    status: CompressStatus::Cancelled,
                    rounds: ledger.rounds().to_vec(),
                    approved_text: None,
                    written_path: None,
                    bytes_written: 0,
                    verdict: None,
                });
            }
            let Some(latest_snapshot) = ledger.latest().cloned() else {
                break;
            };
            if latest_snapshot.round == reviewed_count || latest_snapshot.round > max_rounds {
                break;
            }
            reviewed_count = latest_snapshot.round;
            ledger.mark_reviewed(latest_snapshot.round);
            let reviewed_round = ledger.latest().cloned().unwrap_or(latest_snapshot);
            let review_ctx = ReviewPromptContext {
                source_path: request.source_path.as_str().to_owned(),
                nonce: nonce.clone(),
                is_final_round: reviewed_round.round >= max_rounds,
                round: reviewed_round,
                max_rounds,
            };

            match self
                .reviewer
                .review_round(&review_ctx, ctx.cancel.clone())
                .await?
            {
                ReviewerAction::Approve { verdict } => {
                    let _approved = ledger.approve(verdict)?;
                }
                ReviewerAction::Rewrite { text, losses } => {
                    if review_ctx.is_final_round {
                        // A final-round rewrite replaces the draft without approval; loop ends unapproved.
                        let _replacement = ledger.submit_draft(text, losses)?;
                        break;
                    }
                    let _next = ledger.submit_draft(text, losses)?;
                }
                ReviewerAction::Stall { .. } => {
                    break;
                }
            }
        }

        let status = if ledger.is_approved() {
            CompressStatus::Approved
        } else if ledger.latest().is_some() {
            CompressStatus::Unapproved
        } else {
            CompressStatus::Stalled
        };

        let mut written_path = None;
        let mut bytes_written = 0u64;
        let mut approved_text = None;

        // STRICT INVARIANT: Persist ONLY when explicitly approved, strictly via HostCapProxy::fs_write.
        if status == CompressStatus::Approved {
            if let Some(final_round) = ledger.latest() {
                let mut payload = final_round.text.clone();
                if !payload.ends_with('\n') {
                    payload.push('\n');
                }
                approved_text = Some(payload.clone());

                if let Some(dest_path) = &request.output_path {
                    let byte_len = u64::try_from(payload.len()).unwrap_or(u64::MAX);
                    require_fs_write(invocation, &request.root_handle, dest_path, byte_len)?;
                    let epochs = EpochSnapshot::from_invocation(invocation);
                    let write_resp = ctx
                        .host_caps
                        .fs_write(HostFsWriteRequest {
                            root_handle: request.root_handle.clone(),
                            relative_path: dest_path.clone(),
                            content: payload.into_bytes(),
                            create_parents: false,
                            overwrite: request.overwrite,
                            lease_epoch: epochs.lease_epoch,
                            policy_epoch: epochs.policy_epoch,
                            capability_epoch: epochs.capability_epoch,
                        })
                        .await?;
                    bytes_written = write_resp.bytes_written;
                    written_path = Some(dest_path.as_str().to_owned());
                }
            }
        }

        Ok(CompressOutcome {
            source_path: request.source_path.as_str().to_owned(),
            status,
            rounds: ledger.rounds().to_vec(),
            approved_text,
            written_path,
            bytes_written,
            verdict: ledger.verdict().map(ToOwned::to_owned),
        })
    }

    /// Borrow the active [`CompressConfig`].
    pub const fn config(&self) -> &CompressConfig {
        &self.config
    }
}
