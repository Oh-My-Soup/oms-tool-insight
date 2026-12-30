//! Multi-round compression workflow enforcing review-before-approve and writing ONLY approved
//! drafts strictly through an atomic content-CAS [`BrokeredCasWritePort`].

use std::sync::Arc;

use async_trait::async_trait;
use oms_contracts::{RelativeResourcePath, ResourceHandleId, ToolInvocation};
use oms_sdk::{EpochSnapshot, SdkError, ToolExecutionContext};
use serde::{Deserialize, Serialize};

use crate::{
    caps::{require_fs_read, require_fs_write, require_non_empty_grants},
    compress::{
        cas::{
            BrokeredCasWritePort, BrokeredCasWriteRequest, CasPublicationCapability,
            ContentCasPrecondition, DestinationCasPrecondition, SourceCasPrecondition,
        },
        model::{CompressProtocolLedger, CompressRound, CompressStatus, LossManifest},
    },
    error::InsightError,
    limits::{
        DEFAULT_MAX_COMPRESS_ROUNDS, HARD_MAX_COMPRESS_ROUNDS, InsightLimits,
        MAX_COMPRESS_DOCUMENT_BYTES,
    },
    workspace_fs::{BrokeredWorkspaceReader, CheckedReadError, sha256_hex},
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
    /// Optional workspace-relative output path written via [`BrokeredCasWritePort::fs_write_cas`]
    /// ONLY on explicit approval (`None` returns approved text without writing).
    pub output_path: Option<RelativeResourcePath>,
    /// Allow overwriting an existing output file (e.g. in-place compression).
    pub overwrite: bool,
}

/// Final outcome returned by [`CompressWorkflow::run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompressOutcome {
    /// Source file path.
    pub source_path: String,
    /// Lowercase hex SHA-256 digest of the exact raw source file bytes observed before compression.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_digest: Option<String>,
    /// Terminal compression status.
    pub status: CompressStatus,
    /// Complete chronological list of submitted rounds.
    pub rounds: Vec<CompressRound>,
    /// Exact approved draft text when `status == CompressStatus::Approved`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_text: Option<String>,
    /// Lowercase hex SHA-256 digest bound to the exact approved output bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_digest: Option<String>,
    /// Destination path written via [`BrokeredCasWritePort::fs_write_cas`] (ONLY set on approval).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub written_path: Option<String>,
    /// Number of bytes written via [`BrokeredCasWritePort::fs_write_cas`] (`0` unless approved and
    /// written).
    pub bytes_written: u64,
    /// Reviewer approval verdict when approved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
}

/// Multi-round prose/prompt compression orchestrator enforcing fail-closed capability checks and
/// approved-only atomic content-CAS brokered writes.
pub struct CompressWorkflow {
    config: CompressConfig,
    reviewer: Arc<dyn DraftReviewerPort>,
    cas_writer: Option<Arc<dyn BrokeredCasWritePort>>,
}

impl CompressWorkflow {
    /// Construct a [`CompressWorkflow`] backed by `reviewer`.
    ///
    /// Without a configured [`BrokeredCasWritePort`] (see [`Self::with_cas_writer`]), dry-run
    /// requests (`output_path: None`) succeed while any publication request (`output_path: Some`)
    /// fails closed rather than falling back to unconditional `HostCapProxy::fs_write`.
    pub fn new(config: CompressConfig, reviewer: Arc<dyn DraftReviewerPort>) -> Self {
        Self {
            config,
            reviewer,
            cas_writer: None,
        }
    }

    /// Attach the atomic content-CAS broker [`BrokeredCasWritePort`] used to persist explicitly
    /// approved drafts.
    pub fn with_cas_writer(mut self, cas_writer: Arc<dyn BrokeredCasWritePort>) -> Self {
        self.cas_writer = Some(cas_writer);
        self
    }

    /// Execute the full read -> rewrite -> review -> approve -> atomic CAS brokered write workflow.
    ///
    /// Security invariants:
    /// - Fails closed with [`InsightError::Sdk`] wrapping [`oms_sdk::SdkError::CapabilityDenied`]
    ///   whenever `invocation.granted_capabilities` is empty, lacks matching `FsRead` (and
    ///   `FsWrite` when writing an approved output), or attempts publication without a configured
    ///   [`BrokeredCasWritePort`].
    /// - Never calls [`BrokeredCasWritePort::fs_write_cas`] unless the latest draft passed a review
    ///   turn and received an explicit [`ReviewerAction::Approve`].
    /// - Never performs an unconditional `HostCapProxy::fs_write`; every write carries the exact
    ///   source and destination [`ContentCasPrecondition`] enforced atomically by the broker.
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
                source_digest: None,
                status: CompressStatus::Cancelled,
                rounds: Vec::new(),
                approved_text: None,
                approved_digest: None,
                written_path: None,
                bytes_written: 0,
                verdict: None,
            });
        }

        if let Some(dest_path) = &request.output_path {
            if dest_path == &request.source_path && !request.overwrite {
                return Err(InsightError::invalid_argument(
                    "overwrite",
                    "in-place compression requires `overwrite: true`",
                ));
            }
            if self.cas_writer.is_none() {
                return Err(InsightError::Sdk(SdkError::CapabilityDenied(
                    "compress publication requires a configured BrokeredCasWritePort for atomic content CAS (unconditional HostCapProxy::fs_write is refused)".to_owned(),
                )));
            }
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
        let initial_source_raw_digest = loaded.raw_digest.clone();
        let initial_source_bytes = loaded.byte_size;

        // Capture the expected destination precondition prior to review. The configured CAS
        // broker must atomically bind it together with the source content version at publication.
        let destination_precondition = match &request.output_path {
            None => None,
            Some(dest_path) if dest_path == &request.source_path => {
                Some(DestinationCasPrecondition::SameAsSource)
            }
            Some(_) if !request.overwrite => Some(DestinationCasPrecondition::MustNotExist),
            Some(dest_path) => match reader
                .read_raw_bytes_checked(dest_path, MAX_COMPRESS_DOCUMENT_BYTES)
                .await
            {
                Ok(existing) => Some(DestinationCasPrecondition::MustMatchDigest {
                    expected_sha256: existing.raw_digest,
                    expected_bytes: existing.byte_size,
                }),
                Err(CheckedReadError::Sdk(SdkError::NotFound(_))) => {
                    Some(DestinationCasPrecondition::MustNotExist)
                }
                Err(other) => return Err(InsightError::Sdk(other.into_sdk_error())),
            },
        };
        if let (Some(cas_writer), Some(precondition)) =
            (self.cas_writer.as_ref(), destination_precondition.as_ref())
        {
            let required = match precondition {
                DestinationCasPrecondition::MustNotExist => {
                    CasPublicationCapability::SourceConditionedCreate
                }
                DestinationCasPrecondition::SameAsSource
                | DestinationCasPrecondition::MustMatchDigest { .. } => {
                    CasPublicationCapability::ContentConditionedReplace
                }
            };
            if !cas_writer.supports_cas_capability(required) {
                return Err(InsightError::Sdk(SdkError::CapabilityDenied(format!(
                    "configured BrokeredCasWritePort cannot provide required atomic CAS capability {required:?}"
                ))));
            }
        }
        let mut ledger = CompressProtocolLedger::new(&loaded.text)?;
        let nonce_hash = sha256_hex(
            format!(
                "{}:{}:{}",
                invocation.logical_call_id.as_u64(),
                request.source_path.as_str(),
                initial_source_raw_digest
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
                    source_digest: Some(initial_source_raw_digest),
                    status: CompressStatus::Stalled,
                    rounds: ledger.rounds().to_vec(),
                    approved_text: None,
                    approved_digest: None,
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
                    source_digest: Some(initial_source_raw_digest),
                    status: CompressStatus::Cancelled,
                    rounds: ledger.rounds().to_vec(),
                    approved_text: None,
                    approved_digest: None,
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
        let mut approved_digest = None;

        // STRICT INVARIANTS:
        // 1. Persist ONLY when explicitly approved, strictly via BrokeredCasWritePort::fs_write_cas.
        // 2. Write the EXACT reviewed and approved bytes verbatim (zero post-review mutation).
        // 3. Enforce source & destination preconditions atomically inside the brokered write so no
        //    check-then-write race can overwrite concurrent edits.
        if status == CompressStatus::Approved {
            if let Some((exact_text, bound_digest)) = ledger.approved_output()? {
                let exact_bytes = exact_text.as_bytes().to_vec();
                if sha256_hex(&exact_bytes) != bound_digest {
                    return Err(InsightError::protocol_violation(
                        "output payload bytes diverged from approved digest prior to write",
                    ));
                }
                approved_text = Some(exact_text.to_owned());
                approved_digest = Some(bound_digest.to_owned());

                if let Some(dest_path) = &request.output_path {
                    if ctx.cancel.is_cancelled() {
                        return Ok(CompressOutcome {
                            source_path: request.source_path.as_str().to_owned(),
                            source_digest: Some(initial_source_raw_digest),
                            status: CompressStatus::Cancelled,
                            rounds: ledger.rounds().to_vec(),
                            approved_text: None,
                            approved_digest: None,
                            written_path: None,
                            bytes_written: 0,
                            verdict: None,
                        });
                    }
                    if dest_path == &request.source_path && !request.overwrite {
                        return Err(InsightError::invalid_argument(
                            "overwrite",
                            "in-place compression requires `overwrite: true`",
                        ));
                    }
                    let byte_len = u64::try_from(exact_bytes.len()).unwrap_or(u64::MAX);
                    require_fs_write(invocation, &request.root_handle, dest_path, byte_len)?;

                    let cas_writer = self.cas_writer.as_ref().ok_or_else(|| {
                        InsightError::Sdk(SdkError::CapabilityDenied(
                            "compress publication requires a configured BrokeredCasWritePort"
                                .to_owned(),
                        ))
                    })?;
                    let dest_precondition = destination_precondition.ok_or_else(|| {
                        InsightError::protocol_violation(
                            "missing destination CAS precondition prior to brokered commit",
                        )
                    })?;

                    let epochs = EpochSnapshot::from_invocation(invocation);
                    let write_resp = cas_writer
                        .fs_write_cas(BrokeredCasWriteRequest {
                            root_handle: request.root_handle.clone(),
                            relative_path: dest_path.clone(),
                            content: exact_bytes,
                            create_parents: false,
                            overwrite: request.overwrite,
                            precondition: ContentCasPrecondition {
                                source: SourceCasPrecondition {
                                    source_path: request.source_path.clone(),
                                    expected_sha256: initial_source_raw_digest.clone(),
                                    expected_bytes: initial_source_bytes,
                                },
                                destination: dest_precondition,
                            },
                            lease_epoch: epochs.lease_epoch,
                            policy_epoch: epochs.policy_epoch,
                            capability_epoch: epochs.capability_epoch,
                        })
                        .await?;
                    if write_resp.bytes_written != byte_len {
                        return Err(InsightError::Io {
                            context: format!("writing compressed output `{}`", dest_path.as_str()),
                            detail: format!(
                                "short write reported: expected {byte_len} bytes, wrote {} bytes",
                                write_resp.bytes_written
                            ),
                        });
                    }
                    bytes_written = write_resp.bytes_written;
                    written_path = Some(dest_path.as_str().to_owned());
                }
            }
        }

        Ok(CompressOutcome {
            source_path: request.source_path.as_str().to_owned(),
            source_digest: Some(initial_source_raw_digest),
            status,
            rounds: ledger.rounds().to_vec(),
            approved_text,
            approved_digest,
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
