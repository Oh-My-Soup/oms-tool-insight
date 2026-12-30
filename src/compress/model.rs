//! Core data model and fail-closed two-step review/approval ledger for `compress`.

use serde::{Deserialize, Serialize};

use crate::{
    error::{InsightError, bounded_usize_to_f64, estimate_tokens},
    limits::{MAX_COMPRESS_DOCUMENT_BYTES, MAX_COMPRESS_LOSSES},
    workspace_fs::sha256_hex,
};

/// One piece of source content knowingly omitted from a compressed draft.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LossEntry {
    /// Dropped claim, qualifier, example, or exact string from the source.
    pub content: String,
    /// Justification why the compressed text remains accurate without [`Self::content`].
    pub reason: String,
}

impl LossEntry {
    /// Create a validated [`LossEntry`], rejecting empty content or reason strings.
    pub fn new(
        content: impl Into<String>,
        reason: impl Into<String>,
    ) -> Result<Self, InsightError> {
        let content = content.into();
        let reason = reason.into();
        if content.trim().is_empty() {
            return Err(InsightError::invalid_argument(
                "loss.content",
                "loss content must be non-empty",
            ));
        }
        if reason.trim().is_empty() {
            return Err(InsightError::invalid_argument(
                "loss.reason",
                "loss reason must be non-empty",
            ));
        }
        Ok(Self { content, reason })
    }
}

/// Bounded list of every source detail explicitly dropped during a compression round.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LossManifest {
    /// Declared losses (empty only when the draft drops nothing from the source).
    pub entries: Vec<LossEntry>,
}

impl LossManifest {
    /// Construct a validated [`LossManifest`] enforcing [`MAX_COMPRESS_LOSSES`] and non-empty
    /// entries.
    pub fn new(entries: Vec<LossEntry>) -> Result<Self, InsightError> {
        if entries.len() > MAX_COMPRESS_LOSSES {
            return Err(InsightError::LimitExceeded {
                limit_name: "max_compress_losses",
                limit: MAX_COMPRESS_LOSSES,
                observed: entries.len(),
            });
        }
        for entry in &entries {
            if entry.content.trim().is_empty() || entry.reason.trim().is_empty() {
                return Err(InsightError::invalid_argument(
                    "losses",
                    "every loss entry must have non-empty content and reason",
                ));
            }
        }
        Ok(Self { entries })
    }

    /// Return `true` when zero losses were declared.
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Return the count of declared losses.
    pub const fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Measured word and token reduction of a draft relative to its source text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompressMetrics {
    /// Word count of the original source document.
    pub source_words: usize,
    /// Word count of the compressed draft.
    pub draft_words: usize,
    /// Estimated token count of the original source document.
    pub source_tokens: usize,
    /// Estimated token count of the compressed draft.
    pub draft_tokens: usize,
    /// Fractional token reduction (`(source_tokens - draft_tokens) / source_tokens`); negative
    /// when a draft grew larger than the source.
    pub reduction_ratio: f64,
}

impl CompressMetrics {
    /// Measure `draft_text` against `source_words` and `source_tokens`.
    pub fn measure(source_words: usize, source_tokens: usize, draft_text: &str) -> Self {
        let draft_words = count_words(draft_text);
        let draft_tokens = estimate_tokens(draft_text);
        let reduction_ratio = if source_tokens == 0 {
            0.0
        } else {
            let src = bounded_usize_to_f64(source_tokens);
            let dst = bounded_usize_to_f64(draft_tokens);
            (src - dst) / src
        };
        Self {
            source_words,
            draft_words,
            source_tokens,
            draft_tokens,
            reduction_ratio,
        }
    }
}

/// Terminal status of one compressed document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompressStatus {
    /// Latest reviewed draft was explicitly approved and eligible for brokered write.
    Approved,
    /// Rounds exhausted without explicit approval; nothing written.
    Unapproved,
    /// Reviewer produced no actionable draft or approval; nothing written.
    Stalled,
    /// Workflow cancelled cooperatively; nothing written.
    Cancelled,
}

/// Snapshot of a single compression round recorded by [`CompressProtocolLedger`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompressRound {
    /// 1-based submission round number.
    pub round: u32,
    /// Exact compressed draft text reviewed and eligible for approval (never mutated post-review).
    pub text: String,
    /// Lowercase hex SHA-256 digest of the exact UTF-8 bytes of [`Self::text`].
    #[serde(default)]
    pub output_digest: String,
    /// Declared [`LossManifest`] submitted alongside [`Self::text`].
    pub losses: LossManifest,
    /// Measured size reduction relative to the source document.
    pub metrics: CompressMetrics,
    /// Whether this round was shown back to the reviewer for an explicit verdict.
    pub reviewed: bool,
    /// Whether this round was explicitly approved after review.
    pub approved: bool,
    /// Reviewer verdict recorded upon approval.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<String>,
}

/// Fail-closed state machine enforcing the two-step `rewrite -> review -> approve` protocol.
///
/// A draft can NEVER be approved before [`Self::mark_reviewed`] records that the draft, its
/// measured metrics, its exact [`CompressRound::output_digest`], and its [`LossManifest`] were
/// presented for an independent review turn. Submitting a new draft always clears any prior
/// approval so an approved draft cannot be silently replaced.
#[derive(Debug, Clone)]
pub struct CompressProtocolLedger {
    source_words: usize,
    source_tokens: usize,
    rounds: Vec<CompressRound>,
    reviewed_round: u32,
    approved: bool,
    approved_digest: Option<String>,
    verdict: Option<String>,
}

impl CompressProtocolLedger {
    /// Initialize a ledger for `source_text`, validating non-empty bounded content.
    pub fn new(source_text: &str) -> Result<Self, InsightError> {
        if source_text.trim().is_empty() {
            return Err(InsightError::invalid_argument(
                "source",
                "source text must not be empty",
            ));
        }
        if source_text.len() > MAX_COMPRESS_DOCUMENT_BYTES {
            return Err(InsightError::LimitExceeded {
                limit_name: "max_compress_document_bytes",
                limit: MAX_COMPRESS_DOCUMENT_BYTES,
                observed: source_text.len(),
            });
        }
        Ok(Self {
            source_words: count_words(source_text),
            source_tokens: estimate_tokens(source_text),
            rounds: Vec::new(),
            reviewed_round: 0,
            approved: false,
            approved_digest: None,
            verdict: None,
        })
    }

    /// Record a new draft submission and its [`LossManifest`], binding its exact byte digest and
    /// clearing any prior approval.
    pub fn submit_draft(
        &mut self,
        text: String,
        losses: LossManifest,
    ) -> Result<&CompressRound, InsightError> {
        if text.trim().is_empty() {
            return Err(InsightError::invalid_argument(
                "draft.text",
                "compressed draft text must not be empty",
            ));
        }
        if text.len() > MAX_COMPRESS_DOCUMENT_BYTES {
            return Err(InsightError::LimitExceeded {
                limit_name: "max_compress_document_bytes",
                limit: MAX_COMPRESS_DOCUMENT_BYTES,
                observed: text.len(),
            });
        }
        let validated_losses = LossManifest::new(losses.entries)?;
        let round_number = u32::try_from(self.rounds.len())
            .ok()
            .and_then(|count| count.checked_add(1))
            .ok_or_else(|| InsightError::protocol_violation("compress round counter overflow"))?;
        let metrics = CompressMetrics::measure(self.source_words, self.source_tokens, &text);
        let output_digest = sha256_hex(text.as_bytes());
        self.approved = false;
        self.approved_digest = None;
        self.verdict = None;
        self.rounds.push(CompressRound {
            round: round_number,
            text,
            output_digest,
            losses: validated_losses,
            metrics,
            reviewed: false,
            approved: false,
            verdict: None,
        });
        self.rounds
            .last()
            .ok_or_else(|| InsightError::protocol_violation("draft round missing after push"))
    }

    /// Mark `round` as presented for review, enabling [`Self::approve`] for that round.
    pub fn mark_reviewed(&mut self, round: u32) {
        self.reviewed_round = self.reviewed_round.max(round);
        for item in &mut self.rounds {
            if item.round <= self.reviewed_round {
                item.reviewed = true;
            }
        }
    }

    /// Accept the latest reviewed draft with a non-empty `verdict`, binding approval strictly to
    /// the exact reviewed output byte digest.
    ///
    /// Fails closed with [`InsightError::ProtocolViolation`] if no draft exists, if the latest
    /// draft has not yet passed through a review turn, or if its byte digest does not match.
    pub fn approve(&mut self, verdict: String) -> Result<&CompressRound, InsightError> {
        if verdict.trim().is_empty() {
            return Err(InsightError::invalid_argument(
                "verdict",
                "approval verdict must be non-empty",
            ));
        }
        let (latest_round, bound_digest) = self
            .rounds
            .last()
            .map(|item| (item.round, item.output_digest.clone(), item.text.as_bytes()))
            .ok_or_else(|| InsightError::protocol_violation("cannot approve before rewrite"))
            .and_then(|(round, digest, bytes)| {
                let actual = sha256_hex(bytes);
                if digest != actual {
                    return Err(InsightError::protocol_violation(
                        "reviewed draft digest mismatch before approval",
                    ));
                }
                Ok((round, digest))
            })?;
        if latest_round > self.reviewed_round {
            return Err(InsightError::protocol_violation(format!(
                "draft round {latest_round} must be reviewed before approval"
            )));
        }
        self.approved = true;
        self.approved_digest = Some(bound_digest);
        self.verdict = Some(verdict.clone());
        if let Some(last) = self.rounds.last_mut() {
            last.approved = true;
            last.verdict = Some(verdict);
        }
        self.rounds
            .last()
            .ok_or_else(|| InsightError::protocol_violation("approved round missing"))
    }

    /// Return the exact approved output bytes and bound SHA-256 digest iff the latest round is
    /// approved and its bytes match the bound digest verbatim.
    pub fn approved_output(&self) -> Result<Option<(&str, &str)>, InsightError> {
        if !self.approved {
            return Ok(None);
        }
        let Some(bound_digest) = self.approved_digest.as_deref() else {
            return Err(InsightError::protocol_violation(
                "approved state missing bound output digest",
            ));
        };
        let Some(last) = self.rounds.last() else {
            return Err(InsightError::protocol_violation(
                "approved state missing latest round",
            ));
        };
        if !last.approved || last.output_digest != bound_digest {
            return Err(InsightError::protocol_violation(
                "latest round does not match approved output digest",
            ));
        }
        let observed = sha256_hex(last.text.as_bytes());
        if observed != bound_digest {
            return Err(InsightError::protocol_violation(
                "approved draft bytes diverged from bound output digest",
            ));
        }
        Ok(Some((last.text.as_str(), bound_digest)))
    }

    /// Return the bound SHA-256 digest of the approved output bytes, if approved.
    pub fn approved_digest(&self) -> Option<&str> {
        self.approved_digest.as_deref()
    }

    /// Return the newest submitted round, if any.
    pub fn latest(&self) -> Option<&CompressRound> {
        self.rounds.last()
    }

    /// Return all submitted rounds in chronological order.
    pub fn rounds(&self) -> &[CompressRound] {
        &self.rounds
    }

    /// Return `true` iff the latest draft is explicitly approved.
    pub const fn is_approved(&self) -> bool {
        self.approved
    }

    /// Return the final approval verdict, if approved.
    pub fn verdict(&self) -> Option<&str> {
        self.verdict.as_deref()
    }

    /// Source word count.
    pub const fn source_words(&self) -> usize {
        self.source_words
    }

    /// Source estimated token count.
    pub const fn source_tokens(&self) -> usize {
        self.source_tokens
    }
}

fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}
