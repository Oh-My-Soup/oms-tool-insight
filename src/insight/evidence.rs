//! Integrity-checked, scope-isolated verification and analysis [`EvidenceLedger`].
//!
//! Stores bounded verification records keyed by workspace scope, verifying SHA-256 checksums,
//! enforcing strict path/diagnostic bounds (`CS-37`), redacting secrets (`CS-55`), and
//! attesting local-origin records so historical reuse cannot be forged.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::RwLock,
};

use oms_contracts::{RelativeResourcePath, SessionId};
use oms_sdk::SdkError;
use serde::{Deserialize, Serialize};

use crate::{
    error::{InsightError, sanitize_output_text},
    limits::{MAX_EVIDENCE_DIAGNOSTICS, MAX_EVIDENCE_ENTRIES, MAX_EVIDENCE_PATHS},
    workspace_fs::sha256_hex,
};

/// Build a session-namespaced evidence scope key so one OMS session can NEVER read, reuse, or
/// overwrite another session's [`EvidenceLedger`] records by supplying a spoofed label.
pub(super) fn session_scoped_evidence_key(
    session_id: SessionId,
    caller_label: Option<&str>,
) -> Result<String, SdkError> {
    let base = format!("session:{}", session_id.as_u64());
    let Some(raw) = caller_label else {
        return Ok(base);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(base);
    }
    if trimmed.len() > 128
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(SdkError::InvalidArgument(
            "evidence_scope label must be 1..=128 ASCII [A-Za-z0-9._-] characters (no `:`)"
                .to_owned(),
        ));
    }
    Ok(format!("{base}:{trimmed}"))
}

/// Provenance and coverage class of a recorded verification run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationEvidenceKind {
    /// Discovered workspace verification plan whose coverage is derived from executed checkers.
    #[default]
    DiscoveredPlan,
    /// Strict completeness gate over discovered workspace checkers.
    GatePlan,
    /// Explicitly brokered command-only run; never attests arbitrary file coverage and is never
    /// eligible for reusable passing evidence.
    CommandOnly,
}

impl VerificationEvidenceKind {
    /// Canonical lowercase representation hashed into record checksums.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DiscoveredPlan => "discovered_plan",
            Self::GatePlan => "gate_plan",
            Self::CommandOnly => "command_only",
        }
    }
}

/// One verified run recorded in [`EvidenceLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationEvidence {
    /// Scope key isolating records per workspace/session.
    pub scope: String,
    /// Workspace verification-input SHA-256 revision at check start.
    pub revision: String,
    /// Deterministic SHA-256 hash of selected check commands and inputs.
    pub selection_hash: String,
    /// Provenance class distinguishing discovered/gate plans from command-only runs.
    #[serde(default)]
    pub evidence_kind: VerificationEvidenceKind,
    /// Validated workspace-relative paths covered by the run (always empty for `CommandOnly`).
    pub paths: Vec<String>,
    /// Agent identifier that produced the verification run.
    pub agent: String,
    /// Recording timestamp in Unix milliseconds.
    pub recorded_at_unix_ms: u64,
    /// `true` iff every check succeeded with zero blocking failures.
    pub passed: bool,
    /// Redacted diagnostic digests (capped at [`MAX_EVIDENCE_DIAGNOSTICS`]).
    pub diagnostics: Vec<String>,
    /// Integrity checksum over the canonical record payload.
    pub checksum: String,
    /// Whether this record originated inside the current in-memory ledger instance.
    #[serde(default)]
    pub local_origin: bool,
}

impl VerificationEvidence {
    /// Compute the deterministic SHA-256 integrity checksum for this record's semantic fields.
    pub fn compute_checksum(&self) -> String {
        let mut payload = String::new();
        payload.push_str(&self.scope);
        payload.push('\0');
        payload.push_str(&self.revision);
        payload.push('\0');
        payload.push_str(&self.selection_hash);
        payload.push('\0');
        payload.push_str(self.evidence_kind.as_str());
        payload.push('\0');
        payload.push_str(&self.agent);
        payload.push('\0');
        payload.push_str(&self.recorded_at_unix_ms.to_string());
        payload.push('\0');
        payload.push_str(if self.passed { "1" } else { "0" });
        payload.push('\0');
        for path in &self.paths {
            payload.push_str(path);
            payload.push('\n');
        }
        payload.push('\0');
        for diag in &self.diagnostics {
            payload.push_str(diag);
            payload.push('\n');
        }
        sha256_hex(payload.as_bytes())
    }

    /// Validate structural invariants, relative paths, bounds, and SHA-256 checksum integrity.
    pub fn validate(&self) -> Result<(), InsightError> {
        if self.scope.trim().is_empty() || self.scope.len() > 256 {
            return Err(InsightError::invalid_argument(
                "scope",
                "evidence scope must be 1..=256 bytes",
            ));
        }
        if !is_sha256_hex(&self.revision) {
            return Err(InsightError::invalid_argument(
                "revision",
                "evidence revision must be a 64-char lowercase SHA-256 hex digest",
            ));
        }
        if !is_sha256_hex(&self.selection_hash) {
            return Err(InsightError::invalid_argument(
                "selection_hash",
                "evidence selection_hash must be a 64-char lowercase SHA-256 hex digest",
            ));
        }
        if self.agent.trim().is_empty() || self.agent.len() > 96 {
            return Err(InsightError::invalid_argument(
                "agent",
                "evidence agent must be 1..=96 chars",
            ));
        }
        if self.paths.len() > MAX_EVIDENCE_PATHS {
            return Err(InsightError::LimitExceeded {
                limit_name: "max_evidence_paths",
                limit: MAX_EVIDENCE_PATHS,
                observed: self.paths.len(),
            });
        }
        for path in &self.paths {
            let parsed = RelativeResourcePath::parse(path)?;
            if parsed.is_root() {
                return Err(InsightError::invalid_argument(
                    "paths",
                    "evidence path must not be empty root",
                ));
            }
        }
        if self.diagnostics.len() > MAX_EVIDENCE_DIAGNOSTICS {
            return Err(InsightError::LimitExceeded {
                limit_name: "max_evidence_diagnostics",
                limit: MAX_EVIDENCE_DIAGNOSTICS,
                observed: self.diagnostics.len(),
            });
        }
        if self.evidence_kind == VerificationEvidenceKind::CommandOnly && !self.paths.is_empty() {
            return Err(InsightError::invalid_argument(
                "paths",
                "command-only verification evidence cannot claim covered workspace paths",
            ));
        }
        if self.passed && !self.diagnostics.is_empty() {
            return Err(InsightError::invalid_argument(
                "diagnostics",
                "passed verification evidence must not contain failure diagnostics",
            ));
        }
        let expected = self.compute_checksum();
        if self.checksum != expected {
            return Err(InsightError::protocol_violation(
                "verification evidence checksum mismatch",
            ));
        }
        Ok(())
    }
}

/// Input arguments for recording a new verification run into [`EvidenceLedger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordVerificationInput {
    /// Scope key isolating records per workspace/session.
    pub scope: String,
    /// Workspace verification-input SHA-256 revision.
    pub revision: String,
    /// Deterministic SHA-256 selection hash.
    pub selection_hash: String,
    /// Provenance class distinguishing discovered/gate plans from command-only runs.
    pub evidence_kind: VerificationEvidenceKind,
    /// Validated workspace-relative paths covered by the verification run.
    pub paths: Vec<String>,
    /// Agent identifier.
    pub agent: String,
    /// Timestamp in Unix milliseconds.
    pub recorded_at_unix_ms: u64,
    /// Whether the verification run passed cleanly.
    pub passed: bool,
    /// Raw diagnostic lines (automatically scrubbed and hashed before storage).
    pub raw_diagnostics: Vec<String>,
}

/// Thread-safe, bounded, integrity-checked verification evidence ledger shared by `verify` and
/// `changes`.
#[derive(Debug, Default)]
pub struct EvidenceLedger {
    inner: RwLock<LedgerState>,
}

#[derive(Debug, Default)]
struct LedgerState {
    latest_by_scope: BTreeMap<String, VerificationEvidence>,
    history: VecDeque<VerificationEvidence>,
    reusable_by_key: BTreeMap<(String, String, String), VerificationEvidence>,
    reusable_checksums: BTreeMap<(String, String, String), String>,
}

impl EvidenceLedger {
    /// Create a fresh empty [`EvidenceLedger`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a completed verification run, scrubbing secrets and sealing its SHA-256 checksum.
    pub fn record_verification(
        &self,
        input: RecordVerificationInput,
    ) -> Result<VerificationEvidence, InsightError> {
        let diagnostics: Vec<String> = if input.passed {
            Vec::new()
        } else {
            input
                .raw_diagnostics
                .into_iter()
                .take(MAX_EVIDENCE_DIAGNOSTICS)
                .map(|raw| {
                    let scrubbed = sanitize_output_text(&raw);
                    format!("sha256:{}", sha256_hex(scrubbed.as_bytes()))
                })
                .collect()
        };

        let mut record = VerificationEvidence {
            scope: input.scope,
            revision: input.revision,
            selection_hash: input.selection_hash,
            evidence_kind: input.evidence_kind,
            paths: input.paths.into_iter().take(MAX_EVIDENCE_PATHS).collect(),
            agent: input.agent,
            recorded_at_unix_ms: input.recorded_at_unix_ms,
            passed: input.passed,
            diagnostics,
            checksum: String::new(),
            local_origin: true,
        };
        record.checksum = record.compute_checksum();
        record.validate()?;

        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let reuse_key = (
            record.scope.clone(),
            record.revision.clone(),
            record.selection_hash.clone(),
        );
        if record.passed && record.evidence_kind != VerificationEvidenceKind::CommandOnly {
            if guard.reusable_by_key.len() >= MAX_EVIDENCE_ENTRIES
                && !guard.reusable_by_key.contains_key(&reuse_key)
            {
                if let Some(evicted_key) = guard.reusable_by_key.keys().next().cloned() {
                    guard.reusable_by_key.remove(&evicted_key);
                    guard.reusable_checksums.remove(&evicted_key);
                }
            }
            guard
                .reusable_checksums
                .insert(reuse_key.clone(), record.checksum.clone());
            guard.reusable_by_key.insert(reuse_key, record.clone());
        } else {
            guard.reusable_by_key.remove(&reuse_key);
            guard.reusable_checksums.remove(&reuse_key);
        }
        guard
            .latest_by_scope
            .insert(record.scope.clone(), record.clone());
        if guard.history.len() >= MAX_EVIDENCE_ENTRIES {
            let _evicted = guard.history.pop_front();
        }
        guard.history.push_back(record.clone());
        Ok(record)
    }

    /// Import an externally serialized [`VerificationEvidence`] record, verifying its checksum
    /// and marking `local_origin = false` so external records cannot qualify for unverified reuse.
    pub fn import_external(&self, mut record: VerificationEvidence) -> Result<(), InsightError> {
        record.local_origin = false;
        record.validate()?;
        let mut guard = self
            .inner
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .latest_by_scope
            .insert(record.scope.clone(), record.clone());
        if guard.history.len() >= MAX_EVIDENCE_ENTRIES {
            let _evicted = guard.history.pop_front();
        }
        guard.history.push_back(record);
        Ok(())
    }

    /// Look up the latest verification record for `scope`, returning `None` if absent or corrupt.
    pub fn latest(&self, scope: &str) -> Option<VerificationEvidence> {
        let guard = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let record = guard.latest_by_scope.get(scope)?.clone();
        record.validate().ok()?;
        Some(record)
    }

    /// Return `Some(record)` iff a locally attested passing **discovered/gate** verification run
    /// matches `scope`, `revision`, and `selection_hash`. Command-only and external records are
    /// NEVER eligible for reuse.
    pub fn is_locally_reusable(
        &self,
        scope: &str,
        revision: &str,
        selection_hash: &str,
    ) -> Option<VerificationEvidence> {
        let guard = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let key = (
            scope.to_owned(),
            revision.to_owned(),
            selection_hash.to_owned(),
        );
        let record = guard.reusable_by_key.get(&key)?;
        let expected_local = guard.reusable_checksums.get(&key)?;
        if !record.local_origin
            || !record.passed
            || record.evidence_kind == VerificationEvidenceKind::CommandOnly
            || record.revision != revision
            || record.selection_hash != selection_hash
            || &record.checksum != expected_local
        {
            return None;
        }
        record.validate().ok()?;
        Some(record.clone())
    }

    /// Return chronological verification history (bounded by [`MAX_EVIDENCE_ENTRIES`]).
    pub fn history(&self) -> Vec<VerificationEvidence> {
        let guard = self
            .inner
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.history.iter().cloned().collect()
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}
