//! Typed errors, secret redaction, token estimation, and UTF-8 safe truncation for
//! `oms-tool-insight`.

use std::sync::OnceLock;

use oms_confinement::ConfinementError;
use oms_contracts::ContractError;
use oms_platform_fs_safe::{FsSafeError, WorkspacePathError};
use oms_sdk::SdkError;
use regex::Regex;
use thiserror::Error;

/// Replacement marker inserted when sensitive credentials are scrubbed from diagnostics or logs.
pub const REDACTED_MARKER: &str = "[REDACTED]";

/// Maximum length of a diagnostic snippet embedded inside an error message.
pub const MAX_ERROR_DIAGNOSTIC_BYTES: usize = 2048;

/// Typed error enum returned across `oms-tool-insight` subsystems.
#[derive(Debug, Error)]
pub enum InsightError {
    /// Required capability grant was missing, empty, or out of scope (fail-closed).
    #[error("capability denied: {reason}")]
    CapabilityDenied {
        /// Human-readable denial reason.
        reason: String,
    },

    /// Caller supplied malformed or out-of-range arguments.
    #[error("invalid argument `{field}`: {reason}")]
    InvalidArgument {
        /// Argument or field name.
        field: String,
        /// Validation failure explanation.
        reason: String,
    },

    /// Requested symbol, file, or artifact was not found.
    #[error("not found: {target}")]
    NotFound {
        /// Missing target description.
        target: String,
    },

    /// A configured resource cap was exceeded.
    #[error("resource limit `{limit_name}` exceeded (cap: {limit}, observed: {observed})")]
    LimitExceeded {
        /// Name of the enforced resource bound.
        limit_name: &'static str,
        /// Configured hard cap.
        limit: usize,
        /// Observed size or count.
        observed: usize,
    },

    /// Path attempted to escape workspace confinement or traversed a forbidden symlink.
    #[error("workspace confinement violation: {reason}")]
    WorkspaceEscape {
        /// Confinement failure detail.
        reason: String,
    },

    /// Subprocess execution under `oms-confinement` failed or was refused.
    #[error("confined execution failed: {reason}")]
    Confinement {
        /// Sanitized confinement diagnostic.
        reason: String,
    },

    /// Operation exceeded its wall-clock deadline.
    #[error("operation timed out after {timeout_ms} ms: {context}")]
    TimedOut {
        /// Operation label.
        context: String,
        /// Elapsed timeout in milliseconds.
        timeout_ms: u64,
    },

    /// Operation was cancelled via cooperative cancellation signal.
    #[error("operation cancelled: {context}")]
    Cancelled {
        /// Operation label.
        context: String,
    },

    /// Underlying OMS SDK error propagated from a capability broker or HTTP broker.
    #[error("sdk error: {0}")]
    Sdk(#[from] SdkError),

    /// Underlying OMS contract validation error.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Confined filesystem error from `oms-platform-fs-safe`.
    #[error("confined filesystem error: {0}")]
    FsSafe(#[from] FsSafeError),

    /// Workspace boundary validation error.
    #[error("workspace boundary error: {0}")]
    WorkspacePath(#[from] WorkspacePathError),

    /// Confined process error.
    #[error("confinement error: {0}")]
    ConfinementInner(#[from] ConfinementError),

    /// Protocol state machine violation (for example, approving an unreviewed draft).
    #[error("protocol violation: {reason}")]
    ProtocolViolation {
        /// Description of the violated state transition.
        reason: String,
    },

    /// Underlying I/O failure with scrubbed context.
    #[error("io failure ({context}): {detail}")]
    Io {
        /// Operation context.
        context: String,
        /// Scrubbed error detail.
        detail: String,
    },
}

impl InsightError {
    /// Construct an [`Self::InvalidArgument`] error.
    pub fn invalid_argument(field: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::InvalidArgument {
            field: field.into(),
            reason: sanitize_output_text(&reason.into()),
        }
    }

    /// Construct a [`Self::CapabilityDenied`] error.
    pub fn capability_denied(reason: impl Into<String>) -> Self {
        Self::CapabilityDenied {
            reason: sanitize_output_text(&reason.into()),
        }
    }

    /// Construct a [`Self::NotFound`] error.
    pub fn not_found(target: impl Into<String>) -> Self {
        Self::NotFound {
            target: sanitize_output_text(&target.into()),
        }
    }

    /// Construct a [`Self::WorkspaceEscape`] error.
    pub fn workspace_escape(reason: impl Into<String>) -> Self {
        Self::WorkspaceEscape {
            reason: sanitize_output_text(&reason.into()),
        }
    }

    /// Construct a [`Self::ProtocolViolation`] error.
    pub fn protocol_violation(reason: impl Into<String>) -> Self {
        Self::ProtocolViolation {
            reason: sanitize_output_text(&reason.into()),
        }
    }

    /// Construct a scrubbed [`Self::Io`] error from any displayable error.
    pub fn io(context: impl Into<String>, detail: &impl std::fmt::Display) -> Self {
        let raw = detail.to_string();
        let scrubbed = sanitize_output_text(&raw);
        let bounded = truncate_utf8_bytes(&scrubbed, MAX_ERROR_DIAGNOSTIC_BYTES);
        Self::Io {
            context: context.into(),
            detail: bounded.to_owned(),
        }
    }
}

impl From<InsightError> for SdkError {
    fn from(error: InsightError) -> Self {
        match error {
            InsightError::CapabilityDenied { reason }
            | InsightError::WorkspaceEscape { reason }
            | InsightError::Confinement { reason } => Self::CapabilityDenied(reason),
            InsightError::InvalidArgument { field, reason } => {
                Self::InvalidArgument(format!("{field}: {reason}"))
            }
            InsightError::NotFound { target } => Self::NotFound(target),
            InsightError::TimedOut {
                context,
                timeout_ms,
            } => Self::TimedOut(format!("{context} timed out after {timeout_ms} ms")),
            InsightError::Cancelled { context } => Self::Cancelled(context),
            InsightError::Sdk(sdk_error) => sdk_error,
            InsightError::Contract(contract_error) => Self::Contract(contract_error),
            InsightError::ConfinementInner(confinement_error) => {
                Self::CapabilityDenied(confinement_error.to_string())
            }
            InsightError::FsSafe(fs_error) => Self::CapabilityDenied(fs_error.to_string()),
            InsightError::WorkspacePath(path_error) => {
                Self::InvalidArgument(path_error.to_string())
            }
            InsightError::LimitExceeded { .. } | InsightError::ProtocolViolation { .. } => {
                Self::InvalidArgument(error.to_string())
            }
            InsightError::Io { .. } => Self::Internal(error.to_string()),
        }
    }
}

/// Scrub common API keys, bearer/basic tokens, JWTs, quoted/unquoted KV secrets, private key
/// blocks (including truncated PEM blocks), and URL credentials from text (`CS-55`).
pub fn scrub_secrets(input: &str) -> String {
    static PATTERNS: OnceLock<Vec<(Regex, ScrubMode)>> = OnceLock::new();
    let regexes = PATTERNS.get_or_init(|| {
        let specs: &[(&str, ScrubMode)] = &[
            // Authorization bearer/basic headers (allowing repeated spaces or tabs)
            (
                r"(?i)\b(authorization\s*[:=]\s*(?:bearer|basic)[ \t]+)[^\s,;'\x22}]+",
                ScrubMode::KeepGroup1,
            ),
            // Standalone Bearer / Basic tokens with arbitrary horizontal whitespace
            (
                r"(?i)\b((?:bearer|basic)[ \t]+)[A-Za-z0-9._~+/=-]{8,}",
                ScrubMode::KeepGroup1,
            ),
            // Common vendor key prefixes (OpenAI, Anthropic, GitHub, AWS AKIA/ASIA, Slack, Google)
            (r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}", ScrubMode::ReplaceWhole),
            (r"\bgh[pousr]_[A-Za-z0-9]{20,}", ScrubMode::ReplaceWhole),
            (r"\bgithub_pat_[A-Za-z0-9_]{20,}", ScrubMode::ReplaceWhole),
            (r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b", ScrubMode::ReplaceWhole),
            (r"\bxox[baprs]-[A-Za-z0-9-]{16,}", ScrubMode::ReplaceWhole),
            (r"\bAIza[0-9A-Za-z_-]{30,}", ScrubMode::ReplaceWhole),
            (
                r"\b(?:glpat-[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,})",
                ScrubMode::ReplaceWhole,
            ),
            // Three-segment JWTs
            (
                r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
                ScrubMode::ReplaceWhole,
            ),
            // Quoted or unquoted JSON / KV secret assignments
            (
                r#"(?i)(["']?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|secret[_-]?key|password|passwd|token|secret)["']?\s*[:=]\s*["']?)[^\s"',;}\]]{6,}"#,
                ScrubMode::KeepGroup1,
            ),
            // Embedded user:pass@ in URLs (any scheme)
            (
                r"(?i)([a-z][a-z0-9+.-]*://[^/\s:@]+:)[^/\s@]+(@)",
                ScrubMode::KeepGroup1And2,
            ),
            // Complete PEM private key blocks
            (
                r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
                ScrubMode::ReplaceWhole,
            ),
            // Truncated PEM private key blocks missing an END trailer
            (
                r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*",
                ScrubMode::ReplaceWhole,
            ),
        ];
        specs
            .iter()
            .filter_map(|(pattern, mode)| Regex::new(pattern).ok().map(|re| (re, *mode)))
            .collect()
    });

    let mut sanitized = input.to_owned();
    for (regex, mode) in regexes {
        sanitized = match mode {
            ScrubMode::ReplaceWhole => regex.replace_all(&sanitized, REDACTED_MARKER).into_owned(),
            ScrubMode::KeepGroup1 => regex
                .replace_all(&sanitized, format!("${{1}}{REDACTED_MARKER}"))
                .into_owned(),
            ScrubMode::KeepGroup1And2 => regex
                .replace_all(&sanitized, format!("${{1}}{REDACTED_MARKER}${{2}}"))
                .into_owned(),
        };
    }
    sanitized
}

#[derive(Debug, Clone, Copy)]
enum ScrubMode {
    ReplaceWhole,
    KeepGroup1,
    KeepGroup1And2,
}

/// Strip terminal escape/OSC/bidi control sequences AND scrub secrets (`CS-55`) prior to emitting
/// tool output or details.
///
/// Terminal escapes are stripped **before** secret scrubbing so ANSI SGR codes (e.g.
/// `\x1b[31mBearer ...`) cannot defeat word boundaries or split secret prefixes.
pub fn sanitize_output_text(input: &str) -> String {
    scrub_secrets(&oms_sdk::sanitize_terminal_text(input))
}

/// Recursively sanitize every string value and object key inside a JSON value (`CS-55`),
/// stripping terminal escapes/OSC/bidi controls and redacting secrets before emitting
/// structured `details_json` payloads.
pub fn sanitize_json_value(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::String(text) => serde_json::Value::String(sanitize_output_text(&text)),
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(sanitize_json_value).collect())
        }
        serde_json::Value::Object(map) => {
            let mut sanitized = serde_json::Map::with_capacity(map.len());
            for (raw_key, raw_val) in map {
                let base_key = sanitize_output_text(&raw_key);
                let mut final_key = base_key.clone();
                let mut suffix = 2usize;
                while sanitized.contains_key(&final_key) {
                    final_key = format!("{base_key}#{suffix}");
                    suffix = suffix.saturating_add(1);
                }
                sanitized.insert(final_key, sanitize_json_value(raw_val));
            }
            serde_json::Value::Object(sanitized)
        }
        other @ (serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)) => other,
    }
}

/// Truncate `text` cleanly at a UTF-8 character boundary so the returned slice has length
/// `<= max_bytes`.
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut boundary = 0usize;
    for (offset, ch) in text.char_indices() {
        let next = offset.saturating_add(ch.len_utf8());
        if next > max_bytes {
            break;
        }
        boundary = next;
    }
    text.split_at_checked(boundary).map_or("", |(head, _)| head)
}

/// Deterministic lightweight token estimator (`~4` bytes per token with word boundary floor)
/// used for bounded report packing across tools without external tokenizer dependencies.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let byte_est = text.len().saturating_add(3) / 4;
    let word_est = text.split_whitespace().count();
    byte_est.max(word_est).max(1)
}

/// Convert a bounded `usize` into `f64` without lossy raw `as` casts.
pub fn bounded_usize_to_f64(value: usize) -> f64 {
    u32::try_from(value).map_or_else(|_| f64::from(u32::MAX), f64::from)
}

/// Convert a bounded `u64` into `f64` without lossy raw `as` casts.
pub fn bounded_u64_to_f64(value: u64) -> f64 {
    u32::try_from(value).map_or_else(|_| f64::from(u32::MAX), f64::from)
}
