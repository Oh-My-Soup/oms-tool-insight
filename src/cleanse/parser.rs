//! Multi-checker diagnostic parser and incremental stream framing for `cleanse` and `verify`.

mod formats;

use std::{collections::BTreeSet, path::Path};

use formats::{
    parse_biome_json_checked, parse_eslint_json_checked, parse_generic_lines,
    parse_pyright_json_checked, parse_ruff_json_checked, parse_rust_json_checked,
    parse_rust_test_checked, parse_shellcheck_json_checked,
};
use oms_contracts::RelativeResourcePath;
use serde::{Deserialize, Serialize};

use crate::limits::{HARD_MAX_CAPTURE_BYTES, MAX_CLEANSE_DIAGNOSTICS};

/// Normalized severity level across language checker formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanseSeverity {
    /// Blocking compiler, type, or test failure.
    Error,
    /// Non-blocking lint or compiler warning.
    Warning,
    /// Advisory informational note.
    Info,
}

/// One normalized actionable diagnostic produced by a project checker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CleanseDiagnostic {
    /// Checker label or command identifier that emitted this diagnostic.
    pub checker: String,
    /// Workspace-relative file path when known (`None` for project-level diagnostics).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// 1-based start line number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<u32>,
    /// 1-based start column number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub column: Option<u32>,
    /// Optional rule or compiler error code (e.g. `E0308`, `F401`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Normalized severity.
    pub severity: CleanseSeverity,
    /// Scrubbed human-readable diagnostic message.
    pub message: String,
    /// Optional suggested fix text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggestion: Option<String>,
}

/// Supported checker output formats understood by [`DiagnosticParser`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ParserKind {
    /// Cargo JSON compiler messages (`--message-format=json`).
    RustJson,
    /// Cargo/rustc test failure lines (`test ... FAILED`).
    RustTest,
    /// Go compiler and `go vet` diagnostics.
    Go,
    /// Ruff JSON diagnostic array.
    RuffJson,
    /// Pyright JSON report (`generalDiagnostics`).
    PyrightJson,
    /// Mypy line diagnostics.
    Mypy,
    /// `ESLint` JSON report array.
    EslintJson,
    /// Biome JSON diagnostics (`diagnostics`).
    BiomeJson,
    /// `ShellCheck` JSON array.
    ShellcheckJson,
    /// Generic `file:line:col: severity: message` fallback format.
    Generic,
}

impl ParserKind {
    /// Whether `stdout` should be framed along complete JSON documents during streaming parsing.
    pub const fn stdout_is_json(self) -> bool {
        matches!(
            self,
            Self::RustJson
                | Self::RuffJson
                | Self::PyrightJson
                | Self::EslintJson
                | Self::BiomeJson
                | Self::ShellcheckJson
        )
    }

    /// Infer a suitable [`ParserKind`] from a shell/checker command line.
    pub fn infer_from_command(command: &str) -> Self {
        let lower = command.to_ascii_lowercase();
        if lower.contains("cargo test") {
            Self::RustTest
        } else if lower.contains("cargo") && lower.contains("json") {
            Self::RustJson
        } else if lower.contains("ruff") && lower.contains("json") {
            Self::RuffJson
        } else if lower.contains("eslint") && lower.contains("json") {
            Self::EslintJson
        } else if lower.contains("biome") && lower.contains("json") {
            Self::BiomeJson
        } else if lower.contains("pyright") && lower.contains("json") {
            Self::PyrightJson
        } else if lower.contains("mypy") {
            Self::Mypy
        } else if lower.contains("shellcheck") && lower.contains("json") {
            Self::ShellcheckJson
        } else if lower.contains("go vet")
            || lower.contains("go test")
            || lower.contains("go build")
        {
            Self::Go
        } else {
            Self::Generic
        }
    }
}

/// Checker output context supplied to [`DiagnosticParser::parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticParseInput<'input> {
    /// Checker identifier or label.
    pub checker: &'input str,
    /// Project root directory used to normalize absolute paths into workspace-relative paths.
    pub project_root: &'input Path,
    /// Checker working directory (may be a subdirectory beneath `project_root`).
    pub checker_cwd: &'input Path,
    /// Captured `stdout` text.
    pub stdout: &'input str,
    /// Captured `stderr` text.
    pub stderr: &'input str,
}

/// Deterministic deduplication key for a [`CleanseDiagnostic`].
pub fn diagnostic_key(diag: &CleanseDiagnostic) -> String {
    format!(
        "{}|{}|{}|{}|{}|{}",
        diag.file.as_deref().unwrap_or(""),
        diag.line.unwrap_or(0),
        diag.column.unwrap_or(0),
        diag.code.as_deref().unwrap_or(""),
        match diag.severity {
            CleanseSeverity::Error => "error",
            CleanseSeverity::Warning => "warning",
            CleanseSeverity::Info => "info",
        },
        diag.message
    )
}

/// Structured outcome returned by [`DiagnosticParser::parse_checked`], surfacing parser
/// incompleteness (malformed JSON, unexpected schema, or capped diagnostics) fail-closed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiagnosticParseOutcome {
    /// Parsed and deduplicated diagnostics (capped at [`MAX_CLEANSE_DIAGNOSTICS`]).
    pub diagnostics: Vec<CleanseDiagnostic>,
    /// `true` when structured output could not be parsed completely or diagnostics were capped.
    pub incomplete: bool,
    /// Optional human-readable explanation when [`Self::incomplete`] is `true`.
    pub reason: Option<String>,
}

/// Multi-format checker diagnostic parser normalizing paths inside the project root.
#[derive(Debug, Default, Clone, Copy)]
pub struct DiagnosticParser;

impl DiagnosticParser {
    /// Parse checker output according to `kind`, deduplicating and capping at
    /// [`MAX_CLEANSE_DIAGNOSTICS`].
    pub fn parse(kind: ParserKind, input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
        Self::parse_checked(kind, input).diagnostics
    }

    /// Parse checker output according to `kind` while reporting any malformed JSON, unexpected
    /// schema, or diagnostic-cap truncation via [`DiagnosticParseOutcome::incomplete`].
    pub fn parse_checked(
        kind: ParserKind,
        input: &DiagnosticParseInput<'_>,
    ) -> DiagnosticParseOutcome {
        let (mut parsed, mut incomplete, mut reason) = match kind {
            ParserKind::RustJson => parse_rust_json_checked(input),
            ParserKind::RustTest => parse_rust_test_checked(input),
            ParserKind::RuffJson => parse_ruff_json_checked(input),
            ParserKind::PyrightJson => parse_pyright_json_checked(input),
            ParserKind::EslintJson => parse_eslint_json_checked(input),
            ParserKind::BiomeJson => parse_biome_json_checked(input),
            ParserKind::ShellcheckJson => parse_shellcheck_json_checked(input),
            ParserKind::Go | ParserKind::Mypy | ParserKind::Generic => {
                (parse_generic_lines(input), false, None)
            }
        };
        if parsed.is_empty() && kind != ParserKind::Generic {
            parsed = parse_generic_lines(input);
        }
        let (diagnostics, cap_hit) = Self::deduplicate_checked(parsed);
        if cap_hit {
            incomplete = true;
            if reason.is_none() {
                reason = Some(format!(
                    "diagnostic count exceeded cap of {MAX_CLEANSE_DIAGNOSTICS}"
                ));
            }
        }
        DiagnosticParseOutcome {
            diagnostics,
            incomplete,
            reason,
        }
    }

    /// Deduplicate diagnostics across checkers while preserving order and enforcing
    /// [`MAX_CLEANSE_DIAGNOSTICS`].
    pub fn deduplicate(diagnostics: Vec<CleanseDiagnostic>) -> Vec<CleanseDiagnostic> {
        Self::deduplicate_checked(diagnostics).0
    }

    /// Deduplicate diagnostics and also return `true` when additional distinct diagnostics were
    /// dropped due to [`MAX_CLEANSE_DIAGNOSTICS`].
    pub fn deduplicate_checked(
        diagnostics: Vec<CleanseDiagnostic>,
    ) -> (Vec<CleanseDiagnostic>, bool) {
        deduplicate_diagnostics_checked(diagnostics)
    }
}

/// Incremental streaming parser for long-running checkers.
///
/// Cuts incoming chunks cleanly along line boundaries (and balanced JSON document boundaries for
/// JSON-emitting checkers) so partial output can be dispatched before the checker exits.
#[derive(Debug)]
pub struct StreamDiagnosticParser {
    kind: ParserKind,
    checker: String,
    project_root: std::path::PathBuf,
    checker_cwd: std::path::PathBuf,
    stdout_buf: String,
    stderr_buf: String,
    seen: BTreeSet<String>,
}

impl StreamDiagnosticParser {
    /// Create a streaming parser bound to `kind` and checker context.
    pub fn new(
        kind: ParserKind,
        checker: impl Into<String>,
        project_root: std::path::PathBuf,
        checker_cwd: std::path::PathBuf,
    ) -> Self {
        Self {
            kind,
            checker: checker.into(),
            project_root,
            checker_cwd,
            stdout_buf: String::new(),
            stderr_buf: String::new(),
            seen: BTreeSet::new(),
        }
    }

    /// Feed incremental `stdout` and `stderr` chunks, returning newly completed deduplicated
    /// diagnostics. Enforces [`HARD_MAX_CAPTURE_BYTES`] per stream buffer so unframed or unclosed
    /// JSON streams cannot grow memory unboundedly (`CS-37`).
    pub fn push(&mut self, stdout_chunk: &str, stderr_chunk: &str) -> Vec<CleanseDiagnostic> {
        append_bounded_stream_chunk(&mut self.stdout_buf, stdout_chunk, HARD_MAX_CAPTURE_BYTES);
        append_bounded_stream_chunk(&mut self.stderr_buf, stderr_chunk, HARD_MAX_CAPTURE_BYTES);

        let stdout_ready = if self.kind.stdout_is_json() {
            take_complete_json_prefix(&mut self.stdout_buf)
        } else {
            take_complete_lines(&mut self.stdout_buf)
        };
        let stderr_ready = take_complete_lines(&mut self.stderr_buf);

        // If an unframed stream fills the entire buffer cap without a delimiter, discard it
        // cleanly so subsequent chunks remain bounded (`CS-37`).
        if self.stdout_buf.len() >= HARD_MAX_CAPTURE_BYTES {
            self.stdout_buf.clear();
        }
        if self.stderr_buf.len() >= HARD_MAX_CAPTURE_BYTES {
            self.stderr_buf.clear();
        }

        if stdout_ready.is_empty() && stderr_ready.is_empty() {
            return Vec::new();
        }
        self.parse_and_filter(&stdout_ready, &stderr_ready)
    }

    /// Return current buffered byte lengths `(stdout_bytes, stderr_bytes)`.
    pub const fn buffered_bytes(&self) -> (usize, usize) {
        (self.stdout_buf.len(), self.stderr_buf.len())
    }

    /// Flush any trailing buffered bytes after the checker closes its pipes.
    pub fn finish(&mut self) -> Vec<CleanseDiagnostic> {
        let stdout_tail = std::mem::take(&mut self.stdout_buf);
        let stderr_tail = std::mem::take(&mut self.stderr_buf);
        if stdout_tail.is_empty() && stderr_tail.is_empty() {
            return Vec::new();
        }
        self.parse_and_filter(&stdout_tail, &stderr_tail)
    }

    fn parse_and_filter(&mut self, stdout: &str, stderr: &str) -> Vec<CleanseDiagnostic> {
        let input = DiagnosticParseInput {
            checker: &self.checker,
            project_root: &self.project_root,
            checker_cwd: &self.checker_cwd,
            stdout,
            stderr,
        };
        let mut emitted = Vec::new();
        for diag in DiagnosticParser::parse(self.kind, &input) {
            if self.seen.len() >= MAX_CLEANSE_DIAGNOSTICS {
                break;
            }
            let key = diagnostic_key(&diag);
            if self.seen.insert(key) {
                emitted.push(diag);
            }
        }
        emitted
    }
}

fn take_complete_lines(buffer: &mut String) -> String {
    let Some(last_nl) = buffer.rfind('\n') else {
        return String::new();
    };
    let split_pos = last_nl.saturating_add(1);
    let remainder = buffer
        .split_at_checked(split_pos)
        .map_or_else(String::new, |(_, tail)| tail.to_owned());
    let ready = buffer
        .split_at_checked(split_pos)
        .map_or_else(String::new, |(head, _)| head.to_owned());
    *buffer = remainder;
    ready
}

fn take_complete_json_prefix(buffer: &mut String) -> String {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut in_doc = false;
    let mut line_has_text = false;
    let mut safe_cut = 0usize;

    for (offset, ch) in buffer.char_indices() {
        if !in_doc {
            if ch == '\n' {
                safe_cut = offset.saturating_add(1);
                line_has_text = false;
            } else if !line_has_text && (ch == '{' || ch == '[') {
                in_doc = true;
                depth = 1;
                in_string = false;
                escaped = false;
            } else if ch != ' ' && ch != '\t' && ch != '\r' {
                line_has_text = true;
            }
            continue;
        }
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' | '[' => depth = depth.saturating_add(1),
            '}' | ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    in_doc = false;
                }
            }
            _ => {}
        }
    }

    if safe_cut == 0 {
        return String::new();
    }
    let ready = buffer
        .split_at_checked(safe_cut)
        .map_or_else(String::new, |(head, _)| head.to_owned());
    let remainder = buffer
        .split_at_checked(safe_cut)
        .map_or_else(String::new, |(_, tail)| tail.to_owned());
    *buffer = remainder;
    ready
}

fn deduplicate_diagnostics_checked(
    diagnostics: Vec<CleanseDiagnostic>,
) -> (Vec<CleanseDiagnostic>, bool) {
    let mut seen = BTreeSet::new();
    let mut unique = Vec::new();
    let mut truncated = false;
    for diag in diagnostics {
        if !seen.insert(diagnostic_key(&diag)) {
            continue;
        }
        if unique.len() >= MAX_CLEANSE_DIAGNOSTICS {
            truncated = true;
            break;
        }
        unique.push(diag);
    }
    (unique, truncated)
}

fn append_bounded_stream_chunk(buffer: &mut String, chunk: &str, cap_bytes: usize) {
    let remaining = cap_bytes.saturating_sub(buffer.len());
    if remaining == 0 || chunk.is_empty() {
        return;
    }
    let slice = crate::error::truncate_utf8_bytes(chunk, remaining);
    buffer.push_str(slice);
}

pub(super) fn normalize_project_file(
    raw_file: &str,
    project_root: &Path,
    checker_cwd: &Path,
) -> Option<String> {
    let trimmed = raw_file.trim();
    if trimmed.is_empty() {
        return None;
    }
    let slash_file = trimmed.replace('\\', "/");
    let slash_root = project_root
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_owned();
    let slash_cwd = checker_cwd
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_owned();

    let candidate = Path::new(&slash_file);
    let is_rooted = candidate.is_absolute()
        || candidate.has_root()
        || slash_file.starts_with('/')
        || has_windows_drive_prefix(&slash_file);

    let relative = if is_rooted {
        strip_normalized_path_prefix(&slash_file, &slash_root)?.to_owned()
    } else if let Some(prefix) = strip_normalized_path_prefix(&slash_cwd, &slash_root) {
        if prefix.is_empty() {
            slash_file
        } else {
            format!("{prefix}/{slash_file}")
        }
    } else {
        slash_file
    };
    let cleaned = relative.strip_prefix("./").unwrap_or(&relative);
    RelativeResourcePath::parse(cleaned)
        .ok()
        .filter(|parsed| !parsed.is_root())
        .map(|parsed| parsed.as_str().to_owned())
}

fn has_windows_drive_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2
        && bytes.first().is_some_and(u8::is_ascii_alphabetic)
        && bytes.get(1) == Some(&b':')
}

fn strip_normalized_path_prefix<'input>(path: &'input str, prefix: &str) -> Option<&'input str> {
    if prefix.is_empty() {
        return None;
    }
    let matches_prefix = if cfg!(windows) {
        path.len() >= prefix.len()
            && path
                .get(..prefix.len())
                .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
    } else {
        path.starts_with(prefix)
    };
    if !matches_prefix {
        return None;
    }
    let rest = path.split_at_checked(prefix.len())?.1;
    if rest.is_empty() {
        Some("")
    } else {
        rest.strip_prefix('/')
    }
}

pub(super) fn map_severity(raw: &str) -> CleanseSeverity {
    match raw.trim().to_ascii_lowercase().as_str() {
        "error" | "fatal" | "fail" | "failed" | "2" => CleanseSeverity::Error,
        "warning" | "warn" | "1" => CleanseSeverity::Warning,
        _ => CleanseSeverity::Info,
    }
}
