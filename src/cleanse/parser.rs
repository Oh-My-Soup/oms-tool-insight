//! Multi-checker diagnostic parser and incremental stream framing for `cleanse` and `verify`.

use std::{collections::BTreeSet, path::Path, sync::OnceLock};

use oms_contracts::RelativeResourcePath;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    error::sanitize_output_text,
    limits::{HARD_MAX_CAPTURE_BYTES, MAX_CLEANSE_DIAGNOSTICS},
};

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

/// Multi-format checker diagnostic parser normalizing paths inside the project root.
#[derive(Debug, Default, Clone, Copy)]
pub struct DiagnosticParser;

impl DiagnosticParser {
    /// Parse checker output according to `kind`, deduplicating and capping at
    /// [`MAX_CLEANSE_DIAGNOSTICS`].
    pub fn parse(kind: ParserKind, input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
        let mut parsed = match kind {
            ParserKind::RustJson => parse_rust_json(input),
            ParserKind::RustTest => parse_rust_test(input),
            ParserKind::RuffJson => parse_ruff_json(input),
            ParserKind::PyrightJson => parse_pyright_json(input),
            ParserKind::EslintJson => parse_eslint_json(input),
            ParserKind::BiomeJson => parse_biome_json(input),
            ParserKind::ShellcheckJson => parse_shellcheck_json(input),
            ParserKind::Go | ParserKind::Mypy | ParserKind::Generic => parse_generic_lines(input),
        };
        if parsed.is_empty() && kind != ParserKind::Generic {
            parsed = parse_generic_lines(input);
        }
        deduplicate_diagnostics(parsed)
    }

    /// Deduplicate diagnostics across checkers while preserving order and enforcing
    /// [`MAX_CLEANSE_DIAGNOSTICS`].
    pub fn deduplicate(diagnostics: Vec<CleanseDiagnostic>) -> Vec<CleanseDiagnostic> {
        deduplicate_diagnostics(diagnostics)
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

fn deduplicate_diagnostics(diagnostics: Vec<CleanseDiagnostic>) -> Vec<CleanseDiagnostic> {
    let mut seen = BTreeSet::new();
    let mut unique = Vec::new();
    for diag in diagnostics {
        if unique.len() >= MAX_CLEANSE_DIAGNOSTICS {
            break;
        }
        if seen.insert(diagnostic_key(&diag)) {
            unique.push(diag);
        }
    }
    unique
}

fn append_bounded_stream_chunk(buffer: &mut String, chunk: &str, cap_bytes: usize) {
    let remaining = cap_bytes.saturating_sub(buffer.len());
    if remaining == 0 || chunk.is_empty() {
        return;
    }
    let slice = crate::error::truncate_utf8_bytes(chunk, remaining);
    buffer.push_str(slice);
}

fn normalize_project_file(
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

fn map_severity(raw: &str) -> CleanseSeverity {
    match raw.trim().to_ascii_lowercase().as_str() {
        "error" | "fatal" | "fail" | "failed" | "2" => CleanseSeverity::Error,
        "warning" | "warn" | "1" => CleanseSeverity::Warning,
        _ => CleanseSeverity::Info,
    }
}

fn parse_rust_json(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
    let mut out = Vec::new();
    for line in input.stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if value.get("reason").and_then(Value::as_str) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = value.get("message") else {
            continue;
        };
        let level = msg.get("level").and_then(Value::as_str).unwrap_or("error");
        if matches!(level, "note" | "help") {
            continue;
        }
        let text = msg
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if text.is_empty() || text.starts_with("aborting due to") || text.contains("generated ") {
            continue;
        }
        let code = msg
            .get("code")
            .and_then(|obj| obj.get("code"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let primary_span = msg
            .get("spans")
            .and_then(Value::as_array)
            .and_then(|spans| {
                spans
                    .iter()
                    .find(|span| {
                        span.get("is_primary")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                    })
                    .or_else(|| spans.first())
            });
        let file = primary_span
            .and_then(|span| span.get("file_name"))
            .and_then(Value::as_str)
            .and_then(|raw| normalize_project_file(raw, input.project_root, input.checker_cwd));
        let line_no = primary_span
            .and_then(|span| span.get("line_start"))
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok());
        let col_no = primary_span
            .and_then(|span| span.get("column_start"))
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok());
        let suggestion = primary_span
            .and_then(|span| span.get("suggested_replacement"))
            .and_then(Value::as_str)
            .filter(|text_val| !text_val.is_empty())
            .map(sanitize_output_text);

        out.push(CleanseDiagnostic {
            checker: input.checker.to_owned(),
            file,
            line: line_no,
            column: col_no,
            code,
            severity: map_severity(level),
            message: sanitize_output_text(text),
            suggestion,
        });
    }
    out
}

fn parse_rust_test(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
    let mut out = parse_rust_json(input);
    for stream in [input.stdout, input.stderr] {
        for line in stream.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("test ") {
                if let Some(name) = rest.strip_suffix(" ... FAILED") {
                    out.push(CleanseDiagnostic {
                        checker: input.checker.to_owned(),
                        file: None,
                        line: None,
                        column: None,
                        code: Some("RUST_TEST".to_owned()),
                        severity: CleanseSeverity::Error,
                        message: sanitize_output_text(&format!("test failed: {}", name.trim())),
                        suggestion: None,
                    });
                }
            }
        }
    }
    out
}

fn parse_ruff_json(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(input.stdout.trim()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let message = item
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if message.is_empty() {
            continue;
        }
        let file = item
            .get("filename")
            .and_then(Value::as_str)
            .and_then(|raw| normalize_project_file(raw, input.project_root, input.checker_cwd));
        let loc = item.get("location");
        let line = loc
            .and_then(|obj| obj.get("row"))
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok());
        let column = loc
            .and_then(|obj| obj.get("column"))
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok());
        let code = item
            .get("code")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let suggestion = item
            .get("fix")
            .and_then(|obj| obj.get("message"))
            .and_then(Value::as_str)
            .map(sanitize_output_text);
        out.push(CleanseDiagnostic {
            checker: input.checker.to_owned(),
            file,
            line,
            column,
            code,
            severity: CleanseSeverity::Error,
            message: sanitize_output_text(message),
            suggestion,
        });
    }
    out
}

fn parse_pyright_json(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
    let Ok(value) = serde_json::from_str::<Value>(input.stdout.trim()) else {
        return Vec::new();
    };
    let Some(items) = value.get("generalDiagnostics").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let message = item
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if message.is_empty() {
            continue;
        }
        let file = item
            .get("file")
            .and_then(Value::as_str)
            .and_then(|raw| normalize_project_file(raw, input.project_root, input.checker_cwd));
        let start = item.get("range").and_then(|obj| obj.get("start"));
        let line = start
            .and_then(|obj| obj.get("line"))
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val.saturating_add(1)).ok());
        let column = start
            .and_then(|obj| obj.get("character"))
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val.saturating_add(1)).ok());
        let severity = item
            .get("severity")
            .and_then(Value::as_str)
            .map_or(CleanseSeverity::Error, map_severity);
        let code = item
            .get("rule")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        out.push(CleanseDiagnostic {
            checker: input.checker.to_owned(),
            file,
            line,
            column,
            code,
            severity,
            message: sanitize_output_text(message),
            suggestion: None,
        });
    }
    out
}

fn parse_eslint_json(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
    let Ok(Value::Array(files)) = serde_json::from_str::<Value>(input.stdout.trim()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in files {
        let file = entry
            .get("filePath")
            .and_then(Value::as_str)
            .and_then(|raw| normalize_project_file(raw, input.project_root, input.checker_cwd));
        let Some(messages) = entry.get("messages").and_then(Value::as_array) else {
            continue;
        };
        for msg in messages {
            let text = msg
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if text.is_empty() {
                continue;
            }
            let severity = match msg.get("severity").and_then(Value::as_u64) {
                Some(2) => CleanseSeverity::Error,
                Some(1) => CleanseSeverity::Warning,
                _ => CleanseSeverity::Info,
            };
            let line = msg
                .get("line")
                .and_then(Value::as_u64)
                .and_then(|val| u32::try_from(val).ok());
            let column = msg
                .get("column")
                .and_then(Value::as_u64)
                .and_then(|val| u32::try_from(val).ok());
            let code = msg
                .get("ruleId")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            out.push(CleanseDiagnostic {
                checker: input.checker.to_owned(),
                file: file.clone(),
                line,
                column,
                code,
                severity,
                message: sanitize_output_text(text),
                suggestion: None,
            });
        }
    }
    out
}

fn parse_biome_json(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
    let Ok(value) = serde_json::from_str::<Value>(input.stdout.trim()) else {
        return Vec::new();
    };
    let Some(items) = value.get("diagnostics").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let message = item
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if message.is_empty() {
            continue;
        }
        let file = item
            .get("location")
            .and_then(|loc| loc.get("path"))
            .and_then(|path_obj| path_obj.get("file"))
            .and_then(Value::as_str)
            .and_then(|raw| normalize_project_file(raw, input.project_root, input.checker_cwd));
        let severity = item
            .get("severity")
            .and_then(Value::as_str)
            .map_or(CleanseSeverity::Error, map_severity);
        let code = item
            .get("category")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        out.push(CleanseDiagnostic {
            checker: input.checker.to_owned(),
            file,
            line: None,
            column: None,
            code,
            severity,
            message: sanitize_output_text(message),
            suggestion: None,
        });
    }
    out
}

fn parse_shellcheck_json(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(input.stdout.trim()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let message = item
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if message.is_empty() {
            continue;
        }
        let file = item
            .get("file")
            .and_then(Value::as_str)
            .and_then(|raw| normalize_project_file(raw, input.project_root, input.checker_cwd));
        let line = item
            .get("line")
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok());
        let column = item
            .get("column")
            .and_then(Value::as_u64)
            .and_then(|val| u32::try_from(val).ok());
        let code = item
            .get("code")
            .and_then(Value::as_u64)
            .map(|num| format!("SC{num}"));
        let severity = item
            .get("level")
            .and_then(Value::as_str)
            .map_or(CleanseSeverity::Warning, map_severity);
        out.push(CleanseDiagnostic {
            checker: input.checker.to_owned(),
            file,
            line,
            column,
            code,
            severity,
            message: sanitize_output_text(message),
            suggestion: None,
        });
    }
    out
}

fn parse_generic_lines(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
    static GENERIC_RE: OnceLock<Option<Regex>> = OnceLock::new();
    let Some(regex) = GENERIC_RE
        .get_or_init(|| {
            Regex::new(
                r"^\s*([^\s:][^:\r\n]*):(\d+)(?::(\d+))?:\s*(?:(error|warning|warn|info|note)(?:\[([^\]]+)\])?:\s*)?(.+?)\s*$",
            )
            .ok()
        })
        .as_ref()
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for stream in [input.stdout, input.stderr] {
        for raw_line in stream.lines() {
            let Some(caps) = regex.captures(raw_line) else {
                continue;
            };
            let raw_file = caps.get(1).map_or("", |matched| matched.as_str());
            let Some(file) =
                normalize_project_file(raw_file, input.project_root, input.checker_cwd)
            else {
                continue;
            };
            let line = caps
                .get(2)
                .and_then(|matched| matched.as_str().parse::<u32>().ok());
            let column = caps
                .get(3)
                .and_then(|matched| matched.as_str().parse::<u32>().ok());
            let severity = caps.get(4).map_or(CleanseSeverity::Error, |matched| {
                map_severity(matched.as_str())
            });
            let code = caps.get(5).map(|matched| matched.as_str().to_owned());
            let message = caps.get(6).map_or("", |matched| matched.as_str()).trim();
            if message.is_empty() {
                continue;
            }
            out.push(CleanseDiagnostic {
                checker: input.checker.to_owned(),
                file: Some(file),
                line,
                column,
                code,
                severity,
                message: sanitize_output_text(message),
                suggestion: None,
            });
        }
    }
    out
}
