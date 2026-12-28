//! Per-checker diagnostic format parsers with fail-closed incompleteness detection.

use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;

use super::{
    CleanseDiagnostic, CleanseSeverity, DiagnosticParseInput, map_severity, normalize_project_file,
};
use crate::error::sanitize_output_text;

pub(super) fn parse_rust_json_checked(
    input: &DiagnosticParseInput<'_>,
) -> (Vec<CleanseDiagnostic>, bool, Option<String>) {
    let mut out = Vec::new();
    let mut bad_lines = 0usize;
    for line in input.stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            bad_lines = bad_lines.saturating_add(1);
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
    let incomplete = bad_lines > 0;
    let reason = incomplete.then(|| format!("{bad_lines} malformed cargo JSON line(s)"));
    (out, incomplete, reason)
}

pub(super) fn parse_rust_test_checked(
    input: &DiagnosticParseInput<'_>,
) -> (Vec<CleanseDiagnostic>, bool, Option<String>) {
    let (mut out, incomplete, reason) = parse_rust_json_checked(input);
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
    (out, incomplete, reason)
}

pub(super) fn parse_ruff_json_checked(
    input: &DiagnosticParseInput<'_>,
) -> (Vec<CleanseDiagnostic>, bool, Option<String>) {
    let trimmed = input.stdout.trim();
    if trimmed.is_empty() {
        return (Vec::new(), false, None);
    }
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed) else {
        return (
            Vec::new(),
            true,
            Some("malformed or non-array ruff JSON output".to_owned()),
        );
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
    (out, false, None)
}

pub(super) fn parse_pyright_json_checked(
    input: &DiagnosticParseInput<'_>,
) -> (Vec<CleanseDiagnostic>, bool, Option<String>) {
    let trimmed = input.stdout.trim();
    if trimmed.is_empty() {
        return (Vec::new(), false, None);
    }
    let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
        return (
            Vec::new(),
            true,
            Some("malformed pyright JSON output".to_owned()),
        );
    };
    let Some(items) = value.get("generalDiagnostics").and_then(Value::as_array) else {
        return (
            Vec::new(),
            true,
            Some("pyright JSON missing `generalDiagnostics` array".to_owned()),
        );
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
    (out, false, None)
}

pub(super) fn parse_eslint_json_checked(
    input: &DiagnosticParseInput<'_>,
) -> (Vec<CleanseDiagnostic>, bool, Option<String>) {
    let trimmed = input.stdout.trim();
    if trimmed.is_empty() {
        return (Vec::new(), false, None);
    }
    let Ok(Value::Array(files)) = serde_json::from_str::<Value>(trimmed) else {
        return (
            Vec::new(),
            true,
            Some("malformed or non-array eslint JSON output".to_owned()),
        );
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
    (out, false, None)
}

pub(super) fn parse_biome_json_checked(
    input: &DiagnosticParseInput<'_>,
) -> (Vec<CleanseDiagnostic>, bool, Option<String>) {
    let trimmed = input.stdout.trim();
    if trimmed.is_empty() {
        return (Vec::new(), false, None);
    }
    let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
        return (
            Vec::new(),
            true,
            Some("malformed biome JSON output".to_owned()),
        );
    };
    let Some(items) = value.get("diagnostics").and_then(Value::as_array) else {
        return (
            Vec::new(),
            true,
            Some("biome JSON missing `diagnostics` array".to_owned()),
        );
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
    (out, false, None)
}

pub(super) fn parse_shellcheck_json_checked(
    input: &DiagnosticParseInput<'_>,
) -> (Vec<CleanseDiagnostic>, bool, Option<String>) {
    let trimmed = input.stdout.trim();
    if trimmed.is_empty() {
        return (Vec::new(), false, None);
    }
    let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed) else {
        return (
            Vec::new(),
            true,
            Some("malformed or non-array shellcheck JSON output".to_owned()),
        );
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
    (out, false, None)
}

pub(super) fn parse_generic_lines(input: &DiagnosticParseInput<'_>) -> Vec<CleanseDiagnostic> {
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
