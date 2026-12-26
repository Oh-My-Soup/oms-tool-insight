//! Pure-Rust multi-language source graph, static import resolution, symbol declaration scanner,
//! reference lookup, and bounded report row packing for `insight` tools.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::Path,
    sync::OnceLock,
};

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::{
    error::{InsightError, estimate_tokens},
    workspace_fs::WorkspaceSnapshot,
};

/// Kind of top-level or member symbol declaration extracted from source text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    /// Function or method declaration.
    Function,
    /// Struct, class, trait, interface, enum, or type alias.
    Type,
    /// Module-level constant or static binding.
    Constant,
    /// Entire source file target.
    File,
}

impl SymbolKind {
    /// Human-readable label used in `slice` and `survey` headers.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Function => "function",
            Self::Type => "type",
            Self::Constant => "constant",
            Self::File => "file",
        }
    }
}

/// One symbol declaration located in an indexed [`SourceFile`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolDeclaration {
    /// Workspace-relative file path.
    pub file: String,
    /// Symbol name (`""` when targeting an entire file).
    pub name: String,
    /// Structural symbol kind.
    pub kind: SymbolKind,
    /// 1-based inclusive start line.
    pub start_line: usize,
    /// 1-based inclusive end line of the signature/header.
    pub signature_end_line: usize,
    /// 1-based inclusive end line of the declaration body.
    pub end_line: usize,
    /// Whether the declaration is exported / `pub`.
    pub is_public: bool,
}

/// One static import statement resolved to an internal workspace file or external specifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportEdge {
    /// 1-based line number of the import statement.
    pub line: usize,
    /// Raw import specifier text.
    pub specifier: String,
    /// Resolved workspace-relative target path if internal, otherwise `None`.
    pub resolved_path: Option<String>,
}

/// Indexed source file stored inside [`SourceGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
    /// Canonical workspace-relative path.
    pub path: String,
    /// LF-normalized UTF-8 text.
    pub text: String,
    /// Lowercase SHA-256 hex digest.
    pub digest: String,
    /// Whether path heuristics classify this file as a test file.
    pub is_test: bool,
    /// Deduplicated internal workspace paths imported by this file.
    pub imports: Vec<String>,
    /// Detailed import statements including external specifiers and line numbers.
    pub import_edges: Vec<ImportEdge>,
    /// Extracted top-level declarations.
    pub declarations: Vec<SymbolDeclaration>,
}

/// Static workspace dependency and symbol graph built strictly from a [`WorkspaceSnapshot`].
#[derive(Debug, Clone)]
pub struct SourceGraph {
    /// Indexed source files keyed by workspace-relative path.
    pub files: BTreeMap<String, SourceFile>,
    /// Reverse import adjacency map: `target_path -> Vec<importing_path>`.
    pub consumers: BTreeMap<String, Vec<String>>,
    /// Coverage gaps inherited from workspace loading and graph linking.
    pub gaps: Vec<String>,
    /// Deterministic SHA-256 revision over indexed files and gaps.
    pub revision: String,
    /// `true` when any input file or directory was omitted or truncated.
    pub revision_incomplete: bool,
}

impl SourceGraph {
    /// Build a [`SourceGraph`] from a bounded [`WorkspaceSnapshot`].
    pub fn from_snapshot(snapshot: &WorkspaceSnapshot) -> Self {
        let all_paths: BTreeSet<String> = snapshot.files.keys().cloned().collect();
        let mut files = BTreeMap::new();
        let mut consumers: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut gaps = snapshot.gaps.clone();
        let mut unresolved_relative = 0usize;

        for (path, loaded) in &snapshot.files {
            let import_edges = scan_import_edges(path, &loaded.text, &all_paths);
            let mut unique_imports = BTreeSet::new();
            for edge in &import_edges {
                if let Some(target) = &edge.resolved_path {
                    if target != path {
                        unique_imports.insert(target.clone());
                    }
                } else if edge.specifier.starts_with('.') {
                    unresolved_relative = unresolved_relative.saturating_add(1);
                }
            }
            let imports: Vec<String> = unique_imports.into_iter().collect();
            for target in &imports {
                consumers
                    .entry(target.clone())
                    .or_default()
                    .push(path.clone());
            }
            let declarations = scan_declarations(path, &loaded.text);
            files.insert(
                path.clone(),
                SourceFile {
                    path: path.clone(),
                    text: loaded.text.clone(),
                    digest: loaded.digest.clone(),
                    is_test: loaded.is_test,
                    imports,
                    import_edges,
                    declarations,
                },
            );
        }

        for list in consumers.values_mut() {
            list.sort();
            list.dedup();
        }
        if unresolved_relative > 0 {
            gaps.push(format!(
                "{unresolved_relative} unresolved relative import(s)"
            ));
        }

        Self {
            files,
            consumers,
            gaps,
            revision: snapshot.revision.clone(),
            revision_incomplete: snapshot.revision_incomplete,
        }
    }

    /// Resolve a target specified as a workspace-relative file path or symbol name, with optional
    /// disambiguating `file` and 1-based `line`.
    pub fn resolve_target(
        &self,
        target: &str,
        file_hint: Option<&str>,
        line_hint: Option<usize>,
    ) -> Result<SymbolDeclaration, InsightError> {
        let normalized_target = target.trim().replace('\\', "/");
        if normalized_target.is_empty() {
            return Err(InsightError::invalid_argument(
                "target",
                "target must be a symbol name or workspace-relative file path",
            ));
        }

        if let Some(file) = self.files.get(&normalized_target) {
            if let Some(line) = line_hint {
                if let Some(found) = file
                    .declarations
                    .iter()
                    .find(|decl| line >= decl.start_line && line <= decl.end_line)
                {
                    return Ok(found.clone());
                }
            }
            let total_lines = file.text.lines().count().max(1);
            return Ok(SymbolDeclaration {
                file: file.path.clone(),
                name: String::new(),
                kind: SymbolKind::File,
                start_line: 1,
                signature_end_line: 1,
                end_line: total_lines,
                is_public: true,
            });
        }

        let mut matches: Vec<&SymbolDeclaration> = Vec::new();
        for (path, file) in &self.files {
            if let Some(hint) = file_hint {
                let normalized_hint = hint.trim().replace('\\', "/");
                if path != &normalized_hint {
                    continue;
                }
            }
            for decl in &file.declarations {
                if decl.name == normalized_target
                    || decl
                        .name
                        .rsplit('.')
                        .next()
                        .is_some_and(|leaf| leaf == normalized_target)
                {
                    if let Some(line) = line_hint {
                        if decl.start_line != line {
                            continue;
                        }
                    }
                    matches.push(decl);
                }
            }
        }

        match matches.as_slice() {
            [] => Err(InsightError::not_found(format!(
                "symbol or file `{normalized_target}` not found in indexed workspace"
            ))),
            [single] => Ok((*single).clone()),
            many => {
                // Prefer non-test declarations when unambiguous.
                let non_test: Vec<&SymbolDeclaration> = many
                    .iter()
                    .copied()
                    .filter(|decl| !self.files.get(&decl.file).is_some_and(|file| file.is_test))
                    .collect();
                if let [single] = non_test.as_slice() {
                    return Ok((*single).clone());
                }
                let sample: Vec<String> = many
                    .iter()
                    .take(5)
                    .map(|decl| format!("{}:{}", decl.file, decl.start_line))
                    .collect();
                Err(InsightError::invalid_argument(
                    "target",
                    format!(
                        "ambiguous symbol `{normalized_target}`; pass `file` or `line` (matches: {})",
                        sample.join(", ")
                    ),
                ))
            }
        }
    }

    /// Multi-source BFS tracing reverse importers (consumers) up to `max_depth` hops from `roots`.
    pub fn affected(&self, roots: &[String], max_depth: usize) -> BTreeMap<String, usize> {
        let mut distances = BTreeMap::new();
        let mut queue = VecDeque::new();
        for root in roots {
            if self.files.contains_key(root) && !distances.contains_key(root) {
                distances.insert(root.clone(), 0);
                queue.push_back((root.clone(), 0usize));
            }
        }
        while let Some((current, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }
            if let Some(importers) = self.consumers.get(&current) {
                for importer in importers {
                    if !distances.contains_key(importer) {
                        let next_depth = depth.saturating_add(1);
                        distances.insert(importer.clone(), next_depth);
                        queue.push_back((importer.clone(), next_depth));
                    }
                }
            }
        }
        distances
    }

    /// Find direct declaration dependencies referenced inside `target`'s line span across the same
    /// file and its direct static imports.
    pub fn symbol_dependencies(&self, target: &SymbolDeclaration) -> Vec<SymbolDeclaration> {
        let Some(source_file) = self.files.get(&target.file) else {
            return Vec::new();
        };
        let body_text = extract_line_range(&source_file.text, target.start_line, target.end_line);
        let tokens = extract_identifiers(&body_text);
        if tokens.is_empty() {
            return Vec::new();
        }

        let mut candidate_files = vec![source_file.path.clone()];
        candidate_files.extend(source_file.imports.iter().cloned());

        let mut found = Vec::new();
        let mut seen = BTreeSet::new();
        seen.insert((target.file.clone(), target.start_line, target.name.clone()));

        for file_path in candidate_files {
            let Some(file) = self.files.get(&file_path) else {
                continue;
            };
            for decl in &file.declarations {
                if decl.name.is_empty() {
                    continue;
                }
                let leaf = decl.name.rsplit('.').next().unwrap_or(&decl.name);
                if tokens.contains(leaf)
                    && seen.insert((decl.file.clone(), decl.start_line, decl.name.clone()))
                {
                    found.push(decl.clone());
                }
            }
        }
        found
    }

    /// Find line-level identifier references to `target` across the workspace (optionally restricted
    /// to `restrict_files`).
    pub fn find_references(
        &self,
        target: &SymbolDeclaration,
        restrict_files: Option<&BTreeSet<String>>,
        max_refs: usize,
    ) -> Vec<(String, usize, String)> {
        if target.name.is_empty() {
            return Vec::new();
        }
        let leaf = target.name.rsplit('.').next().unwrap_or(&target.name);
        let mut refs = Vec::new();
        for (path, file) in &self.files {
            if let Some(allowed) = restrict_files {
                if !allowed.contains(path) {
                    continue;
                }
            }
            for (idx, line) in file.text.lines().enumerate() {
                let line_no = idx.saturating_add(1);
                if path == &target.file
                    && line_no >= target.start_line
                    && line_no <= target.end_line
                {
                    continue;
                }
                if contains_identifier(line, leaf) {
                    refs.push((path.clone(), line_no, line.trim().to_owned()));
                    if refs.len() >= max_refs {
                        return refs;
                    }
                }
            }
        }
        refs
    }
}

/// Pack ordered report rows strictly inside `token_budget`, appending a truncation notice if any
/// row was omitted.
pub fn fit_budget_rows(rows: &[String], token_budget: usize) -> String {
    let budget = token_budget.max(16);
    let mut kept = Vec::new();
    let mut used = 0usize;
    let mut truncated = false;

    for row in rows {
        let cost = estimate_tokens(row).saturating_add(1);
        if used.saturating_add(cost) > budget {
            truncated = true;
            break;
        }
        used = used.saturating_add(cost);
        kept.push(row.as_str());
    }

    if !truncated {
        let full = kept.join("\n");
        if estimate_tokens(&full) <= budget {
            return full;
        }
    }

    let notice = "Partial: token budget reached";
    while !kept.is_empty() {
        let candidate = format!("{}\n{notice}", kept.join("\n"));
        if estimate_tokens(&candidate) <= budget {
            return candidate;
        }
        let _dropped = kept.pop();
    }
    notice.to_owned()
}

/// Extract 1-based inclusive line range from LF-normalized text.
pub(super) fn extract_line_range(text: &str, start_line: usize, end_line: usize) -> String {
    text.lines()
        .enumerate()
        .filter_map(|(idx, line)| {
            let line_no = idx.saturating_add(1);
            (line_no >= start_line && line_no <= end_line).then_some(line)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Extract identifier tokens appearing in `source`.
pub(super) fn extract_identifiers(source: &str) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for token in source.split(|ch: char| !ch.is_alphanumeric() && ch != '_') {
        if token.len() >= 2
            && token
                .chars()
                .next()
                .is_some_and(|ch| ch.is_alphabetic() || ch == '_')
        {
            ids.insert(token.to_owned());
        }
    }
    ids
}

/// Return `true` when `line` contains `ident` as a standalone word boundary token outside simple
/// comment prefixes.
pub(super) fn contains_identifier(line: &str, ident: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with('*') {
        return false;
    }
    line.split(|ch: char| !ch.is_alphanumeric() && ch != '_')
        .any(|token| token == ident)
}

/// Scan declarations in a single source file for `SourceGraph` and `ContractTool`.
pub fn scan_declarations(path: &str, text: &str) -> Vec<SymbolDeclaration> {
    let ext = Path::new(path)
        .extension()
        .and_then(|item| item.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let lines: Vec<&str> = text.lines().collect();
    match ext.as_str() {
        "rs" => scan_rust_declarations(path, &lines),
        "py" | "pyi" => scan_python_declarations(path, &lines),
        "go" => scan_go_declarations(path, &lines),
        _ => scan_ts_js_declarations(path, &lines),
    }
}

fn scan_rust_declarations(path: &str, lines: &[&str]) -> Vec<SymbolDeclaration> {
    static RUST_DECL_RE: OnceLock<Option<Regex>> = OnceLock::new();
    let Some(regex) = RUST_DECL_RE
        .get_or_init(|| {
            Regex::new(
                r"^\s*(pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?(fn|struct|enum|trait|type|const|static)\s+([A-Za-z_][A-Za-z0-9_]*)",
            )
            .ok()
        })
        .as_ref()
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") || trimmed.starts_with("/*") {
            continue;
        }
        let Some(caps) = regex.captures(line) else {
            continue;
        };
        let is_public = caps.get(1).is_some();
        let kw = caps.get(2).map_or("", |matched| matched.as_str());
        let name = caps.get(3).map_or("", |matched| matched.as_str());
        let kind = match kw {
            "fn" => SymbolKind::Function,
            "const" | "static" => SymbolKind::Constant,
            _ => SymbolKind::Type,
        };
        let start_line = idx.saturating_add(1);
        let (sig_end, end_line) = find_brace_block_bounds(lines, idx);
        out.push(SymbolDeclaration {
            file: path.to_owned(),
            name: name.to_owned(),
            kind,
            start_line,
            signature_end_line: sig_end,
            end_line,
            is_public,
        });
    }
    out
}

fn scan_ts_js_declarations(path: &str, lines: &[&str]) -> Vec<SymbolDeclaration> {
    static TS_DECL_RE: OnceLock<Option<Regex>> = OnceLock::new();
    let Some(regex) = TS_DECL_RE
        .get_or_init(|| {
            Regex::new(
                r"^\s*(export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?(function|class|interface|type|enum|const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
            )
            .ok()
        })
        .as_ref()
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
            continue;
        }
        let Some(caps) = regex.captures(line) else {
            continue;
        };
        let is_public = caps.get(1).is_some();
        let kw = caps.get(2).map_or("", |matched| matched.as_str());
        let name = caps.get(3).map_or("", |matched| matched.as_str());
        let kind = match kw {
            "function" => SymbolKind::Function,
            "const" | "let" | "var" => SymbolKind::Constant,
            _ => SymbolKind::Type,
        };
        let start_line = idx.saturating_add(1);
        let (sig_end, end_line) = find_brace_block_bounds(lines, idx);
        out.push(SymbolDeclaration {
            file: path.to_owned(),
            name: name.to_owned(),
            kind,
            start_line,
            signature_end_line: sig_end,
            end_line,
            is_public,
        });
    }
    out
}

fn scan_python_declarations(path: &str, lines: &[&str]) -> Vec<SymbolDeclaration> {
    static PY_DECL_RE: OnceLock<Option<Regex>> = OnceLock::new();
    let Some(regex) = PY_DECL_RE
        .get_or_init(|| {
            Regex::new(r"^(\s*)(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)").ok()
        })
        .as_ref()
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let Some(caps) = regex.captures(line) else {
            continue;
        };
        let indent = caps.get(1).map_or(0, |matched| matched.as_str().len());
        let kw = caps.get(2).map_or("", |matched| matched.as_str());
        let name = caps.get(3).map_or("", |matched| matched.as_str());
        let kind = if kw == "class" {
            SymbolKind::Type
        } else {
            SymbolKind::Function
        };
        let start_line = idx.saturating_add(1);
        let mut end_idx = idx;
        for (scan_idx, scan_line) in lines.iter().enumerate().skip(idx.saturating_add(1)) {
            let trimmed = scan_line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let scan_indent = scan_line.len().saturating_sub(scan_line.trim_start().len());
            if scan_indent <= indent {
                break;
            }
            end_idx = scan_idx;
        }
        out.push(SymbolDeclaration {
            file: path.to_owned(),
            name: name.to_owned(),
            kind,
            start_line,
            signature_end_line: start_line,
            end_line: end_idx.saturating_add(1),
            is_public: indent == 0 && !name.starts_with('_'),
        });
    }
    out
}

fn scan_go_declarations(path: &str, lines: &[&str]) -> Vec<SymbolDeclaration> {
    static GO_DECL_RE: OnceLock<Option<Regex>> = OnceLock::new();
    let Some(regex) = GO_DECL_RE
        .get_or_init(|| {
            Regex::new(r"^\s*(func(?:\s*\([^)]*\))?|type|const|var)\s+([A-Za-z_][A-Za-z0-9_]*)")
                .ok()
        })
        .as_ref()
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (idx, line) in lines.iter().enumerate() {
        let Some(caps) = regex.captures(line) else {
            continue;
        };
        let kw = caps.get(1).map_or("", |matched| matched.as_str());
        let name = caps.get(2).map_or("", |matched| matched.as_str());
        let kind = if kw.starts_with("func") {
            SymbolKind::Function
        } else if kw == "type" {
            SymbolKind::Type
        } else {
            SymbolKind::Constant
        };
        let is_public = name.chars().next().is_some_and(char::is_uppercase);
        let start_line = idx.saturating_add(1);
        let (sig_end, end_line) = find_brace_block_bounds(lines, idx);
        out.push(SymbolDeclaration {
            file: path.to_owned(),
            name: name.to_owned(),
            kind,
            start_line,
            signature_end_line: sig_end,
            end_line,
            is_public,
        });
    }
    out
}

fn find_brace_block_bounds(lines: &[&str], start_idx: usize) -> (usize, usize) {
    let mut depth = 0i32;
    let mut opened = false;
    let mut sig_end = start_idx;
    let mut end_idx = start_idx;
    let max_scan = start_idx.saturating_add(400).min(lines.len());

    for (idx, line) in lines.iter().enumerate().take(max_scan).skip(start_idx) {
        end_idx = idx;
        for ch in line.chars() {
            match ch {
                '{' => {
                    if !opened {
                        sig_end = idx;
                    }
                    opened = true;
                    depth = depth.saturating_add(1);
                }
                '}' => {
                    depth = depth.saturating_sub(1);
                }
                _ => {}
            }
        }
        if opened && depth <= 0 {
            break;
        }
        if !opened && line.trim_end().ends_with(';') {
            sig_end = idx;
            break;
        }
    }
    (sig_end.saturating_add(1), end_idx.saturating_add(1))
}

fn scan_import_edges(file_path: &str, text: &str, all_paths: &BTreeSet<String>) -> Vec<ImportEdge> {
    static JS_IMPORT_RE: OnceLock<Option<Regex>> = OnceLock::new();
    static RUST_MOD_RE: OnceLock<Option<Regex>> = OnceLock::new();
    static RUST_USE_RE: OnceLock<Option<Regex>> = OnceLock::new();
    static PY_IMPORT_RE: OnceLock<Option<Regex>> = OnceLock::new();

    let ext = Path::new(file_path)
        .extension()
        .and_then(|item| item.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut edges = Vec::new();

    match ext.as_str() {
        "rs" => {
            let mod_re = RUST_MOD_RE.get_or_init(|| {
                Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;").ok()
            });
            let use_re = RUST_USE_RE.get_or_init(|| {
                Regex::new(
                    r"^\s*(?:pub(?:\([^)]*\))?\s+)?use\s+([A-Za-z_][A-Za-z0-9_]*)::([A-Za-z_][A-Za-z0-9_:]*)",
                )
                .ok()
            });
            for (idx, line) in text.lines().enumerate() {
                let line_no = idx.saturating_add(1);
                if let Some(caps) = mod_re.as_ref().and_then(|re| re.captures(line)) {
                    let mod_name = caps.get(1).map_or("", |matched| matched.as_str());
                    let resolved = resolve_rust_mod(file_path, mod_name, all_paths);
                    edges.push(ImportEdge {
                        line: line_no,
                        specifier: format!("mod {mod_name}"),
                        resolved_path: resolved,
                    });
                } else if let Some(caps) = use_re.as_ref().and_then(|re| re.captures(line)) {
                    let root_kw = caps.get(1).map_or("", |matched| matched.as_str());
                    let path_tail = caps.get(2).map_or("", |matched| matched.as_str());
                    let first_seg = path_tail.split("::").next().unwrap_or("");
                    let resolved = resolve_rust_use(file_path, root_kw, first_seg, all_paths);
                    edges.push(ImportEdge {
                        line: line_no,
                        specifier: format!("{root_kw}::{path_tail}"),
                        resolved_path: resolved,
                    });
                }
            }
        }
        "py" | "pyi" => {
            let py_re = PY_IMPORT_RE.get_or_init(|| {
                Regex::new(r"^\s*(?:from\s+(\.+[A-Za-z0-9_.]*|[A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))").ok()
            });
            for (idx, line) in text.lines().enumerate() {
                let Some(caps) = py_re.as_ref().and_then(|re| re.captures(line)) else {
                    continue;
                };
                let spec = caps
                    .get(1)
                    .or_else(|| caps.get(2))
                    .map_or("", |matched| matched.as_str());
                let resolved = resolve_python_import(file_path, spec, all_paths);
                edges.push(ImportEdge {
                    line: idx.saturating_add(1),
                    specifier: spec.to_owned(),
                    resolved_path: resolved,
                });
            }
        }
        _ => {
            let js_re = JS_IMPORT_RE.get_or_init(|| {
                Regex::new(r#"(?:from|import|require\s*\()\s*['"]([^'"]+)['"]"#).ok()
            });
            for (idx, line) in text.lines().enumerate() {
                let trimmed = line.trim();
                if trimmed.starts_with("//") || trimmed.starts_with('*') {
                    continue;
                }
                if let Some(re) = js_re.as_ref() {
                    for caps in re.captures_iter(line) {
                        let spec = caps.get(1).map_or("", |matched| matched.as_str());
                        let resolved = resolve_js_import(file_path, spec, all_paths);
                        edges.push(ImportEdge {
                            line: idx.saturating_add(1),
                            specifier: spec.to_owned(),
                            resolved_path: resolved,
                        });
                    }
                }
            }
        }
    }
    edges
}

fn parent_dir_str(file_path: &str) -> &str {
    file_path.rsplit_once('/').map_or("", |(parent, _)| parent)
}

fn join_normalized(base_dir: &str, relative: &str) -> Option<String> {
    let mut parts: Vec<&str> = if base_dir.is_empty() {
        Vec::new()
    } else {
        base_dir.split('/').collect()
    };
    for seg in relative.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            normal => parts.push(normal),
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

fn resolve_js_import(importer: &str, spec: &str, all_paths: &BTreeSet<String>) -> Option<String> {
    if !spec.starts_with('.') {
        return None;
    }
    let base = join_normalized(parent_dir_str(importer), spec)?;
    if all_paths.contains(&base) {
        return Some(base);
    }
    let stem = base
        .strip_suffix(".js")
        .or_else(|| base.strip_suffix(".mjs"))
        .or_else(|| base.strip_suffix(".cjs"))
        .unwrap_or(&base);
    for suffix in [
        ".ts",
        ".tsx",
        ".mts",
        ".cts",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        "/index.ts",
        "/index.tsx",
        "/index.js",
    ] {
        let candidate = format!("{stem}{suffix}");
        if all_paths.contains(&candidate) {
            return Some(candidate);
        }
    }
    None
}

fn resolve_rust_mod(
    importer: &str,
    mod_name: &str,
    all_paths: &BTreeSet<String>,
) -> Option<String> {
    let dir = parent_dir_str(importer);
    let file_stem = Path::new(importer)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("");
    let search_dirs: Vec<String> = if matches!(file_stem, "lib" | "main" | "mod") {
        vec![dir.to_owned()]
    } else if dir.is_empty() {
        vec![file_stem.to_owned(), String::new()]
    } else {
        vec![format!("{dir}/{file_stem}"), dir.to_owned()]
    };
    for base in search_dirs {
        let direct = if base.is_empty() {
            format!("{mod_name}.rs")
        } else {
            format!("{base}/{mod_name}.rs")
        };
        if all_paths.contains(&direct) {
            return Some(direct);
        }
    }
    None
}

fn resolve_rust_use(
    importer: &str,
    root_kw: &str,
    first_seg: &str,
    all_paths: &BTreeSet<String>,
) -> Option<String> {
    if first_seg.is_empty() || matches!(root_kw, "std" | "core" | "alloc") {
        return None;
    }
    let candidates: Vec<String> = match root_kw {
        "super" => {
            let base = parent_dir_str(parent_dir_str(importer));
            if base.is_empty() {
                vec![format!("{first_seg}.rs")]
            } else {
                vec![format!("{base}/{first_seg}.rs")]
            }
        }
        "self" => {
            let base = parent_dir_str(importer);
            if base.is_empty() {
                vec![format!("{first_seg}.rs")]
            } else {
                vec![format!("{base}/{first_seg}.rs")]
            }
        }
        _ => {
            let mut list = Vec::new();
            if let Some((prefix, _)) = importer.split_once("/src/") {
                list.push(format!("{prefix}/src/{first_seg}.rs"));
            } else if let Some((prefix, _)) = importer.split_once("/tests/") {
                list.push(format!("{prefix}/src/{first_seg}.rs"));
            }
            list.push(format!("src/{first_seg}.rs"));
            list.push(format!("{first_seg}.rs"));
            list
        }
    };
    candidates
        .into_iter()
        .find(|candidate| all_paths.contains(candidate))
}

fn resolve_python_import(
    importer: &str,
    spec: &str,
    all_paths: &BTreeSet<String>,
) -> Option<String> {
    let leading_dots = spec.bytes().take_while(|&byte| byte == b'.').count();
    let rest = spec.trim_start_matches('.');
    let rel_path = rest.replace('.', "/");
    let base = if leading_dots > 0 {
        let mut dir = parent_dir_str(importer).to_owned();
        for _ in 1..leading_dots {
            let parent_len = parent_dir_str(&dir).len();
            dir.truncate(parent_len);
        }
        if rel_path.is_empty() {
            dir
        } else if dir.is_empty() {
            rel_path
        } else {
            format!("{dir}/{rel_path}")
        }
    } else {
        rel_path
    };
    if base.is_empty() {
        return None;
    }
    for suffix in [".py", "/__init__.py", ".pyi"] {
        let candidate = format!("{base}{suffix}");
        if all_paths.contains(&candidate) {
            return Some(candidate);
        }
    }
    None
}
