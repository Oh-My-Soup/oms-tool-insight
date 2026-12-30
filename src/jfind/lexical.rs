//! Lexical prior ranker, IDF weighting, byte-bounded whole-line passage windowing, verbatim
//! sketch extraction, and heat-range merging for `jfind`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::{
    error::{bounded_usize_to_f64, truncate_utf8_bytes},
    workspace_fs::LoadedWorkspaceFile,
};

/// Stopwords ignored when extracting query terms for lexical ranking.
const STOPWORDS: &[&str] = &[
    "the",
    "a",
    "an",
    "or",
    "and",
    "to",
    "is",
    "are",
    "be",
    "when",
    "where",
    "how",
    "that",
    "this",
    "of",
    "in",
    "on",
    "at",
    "for",
    "with",
    "by",
    "its",
    "it",
    "as",
    "from",
    "into",
    "like",
    "gets",
    "get",
    "up",
    "which",
    "what",
    "does",
    "do",
    "code",
    "file",
    "files",
    "over",
    "all",
    "user",
    "using",
    "then",
    "than",
    "there",
    "their",
    "they",
    "them",
    "you",
    "your",
    "we",
    "our",
    "has",
    "have",
    "had",
    "was",
    "were",
    "been",
    "being",
    "will",
    "would",
    "should",
    "can",
    "could",
    "not",
    "but",
    "if",
    "so",
    "such",
    "via",
    "per",
    "any",
    "some",
    "each",
    "every",
    "also",
    "just",
    "only",
    "more",
    "most",
    "other",
    "out",
    "off",
    "about",
    "after",
    "before",
    "between",
    "through",
    "during",
    "without",
    "within",
    "one",
    "two",
    "new",
    "used",
    "use",
    "make",
    "makes",
    "made",
    "run",
    "runs",
    "way",
    "thing",
    "things",
    "something",
    "actually",
    "really",
    "still",
    "yet",
];

/// Bytes reserved per selected sketch line for its `<line>: ` tag and newline.
const SKETCH_LINE_OVERHEAD: usize = 12;

/// Minimum remaining bytes worth spending on one additional sketch line.
const SKETCH_MIN_LINE: usize = 24;

/// Maximum bytes kept from any single sketch line.
const SKETCH_MAX_LINE: usize = 180;

/// One contiguous whole-line passage window tagged with 1-based line numbers (`L<n>| text`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Passage {
    /// 1-based inclusive start line number.
    pub start_line: usize,
    /// 1-based inclusive end line number.
    pub end_line: usize,
    /// Tagged source lines (`L<n>| ...`).
    pub tagged_text: String,
    /// Untrimmed plain source lines corresponding to `start_line..=end_line`.
    pub plain_lines: Vec<String>,
    /// Lexical keyword relevance score used for window selection and tie-breaking.
    pub lexical_score: f64,
    /// `true` if a single line exceeded the window byte cap and was clipped.
    pub truncated: bool,
}

/// One judged line span carrying its relevance probability and first non-empty preview snippet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeatRange {
    /// 1-based inclusive start line.
    pub start_line: usize,
    /// 1-based inclusive end line.
    pub end_line: usize,
    /// Relevance probability in `[0.0, 1.0]`.
    pub probability: f64,
    /// Short single-line source preview.
    pub snippet: String,
}

/// File ranked by [`LexicalPriorRanker::rank_files`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedFile {
    /// Canonical workspace-relative path.
    pub rel_path: String,
    /// Byte size of the file.
    pub byte_size: u64,
    /// Computed lexical prior score.
    pub lexical_score: f64,
    /// Per-keyword occurrence counts aligned with the extracted keyword list.
    pub keyword_counts: Vec<usize>,
}

/// Pure-Rust lexical prior ranker, window builder, and heat-range aggregator for `jfind`.
#[derive(Debug, Default, Clone, Copy)]
pub struct LexicalPriorRanker;

impl LexicalPriorRanker {
    /// Extract lowercased, stemmed, deduplicated keywords from `query` plus caller-supplied
    /// `extra_keywords`. Quoted phrases in `query` are preserved intact.
    pub fn extract_keywords(query: &str, extra_keywords: &[String]) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        let mut rest = String::with_capacity(query.len());
        let chars: Vec<char> = query.chars().collect();
        let mut index = 0usize;

        while let Some(&quote_ch) = chars.get(index) {
            if quote_ch != '"' && quote_ch != '\'' {
                rest.push(quote_ch);
                index = index.saturating_add(1);
                continue;
            }
            let mut phrase = String::new();
            let mut closed = false;
            index = index.saturating_add(1);
            while let Some(&inner_ch) = chars.get(index) {
                if inner_ch == quote_ch {
                    closed = true;
                    index = index.saturating_add(1);
                    break;
                }
                phrase.push(inner_ch);
                index = index.saturating_add(1);
            }
            let normalized = phrase.trim().to_ascii_lowercase();
            if closed && normalized.len() >= 3 {
                if seen.insert(normalized.clone()) {
                    out.push(normalized);
                }
                rest.push(' ');
            } else {
                rest.push_str(&normalized);
                rest.push(' ');
            }
        }

        for raw_token in rest.split(|ch: char| !ch.is_alphanumeric() && ch != '_') {
            let lower = raw_token.to_ascii_lowercase();
            if lower.len() < 3
                || STOPWORDS.contains(&lower.as_str())
                || lower.chars().all(|ch| ch.is_ascii_digit())
            {
                continue;
            }
            let stemmed = stem_token(&lower);
            if seen.insert(stemmed.clone()) {
                out.push(stemmed);
            }
        }

        for extra in extra_keywords {
            let cleaned = extra.trim().to_ascii_lowercase();
            if !cleaned.is_empty() && seen.insert(cleaned.clone()) {
                out.push(cleaned);
            }
        }
        out
    }

    /// Count non-overlapping case-insensitive occurrences of `needle_lower` inside
    /// `haystack_lower`.
    pub fn count_occurrences(haystack_lower: &str, needle_lower: &str) -> usize {
        if needle_lower.is_empty() || haystack_lower.len() < needle_lower.len() {
            return 0;
        }
        haystack_lower.matches(needle_lower).count()
    }

    /// Compute clamped IDF weights in `[0.5, 6.0]` for each keyword across `total_files`.
    pub fn compute_idf(total_files: usize, doc_freqs: &[usize]) -> Vec<f64> {
        let total = bounded_usize_to_f64(total_files.saturating_add(1));
        doc_freqs
            .iter()
            .map(|&df| {
                let denom = bounded_usize_to_f64(df.saturating_add(1));
                (total / denom).ln().clamp(0.5, 6.0)
            })
            .collect()
    }

    /// Compute the lexical prior score for a single file path and keyword count vector.
    pub fn score_file(
        rel_path: &str,
        counts: &[usize],
        weights: &[f64],
        keywords: &[String],
    ) -> f64 {
        let lower_path = rel_path.to_ascii_lowercase();
        let mut total = 0.0f64;
        for (index, keyword) in keywords.iter().enumerate() {
            let weight = weights.get(index).copied().unwrap_or(1.0);
            let count = counts.get(index).copied().unwrap_or(0);
            let path_bonus = if lower_path.contains(keyword.as_str()) {
                2.0
            } else {
                0.0
            };
            total += weight * (path_bonus + bounded_usize_to_f64(count).ln_1p());
        }
        total
    }

    /// Rank all loaded workspace files by lexical prior score, returning `(idf_weights, ranked)`.
    pub fn rank_files(
        files: &BTreeMap<String, LoadedWorkspaceFile>,
        keywords: &[String],
    ) -> (Vec<f64>, Vec<RankedFile>) {
        if keywords.is_empty() {
            let ranked = files
                .values()
                .map(|file| RankedFile {
                    rel_path: file.relative_path.as_str().to_owned(),
                    byte_size: file.byte_size,
                    lexical_score: 0.0,
                    keyword_counts: Vec::new(),
                })
                .collect();
            return (Vec::new(), ranked);
        }

        let mut doc_freqs = vec![0usize; keywords.len()];
        let mut per_file_counts: Vec<(&LoadedWorkspaceFile, Vec<usize>)> =
            Vec::with_capacity(files.len());

        for file in files.values() {
            let lower = file.text.to_ascii_lowercase();
            let mut counts = Vec::with_capacity(keywords.len());
            for (kw_idx, keyword) in keywords.iter().enumerate() {
                let count = Self::count_occurrences(&lower, keyword);
                if count > 0 {
                    if let Some(df_slot) = doc_freqs.get_mut(kw_idx) {
                        *df_slot = df_slot.saturating_add(1);
                    }
                }
                counts.push(count);
            }
            per_file_counts.push((file, counts));
        }

        let weights = Self::compute_idf(files.len(), &doc_freqs);
        let mut ranked: Vec<RankedFile> = per_file_counts
            .into_iter()
            .map(|(file, counts)| {
                let score =
                    Self::score_file(file.relative_path.as_str(), &counts, &weights, keywords);
                RankedFile {
                    rel_path: file.relative_path.as_str().to_owned(),
                    byte_size: file.byte_size,
                    lexical_score: score,
                    keyword_counts: counts,
                }
            })
            .collect();

        ranked.sort_by(|left, right| {
            right
                .lexical_score
                .total_cmp(&left.lexical_score)
                .then_with(|| left.rel_path.cmp(&right.rel_path))
        });

        (weights, ranked)
    }

    /// Split `text` into contiguous byte-bounded whole-line [`Passage`] windows tagged `L<n>| `.
    pub fn build_passages(
        text: &str,
        window_bytes: usize,
        keywords: &[String],
        weights: &[f64],
    ) -> Vec<Passage> {
        let cap = window_bytes.max(64);
        let all_lines: Vec<&str> = text.lines().collect();
        let mut passages = Vec::new();
        let mut start = 0usize;

        while start < all_lines.len() {
            let mut end = start;
            let mut tagged = String::new();
            let mut plain = Vec::new();
            let mut used = 0usize;
            let mut truncated = false;

            while let Some(&raw_line) = all_lines.get(end) {
                let line_number = end.saturating_add(1);
                let prefix = format!("L{line_number}| ");
                let overhead = prefix.len().saturating_add(1);
                if end > start && used.saturating_add(raw_line.len()).saturating_add(overhead) > cap
                {
                    break;
                }
                let available = cap.saturating_sub(used.saturating_add(overhead));
                let clipped = if raw_line.len() <= available {
                    raw_line
                } else {
                    truncated = true;
                    truncate_utf8_bytes(raw_line, available)
                };
                let piece = format!("{prefix}{clipped}\n");
                used = used.saturating_add(piece.len());
                tagged.push_str(&piece);
                plain.push(clipped.to_owned());
                end = end.saturating_add(1);
                if used >= cap {
                    break;
                }
            }

            if end == start {
                break;
            }
            let lower = tagged.to_ascii_lowercase();
            let mut score = 0.0f64;
            for (kw_idx, keyword) in keywords.iter().enumerate() {
                let weight = weights.get(kw_idx).copied().unwrap_or(1.0);
                let count = Self::count_occurrences(&lower, keyword);
                score += weight * bounded_usize_to_f64(count).ln_1p();
            }

            passages.push(Passage {
                start_line: start.saturating_add(1),
                end_line: end,
                tagged_text: tagged,
                plain_lines: plain,
                lexical_score: score,
                truncated,
            });
            start = end;
        }
        passages
    }

    /// Select up to `limit` passages by lexical score (or evenly spread across the file when no
    /// keywords matched), returning the survivors in ascending line order.
    pub fn select_passages(passages: Vec<Passage>, limit: usize) -> Vec<Passage> {
        let cap = limit.max(1);
        if passages.len() <= cap {
            return passages;
        }
        let all_zero = passages.iter().all(|item| item.lexical_score <= 0.0);
        let mut selected = if all_zero {
            let len = passages.len();
            let step = cap.saturating_sub(1).max(1);
            let mut keep = BTreeSet::new();
            for slot in 0..cap {
                let idx = slot
                    .saturating_mul(len.saturating_sub(1))
                    .checked_div(step)
                    .unwrap_or(0);
                keep.insert(idx);
            }
            passages
                .into_iter()
                .enumerate()
                .filter_map(|(idx, item)| keep.contains(&idx).then_some(item))
                .collect::<Vec<_>>()
        } else {
            let mut by_score = passages;
            by_score.sort_by(|left, right| {
                right
                    .lexical_score
                    .total_cmp(&left.lexical_score)
                    .then_with(|| left.start_line.cmp(&right.start_line))
            });
            by_score.truncate(cap);
            by_score
        };

        selected.sort_by_key(|item| item.start_line);
        selected
    }

    /// Build a budgeted verbatim sketch of `passage` listing the highest-signal source lines in
    /// file order (`<line>: <snippet>`).
    pub fn build_sketch(
        passage: &Passage,
        keywords: &[String],
        weights: &[f64],
        budget_bytes: usize,
    ) -> String {
        let mut ranked: Vec<(usize, f64)> = passage
            .plain_lines
            .iter()
            .enumerate()
            .filter(|(_, line)| !line.trim().is_empty())
            .map(|(offset, line)| {
                let lower = line.to_ascii_lowercase();
                let mut score = if line.contains('(') { 0.1 } else { 0.0 };
                for (kw_idx, keyword) in keywords.iter().enumerate() {
                    if lower.contains(keyword.as_str()) {
                        score += weights.get(kw_idx).copied().unwrap_or(1.0);
                    }
                }
                (offset, score)
            })
            .collect();

        ranked.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });

        let mut selected: Vec<(usize, String)> = Vec::new();
        let mut used = 0usize;
        for (offset, _score) in ranked {
            let available = budget_bytes.saturating_sub(used.saturating_add(SKETCH_LINE_OVERHEAD));
            if available < SKETCH_MIN_LINE {
                break;
            }
            let Some(raw_line) = passage.plain_lines.get(offset) else {
                continue;
            };
            let trimmed = raw_line.trim();
            let snippet = truncate_utf8_bytes(trimmed, available.min(SKETCH_MAX_LINE));
            let line_no = passage.start_line.saturating_add(offset);
            let rendered = format!("{line_no}: {snippet}");
            used = used.saturating_add(rendered.len()).saturating_add(1);
            selected.push((offset, rendered));
        }

        selected.sort_by_key(|(offset, _)| *offset);
        selected
            .into_iter()
            .map(|(_, line)| line)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Merge contiguous or overlapping positive [`HeatRange`]s without bridging unjudged gaps,
    /// retaining the highest probability per merged span and ordering strongest first.
    pub fn merge_heat_ranges(ranges: &[HeatRange], threshold: f64) -> Vec<HeatRange> {
        let mut kept: Vec<HeatRange> = ranges
            .iter()
            .filter(|range| {
                range.probability >= threshold
                    && range.probability > 0.0
                    && range.start_line <= range.end_line
            })
            .cloned()
            .collect();
        kept.sort_by(|left, right| {
            left.start_line
                .cmp(&right.start_line)
                .then_with(|| left.end_line.cmp(&right.end_line))
        });

        let mut merged: Vec<HeatRange> = Vec::new();
        for range in kept {
            if let Some(last) = merged.last_mut() {
                if range.start_line <= last.end_line.saturating_add(1) {
                    last.end_line = last.end_line.max(range.end_line);
                    if range.probability > last.probability {
                        last.probability = range.probability;
                        last.snippet = range.snippet;
                    }
                    continue;
                }
            }
            merged.push(range);
        }

        merged.sort_by(|left, right| {
            right
                .probability
                .total_cmp(&left.probability)
                .then_with(|| left.start_line.cmp(&right.start_line))
        });
        merged
    }

    /// Return up to `limit` strongest positive ranges.
    pub fn top_heat_ranges(ranges: &[HeatRange], limit: usize) -> Vec<HeatRange> {
        let mut filtered: Vec<HeatRange> = ranges
            .iter()
            .filter(|range| range.probability > 0.0)
            .cloned()
            .collect();
        filtered.sort_by(|left, right| {
            right
                .probability
                .total_cmp(&left.probability)
                .then_with(|| left.start_line.cmp(&right.start_line))
        });
        filtered.truncate(limit);
        filtered
    }
}

fn stem_token(token: &str) -> String {
    for suffix in ["ing", "ed", "es", "s"] {
        if let Some(base) = token.strip_suffix(suffix) {
            if base.len() >= 4 {
                return base.to_owned();
            }
        }
    }
    token.to_owned()
}
