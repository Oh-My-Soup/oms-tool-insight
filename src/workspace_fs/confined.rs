//! Host-side handle-confined workspace reader strictly backed by [`ConfinedRoot`].

use std::path::Path;

use oms_contracts::RelativeResourcePath;
use oms_platform_fs_safe::{ConfinedRoot, EntryKind, WalkConfig, walk_confined};
use oms_sdk::SdkError;

use super::{
    LoadedWorkspaceFile, WorkspaceFileEntry, is_eligible_workspace_path, is_test_path,
    normalize_lf, sha256_hex,
};
use crate::{error::InsightError, limits::InsightLimits};

/// Host-side handle-confined workspace reader strictly backed by [`ConfinedRoot`].
///
/// Resolves every component relative to the open directory handle without following symlinks.
pub struct ConfinedRootReader {
    root: ConfinedRoot,
    limits: InsightLimits,
}

impl ConfinedRootReader {
    /// Open `workspace_dir` as a handle-confined [`ConfinedRoot`].
    pub fn open(workspace_dir: &Path, limits: &InsightLimits) -> Result<Self, InsightError> {
        let root = ConfinedRoot::open(workspace_dir)?;
        Ok(Self {
            root,
            limits: limits.clamped(),
        })
    }

    /// Borrow the underlying [`ConfinedRoot`].
    pub const fn root(&self) -> &ConfinedRoot {
        &self.root
    }

    /// Read a regular UTF-8 file beneath the confined root without following symlinks, rejecting
    /// truncation and stat/read size races fail-closed.
    pub fn read_utf8_file(&self, rel: &str) -> Result<LoadedWorkspaceFile, InsightError> {
        let relative_path = RelativeResourcePath::parse(rel)?;
        let stat = self.root.stat_entry(relative_path.as_str())?;
        if stat.kind == EntryKind::Symlink {
            return Err(InsightError::workspace_escape(format!(
                "refused symlink `{}` beneath confined root",
                relative_path.as_str()
            )));
        }
        if stat.kind != EntryKind::File {
            return Err(InsightError::invalid_argument(
                "path",
                format!("`{}` is not a regular file", relative_path.as_str()),
            ));
        }
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).unwrap_or(u64::MAX);
        if let Some(stat_size) = stat.size_bytes {
            if stat_size > max_file_u64 {
                return Err(InsightError::LimitExceeded {
                    limit_name: "max_file_bytes",
                    limit: self.limits.max_file_bytes,
                    observed: usize::try_from(stat_size).unwrap_or(usize::MAX),
                });
            }
        }
        let read = self
            .root
            .read_file_bounded(relative_path.as_str(), self.limits.max_file_bytes)?;
        if read.truncated || read.total_size_bytes > max_file_u64 {
            return Err(InsightError::LimitExceeded {
                limit_name: "max_file_bytes",
                limit: self.limits.max_file_bytes,
                observed: usize::try_from(read.total_size_bytes).unwrap_or(usize::MAX),
            });
        }
        let observed_len = u64::try_from(read.bytes.len()).unwrap_or(u64::MAX);
        if observed_len != read.total_size_bytes
            || stat
                .size_bytes
                .is_some_and(|stat_size| stat_size != read.total_size_bytes)
        {
            return Err(InsightError::Sdk(SdkError::FenceConflict(format!(
                "file `{}` changed size during confined read (stat={:?} bytes, total={} bytes, observed={} bytes)",
                relative_path.as_str(),
                stat.size_bytes,
                read.total_size_bytes,
                observed_len
            ))));
        }
        if read.bytes.contains(&0) {
            return Err(InsightError::invalid_argument(
                "path",
                format!("`{}` is binary", relative_path.as_str()),
            ));
        }
        let raw_digest = sha256_hex(&read.bytes);
        let raw = String::from_utf8(read.bytes).map_err(|_| {
            InsightError::invalid_argument(
                "path",
                format!("`{}` is not valid UTF-8", relative_path.as_str()),
            )
        })?;
        let text = normalize_lf(&raw);
        let digest = sha256_hex(text.as_bytes());
        let is_test = is_test_path(relative_path.as_str());
        Ok(LoadedWorkspaceFile {
            relative_path,
            text,
            digest,
            raw_digest,
            byte_size: observed_len,
            is_test,
        })
    }

    /// Walk all regular non-symlink files beneath the confined root up to configured limits.
    pub fn list_files(
        &self,
        include_hidden: bool,
    ) -> Result<(Vec<WorkspaceFileEntry>, Vec<String>), InsightError> {
        let report = walk_confined(
            &self.root,
            &WalkConfig {
                max_depth: self.limits.max_walk_depth,
                max_entries: self.limits.max_files.saturating_mul(2),
                include_hidden,
                ..WalkConfig::default()
            },
        )?;
        let mut entries = Vec::new();
        let mut gaps = Vec::new();
        if let Some(reason) = report.limit_reason {
            gaps.push(format!("confined walk limited: {reason:?}"));
        }
        if !report.problems.is_empty() {
            gaps.push(format!(
                "{} confined walk problem(s) skipped",
                report.problems.len()
            ));
        }
        for entry in report.entries {
            if entry.file_type != EntryKind::File {
                continue;
            }
            if !is_eligible_workspace_path(&entry.rel_path, include_hidden) {
                continue;
            }
            let Ok(relative_path) = RelativeResourcePath::parse(&entry.rel_path) else {
                continue;
            };
            if entries.len() >= self.limits.max_files {
                gaps.push(format!(
                    "workspace file cap reached at {}",
                    self.limits.max_files
                ));
                break;
            }
            entries.push(WorkspaceFileEntry {
                relative_path,
                byte_size: entry.byte_len,
            });
        }
        entries.sort_by(|left, right| {
            left.relative_path
                .as_str()
                .cmp(right.relative_path.as_str())
        });
        Ok((entries, gaps))
    }
}
