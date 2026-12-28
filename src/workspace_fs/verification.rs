//! Verification-input discovery and deterministic SHA-256 revision hashing covering source files,
//! manifests, lockfiles, shell scripts, and tool configurations (`.cargo/config.toml`, linters,
//! formatters, type-checkers) while refusing credentials and denied build/VCS directories.

use std::{collections::BTreeMap, path::Path};

use oms_contracts::RelativeResourcePath;
use oms_sdk::{HostFsListRequest, SdkError};
use sha2::{Digest, Sha256};

use super::{
    BrokeredWorkspaceReader, CheckedReadError, DENIED_DIRS, LOCKFILES, WorkspaceFileEntry,
    WorkspaceSnapshot, hex_nibble, is_indexed_source_or_manifest, is_sensitive_or_credential_path,
};
use crate::{caps::require_fs_list, limits::MAX_LIST_ENTRIES_PER_DIR};

/// Complete verification-input snapshot hashing source files, manifests, lockfiles, and tool
/// configuration files into a deterministic SHA-256 verification revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationInputSnapshot {
    /// Workspace-relative path -> lowercase hex SHA-256 digest of exact raw file bytes.
    pub files: BTreeMap<String, String>,
    /// Non-fatal coverage gaps encountered across source and verification-input scans.
    pub gaps: Vec<String>,
    /// Deterministic SHA-256 revision covering all verification inputs and gaps.
    pub revision: String,
    /// `true` whenever any relevant source, lockfile, config file, or directory was omitted.
    pub revision_incomplete: bool,
}

/// Return `true` when `rel_path` is a lockfile, tool configuration, manifest, shell script, or
/// source file that can affect verification checker outcomes and must be hashed into verification
/// revisions (never matching credential files or denied directories).
pub fn is_verification_input_file(rel_path: &str) -> bool {
    if rel_path.is_empty() || is_sensitive_or_credential_path(rel_path) {
        return false;
    }
    let segments: Vec<&str> = rel_path.split('/').collect();
    let Some((file_name, parent_dirs)) = segments.split_last() else {
        return false;
    };
    for dir in parent_dirs {
        if DENIED_DIRS.contains(dir) {
            return false;
        }
    }
    if LOCKFILES.contains(file_name) || is_tool_config_path(rel_path, file_name) {
        return true;
    }
    if is_indexed_source_or_manifest(rel_path) {
        return true;
    }
    Path::new(file_name)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("sh"))
}

fn is_tool_config_path(rel_path: &str, file_name: &str) -> bool {
    if rel_path == ".cargo/config.toml"
        || rel_path == ".cargo/config"
        || rel_path.ends_with("/.cargo/config.toml")
        || rel_path.ends_with("/.cargo/config")
    {
        return true;
    }
    if matches!(
        file_name,
        "Cargo.toml"
            | "rust-toolchain.toml"
            | "rust-toolchain"
            | "clippy.toml"
            | ".clippy.toml"
            | "rustfmt.toml"
            | ".rustfmt.toml"
            | "deny.toml"
            | "Cross.toml"
            | "taplo.toml"
            | "oms-module.toml"
            | "package.json"
            | "biome.json"
            | "biome.jsonc"
            | "deno.json"
            | "deno.jsonc"
            | "bunfig.toml"
            | ".nvmrc"
            | ".node-version"
            | "pyproject.toml"
            | "ruff.toml"
            | ".ruff.toml"
            | "mypy.ini"
            | ".mypy.ini"
            | "pyrightconfig.json"
            | "pytest.ini"
            | "setup.cfg"
            | "setup.py"
            | "tox.ini"
            | ".flake8"
            | ".python-version"
            | "constraints.txt"
            | "requirements.txt"
            | "go.mod"
            | "go.work"
            | ".golangci.yml"
            | ".golangci.yaml"
            | ".golangci.toml"
            | ".golangci.json"
            | ".shellcheckrc"
            | ".editorconfig"
            | "Makefile"
            | "GNUmakefile"
            | "Justfile"
            | "justfile"
    ) {
        return true;
    }
    let lower = file_name.to_ascii_lowercase();
    let ext = Path::new(&lower)
        .extension()
        .and_then(|val| val.to_str())
        .unwrap_or("");
    ((lower.starts_with("tsconfig") || lower.starts_with("jsconfig")) && ext == "json")
        || lower.starts_with("eslint.config.")
        || lower.starts_with(".eslintrc")
        || lower.starts_with(".prettierrc")
        || lower.starts_with("prettier.config.")
        || lower.starts_with("vitest.config.")
        || lower.starts_with("jest.config.")
        || lower.starts_with("babel.config.")
        || lower.starts_with(".babelrc")
        || lower.starts_with("vite.config.")
        || lower.starts_with("webpack.config.")
        || lower.starts_with("next.config.")
        || (lower.starts_with("requirements") && ext == "txt")
}

/// Compute a deterministic SHA-256 verification revision over raw file digests and coverage gaps.
pub fn compute_verification_revision(
    file_digests: &BTreeMap<String, String>,
    gaps: &[String],
) -> String {
    let mut hasher = Sha256::new();
    for (rel_path, digest) in file_digests {
        hasher.update(rel_path.as_bytes());
        hasher.update(b"\0");
        hasher.update(digest.as_bytes());
        hasher.update(b"\n");
    }
    hasher.update(b"--gaps--\n");
    for gap in gaps {
        hasher.update(gap.as_bytes());
        hasher.update(b"\n");
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        hex.push(hex_nibble(byte >> 4));
        hex.push(hex_nibble(byte & 0x0f));
    }
    hex
}

impl BrokeredWorkspaceReader<'_> {
    /// Hash every verification-relevant workspace input (source files, manifests, lockfiles, tool
    /// configuration files including `.cargo/config.toml` and dotfile configs, and shell scripts)
    /// into a deterministic [`VerificationInputSnapshot`].
    pub async fn load_verification_inputs(
        &self,
        anchor: &RelativeResourcePath,
        snapshot: &WorkspaceSnapshot,
    ) -> Result<VerificationInputSnapshot, SdkError> {
        let (entries, mut extra_gaps) = self.list_verification_input_files(anchor).await?;
        let mut gaps = snapshot.gaps.clone();
        gaps.append(&mut extra_gaps);

        let mut digests = BTreeMap::new();
        for (path, loaded) in &snapshot.files {
            digests.insert(path.clone(), loaded.raw_digest.clone());
        }

        let mut total_extra_bytes = 0usize;
        let mut oversized = 0usize;
        let mut unreadable = 0usize;
        let max_file_u64 = u64::try_from(self.limits.max_file_bytes).unwrap_or(u64::MAX);

        for entry in entries {
            let key = entry.relative_path.as_str();
            if let Some(loaded) = snapshot.files.get(key) {
                if loaded.byte_size != entry.byte_size {
                    return Err(SdkError::FenceConflict(format!(
                        "verification input `{key}` changed size during snapshot ({} -> {} bytes)",
                        loaded.byte_size, entry.byte_size
                    )));
                }
                continue;
            }
            if entry.byte_size > max_file_u64 {
                oversized = oversized.saturating_add(1);
                continue;
            }
            let remaining_budget = self
                .limits
                .max_total_bytes
                .saturating_sub(total_extra_bytes);
            if remaining_budget == 0
                || entry.byte_size > u64::try_from(remaining_budget).unwrap_or(u64::MAX)
            {
                gaps.push(format!(
                    "verification input byte budget reached at {} bytes",
                    self.limits.max_total_bytes
                ));
                break;
            }
            let read_cap = self.limits.max_file_bytes.min(remaining_budget);
            match self
                .read_raw_bytes_checked(&entry.relative_path, read_cap)
                .await
            {
                Ok(raw) => {
                    if raw.byte_size != entry.byte_size {
                        return Err(SdkError::FenceConflict(format!(
                            "verification input `{key}` changed size between listing ({} bytes) and read ({} bytes)",
                            entry.byte_size, raw.byte_size
                        )));
                    }
                    total_extra_bytes = total_extra_bytes
                        .saturating_add(usize::try_from(raw.byte_size).unwrap_or(usize::MAX));
                    digests.insert(key.to_owned(), raw.raw_digest);
                }
                Err(CheckedReadError::TruncatedOrOversized(detail)) => {
                    return Err(SdkError::FenceConflict(format!(
                        "list/read growth race on verification input `{key}` (listed {} bytes): {detail}",
                        entry.byte_size
                    )));
                }
                Err(CheckedReadError::SizeRace(detail)) => {
                    return Err(SdkError::FenceConflict(detail));
                }
                Err(CheckedReadError::Sdk(
                    error @ (SdkError::CapabilityDenied(_)
                    | SdkError::Cancelled(_)
                    | SdkError::StaleEpoch(_)
                    | SdkError::FenceConflict(_)),
                )) => {
                    return Err(error);
                }
                Err(CheckedReadError::NonUtf8(_) | CheckedReadError::Sdk(_)) => {
                    unreadable = unreadable.saturating_add(1);
                }
            }
        }

        if oversized > 0 {
            gaps.push(format!(
                "{oversized} oversized verification input(s) omitted"
            ));
        }
        if unreadable > 0 {
            gaps.push(format!(
                "{unreadable} unreadable verification input(s) omitted"
            ));
        }
        let revision_incomplete = snapshot.revision_incomplete || !gaps.is_empty();
        let revision = compute_verification_revision(&digests, &gaps);
        Ok(VerificationInputSnapshot {
            files: digests,
            gaps,
            revision,
            revision_incomplete,
        })
    }

    async fn list_verification_input_files(
        &self,
        anchor: &RelativeResourcePath,
    ) -> Result<(Vec<WorkspaceFileEntry>, Vec<String>), SdkError> {
        require_fs_list(self.invocation, self.root_handle, anchor)?;
        let mut stack: Vec<(RelativeResourcePath, usize)> = vec![(anchor.clone(), 0)];
        let mut entries = Vec::new();
        let mut gaps = Vec::new();
        let mut depth_capped = false;

        while let Some((dir_path, depth)) = stack.pop() {
            if self.ctx.cancel.is_cancelled() {
                return Err(SdkError::Cancelled(
                    "verification input listing cancelled".to_owned(),
                ));
            }
            require_fs_list(self.invocation, self.root_handle, &dir_path)?;
            let listing = self
                .ctx
                .host_caps
                .fs_list(HostFsListRequest {
                    root_handle: self.root_handle.clone(),
                    relative_path: dir_path.clone(),
                    max_entries: MAX_LIST_ENTRIES_PER_DIR,
                    lease_epoch: self.epochs.lease_epoch,
                    policy_epoch: self.epochs.policy_epoch,
                    capability_epoch: self.epochs.capability_epoch,
                })
                .await?;
            if listing.truncated {
                gaps.push(format!(
                    "verification directory listing truncated at `{}`",
                    dir_path.as_str()
                ));
            }
            let mut subdirs = Vec::new();
            for item in listing.entries {
                if item.is_dir && DENIED_DIRS.contains(&item.name.as_str()) {
                    continue;
                }
                let joined = if dir_path.is_root() {
                    item.name.clone()
                } else {
                    format!("{}/{}", dir_path.as_str(), item.name)
                };
                let Ok(rel_path) = RelativeResourcePath::parse(&joined) else {
                    continue;
                };
                if item.is_dir {
                    let next_depth = depth.saturating_add(1);
                    if next_depth > self.limits.max_walk_depth {
                        depth_capped = true;
                    } else {
                        subdirs.push((rel_path, next_depth));
                    }
                    continue;
                }
                if !is_verification_input_file(rel_path.as_str()) {
                    continue;
                }
                if entries.len() >= self.limits.max_files {
                    gaps.push(format!(
                        "verification input file cap reached at {}",
                        self.limits.max_files
                    ));
                    stack.clear();
                    break;
                }
                entries.push(WorkspaceFileEntry {
                    relative_path: rel_path,
                    byte_size: item.byte_size,
                });
            }
            subdirs.sort_by(|left, right| right.0.as_str().cmp(left.0.as_str()));
            stack.extend(subdirs);
        }

        if depth_capped {
            gaps.push(format!(
                "verification input traversal capped at depth {}",
                self.limits.max_walk_depth
            ));
        }
        entries.sort_by(|left, right| {
            left.relative_path
                .as_str()
                .cmp(right.relative_path.as_str())
        });
        Ok((entries, gaps))
    }
}
