//! Centralized resource caps (`CS-37`) shared across `insight`, `jfind`, `cleanse`, and
//! `compress`.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Default maximum indexed workspace files per analysis call.
pub const DEFAULT_MAX_FILES: usize = 4_096;

/// Hard upper bound on indexed workspace files per analysis call.
pub const HARD_MAX_FILES: usize = 16_000;

/// Default maximum bytes read from a single workspace file (2 MiB).
pub const DEFAULT_MAX_FILE_BYTES: usize = 2 * 1024 * 1024;

/// Hard upper bound on bytes read from a single workspace file (4 MiB).
pub const HARD_MAX_FILE_BYTES: usize = 4 * 1024 * 1024;

/// Default maximum total source bytes loaded across a workspace graph (32 MiB).
pub const DEFAULT_MAX_TOTAL_BYTES: usize = 32 * 1024 * 1024;

/// Hard upper bound on total source bytes loaded across a workspace graph (192 MiB).
pub const HARD_MAX_TOTAL_BYTES: usize = 192 * 1024 * 1024;

/// Maximum directory recursion depth during workspace traversal.
pub const MAX_WALK_DEPTH: usize = 32;

/// Maximum entries requested in a single brokered `fs_list` call.
pub const MAX_LIST_ENTRIES_PER_DIR: u32 = 2_048;

/// Default maximum output bytes returned in a `ToolOutput` text block (128 KiB).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 128 * 1024;

/// Hard maximum output bytes returned in a `ToolOutput` text block (1 MiB).
pub const HARD_MAX_OUTPUT_BYTES: usize = 1024 * 1024;

/// Default maximum single-read chunk size requested from `HostCapProxy::fs_read` (256 KiB).
pub const DEFAULT_BROKER_READ_CHUNK_BYTES: u32 = 256 * 1024;

/// Maximum passages kept per file during `jfind` window selection.
pub const MAX_PASSAGES_PER_FILE: usize = 24;

/// Hard upper bound on total passages verified across all files in one `jfind` search.
pub const HARD_MAX_VERIFIED_PASSAGES: usize = 40;

/// Maximum bytes per `jfind` passage window (including `L<n>| ` line prefixes).
pub const MAX_PASSAGE_BYTES: usize = 8 * 1024;

/// Maximum bytes per `jfind` verbatim passage sketch card.
pub const MAX_SKETCH_BYTES: usize = 384;

/// Hard upper bound on files read and windowed in one `jfind` search.
pub const HARD_MAX_JFIND_FILES_READ: usize = 20;

/// Default parallel repair workers in `cleanse`.
pub const DEFAULT_MAX_CLEANSE_WORKERS: usize = 4;

/// Hard upper bound on parallel repair workers in `cleanse`.
pub const HARD_MAX_CLEANSE_WORKERS: usize = 16;

/// Hard upper bound on diagnostics tracked in a single `cleanse` run.
pub const MAX_CLEANSE_DIAGNOSTICS: usize = 2_048;

/// Default compression rewrite/review rounds in `compress`.
pub const DEFAULT_MAX_COMPRESS_ROUNDS: u32 = 3;

/// Hard upper bound on compression rewrite/review rounds in `compress`.
pub const HARD_MAX_COMPRESS_ROUNDS: u32 = 8;

/// Hard upper bound on declared losses per `LossManifest`.
pub const MAX_COMPRESS_LOSSES: usize = 128;

/// Hard upper bound on bytes of a single document accepted by `compress` (512 KiB).
pub const MAX_COMPRESS_DOCUMENT_BYTES: usize = 512 * 1024;

/// Hard upper bound on steps executed by `ProbeTool`.
pub const MAX_PROBE_STEPS: usize = 24;

/// Hard upper bound on initial fixture files accepted by `ProbeTool`.
pub const MAX_PROBE_FILES: usize = 48;

/// Hard upper bound on combined output bytes captured by `ProbeTool` (4 MiB).
pub const MAX_PROBE_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

/// Hard upper bound on total variant launches in `BenchTool`.
pub const MAX_BENCH_LAUNCHES: usize = 128;

/// Hard upper bound on argument bytes per `BenchTool` variant invocation (16 KiB).
pub const MAX_BENCH_ARGV_BYTES: usize = 16 * 1024;

/// Maximum records retained in an [`crate::insight::EvidenceLedger`].
pub const MAX_EVIDENCE_ENTRIES: usize = 256;

/// Maximum diagnostics recorded per verification evidence entry.
pub const MAX_EVIDENCE_DIAGNOSTICS: usize = 32;

/// Maximum paths recorded per verification evidence entry.
pub const MAX_EVIDENCE_PATHS: usize = 128;

/// Default per-command timeout for confined subprocesses (30 seconds).
pub const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(30);

/// Hard upper bound for confined subprocess timeout (5 minutes).
pub const HARD_MAX_COMMAND_TIMEOUT: Duration = Duration::from_secs(300);

/// Default maximum bytes captured across stdout and stderr for confined subprocesses (256 KiB).
pub const DEFAULT_CAPTURE_BYTES: usize = 256 * 1024;

/// Hard maximum bytes captured across stdout and stderr for confined subprocesses (2 MiB).
pub const HARD_MAX_CAPTURE_BYTES: usize = 2 * 1024 * 1024;

/// Finite open-file ceiling (`RLIMIT_NOFILE`) for single-process confined commands.
pub const CONFINED_SINGLE_MAX_OPEN_FILES: u64 = 64;

/// Finite open-file ceiling (`RLIMIT_NOFILE`) for subprocess-capable confined checkers.
pub const CONFINED_SUBPROCESS_MAX_OPEN_FILES: u64 = 256;

/// Finite file-size ceiling (`RLIMIT_FSIZE`) for single-process confined commands (16 MiB).
pub const CONFINED_SINGLE_MAX_FILE_SIZE_BYTES: u64 = 16 * 1024 * 1024;

/// Finite file-size ceiling (`RLIMIT_FSIZE`) for subprocess-capable confined checkers (64 MiB).
pub const CONFINED_SUBPROCESS_MAX_FILE_SIZE_BYTES: u64 = 64 * 1024 * 1024;

/// Finite virtual address-space ceiling (`RLIMIT_AS`) for single-process confined commands (512 MiB).
pub const CONFINED_SINGLE_MAX_ADDRESS_SPACE_BYTES: u64 = 512 * 1024 * 1024;

/// Finite virtual address-space ceiling (`RLIMIT_AS`) for subprocess-capable checkers (2 GiB).
pub const CONFINED_SUBPROCESS_MAX_ADDRESS_SPACE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Finite process/thread ceiling (`RLIMIT_NPROC` / Job active processes) for single-process runs.
pub const CONFINED_SINGLE_MAX_PROCESSES: u64 = 16;

/// Finite process/thread ceiling (`RLIMIT_NPROC` / Job active processes) for subprocess checkers.
pub const CONFINED_SUBPROCESS_MAX_PROCESSES: u64 = 128;

/// Hard upper bound on cumulative CPU time (`RLIMIT_CPU`) for subprocess checkers (600 seconds).
pub const HARD_MAX_SUBPROCESS_CPU_SECONDS: u64 = 600;

/// Tunable resource limits clamped strictly to crate hard caps (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct InsightLimits {
    /// Maximum workspace files indexed in one pass (`<= HARD_MAX_FILES`).
    pub max_files: usize,
    /// Maximum bytes read from any single file (`<= HARD_MAX_FILE_BYTES`).
    pub max_file_bytes: usize,
    /// Maximum aggregate bytes read across all files (`<= HARD_MAX_TOTAL_BYTES`).
    pub max_total_bytes: usize,
    /// Maximum directory traversal depth (`<= MAX_WALK_DEPTH`).
    pub max_walk_depth: usize,
    /// Maximum output bytes returned in a `ToolOutput` text block (`<= HARD_MAX_OUTPUT_BYTES`).
    pub max_output_bytes: usize,
    /// Maximum passages verified in `jfind` (`<= HARD_MAX_VERIFIED_PASSAGES`).
    pub max_verified_passages: usize,
    /// Maximum concurrent `cleanse` repair workers (`<= HARD_MAX_CLEANSE_WORKERS`).
    pub max_cleanse_workers: usize,
    /// Per-command execution timeout (`<= HARD_MAX_COMMAND_TIMEOUT`).
    pub command_timeout: Duration,
    /// Maximum captured bytes per confined command (`<= HARD_MAX_CAPTURE_BYTES`).
    pub max_capture_bytes: usize,
}

impl Default for InsightLimits {
    fn default() -> Self {
        Self {
            max_files: DEFAULT_MAX_FILES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_MAX_TOTAL_BYTES,
            max_walk_depth: MAX_WALK_DEPTH,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_verified_passages: HARD_MAX_VERIFIED_PASSAGES,
            max_cleanse_workers: DEFAULT_MAX_CLEANSE_WORKERS,
            command_timeout: DEFAULT_COMMAND_TIMEOUT,
            max_capture_bytes: DEFAULT_CAPTURE_BYTES,
        }
    }
}

impl InsightLimits {
    /// Return a copy with every field clamped to its crate-wide hard ceiling and non-zero floor.
    pub fn clamped(&self) -> Self {
        Self {
            max_files: self.max_files.clamp(1, HARD_MAX_FILES),
            max_file_bytes: self.max_file_bytes.clamp(1, HARD_MAX_FILE_BYTES),
            max_total_bytes: self.max_total_bytes.clamp(1, HARD_MAX_TOTAL_BYTES),
            max_walk_depth: self.max_walk_depth.clamp(1, MAX_WALK_DEPTH),
            max_output_bytes: self.max_output_bytes.clamp(256, HARD_MAX_OUTPUT_BYTES),
            max_verified_passages: self
                .max_verified_passages
                .clamp(1, HARD_MAX_VERIFIED_PASSAGES),
            max_cleanse_workers: self.max_cleanse_workers.clamp(1, HARD_MAX_CLEANSE_WORKERS),
            command_timeout: self
                .command_timeout
                .clamp(Duration::from_millis(50), HARD_MAX_COMMAND_TIMEOUT),
            max_capture_bytes: self.max_capture_bytes.clamp(1024, HARD_MAX_CAPTURE_BYTES),
        }
    }
}
