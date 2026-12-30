//! Parallel project diagnostics discovery, parsing, file-disjoint partitioning, and bounded
//! repair orchestration (`cleanse`).

mod discovery;
mod orchestrator;
mod parser;
mod partitioner;

pub(crate) use discovery::shellcheck_batches;
pub use discovery::{
    CheckerDiscovery, CheckerExecutionState, CheckerPlan, CleanseCheckResult,
    CleanseDiagnosticReport, DiscoveryOptions, SkippedCheck,
};
pub use orchestrator::{
    CleanseConfig, CleanseLoopResult, CleanseOrchestrator, CleanseRunStatus, RepairWorkerOutcome,
    RepairWorkerPort,
};
pub use parser::{
    CleanseDiagnostic, CleanseSeverity, DiagnosticParseInput, DiagnosticParseOutcome,
    DiagnosticParser, ParserKind, StreamDiagnosticParser, diagnostic_key,
};
pub use partitioner::{
    CleanseAssignment, DisjointFilePartitioner, FileIssueGroup, diagnostic_weight,
};
