//! Codebase insight 11-tool suite ([`InsightPack`]) and integrity-checked [`EvidenceLedger`].
//!
//! All 11 [`oms_sdk::Tool`] implementations share a single [`EvidenceLedger`], enforce fail-closed
//! empty-grant refusal (`SdkError::CapabilityDenied`), and strictly separate read-only `FsRead`
//! tools from confined `SchedulingClass::Exec` tools (`oms-confinement`).

mod bench_env;
mod context_contract;
mod digest;
mod evidence;
mod graph;
mod slice_impact;
mod survey_changes;
mod verify_probe;

use std::{path::PathBuf, sync::Arc};

pub use bench_env::{
    BENCH_TOOL_ID, BenchTool, ENVIRONMENT_TOOL_ID, EnvironmentTool, ToolchainKind,
};
pub use context_contract::{CONTEXT_TOOL_ID, CONTRACT_TOOL_ID, ContextDeltaTool, ContractTool};
pub use digest::{DIGEST_TOOL_ID, DigestTool};
pub use evidence::{EvidenceLedger, RecordVerificationInput, VerificationEvidence};
pub use graph::{
    ImportEdge, SourceFile, SourceGraph, SymbolDeclaration, SymbolKind, fit_budget_rows,
    scan_declarations,
};
use oms_sdk::{RpcToolServer, Tool};
pub use slice_impact::{IMPACT_TOOL_ID, ImpactTool, SLICE_TOOL_ID, SliceTool};
pub use survey_changes::{
    CHANGES_TOOL_ID, ChangesTool, SURVEY_TOOL_ID, SurveyTool, TrackedChangeRecord,
};
pub use verify_probe::{PROBE_TOOL_ID, ProbeTool, VERIFY_TOOL_ID, VerifyTool};

use crate::{
    caps::DEFAULT_ROOT_HANDLE,
    confined_exec::{ConfinedExecPort, OmsConfinedExecutor},
    limits::InsightLimits,
};

/// Configuration for building an [`InsightPack`] (and its 11 constituent tools).
#[derive(Debug, Clone)]
pub struct InsightPackConfig {
    /// Default workspace root resource handle advertised by descriptors and used when omitted.
    pub default_root_handle: String,
    /// Workspace directory passed to confined execution tools (`verify`, `bench`, `environment`).
    pub workspace_dir: PathBuf,
    /// Clamped resource caps (`CS-37`).
    pub limits: InsightLimits,
    /// Optional shared [`EvidenceLedger`]; a fresh ledger is created when `None`.
    pub ledger: Option<Arc<EvidenceLedger>>,
    /// Optional custom [`ConfinedExecPort`]; defaults to [`OmsConfinedExecutor`].
    pub executor: Option<Arc<dyn ConfinedExecPort>>,
}

impl InsightPackConfig {
    /// Create an [`InsightPackConfig`] scoped to `workspace_dir` with secure defaults.
    pub fn new(workspace_dir: impl Into<PathBuf>) -> Self {
        Self {
            default_root_handle: DEFAULT_ROOT_HANDLE.to_owned(),
            workspace_dir: workspace_dir.into(),
            limits: InsightLimits::default(),
            ledger: None,
            executor: None,
        }
    }

    /// Override the default workspace root handle.
    pub fn with_root_handle(mut self, root_handle: impl Into<String>) -> Self {
        self.default_root_handle = root_handle.into();
        self
    }

    /// Override resource limits (automatically clamped to crate hard ceilings).
    pub fn with_limits(mut self, limits: InsightLimits) -> Self {
        self.limits = limits.clamped();
        self
    }

    /// Attach a shared [`EvidenceLedger`].
    pub fn with_ledger(mut self, ledger: Arc<EvidenceLedger>) -> Self {
        self.ledger = Some(ledger);
        self
    }

    /// Attach a custom [`ConfinedExecPort`] (for deterministic offline tests).
    pub fn with_executor(mut self, executor: Arc<dyn ConfinedExecPort>) -> Self {
        self.executor = Some(executor);
        self
    }
}

/// Complete 11-tool codebase insight bundle sharing an integrity-checked [`EvidenceLedger`].
pub struct InsightPack {
    ledger: Arc<EvidenceLedger>,
    slice: Arc<SliceTool>,
    impact: Arc<ImpactTool>,
    verify: Arc<VerifyTool>,
    context_delta: Arc<ContextDeltaTool>,
    contract: Arc<ContractTool>,
    probe: Arc<ProbeTool>,
    digest: Arc<DigestTool>,
    survey: Arc<SurveyTool>,
    changes: Arc<ChangesTool>,
    bench: Arc<BenchTool>,
    environment: Arc<EnvironmentTool>,
}

impl InsightPack {
    /// Construct all 11 insight tools wired to a shared [`EvidenceLedger`] and confined executor.
    pub fn new(config: InsightPackConfig) -> Self {
        let limits = config.limits.clamped();
        let ledger = config
            .ledger
            .unwrap_or_else(|| Arc::new(EvidenceLedger::new()));
        let executor: Arc<dyn ConfinedExecPort> = config
            .executor
            .unwrap_or_else(|| Arc::new(OmsConfinedExecutor));

        let slice = Arc::new(SliceTool::new(config.default_root_handle.clone(), limits));
        let impact = Arc::new(ImpactTool::new(config.default_root_handle.clone(), limits));
        let verify = Arc::new(VerifyTool::new(
            config.default_root_handle.clone(),
            config.workspace_dir.clone(),
            limits,
            Arc::clone(&ledger),
            Arc::clone(&executor),
        ));
        let context_delta = Arc::new(ContextDeltaTool::new(
            config.default_root_handle.clone(),
            limits,
        ));
        let contract = Arc::new(ContractTool::new(
            config.default_root_handle.clone(),
            limits,
        ));
        let probe = Arc::new(ProbeTool::new(limits, Arc::clone(&executor)));
        let digest = Arc::new(DigestTool::new(config.default_root_handle.clone(), limits));
        let survey = Arc::new(SurveyTool::new(config.default_root_handle.clone(), limits));
        let changes = Arc::new(ChangesTool::new(
            config.default_root_handle.clone(),
            limits,
            Arc::clone(&ledger),
        ));
        let bench = Arc::new(BenchTool::new(
            config.default_root_handle,
            config.workspace_dir.clone(),
            limits,
            Arc::clone(&executor),
        ));
        let environment = Arc::new(EnvironmentTool::new(config.workspace_dir, limits, executor));

        Self {
            ledger,
            slice,
            impact,
            verify,
            context_delta,
            contract,
            probe,
            digest,
            survey,
            changes,
            bench,
            environment,
        }
    }

    /// Borrow the shared [`EvidenceLedger`].
    pub fn ledger(&self) -> Arc<EvidenceLedger> {
        Arc::clone(&self.ledger)
    }

    /// Return all 11 [`oms_sdk::Tool`] trait objects in canonical registration order.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![
            Arc::clone(&self.slice) as Arc<dyn Tool>,
            Arc::clone(&self.impact) as Arc<dyn Tool>,
            Arc::clone(&self.verify) as Arc<dyn Tool>,
            Arc::clone(&self.context_delta) as Arc<dyn Tool>,
            Arc::clone(&self.contract) as Arc<dyn Tool>,
            Arc::clone(&self.probe) as Arc<dyn Tool>,
            Arc::clone(&self.digest) as Arc<dyn Tool>,
            Arc::clone(&self.survey) as Arc<dyn Tool>,
            Arc::clone(&self.changes) as Arc<dyn Tool>,
            Arc::clone(&self.bench) as Arc<dyn Tool>,
            Arc::clone(&self.environment) as Arc<dyn Tool>,
        ]
    }

    /// Register all 11 insight tools into an [`RpcToolServer`].
    pub fn register_into(&self, mut server: RpcToolServer) -> RpcToolServer {
        for tool in self.tools() {
            server = server.with_tool(tool);
        }
        server
    }

    /// Access [`SliceTool`].
    pub fn slice(&self) -> Arc<SliceTool> {
        Arc::clone(&self.slice)
    }

    /// Access [`ImpactTool`].
    pub fn impact(&self) -> Arc<ImpactTool> {
        Arc::clone(&self.impact)
    }

    /// Access [`VerifyTool`].
    pub fn verify(&self) -> Arc<VerifyTool> {
        Arc::clone(&self.verify)
    }

    /// Access [`ContextDeltaTool`].
    pub fn context_delta(&self) -> Arc<ContextDeltaTool> {
        Arc::clone(&self.context_delta)
    }

    /// Access [`ContractTool`].
    pub fn contract(&self) -> Arc<ContractTool> {
        Arc::clone(&self.contract)
    }

    /// Access [`ProbeTool`].
    pub fn probe(&self) -> Arc<ProbeTool> {
        Arc::clone(&self.probe)
    }

    /// Access [`DigestTool`].
    pub fn digest(&self) -> Arc<DigestTool> {
        Arc::clone(&self.digest)
    }

    /// Access [`SurveyTool`].
    pub fn survey(&self) -> Arc<SurveyTool> {
        Arc::clone(&self.survey)
    }

    /// Access [`ChangesTool`].
    pub fn changes(&self) -> Arc<ChangesTool> {
        Arc::clone(&self.changes)
    }

    /// Access [`BenchTool`].
    pub fn bench(&self) -> Arc<BenchTool> {
        Arc::clone(&self.bench)
    }

    /// Access [`EnvironmentTool`].
    pub fn environment(&self) -> Arc<EnvironmentTool> {
        Arc::clone(&self.environment)
    }
}
