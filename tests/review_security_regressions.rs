//! Adversarial regression tests covering all 6 merge-blocking correctness and authority defects
//! (`CS-53`, `CS-84`):
//! 1. Brokered file truncation refusal and list/read growth race rejection (`workspace_fs.rs`).
//! 2. Verification path validation, derived coverage, command-only distinction, and lockfile/tool
//!    config revision hashing (`insight/verify.rs`, `insight/evidence.rs`, `workspace_fs`).
//! 3. Cleanse fail-closed handling of timeout, cancellation, truncation, non-zero exit, and parser
//!    incompleteness (`cleanse/discovery.rs`, `cleanse/orchestrator.rs`, `cleanse/parser.rs`).
//! 4. Host-controlled program-handle allowlist blocking Python/Node/arbitrary PATH executables
//!    across all execution surfaces (`caps.rs`, `confined_exec.rs`).
//! 5. Exact approved-byte binding (zero post-review newline mutation) and source digest CAS before
//!    in-place compression publication (`compress/workflow.rs`, `compress/model.rs`).
//! 6. Brokered `jfind` endpoint/credential egress declaration & enforcement, cancellable DNS/HTTP,
//!    and finite fail-closed subprocess rlimits (`jfind/tool.rs`, `jfind/judge.rs`, `confined_exec.rs`).

use std::{
    collections::BTreeMap,
    net::SocketAddr,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use oms_confinement::ResourceLimits;
use oms_contracts::{
    ApprovalSeverity, BranchId, CapabilityEpoch, CapabilitySpec, FsConstraints, HttpBrokerRequest,
    HttpBrokerResponse, LeaseEpoch, LogicalCallId, NetworkProtocol, PolicyEpoch, RedirectPolicy,
    RelativeResourcePath, ResourceHandleId, SecretHandleId, SessionId, SpeculationClass,
    ToolInvocation, TurnId,
};
use oms_sdk::{
    CancelSignal, EarlierSettled, EpochSnapshot, HostCapProxy, HostFsDirEntry, HostFsListRequest,
    HostFsListResponse, HostFsReadRequest, HostFsReadResponse, HostFsWriteRequest,
    HostFsWriteResponse, HttpCredentialBroker, PinnedHttpResponseHead, PinnedHttpResponseStream,
    ProgressReporter, SdkError, Tool, ToolExecutionContext,
};
use oms_tool_insight::{
    BENCH_PROGRAM_HANDLE, BrokeredCheckSpec, BrokeredHttpJudge, BrokeredHttpJudgeConfig,
    BrokeredWorkspaceReader, CHECKER_CARGO_HANDLE, CHECKER_PROGRAM_HANDLE, CapturedStreamIdentity,
    ConfinedCommandRequest, ConfinedCommandResult, ConfinedExecPort, DEFAULT_ROOT_HANDLE,
    InsightError, InsightLimits, InsightPack, InsightPackConfig, JUDGE_SECRET_OPERATION,
    JfindConfig, JfindTool, JudgeDnsResolver, OmsConfinedExecutor, PassageJudgePort,
    ProgramAllowlist, REDACTED_MARKER, StaticJudgeDnsResolver, TOOLCHAIN_PROGRAM_HANDLE,
    VerificationEvidenceKind,
    cleanse::{
        CheckerDiscovery, CheckerExecutionState, CheckerPlan, CleanseAssignment,
        CleanseCheckResult, CleanseConfig, CleanseDiagnostic, CleanseDiagnosticReport,
        CleanseOrchestrator, CleanseRunStatus, CleanseSeverity, DiscoveryOptions, ParserKind,
        RepairWorkerOutcome, RepairWorkerPort, SkippedCheck,
    },
    compress::{
        BrokeredCasWritePort, BrokeredCasWriteRequest, CasPublicationCapability, CompressConfig,
        CompressRequest, CompressStatus, CompressWorkflow, ConfinedCasRootConfig,
        ConfinedRootCasWriter, ContentCasPrecondition, DestinationCasPrecondition,
        DraftReviewerPort, LossManifest, ReviewPromptContext, ReviewerAction,
        SourceCasPrecondition,
    },
    confined_resource_limits,
    insight::TrackedChangeRecord,
    jfind::JudgeFilenameCandidate,
    network_connect_capability, sanitize_json_value, secret_use_capability,
    validate_finite_rlimits,
    workspace_fs::sha256_hex,
};
use serde_json::json;

#[derive(Debug, Default)]
struct AdversarialHostFs {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
    list_size_overrides: Mutex<BTreeMap<String, u64>>,
    force_eof_false_for: Mutex<Option<String>>,
    force_empty_non_eof_for: Mutex<Option<String>>,
    force_short_eof_total_for: Mutex<Option<(String, u64)>>,
    grow_on_second_chunk_for: Mutex<Option<(String, Vec<u8>)>>,
    read_calls: AtomicUsize,
    write_calls: AtomicUsize,
    cas_write_calls: AtomicUsize,
}

impl AdversarialHostFs {
    fn from_files(entries: &[(&str, &str)]) -> Arc<Self> {
        let mut map = BTreeMap::new();
        for (path, content) in entries {
            map.insert((*path).to_owned(), content.as_bytes().to_vec());
        }
        Arc::new(Self {
            files: Mutex::new(map),
            ..Self::default()
        })
    }

    fn set_file(&self, path: &str, content: &str) {
        self.files
            .lock()
            .unwrap()
            .insert(path.to_owned(), content.as_bytes().to_vec());
    }

    fn set_listed_size(&self, path: &str, size: u64) {
        self.list_size_overrides
            .lock()
            .unwrap()
            .insert(path.to_owned(), size);
    }

    fn read_back(&self, path: &str) -> Option<String> {
        self.files
            .lock()
            .unwrap()
            .get(path)
            .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
    }

    fn write_count(&self) -> usize {
        self.write_calls.load(Ordering::SeqCst)
    }

    fn cas_write_count(&self) -> usize {
        self.cas_write_calls.load(Ordering::SeqCst)
    }

    fn read_count(&self) -> usize {
        self.read_calls.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl HostCapProxy for AdversarialHostFs {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        let call_idx = self.read_calls.fetch_add(1, Ordering::SeqCst);
        let rel = req.relative_path.as_str();

        if let Some((ref target, ref grown)) = *self.grow_on_second_chunk_for.lock().unwrap() {
            if target == rel && call_idx >= 1 {
                self.files
                    .lock()
                    .unwrap()
                    .insert(rel.to_owned(), grown.clone());
            }
        }

        if self.force_empty_non_eof_for.lock().unwrap().as_deref() == Some(rel) {
            return Ok(HostFsReadResponse {
                content: Vec::new(),
                eof: false,
                total_size: 32,
            });
        }

        let guard = self.files.lock().unwrap();
        let Some(bytes) = guard.get(rel) else {
            return Err(SdkError::NotFound(rel.to_owned()));
        };
        let mut total_size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let start = usize::try_from(req.offset)
            .unwrap_or(bytes.len())
            .min(bytes.len());
        let max_len = usize::try_from(req.max_bytes).unwrap_or(0);
        let end = start.saturating_add(max_len).min(bytes.len());
        let slice = bytes.get(start..end).unwrap_or(&[]).to_vec();
        let mut eof = end >= bytes.len();

        if self.force_eof_false_for.lock().unwrap().as_deref() == Some(rel) {
            eof = false;
        }
        if let Some((ref target, fake_total)) = *self.force_short_eof_total_for.lock().unwrap() {
            if target == rel {
                eof = true;
                total_size = fake_total;
            }
        }

        Ok(HostFsReadResponse {
            content: slice,
            eof,
            total_size,
        })
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        let guard = self.files.lock().unwrap();
        let overrides = self.list_size_overrides.lock().unwrap();
        let prefix = req.relative_path.as_str();
        let mut entries = BTreeMap::<String, HostFsDirEntry>::new();

        for (full_path, bytes) in guard.iter() {
            let rest = if prefix.is_empty() {
                Some(full_path.as_str())
            } else {
                full_path
                    .strip_prefix(prefix)
                    .and_then(|tail| tail.strip_prefix('/'))
            };
            let Some(tail) = rest else {
                continue;
            };
            if let Some((dir_name, _)) = tail.split_once('/') {
                entries
                    .entry(dir_name.to_owned())
                    .or_insert(HostFsDirEntry {
                        name: dir_name.to_owned(),
                        is_dir: true,
                        byte_size: 0,
                    });
            } else {
                let reported_size = overrides
                    .get(full_path)
                    .copied()
                    .unwrap_or_else(|| u64::try_from(bytes.len()).unwrap_or(0));
                entries.insert(
                    tail.to_owned(),
                    HostFsDirEntry {
                        name: tail.to_owned(),
                        is_dir: false,
                        byte_size: reported_size,
                    },
                );
            }
        }
        Ok(HostFsListResponse {
            entries: entries.into_values().collect(),
            truncated: false,
        })
    }

    async fn fs_write(&self, req: HostFsWriteRequest) -> Result<HostFsWriteResponse, SdkError> {
        self.write_calls.fetch_add(1, Ordering::SeqCst);
        let len = u64::try_from(req.content.len()).unwrap_or(0);
        self.files
            .lock()
            .unwrap()
            .insert(req.relative_path.as_str().to_owned(), req.content);
        Ok(HostFsWriteResponse { bytes_written: len })
    }
}

#[async_trait]
impl BrokeredCasWritePort for AdversarialHostFs {
    fn supports_cas_capability(&self, _capability: CasPublicationCapability) -> bool {
        true
    }

    async fn fs_write_cas(
        &self,
        req: BrokeredCasWriteRequest,
    ) -> Result<HostFsWriteResponse, SdkError> {
        let mut guard = self.files.lock().unwrap();
        let Some(src_bytes) = guard.get(req.precondition.source.source_path.as_str()) else {
            return Err(SdkError::FenceConflict(
                "source missing prior to atomic CAS commit".to_owned(),
            ));
        };
        let observed_src_len = u64::try_from(src_bytes.len()).unwrap_or(u64::MAX);
        if observed_src_len != req.precondition.source.expected_bytes
            || sha256_hex(src_bytes) != req.precondition.source.expected_sha256
        {
            return Err(SdkError::FenceConflict(
                "source changed before atomic CAS commit".to_owned(),
            ));
        }
        match &req.precondition.destination {
            DestinationCasPrecondition::SameAsSource => {}
            DestinationCasPrecondition::MustNotExist => {
                if guard.contains_key(req.relative_path.as_str()) {
                    return Err(SdkError::FenceConflict(
                        "destination created concurrently before atomic CAS commit".to_owned(),
                    ));
                }
            }
            DestinationCasPrecondition::MustMatchDigest {
                expected_sha256,
                expected_bytes,
            } => {
                let Some(dest_bytes) = guard.get(req.relative_path.as_str()) else {
                    return Err(SdkError::FenceConflict(
                        "destination removed concurrently before atomic CAS commit".to_owned(),
                    ));
                };
                if u64::try_from(dest_bytes.len()).unwrap_or(u64::MAX) != *expected_bytes
                    || sha256_hex(dest_bytes) != *expected_sha256
                {
                    return Err(SdkError::FenceConflict(
                        "destination changed concurrently before atomic CAS commit".to_owned(),
                    ));
                }
            }
        }
        self.cas_write_calls.fetch_add(1, Ordering::SeqCst);
        let len = u64::try_from(req.content.len()).unwrap_or(0);
        guard.insert(req.relative_path.as_str().to_owned(), req.content);
        Ok(HostFsWriteResponse { bytes_written: len })
    }
}

#[derive(Debug, Default)]
struct QueueExec {
    calls: Mutex<Vec<ConfinedCommandRequest>>,
    responses: Mutex<Vec<ConfinedCommandResult>>,
}

impl QueueExec {
    fn with_responses(responses: Vec<ConfinedCommandResult>) -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::new(Vec::new()),
            responses: Mutex::new(responses),
        })
    }

    fn call_count(&self) -> usize {
        self.calls.lock().unwrap().len()
    }
}

#[async_trait]
impl ConfinedExecPort for QueueExec {
    async fn execute(
        &self,
        request: ConfinedCommandRequest,
        _cancel: CancelSignal,
    ) -> Result<ConfinedCommandResult, InsightError> {
        self.calls.lock().unwrap().push(request);
        let mut queue = self.responses.lock().unwrap();
        if queue.is_empty() {
            Ok(ConfinedCommandResult {
                exit_code: Some(0),
                stdout: String::new(),
                stderr: String::new(),
                stdout_identity: None,
                stderr_identity: None,
                truncated: false,
                timed_out: false,
                cancelled: false,
                duration_ms: 4,
            })
        } else {
            Ok(queue.remove(0))
        }
    }
}

fn make_ctx(host_caps: Arc<dyn HostCapProxy>, cancel: CancelSignal) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps,
        progress: ProgressReporter::noop(LogicalCallId::initial()),
        cancel,
        earlier_settled: EarlierSettled::default(),
    }
}

fn make_invocation(
    tool_id: &str,
    arguments_json: serde_json::Value,
    granted_capabilities: Vec<CapabilitySpec>,
) -> ToolInvocation {
    ToolInvocation {
        logical_call_id: LogicalCallId::initial(),
        tool_id: tool_id.to_owned(),
        arguments_json,
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        turn_id: TurnId::initial(),
        binding: None,
        granted_capabilities,
    }
}

fn fs_read_grant() -> CapabilitySpec {
    CapabilitySpec::FsRead {
        root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap(),
        subpath: None,
        constraints: FsConstraints {
            max_read_bytes: Some(4 * 1024 * 1024),
            allow_list_dir: true,
            allow_subdirectories: true,
            allowed_extensions: Vec::new(),
        },
    }
}

fn fs_write_grant() -> CapabilitySpec {
    CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap(),
        subpath: None,
        max_write_bytes: Some(4 * 1024 * 1024),
    }
}

fn spawn_grant(handle: &str) -> CapabilitySpec {
    CapabilitySpec::ProcessSpawn {
        allowed_program_handles: vec![ResourceHandleId::new(handle).unwrap()],
        allow_network: false,
    }
}

struct AlwaysApprove;

#[async_trait]
impl DraftReviewerPort for AlwaysApprove {
    async fn initial_draft(
        &self,
        _source_path: &str,
        _source_text: &str,
        _nonce: &str,
        _cancel: CancelSignal,
    ) -> Result<ReviewerAction, InsightError> {
        Ok(ReviewerAction::Rewrite {
            text: "short".to_owned(),
            losses: LossManifest::default(),
        })
    }

    async fn review_round(
        &self,
        _context: &ReviewPromptContext,
        _cancel: CancelSignal,
    ) -> Result<ReviewerAction, InsightError> {
        Ok(ReviewerAction::Approve {
            verdict: "ok".to_owned(),
        })
    }
}

struct VerifyingReviewer {
    draft: String,
    seen_digest: Arc<Mutex<Option<String>>>,
    mutate_on_review: Option<(Arc<AdversarialHostFs>, String, String)>,
}

#[async_trait]
impl DraftReviewerPort for VerifyingReviewer {
    async fn initial_draft(
        &self,
        _source_path: &str,
        _source_text: &str,
        _nonce: &str,
        _cancel: CancelSignal,
    ) -> Result<ReviewerAction, InsightError> {
        Ok(ReviewerAction::Rewrite {
            text: self.draft.clone(),
            losses: LossManifest::default(),
        })
    }

    async fn review_round(
        &self,
        context: &ReviewPromptContext,
        _cancel: CancelSignal,
    ) -> Result<ReviewerAction, InsightError> {
        *self.seen_digest.lock().unwrap() = Some(context.round.output_digest.clone());
        if let Some((ref fs, ref path, ref concurrent_edit)) = self.mutate_on_review {
            fs.set_file(path, concurrent_edit);
        }
        Ok(ReviewerAction::Approve {
            verdict: "Exact bytes approved.".to_owned(),
        })
    }
}

#[tokio::test]
async fn brokered_reader_rejects_reported_and_observed_truncation_across_context_digest_contract_and_compress()
 {
    let temp = tempfile::tempdir().unwrap();
    let tight_limits = InsightLimits {
        max_file_bytes: 64,
        ..InsightLimits::default()
    };
    let pack = InsightPack::new(InsightPackConfig::new(temp.path()).with_limits(tight_limits));
    let oversized_source = format!("pub fn alpha() {{ /* {} */ }}\n", "x".repeat(120));
    let oversized_doc = format!("word {}", "z".repeat(520 * 1024));
    let fs = AdversarialHostFs::from_files(&[
        ("src/big.rs", &oversized_source),
        ("logs/big.log", &oversized_source),
        ("docs/huge.md", &oversized_doc),
        ("src/exact.rs", &"a".repeat(64)),
    ]);

    // Reported truncation (> max_file_bytes) fails closed in context, digest, and contract.
    let ctx_err = pack
        .context_delta()
        .execute(
            make_invocation(
                "context",
                json!({ "path": "src/big.rs" }),
                vec![fs_read_grant()],
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(ctx_err, Err(SdkError::InvalidArgument(_))));

    let digest_err = pack
        .digest()
        .execute(
            make_invocation(
                "digest",
                json!({ "source": "logs/big.log" }),
                vec![fs_read_grant()],
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(digest_err, Err(SdkError::InvalidArgument(_))));

    let contract_err = pack
        .contract()
        .execute(
            make_invocation(
                "contract",
                json!({ "path": "src/big.rs" }),
                vec![fs_read_grant()],
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(contract_err, Err(SdkError::InvalidArgument(_))));

    // In-place compress on a >512 KiB file fails closed and NEVER overwrites with a 512 KiB prefix.
    let wf = CompressWorkflow::new(CompressConfig::default(), Arc::new(AlwaysApprove))
        .with_cas_writer(Arc::clone(&fs) as Arc<dyn BrokeredCasWritePort>);
    let huge_path = RelativeResourcePath::parse("docs/huge.md").unwrap();
    let compress_err = wf
        .run(
            &CompressRequest {
                root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap(),
                source_path: huge_path.clone(),
                output_path: Some(huge_path),
                overwrite: true,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        compress_err,
        Err(InsightError::Sdk(SdkError::InvalidArgument(_)))
    ));
    assert_eq!(fs.write_count(), 0);

    // Observed truncation (buffer hits cap without eof=true) fails closed.
    let inv = make_invocation("context", json!({}), vec![fs_read_grant()]);
    let ctx = make_ctx(
        Arc::clone(&fs) as Arc<dyn HostCapProxy>,
        CancelSignal::never(),
    );
    let root = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let reader = BrokeredWorkspaceReader::new(&inv, &ctx, &root, &tight_limits);
    *fs.force_eof_false_for.lock().unwrap() = Some("src/exact.rs".to_owned());
    let no_eof_err = reader
        .read_utf8_file(&RelativeResourcePath::parse("src/exact.rs").unwrap(), 64)
        .await;
    assert!(matches!(no_eof_err, Err(SdkError::InvalidArgument(_))));
    *fs.force_eof_false_for.lock().unwrap() = None;

    // Empty chunk without eof=true fails closed as FenceConflict.
    *fs.force_empty_non_eof_for.lock().unwrap() = Some("src/exact.rs".to_owned());
    let empty_err = reader
        .read_utf8_file(&RelativeResourcePath::parse("src/exact.rs").unwrap(), 64)
        .await;
    assert!(matches!(empty_err, Err(SdkError::FenceConflict(_))));
    *fs.force_empty_non_eof_for.lock().unwrap() = None;

    // Reported total_size mismatch against observed bytes at EOF fails closed as FenceConflict.
    *fs.force_short_eof_total_for.lock().unwrap() = Some(("src/exact.rs".to_owned(), 60));
    let mismatch_err = reader
        .read_utf8_file(&RelativeResourcePath::parse("src/exact.rs").unwrap(), 64)
        .await;
    assert!(matches!(mismatch_err, Err(SdkError::FenceConflict(_))));
    *fs.force_short_eof_total_for.lock().unwrap() = None;

    // Multi-chunk size change mid-read fails closed as FenceConflict.
    let multi_limits = InsightLimits {
        max_file_bytes: 512 * 1024,
        ..InsightLimits::default()
    };
    let chunked_fs = AdversarialHostFs::from_files(&[("src/chunked.rs", &"b".repeat(300 * 1024))]);
    *chunked_fs.grow_on_second_chunk_for.lock().unwrap() =
        Some(("src/chunked.rs".to_owned(), vec![b'b'; 320 * 1024]));
    let chunked_ctx = make_ctx(
        Arc::clone(&chunked_fs) as Arc<dyn HostCapProxy>,
        CancelSignal::never(),
    );
    let chunked_reader = BrokeredWorkspaceReader::new(&inv, &chunked_ctx, &root, &multi_limits);
    let mid_read_race = chunked_reader
        .read_utf8_file(
            &RelativeResourcePath::parse("src/chunked.rs").unwrap(),
            512 * 1024,
        )
        .await;
    assert!(matches!(mid_read_race, Err(SdkError::FenceConflict(_))));
}

#[tokio::test]
async fn brokered_snapshot_rejects_list_read_growth_races_instead_of_returning_partial_or_overbudget_files()
 {
    let limits = InsightLimits {
        max_file_bytes: 64,
        max_total_bytes: 128,
        ..InsightLimits::default()
    };
    let root = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let inv = make_invocation("slice", json!({}), vec![fs_read_grant()]);

    // Case 1: fs_list reports 16 bytes, but fs_read observes a file that grew past max_file_bytes.
    let fs_over_cap = AdversarialHostFs::from_files(&[("src/grew.rs", &"x".repeat(200))]);
    fs_over_cap.set_listed_size("src/grew.rs", 16);
    let ctx1 = make_ctx(
        Arc::clone(&fs_over_cap) as Arc<dyn HostCapProxy>,
        CancelSignal::never(),
    );
    let reader1 = BrokeredWorkspaceReader::new(&inv, &ctx1, &root, &limits);
    let err1 = reader1
        .load_snapshot(&RelativeResourcePath::root(), false, true)
        .await;
    assert!(matches!(err1, Err(SdkError::FenceConflict(_))));

    // Case 2: fs_list reports 16 bytes, and fs_read observes 40 bytes (grew between list and read).
    let fs_grew_in_cap = AdversarialHostFs::from_files(&[("src/grew.rs", &"y".repeat(40))]);
    fs_grew_in_cap.set_listed_size("src/grew.rs", 16);
    let ctx2 = make_ctx(
        Arc::clone(&fs_grew_in_cap) as Arc<dyn HostCapProxy>,
        CancelSignal::never(),
    );
    let reader2 = BrokeredWorkspaceReader::new(&inv, &ctx2, &root, &limits);
    let err2 = reader2
        .load_snapshot(&RelativeResourcePath::root(), false, true)
        .await;
    assert!(matches!(err2, Err(SdkError::FenceConflict(_))));
}

#[tokio::test]
async fn verify_blocks_forged_true_command_and_caller_asserted_path_coverage_and_distinguishes_command_only_evidence()
 {
    let temp = tempfile::tempdir().unwrap();
    let exec = QueueExec::with_responses(Vec::new());
    let brokered = BrokeredCheckSpec {
        program_handle: ResourceHandleId::new(CHECKER_CARGO_HANDLE).unwrap(),
        program: "cargo".to_owned(),
        args: vec!["test".to_owned(), "--lib".to_owned()],
        parser: ParserKind::RustTest,
    };
    let pack = InsightPack::new(
        InsightPackConfig::new(temp.path())
            .with_executor(Arc::clone(&exec) as Arc<dyn ConfinedExecPort>)
            .with_brokered_check(brokered),
    );
    let fs = AdversarialHostFs::from_files(&[
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        ("src/core.rs", "pub fn answer() -> usize { 42 }\n"),
        ("src/orphan.ts", "export const x = 1;\n"),
    ]);
    let grants = vec![fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)];

    // Forged `commands=[["true"]]` with caller-asserted paths MUST fail closed with 0 launches.
    let forged_with_paths = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "commands": [["true"]], "paths": ["src/core.rs"] }),
                grants.clone(),
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(forged_with_paths.is_err());

    let forged_true_only = pack
        .verify()
        .execute(
            make_invocation("verify", json!({ "commands": [["true"]] }), grants.clone()),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        forged_true_only,
        Err(SdkError::InvalidArgument(_))
    ));

    // `gate: true` forbids caller-supplied `commands`.
    let gate_with_cmds = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "gate": true, "commands": [["cargo", "test", "--no-fail-fast"]] }),
                grants.clone(),
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(gate_with_cmds, Err(SdkError::InvalidArgument(_))));

    // Nonexistent caller-supplied path fails closed with NotFound.
    let missing_path = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "paths": ["src/nonexistent.rs"] }),
                grants.clone(),
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(missing_path, Err(SdkError::NotFound(_))));
    assert_eq!(exec.call_count(), 0);

    // Requesting a path whose ecosystem has no discovered checker (TS file in Cargo-only repo)
    // does NOT claim coverage or pass.
    let uncovered_ts = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "paths": ["src/orphan.ts"] }),
                grants.clone(),
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert!(uncovered_ts.is_error);
    assert_eq!(uncovered_ts.details_json["passed"], false);
    assert_eq!(uncovered_ts.details_json["covered_paths"], json!([]));
    assert_eq!(
        uncovered_ts.details_json["uncovered_paths"],
        json!(["src/orphan.ts"])
    );

    // Explicitly brokered command runs as `command_only`, claims zero covered paths, CANNOT be
    // reused, and `changes` reports `command_only` (NEVER `current_passed`).
    let cmd_grants = vec![fs_read_grant(), spawn_grant(CHECKER_CARGO_HANDLE)];
    let cmd_run_1 = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "commands": [["cargo", "test", "--lib"]] }),
                cmd_grants.clone(),
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert!(!cmd_run_1.is_error);
    assert_eq!(cmd_run_1.details_json["evidence_kind"], "command_only");
    assert_eq!(cmd_run_1.details_json["covered_paths"], json!([]));
    assert_eq!(exec.call_count(), 1);

    let cmd_run_2 = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "commands": [["cargo", "test", "--lib"]], "reuse": true }),
                cmd_grants,
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(cmd_run_2.details_json["reused"], false);
    assert_eq!(exec.call_count(), 2);

    pack.changes().record_change(TrackedChangeRecord {
        path: "src/core.rs".to_owned(),
        actor: "agent-1".to_owned(),
        tool: "edit".to_owned(),
        start_line: 1,
        end_line: 1,
        added_lines: 1,
        removed_lines: 0,
        staged: false,
    });
    let changes_cmd_only = pack
        .changes()
        .execute(
            make_invocation("changes", json!({}), vec![fs_read_grant()]),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(
        changes_cmd_only.details_json["verification_status"],
        "command_only"
    );

    // Discovered verification derives coverage from Cargo checks (covers Rust, not orphan TS),
    // supports reuse, and upgrades `changes` to `current_passed` for the covered Rust file.
    let discovered = pack
        .verify()
        .execute(
            make_invocation("verify", json!({}), grants.clone()),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert!(!discovered.is_error);
    assert_eq!(discovered.details_json["evidence_kind"], "discovered_plan");
    let covered_arr = discovered.details_json["covered_paths"].as_array().unwrap();
    assert!(covered_arr.iter().any(|val| val == "src/core.rs"));
    assert!(!covered_arr.iter().any(|val| val == "src/orphan.ts"));

    let changes_verified = pack
        .changes()
        .execute(
            make_invocation("changes", json!({}), vec![fs_read_grant()]),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(
        changes_verified.details_json["verification_status"],
        "current_passed"
    );

    // Ledger directly refuses CommandOnly evidence with claimed paths.
    let ledger = pack.ledger();
    let bad_cmd_evidence =
        ledger.record_verification(oms_tool_insight::insight::RecordVerificationInput {
            scope: "s".to_owned(),
            revision: "a".repeat(64),
            selection_hash: "b".repeat(64),
            evidence_kind: VerificationEvidenceKind::CommandOnly,
            paths: vec!["src/core.rs".to_owned()],
            agent: "agent".to_owned(),
            recorded_at_unix_ms: 1,
            passed: true,
            raw_diagnostics: Vec::new(),
        });
    assert!(bad_cmd_evidence.is_err());
}

#[tokio::test]
async fn verify_revision_hash_invalidates_reuse_and_marks_changes_stale_when_lockfile_or_tool_config_changes()
 {
    let temp = tempfile::tempdir().unwrap();
    let exec = QueueExec::with_responses(Vec::new());
    let pack = InsightPack::new(
        InsightPackConfig::new(temp.path())
            .with_executor(Arc::clone(&exec) as Arc<dyn ConfinedExecPort>),
    );
    let fs = AdversarialHostFs::from_files(&[
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        (
            "Cargo.lock",
            "version = 3\n[[package]]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        ("clippy.toml", "msrv = \"1.100.1\"\n"),
        (".cargo/config.toml", "[build]\njobs = 2\n"),
        ("src/lib.rs", "pub fn ok() -> bool { true }\n"),
    ]);
    let grants = vec![fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)];

    let first = pack
        .verify()
        .execute(
            make_invocation("verify", json!({}), grants.clone()),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    let rev_initial = first.details_json["revision"].as_str().unwrap().to_owned();
    assert_eq!(exec.call_count(), 2);

    // Unchanged workspace reuses passing evidence.
    let reused = pack
        .verify()
        .execute(
            make_invocation("verify", json!({ "reuse": true }), grants.clone()),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(reused.details_json["reused"], true);
    assert_eq!(exec.call_count(), 2);

    // Editing Cargo.lock MUST change revision, invalidate reuse, and mark `changes` stale.
    fs.set_file(
        "Cargo.lock",
        "version = 3\n[[package]]\nname = \"demo\"\nversion = \"0.2.0\"\n",
    );
    let changes_stale_lock = pack
        .changes()
        .execute(
            make_invocation("changes", json!({}), vec![fs_read_grant()]),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(
        changes_stale_lock.details_json["verification_status"],
        "stale"
    );

    let after_lock = pack
        .verify()
        .execute(
            make_invocation("verify", json!({ "reuse": true }), grants.clone()),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(after_lock.details_json["reused"], false);
    let rev_lock = after_lock.details_json["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(rev_lock, rev_initial);
    assert_eq!(exec.call_count(), 4);

    // Editing clippy.toml MUST change revision and invalidate reuse.
    fs.set_file(
        "clippy.toml",
        "msrv = \"1.100.1\"\nallow-unwrap-in-tests = false\n",
    );
    let after_clippy = pack
        .verify()
        .execute(
            make_invocation("verify", json!({ "reuse": true }), grants.clone()),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(after_clippy.details_json["reused"], false);
    let rev_clippy = after_clippy.details_json["revision"]
        .as_str()
        .unwrap()
        .to_owned();
    assert_ne!(rev_clippy, rev_lock);
    assert_eq!(exec.call_count(), 6);

    // Editing hidden `.cargo/config.toml` MUST change revision and invalidate reuse.
    fs.set_file(".cargo/config.toml", "[build]\njobs = 4\n");
    let after_cargo_cfg = pack
        .verify()
        .execute(
            make_invocation("verify", json!({ "reuse": true }), grants),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(after_cargo_cfg.details_json["reused"], false);
    assert_ne!(
        after_cargo_cfg.details_json["revision"].as_str().unwrap(),
        rev_clippy
    );
    assert_eq!(exec.call_count(), 8);
}

struct NoopWorker;

#[async_trait]
impl RepairWorkerPort for NoopWorker {
    async fn repair(
        &self,
        assignment: CleanseAssignment,
        worker_id: usize,
        _peers: Vec<CleanseAssignment>,
        _cancel: CancelSignal,
    ) -> Result<RepairWorkerOutcome, InsightError> {
        Ok(RepairWorkerOutcome {
            worker_name: format!("CleanseA{worker_id}"),
            assignment_index: assignment.index,
            owned_files: assignment.owned_file_keys(),
            success: true,
            output: "repaired".to_owned(),
            error: None,
        })
    }
}

#[tokio::test]
async fn cleanse_never_reports_clean_on_timeout_cancellation_truncation_nonzero_or_parser_incompleteness()
 {
    let workspace = tempfile::tempdir().unwrap();
    let cargo_plan = CheckerPlan {
        id: "rust-clippy".to_owned(),
        label: "Cargo Clippy".to_owned(),
        language: "Rust".to_owned(),
        relative_cwd: ".".to_owned(),
        executable: "cargo".to_owned(),
        args: vec![
            "clippy".to_owned(),
            "--all-targets".to_owned(),
            "--message-format=json".to_owned(),
        ],
        parser: ParserKind::RustJson,
        mutates: false,
    };
    let ruff_plan = CheckerPlan {
        id: "python-ruff".to_owned(),
        label: "Ruff".to_owned(),
        language: "Python".to_owned(),
        relative_cwd: ".".to_owned(),
        executable: "ruff".to_owned(),
        args: vec![
            "check".to_owned(),
            "--output-format=json".to_owned(),
            ".".to_owned(),
        ],
        parser: ParserKind::RuffJson,
        mutates: false,
    };

    let orchestrator = CleanseOrchestrator::new(CleanseConfig::default(), Arc::new(NoopWorker));

    let cases = [
        (
            "timeout",
            cargo_plan.clone(),
            ConfinedCommandResult {
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                stdout_identity: None,
                stderr_identity: None,
                truncated: false,
                timed_out: true,
                cancelled: false,
                duration_ms: 30_000,
            },
            CleanseRunStatus::Stalled,
        ),
        (
            "cancelled",
            cargo_plan.clone(),
            ConfinedCommandResult {
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                stdout_identity: None,
                stderr_identity: None,
                truncated: false,
                timed_out: false,
                cancelled: true,
                duration_ms: 10,
            },
            CleanseRunStatus::Cancelled,
        ),
        (
            "truncated_exit_zero",
            cargo_plan.clone(),
            ConfinedCommandResult {
                exit_code: Some(0),
                stdout: String::new(),
                stderr: String::new(),
                stdout_identity: None,
                stderr_identity: None,
                truncated: true,
                timed_out: false,
                cancelled: false,
                duration_ms: 15,
            },
            CleanseRunStatus::Stalled,
        ),
        (
            "nonzero_unparseable_output",
            cargo_plan.clone(),
            ConfinedCommandResult {
                exit_code: Some(101),
                stdout: String::new(),
                stderr: "fatal linker crash without structured diagnostic".to_owned(),
                stdout_identity: None,
                stderr_identity: None,
                truncated: false,
                timed_out: false,
                cancelled: false,
                duration_ms: 15,
            },
            CleanseRunStatus::Stalled,
        ),
        (
            "malformed_cargo_json_line",
            cargo_plan.clone(),
            ConfinedCommandResult {
                exit_code: Some(0),
                stdout: "{\"reason\":\"compiler-message\",\"truncated".to_owned(),
                stderr: String::new(),
                stdout_identity: None,
                stderr_identity: None,
                truncated: false,
                timed_out: false,
                cancelled: false,
                duration_ms: 15,
            },
            CleanseRunStatus::Stalled,
        ),
        (
            "malformed_ruff_json",
            ruff_plan,
            ConfinedCommandResult {
                exit_code: Some(0),
                stdout: "[{\"filename\":\"app.py\"".to_owned(),
                stderr: String::new(),
                stdout_identity: None,
                stderr_identity: None,
                truncated: false,
                timed_out: false,
                cancelled: false,
                duration_ms: 15,
            },
            CleanseRunStatus::Stalled,
        ),
    ];

    for (label, plan, exec_outcome, expected_status) in cases {
        let exec = QueueExec::with_responses(vec![exec_outcome]);
        let discovery = CheckerDiscovery::new(workspace.path(), InsightLimits::default(), exec);
        let run = orchestrator
            .run_plans(&discovery, &[plan], Vec::new(), CancelSignal::never())
            .await
            .unwrap();
        assert_eq!(
            run.status, expected_status,
            "case `{label}` must never report Clean; got {:?}",
            run.status
        );
        assert_ne!(run.status, CleanseRunStatus::Clean);
        assert!(
            !run.report.incomplete_reasons.is_empty(),
            "case `{label}` must record incomplete_reasons"
        );
    }

    // Post-repair verification returning a truncated/empty-checks report MUST NOT declare Clean.
    let initial = CleanseDiagnosticReport {
        checks: vec![CleanseCheckResult {
            id: "rust-clippy".to_owned(),
            label: "Cargo Clippy".to_owned(),
            language: "Rust".to_owned(),
            cwd: ".".to_owned(),
            command: "cargo clippy".to_owned(),
            exit_code: Some(1),
            execution_state: CheckerExecutionState::Exited,
            truncated: false,
            parse_incomplete: false,
            incomplete_reason: Some("exited with status 1".to_owned()),
            diagnostics: Vec::new(),
            duration_ms: 5,
        }],
        diagnostics: vec![CleanseDiagnostic {
            checker: "rust-clippy".to_owned(),
            file: Some("src/lib.rs".to_owned()),
            line: Some(1),
            column: Some(1),
            code: Some("E0308".to_owned()),
            severity: CleanseSeverity::Error,
            message: "type mismatch".to_owned(),
            suggestion: None,
        }],
        skipped: Vec::new(),
        incomplete_reasons: vec!["rust-clippy: exited with status 1".to_owned()],
    };
    let post_verify_truncated = orchestrator
        .run_from_report(initial, CancelSignal::never(), || async {
            Ok(CleanseDiagnosticReport {
                checks: vec![CleanseCheckResult {
                    id: "rust-clippy".to_owned(),
                    label: "Cargo Clippy".to_owned(),
                    language: "Rust".to_owned(),
                    cwd: ".".to_owned(),
                    command: "cargo clippy".to_owned(),
                    exit_code: Some(0),
                    execution_state: CheckerExecutionState::Exited,
                    truncated: true,
                    parse_incomplete: false,
                    incomplete_reason: Some("output truncated".to_owned()),
                    diagnostics: Vec::new(),
                    duration_ms: 5,
                }],
                diagnostics: Vec::new(),
                skipped: Vec::new(),
                incomplete_reasons: vec!["rust-clippy: output truncated".to_owned()],
            })
        })
        .await
        .unwrap();
    assert_eq!(post_verify_truncated.status, CleanseRunStatus::Stalled);
}

#[tokio::test]
async fn host_program_allowlist_blocks_python_node_and_unallowlisted_path_executables_across_all_exec_surfaces()
 {
    let temp = tempfile::tempdir().unwrap();
    let exec = QueueExec::with_responses(Vec::new());
    let pack = InsightPack::new(
        InsightPackConfig::new(temp.path())
            .with_executor(Arc::clone(&exec) as Arc<dyn ConfinedExecPort>),
    );
    let fs = AdversarialHostFs::from_files(&[
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        ("go.mod", "module demo\n"),
        ("src/lib.rs", "pub fn f() {}\n"),
    ]);

    // 1. Verify refuses Python, Node, and non-discovered `cargo --version`.
    for bad_cmd in [
        vec!["python3", "-c", "import os; print(os.listdir('.'))"],
        vec!["node", "-e", "console.log(process.env)"],
        vec!["cargo", "--version"],
    ] {
        let res = pack
            .verify()
            .execute(
                make_invocation(
                    "verify",
                    json!({ "commands": [bad_cmd] }),
                    vec![fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)],
                ),
                make_ctx(
                    Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                    CancelSignal::never(),
                ),
            )
            .await;
        assert!(res.is_err(), "verify must reject `{bad_cmd:?}`");
    }

    // 2. Bench refuses Python, Node, and any un-allowlisted PATH executable (e.g. `echo`, `ls`).
    for bad_argv in [
        vec!["python3", "-c", "print(1)"],
        vec!["node", "-e", "console.log(1)"],
        vec!["echo", "unallowlisted"],
    ] {
        let res = pack
            .bench()
            .execute(
                make_invocation(
                    "bench",
                    json!({
                        "variants": [
                            { "name": "a", "argv": bad_argv },
                            { "name": "b", "argv": ["echo", "second"] }
                        ]
                    }),
                    vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
                ),
                make_ctx(
                    Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                    CancelSignal::never(),
                ),
            )
            .await;
        assert!(res.is_err(), "bench must reject `{bad_argv:?}`");
    }

    // 3. Probe refuses Python, Node, and any un-allowlisted binary under default empty bench handle.
    for bad_argv in [
        vec!["python3", "-c", "print(1)"],
        vec!["node", "-e", "console.log(1)"],
        vec!["echo", "unallowlisted"],
    ] {
        let res = pack
            .probe()
            .execute(
                make_invocation(
                    "probe",
                    json!({
                        "steps": [{ "kind": "command", "argv": bad_argv }]
                    }),
                    vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
                ),
                make_ctx(
                    Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                    CancelSignal::never(),
                ),
            )
            .await;
        assert!(res.is_err(), "probe must reject `{bad_argv:?}`");
    }

    // 4. Cleanse discovery refuses hand-crafted plans targeting Python/Node/true.
    let discovery = CheckerDiscovery::new(
        temp.path(),
        InsightLimits::default(),
        Arc::clone(&exec) as Arc<dyn ConfinedExecPort>,
    );
    for bad_bin in ["python3", "node", "true"] {
        let bad_plan = CheckerPlan {
            id: "forged".to_owned(),
            label: "Forged".to_owned(),
            language: "Python".to_owned(),
            relative_cwd: ".".to_owned(),
            executable: bad_bin.to_owned(),
            args: vec!["-c".to_owned(), "print(1)".to_owned()],
            parser: ParserKind::Generic,
            mutates: false,
        };
        let err = discovery
            .run_plans(
                &[bad_plan],
                Vec::new(),
                "cleanse-forged",
                CancelSignal::never(),
            )
            .await;
        assert!(
            matches!(err, Err(InsightError::CapabilityDenied { .. })),
            "cleanse must refuse `{bad_bin}`, got {err:?}"
        );
    }

    // 5. OmsConfinedExecutor refuses missing program_handle, Python under checker handle, and
    //    `python3 -c ...` under toolchain-probe handle (which permits ONLY `--version`).
    let real_exec = OmsConfinedExecutor::default();
    let missing_handle = real_exec.build_policy(
        &ConfinedCommandRequest::new(
            "cargo",
            vec!["check".to_owned()],
            temp.path().to_path_buf(),
            "dom",
        ),
        temp.path(),
    );
    assert!(matches!(
        missing_handle,
        Err(InsightError::CapabilityDenied { .. })
    ));

    let checker_python = real_exec.build_policy(
        &ConfinedCommandRequest::new(
            "python3",
            vec!["-c".to_owned(), "print(1)".to_owned()],
            temp.path().to_path_buf(),
            "dom",
        )
        .with_program_handle(ResourceHandleId::new(CHECKER_PROGRAM_HANDLE).unwrap()),
        temp.path(),
    );
    assert!(matches!(
        checker_python,
        Err(InsightError::CapabilityDenied { .. })
    ));

    let probe_python_exec = real_exec.build_policy(
        &ConfinedCommandRequest::new(
            "python3",
            vec!["-c".to_owned(), "print(1)".to_owned()],
            temp.path().to_path_buf(),
            "dom",
        )
        .with_program_handle(ResourceHandleId::new(TOOLCHAIN_PROGRAM_HANDLE).unwrap()),
        temp.path(),
    );
    assert!(matches!(
        probe_python_exec,
        Err(InsightError::CapabilityDenied { .. })
    ));

    // 6. Specific per-checker handle `checker-cargo` authorizes Cargo check but denies Go check.
    let go_denied = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "commands": [["go", "test", "./..."]] }),
                vec![fs_read_grant(), spawn_grant(CHECKER_CARGO_HANDLE)],
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(go_denied, Err(SdkError::CapabilityDenied(_))));
    assert_eq!(exec.call_count(), 0);
}

#[tokio::test]
async fn compress_workflow_writes_exact_approved_bytes_without_newline_mutation_and_aborts_on_source_cas_conflict()
 {
    let source_path = RelativeResourcePath::parse("docs/spec.md").unwrap();
    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();

    // Case 1: Exact bytes without trailing newline are presented for review and written verbatim.
    let exact_draft = "Concise specification without trailing newline.";
    let expected_digest = sha256_hex(exact_draft.as_bytes());
    let observed_review_digest = Arc::new(Mutex::new(None::<String>));

    let fs_clean = AdversarialHostFs::from_files(&[(
        "docs/spec.md",
        "Original verbose specification document with filler words.",
    )]);
    let wf_clean = CompressWorkflow::new(
        CompressConfig::default(),
        Arc::new(VerifyingReviewer {
            draft: exact_draft.to_owned(),
            seen_digest: Arc::clone(&observed_review_digest),
            mutate_on_review: None,
        }),
    )
    .with_cas_writer(Arc::clone(&fs_clean) as Arc<dyn BrokeredCasWritePort>);
    let out = wf_clean
        .run(
            &CompressRequest {
                root_handle: root_handle.clone(),
                source_path: source_path.clone(),
                output_path: Some(source_path.clone()),
                overwrite: true,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&fs_clean) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(out.status, CompressStatus::Approved);
    assert_eq!(out.approved_text.as_deref(), Some(exact_draft));
    assert_eq!(
        out.approved_digest.as_deref(),
        Some(expected_digest.as_str())
    );
    assert_eq!(
        observed_review_digest.lock().unwrap().as_deref(),
        Some(expected_digest.as_str())
    );
    // Exact byte-for-byte write — NO trailing newline appended after review, and ZERO unconditional fs_write!
    assert_eq!(
        fs_clean.read_back("docs/spec.md").as_deref(),
        Some(exact_draft)
    );
    assert_eq!(out.bytes_written, u64::try_from(exact_draft.len()).unwrap());
    assert_eq!(fs_clean.write_count(), 0);
    assert_eq!(fs_clean.cas_write_count(), 1);
    assert_eq!(fs_clean.read_count(), 1);

    // Case 2: Concurrent modification to source during review triggers atomic CAS FenceConflict
    // and preserves the concurrent edit without calling unconditional fs_write.
    let fs_raced = AdversarialHostFs::from_files(&[(
        "docs/spec.md",
        "Original verbose specification document with filler words.",
    )]);
    let concurrent_content = "CONCURRENT HUMAN EDIT THAT MUST NOT BE CLOBBERED";
    let wf_raced = CompressWorkflow::new(
        CompressConfig::default(),
        Arc::new(VerifyingReviewer {
            draft: exact_draft.to_owned(),
            seen_digest: Arc::new(Mutex::new(None)),
            mutate_on_review: Some((
                Arc::clone(&fs_raced),
                "docs/spec.md".to_owned(),
                concurrent_content.to_owned(),
            )),
        }),
    )
    .with_cas_writer(Arc::clone(&fs_raced) as Arc<dyn BrokeredCasWritePort>);
    let cas_err = wf_raced
        .run(
            &CompressRequest {
                root_handle,
                source_path: source_path.clone(),
                output_path: Some(source_path),
                overwrite: true,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&fs_raced) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        cas_err,
        Err(InsightError::Sdk(SdkError::FenceConflict(_)))
    ));
    assert_eq!(fs_raced.write_count(), 0);
    assert_eq!(fs_raced.cas_write_count(), 0);
    assert_eq!(
        fs_raced.read_back("docs/spec.md").as_deref(),
        Some(concurrent_content)
    );
}

struct RecordingBroker {
    calls: AtomicUsize,
    delay: Duration,
}

#[async_trait]
impl HttpCredentialBroker for RecordingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::CapabilityDenied("unpinned forbidden".to_owned()))
    }

    async fn execute_http_pinned(
        &self,
        _req: HttpBrokerRequest,
        _pinned_addrs: &[SocketAddr],
    ) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::CapabilityDenied(
            "buffered execute_http_pinned must never be called by BrokeredHttpJudge".to_owned(),
        ))
    }

    fn supports_pinned_http_stream(&self) -> bool {
        true
    }

    async fn execute_http_pinned_stream(
        &self,
        _req: HttpBrokerRequest,
        _pinned_addrs: &[SocketAddr],
        max_response_bytes: usize,
    ) -> Result<PinnedHttpResponseStream, SdkError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        let head = PinnedHttpResponseHead {
            status: 200,
            headers: BTreeMap::new(),
            final_url: "https://judge.example.invalid/score".to_owned(),
            redirect_count: 0,
        };
        let (mut writer, response) = PinnedHttpResponseStream::channel(head, max_response_bytes, 1);
        let body =
            br#"{"scores":{"e0":0.88,"s0_0":0.9,"p0":0.92},"input_tokens":5,"output_tokens":2}"#;
        let _producer = tokio::spawn(async move {
            if matches!(writer.send_chunk(body).await, Ok(true)) {
                let _finished = writer.finish().await;
            }
        });
        Ok(response)
    }
}

struct HangingDnsResolver {
    delay: Duration,
}

#[async_trait]
impl JudgeDnsResolver for HangingDnsResolver {
    async fn resolve(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, InsightError> {
        tokio::time::sleep(self.delay).await;
        Ok(vec!["93.184.216.34:443".parse().unwrap()])
    }
}

#[tokio::test]
async fn brokered_jfind_declares_and_enforces_endpoint_and_credential_bound_egress_authority() {
    let broker = Arc::new(RecordingBroker {
        calls: AtomicUsize::new(0),
        delay: Duration::ZERO,
    });
    let secret = SecretHandleId::new("judge-api-key").unwrap();
    let judge = Arc::new(
        BrokeredHttpJudge::with_dns_resolver(
            Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
            BrokeredHttpJudgeConfig {
                endpoint_url: "https://judge.example.invalid/score".to_owned(),
                secret_handle: Some(secret.clone()),
                timeout_ms: 2_000,
                lease_epoch: LeaseEpoch::initial(),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            },
            Arc::new(StaticJudgeDnsResolver::new(vec![
                "93.184.216.34:443".parse().unwrap(),
            ])),
        )
        .unwrap(),
    );
    let tool = JfindTool::new(JfindConfig::default(), judge);

    // Descriptor MUST declare NetworkConnect + SecretUse, ApprovalSeverity::High, SpeculationClass::None.
    let desc = tool.descriptor();
    assert_eq!(desc.approval_severity, ApprovalSeverity::High);
    assert_eq!(desc.speculation_class, SpeculationClass::None);
    assert!(
        desc.required_capabilities
            .contains(&network_connect_capability("https://judge.example.invalid"))
    );
    assert!(desc.required_capabilities.contains(&secret_use_capability(
        secret.clone(),
        "https://judge.example.invalid",
        JUDGE_SECRET_OPERATION,
    )));

    let fs = AdversarialHostFs::from_files(&[(
        "src/auth.rs",
        "pub fn verify_session_token() -> bool { true }\n",
    )]);

    // 1. FsRead alone MUST fail closed BEFORE reading files or calling HTTP.
    let fs_only = tool
        .search(
            &make_invocation(
                "jfind",
                json!({ "query": "session token" }),
                vec![fs_read_grant()],
            ),
            &make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(fs_only, Err(SdkError::CapabilityDenied(_))));
    assert_eq!(fs.read_count(), 0);
    assert_eq!(broker.calls.load(Ordering::SeqCst), 0);

    // 2. Wrong origin, looser RedirectPolicy, or missing/mismatched SecretUse MUST fail closed.
    let bad_grant_sets = [
        vec![
            fs_read_grant(),
            network_connect_capability("https://other.example.invalid"),
            secret_use_capability(
                secret.clone(),
                "https://judge.example.invalid",
                JUDGE_SECRET_OPERATION,
            ),
        ],
        vec![
            fs_read_grant(),
            CapabilitySpec::NetworkConnect {
                origin: "https://judge.example.invalid".to_owned(),
                protocol: NetworkProtocol::Https,
                redirect_policy: RedirectPolicy::SameOriginOnly,
            },
            secret_use_capability(
                secret.clone(),
                "https://judge.example.invalid",
                JUDGE_SECRET_OPERATION,
            ),
        ],
        vec![
            fs_read_grant(),
            network_connect_capability("https://judge.example.invalid"),
        ],
        vec![
            fs_read_grant(),
            network_connect_capability("https://judge.example.invalid"),
            secret_use_capability(
                secret.clone(),
                "https://other.example.invalid",
                JUDGE_SECRET_OPERATION,
            ),
        ],
        vec![
            fs_read_grant(),
            network_connect_capability("https://judge.example.invalid"),
            secret_use_capability(
                secret.clone(),
                "https://judge.example.invalid",
                "wrong_operation",
            ),
        ],
    ];
    for bad_grants in bad_grant_sets {
        let denied = tool
            .search(
                &make_invocation("jfind", json!({ "query": "session token" }), bad_grants),
                &make_ctx(
                    Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                    CancelSignal::never(),
                ),
            )
            .await;
        assert!(matches!(denied, Err(SdkError::CapabilityDenied(_))));
    }
    assert_eq!(broker.calls.load(Ordering::SeqCst), 0);

    // 3. Exact FsRead + NetworkConnect + SecretUse succeeds via source-bounded pinned streaming.
    let ok = tool
        .search(
            &make_invocation(
                "jfind",
                json!({ "query": "session token" }),
                vec![
                    fs_read_grant(),
                    network_connect_capability("https://judge.example.invalid"),
                    secret_use_capability(
                        secret,
                        "https://judge.example.invalid",
                        JUDGE_SECRET_OPERATION,
                    ),
                ],
            ),
            &make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(ok.hits.len(), 1);
    assert!(broker.calls.load(Ordering::SeqCst) >= 1);
}

#[tokio::test]
async fn brokered_http_judge_aborts_pending_dns_and_http_immediately_on_cancellation() {
    let broker_fast = Arc::new(RecordingBroker {
        calls: AtomicUsize::new(0),
        delay: Duration::ZERO,
    });
    let dns_judge = Arc::new(
        BrokeredHttpJudge::with_dns_resolver(
            Arc::clone(&broker_fast) as Arc<dyn HttpCredentialBroker>,
            BrokeredHttpJudgeConfig {
                endpoint_url: "https://judge.example.invalid/score".to_owned(),
                secret_handle: None,
                timeout_ms: 10_000,
                lease_epoch: LeaseEpoch::initial(),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            },
            Arc::new(HangingDnsResolver {
                delay: Duration::from_secs(30),
            }),
        )
        .unwrap(),
    );

    let (tx_dns, cancel_dns) = CancelSignal::channel();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        let _sent = tx_dns.send(true);
    });
    let started_dns = Instant::now();
    let dns_res = dns_judge
        .score_filenames(
            "auth",
            &[JudgeFilenameCandidate {
                key: "e0".to_owned(),
                rel_path: "src/auth.rs".to_owned(),
                byte_size: 40,
                lexical_score: 1.0,
            }],
            cancel_dns,
        )
        .await;
    assert!(matches!(dns_res, Err(InsightError::Cancelled { .. })));
    assert!(
        started_dns.elapsed() < Duration::from_secs(2),
        "DNS cancellation took too long: {:?}",
        started_dns.elapsed()
    );

    // Hanging HTTP broker call aborts immediately on cancel AND propagates through JfindTool.
    let broker_slow = Arc::new(RecordingBroker {
        calls: AtomicUsize::new(0),
        delay: Duration::from_secs(30),
    });
    let http_judge = Arc::new(
        BrokeredHttpJudge::with_dns_resolver(
            broker_slow,
            BrokeredHttpJudgeConfig {
                endpoint_url: "https://judge.example.invalid/score".to_owned(),
                secret_handle: None,
                timeout_ms: 10_000,
                lease_epoch: LeaseEpoch::initial(),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            },
            Arc::new(StaticJudgeDnsResolver::new(vec![
                "93.184.216.34:443".parse().unwrap(),
            ])),
        )
        .unwrap(),
    );
    let jfind = JfindTool::new(JfindConfig::default(), http_judge);
    let fs = AdversarialHostFs::from_files(&[("src/auth.rs", "pub fn login() {}\n")]);
    let (tx_http, cancel_http) = CancelSignal::channel();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(20)).await;
        let _sent = tx_http.send(true);
    });
    let started_http = Instant::now();
    let jfind_res = jfind
        .search(
            &make_invocation(
                "jfind",
                json!({ "query": "login" }),
                vec![
                    fs_read_grant(),
                    network_connect_capability("https://judge.example.invalid"),
                ],
            ),
            &make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>, cancel_http),
        )
        .await;
    assert!(matches!(jfind_res, Err(SdkError::Cancelled(_))));
    assert!(
        started_http.elapsed() < Duration::from_secs(2),
        "HTTP cancellation took too long: {:?}",
        started_http.elapsed()
    );
}

#[test]
fn confined_executor_enforces_finite_fail_closed_rlimits_for_single_and_subprocess_policies() {
    for allow_subprocess in [false, true] {
        let limits = confined_resource_limits(allow_subprocess, Duration::from_secs(30));
        validate_finite_rlimits(&limits).unwrap();
        assert!(limits.disable_core_dumps);
        assert!(limits.max_open_files.is_some_and(|val| val > 0));
        assert!(limits.max_file_size_bytes.is_some_and(|val| val > 0));
        assert!(limits.max_address_space_bytes.is_some_and(|val| val > 0));
        assert!(limits.max_cpu_seconds.is_some_and(|val| val > 0));
        assert!(limits.max_processes.is_some_and(|val| val > 0));
    }

    // Any missing/zero rlimit or enabled core dumps fails closed.
    let base = confined_resource_limits(true, Duration::from_secs(30));
    let invalid_cases = [
        ResourceLimits {
            max_address_space_bytes: None,
            ..base.clone()
        },
        ResourceLimits {
            max_cpu_seconds: None,
            ..base.clone()
        },
        ResourceLimits {
            max_processes: None,
            ..base.clone()
        },
        ResourceLimits {
            max_processes: Some(0),
            ..base.clone()
        },
        ResourceLimits {
            disable_core_dumps: false,
            ..base
        },
    ];
    for bad in invalid_cases {
        assert!(
            matches!(
                validate_finite_rlimits(&bad),
                Err(InsightError::Confinement { .. })
            ),
            "expected fail-closed rejection for {bad:?}"
        );
    }

    // Real policy construction pins allowlisted executable outside workspace with all finite rlimits.
    let workspace = tempfile::tempdir().unwrap();
    let temp_dir = tempfile::tempdir().unwrap();
    let handle = ResourceHandleId::new(CHECKER_CARGO_HANDLE).unwrap();
    let executor = OmsConfinedExecutor::with_allowlist(Arc::new(ProgramAllowlist::default()));
    let mut req = ConfinedCommandRequest::new(
        "cargo",
        vec!["check".to_owned()],
        workspace.path().to_path_buf(),
        "rlimit-policy-check",
    )
    .with_program_handle(handle);
    req.allow_subprocess = true;
    req.timeout = Duration::from_secs(20);
    let policy = executor.build_policy(&req, temp_dir.path()).unwrap();
    assert!(!policy.allow_network);
    assert!(!policy.allow_unix_sockets);
    validate_finite_rlimits(&policy.rlimits).unwrap();
}

#[tokio::test]
async fn cleanse_missing_discovered_checker_never_produces_clean_even_when_other_checker_passes() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::write(
        workspace.path().join("Cargo.toml"),
        "[package]\nname = \"polyglot\"\nversion = \"0.1.0\"\n",
    )
    .unwrap();
    std::fs::write(
        workspace.path().join("pyproject.toml"),
        "[project]\nname = \"polyglot\"\n",
    )
    .unwrap();
    std::fs::create_dir_all(workspace.path().join("src")).unwrap();
    std::fs::write(workspace.path().join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
    std::fs::write(workspace.path().join("app.py"), "x = 1\n").unwrap();

    // Allowlist ONLY `cargo` under `workspace-checker` so `rust-clippy` is runnable while
    // `python-ruff` is discovered as skipped (unavailable outside workspace).
    let mut partial_allowlist = ProgramAllowlist::empty();
    let checker_handle = ResourceHandleId::new(CHECKER_PROGRAM_HANDLE).unwrap();
    partial_allowlist
        .allow_direct_executable(checker_handle, "cargo", None)
        .unwrap();

    let exec = QueueExec::with_responses(vec![ConfinedCommandResult {
        exit_code: Some(0),
        stdout: String::new(),
        stderr: String::new(),
        stdout_identity: None,
        stderr_identity: None,
        truncated: false,
        timed_out: false,
        cancelled: false,
        duration_ms: 8,
    }]);
    let discovery = CheckerDiscovery::new(workspace.path(), InsightLimits::default(), exec)
        .with_allowlist(Arc::new(partial_allowlist.clone()));
    let (plans, skipped) = discovery.discover(&DiscoveryOptions::default()).unwrap();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].id, "rust-clippy");
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].id, "python-ruff");

    let orchestrator = CleanseOrchestrator::new(CleanseConfig::default(), Arc::new(NoopWorker));
    let run = orchestrator
        .run_with_discovery(
            &discovery,
            &DiscoveryOptions::default(),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(
        run.status,
        CleanseRunStatus::Unsupported,
        "missing discovered checker must yield Unsupported, NEVER Clean"
    );
    assert!(!run.report.is_verified_clean());
    assert_eq!(run.report.skipped.len(), 1);
    assert!(
        run.report
            .incomplete_reasons
            .iter()
            .any(|reason| reason.contains("python-ruff")),
        "missing checker must be recorded in incomplete_reasons: {:?}",
        run.report.incomplete_reasons
    );

    // Even after repair workers fix every diagnostic from the runnable checker, a skipped
    // required checker on final verification MUST STILL refuse Clean.
    let repair_exec = QueueExec::with_responses(vec![
        ConfinedCommandResult {
            exit_code: Some(1),
            stdout: r#"{"reason":"compiler-message","message":{"level":"error","message":"bad type","code":{"code":"E0308"},"spans":[{"file_name":"src/lib.rs","line_start":1,"column_start":1,"is_primary":true}]}}"#.to_owned(),
            stderr: String::new(),
            stdout_identity: None,
            stderr_identity: None,
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 12,
        },
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: String::new(),
            stderr: String::new(),
            stdout_identity: None,
            stderr_identity: None,
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 9,
        },
    ]);
    let repair_discovery =
        CheckerDiscovery::new(workspace.path(), InsightLimits::default(), repair_exec)
            .with_allowlist(Arc::new(partial_allowlist.clone()));
    let after_repair = orchestrator
        .run_with_discovery(
            &repair_discovery,
            &DiscoveryOptions::default(),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(after_repair.status, CleanseRunStatus::Unsupported);
    assert_eq!(after_repair.workers_dispatched, 1);
    assert!(!after_repair.report.is_verified_clean());

    // Direct report construction with empty incomplete_reasons but a SkippedCheck MUST NOT be Clean.
    let manual_report = CleanseDiagnosticReport {
        checks: vec![CleanseCheckResult {
            id: "rust-clippy".to_owned(),
            label: "Cargo Clippy".to_owned(),
            language: "Rust".to_owned(),
            cwd: ".".to_owned(),
            command: "cargo clippy".to_owned(),
            exit_code: Some(0),
            execution_state: CheckerExecutionState::Exited,
            truncated: false,
            parse_incomplete: false,
            incomplete_reason: None,
            diagnostics: Vec::new(),
            duration_ms: 4,
        }],
        diagnostics: Vec::new(),
        skipped: vec![SkippedCheck {
            id: "python-ruff".to_owned(),
            label: "Ruff".to_owned(),
            language: "Python".to_owned(),
            reason: "executable `ruff` not found outside workspace".to_owned(),
        }],
        incomplete_reasons: Vec::new(),
    };
    assert!(!manual_report.is_verified_clean());
    let manual_run = orchestrator
        .run_from_report(manual_report, CancelSignal::never(), || async {
            panic!("verify_fn must not run when diagnostics are empty")
        })
        .await
        .unwrap();
    assert_eq!(manual_run.status, CleanseRunStatus::Unsupported);
    assert_eq!(manual_run.report.incomplete_reasons.len(), 1);

    // Explicit `only_ids` scoping to the runnable checker excludes unrequested skips and can pass.
    let scoped_exec = QueueExec::with_responses(vec![ConfinedCommandResult {
        exit_code: Some(0),
        stdout: String::new(),
        stderr: String::new(),
        stdout_identity: None,
        stderr_identity: None,
        truncated: false,
        timed_out: false,
        cancelled: false,
        duration_ms: 5,
    }]);
    let scoped_discovery =
        CheckerDiscovery::new(workspace.path(), InsightLimits::default(), scoped_exec)
            .with_allowlist(Arc::new(partial_allowlist.clone()));
    let scoped_run = orchestrator
        .run_with_discovery(
            &scoped_discovery,
            &DiscoveryOptions {
                include_tests: false,
                only_ids: vec!["rust-clippy".to_owned()],
            },
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(scoped_run.status, CleanseRunStatus::Clean);
    assert_eq!(scoped_run.report.skipped.len(), 0);

    // When a runnable checker fails/times out AND another checker is skipped, status is Stalled.
    let timeout_exec = QueueExec::with_responses(vec![ConfinedCommandResult {
        exit_code: None,
        stdout: String::new(),
        stderr: String::new(),
        stdout_identity: None,
        stderr_identity: None,
        truncated: false,
        timed_out: true,
        cancelled: false,
        duration_ms: 30_000,
    }]);
    let timeout_discovery =
        CheckerDiscovery::new(workspace.path(), InsightLimits::default(), timeout_exec)
            .with_allowlist(Arc::new(partial_allowlist));
    let timeout_run = orchestrator
        .run_with_discovery(
            &timeout_discovery,
            &DiscoveryOptions::default(),
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(timeout_run.status, CleanseRunStatus::Stalled);
    assert!(!timeout_run.report.is_verified_clean());
}

struct GapMutatingCasWrapper {
    inner: Arc<ConfinedRootCasWriter>,
    on_before_commit: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

#[async_trait]
impl BrokeredCasWritePort for GapMutatingCasWrapper {
    fn supports_cas_capability(&self, capability: CasPublicationCapability) -> bool {
        self.inner.supports_cas_capability(capability)
    }

    async fn fs_write_cas(
        &self,
        req: BrokeredCasWriteRequest,
    ) -> Result<HostFsWriteResponse, SdkError> {
        let hook = self.on_before_commit.lock().unwrap().take();
        if let Some(mutate) = hook {
            mutate();
        }
        self.inner.fs_write_cas(req).await
    }
}

#[tokio::test]
async fn compress_workflow_enforces_atomic_content_cas_and_refuses_unconditional_host_fs_write() {
    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/spec.md").unwrap();
    let dest_path = RelativeResourcePath::parse("docs/out.md").unwrap();
    let fresh_path = RelativeResourcePath::parse("docs/fresh.md").unwrap();
    let race_path = RelativeResourcePath::parse("docs/race.md").unwrap();

    // 1. Without a configured BrokeredCasWritePort, publication MUST fail closed (never falling
    //    back to unconditional HostCapProxy::fs_write), while dry-run (`output_path: None`) works.
    let mem_fs = AdversarialHostFs::from_files(&[("docs/spec.md", "Verbose source text here.")]);
    let no_cas_wf = CompressWorkflow::new(CompressConfig::default(), Arc::new(AlwaysApprove));
    let no_cas_err = no_cas_wf
        .run(
            &CompressRequest {
                root_handle: root_handle.clone(),
                source_path: source_path.clone(),
                output_path: Some(source_path.clone()),
                overwrite: true,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&mem_fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        no_cas_err,
        Err(InsightError::Sdk(SdkError::CapabilityDenied(_)))
    ));
    assert_eq!(mem_fs.write_count(), 0);

    let dry_run = no_cas_wf
        .run(
            &CompressRequest {
                root_handle: root_handle.clone(),
                source_path: source_path.clone(),
                output_path: None,
                overwrite: false,
            },
            &make_invocation("compress", json!({}), vec![fs_read_grant()]),
            &make_ctx(
                Arc::clone(&mem_fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert_eq!(dry_run.status, CompressStatus::Approved);
    assert_eq!(dry_run.bytes_written, 0);
    assert_eq!(mem_fs.write_count(), 0);

    // 2. Raw local filesystems cannot atomically bind an externally mutable source version to
    //    either destination creation or replacement, so ConfinedRootCasWriter advertises neither
    //    typed capability and every publication path fails closed.
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let initial_source = "Original specification text with redundant phrasing.";
    let spec_disk = workspace.path().join("docs/spec.md");
    std::fs::write(&spec_disk, initial_source).unwrap();

    let epochs = EpochSnapshot {
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let confined_broker = Arc::new(
        ConfinedRootCasWriter::open_single(
            root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path()),
        )
        .unwrap()
        .with_expected_epochs(epochs),
    );
    assert!(
        !confined_broker.supports_cas_capability(CasPublicationCapability::SourceConditionedCreate)
    );
    assert!(
        !confined_broker
            .supports_cas_capability(CasPublicationCapability::ContentConditionedReplace)
    );

    // 2a. In-place replacement fails during typed capability preflight without touching disk.
    let inplace_wf = CompressWorkflow::new(CompressConfig::default(), Arc::new(AlwaysApprove))
        .with_cas_writer(Arc::clone(&confined_broker) as Arc<dyn BrokeredCasWritePort>);
    let inplace_err = inplace_wf
        .run(
            &CompressRequest {
                root_handle: root_handle.clone(),
                source_path: source_path.clone(),
                output_path: Some(source_path.clone()),
                overwrite: true,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&confined_broker) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        inplace_err,
        Err(InsightError::Sdk(SdkError::CapabilityDenied(_)))
    ));
    assert_eq!(std::fs::read_to_string(&spec_disk).unwrap(), initial_source);

    // 2b. Source-conditioned create also fails during preflight. The wrapper hook would mutate the
    //     source if fs_write_cas were reached, proving unsupported publication is never attempted.
    let spec_disk_clone = spec_disk.clone();
    let source_race_wrapper = Arc::new(GapMutatingCasWrapper {
        inner: Arc::clone(&confined_broker),
        on_before_commit: Mutex::new(Some(Box::new(move || {
            std::fs::write(&spec_disk_clone, "SHOULD NOT RUN").unwrap();
        }))),
    });
    let create_wf = CompressWorkflow::new(CompressConfig::default(), Arc::new(AlwaysApprove))
        .with_cas_writer(source_race_wrapper);
    let create_err = create_wf
        .run(
            &CompressRequest {
                root_handle: root_handle.clone(),
                source_path: source_path.clone(),
                output_path: Some(dest_path.clone()),
                overwrite: false,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&confined_broker) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        create_err,
        Err(InsightError::Sdk(SdkError::CapabilityDenied(_)))
    ));
    assert_eq!(std::fs::read_to_string(&spec_disk).unwrap(), initial_source);
    assert!(!workspace.path().join("docs/out.md").exists());

    // 3. `overwrite: true` does not weaken an initially absent destination into local create.
    let out_disk = workspace.path().join("docs/out.md");
    let out_disk_create = out_disk.clone();
    let create_race_wrapper = Arc::new(GapMutatingCasWrapper {
        inner: Arc::clone(&confined_broker),
        on_before_commit: Mutex::new(Some(Box::new(move || {
            std::fs::write(&out_disk_create, "SHOULD NOT RUN").unwrap();
        }))),
    });
    let overwrite_create_wf =
        CompressWorkflow::new(CompressConfig::default(), Arc::new(AlwaysApprove))
            .with_cas_writer(create_race_wrapper);
    let overwrite_create_err = overwrite_create_wf
        .run(
            &CompressRequest {
                root_handle: root_handle.clone(),
                source_path: source_path.clone(),
                output_path: Some(dest_path.clone()),
                overwrite: true,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&confined_broker) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        overwrite_create_err,
        Err(InsightError::Sdk(SdkError::CapabilityDenied(_)))
    ));
    assert!(!out_disk.exists());

    // An externally created destination remains untouched when replacement is requested.
    std::fs::write(&out_disk, "EXTERNAL DESTINATION").unwrap();
    let existing_dest_wf =
        CompressWorkflow::new(CompressConfig::default(), Arc::new(AlwaysApprove))
            .with_cas_writer(Arc::clone(&confined_broker) as Arc<dyn BrokeredCasWritePort>);
    let existing_dest_err = existing_dest_wf
        .run(
            &CompressRequest {
                root_handle: root_handle.clone(),
                source_path: source_path.clone(),
                output_path: Some(dest_path.clone()),
                overwrite: true,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&confined_broker) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        existing_dest_err,
        Err(InsightError::Sdk(SdkError::CapabilityDenied(_)))
    ));
    assert_eq!(
        std::fs::read_to_string(&out_disk).unwrap(),
        "EXTERNAL DESTINATION"
    );

    // 4. Even uncontested local create-new fails closed; absence of observed contention is not an
    //    atomic source-version precondition.
    let fresh_disk = workspace.path().join("docs/fresh.md");
    let clean_wf = CompressWorkflow::new(CompressConfig::default(), Arc::new(AlwaysApprove))
        .with_cas_writer(Arc::clone(&confined_broker) as Arc<dyn BrokeredCasWritePort>);
    let clean_err = clean_wf
        .run(
            &CompressRequest {
                root_handle: root_handle.clone(),
                source_path: source_path.clone(),
                output_path: Some(fresh_path.clone()),
                overwrite: false,
            },
            &make_invocation(
                "compress",
                json!({}),
                vec![fs_read_grant(), fs_write_grant()],
            ),
            &make_ctx(
                Arc::clone(&confined_broker) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        clean_err,
        Err(InsightError::Sdk(SdkError::CapabilityDenied(_)))
    ));
    assert!(!fresh_disk.exists());

    // 5. Independent local writers both fail closed rather than racing to report CAS success.
    let second_confined_broker = Arc::new(
        ConfinedRootCasWriter::open_single(
            root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path()),
        )
        .unwrap()
        .with_expected_epochs(epochs),
    );
    let race_disk = workspace.path().join("docs/race.md");
    let cas_req_a = BrokeredCasWriteRequest {
        root_handle: root_handle.clone(),
        relative_path: race_path.clone(),
        content: b"winner-alpha".to_vec(),
        create_parents: false,
        overwrite: false,
        precondition: ContentCasPrecondition {
            source: SourceCasPrecondition {
                source_path: source_path.clone(),
                expected_sha256: sha256_hex(initial_source.as_bytes()),
                expected_bytes: u64::try_from(initial_source.len()).unwrap(),
            },
            destination: DestinationCasPrecondition::MustNotExist,
        },
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let cas_req_b = BrokeredCasWriteRequest {
        content: b"winner-beta".to_vec(),
        ..cas_req_a.clone()
    };
    let (res_a, res_b) = tokio::join!(
        confined_broker.fs_write_cas(cas_req_a),
        second_confined_broker.fs_write_cas(cas_req_b),
    );
    assert!(matches!(res_a, Err(SdkError::CapabilityDenied(_))));
    assert!(matches!(res_b, Err(SdkError::CapabilityDenied(_))));
    assert!(!race_disk.exists());

    // 6. Advancing fencing epochs still takes precedence over unsupported publication.
    confined_broker
        .update_expected_epochs(EpochSnapshot {
            lease_epoch: LeaseEpoch::new(9),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        })
        .unwrap();
    let stale_dest = RelativeResourcePath::parse("docs/stale.md").unwrap();
    let stale_err = confined_broker
        .fs_write_cas(BrokeredCasWriteRequest {
            root_handle: root_handle.clone(),
            relative_path: stale_dest,
            content: b"stale write".to_vec(),
            create_parents: false,
            overwrite: false,
            precondition: ContentCasPrecondition {
                source: SourceCasPrecondition {
                    source_path: source_path.clone(),
                    expected_sha256: sha256_hex(initial_source.as_bytes()),
                    expected_bytes: u64::try_from(initial_source.len()).unwrap(),
                },
                destination: DestinationCasPrecondition::MustNotExist,
            },
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        })
        .await;
    assert!(matches!(stale_err, Err(SdkError::StaleEpoch(_))));
    assert!(!workspace.path().join("docs/stale.md").exists());

    // 7. Unsupported CAS never follows or overwrites a destination symlink.
    #[cfg(unix)]
    {
        confined_broker.update_expected_epochs(epochs).unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_target = outside.path().join("outside.txt");
        std::fs::write(&outside_target, "DO NOT OVERWRITE").unwrap();
        let link_disk = workspace.path().join("docs/escape.md");
        std::os::unix::fs::symlink(&outside_target, &link_disk).unwrap();

        let symlink_dest = RelativeResourcePath::parse("docs/escape.md").unwrap();
        let symlink_err = confined_broker
            .fs_write_cas(BrokeredCasWriteRequest {
                root_handle: root_handle.clone(),
                relative_path: symlink_dest,
                content: b"hijacked".to_vec(),
                create_parents: false,
                overwrite: false,
                precondition: ContentCasPrecondition {
                    source: SourceCasPrecondition {
                        source_path: source_path.clone(),
                        expected_sha256: sha256_hex(initial_source.as_bytes()),
                        expected_bytes: u64::try_from(initial_source.len()).unwrap(),
                    },
                    destination: DestinationCasPrecondition::MustNotExist,
                },
                lease_epoch: LeaseEpoch::initial(),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            })
            .await;
        assert!(matches!(symlink_err, Err(SdkError::CapabilityDenied(_))));
        assert_eq!(
            std::fs::read_to_string(&outside_target).unwrap(),
            "DO NOT OVERWRITE"
        );
    }

    // 8. Authoritative atomic content-versioned BrokeredCasWritePort (AdversarialHostFs) still
    //    supports atomic in-place SameAsSource replacement with exact single-winner serialization.
    let versioned_fs = AdversarialHostFs::from_files(&[("docs/spec.md", "v1-content")]);
    let inplace_a = BrokeredCasWriteRequest {
        root_handle: root_handle.clone(),
        relative_path: source_path.clone(),
        content: b"atomic-alpha".to_vec(),
        create_parents: false,
        overwrite: true,
        precondition: ContentCasPrecondition {
            source: SourceCasPrecondition {
                source_path: source_path.clone(),
                expected_sha256: sha256_hex(b"v1-content"),
                expected_bytes: u64::try_from("v1-content".len()).unwrap(),
            },
            destination: DestinationCasPrecondition::SameAsSource,
        },
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let inplace_b = BrokeredCasWriteRequest {
        content: b"atomic-beta".to_vec(),
        ..inplace_a.clone()
    };
    let (ver_a, ver_b) = tokio::join!(
        versioned_fs.fs_write_cas(inplace_a),
        versioned_fs.fs_write_cas(inplace_b),
    );
    let (ver_winner, ver_loser) = match (ver_a, ver_b) {
        (Ok(_), Err(err)) => ("atomic-alpha", err),
        (Err(err), Ok(_)) => ("atomic-beta", err),
        (first, second) => panic!(
            "expected exactly one winner and one FenceConflict loser on versioned broker, got ({first:?}, {second:?})"
        ),
    };
    assert!(matches!(ver_loser, SdkError::FenceConflict(_)));
    assert_eq!(
        versioned_fs.read_back("docs/spec.md").as_deref(),
        Some(ver_winner)
    );
}

#[tokio::test]
async fn verify_plan_and_bench_structured_details_omit_raw_argv_and_recursively_sanitize_strings_and_keys()
 {
    let temp = tempfile::tempdir().unwrap();
    let secret_arg = "Authorization: Bearer super_secret_verify_arg_999999";
    let secret_key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456";
    let brokered_handle = ResourceHandleId::new("checker-custom").unwrap();

    let mut allowlist = ProgramAllowlist::default();
    allowlist
        .allow_direct_executable(brokered_handle.clone(), "cargo", None)
        .unwrap();
    allowlist
        .allow_direct_executable(
            ResourceHandleId::new(BENCH_PROGRAM_HANDLE).unwrap(),
            "tool-fast",
            None,
        )
        .unwrap();
    allowlist
        .allow_direct_executable(
            ResourceHandleId::new(BENCH_PROGRAM_HANDLE).unwrap(),
            "tool-slow",
            None,
        )
        .unwrap();

    let exec = QueueExec::with_responses(vec![
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "fast-out".to_owned(),
            stderr: String::new(),
            stdout_identity: Some(CapturedStreamIdentity::from_bytes(b"fast-out")),
            stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 3,
        },
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "slow-out-diff".to_owned(),
            stderr: String::new(),
            stdout_identity: Some(CapturedStreamIdentity::from_bytes(b"slow-out-diff")),
            stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 9,
        },
    ]);

    let pack = InsightPack::new(
        InsightPackConfig::new(temp.path())
            .with_executor(Arc::clone(&exec) as Arc<dyn ConfinedExecPort>)
            .with_program_allowlist(allowlist)
            .with_brokered_check(BrokeredCheckSpec {
                program_handle: brokered_handle.clone(),
                program: "cargo".to_owned(),
                args: vec![
                    "--flag".to_owned(),
                    format!("\x1b[31m{secret_arg}\x1b[0m"),
                    format!("\u{202E}{secret_key}"),
                ],
                parser: ParserKind::Generic,
            }),
    );

    let fs = AdversarialHostFs::from_files(&[
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        ("src/lib.rs", "pub fn ok() {}\n"),
    ]);

    // 1. Verify plan mode omits raw argv from structured details and emits zero secrets/escapes.
    let plan_out = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({
                    "plan": true,
                    "commands": [[
                        "cargo",
                        "--flag",
                        format!("\x1b[31m{secret_arg}\x1b[0m"),
                        format!("\u{202E}{secret_key}")
                    ]]
                }),
                vec![fs_read_grant(), spawn_grant("checker-custom")],
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();

    let checks_arr = plan_out.details_json["checks"].as_array().unwrap();
    assert_eq!(checks_arr.len(), 1);
    assert!(
        checks_arr[0].get("args").is_none(),
        "verify plan details_json must omit raw args/argv: {}",
        plan_out.details_json
    );
    assert_eq!(checks_arr[0]["program"], "cargo");
    assert_eq!(checks_arr[0]["arg_count"], 3);

    let plan_json_text = serde_json::to_string(&plan_out.details_json).unwrap();
    for forbidden in [
        "super_secret_verify_arg_999999",
        secret_key,
        "\\u001b",
        "\x1b",
        "\u{202E}",
        "\\u202e",
    ] {
        assert!(
            !plan_json_text.contains(forbidden),
            "forbidden token `{forbidden}` leaked into verify plan details_json: {plan_json_text}"
        );
    }

    // 2. Bench compare mode sanitizes adversarial variant names in BOTH JSON keys and mismatch
    //    messages, stripping ANSI/bidi controls and redacting secrets.
    let bench_out = pack
        .bench()
        .execute(
            make_invocation(
                "bench",
                json!({
                    "mode": "compare",
                    "samples": 1,
                    "warmups": 0,
                    "variants": [
                        {
                            "name": "\x1b[31mBearer super_secret_bench_999\x1b[0m",
                            "argv": ["tool-fast"]
                        },
                        {
                            "name": "\u{202E}api_key=bench_secret_123456",
                            "argv": ["tool-slow"]
                        }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();

    assert!(bench_out.is_error);
    let bench_json_text = serde_json::to_string(&bench_out.details_json).unwrap();
    for forbidden in [
        "super_secret_bench_999",
        "bench_secret_123456",
        "\\u001b",
        "\x1b",
        "\u{202E}",
        "\\u202e",
    ] {
        assert!(
            !bench_json_text.contains(forbidden),
            "forbidden token `{forbidden}` leaked into bench details_json: {bench_json_text}"
        );
    }
    let variants_obj = bench_out.details_json["variants"].as_object().unwrap();
    assert_eq!(variants_obj.len(), 2);
    assert!(
        variants_obj.keys().all(|key| key.contains(REDACTED_MARKER)),
        "expected redacted sanitized variant keys, got {:?}",
        variants_obj.keys().collect::<Vec<_>>()
    );
    let mismatches = bench_out.details_json["mismatches"].as_array().unwrap();
    assert_eq!(mismatches.len(), 1);
    assert!(
        mismatches[0].as_str().unwrap().contains(REDACTED_MARKER),
        "mismatch message must contain sanitized variant name: {:?}",
        mismatches[0]
    );

    // 3. Variant names that become empty or collide after sanitization are rejected cleanly.
    let collision_err = pack
        .bench()
        .execute(
            make_invocation(
                "bench",
                json!({
                    "variants": [
                        { "name": "\x1b[31mfast\x1b[0m", "argv": ["tool-fast"] },
                        { "name": "fast", "argv": ["tool-slow"] }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(collision_err, Err(SdkError::InvalidArgument(_))));

    let empty_after_strip = pack
        .bench()
        .execute(
            make_invocation(
                "bench",
                json!({
                    "variants": [
                        { "name": "\x1b[31m\x1b[0m", "argv": ["tool-fast"] },
                        { "name": "slow", "argv": ["tool-slow"] }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(
                Arc::clone(&fs) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await;
    assert!(matches!(
        empty_after_strip,
        Err(SdkError::InvalidArgument(_))
    ));

    // 4. Recursive JSON sanitizer scrubs nested keys and values without dropping colliding keys.
    let nested = sanitize_json_value(json!({
        "\x1b[31mBearer tok_key_12345678\x1b[0m": ["\u{202E}password=nested_secret_999", 42, true, null],
        "Bearer tok_key_87654321": { "inner": "https://user:pass999@example.com/path" }
    }));
    let nested_str = serde_json::to_string(&nested).unwrap();
    for forbidden in [
        "tok_key_12345678",
        "tok_key_87654321",
        "nested_secret_999",
        "pass999",
        "\\u001b",
        "\u{202E}",
    ] {
        assert!(
            !nested_str.contains(forbidden),
            "sanitize_json_value leaked `{forbidden}`: {nested_str}"
        );
    }
    assert_eq!(nested.as_object().unwrap().len(), 2);
}

async fn run_two_variant_compare(
    responses: Vec<ConfinedCommandResult>,
) -> oms_contracts::ToolOutput {
    let workspace = tempfile::tempdir().unwrap();
    let mut allowlist = ProgramAllowlist::default();
    let handle = ResourceHandleId::new(BENCH_PROGRAM_HANDLE).unwrap();
    for program in ["tool-a", "tool-b"] {
        allowlist
            .allow_direct_executable(handle.clone(), program, None)
            .unwrap();
    }
    let exec = QueueExec::with_responses(responses);
    let pack = InsightPack::new(
        InsightPackConfig::new(workspace.path())
            .with_executor(exec as Arc<dyn ConfinedExecPort>)
            .with_program_allowlist(allowlist),
    );
    pack.bench()
        .execute(
            make_invocation(
                "bench",
                json!({
                    "mode": "compare",
                    "samples": 1,
                    "warmups": 0,
                    "variants": [
                        { "name": "a", "argv": ["tool-a"] },
                        { "name": "b", "argv": ["tool-b"] }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(
                AdversarialHostFs::from_files(&[]) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn bench_compare_rejects_truncated_captures() {
    let identity = CapturedStreamIdentity::from_bytes(b"retained-prefix");
    let output = run_two_variant_compare(vec![
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "retained-prefix".to_owned(),
            stderr: String::new(),
            stdout_identity: Some(identity.clone()),
            stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
            truncated: true,
            timed_out: false,
            cancelled: false,
            duration_ms: 1,
        },
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "retained-prefix".to_owned(),
            stderr: String::new(),
            stdout_identity: Some(identity),
            stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
            truncated: true,
            timed_out: false,
            cancelled: false,
            duration_ms: 1,
        },
    ])
    .await;
    assert!(output.is_error);
    assert_eq!(output.details_json["complete"], false);
    let text = match output.content_blocks.first() {
        Some(oms_contracts::ContentBlock::Text { text }) => text.as_str(),
        _ => "",
    };
    assert!(text.contains("comparison incomplete"));
    assert!(!text.contains("produced identical"));
}

#[tokio::test]
async fn bench_compare_uses_pre_redaction_raw_stream_identity() {
    let output = run_two_variant_compare(vec![
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: REDACTED_MARKER.to_owned(),
            stderr: String::new(),
            stdout_identity: Some(CapturedStreamIdentity::from_bytes(b"Bearer secret-one")),
            stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 1,
        },
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: REDACTED_MARKER.to_owned(),
            stderr: String::new(),
            stdout_identity: Some(CapturedStreamIdentity::from_bytes(b"Bearer secret-two")),
            stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 1,
        },
    ])
    .await;
    assert!(output.is_error);
    assert_eq!(
        output.details_json["mismatches"].as_array().unwrap().len(),
        1
    );
}

#[tokio::test]
async fn probe_truncated_command_output_is_always_incomplete() {
    let workspace = tempfile::tempdir().unwrap();
    let mut allowlist = ProgramAllowlist::default();
    allowlist
        .allow_direct_executable(
            ResourceHandleId::new(BENCH_PROGRAM_HANDLE).unwrap(),
            "tool-a",
            None,
        )
        .unwrap();
    let exec = QueueExec::with_responses(vec![ConfinedCommandResult {
        exit_code: Some(0),
        stdout: "retained prefix".to_owned(),
        stderr: String::new(),
        stdout_identity: Some(CapturedStreamIdentity::from_bytes(b"retained prefix")),
        stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
        truncated: true,
        timed_out: false,
        cancelled: false,
        duration_ms: 1,
    }]);
    let pack = InsightPack::new(
        InsightPackConfig::new(workspace.path())
            .with_executor(exec as Arc<dyn ConfinedExecPort>)
            .with_program_allowlist(allowlist),
    );
    let output = pack
        .probe()
        .execute(
            make_invocation(
                "probe",
                json!({
                    "steps": [{
                        "kind": "command",
                        "argv": ["tool-a"],
                        "expect": {
                            "absent": ["not-in-retained-prefix"],
                            "max_tokens": 100
                        }
                    }]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(
                AdversarialHostFs::from_files(&[]) as Arc<dyn HostCapProxy>,
                CancelSignal::never(),
            ),
        )
        .await
        .unwrap();
    assert!(output.is_error);
    assert_eq!(output.details_json["failed"], 1);
}
