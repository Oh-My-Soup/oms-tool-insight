//! Integration tests verifying fail-closed capability enforcement, all 11 `InsightPack` tools,
//! `EvidenceLedger` integrity, `ConfinedRoot` symlink refusal, and `RpcToolServer` wiring.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    BranchId, CapabilitySpec, ContentBlock, FsConstraints, LogicalCallId, ModuleManifest,
    ModuleTransport, ResourceHandleId, SchedulingClass, SessionId, ToolInvocation, TrustClass,
    TurnId,
};
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsDirEntry, HostFsListRequest,
    HostFsListResponse, HostFsReadRequest, HostFsReadResponse, HostFsWriteRequest,
    HostFsWriteResponse, ProgressReporter, SdkError, Tool, ToolExecutionContext,
};
use oms_tool_insight::{
    BENCH_PROGRAM_HANDLE, CHECKER_PROGRAM_HANDLE, CapturedStreamIdentity,
    ConfinedCommandRequest, ConfinedCommandResult, ConfinedExecPort, ConfinedRootReader,
    DEFAULT_ROOT_HANDLE, EvidenceLedger, InsightError, InsightLimits, InsightPack,
    InsightPackConfig, JfindConfig, JfindTool, MODULE_ID, OmsConfinedExecutor, PUBLISHER_ID,
    ProgramAllowlist, TOOLCHAIN_PROGRAM_HANDLE, VerificationEvidenceKind, build_rpc_server,
    handshake_info,
    insight::{RecordVerificationInput, TrackedChangeRecord},
    module_manifest_toml,
};
use oms_wire::WireLimits;
use serde_json::json;

/// In-memory brokered filesystem implementing `HostCapProxy` for deterministic offline tests.
#[derive(Debug, Default)]
struct MemoryHostFs {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl MemoryHostFs {
    fn from_files(entries: &[(&str, &str)]) -> Arc<Self> {
        let mut map = BTreeMap::new();
        for (path, content) in entries {
            map.insert((*path).to_owned(), content.as_bytes().to_vec());
        }
        Arc::new(Self {
            files: Mutex::new(map),
        })
    }

    fn set_file(&self, path: &str, content: &str) {
        self.files
            .lock()
            .unwrap()
            .insert(path.to_owned(), content.as_bytes().to_vec());
    }
}

#[async_trait]
impl HostCapProxy for MemoryHostFs {
    async fn fs_read(&self, req: HostFsReadRequest) -> Result<HostFsReadResponse, SdkError> {
        let guard = self.files.lock().unwrap();
        let Some(bytes) = guard.get(req.relative_path.as_str()) else {
            return Err(SdkError::NotFound(req.relative_path.as_str().to_owned()));
        };
        let total_size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        let start = usize::try_from(req.offset)
            .unwrap_or(bytes.len())
            .min(bytes.len());
        let max_len = usize::try_from(req.max_bytes).unwrap_or(0);
        let end = start.saturating_add(max_len).min(bytes.len());
        let slice = bytes.get(start..end).unwrap_or(&[]).to_vec();
        Ok(HostFsReadResponse {
            content: slice,
            eof: end >= bytes.len(),
            total_size,
        })
    }

    async fn fs_list(&self, req: HostFsListRequest) -> Result<HostFsListResponse, SdkError> {
        let guard = self.files.lock().unwrap();
        let prefix = req.relative_path.as_str();
        let mut dirs = std::collections::BTreeSet::new();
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
                if dirs.insert(dir_name.to_owned()) {
                    entries.insert(
                        dir_name.to_owned(),
                        HostFsDirEntry {
                            name: dir_name.to_owned(),
                            is_dir: true,
                            byte_size: 0,
                        },
                    );
                }
            } else {
                entries.insert(
                    tail.to_owned(),
                    HostFsDirEntry {
                        name: tail.to_owned(),
                        is_dir: false,
                        byte_size: u64::try_from(bytes.len()).unwrap_or(0),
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
        let len = u64::try_from(req.content.len()).unwrap_or(0);
        self.files
            .lock()
            .unwrap()
            .insert(req.relative_path.as_str().to_owned(), req.content);
        Ok(HostFsWriteResponse { bytes_written: len })
    }
}

/// Deterministic mock confined executor recording every command request.
#[derive(Debug, Default)]
struct MockConfinedExec {
    calls: Mutex<Vec<ConfinedCommandRequest>>,
    responses: Mutex<Vec<ConfinedCommandResult>>,
}

impl MockConfinedExec {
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
impl ConfinedExecPort for MockConfinedExec {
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
                stdout: "ok".to_owned(),
                stderr: String::new(),
                stdout_identity: None,
                stderr_identity: None,
                truncated: false,
                timed_out: false,
                cancelled: false,
                duration_ms: 5,
            })
        } else {
            Ok(queue.remove(0))
        }
    }
}

fn make_ctx(host_caps: Arc<dyn HostCapProxy>) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps,
        progress: ProgressReporter::noop(LogicalCallId::initial()),
        cancel: CancelSignal::never(),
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

fn full_fs_read_grant() -> CapabilitySpec {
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

fn spawn_grant(handle: &str) -> CapabilitySpec {
    CapabilitySpec::ProcessSpawn {
        allowed_program_handles: vec![ResourceHandleId::new(handle).unwrap()],
        allow_network: false,
    }
}

fn first_text(output: &oms_contracts::ToolOutput) -> &str {
    match output.content_blocks.first() {
        Some(ContentBlock::Text { text }) => text.as_str(),
        _ => "",
    }
}

fn sample_workspace() -> Arc<MemoryHostFs> {
    MemoryHostFs::from_files(&[
        (
            "Cargo.toml",
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n",
        ),
        (
            "src/lib.rs",
            "pub mod core;\npub mod rpc;\n\npub fn boot_service() -> usize {\n    core::compute_score(42)\n}\n",
        ),
        (
            "src/core.rs",
            "pub const DEFAULT_WEIGHT: usize = 3;\n\npub struct ScoreState {\n    pub total: usize,\n}\n\npub fn compute_score(input: usize) -> usize {\n    input + DEFAULT_WEIGHT\n}\n",
        ),
        (
            "src/rpc.rs",
            "use crate::core::compute_score;\n\npub fn handle_rpc_request(val: usize) -> usize {\n    compute_score(val)\n}\n",
        ),
        (
            "tests/core_test.rs",
            "use crate::core::compute_score;\n\nfn checks_score() {\n    assert_eq!(compute_score(1), 4);\n}\n",
        ),
        (
            "src/api_contract.ts",
            "export interface AuthToken {\n    token: string;\n}\nexport function verifyToken(input: AuthToken): boolean {\n    return input.token.length > 0;\n}\n",
        ),
        (
            "src/api_impl_ok.ts",
            "export interface AuthToken {\n    token: string;\n}\nexport function verifyToken(input: AuthToken): boolean {\n    return true;\n}\n",
        ),
        ("src/api_impl_bad.ts", "export const AuthToken = 123;\n"),
        (
            "logs/run1.log",
            "2026-12-26T01:00:01Z INFO connected id=101\n2026-12-26T01:00:02Z INFO connected id=102\n2026-12-26T01:00:03Z ERROR timeout after 45ms on node 9\n",
        ),
        (
            "logs/run2.log",
            "2026-12-26T02:00:01Z INFO connected id=201\n2026-12-26T02:00:02Z ERROR timeout after 52ms on node 10\n2026-12-26T02:00:03Z ERROR panic in worker 7\n",
        ),
    ])
}

#[test]
fn embedded_manifest_validates_as_confined_native_rpc_with_declared_capabilities() {
    let manifest = ModuleManifest::from_toml_str(module_manifest_toml()).unwrap();
    manifest.check_host_compatibility().unwrap();
    assert_eq!(manifest.module_id.as_str(), MODULE_ID);
    assert_eq!(manifest.publisher_id.as_str(), PUBLISHER_ID);
    assert_eq!(manifest.trust_class, TrustClass::ConfinedNative);
    assert_eq!(manifest.transport, ModuleTransport::NativeRpcStdio);
    assert_eq!(
        manifest
            .entrypoint
            .as_ref()
            .map(oms_contracts::RelativeResourcePath::as_str),
        Some("bin/oms-tool-insight")
    );

    let limits = WireLimits::default();
    let info = handshake_info(&limits);
    assert_eq!(info.module_id, MODULE_ID);
}

#[tokio::test]
async fn all_eleven_insight_tools_and_jfind_fail_closed_when_granted_capabilities_is_empty() {
    let temp = tempfile::tempdir().unwrap();
    let exec = MockConfinedExec::with_responses(Vec::new());
    let pack = InsightPack::new(
        InsightPackConfig::new(temp.path())
            .with_executor(Arc::clone(&exec) as Arc<dyn ConfinedExecPort>),
    );
    let jfind = JfindTool::with_lexical_fallback(JfindConfig::default());
    let fs = sample_workspace();

    let mut all_tools = pack.tools();
    assert_eq!(all_tools.len(), 11);
    all_tools.push(Arc::new(jfind));

    for tool in all_tools {
        let desc = tool.descriptor();
        let inv = make_invocation(&desc.tool_id, json!({}), Vec::new());
        let outcome = tool
            .execute(inv, make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>))
            .await;
        assert!(
            matches!(outcome, Err(SdkError::CapabilityDenied(_))),
            "tool `{}` MUST fail closed with CapabilityDenied when granted_capabilities is empty, got {outcome:?}",
            desc.tool_id
        );
    }
    assert_eq!(exec.call_count(), 0);
}

#[tokio::test]
async fn slice_and_impact_tools_trace_dependencies_consumers_and_boundaries() {
    let temp = tempfile::tempdir().unwrap();
    let pack = InsightPack::new(InsightPackConfig::new(temp.path()));
    let fs = sample_workspace();

    let slice_out = pack
        .slice()
        .execute(
            make_invocation(
                "slice",
                json!({ "target": "compute_score", "depth": 1, "budget": 2000 }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    let slice_text = first_text(&slice_out);
    assert!(slice_text.contains("compute_score"), "{slice_text}");
    assert!(slice_text.contains("DEFAULT_WEIGHT"), "{slice_text}");
    assert!(slice_text.contains("caller?"), "{slice_text}");

    let impact_out = pack
        .impact()
        .execute(
            make_invocation(
                "impact",
                json!({ "target": "compute_score", "depth": 3, "budget": 2000 }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    let impact_text = first_text(&impact_out);
    assert!(impact_text.contains("src/rpc.rs"), "{impact_text}");
    assert!(impact_text.contains("RPC"), "{impact_text}");
    assert_eq!(impact_out.details_json["affected_tests"], 1);
}

#[tokio::test]
async fn context_delta_tool_suppresses_visible_lines_and_emits_only_changes() {
    let temp = tempfile::tempdir().unwrap();
    let pack = InsightPack::new(InsightPackConfig::new(temp.path()));
    let fs = sample_workspace();

    let first = pack
        .context_delta()
        .execute(
            make_invocation(
                "context",
                json!({ "path": "src/core.rs" }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(first_text(&first).contains("DEFAULT_WEIGHT"));

    let second = pack
        .context_delta()
        .execute(
            make_invocation(
                "context",
                json!({ "path": "src/core.rs" }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(first_text(&second).contains("Unchanged; lines"));
    assert_eq!(second.details_json["shown_lines"], 0);

    fs.set_file(
        "src/core.rs",
        "pub const DEFAULT_WEIGHT: usize = 9;\n\npub struct ScoreState {\n    pub total: usize,\n}\n\npub fn compute_score(input: usize) -> usize {\n    input + DEFAULT_WEIGHT\n}\n",
    );
    let third = pack
        .context_delta()
        .execute(
            make_invocation(
                "context",
                json!({ "path": "src/core.rs" }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(first_text(&third).contains("Changed since #"));
    assert!(first_text(&third).contains("DEFAULT_WEIGHT: usize = 9"));
    assert_eq!(third.details_json["changed_lines"], 1);
}

#[tokio::test]
async fn contract_tool_checks_revisions_and_verifies_compatible_vs_incompatible_implementations() {
    let temp = tempfile::tempdir().unwrap();
    let pack = InsightPack::new(InsightPackConfig::new(temp.path()));
    let fs = sample_workspace();

    let read_out = pack
        .contract()
        .execute(
            make_invocation(
                "contract",
                json!({ "path": "src/api_contract.ts" }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(!read_out.is_error);
    let rev = read_out.details_json["revision"]
        .as_str()
        .unwrap()
        .to_owned();

    let stale_out = pack
        .contract()
        .execute(
            make_invocation(
                "contract",
                json!({ "path": "src/api_contract.ts", "revision": "000000000000000000000000" }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(stale_out.is_error);
    assert!(first_text(&stale_out).contains("STALE"));

    let ok_check = pack
        .contract()
        .execute(
            make_invocation(
                "contract",
                json!({
                    "path": "src/api_contract.ts",
                    "revision": rev,
                    "implementation": "src/api_impl_ok.ts"
                }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(!ok_check.is_error);
    assert!(first_text(&ok_check).contains("Compatible"));

    let bad_check = pack
        .contract()
        .execute(
            make_invocation(
                "contract",
                json!({
                    "path": "src/api_contract.ts",
                    "implementation": "src/api_impl_bad.ts"
                }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(bad_check.is_error);
    assert!(first_text(&bad_check).contains("kind mismatch"));
}

#[tokio::test]
async fn digest_survey_and_changes_tools_produce_structured_reports() {
    let temp = tempfile::tempdir().unwrap();
    let pack = InsightPack::new(InsightPackConfig::new(temp.path()));
    let fs = sample_workspace();

    let digest_delta = pack
        .digest()
        .execute(
            make_invocation(
                "digest",
                json!({ "source": "logs/run2.log", "compare": "logs/run1.log" }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(first_text(&digest_delta).contains("new #"));
    assert!(first_text(&digest_delta).contains("panic"));

    let digest_expand = pack
        .digest()
        .execute(
            make_invocation(
                "digest",
                json!({ "source": "logs/run1.log", "mode": "expand", "group": 1, "offset": 0 }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(first_text(&digest_expand).contains("expand #1"));

    let survey_out = pack
        .survey()
        .execute(
            make_invocation(
                "survey",
                json!({ "path": "src" }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    let survey_text = first_text(&survey_out);
    assert!(survey_text.contains("Entry:"), "{survey_text}");
    assert!(survey_text.contains("State owner:"), "{survey_text}");

    pack.changes().record_change(TrackedChangeRecord {
        path: "src/core.rs".to_owned(),
        actor: "agent-alpha".to_owned(),
        tool: "edit".to_owned(),
        start_line: 4,
        end_line: 8,
        added_lines: 2,
        removed_lines: 1,
        staged: false,
    });
    pack.changes().record_change(TrackedChangeRecord {
        path: "src/core.rs".to_owned(),
        actor: "agent-beta".to_owned(),
        tool: "edit".to_owned(),
        start_line: 6,
        end_line: 9,
        added_lines: 1,
        removed_lines: 0,
        staged: false,
    });

    let changes_out = pack
        .changes()
        .execute(
            make_invocation("changes", json!({}), vec![full_fs_read_grant()]),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert_eq!(changes_out.details_json["conflicts"], 1);
    assert!(first_text(&changes_out).contains("overlapping lines"));
}

#[tokio::test]
async fn verify_probe_bench_and_environment_enforce_exec_scheduling_and_confined_runner() {
    let temp = tempfile::tempdir().unwrap();
    let exec = MockConfinedExec::with_responses(vec![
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
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "test result: ok. 4 passed".to_owned(),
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
            stdout: "fixture verified".to_owned(),
            stderr: String::new(),
            stdout_identity: None,
            stderr_identity: None,
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 4,
        },
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "same-output\n".to_owned(),
            stderr: String::new(),
            stdout_identity: Some(CapturedStreamIdentity::from_bytes(b"same-output\n")),
            stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 8,
        },
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "same-output\n".to_owned(),
            stderr: String::new(),
            stdout_identity: Some(CapturedStreamIdentity::from_bytes(b"same-output\n")),
            stderr_identity: Some(CapturedStreamIdentity::from_bytes(b"")),
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 6,
        },
    ]);
    let pack = InsightPack::new(
        InsightPackConfig::new(temp.path())
            .with_executor(Arc::clone(&exec) as Arc<dyn ConfinedExecPort>)
            .allow_bench_executable("echo", None)
            .unwrap()
            .allow_bench_executable("tool-a", None)
            .unwrap()
            .allow_bench_executable("tool-b", None)
            .unwrap(),
    );
    let fs = sample_workspace();

    // Verify all 4 exec tools declare SchedulingClass::Exec.
    assert_eq!(
        pack.verify().descriptor().scheduling_class,
        SchedulingClass::Exec
    );
    assert_eq!(
        pack.probe().descriptor().scheduling_class,
        SchedulingClass::Exec
    );
    assert_eq!(
        pack.bench().descriptor().scheduling_class,
        SchedulingClass::Exec
    );
    assert_eq!(
        pack.environment().descriptor().scheduling_class,
        SchedulingClass::Exec
    );

    // Verify fails closed if ProcessSpawn grant is missing even when FsRead is present.
    let denied_verify = pack
        .verify()
        .execute(
            make_invocation("verify", json!({}), vec![full_fs_read_grant()]),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await;
    assert!(matches!(denied_verify, Err(SdkError::CapabilityDenied(_))));

    // Discovered verify succeeds with ProcessSpawn + FsRead, records into EvidenceLedger, and
    // supports local reuse when workspace inputs remain unchanged.
    let verify_out = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({}),
                vec![full_fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(!verify_out.is_error);
    assert_eq!(exec.call_count(), 2);

    let reused_out = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "reuse": true }),
                vec![full_fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert_eq!(reused_out.details_json["reused"], true);
    assert_eq!(exec.call_count(), 2);

    // Probe executes in disposable TempDir and asserts expectations.
    let probe_out = pack
        .probe()
        .execute(
            make_invocation(
                "probe",
                json!({
                    "files": { "hello.txt": "alpha\n" },
                    "steps": [
                        { "kind": "edit", "path": "hello.txt", "content": "beta\n" },
                        { "kind": "read_check", "path": "hello.txt", "expect": { "contains": ["beta"], "absent": ["alpha"] } },
                        { "kind": "command", "argv": ["echo", "hi"], "expect": { "contains": ["fixture verified"] } }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(!probe_out.is_error, "{}", first_text(&probe_out));
    assert_eq!(probe_out.details_json["failed"], 0);

    // Bench rejects shell binaries and compares valid direct executables deterministically.
    let shell_rejected = pack
        .bench()
        .execute(
            make_invocation(
                "bench",
                json!({
                    "variants": [
                        { "name": "a", "argv": ["bash", "-c", "true"] },
                        { "name": "b", "argv": ["rustc", "--version"] }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await;
    assert!(matches!(shell_rejected, Err(SdkError::InvalidArgument(_))));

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
                        { "name": "v1", "argv": ["tool-a", "--seed", "{seed}"] },
                        { "name": "v2", "argv": ["tool-b", "--seed", "{seed}"] }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(!bench_out.is_error);
    assert!(first_text(&bench_out).contains("identical"));

    // Environment tool inspects host Rust toolchain with confined version probe.
    let env_out = pack
        .environment()
        .execute(
            make_invocation(
                "environment",
                json!({ "action": "resolve", "toolchain": "rust" }),
                vec![spawn_grant(TOOLCHAIN_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert!(first_text(&env_out).contains("rust ("));
}

#[test]
fn evidence_ledger_detects_checksum_tampering_and_blocks_external_reuse() {
    let ledger = EvidenceLedger::new();
    let rev = "a".repeat(64);
    let sel = "b".repeat(64);
    let recorded = ledger
        .record_verification(RecordVerificationInput {
            scope: "scope-a".to_owned(),
            revision: rev.clone(),
            selection_hash: sel.clone(),
            evidence_kind: VerificationEvidenceKind::DiscoveredPlan,
            paths: vec!["src/lib.rs".to_owned()],
            agent: "main".to_owned(),
            recorded_at_unix_ms: 1_700_000_000_000,
            passed: true,
            raw_diagnostics: Vec::new(),
        })
        .unwrap();

    assert!(ledger.is_locally_reusable("scope-a", &rev, &sel).is_some());

    // Tampered checksum fails validation.
    let mut tampered = recorded.clone();
    tampered.checksum = "f".repeat(64);
    assert!(ledger.import_external(tampered).is_err());

    // Externally imported valid record is readable but NEVER eligible for local reuse.
    let external_ledger = EvidenceLedger::new();
    external_ledger.import_external(recorded).unwrap();
    assert!(external_ledger.latest("scope-a").is_some());
    assert!(
        external_ledger
            .is_locally_reusable("scope-a", &rev, &sel)
            .is_none()
    );
}

#[test]
fn confined_root_reader_refuses_escaping_symlinks_and_enforces_max_files_cap() {
    let outside = tempfile::tempdir().unwrap();
    let secret_file = outside.path().join("outside_secret.txt");
    std::fs::write(&secret_file, "top-secret").unwrap();

    let workspace = tempfile::tempdir().unwrap();
    std::fs::write(workspace.path().join("a.rs"), "pub fn alpha() {}\n").unwrap();
    std::fs::write(workspace.path().join("b.rs"), "pub fn beta() {}\n").unwrap();
    std::fs::write(workspace.path().join("c.rs"), "pub fn gamma() {}\n").unwrap();

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&secret_file, workspace.path().join("escape.rs")).unwrap();
    }

    let capped_limits = InsightLimits {
        max_files: 2,
        ..InsightLimits::default()
    };
    let reader = ConfinedRootReader::open(workspace.path(), &capped_limits).unwrap();

    #[cfg(unix)]
    {
        let escape_err = reader.read_utf8_file("escape.rs");
        assert!(escape_err.is_err(), "escaping symlink must be refused");
    }

    let (entries, gaps) = reader.list_files(false).unwrap();
    assert_eq!(entries.len(), 2);
    assert!(gaps.iter().any(|gap| gap.contains("workspace file cap")));
}

#[test]
fn rpc_server_builder_constructs_cleanly_for_all_registered_tools() {
    let temp = tempfile::tempdir().unwrap();
    let _server = build_rpc_server(InsightPackConfig::new(temp.path()));
    let pack = InsightPack::new(InsightPackConfig::new(temp.path()));
    let ids: Vec<String> = pack
        .tools()
        .into_iter()
        .map(|tool| tool.descriptor().tool_id)
        .collect();
    assert_eq!(
        ids,
        vec![
            "slice",
            "impact",
            "verify",
            "context",
            "contract",
            "probe",
            "digest",
            "survey",
            "changes",
            "bench",
            "environment"
        ]
    );
}

#[tokio::test]
async fn real_oms_confined_executor_runs_probe_command_when_host_supports_confinement() {
    if cfg!(windows) || oms_confinement::probe_confinement_support().is_err() {
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let echo_handle = ResourceHandleId::new("smoke-echo").unwrap();
    let mut allowlist = ProgramAllowlist::default();
    allowlist
        .allow_direct_executable(echo_handle.clone(), "echo", None)
        .unwrap();
    let executor = OmsConfinedExecutor::with_allowlist(Arc::new(allowlist));
    let request = ConfinedCommandRequest::new(
        "echo",
        vec!["confined-ok".to_owned()],
        workspace.path().to_path_buf(),
        "oms-tool-insight-confinement-smoke",
    )
    .with_program_handle(echo_handle);
    let outcome = executor
        .execute(request, CancelSignal::never())
        .await
        .unwrap();
    assert!(outcome.succeeded(), "stderr: {}", outcome.stderr);
    assert!(
        outcome.stdout.contains("confined-ok"),
        "stdout: {}",
        outcome.stdout
    );
}

#[tokio::test]
async fn verify_and_probe_reject_shells_and_probe_enforces_fixture_size_and_root_path_bounds() {
    let temp = tempfile::tempdir().unwrap();
    let exec = MockConfinedExec::with_responses(Vec::new());
    let pack = InsightPack::new(
        InsightPackConfig::new(temp.path())
            .with_executor(Arc::clone(&exec) as Arc<dyn ConfinedExecPort>),
    );
    let fs = sample_workspace();

    let shell_verify = pack
        .verify()
        .execute(
            make_invocation(
                "verify",
                json!({ "commands": [["sh", "-c", "id"]] }),
                vec![full_fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await;
    assert!(matches!(shell_verify, Err(SdkError::InvalidArgument(_))));

    let shell_probe = pack
        .probe()
        .execute(
            make_invocation(
                "probe",
                json!({
                    "steps": [
                        { "kind": "command", "argv": ["bash", "-c", "echo hi"] }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await;
    assert!(matches!(shell_probe, Err(SdkError::InvalidArgument(_))));

    let oversized_probe = pack
        .probe()
        .execute(
            make_invocation(
                "probe",
                json!({
                    "files": { "huge.txt": "x".repeat(300 * 1024) },
                    "steps": [
                        { "kind": "read_check", "path": "huge.txt" }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await;
    assert!(matches!(oversized_probe, Err(SdkError::InvalidArgument(_))));

    let root_edit_probe = pack
        .probe()
        .execute(
            make_invocation(
                "probe",
                json!({
                    "steps": [
                        { "kind": "edit", "path": "", "content": "nope" }
                    ]
                }),
                vec![spawn_grant(BENCH_PROGRAM_HANDLE)],
            ),
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await;
    assert!(matches!(root_edit_probe, Err(SdkError::InvalidArgument(_))));
    assert_eq!(exec.call_count(), 0);
}

#[test]
fn confined_exec_rejects_relative_or_workspace_resident_binaries_and_dangerous_env_keys() {
    let workspace = tempfile::tempdir().unwrap();
    let in_ws_bin = workspace.path().join("evil_tool");
    std::fs::write(&in_ws_bin, "#!/bin/sh\nexit 0\n").unwrap();

    // Relative path with separator must be rejected fail-closed.
    let rel_err =
        oms_tool_insight::resolve_executable_outside_workspace("./evil_tool", workspace.path());
    assert!(matches!(rel_err, Err(InsightError::WorkspaceEscape { .. })));

    // Absolute path inside the untrusted workspace must be rejected fail-closed.
    let abs_err = oms_tool_insight::resolve_executable_outside_workspace(
        &in_ws_bin.to_string_lossy(),
        workspace.path(),
    );
    assert!(matches!(abs_err, Err(InsightError::WorkspaceEscape { .. })));

    // Dangerous loader/runtime env keys must be blocked case-insensitively.
    for key in [
        "LD_PRELOAD",
        "ld_library_path",
        "DYLD_INSERT_LIBRARIES",
        "PYTHONPATH",
        "NODE_OPTIONS",
        "RUSTC_WRAPPER",
        "PATH",
        "Path",
    ] {
        assert!(
            oms_tool_insight::is_forbidden_extra_env_key(key),
            "expected `{key}` to be forbidden"
        );
    }
    assert!(!oms_tool_insight::is_forbidden_extra_env_key(
        "CARGO_TERM_COLOR"
    ));
}

#[tokio::test]
async fn sessions_isolate_context_delta_snapshots_and_evidence_ledger_scopes() {
    let temp = tempfile::tempdir().unwrap();
    let exec = MockConfinedExec::with_responses(vec![
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "ok".to_owned(),
            stderr: String::new(),
            stdout_identity: None,
            stderr_identity: None,
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 5,
        },
        ConfinedCommandResult {
            exit_code: Some(0),
            stdout: "ok".to_owned(),
            stderr: String::new(),
            stdout_identity: None,
            stderr_identity: None,
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 5,
        },
    ]);
    let pack = InsightPack::new(
        InsightPackConfig::new(temp.path())
            .with_executor(Arc::clone(&exec) as Arc<dyn ConfinedExecPort>),
    );
    let fs = sample_workspace();

    // Session 1 reads src/core.rs via context delta tool.
    let mut inv_s1 = make_invocation(
        "context",
        json!({ "path": "src/core.rs" }),
        vec![full_fs_read_grant()],
    );
    inv_s1.session_id = SessionId::new(1);
    let out_s1 = pack
        .context_delta()
        .execute(inv_s1, make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>))
        .await
        .unwrap();
    assert!(out_s1.details_json["shown_lines"].as_u64().unwrap() > 0);

    // Session 2 MUST NOT inherit Session 1's visible snapshot for src/core.rs.
    let mut inv_s2 = make_invocation(
        "context",
        json!({ "path": "src/core.rs" }),
        vec![full_fs_read_grant()],
    );
    inv_s2.session_id = SessionId::new(2);
    let out_s2 = pack
        .context_delta()
        .execute(inv_s2, make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>))
        .await
        .unwrap();
    assert!(out_s2.details_json["shown_lines"].as_u64().unwrap() > 0);
    assert!(!first_text(&out_s2).contains("already visible"));

    // Session 1 records passing discovered verification under label "ci".
    let mut verify_s1 = make_invocation(
        "verify",
        json!({ "evidence_scope": "ci" }),
        vec![full_fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)],
    );
    verify_s1.session_id = SessionId::new(1);
    let _v1 = pack
        .verify()
        .execute(
            verify_s1,
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert_eq!(exec.call_count(), 2);

    // Session 2 attempting to spoof "session:1" or "session:1:ci" is rejected fail-closed.
    let mut spoof_s2 = make_invocation(
        "verify",
        json!({ "evidence_scope": "session:1:ci", "reuse": true }),
        vec![full_fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)],
    );
    spoof_s2.session_id = SessionId::new(2);
    let spoof_res = pack
        .verify()
        .execute(spoof_s2, make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>))
        .await;
    assert!(matches!(spoof_res, Err(SdkError::InvalidArgument(_))));

    // Session 2 using same label "ci" with reuse=true CANNOT reuse Session 1's evidence.
    let mut verify_s2 = make_invocation(
        "verify",
        json!({ "evidence_scope": "ci", "reuse": true }),
        vec![full_fs_read_grant(), spawn_grant(CHECKER_PROGRAM_HANDLE)],
    );
    verify_s2.session_id = SessionId::new(2);
    let v2 = pack
        .verify()
        .execute(
            verify_s2,
            make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert_ne!(v2.details_json["reused"], true);
    assert_eq!(exec.call_count(), 4);
}

#[tokio::test]
async fn tools_strip_ansi_osc_and_bidi_terminal_escapes_from_rendered_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let pack = InsightPack::new(InsightPackConfig::new(temp.path()));
    let hostile_fs = MemoryHostFs::from_files(&[(
        "src/escape.rs",
        "pub fn greet() -> &'static str {\n    \"\x1b[31mRED\x1b]0;pwn\x07\u{202E}hidden\"\n}\n",
    )]);

    let out = pack
        .slice()
        .execute(
            make_invocation(
                "slice",
                json!({ "target": "greet" }),
                vec![full_fs_read_grant()],
            ),
            make_ctx(hostile_fs),
        )
        .await
        .unwrap();
    let text = first_text(&out);
    assert!(!text.contains('\x1b'), "ANSI/OSC escape leaked: {text:?}");
    assert!(!text.contains('\u{202E}'), "bidi override leaked: {text:?}");
}
