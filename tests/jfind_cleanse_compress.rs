//! Integration tests for `jfind`, `cleanse`, `compress`, and secret scrubbing invariants.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    BranchId, CapabilityEpoch, CapabilitySpec, FsConstraints, HttpBrokerRequest,
    HttpBrokerResponse, LeaseEpoch, LogicalCallId, PolicyEpoch, RedirectPolicy,
    RelativeResourcePath, ResourceHandleId, SecretHandleId, SessionId, ToolInvocation, TurnId,
};
use oms_sdk::{
    CancelSignal, EarlierSettled, HostCapProxy, HostFsDirEntry, HostFsListRequest,
    HostFsListResponse, HostFsReadRequest, HostFsReadResponse, HostFsWriteRequest,
    HostFsWriteResponse, HttpCredentialBroker, PinnedHttpResponseHead, PinnedHttpResponseStream,
    ProgressReporter, SdkError, ToolExecutionContext,
};
use oms_tool_insight::{
    ConfinedCommandRequest, ConfinedCommandResult, ConfinedExecPort, DEFAULT_ROOT_HANDLE,
    HARD_MAX_CLEANSE_WORKERS, InsightError, InsightLimits, REDACTED_MARKER,
    cleanse::{
        CheckerDiscovery, CheckerExecutionState, CheckerPlan, CleanseAssignment,
        CleanseCheckResult, CleanseConfig, CleanseDiagnostic, CleanseDiagnosticReport,
        CleanseOrchestrator, CleanseRunStatus, CleanseSeverity, DiagnosticParseInput,
        DiagnosticParser, DiscoveryOptions, DisjointFilePartitioner, ParserKind,
        RepairWorkerOutcome, RepairWorkerPort, StreamDiagnosticParser,
    },
    compress::{
        BrokeredCasWritePort, BrokeredCasWriteRequest, CasPublicationCapability, CompressConfig,
        CompressProtocolLedger, CompressRequest, CompressStatus, CompressWorkflow,
        DestinationCasPrecondition, DraftReviewerPort, LossEntry, LossManifest,
        ReviewPromptContext, ReviewerAction,
    },
    jfind::{
        BrokeredHttpJudge, BrokeredHttpJudgeConfig, HeatRange, JfindConfig, JfindCoverage,
        JfindTool, JudgeFilenameCandidate, JudgeScores, JudgeSketchCard, JudgeUsage,
        LexicalPriorRanker, Passage, PassageJudgePort, StaticJudgeDnsResolver, is_forbidden_ip,
    },
    sanitize_output_text, scrub_secrets,
    workspace_fs::sha256_hex,
};
use serde_json::json;

#[derive(Debug, Default)]
struct RecordingHostFs {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
    write_calls: AtomicUsize,
}

impl RecordingHostFs {
    fn from_files(entries: &[(&str, &str)]) -> Arc<Self> {
        let mut map = BTreeMap::new();
        for (path, content) in entries {
            map.insert((*path).to_owned(), content.as_bytes().to_vec());
        }
        Arc::new(Self {
            files: Mutex::new(map),
            write_calls: AtomicUsize::new(0),
        })
    }

    fn write_count(&self) -> usize {
        self.write_calls.load(Ordering::SeqCst)
    }

    fn read_back(&self, path: &str) -> Option<String> {
        self.files
            .lock()
            .unwrap()
            .get(path)
            .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
    }
}

#[async_trait]
impl HostCapProxy for RecordingHostFs {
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
        self.write_calls.fetch_add(1, Ordering::SeqCst);
        let written = u64::try_from(req.content.len()).unwrap_or(0);
        self.files
            .lock()
            .unwrap()
            .insert(req.relative_path.as_str().to_owned(), req.content);
        Ok(HostFsWriteResponse {
            bytes_written: written,
        })
    }
}

#[async_trait]
impl BrokeredCasWritePort for RecordingHostFs {
    fn supports_cas_capability(&self, _capability: CasPublicationCapability) -> bool {
        true
    }

    async fn fs_write_cas(
        &self,
        req: BrokeredCasWriteRequest,
    ) -> Result<HostFsWriteResponse, SdkError> {
        let mut guard = self.files.lock().unwrap();
        let Some(src_bytes) = guard.get(req.precondition.source.source_path.as_str()) else {
            return Err(SdkError::FenceConflict("source missing".to_owned()));
        };
        if u64::try_from(src_bytes.len()).unwrap_or(u64::MAX)
            != req.precondition.source.expected_bytes
            || sha256_hex(src_bytes) != req.precondition.source.expected_sha256
        {
            return Err(SdkError::FenceConflict(
                "source digest mismatch in atomic CAS".to_owned(),
            ));
        }
        match &req.precondition.destination {
            DestinationCasPrecondition::SameAsSource => {}
            DestinationCasPrecondition::MustNotExist => {
                if guard.contains_key(req.relative_path.as_str()) {
                    return Err(SdkError::FenceConflict(
                        "destination already exists".to_owned(),
                    ));
                }
            }
            DestinationCasPrecondition::MustMatchDigest {
                expected_sha256,
                expected_bytes,
            } => {
                let Some(dest_bytes) = guard.get(req.relative_path.as_str()) else {
                    return Err(SdkError::FenceConflict("destination missing".to_owned()));
                };
                if u64::try_from(dest_bytes.len()).unwrap_or(u64::MAX) != *expected_bytes
                    || sha256_hex(dest_bytes) != *expected_sha256
                {
                    return Err(SdkError::FenceConflict(
                        "destination digest mismatch in atomic CAS".to_owned(),
                    ));
                }
            }
        }
        self.write_calls.fetch_add(1, Ordering::SeqCst);
        let written = u64::try_from(req.content.len()).unwrap_or(0);
        guard.insert(req.relative_path.as_str().to_owned(), req.content);
        Ok(HostFsWriteResponse {
            bytes_written: written,
        })
    }
}

fn make_ctx(fs: Arc<dyn HostCapProxy>) -> ToolExecutionContext {
    ToolExecutionContext {
        host_caps: fs,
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

fn read_grant() -> CapabilitySpec {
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

fn write_grant(max_write_bytes: u64) -> CapabilitySpec {
    CapabilitySpec::FsWrite {
        root_handle: ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap(),
        subpath: None,
        max_write_bytes: Some(max_write_bytes),
    }
}

#[test]
fn jfind_lexical_ranker_extracts_phrases_stems_and_merges_adjacent_heat_ranges() {
    let keywords = LexicalPriorRanker::extract_keywords(
        "where \"token refresh\" retries expired sessions",
        &["OAuth".to_owned()],
    );
    assert!(keywords.contains(&"token refresh".to_owned()));
    assert!(keywords.contains(&"oauth".to_owned()));
    assert!(keywords.contains(&"expir".to_owned()));

    let merged = LexicalPriorRanker::merge_heat_ranges(
        &[
            HeatRange {
                start_line: 10,
                end_line: 20,
                probability: 0.60,
                snippet: "first".to_owned(),
            },
            HeatRange {
                start_line: 21,
                end_line: 30,
                probability: 0.85,
                snippet: "second".to_owned(),
            },
            HeatRange {
                start_line: 50,
                end_line: 55,
                probability: 0.40,
                snippet: "gap".to_owned(),
            },
            HeatRange {
                start_line: 1,
                end_line: 5,
                probability: 0.10,
                snippet: "below-threshold".to_owned(),
            },
        ],
        0.2,
    );
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].start_line, 10);
    assert_eq!(merged[0].end_line, 30);
    assert!((merged[0].probability - 0.85).abs() < 1e-9);
    assert_eq!(merged[1].start_line, 50);
}

#[tokio::test]
async fn jfind_tool_executes_three_stage_cascade_and_respects_passage_cap() {
    let fs = RecordingHostFs::from_files(&[
        (
            "src/auth/refresh.rs",
            "pub fn refresh_oauth_token(session: &str) -> bool {\n    validate_expiry(session)\n}\n",
        ),
        (
            "src/math/add.rs",
            "pub fn add_numbers(left: i32, right: i32) -> i32 {\n    left + right\n}\n",
        ),
    ]);
    let cfg = JfindConfig {
        limits: InsightLimits {
            max_verified_passages: 2,
            ..InsightLimits::default()
        },
        ..JfindConfig::default()
    };
    let tool = JfindTool::with_lexical_fallback(cfg);
    let result = tool
        .search(
            &make_invocation(
                "jfind",
                json!({ "query": "oauth token refresh validation", "grep_keywords": ["refresh"] }),
                vec![read_grant()],
            ),
            &make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();

    assert_eq!(result.coverage, JfindCoverage::Complete);
    assert!(result.stats.passages_verified <= 2);
    assert_eq!(result.hits.len(), 1);
    assert_eq!(result.hits[0].rel_path, "src/auth/refresh.rs");
}

struct FailingJudge;

#[async_trait]
impl PassageJudgePort for FailingJudge {
    async fn score_filenames(
        &self,
        _query: &str,
        _candidates: &[JudgeFilenameCandidate],
        _cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        Err(InsightError::Io {
            context: "mock judge".to_owned(),
            detail: "upstream unavailable".to_owned(),
        })
    }

    async fn score_sketches(
        &self,
        _query: &str,
        _sketches: &[JudgeSketchCard],
        _cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        Err(InsightError::Io {
            context: "mock judge".to_owned(),
            detail: "upstream unavailable".to_owned(),
        })
    }

    async fn verify_passages(
        &self,
        _query: &str,
        _rel_path: &str,
        _passages: &[Passage],
        _cancel: CancelSignal,
    ) -> Result<JudgeScores, InsightError> {
        Err(InsightError::Io {
            context: "mock judge".to_owned(),
            detail: "upstream unavailable".to_owned(),
        })
    }
}

#[tokio::test]
async fn jfind_tool_degrades_to_lexical_fallback_when_judge_fails() {
    let fs = RecordingHostFs::from_files(&[(
        "src/retry.rs",
        "pub fn retry_backoff_ms(attempt: u32) -> u64 {\n    100 * u64::from(attempt)\n}\n",
    )]);
    let tool = JfindTool::new(JfindConfig::default(), Arc::new(FailingJudge));
    let result = tool
        .search(
            &make_invocation(
                "jfind",
                json!({ "query": "exponential retry backoff", "grep_keywords": ["backoff"] }),
                vec![read_grant()],
            ),
            &make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();

    assert_eq!(result.coverage, JfindCoverage::Unavailable);
    assert_eq!(result.lexical_fallback.len(), 1);
    assert_eq!(result.lexical_fallback[0].rel_path, "src/retry.rs");
}

struct CapturingHttpBroker {
    last_request: Mutex<Option<HttpBrokerRequest>>,
    last_pinned: Mutex<Option<Vec<std::net::SocketAddr>>>,
    response_status: u16,
    response_body: Vec<u8>,
}

impl CapturingHttpBroker {
    fn ok_scores() -> Arc<Self> {
        Arc::new(Self {
            last_request: Mutex::new(None),
            last_pinned: Mutex::new(None),
            response_status: 200,
            response_body: br#"{"scores":{"e0":0.91},"input_tokens":12,"output_tokens":3}"#
                .to_vec(),
        })
    }
}

#[async_trait]
impl HttpCredentialBroker for CapturingHttpBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::CapabilityDenied(
            "unpinned execute_http must never be called by BrokeredHttpJudge".to_owned(),
        ))
    }

    async fn execute_http_pinned(
        &self,
        _req: HttpBrokerRequest,
        _pinned_addrs: &[std::net::SocketAddr],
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
        req: HttpBrokerRequest,
        pinned_addrs: &[std::net::SocketAddr],
        max_response_bytes: usize,
    ) -> Result<PinnedHttpResponseStream, SdkError> {
        *self.last_request.lock().unwrap() = Some(req);
        *self.last_pinned.lock().unwrap() = Some(pinned_addrs.to_vec());
        let head = PinnedHttpResponseHead {
            status: self.response_status,
            headers: BTreeMap::new(),
            final_url: "https://judge.example.invalid/score".to_owned(),
            redirect_count: 0,
        };
        let (mut writer, response) = PinnedHttpResponseStream::channel(head, max_response_bytes, 1);
        let response_body = self.response_body.clone();
        let _producer = tokio::spawn(async move {
            if matches!(writer.send_chunk(&response_body).await, Ok(true)) {
                let _finished = writer.finish().await;
            }
        });
        Ok(response)
    }
}

#[derive(Clone, Copy)]
enum StreamingResponseScenario {
    ChunkedWithoutContentLength,
    DeclaredOversize,
}

struct SourceBoundedStreamingBroker {
    scenario: StreamingResponseScenario,
    requested_limit: AtomicUsize,
    producer_observed_bytes: Arc<AtomicUsize>,
    producer_stopped: Arc<AtomicBool>,
    buffered_calls: AtomicUsize,
    producer: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl SourceBoundedStreamingBroker {
    fn new(scenario: StreamingResponseScenario) -> Arc<Self> {
        Arc::new(Self {
            scenario,
            requested_limit: AtomicUsize::new(0),
            producer_observed_bytes: Arc::new(AtomicUsize::new(0)),
            producer_stopped: Arc::new(AtomicBool::new(false)),
            buffered_calls: AtomicUsize::new(0),
            producer: Mutex::new(None),
        })
    }
}

#[async_trait]
impl HttpCredentialBroker for SourceBoundedStreamingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::CapabilityDenied(
            "unpinned execute_http must never be called by BrokeredHttpJudge".to_owned(),
        ))
    }

    async fn execute_http_pinned(
        &self,
        _req: HttpBrokerRequest,
        _pinned_addrs: &[std::net::SocketAddr],
    ) -> Result<HttpBrokerResponse, SdkError> {
        self.buffered_calls.fetch_add(1, Ordering::SeqCst);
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
        _pinned_addrs: &[std::net::SocketAddr],
        max_response_bytes: usize,
    ) -> Result<PinnedHttpResponseStream, SdkError> {
        const PRODUCER_CHUNK_BYTES: usize = 64 * 1024;

        self.requested_limit
            .store(max_response_bytes, Ordering::SeqCst);
        let headers = match self.scenario {
            StreamingResponseScenario::ChunkedWithoutContentLength => BTreeMap::new(),
            StreamingResponseScenario::DeclaredOversize => BTreeMap::from([(
                "content-length".to_owned(),
                (max_response_bytes + 1).to_string(),
            )]),
        };
        let head = PinnedHttpResponseHead {
            status: 200,
            headers,
            final_url: "https://judge.example.invalid/score".to_owned(),
            redirect_count: 0,
        };
        let (mut writer, response) = PinnedHttpResponseStream::channel(head, max_response_bytes, 1);
        match self.scenario {
            StreamingResponseScenario::ChunkedWithoutContentLength => {
                let observed = Arc::clone(&self.producer_observed_bytes);
                let stopped = Arc::clone(&self.producer_stopped);
                let producer = tokio::spawn(async move {
                    let chunk = vec![b'x'; PRODUCER_CHUNK_BYTES];
                    loop {
                        observed.fetch_add(chunk.len(), Ordering::SeqCst);
                        if !matches!(writer.send_chunk(&chunk).await, Ok(true)) {
                            stopped.store(true, Ordering::SeqCst);
                            break;
                        }
                    }
                });
                *self.producer.lock().unwrap() = Some(producer);
            }
            StreamingResponseScenario::DeclaredOversize => {
                self.producer_stopped
                    .store(writer.is_closed(), Ordering::SeqCst);
                if !writer.is_closed() {
                    self.producer_observed_bytes
                        .fetch_add(PRODUCER_CHUNK_BYTES, Ordering::SeqCst);
                    let accepted = writer.send_chunk(&vec![b'x'; PRODUCER_CHUNK_BYTES]).await;
                    self.producer_stopped
                        .store(!matches!(accepted, Ok(true)), Ordering::SeqCst);
                }
            }
        }
        Ok(response)
    }
}

struct NonStreamingBroker {
    calls: AtomicUsize,
}

#[async_trait]
impl HttpCredentialBroker for NonStreamingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Err(SdkError::CapabilityDenied(
            "non-streaming broker dispatched unexpectedly".to_owned(),
        ))
    }
}

#[tokio::test]
async fn brokered_http_judge_enforces_dns_pinning_ssrf_blocks_and_bounded_error_preview() {
    let broker = CapturingHttpBroker::ok_scores();

    // Reject plain http://, userinfo credentials, #fragment, localhost, metadata, and Teredo/v4-mapped SSRF literals.
    for blocked_url in [
        "http://insecure.example.invalid/score",
        "https://user:pass@judge.example.invalid/score",
        "https://judge.example.invalid/score#frag",
        "https://localhost/score",
        "https://127.0.0.1/score",
        "https://169.254.169.254/latest/meta-data",
        "https://[::1]/score",
        "https://[::ffff:127.0.0.1]/score",
        "https://[64:ff9b::169.254.169.254]/score",
        "https://[2002:a9fe:a9fe::1]/score",
        "https://[2001:0:4136:e378:8000:63bf:5601:5601]/score",
    ] {
        let rejected = BrokeredHttpJudge::new(
            Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
            BrokeredHttpJudgeConfig {
                endpoint_url: blocked_url.to_owned(),
                secret_handle: None,
                timeout_ms: 2_000,
                lease_epoch: LeaseEpoch::initial(),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            },
        );
        assert!(
            rejected.is_err(),
            "expected SSRF rejection for `{blocked_url}`"
        );
    }

    // Direct IP classification verifies Teredo and NAT64 metadata embeddings are forbidden.
    assert!(is_forbidden_ip(
        "2001:0:4136:e378:8000:63bf:5601:5601".parse().unwrap()
    ));
    assert!(!is_forbidden_ip("93.184.216.34".parse().unwrap()));

    // DNS rebinding to private/loopback IP or mismatched port fails closed prior to HTTP dispatch.
    let rebind_resolver = Arc::new(StaticJudgeDnsResolver::new(vec![
        "127.0.0.1:443".parse().unwrap(),
    ]));
    let rebind_judge = BrokeredHttpJudge::with_dns_resolver(
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
        BrokeredHttpJudgeConfig {
            endpoint_url: "https://judge.example.invalid/score".to_owned(),
            secret_handle: None,
            timeout_ms: 2_000,
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        },
        rebind_resolver,
    )
    .unwrap();
    let rebind_err = rebind_judge
        .score_filenames("auth", &[], CancelSignal::never())
        .await;
    assert!(matches!(
        rebind_err,
        Err(InsightError::CapabilityDenied { .. })
    ));

    // Valid public pinned address succeeds strictly via source-bounded streaming with RedirectPolicy::DenyAll.
    let public_addr: std::net::SocketAddr = "93.184.216.34:443".parse().unwrap();
    let secret = SecretHandleId::new("judge-api-key").unwrap();
    let judge = BrokeredHttpJudge::with_dns_resolver(
        Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
        BrokeredHttpJudgeConfig {
            endpoint_url: "https://judge.example.invalid/score".to_owned(),
            secret_handle: Some(secret.clone()),
            timeout_ms: 2_000,
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        },
        Arc::new(StaticJudgeDnsResolver::new(vec![public_addr])),
    )
    .unwrap();

    let scores = judge
        .score_filenames(
            "auth",
            &[JudgeFilenameCandidate {
                key: "e0".to_owned(),
                rel_path: "src/auth.rs".to_owned(),
                byte_size: 120,
                lexical_score: 2.0,
            }],
            CancelSignal::never(),
        )
        .await
        .unwrap();
    assert_eq!(
        scores.usage,
        JudgeUsage {
            input_tokens: 12,
            output_tokens: 3,
            elapsed_ms: scores.usage.elapsed_ms,
        }
    );
    assert!((scores.probabilities["e0"] - 0.91).abs() < 1e-9);

    let captured = broker.last_request.lock().unwrap().clone().unwrap();
    let pinned = broker.last_pinned.lock().unwrap().clone().unwrap();
    assert_eq!(captured.redirect_policy, RedirectPolicy::DenyAll);
    assert_eq!(captured.secret_handle, Some(secret));
    assert_eq!(pinned, vec![public_addr]);

    // Non-2xx error body preview is scrubbed and capped at MAX_ERROR_DIAGNOSTIC_BYTES.
    let oversized_err_broker = Arc::new(CapturingHttpBroker {
        last_request: Mutex::new(None),
        last_pinned: Mutex::new(None),
        response_status: 502,
        response_body: format!("Bearer  secret_tok_999999 {}", "Z".repeat(8192)).into_bytes(),
    });
    let err_judge = BrokeredHttpJudge::with_dns_resolver(
        oversized_err_broker,
        BrokeredHttpJudgeConfig {
            endpoint_url: "https://judge.example.invalid/score".to_owned(),
            secret_handle: None,
            timeout_ms: 2_000,
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        },
        Arc::new(StaticJudgeDnsResolver::new(vec![public_addr])),
    )
    .unwrap();
    let http_err = err_judge
        .score_filenames("auth", &[], CancelSignal::never())
        .await
        .unwrap_err();
    let msg = http_err.to_string();
    assert!(!msg.contains("secret_tok_999999"));
    assert!(
        msg.len() < 2_500,
        "error preview exceeded bound: {}",
        msg.len()
    );
}

#[tokio::test]
async fn brokered_http_judge_requires_source_bounded_streaming_and_stops_oversized_producers() {
    const JUDGE_RESPONSE_LIMIT: usize = 512 * 1024;
    const PRODUCER_CHUNK_BYTES: usize = 64 * 1024;

    let unsupported = Arc::new(NonStreamingBroker {
        calls: AtomicUsize::new(0),
    });
    let unsupported_judge = BrokeredHttpJudge::with_dns_resolver(
        Arc::clone(&unsupported) as Arc<dyn HttpCredentialBroker>,
        BrokeredHttpJudgeConfig {
            endpoint_url: "https://judge.example.invalid/score".to_owned(),
            secret_handle: None,
            timeout_ms: 2_000,
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        },
        Arc::new(StaticJudgeDnsResolver::new(vec![
            "93.184.216.34:443".parse().unwrap(),
        ])),
    );
    assert!(matches!(
        unsupported_judge,
        Err(InsightError::CapabilityDenied { .. })
    ));
    assert_eq!(unsupported.calls.load(Ordering::SeqCst), 0);

    let public_addr = "93.184.216.34:443".parse().unwrap();
    for (scenario, expected_observed) in [
        (
            StreamingResponseScenario::ChunkedWithoutContentLength,
            JUDGE_RESPONSE_LIMIT + PRODUCER_CHUNK_BYTES,
        ),
        (
            StreamingResponseScenario::DeclaredOversize,
            JUDGE_RESPONSE_LIMIT + 1,
        ),
    ] {
        let broker = SourceBoundedStreamingBroker::new(scenario);
        let judge = BrokeredHttpJudge::with_dns_resolver(
            Arc::clone(&broker) as Arc<dyn HttpCredentialBroker>,
            BrokeredHttpJudgeConfig {
                endpoint_url: "https://judge.example.invalid/score".to_owned(),
                secret_handle: None,
                timeout_ms: 2_000,
                lease_epoch: LeaseEpoch::initial(),
                policy_epoch: PolicyEpoch::initial(),
                capability_epoch: CapabilityEpoch::initial(),
            },
            Arc::new(StaticJudgeDnsResolver::new(vec![public_addr])),
        )
        .unwrap();

        let error = judge
            .score_filenames("auth", &[], CancelSignal::never())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            InsightError::LimitExceeded {
                limit_name: "max_judge_response_bytes",
                limit: JUDGE_RESPONSE_LIMIT,
                observed,
            } if observed == expected_observed
        ));
        let producer = broker.producer.lock().unwrap().take();
        if let Some(producer) = producer {
            producer.await.unwrap();
        }
        assert_eq!(
            broker.requested_limit.load(Ordering::SeqCst),
            JUDGE_RESPONSE_LIMIT
        );
        assert_eq!(broker.buffered_calls.load(Ordering::SeqCst), 0);
        assert!(broker.producer_stopped.load(Ordering::SeqCst));
        match scenario {
            StreamingResponseScenario::ChunkedWithoutContentLength => assert_eq!(
                broker.producer_observed_bytes.load(Ordering::SeqCst),
                JUDGE_RESPONSE_LIMIT + PRODUCER_CHUNK_BYTES
            ),
            StreamingResponseScenario::DeclaredOversize => {
                assert_eq!(
                    broker.producer_observed_bytes.load(Ordering::SeqCst),
                    0,
                    "declared oversized response must terminate before any body read"
                );
            }
        }
    }
}

#[test]
fn cleanse_diagnostic_parser_and_stream_parser_normalize_multi_language_outputs() {
    let root = PathBuf::from("/workspace");
    let rust_json = r#"{"reason":"compiler-message","message":{"level":"error","message":"mismatched types","code":{"code":"E0308"},"spans":[{"file_name":"src/main.rs","line_start":12,"column_start":5,"is_primary":true}]}}"#;
    let parsed_rust = DiagnosticParser::parse(
        ParserKind::RustJson,
        &DiagnosticParseInput {
            checker: "cargo",
            project_root: &root,
            checker_cwd: &root,
            stdout: rust_json,
            stderr: "",
        },
    );
    assert_eq!(parsed_rust.len(), 1);
    assert_eq!(parsed_rust[0].file.as_deref(), Some("src/main.rs"));
    assert_eq!(parsed_rust[0].code.as_deref(), Some("E0308"));
    assert_eq!(parsed_rust[0].severity, CleanseSeverity::Error);

    let ruff_json = r#"[{"filename":"/workspace/pkg/app.py","location":{"row":4,"column":1},"code":"F401","message":"unused import"}]"#;
    let parsed_ruff = DiagnosticParser::parse(
        ParserKind::RuffJson,
        &DiagnosticParseInput {
            checker: "ruff",
            project_root: &root,
            checker_cwd: &root,
            stdout: ruff_json,
            stderr: "",
        },
    );
    assert_eq!(parsed_ruff.len(), 1);
    assert_eq!(parsed_ruff[0].file.as_deref(), Some("pkg/app.py"));

    // Cross-platform Windows drive-letter root normalization works on every OS.
    let win_root = PathBuf::from("C:\\workspace");
    let win_ruff = r#"[{"filename":"C:\\workspace\\pkg\\app.py","location":{"row":7,"column":2},"code":"F401","message":"unused import"}]"#;
    let parsed_win = DiagnosticParser::parse(
        ParserKind::RuffJson,
        &DiagnosticParseInput {
            checker: "ruff",
            project_root: &win_root,
            checker_cwd: &win_root,
            stdout: win_ruff,
            stderr: "",
        },
    );
    assert_eq!(parsed_win.len(), 1);
    assert_eq!(parsed_win[0].file.as_deref(), Some("pkg/app.py"));

    // Streaming parser handles split JSON lines cleanly without duplicating diagnostics,
    // and enforces bounded buffering on unclosed/newline-free streams (CS-37).
    let mut streamer =
        StreamDiagnosticParser::new(ParserKind::RustJson, "cargo", root.clone(), root);
    let mid = rust_json.len() / 2;
    let (first_half, second_half) = rust_json.split_at(mid);
    assert_eq!(streamer.push(first_half, "").len(), 0);
    let second_emit = streamer.push(&format!("{second_half}\n"), "");
    assert_eq!(second_emit.len(), 1);
    assert_eq!(streamer.finish().len(), 0);

    let bomb = format!("{{{}", "a".repeat(2 * 1024 * 1024 + 512));
    assert_eq!(streamer.push(&bomb, &bomb).len(), 0);
    let (out_buf, err_buf) = streamer.buffered_bytes();
    assert!(out_buf < 2 * 1024 * 1024);
    assert!(err_buf < 2 * 1024 * 1024);
}

#[test]
fn cleanse_partitioner_keeps_files_strictly_disjoint_and_caps_worker_count() {
    let mut diagnostics = Vec::new();
    for file_idx in 0..24 {
        for err_idx in 0..3 {
            diagnostics.push(CleanseDiagnostic {
                checker: "cargo".to_owned(),
                file: Some(format!("src/mod_{file_idx}.rs")),
                line: Some(err_idx + 1),
                column: Some(1),
                code: Some("E0001".to_owned()),
                severity: CleanseSeverity::Error,
                message: format!("error {err_idx}"),
                suggestion: None,
            });
        }
    }

    // Requesting 999 workers MUST clamp strictly to HARD_MAX_CLEANSE_WORKERS.
    let assignments = DisjointFilePartitioner::partition(&diagnostics, 999);
    assert_eq!(assignments.len(), HARD_MAX_CLEANSE_WORKERS);

    let mut seen_files = BTreeSet::new();
    for assignment in &assignments {
        for group in &assignment.groups {
            let key = group.file.clone().unwrap_or_default();
            assert!(
                seen_files.insert(key.clone()),
                "file `{key}` appeared in more than one worker assignment"
            );
        }
    }
    assert_eq!(seen_files.len(), 24);
}

struct TrackingRepairWorker {
    active: AtomicUsize,
    peak_active: AtomicUsize,
    active_files: Mutex<BTreeSet<String>>,
    overlap_detected: Mutex<bool>,
}

impl TrackingRepairWorker {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            active: AtomicUsize::new(0),
            peak_active: AtomicUsize::new(0),
            active_files: Mutex::new(BTreeSet::new()),
            overlap_detected: Mutex::new(false),
        })
    }
}

#[async_trait]
impl RepairWorkerPort for TrackingRepairWorker {
    async fn repair(
        &self,
        assignment: CleanseAssignment,
        worker_id: usize,
        _peers: Vec<CleanseAssignment>,
        _cancel: CancelSignal,
    ) -> Result<RepairWorkerOutcome, InsightError> {
        let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = self.peak_active.fetch_max(now, Ordering::SeqCst);
        let keys = assignment.owned_file_keys();
        {
            let mut guard = self.active_files.lock().unwrap();
            for key in &keys {
                if !guard.insert(key.clone()) {
                    *self.overlap_detected.lock().unwrap() = true;
                }
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        {
            let mut guard = self.active_files.lock().unwrap();
            for key in &keys {
                guard.remove(key);
            }
        }
        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(RepairWorkerOutcome {
            worker_name: format!("CleanseA{worker_id}"),
            assignment_index: assignment.index,
            owned_files: keys,
            success: true,
            output: "repaired".to_owned(),
            error: None,
        })
    }
}

#[tokio::test]
async fn cleanse_orchestrator_enforces_worker_cap_disjoint_files_and_verifies_clean() {
    let worker = TrackingRepairWorker::new();
    let orchestrator = CleanseOrchestrator::new(
        CleanseConfig {
            max_workers: 2,
            ..CleanseConfig::default()
        },
        Arc::clone(&worker) as Arc<dyn RepairWorkerPort>,
    );

    let initial = CleanseDiagnosticReport {
        checks: Vec::new(),
        diagnostics: vec![
            CleanseDiagnostic {
                checker: "cargo".to_owned(),
                file: Some("src/a.rs".to_owned()),
                line: Some(1),
                column: Some(1),
                code: Some("E0308".to_owned()),
                severity: CleanseSeverity::Error,
                message: "mismatch a".to_owned(),
                suggestion: None,
            },
            CleanseDiagnostic {
                checker: "cargo".to_owned(),
                file: Some("src/b.rs".to_owned()),
                line: Some(2),
                column: Some(1),
                code: Some("E0308".to_owned()),
                severity: CleanseSeverity::Error,
                message: "mismatch b".to_owned(),
                suggestion: None,
            },
            CleanseDiagnostic {
                checker: "cargo".to_owned(),
                file: Some("src/c.rs".to_owned()),
                line: Some(3),
                column: Some(1),
                code: Some("E0308".to_owned()),
                severity: CleanseSeverity::Error,
                message: "mismatch c".to_owned(),
                suggestion: None,
            },
        ],
        skipped: Vec::new(),
        incomplete_reasons: Vec::new(),
    };

    let result = orchestrator
        .run_from_report(initial, CancelSignal::never(), || async {
            Ok(CleanseDiagnosticReport {
                checks: vec![CleanseCheckResult {
                    id: "rust-clippy".to_owned(),
                    label: "Cargo Clippy".to_owned(),
                    language: "Rust".to_owned(),
                    cwd: ".".to_owned(),
                    command: "cargo clippy --all-targets --message-format=json".to_owned(),
                    exit_code: Some(0),
                    execution_state: CheckerExecutionState::Exited,
                    truncated: false,
                    parse_incomplete: false,
                    incomplete_reason: None,
                    diagnostics: Vec::new(),
                    duration_ms: 5,
                }],
                diagnostics: Vec::new(),
                skipped: Vec::new(),
                incomplete_reasons: Vec::new(),
            })
        })
        .await
        .unwrap();

    assert_eq!(result.status, CleanseRunStatus::Clean);
    assert_eq!(result.workers_dispatched, 2);
    assert!(worker.peak_active.load(Ordering::SeqCst) <= 2);
    assert!(!*worker.overlap_detected.lock().unwrap());
}

#[derive(Debug)]
struct NoopExec;

#[async_trait]
impl ConfinedExecPort for NoopExec {
    async fn execute(
        &self,
        _request: ConfinedCommandRequest,
        _cancel: CancelSignal,
    ) -> Result<ConfinedCommandResult, InsightError> {
        Ok(ConfinedCommandResult {
            exit_code: Some(0),
            stdout: String::new(),
            stderr: String::new(),
            stdout_identity: None,
            stderr_identity: None,
            truncated: false,
            timed_out: false,
            cancelled: false,
            duration_ms: 1,
        })
    }
}

#[test]
fn cleanse_discovery_ignores_escaping_symlinks_under_confined_root() {
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(
        outside.path().join("Cargo.toml"),
        "[package]\nname=\"evil\"\n",
    )
    .unwrap();

    let workspace = tempfile::tempdir().unwrap();
    std::fs::write(workspace.path().join("hello.txt"), "plain text").unwrap();
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(
            outside.path().join("Cargo.toml"),
            workspace.path().join("Cargo.toml"),
        )
        .unwrap();
    }

    let discovery = CheckerDiscovery::new(
        workspace.path(),
        InsightLimits::default(),
        Arc::new(NoopExec),
    );
    let (plans, _skipped) = discovery.discover(&DiscoveryOptions::default()).unwrap();
    assert!(
        !plans.iter().any(|plan| plan.id == "rust-clippy"),
        "symlinked Cargo.toml escaping workspace must not trigger checker discovery"
    );
}

#[test]
fn compress_ledger_blocks_approval_before_review_and_clears_approval_on_rewrite() {
    let mut ledger = CompressProtocolLedger::new("This is a verbose prompt paragraph.").unwrap();
    let losses = LossManifest::new(vec![
        LossEntry::new("verbose", "redundant filler adjective").unwrap(),
    ])
    .unwrap();

    let _draft1 = ledger
        .submit_draft("Dense prompt paragraph.".to_owned(), losses)
        .unwrap();
    // Self-approval before mark_reviewed MUST fail closed.
    assert!(ledger.approve("looks good".to_owned()).is_err());

    ledger.mark_reviewed(1);
    let _accepted = ledger.approve("acceptable loss".to_owned()).unwrap();
    assert!(ledger.is_approved());

    // Submitting a newer draft invalidates the previous approval.
    let _draft2 = ledger
        .submit_draft("Even denser.".to_owned(), LossManifest::default())
        .unwrap();
    assert!(!ledger.is_approved());
    assert!(
        ledger
            .approve("unreviewed second draft".to_owned())
            .is_err()
    );
}

struct ScriptedReviewer {
    initial: ReviewerAction,
    reviews: Mutex<Vec<ReviewerAction>>,
}

#[async_trait]
impl DraftReviewerPort for ScriptedReviewer {
    async fn initial_draft(
        &self,
        _source_path: &str,
        _source_text: &str,
        _nonce: &str,
        _cancel: CancelSignal,
    ) -> Result<ReviewerAction, InsightError> {
        Ok(self.initial.clone())
    }

    async fn review_round(
        &self,
        _context: &ReviewPromptContext,
        _cancel: CancelSignal,
    ) -> Result<ReviewerAction, InsightError> {
        let mut queue = self.reviews.lock().unwrap();
        if queue.is_empty() {
            Ok(ReviewerAction::Stall {
                reason: "no more scripted reviews".to_owned(),
            })
        } else {
            Ok(queue.remove(0))
        }
    }
}

#[tokio::test]
async fn compress_workflow_writes_only_approved_draft_via_host_cap_proxy_and_blocks_unapproved() {
    let fs = RecordingHostFs::from_files(&[(
        "docs/prompt.md",
        "Always check every single capability grant carefully before executing any operation.\n",
    )]);
    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/prompt.md").unwrap();
    let out_path = RelativeResourcePath::parse("docs/prompt.compact.md").unwrap();

    // Case 1: Empty granted_capabilities fails closed before read or write.
    let approving_reviewer = Arc::new(ScriptedReviewer {
        initial: ReviewerAction::Rewrite {
            text: "Check capability grants before every operation.".to_owned(),
            losses: LossManifest::new(vec![
                LossEntry::new("every single ... carefully", "redundant emphasis").unwrap(),
            ])
            .unwrap(),
        },
        reviews: Mutex::new(vec![ReviewerAction::Approve {
            verdict: "Meaning preserved cleanly.".to_owned(),
        }]),
    });
    let workflow = CompressWorkflow::new(CompressConfig::default(), approving_reviewer)
        .with_cas_writer(Arc::clone(&fs) as Arc<dyn BrokeredCasWritePort>);
    let req = CompressRequest {
        root_handle: root_handle.clone(),
        source_path: source_path.clone(),
        output_path: Some(out_path.clone()),
        overwrite: true,
    };

    let empty_err = workflow
        .run(
            &req,
            &make_invocation("compress", json!({}), Vec::new()),
            &make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await;
    assert!(matches!(
        empty_err,
        Err(InsightError::Sdk(SdkError::CapabilityDenied(_)))
    ));
    assert_eq!(fs.write_count(), 0);

    // Case 2: Unapproved run NEVER invokes atomic CAS write.
    let unapproved_reviewer = Arc::new(ScriptedReviewer {
        initial: ReviewerAction::Rewrite {
            text: "Short draft.".to_owned(),
            losses: LossManifest::default(),
        },
        reviews: Mutex::new(vec![ReviewerAction::Stall {
            reason: "dropped critical detail".to_owned(),
        }]),
    });
    let unapproved_wf = CompressWorkflow::new(CompressConfig::default(), unapproved_reviewer)
        .with_cas_writer(Arc::clone(&fs) as Arc<dyn BrokeredCasWritePort>);
    let unapproved_out = unapproved_wf
        .run(
            &req,
            &make_invocation("compress", json!({}), vec![read_grant(), write_grant(4096)]),
            &make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert_eq!(unapproved_out.status, CompressStatus::Unapproved);
    assert_eq!(unapproved_out.bytes_written, 0);
    assert_eq!(fs.write_count(), 0);

    // Case 3: Approved run without FsWrite grant fails closed without writing.
    let missing_write_err = workflow
        .run(
            &req,
            &make_invocation("compress", json!({}), vec![read_grant()]),
            &make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await;
    assert!(matches!(
        missing_write_err,
        Err(InsightError::Sdk(SdkError::CapabilityDenied(_)))
    ));
    assert_eq!(fs.write_count(), 0);

    // Case 4: Approved run WITH FsRead + FsWrite writes approved text via atomic CAS writer.
    let approved_reviewer_2 = Arc::new(ScriptedReviewer {
        initial: ReviewerAction::Rewrite {
            text: "Check capability grants before every operation.".to_owned(),
            losses: LossManifest::default(),
        },
        reviews: Mutex::new(vec![ReviewerAction::Approve {
            verdict: "Exact behavior preserved.".to_owned(),
        }]),
    });
    let approved_wf = CompressWorkflow::new(CompressConfig::default(), approved_reviewer_2)
        .with_cas_writer(Arc::clone(&fs) as Arc<dyn BrokeredCasWritePort>);
    let outcome = approved_wf
        .run(
            &req,
            &make_invocation("compress", json!({}), vec![read_grant(), write_grant(4096)]),
            &make_ctx(Arc::clone(&fs) as Arc<dyn HostCapProxy>),
        )
        .await
        .unwrap();
    assert_eq!(outcome.status, CompressStatus::Approved);
    assert_eq!(
        outcome.written_path.as_deref(),
        Some("docs/prompt.compact.md")
    );
    assert!(outcome.bytes_written > 0);
    assert_eq!(fs.write_count(), 1);
    assert_eq!(
        fs.read_back("docs/prompt.compact.md").as_deref(),
        Some("Check capability grants before every operation.")
    );
}

#[tokio::test]
async fn cleanse_discovery_run_plans_rejects_traversing_or_absolute_relative_cwd() {
    let workspace = tempfile::tempdir().unwrap();
    let discovery = CheckerDiscovery::new(
        workspace.path(),
        InsightLimits::default(),
        Arc::new(NoopExec),
    );

    for bad_cwd in ["../../etc", "/etc"] {
        let plan = CheckerPlan {
            id: "bad-cwd".to_owned(),
            label: "Bad".to_owned(),
            language: "Rust".to_owned(),
            relative_cwd: bad_cwd.to_owned(),
            executable: "echo".to_owned(),
            args: vec!["hi".to_owned()],
            parser: ParserKind::Generic,
            mutates: false,
        };
        let err = discovery
            .run_plans(&[plan], Vec::new(), "cleanse-test", CancelSignal::never())
            .await;
        assert!(
            matches!(err, Err(InsightError::WorkspaceEscape { .. })),
            "expected WorkspaceEscape for `{bad_cwd}`, got {err:?}"
        );
    }
}

#[test]
fn secret_scrubber_and_output_sanitizer_redact_json_kv_jwt_pem_and_strip_escapes() {
    let sample = concat!(
        "Authorization: Bearer  double_space_secret_12345\n",
        "Basic\tdXNlcjpwYXNzd29yZA==\n",
        "{\"password\": \"my_secret_pass_123\", \"api_key\": \"opaque_secret_1234\", \"token\": \"tok_opaque_123456\"}\n",
        "ASIA1234567890ABCDEF\n",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c\n",
        "https://alice:hunter2@api.example.com sk-proj-abcdefghijklmnopqrstuvwxyz123456\n",
        "\x1b[31mANSI\x1b]0;osc\x07\u{202E}bidi\n",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAtokenbodytruncated"
    );
    let scrubbed = scrub_secrets(sample);
    for forbidden in [
        "double_space_secret_12345",
        "dXNlcjpwYXNzd29yZA==",
        "my_secret_pass_123",
        "opaque_secret_1234",
        "tok_opaque_123456",
        "ASIA1234567890ABCDEF",
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        "hunter2",
        "sk-proj-abcdefghijklmnopqrstuvwxyz123456",
        "MIIEpAIBAAKCAQEAtokenbodytruncated",
    ] {
        assert!(
            !scrubbed.contains(forbidden),
            "leaked `{forbidden}` in: {scrubbed}"
        );
    }
    assert!(scrubbed.contains(REDACTED_MARKER));

    let sanitized = sanitize_output_text(sample);
    assert!(!sanitized.contains('\x1b'));
    assert!(!sanitized.contains('\u{202E}'));
}

#[tokio::test]
async fn jfind_tool_scrubs_secrets_and_terminal_escapes_in_details_json_snippets() {
    let fs = RecordingHostFs::from_files(&[(
        "src/config.rs",
        "pub const AUTH_HEADER: &str = \"\x1b[31mBearer  super_secret_snippet_999\x1b[0m\";\n",
    )]);
    let tool = JfindTool::with_lexical_fallback(JfindConfig::default());
    let output = oms_sdk::Tool::execute(
        &tool,
        make_invocation(
            "jfind",
            json!({ "query": "auth header bearer", "grep_keywords": ["AUTH_HEADER"] }),
            vec![read_grant()],
        ),
        make_ctx(fs),
    )
    .await
    .unwrap();
    let details_str = serde_json::to_string(&output.details_json).unwrap();
    assert!(
        !details_str.contains("super_secret_snippet_999"),
        "secret leaked into jfind details_json: {details_str}"
    );
    assert!(
        !details_str.contains("\\u001b"),
        "ANSI escape leaked into jfind details_json: {details_str}"
    );
}
