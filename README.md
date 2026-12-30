# `oms-tool-insight`

Confined codebase insight 11-tool suite, semantic judge-guided `jfind` search, parallel project diagnostics repair (`cleanse`), and multi-round prose compression (`compress`) for OMS.

## Subsystems

- **`insight`**: `InsightPack` hosting all 11 `oms_sdk::Tool` implementations (`slice`, `impact`, `verify`, `context`, `contract`, `probe`, `digest`, `survey`, `changes`, `bench`, `environment`) and the integrity-checked `EvidenceLedger`.
- **`jfind`**: `JfindTool` (`oms_sdk::Tool`), `LexicalPriorRanker`, `PassageJudgePort` (with offline lexical fallback and brokered HTTP judge support), and `JfindResult`.
- **`cleanse`**: `CleanseOrchestrator`, `CheckerDiscovery`, `DiagnosticParser` (with incremental streaming support), `DisjointFilePartitioner`, and `RepairWorkerPort`.
- **`compress`**: `CompressWorkflow`, `CompressRound`, `LossManifest`, and `DraftReviewerPort`.
- **RPC Server**: `build_rpc_server` and standalone `oms-tool-insight` stdio Protobuf RPC binary.

## Security Model

- `#![forbid(unsafe_code)]` across library and binary crates.
- `trust_class = "confined_native"` with fail-closed capability validation (`SdkError::CapabilityDenied` whenever `granted_capabilities` is empty or lacks a matching scoped grant).
- Read-only tools hold only `FsRead` via `oms_sdk::HostCapProxy` and `oms_platform_fs_safe::ConfinedRoot` without following escaping symlinks.
- Command-executing surfaces (`verify`, `probe`, `bench`, `environment`, `cleanse`) execute strictly under `oms-confinement` (`SchedulingClass::Exec`, `allow_network = false`, clean allowlisted environment, disposable temp directories).
- `compress` persists output exclusively for explicitly reviewed and approved drafts through `HostCapProxy::fs_write`.
- Hard resource caps (`max_files`, `max_file_bytes`, passage budgets, cleanse worker concurrency, output bytes) and secret redaction across diagnostics and evidence records.

## Verification

```bash
taplo fmt --check
cargo +nightly-2026-11-22 fmt --all -- --check
cargo clippy --workspace --all-targets -- --deny warnings
cargo clippy --workspace --all-targets --all-features -- --deny warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --all-features
```
