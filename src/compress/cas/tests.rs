//! Verify->rename barrier, cross-instance lock, OS `flock`, and fail-closed overwrite regression
//! tests for [`ConfinedRootCasWriter`].

use std::{
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
};
use oms_sdk::{EpochSnapshot, HostCapProxy, HostFsWriteRequest, SdkError};

use super::{
    BrokeredCasWritePort, BrokeredCasWriteRequest, ConfinedCasRootConfig, ConfinedRootCasWriter,
    ContentCasPrecondition, DestinationCasPrecondition, SourceCasPrecondition,
};
use crate::{caps::DEFAULT_ROOT_HANDLE, error::InsightError, workspace_fs::sha256_hex};

fn initial_epochs() -> EpochSnapshot {
    EpochSnapshot {
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    }
}

fn make_must_not_exist_request(
    root_handle: &ResourceHandleId,
    source_path: &RelativeResourcePath,
    dest_path: &RelativeResourcePath,
    source_bytes: &[u8],
    content: &[u8],
) -> BrokeredCasWriteRequest {
    BrokeredCasWriteRequest {
        root_handle: root_handle.clone(),
        relative_path: dest_path.clone(),
        content: content.to_vec(),
        create_parents: false,
        overwrite: false,
        precondition: ContentCasPrecondition {
            source: SourceCasPrecondition {
                source_path: source_path.clone(),
                expected_sha256: sha256_hex(source_bytes),
                expected_bytes: u64::try_from(source_bytes.len()).unwrap(),
            },
            destination: DestinationCasPrecondition::MustNotExist,
        },
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn external_writer_creating_destination_at_verify_rename_barrier_is_never_overwritten() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let initial_source = b"Original source content for atomic create-new test.";
    let spec_disk = workspace.path().join("docs/spec.md");
    let out_disk = workspace.path().join("docs/out.md");
    std::fs::write(&spec_disk, initial_source).unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/spec.md").unwrap();
    let dest_path = RelativeResourcePath::parse("docs/out.md").unwrap();

    let writer = Arc::new(
        ConfinedRootCasWriter::open_single(
            root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path()),
        )
        .unwrap()
        .with_expected_epochs(initial_epochs()),
    );

    let entered_gap = Arc::new(Barrier::new(2));
    let release_gap = Arc::new(Barrier::new(2));
    let entered_clone = Arc::clone(&entered_gap);
    let release_clone = Arc::clone(&release_gap);
    writer.set_before_publish_hook(
        &root_handle,
        Some(Arc::new(move || {
            let _wait_enter = entered_clone.wait();
            let _wait_release = release_clone.wait();
        })),
    );

    let writer_task = Arc::clone(&writer);
    // Even with `overwrite: true` on the request (as emitted by CompressWorkflow when a target
    // did not exist prior to review), MustNotExist MUST publish strictly with `overwrite = false`
    // so an external writer creating the file in the verify->rename gap is never overwritten.
    let mut req = make_must_not_exist_request(
        &root_handle,
        &source_path,
        &dest_path,
        initial_source,
        b"compressed-output",
    );
    req.overwrite = true;
    let handle = tokio::spawn(async move { writer_task.fs_write_cas(req).await });

    // Wait until `fs_write_cas` has verified source + destination absence and paused immediately
    // before `write_file_atomic` (the exact verify->rename gap).
    let _wait_enter = entered_gap.wait();

    // External editor / process (ignoring all locks) creates `docs/out.md` right inside the gap.
    let external_content = "EXTERNAL EDITOR FILE CREATED IN VERIFY-RENAME GAP";
    std::fs::write(&out_disk, external_content).unwrap();

    let _wait_release = release_gap.wait();

    let result = handle.await.unwrap();
    assert!(
        matches!(result, Err(SdkError::FenceConflict(_))),
        "expected FenceConflict when external writer created dest in verify->rename gap, got {result:?}"
    );
    assert_eq!(
        std::fs::read_to_string(&out_disk).unwrap(),
        external_content
    );
    assert_eq!(std::fs::read(&spec_disk).unwrap(), initial_source);
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn external_symlink_planted_at_verify_rename_barrier_never_overwrites_outside_target() {
    let workspace = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let initial_source = b"Source content for symlink barrier test.";
    std::fs::write(workspace.path().join("docs/spec.md"), initial_source).unwrap();
    let outside_target = outside.path().join("secret.txt");
    std::fs::write(&outside_target, "DO NOT OVERWRITE OUTSIDE TARGET").unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/spec.md").unwrap();
    let dest_path = RelativeResourcePath::parse("docs/escape.md").unwrap();

    let writer = Arc::new(
        ConfinedRootCasWriter::open_single(
            root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path()),
        )
        .unwrap(),
    );

    let entered_gap = Arc::new(Barrier::new(2));
    let release_gap = Arc::new(Barrier::new(2));
    let entered_clone = Arc::clone(&entered_gap);
    let release_clone = Arc::clone(&release_gap);
    writer.set_before_publish_hook(
        &root_handle,
        Some(Arc::new(move || {
            let _wait_enter = entered_clone.wait();
            let _wait_release = release_clone.wait();
        })),
    );

    let writer_task = Arc::clone(&writer);
    let req = make_must_not_exist_request(
        &root_handle,
        &source_path,
        &dest_path,
        initial_source,
        b"hijacked-bytes",
    );
    let handle = tokio::spawn(async move { writer_task.fs_write_cas(req).await });

    let _wait_enter = entered_gap.wait();
    std::os::unix::fs::symlink(&outside_target, workspace.path().join("docs/escape.md")).unwrap();
    let _wait_release = release_gap.wait();

    let result = handle.await.unwrap();
    assert!(
        matches!(
            result,
            Err(SdkError::CapabilityDenied(_) | SdkError::FenceConflict(_))
        ),
        "expected symlink refusal or FenceConflict, got {result:?}"
    );
    assert_eq!(
        std::fs::read_to_string(&outside_target).unwrap(),
        "DO NOT OVERWRITE OUTSIDE TARGET"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn second_writer_instance_cannot_slip_into_verify_rename_gap_and_loses_with_fence_conflict() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let initial_source = b"Source document shared across independent writer instances.";
    std::fs::write(workspace.path().join("docs/spec.md"), initial_source).unwrap();
    let out_disk = workspace.path().join("docs/out.md");

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/spec.md").unwrap();
    let dest_path = RelativeResourcePath::parse("docs/out.md").unwrap();

    // Open two completely independent ConfinedRootCasWriter instances pointing at the same
    // directory (using a non-normalized alias path for the second instance).
    let writer_one = Arc::new(
        ConfinedRootCasWriter::open_single(
            root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path()),
        )
        .unwrap(),
    );
    let writer_two = Arc::new(
        ConfinedRootCasWriter::open_single(
            root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path().join(".")),
        )
        .unwrap(),
    );

    let entered_gap = Arc::new(Barrier::new(2));
    let release_gap = Arc::new(Barrier::new(2));
    let entered_clone = Arc::clone(&entered_gap);
    let release_clone = Arc::clone(&release_gap);
    writer_one.set_before_publish_hook(
        &root_handle,
        Some(Arc::new(move || {
            let _wait_enter = entered_clone.wait();
            let _wait_release = release_clone.wait();
        })),
    );

    let req_one = make_must_not_exist_request(
        &root_handle,
        &source_path,
        &dest_path,
        initial_source,
        b"writer-one-payload",
    );
    let req_two = make_must_not_exist_request(
        &root_handle,
        &source_path,
        &dest_path,
        initial_source,
        b"writer-two-payload",
    );

    let task_one = tokio::spawn({
        let writer_ref = Arc::clone(&writer_one);
        async move { writer_ref.fs_write_cas(req_one).await }
    });

    // Wait until `writer_one` has verified preconditions and paused immediately before rename.
    let _wait_enter = entered_gap.wait();

    // Launch `writer_two` while `writer_one` is paused in the verify->rename gap.
    let second_finished = Arc::new(AtomicBool::new(false));
    let task_two = tokio::spawn({
        let writer_ref = Arc::clone(&writer_two);
        let done_flag = Arc::clone(&second_finished);
        async move {
            let outcome = writer_ref.fs_write_cas(req_two).await;
            done_flag.store(true, Ordering::SeqCst);
            outcome
        }
    });

    // Cross-instance root lock must block `writer_two` while `writer_one` is in the critical section.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !second_finished.load(Ordering::SeqCst),
        "independent second ConfinedRootCasWriter must be serialized across verify->rename gap"
    );

    let _wait_release = release_gap.wait();

    let outcome_one = task_one.await.unwrap();
    let outcome_two = task_two.await.unwrap();
    assert!(
        outcome_one.is_ok(),
        "writer_one should succeed: {outcome_one:?}"
    );
    assert!(
        matches!(outcome_two, Err(SdkError::FenceConflict(_))),
        "writer_two should fail with FenceConflict, got {outcome_two:?}"
    );
    assert_eq!(
        std::fs::read_to_string(&out_disk).unwrap(),
        "writer-one-payload"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn second_writer_instance_source_write_is_serialized_across_verify_rename_barrier() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let initial_source = b"Initial source bytes.";
    let spec_disk = workspace.path().join("docs/spec.md");
    let out_disk = workspace.path().join("docs/out.md");
    std::fs::write(&spec_disk, initial_source).unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let alt_root_handle = ResourceHandleId::new("workspace-secondary").unwrap();
    let source_path = RelativeResourcePath::parse("docs/spec.md").unwrap();
    let dest_path = RelativeResourcePath::parse("docs/out.md").unwrap();

    let writer_one = Arc::new(
        ConfinedRootCasWriter::open_single(
            root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path()),
        )
        .unwrap(),
    );
    // Second independent writer using a different ResourceHandleId pointing at the same root.
    let writer_two = Arc::new(
        ConfinedRootCasWriter::open_single(
            alt_root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path()),
        )
        .unwrap(),
    );

    let entered_gap = Arc::new(Barrier::new(2));
    let release_gap = Arc::new(Barrier::new(2));
    let entered_clone = Arc::clone(&entered_gap);
    let release_clone = Arc::clone(&release_gap);
    writer_one.set_before_publish_hook(
        &root_handle,
        Some(Arc::new(move || {
            let _wait_enter = entered_clone.wait();
            let _wait_release = release_clone.wait();
        })),
    );

    let cas_req = make_must_not_exist_request(
        &root_handle,
        &source_path,
        &dest_path,
        initial_source,
        b"compressed-v1",
    );
    let task_one = tokio::spawn({
        let writer_ref = Arc::clone(&writer_one);
        async move { writer_ref.fs_write_cas(cas_req).await }
    });

    let _wait_enter = entered_gap.wait();

    let source_write_done = Arc::new(AtomicBool::new(false));
    let task_two = tokio::spawn({
        let writer_ref = Arc::clone(&writer_two);
        let done_flag = Arc::clone(&source_write_done);
        let root_clone = alt_root_handle;
        let src_clone = source_path.clone();
        async move {
            let outcome = writer_ref
                .fs_write(HostFsWriteRequest {
                    root_handle: root_clone,
                    relative_path: src_clone,
                    content: b"updated-source-v2".to_vec(),
                    create_parents: false,
                    overwrite: true,
                    lease_epoch: LeaseEpoch::initial(),
                    policy_epoch: PolicyEpoch::initial(),
                    capability_epoch: CapabilityEpoch::initial(),
                })
                .await;
            done_flag.store(true, Ordering::SeqCst);
            outcome
        }
    });

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !source_write_done.load(Ordering::SeqCst),
        "second ConfinedRootCasWriter fs_write must wait until first writer finishes publication"
    );

    let _wait_release = release_gap.wait();

    assert!(task_one.await.unwrap().is_ok());
    assert!(task_two.await.unwrap().is_ok());
    assert_eq!(std::fs::read_to_string(&out_disk).unwrap(), "compressed-v1");
    assert_eq!(
        std::fs::read_to_string(&spec_disk).unwrap(),
        "updated-source-v2"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cross_process_os_flock_on_root_directory_serializes_confined_cas_writer() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let initial_source = b"Source bytes guarded by OS flock.";
    std::fs::write(workspace.path().join("docs/spec.md"), initial_source).unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/spec.md").unwrap();
    let dest_path = RelativeResourcePath::parse("docs/out.md").unwrap();

    let writer = Arc::new(
        ConfinedRootCasWriter::open_single(
            root_handle.clone(),
            &ConfinedCasRootConfig::writable(workspace.path()),
        )
        .unwrap(),
    );

    // Independent OS open file description simulating another OS process holding the root flock.
    let external_dir_handle = std::fs::File::open(workspace.path()).unwrap();
    external_dir_handle.lock().unwrap();

    let finished = Arc::new(AtomicBool::new(false));
    let task = tokio::spawn({
        let writer_ref = Arc::clone(&writer);
        let done_flag = Arc::clone(&finished);
        let req = make_must_not_exist_request(
            &root_handle,
            &source_path,
            &dest_path,
            initial_source,
            b"after-flock-release",
        );
        async move {
            let outcome = writer_ref.fs_write_cas(req).await;
            done_flag.store(true, Ordering::SeqCst);
            outcome
        }
    });

    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(
        !finished.load(Ordering::SeqCst),
        "ConfinedRootCasWriter must wait on OS-level flock held by an external process/descriptor"
    );

    external_dir_handle.unlock().unwrap();

    let result = task.await.unwrap();
    assert!(
        result.is_ok(),
        "expected Ok after flock release: {result:?}"
    );
    assert_eq!(
        std::fs::read_to_string(workspace.path().join("docs/out.md")).unwrap(),
        "after-flock-release"
    );
}

#[tokio::test]
async fn raw_local_confined_writer_fails_closed_on_existing_file_cas_overwrites() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let initial_source = b"Original source that must never be blindly replaced.";
    let initial_dest = b"Existing destination that must never be blindly replaced.";
    let spec_disk = workspace.path().join("docs/spec.md");
    let out_disk = workspace.path().join("docs/out.md");
    std::fs::write(&spec_disk, initial_source).unwrap();
    std::fs::write(&out_disk, initial_dest).unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/spec.md").unwrap();
    let dest_path = RelativeResourcePath::parse("docs/out.md").unwrap();

    let writer = ConfinedRootCasWriter::open_single(
        root_handle.clone(),
        &ConfinedCasRootConfig::writable(workspace.path()),
    )
    .unwrap()
    .with_expected_epochs(initial_epochs());

    assert!(!writer.supports_atomic_replace());

    // 1. SameAsSource fails closed with CapabilityDenied without mutating disk.
    let same_err = writer
        .fs_write_cas(BrokeredCasWriteRequest {
            root_handle: root_handle.clone(),
            relative_path: source_path.clone(),
            content: b"attempted-inplace-overwrite".to_vec(),
            create_parents: false,
            overwrite: true,
            precondition: ContentCasPrecondition {
                source: SourceCasPrecondition {
                    source_path: source_path.clone(),
                    expected_sha256: sha256_hex(initial_source),
                    expected_bytes: u64::try_from(initial_source.len()).unwrap(),
                },
                destination: DestinationCasPrecondition::SameAsSource,
            },
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        })
        .await;
    assert!(matches!(same_err, Err(SdkError::CapabilityDenied(_))));
    assert_eq!(std::fs::read(&spec_disk).unwrap(), initial_source);

    // 2. MustMatchDigest fails closed with CapabilityDenied without mutating disk.
    let match_err = writer
        .fs_write_cas(BrokeredCasWriteRequest {
            root_handle: root_handle.clone(),
            relative_path: dest_path.clone(),
            content: b"attempted-dest-overwrite".to_vec(),
            create_parents: false,
            overwrite: true,
            precondition: ContentCasPrecondition {
                source: SourceCasPrecondition {
                    source_path: source_path.clone(),
                    expected_sha256: sha256_hex(initial_source),
                    expected_bytes: u64::try_from(initial_source.len()).unwrap(),
                },
                destination: DestinationCasPrecondition::MustMatchDigest {
                    expected_sha256: sha256_hex(initial_dest),
                    expected_bytes: u64::try_from(initial_dest.len()).unwrap(),
                },
            },
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        })
        .await;
    assert!(matches!(match_err, Err(SdkError::CapabilityDenied(_))));
    assert_eq!(std::fs::read(&out_disk).unwrap(), initial_dest);

    // 3. MustNotExist targeting source_path itself is rejected as InvalidArgument.
    let same_path_err = writer
        .fs_write_cas(make_must_not_exist_request(
            &root_handle,
            &source_path,
            &source_path,
            initial_source,
            b"invalid",
        ))
        .await;
    assert!(matches!(same_path_err, Err(SdkError::InvalidArgument(_))));
    assert_eq!(std::fs::read(&spec_disk).unwrap(), initial_source);
}

#[test]
fn open_single_rejects_non_directory_file_fail_closed() {
    let workspace = tempfile::tempdir().unwrap();
    let regular_file = workspace.path().join("not_a_dir.txt");
    std::fs::write(&regular_file, b"plain file").unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let err = ConfinedRootCasWriter::open_single(
        root_handle,
        &ConfinedCasRootConfig::writable(&regular_file),
    );
    assert!(
        matches!(err, Err(InsightError::InvalidArgument { .. })),
        "expected InvalidArgument for regular-file root, got {err:?}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn open_single_rejects_symlink_root_and_fifo_root_without_blocking() {
    let parent = tempfile::tempdir().unwrap();
    let real_dir = parent.path().join("real_workspace");
    std::fs::create_dir_all(&real_dir).unwrap();

    let symlink_to_dir = parent.path().join("link_workspace");
    std::os::unix::fs::symlink(&real_dir, &symlink_to_dir).unwrap();

    let dangling_symlink = parent.path().join("dangling_workspace");
    std::os::unix::fs::symlink(parent.path().join("does_not_exist"), &dangling_symlink).unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();

    let dir_link_err = ConfinedRootCasWriter::open_single(
        root_handle.clone(),
        &ConfinedCasRootConfig::writable(&symlink_to_dir),
    );
    assert!(
        matches!(dir_link_err, Err(InsightError::WorkspaceEscape { .. })),
        "expected WorkspaceEscape for symlink-to-dir root, got {dir_link_err:?}"
    );

    let dangling_err = ConfinedRootCasWriter::open_single(
        root_handle.clone(),
        &ConfinedCasRootConfig::writable(&dangling_symlink),
    );
    assert!(
        matches!(dangling_err, Err(InsightError::WorkspaceEscape { .. })),
        "expected WorkspaceEscape for dangling symlink root, got {dangling_err:?}"
    );

    // FIFO and symlink-to-FIFO roots MUST fail immediately via O_DIRECTORY | O_NOFOLLOW |
    // O_NONBLOCK without ever blocking open(2).
    let fifo_path = parent.path().join("blocking_fifo");
    let mkfifo_status = std::process::Command::new("mkfifo")
        .arg(&fifo_path)
        .status();
    if mkfifo_status.is_ok_and(|status| status.success()) {
        let symlink_to_fifo = parent.path().join("link_to_fifo");
        std::os::unix::fs::symlink(&fifo_path, &symlink_to_fifo).unwrap();

        let fifo_handle = root_handle.clone();
        let fifo_path_clone = fifo_path.clone();
        let fifo_res = tokio::time::timeout(
            Duration::from_secs(2),
            tokio::task::spawn_blocking(move || {
                ConfinedRootCasWriter::open_single(
                    fifo_handle,
                    &ConfinedCasRootConfig::writable(&fifo_path_clone),
                )
            }),
        )
        .await
        .expect("opening FIFO root must never block")
        .unwrap();
        assert!(
            matches!(fifo_res, Err(InsightError::InvalidArgument { .. })),
            "expected InvalidArgument for FIFO root, got {fifo_res:?}"
        );

        let link_fifo_res = tokio::time::timeout(
            Duration::from_secs(2),
            tokio::task::spawn_blocking(move || {
                ConfinedRootCasWriter::open_single(
                    root_handle,
                    &ConfinedCasRootConfig::writable(&symlink_to_fifo),
                )
            }),
        )
        .await
        .expect("opening symlink-to-FIFO root must never block")
        .unwrap();
        assert!(
            matches!(link_fifo_res, Err(InsightError::WorkspaceEscape { .. })),
            "expected WorkspaceEscape for symlink-to-FIFO root, got {link_fifo_res:?}"
        );
    }
}
