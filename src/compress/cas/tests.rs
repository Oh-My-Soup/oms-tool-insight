//! Fail-closed CAS capability and deterministic cross-instance/root-lock regression tests.

#[cfg(target_os = "linux")]
use std::{
    io::{BufRead as _, BufReader},
    process::Stdio,
};
#[cfg(unix)]
use std::{process::Command, time::Duration};
use std::{
    sync::{Arc, Barrier, mpsc},
    thread,
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, PolicyEpoch, RelativeResourcePath, ResourceHandleId,
};
use oms_sdk::{EpochSnapshot, SdkError};

use super::{
    BrokeredCasWritePort, BrokeredCasWriteRequest, CasPublicationCapability, ConfinedCasRootConfig,
    ConfinedRootCasWriter, ContentCasPrecondition, DestinationCasPrecondition,
    SourceCasPrecondition,
};
use crate::{caps::DEFAULT_ROOT_HANDLE, error::InsightError, workspace_fs::sha256_hex};

fn initial_epochs() -> EpochSnapshot {
    EpochSnapshot {
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    }
}

fn request(
    root_handle: &ResourceHandleId,
    source_path: &RelativeResourcePath,
    destination_path: &RelativeResourcePath,
    source: &[u8],
    destination: DestinationCasPrecondition,
) -> BrokeredCasWriteRequest {
    BrokeredCasWriteRequest {
        root_handle: root_handle.clone(),
        relative_path: destination_path.clone(),
        content: b"approved-output-must-not-publish".to_vec(),
        create_parents: false,
        overwrite: false,
        precondition: ContentCasPrecondition {
            source: SourceCasPrecondition {
                source_path: source_path.clone(),
                expected_sha256: sha256_hex(source),
                expected_bytes: u64::try_from(source.len()).unwrap(),
            },
            destination,
        },
        lease_epoch: LeaseEpoch::initial(),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    }
}

fn writer(root: &std::path::Path, root_handle: &ResourceHandleId) -> ConfinedRootCasWriter {
    ConfinedRootCasWriter::open_single(root_handle.clone(), &ConfinedCasRootConfig::writable(root))
        .unwrap()
        .with_expected_epochs(initial_epochs())
}

#[tokio::test]
async fn raw_local_writer_advertises_no_atomic_cas_and_fails_closed_without_mutation() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let source = b"externally mutable source";
    let destination = b"externally mutable destination";
    let source_disk = workspace.path().join("docs/source.md");
    let destination_disk = workspace.path().join("docs/existing.md");
    let fresh_disk = workspace.path().join("docs/fresh.md");
    std::fs::write(&source_disk, source).unwrap();
    std::fs::write(&destination_disk, destination).unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/source.md").unwrap();
    let destination_path = RelativeResourcePath::parse("docs/existing.md").unwrap();
    let fresh_path = RelativeResourcePath::parse("docs/fresh.md").unwrap();
    let writer = writer(workspace.path(), &root_handle);

    assert!(!writer.supports_cas_capability(CasPublicationCapability::SourceConditionedCreate));
    assert!(!writer.supports_cas_capability(CasPublicationCapability::ContentConditionedReplace));

    let create = writer
        .fs_write_cas(request(
            &root_handle,
            &source_path,
            &fresh_path,
            source,
            DestinationCasPrecondition::MustNotExist,
        ))
        .await;
    assert!(matches!(create, Err(SdkError::CapabilityDenied(_))));
    assert!(!fresh_disk.exists());

    let mut inplace = request(
        &root_handle,
        &source_path,
        &source_path,
        source,
        DestinationCasPrecondition::SameAsSource,
    );
    inplace.overwrite = true;
    assert!(matches!(
        writer.fs_write_cas(inplace).await,
        Err(SdkError::CapabilityDenied(_))
    ));

    let mut replacement = request(
        &root_handle,
        &source_path,
        &destination_path,
        source,
        DestinationCasPrecondition::MustMatchDigest {
            expected_sha256: sha256_hex(destination),
            expected_bytes: u64::try_from(destination.len()).unwrap(),
        },
    );
    replacement.overwrite = true;
    assert!(matches!(
        writer.fs_write_cas(replacement).await,
        Err(SdkError::CapabilityDenied(_))
    ));

    let same_path_create = request(
        &root_handle,
        &source_path,
        &source_path,
        source,
        DestinationCasPrecondition::MustNotExist,
    );
    assert!(matches!(
        writer.fs_write_cas(same_path_create).await,
        Err(SdkError::InvalidArgument(_))
    ));
    assert_eq!(std::fs::read(source_disk).unwrap(), source);
    assert_eq!(std::fs::read(destination_disk).unwrap(), destination);
}

#[tokio::test]
async fn stale_epoch_precedes_fail_closed_capability_result() {
    let workspace = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(workspace.path().join("docs")).unwrap();
    let source = b"source";
    std::fs::write(workspace.path().join("docs/source.md"), source).unwrap();

    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let source_path = RelativeResourcePath::parse("docs/source.md").unwrap();
    let destination_path = RelativeResourcePath::parse("docs/fresh.md").unwrap();
    let writer = writer(workspace.path(), &root_handle);
    writer
        .update_expected_epochs(EpochSnapshot {
            lease_epoch: LeaseEpoch::new(9),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        })
        .unwrap();

    let result = writer
        .fs_write_cas(request(
            &root_handle,
            &source_path,
            &destination_path,
            source,
            DestinationCasPrecondition::MustNotExist,
        ))
        .await;
    assert!(matches!(result, Err(SdkError::StaleEpoch(_))));
    assert!(!workspace.path().join("docs/fresh.md").exists());
}

#[test]
fn independent_writer_instances_share_root_lock_with_deterministic_barrier() {
    let workspace = tempfile::tempdir().unwrap();
    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let first = writer(workspace.path(), &root_handle);
    let second = writer(workspace.path(), &root_handle);
    let first_entry = first.resolve_root(&root_handle).unwrap();
    let second_entry = second.resolve_root(&root_handle).unwrap();
    let first_guard = first_entry.root_lock.lock().unwrap();

    let start = Arc::new(Barrier::new(2));
    let thread_start = Arc::clone(&start);
    let (result_tx, result_rx) = mpsc::sync_channel(1);
    let probe = thread::spawn(move || {
        thread_start.wait();
        let contended = second_entry.root_lock.try_lock().unwrap().is_none();
        result_tx.send(contended).unwrap();
    });

    start.wait();
    assert!(result_rx.recv().unwrap());
    probe.join().unwrap();
    drop(first_guard);
    assert!(first_entry.root_lock.try_lock().unwrap().is_some());
}

#[cfg(target_os = "linux")]
#[test]
fn actual_child_process_flock_blocks_root_lock_without_sleep() {
    let workspace = tempfile::tempdir().unwrap();
    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let writer = writer(workspace.path(), &root_handle);
    let entry = writer.resolve_root(&root_handle).unwrap();

    let mut child = Command::new("flock")
        .arg("--exclusive")
        .arg(workspace.path())
        .arg("sh")
        .arg("-c")
        .arg("printf 'locked\\n'; cat >/dev/null")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut child_stdout = BufReader::new(child.stdout.take().unwrap());
    let mut ready = String::new();
    child_stdout.read_line(&mut ready).unwrap();
    assert_eq!(ready, "locked\n");

    assert!(entry.root_lock.try_lock().unwrap().is_none());

    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
    assert!(entry.root_lock.try_lock().unwrap().is_some());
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

    let fifo_path = parent.path().join("blocking_fifo");
    let mkfifo_status = Command::new("mkfifo").arg(&fifo_path).status();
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

#[test]
fn epoch_update_waits_for_inflight_mutation_and_fences_later_mutations() {
    let workspace = tempfile::tempdir().unwrap();
    let root_handle = ResourceHandleId::new(DEFAULT_ROOT_HANDLE).unwrap();
    let writer = Arc::new(writer(workspace.path(), &root_handle));
    let (locked_tx, locked_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let holder = {
        let writer = Arc::clone(&writer);
        thread::spawn(move || {
            let entry = writer.roots.values().next().unwrap();
            let _guard = entry.root_lock.lock().unwrap();
            locked_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        })
    };
    locked_rx.recv().unwrap();

    let advanced = EpochSnapshot {
        lease_epoch: LeaseEpoch::new(2),
        policy_epoch: PolicyEpoch::initial(),
        capability_epoch: CapabilityEpoch::initial(),
    };
    let (started_tx, started_rx) = mpsc::channel();
    let (finished_tx, finished_rx) = mpsc::channel();
    let updater = {
        let writer = Arc::clone(&writer);
        thread::spawn(move || {
            started_tx.send(()).unwrap();
            writer.update_expected_epochs(advanced).unwrap();
            finished_tx.send(()).unwrap();
        })
    };
    started_rx.recv().unwrap();
    assert!(finished_rx.try_recv().is_err());
    release_tx.send(()).unwrap();
    finished_rx.recv().unwrap();
    holder.join().unwrap();
    updater.join().unwrap();

    assert!(matches!(
        ConfinedRootCasWriter::validate_epochs(
            writer.expected_epochs.as_ref(),
            LeaseEpoch::initial(),
            PolicyEpoch::initial(),
            CapabilityEpoch::initial(),
        ),
        Err(SdkError::StaleEpoch(_))
    ));
}
