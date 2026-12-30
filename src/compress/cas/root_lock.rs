//! Cross-instance and cross-process root mutation locking for [`super::ConfinedRootCasWriter`].
//!
//! Binds the handle-confined [`ConfinedRoot`] and its cross-instance lock together without
//! disconnected path lookups or symlink/FIFO blocking races:
//! - **Unix (Linux / macOS)**: opens the root directory lock descriptor FIRST via
//!   `O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK` (so symlinks, FIFOs, and non-directories fail
//!   atomically in `open(2)` without dereferencing or blocking), captures `(dev, ino)` from the
//!   opened descriptor, opens [`ConfinedRoot::open`], and bracket-verifies post-open
//!   `symlink_metadata` matches the pinned `(dev, ino)`. Mutations acquire a process-wide mutex
//!   keyed by `(dev, ino)` followed by blocking OS `flock` (`File::lock()`).
//! - **Windows**: pins the root directory with `FILE_READ_ATTRIBUTES`,
//!   `FILE_SHARE_READ | FILE_SHARE_WRITE` (omitting `FILE_SHARE_DELETE` so the kernel blocks
//!   rename/delete/junction swaps), and `FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT`,
//!   verifies it is a non-reparse directory, opens [`ConfinedRoot::open`] and canonicalizes the
//!   path while holding the pin handle, and drops the pin handle before returning.

#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "s390x",
            target_arch = "loongarch64",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        )
    ),
    target_os = "macos"
))]
use std::os::unix::fs::OpenOptionsExt as _;
#[cfg(windows)]
use std::os::windows::fs::{MetadataExt as _, OpenOptionsExt as _};
#[cfg(not(unix))]
use std::path::PathBuf;
use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak},
};

use oms_platform_fs_safe::ConfinedRoot;
use oms_sdk::SdkError;

use crate::error::InsightError;

/// `O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK` on Linux architectures with standard `0x10000`/`0x20000`
/// directory/nofollow bits (`libc-0.2.192`).
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "s390x",
        target_arch = "loongarch64",
    )
))]
const UNIX_DIR_OPEN_FLAGS: i32 = 0x1_0000 | 0x2_0000 | 0x0800;

/// `O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK` on Linux ARM/AArch64/PowerPC (`libc-0.2.192`).
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
    )
))]
const UNIX_DIR_OPEN_FLAGS: i32 = 0x4000 | 0x8000 | 0x0800;

/// `O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK` on macOS (`libc-0.2.192`).
#[cfg(target_os = "macos")]
const UNIX_DIR_OPEN_FLAGS: i32 = 0x0010_0000 | 0x0000_0100 | 0x0000_0004;

/// `ELOOP` on verified Linux architectures (`libc-0.2.192`).
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "s390x",
        target_arch = "loongarch64",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
    )
))]
const UNIX_ELOOP: i32 = 40;

/// `ELOOP` on macOS (`libc-0.2.192`).
#[cfg(target_os = "macos")]
const UNIX_ELOOP: i32 = 62;

/// `ENOTDIR` on verified Linux architectures and macOS (`libc-0.2.192`).
#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "s390x",
            target_arch = "loongarch64",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        )
    ),
    target_os = "macos"
))]
const UNIX_ENOTDIR: i32 = 20;

#[cfg(windows)]
const FILE_READ_ATTRIBUTES: u32 = 0x0000_0080;
#[cfg(windows)]
const FILE_SHARE_READ: u32 = 0x0000_0001;
#[cfg(windows)]
const FILE_SHARE_WRITE: u32 = 0x0000_0002;
#[cfg(windows)]
const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum RootLockKey {
    #[cfg(unix)]
    UnixInode { dev: u64, ino: u64 },
    #[cfg(not(unix))]
    CanonicalPath(PathBuf),
}

fn shared_root_mutex(key: RootLockKey) -> Arc<Mutex<()>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<RootLockKey, Weak<Mutex<()>>>>> = OnceLock::new();
    let registry = REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut map = registry.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(existing) = map.get(&key).and_then(Weak::upgrade) {
        return existing;
    }
    map.retain(|_, weak| weak.strong_count() > 0);
    let fresh = Arc::new(Mutex::new(()));
    map.insert(key, Arc::downgrade(&fresh));
    fresh
}

#[derive(Debug)]
pub(super) struct CrossInstanceRootLock {
    process_lock: Arc<Mutex<()>>,
    #[cfg(unix)]
    os_lock_file: fs::File,
}

pub(super) struct RootMutationGuard<'entry> {
    #[cfg(unix)]
    os_lock_file: &'entry fs::File,
    _process_guard: MutexGuard<'entry, ()>,
}

#[cfg(unix)]
impl Drop for RootMutationGuard<'_> {
    fn drop(&mut self) {
        if self.os_lock_file.unlock().is_err() {
            // Best-effort OS lock release; `_process_guard` drops immediately afterward.
        }
    }
}

impl CrossInstanceRootLock {
    pub(super) fn lock(&self) -> Result<RootMutationGuard<'_>, SdkError> {
        let process_guard = self.process_lock.lock().map_err(|_| {
            SdkError::Internal("confined root mutation lock was poisoned".to_owned())
        })?;
        #[cfg(unix)]
        {
            self.os_lock_file.lock().map_err(|err| {
                SdkError::Internal(format!(
                    "failed to acquire exclusive OS lock on confined root: {err}"
                ))
            })?;
            Ok(RootMutationGuard {
                os_lock_file: &self.os_lock_file,
                _process_guard: process_guard,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(RootMutationGuard {
                _process_guard: process_guard,
            })
        }
    }

    #[cfg(test)]
    pub(super) fn try_lock(&self) -> Result<Option<RootMutationGuard<'_>>, SdkError> {
        let process_guard = match self.process_lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => return Ok(None),
            Err(std::sync::TryLockError::Poisoned(_)) => {
                return Err(SdkError::Internal(
                    "confined root mutation lock was poisoned".to_owned(),
                ));
            }
        };
        #[cfg(unix)]
        {
            match self.os_lock_file.try_lock() {
                Ok(()) => Ok(Some(RootMutationGuard {
                    os_lock_file: &self.os_lock_file,
                    _process_guard: process_guard,
                })),
                Err(fs::TryLockError::WouldBlock) => Ok(None),
                Err(fs::TryLockError::Error(err)) => Err(SdkError::Internal(format!(
                    "failed to try exclusive OS lock on confined root: {err}"
                ))),
            }
        }
        #[cfg(not(unix))]
        {
            Ok(Some(RootMutationGuard {
                _process_guard: process_guard,
            }))
        }
    }
}

#[cfg(any(
    all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "s390x",
            target_arch = "loongarch64",
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        )
    ),
    target_os = "macos"
))]
fn open_unix_root_lock_file(root_dir: &Path) -> Result<fs::File, InsightError> {
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(UNIX_DIR_OPEN_FLAGS)
        .open(root_dir)
        .map_err(|err| match err.raw_os_error() {
            Some(UNIX_ELOOP) => InsightError::workspace_escape(format!(
                "refused symlink confined root `{}`",
                root_dir.display()
            )),
            Some(UNIX_ENOTDIR) => {
                if fs::symlink_metadata(root_dir).is_ok_and(|meta| meta.file_type().is_symlink()) {
                    InsightError::workspace_escape(format!(
                        "refused symlink confined root `{}`",
                        root_dir.display()
                    ))
                } else {
                    InsightError::invalid_argument(
                        "root_dir",
                        format!("`{}` is not a directory", root_dir.display()),
                    )
                }
            }
            _ => InsightError::Io {
                context: format!(
                    "opening OS lock handle for confined root `{}`",
                    root_dir.display()
                ),
                detail: err.to_string(),
            },
        })
}

#[cfg(all(
    unix,
    not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "x86",
                target_arch = "riscv64",
                target_arch = "riscv32",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
            )
        ),
        target_os = "macos"
    ))
))]
fn open_unix_root_lock_file(root_dir: &Path) -> Result<fs::File, InsightError> {
    let symlink_meta = fs::symlink_metadata(root_dir).map_err(|err| InsightError::Io {
        context: format!("inspecting confined root `{}`", root_dir.display()),
        detail: err.to_string(),
    })?;
    if symlink_meta.file_type().is_symlink() {
        return Err(InsightError::workspace_escape(format!(
            "refused symlink confined root `{}`",
            root_dir.display()
        )));
    }
    if !symlink_meta.is_dir() {
        return Err(InsightError::invalid_argument(
            "root_dir",
            format!("`{}` is not a directory", root_dir.display()),
        ));
    }
    let os_lock_file = fs::File::open(root_dir).map_err(|err| InsightError::Io {
        context: format!(
            "opening OS lock handle for confined root `{}`",
            root_dir.display()
        ),
        detail: err.to_string(),
    })?;
    let handle_meta = os_lock_file.metadata().map_err(|err| InsightError::Io {
        context: format!(
            "stat OS lock handle for confined root `{}`",
            root_dir.display()
        ),
        detail: err.to_string(),
    })?;
    if !handle_meta.is_dir()
        || handle_meta.dev() != symlink_meta.dev()
        || handle_meta.ino() != symlink_meta.ino()
    {
        return Err(InsightError::workspace_escape(format!(
            "confined root `{}` changed identity while opening lock handle",
            root_dir.display()
        )));
    }
    Ok(os_lock_file)
}

#[cfg(unix)]
pub(super) fn open_confined_root_with_lock(
    root_dir: &Path,
) -> Result<(ConfinedRoot, CrossInstanceRootLock), InsightError> {
    // 1. Open lock handle FIRST with O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK so symlinks, FIFOs,
    //    and non-directories fail atomically in open(2) without blocking or dereferencing.
    let os_lock_file = open_unix_root_lock_file(root_dir)?;
    let handle_meta = os_lock_file.metadata().map_err(|err| InsightError::Io {
        context: format!(
            "stat OS lock handle for confined root `{}`",
            root_dir.display()
        ),
        detail: err.to_string(),
    })?;
    if !handle_meta.is_dir() {
        return Err(InsightError::invalid_argument(
            "root_dir",
            format!("`{}` is not a directory", root_dir.display()),
        ));
    }
    let pinned_dev = handle_meta.dev();
    let pinned_ino = handle_meta.ino();

    // 2. Open ConfinedRoot, then bracket-verify `root_dir` still identifies the exact same
    //    non-symlink directory inode as the pinned lock descriptor.
    let confined_root = ConfinedRoot::open(root_dir)?;
    let post_meta = fs::symlink_metadata(root_dir).map_err(|err| InsightError::Io {
        context: format!(
            "re-verifying confined root `{}` after open",
            root_dir.display()
        ),
        detail: err.to_string(),
    })?;
    if post_meta.file_type().is_symlink()
        || !post_meta.is_dir()
        || post_meta.dev() != pinned_dev
        || post_meta.ino() != pinned_ino
    {
        return Err(InsightError::workspace_escape(format!(
            "confined root `{}` changed identity between lock-handle open and ConfinedRoot::open",
            root_dir.display()
        )));
    }

    let key = RootLockKey::UnixInode {
        dev: pinned_dev,
        ino: pinned_ino,
    };
    Ok((
        confined_root,
        CrossInstanceRootLock {
            process_lock: shared_root_mutex(key),
            os_lock_file,
        },
    ))
}

#[cfg(windows)]
pub(super) fn open_confined_root_with_lock(
    root_dir: &Path,
) -> Result<(ConfinedRoot, CrossInstanceRootLock), InsightError> {
    // Pin the directory without FILE_SHARE_DELETE so Windows blocks rename/delete/junction swap
    // across both ConfinedRoot::open and canonicalization.
    let pin_handle = fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(root_dir)
        .map_err(|err| InsightError::Io {
            context: format!("pinning confined root `{}`", root_dir.display()),
            detail: err.to_string(),
        })?;
    let pin_meta = pin_handle.metadata().map_err(|err| InsightError::Io {
        context: format!("inspecting pinned confined root `{}`", root_dir.display()),
        detail: err.to_string(),
    })?;
    if pin_meta.file_type().is_symlink()
        || (pin_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    {
        return Err(InsightError::workspace_escape(format!(
            "refused symlink or reparse-point confined root `{}`",
            root_dir.display()
        )));
    }
    if !pin_meta.is_dir() {
        return Err(InsightError::invalid_argument(
            "root_dir",
            format!("`{}` is not a directory", root_dir.display()),
        ));
    }

    let confined_root = ConfinedRoot::open(root_dir)?;
    let canonical_root = fs::canonicalize(root_dir).map_err(|err| InsightError::Io {
        context: format!("canonicalizing confined root `{}`", root_dir.display()),
        detail: err.to_string(),
    })?;
    drop(pin_handle);

    let key = RootLockKey::CanonicalPath(canonical_root);
    Ok((
        confined_root,
        CrossInstanceRootLock {
            process_lock: shared_root_mutex(key),
        },
    ))
}

#[cfg(not(any(unix, windows)))]
pub(super) fn open_confined_root_with_lock(
    root_dir: &Path,
) -> Result<(ConfinedRoot, CrossInstanceRootLock), InsightError> {
    let confined_root = ConfinedRoot::open(root_dir)?;
    let canonical_root = fs::canonicalize(root_dir).map_err(|err| InsightError::Io {
        context: format!("canonicalizing confined root `{}`", root_dir.display()),
        detail: err.to_string(),
    })?;
    let key = RootLockKey::CanonicalPath(canonical_root);
    Ok((
        confined_root,
        CrossInstanceRootLock {
            process_lock: shared_root_mutex(key),
        },
    ))
}
