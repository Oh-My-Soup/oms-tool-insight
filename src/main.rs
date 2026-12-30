//! `oms-tool-insight` — Standalone confined Protobuf stdio RPC server binary hosting all 11
//! `InsightPack` tools and `JfindTool`.

#![forbid(unsafe_code)]

use std::{
    collections::BTreeSet,
    env, fs,
    io::{self, Write as _},
    path::{Path, PathBuf},
    process::ExitCode,
};

use oms_contracts::ConnectionEpoch;
use oms_sdk::{parse_connection_epoch, run_stdio_server};
use oms_tool_insight::{InsightLimits, InsightPackConfig, build_rpc_server};
use serde::Deserialize;

const MAX_STANDALONE_POLICY_BYTES: u64 = 64 * 1024;
const MAX_STANDALONE_EXECUTABLES: usize = 64;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StandalonePolicy {
    #[serde(default)]
    bench_executables: Vec<StandaloneExecutable>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct StandaloneExecutable {
    name: String,
    #[serde(default)]
    pinned_path: Option<PathBuf>,
}

struct CliOptions {
    connection_epoch: ConnectionEpoch,
    workspace_dir: PathBuf,
    max_files: Option<usize>,
    max_file_bytes: Option<usize>,
    bench_policy: Option<PathBuf>,
}

fn parse_cli_args<I>(args: I) -> Result<CliOptions, String>
where
    I: IntoIterator<Item = String>,
{
    let mut iter = args.into_iter().skip(1);
    let mut connection_epoch = ConnectionEpoch::initial();
    let mut workspace_dir: Option<PathBuf> = None;
    let mut max_files: Option<usize> = None;
    let mut max_file_bytes: Option<usize> = None;
    let mut bench_policy: Option<PathBuf> = None;

    while let Some(arg) = iter.next() {
        if arg == "--connection-epoch" {
            let val = iter
                .next()
                .ok_or_else(|| "missing value for --connection-epoch".to_owned())?;
            connection_epoch = parse_connection_epoch(&val)?;
        } else if let Some(val) = arg.strip_prefix("--connection-epoch=") {
            connection_epoch = parse_connection_epoch(val)?;
        } else if arg == "--workspace-dir" {
            let val = iter
                .next()
                .ok_or_else(|| "missing value for --workspace-dir".to_owned())?;
            workspace_dir = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--workspace-dir=") {
            workspace_dir = Some(PathBuf::from(val));
        } else if arg == "--max-files" {
            let val = iter
                .next()
                .ok_or_else(|| "missing value for --max-files".to_owned())?;
            max_files = Some(
                val.parse::<usize>()
                    .map_err(|error| format!("invalid --max-files `{val}`: {error}"))?,
            );
        } else if let Some(val) = arg.strip_prefix("--max-files=") {
            max_files = Some(
                val.parse::<usize>()
                    .map_err(|error| format!("invalid --max-files `{val}`: {error}"))?,
            );
        } else if arg == "--max-file-bytes" {
            let val = iter
                .next()
                .ok_or_else(|| "missing value for --max-file-bytes".to_owned())?;
            max_file_bytes = Some(
                val.parse::<usize>()
                    .map_err(|error| format!("invalid --max-file-bytes `{val}`: {error}"))?,
            );
        } else if let Some(val) = arg.strip_prefix("--max-file-bytes=") {
            max_file_bytes = Some(
                val.parse::<usize>()
                    .map_err(|error| format!("invalid --max-file-bytes `{val}`: {error}"))?,
            );
        } else if arg == "--bench-policy" {
            let val = iter
                .next()
                .ok_or_else(|| "missing value for --bench-policy".to_owned())?;
            bench_policy = Some(PathBuf::from(val));
        } else if let Some(val) = arg.strip_prefix("--bench-policy=") {
            bench_policy = Some(PathBuf::from(val));
        } else if arg != "--confined" {
            return Err(format!("unknown argument `{arg}`"));
        }
    }

    let workspace_dir = match workspace_dir {
        Some(dir) => dir,
        None => env::current_dir()
            .map_err(|error| format!("failed to determine current directory: {error}"))?,
    };

    Ok(CliOptions {
        connection_epoch,
        workspace_dir,
        max_files,
        max_file_bytes,
        bench_policy,
    })
}

fn apply_standalone_policy(
    mut config: InsightPackConfig,
    policy_path: Option<&Path>,
) -> Result<InsightPackConfig, String> {
    let Some(path) = policy_path else {
        return Ok(config);
    };
    let metadata = fs::metadata(path)
        .map_err(|error| format!("failed to stat --bench-policy `{}`: {error}", path.display()))?;
    if !metadata.is_file() || metadata.len() > MAX_STANDALONE_POLICY_BYTES {
        return Err(format!(
            "--bench-policy must be a regular file no larger than {MAX_STANDALONE_POLICY_BYTES} bytes"
        ));
    }
    let bytes = fs::read(path)
        .map_err(|error| format!("failed to read --bench-policy `{}`: {error}", path.display()))?;
    let policy: StandalonePolicy = serde_json::from_slice(&bytes)
        .map_err(|error| format!("invalid --bench-policy JSON: {error}"))?;
    if policy.bench_executables.len() > MAX_STANDALONE_EXECUTABLES {
        return Err(format!(
            "--bench-policy accepts at most {MAX_STANDALONE_EXECUTABLES} executables"
        ));
    }
    let mut names = BTreeSet::new();
    let workspace_canonical = fs::canonicalize(&config.workspace_dir).map_err(|error| {
        format!(
            "failed to canonicalize workspace `{}` while loading --bench-policy: {error}",
            config.workspace_dir.display()
        )
    })?;
    for executable in policy.bench_executables {
        if !names.insert(executable.name.clone()) {
            return Err(format!(
                "duplicate --bench-policy executable `{}`",
                executable.name
            ));
        }
        let pinned_path = match executable.pinned_path {
            Some(path) => {
                if !path.is_absolute() {
                    return Err(format!(
                        "pinned executable `{}` must be an absolute path",
                        path.display()
                    ));
                }
                let canonical = fs::canonicalize(&path).map_err(|error| {
                    format!(
                        "failed to canonicalize pinned executable `{}`: {error}",
                        path.display()
                    )
                })?;
                if !canonical.is_file() || canonical.starts_with(&workspace_canonical) {
                    return Err(format!(
                        "pinned executable `{}` must be a host file outside the workspace",
                        canonical.display()
                    ));
                }
                let file_name = canonical
                    .file_name()
                    .and_then(|name| name.to_str())
                    .ok_or_else(|| "pinned executable filename is not UTF-8".to_owned())?;
                oms_tool_insight::validate_direct_executable(file_name)
                    .map_err(|error| format!("invalid pinned executable: {error}"))?;
                let actual_name = file_name
                    .strip_suffix(".exe")
                    .or_else(|| file_name.strip_suffix(".EXE"))
                    .unwrap_or(file_name);
                let requested_name = executable
                    .name
                    .strip_suffix(".exe")
                    .or_else(|| executable.name.strip_suffix(".EXE"))
                    .unwrap_or(&executable.name);
                if !actual_name.eq_ignore_ascii_case(requested_name) {
                    return Err(format!(
                        "pinned executable filename `{file_name}` does not match logical name `{}`",
                        executable.name
                    ));
                }
                Some(canonical)
            }
            None => None,
        };
        let logical_name = executable.name;
        config = config
            .allow_bench_executable(logical_name.clone(), pinned_path)
            .map_err(|error| format!("invalid --bench-policy executable: {error}"))?;
        let handle =
            oms_contracts::ResourceHandleId::new(oms_tool_insight::BENCH_PROGRAM_HANDLE)
                .map_err(|error| format!("invalid benchmark program handle: {error}"))?;
        config
            .program_allowlist
            .resolve_for_handle(
                &handle,
                &logical_name,
                &[],
                &workspace_canonical,
            )
            .map_err(|error| {
                format!(
                    "unresolvable --bench-policy executable `{logical_name}`: {error}"
                )
            })?;
    }
    Ok(config)
}

fn main() -> ExitCode {
    let opts = match parse_cli_args(env::args()) {
        Ok(parsed) => parsed,
        Err(msg) => {
            let _write_res = writeln!(io::stderr(), "oms-tool-insight: {msg}");
            return ExitCode::from(2);
        }
    };

    let mut limits = InsightLimits::default();
    if let Some(files_cap) = opts.max_files {
        limits.max_files = files_cap;
    }
    if let Some(bytes_cap) = opts.max_file_bytes {
        limits.max_file_bytes = bytes_cap;
    }

    let config = match apply_standalone_policy(
        InsightPackConfig::new(opts.workspace_dir).with_limits(limits),
        opts.bench_policy.as_deref(),
    ) {
        Ok(config) => config,
        Err(msg) => {
            let _write_res = writeln!(io::stderr(), "oms-tool-insight: {msg}");
            return ExitCode::from(2);
        }
    };
    let server = build_rpc_server(config);
    run_stdio_server(
        "oms-tool-insight",
        server.serve_stdio(opts.connection_epoch),
    )
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn cli_parser_accepts_epochs_workspace_caps_and_rejects_unknown_flags() {
        let parsed = parse_cli_args(args(&[
            "oms-tool-insight",
            "--connection-epoch=7",
            "--workspace-dir",
            "/tmp",
            "--max-files=512",
            "--max-file-bytes",
            "65536",
            "--confined",
        ]))
        .unwrap();
        assert_eq!(parsed.connection_epoch, ConnectionEpoch::new(7));
        assert_eq!(parsed.workspace_dir, PathBuf::from("/tmp"));
        assert_eq!(parsed.max_files, Some(512));
        assert_eq!(parsed.max_file_bytes, Some(65_536));

        assert!(parse_cli_args(args(&["oms-tool-insight", "--bogus"])).is_err());
        assert!(parse_cli_args(args(&["oms-tool-insight", "--connection-epoch", "0"])).is_err());
    }

    #[test]
    fn standalone_loads_trusted_bench_policy_while_default_remains_empty() {
        let workspace = tempfile::tempdir().unwrap();
        let handle =
            oms_contracts::ResourceHandleId::new(oms_tool_insight::BENCH_PROGRAM_HANDLE).unwrap();
        let default_config = InsightPackConfig::new(workspace.path());
        assert!(
            default_config
                .program_allowlist
                .resolve_for_handle(&handle, "trusted-bench", &[], workspace.path())
                .is_err()
        );

        let executable = std::env::current_exe().unwrap();
        let logical_name = executable
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap()
            .to_owned();
        let policy_dir = tempfile::tempdir().unwrap();
        let policy_path = policy_dir.path().join("bench-policy.json");
        fs::write(
            &policy_path,
            serde_json::to_vec(&serde_json::json!({
                "bench_executables": [{
                    "name": logical_name,
                    "pinned_path": executable,
                }]
            }))
            .unwrap(),
        )
        .unwrap();
        let configured =
            apply_standalone_policy(InsightPackConfig::new(workspace.path()), Some(&policy_path))
                .unwrap();
        assert!(
            configured
                .program_allowlist
                .resolve_for_handle(&handle, &logical_name, &[], workspace.path())
                .is_ok()
        );
    }
}
