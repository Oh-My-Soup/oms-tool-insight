//! `oms-tool-insight` — Standalone confined Protobuf stdio RPC server binary hosting all 11
//! `InsightPack` tools and `JfindTool`.

#![forbid(unsafe_code)]

use std::{
    env,
    io::{self, Write as _},
    path::PathBuf,
    process::ExitCode,
};

use oms_contracts::ConnectionEpoch;
use oms_sdk::{parse_connection_epoch, run_stdio_server};
use oms_tool_insight::{InsightLimits, InsightPackConfig, build_rpc_server};

struct CliOptions {
    connection_epoch: ConnectionEpoch,
    workspace_dir: PathBuf,
    max_files: Option<usize>,
    max_file_bytes: Option<usize>,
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
    })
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

    let config = InsightPackConfig::new(opts.workspace_dir).with_limits(limits);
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
}
